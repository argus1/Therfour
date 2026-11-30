"""Daemon-free chan_websocket/ARI protocol, lifecycle and security regression tests."""

from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from pydantic import SecretStr
from starlette.websockets import WebSocketDisconnect

from app.core.config import Settings, settings
from app.main import app
from app.services.asterisk_ari import AsteriskARIController, AsteriskARIError
from app.services.asterisk_session import AsteriskCallSession
from app.services.telephony_asterisk import (
    AsteriskExternalMediaTransport, AsteriskProtocolError,
    AsteriskSessionContext, build_asterisk_dialplan,
)


class Socket:
    def __init__(self) -> None:
        self.incoming: asyncio.Queue = asyncio.Queue()
        self.sent: list = []
        self.outgoing: asyncio.Queue = asyncio.Queue()

    def event(self, event: str, **fields) -> None:
        self.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps({"event": event, **fields})})

    def audio(self, data: bytes = b"\xff" * 160) -> None:
        self.incoming.put_nowait({"type": "websocket.receive", "bytes": data})

    def disconnect(self) -> None:
        self.incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})

    async def receive(self):
        return await self.incoming.get()

    async def send_text(self, text: str) -> None:
        message = json.loads(text)
        self.sent.append(message)
        self.outgoing.put_nowait(message)

    async def send_bytes(self, data: bytes) -> None:
        self.sent.append(data)
        self.outgoing.put_nowait(data)

    async def close(self, code=1000) -> None:
        self.disconnect()


def start_event(socket: Socket, **overrides) -> None:
    fields = dict(channel_id="media-1", connection_id="connection-1", format="ulaw",
                  optimal_frame_size=160, ptime=20)
    fields.update(overrides)
    socket.event("MEDIA_START", **fields)


@pytest.mark.asyncio
async def test_native_media_binary_padding_and_json_commands() -> None:
    socket = Socket()
    start_event(socket)
    transport = AsteriskExternalMediaTransport(socket)
    await transport.start()
    await transport.send_audio_frame(b"\x01" * 161)
    await transport.mark_outbound()
    assert socket.sent[0] == b"\x01" * 161 + b"\xff" * 159
    assert socket.sent[1]["command"] == "MARK_MEDIA"
    assert "event" not in socket.sent[1]
    correlation_id = socket.sent[1]["correlation_id"]
    socket.event("MEDIA_MARK_PROCESSED", correlation_id=correlation_id)
    socket.audio()
    assert await transport.receive_audio_frame() == b"\xff" * 160
    await transport.wait_playback()


@pytest.mark.asyncio
@pytest.mark.parametrize("overrides", [
    {"format": "slin16"}, {"optimal_frame_size": 320}, {"ptime": 40},
    {"channel_id": ""}, {"connection_id": ""},
])
async def test_start_rejects_unsupported_media(overrides) -> None:
    socket = Socket()
    start_event(socket, **overrides)
    with pytest.raises(AsteriskProtocolError):
        await AsteriskExternalMediaTransport(socket).start()


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["MEDIA_START format:ulaw", "[]", "null", "{}", '{"event":1}'])
async def test_start_rejects_non_json_event(text: str) -> None:
    socket = Socket()
    socket.incoming.put_nowait({"type": "websocket.receive", "text": text})
    with pytest.raises(AsteriskProtocolError):
        await AsteriskExternalMediaTransport(socket).start()


@pytest.mark.asyncio
async def test_audio_before_start_and_oversized_frames_rejected() -> None:
    socket = Socket()
    socket.audio()
    with pytest.raises(AsteriskProtocolError):
        await AsteriskExternalMediaTransport(socket).start()
    socket = Socket()
    start_event(socket)
    transport = AsteriskExternalMediaTransport(socket)
    await transport.start()
    socket.audio(b"a" * 6401)
    with pytest.raises(AsteriskProtocolError):
        await transport.receive_audio_frame()
    with pytest.raises(AsteriskProtocolError):
        await transport.send_audio_frame(b"a" * 65501)


@pytest.mark.asyncio
async def test_flow_control_xoff_xon_and_flush_bypass() -> None:
    socket = Socket()
    start_event(socket)
    transport = AsteriskExternalMediaTransport(socket)
    await transport.start()
    socket.event("MEDIA_XOFF", channel_id="media-1")
    socket.audio()
    await transport.receive_audio_frame()
    sender = asyncio.create_task(transport.send_audio_frame(b"a" * 160))
    await asyncio.sleep(0)
    assert not sender.done() and not socket.sent
    socket.event("MEDIA_XON", channel_id="media-1")
    socket.audio()
    await transport.receive_audio_frame()
    await asyncio.wait_for(sender, 1)
    socket.event("MEDIA_XOFF")
    socket.audio()
    await transport.receive_audio_frame()
    await transport.clear_outbound()
    assert socket.sent[-1] == {"command": "FLUSH_MEDIA"}
    await transport.send_audio_frame(b"b" * 160)


@pytest.mark.asyncio
async def test_flow_timeout_disconnect_and_wrong_channel() -> None:
    socket = Socket()
    start_event(socket)
    transport = AsteriskExternalMediaTransport(socket, flow_timeout_s=0.01)
    await transport.start()
    socket.event("MEDIA_XOFF")
    socket.audio()
    await transport.receive_audio_frame()
    with pytest.raises(TimeoutError):
        await transport.send_audio_frame(b"a" * 160)
    socket.event("MEDIA_XON", channel_id="another-call")
    with pytest.raises(AsteriskProtocolError):
        await transport.receive_audio_frame()
    transport.close()
    with pytest.raises(WebSocketDisconnect):
        await transport.send_audio_frame(b"a" * 160)


@pytest_asyncio.fixture
async def controller():
    config = Settings(_env_file=None, asterisk_ari_password="test-ari-secret",
                      asterisk_media_password="m" * 40, asterisk_allowed_endpoints="test-peer",
                      asterisk_transfer_targets={"sip:helper@example.test": "7001"})
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(204)

    client = httpx.AsyncClient(base_url="http://127.0.0.1:8088/ari/", transport=httpx.MockTransport(respond))
    instance = AsteriskARIController(config, client=client)
    instance.connected = True
    instance.test_requests = requests
    yield instance
    await instance.stop()


def inbound(channel_id="caller-1", name="PJSIP/test-peer-00000001"):
    return {"type": "StasisStart", "args": ["inbound"], "channel": {"id": channel_id, "name": name}}


@pytest.mark.asyncio
async def test_ari_owns_distinct_channels_and_cleans_all(controller) -> None:
    await controller.on_event(inbound())
    context = controller.calls["caller-1"].context
    assert context.channel_id != context.external_media_id
    external = next(r for r in controller.test_requests if r.url.path.endswith("externalMedia"))
    assert dict(external.url.params) == {
        "app": "therfour", "channelId": context.external_media_id, "external_host": "therfour-media",
        "format": "ulaw", "transport": "websocket", "encapsulation": "none",
        "connection_type": "client", "direction": "both", "transport_data": "f(json)",
    }
    count = len(controller.test_requests)
    await controller.on_event(inbound(context.external_media_id, "WebSocket/test"))
    await controller.on_event(inbound())
    assert len(controller.test_requests) == count  # media + duplicate do not recurse
    socket = Socket()
    assert controller.claim("unowned", socket) is None
    assert controller.claim(context.external_media_id, socket).context is context
    assert controller.claim(context.external_media_id, socket) is None
    await controller.on_event({"type": "StasisEnd", "channel": {"id": context.external_media_id}})
    assert not controller.calls
    deleted = {r.url.path for r in controller.test_requests if r.method == "DELETE"}
    assert deleted == {f"/ari/channels/{context.channel_id}", f"/ari/channels/{context.external_media_id}",
                       f"/ari/bridges/{context.bridge_id}"}


@pytest.mark.asyncio
async def test_ari_admission_endpoint_and_concurrency(controller) -> None:
    # Caller ID is deliberately ignored; only authenticated endpoint name counts.
    await controller.on_event(inbound("denied", "PJSIP/attacker-00000001"))
    assert not controller.calls
    await controller.on_event(inbound())
    await controller.on_event(inbound("caller-2"))
    assert list(controller.calls) == ["caller-1"]
    assert controller.test_requests[-1].url.path == "/ari/channels/caller-2"
    assert controller.test_requests[-1].method == "DELETE"


@pytest.mark.asyncio
async def test_ari_transfer_controls_caller_not_media(controller) -> None:
    await controller.on_event(inbound())
    context = controller.calls["caller-1"].context
    await controller.transfer(context, "sip:helper@example.test")
    request = next(r for r in controller.test_requests if r.url.path.endswith("continue"))
    assert request.url.path == "/ari/channels/caller-1/continue"
    assert dict(request.url.params) == {"context": "therfour-transfer", "extension": "7001", "priority": "1"}
    assert context.transferred
    assert not any(r.method == "DELETE" and r.url.path == "/ari/channels/caller-1" for r in controller.test_requests)
    assert not controller.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["911", "988", "number:911", "+15555550199", "sip:evil@example.test"])
async def test_ari_rejects_emergency_and_unmapped_targets(controller, target) -> None:
    before = len(controller.test_requests)
    with pytest.raises(ValueError):
        await controller.control.transfer(AsteriskSessionContext("caller"), target)
    assert len(controller.test_requests) == before


@pytest.mark.asyncio
async def test_ari_setup_failure_rolls_back_partial_resources(controller) -> None:
    original = controller.control.request

    async def fail_external(method, path, **kwargs):
        if path == "channels/externalMedia":
            raise AsteriskARIError("test setup failure")
        await original(method, path, **kwargs)

    controller.control.request = fail_external
    with pytest.raises(AsteriskARIError):
        await controller.on_event(inbound())
    assert not controller.calls
    assert len([r for r in controller.test_requests if r.method == "DELETE"]) == 3


@pytest.mark.asyncio
async def test_ari_cleanup_failure_keeps_admission_closed(controller) -> None:
    await controller.on_event(inbound())
    context = controller.calls["caller-1"].context
    original = controller.control.request

    async def fail_cleanup(method, path, **kwargs):
        if path == "channels/caller-1" and method == "DELETE":
            raise AsteriskARIError("test cleanup failure")
        await original(method, path, **kwargs)

    controller.control.request = fail_cleanup
    await controller.finish(context)
    assert "caller-1" in controller.calls
    # Other resources were still cleaned despite a caller deletion failure.
    assert any(r.url.path.endswith(context.bridge_id) and r.method == "DELETE" for r in controller.test_requests)
    controller.control.request = original
    await controller.finish(context)
    assert not controller.calls


@pytest.mark.asyncio
async def test_ari_no_media_watchdog_and_call_deadline(controller) -> None:
    controller.config.asterisk_media_timeout_s = 0.01
    controller.config.asterisk_call_timeout_s = 0.02
    await controller.on_event(inbound())
    watchdog = controller.calls["caller-1"].watchdog
    await asyncio.wait_for(watchdog, 1)
    assert not controller.calls
    await controller.on_event(inbound())
    call = controller.calls["caller-1"]
    controller.claim(call.context.external_media_id, Socket())
    await asyncio.wait_for(call.watchdog, 1)
    assert not controller.calls


@pytest.mark.asyncio
async def test_native_session_reuses_turn_pipeline_and_joins_tasks(controller, monkeypatch) -> None:
    monkeypatch.setattr(settings, "vad_enabled", False)
    socket = Socket()
    start_event(socket)
    transport = AsteriskExternalMediaTransport(socket)
    await transport.start()
    session = AsteriskCallSession(transport, controller, AsteriskSessionContext("caller", external_media_id="media-1"))
    async def greet():
        session._finish_turn_processing()

    session._greet = greet
    captured = []

    async def turn(audio):
        captured.append(audio)
        await session._send_audio(np.zeros(2205, dtype=np.float32))

    session._run_turn = turn
    # Trigger an immediate voiced turn through the same PCM/VAD processing API.
    session._speech_detector = SimpleNamespace(speech_active=False, process_chunk=lambda samples: [samples])
    socket.audio(b"\x01" * 160)
    running = asyncio.create_task(session.handle())
    while True:
        message = await asyncio.wait_for(socket.outgoing.get(), 1)
        if isinstance(message, dict) and message.get("command") == "MARK_MEDIA":
            break
    socket.disconnect()
    await asyncio.wait_for(running, 1)
    assert captured and len(captured[0]) == 320  # ulaw8k -> float32/16k
    assert any(isinstance(message, bytes) for message in socket.sent)
    assert not any(isinstance(message, dict) and message.get("event") == "media" for message in socket.sent)
    assert not session._background_tasks and session._closed


@pytest.mark.asyncio
async def test_native_fallback_continuous_silence_is_bounded(controller, monkeypatch) -> None:
    monkeypatch.setattr(settings, "vad_enabled", False)
    session = AsteriskCallSession(AsteriskExternalMediaTransport(Socket()), controller, AsteriskSessionContext("caller"))
    for _ in range(100):
        await session._on_audio_chunk(b"\xff" * 160)
    assert not session._audio_buffer
    await session._on_audio_chunk(b"\x01" * 160)
    timer = session._silence_timer
    await session._on_audio_chunk(b"\xff" * 160)
    assert session._silence_timer is timer  # silence must not postpone completion forever
    await session.aclose()


def authorize(monkeypatch) -> dict:
    monkeypatch.setattr(settings, "asterisk_enabled", True)
    monkeypatch.setattr(settings, "asterisk_media_password", SecretStr("m" * 40))
    encoded = base64.b64encode(f"{settings.asterisk_media_username}:{'m' * 40}".encode()).decode()
    return {"Authorization": f"Basic {encoded}"}


def test_routes_fail_closed_and_generate_valid_stasis(client: TestClient, monkeypatch) -> None:
    headers = authorize(monkeypatch)
    assert client.get("/calls/asterisk/dialplan").status_code == 403
    assert client.get("/calls/asterisk/dialplan", headers={"Authorization": "Basic wrong"}).status_code == 403
    response = client.get("/calls/asterisk/dialplan", headers={**headers, "Host": "evil.invalid"})
    assert response.status_code == 200 and "Stasis(therfour,inbound)" in response.text
    assert "ExternalMedia(" not in response.text and "evil.invalid" not in response.text
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/calls/asterisk/stream"):
            pass


def test_route_rejects_unknown_channel(client: TestClient, monkeypatch) -> None:
    headers = authorize(monkeypatch)
    monkeypatch.setattr(app.state, "asterisk", SimpleNamespace(connected=True, claim=lambda *args: None))
    with client.websocket_connect("/calls/asterisk/stream", headers=headers, subprotocols=["media"]) as socket:
        socket.send_json(dict(event="MEDIA_START", channel_id="spoof", connection_id="id",
                              format="ulaw", optimal_frame_size=160, ptime=20))
        assert socket.receive()["code"] == 1008


def test_dialplan_rejects_injection() -> None:
    template = build_asterisk_dialplan(ws_host="localhost")
    assert "GROUP_COUNT(sandbox@therfour)" in template
    assert "Stasis(therfour,inbound)" in template
    with pytest.raises(ValueError):
        build_asterisk_dialplan(ws_host="localhost\nexten => x,1,System(bad)")
    with pytest.raises(ValueError):
        build_asterisk_dialplan(ws_host="localhost", app_name="foo),System(bad)")


@pytest.mark.parametrize("override", [
    {"asterisk_ari_url": "http://remote.invalid:8088/ari"},
    {"asterisk_ari_password": ""}, {"asterisk_media_password": "short"},
    {"asterisk_allowed_endpoints": ""}, {"transfer_post_call_reopen_mode": "auto"},
    {"debug": True}, {"transfer_harness_enabled": True}, {"simulation_harness_enabled": True},
    {"asterisk_transfer_targets": {"safe": "911"}},
])
def test_configuration_rejects_unsafe_setup(override) -> None:
    config = dict(asterisk_ari_password="password", asterisk_media_password="m" * 40,
                  asterisk_allowed_endpoints="test-peer")
    config.update(override)
    with pytest.raises(ValueError):
        AsteriskARIController(Settings(_env_file=None, **config))


@pytest.mark.asyncio
async def test_transfer_stasis_end_waits_for_inflight_control(controller) -> None:
    await controller.on_event(inbound())
    context = controller.calls["caller-1"].context
    original = controller.control.request
    requested, release = asyncio.Event(), asyncio.Event()

    async def delayed(method, path, **kwargs):
        if path.endswith("/continue"):
            requested.set()
            await release.wait()
        await original(method, path, **kwargs)

    controller.control.request = delayed
    transferring = asyncio.create_task(controller.transfer(context, "sip:helper@example.test"))
    await requested.wait()
    ending = asyncio.create_task(controller.on_event({"type": "StasisEnd", "channel": {"id": "caller-1"}}))
    await asyncio.sleep(0)
    assert not ending.done()
    assert not any(r.method == "DELETE" for r in controller.test_requests)
    release.set()
    await asyncio.gather(transferring, ending)
    assert not controller.calls
    assert not any(r.method == "DELETE" and r.url.path == "/ari/channels/caller-1" for r in controller.test_requests)


@pytest.mark.asyncio
async def test_multiple_finish_calls_are_idempotent(controller) -> None:
    await controller.on_event(inbound())
    context = controller.calls["caller-1"].context
    await asyncio.gather(*(controller.finish(context) for _ in range(3)))
    assert len([r for r in controller.test_requests if r.method == "DELETE"]) == 3


@pytest.mark.asyncio
async def test_native_barge_in_joins_sender_then_flushes(controller, monkeypatch) -> None:
    monkeypatch.setattr(settings, "vad_enabled", False)
    socket = Socket()
    start_event(socket)
    transport = AsteriskExternalMediaTransport(socket)
    await transport.start()
    session = AsteriskCallSession(transport, controller, AsteriskSessionContext("caller"))
    entered, stopped = asyncio.Event(), asyncio.Event()

    async def speaking():
        try:
            entered.set()
            await asyncio.Event().wait()
        finally:
            stopped.set()

    task = session._active_turn_task = asyncio.create_task(speaking())
    await entered.wait()
    await session._interrupt_current_turn("test")
    assert task.cancelled() and stopped.is_set()
    assert socket.sent == [{"command": "FLUSH_MEDIA"}]
    await session.aclose()


@pytest.mark.asyncio
async def test_scheduling_reserves_inference_slot_and_close_cancels_pending(controller, monkeypatch) -> None:
    monkeypatch.setattr(settings, "vad_enabled", False)
    session = AsteriskCallSession(AsteriskExternalMediaTransport(Socket()), controller, AsteriskSessionContext("caller"))
    session._enqueue_turn(np.zeros(8000, dtype=np.float32))
    session._enqueue_turn(np.zeros(8000, dtype=np.float32))
    session._enqueue_turn(np.zeros(8000, dtype=np.float32))
    session._enqueue_turn(np.zeros(8000, dtype=np.float32))
    assert len(session._background_tasks) == 1
    assert len(session._pending_turns) == 2
    await session.aclose()
    assert not session._pending_turns and not session._background_tasks


@pytest.mark.asyncio
async def test_native_turn_invokes_stt_llm_tts_and_binary_output(controller, monkeypatch) -> None:
    from app.models.schemas import TranscriptionResult

    monkeypatch.setattr(settings, "vad_enabled", False)
    monkeypatch.setattr(settings, "rag_waiting_audio_enabled", False)
    socket = Socket()
    start_event(socket)
    transport = AsteriskExternalMediaTransport(socket)
    await transport.start()
    session = AsteriskCallSession(transport, controller, AsteriskSessionContext("caller-1", external_media_id="media-1"))
    transcribe = AsyncMock(return_value=TranscriptionResult(
        text="Suggest a breathing exercise", language="en", confidence=0.99,
        language_confidence=0.99, transcript_quality_score=0.99,
        backend_name="faster-whisper", fallback_used=False,
    ))
    generate = AsyncMock(return_value="Breathe slowly and comfortably.")
    synthesize = AsyncMock(return_value=np.full(2205, 0.1, dtype=np.float32))
    monkeypatch.setattr("app.services.telephony.stt.transcribe", transcribe)
    monkeypatch.setattr("app.services.telephony.llm.generate", generate)
    monkeypatch.setattr("app.services.telephony.tts.synthesize", synthesize)
    await session._run_turn(np.ones(6000, dtype=np.float32))
    transcribe.assert_awaited_once()
    generate.assert_awaited_once()
    synthesize.assert_awaited_once()
    assert any(isinstance(message, bytes) for message in socket.sent)
    assert socket.sent[-1]["command"] == "MARK_MEDIA"
    assert session._canonical_turn_events[-1].envelope.session_id == "caller-1"
    await session.aclose()


def test_route_runs_owned_native_session(client: TestClient, monkeypatch) -> None:
    headers = authorize(monkeypatch)
    ready = asyncio.Event()
    ready.set()
    context = AsteriskSessionContext("caller-1", external_media_id="media-1")
    call = SimpleNamespace(ready=ready, context=context)
    control = SimpleNamespace(connected=True, claim=lambda channel_id, websocket: call if channel_id == "media-1" else None,
                              finish=AsyncMock())
    monkeypatch.setattr(app.state, "asterisk", control)
    received = []

    async def handle(session):
        received.append(await session.transport.receive_audio_frame())
        await session.transport.send_audio_frame(b"\x02" * 160)
        await session.transport.mark_outbound()
        await session.aclose()

    monkeypatch.setattr(AsteriskCallSession, "handle", handle)
    with client.websocket_connect("/calls/asterisk/stream", headers=headers, subprotocols=["media"]) as socket:
        socket.send_json(dict(event="MEDIA_START", channel_id="media-1", connection_id="id",
                              format="ulaw", optimal_frame_size=160, ptime=20))
        socket.send_bytes(b"\x01" * 160)
        assert socket.receive_bytes() == b"\x02" * 160
        assert socket.receive_json()["command"] == "MARK_MEDIA"
    assert received == [b"\x01" * 160]
    control.finish.assert_awaited_once_with(context)


@pytest.mark.asyncio
@pytest.mark.parametrize("termination", ["disconnect", "replacement"])
async def test_real_ari_event_websocket_auth_and_disconnect_cleanup(controller, monkeypatch, termination) -> None:
    from websockets.asyncio.server import serve

    external_created, cleaned = asyncio.Event(), asyncio.Event()
    received = []
    original_request, original_finish = controller.control.request, controller.finish

    async def request(method, path, **kwargs):
        await original_request(method, path, **kwargs)
        if path == "channels/externalMedia":
            external_created.set()

    async def finish(context):
        await original_finish(context)
        if not controller.calls:
            cleaned.set()

    async def peer(socket):
        received.append((socket.request.path, socket.request.headers["Authorization"]))
        await socket.send(json.dumps(inbound()))
        await external_created.wait()
        if termination == "replacement":
            await socket.send(json.dumps({"type": "ApplicationReplaced"}))
            await socket.wait_closed()
        else:
            await socket.close()

    monkeypatch.setattr(controller.control, "request", request)
    monkeypatch.setattr(controller, "finish", finish)
    async with serve(peer, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        controller._event_url = f"ws://127.0.0.1:{port}/ari/events?app=therfour"
        await controller.start()
        await asyncio.wait_for(cleaned.wait(), 2)
        assert not controller.calls
        assert received == [("/ari/events?app=therfour", controller._event_headers["Authorization"])]
        await controller.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 409, 500])
async def test_ari_errors_not_hidden_or_leaked(status: int) -> None:
    from app.services.asterisk_ari import AsteriskCallControl

    async with httpx.AsyncClient(base_url="http://localhost/ari/", transport=httpx.MockTransport(
        lambda request: httpx.Response(status, text="SECRET peer response")
    )) as client:
        control = AsteriskCallControl(client)
        with pytest.raises(AsteriskARIError, match=f"HTTP {status}") as raised:
            await control.request("DELETE", "channels/caller", missing_ok=True)
        assert "SECRET" not in str(raised.value)


@pytest.mark.asyncio
async def test_ari_delete_missing_is_idempotent() -> None:
    from app.services.asterisk_ari import AsteriskCallControl

    async with httpx.AsyncClient(base_url="http://localhost/ari/", transport=httpx.MockTransport(
        lambda request: httpx.Response(404)
    )) as client:
        await AsteriskCallControl(client).hangup(AsteriskSessionContext("gone", "gone", "gone"))


@pytest.mark.asyncio
async def test_application_lifespan_starts_and_stops_ari(monkeypatch) -> None:
    import importlib
    from fastapi import FastAPI

    main = importlib.import_module("app.main")
    monkeypatch.setattr(settings, "asterisk_enabled", True)
    monkeypatch.setattr(main, "configure_gpu", lambda config: None)
    monkeypatch.setattr(main, "initialize_tts", AsyncMock())
    monkeypatch.setattr(main, "ensure_model_loaded", AsyncMock())
    controller = SimpleNamespace(start=AsyncMock(), stop=AsyncMock())
    monkeypatch.setattr(main, "AsteriskARIController", lambda config: controller)
    application = FastAPI()
    async with main.lifespan(application):
        assert application.state.asterisk is controller
        controller.start.assert_awaited_once()
    controller.stop.assert_awaited_once()