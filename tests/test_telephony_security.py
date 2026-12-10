"""CPU-only sandbox protocol tests: synthetic signatures, no provider/model calls."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import time
from urllib.parse import urlencode
from xml.etree import ElementTree as ET

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.datastructures import FormData
from starlette.websockets import WebSocketDisconnect

from app.api.routes import calls
from app.core.config import Settings, settings
from app.services import telephony, telephony_security as security

ORIGIN = "https://voice.example.test"
ACCOUNT = "AC" + "a" * 32
CALL = "CA" + "b" * 32
STREAM = "MZ" + "c" * 32
CALLER = "+12025550101"
TARGET = "+12025550102"
TOKEN = "synthetic-test-auth-token-not-a-credential"


def signature(url, params=None):
    """Independent implementation; do not mock authentication or SDK signing."""
    data = url
    params = params or {}
    for key in sorted(set(params)):
        values = params.getlist(key) if isinstance(params, FormData) else [params[key]]
        for value in sorted(set(values)):
            data += key + value
    return base64.b64encode(hmac.new(TOKEN.encode(), data.encode(), hashlib.sha1).digest()).decode()


def form(**changes):
    return {"AccountSid": ACCOUNT, "CallSid": CALL, "From": CALLER, **changes}


def post(client, path="/calls/inbound", params=None, *, signed_path=None, headers=None):
    params = form() if params is None else params
    return client.post(path, content=urlencode(params, doseq=True), headers={
        "content-type": "application/x-www-form-urlencoded",
        "x-twilio-signature": signature(ORIGIN + (signed_path or path), params),
        **(headers or {}),
    })


def start(token, **changes):
    return {"event": "start", "streamSid": STREAM, "start": {
        "accountSid": ACCOUNT, "callSid": CALL, "streamSid": STREAM,
        "customParameters": {"admission": token},
        "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1},
        **changes,
    }}


def media(payload=None, **changes):
    return {"event": "media", "streamSid": STREAM,
            "media": {"payload": payload or base64.b64encode(b"\xff" * 160).decode()}, **changes}


@pytest.fixture
def sandbox(monkeypatch):
    values = {
        "telephony_sandbox_enabled": True, "telephony_public_origin": ORIGIN,
        "twilio_account_sid": ACCOUNT, "twilio_auth_token": TOKEN,
        "telephony_approved_callers": CALLER, "telephony_outbound_allowlist": TARGET,
        "telephony_call_timeout_s": 300, "telephony_start_timeout_s": 10,
        "telephony_max_frame_bytes": 16384, "telephony_max_audio_bytes": 6400,
        "telephony_max_body_bytes": 16384,
        # Generous so multi-step protocol tests are not throttled; limiter tests override.
        "telephony_rate_per_minute": 60, "telephony_rate_burst": 10,
        "transfer_services_enabled": False, "transfer_allow_custom_targets": True,
        "transfer_allowed_numbers": TARGET,
    }
    for key, value in values.items():
        monkeypatch.setattr(settings, key, value)
    monkeypatch.setattr(security, "admission", security.Admission())
    sessions = []

    class FakeSession:
        def __init__(self, websocket):
            self.websocket = websocket
            self.messages = []
            self.closed = False
            sessions.append(self)

        async def handle(self):
            async for raw in self.websocket.iter_text():
                self.messages.append(json.loads(raw))
                await self.websocket.send_text("validated")

        async def aclose(self):
            self.closed = True

    monkeypatch.setattr(calls, "CallSession", FakeSession)

    def forbidden(*args, **kwargs):
        raise AssertionError("No provider call permitted in synthetic protocol tests")

    monkeypatch.setattr("twilio.rest.Client", forbidden)
    app = FastAPI()
    app.include_router(calls.router)
    with TestClient(app) as client:
        yield client, sessions


def admit(client):
    response = post(client)
    assert response.status_code == 200
    return ET.fromstring(response.text).find("./Connect/Stream/Parameter").get("value")


def ws_headers(path="/calls/stream"):
    # Twilio signs the upgrade request with the wss:// Stream URL (live-verified).
    return {"x-twilio-signature": signature("wss" + ORIGIN[5:] + path)}


def test_sandbox_defaults_and_bounds():
    config = Settings(_env_file=None)
    assert not config.telephony_sandbox_enabled
    assert config.telephony_public_origin == ""
    assert config.telephony_call_timeout_s == 300
    for key, value in [("telephony_call_timeout_s", 301), ("telephony_max_frame_bytes", 100000)]:
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **{key: value})


@pytest.mark.parametrize("origin", ["http://voice.test", "wss://voice.test", "https://voice.test/",
                                     "https://u:p@voice.test", "https://voice.test?a=b",
                                     "https://voice.test/#x", "https://voice.test:99999"])
def test_origin_rejects_ambiguous_urls(origin):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, telephony_public_origin=origin)


def test_signed_inbound_uses_fixed_origin_and_test_opener(sandbox, monkeypatch):
    client, sessions = sandbox
    monkeypatch.setattr(settings, "telephony_test_opener", "Synthetic <test> & only")
    response = post(client, headers={"host": "attacker.test", "x-forwarded-host": "evil.test",
                                     "x-forwarded-proto": "http"})
    assert response.status_code == 200
    root = ET.fromstring(response.text)
    assert root.find("./Connect/Stream").get("url") == "wss://voice.example.test/calls/stream"
    assert root.find("Say").text == "Synthetic <test> & only"
    assert root[-1].tag == "Hangup"
    assert not sessions


@pytest.mark.parametrize("path", ["/calls/inbound", "/calls/transfer-completed"])
@pytest.mark.parametrize("bad_signature", ["", "bogus", "x" * 27 + "=", "é" * 28])
def test_invalid_post_auth_has_no_admission(sandbox, path, bad_signature):
    client, sessions = sandbox
    # HTTP headers cannot carry Unicode; direct verifier covers it separately.
    if not bad_signature.isascii():
        class Connection:
            scope = {"path": path}
            headers = {"x-twilio-signature": bad_signature}
        with pytest.raises(HTTPException):
            security.verify_signature(Connection(), form())
    else:
        assert post(client, path, headers={"x-twilio-signature": bad_signature}).status_code == 403
    assert security.admission.grant is None
    assert not sessions


@pytest.mark.parametrize("change", [{"From": "+12025550999"}, {"From": "anonymous"},
                                   {"AccountSid": "AC" + "d" * 32}, {"CallSid": "CA-invalid"}])
def test_signed_but_unapproved_identity_rejected(sandbox, change):
    client, sessions = sandbox
    assert post(client, params=form(**change)).status_code == 403
    assert security.admission.grant is None
    assert not sessions


def test_allow_any_caller_is_opt_in_and_still_requires_e164(sandbox, monkeypatch):
    client, _ = sandbox
    assert not Settings(_env_file=None).telephony_allow_any_caller
    monkeypatch.setattr(settings, "telephony_allow_any_caller", True)
    assert post(client, params=form(From="+12025550999")).status_code == 200
    security.admission.grants.clear()
    for bad in ("anonymous", "", "+0123"):
        assert post(client, params=form(From=bad)).status_code == 403
    assert post(client, params=form(AccountSid="AC" + "d" * 32)).status_code == 403


@pytest.mark.parametrize("changed", ["/calls/inbound?x=2", "/calls/inbound?x=%31", "/calls/%69nbound?x=1"])
def test_query_and_raw_path_tampering_rejected(sandbox, changed):
    client, _ = sandbox
    assert post(client, changed, signed_path="/calls/inbound?x=1").status_code == 403


def test_body_tampering_rejected(sandbox):
    client, _ = sandbox
    original = form()
    changed = form(From="+12025550999")
    assert post(client, params=changed, headers={
        "x-twilio-signature": signature(ORIGIN + "/calls/inbound", original),
    }).status_code == 403


def test_signed_query_and_additional_form_fields_preserved(sandbox):
    client, _ = sandbox
    assert post(client, "/calls/inbound?x=%2F&y=1", params=form(FutureTwilioField="  a & b  ")).status_code == 200


def test_duplicate_identity_rejected_even_with_valid_signature(sandbox):
    client, _ = sandbox
    params = FormData([*form().items(), ("From", "+12025550999")])
    response = client.post("/calls/inbound", content=urlencode(params.multi_items()), headers={
        "content-type": "application/x-www-form-urlencoded",
        "x-twilio-signature": signature(ORIGIN + "/calls/inbound", params),
    })
    assert response.status_code == 403


@pytest.mark.parametrize("setting", ["twilio_auth_token", "twilio_account_sid", "telephony_public_origin"])
def test_missing_configuration_fails_closed(sandbox, monkeypatch, setting):
    client, _ = sandbox
    monkeypatch.setattr(settings, setting, "")
    assert post(client).status_code == 503
    assert security.admission.grant is None


def test_content_type_and_body_bound(sandbox):
    client, _ = sandbox
    assert client.post("/calls/inbound", json=form()).status_code == 415
    assert post(client, params=form(Extra="x" * 17000)).status_code == 413
    assert security.admission.grant is None


def test_one_call_cap_and_safe_webhook_retry(sandbox):
    client, _ = sandbox
    first = admit(client)
    assert admit(client) == first
    assert post(client, params=form(CallSid="CA" + "d" * 32)).status_code == 409


@pytest.fixture
def limited(sandbox, monkeypatch):
    monkeypatch.setattr(settings, "telephony_rate_per_minute", 10)
    monkeypatch.setattr(settings, "telephony_rate_burst", 5)
    return sandbox


def test_rate_limit_burst_then_refill_before_authentication(limited, monkeypatch):
    client, _ = limited
    clock = [1000.0]
    monkeypatch.setattr(security.time, "monotonic", lambda: clock[0])
    unsigned = {"content-type": "application/x-www-form-urlencoded"}
    statuses = [client.post("/calls/inbound", content="", headers=unsigned).status_code for _ in range(7)]
    # Burst of 5 reaches signature checking (403); the rest are limited before it.
    assert statuses == [403] * 5 + [429] * 2
    clock[0] += 6  # 10/minute refills one token every 6 seconds.
    assert client.post("/calls/inbound", content="", headers=unsigned).status_code == 403
    assert client.post("/calls/inbound", content="", headers=unsigned).status_code == 429


def test_rate_limit_is_per_source_and_bounded(limited):
    for _ in range(5):
        security.admission.rate_limit("203.0.113.1")
    with pytest.raises(HTTPException) as exc:
        security.admission.rate_limit("203.0.113.1")
    assert exc.value.status_code == 429
    security.admission.rate_limit("203.0.113.2")  # Another source is unaffected.
    for index in range(1022):
        security.admission.rate_limit(f"198.51.100.{index}")
    with pytest.raises(HTTPException) as exc:  # Table full of limited/active sources: fail closed.
        security.admission.rate_limit("192.0.2.1")
    assert exc.value.status_code == 429
    assert len(security.admission.buckets) <= 1024


def test_rate_limited_upgrade_rejected_before_session(limited):
    client, sessions = limited
    for _ in range(5):
        security.admission.rate_limit("testclient")
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/calls/stream", headers=ws_headers()):
            pytest.fail("Rate-limited upgrade accepted")
    assert not sessions


@pytest.mark.parametrize("bad_url", ["http://voice.example.test/calls/inbound",
                                     ORIGIN + ":443/calls/inbound", "https://attacker.test/calls/inbound"])
def test_signature_requires_exact_origin_and_port(sandbox, bad_url):
    client, _ = sandbox
    assert post(client, headers={"x-twilio-signature": signature(bad_url, form()),
                                 "x-forwarded-host": "attacker.test"}).status_code == 403


@pytest.mark.parametrize("path,headers", [("/calls/stream", {}), ("/calls/stream?x=2", ws_headers("/calls/stream?x=1")),
                                           ("/calls/stream", {"x-twilio-signature": "x" * 28}),
                                           # https-signed upgrade: Twilio signs the wss:// Stream URL.
                                           ("/calls/stream", {"x-twilio-signature": signature(ORIGIN + "/calls/stream")})])
def test_upgrade_rejected_before_session(sandbox, path, headers):
    client, sessions = sandbox
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(path, headers=headers):
            pytest.fail("Unauthenticated upgrade accepted")
    assert not sessions


@pytest.mark.parametrize("change", [None, {"accountSid": "AC" + "d" * 32},
                                   {"callSid": "CA" + "d" * 32}, {"streamSid": "MZbad"},
                                   {"customParameters": {}}, {"customParameters": {"admission": "forged"}},
                                   {"mediaFormat": {"encoding": "pcm"}}])
def test_start_ownership_before_session(sandbox, change):
    client, sessions = sandbox
    token = admit(client)
    message = start(token, **(change or {}))
    if change is None:
        message["callSid"] = "CA" + "d" * 32
    with client.websocket_connect("/calls/stream", headers=ws_headers()) as ws:
        ws.send_json(message)
        with pytest.raises(WebSocketDisconnect):
            ws.receive_text()
    assert not sessions
    assert not security.admission.grant.attached


def test_signed_upgrade_without_webhook_grant_rejected(sandbox):
    client, sessions = sandbox
    with client.websocket_connect("/calls/stream", headers=ws_headers()) as ws:
        ws.send_json(start("forged"))
        with pytest.raises(WebSocketDisconnect):
            ws.receive_text()
    assert not sessions


def test_valid_stream_and_duplicate_attachment_cleanup(sandbox):
    client, sessions = sandbox
    token = admit(client)
    with client.websocket_connect("/calls/stream", headers=ws_headers()) as ws:
        ws.send_json({"event": "connected"})
        ws.send_json(start(token))
        assert ws.receive_text() == "validated"
        with client.websocket_connect("/calls/stream", headers=ws_headers()) as second:
            second.send_json(start(token))
            with pytest.raises(WebSocketDisconnect):
                second.receive_text()
        assert len(sessions) == 1
        ws.send_json(media())
        assert ws.receive_text() == "validated"
        ws.send_json({"event": "stop", "streamSid": STREAM})
        assert ws.receive_text() == "validated"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_text()
    assert sessions[0].closed
    assert not security.admission.grant.attached
    # No unsigned restart/replay; reserve even during a transfer's socket gap.
    assert post(client).status_code == 409


@pytest.mark.parametrize("message", [[], {"event": "media"}, {"event": "start"},
                                      media("%%%"), media(streamSid="MZ" + "d" * 32),
                                      media(base64.b64encode(b"x" * 6401).decode()),
                                      media(callSid="CA" + "d" * 32)])
def test_bad_stream_frames_rejected_before_pipeline(sandbox, message):
    client, sessions = sandbox
    token = admit(client)
    with client.websocket_connect("/calls/stream", headers=ws_headers()) as ws:
        ws.send_json(start(token))
        assert ws.receive_text() == "validated"
        ws.send_json(message)
        with pytest.raises(WebSocketDisconnect):
            ws.receive_text()
    assert len(sessions[0].messages) == 1
    assert sessions[0].closed


@pytest.mark.parametrize("message", ["x" * 17000, "{invalid", b"binary", "[[]]"])
def test_bad_prestart_frames_never_create_session(sandbox, message):
    client, sessions = sandbox
    admit(client)
    with client.websocket_connect("/calls/stream", headers=ws_headers()) as ws:
        if isinstance(message, bytes):
            ws.send_bytes(message)
        else:
            ws.send_text(message)
        with pytest.raises(WebSocketDisconnect):
            ws.receive_text()
    assert not sessions


def test_call_deadline_closes_session_and_cancels(sandbox):
    client, sessions = sandbox
    token = admit(client)
    security.admission.grant.deadline = time.monotonic() + 0.05
    with client.websocket_connect("/calls/stream", headers=ws_headers()) as ws:
        ws.send_json(start(token))
        assert ws.receive_text() == "validated"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_text()
    assert sessions[0].closed
    assert not security.admission.grant.attached
    assert post(client, params=form(CallSid="CA" + "d" * 32)).status_code == 200


def test_signed_callback_requires_pending_owned_transfer(sandbox):
    client, sessions = sandbox
    assert post(client, "/calls/transfer-completed").status_code == 403
    old_token = admit(client)
    grant = security.admission.grant
    assert post(client, "/calls/transfer-completed").status_code == 403
    grant.reopen_pending = True
    grant.attached = True
    assert post(client, "/calls/transfer-completed").status_code == 403
    grant.attached = False
    assert post(client, "/calls/transfer-completed", params=form(CallSid="CA" + "d" * 32)).status_code == 403
    response = post(client, "/calls/transfer-completed")
    assert response.status_code == 200
    new_token = ET.fromstring(response.text).find("./Connect/Stream/Parameter").get("value")
    assert new_token != old_token
    assert not grant.reopen_pending
    assert post(client, "/calls/transfer-completed").status_code == 403
    assert not sessions


@pytest.mark.parametrize("kind,target", [("number", "911"), ("number", "988"), ("number", "+12025550999"),
                                        ("number", " +12025550102 "), ("number", "tel:+12025550102"),
                                        ("number", "+12025550102;911"), ("sip", "sip:test@example.test")])
def test_transfer_policy_before_emergency_shortcuts_and_custom_flags(sandbox, monkeypatch, kind, target):
    monkeypatch.setattr(settings, "telephony_outbound_allowlist", f"{TARGET},911,988,sip:test@example.test")
    with pytest.raises(ValueError, match="Sandbox"):
        telephony.build_transfer_twiml(kind, target, "Synthetic")
    if target.strip() == target:
        with pytest.raises(ValueError):
            telephony._validate_transfer_target(target, {})


def test_allowed_transfer_still_requires_legacy_policy(sandbox, monkeypatch):
    assert TARGET in telephony.build_transfer_twiml("number", TARGET, "Synthetic")
    monkeypatch.setattr(settings, "transfer_allow_custom_targets", False)
    with pytest.raises(ValueError):
        telephony.build_transfer_twiml("number", TARGET, "Synthetic")


def test_catalog_gates_voicemail_transfer_and_emergency_stays_denied(sandbox, monkeypatch, tmp_path):
    voicemail, other = "+13235550100", "+13235550199"
    catalog = tmp_path / "services.json"
    catalog.write_text(json.dumps({"version": 1, "services": [{
        "id": "office_voicemail", "name": "Office Voicemail", "description": "Leave a message",
        "target_kind": "number", "target": voicemail, "keywords": ["voicemail"]}]}))
    for key, value in {"transfer_services_enabled": True, "transfer_services_config_path": str(catalog),
                       "transfer_allowed_numbers": f"{voicemail},{other}",
                       "telephony_outbound_allowlist": f"{TARGET},{voicemail},{other}"}.items():
        monkeypatch.setattr(settings, key, value)
    assert voicemail in telephony.build_transfer_twiml("number", voicemail, "Synthetic")
    with pytest.raises(ValueError, match="catalog"):  # allowlisted but not in the catalog
        telephony.build_transfer_twiml("number", other, "Synthetic")
    for emergency in ("911", "988", "+1911"):
        with pytest.raises(ValueError, match="Sandbox"):
            telephony.build_transfer_twiml("number", emergency, "Synthetic")


def owned_grant():
    grant = security.admission.admit(form())
    security.admission.claim(start(grant.token))
    return grant


@pytest.mark.parametrize("xml", ["<Response><Dial>911</Dial></Response>",
    "<Response><Dial>988</Dial></Response>", "<Response><Dial>+12025550999</Dial></Response>",
    "<Response><Dial><Sip>sip:test@example.test</Sip></Dial></Response>",
    "<Response><Redirect>https://evil.test</Redirect></Response>",
    f'<Response><Dial action="https://evil.test">{TARGET}</Dial></Response>',
    f'<Response><Dial record="record-from-answer">{TARGET}</Dial></Response>',
    f'<Response><Dial><Number url="https://evil.test">{TARGET}</Number></Dial></Response>',
    '<!DOCTYPE Response [<!ENTITY x "911">]><Response><Dial>&x;</Dial></Response>',
    "not XML", "<Response/>", "<Response><Say>Only speech</Say></Response>"])
def test_final_provider_boundary_rejects_raw_twiml_bypasses(sandbox, xml):
    owned_grant()
    with pytest.raises(ValueError):
        telephony.twilio_transfer_call_update(CALL, xml)


def test_final_provider_boundary_requires_active_call_ownership(sandbox):
    xml = f"<Response><Dial>{TARGET}</Dial></Response>"
    with pytest.raises(ValueError, match="ownership"):
        telephony.twilio_transfer_call_update(CALL, xml)
    owned_grant()
    with pytest.raises(ValueError, match="ownership"):
        telephony.twilio_transfer_call_update("CA" + "d" * 32, xml)


def test_safe_provider_update_is_bounded_and_callback_owned(sandbox, monkeypatch):
    grant = owned_grant()
    updates = []

    class FakeClient:
        def __init__(self, account, token):
            assert account == ACCOUNT and token == TOKEN

        def calls(self, sid):
            assert sid == CALL
            return self

        def update(self, **kwargs):
            updates.append(kwargs)

    monkeypatch.setattr("twilio.rest.Client", FakeClient)
    xml = telephony.build_transfer_twiml("number", TARGET, "Synthetic",
                                        action_url=ORIGIN + "/calls/transfer-completed")
    telephony.twilio_transfer_call_update(CALL, xml)
    dial = ET.fromstring(updates[0]["twiml"]).find("Dial")
    assert dial.text == TARGET
    assert 1 <= int(dial.get("timeLimit")) <= 300
    assert 1 <= int(dial.get("timeout")) <= 30
    assert updates[0]["time_limit"] == 300
    assert grant.reopen_pending


def test_seen_call_replay_and_cache_exhaustion_fail_closed(sandbox):
    client, _ = sandbox
    admit(client)
    security.admission.grant.deadline = time.monotonic() - 1
    assert post(client).status_code == 409
    security.admission.seen_calls = {f"CA{n:032x}" for n in range(1024)}
    assert post(client, params=form(CallSid="CA" + "d" * 32)).status_code == 503


def test_provider_constructor_exception_is_redacted(sandbox, monkeypatch):
    owned_grant()

    def failed(*args, **kwargs):
        raise RuntimeError(f"Accidental credential leak: {TOKEN}")

    monkeypatch.setattr("twilio.rest.Client", failed)
    with pytest.raises(ValueError) as error:
        telephony.twilio_transfer_call_update(CALL, "<Response><Hangup/></Response>")
    assert TOKEN not in str(error.value)
    assert not security.admission.grant.reopen_pending


def test_harness_disabled_even_with_debug_and_live_update(sandbox, monkeypatch):
    client, _ = sandbox
    monkeypatch.setattr(settings, "debug", True)
    monkeypatch.setattr(settings, "transfer_harness_enabled", True)
    for target in ["911", "988", TARGET]:
        assert client.post("/calls/transfer/harness", json={"target_kind": "number", "target": target,
            "call_sid": CALL, "execute_live_update": True}).status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["911", "988", "+12025550999"])
async def test_session_directive_transfer_denied_without_provider(sandbox, target):
    # Construct only the fields needed for transfer; no TTS/VAD/model constructors.
    session = object.__new__(telephony.CallSession)
    session._call_sid = CALL
    transfer = telephony.TransferDirective("number", target, {})
    assert not await session._transfer_call(transfer, "Synthetic")


def test_no_credentials_or_signatures_in_rejection_logs(sandbox, caplog):
    client, _ = sandbox
    post(client, headers={"x-twilio-signature": "invalid"})
    with client.websocket_connect("/calls/stream", headers=ws_headers()) as ws:
        ws.send_json(start("invalid"))
        with pytest.raises(WebSocketDisconnect):
            ws.receive_text()
    assert TOKEN not in caplog.text
    assert CALLER not in caplog.text
    assert signature(ORIGIN + "/calls/stream") not in caplog.text


def test_missing_start_times_out_without_session(sandbox, monkeypatch):
    client, sessions = sandbox
    monkeypatch.setattr(settings, "telephony_start_timeout_s", 0.02)
    with client.websocket_connect("/calls/stream", headers=ws_headers()) as ws:
        with pytest.raises(WebSocketDisconnect):
            ws.receive_text()
    assert not sessions


@pytest.mark.asyncio
async def test_aggregate_audio_budget_is_bounded(sandbox, monkeypatch):
    grant = owned_grant()
    monkeypatch.setattr(settings, "telephony_call_timeout_s", 1)

    class Socket:
        async def receive(self):
            return {"type": "websocket.receive", "text": json.dumps(media())}

    bounded = security.BoundedStream(Socket(), grant, start(grant.token))
    bounded.audio_bytes = 8000
    iterator = bounded.iter_text()
    await anext(iterator)  # Already-admitted start.
    with pytest.raises(HTTPException):
        await anext(iterator)


def test_expired_attached_call_does_not_admit_overlapping_call(sandbox):
    client, _ = sandbox
    grant = owned_grant()
    grant.deadline = time.monotonic() - 1
    assert post(client, params=form(CallSid="CA" + "d" * 32)).status_code == 409


def test_disconnect_releases_attachment_and_joins_session(sandbox):
    client, sessions = sandbox
    token = admit(client)
    with client.websocket_connect("/calls/stream", headers=ws_headers()) as ws:
        ws.send_json(start(token))
        assert ws.receive_text() == "validated"
    assert sessions[0].closed
    assert not security.admission.grant.attached


@pytest.mark.asyncio
async def test_transfer_session_uses_fixed_callback_origin(sandbox, monkeypatch):
    owned_grant()
    monkeypatch.setattr(settings, "public_host", "untrusted-old-host.test")
    captured = []
    monkeypatch.setattr(telephony, "twilio_transfer_call_update", lambda sid, xml: captured.append(xml))
    session = object.__new__(telephony.CallSession)
    session._call_sid = CALL
    assert await session._transfer_call(telephony.TransferDirective("number", TARGET, {}),
                                        "Synthetic", enable_post_call_reopen=True)
    assert ET.fromstring(captured[0]).find("Dial").get("action") == ORIGIN + "/calls/transfer-completed"

def test_concurrent_call_cap_admits_n_distinct_calls(sandbox, monkeypatch):
    client, _ = sandbox
    monkeypatch.setattr(settings, "telephony_max_concurrent_calls", 3)
    sids = ["CA" + c * 32 for c in "123"]
    tokens = [ET.fromstring(post(client, params=form(CallSid=sid)).text)
              .find("./Connect/Stream/Parameter").get("value") for sid in sids]
    assert len(set(tokens)) == 3
    assert len(security.admission.grants) == 3
    # The cap is a hard bound, and a webhook retry still does not take a slot.
    assert post(client, params=form(CallSid="CA" + "4" * 32)).status_code == 409
    assert post(client, params=form(CallSid=sids[0])).status_code == 200
    assert len(security.admission.grants) == 3


def test_concurrent_calls_have_independent_tokens_and_ownership(sandbox, monkeypatch):
    client, sessions = sandbox
    monkeypatch.setattr(settings, "telephony_max_concurrent_calls", 2)
    sid_a, sid_b = "CA" + "1" * 32, "CA" + "2" * 32
    token_a = ET.fromstring(post(client, params=form(CallSid=sid_a)).text).find("./Connect/Stream/Parameter").get("value")
    token_b = ET.fromstring(post(client, params=form(CallSid=sid_b)).text).find("./Connect/Stream/Parameter").get("value")
    # A's token cannot claim B's call and vice versa.
    for sid, token in ((sid_a, token_b), (sid_b, token_a)):
        with client.websocket_connect("/calls/stream", headers=ws_headers()) as ws:
            ws.send_json(start(token, callSid=sid))
            with pytest.raises(WebSocketDisconnect):
                ws.receive_text()
    assert not sessions
    with client.websocket_connect("/calls/stream", headers=ws_headers()) as ws_a, \
            client.websocket_connect("/calls/stream", headers=ws_headers()) as ws_b:
        ws_a.send_json(start(token_a, callSid=sid_a))
        ws_b.send_json(start(token_b, callSid=sid_b))
        assert ws_a.receive_text() == "validated"
        assert ws_b.receive_text() == "validated"
        assert len(sessions) == 2
        assert security.admission.owned(sid_a).call_sid == sid_a
        assert security.admission.owned(sid_b).call_sid == sid_b
        with pytest.raises(ValueError):
            security.admission.owned("CA" + "3" * 32)


def test_expired_detached_call_frees_only_its_own_slot(sandbox, monkeypatch):
    client, _ = sandbox
    monkeypatch.setattr(settings, "telephony_max_concurrent_calls", 2)
    sid_a, sid_b = "CA" + "1" * 32, "CA" + "2" * 32
    post(client, params=form(CallSid=sid_a))
    post(client, params=form(CallSid=sid_b))
    assert post(client, params=form(CallSid="CA" + "3" * 32)).status_code == 409
    security.admission.grants[sid_a].deadline = time.monotonic() - 1
    assert post(client, params=form(CallSid="CA" + "3" * 32)).status_code == 200
    assert set(security.admission.grants) == {sid_b, "CA" + "3" * 32}
    # Replay protection is unchanged: the expired call id can never be re-admitted.
    security.admission.grants[sid_b].deadline = time.monotonic() - 1
    assert post(client, params=form(CallSid=sid_a)).status_code == 409


def test_concurrent_call_setting_is_bounded():
    assert Settings(_env_file=None).telephony_max_concurrent_calls == 1
    for value in (0, 9):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, telephony_max_concurrent_calls=value)
