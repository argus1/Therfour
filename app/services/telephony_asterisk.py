"""Native chan_websocket JSON controls and bounded raw ulaw media.

Requires Asterisk 22.8+ (22 LTS) with f(json). ARI ownership/lifecycle is
implemented separately in asterisk_ari; this socket carries media, not ARI events.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from uuid import uuid4

from starlette.websockets import WebSocket, WebSocketDisconnect


class AsteriskProtocolError(ValueError):
    """Invalid or unsupported peer media protocol."""


@dataclass
class AsteriskSessionContext:
    """Owned caller, mixing bridge and distinct external-media channel IDs."""

    channel_id: str
    bridge_id: str = ""
    external_media_id: str = ""
    transferred: bool = False


class AsteriskExternalMediaTransport:
    """One receiver and concurrent bounded writers for a per-call media socket."""

    def __init__(
        self, websocket: WebSocket, *, sample_rate_hz: int = 8000,
        codec: str = "ulaw", max_frame_bytes: int = 6400,
        flow_timeout_s: float = 30,
    ) -> None:
        if sample_rate_hz != 8000 or codec not in {"ulaw", "mulaw"}:
            raise ValueError("Only ulaw/8000 Hz is supported")
        if not 160 <= max_frame_bytes <= 65500 or flow_timeout_s <= 0:
            raise ValueError("Invalid media bounds")
        self._websocket = websocket
        self.sample_rate_hz = sample_rate_hz
        self.codec = "ulaw"
        self.max_frame_bytes = max_frame_bytes
        self.flow_timeout_s = flow_timeout_s
        self.channel_id = ""
        self.connection_id = ""
        self._writable = asyncio.Event()
        self._writable.set()
        self._send_lock = asyncio.Lock()
        self._closed = False
        self._marks: dict[str, asyncio.Event] = {}
        self._last_mark: asyncio.Event | None = None

    async def _receive(self) -> dict:
        message = await self._websocket.receive()
        if message["type"] == "websocket.disconnect":
            self.close()
            raise WebSocketDisconnect(message.get("code", 1000))
        data = message.get("bytes")
        text = message.get("text")
        if data is not None:
            if not data or len(data) > self.max_frame_bytes:
                raise AsteriskProtocolError("Invalid media frame size")
        elif text is None or len(text.encode("utf-8")) > self.max_frame_bytes:
            raise AsteriskProtocolError("Invalid control frame size")
        return message

    @staticmethod
    def _control(text: str) -> dict:
        try:
            control = json.loads(text)
        except (ValueError, TypeError) as exc:
            raise AsteriskProtocolError("Expected JSON control; configure f(json)") from exc
        if not isinstance(control, dict) or not isinstance(control.get("event"), str):
            raise AsteriskProtocolError("Expected a JSON event object")
        return control

    async def start(self) -> None:
        """Require MEDIA_START before media; bind the actual media channel ID."""
        if self.channel_id:
            raise AsteriskProtocolError("Duplicate MEDIA_START")
        message = await self._receive()
        control = self._control(message.get("text", ""))
        if (
            control["event"] != "MEDIA_START"
            or control.get("format") != "ulaw"
            or control.get("optimal_frame_size") != 160
            or control.get("ptime") != 20
            or not isinstance(control.get("channel_id"), str)
            or not control["channel_id"]
            or len(control["channel_id"]) > 256
            or not isinstance(control.get("connection_id"), str)
            or not control["connection_id"]
        ):
            raise AsteriskProtocolError("Expected ulaw/8000 Hz, 160-byte/20 ms MEDIA_START")
        self.channel_id = control["channel_id"]
        self.connection_id = control["connection_id"]

    async def receive_audio_frame(self) -> bytes:
        """Pump control events while returning only binary audio to inference."""
        if not self.channel_id:
            await self.start()
        while True:
            message = await self._receive()
            if message.get("bytes") is not None:
                return message["bytes"]
            control = self._control(message["text"])
            event = control["event"]
            if control.get("channel_id", self.channel_id) != self.channel_id:
                raise AsteriskProtocolError("Control channel mismatch")
            if event == "MEDIA_START":
                raise AsteriskProtocolError("Duplicate MEDIA_START")
            if event == "MEDIA_XOFF":
                self._writable.clear()
            elif event == "MEDIA_XON":
                self._writable.set()
            elif event == "MEDIA_MARK_PROCESSED":
                correlation_id = control.get("correlation_id")
                if not isinstance(correlation_id, str):
                    raise AsteriskProtocolError("Invalid media mark correlation ID")
                mark = self._marks.pop(correlation_id, None)
                if mark is not None:
                    mark.set()
            # DTMF/STATUS/QUEUE_DRAINED and future events are not audio.

    async def command(self, name: str, **parameters: str) -> None:
        if self._closed:
            raise WebSocketDisconnect(1000)
        async with self._send_lock:
            await asyncio.wait_for(self._websocket.send_text(json.dumps(
                {"command": name, **parameters}
            )), self.flow_timeout_s)

    async def send_audio_frame(self, frame: bytes) -> None:
        """Send whole 20 ms frames, padding a final partial frame with ulaw silence."""
        if not self.channel_id:
            raise AsteriskProtocolError("Media has not started")
        if not frame or len(frame) > self.max_frame_bytes:
            raise AsteriskProtocolError("Invalid outbound media frame size")
        frame += b"\xff" * (-len(frame) % 160)
        if len(frame) > self.max_frame_bytes:
            raise AsteriskProtocolError("Padded media exceeds frame bound")
        async with asyncio.timeout(self.flow_timeout_s):
            while True:
                await self._writable.wait()
                async with self._send_lock:
                    if self._closed:
                        raise WebSocketDisconnect(1000)
                    if self._writable.is_set():
                        await self._websocket.send_bytes(frame)
                        break
        # Yield so the receiver can process XOFF even on fast local sockets.
        await asyncio.sleep(0)

    async def mark_outbound(self) -> None:
        if len(self._marks) >= 128:
            raise AsteriskProtocolError("Too many unacknowledged media marks")
        identifier = str(uuid4())
        mark = asyncio.Event()
        self._marks[identifier] = self._last_mark = mark
        await self.command("MARK_MEDIA", correlation_id=identifier)

    async def wait_playback(self) -> None:
        if self._last_mark is not None:
            await asyncio.wait_for(self._last_mark.wait(), self.flow_timeout_s)
        if self._closed:
            raise WebSocketDisconnect(1000)

    async def clear_outbound(self) -> None:
        # FLUSH is a control command, so must not wait behind XOFF.
        await self.command("FLUSH_MEDIA")
        self._release_marks()
        self._writable.set()

    def _release_marks(self) -> None:
        for mark in self._marks.values():
            mark.set()
        self._marks.clear()

    def close(self) -> None:
        self._closed = True
        self._release_marks()
        self._writable.set()


def build_asterisk_dialplan(
    *, ws_host: str, ws_path: str = "/calls/asterisk/stream",
    context_name: str = "therfour-inbound", extension: str = "7000",
    app_name: str = "therfour",
) -> str:
    """Generate valid Stasis dialplan, not a fictional ExternalMedia application.

    The application creates the mixing bridge and ExternalMedia via ARI. The
    media URL is configured separately in websocket_client.conf (never Host input).
    """
    for value in (context_name, extension, app_name):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
            raise ValueError("Invalid dialplan identifier")
    # ws_host is retained for compatibility but cannot inject dialplan lines.
    if not re.fullmatch(r"[A-Za-z0-9.:[\]-]+", ws_host) or ws_path != "/calls/asterisk/stream":
        raise ValueError("Invalid media endpoint")
    return "\n".join([
        "; Asterisk 22 LTS >=22.8; private authenticated PJSIP peers only.",
        f"; websocket_client.conf: uri=wss://{ws_host}{ws_path}",
        "; type=websocket_client, connection_type=per_call_config, protocols=media",
        "; Set media username/password separately; require valid TLS certificates.",
        f"[{context_name}]",
        f"exten => {extension},1,NoOp(Therfour private sandbox)",
        " same => n,Set(GROUP(therfour)=sandbox)",
        " same => n,GotoIf($[${GROUP_COUNT(sandbox@therfour)}>1]?busy)",
        " same => n,Set(TIMEOUT(absolute)=300)",
        f" same => n,Stasis({app_name},inbound)",
        " same => n,Hangup()",
        " same => n(busy),Hangup(17)",
        "", "[therfour-transfer]",
        "; Add only explicit private test extensions, no includes or PSTN patterns.",
        "exten => _X.,1,Hangup(21)", "",
    ])


# Import compatibility for earlier integrations. These now run real code.
AsteriskExternalMediaTransportStub = AsteriskExternalMediaTransport
build_asterisk_dialplan_stub = build_asterisk_dialplan


def __getattr__(name: str):
    # Lazy import avoids the ARI -> media-context import cycle.
    if name in {"AsteriskCallControl", "AsteriskCallControlStub"}:
        from app.services.asterisk_ari import AsteriskCallControl
        return AsteriskCallControl
    raise AttributeError(name)
