"""Opt-in, single-worker Twilio sandbox boundary; no network activity here.

Signatures use Twilio's form algorithm against the exact configured external
HTTPS URL (also for the HTTP WebSocket upgrade), with no proxy-header trust.
In-memory grants deliberately reserve a call slot (default one, see
``telephony_max_concurrent_calls``) for their full lifetime, including
transfers/disconnects. They are NOT a distributed/host workload lock.
"""

from __future__ import annotations

import base64
import binascii
import hmac
import json
import math
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import NoReturn
from urllib.parse import parse_qsl
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

from fastapi import HTTPException
from starlette.datastructures import FormData
from starlette.websockets import WebSocketDisconnect
from twilio.request_validator import RequestValidator

from app.core.config import settings

_E164 = re.compile(r"\+[1-9][0-9]{6,14}\Z")
_CALL_SID = re.compile(r"CA[0-9a-fA-F]{32}\Z")
_STREAM_SID = re.compile(r"MZ[0-9a-fA-F]{32}\Z")


def deny(status: int = 403) -> NoReturn:
    # Never include identities, signatures, credentials, or provider exceptions.
    raise HTTPException(status_code=status, detail="Telephony sandbox request denied")


def _numbers(value: str) -> set[str]:
    return {part.strip() for part in value.split(",") if _E164.fullmatch(part.strip())}


def public_url(path: str, *, websocket: bool = False) -> str:
    origin = settings.telephony_public_origin
    if not origin:
        deny(503)
    # Also validate here: tests/operators can mutate the shared Settings object.
    try:
        settings.validate_telephony_origin(origin)
    except ValueError:
        deny(503)
    return ("wss" + origin[5:] if websocket else origin) + path


def limit_source(connection) -> None:
    # No proxy-header trust: behind a tunnel this is the tunnel peer, i.e. a shared cap.
    client = connection.client
    admission.rate_limit(client.host if client else "unknown")


def verify_signature(connection, params=None) -> None:
    if not settings.twilio_account_sid or not settings.twilio_auth_token:
        deny(503)
    # Only route paths are used; raw query preserves order/escaping exactly.
    path = connection.scope["path"]
    if path not in {"/calls/inbound", "/calls/transfer-completed", "/calls/stream"}:
        deny()
    query = connection.scope.get("query_string", b"")
    try:
        suffix = "?" + query.decode("ascii") if query else ""
    except UnicodeDecodeError:
        deny()
    raw_path = connection.scope.get("raw_path", path.encode("ascii"))
    if raw_path != path.encode("ascii") or connection.scope.get("root_path", ""):
        deny()
    # Twilio signs the Media Streams upgrade with the exact wss:// Stream URL
    # (verified against a live call, 2026-12-10); webhooks use the https:// URL.
    is_ws = connection.scope.get("type") == "websocket"
    url = public_url(path, websocket=is_ws) + suffix
    signature = connection.headers.get("x-twilio-signature", "")
    if len(signature) != 28 or not signature.isascii():
        deny()
    # SDK validate() intentionally tolerates added/removed ports. Sandbox uses
    # compute_signature() + constant-time equality to require the exact URL.
    expected = RequestValidator(settings.twilio_auth_token).compute_signature(url, params or {})
    if not hmac.compare_digest(expected, signature):
        deny()


async def authenticated_form(request) -> FormData:
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/x-www-form-urlencoded":
        deny(415)
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > settings.telephony_max_body_bytes:
            deny(413)
    try:
        pairs = parse_qsl(body.decode("utf-8", errors="strict"), keep_blank_values=True,
                          encoding="utf-8", errors="strict", max_num_fields=100)
    except (UnicodeError, ValueError):
        deny(400)
    form = FormData(pairs)
    verify_signature(request, form)
    # Ambiguous identity fields must never select a different value downstream.
    for key in ("AccountSid", "CallSid", "From"):
        if len(form.getlist(key)) != 1:
            deny()
    if form.get("AccountSid") != settings.twilio_account_sid:
        deny()
    caller = str(form.get("From", ""))
    if settings.telephony_allow_any_caller:
        if not _E164.fullmatch(caller):
            deny()
    elif caller not in _numbers(settings.telephony_approved_callers):
        deny()
    if not _CALL_SID.fullmatch(str(form.get("CallSid", ""))):
        deny()
    return form


@dataclass
class CallGrant:
    call_sid: str
    caller: str = field(repr=False)
    deadline: float
    token: str = field(default_factory=lambda: secrets.token_urlsafe(32), repr=False)
    stream_sid: str = ""
    attached: bool = False
    reopen_pending: bool = False


class Admission:
    """Up to ``telephony_max_concurrent_calls`` active/pending calls per worker.

    No await between check and mutation. Each call has its own grant, token,
    deadline and replay record, so concurrency never relaxes per-call checks.
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        # CallSid -> grant, in admission order.
        self.grants: dict[str, CallGrant] = {}
        # Bounded replay protection for this process lifetime. When full, refuse
        # new calls rather than evicting old identities and enabling replays.
        self.seen_calls: set[str] = set()
        # source -> (tokens, last_seen monotonic); bounded, never evicts active limits.
        self.buckets: dict[str, tuple[float, float]] = {}

    def rate_limit(self, source: str) -> None:
        """Token bucket per source; runs before any body read or signature work."""
        now = time.monotonic()
        burst = float(settings.telephony_rate_burst)
        refill = settings.telephony_rate_per_minute / 60
        with self.lock:
            tokens, last = self.buckets.get(source, (burst, now))
            tokens = min(burst, tokens + (now - last) * refill)
            if source not in self.buckets and len(self.buckets) >= 1024:
                self.buckets = {key: (t, seen) for key, (t, seen) in self.buckets.items()
                                if t + (now - seen) * refill < burst}
                if len(self.buckets) >= 1024:
                    deny(429)
            if tokens < 1:
                self.buckets[source] = (tokens, now)
                deny(429)
            self.buckets[source] = (tokens - 1, now)

    @property
    def grant(self) -> CallGrant | None:
        """Most recently admitted grant (the only one when the cap is 1)."""
        with self.lock:
            return next(reversed(self.grants.values()), None)

    def _prune(self) -> None:
        now = time.monotonic()
        # A timed-out but still attached session keeps its slot until it detaches.
        for call_sid in [sid for sid, g in self.grants.items() if now >= g.deadline and not g.attached]:
            del self.grants[call_sid]

    def _current(self, call_sid: object) -> CallGrant | None:
        self._prune()
        grant = self.grants.get(call_sid) if isinstance(call_sid, str) else None
        if grant is not None and time.monotonic() >= grant.deadline:
            return None  # Never overlap a timed-out but not yet cancelled session.
        return grant

    def admit(self, form, *, callback: bool = False) -> CallGrant:
        with self.lock:
            grant = self._current(form["CallSid"])
            if callback:
                if (grant is None or grant.caller != form["From"] or grant.attached
                        or not grant.reopen_pending):
                    deny()
                grant.token = secrets.token_urlsafe(32)
                grant.reopen_pending = False
                grant.stream_sid = ""
                return grant
            if form["CallSid"] in self.grants:
                if grant is not None and grant.caller == form["From"] and not grant.stream_sid:
                    return grant  # Safe provider retry before start; no extra slot.
                deny(409)
            if len(self.grants) >= settings.telephony_max_concurrent_calls:
                deny(409)  # Includes expired sessions still cleaning up.
            if form["CallSid"] in self.seen_calls:
                deny(409)
            if len(self.seen_calls) >= 1024:
                deny(503)
            grant = CallGrant(str(form["CallSid"]), str(form["From"]),
                              time.monotonic() + settings.telephony_call_timeout_s)
            self.grants[grant.call_sid] = grant
            self.seen_calls.add(grant.call_sid)
            return grant

    def claim(self, message: dict) -> CallGrant:
        with self.lock:
            start = message.get("start")
            if not isinstance(start, dict):
                deny()
            grant = self._current(start.get("callSid"))
            params = start.get("customParameters")
            stream_sid = start.get("streamSid", "")
            if (grant is None or grant.attached or grant.stream_sid
                    or start.get("accountSid") != settings.twilio_account_sid
                    or start.get("callSid") != grant.call_sid
                    or not isinstance(stream_sid, str) or not _STREAM_SID.fullmatch(stream_sid)
                    or message.get("streamSid") != stream_sid
                    or not isinstance(params, dict)
                    or not isinstance(params.get("admission"), str)
                    or not hmac.compare_digest(params["admission"].encode(), grant.token.encode())
                    or start.get("mediaFormat") != {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}
                    or "callSid" in message):
                deny()
            grant.stream_sid = stream_sid
            grant.attached = True
            return grant

    def owned(self, call_sid: str) -> CallGrant:
        with self.lock:
            grant = self._current(call_sid)
            if grant is None or not grant.attached:
                raise ValueError("Sandbox call ownership required")
            return grant

    def detach(self, grant: CallGrant) -> None:
        with self.lock:
            grant.attached = False


admission = Admission()


def stream_twiml(grant: CallGrant, opener: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?><Response>'
        f'<Say>{escape(opener)}</Say><Connect><Stream url="{escape(public_url("/calls/stream", websocket=True))}">'
        f'<Parameter name="admission" value="{grant.token}"/>'
        '</Stream></Connect><Hangup/></Response>'
    )


async def receive_message(websocket) -> dict:
    raw = await websocket.receive()
    if raw["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(raw.get("code", 1000))
    text = raw.get("text")
    if not isinstance(text, str) or len(text.encode("utf-8")) > settings.telephony_max_frame_bytes:
        deny()
    try:
        message = json.loads(text)
    except (ValueError, RecursionError):
        deny()
    if not isinstance(message, dict):
        deny()
    return message


async def admit_stream(websocket) -> tuple[CallGrant, dict]:
    message = await receive_message(websocket)
    if message.get("event") == "connected":
        message = await receive_message(websocket)
    if message.get("event") != "start":
        deny()
    return admission.claim(message), message


class BoundedStream:
    """Validate every frame before the existing pipeline sees it; no input queue."""

    def __init__(self, websocket, grant: CallGrant, start: dict) -> None:
        self.websocket = websocket
        self.grant = grant
        self.start = start
        self.audio_bytes = 0

    async def iter_text(self):
        yield json.dumps(self.start)
        while True:
            message = await receive_message(self.websocket)
            event = message.get("event")
            if event not in {"media", "mark", "stop"} or message.get("streamSid") != self.grant.stream_sid:
                deny()
            if "callSid" in message or "start" in message:
                deny()
            if event == "media":
                media = message.get("media")
                if not isinstance(media, dict) or not isinstance(media.get("payload"), str):
                    deny()
                try:
                    audio = base64.b64decode(media["payload"], validate=True)
                except (ValueError, binascii.Error):
                    deny()
                self.audio_bytes += len(audio)
                if (not audio or len(audio) > settings.telephony_max_audio_bytes
                        or self.audio_bytes > 8000 * settings.telephony_call_timeout_s):
                    deny()
            yield json.dumps(message)
            if event == "stop":
                return

    async def send_text(self, message: str) -> None:
        await self.websocket.send_text(message)

    async def close(self, code: int = 1000) -> None:
        await self.websocket.close(code=code)


def validate_destination(target_kind: str, target: str) -> None:
    if not settings.telephony_sandbox_enabled:
        return
    # No SIP, short codes, decorated/normalized numbers, or emergency shortcuts.
    if (target_kind != "number" or not _E164.fullmatch(target)
            or target in {"+1911", "+1988"}
            or target not in _numbers(settings.telephony_outbound_allowlist)):
        raise ValueError("Sandbox destination denied")


def validate_call_update(call_sid: str, twiml: str) -> tuple[CallGrant, str, bool]:
    """Final mutation guard: validate arbitrary TwiML, not just builder output."""
    grant = admission.owned(call_sid)
    if len(twiml.encode()) > 8192 or "<!" in twiml:
        raise ValueError("Sandbox call control denied")
    try:
        root = ET.fromstring(twiml)
    except ET.ParseError:
        raise ValueError("Sandbox call control denied") from None
    if root.tag != "Response" or root.attrib or len(root) > 3 or not len(root):
        raise ValueError("Sandbox call control denied")
    reopen = False
    dials = 0
    for child in root:
        if child.tag in {"Say", "Hangup"} and not child.attrib and not len(child):
            continue
        if child.tag != "Dial" or len(child) or dials:
            raise ValueError("Sandbox call control denied")
        dials += 1
        validate_destination("number", child.text or "")
        if set(child.attrib) - {"action", "method", "timeLimit", "timeout"}:
            raise ValueError("Sandbox call control denied")
        if "action" in child.attrib:
            if child.attrib["action"] != public_url("/calls/transfer-completed"):
                raise ValueError("Sandbox callback denied")
            reopen = True
        if child.get("method", "POST") != "POST":
            raise ValueError("Sandbox callback denied")
        remaining = max(1, math.floor(grant.deadline - time.monotonic()))
        child.set("timeLimit", str(remaining))
        child.set("timeout", str(min(remaining, 30)))
    if not dials and not any(child.tag == "Hangup" for child in root):
        raise ValueError("Sandbox call control denied")
    # Ensure no destination hangup drops into an unintended provider fallback.
    if dials:
        ET.SubElement(root, "Hangup")
    return grant, ET.tostring(root, encoding="unicode"), reopen