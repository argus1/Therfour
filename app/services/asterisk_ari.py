"""Private, single-worker ARI application owning caller/bridge/media lifecycles."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import re
from dataclasses import dataclass, field
from urllib.parse import quote, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import httpx
from starlette.websockets import WebSocket
from websockets.asyncio.client import connect

from app.core.config import Settings
from app.services.telephony_asterisk import AsteriskSessionContext

logger = logging.getLogger(__name__)
_IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,64}")


class AsteriskARIError(RuntimeError):
    """Content-free failure: do not log URLs, peer bodies or credentials."""


class AsteriskCallControl:
    """ARI call control; only explicit mappings into an isolated dialplan context.

    Never redirect the external-media channel or construct a trunk endpoint from
    model text. The real caller must be in this application's Stasis ownership.
    """

    def __init__(
        self, client: httpx.AsyncClient, *, transfer_context: str = "therfour-transfer",
        transfer_targets: dict[str, str] | None = None,
    ) -> None:
        self.validate_policy(transfer_context, transfer_targets or {})
        self.client = client
        self.transfer_context = transfer_context
        self.transfer_targets = dict(transfer_targets or {})

    @staticmethod
    def validate_policy(transfer_context: str, transfer_targets: dict[str, str]) -> None:
        if not _IDENTIFIER.fullmatch(transfer_context):
            raise ValueError("Invalid transfer context")
        for extension in transfer_targets.values():
            if not _IDENTIFIER.fullmatch(extension) or extension in {"911", "988"}:
                raise ValueError("Invalid sandbox transfer extension")

    async def request(self, method: str, path: str, *, missing_ok: bool = False, **kwargs) -> None:
        try:
            response = await self.client.request(method, path, **kwargs)
        except httpx.HTTPError:
            raise AsteriskARIError("ARI connection failed") from None
        if missing_ok and response.status_code == 404:
            return
        if not response.is_success:
            raise AsteriskARIError(f"ARI operation failed (HTTP {response.status_code})")

    def transfer_extension(self, target: str) -> str:
        # This guard is independent of the legacy Twilio emergency bypass.
        if target.strip().lower().removeprefix("number:") in {"911", "988"}:
            raise ValueError("Emergency transfers are disabled in the Asterisk sandbox")
        extension = self.transfer_targets.get(target)
        if extension is None:
            raise ValueError("Transfer target is not explicitly mapped")
        return extension

    async def transfer(self, session: AsteriskSessionContext, target: str) -> None:
        extension = self.transfer_extension(target)
        session.transferred = True  # StasisEnd may arrive before the HTTP response.
        try:
            await self.request("POST", f"channels/{quote(session.channel_id, safe='')}/continue",
                               params={"context": self.transfer_context,
                                       "extension": extension, "priority": 1})
        except BaseException:
            session.transferred = False
            raise

    async def hangup(self, session: AsteriskSessionContext) -> None:
        """Best effort across ALL resources; 404 is idempotent success, not 401/409."""
        paths = []
        if not session.transferred:
            paths.append(f"channels/{quote(session.channel_id, safe='')}")
        if session.external_media_id:
            paths.append(f"channels/{quote(session.external_media_id, safe='')}")
        if session.bridge_id:
            paths.append(f"bridges/{quote(session.bridge_id, safe='')}")
        results = await asyncio.gather(*(
            self.request("DELETE", path, missing_ok=True) for path in paths
        ), return_exceptions=True)
        if any(isinstance(result, BaseException) for result in results):
            raise AsteriskARIError("ARI cleanup incomplete; admission remains closed")


@dataclass
class ManagedCall:
    context: AsteriskSessionContext
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    claimed: bool = False
    websocket: WebSocket | None = None
    watchdog: asyncio.Task | None = None


class AsteriskARIController:
    """One active call maximum; reconnecting events plus fail-closed ownership.

    This is deliberately process-local: run exactly ONE Uvicorn worker/replica.
    No channel/bridge enumeration or deletion of other applications' resources.
    """

    def __init__(self, config: Settings, *, client: httpx.AsyncClient | None = None) -> None:
        self.config = config
        url = urlsplit(config.asterisk_ari_url)
        if (
            url.scheme not in {"http", "https"} or not url.hostname
            or url.username or url.password or url.query or url.fragment
            or url.path.rstrip("/") != "/ari"
            or (url.scheme == "http" and url.hostname not in {"localhost", "127.0.0.1", "::1"})
        ):
            raise ValueError("ARI requires HTTPS, or HTTP on loopback, with /ari path and no credentials")
        if not config.asterisk_ari_password.get_secret_value():
            raise ValueError("ASTERISK_ARI_PASSWORD is required")
        if len(config.asterisk_media_password.get_secret_value()) < 32:
            raise ValueError("ASTERISK_MEDIA_PASSWORD must have at least 32 characters")
        for value in (config.asterisk_ari_app, config.asterisk_media_connection):
            if not _IDENTIFIER.fullmatch(value):
                raise ValueError("Invalid Asterisk application/media connection identifier")
        self.allowed_endpoints = {s.strip() for s in config.asterisk_allowed_endpoints.split(",") if s.strip()}
        if not self.allowed_endpoints or any(not _IDENTIFIER.fullmatch(s) for s in self.allowed_endpoints):
            raise ValueError("Explicit ASTERISK_ALLOWED_ENDPOINTS are required")
        if (config.transfer_post_call_reopen_mode != "off"
                or config.transfer_custom_post_call_reopen_mode != "off"
                or config.transfer_stay_on_line_enabled):
            raise ValueError("Asterisk does not support post-transfer reopening; disable it")
        if config.debug or config.transfer_harness_enabled or config.simulation_harness_enabled:
            raise ValueError("Disable DEBUG and public harnesses before enabling Asterisk")
        # Validate policy before allocating a network client.
        AsteriskCallControl.validate_policy(config.asterisk_transfer_context, config.asterisk_transfer_targets)
        self.client = client or httpx.AsyncClient(
            base_url=config.asterisk_ari_url.rstrip("/") + "/",
            auth=(config.asterisk_ari_username, config.asterisk_ari_password.get_secret_value()),
            timeout=5, follow_redirects=False, trust_env=False,
        )
        self.control = AsteriskCallControl(
            self.client, transfer_context=config.asterisk_transfer_context,
            transfer_targets=config.asterisk_transfer_targets,
        )
        auth = base64.b64encode((config.asterisk_ari_username + ":"
                                 + config.asterisk_ari_password.get_secret_value()).encode()).decode()
        self._event_headers = {"Authorization": f"Basic {auth}"}
        self._event_url = urlunsplit(("wss" if url.scheme == "https" else "ws", url.netloc,
                                      "/ari/events", urlencode({"app": config.asterisk_ari_app}), ""))
        self.calls: dict[str, ManagedCall] = {}
        self.connected = False
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        self._task = asyncio.create_task(self.run(), name="asterisk-ari-events")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        for call in list(self.calls.values()):
            await self.finish(call.context)
        await self.client.aclose()

    async def run(self) -> None:
        while True:
            try:
                async with connect(self._event_url, additional_headers=self._event_headers,
                                   open_timeout=5, max_size=65536, max_queue=16) as events:
                    self.connected = True
                    async for raw in events:
                        event = json.loads(raw)
                        if not isinstance(event, dict):
                            raise ValueError("Invalid ARI event")
                        if event.get("type") == "ApplicationReplaced":
                            # Do not reconnect into a fight with another worker.
                            logger.error("ARI application ownership replaced; restart only after removing duplicate worker")
                            return
                        await self.on_event(event)
            except asyncio.CancelledError:
                raise
            except Exception:
                # Do not log exception objects: WebSocket/HTTP errors can contain credentials.
                logger.warning("ARI event connection lost; closing owned calls before reconnect")
            finally:
                self.connected = False
                for call in list(self.calls.values()):
                    await self.finish(call.context)
            await asyncio.sleep(2)

    async def on_event(self, event: dict) -> None:
        channel = event.get("channel", {})
        channel_id = channel.get("id", "")
        if event.get("type") == "StasisStart":
            # ExternalMedia also enters Stasis; never recursively treat it as a caller.
            if any(c.context.external_media_id == channel_id for c in self.calls.values()):
                return
            if channel_id in self.calls:
                return  # duplicate event, not a second call
            name = channel.get("name", "")
            endpoint = name[len("PJSIP/"):].rsplit("-", 1)[0] if name.startswith("PJSIP/") else ""
            if (not self.connected or self.calls or event.get("args") != ["inbound"]
                    or endpoint not in self.allowed_endpoints):
                if channel_id:
                    await self.control.request("DELETE", f"channels/{quote(channel_id, safe='')}", missing_ok=True)
                return
            await self._begin(channel_id)
        elif event.get("type") in {"StasisEnd", "ChannelDestroyed"}:
            for call in list(self.calls.values()):
                if channel_id in {call.context.channel_id, call.context.external_media_id}:
                    await self.finish(call.context)

    async def _begin(self, channel_id: str) -> None:
        context = AsteriskSessionContext(channel_id, f"therfour-{uuid4()}", f"therfour-{uuid4()}")
        call = self.calls[channel_id] = ManagedCall(context)
        call.watchdog = asyncio.create_task(self._deadline(context), name="asterisk-call-deadline")
        try:
            async with call.lock:
                await self.control.request("POST", f"channels/{quote(channel_id, safe='')}/answer")
                await self.control.request("POST", f"bridges/{context.bridge_id}", params={"type": "mixing,proxy_media"})
                await self.control.request("POST", f"bridges/{context.bridge_id}/addChannel", params={"channel": channel_id})
                await self.control.request("POST", "channels/externalMedia", params={
                    "app": self.config.asterisk_ari_app,
                    "channelId": context.external_media_id,
                    "external_host": self.config.asterisk_media_connection,
                    "format": "ulaw", "transport": "websocket", "encapsulation": "none",
                    "connection_type": "client", "direction": "both", "transport_data": "f(json)",
                })
                await self.control.request("POST", f"bridges/{context.bridge_id}/addChannel",
                                           params={"channel": context.external_media_id})
                call.ready.set()
        except BaseException:
            await self.finish(context)
            raise

    async def _deadline(self, context: AsteriskSessionContext) -> None:
        # Missing media handshake also cleans up a caller/bridge that was answered.
        initial = min(self.config.asterisk_media_timeout_s, self.config.asterisk_call_timeout_s)
        await asyncio.sleep(initial)
        call = self.calls.get(context.channel_id)
        if call is not None and not call.claimed:
            await self.finish(context)
            return
        await asyncio.sleep(max(0, self.config.asterisk_call_timeout_s - initial))
        await self.finish(context)

    def claim(self, media_channel_id: str, websocket: WebSocket) -> ManagedCall | None:
        if not self.connected:
            return None
        for call in self.calls.values():
            if call.context.external_media_id == media_channel_id and not call.claimed:
                call.claimed = True
                call.websocket = websocket
                return call
        return None

    async def transfer(self, context: AsteriskSessionContext, target: str) -> None:
        call = self.calls.get(context.channel_id)
        if call is None:
            raise AsteriskARIError("Call no longer owned")
        async with call.lock:
            await self.control.transfer(context, target)
        await self.finish(context)

    async def finish(self, context: AsteriskSessionContext) -> None:
        call = self.calls.get(context.channel_id)
        if call is None:
            return
        async with call.lock:
            if self.calls.get(context.channel_id) is not call:
                return
            if call.watchdog is not None and call.watchdog is not asyncio.current_task():
                call.watchdog.cancel()
            if call.websocket is not None:
                with contextlib.suppress(Exception):
                    await call.websocket.close(code=1000)
            try:
                await self.control.hangup(context)
            except AsteriskARIError:
                logger.error("ARI cleanup incomplete; refusing new calls until cleanup succeeds")
                return
            self.calls.pop(context.channel_id, None)


# Compatibility for clients that imported the old name from this module.
AsteriskCallControlStub = AsteriskCallControl