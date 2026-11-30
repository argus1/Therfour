"""Reuse Therfour turn processing with native Asterisk media and ARI control."""

from __future__ import annotations

import asyncio
import logging

import numpy as np
from starlette.websockets import WebSocketDisconnect

from app.core.config import settings
from app.services.asterisk_ari import AsteriskARIController
from app.services.telephony import (
    CallSession, TransferDirective, downsample, mulaw_to_pcm16, pcm16_to_mulaw,
)
from app.services.telephony_asterisk import AsteriskExternalMediaTransport, AsteriskSessionContext
from app.services.tts import PIPER_SAMPLE_RATE
from app.services.gpu_telemetry import track

logger = logging.getLogger(__name__)


class AsteriskCallSession(CallSession):
    """One ARI-owned caller; no Twilio envelopes, credentials or REST fallbacks."""

    def __init__(
        self, transport: AsteriskExternalMediaTransport,
        controller: AsteriskARIController, context: AsteriskSessionContext,
    ) -> None:
        if settings.audio_sample_rate_twilio != 8000:
            raise ValueError("The shared ulaw pipeline requires 8000 Hz")
        super().__init__(transport, transport_protocol="asterisk_ari")
        self.transport = transport
        self.controller = controller
        self.context = context
        self._session_id = context.channel_id
        self._stream_sid = context.external_media_id
        self._audio_send_lock = asyncio.Lock()
        # Native chan_websocket sends continuous silence. Keep fallback buffering
        # bounded and never treat every silence packet as fresh caller activity.
        self._fallback_bytes = 0
        self._vad_bytes = 0
        self._interrupting = False

    @track("call")
    async def handle(self) -> None:
        self._processing = True
        self._spawn_task(self._greet())
        try:
            while True:
                frame = await self.transport.receive_audio_frame()
                await self._on_audio_chunk(frame)
        except WebSocketDisconnect:
            pass
        finally:
            self.transport.close()
            await self.aclose()

    async def _greet(self) -> None:
        self._processing = True
        self._active_turn_task = asyncio.current_task()
        try:
            await self._speak_text("This is a non-production test assistant. How can I help?", "en")
        except Exception:
            logger.warning("Asterisk greeting synthesis failed")
        finally:
            self._active_turn_task = None
            self._finish_turn_processing()

    async def _on_audio_chunk(self, chunk: bytes) -> None:
        if self._speech_detector is not None:
            await super()._on_audio_chunk(chunk)
            if self._speech_detector.speech_active:
                self._vad_bytes += len(chunk)
                if self._vad_bytes >= 8000 * 15:
                    audio = self._speech_detector.flush()
                    self._speech_detector.reset()
                    self._vad_bytes = 0
                    if audio is not None:
                        self._enqueue_turn(audio)
            else:
                self._vad_bytes = 0
            return
        voiced = self._chunk_has_speech(mulaw_to_pcm16(chunk))
        if voiced:
            if settings.turn_interrupt_enabled and self._processing:
                await self._interrupt_current_turn("caller_barge_in")
            self._reset_silence_timer()
        elif not self._audio_buffer:
            return
        if self._fallback_bytes + len(chunk) > 8000 * 15:
            # Truncate rather than grow while inference is busy. The existing
            # silence timer will schedule a bounded turn when input stops.
            if not self._processing:
                self._schedule_turn()
            return
        self._audio_buffer.append(chunk)
        self._fallback_bytes += len(chunk)

    async def _process_buffered_turn(self) -> None:
        self._fallback_bytes = 0
        await super()._process_buffered_turn()

    def _finish_turn_processing(self) -> None:
        super()._finish_turn_processing()
        if not self._interrupting and self._audio_buffer and not self._processing:
            self._schedule_turn()

    async def _interrupt_current_turn(self, reason: str) -> None:
        task = self._active_turn_task
        if task is None or task.done():
            return
        self._interrupting = True
        self._pending_turns.clear()
        try:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await self.transport.clear_outbound()
        finally:
            self._interrupting = False

    def _enqueue_turn(self, audio: np.ndarray) -> None:
        if len(self._pending_turns) >= 2:
            logger.warning("Asterisk pending turn limit reached; dropping excess input")
            return
        super()._enqueue_turn(audio[:settings.audio_sample_rate_whisper * 15])

    async def _send_audio(self, samples: np.ndarray) -> None:
        async with self._audio_send_lock:
            encoded = pcm16_to_mulaw(downsample(samples, PIPER_SAMPLE_RATE, 8000))
            for offset in range(0, len(encoded), 160):
                await self.transport.send_audio_frame(encoded[offset:offset + 160])
            if encoded:
                await self.transport.mark_outbound()

    async def _clear_outbound_audio(self) -> None:
        await self.transport.clear_outbound()

    async def _transfer_call(
        self, transfer: TransferDirective, announcement: str, *,
        enable_post_call_reopen: bool | None = None,
    ) -> bool:
        if enable_post_call_reopen:
            return False  # Never pretend Twilio reopening is supported here.
        try:
            self.controller.control.transfer_extension(transfer.target)
            await self._speak_text(announcement, "en")
            await self.transport.wait_playback()
            await self.controller.transfer(self.context, transfer.target)
            return True
        except (ValueError, RuntimeError, TimeoutError, WebSocketDisconnect):
            logger.warning("Asterisk transfer rejected or failed")
            return False

    async def _hangup_call(self) -> None:
        self._in_end_call_presence_flow = False
        self._cancel_end_call_presence_task()
        try:
            await self.transport.wait_playback()
        finally:
            await self.controller.finish(self.context)