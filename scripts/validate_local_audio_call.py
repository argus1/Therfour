#!/usr/bin/env python3
"""Exercise real STT/LLM/TTS over local Twilio-format audio; never dial PSTN."""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import logging
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings
from app.services import tts
from app.services.gpu_diagnostics import configure_gpu
from app.services.telephony import CallSession, downsample, pcm16_to_mulaw


class LocalAudioTransport:
    """Only replace the telephone transport; all inference services stay real."""

    def __init__(self) -> None:
        self.inbound: asyncio.Queue[str | None] = asyncio.Queue(maxsize=64)
        self.outbound: list[dict] = []
        self.response_ready = asyncio.Event()

    async def iter_text(self):
        while (message := await self.inbound.get()) is not None:
            yield message

    async def send_text(self, message: str) -> None:
        event = json.loads(message)
        self.outbound.append(event)
        if event.get("event") == "mark" and event.get("mark", {}).get("name") == "end_of_response":
            self.response_ready.set()

    async def close(self) -> None:
        await self.inbound.put(None)

    async def receive(self, event: dict) -> None:
        await self.inbound.put(json.dumps(event))


async def validate(timeout: float) -> dict:
    if settings.rag_waiting_audio_enabled:
        raise RuntimeError("Disable RAG_WAITING_AUDIO_ENABLED for unambiguous audio-response validation")
    configure_gpu(settings)
    transport = LocalAudioTransport()
    session = CallSession(transport)
    # No callSid is supplied: no Twilio update, transfer, or real call is possible.
    task = asyncio.create_task(session.handle())
    reports = []
    try:
        await transport.receive({"event": "connected"})
        await transport.receive({"event": "start", "streamSid": "local-issue4-validation"})
        for phrase in (
            "Please suggest two simple ways to relax after work.",
            "Please explain a short breathing exercise that I can try.",
        ):
            transport.response_ready.clear()
            output_start = len(transport.outbound)
            history_start = len(session._conversation)
            started = time.monotonic()
            samples = await tts.synthesize(phrase, language="en")
            pcm = downsample(samples, tts.PIPER_SAMPLE_RATE, settings.audio_sample_rate_twilio)
            # Include trailing silence for the real VAD/silence-timer turn boundary.
            pcm += np.zeros(settings.audio_sample_rate_twilio * 2, dtype=np.int16).tobytes()
            wire_audio = pcm16_to_mulaw(pcm)
            for offset in range(0, len(wire_audio), 160):
                await transport.receive({"event": "media", "media": {
                    "payload": base64.b64encode(wire_audio[offset:offset + 160]).decode("ascii")}})
            await asyncio.wait_for(transport.response_ready.wait(), timeout=timeout)
            history = session._conversation[history_start:]
            caller = [item["content"] for item in history if item["role"] == "user"]
            replies = [item["content"] for item in history if item["role"] == "assistant"]
            media = [event for event in transport.outbound[output_start:] if event.get("event") == "media"]
            audio_bytes = sum(len(base64.b64decode(event["media"]["payload"])) for event in media)
            if not caller or not replies or not replies[-1].strip() or audio_bytes == 0:
                raise RuntimeError("Turn did not complete real transcription, LLM reply, and outbound audio")
            reports.append({"caller_transcript": caller[-1], "assistant_reply": replies[-1],
                            "outbound_mulaw_bytes": audio_bytes,
                            "latency_s": round(time.monotonic() - started, 3)})
        await transport.receive({"event": "stop"})
        await asyncio.wait_for(task, timeout=10)
        return {"scope": "local synthetic audio, not PSTN/Twilio network acceptance",
                "completed_turns": len(reports), "call_stop_processed": task.done(),
                "whisper_device": settings.whisper_device, "whisper_model": settings.whisper_model,
                "ollama_model": settings.ollama_model, "tts_backend": settings.tts_backend,
                "turns": reports}
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        active = session._active_turn_task
        if active is not None:
            active.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await active
        session._cancel_silence_timer()
        session._cancel_end_call_presence_task()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=180, help="Maximum response wait per turn")
    parser.add_argument("--output", type=Path, help="Optional report path; use a mounted results directory")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    report = asyncio.run(validate(args.timeout))
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())