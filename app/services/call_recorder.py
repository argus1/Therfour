"""Opt-in two-channel recording of a call, for demo backups only.

Disabled unless ``CALL_RECORDING_DIR`` is set. It records only the audio this
process already handles (caller on the left channel, the agent on the right) on
one sample clock, so it adds no third-party storage and no provider API calls.
Recording stops after ``CALL_RECORDING_MAX_CALLS`` files exist in the directory,
so a forgotten setting cannot keep capturing callers. Files are written 0600 and
the log line carries only the file name and duration, never call content.
"""

from __future__ import annotations

import json
import logging
import os
import wave
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

try:
    import audioop  # type: ignore[import]
except ModuleNotFoundError:  # Python >= 3.13
    import audioop_lts as audioop  # type: ignore[no-redef]

import numpy as np

from app.core.config import settings

logger = logging.getLogger(__name__)

SAMPLE_RATE = 8000  # Twilio mu-law, one byte per sample


class CallRecorder:
    """Place caller and agent mu-law audio on a shared sample clock."""

    def __init__(self, directory: Path, max_seconds: int) -> None:
        self._dir = directory
        self._max_samples = max_seconds * SAMPLE_RATE
        self._inbound = bytearray()
        self._outbound: list[tuple[int, bytes]] = []
        self._out_end = 0
        self._captions: list[dict] = []
        self._pending_agent: deque[str] = deque()
        self._user_turns: deque[tuple[float, float]] = deque()
        self._saved: Optional[Path] = None

    @property
    def clock(self) -> int:
        """Elapsed samples, driven by the continuous inbound stream."""
        return len(self._inbound)

    def add_inbound(self, mulaw: bytes) -> None:
        room = self._max_samples - len(self._inbound)
        if room > 0:
            self._inbound += mulaw[:room]

    def add_outbound(self, mulaw: bytes) -> None:
        """Queue agent audio behind anything still playing (Twilio buffers it)."""
        start = max(self.clock, self._out_end)
        if start >= self._max_samples:
            return
        mulaw = mulaw[: self._max_samples - start]
        if self._pending_agent and (not self._outbound or start > self._out_end):
            self._captions.append(
                {"t": start / SAMPLE_RATE, "role": "agent", "text": self._pending_agent.popleft()}
            )
        self._outbound.append((start, bytes(mulaw)))
        self._out_end = start + len(mulaw)

    def clear_outbound(self) -> None:
        """Caller barge-in: audio not yet played is discarded."""
        now = self.clock
        kept: list[tuple[int, bytes]] = []
        for start, data in self._outbound:
            if start >= now:
                continue
            kept.append((start, data[: now - start]))
        self._outbound = kept
        self._out_end = min(self._out_end, now)

    def note_user_turn(self, duration_s: float) -> None:
        end = self.clock / SAMPLE_RATE
        self._user_turns.append((max(0.0, end - duration_s), duration_s))

    def caption(self, role: str, text: str) -> None:
        if role == "agent":
            self._pending_agent.append(text)
        elif self._user_turns:
            start, _ = self._user_turns.popleft()
            self._captions.append({"t": start, "role": "user", "text": text})
        else:
            self._captions.append({"t": self.clock / SAMPLE_RATE, "role": "user", "text": text})

    def save(self) -> Optional[Path]:
        if self._saved is not None:
            return self._saved
        total = max(self.clock, self._out_end)
        if total < SAMPLE_RATE:  # under a second: nothing worth keeping
            return None
        left = audioop.ulaw2lin(bytes(self._inbound).ljust(total, b"\xff"), 2)
        agent = bytearray(b"\xff" * total)
        for start, data in self._outbound:
            agent[start : start + len(data)] = data
        right = audioop.ulaw2lin(bytes(agent), 2)
        stereo = np.column_stack(
            (np.frombuffer(left, dtype=np.int16), np.frombuffer(right, dtype=np.int16))
        ).tobytes()

        self._dir.mkdir(parents=True, exist_ok=True)
        name = datetime.now(timezone.utc).strftime("call-%Y%m%dT%H%M%SZ")
        wav_path = self._dir / f"{name}.wav"
        fd = os.open(wav_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle, wave.open(handle, "wb") as out:
            out.setnchannels(2)
            out.setsampwidth(2)
            out.setframerate(SAMPLE_RATE)
            out.writeframes(stereo)
        meta = self._dir / f"{name}.json"
        fd = os.open(meta, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(
                {"sample_rate": SAMPLE_RATE, "duration_s": total / SAMPLE_RATE, "captions": self._captions},
                handle,
                ensure_ascii=False,
            )
        self._saved = wav_path
        logger.info("Call recording saved: %s (%.1f s)", wav_path.name, total / SAMPLE_RATE)
        return wav_path


def maybe_start() -> Optional[CallRecorder]:
    """Return a recorder only when explicitly enabled and under the file quota."""
    if not settings.call_recording_dir:
        return None
    directory = Path(settings.call_recording_dir)
    existing = len(list(directory.glob("call-*.wav"))) if directory.is_dir() else 0
    if existing >= settings.call_recording_max_calls:
        logger.info("Call recording skipped: quota of %d reached", settings.call_recording_max_calls)
        return None
    logger.info("Call recording enabled for this call")
    return CallRecorder(directory, settings.call_recording_max_seconds)
