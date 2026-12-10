"""Optional Amazon Polly adapter (boto3 imported lazily; not needed by defaults).

Twilio's own ``<Say voice="Polly.*">`` cannot be used here because the app
streams its own audio over a media WebSocket, so Polly is called directly and
returns raw PCM that the normal telephony pipeline converts. Credentials come
from the standard AWS chain (profile, environment or instance role).
"""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from typing import Any

import numpy as np

from app.core.config import settings

# Polly "pcm" output supports only 8000 and 16000 Hz, signed 16-bit mono LE.
POLLY_SAMPLE_RATE = 16000
# Polly limit for billed characters per SynthesizeSpeech request.
POLLY_MAX_CHARS = 3000


@lru_cache(maxsize=4)
def _client(region: str, timeout_s: float) -> Any:
    boto3 = import_module("boto3")
    config = import_module("botocore.config").Config(
        connect_timeout=timeout_s, read_timeout=timeout_s, retries={"max_attempts": 1},
    )
    return boto3.client("polly", region_name=region, config=config)


def synthesize(text: str) -> tuple[np.ndarray, int]:
    """Return mono float32 samples and their sample rate."""
    if not text.strip():
        raise ValueError("Cannot synthesize empty text")
    if len(text) > POLLY_MAX_CHARS:
        raise ValueError(f"Polly text exceeds {POLLY_MAX_CHARS} characters")
    client = _client(settings.polly_region, settings.polly_timeout_s)
    response = client.synthesize_speech(
        Text=text,
        TextType="text",
        OutputFormat="pcm",
        SampleRate=str(POLLY_SAMPLE_RATE),
        VoiceId=settings.polly_voice_id,
        Engine=settings.polly_engine,
    )
    audio = response["AudioStream"].read()
    if not audio or len(audio) % 2:
        raise ValueError("Polly returned empty or malformed PCM16 audio")
    samples = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768.0
    if not np.any(samples):
        raise ValueError("Polly returned silent audio")
    return samples, POLLY_SAMPLE_RATE
