"""Optional, bounded unary gRPC adapter; never loads local CUDA or models.

Use generated requests/stubs from NVIDIA's optional Python client so deadlines
are enforced by gRPC itself (the high-level client methods omit timeout).
"""

from __future__ import annotations

from contextlib import contextmanager
from importlib import import_module

import numpy as np

from app.core.config import settings


def language_code(language: str | None) -> str:
    requested = (language or settings.riva_default_language).replace("_", "-").lower()
    for alias, code in settings.riva_language_codes.items():
        if requested in (alias.replace("_", "-").lower(), code.lower()):
            return code
    # Do not silently synthesize or recognize an unsupported caller language.
    raise ValueError("Unsupported Riva language; configure the deployed language allowlist")


@contextmanager
def _connection(server: str):
    try:
        client = import_module("riva.client")
    except ImportError as exc:
        raise RuntimeError("Optional nvidia-riva-client is not installed") from exc
    auth = client.Auth(
        uri=server,
        use_ssl=settings.riva_use_ssl,
        ssl_cert=settings.riva_ssl_cert,
    )
    try:
        yield client, auth
    finally:
        # Per-request channels avoid leaked channels/stale settings and make
        # timed-out requests release transport resources before falling back.
        auth.channel.close()


def recognize(audio: np.ndarray, language: str | None) -> tuple[str, str, float]:
    code = language_code(language)
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("Riva ASR expects nonempty finite mono audio")
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    with _connection(settings.riva_asr_server) as (client, auth):
        messages = import_module("riva.client.proto.riva_asr_pb2")
        config = client.RecognitionConfig(
            encoding=client.AudioEncoding.LINEAR_PCM,
            sample_rate_hertz=settings.audio_sample_rate_whisper,
            audio_channel_count=1,
            language_code=code,
            enable_automatic_punctuation=True,
            max_alternatives=1,
        )
        response = client.ASRService(auth).stub.Recognize(
            messages.RecognizeRequest(config=config, audio=pcm),
            metadata=auth.get_auth_metadata(),
            timeout=settings.riva_timeout_s,
        )
    alternatives = [r.alternatives[0] for r in response.results if r.alternatives]
    text = " ".join(a.transcript.strip() for a in alternatives).strip()
    # This is transcript confidence, NOT language-detection confidence.
    confidence = float(np.mean([a.confidence for a in alternatives])) if alternatives else 0.0
    if not np.isfinite(confidence):
        raise ValueError("Invalid Riva transcript confidence")
    return text, code.split("-")[0].lower(), float(np.clip(confidence, 0, 1))


def synthesize(text: str, language: str | None, sample_rate: int) -> np.ndarray:
    code = language_code(language)
    if not text.strip():
        raise ValueError("Cannot synthesize empty text")
    with _connection(settings.riva_tts_server) as (client, auth):
        messages = import_module("riva.client.proto.riva_tts_pb2")
        response = client.SpeechSynthesisService(auth).stub.Synthesize(
            messages.SynthesizeSpeechRequest(
                text=text,
                language_code=code,
                voice_name=settings.riva_tts_voices.get(code, ""),
                encoding=client.AudioEncoding.LINEAR_PCM,
                sample_rate_hz=sample_rate,
            ),
            metadata=auth.get_auth_metadata(),
            timeout=settings.riva_timeout_s,
        )
    if not response.audio or len(response.audio) % 2:
        raise ValueError("Riva returned empty or malformed PCM16 audio")
    samples = np.frombuffer(response.audio, dtype="<i2").astype(np.float32) / 32768.0
    if not np.any(samples):
        raise ValueError("Riva returned silent audio")
    return samples