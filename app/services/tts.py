"""Text-to-speech service with Piper and optional experimental/HTTP/MLX/CUDA backends.

Piper is invoked as a subprocess that reads text on stdin and writes raw
16-bit PCM to stdout.  The `piper` command comes from the piper-tts>=1.9 Python
package (https://github.com/OHF-Voice/piper1-gpl); voice models come from
https://huggingface.co/rhasspy/piper-voices.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import time
import subprocess
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
import numpy as np
from scipy.signal import resample_poly

from app.core.config import settings
from app.services.gpu_telemetry import track
from app.models.schemas import EmptyOutputError, UnsupportedError

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=settings.tts_executor_workers, thread_name_prefix="tts")

# Canonical output sample rate for the downstream telephony audio pipeline.
PIPER_SAMPLE_RATE = 22050


@dataclass(frozen=True)
class VoiceSelection:
    """Resolved voice configuration used by the selected TTS backend."""

    voice_id: str
    model_path: str
    sample_rate: int


_LIBRITTS_VOICE_ID = "en-US-libritts-r-medium"
_AMY_VOICE_ID = "en-US-amy-medium"
_LESSAC_VOICE_ID = "en-US-lessac-medium"
_VOICE_ALIASES = {
    "en-us-libritts-r-medium": _LIBRITTS_VOICE_ID,
    "en_us-libritts_r-medium": _LIBRITTS_VOICE_ID,
    "en_us_libritts_r_medium": _LIBRITTS_VOICE_ID,
    "libritts-r": _LIBRITTS_VOICE_ID,
    "libritts_r": _LIBRITTS_VOICE_ID,
    "libritts": _LIBRITTS_VOICE_ID,
    "en-us-amy-medium": _AMY_VOICE_ID,
    "en_us-amy-medium": _AMY_VOICE_ID,
    "en_us_amy_medium": _AMY_VOICE_ID,
    "amy-medium": _AMY_VOICE_ID,
    "amy": _AMY_VOICE_ID,
    "en-us-lessac-medium": _LESSAC_VOICE_ID,
    "en_us-lessac-medium": _LESSAC_VOICE_ID,
    "en_us_lessac_medium": _LESSAC_VOICE_ID,
    "lessac": _LESSAC_VOICE_ID,
    # Legacy provider aliases map to the configured default Piper voice family.
    "en-us-avamultilingualneural": _LIBRITTS_VOICE_ID,
    "en-us-ava": _LIBRITTS_VOICE_ID,
    "ava": _LIBRITTS_VOICE_ID,
    "en_default": "en_default",
    "fa_default": "fa_default",
    "zh_mandarin_default": "zh_mandarin_default",
    "zh_cantonese_default": "zh_cantonese_default",
    "ja_default": "ja_default",
}
_OPTION_ALIASES = {
    "speaker": "speaker",
    "speaker_id": "speaker",
    "speakerid": "speaker",
    "noise_scale": "noise_scale",
    "noiseScale": "noise_scale",
    "noise": "noise_scale",
    "noise_w": "noise_w",
    "noiseW": "noise_w",
    "length_scale": "length_scale",
    "lengthScale": "length_scale",
    "rate": "rate",
    "speaking_rate": "rate",
    "speakingRate": "rate",
    "speed": "rate",
}
_DEFAULT_OPTIONS = {
    "rate": 1.0,
    "noise_scale": 0.667,
    "noise_w": 0.8,
}

_DEFAULT_F5_VOICE_BY_LANGUAGE = {
    "en": "en_default",
    "fa": "fa_default",
    "zh": "zh_mandarin_default",
    "yue": "zh_cantonese_default",
    "ja": "ja_default",
}


@dataclass(frozen=True)
class PiperVoiceModel:
    """Piper voice catalog entry loaded from JSON configuration."""

    voice_id: str
    model_path: str
    sample_rate: int
    language: str = ""


_PIPER_VOICE_CATALOG_CACHE_KEY: tuple[str, float] | None = None
_PIPER_VOICE_CATALOG: dict[str, PiperVoiceModel] = {}


class SpeechSynthesizer(Protocol):
    """Formal interface for interchangeable TTS synthesizer backends."""

    backend_name: str

    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Synthesize text to float32 PCM at :data:`PIPER_SAMPLE_RATE`."""


@dataclass(frozen=True)
class TTSSynthesisObservability:
    """Per-call TTS observability payload for turn-level telemetry."""

    samples: np.ndarray | None
    backend_name: str
    voice_id: str
    output_sample_rate_hz: int
    fallback_used: bool
    synthesis_latency_ms: int
    audio_bytes: int
    audio_duration_ms: int
    failure_reason: "TTSFailureReason" = ""

    @property
    def ok(self) -> bool:
        return self.samples is not None and not self.failure_reason


@dataclass(frozen=True)
class PiperSpeechSynthesizer:
    """Piper-backed implementation of :class:`SpeechSynthesizer`."""

    backend_name: str = "piper"

    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> np.ndarray:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            _executor,
            partial(_synthesize_piper, text, voice=voice, language=language, options=options),
        )


@dataclass(frozen=True)
class PiperTensorRTSpeechSynthesizer:
    """Opt-in cached-engine pilot; blocking work stays off the event loop."""

    backend_name: str = "piper_tensorrt"

    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> np.ndarray:
        return await asyncio.get_running_loop().run_in_executor(
            _executor,
            partial(_synthesize_piper_tensorrt_sync, text, voice=voice, language=language, options=options),
        )


@dataclass(frozen=True)
class F5HTTPSpeechSynthesizer:
    """HTTP F5-TTS implementation of :class:`SpeechSynthesizer`."""

    backend_name: str = "f5_http"

    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> np.ndarray:
        return await _synthesize_f5_http(text, voice=voice, language=language, options=options)


@dataclass(frozen=True)
class F5MLXLocalSpeechSynthesizer:
    """Local MLX F5-TTS implementation of :class:`SpeechSynthesizer`."""

    backend_name: str = "f5_mlx_local"

    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> np.ndarray:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            _executor,
            partial(_synthesize_f5_mlx_local_sync, text, voice=voice, language=language, options=options),
        )


@dataclass(frozen=True)
class F5CUDALocalSpeechSynthesizer:
    """Local CUDA F5-TTS with blocking GPU work kept off the event loop."""

    backend_name: str = "f5_cuda_local"

    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> np.ndarray:
        return await asyncio.get_running_loop().run_in_executor(
            _executor,
            partial(_synthesize_f5_cuda_local_sync, text, voice=voice, language=language, options=options),
        )


@dataclass(frozen=True)
class RivaSpeechSynthesizer:
    """Optional Riva unary TTS; emits canonical PCM before any caller playback."""

    backend_name: str = "riva"

    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> np.ndarray:
        def run() -> np.ndarray:
            from app.services import riva

            try:
                # Legacy call-flow voice aliases are not Riva voice names.
                # Select Riva voices only through the per-locale configuration.
                return riva.synthesize(text, language, PIPER_SAMPLE_RATE)
            except Exception as exc:
                raise UnsupportedError(f"Riva synthesis failed ({type(exc).__name__})") from exc

        return await asyncio.get_running_loop().run_in_executor(_executor, run)


@dataclass(frozen=True)
class PollySpeechSynthesizer:
    """Optional Amazon Polly unary TTS; blocking AWS call stays off the event loop."""

    backend_name: str = "polly"

    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> np.ndarray:
        def run() -> np.ndarray:
            from app.services import polly

            try:
                samples, sample_rate = polly.synthesize(text)
                return _resample_to_piper_rate(samples, sample_rate)
            except Exception as exc:
                # The message is not forwarded: AWS errors can include request details.
                raise UnsupportedError(f"Polly synthesis failed ({type(exc).__name__})") from exc

        return await asyncio.get_running_loop().run_in_executor(_executor, run)


def _synthesize_piper_tensorrt_sync(
    text: str,
    *,
    voice: str | None = None,
    language: str | None = None,
    options: dict[str, Any] | None = None,
) -> np.ndarray:
    """Use a validated ready engine only; never convert/build during a live call."""
    if not text.strip():
        raise EmptyOutputError("Cannot synthesize empty text")
    try:
        from app.services import piper_tensorrt

        selection = _select_voice(voice=voice, language=language, backend="piper")
        samples, sample_rate = piper_tensorrt.synthesize(
            text,
            model_path=selection.model_path,
            cache_dir=settings.piper_tensorrt_cache_dir,
            trtexec=settings.piper_tensorrt_binary,
            timeout=settings.piper_tensorrt_timeout_s,
            options=_normalize_options(options),
        )
        return _resample_to_piper_rate(samples, sample_rate)
    except Exception as exc:
        raise UnsupportedError(f"Piper TensorRT synthesis failed: {exc}") from exc


def _synthesize_f5_cuda_local_sync(
    text: str,
    *,
    voice: str | None = None,
    language: str | None = None,
    options: dict[str, Any] | None = None,
) -> np.ndarray:
    """Shared application/benchmark path. One configured reference voice is used."""
    if not text.strip():
        raise EmptyOutputError("Cannot synthesize empty text")
    try:
        from app.services import f5_cuda

        speed = (
            float(_normalize_options(options)["rate"])
            if options and any(_OPTION_ALIASES.get(key) == "rate" for key in options)
            else None
        )
        samples, sample_rate = f5_cuda.synthesize(text, speed=speed)
        return _resample_to_piper_rate(samples, sample_rate)
    except Exception as exc:
        # Normalize import, model-load, CUDA/OOM and inference failures so the
        # existing regular and session-sticky Piper wrappers handle them alike.
        raise UnsupportedError(f"F5 CUDA synthesis failed: {exc}") from exc


async def initialize_tts() -> dict[str, Any]:
    """Preload/warm local CUDA through the same fallback path as a live call."""
    if settings.tts_backend != "f5_cuda_local" or not settings.f5_cuda_preload:
        return {"backend": settings.tts_backend, "preloaded": False}
    start = time.perf_counter()
    synthesizer = _build_synthesizer()
    await synthesizer.synthesize(settings.f5_cuda_warmup_text)
    report = {
        "backend": _resolve_observed_backend_name(synthesizer),
        "preloaded": True,
        "fallback_used": _resolve_observed_fallback_used(synthesizer),
        "cold_synthesis_ms": round((time.perf_counter() - start) * 1000, 1),
        "requested_backend": settings.tts_backend,
    }
    logger.info("TTS startup diagnostics: %s", report)
    return report


@dataclass
class FallbackSpeechSynthesizer:
    """Wrap a primary synthesizer with a fallback synthesizer."""

    primary: SpeechSynthesizer
    fallback: SpeechSynthesizer
    last_call_backend_name: str = ""
    last_call_fallback_used: bool = False

    @property
    def backend_name(self) -> str:
        return self.primary.backend_name

    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> np.ndarray:
        try:
            samples = await self.primary.synthesize(
                text,
                voice=voice,
                language=language,
                options=options,
            )
            self.last_call_backend_name = self.primary.backend_name
            self.last_call_fallback_used = False
            return samples
        except (UnsupportedError, EmptyOutputError) as exc:
            logger.warning(
                "%s failed (%s); falling back to %s",
                self.primary.backend_name,
                exc,
                self.fallback.backend_name,
            )
            samples = await self.fallback.synthesize(
                text,
                voice=voice,
                language=language,
                options=options,
            )
            self.last_call_backend_name = self.fallback.backend_name
            self.last_call_fallback_used = True
            return samples


class SessionStickyFallbackSpeechSynthesizer:
    """Fallback wrapper that sticks to fallback after the first primary failure."""

    def __init__(self, primary: SpeechSynthesizer, fallback: SpeechSynthesizer) -> None:
        self.primary = primary
        self.fallback = fallback
        self._fallback_active = False
        self.last_call_backend_name = primary.backend_name
        self.last_call_fallback_used = False

    @property
    def backend_name(self) -> str:
        return self.fallback.backend_name if self._fallback_active else self.primary.backend_name

    @property
    def fallback_active(self) -> bool:
        return self._fallback_active

    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> np.ndarray:
        if self._fallback_active:
            samples = await self.fallback.synthesize(
                text,
                voice=voice,
                language=language,
                options=options,
            )
            self.last_call_backend_name = self.fallback.backend_name
            self.last_call_fallback_used = True
            return samples

        try:
            samples = await self.primary.synthesize(
                text,
                voice=voice,
                language=language,
                options=options,
            )
            self.last_call_backend_name = self.primary.backend_name
            self.last_call_fallback_used = False
            return samples
        except (UnsupportedError, EmptyOutputError) as exc:
            self._fallback_active = True
            logger.warning(
                "%s failed (%s); enabling session-sticky fallback=%s",
                self.primary.backend_name,
                exc,
                self.fallback.backend_name,
            )
            samples = await self.fallback.synthesize(
                text,
                voice=voice,
                language=language,
                options=options,
            )
            self.last_call_backend_name = self.fallback.backend_name
            self.last_call_fallback_used = True
            return samples


def _build_backend_synthesizer(backend: str) -> SpeechSynthesizer:
    normalized = backend.lower()
    if normalized == "piper_tensorrt":
        return PiperTensorRTSpeechSynthesizer()
    if normalized == "riva":
        return RivaSpeechSynthesizer()
    if normalized == "polly":
        return PollySpeechSynthesizer()
    if normalized == "f5_http":
        return F5HTTPSpeechSynthesizer()
    if normalized == "f5_mlx_local":
        return F5MLXLocalSpeechSynthesizer()
    if normalized == "f5_cuda_local":
        return F5CUDALocalSpeechSynthesizer()
    return PiperSpeechSynthesizer()


def _build_synthesizer() -> SpeechSynthesizer:
    primary = _build_backend_synthesizer(settings.tts_backend)
    if primary.backend_name not in ("riva", "piper_tensorrt", "polly") and (
        settings.tts_fallback_backend != "piper" or primary.backend_name == "piper"
    ):
        return primary
    return FallbackSpeechSynthesizer(primary=primary, fallback=PiperSpeechSynthesizer())


def build_session_synthesizer() -> SpeechSynthesizer:
    """Build a synthesizer suitable for one call session with sticky fallback."""
    primary = _build_backend_synthesizer(settings.tts_backend)
    if primary.backend_name not in ("riva", "piper_tensorrt", "polly") and (
        settings.tts_fallback_backend != "piper" or primary.backend_name == "piper"
    ):
        return primary
    return SessionStickyFallbackSpeechSynthesizer(
        primary=primary,
        fallback=PiperSpeechSynthesizer(),
    )


def _resolve_observed_backend_name(synthesizer: SpeechSynthesizer) -> str:
    observed = getattr(synthesizer, "last_call_backend_name", "")
    if observed:
        return str(observed)
    return getattr(synthesizer, "backend_name", settings.tts_backend)


def _resolve_observed_fallback_used(synthesizer: SpeechSynthesizer) -> bool:
    return bool(getattr(synthesizer, "last_call_fallback_used", False))


TTSFailureReason = Literal[
    "",
    "empty_text",
    "binary_not_found",
    "timeout",
    "backend_http_error",
    "invalid_response",
    "empty_output",
    "synthesis_failed",
    "unsupported",
    "unknown",
]


def _classify_tts_exception(exc: Exception) -> TTSFailureReason:
    if isinstance(exc, EmptyOutputError):
        message = str(exc).lower()
        if "empty text" in message:
            return "empty_text"
        return "empty_output"

    if isinstance(exc, UnsupportedError):
        message = str(exc).lower()
        if "binary not found" in message:
            return "binary_not_found"
        if "timed out" in message:
            return "timeout"
        if "http" in message:
            return "backend_http_error"
        if "base64" in message or "json response" in message or "sample width" in message:
            return "invalid_response"
        if "exited with code" in message or "generate() failed" in message:
            return "synthesis_failed"
        if "unsupported" in message:
            return "unsupported"
        return "synthesis_failed"

    return "unknown"


def _normalize_voice_id(voice: str | None) -> str:
    if not voice:
        configured_default = (settings.piper_default_voice_id or _LIBRITTS_VOICE_ID).strip()
        return configured_default
    normalized = voice.strip().replace("_", "-").lower()
    return _VOICE_ALIASES.get(normalized, voice.strip())


def _normalize_piper_catalog_key(value: str) -> str:
    return value.strip().replace("_", "-").lower()


def _legacy_default_piper_voice() -> PiperVoiceModel:
    default_voice = _normalize_voice_id(None)
    return PiperVoiceModel(
        voice_id=default_voice,
        model_path=settings.piper_model_path,
        sample_rate=PIPER_SAMPLE_RATE,
    )


def _load_piper_voice_catalog() -> dict[str, PiperVoiceModel]:
    global _PIPER_VOICE_CATALOG_CACHE_KEY, _PIPER_VOICE_CATALOG

    config_path = Path(settings.piper_voices_config_path)
    try:
        stat = config_path.stat()
    except FileNotFoundError:
        _PIPER_VOICE_CATALOG_CACHE_KEY = None
        _PIPER_VOICE_CATALOG = {}
        return {}

    cache_key = (str(config_path.resolve()), stat.st_mtime)
    if _PIPER_VOICE_CATALOG_CACHE_KEY == cache_key:
        return _PIPER_VOICE_CATALOG

    try:
        with config_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception as exc:
        logger.warning("Failed to load Piper voices config '%s': %s", config_path, exc)
        _PIPER_VOICE_CATALOG_CACHE_KEY = cache_key
        _PIPER_VOICE_CATALOG = {}
        return {}

    voices = payload.get("voices")
    if not isinstance(voices, list):
        logger.warning("Piper voices config '%s' is missing a valid 'voices' list", config_path)
        _PIPER_VOICE_CATALOG_CACHE_KEY = cache_key
        _PIPER_VOICE_CATALOG = {}
        return {}

    catalog: dict[str, PiperVoiceModel] = {}
    for entry in voices:
        if not isinstance(entry, dict):
            continue

        voice_id = str(entry.get("id", "")).strip()
        model_path = str(entry.get("model_path", "")).strip()
        if not voice_id or not model_path:
            continue

        sample_rate_raw = entry.get("sample_rate", PIPER_SAMPLE_RATE)
        try:
            sample_rate = int(sample_rate_raw)
        except (TypeError, ValueError):
            sample_rate = PIPER_SAMPLE_RATE

        voice = PiperVoiceModel(
            voice_id=voice_id,
            model_path=model_path,
            sample_rate=sample_rate,
            language=str(entry.get("language", "")).strip().lower(),
        )
        catalog[_normalize_piper_catalog_key(voice_id)] = voice

        aliases = entry.get("aliases", [])
        if isinstance(aliases, list):
            for alias in aliases:
                if not alias:
                    continue
                catalog[_normalize_piper_catalog_key(str(alias))] = voice

    _PIPER_VOICE_CATALOG_CACHE_KEY = cache_key
    _PIPER_VOICE_CATALOG = catalog
    return catalog


def _piper_voice_for_language(language: str | None) -> PiperVoiceModel | None:
    """First catalog voice tagged for *language*'s primary subtag whose model exists."""
    if not language:
        return None
    primary = language.strip().lower().replace("_", "-").split("-", 1)[0]
    if not primary or primary == "en":
        return None
    for voice in dict.fromkeys(_load_piper_voice_catalog().values()):
        if voice.language != primary:
            continue
        if Path(voice.model_path).exists():
            return voice
        logger.warning(
            "Piper voice '%s' for language '%s' has no model file at %s",
            voice.voice_id,
            language,
            voice.model_path,
        )
    return None


def _resolve_piper_voice(
    requested_voice: str | None, language: str | None = None
) -> PiperVoiceModel:
    requested = _normalize_voice_id(requested_voice)
    requested_key = _normalize_piper_catalog_key(requested)

    catalog = _load_piper_voice_catalog()
    if not catalog:
        return _legacy_default_piper_voice()

    if requested_voice:
        selected = catalog.get(requested_key)
        if selected:
            return selected

    language_voice = _piper_voice_for_language(language)
    if language_voice is not None:
        return language_voice

    default_voice = _normalize_voice_id(None)
    default_key = _normalize_piper_catalog_key(default_voice)
    selected_default = catalog.get(default_key)
    if selected_default:
        if requested_voice:
            logger.warning("Unsupported TTS voice '%s'; falling back to %s", requested, selected_default.voice_id)
        return selected_default

    # Fall back to the first English catalog entry if the configured default is missing.
    selected_default = next(
        (voice for voice in catalog.values() if voice.language in {"", "en"}),
        next(iter(catalog.values())),
    )
    if requested_voice:
        logger.warning("Unsupported TTS voice '%s'; falling back to %s", requested, selected_default.voice_id)
    return selected_default


def _normalize_language(language: str | None) -> str:
    if not language:
        return "en-US"
    return language.strip()


def _resolve_f5_voice(language: str | None, requested_voice: str | None) -> str:
    normalized_language = _normalize_language(language).lower()
    requested = _normalize_voice_id(requested_voice)
    if requested in _DEFAULT_F5_VOICE_BY_LANGUAGE.values():
        return requested

    if normalized_language.startswith("yue") or "hant-hk" in normalized_language:
        return _DEFAULT_F5_VOICE_BY_LANGUAGE["yue"]

    lang_prefix = normalized_language.split("-", 1)[0]
    return _DEFAULT_F5_VOICE_BY_LANGUAGE.get(lang_prefix, settings.f5_tts_voice)


# F5-TTS MLX local backend outputs 24 kHz; resampled to PIPER_SAMPLE_RATE downstream.
_F5_MLX_SAMPLE_RATE = 24000


def _select_voice(voice: str | None, language: str | None, backend: str) -> VoiceSelection:
    """Resolve requested voice/language to backend-specific voice selection."""
    if backend == "riva":
        from app.services import riva

        try:
            code = riva.language_code(language)
        except ValueError:
            return VoiceSelection(voice_id="", model_path="", sample_rate=PIPER_SAMPLE_RATE)
        return VoiceSelection(
            voice_id=settings.riva_tts_voices.get(code) or f"server-default:{code}",
            model_path="",
            sample_rate=PIPER_SAMPLE_RATE,
        )
    if backend == "polly":
        return VoiceSelection(
            voice_id=f"{settings.polly_voice_id}:{settings.polly_engine}",
            model_path="",
            sample_rate=PIPER_SAMPLE_RATE,
        )
    if backend in ("f5_http", "f5_mlx_local", "f5_cuda_local"):
        voice_id = _resolve_f5_voice(language=language, requested_voice=voice)
        return VoiceSelection(
            voice_id=voice_id,
            model_path="",
            sample_rate=_F5_MLX_SAMPLE_RATE,
        )

    selected_piper_voice = _resolve_piper_voice(voice, language)

    if (
        language
        and not language.lower().startswith("en")
        and not selected_piper_voice.language
    ):
        logger.warning("Unsupported TTS language '%s'; falling back to en-US voice", language)

    return VoiceSelection(
        voice_id=selected_piper_voice.voice_id,
        model_path=selected_piper_voice.model_path,
        sample_rate=selected_piper_voice.sample_rate,
    )


def _normalize_options(options: dict[str, Any] | None) -> dict[str, float | int]:
    """Map provider-specific option names to Piper-supported flags and defaults."""
    normalized: dict[str, float | int] = dict(_DEFAULT_OPTIONS)
    if options:
        for key, value in options.items():
            canonical = _OPTION_ALIASES.get(key)
            if canonical is None:
                continue
            if canonical == "speaker":
                try:
                    normalized[canonical] = int(value)
                except (TypeError, ValueError):
                    logger.warning("Ignoring invalid TTS speaker option: %r", value)
                continue
            try:
                normalized[canonical] = float(value)
            except (TypeError, ValueError):
                logger.warning("Ignoring invalid TTS option '%s': %r", key, value)

    rate = max(0.25, min(4.0, float(normalized.get("rate", 1.0))))
    normalized["length_scale"] = max(0.25, min(4.0, 1.0 / rate))
    normalized["noise_scale"] = max(0.0, min(2.0, float(normalized.get("noise_scale", 0.667))))
    normalized["noise_w"] = max(0.0, min(2.0, float(normalized.get("noise_w", 0.8))))
    return normalized


def _build_piper_cmd(selection: VoiceSelection, options: dict[str, float | int]) -> list[str]:
    cmd = [
        settings.piper_binary,
        "--model",
        selection.model_path,
        "--output_raw",
        "--length_scale",
        str(options["length_scale"]),
    ]
    if "noise_scale" in options:
        cmd.extend(["--noise_scale", str(options["noise_scale"])])
    if "noise_w" in options:
        cmd.extend(["--noise_w", str(options["noise_w"])])
    if "speaker" in options:
        cmd.extend(["--speaker", str(options["speaker"])])
    return cmd


def _request_voice_options(
    options: dict[str, float | int],
    requested_options: dict[str, Any] | None,
) -> dict[str, float | int]:
    """Drop noise values the caller did not set so the voice's own defaults apply.

    Each voice ships its tuned inference defaults in its model JSON (Amy:
    0.5/0.333, Lessac and LibriTTS-R: 0.667/0.8). Piper applies them when the
    flags are omitted, so only forward noise values the caller set explicitly.
    """
    explicit = {_OPTION_ALIASES.get(key) for key in (requested_options or {})}
    return {
        key: value
        for key, value in options.items()
        if key not in ("noise_scale", "noise_w") or key in explicit
    }


def _build_piper_cmd_for_request(
    selection: VoiceSelection,
    options: dict[str, float | int],
    requested_options: dict[str, Any] | None,
) -> list[str]:
    """Build the Piper command, leaving noise flags to the voice's own defaults."""
    return _build_piper_cmd(selection, _request_voice_options(options, requested_options))


def _decode_wav_or_pcm16(raw_audio: bytes, sample_rate_hint: int) -> tuple[np.ndarray, int]:
    if raw_audio.startswith(b"RIFF"):
        with wave.open(io.BytesIO(raw_audio), "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            frame_bytes = wav_file.readframes(wav_file.getnframes())

        if sample_width != 2:
            raise UnsupportedError(f"F5-TTS returned unsupported sample width: {sample_width}")

        pcm = np.frombuffer(frame_bytes, dtype=np.int16)
        if channels > 1:
            pcm = pcm.reshape(-1, channels).mean(axis=1).astype(np.int16)
        return pcm.astype(np.float32) / 32768.0, sample_rate

    pcm = np.frombuffer(raw_audio, dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0, sample_rate_hint


def _resample_to_piper_rate(samples: np.ndarray, source_rate: int) -> np.ndarray:
    if source_rate == PIPER_SAMPLE_RATE:
        return samples
    if source_rate <= 0:
        raise UnsupportedError(f"Invalid source sample rate from TTS backend: {source_rate}")

    resampled = resample_poly(samples, PIPER_SAMPLE_RATE, source_rate)
    return resampled.astype(np.float32)


def _synthesize_piper(
    text: str,
    *,
    voice: str | None = None,
    language: str | None = None,
    options: dict[str, Any] | None = None,
) -> np.ndarray:
    """Run piper synchronously and return float32 PCM samples."""
    if not text.strip():
        raise EmptyOutputError("Cannot synthesize empty text")

    selection = _select_voice(voice=voice, language=language, backend="piper")
    resolved_options = _normalize_options(options)
    if settings.piper_inprocess_enabled:
        from app.services import piper_inprocess

        try:
            samples = piper_inprocess.synthesize(
                text,
                model_path=selection.model_path,
                use_cuda=settings.piper_use_cuda,
                options=_request_voice_options(resolved_options, options),
            )
        except piper_inprocess.InProcessUnavailable:
            samples = None
        except Exception as exc:
            logger.warning("In-process Piper failed (%s); using the subprocess", type(exc).__name__)
            samples = None
        if samples is not None:
            if not len(samples):
                raise EmptyOutputError("Piper produced no audio output")
            return samples
    cmd = _build_piper_cmd_for_request(selection, resolved_options, options)
    try:
        result = subprocess.run(
            cmd,
            input=text.encode("utf-8"),
            capture_output=True,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise UnsupportedError(
            f"Piper binary not found at '{settings.piper_binary}'. "
            "Install piper and set PIPER_BINARY in .env."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise UnsupportedError(f"Piper synthesis timed out after 30 seconds") from exc

    if result.returncode != 0:
        raise UnsupportedError(f"Piper exited with code {result.returncode}: {result.stderr.decode()}")

    if not result.stdout:
        raise EmptyOutputError("Piper produced no audio output")

    samples = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return samples


def _synthesize_f5_mlx_local_sync(
    text: str,
    *,
    voice: str | None = None,
    language: str | None = None,
    options: dict[str, Any] | None = None,
) -> np.ndarray:
    """Synthesise locally via f5-tts-mlx (Apple Silicon / MLX). Sync; run in executor."""
    if not text.strip():
        raise EmptyOutputError("Cannot synthesize empty text")

    try:
        from f5_tts_mlx.generate import generate  # noqa: PLC0415
    except ImportError as exc:
        raise UnsupportedError(
            "f5-tts-mlx is not installed. Install with: pip install f5-tts-mlx"
        ) from exc

    normalized_options = _normalize_options(options)
    # length_scale is inverted speed; convert back to speed for f5-tts-mlx
    speed = 1.0 / max(0.25, float(normalized_options.get("length_scale", 1.0)))

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_wav:
        try:
            generate(
                generation_text=text,
                model_name=settings.f5_mlx_model,
                speed=speed,
                output_path=tmp_wav.name,
            )
        except Exception as exc:
            raise UnsupportedError(f"f5-tts-mlx generate() failed: {exc}") from exc

        try:
            tmp_wav.seek(0)
            wav_bytes = tmp_wav.read()
        except Exception as exc:
            raise UnsupportedError(f"Failed to read f5-tts-mlx output WAV: {exc}") from exc

    if not wav_bytes:
        raise EmptyOutputError("f5-tts-mlx produced no audio output")

    samples, sample_rate = _decode_wav_or_pcm16(wav_bytes, _F5_MLX_SAMPLE_RATE)
    if len(samples) == 0:
        raise EmptyOutputError("f5-tts-mlx produced empty audio")

    return _resample_to_piper_rate(samples, sample_rate)


async def _synthesize_f5_http(
    text: str,
    *,
    voice: str | None = None,
    language: str | None = None,
    options: dict[str, Any] | None = None,
) -> np.ndarray:
    """Call F5 HTTP backend like HealthCoacher's F5TTSHTTPService."""
    if not text.strip():
        raise EmptyOutputError("Cannot synthesize empty text")

    selection = _select_voice(voice=voice, language=language, backend="f5_http")
    normalized_options = _normalize_options(options)
    payload = {
        "text": text,
        "voice": selection.voice_id,
        "language": _normalize_language(language),
        "options": normalized_options,
    }

    try:
        async with httpx.AsyncClient(timeout=settings.f5_tts_timeout_s) as client:
            response = await client.post(settings.f5_tts_endpoint, json=payload)
    except httpx.TimeoutException as exc:
        raise UnsupportedError(f"F5-TTS request timed out after {settings.f5_tts_timeout_s} seconds") from exc
    except httpx.HTTPError as exc:
        raise UnsupportedError(f"F5-TTS HTTP request failed: {exc}") from exc

    if response.status_code < 200 or response.status_code >= 300:
        raise UnsupportedError(
            f"F5-TTS returned HTTP {response.status_code}: {response.text[:200]}"
        )

    content_type = response.headers.get("content-type", "").lower()
    audio_bytes = response.content

    if "application/json" in content_type:
        body = response.json()
        encoded_audio = body.get("audio_base64") or body.get("audio") or body.get("data")
        if not encoded_audio:
            raise EmptyOutputError("F5-TTS JSON response does not contain audio data")
        try:
            import base64

            audio_bytes = base64.b64decode(encoded_audio)
        except Exception as exc:  # pragma: no cover - defensive decode guard
            raise UnsupportedError("F5-TTS JSON audio payload is not valid base64") from exc

    if not audio_bytes:
        raise EmptyOutputError("F5-TTS produced no audio output")

    samples, sample_rate = _decode_wav_or_pcm16(audio_bytes, selection.sample_rate)
    if len(samples) == 0:
        raise EmptyOutputError("F5-TTS produced empty audio samples")

    return _resample_to_piper_rate(samples, sample_rate)


@track("tts")
async def synthesize(
    text: str,
    *,
    voice: str | None = None,
    language: str | None = None,
    options: dict[str, Any] | None = None,
    synthesizer: SpeechSynthesizer | None = None,
) -> np.ndarray:
    """Synthesize *text* to speech, returning float32 PCM at :data:`PIPER_SAMPLE_RATE` Hz."""
    active_synthesizer = synthesizer or _build_synthesizer()
    return await active_synthesizer.synthesize(
        text,
        voice=voice,
        language=language,
        options=options,
    )


async def synthesize_with_observability(
    text: str,
    *,
    voice: str | None = None,
    language: str | None = None,
    options: dict[str, Any] | None = None,
    synthesizer: SpeechSynthesizer | None = None,
) -> TTSSynthesisObservability:
    """Synthesize text and return audio plus per-call TTS observability metadata."""
    active_synthesizer = synthesizer or _build_synthesizer()
    start = time.perf_counter()
    requested_backend = getattr(active_synthesizer, "backend_name", settings.tts_backend)

    try:
        try:
            samples = await synthesize(
                text,
                voice=voice,
                language=language,
                options=options,
                synthesizer=active_synthesizer,
            )
        except TypeError as exc:
            # Test doubles may only accept a subset of keyword arguments.
            samples = await synthesize(
                text,
                language=language,
            )
        latency_ms = round((time.perf_counter() - start) * 1000)
        observed_backend = _resolve_observed_backend_name(active_synthesizer)
        fallback_used = _resolve_observed_fallback_used(active_synthesizer)
        voice_selection = _select_voice(voice=voice, language=language, backend=observed_backend)
        return TTSSynthesisObservability(
            samples=samples,
            backend_name=observed_backend,
            voice_id=voice_selection.voice_id,
            output_sample_rate_hz=PIPER_SAMPLE_RATE,
            fallback_used=fallback_used,
            synthesis_latency_ms=latency_ms,
            audio_bytes=int(samples.nbytes),
            audio_duration_ms=round((len(samples) / PIPER_SAMPLE_RATE) * 1000),
        )
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000)
        voice_selection = _select_voice(voice=voice, language=language, backend=requested_backend)
        return TTSSynthesisObservability(
            samples=None,
            backend_name=_resolve_observed_backend_name(active_synthesizer),
            voice_id=voice_selection.voice_id,
            output_sample_rate_hz=PIPER_SAMPLE_RATE,
            fallback_used=_resolve_observed_fallback_used(active_synthesizer),
            synthesis_latency_ms=latency_ms,
            audio_bytes=0,
            audio_duration_ms=0,
            failure_reason=_classify_tts_exception(exc),
        )
