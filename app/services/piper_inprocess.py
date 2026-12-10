"""Opt-in in-process Piper synthesis with cached voices and optional CUDA.

The default path spawns a ``piper`` subprocess per utterance, which reloads the
ONNX voice every time and always runs on CPU. This module loads each voice once
per process and reuses it across concurrent callers. Any failure here is
reported to the caller, which falls back to the subprocess path.
"""

from __future__ import annotations

import logging
from threading import Lock
from typing import Any, Mapping

import numpy as np

logger = logging.getLogger(__name__)

_voices: dict[tuple[str, bool], Any] = {}
_voices_lock = Lock()
# Set after an import/API failure so every call does not retry a broken install.
_unavailable_reason: str | None = None


class InProcessUnavailable(RuntimeError):
    """Raised when the Python Piper API cannot be used; callers use the CLI."""


def reset() -> None:
    """Drop cached voices and the sticky failure state (tests and reloads)."""
    global _unavailable_reason
    with _voices_lock:
        _voices.clear()
        _unavailable_reason = None


def _load_voice(model_path: str, use_cuda: bool):
    global _unavailable_reason
    key = (model_path, use_cuda)
    with _voices_lock:
        if _unavailable_reason:
            raise InProcessUnavailable(_unavailable_reason)
        voice = _voices.get(key)
        if voice is not None:
            return voice
        try:
            from piper import PiperVoice  # type: ignore[import]

            voice = PiperVoice.load(model_path, use_cuda=use_cuda)
        except Exception as exc:
            _unavailable_reason = f"in-process Piper unavailable ({type(exc).__name__})"
            logger.warning("%s; using the Piper subprocess", _unavailable_reason)
            raise InProcessUnavailable(_unavailable_reason) from exc
        providers = list(getattr(getattr(voice, "session", None), "get_providers", lambda: [])())
        if use_cuda and "CUDAExecutionProvider" not in providers:
            logger.warning(
                "Piper CUDA was requested but the session runs on %s; "
                "install onnxruntime-gpu with matching CUDA/cuDNN libraries",
                providers or "an unknown provider",
            )
        logger.info("Piper voice loaded in-process: providers=%s", providers or "unknown")
        _voices[key] = voice
        return voice


def synthesize(
    text: str, *, model_path: str, use_cuda: bool, options: Mapping[str, float | int],
) -> np.ndarray:
    """Return float32 PCM in [-1, 1) at the voice's native sample rate.

    ``options`` carries only values the caller wants to override; omitted keys
    keep the voice's tuned defaults, as the CLI does.
    """
    voice = _load_voice(model_path, use_cuda)
    from piper import SynthesisConfig  # type: ignore[import]

    config = SynthesisConfig(
        speaker_id=int(options["speaker"]) if "speaker" in options else None,
        length_scale=float(options["length_scale"]) if "length_scale" in options else None,
        noise_scale=float(options["noise_scale"]) if "noise_scale" in options else None,
        noise_w_scale=float(options["noise_w"]) if "noise_w" in options else None,
    )
    chunks = [chunk.audio_int16_array for chunk in voice.synthesize(text, config)]
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0
