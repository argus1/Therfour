"""Lazy, serialized local F5-TTS CUDA runtime (optional dependency).

F5 mutates its seed/reference caches during inference. A single lock protects
both initialization and generation across application sessions and warm-up.
Initialization failures are cached until configuration changes or restart so
live calls can immediately use Piper rather than retrying model downloads.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any
from pathlib import Path

import numpy as np

from app.core.config import settings

logger = logging.getLogger(__name__)
_lock = threading.Lock()
_engine: Any = None
_key: tuple[str, ...] | None = None
_initialization_error: str | None = None


def _load_engine() -> Any:
    """Called only while holding the runtime lock; never silently uses CPU."""
    global _engine, _key, _initialization_error
    key = (settings.f5_cuda_model, settings.f5_cuda_device,
           settings.f5_cuda_ref_audio_path, settings.f5_cuda_ref_audio_text)
    if key != _key:
        _engine = None
        _initialization_error = None
        _key = key
    if _initialization_error:
        raise RuntimeError(_initialization_error)
    if _engine is not None:
        return _engine

    start = time.perf_counter()
    try:
        if not Path(settings.f5_cuda_ref_audio_path).is_file():
            raise ValueError("F5_CUDA_REF_AUDIO_PATH must point to a reference audio file")
        if not settings.f5_cuda_ref_audio_text.strip():
            raise ValueError("F5_CUDA_REF_AUDIO_TEXT must contain the exact reference transcript")
        import torch

        device = torch.device(settings.f5_cuda_device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("F5 CUDA requires a CUDA-enabled PyTorch build and visible GPU")
        # Also validate an explicit cuda:N index before attempting any downloads.
        gpu_name = torch.cuda.get_device_name(device)
        logger.info("F5 CUDA loading model=%s device=%s gpu=%s torch=%s cuda=%s",
                    settings.f5_cuda_model, device, gpu_name, torch.__version__, torch.version.cuda)
        from f5_tts.api import F5TTS

        engine = F5TTS(model=settings.f5_cuda_model, device=str(device))
        if torch.device(engine.device) != device:
            raise RuntimeError(f"F5 selected {engine.device}, requested {device}")
        _engine = engine
        logger.info("F5 CUDA model ready load_ms=%.1f", (time.perf_counter() - start) * 1000)
        return _engine
    except Exception as exc:
        _initialization_error = f"F5 CUDA initialization failed: {exc}"
        logger.warning("%s", _initialization_error)
        raise RuntimeError(_initialization_error) from exc


def synthesize(text: str, *, speed: float | None = None) -> tuple[np.ndarray, int]:
    """Return native-rate mono float32 audio, raising on invalid backend output."""
    with _lock:
        engine = _load_engine()
        import torch

        with torch.inference_mode():
            wav, sample_rate, _ = engine.infer(
                ref_file=settings.f5_cuda_ref_audio_path,
                ref_text=settings.f5_cuda_ref_audio_text,
                gen_text=text,
                nfe_step=settings.f5_cuda_nfe_step,
                cfg_strength=settings.f5_cuda_cfg_strength,
                speed=settings.f5_cuda_speed if speed is None else speed,
                seed=settings.f5_cuda_seed,
            )
        samples = np.asarray(wav, dtype=np.float32)
        if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
            raise ValueError("F5 CUDA returned empty, non-mono, or non-finite audio")
        if int(sample_rate) <= 0 or int(sample_rate) != sample_rate:
            raise ValueError(f"F5 CUDA returned invalid sample rate: {sample_rate}")
        return samples, int(sample_rate)