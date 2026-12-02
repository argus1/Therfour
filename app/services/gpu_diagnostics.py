"""Bounded startup diagnostics and CPU fallback for Whisper's CUDA backend."""

from __future__ import annotations

import logging
import subprocess

import ctranslate2

from app.core.config import Settings

logger = logging.getLogger(__name__)


def configure_gpu(settings: Settings) -> None:
    """Report driver/device visibility without requiring CUDA on CPU hosts.

    Device enumeration is not a model-load test: missing CUDA user-space
    libraries or insufficient VRAM must still be diagnosed during inference.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            logger.info("NVIDIA driver diagnostics: %s", result.stdout.strip())
        else:
            logger.warning("nvidia-smi failed: %s", result.stderr.strip())
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.info("NVIDIA driver diagnostics unavailable: %s", exc)

    if settings.whisper_device not in {"cuda", "auto"}:
        logger.info("Whisper configured for %s (%s)", settings.whisper_device, settings.whisper_compute_type)
        return

    try:
        device_count = ctranslate2.get_cuda_device_count()
    except (RuntimeError, OSError) as exc:
        logger.warning("CTranslate2 CUDA device detection failed: %s", exc)
        device_count = 0

    if device_count == 0:
        logger.warning("No CUDA devices available; falling back to Whisper CPU/int8. "
                       "For Docker CPU fallback, omit the GPU Compose override.")
        settings.whisper_device = "cpu"
        settings.whisper_compute_type = "int8"
    else:
        logger.info("CTranslate2 sees %d CUDA device(s); Whisper configured for %s (%s)",
                    device_count, settings.whisper_device, settings.whisper_compute_type)