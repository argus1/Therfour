"""Select compute types supported by the installed CTranslate2 and hardware."""

from __future__ import annotations

import logging

import ctranslate2

logger = logging.getLogger(__name__)


def select_compute_type(device: str, requested: str) -> str:
    """Honor supported explicit requests, otherwise choose a safe native type."""
    supported = ctranslate2.get_supported_compute_types(device)
    if requested not in {"auto", "default"} and requested in supported:
        return requested
    preferences = (
        ("float16", "int8_float16", "int8", "float32")
        if device == "cuda" else ("int8", "int8_float32", "float32")
    )
    for candidate in preferences:
        if candidate in supported:
            if requested not in {"auto", "default"}:
                logger.warning(
                    "Whisper compute type %s is unsupported on %s; selecting %s (supported=%s)",
                    requested, device, candidate, sorted(supported),
                )
            return candidate
    raise RuntimeError(f"No supported Whisper compute type for {device}: {sorted(supported)}")