"""Validate real CUDA application synthesis and fault-injected Piper fallback.

Run from the repository root with the configured Python environment. Supply
Piper model/catalog settings as for the application. No telephony/LLM required.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import wave
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import settings
from app.services import f5_cuda, tts
from benchmarks.cuda_compat_checker import run_cuda_compatibility_check

REFERENCE_TEXT = "Take a deep breath. Small steps can help. Drink a glass of water and step outside."
TEST_TEXT = "Hello. This is a local voice synthesis test."


def write_audio(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(tts.PIPER_SAMPLE_RATE)
        output.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


async def validate(output: Path, runs: int) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    compatibility = run_cuda_compatibility_check()
    (output / "cuda_compatibility.json").write_text(json.dumps(compatibility, indent=2) + "\n")
    if not compatibility["compatible_for_local_cuda_f5"]:
        raise RuntimeError("CUDA compatibility check failed; see report")
    # Generate a separate synthetic reference only when none is configured.
    # The reference is never reused as an output MOS recording.
    if not settings.f5_cuda_ref_audio_path:
        reference = output / "reference.wav"
        samples = await tts.PiperSpeechSynthesizer().synthesize(REFERENCE_TEXT)
        write_audio(reference, samples)
        settings.f5_cuda_ref_audio_path = str(reference.resolve())
        settings.f5_cuda_ref_audio_text = REFERENCE_TEXT
    settings.tts_backend = "f5_cuda_local"
    settings.tts_fallback_backend = "piper"
    results = []

    async def record(name: str, expected_backend: str, fallback: bool) -> None:
        obs = await tts.synthesize_with_observability(TEST_TEXT)
        if not obs.ok or obs.backend_name != expected_backend or obs.fallback_used != fallback:
            raise RuntimeError(f"{name} failed: backend={obs.backend_name} reason={obs.failure_reason}")
        assert obs.samples is not None
        if not np.any(obs.samples) or not np.isfinite(obs.samples).all():
            raise RuntimeError(f"{name} produced silent/invalid output")
        path = output / f"{name}.wav"
        write_audio(path, obs.samples)
        results.append({"phase": name, "backend": obs.backend_name,
                        "fallback_used": obs.fallback_used,
                        "latency_ms": obs.synthesis_latency_ms,
                        "audio_duration_ms": obs.audio_duration_ms, "path": str(path)})

    await record("cold", "f5_cuda_local", False)
    startup = await tts.initialize_tts()
    for run in range(runs):
        await record(f"warm_{run}", "f5_cuda_local", False)
    # Inject errors inside the real runtime, not a stand-in fallback synthesizer.
    with patch.object(f5_cuda._engine, "infer", side_effect=RuntimeError("simulated CUDA inference failure")):
        await record("inference_failure_piper", "piper", True)
    with patch.object(settings, "f5_cuda_ref_audio_path", str(output / "missing-reference.wav")):
        await record("initialization_failure_piper", "piper", True)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cuda_compatibility": compatibility, "startup": startup,
        "model": settings.f5_cuda_model, "device": settings.f5_cuda_device,
        "nfe_step": settings.f5_cuda_nfe_step, "seed": settings.f5_cuda_seed,
        "reference_path": settings.f5_cuda_ref_audio_path,
        "reference_text": settings.f5_cuda_ref_audio_text, "text": TEST_TEXT,
        "results": results,
    }
    (output / "application_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "benchmarks/results/f5_cuda_validation")
    parser.add_argument("--runs", type=int, default=2)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    print(json.dumps(asyncio.run(validate(args.results_dir, args.runs)), indent=2))


if __name__ == "__main__":
    main()