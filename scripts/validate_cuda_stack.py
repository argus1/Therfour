"""Smoke real CUDA Whisper and F5 in one isolated process, without CPU fallback.

Requires a local Whisper model (including tokenizer.json) and a consented or
synthetic reference WAV with its exact transcript. Does not download Whisper.
F5 weights/vocoder must be pre-cached for offline runs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.cuda_compat_checker import run_cuda_compatibility_check


def smoke(args: argparse.Namespace) -> dict:
    import numpy as np
    from faster_whisper import WhisperModel
    from app.core.config import settings
    from app.services import tts
    from scripts.validate_f5_cuda import TEST_TEXT, write_audio

    model = WhisperModel(str(args.whisper_model), device="cuda", compute_type="float16",
                         local_files_only=True)
    segments, _ = model.transcribe(str(args.reference_audio), language="en", beam_size=1)
    text = " ".join(segment.text.strip() for segment in segments)
    if model.model.device != "cuda" or model.model.compute_type != "float16" or not text.strip():
        raise RuntimeError("Whisper CUDA smoke did not produce a transcript")
    settings.f5_cuda_ref_audio_path = str(args.reference_audio.resolve())
    settings.f5_cuda_ref_audio_text = args.reference_text
    settings.f5_cuda_device = "cuda"
    settings.tts_backend = "f5_cuda_local"
    settings.tts_fallback_backend = "none"
    result = asyncio.run(tts.synthesize_with_observability(TEST_TEXT))
    if (not result.ok or result.backend_name != "f5_cuda_local" or result.fallback_used
            or result.samples is None or not np.any(result.samples)
            or not np.isfinite(result.samples).all()):
        raise RuntimeError(f"F5 CUDA smoke failed: {result.failure_reason}")
    write_audio(args.results_dir / "f5.wav", result.samples)
    return {"whisper_device": model.model.device, "whisper_compute_type": model.model.compute_type,
            "whisper_transcript": text, "f5_backend": result.backend_name,
            "f5_latency_ms": result.synthesis_latency_ms, "fallback_used": result.fallback_used}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whisper-model", type=Path, required=True)
    parser.add_argument("--reference-audio", type=Path, required=True)
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        result = smoke(args)
        (args.results_dir / "smoke.json").write_text(json.dumps(result, indent=2) + "\n")
        return 0
    # Never leave a prior successful result looking like this run's result.
    (args.results_dir / "smoke.json").unlink(missing_ok=True)
    for path in (args.whisper_model / "model.bin", args.whisper_model / "tokenizer.json",
                 args.whisper_model / "config.json", args.reference_audio):
        if not path.is_file():
            parser.error(f"Required local model/audio file missing: {path}")
    report = run_cuda_compatibility_check()
    (args.results_dir / "compatibility.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["compatible_for_shared_cuda"]:
        print(json.dumps(report, indent=2))
        return 1
    # A native CUDA/cuDNN abort is contained and retained in the log.
    command = [sys.executable, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:]), "--worker"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)
        (args.results_dir / "smoke.log").write_text(result.stdout + "\n" + result.stderr)
        if result.returncode:
            print(f"FAIL: CUDA model smoke exit {result.returncode}; see {args.results_dir}/smoke.log")
            return 1
    except (OSError, subprocess.TimeoutExpired) as exc:
        (args.results_dir / "smoke.log").write_text(str(exc))
        print(f"FAIL: CUDA model smoke: {exc}")
        return 1
    print((args.results_dir / "smoke.json").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())