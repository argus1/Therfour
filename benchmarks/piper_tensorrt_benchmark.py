"""Offline Piper subprocess versus strict TensorRT pilot benchmark.

Conversion is attempted before inference, never through application fallback.
GPU memory is sampled total-device usage, not per-process allocation. No models
are downloaded; optional ASR requires a complete local faster-whisper directory.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import statistics
import subprocess
import threading
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.services import piper_tensorrt as runtime
from app.services import tts

PASSAGES = (
    {"id": "appointment", "text": "I would like to book an appointment for tomorrow morning."},
    {"id": "number_date", "text": "Your appointment is on March 12, 2027, at 9:30 AM.",
     "reference": "Your appointment is on March twelfth twenty twenty seven at nine thirty A M"},
    {"id": "long_question", "text": (
        "Before we schedule your next appointment, could you tell me whether you would prefer "
        "a morning or afternoon visit, and whether you need any help arranging transportation "
        "or preparing the documents that the care team requested?"
    )},
)


def _query_gpu_memory() -> float:
    result = subprocess.run(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=2, check=True,
    )
    value = float(result.stdout.strip())
    if not math.isfinite(value) or value < 0:
        raise ValueError("Invalid GPU memory reading")
    return value


class GPUMemorySampler:
    """100 ms sampling cadence; short peaks may be missed and other jobs count."""

    def __init__(self) -> None:
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.values: list[float] = []
        self.errors: list[str] = []
        self.idle: float | None = None

    def _sample(self) -> None:
        try:
            self.values.append(_query_gpu_memory())
        except Exception as exc:
            message = str(exc)
            if message not in self.errors:
                self.errors.append(message)

    def _loop(self) -> None:
        while not self.stop_event.wait(0.1):
            self._sample()

    def start(self) -> None:
        self._sample()
        self.idle = self.values[0] if self.values else None
        self.thread = threading.Thread(target=self._loop, name="piper-gpu-memory", daemon=True)
        self.thread.start()

    def stop(self) -> dict[str, Any]:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        self._sample()
        peak = max(self.values) if self.values else None
        return {
            "scope": "total_device_memory_used", "device": 0, "interval_ms": 100,
            "idle_mib": self.idle, "peak_mib": peak,
            "delta_mib": max(0.0, peak - self.idle) if peak is not None and self.idle is not None else None,
            "sample_count": len(self.values), "errors": self.errors,
        }


def audio_metrics(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    samples = np.asarray(audio, dtype=np.float64)
    nonfinite = int(np.count_nonzero(~np.isfinite(samples)))
    rate_valid = isinstance(sample_rate, (int, np.integer)) and sample_rate > 0
    rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size and not nonfinite else None
    if rms is not None and not math.isfinite(rms):
        rms = None
    return {
        "sample_rate_hz": int(sample_rate) if rate_valid else None,
        "sample_count": int(samples.size), "nonfinite_count": nonfinite,
        "duration_s": samples.size / int(sample_rate) if rate_valid else None,
        "rms": rms,
        "valid": bool(samples.ndim == 1 and samples.size and rate_valid and not nonfinite
                      and rms is not None and rms > 1e-8),
    }


def synthesize_baseline(text: str, model: str, sample_rate: int) -> tuple[np.ndarray, int]:
    """Same command/options/PCM contract as _synthesize_piper, forced model, no CUDA flag."""
    selection = tts.VoiceSelection("benchmark", model, sample_rate)
    command = tts._build_piper_cmd(selection, tts._normalize_options(None))
    result = subprocess.run(command, input=text.encode("utf-8"), capture_output=True, timeout=30)
    if result.returncode:
        raise RuntimeError(f"Piper exit={result.returncode}: {result.stderr.decode(errors='replace')}")
    if not result.stdout:
        raise RuntimeError("Piper produced no audio")
    return np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0, sample_rate


def word_error_rate(reference: str, transcript: str) -> float:
    """Case/punctuation normalized word edit distance; numbers are not expanded."""
    expected = re.findall(r"\w+", reference.lower())
    actual = re.findall(r"\w+", transcript.lower())
    row = list(range(len(actual) + 1))
    for i, word in enumerate(expected, 1):
        previous, row = row, [i]
        for j, other in enumerate(actual, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (word != other)))
    return row[-1] / max(1, len(expected))


def load_whisper(directory: str) -> Any:
    path = Path(directory).expanduser().resolve(strict=True)
    if not path.is_dir() or not (path / "tokenizer.json").is_file():
        raise ValueError("Whisper requires a local cache directory containing tokenizer.json")
    from faster_whisper import WhisperModel

    return WhisperModel(str(path), device="cpu", compute_type="int8", local_files_only=True)


def _quality(audio: np.ndarray, rate: int, passage: dict[str, str], model: Any) -> dict[str, Any]:
    from scipy.signal import resample_poly

    divisor = math.gcd(rate, 16000)
    signal = resample_poly(audio, 16000 // divisor, rate // divisor).astype(np.float32)
    segments, _ = model.transcribe(signal, language="en", beam_size=5, vad_filter=False)
    transcript = " ".join(segment.text.strip() for segment in segments).strip()
    reference = passage.get("reference", passage["text"])
    return {"passage_id": passage["id"], "reference": reference, "transcript": transcript,
            "wer": word_error_rate(reference, transcript)}


def _save_wav(path: Path, audio: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(pcm.tobytes())


def measure_backend(
    backend: str, synthesize: Callable[[str], tuple[np.ndarray, int]], runs: int,
    *, whisper: Any = None, audio_dir: Path | None = None,
) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    quality: dict[str, Any] = {"status": "not_evaluated", "samples": []}
    if whisper is not None:
        quality["status"] = "evaluated"
    for passage in PASSAGES:
        for index in range(runs):
            record: dict[str, Any] = {"passage_id": passage["id"], "run": index + 1,
                                      "valid": False, "fallback_used": False}
            sampler = GPUMemorySampler()
            try:
                sampler.start()
                start = time.perf_counter()
                try:
                    audio, rate = synthesize(passage["text"])
                finally:
                    record["e2e_latency_ms"] = (time.perf_counter() - start) * 1000
            except Exception as exc:
                record["error"] = str(exc)
            finally:
                record["gpu_memory"] = sampler.stop()
            if "error" not in record:
                try:
                    record.update(audio_metrics(audio, rate))
                    if not math.isfinite(record["e2e_latency_ms"]) or record["e2e_latency_ms"] < 0:
                        record["e2e_latency_ms"] = None
                        raise ValueError("Invalid end-to-end latency")
                    if not record["valid"]:
                        raise ValueError("Invalid, empty, nonfinite or silent audio")
                    if audio_dir is not None:
                        target = audio_dir / f"{backend}-{passage['id']}-{index + 1}.wav"
                        _save_wav(target, audio, rate)
                        record["wav"] = str(target)
                    if whisper is not None and index == 0:
                        try:
                            quality["samples"].append(_quality(audio, rate, passage, whisper))
                        except Exception as exc:
                            quality.update(status="failed", error=str(exc))
                except Exception as exc:
                    record.update(valid=False, error=str(exc))
            samples.append(record)
    latencies = [sample["e2e_latency_ms"] for sample in samples if sample["valid"]]
    return {
        "backend": backend, "status": "success" if all(s["valid"] for s in samples) else "failed",
        "samples": samples, "quality": quality,
        "metrics": {"valid_count": len(latencies), "attempt_count": len(samples),
                    "mean_e2e_latency_ms": statistics.mean(latencies) if latencies else None,
                    "median_e2e_latency_ms": statistics.median(latencies) if latencies else None},
    }


def _machine() -> dict[str, Any]:
    versions = {}
    for package in ("piper-tts", "onnxruntime", "tensorrt", "numpy", "faster-whisper"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version(), "packages": versions,
            "piper_binary": tts.settings.piper_binary}


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_benchmark(
    model: str, *, runs: int = 3, conversion_timeout: float = 180,
    cache_dir: str = "models/piper/tensorrt", trtexec: str = "trtexec",
    whisper_model: str | None = None, audio_dir: Path | None = None,
) -> dict[str, Any]:
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ValueError("runs must be a positive integer")
    if not math.isfinite(conversion_timeout) or conversion_timeout <= 0:
        raise ValueError("conversion_timeout must be finite and positive")
    report: dict[str, Any] = {
        "schema_version": 1, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "blocked", "machine": _machine(), "runs_per_passage": runs,
        "passages": list(PASSAGES), "model": str(Path(model).resolve()),
        "cuda_baseline": {"status": "unavailable", "reason": "Current Piper subprocess uses CPU; no CUDA flag is passed."},
        "baseline": None, "tensorrt": {"backend": "piper_tensorrt", "status": "blocked",
                                        "samples": [], "metrics": None},
        "optimized_quality": {"status": "blocked", "samples": []},
        "speedup": None,
        "notes": ["No speedup claimed. Compare current CPU subprocess, not an invented CUDA baseline.",
                  "End-to-end synthesis includes process/model startup; conversion and ASR are excluded.",
                  "GPU memory is total physical device 0 used MiB, including unrelated processes; 100 ms sampling can miss peaks.",
                  "WER is an ASR proxy, not a perceptual quality or equivalence guarantee."],
    }
    try:
        conversion = runtime.convert(report["model"], cache_dir=cache_dir,
                                     trtexec=trtexec, timeout=conversion_timeout)
    except Exception as exc:
        conversion = {"status": "blocked", "engine": None, "blocker": str(exc)}
    conversion.setdefault("identity", None)
    conversion.setdefault("blocker", None)
    if conversion.get("status") not in {"cached", "converted"} or not conversion.get("engine"):
        conversion["status"] = "blocked"
        conversion["blocker"] = conversion["blocker"] or "Conversion did not produce a compatible engine"
    report["conversion"] = conversion
    try:
        path = Path(report["model"])
        config_path = Path(f"{path}.json")
        report["model_identity"] = {"model_sha256": _hash_file(path), "config_sha256": _hash_file(config_path)}
        rate = json.loads(config_path.read_text())["audio"]["sample_rate"]
        if not isinstance(rate, int) or rate <= 0:
            raise ValueError("Invalid model sample rate")
        report["baseline"] = measure_backend(
            "piper_cpu_subprocess", lambda text: synthesize_baseline(text, str(path), rate),
            runs, audio_dir=audio_dir,
        )
    except Exception as exc:
        report["baseline"] = {"status": "failed", "error": str(exc), "samples": [], "metrics": None}
    if conversion.get("status") not in {"cached", "converted"} or not conversion.get("engine"):
        return report
    whisper = None
    quality_error = None
    if whisper_model is not None:
        try:
            whisper = load_whisper(whisper_model)
        except Exception as exc:
            quality_error = str(exc)
    optimized = measure_backend(
        "piper_tensorrt", lambda text: runtime.synthesize(
            text, model_path=report["model"], cache_dir=cache_dir, trtexec=trtexec,
            options=tts._normalize_options(None),
        ), runs, whisper=whisper, audio_dir=audio_dir,
    )
    report["tensorrt"] = optimized
    quality = optimized.pop("quality")
    if quality_error is not None:
        quality = {"status": "failed", "error": quality_error, "samples": []}
    if whisper_model is not None and len(quality["samples"]) != len(PASSAGES):
        quality["status"] = "failed"
    report["optimized_quality"] = quality
    report["status"] = "success" if (
        report["baseline"]["status"] == "success" and optimized["status"] == "success"
        and quality["status"] in {"evaluated", "not_evaluated"}
    ) else "failed"
    return report


def write_report(report: dict[str, Any], output: Path) -> None:
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(serialized)
    baseline = report.get("baseline") or {}
    optimized = report["tensorrt"]
    blocker = report["conversion"].get("blocker") or "none"
    error_lines = [line for line in blocker.splitlines() if "[E]" in line]
    if error_lines:
        blocker = error_lines[0] + " (full native diagnostics in JSON)"
    lines = ["# Piper TensorRT pilot benchmark", "", f"Status: {report['status']}",
             f"Conversion: {report['conversion']['status']}",
             f"Blocker: {blocker}",
             f"Baseline: piper_cpu_subprocess ({baseline.get('status')})",
             f"Baseline metrics: {json.dumps(baseline.get('metrics'))}",
             f"TensorRT: {optimized['status']}; metrics: {json.dumps(optimized['metrics'])}",
             f"Optimized quality: {report['optimized_quality']['status']}", ""]
    lines.extend(["| Baseline passage | Run | E2E ms | Device peak MiB | Device delta MiB | Valid |",
                  "|---|---:|---:|---:|---:|---|"])
    for sample in baseline.get("samples", []):
        memory = sample.get("gpu_memory", {})
        latency = sample.get("e2e_latency_ms")
        rendered = f"{latency:.2f}" if latency is not None else "unavailable"
        lines.append(f"| {sample['passage_id']} | {sample['run']} | {rendered} | "
                     f"{memory.get('peak_mib')} | {memory.get('delta_mib')} | {sample['valid']} |")
    lines.append("")
    lines.extend(report["notes"])
    lines.extend(["", "Machine fingerprint and conversion identity: see sibling JSON report."])
    output.with_suffix(".md").write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--conversion-timeout", type=float, default=180)
    parser.add_argument("--cache-dir", default="models/piper/tensorrt")
    parser.add_argument("--trtexec", default="trtexec")
    parser.add_argument("--whisper-model", help="Local faster-whisper model directory; never downloaded")
    parser.add_argument("--save-audio", action="store_true", help="Save synthetic WAVs in sibling audio directory")
    args = parser.parse_args(argv)
    if args.runs < 1 or not math.isfinite(args.conversion_timeout) or args.conversion_timeout <= 0:
        parser.error("runs and conversion-timeout must be positive and finite")
    if args.output.suffix.lower() != ".json":
        parser.error("output must have a .json suffix")
    try:
        report = run_benchmark(
            args.model, runs=args.runs, conversion_timeout=args.conversion_timeout,
            cache_dir=args.cache_dir, trtexec=args.trtexec, whisper_model=args.whisper_model,
            audio_dir=args.output.parent / "audio" if args.save_audio else None,
        )
        write_report(report, args.output)
    except Exception as exc:
        print(f"Benchmark failed: {exc}")
        return 2
    return 0 if report["status"] == "success" else 2


if __name__ == "__main__":
    raise SystemExit(main())