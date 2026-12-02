#!/usr/bin/env python3
"""Offline-model CPU/NVIDIA stage benchmark; see Documentation/Inference-benchmarks.md.

Each stage/device runs in a fresh subprocess. This is a local AIPerf equivalent,
not an AIPerf export or an end-to-end/telephony capacity measurement.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shlex
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.ollama_concurrency_benchmark import (  # noqa: E402
    GPUSampler, _api_json, _observed_mode, _residency,
)
from benchmarks.whisper_device_benchmark import _local_model_path, _metadata  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stages", nargs="+", choices=["stt", "llm", "tts"], default=["stt", "llm", "tts"])
    p.add_argument("--devices", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"])
    p.add_argument("--audio", type=Path, required=True, help="Local synthetic speech WAV; also F5 reference")
    p.add_argument("--reference-text", required=True, help="Exact transcript of --audio")
    p.add_argument("--workload", type=Path, default=ROOT / "benchmarks/inference_workload.json")
    p.add_argument("--whisper-model", default="small")
    p.add_argument("--local-cache", type=Path)
    p.add_argument("--audio-seconds", type=float, default=4)
    p.add_argument("--llm-model", default="qwen2.5:1.5b")
    p.add_argument("--ollama-url", default="http://127.0.0.1:11435/api/generate")
    p.add_argument("--allow-model-unload", action="store_true", help="Required for LLM; use a dedicated server")
    p.add_argument("--num-predict", type=int, default=48)
    p.add_argument("--num-ctx", type=int, default=2048)
    p.add_argument("--f5-model", default="F5TTS_v1_Base")
    p.add_argument("--nfe-step", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--concurrency", nargs="+", type=int, default=[1, 2, 4])
    p.add_argument("--requests", type=int, default=12, help="Same fixed request count at each concurrency")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--timeout", type=float, default=1800, help="Hard subprocess timeout per stage/device")
    p.add_argument("--request-timeout", type=float, default=120)
    p.add_argument("--output-prefix", type=Path, default=Path("benchmarks/results/inference"))
    p.add_argument("--worker", nargs=2, choices=["stt", "llm", "tts", "cpu", "cuda"], help=argparse.SUPPRESS)
    p.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    for key in ("audio_seconds", "timeout", "request_timeout"):
        if not math.isfinite(getattr(a, key)) or getattr(a, key) <= 0:
            p.error(f"{key} must be finite and positive")
    if min(a.requests, a.cpu_threads, a.num_predict, a.num_ctx, a.nfe_step, *a.concurrency) < 1 or a.warmup < 0:
        p.error("counts must be positive; warmup may be zero")
    if a.requests < max(a.concurrency):
        p.error("requests must be >= every concurrency")
    if len(set(a.concurrency)) != len(a.concurrency):
        p.error("concurrency levels must be unique")
    if "llm" in a.stages and not a.allow_model_unload:
        p.error("LLM benchmarking unloads models: use a dedicated server and --allow-model-unload")
    if not a.audio.is_file() or not a.workload.is_file() or not a.reference_text.strip():
        p.error("local audio, workload, and nonempty reference transcript are required")
    a.audio = a.audio.resolve()
    a.workload = a.workload.resolve()
    try:
        a.payloads = json.loads(a.workload.read_text())
    except (OSError, ValueError) as exc:
        p.error(f"invalid workload JSON: {exc}")
    if not isinstance(a.payloads, dict):
        p.error("workload must be a JSON object")
    for key in ("prompts", "tts_texts"):
        values = a.payloads.get(key)
        if not isinstance(values, list) or not values or any(not isinstance(v, str) or not v.strip() for v in values):
            p.error(f"workload {key} must be a nonempty list of nonempty strings")
    return a


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class STT:
    def __init__(self, a, device):
        import numpy as np
        from faster_whisper import WhisperModel
        from faster_whisper.audio import decode_audio

        source = decode_audio(str(a.audio), sampling_rate=16000)
        if not source.size or not np.isfinite(source).all():
            raise ValueError("Invalid source audio")
        frames = max(1, round(a.audio_seconds * 16000))
        self.audio = np.tile(source, math.ceil(frames / source.size))[:frames]
        model_path = _local_model_path(a.whisper_model, a.local_cache)
        # Same precision on both devices: isolate placement, not quantization.
        self.model = WhisperModel(model_path, device=device, compute_type="float32",
                                  cpu_threads=a.cpu_threads, num_workers=max(a.concurrency),
                                  local_files_only=True)
        actual = self.model.model
        if actual.device != device or actual.compute_type != "float32":
            raise RuntimeError(f"Whisper placement mismatch: {actual.device}/{actual.compute_type}")
        self.metadata = {"model": a.whisper_model, "resolved_path": model_path,
                         "model_sha256": fingerprint(Path(model_path) / "model.bin"),
                         "observed_device": actual.device, "compute_type": actual.compute_type,
                         "beam_size": 1, "language": "en", "vad_filter": False,
                         "model_workers": max(a.concurrency), "batch_size": 1}

    def infer(self, _index):
        start = time.perf_counter()
        segments, _ = self.model.transcribe(self.audio, language="en", beam_size=1, best_of=1,
                                           temperature=0, vad_filter=False,
                                           condition_on_previous_text=False)
        first, texts = None, []
        for segment in segments:
            if segment.text.strip():
                if first is None:
                    first = time.perf_counter() - start
                texts.append(segment.text.strip())
        if not texts:
            raise ValueError("Whisper returned an empty transcript")
        return {"first_response_s": first, "output_units": len(self.audio) / 16000,
                "unit": "audio_seconds", "response": " ".join(texts)}


class LLM:
    def __init__(self, a, device):
        self.a = a
        self.device = device
        tags = _api_json(a.ollama_url, "tags", timeout=a.request_timeout)
        model = next((m for m in tags.get("models", []) if m["name"] == a.llm_model), None)
        if model is None:
            raise ValueError("LLM must already be cached; benchmark never pulls models")
        _api_json(a.ollama_url, "generate", {"model": a.llm_model, "keep_alive": 0}, a.request_timeout)
        if "error" not in _residency(a.ollama_url, a.llm_model):
            raise RuntimeError("Ollama model did not unload before cold request")
        self.metadata = {"model": model, "observed_device": None, "batch_size": 1,
                         "server_version": _api_json(a.ollama_url, "version"),
                         "num_predict": a.num_predict, "num_ctx": a.num_ctx,
                         "num_gpu": 0 if device == "cpu" else -1, "temperature": 0, "seed": a.seed,
                         "server_parallelism": "externally configured; record server environment"}

    def infer(self, index):
        a = self.a
        payload = {"model": a.llm_model, "prompt": a.payloads["prompts"][index % len(a.payloads["prompts"])],
                   "stream": True, "keep_alive": "10m", "options": {
                       "num_gpu": 0 if self.device == "cpu" else -1, "temperature": 0,
                       "seed": a.seed, "num_predict": a.num_predict, "num_ctx": a.num_ctx,
                       "num_thread": a.cpu_threads}}
        req = urllib.request.Request(a.ollama_url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        start = time.perf_counter()
        first, text, final = None, [], {}
        with urllib.request.urlopen(req, timeout=a.request_timeout) as response:
            for line in response:
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])
                if chunk.get("response"):
                    if first is None:
                        first = time.perf_counter() - start
                    text.append(chunk["response"])
                if chunk.get("done"):
                    final = chunk
        if not final or not "".join(text).strip() or not final.get("eval_count", 0):
            raise ValueError("Empty or incomplete Ollama stream")
        resident = _residency(a.ollama_url, a.llm_model)
        observed = _observed_mode(resident)
        if observed != ("cpu" if self.device == "cpu" else "gpu"):
            raise RuntimeError(f"Ollama placement mismatch: {observed}: {resident}")
        self.metadata.update(observed_device=observed, residency=resident)
        return {"first_response_s": first, "output_units": final["eval_count"], "unit": "tokens",
                "response": "".join(text), "load_s": final.get("load_duration", 0) / 1e9,
                "done_reason": final.get("done_reason")}

    def close(self):
        _api_json(self.a.ollama_url, "generate", {"model": self.a.llm_model, "keep_alive": 0},
                  self.a.request_timeout)


class TTS:
    def __init__(self, a, device):
        import torch
        from f5_tts.api import F5TTS

        torch.set_num_threads(a.cpu_threads)
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable to PyTorch")
        self.a, self.device = a, device
        self.lock = threading.Lock()
        self.engine = F5TTS(model=a.f5_model, device=device)
        actual = str(next(self.engine.ema_model.parameters()).device)
        if actual.split(":")[0] != device or str(self.engine.device) != device:
            raise RuntimeError(f"F5 placement mismatch: {actual}")
        self.metadata = {"model": a.f5_model, "observed_device": actual, "batch_size": 1,
                         "dtype": str(next(self.engine.ema_model.parameters()).dtype),
                         "nfe_step": a.nfe_step, "seed": a.seed, "speed": 1.0, "cfg_strength": 2.0,
                         "serialization": "F5 lock includes seed/reference mutation; latency includes lock queue"}

    def infer(self, index):
        import numpy as np
        import torch

        a = self.a
        with self.lock, torch.inference_mode():
            wav, rate, _ = self.engine.infer(
                ref_file=str(a.audio), ref_text=a.reference_text,
                gen_text=a.payloads["tts_texts"][index % len(a.payloads["tts_texts"])],
                nfe_step=a.nfe_step, seed=a.seed, speed=1.0, cfg_strength=2.0,
                show_info=lambda *_: None)
            if self.device == "cuda":
                torch.cuda.synchronize()
            samples = np.asarray(wav)
            if (samples.ndim != 1 or not samples.size or not np.isfinite(samples).all()
                    or not math.isfinite(rate) or rate <= 0):
                raise ValueError("Invalid F5 audio")
            if not np.any(samples):
                raise ValueError("F5 returned silent audio")
        # This API returns a full waveform, not streaming audio; wrapper sets first response = completion.
        return {"first_response_s": None, "output_units": samples.size / rate, "unit": "audio_seconds"}


def request_once(adapter, index, submitted=None):
    start = time.perf_counter()
    try:
        result = adapter.infer(index)
        elapsed = time.perf_counter() - start
        first = result["first_response_s"]
        return {**result, "ok": True, "latency_s": elapsed,
                "first_response_s": elapsed if first is None else first,
                "executor_queue_s": 0 if submitted is None else start - submitted,
                "request_index": index}
    except Exception as exc:
        return {"ok": False, "latency_s": time.perf_counter() - start,
                "request_index": index, "error": f"{type(exc).__name__}: {exc}"}


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * q
    return values[math.floor(pos)] + (values[math.ceil(pos)] - values[math.floor(pos)]) * (pos % 1)


def summarize(samples, elapsed):
    good = [s for s in samples if s["ok"]]
    return {"requests": len(samples), "successes": len(good), "failures": len(samples) - len(good),
            "elapsed_s": elapsed, "throughput_rps": len(good) / elapsed,
            "output_units_per_s": sum(s["output_units"] for s in good) / elapsed,
            "unit": good[0]["unit"] if good else None,
            "latency_p50_s": percentile([s["latency_s"] for s in good], .5),
            "latency_p95_s": percentile([s["latency_s"] for s in good], .95),
            "first_response_p50_s": percentile([s["first_response_s"] for s in good], .5),
            "first_response_p95_s": percentile([s["first_response_s"] for s in good], .95)}


def run_worker(a):
    stage, device = a.worker
    report = {"stage": stage, "device": device, "ok": False, "profiles": []}
    adapter = None
    try:
        start = time.perf_counter()
        adapter = {"stt": STT, "llm": LLM, "tts": TTS}[stage](a, device)
        report["setup_s"] = time.perf_counter() - start
        with GPUSampler() as cold_gpu:
            report["cold"] = request_once(adapter, 0)
        report["cold_gpu"] = cold_gpu.summary()
        report["cold_start_s"] = report["setup_s"] + report["cold"]["latency_s"]
        if not report["cold"]["ok"]:
            raise RuntimeError(report["cold"]["error"])
        report["warmup"] = [request_once(adapter, i) for i in range(a.warmup)]
        if any(not s["ok"] for s in report["warmup"]):
            raise RuntimeError("Warmup failed")
        for concurrency in a.concurrency:
            with GPUSampler() as gpu:
                start = time.perf_counter()
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    futures = [pool.submit(request_once, adapter, i, time.perf_counter())
                               for i in range(a.requests)]
                    samples = [f.result() for f in futures]
                elapsed = time.perf_counter() - start
            report["profiles"].append({"concurrency": concurrency,
                                       "metrics": summarize(samples, elapsed),
                                       "gpu": gpu.summary(), "samples": samples})
        report["ok"] = all(p["metrics"]["failures"] == 0 for p in report["profiles"])
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if adapter is not None:
            report["backend"] = adapter.metadata
            try:
                if hasattr(adapter, "close"):
                    adapter.close()
            except Exception as exc:
                report.update(ok=False, cleanup_error=str(exc))
    a.worker_output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if report["ok"] else 1


CSV_FIELDS = ["stage", "device", "concurrency", "cold_start_s", "requests", "successes", "failures",
              "elapsed_s", "throughput_rps", "output_units_per_s", "unit", "latency_p50_s",
              "latency_p95_s", "first_response_p50_s", "first_response_p95_s", "gpu_peak_pct", "gpu_peak_mib"]


def export(report, prefix):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    rows = []
    for case in report["cases"]:
        for profile in case["profiles"]:
            devices = profile["gpu"]["peak_devices"]
            rows.append({"stage": case["stage"], "device": case["device"],
                         "concurrency": profile["concurrency"], "cold_start_s": case["cold_start_s"],
                         **profile["metrics"],
                         "gpu_peak_pct": max((d["utilization_pct"] for d in devices), default=None),
                         "gpu_peak_mib": max((d["used_mib"] for d in devices), default=None)})
    with prefix.with_suffix(".csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Inference benchmark — CPU vs NVIDIA", "", f"UTC: {report['created_utc']}", "",
             f"Status: {'PASS' if report['ok'] else 'FAIL (see JSON errors)'}", "",
             "Stage-separated, closed-loop synthetic requests; not end-to-end call capacity.",
             "Cold = fresh worker setup + first inference (disk/OS caches may be warm).",
             "First response: STT first nonempty segment; LLM first content token; TTS full waveform.", "",
             "| Stage | Device | C | Cold s | Warm p50 s | Warm p95 s | First p50 s | OK/total | req/s | units/s | GPU peak % |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    def fmt(value):
        return "N/A" if value is None else f"{value:.3f}"
    for row in rows:
        lines.append(f"| {row['stage']} | {row['device']} | {row['concurrency']} | "
                     f"{fmt(row['cold_start_s'])} | {fmt(row['latency_p50_s'])} | {fmt(row['latency_p95_s'])} | "
                     f"{fmt(row['first_response_p50_s'])} | {row['successes']}/{row['requests']} | "
                     f"{fmt(row['throughput_rps'])} | {fmt(row['output_units_per_s'])} | {fmt(row['gpu_peak_pct'])} |")
    for case in report["cases"]:
        if not case["ok"]:
            lines.extend(["", f"FAILED {case['stage']}/{case['device']}: {case.get('error', 'request/cleanup failure')}"])
    lines.extend(["", "Units/s: STT input audio seconds, LLM generated tokens, TTS output audio seconds.",
                  "GPU peaks are host-wide polling estimates, not process attribution; N/A is unknown.",
                  "CPU/CUDA share payload order/count, float32 STT, model IDs, seed, decoding settings, and batch=1.",
                  "F5 is serialized as in the application; concurrency includes lock wait, not model batching.",
                  "Finite profiles measure sustained-window throughput; small runs are demos, not capacity claims.",
                  "", "## Reproduction", "", "```bash", report["command"], "```", ""])
    prefix.with_suffix(".md").write_text("\n".join(lines))
    return "\n".join(lines)


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    a = parse_args(raw)
    if a.worker:
        return run_worker(a)
    prefix = a.output_prefix.resolve().with_suffix("")
    work = prefix.parent / (prefix.name + "_workers")
    work.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(a).items() if k not in ("worker", "worker_output")}
    config = json.loads(json.dumps(config, default=str))
    report = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "command": shlex.join([sys.executable, str(Path(__file__).resolve()), *raw]),
              "config": config, "hardware": _metadata(), "cases": [],
              "payload_identity": {"audio_sha256": fingerprint(a.audio), "workload_sha256": fingerprint(a.workload)},
              "telemetry_scope": "Benchmark host only; use co-located Ollama. Host-wide utilization, other processes may contribute."}
    report["packages"] = {}
    for name in ("torch", "torchaudio", "f5-tts", "vocos", "numpy"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None
    for stage in a.stages:
        for device in a.devices:
            target = work / f"{stage}_{device}.json"
            target.unlink(missing_ok=True)
            command = [sys.executable, str(Path(__file__).resolve()), *raw,
                       "--worker", stage, device, "--worker-output", str(target)]
            error = None
            with target.with_suffix(".log").open("w") as log:
                try:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                            timeout=a.timeout, env={**os.environ, "HF_HUB_OFFLINE": "1",
                                                "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": str(a.cpu_threads)})
                    if result.returncode:
                        error = f"Worker exited {result.returncode}; see {target.with_suffix('.log')}"
                except subprocess.TimeoutExpired:
                    error = f"Worker timeout after {a.timeout}s; see {target.with_suffix('.log')}"
            case = {"stage": stage, "device": device, "ok": False, "profiles": []}
            if target.is_file():
                try:
                    case = json.loads(target.read_text())
                except (OSError, ValueError) as exc:
                    error = f"Invalid worker JSON: {exc}; see {target.with_suffix('.log')}"
            if error:
                case.update(ok=False, worker_error=error)
                case.setdefault("error", error)
            report["cases"].append(case)
            report["ok"] = all(c["ok"] for c in report["cases"])
            export(report, prefix)  # Preserve earlier evidence even if the next native worker aborts.
    print(export(report, prefix))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())