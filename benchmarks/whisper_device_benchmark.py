#!/usr/bin/env python3
"""Offline, sequential faster-whisper CPU/CUDA benchmark for issue #6.

Supply --samples en=/path/en.wav --samples es=/path/es.wav. Models must
already exist locally (model directories or Hugging Face cache entries).
No synthesis, sample downloads, model downloads, application fallback, or torch
CUDA detection is used. Default matrix: 4 model loads and 16 full decodes.
"""

from __future__ import annotations

import argparse
import csv
import gc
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
from datetime import datetime, timezone
from pathlib import Path


SAMPLE_RATE = 16000
PREFERENCES = {"cpu": ("int8", "float32"), "cuda": ("float16", "int8_float16", "float32")}
DECODE_OPTIONS = dict(language=None, beam_size=1, best_of=1, temperature=0.0,
                      vad_filter=False, condition_on_previous_text=False)
TELEMETRY_LIMITATIONS = (
    "nvidia-smi samples this PID's process memory, not tensor allocations or total GPU usage. "
    "Polling can miss short peaks/decodes; unavailable/unsupported telemetry and absent PID "
    "rows are unknown, not zero. Before/after samples are excluded from decode peaks. "
    "Only queries wholly inside the timed decode window contribute to its peak. "
    "Memory includes the loaded model, CUDA context, and allocator caches; it does not prove "
    "GPU execution. Other processes may contend for resources. CUDA_VISIBLE_DEVICES can "
    "remap CTranslate2 indices; GPU UUIDs below are physical NVIDIA identifiers."
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["tiny", "base"])
    parser.add_argument("--devices", nargs="+", choices=list(PREFERENCES), default=["cpu", "cuda"])
    parser.add_argument("--durations", nargs="+", type=float, default=[4, 12])
    parser.add_argument("--languages", nargs="+", choices=["en", "es"], default=["en", "es"])
    parser.add_argument("--samples", action="append", required=True, metavar="LANGUAGE=PATH",
                        help="Repeat for each language; local audio only, resampled to mono 16 kHz")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output-prefix", "--output-path", type=Path,
                        default=Path("benchmarks/results/whisper_device"),
                        help="Artifact prefix (or .json/.md path); writes both formats")
    parser.add_argument("--local-cache", type=Path, help="Existing Hugging Face cache directory")
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--gpu-poll-interval", type=float, default=0.1)
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.cpu_threads < 1 or args.device_index < 0:
        parser.error("repeats/CPU threads must be positive; device index must be nonnegative")
    if any(not math.isfinite(n) or n < 1 / SAMPLE_RATE for n in args.durations):
        parser.error("durations must be finite and at least one 16 kHz sample")
    if not math.isfinite(args.gpu_poll_interval) or args.gpu_poll_interval < 0.02:
        parser.error("GPU poll interval must be finite and >= 0.02 seconds")
    paths = {}
    for spec in args.samples:
        language, sep, path = spec.partition("=")
        if not sep or not path or language not in ("en", "es") or language in paths:
            parser.error("samples must be unique en=PATH or es=PATH entries")
        paths[language] = Path(path).expanduser().resolve()
        if not paths[language].is_file():
            parser.error(f"sample is not a local file: {paths[language]}")
    if set(args.languages) - paths.keys():
        parser.error("provide --samples LANGUAGE=PATH for every requested language")
    if args.local_cache and not args.local_cache.is_dir():
        parser.error("local cache must be an existing directory")
    args.sample_paths = paths
    return args


def _nvidia_query(kind, fields):
    result = subprocess.run(
        ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=2, check=True,
    )
    return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))


def _process_memory():
    try:
        rows = _nvidia_query("compute-apps", "pid,gpu_uuid,used_gpu_memory")
        processes = [{"gpu_uuid": uuid.strip(), "used_mib": float(memory)}
                     for pid, uuid, memory in rows if int(pid) == os.getpid()]
        return {"processes": processes, "error": None if processes else "PID not reported"}
    except Exception as exc:
        return {"processes": [], "error": f"{type(exc).__name__}: {exc}"}


class GPUMemorySampler:
    """Best-effort process telemetry; never turns a decode failure into success."""

    def __init__(self, interval):
        self.interval = interval
        self.samples = []
        self.decode_start_s = None
        self.decode_end_s = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _capture(self, phase):
        start = time.perf_counter()
        memory = _process_memory()
        self.samples.append({"phase": phase, "query_start_s": start,
                             "query_end_s": time.perf_counter(), **memory})

    def _loop(self):
        while not self._stop.is_set():
            self._capture("decoding")
            if self._stop.wait(self.interval):
                break

    def __enter__(self):
        self._capture("before")
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop.set()
        self._thread.join()
        self._capture("after")

    def summary(self):
        measured = [sum(p["used_mib"] for p in s["processes"])
                    for s in self.samples if s["phase"] == "decoding" and s["processes"]
                    and (self.decode_start_s is None or s["query_start_s"] >= self.decode_start_s)
                    and (self.decode_end_s is None or s["query_end_s"] <= self.decode_end_s)]
        return {"peak_decode_process_mib": max(measured) if measured else None,
                "samples": self.samples, "limitations": TELEMETRY_LIMITATIONS}


def _metadata():
    versions = {}
    for name in ("faster-whisper", "ctranslate2", "numpy", "av", "huggingface-hub"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    try:
        gpu = {"rows": _nvidia_query("gpu", "index,uuid,name,driver_version,memory.total"),
               "columns": ["index", "uuid", "name", "driver_version", "memory_total_mib"]}
    except Exception as exc:
        gpu = {"error": f"{type(exc).__name__}: {exc}"}
    hardware = {}
    for name in ("cpuinfo", "meminfo"):
        path = Path("/proc") / name
        hardware[name] = path.read_text() if path.is_file() else None
    return {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
            "logical_cpus": os.cpu_count(), "packages": versions, "nvidia": gpu,
            "linux_hardware": hardware, "pid": os.getpid(),
            "environment": {key: os.environ.get(key) for key in (
                "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "OMP_NUM_THREADS", "HF_HOME",
                "HF_HUB_CACHE")}}


def _prepare_samples(args):
    import numpy as np
    from faster_whisper.audio import decode_audio

    audio, sources = {}, {}
    for language in args.languages:
        path = args.sample_paths[language]
        waveform = decode_audio(str(path), sampling_rate=SAMPLE_RATE)
        if not waveform.size or not np.isfinite(waveform).all():
            raise ValueError(f"empty or nonfinite audio: {path}")
        sources[language] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "source_duration_s": len(waveform) / SAMPLE_RATE}
        for duration in args.durations:
            frames = round(duration * SAMPLE_RATE)
            # Repeat from the start, then crop; no silence padding or random offsets.
            audio[language, duration] = np.tile(waveform, math.ceil(frames / len(waveform)))[:frames]
    return audio, sources


def _negotiate(ct2, device, index):
    if device == "cuda" and ct2.get_cuda_device_count() <= index:
        raise RuntimeError(f"CTranslate2 cannot see requested CUDA device {index}")
    supported = sorted(ct2.get_supported_compute_types(device, device_index=index))
    selected = next((kind for kind in PREFERENCES[device] if kind in supported), None)
    if selected is None:
        raise RuntimeError(f"no supported preferred compute type for {device}: {supported}")
    return selected, supported


def _local_model_path(model_name, cache):
    from faster_whisper.utils import download_model

    path = Path(model_name).expanduser()
    if not path.is_dir():
        path = Path(download_model(model_name, local_files_only=True,
                                   cache_dir=str(cache) if cache else None))
    # WhisperModel's tokenizer fallback can download even with local_files_only=True.
    # Resolve first and reject incomplete directories before entering that constructor.
    for filename in ("model.bin", "config.json", "tokenizer.json"):
        if not (path / filename).is_file():
            raise FileNotFoundError(f"incomplete local model: {path / filename}")
    return str(path.resolve())


def _percentile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def _aggregate(runs):
    good = [run for run in runs if run["ok"]]
    summary = {"successes": len(good), "failures": len(runs) - len(good)}
    for metric in ("latency_s", "rtf"):
        for label, q in (("p50", 0.5), ("p95", 0.95)):
            summary[f"{metric}_{label}"] = _percentile([r[metric] for r in good], q) if good else None
    return summary


def _decode_once(model, waveform, expected_language, repeat, interval):
    result = {"expected_language": expected_language, "repeat": repeat,
              "duration_s": len(waveform) / SAMPLE_RATE, "ok": False, "error": None,
              "text": "", "language": None, "language_probability": None}
    sampler = GPUMemorySampler(interval)
    with sampler:
        start = time.perf_counter()
        sampler.decode_start_s = start
        try:
            segments, info = model.transcribe(waveform, **DECODE_OPTIONS)
            # faster-whisper is lazy: consume the ENTIRE generator inside the timer.
            result["text"] = " ".join(segment.text.strip() for segment in segments).strip()
            result["language"] = info.language
            result["language_probability"] = float(info.language_probability)
            if not result["text"]:
                raise ValueError("empty transcript")
            result["ok"] = True
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            sampler.decode_end_s = time.perf_counter()
            result["latency_s"] = sampler.decode_end_s - start
    result["rtf"] = result["latency_s"] / result["duration_s"]
    result["language_matches"] = result["language"] == expected_language
    result["gpu_memory"] = sampler.summary()
    return result


def _run_case(args, model_name, device, audio, ct2, model_factory):
    case = {"model": model_name, "requested_device": device, "device_index": args.device_index,
            "resolved_model_path": None,
            "compute_type": None, "supported_compute_types": [], "load_s": None,
            "observed_device": None, "observed_compute_type": None, "error": None, "profiles": []}
    model = None
    try:
        selected, supported = _negotiate(ct2, device, args.device_index)
        case.update(compute_type=selected, supported_compute_types=supported)
        start = time.perf_counter()
        try:
            case["resolved_model_path"] = _local_model_path(model_name, args.local_cache)
            model = model_factory(case["resolved_model_path"], device=device, device_index=args.device_index,
                                  compute_type=selected, cpu_threads=args.cpu_threads, num_workers=1,
                                  download_root=str(args.local_cache) if args.local_cache else None,
                                  local_files_only=True)
        finally:
            case["load_s"] = time.perf_counter() - start
        case.update(observed_device=model.model.device, observed_compute_type=model.model.compute_type)
        # int8 is an alias: nonquantized CPU layers actually execute in float32.
        expected_types = {"int8", "int8_float32"} if device == "cpu" and selected == "int8" else {selected}
        if case["observed_device"] != device or case["observed_compute_type"] not in expected_types:
            raise RuntimeError("actual device/compute type differs from request; refusing fallback")
        for language in args.languages:
            for duration in args.durations:
                runs = [_decode_once(model, audio[language, duration], language, repeat + 1,
                                     args.gpu_poll_interval) for repeat in range(args.repeats)]
                case["profiles"].append({"language": language, "requested_duration_s": duration,
                                         "runs": runs, "aggregate": _aggregate(runs)})
    except Exception as exc:
        case["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        del model
        gc.collect()
    case["ok"] = case["error"] is None and all(
        run["ok"] for profile in case["profiles"] for run in profile["runs"])
    return case


def _markdown(report):
    lines = ["# Whisper device benchmark", "", f"Success: **{report['ok']}**", "",
             "Command: " + report["command"], "", report["methodology"], "",
             "## Metadata and inputs", "", "```json",
             json.dumps({key: report[key] for key in ("args", "metadata", "sources")}, indent=2),
             "```", "", "## Results", "",
             "| Model | Device | Type | Load s | Language | Audio s | OK/failed | p50/p95 s | p50/p95 RTF |",
             "|---|---|---|---|---|---|---|---|---|"]
    for case in report["cases"]:
        for profile in case["profiles"]:
            a = profile["aggregate"]
            lines.append(f"| {case['model']} | {case['requested_device']} | {case['compute_type']} | "
                         f"{case['load_s']} | {profile['language']} | {profile['requested_duration_s']} | "
                         f"{a['successes']}/{a['failures']} | {a['latency_s_p50']}/{a['latency_s_p95']} | "
                         f"{a['rtf_p50']}/{a['rtf_p95']} |")
    lines += ["", "## Transcripts, observed placement, errors, and per-decode GPU memory", "",
              "```json", json.dumps({"error": report.get("error"), "cases": report["cases"]}, indent=2),
              "```", "", "## Telemetry limitations", "", TELEMETRY_LIMITATIONS, ""]
    return "\n".join(lines)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    report = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "command": shlex.join([sys.executable, str(Path(__file__).resolve()), *argv]),
              "argv": argv, "args": vars(args), "metadata": _metadata(), "sources": {},
              "methodology": "Sequential, local-only, mono 16 kHz repeat/crop. One load per model/device; "
              "load time includes local cache resolution. CPU int8 may be reported as int8_float32. "
              "no warmup: first decode includes cold-start costs. Latency includes language detection "
              "and complete generator consumption, excludes file decoding and telemetry setup/teardown. "
              "Polling overhead remains. RTF = latency / actual audio seconds. Auto-detected language "
              "is reported against expected language; no WER/accuracy claim. Aggregates use successful "
              "runs only, linear-interpolated p50/p95; default one repeat is a smoke test, not a tail estimate.",
              "decode_options": DECODE_OPTIONS, "cases": [], "ok": False, "error": None}
    try:
        import ctranslate2
        from faster_whisper import WhisperModel

        try:
            report["metadata"]["ctranslate2_cuda_device_count"] = ctranslate2.get_cuda_device_count()
        except Exception as exc:
            report["metadata"]["ctranslate2_cuda_error"] = f"{type(exc).__name__}: {exc}"
        audio, report["sources"] = _prepare_samples(args)
        for model in args.models:
            for device in args.devices:
                report["cases"].append(_run_case(args, model, device, audio, ctranslate2, WhisperModel))
        report["ok"] = all(case["ok"] for case in report["cases"])
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    prefix = args.output_prefix
    if prefix.suffix in (".json", ".md"):
        prefix = prefix.with_suffix("")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    # Normalize Paths before rendering both artifacts.
    report = json.loads(json.dumps(report, default=str, allow_nan=False))
    for suffix, content in ((".json", json.dumps(report, indent=2)), (".md", _markdown(report))):
        path = Path(str(prefix) + suffix)
        path.write_text(content + "\n", encoding="utf-8")
        print(path)
    if not report["ok"]:
        print("Benchmark failed; see explicit errors in artifacts.", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())