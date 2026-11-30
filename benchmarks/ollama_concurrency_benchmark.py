#!/usr/bin/env python3
import argparse
import csv
import io
import json
import platform
import shlex
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List


DEFAULT_MODEL = "deepseek-r1-distill-qwen-7b-uncensored-reasoner:i1-q4-k-s"
DEFAULT_URL = "http://localhost:11434/api/generate"
DEFAULT_PROMPT = "In one concise sentence, define harm reduction."
REPRESENTATIVE_PROMPTS = [
    "In at most two short sentences, explain harm reduction in a nonjudgmental way.",
    "A caller says they are nervous about asking for support. Respond warmly in two short sentences and ask what help they want.",
    "A caller wants to find a local community support service. In two short sentences, explain a practical next step without inventing a phone number.",
]


@dataclass
class RunMetrics:
    concurrency: int
    requests_per_worker: int
    total_requests: int
    success: int
    failures: int
    failure_rate: float
    elapsed_s: float
    throughput_rps: float
    latency_min_s: float
    latency_p50_s: float
    latency_p95_s: float
    latency_p99_s: float
    latency_max_s: float
    latency_mean_s: float


def _percentile(sorted_values: List[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_values) - 1)
    if f == c:
        return sorted_values[f]
    return sorted_values[f] * (c - k) + sorted_values[c] * (k - f)


def _request_once(base_url: str, payload: Dict, timeout_s: float) -> Dict:
    start = time.perf_counter()
    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read()
        elapsed = time.perf_counter() - start
        parsed = json.loads(body.decode("utf-8"))
        response = (parsed.get("response") or "").strip()
        ok = bool(response) and parsed.get("done") is True and not parsed.get("error")
        return {
            "ok": ok,
            "latency_s": elapsed,
            "response_len": len(response),
            "response": response,
            "done_reason": parsed.get("done_reason"),
            "eval_count": parsed.get("eval_count", 0),
            "eval_duration_ns": parsed.get("eval_duration", 0),
            "load_duration_ns": parsed.get("load_duration", 0),
            "error": "" if ok else str(parsed.get("error") or "Empty or incomplete response"),
        }
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError) as exc:
        elapsed = time.perf_counter() - start
        return {
            "ok": False,
            "latency_s": elapsed,
            "response_len": 0,
            "error": repr(exc),
        }


def _run_profile(
    base_url: str,
    payload: Dict,
    timeout_s: float,
    concurrency: int,
    requests_per_worker: int,
    prompts: List[str] | None = None,
) -> Dict:
    total_requests = concurrency * requests_per_worker
    latencies: List[float] = []
    failures = 0
    errors: Dict[str, int] = {}
    samples = []

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {}
        for index in range(total_requests):
            request_payload = dict(payload)
            if prompts:
                request_payload["prompt"] = prompts[index % len(prompts)]
            future = pool.submit(_request_once, base_url, request_payload, timeout_s)
            futures[future] = request_payload["prompt"]
        for fut in as_completed(futures):
            out = fut.result()
            samples.append({"prompt": futures[fut], **out})
            latencies.append(out["latency_s"])
            if not out["ok"]:
                failures += 1
                errors[out["error"]] = errors.get(out["error"], 0) + 1
    elapsed_s = time.perf_counter() - t0

    latencies.sort()
    success = total_requests - failures
    metrics = RunMetrics(
        concurrency=concurrency,
        requests_per_worker=requests_per_worker,
        total_requests=total_requests,
        success=success,
        failures=failures,
        failure_rate=(failures / total_requests) if total_requests else 0.0,
        elapsed_s=elapsed_s,
        throughput_rps=(total_requests / elapsed_s) if elapsed_s > 0 else 0.0,
        latency_min_s=latencies[0] if latencies else 0.0,
        latency_p50_s=_percentile(latencies, 0.50),
        latency_p95_s=_percentile(latencies, 0.95),
        latency_p99_s=_percentile(latencies, 0.99),
        latency_max_s=latencies[-1] if latencies else 0.0,
        latency_mean_s=statistics.mean(latencies) if latencies else 0.0,
    )
    return {"metrics": metrics, "errors": errors, "samples": samples}


def _api_json(base_url: str, path: str, payload: Dict | None = None, timeout: float = 30) -> Dict:
    """Use the same Ollama origin as generation, including reverse-proxy prefixes."""
    root = base_url.rsplit("/api/", 1)[0]
    request = urllib.request.Request(
        f"{root}/api/{path}",
        data=None if payload is None else json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _optional_api(base_url: str, path: str, payload: Dict | None = None) -> Dict:
    try:
        return _api_json(base_url, path, payload)
    except (OSError, ValueError) as exc:
        return {"error": str(exc)}


def _gpu_snapshot() -> Dict:
    """Sample the benchmark host; remote-server GPU telemetry must be collected there."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
        return {"devices": [
            {"index": row[0].strip(), "uuid": row[1].strip(), "name": row[2].strip(),
             "total_mib": float(row[3]), "used_mib": float(row[4]), "utilization_pct": float(row[5])}
            for row in csv.reader(io.StringIO(output)) if len(row) == 6
        ]}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"devices": [], "error": str(exc)}


class GPUSampler:
    """Poll while requests run, rather than inferring utilization from idle residency."""

    def __init__(self) -> None:
        self.samples: List[Dict] = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop_event.is_set():
            self.samples.append(_gpu_snapshot())
            self.stop_event.wait(0.1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_args) -> None:
        self.stop_event.set()
        self.thread.join()

    def summary(self) -> Dict:
        devices = {}
        for sample in self.samples:
            for device in sample["devices"]:
                key = device["uuid"]
                previous = devices.get(key, device)
                devices[key] = {
                    **device,
                    "used_mib": max(previous["used_mib"], device["used_mib"]),
                    "utilization_pct": max(previous["utilization_pct"], device["utilization_pct"]),
                }
        return {"sample_count": len(self.samples), "peak_devices": list(devices.values()),
                "errors": sorted({s["error"] for s in self.samples if s.get("error")})}


def _residency(base_url: str, model: str) -> Dict:
    state = _optional_api(base_url, "ps")
    for resident in state.get("models", []):
        if resident.get("name") == model or resident.get("model") == model or resident.get("name") == f"{model}:latest":
            return resident
    return {"error": state.get("error", "Requested model is not resident")}


def _observed_mode(resident: Dict) -> str:
    size, vram = resident.get("size", 0), resident.get("size_vram", -1)
    if not size or vram < 0:
        return "unknown"
    if vram == 0:
        return "cpu"
    return "gpu" if vram >= size else "partial"


def _run_offload_matrix(args, concurrency_levels: List[int]) -> bool:
    """Unload between modes: a requested layer count is not proof of actual offload."""
    layer_counts = [int(value.strip()) for value in args.gpu_layers.split(",")]
    if any(value < -1 for value in layer_counts):
        raise ValueError("GPU layers must be -1 (all), 0 (CPU), or positive")
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model_tag,
        "host": platform.platform(),
        "ollama_version": _optional_api(args.url, "version"),
        "model_metadata": _optional_api(args.url, "show", {"model": args.model_tag}),
        "model_tags": _optional_api(args.url, "tags"),
        "gpu_before": _gpu_snapshot(),
        "telemetry_scope": "nvidia-smi samples the benchmark host, not a remote Ollama host; other processes may contribute",
        "command": shlex.join([sys.executable, *sys.argv]),
        "latency_budget_s": args.latency_budget,
        "profiles": [],
    }
    prompts = REPRESENTATIVE_PROMPTS if args.representative_turns else [args.prompt]
    for layers in layer_counts:
        mode = "cpu" if layers == 0 else "gpu" if layers == -1 else "partial"
        # A failed unload is fatal: otherwise mode comparisons can silently reuse a runner.
        _api_json(args.url, "generate", {"model": args.model_tag, "keep_alive": 0}, args.timeout)
        payload = {
            "model": args.model_tag, "prompt": prompts[0], "stream": False,
            "keep_alive": args.keep_alive,
            "options": {"temperature": 0, "seed": 42, "num_predict": args.num_predict,
                        "num_ctx": args.num_ctx, "num_gpu": layers},
        }
        warm = _request_once(args.url, payload, args.timeout)
        resident = _residency(args.url, args.model_tag)
        observed = _observed_mode(resident)
        for concurrency in concurrency_levels:
            with GPUSampler() as sampler:
                result = _run_profile(args.url, payload, args.timeout, concurrency,
                                      args.requests_per_worker, prompts)
            metrics = result["metrics"]
            after = _residency(args.url, args.model_tag)
            matches = observed == mode and _observed_mode(after) == mode
            natural_completion = all(sample.get("done_reason") != "length"
                                     for sample in [warm, *result["samples"]])
            accepted = (warm["ok"] and matches and metrics.failures == 0
                        and natural_completion and metrics.latency_p95_s <= args.latency_budget)
            report["profiles"].append({
                "requested_mode": mode, "num_gpu": layers, "options": payload["options"],
                "warmup": warm, "resident_after_warmup": resident, "resident_after_run": after,
                "observed_mode": observed, "offload_matches": matches,
                "natural_completion": natural_completion,
                "metrics": asdict(metrics), "errors": result["errors"],
                "samples": result["samples"], "gpu_during_generation": sampler.summary(),
                "latency_and_offload_pass": accepted,
            })
            print(f"{mode} layers={layers} concurrency={concurrency}: "
                  f"observed={observed}, p95={metrics.latency_p95_s:.3f}s, failures={metrics.failures}", flush=True)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.output_suffix}" if args.output_suffix else ""
    stem = output_dir / f"ollama_offload_{args.model_slug}{suffix}"
    json_file = Path(f"{stem}.json")
    markdown_file = Path(f"{stem}.md")
    json_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [f"# Ollama offload comparison: {args.model_tag}", "",
             f"- UTC: {report['timestamp_utc']}", f"- Host: {report['host']}",
             f"- Complete-response p95 budget: {args.latency_budget}s (warmup excluded)",
             f"- Options: num_ctx={args.num_ctx}, num_predict={args.num_predict}, keep_alive={args.keep_alive}",
             "- Pass requires successful warmup/requests, matching residency, no token-limit truncation, and p95 within budget.",
             "- GPU telemetry is host-wide, sampled during timed generation; not process attribution.",
             "- Synthetic prompts only. This is a latency smoke test, not clinical or production certification.",
             "", "| Requested | Observed | Layers requested | Concurrency | Success/Total | P50 s | P95 s | VRAM bytes | Peak GPU % | Pass |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for profile in report["profiles"]:
        m = profile["metrics"]
        peak = max((d["utilization_pct"] for d in profile["gpu_during_generation"]["peak_devices"]), default=0)
        lines.append(f"| {profile['requested_mode']} | {profile['observed_mode']} | {profile['num_gpu']} | "
                     f"{m['concurrency']} | {m['success']}/{m['total_requests']} | {m['latency_p50_s']:.3f} | "
                     f"{m['latency_p95_s']:.3f} | {profile['resident_after_warmup'].get('size_vram', 'unknown')} | "
                     f"{peak:.0f} | {profile['latency_and_offload_pass']} |")
    lines.extend(["", "## Reproduction", "", f"`{report['command']}`", "",
                  f"See [{json_file.name}]({json_file.name}) for model digest, "
                  "metadata/layer count, warmups, raw synthetic responses, errors, residency, and GPU memory peaks.", "",
                  "Positive layer counts are requests, not measured layer counts. Confirm actual offloaded layers "
                  "in the Ollama server logs. CPU fallback here uses num_gpu=0 on the same server; "
                  "test a no-device server separately before claiming GPU-failure recovery."])
    markdown_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json_file)
    return all(p["latency_and_offload_pass"] for p in report["profiles"])


def _choose_runtime_decision(rows: List[RunMetrics]) -> str:
    if not rows:
        return "Insufficient data."
    baseline = rows[0]
    acceptable: List[RunMetrics] = []
    for row in rows:
        latency_guard = row.latency_p95_s <= max(10.0, baseline.latency_p95_s * 2.0)
        failure_guard = row.failure_rate <= 0.01
        if latency_guard and failure_guard:
            acceptable.append(row)
    if not acceptable:
        return "No profile met failure/latency guardrails; keep serial fallback and tune model/runtime."
    best = max(acceptable, key=lambda r: r.throughput_rps)
    return (
        f"Select concurrency={best.concurrency} for production default: highest throughput among guardrail-"
        f"compliant profiles (failure_rate={best.failure_rate:.2%}, p95={best.latency_p95_s:.2f}s)."
    )


def _render_markdown(
    output_file: Path,
    model_name_slug: str,
    model_tag: str,
    platform_name: str,
    host_desc: str,
    load_profile: str,
    warmup_ok: bool,
    warmup_latency_s: float,
    rows: List[RunMetrics],
    error_map: Dict[int, Dict[str, int]],
    decision: str,
) -> None:
    lines: List[str] = []
    lines.append(f"# GGUF Concurrency Benchmark: {model_name_slug} on {platform_name}")
    lines.append("")
    lines.append(f"- Date (UTC): {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"- Platform: {platform_name}")
    lines.append(f"- Host: {host_desc}")
    lines.append(f"- Ollama model tag: {model_tag}")
    lines.append(f"- Load profile: {load_profile}")
    lines.append(f"- Warmup status: {'success' if warmup_ok else 'failure'}")
    lines.append(f"- Warmup latency: {warmup_latency_s:.2f}s")
    lines.append("")
    lines.append("## Load Profile Runs")
    lines.append("")
    lines.append("| Concurrency | Requests/Worker | Total Requests | Success | Failures | Failure Rate | Throughput (req/s) | P50 (s) | P95 (s) | P99 (s) |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        lines.append(
            f"| {row.concurrency} | {row.requests_per_worker} | {row.total_requests} | {row.success} | "
            f"{row.failures} | {row.failure_rate:.2%} | {row.throughput_rps:.3f} | {row.latency_p50_s:.3f} | "
            f"{row.latency_p95_s:.3f} | {row.latency_p99_s:.3f} |"
        )
    lines.append("")
    lines.append("## Throughput/Failure Observations")
    lines.append("")
    if rows:
        fastest = max(rows, key=lambda r: r.throughput_rps)
        lowest_p95 = min(rows, key=lambda r: r.latency_p95_s)
        total_failures = sum(r.failures for r in rows)
        total_requests = sum(r.total_requests for r in rows)
        lines.append(
            f"- Peak throughput observed at concurrency {fastest.concurrency}: {fastest.throughput_rps:.3f} req/s."
        )
        lines.append(
            f"- Lowest p95 latency observed at concurrency {lowest_p95.concurrency}: {lowest_p95.latency_p95_s:.3f}s."
        )
        lines.append(
            f"- Aggregate failure rate across all profiles: {total_failures}/{total_requests} "
            f"({(total_failures / total_requests if total_requests else 0):.2%})."
        )
    for conc, errs in error_map.items():
        if errs:
            lines.append(f"- Concurrency {conc} errors: {json.dumps(errs, sort_keys=True)}")
    if all(not err for err in error_map.values()):
        lines.append("- No request errors were observed in this benchmark run.")
    lines.append("")
    lines.append("## Runtime Decision Evidence")
    lines.append("")
    lines.append(f"- Decision rule: failure_rate <= 1% and p95 <= max(10s, 2x baseline p95 at concurrency=1).")
    lines.append(f"- Decision: {decision}")
    lines.append("")
    lines.append("## Repro")
    lines.append("")
    lines.append(
        f"- Command: {shlex.join([sys.executable, *sys.argv])}"
    )

    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Ollama concurrency behavior for a GGUF-backed model")
    parser.add_argument("--model-tag", default=DEFAULT_MODEL)
    parser.add_argument("--model-slug", default="DeepSeek-R1-Distill-Qwen-7B-Uncensored-Reasoner.i1-Q4_K_S")
    parser.add_argument("--platform", default="ollama")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--num-predict", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--requests-per-worker", type=int, default=4)
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument("--output-suffix", default="")
    parser.add_argument("--output-dir", default="benchmarks/results")
    parser.add_argument("--gpu-layers", help="Offload matrix, e.g. 0,8,-1 (unloads the selected model between modes)")
    parser.add_argument("--num-ctx", type=int, default=2048)
    parser.add_argument("--keep-alive", default="10m")
    parser.add_argument("--latency-budget", type=float, default=10.0)
    parser.add_argument("--representative-turns", action="store_true", help="Cycle three synthetic support prompts")
    args = parser.parse_args()
    concurrency_levels = [int(part.strip()) for part in args.concurrency.split(",") if part.strip()]
    if not concurrency_levels or min(concurrency_levels) < 1 or args.requests_per_worker < 1:
        parser.error("Concurrency and requests-per-worker must be positive")
    if args.num_ctx < 512 or args.num_predict < 1 or args.timeout <= 0 or args.latency_budget <= 0:
        parser.error("Invalid context, token, timeout, or latency budget")
    if args.gpu_layers is not None:
        try:
            passed = _run_offload_matrix(args, concurrency_levels)
        except (ValueError, OSError) as exc:
            parser.exit(1, f"Offload benchmark failed: {exc}\n")
        sys.exit(0 if passed else 1)

    payload = {
        "model": args.model_tag,
        "prompt": args.prompt,
        "stream": False,
        "keep_alive": args.keep_alive,
        "options": {
            "temperature": 0,
            "num_predict": args.num_predict,
            "num_ctx": args.num_ctx,
        },
    }

    warm = _request_once(args.url, payload, args.timeout)

    rows: List[RunMetrics] = []
    error_map: Dict[int, Dict[str, int]] = {}
    for conc in concurrency_levels:
        out = _run_profile(args.url, payload, args.timeout, conc, args.requests_per_worker)
        rows.append(out["metrics"])
        error_map[conc] = out["errors"]

    decision = _choose_runtime_decision(rows)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.output_suffix.strip()}" if args.output_suffix.strip() else ""
    filename = f"GGUF_concurrency_bnechmark_{args.model_slug}_{args.platform}{suffix}.md"
    output_file = output_dir / filename

    _render_markdown(
        output_file=output_file,
        model_name_slug=args.model_slug,
        model_tag=args.model_tag,
        platform_name=args.platform,
        host_desc=f"{platform.system()} {platform.machine()} ({platform.platform()})",
        load_profile=f"concurrency={concurrency_levels}, requests_per_worker={args.requests_per_worker}, num_predict={args.num_predict}",
        warmup_ok=warm["ok"],
        warmup_latency_s=warm["latency_s"],
        rows=rows,
        error_map=error_map,
        decision=decision,
    )
    print(output_file)


if __name__ == "__main__":
    main()
