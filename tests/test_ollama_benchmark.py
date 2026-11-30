"""Deterministic Ollama benchmark checks without models, GPU, or a server."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from benchmarks import ollama_concurrency_benchmark as benchmark


@pytest.mark.parametrize("body,ok", [
    ({"response": "hello", "done": True, "eval_count": 4}, True),
    ({"response": "", "done": True}, False),
    ({"response": "partial", "done": False}, False),
    ({"error": "out of memory"}, False),
])
def test_request_requires_nonempty_completed_generation(body, ok):
    with patch.object(benchmark.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(body).encode())):
        result = benchmark._request_once("http://localhost/api/generate", {}, 5)
    assert result["ok"] is ok
    assert bool(result["error"]) is not ok


@pytest.mark.parametrize("resident,mode", [
    ({"size": 100, "size_vram": 0}, "cpu"),
    ({"size": 100, "size_vram": 40}, "partial"),
    ({"size": 100, "size_vram": 100}, "gpu"),
    ({"size": 100, "size_vram": 120}, "gpu"),
    ({"error": "unavailable"}, "unknown"),
])
def test_observed_mode_is_based_on_residency_not_requested_layers(resident, mode):
    assert benchmark._observed_mode(resident) == mode


def test_profile_cycles_prompts_and_records_failures():
    def respond(_url, payload, _timeout):
        return {"ok": payload["prompt"] != "second", "latency_s": 0.1, "error": "test"}

    with patch.object(benchmark, "_request_once", side_effect=respond):
        result = benchmark._run_profile("url", {"prompt": "original"}, 5, 1, 3, ["first", "second"])
    assert result["metrics"].success == 2
    assert result["metrics"].failures == 1
    assert result["errors"] == {"test": 1}
    assert sorted(sample["prompt"] for sample in result["samples"]) == ["first", "first", "second"]


def test_gpu_sampler_retains_memory_and_utilization_peaks():
    sampler = benchmark.GPUSampler()
    sampler.samples = [
        {"devices": [{"uuid": "gpu", "name": "Test GPU", "used_mib": 20, "utilization_pct": 10}]},
        {"devices": [{"uuid": "gpu", "name": "Test GPU", "used_mib": 10, "utilization_pct": 90}]},
    ]
    assert sampler.summary()["peak_devices"][0]["used_mib"] == 20
    assert sampler.summary()["peak_devices"][0]["utilization_pct"] == 90


def test_missing_nvidia_smi_is_reported_not_fabricated():
    with patch.object(benchmark.subprocess, "run", side_effect=FileNotFoundError("no nvidia-smi")):
        result = benchmark._gpu_snapshot()
    assert result["devices"] == []
    assert "no nvidia-smi" in result["error"]


@pytest.mark.parametrize("actual_mode,ok,latency,done_reason,passes", [
    ("gpu", True, 0.1, "stop", True),
    ("cpu", True, 0.1, "stop", False),
    ("unknown", True, 0.1, "stop", False),
    ("gpu", False, 0.1, "stop", False),
    ("gpu", True, 11, "stop", False),
    ("gpu", True, 0.1, "length", False),
])
def test_matrix_unloads_and_enforces_guards(tmp_path, actual_mode, ok, latency, done_reason, passes):
    args = SimpleNamespace(gpu_layers="-1", url="http://localhost/api/generate",
                           model_tag="test:latest", representative_turns=True, prompt="hello",
                           timeout=5, keep_alive="10m", num_predict=96, num_ctx=2048,
                           requests_per_worker=3, latency_budget=10, output_dir=str(tmp_path),
                           output_suffix="", model_slug="test.v1")
    resident = {"size": 100, "size_vram": 100 if actual_mode == "gpu" else 0}
    if actual_mode == "unknown":
        resident = {"error": "missing"}
    with (patch.object(benchmark, "_api_json", return_value={}) as api,
          patch.object(benchmark, "_optional_api", return_value={}),
          patch.object(benchmark, "_gpu_snapshot", return_value={"devices": []}),
          patch.object(benchmark, "_residency", return_value=resident),
          patch.object(benchmark, "_request_once", return_value={
              "ok": ok, "latency_s": latency, "error": "" if ok else "failed", "done_reason": done_reason,
          })):
        assert benchmark._run_offload_matrix(args, [1]) is passes
    api.assert_called_once_with(args.url, "generate", {"model": "test:latest", "keep_alive": 0}, 5)
    report = json.loads((tmp_path / "ollama_offload_test.v1.json").read_text())
    assert report["profiles"][0]["offload_matches"] is (actual_mode == "gpu")
    assert report["profiles"][0]["latency_and_offload_pass"] is passes
    assert len(report["profiles"][0]["samples"]) == 3
    assert (tmp_path / "ollama_offload_test.v1.md").is_file()