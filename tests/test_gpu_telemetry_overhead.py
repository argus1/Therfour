"""CPU-safe overhead methodology and numeric-artifact privacy checks."""

import importlib.util
import json
import logging
from pathlib import Path
import stat
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest


@pytest.fixture
def benchmark():
    path = Path(__file__).resolve().parents[1] / "benchmarks/gpu_telemetry_overhead.py"
    spec = importlib.util.spec_from_file_location("telemetry_overhead_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("latency,passed", [(1.02, True), (1.2, False)])
def test_summary_uses_both_turns_and_enforces_threshold(benchmark, latency, passed):
    runs = [{"sampling": False, "turn_latency_s": [1.0, 1.0]},
            {"sampling": True, "turn_latency_s": [latency, latency]}]
    summary = benchmark.summarize(runs, 5)
    assert summary["median_change_pct"] == pytest.approx((latency - 1) * 100)
    assert summary["within_limit"] is passed


@pytest.mark.asyncio
async def test_compare_balances_order_excludes_warmup_and_exports_no_content(benchmark, monkeypatch, tmp_path):
    secret = "private transcript/token/audio"
    calls = []
    sampling = False

    async def validate(timeout):
        calls.append(sampling)
        return {"completed_turns": 2, "call_stop_processed": True, "caller": secret,
                "turns": [{"latency_s": 1.0, "caller_transcript": secret},
                          {"latency_s": 1.0, "assistant_reply": secret}]}

    validator = ModuleType("scripts.validate_local_audio_call")
    validator.validate = validate
    monkeypatch.setitem(sys.modules, "scripts.validate_local_audio_call", validator)

    class Sampler:
        error = None

        def __init__(self, path, interval):
            assert path.parent == tmp_path
            assert interval == 1

        def __enter__(self):
            nonlocal sampling
            sampling = True
            return self

        def __exit__(self, *exc):
            nonlocal sampling
            sampling = False

    monkeypatch.setattr(benchmark, "GPUSampler", Sampler)
    previous = logging.root.manager.disable
    args = SimpleNamespace(timeout=2, pairs=2, output_dir=tmp_path, interval=1, limit_pct=5)
    summary = await benchmark.compare(args)
    assert calls == [False, False, True, True, False]
    assert len(summary["runs"]) == 4
    assert summary["within_limit"]
    assert logging.root.manager.disable == previous
    output = tmp_path / "overhead.json"
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    assert secret not in output.read_text()
    assert json.loads(output.read_text()) == summary
    with pytest.raises(FileExistsError):
        await benchmark.compare(args)


@pytest.mark.asyncio
async def test_compare_restores_logging_on_validation_failure(benchmark, monkeypatch, tmp_path):
    validator = ModuleType("scripts.validate_local_audio_call")
    validator.validate = AsyncMock(side_effect=RuntimeError("private content"))
    monkeypatch.setitem(sys.modules, "scripts.validate_local_audio_call", validator)
    previous = logging.root.manager.disable
    with pytest.raises(RuntimeError):
        await benchmark.compare(SimpleNamespace(timeout=2))
    assert logging.root.manager.disable == previous
    assert list(tmp_path.iterdir()) == []