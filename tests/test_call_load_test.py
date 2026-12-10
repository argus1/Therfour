"""Unit tests for the synthetic multi-caller load-test harness (no models needed)."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "call_load_test", Path(__file__).resolve().parents[1] / "scripts/call_load_test.py",
)
load_test = importlib.util.module_from_spec(SPEC)
sys.modules["call_load_test"] = load_test
SPEC.loader.exec_module(load_test)


def test_percentile_interpolates_and_handles_empty():
    assert load_test.percentile([], 0.5) == 0.0
    assert load_test.percentile([1.0], 0.95) == 1.0
    assert load_test.percentile([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(2.5)


def test_callers_overlap_and_all_turns_complete():
    active = peak = 0

    async def stt():
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)
        active -= 1

    async def llm(index):
        return f"reply {index}"

    async def tts(text):
        return text

    result = asyncio.run(load_test.run_level(4, 3, stt=stt, llm=llm, tts=tts))
    report = result.report()
    assert peak == 4
    assert report["turns_completed"] == 12 and report["turns_failed"] == 0
    assert report["stages"]["stt"]["count"] == 12


def test_failures_are_counted_per_stage_and_skip_the_turn():
    async def stt():
        return None

    async def llm(index):
        if index == 0:
            raise TimeoutError("slow")
        return "ok"

    async def tts(text):
        return text

    report = asyncio.run(load_test.run_level(2, 2, stt=stt, llm=llm, tts=tts)).report()
    assert report["failures"] == {"llm:TimeoutError": 1}
    assert report["turns_completed"] == 3 and report["turns_failed"] == 1
    assert "tts" in report["stages"] and report["stages"]["tts"]["count"] == 3


def test_argument_validation():
    with pytest.raises(SystemExit):
        load_test.parse_args(["--callers", "0"])
    assert load_test.parse_args(["--callers", "2", "4"]).callers == [2, 4]
