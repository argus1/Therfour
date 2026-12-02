"""CPU-only viewer coverage; run with --noconftest (no API/model startup)."""

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest


ROOT = Path(__file__).resolve().parents[1]
SECRET = "PRIVATE-transcript-token"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cli(monkeypatch):
    telemetry = load_module("viewer_telemetry", ROOT / "app/services/gpu_telemetry.py")
    monkeypatch.setattr(telemetry.subprocess, "run", Mock(side_effect=AssertionError("No GPU queries")))
    monkeypatch.setattr(telemetry, "GPUSampler", Mock(side_effect=AssertionError("No sampler")))
    with monkeypatch.context() as scoped:
        scoped.setitem(sys.modules, "app.services.gpu_telemetry", telemetry)
        scoped.setattr(sys, "path", list(sys.path))
        module = load_module("viewer_cli", ROOT / "scripts/gpu_telemetry.py")
    return module


def record(**overrides):
    value = {
        "schema_version": 1, "elapsed_s": 1.25, "status": "ok",
        "devices": [{"index": 0, "name": "GPU primary", "utilization_pct": 75,
                     "memory_used_mib": 1024, "memory_total_mib": 11264,
                     "temperature_c": 63, "pstate": "P2", "health": "no_ecc_errors_reported"}],
        "activity": {phase: {"active": 1, "completed": 2} for phase in
                     ("call", "turn", "stt", "llm", "tts")},
        "transcript": SECRET,
    }
    value.update(overrides)
    return value


def test_normalized_summary_allowlists_values_and_removes_controls(cli):
    value = record()
    value["devices"][0].update(name="GPU\x1b\n\r\t\x00\x9b\u202e" + "x" * 200,
                                pstate=SECRET, health=SECRET, extra=SECRET)
    value["activity"][SECRET] = {"active": SECRET}
    sample = cli.viewer_sample(value)
    line = cli.terminal_line(sample)
    assert sample["devices"][0]["name"] == "GPU" + "x" * 97
    assert "health=limited" in line and "call:1/2" in line
    assert SECRET not in line
    assert all(c.isprintable() for c in line)
    assert SECRET not in cli.terminal_line(cli.viewer_sample(record(devices=[], status={SECRET: SECRET})))


@pytest.mark.parametrize("bad", [SECRET, {}, [], True, -1, float("nan"), float("inf"),
                                  -float("inf"), 10**400])
def test_numeric_fields_are_finite_numbers_not_arbitrary_content(cli, bad):
    value = record()
    value["devices"][0].update(utilization_pct=bad, memory_used_mib=bad,
                                memory_total_mib=bad, temperature_c=bad)
    value["activity"]["stt"] = {"active": bad, "completed": bad}
    sample = cli.viewer_sample(value)
    assert sample["devices"][0]["utilization_pct"] is None
    assert sample["activity"]["stt"] == {"active": 0, "completed": 0}
    assert SECRET not in cli.terminal_line(sample)
    assert cli.viewer_sample(record(elapsed_s=bad)) is None
    value["devices"][0]["index"] = bad
    assert cli.viewer_sample(value)["devices"] == []


@pytest.mark.parametrize("value", [None, [], SECRET, {}, {"schema_version": True},
                                    record(schema_version=2)])
def test_invalid_schema_skipped(cli, value):
    assert cli.viewer_sample(value) is None


def test_malformed_nested_fields_and_device_count_are_bounded(cli):
    assert cli.viewer_sample(record(activity=SECRET, devices=SECRET))["devices"] == []
    assert len(cli.viewer_sample(record(devices=record()["devices"] * 100))["devices"]) == 32
    sample = cli.viewer_sample(record(activity={"stt": []}, devices=[None, {"index": 1.5}]))
    assert sample["devices"] == []
    assert sample["activity"]["stt"] == {"active": 0, "completed": 0}


@pytest.mark.asyncio
async def test_follow_growing_partial_file_keeps_event_loop_responsive(cli, tmp_path, capsys):
    path = tmp_path / "private.jsonl"
    line = json.dumps(record()).encode() + b"\n"
    path.write_bytes(line[:25])
    original = path.read_bytes()
    task = asyncio.create_task(cli.follow(SimpleNamespace(follow=path, duration=0.25)))
    ticks = 0
    for _ in range(5):
        await asyncio.sleep(0.01)
        ticks += 1
    assert not task.done()
    assert capsys.readouterr().out == ""
    with path.open("ab") as stream:
        stream.write(line[25:] + json.dumps(record(elapsed_s=2)).encode() + b"\n")
    await asyncio.wait_for(task, 2)
    output = capsys.readouterr().out
    assert ticks == 5 and len(output.splitlines()) == 2
    assert "GPU0 GPU primary 75% VRAM 1024/11264MiB" in output
    assert SECRET not in output
    assert path.read_bytes() == original + line[25:] + json.dumps(record(elapsed_s=2)).encode() + b"\n"
    cli.GPUSampler.assert_not_called()


@pytest.mark.asyncio
async def test_follow_skips_bad_and_oversized_records_recovers(cli, tmp_path, capsys):
    path = tmp_path / "private.jsonl"
    path.write_bytes(b"not-json " + SECRET.encode() + b"\n\xff\n" +
                     b"[" * 2000 + b"\n" +
                     b"x" * (cli.MAX_LINE_BYTES * 3) + b"\n" +
                     json.dumps(record()).encode() + b"\n" + b"unfinished")
    await cli.follow(SimpleNamespace(follow=path, duration=0.05))
    output = capsys.readouterr()
    assert len(output.out.splitlines()) == 1
    assert SECRET not in output.out + output.err


@pytest.mark.parametrize("kind", ["symlink", "dangling", "parent_symlink", "directory", "fifo", "missing"])
def test_follow_refuses_unsafe_paths_without_blocking(cli, tmp_path, kind):
    target = tmp_path / "target"
    target.write_text(SECRET)
    path = tmp_path / "input"
    if kind == "symlink":
        path.symlink_to(target)
    elif kind == "dangling":
        path.symlink_to(tmp_path / "absent")
    elif kind == "parent_symlink":
        path.symlink_to(tmp_path, target_is_directory=True)
        path = path / "target"
    elif kind == "directory":
        path.mkdir()
    elif kind == "fifo":
        os.mkfifo(path)
    with pytest.raises((OSError, ValueError)):
        cli.open_follow_file(path)
    assert target.read_text() == SECRET


@pytest.mark.parametrize("argv", [[], ["--output", "x", "--follow", "y"],
                                  ["--follow", "x", "--local-call"]])
def test_cli_mode_validation(cli, monkeypatch, argv):
    capture = AsyncMock()
    follow = AsyncMock()
    monkeypatch.setattr(cli, "capture", capture)
    monkeypatch.setattr(cli, "follow", follow)
    monkeypatch.setattr(sys, "argv", ["gpu_telemetry", *argv])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 2
    capture.assert_not_called()
    follow.assert_not_called()


@pytest.mark.parametrize("error,expected", [(None, 0), (RuntimeError(SECRET), 1), (KeyboardInterrupt(), 130)])
def test_cli_follow_dispatch_and_generic_failure(cli, monkeypatch, capsys, error, expected):
    follow = AsyncMock(side_effect=error)
    capture = AsyncMock()
    monkeypatch.setattr(cli, "follow", follow)
    monkeypatch.setattr(cli, "capture", capture)
    monkeypatch.setattr(sys, "argv", ["gpu_telemetry", "--follow", SECRET, "--duration", "0.01"])
    assert cli.main() == expected
    assert follow.call_args.args[0].follow == Path(SECRET)
    capture.assert_not_called()
    output = capsys.readouterr()
    assert SECRET not in output.out + output.err
    assert ("Viewer failed;" in output.err) == (expected == 1)