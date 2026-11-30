"""CPU-only telemetry tests; run with --noconftest to avoid app/model startup.

Modules are loaded directly so collecting this file does not import the API,
inference services, or model validators.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
from pathlib import Path
import stat
import subprocess
import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest


ROOT = Path(__file__).resolve().parents[1]
SECRET = "PRIVATE-call-transcript-token"
CSV = '0, "GPU, primary", 75, 1024, 11264, 63, P2, 0\n'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def telemetry(monkeypatch):
    module = load_module("isolated_gpu_telemetry", ROOT / "app/services/gpu_telemetry.py")
    # Fail closed: an unconfigured subprocess must never query the host GPU.
    monkeypatch.setattr(module.subprocess, "run", Mock(side_effect=AssertionError("Unexpected subprocess")))
    yield module
    assert all(values["active"] == 0 for values in module.activity.snapshot().values())


@pytest.fixture
def cli(monkeypatch, telemetry):
    with monkeypatch.context() as scoped:
        scoped.setitem(sys.modules, "app.services.gpu_telemetry", telemetry)
        scoped.setattr(sys, "path", list(sys.path))
        module = load_module("isolated_gpu_telemetry_cli", ROOT / "scripts/gpu_telemetry.py")
    return module


def mock_csv(monkeypatch, telemetry, stdout=CSV, returncode=0, stderr=""):
    run = Mock(return_value=subprocess.CompletedProcess([], returncode, stdout, stderr))
    monkeypatch.setattr(telemetry.subprocess, "run", run)
    return run


def sample(telemetry, devices=None, status="ok"):
    return {"elapsed_s": 1.25, "status": status, "devices": devices or [],
            "activity": telemetry.activity.snapshot(), "untrusted": SECRET}


def test_gpu_csv_multiple_devices_and_shell_free_bounded_query(monkeypatch, telemetry):
    run = mock_csv(monkeypatch, telemetry, CSV + "1, GPU secondary, 0, 0, 8192, 40, P8, 2\n")
    result = telemetry.gpu_snapshot(timeout=0.25)
    assert result["source"] == "nvidia-smi"
    assert result["status"] == "ok"
    assert result["query_ms"] >= 0
    assert result["devices"] == [
        {"index": 0, "name": "GPU, primary", "utilization_pct": 75.0,
         "memory_used_mib": 1024.0, "memory_total_mib": 11264.0,
         "temperature_c": 63.0, "pstate": "P2", "ecc_uncorrected_volatile": 0.0,
         "health": "no_ecc_errors_reported"},
        {"index": 1, "name": "GPU secondary", "utilization_pct": 0.0,
         "memory_used_mib": 0.0, "memory_total_mib": 8192.0,
         "temperature_c": 40.0, "pstate": "P8", "ecc_uncorrected_volatile": 2.0,
         "health": "ecc_errors"},
    ]
    run.assert_called_once_with(
        ["nvidia-smi", "--query-gpu=" + ",".join(telemetry.QUERY),
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=0.25, check=False,
    )


@pytest.mark.parametrize("value", ["N/A", "[Not Supported]", "nan", "inf", "-1", "garbage", ""])
def test_unsupported_or_invalid_numbers_are_null_not_healthy(monkeypatch, telemetry, value):
    mock_csv(monkeypatch, telemetry, f"0, GPU, {value}, {value}, {value}, {value}, N/A, {value}\n")
    device = telemetry.gpu_snapshot()["devices"][0]
    for key in ("utilization_pct", "memory_used_mib", "memory_total_mib", "temperature_c",
                "pstate", "ecc_uncorrected_volatile"):
        assert device[key] is None
    assert device["health"] == "limited"
    json.dumps(device, allow_nan=False)


@pytest.mark.parametrize("bad_row", ["malformed", "x, GPU, 1, 2, 3, 4, P0, 0", "0, GPU, 1"])
def test_malformed_rows_flag_status_but_preserve_valid_devices(monkeypatch, telemetry, bad_row):
    mock_csv(monkeypatch, telemetry, bad_row + "\n" + CSV)
    result = telemetry.gpu_snapshot()
    assert result["status"] == "invalid_output"
    assert len(result["devices"]) == 1


@pytest.mark.parametrize("stdout,status", [("", "no_devices"), ("\n", "invalid_output"),
                                            ("bad\n", "invalid_output")])
def test_empty_and_invalid_output(monkeypatch, telemetry, stdout, status):
    mock_csv(monkeypatch, telemetry, stdout)
    result = telemetry.gpu_snapshot()
    assert result["status"] == status
    assert result["devices"] == []


def test_device_labels_are_bounded_and_control_characters_removed(monkeypatch, telemetry):
    mock_csv(monkeypatch, telemetry, f'0, "GPU\x1b\t' + "x" * 120 + '", 1, 2, 3, 4, P99, 0\n')
    device = telemetry.gpu_snapshot()["devices"][0]
    assert device["name"] == "GPU" + "x" * 97
    assert device["pstate"] is None


@pytest.mark.parametrize("error,status", [
    (FileNotFoundError(SECRET), "unavailable"),
    (subprocess.TimeoutExpired(SECRET, 0.1, output=SECRET, stderr=SECRET), "timeout"),
    (OSError(SECRET), "query_failed"),
    (UnicodeError(SECRET), "query_failed"),
])
def test_query_errors_do_not_leak_content(monkeypatch, telemetry, capsys, error, status):
    monkeypatch.setattr(telemetry.subprocess, "run", Mock(side_effect=error))
    result = telemetry.gpu_snapshot()
    assert result["status"] == status
    assert result["devices"] == []
    assert SECRET not in json.dumps(result)
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_nonzero_exit_does_not_parse_stdout_or_leak_stderr(monkeypatch, telemetry, capsys):
    mock_csv(monkeypatch, telemetry, CSV + SECRET, returncode=1, stderr=SECRET)
    result = telemetry.gpu_snapshot()
    assert result["status"] == "query_failed"
    assert result["devices"] == []
    assert SECRET not in json.dumps(result)
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_snapshot_is_detached_and_has_only_fixed_counters(telemetry):
    snapshot = telemetry.activity.snapshot()
    assert tuple(snapshot) == telemetry.PHASES
    assert all(values == {"active": 0, "completed": 0, "failed": 0, "elapsed_ms": 0.0}
               for values in snapshot.values())
    snapshot["stt"]["active"] = 42
    assert telemetry.activity.snapshot()["stt"]["active"] == 0
    with pytest.raises(ValueError, match="Unknown telemetry phase"):
        telemetry.track(SECRET)


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_decorator_preserves_args_result_metadata_without_recording_content(telemetry, enabled):
    telemetry.activity.enabled = enabled
    result = object()

    @telemetry.track("stt")
    async def operation(arg, *, keyword):
        """Original documentation."""
        assert arg == keyword == SECRET
        assert telemetry.activity.snapshot()["stt"]["active"] == int(enabled)
        return result

    assert await operation(SECRET, keyword=SECRET) is result
    assert operation.__name__ == "operation"
    assert operation.__doc__ == "Original documentation."
    values = telemetry.activity.snapshot()["stt"]
    assert values["active"] == values["failed"] == 0
    assert values["completed"] == int(enabled)
    assert values["elapsed_ms"] >= 0
    assert SECRET not in json.dumps(telemetry.activity.snapshot())


@pytest.mark.asyncio
async def test_decorator_exception_identity_and_privacy(telemetry, capsys):
    telemetry.activity.enabled = True
    error = RuntimeError(SECRET)

    @telemetry.track("llm")
    async def operation():
        raise error

    with pytest.raises(RuntimeError) as caught:
        await operation()
    assert caught.value is error
    values = telemetry.activity.snapshot()["llm"]
    assert (values["active"], values["completed"], values["failed"]) == (0, 1, 1)
    assert SECRET not in json.dumps(telemetry.activity.snapshot())
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


@pytest.mark.asyncio
async def test_cancellation_resets_active_even_after_telemetry_disabled(telemetry):
    telemetry.activity.enabled = True
    entered = asyncio.Event()

    @telemetry.track("tts")
    async def operation(content):
        entered.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(operation(SECRET))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert telemetry.activity.snapshot()["tts"]["active"] == 1
        telemetry.activity.enabled = False
    finally:
        task.cancel(SECRET)
        with pytest.raises(asyncio.CancelledError):
            await task
    values = telemetry.activity.snapshot()["tts"]
    assert (values["active"], values["completed"], values["failed"]) == (0, 1, 1)
    assert SECRET not in json.dumps(telemetry.activity.snapshot())


@pytest.mark.asyncio
async def test_overlapping_operations_count_active_and_finish_independently(telemetry):
    telemetry.activity.enabled = True
    release = asyncio.Event()
    both_entered = asyncio.Event()

    @telemetry.track("turn")
    async def operation():
        if telemetry.activity.snapshot()["turn"]["active"] == 2:
            both_entered.set()
        await release.wait()

    tasks = [asyncio.create_task(operation()) for _ in range(2)]
    try:
        await asyncio.wait_for(both_entered.wait(), 2)
        assert telemetry.activity.snapshot()["turn"]["active"] == 2
    finally:
        release.set()
        await asyncio.gather(*tasks)
    values = telemetry.activity.snapshot()["turn"]
    assert (values["active"], values["completed"], values["failed"]) == (0, 2, 0)


@pytest.mark.parametrize("interval,max_samples", [(0.49, 1), (float("nan"), 1),
                                                  (float("inf"), 1), (1, 0), (1, -1)])
def test_sampler_rejects_invalid_limits(telemetry, tmp_path, interval, max_samples):
    with pytest.raises(ValueError):
        telemetry.GPUSampler(tmp_path / "capture.jsonl", interval, max_samples)


def test_sampler_natural_completion_is_bounded_private_jsonl(monkeypatch, telemetry, tmp_path):
    run = mock_csv(monkeypatch, telemetry)
    output = tmp_path / "capture.jsonl"
    sampler = telemetry.GPUSampler(output, interval=0.5, max_samples=3)
    # Keep the actual sampler thread, but eliminate interval delays in this test.
    monkeypatch.setattr(sampler.stop_event, "wait", Mock(return_value=False))
    with sampler:
        sampler.thread.join(3)
        assert not sampler.thread.is_alive()
    assert sampler.error is None
    assert sampler.file.closed
    assert telemetry.activity.enabled is False
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(records) == run.call_count == 3
    assert all(record["schema_version"] == 1 and record["status"] == "ok" for record in records)
    assert all(record["timestamp_utc"].endswith("+00:00") for record in records)
    assert [record["elapsed_s"] for record in records] == sorted(record["elapsed_s"] for record in records)
    assert all(record["activity"] == telemetry.activity.snapshot() for record in records)


@pytest.mark.parametrize("kind", ["existing", "symlink", "dangling_symlink"])
def test_sampler_refuses_existing_paths_and_symlinks(monkeypatch, telemetry, tmp_path, kind):
    run = mock_csv(monkeypatch, telemetry)
    target = tmp_path / "target"
    output = tmp_path / "capture.jsonl"
    if kind == "existing":
        output.write_text(SECRET)
    else:
        if kind == "symlink":
            target.write_text(SECRET)
        output.symlink_to(target)
    with pytest.raises(OSError):
        with telemetry.GPUSampler(output):
            pytest.fail("Unsafe path accepted")
    assert telemetry.activity.enabled is False
    run.assert_not_called()
    if kind == "existing":
        assert output.read_text() == SECRET
    elif kind == "symlink":
        assert output.is_symlink() and target.read_text() == SECRET
    else:
        assert output.is_symlink() and not target.exists()


@pytest.mark.asyncio
async def test_real_sampler_slow_query_does_not_block_asyncio(monkeypatch, telemetry, tmp_path):
    entered = threading.Event()
    release = threading.Event()
    thread_ids = []

    def slow_query(*args, **kwargs):
        thread_ids.append(threading.get_ident())
        entered.set()
        assert release.wait(5), "Test failed to release simulated GPU query"
        return subprocess.CompletedProcess([], 0, CSV, "")

    monkeypatch.setattr(telemetry.subprocess, "run", slow_query)
    sampler = telemetry.GPUSampler(tmp_path / "capture.jsonl", interval=0.5, max_samples=1)
    with sampler:
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            ticks = []

            async def heartbeat():
                for tick in range(5):
                    await asyncio.sleep(0.01)
                    ticks.append(tick)

            await asyncio.wait_for(heartbeat(), 1)
            assert len(ticks) == 5
            assert not release.is_set()
            assert thread_ids == [sampler.thread.ident]
            assert thread_ids[0] != threading.get_ident()
        finally:
            release.set()
    assert not sampler.thread.is_alive()
    assert sampler.error is None


def test_shutdown_never_exceeds_max_samples(monkeypatch, telemetry, tmp_path):
    queried = threading.Event()

    def query(*args, **kwargs):
        queried.set()
        return subprocess.CompletedProcess([], 0, CSV, "")

    monkeypatch.setattr(telemetry.subprocess, "run", query)
    output = tmp_path / "capture.jsonl"
    with telemetry.GPUSampler(output, interval=60, max_samples=1) as sampler:
        assert queried.wait(2)
    assert sampler.error is None
    assert len(output.read_text().splitlines()) <= 1


def test_sampler_write_failure_is_generic_and_resets_enabled(monkeypatch, telemetry, tmp_path):
    sampler = telemetry.GPUSampler(tmp_path / "capture.jsonl")
    monkeypatch.setattr(sampler, "_sample", Mock(side_effect=OSError(SECRET)))
    with sampler:
        sampler.thread.join(2)
    assert not sampler.thread.is_alive()
    assert sampler.error == "telemetry_write_failed"
    assert sampler.file.closed
    assert telemetry.activity.enabled is False
    assert SECRET not in sampler.error


def test_sampler_fdopen_failure_closes_raw_descriptor(monkeypatch, telemetry, tmp_path):
    descriptors = []

    def fail(fd, *args, **kwargs):
        descriptors.append(fd)
        raise OSError(SECRET)

    monkeypatch.setattr(telemetry.os, "fdopen", fail)
    with pytest.raises(OSError):
        with telemetry.GPUSampler(tmp_path / "capture.jsonl"):
            pytest.fail("Expected setup failure")
    with pytest.raises(OSError):
        telemetry.os.fstat(descriptors[0])
    assert not telemetry.activity.enabled


def test_sampler_thread_start_failure_closes_file_and_disables(monkeypatch, telemetry, tmp_path):
    monkeypatch.setattr(telemetry.threading.Thread, "start", Mock(side_effect=RuntimeError(SECRET)))
    sampler = telemetry.GPUSampler(tmp_path / "capture.jsonl")
    with pytest.raises(RuntimeError):
        sampler.__enter__()
    assert sampler.file.closed
    assert not telemetry.activity.enabled


def test_sampler_exclusive_owner_and_context_exception_propagates(monkeypatch, telemetry, tmp_path):
    mock_csv(monkeypatch, telemetry)
    first = telemetry.GPUSampler(tmp_path / "first.jsonl", interval=60)
    second_path = tmp_path / "second.jsonl"
    error = RuntimeError(SECRET)
    with pytest.raises(RuntimeError) as caught:
        with first:
            with pytest.raises(RuntimeError, match="Only one telemetry sampler"):
                with telemetry.GPUSampler(second_path):
                    pytest.fail("Second owner accepted")
            raise error
    assert caught.value is error
    assert not second_path.exists()
    assert not first.thread.is_alive()
    assert telemetry.activity.enabled is False


def test_terminal_summary_has_only_fixed_fields(monkeypatch, telemetry):
    mock_csv(monkeypatch, telemetry)
    telemetry.activity.counters["stt"].update(completed=3, failed=1)
    record = sample(telemetry, telemetry.gpu_snapshot()["devices"])
    line = telemetry.terminal_line(record)
    assert "1.2s GPU0 GPU, primary 75.0% VRAM 1024.0/11264.0MiB 63.0C P2" in line
    assert "health=no_ecc_errors_reported" in line
    assert "active/completed call:0/0 turn:0/0 stt:0/3 llm:0/0 tts:0/0" in line
    assert SECRET not in line


def test_terminal_summary_without_devices_shows_status(telemetry):
    assert "timeout | active/completed" in telemetry.terminal_line(sample(telemetry, status="timeout"))


def test_sampler_present_prints_terminal_summary(monkeypatch, telemetry, tmp_path, capsys):
    mock_csv(monkeypatch, telemetry)
    sampler = telemetry.GPUSampler(tmp_path / "capture.jsonl", max_samples=1, present=True)
    monkeypatch.setattr(sampler.stop_event, "wait", Mock(return_value=False))
    with sampler:
        sampler.thread.join(2)
    assert sampler.error is None
    records = [json.loads(line) for line in sampler.output.read_text().splitlines()]
    assert capsys.readouterr().out == telemetry.terminal_line(records[0]) + "\n"


@pytest.fixture
def fake_sampler(monkeypatch, cli):
    instance = SimpleNamespace(stop_event=SimpleNamespace(wait=Mock(return_value=False)), error=None)
    context = Mock()
    context.__enter__ = Mock(return_value=instance)
    context.__exit__ = Mock(return_value=False)
    factory = Mock(return_value=context)
    monkeypatch.setattr(cli, "GPUSampler", factory)
    return factory, instance


def args(tmp_path, **overrides):
    values = dict(output=tmp_path / "capture.jsonl", interval=0.5, max_samples=2,
                  duration=0.01, local_call=False, timeout=2)
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.asyncio
async def test_cli_standalone_capture_forwards_limits(cli, fake_sampler, tmp_path):
    factory, instance = fake_sampler
    options = args(tmp_path)
    await cli.capture(options)
    factory.assert_called_once_with(options.output, 0.5, 2, present=True)
    instance.stop_event.wait.assert_called_once_with(0.01)


@pytest.mark.asyncio
async def test_cli_surfaces_sampler_failure(cli, fake_sampler, tmp_path):
    _, instance = fake_sampler
    instance.error = "telemetry_write_failed"
    with pytest.raises(RuntimeError, match="^telemetry_write_failed$"):
        await cli.capture(args(tmp_path))


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
async def test_cli_local_call_uses_stub_and_never_prints_transcript(
    monkeypatch, cli, fake_sampler, tmp_path, capsys, fails,
):
    validator = ModuleType("scripts.validate_local_audio_call")
    error = RuntimeError(SECRET)

    async def validate(timeout):
        assert timeout == 2
        assert logging.root.manager.disable == logging.CRITICAL
        if fails:
            raise error
        return {"completed_turns": 1, "turns": [{"latency_s": 0.25, "transcript": SECRET}]}

    validator.validate = validate
    monkeypatch.setitem(sys.modules, "scripts.validate_local_audio_call", validator)
    previous = logging.root.manager.disable
    logging.disable(logging.NOTSET)
    try:
        if fails:
            with pytest.raises(RuntimeError) as caught:
                await cli.capture(args(tmp_path, local_call=True))
            assert caught.value is error
        else:
            await cli.capture(args(tmp_path, local_call=True))
        assert logging.root.manager.disable == logging.NOTSET
    finally:
        logging.disable(previous)
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err
    if not fails:
        assert "Synthetic call: 1 turns; latency_s=[0.25]" in captured.out
    fake_sampler[1].stop_event.wait.assert_not_called()


@pytest.mark.asyncio
async def test_cli_local_call_preserves_previous_logging_configuration(monkeypatch, cli, fake_sampler, tmp_path):
    validator = ModuleType("scripts.validate_local_audio_call")
    validator.validate = AsyncMock(return_value={"completed_turns": 0, "turns": []})
    monkeypatch.setitem(sys.modules, "scripts.validate_local_audio_call", validator)
    previous = logging.root.manager.disable
    logging.disable(logging.ERROR)
    try:
        await cli.capture(args(tmp_path, local_call=True))
        assert logging.root.manager.disable == logging.ERROR
    finally:
        logging.disable(previous)


@pytest.mark.parametrize("error,expected", [(None, 0), (RuntimeError(SECRET), 1), (KeyboardInterrupt(), 130)])
def test_cli_main_exit_codes_and_sanitized_errors(monkeypatch, cli, tmp_path, capsys, error, expected):
    capture = AsyncMock(side_effect=error)
    monkeypatch.setattr(cli, "capture", capture)
    output = tmp_path / "capture.jsonl"
    monkeypatch.setattr(sys, "argv", ["gpu_telemetry", "--output", str(output), "--duration", "1"])
    assert cli.main() == expected
    options = capture.call_args.args[0]
    assert options.output == output
    assert options.duration == 1
    assert options.local_call is False
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err
    assert ("Capture failed;" in captured.err) == (expected == 1)


@pytest.mark.parametrize("option,value", [("--duration", "0"), ("--duration", "86401"),
                                         ("--duration", "nan"), ("--timeout", "0"),
                                         ("--timeout", "3601"), ("--timeout", "inf")])
def test_cli_invalid_duration_or_timeout_never_starts_capture(monkeypatch, cli, tmp_path, option, value):
    capture = AsyncMock()
    monkeypatch.setattr(cli, "capture", capture)
    monkeypatch.setattr(sys, "argv", ["gpu_telemetry", "--output", str(tmp_path / "x"), option, value])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 2
    capture.assert_not_called()