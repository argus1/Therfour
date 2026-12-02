"""Synthetic Linux process tests, not cloud/runtime-budget enforcement evidence."""

from __future__ import annotations

from contextlib import contextmanager
import multiprocessing as mp
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

import pytest

from app.services.runtime_guard import RuntimeBusy, RuntimeCoordinator


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts/shared_runtime.py"
CTX = mp.get_context("fork")


def _hold(path, mode, connection, timeout=1.5):
    try:
        coordinator = RuntimeCoordinator(path)
        connection.send("attempting")
        window = (coordinator.acquire_call() if mode == "call"
                  else coordinator.benchmark_window(timeout))
        with window:
            connection.send("acquired")
            connection.recv()
        connection.send("released")
    except RuntimeBusy:
        connection.send("busy")
    finally:
        connection.close()


@contextmanager
def _worker(path, mode="call", timeout=1.5):
    parent, child = CTX.Pipe()
    process = CTX.Process(target=_hold, args=(str(path), mode, child, timeout))
    process.start()
    child.close()
    try:
        assert _receive(parent) == "attempting"
        yield process, parent
    finally:
        if process.is_alive():
            process.kill()
        process.join(timeout=3)
        parent.close()
        assert not process.is_alive()


def _receive(connection):
    assert connection.poll(4), "worker did not respond within bounded deadline"
    return connection.recv()


def _await_gate(coordinator):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        try:
            # A second benchmark fails only once the draining benchmark has gate.
            with coordinator.benchmark_window(0):
                pass
        except RuntimeBusy as exc:
            if "benchmark admission" in str(exc):
                return
        time.sleep(0.005)
    pytest.fail("draining process did not close gate")


def test_call_context_and_idempotent_release(tmp_path):
    coordinator = RuntimeCoordinator(tmp_path / "state")
    lease = coordinator.acquire_call()
    with pytest.raises(RuntimeBusy):
        RuntimeCoordinator(coordinator.state_dir).acquire_call()
    lease.release()
    lease.release()
    with coordinator.acquire_call():
        with pytest.raises(RuntimeBusy):
            coordinator.acquire_call()
    with coordinator.acquire_call():
        pass


@pytest.mark.parametrize("mode", ["call", "benchmark"])
def test_cross_process_exclusion_and_death_reacquisition(tmp_path, mode):
    coordinator = RuntimeCoordinator(tmp_path / "state")
    with _worker(coordinator.state_dir, mode) as (process, pipe):
        assert _receive(pipe) == "acquired"
        with pytest.raises(RuntimeBusy):
            coordinator.acquire_call()
        with pytest.raises(RuntimeBusy):
            with coordinator.benchmark_window(0):
                pytest.fail("overlap")
        process.kill()
        process.join(3)
        with coordinator.acquire_call():
            pass
        with coordinator.benchmark_window(0):
            pass


def test_drain_closes_gate_and_waits_for_existing_call(tmp_path):
    coordinator = RuntimeCoordinator(tmp_path / "state")
    lease = coordinator.acquire_call()
    try:
        with _worker(coordinator.state_dir, "benchmark") as (process, pipe):
            _await_gate(coordinator)
            with pytest.raises(RuntimeBusy):
                coordinator.acquire_call()
            assert not pipe.poll(0.03), "benchmark ran before the call released"
            lease.release()
            assert _receive(pipe) == "acquired"
            with pytest.raises(RuntimeBusy):
                coordinator.acquire_call()
            pipe.send("release")
            assert _receive(pipe) == "released"
            process.join(3)
        with coordinator.acquire_call():
            pass
    finally:
        lease.release()


def test_drain_timeout_releases_gate_without_releasing_call(tmp_path):
    coordinator = RuntimeCoordinator(tmp_path / "state")
    with coordinator.acquire_call():
        with _worker(coordinator.state_dir, "benchmark", 0.1) as (_, pipe):
            assert _receive(pipe) == "busy"
        with pytest.raises(RuntimeBusy):
            coordinator.acquire_call()
    with coordinator.benchmark_window(0):
        pass


def test_killed_drainer_releases_gate_not_active_call(tmp_path):
    coordinator = RuntimeCoordinator(tmp_path / "state")
    with coordinator.acquire_call():
        with _worker(coordinator.state_dir, "benchmark") as (process, _):
            _await_gate(coordinator)
            process.kill()
            process.join(3)
            # Exclusive gate now available, but original workload remains locked.
            with pytest.raises(RuntimeBusy, match="did not drain"):
                with coordinator.benchmark_window(0):
                    pass
    with coordinator.acquire_call():
        pass


def _race(path, barrier, connection, mode):
    coordinator = RuntimeCoordinator(path)
    barrier.wait(timeout=4)
    try:
        window = (coordinator.acquire_call() if mode == "call"
                  else coordinator.benchmark_window(0))
        with window:
            connection.send("acquired")
            connection.recv()
    except RuntimeBusy:
        connection.send("busy")
    finally:
        connection.close()


@pytest.mark.parametrize("modes", [("call", "call"), ("call", "benchmark"),
                                  ("benchmark", "benchmark")])
def test_simultaneous_process_race_has_exactly_one_owner(tmp_path, modes):
    path = tmp_path / "state"
    RuntimeCoordinator(path)
    barrier = CTX.Barrier(3)
    processes, pipes = [], []
    try:
        for mode in modes:
            parent, child = CTX.Pipe()
            process = CTX.Process(target=_race, args=(path, barrier, child, mode))
            process.start()
            child.close()
            processes.append(process)
            pipes.append(parent)
        barrier.wait(timeout=4)
        results = [_receive(pipe) for pipe in pipes]
        assert sorted(results) == ["acquired", "busy"]
        pipes[results.index("acquired")].send("release")
        for process in processes:
            process.join(3)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
            process.join(3)
        for pipe in pipes:
            pipe.close()


@pytest.mark.parametrize("timeout", [-1, 301, float("nan"), float("inf"), True])
def test_invalid_drain_bound(tmp_path, timeout):
    coordinator = RuntimeCoordinator(tmp_path / "state")
    with pytest.raises(ValueError):
        with coordinator.benchmark_window(timeout):
            pass
    with coordinator.acquire_call():
        pass


def test_exception_cleanup(tmp_path):
    coordinator = RuntimeCoordinator(tmp_path / "state")
    with pytest.raises(LookupError):
        with coordinator.benchmark_window(0):
            raise LookupError("synthetic failure")
    with pytest.raises(LookupError):
        with coordinator.acquire_call():
            raise LookupError("synthetic failure")
    with coordinator.benchmark_window(0):
        pass


def test_body_oserror_is_not_reported_as_guard_contention(tmp_path):
    coordinator = RuntimeCoordinator(tmp_path / "state")
    with pytest.raises(FileNotFoundError):
        with coordinator.benchmark_window(0):
            raise FileNotFoundError("synthetic benchmark failure")
    with coordinator.acquire_call():
        pass


def test_fork_child_cannot_release_parents_lease(tmp_path):
    coordinator = RuntimeCoordinator(tmp_path / "state")
    lease = coordinator.acquire_call()
    try:
        # Child cleanup must close only its copy, never LOCK_UN the parent's FD.
        with _worker(coordinator.state_dir) as (_, pipe):
            assert _receive(pipe) == "busy"
        with pytest.raises(RuntimeBusy):
            coordinator.acquire_call()
    finally:
        lease.release()
    with coordinator.acquire_call():
        pass


def test_safe_creation_modes_and_persistent_inodes(tmp_path):
    coordinator = RuntimeCoordinator(tmp_path / "state")
    with coordinator.acquire_call():
        pass
    files = [coordinator.state_dir / name for name in ("gate.lock", "workload.lock")]
    inodes = [file.stat().st_ino for file in files]
    assert stat.S_IMODE(coordinator.state_dir.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(file.stat().st_mode) == 0o600 for file in files)
    with coordinator.benchmark_window(0):
        pass
    assert inodes == [file.stat().st_ino for file in files]


@pytest.mark.parametrize("kind", ["directory", "ancestor", "permissions", "traversal"])
def test_unsafe_state_dir_fails_closed(tmp_path, kind):
    state = tmp_path / "state"
    if kind == "permissions":
        state.mkdir(mode=0o755)
    elif kind == "traversal":
        state = tmp_path / ".." / "state"
    else:
        target = tmp_path / "target"
        target.mkdir(mode=0o700)
        state.symlink_to(target, target_is_directory=True)
        if kind == "ancestor":
            state = state / "nested"
    with pytest.raises(RuntimeBusy):
        RuntimeCoordinator(state)


@pytest.mark.parametrize("name", ["gate.lock", "workload.lock"])
@pytest.mark.parametrize("kind", ["symlink", "hardlink", "permissions", "fifo"])
def test_unsafe_lock_files_fail_closed(tmp_path, name, kind):
    coordinator = RuntimeCoordinator(tmp_path / "state")
    lock = coordinator.state_dir / name
    target = tmp_path / "target"
    target.touch(mode=0o600)
    if kind == "symlink":
        lock.symlink_to(target)
    elif kind == "hardlink":
        os.link(target, lock)
    elif kind == "fifo":
        os.mkfifo(lock, mode=0o600)
    else:
        lock.touch(mode=0o644)
    with pytest.raises(RuntimeBusy):
        coordinator.acquire_call()
    with pytest.raises(RuntimeBusy):
        with coordinator.benchmark_window(0):
            pass
    lock.unlink()  # Test fixture only: never do this to production lock files.
    with coordinator.acquire_call():
        pass


def test_directory_replacement_detected(tmp_path):
    coordinator = RuntimeCoordinator(tmp_path / "state")
    coordinator.state_dir.rename(tmp_path / "old")
    with pytest.raises(RuntimeBusy, match="replaced"):
        coordinator.acquire_call()


def _cli(path, code, timeout="1", *arguments):
    return [sys.executable, str(CLI), "--state-dir", str(path), "--timeout", timeout,
            "--drain-timeout", "0", "--", sys.executable, "-c", code, *arguments]


@pytest.mark.parametrize("returncode", [0, 7])
def test_cli_exit_status_and_literal_arguments(tmp_path, returncode):
    path = tmp_path / "state"
    result = subprocess.run(_cli(
        path, f"import sys; print(sys.argv[1]); sys.exit({returncode})", "2",
        "$(touch NOT_EXECUTED); * $HOME"), capture_output=True, text=True, timeout=6)
    assert result.returncode == returncode, result.stderr
    assert result.stdout.strip() == "$(touch NOT_EXECUTED); * $HOME"
    with RuntimeCoordinator(path).acquire_call():
        pass


def test_cli_timeout_and_reacquisition(tmp_path):
    path = tmp_path / "state"
    started = time.monotonic()
    result = subprocess.run(_cli(path, "import time; time.sleep(30)", "0.1"),
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 124
    assert time.monotonic() - started < 4
    with RuntimeCoordinator(path).acquire_call():
        pass


def test_cli_cleans_background_descendant_on_success(tmp_path):
    path = tmp_path / "state"
    code = ("import subprocess,sys; subprocess.Popen("
            "[sys.executable,'-c','import time; time.sleep(30)'],close_fds=False)")
    result = subprocess.run(_cli(path, code, "2"), capture_output=True, timeout=5)
    assert result.returncode == 0
    with RuntimeCoordinator(path).acquire_call():
        pass


def test_cli_spawn_failure_cleanup(tmp_path):
    path = tmp_path / "state"
    command = _cli(path, "pass")
    command[-3:] = [str(tmp_path / "does-not-exist")]
    result = subprocess.run(command, capture_output=True, timeout=5)
    assert result.returncode == 126
    with RuntimeCoordinator(path).acquire_call():
        pass


def test_cli_busy_never_launches_job(tmp_path):
    path = tmp_path / "state"
    with RuntimeCoordinator(path).acquire_call():
        result = subprocess.run(_cli(path, "raise Exception('MUST NOT RUN')"),
                                capture_output=True, timeout=5)
    assert result.returncode == 75
    assert b"MUST NOT RUN" not in result.stderr


@pytest.mark.parametrize("option,value", [("--timeout", "nan"), ("--timeout", "7201"),
                                          ("--drain-timeout", "301")])
def test_cli_rejects_unbounded_inputs(tmp_path, option, value):
    command = _cli(tmp_path / "state", "pass")
    command[command.index(option) + 1] = value
    result = subprocess.run(command, capture_output=True, timeout=5)
    assert result.returncode == 2
    assert not (tmp_path / "state").exists()


@pytest.mark.parametrize("action", ["terminate", "kill"])
def test_cli_parent_death_or_signal_cannot_unlock_running_job(tmp_path, action):
    path = tmp_path / "state"
    coordinator = RuntimeCoordinator(path)
    marker = tmp_path / "started"
    code = "import pathlib,sys,time; pathlib.Path(sys.argv[1]).touch(); time.sleep(30)"
    process = subprocess.Popen(_cli(path, code, "0.6", str(marker)),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 4
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.005)
        assert marker.exists()
        getattr(process, action)()
        if action == "kill":
            process.wait(timeout=3)
            with pytest.raises(RuntimeBusy):
                coordinator.acquire_call()
        process.communicate(timeout=5)  # Supervisor retains pipe until bounded cleanup.
        with coordinator.acquire_call():
            pass
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=5)