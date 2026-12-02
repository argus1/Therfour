"""GPU validation command tests run without Docker or NVIDIA hardware."""

from __future__ import annotations

import subprocess
from unittest.mock import Mock

import pytest

from scripts import validate_gpu_visibility as validation


def test_missing_tools_report_blockers_but_check_host_gpu(monkeypatch, capsys) -> None:
    monkeypatch.setattr(validation.shutil, "which", lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stdout="RTX 2080 Ti", stderr=""))
    monkeypatch.setattr(validation.subprocess, "run", run)
    assert validation.main(["--preflight-only"]) == 1
    assert run.call_count == 1
    output = capsys.readouterr()
    assert "RTX 2080 Ti" in output.out
    assert "nvidia-ctk is not installed" in output.err
    assert "docker is not installed" in output.err


def test_preflight_only_does_not_access_containers(monkeypatch) -> None:
    monkeypatch.setattr(validation, "preflight", lambda: True)
    run = Mock()
    monkeypatch.setattr(validation.subprocess, "run", run)
    assert validation.main(["--preflight-only"]) == 0
    run.assert_not_called()


def test_visibility_checks_both_containers_and_cuda(monkeypatch, capsys) -> None:
    monkeypatch.setattr(validation, "preflight", lambda: True)
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stdout="GPU visible", stderr=""))
    monkeypatch.setattr(validation.subprocess, "run", run)
    assert validation.main([]) == 0
    commands = [call.args[0] for call in run.call_args_list]
    assert commands[0][-4:] == ["exec", "-T", "ollama", "nvidia-smi"]
    assert commands[1][-4:] == ["exec", "-T", "app", "nvidia-smi"]
    assert "assert n > 0" in commands[2][-1]
    assert commands[3][-2:] == ["--require-whisper", "--check-dependencies"]
    for command in commands:
        assert str(validation.ROOT / "docker-compose.gpu.yml") in command
    assert "live-call validation is still required" in capsys.readouterr().out


def test_one_container_failure_still_checks_the_other(monkeypatch) -> None:
    monkeypatch.setattr(validation, "preflight", lambda: True)
    run = Mock(side_effect=[
        subprocess.CompletedProcess([], 1, stdout="", stderr="container not running"),
        subprocess.CompletedProcess([], 0, stdout="GPU visible", stderr=""),
        subprocess.CompletedProcess([], 0, stdout="CUDA devices: 1", stderr=""),
        subprocess.CompletedProcess([], 0, stdout="runtime report", stderr=""),
    ])
    monkeypatch.setattr(validation.subprocess, "run", run)
    assert validation.main([]) == 1
    assert run.call_count == 4


@pytest.mark.parametrize("error", [FileNotFoundError(), subprocess.TimeoutExpired("docker", 30)])
def test_command_errors_are_reported_without_traceback(monkeypatch, capsys, error) -> None:
    monkeypatch.setattr(validation.subprocess, "run", Mock(side_effect=error))
    assert validation.run_check("Docker", ["docker", "version"]) is False
    assert "FAIL: Docker" in capsys.readouterr().err


def test_daemon_failure_blocks_container_checks(monkeypatch) -> None:
    monkeypatch.setattr(validation.shutil, "which", lambda name: f"/usr/bin/{name}")
    run = Mock(side_effect=[
        subprocess.CompletedProcess([], 0, stdout="GPU", stderr=""),
        subprocess.CompletedProcess([], 0, stdout="Toolkit", stderr=""),
        subprocess.CompletedProcess([], 1, stdout="", stderr="Cannot connect to Docker daemon"),
        subprocess.CompletedProcess([], 0, stdout="Compose v2", stderr=""),
    ])
    monkeypatch.setattr(validation.subprocess, "run", run)
    assert validation.main([]) == 1
    assert run.call_count == 4