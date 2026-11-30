"""CUDA setup diagnostics must be useful even on CPU-only test runners."""

import json
import subprocess
from unittest.mock import Mock

import pytest

from benchmarks import cuda_compat_checker as checker


@pytest.fixture
def probes(monkeypatch):
    monkeypatch.setattr(checker, "_probe_nvidia_smi", lambda: {"present": True})
    monkeypatch.setattr(checker, "_probe_cuda_driver_api", lambda: {"libcuda_load_ok": True, "cuinit_code": 0})
    torch = {"installed": True, "cuda_built_version": "12.4", "cuda_available": True, "cudnn_version": 90100}
    monkeypatch.setattr(checker, "_probe_torch", lambda: torch)
    libs = {name: {"load_ok": True} for name in (
        "libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9", "libcudnn_ops.so.9",
        "libcudnn_cnn.so.9", "libcudnn_adv.so.9", "libcudnn_engines_precompiled.so.9",
        "libcudnn_engines_runtime_compiled.so.9", "libcudnn_heuristic.so.9")}
    libs["libcudnn.so.9"]["version"] = 90100
    ct2 = {"version": "4.7.1", "cuda_device_count": 1}
    monkeypatch.setattr(checker, "_isolated_probe", lambda function:
                        ct2 if "ctranslate2" in function else {"libraries": libs})
    monkeypatch.setattr(checker, "_package_versions", lambda: {"nvidia-cudnn-cu12": "9.1.0.70"})
    return torch, libs, ct2


def test_shared_profile_passes(probes):
    report = checker.run_cuda_compatibility_check()
    assert report["compatible_for_shared_cuda"]
    assert report["notes"] == report["remediation"] == []


def test_missing_cudnn_has_soname_and_remediation(probes):
    probes[1]["libcudnn.so.9"] = {"load_ok": False, "error": "not found"}
    report = checker.run_cuda_compatibility_check()
    assert not report["compatible_for_whisper"]
    assert not report["compatible_for_shared_cuda"]
    assert "libcudnn.so.9" in " ".join(report["notes"])
    assert "LD_LIBRARY_PATH BEFORE Python" in " ".join(report["remediation"])


@pytest.mark.parametrize("version", [8907, 92200])
def test_wrong_or_shadowed_cudnn_rejected(probes, version):
    probes[1]["libcudnn.so.9"]["version"] = version
    report = checker.run_cuda_compatibility_check()
    assert not report["compatible_for_shared_cuda"]
    assert not report["compatible_for_local_cuda_f5"]
    assert "shadowing" in " ".join(report["notes"])


@pytest.mark.parametrize("version", ["3.24.0", "4.4.0", "5.0.0", "unknown"])
def test_unsupported_ctranslate2_requires_explicit_migration(probes, version):
    probes[2]["version"] = version
    report = checker.run_cuda_compatibility_check()
    assert not report["compatible_for_whisper"]
    assert "CTranslate2 >=4.5,<5" in " ".join(report["notes"])


def test_cpu_torch_does_not_block_whisper_only_image(probes):
    probes[0].update(cuda_built_version=None, cuda_available=False, cudnn_version=None)
    report = checker.run_cuda_compatibility_check()
    assert report["compatible_for_whisper"]
    assert not report["compatible_for_local_cuda_f5"]


def test_differently_named_wheel_cannot_hide_shared_file_collision(probes, monkeypatch):
    monkeypatch.setattr(checker, "_package_versions", lambda:
                        {"nvidia-cudnn-cu12": "9.1.0.70", "nvidia-cudnn": "9.26.0"})
    report = checker.run_cuda_compatibility_check()
    assert not report["compatible_for_shared_cuda"]
    assert "Conflicting NVIDIA wheel nvidia-cudnn" in " ".join(report["notes"])


def test_native_abort_becomes_diagnostic(monkeypatch):
    monkeypatch.setattr(checker.subprocess, "run", Mock(return_value=
                        subprocess.CompletedProcess([], -6, "", "cuDNN missing")))
    report = checker._isolated_probe("_probe_torch_in_process")
    assert "exit -6" in report["error"]


@pytest.mark.parametrize("result", [subprocess.TimeoutExpired("probe", 30),
                                   subprocess.CompletedProcess([], 0, "not json", "")])
def test_probe_timeout_or_invalid_output_is_diagnostic(monkeypatch, result):
    run = Mock(side_effect=result) if isinstance(result, Exception) else Mock(return_value=result)
    monkeypatch.setattr(checker.subprocess, "run", run)
    assert "error" in checker._isolated_probe("_probe_torch_in_process")


def test_torch_probe_failure_is_not_keyerror(probes):
    probes[0].clear()
    probes[0]["error"] = "native crash"
    assert not checker.run_cuda_compatibility_check()["compatible_for_local_cuda_f5"]


def test_cli_strict_modes_and_pip_check(probes, monkeypatch, capsys):
    probes[1]["libcudnn.so.9"] = {"load_ok": False}
    assert checker.main(["--require-whisper"]) == 1
    assert "remediation" in json.loads(capsys.readouterr().out)
    assert checker.main([]) == 0  # informational mode remains backward-compatible
    monkeypatch.setattr(checker, "_run_cmd", lambda *a, **k: (False, "dependency conflict"))
    assert checker.main(["--check-dependencies"]) == 1


def test_smi_cuda_is_driver_capability_not_installed_runtime(monkeypatch):
    monkeypatch.setattr(checker, "_run_cmd", lambda cmd, **kw:
                        (True, "Driver Version: 595.99.02 CUDA Version: 13.2") if len(cmd) == 1 else
                        (True, "RTX 2080 Ti, 595.99.02"))
    report = checker._probe_nvidia_smi()
    assert report["driver_cuda_max_version"] == "13.2"
    assert "cuda_runtime_version" not in report