"""Startup GPU diagnostics do not require physical NVIDIA hardware."""

from __future__ import annotations

import subprocess
from unittest.mock import patch

import pytest

from app.core.config import Settings
from app.services.gpu_diagnostics import configure_gpu


@pytest.mark.parametrize("device", ["cuda", "auto"])
def test_missing_gpu_falls_back_to_cpu_int8(device: str, caplog) -> None:
    settings = Settings(_env_file=None, whisper_device=device, whisper_compute_type="float16")
    with patch("app.services.gpu_diagnostics.subprocess.run", side_effect=FileNotFoundError), \
         patch("app.services.gpu_diagnostics.ctranslate2.get_cuda_device_count", return_value=0):
        configure_gpu(settings)
    assert settings.whisper_device == "cpu"
    assert settings.whisper_compute_type == "int8"
    assert "falling back" in caplog.text


@pytest.mark.parametrize("device", ["cuda", "auto"])
def test_visible_gpu_preserves_requested_settings(device: str, caplog) -> None:
    settings = Settings(_env_file=None, whisper_device=device, whisper_compute_type="float16")
    result = subprocess.CompletedProcess([], 0, stdout="Tesla T4, 550.54.14, 15360 MiB", stderr="")
    with patch("app.services.gpu_diagnostics.subprocess.run", return_value=result) as run, \
         patch("app.services.gpu_diagnostics.ctranslate2.get_cuda_device_count", return_value=1), \
         caplog.at_level("INFO"):
        configure_gpu(settings)
    assert settings.whisper_device == device
    assert settings.whisper_compute_type == "float16"
    assert "Tesla T4" in caplog.text
    assert "1 CUDA device(s)" in caplog.text
    assert run.call_args.kwargs["timeout"] == 5


@pytest.mark.parametrize("error", [RuntimeError("driver unavailable"), OSError("missing library")])
def test_cuda_detection_error_falls_back(error: Exception) -> None:
    settings = Settings(_env_file=None, whisper_device="cuda", whisper_compute_type="float16")
    with patch("app.services.gpu_diagnostics.subprocess.run", side_effect=FileNotFoundError), \
         patch("app.services.gpu_diagnostics.ctranslate2.get_cuda_device_count", side_effect=error):
        configure_gpu(settings)
    assert (settings.whisper_device, settings.whisper_compute_type) == ("cpu", "int8")


@pytest.mark.parametrize("error", [FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 5)])
def test_cpu_mode_does_not_require_nvidia(error: Exception) -> None:
    settings = Settings(_env_file=None, whisper_device="cpu", whisper_compute_type="float32")
    with patch("app.services.gpu_diagnostics.subprocess.run", side_effect=error), \
         patch("app.services.gpu_diagnostics.ctranslate2.get_cuda_device_count") as count:
        configure_gpu(settings)
    count.assert_not_called()
    assert settings.whisper_compute_type == "float32"


def test_failed_nvidia_smi_does_not_override_ctranslate2(caplog) -> None:
    settings = Settings(_env_file=None, whisper_device="cuda")
    result = subprocess.CompletedProcess([], 1, stdout="", stderr="NVML unavailable")
    with patch("app.services.gpu_diagnostics.subprocess.run", return_value=result), \
         patch("app.services.gpu_diagnostics.ctranslate2.get_cuda_device_count", return_value=1):
        configure_gpu(settings)
    assert settings.whisper_device == "cuda"
    assert "NVML unavailable" in caplog.text


def test_shared_dotenv_accepts_compose_only_parameters(tmp_path) -> None:
    dotenv = tmp_path / "shared.env"
    dotenv.write_text(
        "WHISPER_DEVICE=cpu\nNVIDIA_GPU_COUNT=1\nGPU_WHISPER_DEVICE=cuda\n"
        "GPU_WHISPER_COMPUTE_TYPE=float16\nINSTALL_BENCHMARK_DEPS=false\n"
    )
    # Compose parameters must not break native CLI imports of the same dotenv.
    config = Settings(_env_file=dotenv)
    assert config.whisper_device == "cpu"