"""Compose configuration regression tests; no Docker daemon/GPU is needed."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def compose_config(tmp_path):
    if shutil.which("docker") is None:
        pytest.skip("Docker CLI with Compose v2 is not installed")
    version = subprocess.run(["docker", "compose", "version"], capture_output=True, timeout=10)
    if version.returncode:
        pytest.skip("Docker Compose v2 is not installed")
    for name in ("docker-compose.yml", "docker-compose.gpu.yml"):
        shutil.copyfile(ROOT / name, tmp_path / name)
    (tmp_path / ".env").write_text("WHISPER_DEVICE=cpu\nWHISPER_COMPUTE_TYPE=int8\n")

    def render(*, gpu=False, **overrides):
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("COMPOSE_", "GPU_WHISPER_"))
               and key not in {"NVIDIA_GPU_COUNT", "INSTALL_BENCHMARK_DEPS"}}
        env.update(overrides)
        command = ["docker", "compose", "-f", str(tmp_path / "docker-compose.yml")]
        if gpu:
            command.extend(["-f", str(tmp_path / "docker-compose.gpu.yml")])
        result = subprocess.run(
            command + ["config", "--format", "json"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20, check=True,
        )
        return json.loads(result.stdout)

    return render


def test_default_compose_has_no_gpu_requests(compose_config) -> None:
    config = compose_config()
    assert config["services"]["app"]["build"]["target"] == "cpu"
    assert config["services"]["app"]["environment"]["WHISPER_DEVICE"] == "cpu"
    assert config["services"]["app"]["environment"]["OLLAMA_BASE_URL"] == "http://ollama:11434"
    for service in config["services"].values():
        assert "runtime" not in service
        assert "devices" not in service.get("deploy", {}).get("resources", {}).get("reservations", {})


@pytest.mark.parametrize("count", ["all", "1"])
def test_gpu_override_reserves_both_services(compose_config, count: str) -> None:
    config = compose_config(gpu=True, NVIDIA_GPU_COUNT=count)
    app = config["services"]["app"]
    assert app["build"]["target"] == "gpu"
    assert app["environment"]["WHISPER_DEVICE"] == "cuda"
    assert app["environment"]["WHISPER_COMPUTE_TYPE"] == "float16"
    for name in ("app", "ollama"):
        service = config["services"][name]
        device = service["deploy"]["resources"]["reservations"]["devices"][0]
        assert device["driver"] == "nvidia"
        # Newer Compose releases normalize "all" to Docker's Count=-1.
        assert str(device["count"]) in ({"all", "-1"} if count == "all" else {count})
        assert device["capabilities"] == ["gpu"]
        assert service["environment"]["NVIDIA_DRIVER_CAPABILITIES"] == "compute,utility"
        assert "NVIDIA_VISIBLE_DEVICES" not in service["environment"]


def test_gpu_override_preserves_storage_and_build_options(compose_config) -> None:
    cpu = compose_config(INSTALL_BENCHMARK_DEPS="true")
    gpu = compose_config(gpu=True, INSTALL_BENCHMARK_DEPS="true",
                         GPU_WHISPER_DEVICE="cpu", GPU_WHISPER_COMPUTE_TYPE="int8")
    assert cpu["volumes"] == gpu["volumes"]
    for name in ("app", "ollama"):
        assert cpu["services"][name]["volumes"] == gpu["services"][name]["volumes"]
    app = gpu["services"]["app"]
    targets = {volume["target"] for volume in app["volumes"]}
    assert "/app/benchmarks/results" in targets
    assert "/app/benchmarks/benchmarks/results" in targets
    assert app["build"]["args"]["INSTALL_BENCHMARK_DEPS"] == "true"
    assert app["environment"]["WHISPER_DEVICE"] == "cpu"
    assert app["environment"]["WHISPER_COMPUTE_TYPE"] == "int8"


def test_ollama_server_limits_are_configurable(compose_config) -> None:
    config = compose_config(OLLAMA_NUM_PARALLEL="2", OLLAMA_MAX_LOADED_MODELS="2",
                            OLLAMA_MAX_QUEUE="4", OLLAMA_KEEP_ALIVE="10m")
    env = config["services"]["ollama"]["environment"]
    assert env["OLLAMA_NUM_PARALLEL"] == "2"
    assert env["OLLAMA_MAX_LOADED_MODELS"] == "2"
    assert env["OLLAMA_MAX_QUEUE"] == "4"
    assert env["OLLAMA_KEEP_ALIVE"] == "10m"