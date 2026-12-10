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
    for name in ("docker-compose.yml", "docker-compose.gpu.yml", "docker-compose.sandbox.yml",
                 "docker-compose.telephony.yml"):
        shutil.copyfile(ROOT / name, tmp_path / name)
    (tmp_path / ".env").write_text("WHISPER_DEVICE=cpu\nWHISPER_COMPUTE_TYPE=int8\n")

    def render(*, gpu=False, sandbox=False, telephony=False, **overrides):
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("COMPOSE_", "GPU_WHISPER_"))
               and key not in {"NVIDIA_GPU_COUNT", "INSTALL_BENCHMARK_DEPS"}}
        env.update(overrides)
        command = ["docker", "compose", "-f", str(tmp_path / "docker-compose.yml")]
        if gpu:
            command.extend(["-f", str(tmp_path / "docker-compose.gpu.yml")])
        if sandbox:
            command.extend(["-f", str(tmp_path / "docker-compose.sandbox.yml")])
        if telephony:
            command.extend(["-f", str(tmp_path / "docker-compose.telephony.yml")])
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


@pytest.mark.parametrize("gpu", [False, True])
def test_nim_dotenv_passthrough_and_rollback(compose_config, tmp_path, gpu) -> None:
    dotenv = tmp_path / ".env"
    values = (
        "NIM_BASE_URL=http://nim.internal:8000/v1\n"
        "NIM_MODEL=private-model\nNIM_API_KEY=synthetic-private-key\nNIM_MAX_TOKENS=96\n"
    )
    dotenv.write_text("LLM_PROVIDER=nim\n" + values)
    env = compose_config(gpu=gpu)["services"]["app"]["environment"]
    assert env["LLM_PROVIDER"] == "nim"
    assert env["NIM_BASE_URL"] == "http://nim.internal:8000/v1"
    assert env["NIM_MODEL"] == "private-model"
    assert env["NIM_API_KEY"] == "synthetic-private-key"
    assert env["NIM_MAX_TOKENS"] == "96"
    dotenv.write_text("LLM_PROVIDER=ollama\n" + values)
    rolled_back = compose_config(gpu=gpu)["services"]["app"]["environment"]
    assert rolled_back["LLM_PROVIDER"] == "ollama"
    assert rolled_back["OLLAMA_BASE_URL"] == "http://ollama:11434"


@pytest.mark.parametrize("gpu", [False, True])
def test_sandbox_exposes_only_loopback_app_and_preserves_storage(compose_config, gpu: bool) -> None:
    base = compose_config(gpu=gpu)
    private = compose_config(gpu=gpu, sandbox=True)
    ports = private["services"]["app"]["ports"]
    assert len(ports) == 1
    assert ports[0]["host_ip"] == "127.0.0.1"
    assert ports[0]["target"] == 8000
    assert str(ports[0]["published"]) == "8000"
    assert not private["services"]["ollama"].get("ports")
    for name in ("app", "ollama"):
        old_mounts = {v["target"]: v for v in base["services"][name]["volumes"]}
        new_mounts = {v["target"]: v for v in private["services"][name]["volumes"]}
        assert old_mounts.items() <= new_mounts.items()
        assert private["services"][name].get("deploy") == base["services"][name].get("deploy")
    mounts = {v["target"]: v for v in private["services"]["app"]["volumes"]}
    assert mounts["/app/doclib"]["read_only"] is True
    assert "/app/data/chroma" in mounts


def test_sandbox_overrides_dotenv_credentials_and_debug(compose_config, tmp_path) -> None:
    (tmp_path / ".env").write_text(
        "DEBUG=true\nTWILIO_ACCOUNT_SID=must-not-be-injected\n"
        "TWILIO_AUTH_TOKEN=must-not-be-injected\nTRANSFER_HARNESS_ENABLED=true\n"
        "ASTERISK_ENABLED=true\nASTERISK_ARI_PASSWORD=must-not-be-injected\n"
        "ASTERISK_MEDIA_PASSWORD=must-not-be-injected\n"
        "SIMULATION_HARNESS_ENABLED=true\nTRANSFER_ALLOW_CUSTOM_TARGETS=true\n"
        "TRANSFER_ALLOWED_NUMBERS=+15555550100\nTRANSFER_ALLOWED_SIP_DOMAINS=example.com\n"
    )
    env = compose_config(sandbox=True)["services"]["app"]["environment"]
    for name in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TRANSFER_ALLOWED_NUMBERS",
                 "TRANSFER_ALLOWED_SIP_DOMAINS", "ASTERISK_ARI_PASSWORD", "ASTERISK_MEDIA_PASSWORD"):
        assert env[name] == ""
    for name in ("DEBUG", "TRANSFER_HARNESS_ENABLED", "SIMULATION_HARNESS_ENABLED",
                 "ASTERISK_ENABLED",
                 "TRANSFER_ALLOW_CUSTOM_TARGETS", "TRANSFER_SERVICES_ENABLED",
                 "TRANSFER_STAY_ON_LINE_ENABLED"):
        assert env[name] == "false"
    assert env["TRANSFER_POST_CALL_REOPEN_MODE"] == "off"
    assert env["TRANSFER_CUSTOM_POST_CALL_REOPEN_MODE"] == "off"


def test_sandbox_bounds_resources_logs_and_ollama_queue(compose_config) -> None:
    services = compose_config(sandbox=True, OLLAMA_NUM_PARALLEL="9",
                              OLLAMA_MAX_QUEUE="99")["services"]
    for service in services.values():
        assert int(service["mem_limit"]) == 6 * 1024**3
        assert int(service["memswap_limit"]) == int(service["mem_limit"])
        assert float(service["cpus"]) == 2.0
        assert service["pids_limit"] == 512
        assert service["logging"]["options"] == {"max-size": "10m", "max-file": "3"}
    ollama = services["ollama"]["environment"]
    assert ollama["OLLAMA_NUM_PARALLEL"] == "1"
    assert ollama["OLLAMA_MAX_LOADED_MODELS"] == "1"
    assert ollama["OLLAMA_MAX_QUEUE"] == "1"


def test_telephony_profile_defaults_to_one_call_and_allows_explicit_raise(compose_config) -> None:
    base = compose_config(gpu=True, telephony=True, TELEPHONY_BIND_ADDRESS="10.0.0.5")["services"]
    assert base["app"]["environment"]["TELEPHONY_MAX_CONCURRENT_CALLS"] == "1"
    assert base["ollama"]["environment"]["OLLAMA_NUM_PARALLEL"] == "1"
    assert base["ollama"]["environment"]["OLLAMA_MAX_QUEUE"] == "1"
    raised = compose_config(
        gpu=True, telephony=True, TELEPHONY_BIND_ADDRESS="10.0.0.5",
        TELEPHONY_MAX_CONCURRENT_CALLS="3", OLLAMA_NUM_PARALLEL="3", OLLAMA_MAX_QUEUE="6",
    )["services"]
    assert raised["app"]["environment"]["TELEPHONY_MAX_CONCURRENT_CALLS"] == "3"
    assert raised["ollama"]["environment"]["OLLAMA_NUM_PARALLEL"] == "3"
    assert raised["ollama"]["environment"]["OLLAMA_MAX_QUEUE"] == "6"
    # The private synthetic profile stays hard-pinned regardless of operator overrides.
