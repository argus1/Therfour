"""CPU-safe conversion, cache identity, and isolated native execution tests."""

import json
import subprocess
import time
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from app.services import piper_tensorrt as pilot


@pytest.fixture
def model(tmp_path):
    model = tmp_path / "voice.onnx"
    model.write_bytes(b"onnx")
    Path(f"{model}.json").write_text(json.dumps({"num_speakers": 1}))
    return model


@pytest.fixture
def identity(model, monkeypatch):
    identity = {"trtexec": "/test/trtexec", "gpu": "test-sm75", "model": str(model)}
    monkeypatch.setattr(pilot, "fingerprint", lambda *a, **k: dict(identity))
    return identity


@pytest.mark.parametrize("error", [FileNotFoundError("missing"), subprocess.TimeoutExpired("trtexec", 2)])
def test_native_unavailable_and_timeout_are_errors(monkeypatch, error):
    monkeypatch.setattr(pilot.subprocess, "run", Mock(side_effect=error))
    with pytest.raises(pilot.PilotError, match="unavailable/timed out"):
        pilot._run(["trtexec"], 2)


def test_native_abort_is_contained(monkeypatch):
    monkeypatch.setattr(pilot.subprocess, "run", Mock(return_value=subprocess.CompletedProcess(
        ["trtexec"], -6, "parser log", "native abort",
    )))
    with pytest.raises(pilot.PilotError, match="exit=-6"):
        pilot._run(["trtexec"], 2)


def test_conversion_failure_never_publishes_cache(model, identity, monkeypatch, tmp_path):
    native = Mock(side_effect=pilot.PilotError("Invalid Node - /Range: scales must be Int32 or Int64"))
    monkeypatch.setattr(pilot, "_run", native)
    report = pilot.convert(str(model), cache_dir=str(tmp_path / "cache"), timeout=7)
    assert report["status"] == "blocked" and report["engine"] is None
    assert "/Range" in report["blocker"] and report["conversion_ms"] >= 0
    assert not list((tmp_path / "cache").iterdir())
    command, timeout = native.call_args.args
    assert timeout == 7 and "--skipInference" in command
    assert "--minShapes=input:1x8,input_lengths:1" in command
    assert "--memPoolSize=workspace:1024M" in command and "--noTF32" in command
    assert not any("--fp16" in flag for flag in command)


def test_success_publishes_validated_cache_and_reuses(model, identity, monkeypatch, tmp_path):
    def build(command, timeout):
        target = next(flag.split("=", 1)[1] for flag in command if flag.startswith("--saveEngine="))
        Path(target).write_bytes(b"engine bytes")
        return "native build succeeded"

    native = Mock(side_effect=build)
    monkeypatch.setattr(pilot, "_run", native)
    cache = str(tmp_path / "cache")
    first = pilot.convert(str(model), cache_dir=cache)
    assert first["status"] == "converted"
    engine, manifest = pilot.cache_paths(cache, identity)
    pilot.validate_engine(engine, manifest, identity)
    assert pilot.convert(str(model), cache_dir=cache)["status"] == "cached"
    assert native.call_count == 1
    assert len(list(Path(cache).iterdir())) == 2


def test_false_native_success_without_engine_is_blocked(model, identity, monkeypatch, tmp_path):
    monkeypatch.setattr(pilot, "_run", lambda *args: "success without artifact")
    report = pilot.convert(str(model), cache_dir=str(tmp_path / "cache"))
    assert report["status"] == "blocked" and "without an engine" in report["blocker"]


@pytest.mark.parametrize("changed", ["gpu", "driver", "tensorrt_version", "model_sha256", "runtime_libraries", "profile"])
def test_version_and_device_mismatch_rejected(tmp_path, changed):
    engine, manifest = tmp_path / "engine.plan", tmp_path / "engine.json"
    engine.write_bytes(b"engine")
    identity = {"gpu": "GPU0", "driver": "595", "tensorrt_version": "10", "model_sha256": "hash",
                "runtime_libraries": {}, "profile": {"max": 512}}
    manifest.write_text(json.dumps({"identity": identity, "engine_sha256": pilot._sha256(engine)}))
    changed_identity = {**identity, changed: "changed"}
    with pytest.raises(pilot.PilotError, match="version mismatch"):
        pilot.validate_engine(engine, manifest, changed_identity)
    assert pilot.cache_paths(str(tmp_path), identity) != pilot.cache_paths(str(tmp_path), changed_identity)


def test_corrupt_or_missing_cache_rejected(tmp_path):
    engine, manifest = tmp_path / "engine.plan", tmp_path / "engine.json"
    with pytest.raises(pilot.PilotError, match="No compatible"):
        pilot.validate_engine(engine, manifest, {})
    engine.write_bytes(b"engine")
    manifest.write_text(json.dumps({"identity": {}, "engine_sha256": "wrong"}))
    with pytest.raises(pilot.PilotError, match="checksum mismatch"):
        pilot.validate_engine(engine, manifest, {})
    manifest.write_text("invalid json")
    with pytest.raises(pilot.PilotError, match="No compatible"):
        pilot.validate_engine(engine, manifest, {})


def test_no_live_conversion_or_piper_import_without_engine(model, identity, monkeypatch, tmp_path):
    convert = Mock(side_effect=AssertionError("live conversion forbidden"))
    monkeypatch.setattr(pilot, "convert", convert)
    with pytest.raises(pilot.PilotError, match="No compatible"):
        pilot.synthesize("Hello", model_path=str(model), cache_dir=str(tmp_path))
    convert.assert_not_called()


@pytest.mark.parametrize("length", [1, 513])
def test_shape_outside_profile_fails_before_native_launch(length, monkeypatch, tmp_path):
    native = Mock()
    monkeypatch.setattr(pilot, "_run", native)
    session = pilot._TrtexecSession(tmp_path / "engine", "trtexec", time.monotonic() + 10)
    with pytest.raises(pilot.PilotError, match="outside TensorRT profile"):
        session.run(None, {"input": np.ones((1, length), dtype=np.int64)})
    native.assert_not_called()


@pytest.mark.parametrize("values", [[], [0.0, 0.0], [float("nan")], [float("inf")]])
def test_invalid_native_audio_rejected(values, monkeypatch, tmp_path):
    def native(command, timeout):
        output = next(flag.split("=", 1)[1] for flag in command if flag.startswith("--exportOutput="))
        Path(output).write_text(json.dumps([{"name": "output", "values": values}]))
        return "ok"

    monkeypatch.setattr(pilot, "_run", native)
    session = pilot._TrtexecSession(tmp_path / "engine", "trtexec", time.monotonic() + 10)
    with pytest.raises(pilot.PilotError, match="silent output"):
        session.run(None, {"input": np.ones((1, 8), dtype=np.int64)})


def test_real_input_bytes_and_native_output_contract(monkeypatch, tmp_path):
    inputs = {"input": np.arange(8, dtype=np.int64)[None, :],
              "input_lengths": np.array([8], dtype=np.int64),
              "scales": np.array([0.667, 1, 0.8], dtype=np.float32)}

    def native(command, timeout):
        assert 0 < timeout <= 10
        assert "--iterations=1" in command and "--warmUp=0" in command
        assert "--shapes=input:1x8,input_lengths:1,scales:3" in command
        files = next(flag.split("=", 1)[1] for flag in command if flag.startswith("--loadInputs="))
        for item in files.split(","):
            name, path = item.split(":", 1)
            np.testing.assert_array_equal(np.fromfile(path, dtype=inputs[name].dtype).reshape(inputs[name].shape), inputs[name])
        output = next(flag.split("=", 1)[1] for flag in command if flag.startswith("--exportOutput="))
        Path(output).write_text(json.dumps([{"name": "output", "values": [0.1, -0.2]}]))
        return "ok"

    monkeypatch.setattr(pilot, "_run", native)
    session = pilot._TrtexecSession(tmp_path / "engine", "trtexec", time.monotonic() + 10)
    np.testing.assert_allclose(session.run(None, inputs)[0], [0.1, -0.2])


def test_fingerprint_detects_dlopen_library_changes(model, monkeypatch, tmp_path):
    binary = tmp_path / "trtexec"
    binary.write_bytes(b"binary")
    library = tmp_path / "libnvinfer.so.10"
    library.write_bytes(b"runtime")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", str(tmp_path))
    monkeypatch.setattr(pilot.shutil, "which", lambda _: str(binary))

    def run(command, timeout):
        if "--help" in command:
            return "TensorRT v101601"
        if command[0] == "nvidia-smi":
            return "GPU-0, RTX 2080 Ti, 595.99.02, 7.5, 11264"
        if command[0] == "ldd":
            return ""  # Simulate libraries loaded through dlopen, not linked by trtexec.
        return f"libnvinfer.so.10 => {library}"

    monkeypatch.setattr(pilot, "_run", run)
    first = pilot.fingerprint(str(model))
    assert str(library) in first["runtime_libraries"]
    library.write_bytes(b"updated runtime")
    assert pilot.fingerprint(str(model)) != first
    model.write_bytes(b"updated model")
    assert pilot.fingerprint(str(model))["model_sha256"] != first["model_sha256"]


@pytest.mark.parametrize("visibility", ["", "1", "GPU-123", "0,1"])
def test_device_remapping_is_rejected(monkeypatch, model, visibility):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visibility)
    with pytest.raises(pilot.PilotError):
        pilot.fingerprint(str(model))