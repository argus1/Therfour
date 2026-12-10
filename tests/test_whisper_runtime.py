"""Offline compute negotiation and Whisper CUDA recovery regression tests."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from app.services import stt, whisper_runtime


def _successful_decode(*args, **kwargs):
    # Return a fresh iterator for every call, just like faster-whisper.
    segments = iter([SimpleNamespace(text=" hello"), SimpleNamespace(text=" world ")])
    info = SimpleNamespace(language="en", language_probability=0.97)
    return segments, info


@pytest.fixture
def runtime(monkeypatch):
    """Never touch real models/hardware or the module's singleton backend."""
    overrides = {
        "whisper_model": "offline-test-model",
        "whisper_device": "cuda",
        "whisper_compute_type": "float16",
        "whisper_language": "en",
        "whisper_fallback_enabled": True,
        "whisper_primary_beam_size": 5,
        "whisper_fallback_beam_size": 1,
        "stt_min_text_characters": 2,
        "stt_min_quality_score": 0.25,
        "audio_sample_rate_whisper": 16000,
        "stt_sherpa_fallback_enabled": False,
    }
    for name, value in overrides.items():
        monkeypatch.setattr(stt.settings, name, value)

    capabilities = {"cuda": {"float16", "int8_float16", "float32"}, "cpu": {"int8", "float32"}}
    supported = Mock(side_effect=lambda device: capabilities[device])
    devices = Mock(return_value=1)
    # Both modules import the same CT2 module; patch its actual entry points.
    monkeypatch.setattr(whisper_runtime.ctranslate2, "get_supported_compute_types", supported)
    monkeypatch.setattr(stt.ctranslate2, "get_cuda_device_count", devices)
    cuda_model = Mock(name="cuda_model")
    cpu_model = Mock(name="cpu_model")
    for model in (cuda_model, cpu_model):
        model.transcribe.side_effect = _successful_decode
    constructor = Mock(side_effect=lambda *args, device, **kwargs: {
        "cuda": cuda_model, "cpu": cpu_model,
    }[device])
    monkeypatch.setattr(stt, "WhisperModel", constructor)
    return SimpleNamespace(
        backend=stt._WhisperBackend(),
        audio=np.zeros(16000, dtype=np.float32),
        capabilities=capabilities,
        supported=supported,
        devices=devices,
        constructor=constructor,
        cuda_model=cuda_model,
        cpu_model=cpu_model,
    )


@pytest.mark.parametrize("device,requested", [
    ("cuda", "float16"), ("cuda", "int8_float16"), ("cpu", "int8"),
])
def test_supported_explicit_compute_is_honored(runtime, monkeypatch, caplog, device, requested):
    monkeypatch.setattr(stt.settings, "whisper_device", device)
    monkeypatch.setattr(stt.settings, "whisper_compute_type", requested)
    with caplog.at_level(logging.INFO):
        result = runtime.backend.transcribe(runtime.audio, "en")

    runtime.supported.assert_called_once_with(device)
    runtime.constructor.assert_called_once_with(
        "offline-test-model", device=device, compute_type=requested,
    )
    runtime.devices.assert_not_called()
    assert result.text == "hello world"
    assert result.language == "en"
    assert result.confidence == pytest.approx(0.97)
    assert result.audio_duration_s == pytest.approx(1.0)
    assert result.backend_name == "faster-whisper"
    assert result.failure_reason == ""
    assert result.fallback_used is False
    assert f"device={device} compute_type={requested}" in caplog.text
    assert "Whisper model ready" in caplog.text
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


@pytest.mark.parametrize("requested", ["auto", "default", "unsupported"])
@pytest.mark.parametrize("device,supported,expected", [
    ("cuda", {"float16", "int8_float16", "int8", "float32"}, "float16"),
    ("cuda", {"int8_float16", "int8", "float32"}, "int8_float16"),
    ("cuda", {"int8", "float32"}, "int8"),
    ("cuda", {"float32"}, "float32"),
    ("cpu", {"int8", "int8_float32", "float32"}, "int8"),
    ("cpu", {"int8_float32", "float32"}, "int8_float32"),
    ("cpu", {"float32"}, "float32"),
])
def test_compute_selection_uses_runtime_capabilities(
    runtime, caplog, device, supported, expected, requested,
):
    runtime.capabilities[device] = supported
    with caplog.at_level(logging.WARNING, logger=whisper_runtime.__name__):
        selected = whisper_runtime.select_compute_type(device, requested)

    assert selected == expected
    runtime.supported.assert_called_once_with(device)
    if requested == "unsupported":
        assert f"unsupported on {device}; selecting {expected}" in caplog.text
        assert f"supported={sorted(supported)}" in caplog.text
    else:
        assert not caplog.records


@pytest.mark.parametrize("device", ["cuda", "cpu"])
@pytest.mark.parametrize("supported", [set(), {"unrecognized_native_type"}])
def test_no_usable_compute_type_fails_clearly(runtime, device, supported):
    runtime.capabilities[device] = supported
    with pytest.raises(RuntimeError, match=f"No supported Whisper compute type for {device}"):
        whisper_runtime.select_compute_type(device, "auto")
    runtime.constructor.assert_not_called()


def _assert_persistent_cpu_recovery(runtime, result):
    assert result.text == "hello world"
    assert result.fallback_used is True
    assert result.failure_reason == ""
    assert result.backend_name == "faster-whisper"
    second_result = runtime.backend.transcribe(runtime.audio, "en")
    assert second_result.text == "hello world"
    assert second_result.fallback_used is True
    assert runtime.constructor.call_args_list == [
        call("offline-test-model", device="cuda", compute_type="float16"),
        call("offline-test-model", device="cpu", compute_type="int8"),
    ]
    assert runtime.supported.call_args_list == [call("cuda"), call("cpu")]
    assert runtime.cpu_model.transcribe.call_count == 2
    assert stt.settings.whisper_device == "cuda"
    assert stt.settings.whisper_compute_type == "float16"


@pytest.mark.parametrize("error_type", [RuntimeError, OSError])
def test_cuda_model_load_failure_retries_once_and_reuses_cpu(runtime, caplog, error_type):
    runtime.constructor.side_effect = [error_type("CUDA library unavailable"), runtime.cpu_model]
    with caplog.at_level(logging.INFO, logger=stt.__name__):
        result = runtime.backend.transcribe(runtime.audio, "en")
        _assert_persistent_cpu_recovery(runtime, result)

    runtime.cuda_model.transcribe.assert_not_called()
    assert "falling back to CPU" in caplog.text
    assert "CUDA library unavailable" in caplog.text
    assert "Whisper model ready: device=cpu compute_type=int8" in caplog.text
    assert caplog.text.count("falling back to CPU") == 1


@pytest.mark.parametrize("error_type", [RuntimeError, OSError])
def test_lazy_cuda_generator_failure_discards_partial_text_and_recovers(runtime, error_type):
    iterated = []

    def failing_segments():
        iterated.append(True)
        yield SimpleNamespace(text="partial GPU text must not escape")
        raise error_type("CUDA failed during generator iteration")

    runtime.cuda_model.transcribe.return_value = (
        failing_segments(), SimpleNamespace(language="fr", language_probability=0.1),
    )
    runtime.cuda_model.transcribe.side_effect = None
    result = runtime.backend.transcribe(runtime.audio, "en")

    assert iterated == [True]
    runtime.cuda_model.transcribe.assert_called_once()
    _assert_persistent_cpu_recovery(runtime, result)
    assert result.language == "en"
    assert result.language_confidence == pytest.approx(0.97)
    assert result.audio_duration_s == pytest.approx(1.0)
    assert runtime.cpu_model.transcribe.call_args_list[0].args[0] is runtime.audio
    assert runtime.cpu_model.transcribe.call_args_list[0].kwargs["language"] == "en"
    assert runtime.cpu_model.transcribe.call_args_list[0].kwargs["beam_size"] == 5


@pytest.mark.parametrize("error_type", [RuntimeError, OSError])
def test_immediate_cuda_transcribe_error_skips_gpu_decode_retries(runtime, error_type):
    runtime.cuda_model.transcribe.side_effect = error_type("CUDA inference failed immediately")
    result = runtime.backend.transcribe(runtime.audio, "en")

    runtime.cuda_model.transcribe.assert_called_once()
    _assert_persistent_cpu_recovery(runtime, result)


@pytest.mark.parametrize("cpu_supported,expected", [
    ({"int8_float32", "float32"}, "int8_float32"), ({"float32"}, "float32"),
])
def test_cpu_recovery_negotiates_supported_type(runtime, cpu_supported, expected):
    runtime.capabilities["cpu"] = cpu_supported
    runtime.cuda_model.transcribe.side_effect = RuntimeError("CUDA unavailable")
    result = runtime.backend.transcribe(runtime.audio, "en")

    assert result.fallback_used is True
    assert runtime.constructor.call_args_list[-1] == call(
        "offline-test-model", device="cpu", compute_type=expected,
    )


@pytest.mark.parametrize("initial_device", ["cuda", "cpu"])
@pytest.mark.parametrize("stage", ["load", "decode"])
@pytest.mark.parametrize("decode_fallback", [False, True])
def test_cpu_failure_is_bounded_and_propagates(
    runtime, monkeypatch, initial_device, stage, decode_fallback,
):
    monkeypatch.setattr(stt.settings, "whisper_device", initial_device)
    monkeypatch.setattr(stt.settings, "whisper_fallback_enabled", decode_fallback)
    cpu_error = RuntimeError("terminal CPU failure")
    if initial_device == "cuda":
        runtime.cuda_model.transcribe.side_effect = RuntimeError("CUDA failed first")
    if stage == "load":
        runtime.constructor.side_effect = (
            [runtime.cuda_model, cpu_error] if initial_device == "cuda" else cpu_error
        )
    else:
        runtime.cpu_model.transcribe.side_effect = cpu_error

    with pytest.raises(RuntimeError, match="terminal CPU failure") as caught:
        runtime.backend.transcribe(runtime.audio, "en")

    assert caught.value is cpu_error
    assert [entry.kwargs["device"] for entry in runtime.constructor.call_args_list] == (
        ["cuda", "cpu"] if initial_device == "cuda" else ["cpu"]
    )
    expected_attempts = (2 if decode_fallback else 1) if stage == "decode" else 0
    assert runtime.cpu_model.transcribe.call_count == expected_attempts
    assert runtime.cuda_model.transcribe.call_count == (initial_device == "cuda")


def test_no_supported_cuda_or_cpu_compute_propagates_without_model_load(runtime):
    runtime.capabilities.update(cuda=set(), cpu=set())
    with pytest.raises(RuntimeError, match="No supported Whisper compute type for cpu"):
        runtime.backend.transcribe(runtime.audio, "en")

    assert runtime.supported.call_args_list == [call("cuda"), call("cpu")]
    runtime.constructor.assert_not_called()


@pytest.mark.parametrize("device_count,expected_device", [(0, "cpu"), (1, "cuda")])
def test_auto_device_selection(runtime, monkeypatch, device_count, expected_device):
    monkeypatch.setattr(stt.settings, "whisper_device", "auto")
    monkeypatch.setattr(stt.settings, "whisper_compute_type", "auto")
    runtime.devices.return_value = device_count
    result = runtime.backend.transcribe(runtime.audio, "en")
    runtime.backend.transcribe(runtime.audio, "en")

    runtime.devices.assert_called_once_with()
    runtime.constructor.assert_called_once_with(
        "offline-test-model", device=expected_device,
        compute_type="int8" if expected_device == "cpu" else "float16",
    )
    assert result.text == "hello world"
    # Selecting CPU normally is not recovery from a failed CUDA execution.
    assert result.fallback_used is False


@pytest.mark.parametrize("error_type", [RuntimeError, OSError])
def test_auto_device_detection_error_recovers_and_keeps_cpu(runtime, monkeypatch, caplog, error_type):
    monkeypatch.setattr(stt.settings, "whisper_device", "auto")
    runtime.devices.side_effect = error_type("driver detection failed")
    with caplog.at_level(logging.WARNING, logger=stt.__name__):
        results = [runtime.backend.transcribe(runtime.audio, "en") for _ in range(2)]

    assert all(result.text == "hello world" and result.fallback_used for result in results)
    runtime.devices.assert_called_once_with()
    runtime.supported.assert_called_once_with("cpu")
    runtime.constructor.assert_called_once_with(
        "offline-test-model", device="cpu", compute_type="int8",
    )
    assert "driver detection failed" in caplog.text
    assert "falling back to CPU" in caplog.text


def test_concurrent_calls_do_not_replace_model_during_lazy_cuda_decode(runtime, monkeypatch):
    """Force contention while CUDA work is still inside its lazy iterator."""
    generator_entered = Event()
    release_generator = Event()
    second_lock_attempt = Event()
    original_lock = runtime.backend._lock
    counter_lock = Lock()
    attempts = 0

    class ObservedLock:
        def __enter__(self):
            nonlocal attempts
            with counter_lock:
                attempts += 1
                if attempts == 2:
                    second_lock_attempt.set()
            original_lock.acquire()
            return self

        def __exit__(self, *exc):
            original_lock.release()

    monkeypatch.setattr(runtime.backend, "_lock", ObservedLock())

    def failing_segments():
        generator_entered.set()
        if not release_generator.wait(timeout=5):
            raise AssertionError("test did not release CUDA generator")
        yield SimpleNamespace(text="partial CUDA output")
        raise RuntimeError("CUDA failed while another caller waited")

    runtime.cuda_model.transcribe.side_effect = lambda *args, **kwargs: (
        failing_segments(), SimpleNamespace(language="en", language_probability=0.9),
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(runtime.backend.transcribe, runtime.audio, "en")
        try:
            assert generator_entered.wait(timeout=5), "first call never entered lazy decode"
            second = executor.submit(runtime.backend.transcribe, runtime.audio, "en")
            assert second_lock_attempt.wait(timeout=5), "second call never reached model lock"
            assert not second.done()
            assert runtime.constructor.call_count == 1
            runtime.cpu_model.transcribe.assert_not_called()
        finally:
            release_generator.set()
        results = [first.result(timeout=5), second.result(timeout=5)]

    assert all(result.text == "hello world" and result.fallback_used for result in results)
    runtime.cuda_model.transcribe.assert_called_once()
    assert runtime.cpu_model.transcribe.call_count == 2
    assert runtime.constructor.call_args_list == [
        call("offline-test-model", device="cuda", compute_type="float16"),
        call("offline-test-model", device="cpu", compute_type="int8"),
    ]

def test_single_worker_never_passes_num_workers(runtime):
    runtime.backend.transcribe(runtime.audio, "en")
    assert "num_workers" not in runtime.constructor.call_args.kwargs


def test_multiple_workers_pass_replica_count_and_decode_in_parallel(runtime, monkeypatch):
    monkeypatch.setattr(stt.settings, "whisper_num_workers", 2)
    both_inside = __import__("threading").Barrier(2, timeout=5)

    def overlapping_decode(*args, **kwargs):
        both_inside.wait()  # Only passes if two decodes run at the same time.
        return _successful_decode()

    runtime.cuda_model.transcribe.side_effect = overlapping_decode
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(runtime.backend.transcribe, runtime.audio, "en") for _ in range(2)]
        results = [future.result(timeout=10) for future in futures]

    assert all(result.text == "hello world" and not result.fallback_used for result in results)
    runtime.constructor.assert_called_once_with(
        "offline-test-model", device="cuda", compute_type="float16", num_workers=2,
    )


def test_shared_cuda_failure_waits_for_in_flight_decode_before_replacing_model(runtime, monkeypatch):
    monkeypatch.setattr(stt.settings, "whisper_num_workers", 2)
    slow_entered = Event()
    release_slow = Event()
    calls = []

    def cuda_decode(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            slow_entered.set()
            if not release_slow.wait(timeout=5):
                raise AssertionError("slow decode was never released")
            return _successful_decode()
        raise RuntimeError("CUDA failed on the second caller")

    runtime.cuda_model.transcribe.side_effect = cuda_decode
    with ThreadPoolExecutor(max_workers=2) as executor:
        slow = executor.submit(runtime.backend.transcribe, runtime.audio, "en")
        assert slow_entered.wait(timeout=5)
        failing = executor.submit(runtime.backend.transcribe, runtime.audio, "en")
        try:
            with pytest.raises(Exception):
                failing.result(timeout=0.5)  # Blocked: the slow decode still uses the GPU model.
            assert runtime.constructor.call_count == 1
            runtime.cpu_model.transcribe.assert_not_called()
        finally:
            release_slow.set()
        slow_result, failing_result = slow.result(timeout=5), failing.result(timeout=5)

    assert slow_result.text == failing_result.text == "hello world"
    assert failing_result.fallback_used is True
    assert runtime.constructor.call_args_list == [
        call("offline-test-model", device="cuda", compute_type="float16", num_workers=2),
        call("offline-test-model", device="cpu", compute_type="int8", num_workers=2),
    ]
