"""CPU-safe TensorRT TTS integration contracts; no engines, GPU, or conversion."""

from __future__ import annotations

import builtins
import runpy
import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.signal import resample_poly

from app.core.config import Settings
from app.services import tts


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    import app.services

    module = ModuleType("app.services.piper_tensorrt")
    module.synthesize = Mock(return_value=(np.full(240, 0.1, dtype=np.float32), 24000))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(app.services, "piper_tensorrt", module, raising=False)
    for name, value in {
        "tts_backend": "piper_tensorrt",
        "tts_fallback_backend": "none",
        "piper_tensorrt_cache_dir": str(tmp_path / "engines"),
        "piper_tensorrt_binary": "/test/trtexec",
        "piper_tensorrt_timeout_s": 12.0,
        "piper_voices_config_path": str(tmp_path / "no-catalog.json"),
        "piper_model_path": str(tmp_path / "voice.onnx"),
        "piper_default_voice_id": "en-US-lessac-medium",
    }.items():
        monkeypatch.setattr(tts.settings, name, value)
    return module


@pytest.fixture
def piper(monkeypatch):
    """Keep the original Piper adapter and fallback wrappers, fake only subprocess I/O."""
    pcm = np.array([0, 1000, -1000, 0], dtype=np.int16)
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout=pcm.tobytes()))
    monkeypatch.setattr(tts.subprocess, "run", run)
    return SimpleNamespace(run=run, samples=pcm.astype(np.float32) / 32768)


def test_settings_opt_in_and_defaults():
    defaults = Settings(_env_file=None, tts_backend="f5_http")
    assert defaults.tts_backend == "f5_http"
    pilot = Settings(_env_file=None, tts_backend="piper_tensorrt")
    assert pilot.tts_backend == "piper_tensorrt"
    assert pilot.piper_tensorrt_cache_dir == "models/piper/tensorrt"
    assert pilot.piper_tensorrt_binary == "trtexec"
    assert pilot.piper_tensorrt_timeout_s == 30


@pytest.mark.parametrize("timeout", [0, -1, 300.1])
def test_settings_reject_unbounded_timeout(timeout):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, piper_tensorrt_timeout_s=timeout)


def test_resolves_voice_and_normalizes_options(runtime):
    requested = {"speakingRate": "2", "noiseScale": 0.4, "noiseW": 0.5, "speaker_id": "3"}
    with pytest.MonkeyPatch.context() as monkeypatch:
        selection = tts.VoiceSelection("test-voice", "/test/selected.onnx", 24000)
        resolve = Mock(return_value=selection)
        monkeypatch.setattr(tts, "_select_voice", resolve)
        tts._synthesize_piper_tensorrt_sync(
            "Hello", voice="amy", language="en-US", options=requested,
        )
    resolve.assert_called_once_with(voice="amy", language="en-US", backend="piper")
    runtime.synthesize.assert_called_once_with(
        "Hello",
        model_path="/test/selected.onnx",
        cache_dir=tts.settings.piper_tensorrt_cache_dir,
        trtexec="/test/trtexec",
        timeout=12.0,
        options={"rate": 2.0, "length_scale": 0.5, "noise_scale": 0.4, "noise_w": 0.5, "speaker": 3},
    )
    assert requested["speakingRate"] == "2"


@pytest.mark.asyncio
async def test_success_offloads_resamples_and_reports_observability(runtime, piper):
    source = np.sin(np.arange(240, dtype=np.float32) / 10) * 0.2
    caller_thread = threading.get_ident()
    worker_threads = []

    def generate(*args, **kwargs):
        worker_threads.append(threading.get_ident())
        return source, 24000

    runtime.synthesize.side_effect = generate
    obs = await tts.synthesize_with_observability("Hello", language="en")
    assert obs.ok
    assert obs.backend_name == "piper_tensorrt"
    assert obs.voice_id == "en-US-lessac-medium"
    assert obs.fallback_used is False
    assert obs.output_sample_rate_hz == tts.PIPER_SAMPLE_RATE
    assert obs.samples.dtype == np.float32
    np.testing.assert_allclose(obs.samples, resample_poly(source, 22050, 24000), rtol=1e-6)
    assert obs.audio_bytes == obs.samples.nbytes
    assert obs.audio_duration_ms == round(len(obs.samples) / 22050 * 1000)
    assert obs.synthesis_latency_ms >= 0
    assert worker_threads and worker_threads[0] != caller_thread
    piper.run.assert_not_called()


def test_canonical_sample_rate_is_preserved(runtime):
    source = np.full(220, 0.1, dtype=np.float32)
    runtime.synthesize.return_value = source, 22050
    assert tts._synthesize_piper_tensorrt_sync("Hello") is source


@pytest.mark.parametrize("text", ["", " \n\t"])
def test_empty_text_rejected_before_runtime(runtime, text):
    with pytest.raises(tts.EmptyOutputError, match="empty text"):
        tts._synthesize_piper_tensorrt_sync(text)
    runtime.synthesize.assert_not_called()


@pytest.mark.parametrize("error", [
    RuntimeError("cached engine model hash mismatch"),
    RuntimeError("conversion blocked: /Range float shape input"),
    FileNotFoundError("ready engine missing"),
    TimeoutError("runtime timed out"),
])
@pytest.mark.parametrize("fallback_setting", ["none", "piper"])
@pytest.mark.asyncio
async def test_runtime_failures_always_use_original_piper(runtime, piper, monkeypatch, error, fallback_setting):
    monkeypatch.setattr(tts.settings, "tts_fallback_backend", fallback_setting)
    runtime.synthesize.side_effect = error
    obs = await tts.synthesize_with_observability(
        "Hello", voice="lessac", language="en", options={"speaker_id": 2},
    )
    assert obs.ok
    assert obs.backend_name == "piper"
    assert obs.fallback_used is True
    np.testing.assert_array_equal(obs.samples, piper.samples)
    runtime.synthesize.assert_called_once()
    piper.run.assert_called_once()
    command = piper.run.call_args.args[0]
    assert command[command.index("--model") + 1] == tts.settings.piper_model_path
    assert command[command.index("--speaker") + 1] == "2"


def test_runtime_exception_wrapped_with_cause(runtime):
    error = RuntimeError("engine incompatible with GPU")
    runtime.synthesize.side_effect = error
    with pytest.raises(tts.UnsupportedError, match="Piper TensorRT synthesis failed") as caught:
        tts._synthesize_piper_tensorrt_sync("Hello")
    assert caught.value.__cause__ is error


@pytest.mark.asyncio
async def test_invalid_sample_rate_falls_back(runtime, piper):
    runtime.synthesize.return_value = np.ones(10, dtype=np.float32), 0
    obs = await tts.synthesize_with_observability("Hello")
    assert obs.ok and obs.fallback_used
    np.testing.assert_array_equal(obs.samples, piper.samples)


@pytest.mark.asyncio
async def test_missing_runtime_falls_back(runtime, piper, monkeypatch):
    original_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "app.services" and "piper_tensorrt" in (fromlist or ()):
            raise ImportError("optional runtime unavailable")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    obs = await tts.synthesize_with_observability("Hello")
    assert obs.ok and obs.backend_name == "piper" and obs.fallback_used
    np.testing.assert_array_equal(obs.samples, piper.samples)
    runtime.synthesize.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_setting", ["none", "piper"])
async def test_session_fallback_is_sticky(runtime, piper, monkeypatch, fallback_setting):
    monkeypatch.setattr(tts.settings, "tts_fallback_backend", fallback_setting)
    runtime.synthesize.side_effect = RuntimeError("ready engine missing")
    session = tts.build_session_synthesizer()
    first = await tts.synthesize_with_observability("First", synthesizer=session)
    runtime.synthesize.side_effect = None
    second = await tts.synthesize_with_observability("Second", synthesizer=session)
    assert session.fallback_active
    for obs in (first, second):
        assert obs.ok and obs.backend_name == "piper" and obs.fallback_used
        np.testing.assert_array_equal(obs.samples, piper.samples)
    runtime.synthesize.assert_called_once()
    assert piper.run.call_count == 2


@pytest.mark.asyncio
async def test_piper_path_never_imports_optional_runtime(monkeypatch, piper):
    original_import = builtins.__import__
    forbidden = []

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".")[0] in {"tensorrt", "pycuda"} or "piper_tensorrt" in name or (
            name == "app.services" and "piper_tensorrt" in (fromlist or ())
        ):
            forbidden.append(name)
            raise AssertionError(f"Default path imported optional runtime: {name}")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(tts.settings, "tts_backend", "piper")
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    namespace = runpy.run_path(str(tts.__file__), run_name="_test_lazy_tensorrt_tts")
    try:
        samples = await namespace["synthesize"]("Original Piper only")
        assert await namespace["initialize_tts"]() == {"backend": "piper", "preloaded": False}
        np.testing.assert_array_equal(samples, piper.samples)
        assert forbidden == []
    finally:
        namespace["_executor"].shutdown(wait=True)