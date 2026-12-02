"""Fast CUDA TTS contract tests: fake modules, no GPU, models, or downloads."""

from __future__ import annotations

import builtins
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import runpy
import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.signal import resample_poly

from app.core.config import Settings
from app.services import tts


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    from app.services import f5_cuda

    reference = tmp_path / "reference.wav"
    # Only existence is checked by the adapter; the fake engine never decodes it.
    reference.write_bytes(b"test reference")
    values = {
        "tts_backend": "f5_cuda_local",
        "tts_fallback_backend": "none",
        "f5_cuda_model": "test-model",
        "f5_cuda_device": "cuda:0",
        "f5_cuda_ref_audio_path": str(reference),
        "f5_cuda_ref_audio_text": "Exact reference transcript.",
        "f5_cuda_nfe_step": 12,
        "f5_cuda_cfg_strength": 1.5,
        "f5_cuda_speed": 1.2,
        "f5_cuda_seed": 123,
        "f5_cuda_preload": True,
        "f5_cuda_warmup_text": "Test warmup.",
    }
    for name, value in values.items():
        monkeypatch.setattr(tts.settings, name, value)
    for name in ("_engine", "_key", "_initialization_error"):
        monkeypatch.setattr(f5_cuda, name, None)
    # A missing stub must fail locally, never fall through to real dependencies.
    for name in ("torch", "f5_tts", "f5_tts.api"):
        monkeypatch.setitem(sys.modules, name, None)
    return f5_cuda


@pytest.fixture
def cuda(runtime, monkeypatch):
    class Device:
        def __init__(self, value):
            parts = str(value).split(":")
            self.type = parts[0]
            self.index = int(parts[1]) if len(parts) == 2 else None
            if self.type not in {"cpu", "cuda", "mps"} or len(parts) > 2:
                raise RuntimeError("Invalid device string")

        def __str__(self):
            return self.type if self.index is None else f"{self.type}:{self.index}"

        def __eq__(self, other):
            return isinstance(other, Device) and str(self) == str(other)

    def device_name(device):
        if device.index not in (None, 0):
            raise AssertionError("Invalid device id")
        return "Fake GPU"

    engine = SimpleNamespace(
        device=tts.settings.f5_cuda_device,
        infer=Mock(return_value=(np.linspace(-0.2, 0.2, 240), 24000, None)),
    )
    factory = Mock(return_value=engine)
    torch = ModuleType("torch")
    torch.device = Device
    # SciPy's array API detection inspects already-loaded torch.Tensor.
    torch.Tensor = type("Tensor", (), {})
    torch.cuda = SimpleNamespace(
        is_available=Mock(return_value=True),
        get_device_name=Mock(side_effect=device_name),
    )
    torch.__version__ = "test"
    torch.version = SimpleNamespace(cuda="test")
    torch.inference_mode = Mock(side_effect=nullcontext)
    package = ModuleType("f5_tts")
    package.__path__ = []
    api = ModuleType("f5_tts.api")
    api.F5TTS = factory
    package.api = api
    for name, module in (("torch", torch), ("f5_tts", package), ("f5_tts.api", api)):
        monkeypatch.setitem(sys.modules, name, module)
    return SimpleNamespace(engine=engine, factory=factory, torch=torch)


@pytest.fixture
def piper(monkeypatch):
    """Keep the real async Piper adapter and fallback wrappers, fake only I/O."""
    samples = np.array([0, 1000, -1000, 0], dtype=np.int16)
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout=samples.tobytes()))
    monkeypatch.setattr(tts.subprocess, "run", run)
    return SimpleNamespace(run=run, samples=samples.astype(np.float32) / 32768)


@pytest.mark.asyncio
async def test_piper_and_runtime_import_do_not_import_optional_dependencies(monkeypatch, piper):
    """Execute fresh modules as well as a real Piper call under an import guard."""
    from app.services import f5_cuda

    original_import = builtins.__import__
    forbidden = []

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".")[0] in {"torch", "f5_tts"} or (
            name == "app.services" and "f5_cuda" in (fromlist or ())
        ):
            forbidden.append(name)
            raise AssertionError(f"Piper imported optional dependency: {name}")
        return original_import(name, globals, locals, fromlist, level)

    for name in ("torch", "f5_tts", "f5_tts.api"):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    runpy.run_path(str(f5_cuda.__file__), run_name="_test_lazy_f5_cuda")
    namespace = runpy.run_path(str(tts.__file__), run_name="_test_lazy_tts")
    monkeypatch.setattr(tts.settings, "tts_backend", "piper")
    samples = await namespace["synthesize"]("Piper only.")
    report = await namespace["initialize_tts"]()
    np.testing.assert_array_equal(samples, piper.samples)
    assert report == {"backend": "piper", "preloaded": False}
    assert forbidden == []
    # run_path creates a separate executor; do not leave test-owned threads alive.
    namespace["_executor"].shutdown(wait=True)


def test_engine_cached_and_seed_and_generation_options_propagate(runtime, cuda):
    first, rate = runtime.synthesize("First")
    second, _ = runtime.synthesize("Second", speed=0.8)
    cuda.factory.assert_called_once_with(model="test-model", device="cuda:0")
    assert first.dtype == second.dtype == np.float32
    assert rate == 24000
    assert runtime._engine is cuda.engine
    assert runtime._initialization_error is None
    expected = {
        "ref_file": tts.settings.f5_cuda_ref_audio_path,
        "ref_text": "Exact reference transcript.",
        "nfe_step": 12,
        "cfg_strength": 1.5,
        "seed": 123,
    }
    assert cuda.engine.infer.call_args_list[0].kwargs == {
        **expected, "gen_text": "First", "speed": 1.2,
    }
    assert cuda.engine.infer.call_args_list[1].kwargs == {
        **expected, "gen_text": "Second", "speed": 0.8,
    }
    assert cuda.torch.inference_mode.call_count == 2


def test_initialization_failure_is_cached_without_reloading(runtime, cuda):
    cuda.factory.side_effect = OSError("checkpoint unavailable")
    messages = []
    for _ in range(2):
        with pytest.raises(RuntimeError, match="initialization failed.*checkpoint unavailable") as exc:
            runtime.synthesize("Hello")
        messages.append(str(exc.value))
    assert messages[0] == messages[1] == runtime._initialization_error
    cuda.factory.assert_called_once()
    cuda.torch.cuda.get_device_name.assert_called_once()
    cuda.engine.infer.assert_not_called()
    assert runtime._engine is None


@pytest.mark.parametrize("failed_first", [False, True], ids=["loaded", "failed"])
@pytest.mark.parametrize("field", [
    "f5_cuda_model", "f5_cuda_device", "f5_cuda_ref_audio_path", "f5_cuda_ref_audio_text",
])
def test_cache_key_changes_retry_loading(runtime, cuda, monkeypatch, tmp_path, field, failed_first):
    if failed_first:
        cuda.factory.side_effect = RuntimeError("temporary failure")
        with pytest.raises(RuntimeError, match="temporary failure"):
            runtime.synthesize("First")
        cuda.factory.side_effect = None
    else:
        runtime.synthesize("First")
    new_reference = tmp_path / "other.wav"
    new_reference.write_bytes(b"other reference")
    replacements = {
        "f5_cuda_model": "other-model",
        "f5_cuda_device": "cuda",
        "f5_cuda_ref_audio_path": str(new_reference),
        "f5_cuda_ref_audio_text": "Changed transcript.",
    }
    monkeypatch.setattr(tts.settings, field, replacements[field])
    cuda.engine.device = tts.settings.f5_cuda_device
    runtime.synthesize("Retried")
    assert cuda.factory.call_count == 2
    assert runtime._initialization_error is None
    assert runtime._engine is cuda.engine
    cuda.factory.assert_called_with(
        model=tts.settings.f5_cuda_model, device=tts.settings.f5_cuda_device,
    )


def test_generation_setting_changes_apply_without_reloading(runtime, cuda, monkeypatch):
    runtime.synthesize("First")
    for field, value in (("seed", 99), ("nfe_step", 4), ("cfg_strength", 0.0), ("speed", 0.7)):
        monkeypatch.setattr(tts.settings, f"f5_cuda_{field}", value)
    runtime.synthesize("Second")
    cuda.factory.assert_called_once()
    kwargs = cuda.engine.infer.call_args.kwargs
    assert {key: kwargs[key] for key in ("seed", "nfe_step", "cfg_strength", "speed")} == {
        "seed": 99, "nfe_step": 4, "cfg_strength": 0.0, "speed": 0.7,
    }


@pytest.mark.parametrize("reference", ["empty", "missing", "directory", "blank-transcript"])
def test_reference_validation_happens_before_optional_imports(runtime, monkeypatch, tmp_path, reference):
    if reference == "blank-transcript":
        monkeypatch.setattr(tts.settings, "f5_cuda_ref_audio_text", " \n\t")
        message = "exact reference transcript"
    else:
        path = {"empty": "", "missing": str(tmp_path / "missing.wav"), "directory": str(tmp_path)}
        monkeypatch.setattr(tts.settings, "f5_cuda_ref_audio_path", path[reference])
        message = "reference audio file"
    with pytest.raises(RuntimeError, match=message):
        runtime.synthesize("Hello")
    assert runtime._engine is None
    assert "initialization failed" in runtime._initialization_error


@pytest.mark.parametrize("case", ["unavailable", "cpu", "mps", "invalid-index", "invalid-device", "engine-cpu"])
def test_rejects_unavailable_or_wrong_cuda_device(runtime, cuda, monkeypatch, case):
    message = "CUDA-enabled"
    if case == "unavailable":
        cuda.torch.cuda.is_available.return_value = False
    elif case in {"cpu", "mps"}:
        monkeypatch.setattr(tts.settings, "f5_cuda_device", case)
    elif case == "invalid-index":
        monkeypatch.setattr(tts.settings, "f5_cuda_device", "cuda:99")
        message = "Invalid device id"
    elif case == "invalid-device":
        monkeypatch.setattr(tts.settings, "f5_cuda_device", "not-a-device")
        message = "Invalid device string"
    else:
        cuda.engine.device = "cpu"
        message = "F5 selected cpu, requested cuda:0"
    with pytest.raises(RuntimeError, match=message):
        runtime.synthesize("Hello")
    assert runtime._engine is None
    cuda.engine.infer.assert_not_called()
    assert cuda.factory.call_count == (1 if case == "engine-cpu" else 0)


@pytest.mark.asyncio
async def test_application_resamples_native_audio_to_float32(runtime, cuda):
    source = np.sin(np.arange(240, dtype=np.float64) / 10) * 0.2
    cuda.engine.infer.return_value = (source, 24000, None)
    samples = await tts.synthesize("Resample me.", voice="ignored", language="ja")
    assert samples.dtype == np.float32
    assert samples.shape == (221,)
    assert np.isfinite(samples).all()
    np.testing.assert_allclose(
        samples, resample_poly(source.astype(np.float32), 22050, 24000), rtol=1e-6,
    )


@pytest.mark.parametrize("options, expected_speed", [
    (None, 1.2), ({}, 1.2), ({"rate": 1.7}, 1.7),
    ({"speed": 0.6}, 0.6), ({"speakingRate": "1.8"}, 1.8),
])
def test_application_speed_aliases(runtime, cuda, options, expected_speed):
    tts._synthesize_f5_cuda_local_sync("Hello", options=options)
    assert cuda.engine.infer.call_args.kwargs["speed"] == expected_speed
    assert cuda.engine.infer.call_args.kwargs["seed"] == 123


def test_unrelated_options_preserve_configured_cuda_speed(runtime, cuda):
    tts._synthesize_f5_cuda_local_sync("Hello", options={"speaker": 2})
    assert cuda.engine.infer.call_args.kwargs["speed"] == tts.settings.f5_cuda_speed


def test_fractional_backend_sample_rate_is_rejected(runtime, cuda):
    cuda.engine.infer.return_value = ([0.1, 0.2], 24000.5, None)
    with pytest.raises(ValueError, match="sample rate"):
        runtime.synthesize("Invalid fractional sample rate")


@pytest.mark.parametrize("text", ["", " \n\t"])
def test_empty_text_does_not_initialize_engine(runtime, cuda, text):
    with pytest.raises(tts.EmptyOutputError, match="empty text"):
        tts._synthesize_f5_cuda_local_sync(text)
    cuda.factory.assert_not_called()


@pytest.mark.parametrize("stage", ["initialization", "inference"])
def test_application_translates_runtime_failures_to_unsupported(runtime, cuda, stage):
    target = cuda.factory if stage == "initialization" else cuda.engine.infer
    target.side_effect = RuntimeError("CUDA out of memory")
    with pytest.raises(tts.UnsupportedError, match="F5 CUDA synthesis failed.*CUDA out of memory") as exc:
        tts._synthesize_f5_cuda_local_sync("Hello")
    assert isinstance(exc.value.__cause__, RuntimeError)
    assert (runtime._initialization_error is not None) == (stage == "initialization")


def test_missing_dependencies_are_translated_without_real_import(runtime):
    with pytest.raises(tts.UnsupportedError, match="initialization failed.*torch"):
        tts._synthesize_f5_cuda_local_sync("Hello")


@pytest.mark.parametrize("audio, rate, message", [
    ([], 24000, "empty, non-mono, or non-finite"),
    ([float("nan")], 24000, "empty, non-mono, or non-finite"),
    ([float("inf")], 24000, "empty, non-mono, or non-finite"),
    ([[0.1, 0.2]], 24000, "empty, non-mono, or non-finite"),
    (0.1, 24000, "empty, non-mono, or non-finite"),
    ([0.1], 0, "invalid sample rate"),
    ([0.1], -24000, "invalid sample rate"),
    ([0.1], "invalid", "invalid literal"),
    ([0.1], None, "int\\(\\) argument"),
    ([0.1], float("nan"), "cannot convert float NaN"),
    ([0.1], float("inf"), "cannot convert float infinity"),
])
def test_invalid_backend_audio_is_rejected_and_normalized(runtime, cuda, audio, rate, message):
    cuda.engine.infer.return_value = (audio, rate, None)
    with pytest.raises((ValueError, TypeError, OverflowError), match=message):
        runtime.synthesize("Native path")
    with pytest.raises(tts.UnsupportedError, match="F5 CUDA synthesis failed"):
        tts._synthesize_f5_cuda_local_sync("Application path")
    # Bad inference output must not poison the initialization cache.
    cuda.factory.assert_called_once()
    assert runtime._initialization_error is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["initialization", "inference"])
async def test_regular_wrapper_really_falls_back_to_piper(runtime, cuda, piper, monkeypatch, stage):
    monkeypatch.setattr(tts.settings, "tts_fallback_backend", "piper")
    target = cuda.factory if stage == "initialization" else cuda.engine.infer
    target.side_effect = RuntimeError("CUDA unavailable")
    synthesizer = tts._build_synthesizer()
    assert isinstance(synthesizer, tts.FallbackSpeechSynthesizer)
    for text in ("First", "Second"):
        result = await tts.synthesize_with_observability(text, synthesizer=synthesizer)
        assert result.ok
        assert result.backend_name == "piper"
        assert result.fallback_used
        np.testing.assert_array_equal(result.samples, piper.samples)
    cuda.factory.assert_called_once()
    assert cuda.engine.infer.call_count == (0 if stage == "initialization" else 2)
    assert piper.run.call_count == 2


@pytest.mark.asyncio
async def test_session_fallback_is_sticky_but_does_not_poison_engine(runtime, cuda, piper, monkeypatch):
    monkeypatch.setattr(tts.settings, "tts_fallback_backend", "piper")
    cuda.engine.infer.side_effect = RuntimeError("CUDA inference failed")
    session = tts.build_session_synthesizer()
    assert isinstance(session, tts.SessionStickyFallbackSpeechSynthesizer)
    np.testing.assert_array_equal(await session.synthesize("First"), piper.samples)
    assert session.fallback_active
    assert session.backend_name == "piper"
    # Even a now-healthy engine must not be used again by this call session.
    cuda.engine.infer.side_effect = None
    np.testing.assert_array_equal(await session.synthesize("Second"), piper.samples)
    assert session.last_call_backend_name == "piper"
    assert session.last_call_fallback_used
    cuda.engine.infer.assert_called_once()
    assert piper.run.call_count == 2
    next_session = tts.build_session_synthesizer()
    assert (await next_session.synthesize("New session")).dtype == np.float32
    assert not next_session.fallback_active
    assert not next_session.last_call_fallback_used
    cuda.factory.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend, preload", [("piper", True), ("f5_http", True), ("f5_cuda_local", False)])
async def test_startup_skips_unrequested_cuda_preload(runtime, monkeypatch, backend, preload):
    monkeypatch.setattr(tts.settings, "tts_backend", backend)
    monkeypatch.setattr(tts.settings, "f5_cuda_preload", preload)
    build = Mock(side_effect=AssertionError("must not construct a synthesizer"))
    monkeypatch.setattr(tts, "_build_synthesizer", build)
    assert await tts.initialize_tts() == {"backend": backend, "preloaded": False}
    build.assert_not_called()


@pytest.mark.asyncio
async def test_startup_warms_real_cuda_adapter_and_reuses_engine(runtime, cuda):
    report = await tts.initialize_tts()
    assert report == {
        "backend": "f5_cuda_local", "requested_backend": "f5_cuda_local",
        "preloaded": True, "fallback_used": False,
        "cold_synthesis_ms": report["cold_synthesis_ms"],
    }
    assert report["cold_synthesis_ms"] >= 0
    assert cuda.engine.infer.call_args.kwargs["gen_text"] == "Test warmup."
    await tts.synthesize("Live call")
    cuda.factory.assert_called_once()
    assert cuda.engine.infer.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["initialization", "inference"])
@pytest.mark.parametrize("fallback", ["none", "piper"])
async def test_startup_fallback_and_no_fallback_propagation(runtime, cuda, piper, monkeypatch, stage, fallback):
    monkeypatch.setattr(tts.settings, "tts_fallback_backend", fallback)
    target = cuda.factory if stage == "initialization" else cuda.engine.infer
    target.side_effect = RuntimeError("warmup failed")
    if fallback == "none":
        with pytest.raises(tts.UnsupportedError, match="warmup failed"):
            await tts.initialize_tts()
        piper.run.assert_not_called()
    else:
        report = await tts.initialize_tts()
        assert report["backend"] == "piper"
        assert report["requested_backend"] == "f5_cuda_local"
        assert report["preloaded"] and report["fallback_used"]
        piper.run.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_lifespan_runs_tts_before_ollama_and_propagates_failure(runtime, cuda, monkeypatch, fail):
    import app.main as main

    application = SimpleNamespace(state=SimpleNamespace())
    gpu = Mock()

    async def bootstrap():
        # TTS report must already be published before Ollama bootstrap starts.
        assert application.state.tts_startup["preloaded"]
        assert cuda.engine.infer.call_count == 1
        gpu.assert_called_once_with(tts.settings)

    ollama = AsyncMock(side_effect=bootstrap)
    monkeypatch.setattr(main, "configure_gpu", gpu)
    monkeypatch.setattr(main, "ensure_model_loaded", ollama)
    if fail:
        cuda.engine.infer.side_effect = RuntimeError("startup CUDA failure")
        with pytest.raises(tts.UnsupportedError, match="startup CUDA failure"):
            async with main.lifespan(application):
                pytest.fail("failed startup must not yield")
        ollama.assert_not_awaited()
        assert not hasattr(application.state, "tts_startup")
    else:
        async with main.lifespan(application):
            assert application.state.tts_startup["backend"] == "f5_cuda_local"
        ollama.assert_awaited_once_with()


def test_concurrent_initialization_and_inference_share_one_lock(runtime, cuda, monkeypatch):
    """Event handshakes, not sleeps, establish actual contention on the lock."""
    workers = 4
    all_attempted = threading.Event()
    loading = threading.Event()
    allow_load = threading.Event()
    inferring = threading.Event()
    allow_inference = threading.Event()

    class ObservedLock:
        def __init__(self):
            self.lock = threading.Lock()
            self.counter_lock = threading.Lock()
            self.attempts = 0
            self.entries = 0

        def __enter__(self):
            with self.counter_lock:
                self.attempts += 1
                if self.attempts == workers:
                    all_attempted.set()
            self.lock.acquire()
            self.entries += 1

        def __exit__(self, *exc):
            self.lock.release()

    observed = ObservedLock()
    monkeypatch.setattr(runtime, "_lock", observed)

    def construct(**kwargs):
        loading.set()
        assert allow_load.wait(3), "test did not release model construction"
        return cuda.engine

    def infer(**kwargs):
        inferring.set()
        assert allow_inference.wait(3), "test did not release inference"
        return np.ones(24), 24000, None

    cuda.factory.side_effect = construct
    cuda.engine.infer.side_effect = infer
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(runtime.synthesize, f"Concurrent {i}") for i in range(workers)]
        try:
            assert all_attempted.wait(3), "workers did not contend on the shared lock"
            assert loading.wait(3)
            assert observed.entries == 1
            cuda.factory.assert_called_once()
            cuda.engine.infer.assert_not_called()
            allow_load.set()
            assert inferring.wait(3)
            assert observed.entries == 1
            assert cuda.engine.infer.call_count == 1
        finally:
            allow_load.set()
            allow_inference.set()
        results = [future.result(timeout=3) for future in futures]
    cuda.factory.assert_called_once()
    assert cuda.engine.infer.call_count == workers
    assert observed.entries == workers
    assert all(samples.dtype == np.float32 and rate == 24000 for samples, rate in results)


@pytest.mark.parametrize("field, value", [
    ("f5_cuda_nfe_step", 0), ("f5_cuda_cfg_strength", -1),
    ("f5_cuda_speed", 0), ("f5_cuda_speed", -1), ("f5_cuda_seed", -1),
])
def test_config_rejects_invalid_generation_settings(field, value):
    with pytest.raises(ValidationError, match=field):
        Settings(_env_file=None, **{field: value})