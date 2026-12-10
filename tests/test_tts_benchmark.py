"""Fast benchmark regressions: no models, network calls, or GPU execution."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from benchmarks import tts_comparison_benchmark as benchmark


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    for key in ("F5_MLX_REF_AUDIO_PATH", "F5_CUDA_REF_AUDIO_PATH",
                "F5_MLX_REF_AUDIO_TEXT", "F5_CUDA_REF_AUDIO_TEXT"):
        monkeypatch.delenv(key, raising=False)
    reference = tmp_path / "reference" / "piper_reference.wav"
    monkeypatch.setattr(benchmark, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(benchmark, "DEFAULT_REFERENCE_PATH", reference)
    for backend in ("MLX", "CUDA"):
        monkeypatch.setattr(benchmark, f"F5_{backend}_REF_AUDIO_PATH", str(reference))
        monkeypatch.setattr(benchmark, f"F5_{backend}_REF_AUDIO_TEXT", benchmark.REFERENCE_TEXT)
    monkeypatch.setattr(benchmark, "BENCHMARK_RUNS", 2)
    monkeypatch.setattr(benchmark, "F5_CUDA_SEED", 42)
    monkeypatch.setattr(benchmark, "PASSAGES", benchmark.PASSAGES[:1])
    monkeypatch.setattr(benchmark, "SILENCE_DURATION_S", 0.001)
    for loader in (benchmark._piper_voice, benchmark._f5_cuda_engine):
        monkeypatch.delattr(loader, "_cache", raising=False)
    yield tmp_path
    for loader in (benchmark._piper_voice, benchmark._f5_cuda_engine):
        if hasattr(loader, "_cache"):
            delattr(loader, "_cache")


def wav(value=0.25):
    return benchmark._pcm_float_to_wav_bytes(np.full(16, value, dtype=np.float32), 22050)


def report():
    return benchmark.BenchmarkReport("test", "piper.onnx", "http://test", "en_default", 2)


def test_direct_script_import_and_environment_paths(monkeypatch, tmp_path):
    results = tmp_path / "not-created-on-import"
    monkeypatch.setenv("TTS_RESULTS_DIR", str(results))
    monkeypatch.setenv("PIPER_MODEL_PATH", "/custom/voice.onnx")
    monkeypatch.setenv("F5_CUDA_SEED", "42")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(benchmark.REPO_ROOT)])
    module = runpy.run_path(str(Path(benchmark.__file__)), run_name="benchmark_import_test")
    assert module["RESULTS_DIR"] == results
    assert module["PIPER_MODEL_PATH"] == "/custom/voice.onnx"
    assert module["F5_CUDA_SEED"] == 42
    assert str(benchmark.REPO_ROOT) in sys.path
    assert not results.exists()


def test_piper_repeatability_disables_onnx_noise(isolated, monkeypatch):
    def synthesize(text, output, *, syn_config):
        assert syn_config.noise_scale == 0.0
        assert syn_config.noise_w_scale == 0.0
        assert syn_config.length_scale == 1.0
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(22050)
        output.writeframes(np.random.randint(-1000, 1000, 16, dtype=np.int16).tobytes())

    monkeypatch.setattr(benchmark, "_piper_voice", lambda: SimpleNamespace(synthesize_wav=synthesize))
    monkeypatch.setitem(sys.modules, "piper.config", SimpleNamespace(SynthesisConfig=SimpleNamespace))
    assert benchmark.synthesize_piper("same text")[0] == benchmark.synthesize_piper("same text")[0]


def test_default_reference_is_separate_stable_and_uses_matching_text(isolated, monkeypatch):
    synthesize = Mock(return_value=(wav(), 1))
    monkeypatch.setattr(benchmark, "synthesize_piper", synthesize)
    benchmark.prepare_reference_audio()
    reference = benchmark.DEFAULT_REFERENCE_PATH
    initial = reference.read_bytes()
    benchmark.prepare_reference_audio()
    assert reference.read_bytes() == initial
    assert reference.name != "MOS_moderate.wav"
    synthesize.assert_called_once_with(benchmark.REFERENCE_TEXT)


def test_supplied_legacy_reference_survives_mos_generation(isolated, monkeypatch):
    reference = isolated / "MOS_moderate.wav"
    reference.write_bytes(wav(0.5))
    original = reference.read_bytes()
    for backend in ("MLX", "CUDA"):
        monkeypatch.setattr(benchmark, f"F5_{backend}_REF_AUDIO_PATH", str(reference))
        monkeypatch.setattr(benchmark, f"F5_{backend}_REF_AUDIO_TEXT", "User's matching transcript.")
    synthesize = Mock(return_value=(wav(), 1))
    monkeypatch.setattr(benchmark, "synthesize_piper", synthesize)
    monkeypatch.setattr(benchmark, "_synth_label", lambda *a: np.zeros(2, dtype=np.float32))
    benchmark.prepare_reference_audio()
    synthesize.assert_not_called()
    benchmark.generate_mos_files(report())
    assert reference.read_bytes() == original


def test_explicit_default_path_is_not_overwritten(isolated, monkeypatch):
    reference = benchmark.DEFAULT_REFERENCE_PATH
    reference.parent.mkdir()
    reference.write_bytes(wav())
    monkeypatch.setenv("F5_CUDA_REF_AUDIO_PATH", str(reference))
    monkeypatch.setenv("F5_CUDA_REF_AUDIO_TEXT", benchmark.REFERENCE_TEXT)
    synthesize = Mock(side_effect=AssertionError("must not synthesize reference"))
    monkeypatch.setattr(benchmark, "synthesize_piper", synthesize)
    benchmark.prepare_reference_audio()
    synthesize.assert_not_called()


def test_supplied_reference_requires_matching_transcript(isolated, monkeypatch):
    reference = isolated / "user.wav"
    reference.write_bytes(wav())
    monkeypatch.setattr(benchmark, "F5_CUDA_REF_AUDIO_PATH", str(reference))
    with pytest.raises(ValueError, match="matching"):
        benchmark.prepare_reference_audio()
    assert reference.read_bytes() == wav()


def test_distinct_cuda_reference_cannot_inherit_another_transcript(isolated, monkeypatch):
    reference = isolated / "cuda.wav"
    reference.write_bytes(wav())
    monkeypatch.setenv("F5_CUDA_REF_AUDIO_PATH", str(reference))
    monkeypatch.setattr(benchmark, "F5_CUDA_REF_AUDIO_PATH", str(reference))
    monkeypatch.setattr(benchmark, "F5_MLX_REF_AUDIO_TEXT", "Another recording's transcript.")
    monkeypatch.setattr(benchmark, "F5_CUDA_REF_AUDIO_TEXT", "Another recording's transcript.")
    with pytest.raises(ValueError, match="matching F5_CUDA_REF_AUDIO_TEXT"):
        benchmark.prepare_reference_audio()
    assert reference.read_bytes() == wav()


def test_artifact_collision_cannot_overwrite_reference(isolated, monkeypatch):
    reference = isolated / "MOS_combined.wav"
    reference.write_bytes(wav())
    monkeypatch.setattr(benchmark, "F5_CUDA_REF_AUDIO_PATH", str(reference))
    with pytest.raises(ValueError, match="overwrite reference"):
        benchmark._write_artifact(reference, np.zeros(2), 22050)
    assert reference.read_bytes() == wav()


@pytest.mark.parametrize("cuda_success,cuda_mos_fails,expected", [
    (True, False, "f5_cuda_local"),
    (False, False, "f5_mlx"),
    (True, True, "f5_mlx"),
])
def test_mos_uses_successful_cuda_then_successful_fallback(
    isolated, monkeypatch, cuda_success, cuda_mos_fails, expected,
):
    data = report()
    for backend, success in (("f5_cuda_local", cuda_success), ("f5_mlx", True), ("f5", True)):
        data.add(benchmark.SynthesisResult(backend, "easy", 0, 1, 32, success))
    cuda = Mock(side_effect=RuntimeError("MOS failed")) if cuda_mos_fails else Mock(return_value=(wav(0.6), 1))
    monkeypatch.setattr(benchmark, "synthesize_piper", Mock(return_value=(wav(0.1), 1)))
    monkeypatch.setattr(benchmark, "synthesize_f5_cuda_local", cuda)
    monkeypatch.setattr(benchmark, "synthesize_f5_mlx", Mock(return_value=(wav(0.3), 1)))
    monkeypatch.setattr(benchmark, "synthesize_f5", Mock(return_value=(wav(0.4), 1)))
    monkeypatch.setattr(benchmark, "_synth_label", lambda *a: np.zeros(2, dtype=np.float32))
    benchmark.generate_mos_files(data)
    assert data.config["mos_selected_backends"]["easy"] == expected
    for backend in ("piper", expected, "f5"):
        assert Path(data.artifacts[f"{backend}/easy"]).exists()
    combined, _ = benchmark._wav_bytes_to_pcm(Path(data.artifacts["combined"]).read_bytes())
    assert np.max(combined) == pytest.approx(0.6 if expected == "f5_cuda_local" else 0.3, abs=1e-4)
    if not cuda_success:
        cuda.assert_not_called()
    if cuda_mos_fails:
        assert data.artifact_errors["f5_cuda_local/easy"] == "MOS failed"


def test_cuda_only_mos_never_calls_unavailable_mlx(isolated, monkeypatch):
    data = report()
    data.add(benchmark.SynthesisResult("f5_cuda_local", "easy", 0, 1, 32, True))
    monkeypatch.setattr(benchmark, "synthesize_piper", Mock(return_value=(wav(), 1)))
    monkeypatch.setattr(benchmark, "synthesize_f5_cuda_local", Mock(return_value=(wav(), 1)))
    mlx = Mock(side_effect=AssertionError("MLX unavailable"))
    monkeypatch.setattr(benchmark, "synthesize_f5_mlx", mlx)
    monkeypatch.setattr(benchmark, "_synth_label", lambda *a: np.zeros(2, dtype=np.float32))
    benchmark.generate_mos_files(data)
    mlx.assert_not_called()
    assert data.config["mos_selected_backends"]["easy"] == "f5_cuda_local"


def fake_cuda_imports(monkeypatch, service):
    torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=Mock()))
    real_import = benchmark.importlib.import_module

    def import_module(name):
        if name == "torch":
            return torch
        if name == "app.services.tts":
            return service
        return real_import(name)

    monkeypatch.setattr(benchmark.importlib, "import_module", import_module)
    return torch


def test_cuda_direct_seed_repeatability_and_engine_load_timing(isolated, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: clock[0])
    torch = fake_cuda_imports(monkeypatch, SimpleNamespace())
    loads = []

    def infer(**options):
        assert options["seed"] == 42
        clock[0] += 0.01
        return np.random.default_rng(options["seed"]).uniform(-0.5, 0.5, 16), 24000, None

    def load():
        loads.append(True)
        clock[0] += 0.1
        return SimpleNamespace(infer=infer)

    monkeypatch.setitem(sys.modules, "f5_tts.api", SimpleNamespace(F5TTS=lambda **kw: load()))
    first, cold = benchmark.synthesize_f5_cuda_local("repeat me")
    second, warm = benchmark.synthesize_f5_cuda_local("repeat me")
    assert first == second
    assert cold == pytest.approx(110)
    assert warm == pytest.approx(10)
    assert len(loads) == 1
    assert torch.cuda.synchronize.call_count == 4


def test_cuda_prefers_application_wrapper_and_sets_configuration(isolated, monkeypatch):
    shared = Mock(return_value=np.full(16, 0.1, dtype=np.float32))
    service = SimpleNamespace(_synthesize_f5_cuda_local_sync=shared, settings=SimpleNamespace())
    fake_cuda_imports(monkeypatch, service)
    direct = Mock(side_effect=AssertionError("must use shared API"))
    monkeypatch.setattr(benchmark, "_f5_cuda_engine", direct)
    audio, _ = benchmark.synthesize_f5_cuda_local("hello")
    pcm, sr = benchmark._wav_bytes_to_pcm(audio)
    assert sr == 22050 and pcm.dtype == np.float32
    assert service.settings.f5_cuda_seed == 42
    assert service.settings.f5_cuda_ref_audio_text == benchmark.REFERENCE_TEXT
    assert service.settings.f5_cuda_model == benchmark.F5_CUDA_MODEL
    shared.assert_called_once_with("hello", voice=benchmark.F5_VOICE, language="en-US", options=None)
    direct.assert_not_called()


def test_standalone_cuda_does_not_require_application_dependencies(isolated, monkeypatch):
    real_import = benchmark.importlib.import_module

    def import_module(name):
        if name == "torch":
            return SimpleNamespace(cuda=SimpleNamespace(synchronize=Mock()))
        if name == "app.services.tts":
            raise ModuleNotFoundError("web application dependency not installed")
        return real_import(name)

    monkeypatch.setattr(benchmark.importlib, "import_module", import_module)
    direct = Mock(return_value=wav())
    monkeypatch.setattr(benchmark, "_synthesize_f5_cuda_direct", direct)
    audio, _ = benchmark.synthesize_f5_cuda_local("standalone")
    assert audio == wav()
    direct.assert_called_once_with("standalone")


def test_run_records_cold_warmup_and_warm_separately_and_saves_config(isolated, monkeypatch):
    events = []
    clock = [0.0]
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: clock[0])

    def synthesize(backend):
        def call(text):
            events.append((backend, text))
            clock[0] += 0.1 if sum(b == backend for b, _ in events) == 1 else 0.01
            return wav(), 10.0
        return call

    monkeypatch.setattr(benchmark, "synthesize_piper", synthesize("piper"))
    monkeypatch.setattr(benchmark, "synthesize_f5_cuda_local", synthesize("cuda"))
    monkeypatch.setattr(benchmark, "run_cuda_compatibility_check", lambda: {})

    def health(_):
        assert benchmark.DEFAULT_REFERENCE_PATH.exists()
        return True, "mock CUDA"

    monkeypatch.setattr(benchmark, "probe_f5_cuda_local_health", health)
    monkeypatch.setattr(benchmark, "probe_f5_mlx_health", lambda: (False, "unavailable"))
    monkeypatch.setattr(benchmark, "probe_f5_http_health", lambda: (False, "unavailable"))
    monkeypatch.setattr(benchmark, "probe_polly_health", lambda: (False, "unavailable"))
    data = benchmark.run_benchmark()
    for backend in ("piper", "f5_cuda_local"):
        results = [r for r in data.results if r.backend == backend]
        assert [r.phase for r in results] == ["cold", "warmup", "warm", "warm"]
        assert results[0].latency_ms == pytest.approx(100)
        assert results[1].latency_ms == pytest.approx(10)
        assert data.summary[f"{backend}/easy"]["mean_ms"] == 10
        assert data.summary[f"{backend}/easy"]["success_count"] == 2
    saved = json.loads(next(isolated.glob("TTS_benchmark_raw_*.json")).read_text())
    assert saved["config"]["seed"] == 42
    assert saved["config"]["f5_cuda"]["nfe_step"] == benchmark.F5_CUDA_NFE_STEP
    assert saved["config"]["reference_sha256"]
    assert events[:3] == [("piper", benchmark.WARMUP_TEXT), ("piper", benchmark.WARMUP_TEXT),
                          ("piper", benchmark.REFERENCE_TEXT)]


def test_cold_failure_is_timed_and_does_not_pollute_warm_summary(monkeypatch):
    data = report()
    monkeypatch.setattr(benchmark.time, "perf_counter", Mock(side_effect=[1.0, 1.5]))
    benchmark._measure_phase(data, "f5_cuda_local", Mock(side_effect=RuntimeError("load failed")), "cold")
    assert data.results[0].latency_ms == 500
    assert data.results[0].error == "load failed"
    assert not data.results[0].success
    data.summarise()
    assert data.summary["f5_cuda_local/easy"]["failure_count"] == 0