"""CPU-safe pilot benchmark contracts; never build an engine or start Piper."""

from types import SimpleNamespace
from unittest.mock import Mock
import json
import sys
import wave

import numpy as np
import pytest

from benchmarks import piper_tensorrt_benchmark as benchmark


@pytest.fixture
def setup(monkeypatch, tmp_path):
    model = tmp_path / "voice.onnx"
    model.write_bytes(b"mock onnx")
    (tmp_path / "voice.onnx.json").write_text(json.dumps({"audio": {"sample_rate": 22050}}))
    audio = np.full(2205, 0.1, dtype=np.float32)
    baseline = Mock(return_value=(audio, 22050))
    synth = Mock(return_value=(audio, 22050))
    convert = Mock(return_value={"status": "converted", "engine": "test.plan", "identity": {"gpu": "test"}})
    monkeypatch.setattr(benchmark, "synthesize_baseline", baseline)
    monkeypatch.setattr(benchmark.runtime, "synthesize", synth)
    monkeypatch.setattr(benchmark.runtime, "convert", convert)
    monkeypatch.setattr(benchmark, "_query_gpu_memory", lambda: 100.0)
    return SimpleNamespace(model=str(model), baseline=baseline, synth=synth, convert=convert)


@pytest.mark.parametrize("status", ["cached", "converted"])
def test_success_strict_runtime_and_serialization(setup, tmp_path, status):
    setup.convert.return_value["status"] = status
    report = benchmark.run_benchmark(setup.model, runs=2, conversion_timeout=17)
    assert report["status"] == "success"
    setup.convert.assert_called_once_with(setup.model, cache_dir="models/piper/tensorrt", trtexec="trtexec", timeout=17)
    assert setup.baseline.call_count == setup.synth.call_count == 6
    assert {call.args[0] for call in setup.synth.call_args_list} == {p["text"] for p in benchmark.PASSAGES}
    assert report["baseline"]["backend"] == "piper_cpu_subprocess"
    assert report["cuda_baseline"]["status"] == "unavailable"
    assert report["speedup"] is None
    assert report["optimized_quality"] == {"status": "not_evaluated", "samples": []}
    sample = report["tensorrt"]["samples"][0]
    assert sample["e2e_latency_ms"] >= 0
    assert sample["duration_s"] == pytest.approx(0.1)
    assert sample["rms"] == pytest.approx(0.1)
    assert sample["nonfinite_count"] == 0 and not sample["fallback_used"]
    assert sample["gpu_memory"]["idle_mib"] == 100
    assert sample["gpu_memory"]["delta_mib"] == 0
    output = tmp_path / "report.json"
    benchmark.write_report(report, output)
    assert json.loads(output.read_text()) == report
    assert "No speedup claimed" in output.with_suffix(".md").read_text()


@pytest.mark.parametrize("raises", [False, True])
def test_blocker_still_measures_baseline_without_fake_trt(setup, raises):
    if raises:
        setup.convert.side_effect = RuntimeError("native parser failed")
    else:
        setup.convert.return_value = {"status": "blocked", "blocker": "Range unsupported", "identity": {"gpu": "real"}}
    report = benchmark.run_benchmark(setup.model, runs=1)
    assert report["status"] == "blocked"
    assert report["conversion"]["blocker"]
    assert "identity" in report["conversion"]
    assert report["model_identity"]["model_sha256"]
    assert report["baseline"]["status"] == "success"
    assert report["tensorrt"]["metrics"] is None
    assert report["tensorrt"]["samples"] == []
    assert report["optimized_quality"] == {"status": "blocked", "samples": []}
    setup.synth.assert_not_called()


def test_runtime_error_never_calls_fallback(setup, monkeypatch):
    fallback = Mock(side_effect=AssertionError("fallback forbidden"))
    monkeypatch.setattr(benchmark.tts, "_synthesize_piper_tensorrt_sync", fallback)
    setup.synth.side_effect = RuntimeError("engine incompatible")
    report = benchmark.run_benchmark(setup.model, runs=1)
    assert report["status"] == "failed"
    assert setup.baseline.call_count == 3
    fallback.assert_not_called()
    assert report["tensorrt"]["metrics"]["valid_count"] == 0
    assert all("engine incompatible" in s["error"] for s in report["tensorrt"]["samples"])
    assert all(s["e2e_latency_ms"] >= 0 for s in report["tensorrt"]["samples"])


@pytest.mark.parametrize("audio,rate", [
    (np.array([]), 22050), (np.zeros(10), 22050), (np.array([np.nan]), 22050),
    (np.array([np.inf]), 22050), (np.ones(10), 0), (np.ones((2, 2)), 22050),
])
def test_invalid_audio_is_serializable_failure(setup, audio, rate):
    setup.synth.return_value = audio, rate
    report = benchmark.run_benchmark(setup.model, runs=1)
    assert report["status"] == "failed"
    assert all(not sample["valid"] for sample in report["tensorrt"]["samples"])
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("runs", [0, -1, 1.5, True])
def test_bad_runs_rejected_before_conversion(setup, runs):
    with pytest.raises(ValueError, match="runs"):
        benchmark.run_benchmark(setup.model, runs=runs)
    setup.convert.assert_not_called()


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_bad_timeout_rejected(setup, timeout):
    with pytest.raises(ValueError, match="conversion_timeout"):
        benchmark.run_benchmark(setup.model, conversion_timeout=timeout)


def test_baseline_forces_model_without_settings_changes(monkeypatch):
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout=np.array([123], dtype=np.int16).tobytes()))
    monkeypatch.setattr(benchmark.subprocess, "run", run)
    original_model = benchmark.tts.settings.piper_model_path
    audio, rate = benchmark.synthesize_baseline("test", "/forced/model.onnx", 16000)
    command = run.call_args.args[0]
    assert command[command.index("--model") + 1] == "/forced/model.onnx"
    assert "--cuda" not in command
    assert run.call_args.kwargs["input"] == b"test"
    assert benchmark.tts.settings.piper_model_path == original_model
    assert rate == 16000 and audio[0] == pytest.approx(123 / 32768)


def test_sampler_stops_and_reports_total_device_peak(monkeypatch):
    monkeypatch.setattr(benchmark, "_query_gpu_memory", Mock(side_effect=[100.0, 130.0, 110.0]))
    sampler = benchmark.GPUMemorySampler()
    try:
        sampler.start()
        sampler._sample()
    finally:
        result = sampler.stop()
    assert not sampler.thread.is_alive()
    assert result["scope"] == "total_device_memory_used"
    assert result["peak_mib"] == 130 and result["delta_mib"] == 30


def test_missing_gpu_telemetry_is_explicit(setup, monkeypatch):
    monkeypatch.setattr(benchmark, "_query_gpu_memory", Mock(side_effect=FileNotFoundError("no nvidia-smi")))
    report = benchmark.run_benchmark(setup.model, runs=1)
    memory = report["baseline"]["samples"][0]["gpu_memory"]
    assert memory["peak_mib"] is None and memory["idle_mib"] is None
    assert memory["errors"] == ["no nvidia-smi"]


def test_whisper_is_optional_and_strictly_local(setup, monkeypatch, tmp_path):
    loader = Mock()
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=loader))
    benchmark.run_benchmark(setup.model, runs=1)
    loader.assert_not_called()
    with pytest.raises(ValueError, match="tokenizer"):
        benchmark.load_whisper(str(tmp_path))
    loader.assert_not_called()
    (tmp_path / "tokenizer.json").write_text("{}")
    benchmark.load_whisper(str(tmp_path))
    loader.assert_called_once_with(str(tmp_path.resolve()), device="cpu", compute_type="int8", local_files_only=True)


def test_representative_quality_for_each_optimized_passage(setup, monkeypatch):
    model = Mock()
    model.transcribe.side_effect = lambda *a, **k: (iter([SimpleNamespace(text="test transcript")]), None)
    monkeypatch.setattr(benchmark, "load_whisper", lambda _: model)
    report = benchmark.run_benchmark(setup.model, runs=2, whisper_model="local-cache")
    quality = report["optimized_quality"]
    assert report["status"] == "success" and quality["status"] == "evaluated"
    assert len(quality["samples"]) == model.transcribe.call_count == 3
    assert all(sample["transcript"] == "test transcript" and sample["wer"] >= 0 for sample in quality["samples"])
    assert benchmark.word_error_rate("Hello world!", "hello world") == 0
    assert benchmark.word_error_rate("one two", "one") == 0.5


def test_quality_load_failure_is_not_success(setup, monkeypatch):
    monkeypatch.setattr(benchmark, "load_whisper", Mock(side_effect=ValueError("tokenizer missing")))
    report = benchmark.run_benchmark(setup.model, runs=1, whisper_model="missing")
    assert report["status"] == "failed"
    assert report["optimized_quality"]["status"] == "failed"


def test_main_exit_codes_and_artifacts(setup, tmp_path):
    output = tmp_path / "report.json"
    argv = ["--model", setup.model, "--output", str(output), "--runs", "1"]
    assert benchmark.main(argv) == 0
    setup.convert.return_value = {"status": "blocked", "blocker": "unsupported"}
    assert benchmark.main(argv) == 2
    assert json.loads(output.read_text())["status"] == "blocked"
    assert output.with_suffix(".md").exists()


def test_cli_bad_runs(setup, tmp_path):
    with pytest.raises(SystemExit) as exc:
        benchmark.main(["--model", setup.model, "--output", str(tmp_path / "r.json"), "--runs", "0"])
    assert exc.value.code == 2
    setup.convert.assert_not_called()


def test_conversion_success_without_engine_is_blocked(setup):
    setup.convert.return_value = {"status": "converted", "engine": None}
    report = benchmark.run_benchmark(setup.model, runs=1)
    assert report["status"] == report["conversion"]["status"] == "blocked"
    assert "compatible engine" in report["conversion"]["blocker"]
    setup.synth.assert_not_called()


def test_measurement_finally_stops_sampler_on_native_error(monkeypatch):
    instances = []

    class Sampler:
        def __init__(self):
            self.stopped = False
            instances.append(self)

        def start(self):
            pass

        def stop(self):
            self.stopped = True
            return {"scope": "total_device_memory_used"}

    monkeypatch.setattr(benchmark, "GPUMemorySampler", Sampler)
    report = benchmark.measure_backend("piper_tensorrt", Mock(side_effect=TimeoutError("native timeout")), 1)
    assert report["status"] == "failed"
    assert len(instances) == 3 and all(instance.stopped for instance in instances)
    assert all(sample["e2e_latency_ms"] >= 0 for sample in report["samples"])


def test_asr_lazy_segment_failure_is_reported(setup, monkeypatch):
    def broken_segments():
        raise RuntimeError("ASR decode failed")
        yield  # Make failure occur while consuming the faster-whisper iterator.

    model = Mock()
    model.transcribe.side_effect = lambda *a, **k: (broken_segments(), None)
    monkeypatch.setattr(benchmark, "load_whisper", lambda _: model)
    report = benchmark.run_benchmark(setup.model, runs=1, whisper_model="local-cache")
    assert report["status"] == "failed"
    assert report["optimized_quality"]["status"] == "failed"
    assert "ASR decode failed" in report["optimized_quality"]["error"]


def test_optional_synthetic_wavs(setup, tmp_path):
    audio_dir = tmp_path / "audio"
    report = benchmark.run_benchmark(setup.model, runs=1, audio_dir=audio_dir)
    assert report["status"] == "success"
    paths = sorted(audio_dir.glob("*.wav"))
    assert len(paths) == 6
    with wave.open(str(paths[0]), "rb") as source:
        assert source.getframerate() == 22050
        assert source.getnframes() == 2205
        assert source.getsampwidth() == 2


def test_baseline_failure_prevents_success(setup):
    setup.baseline.side_effect = RuntimeError("Piper unavailable")
    report = benchmark.run_benchmark(setup.model, runs=1)
    assert report["status"] == "failed"
    assert report["baseline"]["status"] == "failed"
    assert report["tensorrt"]["status"] == "success"