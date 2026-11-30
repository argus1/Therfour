"""Deterministic offline device benchmark checks; no real models or GPU needed."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from benchmarks import whisper_device_benchmark as benchmark


@pytest.fixture
def args(tmp_path):
    sample = tmp_path / "speech.wav"
    sample.write_bytes(b"local fixture")
    parsed = benchmark.parse_args(["--samples", f"en={sample}", "--languages", "en",
                                   "--durations", "4", "--models", "tiny", "--devices", "cpu",
                                   "--output-prefix", str(tmp_path / "report.json")])
    with patch.object(benchmark, "_local_model_path", return_value="/cached/tiny"):
        yield parsed


@pytest.mark.parametrize("device,supported,expected", [
    ("cpu", {"int8", "float32"}, "int8"),
    ("cpu", {"float32"}, "float32"),
    ("cuda", {"float16", "int8_float16", "float32"}, "float16"),
    ("cuda", {"int8_float16", "float32"}, "int8_float16"),
    ("cuda", {"float32"}, "float32"),
])
def test_compute_type_negotiates_supported_preferences(device, supported, expected):
    ct2 = SimpleNamespace(get_cuda_device_count=lambda: 1,
                          get_supported_compute_types=Mock(return_value=supported))
    assert benchmark._negotiate(ct2, device, 0) == (expected, sorted(supported))
    ct2.get_supported_compute_types.assert_called_once_with(device, device_index=0)


def test_cuda_unavailable_never_negotiates_cpu():
    ct2 = SimpleNamespace(get_cuda_device_count=lambda: 0, get_supported_compute_types=Mock())
    with pytest.raises(RuntimeError, match="cannot see"):
        benchmark._negotiate(ct2, "cuda", 0)
    ct2.get_supported_compute_types.assert_not_called()


def test_no_compatible_compute_type_is_explicit():
    ct2 = SimpleNamespace(get_supported_compute_types=lambda *a, **k: {"float16"})
    with pytest.raises(RuntimeError, match="no supported"):
        benchmark._negotiate(ct2, "cpu", 0)


def test_local_model_requires_tokenizer_without_constructor_download(tmp_path):
    for filename in ("model.bin", "config.json"):
        (tmp_path / filename).touch()
    with patch("faster_whisper.utils.download_model") as resolve:
        with pytest.raises(FileNotFoundError, match="tokenizer.json"):
            benchmark._local_model_path(str(tmp_path), None)
        resolve.assert_not_called()
    (tmp_path / "tokenizer.json").touch()
    with patch("faster_whisper.utils.download_model", return_value=str(tmp_path)) as resolve:
        assert benchmark._local_model_path("tiny", tmp_path) == str(tmp_path)
        resolve.assert_called_once_with("tiny", local_files_only=True, cache_dir=str(tmp_path))


@pytest.mark.parametrize("options", [
    ["--durations", "0"], ["--durations", "nan"], ["--durations", "inf"],
    ["--repeats", "0"], ["--gpu-poll-interval", "0"], ["--device-index", "-1"],
])
def test_invalid_cli_values_fail(args, options):
    with pytest.raises(SystemExit):
        benchmark.parse_args(["--samples", f"en={args.sample_paths['en']}", "--languages", "en", *options])


def test_cli_requires_every_language_and_local_samples(tmp_path):
    with pytest.raises(SystemExit):
        benchmark.parse_args([])
    with pytest.raises(SystemExit):
        benchmark.parse_args(["--samples", f"en={tmp_path / 'missing.wav'}"])
    sample = tmp_path / "exists.wav"
    sample.touch()
    with pytest.raises(SystemExit):
        benchmark.parse_args(["--samples", f"en={sample}"])
    with pytest.raises(SystemExit):
        benchmark.parse_args(["--samples", f"en={sample}", "--samples", f"en={sample}"])


def test_repeat_crop_and_input_fingerprint(args):
    args.durations = [4 / benchmark.SAMPLE_RATE, 1 / benchmark.SAMPLE_RATE]
    with patch("faster_whisper.audio.decode_audio", return_value=np.array([0.1, 0.2], dtype=np.float32)):
        audio, sources = benchmark._prepare_samples(args)
    np.testing.assert_array_equal(audio["en", args.durations[0]], np.array([0.1, 0.2, 0.1, 0.2], dtype=np.float32))
    assert len(audio["en", args.durations[1]]) == 1
    assert len(sources["en"]["sha256"]) == 64


def test_empty_audio_fails_before_loading(args):
    with patch("faster_whisper.audio.decode_audio", return_value=np.array([])):
        with pytest.raises(ValueError, match="empty"):
            benchmark._prepare_samples(args)


@pytest.mark.parametrize("mode", ["ok", "empty", "generator_error"])
def test_full_generator_is_timed_and_validated(mode):
    clock = [0.0]

    def segments():
        clock[0] += 2
        yield SimpleNamespace(text=" hello " if mode != "empty" else " ")
        clock[0] += 3
        if mode == "generator_error":
            raise RuntimeError("lazy decode failed")
        yield SimpleNamespace(text=" world " if mode != "empty" else "")

    model = SimpleNamespace(transcribe=Mock(return_value=(segments(), SimpleNamespace(
        language="en", language_probability=0.99))))
    with (patch.object(benchmark, "GPUMemorySampler") as sampler,
          patch.object(benchmark.time, "perf_counter", side_effect=lambda: clock[0])):
        sampler.return_value.summary.return_value = {"peak_decode_process_mib": None}
        result = benchmark._decode_once(model, np.zeros(16000), "en", 1, 0.1)
    assert result["latency_s"] == 5
    assert result["rtf"] == 5
    assert result["ok"] is (mode == "ok")
    assert bool(result["error"]) is (mode != "ok")
    if mode == "ok":
        assert result["text"] == "hello world"
        assert result["language_matches"] is True
    model.transcribe.assert_called_once()
    assert model.transcribe.call_args.kwargs["language"] is None


@pytest.mark.parametrize("observed_device,observed_type,raises", [
    ("cuda", "float16", False), ("cpu", "float32", False), ("cpu", "int8", True),
])
def test_load_failure_and_silent_fallback_are_not_retried(args, observed_device, observed_type, raises):
    factory = Mock(return_value=SimpleNamespace(model=SimpleNamespace(
        device=observed_device, compute_type=observed_type)))
    if raises:
        factory.side_effect = RuntimeError("load failed")
    ct2 = SimpleNamespace(get_supported_compute_types=lambda *a, **k: {"int8"})
    result = benchmark._run_case(args, "tiny", "cpu", {}, ct2, factory)
    assert result["ok"] is False
    assert result["error"]
    assert result["load_s"] is not None
    factory.assert_called_once()
    assert factory.call_args.kwargs["local_files_only"] is True


@pytest.mark.parametrize("device,selected,observed", [
    ("cpu", "int8", "int8_float32"), ("cuda", "float16", "float16"),
])
def test_successful_placement_and_cpu_int8_alias(args, device, selected, observed):
    model = SimpleNamespace(model=SimpleNamespace(device=device, compute_type=observed))
    factory = Mock(return_value=model)
    ct2 = SimpleNamespace(get_cuda_device_count=lambda: 1,
                          get_supported_compute_types=lambda *a, **k: {selected})
    with patch.object(benchmark, "_decode_once", return_value={"ok": True, "latency_s": 1, "rtf": 0.25}):
        case = benchmark._run_case(args, "tiny", device, {("en", 4): np.zeros(64000)}, ct2, factory)
    assert case["ok"] is True
    assert case["observed_device"] == device
    assert case["observed_compute_type"] == observed
    assert factory.call_args.kwargs["device"] == device


def test_aggregates_exclude_errors_and_interpolate():
    result = benchmark._aggregate([{"ok": True, "latency_s": n, "rtf": n / 4} for n in (1, 3)]
                                  + [{"ok": False, "latency_s": 100, "rtf": 25}])
    assert result == {"successes": 2, "failures": 1, "latency_s_p50": 2,
                      "latency_s_p95": 2.9, "rtf_p50": 0.5, "rtf_p95": 0.725}
    assert benchmark._aggregate([{"ok": False}])["rtf_p95"] is None


def test_gpu_memory_only_current_pid_and_decode_peak():
    with patch.object(benchmark, "_nvidia_query", return_value=[
        [str(benchmark.os.getpid()), "GPU-a", "20"], ["-1", "GPU-a", "9000"],
    ]):
        assert benchmark._process_memory()["processes"] == [{"gpu_uuid": "GPU-a", "used_mib": 20}]
    sampler = benchmark.GPUMemorySampler(0.1)
    sampler.samples = [
        {"phase": "before", "processes": [{"used_mib": 999}]},
        {"phase": "decoding", "processes": [{"used_mib": 20}, {"used_mib": 10}]},
        {"phase": "after", "processes": [{"used_mib": 888}]},
    ]
    assert sampler.summary()["peak_decode_process_mib"] == 30
    sampler.decode_start_s, sampler.decode_end_s = 1, 3
    sampler.samples = [
        {"phase": "decoding", "query_start_s": 0, "query_end_s": 2, "processes": [{"used_mib": 999}]},
        {"phase": "decoding", "query_start_s": 1, "query_end_s": 2, "processes": [{"used_mib": 20}]},
        {"phase": "decoding", "query_start_s": 2, "query_end_s": 4, "processes": [{"used_mib": 888}]},
    ]
    assert sampler.summary()["peak_decode_process_mib"] == 20
    sampler.samples = [{"phase": "decoding", "processes": [], "error": "unavailable"}]
    assert sampler.summary()["peak_decode_process_mib"] is None


def test_missing_nvidia_is_explicit():
    with patch.object(benchmark.subprocess, "run", side_effect=FileNotFoundError("no nvidia-smi")):
        result = benchmark._process_memory()
    assert result["processes"] == []
    assert "no nvidia-smi" in result["error"]


@pytest.mark.parametrize("failure", [None, "empty", "load", "input"])
def test_main_writes_both_artifacts_and_exit_status(args, failure):
    info = SimpleNamespace(language="en", language_probability=0.9)
    model = SimpleNamespace(model=SimpleNamespace(device="cpu", compute_type="int8"),
                            transcribe=lambda *a, **k: (iter([SimpleNamespace(
                                text="" if failure == "empty" else "hello")]), info))
    with (patch.object(benchmark, "_metadata", return_value={}),
          patch.object(benchmark, "GPUMemorySampler") as sampler,
          patch("ctranslate2.get_cuda_device_count", return_value=0),
          patch("ctranslate2.get_supported_compute_types", return_value={"int8"}),
          patch("faster_whisper.WhisperModel", return_value=model) as factory,
          patch.object(benchmark, "_prepare_samples", return_value=({("en", 4): np.zeros(64000)}, {})) as prepare):
        sampler.return_value.summary.return_value = {"peak_decode_process_mib": None}
        if failure == "load":
            factory.side_effect = RuntimeError("model missing from local cache")
        if failure == "input":
            prepare.side_effect = ValueError("broken audio")
        argv = ["--models", "tiny", "--devices", "cpu", "--durations", "4", "--languages", "en",
                "--samples", f"en={args.sample_paths['en']}", "--repeats", "2",
                "--output-path", str(args.output_prefix)]
        assert benchmark.main(argv) == (0 if failure is None else 1)
    report = json.loads(args.output_prefix.read_text())
    markdown = args.output_prefix.with_suffix(".md").read_text()
    assert report["ok"] is (failure is None)
    assert report["argv"] == argv
    assert "Telemetry limitations" in markdown
    assert "no warmup" in report["methodology"]
    if failure is None:
        assert report["cases"][0]["profiles"][0]["aggregate"]["successes"] == 2
        assert "hello" in markdown
        factory.assert_called_once()