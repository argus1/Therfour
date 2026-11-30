"""CPU-only inference benchmark contracts: no models, server, GPU, or downloads."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from benchmarks import inference_benchmark as benchmark


class NoGPU:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def summary(self):
        return {"sample_count": 0, "peak_devices": [], "errors": ["telemetry unavailable"]}


@pytest.fixture(autouse=True)
def no_external_services(monkeypatch):
    """An accidental network/process call must fail, not exercise this host."""
    monkeypatch.setattr(benchmark, "GPUSampler", NoGPU)
    monkeypatch.setattr(benchmark, "_metadata", lambda: {"platform": "mock CPU host"})
    for owner, name in ((benchmark.urllib.request, "urlopen"),
                        (benchmark.subprocess, "run"),
                        (benchmark, "_api_json"), (benchmark, "_residency")):
        monkeypatch.setattr(owner, name, Mock(side_effect=AssertionError(f"Unexpected external call: {name}")))


@pytest.fixture
def cli(tmp_path):
    audio = tmp_path / "synthetic.wav"
    audio.write_bytes(b"mock decoder supplies the actual samples")
    workload = tmp_path / "workload.json"
    workload.write_text(json.dumps({"prompts": ["first", "second"], "tts_texts": ["hello", "world"]}))
    return ["--audio", str(audio), "--reference-text", "synthetic reference",
            "--workload", str(workload), "--stages", "stt", "--devices", "cpu",
            "--concurrency", "1", "2", "--requests", "4", "--warmup", "1",
            "--output-prefix", str(tmp_path / "out" / "inference")]


@pytest.fixture
def args(cli, tmp_path):
    a = benchmark.parse_args(cli)
    a.worker = ["stt", "cpu"]
    a.worker_output = tmp_path / "worker.json"
    return a


def install_module(monkeypatch, name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def stt_modules(monkeypatch, args, tmp_path):
    model_dir = tmp_path / "local-whisper"
    model_dir.mkdir()
    for name in ("model.bin", "config.json", "tokenizer.json"):
        (model_dir / name).write_bytes(b"fixture model")
    args.whisper_model = str(model_dir)
    model = SimpleNamespace(model=SimpleNamespace(device="cpu", compute_type="float32"),
                            transcribe=Mock())
    factory = Mock(return_value=model)
    decode = Mock(return_value=np.array([0.25, -0.5], dtype=np.float32))
    resolve = Mock(return_value=str(model_dir))
    install_module(monkeypatch, "faster_whisper", WhisperModel=factory)
    install_module(monkeypatch, "faster_whisper.audio", decode_audio=decode)
    install_module(monkeypatch, "faster_whisper.utils", download_model=resolve)
    return SimpleNamespace(model=model, factory=factory, decode=decode, resolve=resolve, path=model_dir)


@pytest.fixture
def tts_modules(monkeypatch):
    tensor = SimpleNamespace(device="cpu", dtype="torch.float32")
    engine = SimpleNamespace(device="cpu", ema_model=SimpleNamespace(parameters=lambda: iter([tensor])),
                             infer=Mock(return_value=(np.array([0.25, -0.5]), 2, None)))
    factory = Mock(return_value=engine)
    torch = install_module(monkeypatch, "torch", set_num_threads=Mock(),
                           inference_mode=nullcontext,
                           cuda=SimpleNamespace(is_available=Mock(return_value=False), synchronize=Mock()))
    install_module(monkeypatch, "f5_tts")
    install_module(monkeypatch, "f5_tts.api", F5TTS=factory)
    return SimpleNamespace(tensor=tensor, engine=engine, factory=factory, torch=torch)


def success(units=2, latency=1, first=0.25):
    return {"ok": True, "latency_s": latency, "first_response_s": first,
            "output_units": units, "unit": "tokens"}


def case_report(device="cpu", ok=True, profiles=True):
    return {"stage": "stt", "device": device, "ok": ok, "cold_start_s": 3,
            "profiles": [{"concurrency": 1, "metrics": benchmark.summarize([success()], 2),
                          "samples": [success()], "gpu": NoGPU().summary()}] if profiles else []}


def test_cli_resolves_paths_and_preserves_fixed_workload(cli):
    a = benchmark.parse_args(cli)
    assert a.audio.is_absolute() and a.workload.is_absolute()
    assert a.payloads == {"prompts": ["first", "second"], "tts_texts": ["hello", "world"]}
    assert (a.concurrency, a.requests, a.warmup) == ([1, 2], 4, 1)
    assert benchmark.parse_args(cli + ["--warmup", "0"]).warmup == 0


@pytest.mark.parametrize("options", [
    ["--audio-seconds", "0"], ["--audio-seconds", "nan"], ["--audio-seconds", "inf"],
    ["--timeout", "-1"], ["--timeout", "nan"], ["--request-timeout", "0"],
    ["--request-timeout", "inf"], ["--requests", "0"], ["--cpu-threads", "0"],
    ["--num-predict", "0"], ["--num-ctx", "0"], ["--nfe-step", "0"], ["--warmup", "-1"],
    ["--concurrency", "0"], ["--concurrency", "1", "1"], ["--concurrency", "5"],
    ["--stages", "other"], ["--devices", "gpu"], ["--reference-text", "  "],
    ["--stages", "llm"],
])
def test_cli_rejects_invalid_values(cli, options):
    with pytest.raises(SystemExit) as exc:
        benchmark.parse_args(cli + options)
    assert exc.value.code == 2


@pytest.mark.parametrize("option", ["--audio", "--workload"])
def test_cli_requires_existing_local_inputs(cli, tmp_path, option):
    with pytest.raises(SystemExit) as exc:
        benchmark.parse_args(cli + [option, str(tmp_path / "missing")])
    assert exc.value.code == 2


def test_llm_cli_requires_explicit_unload_consent(cli):
    a = benchmark.parse_args(cli + ["--stages", "llm", "--allow-model-unload"])
    assert a.allow_model_unload and a.stages == ["llm"]


@pytest.mark.parametrize("key", ["prompts", "tts_texts"])
@pytest.mark.parametrize("value", [None, [], "text", [""], ["  "], [42], ["valid", None]])
def test_workload_rejects_missing_empty_or_nonstring_entries(cli, key, value):
    path = Path(cli[cli.index("--workload") + 1])
    payload = json.loads(path.read_text())
    if value is None:
        payload.pop(key)
    else:
        payload[key] = value
    path.write_text(json.dumps(payload))
    with pytest.raises(SystemExit) as exc:
        benchmark.parse_args(cli)
    assert exc.value.code == 2


@pytest.mark.parametrize("content", ["{broken", "[]", "null"])
def test_cli_reports_malformed_workload_as_usage_error(cli, content):
    Path(cli[cli.index("--workload") + 1]).write_text(content)
    with pytest.raises(SystemExit) as exc:
        benchmark.parse_args(cli)
    assert exc.value.code == 2


@pytest.mark.parametrize("values,q,expected", [
    ([], 0.5, None), ([7], 0.95, 7), ([3, 1], 0.5, 2), ([3, 1], 0.95, 2.9),
    ([9, 1, 5], 0, 1), ([9, 1, 5], 1, 9),
])
def test_percentiles_interpolate_without_mutating(values, q, expected):
    original = list(values)
    result = benchmark.percentile(values, q)
    assert result == (None if expected is None else pytest.approx(expected))
    assert values == original


def test_throughput_and_quantiles_count_only_successes():
    samples = [success(2, 1, 0.2), {"ok": False, "latency_s": 999, "output_units": 9999},
               success(6, 3, 0.6)]
    result = benchmark.summarize(samples, 4)
    assert (result["requests"], result["successes"], result["failures"]) == (3, 2, 1)
    assert result["throughput_rps"] == 0.5
    assert result["output_units_per_s"] == 2
    assert result["latency_p50_s"] == 2
    assert result["latency_p95_s"] == pytest.approx(2.9)
    assert result["first_response_p50_s"] == pytest.approx(0.4)
    assert result["first_response_p95_s"] == pytest.approx(0.58)


@pytest.mark.parametrize("samples", [[], [{"ok": False, "error": "failed"}]])
def test_no_success_has_zero_throughput_and_null_quantiles(samples):
    result = benchmark.summarize(samples, 2)
    assert result["throughput_rps"] == result["output_units_per_s"] == 0
    assert result["unit"] is None
    assert all(result[key] is None for key in result if "p50" in key or "p95" in key)
    json.dumps(result, allow_nan=False)


def test_request_once_includes_executor_queue_and_full_waveform_latency(monkeypatch):
    ticks = iter([10, 13])
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: next(ticks))
    adapter = SimpleNamespace(infer=Mock(return_value={"first_response_s": None,
                                                       "output_units": 2, "unit": "audio_seconds"}))
    result = benchmark.request_once(adapter, 4, submitted=8)
    assert result["ok"] and result["request_index"] == 4
    assert result["latency_s"] == result["first_response_s"] == 3
    assert result["executor_queue_s"] == 2
    adapter.infer.assert_called_once_with(4)


def test_request_once_captures_exception_without_success_units():
    result = benchmark.request_once(SimpleNamespace(infer=Mock(side_effect=RuntimeError("decode failed"))), 7)
    assert result["ok"] is False and result["request_index"] == 7
    assert result["error"] == "RuntimeError: decode failed"
    assert "output_units" not in result


def test_stt_uses_complete_local_model_and_fixed_placement(args, stt_modules):
    args.audio_seconds = 5 / 16000
    adapter = benchmark.STT(args, "cpu")
    np.testing.assert_array_equal(adapter.audio, [0.25, -0.5, 0.25, -0.5, 0.25])
    stt_modules.decode.assert_called_once_with(str(args.audio), sampling_rate=16000)
    stt_modules.resolve.assert_not_called()
    stt_modules.factory.assert_called_once_with(str(stt_modules.path.resolve()), device="cpu",
                                               compute_type="float32", cpu_threads=args.cpu_threads,
                                               num_workers=2, local_files_only=True)
    assert adapter.metadata["model_sha256"] == hashlib.sha256(b"fixture model").hexdigest()
    assert adapter.metadata["observed_device"] == "cpu"


def test_stt_named_model_resolves_cache_offline(args, stt_modules, tmp_path):
    args.whisper_model, args.local_cache = "tiny", tmp_path
    benchmark.STT(args, "cpu")
    stt_modules.resolve.assert_called_once_with("tiny", local_files_only=True, cache_dir=str(tmp_path))


@pytest.mark.parametrize("missing", ["model.bin", "config.json", "tokenizer.json"])
def test_stt_rejects_incomplete_model_before_constructor(args, stt_modules, missing):
    (stt_modules.path / missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing):
        benchmark.STT(args, "cpu")
    stt_modules.factory.assert_not_called()


@pytest.mark.parametrize("source", [[], [float("nan")], [float("inf")]])
def test_stt_rejects_invalid_source_before_model_load(args, stt_modules, source):
    stt_modules.decode.return_value = np.array(source)
    with pytest.raises(ValueError, match="source audio"):
        benchmark.STT(args, "cpu")
    stt_modules.factory.assert_not_called()


@pytest.mark.parametrize("requested,actual,precision", [
    ("cuda", "cpu", "float32"), ("cpu", "cuda", "float32"), ("cpu", "cpu", "int8"),
])
def test_stt_rejects_placement_or_precision_fallback(args, stt_modules, requested, actual, precision):
    stt_modules.model.model = SimpleNamespace(device=actual, compute_type=precision)
    with pytest.raises(RuntimeError, match="placement mismatch"):
        benchmark.STT(args, requested)
    stt_modules.factory.assert_called_once()


@pytest.mark.parametrize("mode", ["success", "empty", "late_error"])
def test_stt_consumes_lazy_generator_and_times_first_nonempty_segment(args, stt_modules, monkeypatch, mode):
    adapter = benchmark.STT(args, "cpu")
    clock = [0.0]
    consumed = []

    def segments():
        for delay, text in [(1, "  "), (2, " hello "), (3, " world ")]:
            clock[0] += delay
            consumed.append(text)
            yield SimpleNamespace(text=" " if mode == "empty" else text)
        if mode == "late_error":
            raise RuntimeError("lazy generator failed after content")

    stt_modules.model.transcribe.return_value = (segments(), None)
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: clock[0])
    result = benchmark.request_once(adapter, 0)
    assert len(consumed) == 3
    assert result["latency_s"] == 6
    assert result["ok"] is (mode == "success")
    if mode == "success":
        assert result["first_response_s"] == 3
        assert result["response"] == "hello world"
        assert result["output_units"] == args.audio_seconds
    else:
        expected = "empty transcript" if mode == "empty" else "lazy generator failed"
        assert expected in result["error"]
    assert stt_modules.model.transcribe.call_args.kwargs == {
        "language": "en", "beam_size": 1, "best_of": 1, "temperature": 0,
        "vad_filter": False, "condition_on_previous_text": False}


def llm_adapter(args, monkeypatch, device="cpu"):
    api = Mock(side_effect=[{"models": [{"name": args.llm_model, "digest": "cached"}]}, {}, {"version": "test"}])
    monkeypatch.setattr(benchmark, "_api_json", api)
    monkeypatch.setattr(benchmark, "_residency", Mock(return_value={"error": "not resident"}))
    return benchmark.LLM(args, device), api


@pytest.mark.parametrize("state", ["missing", "still_resident"])
def test_llm_requires_cached_model_and_verified_unload(args, monkeypatch, state):
    api = Mock(return_value={"models": [] if state == "missing" else [{"name": args.llm_model}]})
    monkeypatch.setattr(benchmark, "_api_json", api)
    monkeypatch.setattr(benchmark, "_residency", Mock(return_value={"size": 100, "size_vram": 0}))
    with pytest.raises((ValueError, RuntimeError), match="already be cached|did not unload"):
        benchmark.LLM(args, "cpu")
    assert not any(call.args[1] == "pull" for call in api.call_args_list)
    assert api.call_count == (1 if state == "missing" else 2)


def test_llm_ttft_ignores_empty_frames_and_cycles_prompts(args, monkeypatch):
    adapter, api = llm_adapter(args, monkeypatch)
    api.assert_any_call(args.ollama_url, "generate", {"model": args.llm_model, "keep_alive": 0}, args.request_timeout)
    clock = [0]

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def __iter__(self):
            for delay, frame in [(1, {"response": "", "done": False}),
                                 (2, {"response": "hello", "done": False}),
                                 (3, {"response": " world", "done": False}),
                                 (1, {"done": True, "eval_count": 2, "load_duration": 500000000,
                                      "done_reason": "stop"})]:
                clock[0] += delay
                yield json.dumps(frame).encode() + b"\n"

    opened = Mock(side_effect=lambda *_a, **_kw: Stream())
    monkeypatch.setattr(benchmark.urllib.request, "urlopen", opened)
    monkeypatch.setattr(benchmark, "_residency", lambda *_: {"size": 100, "size_vram": 0})
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: clock[0])
    result = benchmark.request_once(adapter, 3)
    assert result["ok"] and result["latency_s"] == 7 and result["first_response_s"] == 3
    assert result["response"] == "hello world" and result["output_units"] == 2
    assert result["load_s"] == 0.5 and result["done_reason"] == "stop"
    payload = json.loads(opened.call_args.args[0].data)
    assert payload["prompt"] == "second" and payload["stream"] is True
    assert payload["options"] == {"num_gpu": 0, "temperature": 0, "seed": args.seed,
                                  "num_predict": args.num_predict, "num_ctx": args.num_ctx,
                                  "num_thread": args.cpu_threads}
    assert opened.call_args.kwargs["timeout"] == args.request_timeout
    assert adapter.metadata["observed_device"] == "cpu"
    api.reset_mock(side_effect=True)
    adapter.close()
    api.assert_called_once_with(args.ollama_url, "generate", {"model": args.llm_model, "keep_alive": 0},
                                args.request_timeout)


@pytest.mark.parametrize("frames", [
    [], [{"response": "partial", "done": False}],
    [{"response": "", "done": True, "eval_count": 2}],
    [{"response": "content", "done": True, "eval_count": 0}],
    [{"response": "content", "done": True}], [{"error": "out of memory"}],
    [{"response": "partial"}, {"error": "stream failed"}],
])
def test_llm_rejects_empty_incomplete_and_error_streams(args, monkeypatch, frames):
    adapter, _ = llm_adapter(args, monkeypatch)
    monkeypatch.setattr(benchmark.urllib.request, "urlopen", Mock(return_value=io.BytesIO(
        b"\n".join(json.dumps(frame).encode() for frame in frames))))
    result = benchmark.request_once(adapter, 0)
    assert result["ok"] is False and result["error"]
    assert adapter.metadata["observed_device"] is None


@pytest.mark.parametrize("failure", ["timeout", "invalid_json", "late_read"])
def test_llm_transport_and_decode_errors_never_count_partial_tokens(args, monkeypatch, failure):
    adapter, _ = llm_adapter(args, monkeypatch)

    class BrokenStream(io.BytesIO):
        def __iter__(self):
            yield b'{"response":"partial","done":false}\n'
            raise OSError("connection lost after content")

    opened = Mock(side_effect=TimeoutError("request timed out")) if failure == "timeout" else Mock(
        return_value=io.BytesIO(b"invalid json\n") if failure == "invalid_json" else BrokenStream())
    monkeypatch.setattr(benchmark.urllib.request, "urlopen", opened)
    result = benchmark.request_once(adapter, 0)
    assert result["ok"] is False and result["error"]
    assert "output_units" not in result


@pytest.mark.parametrize("requested,vram,accepted", [
    ("cpu", 0, True), ("cpu", 100, False), ("cuda", 0, False),
    ("cuda", 50, False), ("cuda", 100, True), ("cuda", -1, False),
])
def test_llm_checks_actual_residency_not_requested_gpu_layers(args, monkeypatch, requested, vram, accepted):
    adapter, _ = llm_adapter(args, monkeypatch, requested)
    monkeypatch.setattr(benchmark.urllib.request, "urlopen", Mock(return_value=io.BytesIO(
        b'{"response":"hello","done":true,"eval_count":1}\n')))
    monkeypatch.setattr(benchmark, "_residency", lambda *_: {"size": 100, "size_vram": vram})
    result = benchmark.request_once(adapter, 0)
    assert result["ok"] is accepted
    if not accepted:
        assert "placement mismatch" in result["error"]


def test_tts_returns_audio_seconds_and_reproducible_inference_options(args, tts_modules):
    adapter = benchmark.TTS(args, "cpu")
    result = benchmark.request_once(adapter, 3)
    assert result["ok"] and result["output_units"] == 1
    assert result["unit"] == "audio_seconds" and result["first_response_s"] == result["latency_s"]
    tts_modules.factory.assert_called_once_with(model=args.f5_model, device="cpu")
    tts_modules.torch.set_num_threads.assert_called_once_with(args.cpu_threads)
    options = tts_modules.engine.infer.call_args.kwargs
    assert options["gen_text"] == "world" and options["ref_text"] == args.reference_text
    assert options["ref_file"] == str(args.audio)
    assert (options["nfe_step"], options["seed"], options["speed"], options["cfg_strength"]) == (32, 42, 1, 2)
    tts_modules.torch.cuda.synchronize.assert_not_called()


@pytest.mark.parametrize("waveform,rate", [
    ([], 24000), ([[0.2, 0.3]], 24000), ([float("nan")], 24000),
    ([float("inf")], 24000), ([0, 0], 24000), ([0.1], 0), ([0.1], -1),
    ([0.1], float("nan")), ([0.1], float("inf")),
])
def test_tts_rejects_invalid_waveform_or_sample_rate(args, tts_modules, waveform, rate):
    adapter = benchmark.TTS(args, "cpu")
    tts_modules.engine.infer.return_value = (np.array(waveform), rate, None)
    result = benchmark.request_once(adapter, 0)
    assert result["ok"] is False, "Invalid audio must not contribute successful output units"
    assert "audio" in result["error"]
    assert not adapter.lock.locked()


def test_tts_cuda_unavailable_fails_before_loading(args, tts_modules):
    with pytest.raises(RuntimeError, match="CUDA requested but unavailable"):
        benchmark.TTS(args, "cuda")
    tts_modules.factory.assert_not_called()


@pytest.mark.parametrize("engine_device,tensor_device", [("cpu", "cuda:0"), ("cuda", "cpu")])
def test_tts_rejects_actual_device_mismatch(args, tts_modules, engine_device, tensor_device):
    tts_modules.engine.device = engine_device
    tts_modules.tensor.device = tensor_device
    with pytest.raises(RuntimeError, match="placement mismatch"):
        benchmark.TTS(args, "cpu")


def test_tts_cuda_synchronizes_before_returning(args, tts_modules):
    tts_modules.torch.cuda.is_available.return_value = True
    tts_modules.engine.device, tts_modules.tensor.device = "cuda", "cuda:0"
    adapter = benchmark.TTS(args, "cuda")
    assert adapter.infer(0)["output_units"] == 1
    assert adapter.metadata["observed_device"] == "cuda:0"
    tts_modules.torch.cuda.synchronize.assert_called_once_with()


def test_tts_engine_exception_releases_lock_for_next_request(args, tts_modules):
    adapter = benchmark.TTS(args, "cpu")
    tts_modules.engine.infer.side_effect = [RuntimeError("synthesis failed"), (np.array([0.25]), 1, None)]
    failed = benchmark.request_once(adapter, 0)
    assert failed["ok"] is False and "synthesis failed" in failed["error"]
    assert not adapter.lock.locked()
    assert benchmark.request_once(adapter, 1)["ok"] is True
    assert not adapter.lock.locked()


def test_tts_serializes_engine_and_inference_context_and_releases_lock(args, tts_modules):
    adapter = benchmark.TTS(args, "cpu")
    entered, release, contender = threading.Event(), threading.Event(), threading.Event()
    underlying = threading.Lock()
    calls = []

    class ObservedLock:
        def __enter__(self):
            if entered.is_set():
                contender.set()
            underlying.acquire()

        def __exit__(self, *_exc):
            underlying.release()

    @contextmanager
    def inference_mode():
        assert underlying.locked(), "Inference context must be inside the model lock"
        yield
        assert underlying.locked()

    def infer(**options):
        assert underlying.locked()
        calls.append(options["gen_text"])
        if len(calls) == 1:
            entered.set()
            assert release.wait(5), "Test failed to release first inference"
        return np.array([0.25]), 1, None

    adapter.lock = ObservedLock()
    tts_modules.torch.inference_mode = inference_mode
    tts_modules.engine.infer.side_effect = infer
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(adapter.infer, 0)
        try:
            assert entered.wait(5)
            second = pool.submit(adapter.infer, 1)
            assert contender.wait(5)
            assert calls == ["hello"], "Second engine invocation must wait for the first"
        finally:
            release.set()
        assert first.result(timeout=5)["output_units"] == 1
        assert second.result(timeout=5)["output_units"] == 1
    assert calls == ["hello", "world"] and not underlying.locked()


@pytest.mark.parametrize("failure", [None, "setup", "cold", "warmup", "profile", "cleanup"])
def test_worker_preserves_cold_warm_profiles_and_failures(args, monkeypatch, failure):
    calls = []
    close = Mock(side_effect=RuntimeError("cleanup failed") if failure == "cleanup" else None)

    def infer(index):
        calls.append(index)
        position = len(calls)
        if ((failure == "cold" and position == 1) or (failure == "warmup" and position == 2)
                or (failure == "profile" and index == 1 and position > 2)):
            raise RuntimeError(f"{failure} failed")
        return {"first_response_s": 0.01, "output_units": 2, "unit": "tokens"}

    adapter = SimpleNamespace(infer=infer, metadata={"model": "fake", "observed_device": "cpu"}, close=close)
    factory = Mock(return_value=adapter, side_effect=RuntimeError("setup failed") if failure == "setup" else None)
    monkeypatch.setattr(benchmark, "STT", factory)
    assert benchmark.run_worker(args) == (0 if failure is None else 1)
    report = json.loads(args.worker_output.read_text())
    assert report["ok"] is (failure is None)
    assert report["stage"] == "stt" and report["device"] == "cpu"
    factory.assert_called_once_with(args, "cpu")
    if failure == "setup":
        assert "setup failed" in report["error"] and report["profiles"] == []
        close.assert_not_called()
        return
    close.assert_called_once_with()
    assert report["backend"] == adapter.metadata
    assert report["cold_start_s"] == report["setup_s"] + report["cold"]["latency_s"]
    assert report["cold_gpu"]["peak_devices"] == []
    if failure in ("cold", "warmup"):
        assert report["profiles"] == [] and "error" in report
        assert len(calls) == (1 if failure == "cold" else 2)
        return
    assert len(calls) == 1 + args.warmup + len(args.concurrency) * args.requests
    assert len(report["warmup"]) == args.warmup
    assert [p["concurrency"] for p in report["profiles"]] == args.concurrency
    for profile in report["profiles"]:
        assert [s["request_index"] for s in profile["samples"]] == list(range(args.requests))
        assert profile["metrics"]["requests"] == args.requests
        assert profile["metrics"]["failures"] == (1 if failure == "profile" else 0)
        assert all(s["executor_queue_s"] >= 0 for s in profile["samples"] if s["ok"])
    if failure == "cleanup":
        assert report["cleanup_error"] == "cleanup failed"


@pytest.mark.parametrize("stage", ["stt", "llm", "tts"])
def test_worker_dispatches_device_and_supports_zero_warmup(args, monkeypatch, stage):
    args.worker, args.warmup = [stage, "cuda"], 0
    factory = Mock(return_value=SimpleNamespace(metadata={}, infer=lambda _: {
        "first_response_s": None, "output_units": 1, "unit": "audio_seconds"}))
    monkeypatch.setattr(benchmark, stage.upper(), factory)
    assert benchmark.run_worker(args) == 0
    factory.assert_called_once_with(args, "cuda")
    assert json.loads(args.worker_output.read_text())["warmup"] == []


def test_main_worker_mode_does_not_spawn_children(cli, monkeypatch, tmp_path):
    worker = Mock(return_value=1)
    monkeypatch.setattr(benchmark, "run_worker", worker)
    target = tmp_path / "worker.json"
    assert benchmark.main(cli + ["--worker", "stt", "cpu", "--worker-output", str(target)]) == 1
    assert worker.call_args.args[0].worker_output == target
    benchmark.subprocess.run.assert_not_called()


@pytest.mark.parametrize("all_failed", [False, True])
def test_exports_preserve_failure_samples_and_unknown_telemetry(tmp_path, all_failed):
    case = case_report()
    samples = [{"ok": False, "error": "request failed", "latency_s": 99}]
    if not all_failed:
        samples.append(success())
    case["profiles"][0].update(samples=samples, metrics=benchmark.summarize(samples, 2))
    case["ok"] = False
    setup_failure = {"stage": "tts", "device": "cuda", "ok": False,
                     "profiles": [], "error": "CUDA unavailable"}
    report = {"created_utc": "test timestamp", "ok": False, "command": "python benchmark",
              "cases": [case, setup_failure]}
    prefix = tmp_path / "nested" / "report"
    markdown = benchmark.export(report, prefix)
    assert json.loads(prefix.with_suffix(".json").read_text()) == report
    assert prefix.with_suffix(".md").read_text() == markdown
    with prefix.with_suffix(".csv").open() as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        assert reader.fieldnames == benchmark.CSV_FIELDS
    assert len(rows) == 1 and rows[0]["failures"] == "1"
    assert rows[0]["gpu_peak_pct"] == rows[0]["gpu_peak_mib"] == ""
    assert rows[0]["successes"] == ("0" if all_failed else "1")
    if all_failed:
        assert rows[0]["latency_p50_s"] == rows[0]["first_response_p95_s"] == ""
    assert "N/A" in markdown and "Status: FAIL" in markdown
    assert "FAILED tts/cuda: CUDA unavailable" in markdown
    assert "not end-to-end call capacity" in markdown


def test_export_uses_per_device_peak_maximum(tmp_path):
    case = case_report()
    case["profiles"][0]["gpu"]["peak_devices"] = [
        {"utilization_pct": 10, "used_mib": 100}, {"utilization_pct": 90, "used_mib": 20}]
    prefix = tmp_path / "report"
    benchmark.export({"created_utc": "now", "ok": True, "command": "test", "cases": [case]}, prefix)
    with prefix.with_suffix(".csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert row["gpu_peak_pct"] == "90" and row["gpu_peak_mib"] == "100"


def test_export_json_rejects_nonfinite_metrics_instead_of_writing_nonstandard_json(tmp_path):
    case = case_report()
    case["profiles"][0]["metrics"]["throughput_rps"] = float("nan")
    with pytest.raises(ValueError, match="Out of range float"):
        benchmark.export({"created_utc": "now", "ok": True, "command": "test", "cases": [case]},
                         tmp_path / "report")


@pytest.mark.parametrize("outcome", ["success", "exit", "reported_failure", "native", "timeout", "timeout_partial"])
def test_parent_preserves_earlier_and_partial_worker_artifacts(cli, monkeypatch, outcome):
    a = benchmark.parse_args(cli)
    prefix = a.output_prefix
    work = prefix.parent / (prefix.name + "_workers")
    work.mkdir(parents=True)
    stale = work / "stt_cuda.json"
    stale.write_text(json.dumps(case_report("cuda")))
    invocations = []

    def run(command, **kwargs):
        stage, device = command[command.index("--worker") + 1:command.index("--worker") + 3]
        target = Path(command[command.index("--worker-output") + 1])
        assert not target.exists(), "Stale results must not masquerade as this worker's evidence"
        assert command[0] == sys.executable
        assert (stage, device) == ("stt", "cpu" if not invocations else "cuda")
        assert kwargs["timeout"] == a.timeout
        assert kwargs["env"]["HF_HUB_OFFLINE"] == kwargs["env"]["TRANSFORMERS_OFFLINE"] == "1"
        assert kwargs["env"]["OMP_NUM_THREADS"] == str(a.cpu_threads)
        assert kwargs["stderr"] == subprocess.STDOUT
        kwargs["stdout"].write(f"mock {device} worker\n")
        if invocations:
            previous = json.loads(prefix.with_suffix(".json").read_text())
            assert len(previous["cases"]) == 1 and previous["cases"][0]["ok"]
            assert prefix.with_suffix(".csv").is_file() and prefix.with_suffix(".md").is_file()
        invocations.append(device)
        if device == "cpu" or outcome in ("success", "exit", "reported_failure", "timeout_partial"):
            case = case_report(device, ok=outcome not in ("exit", "reported_failure") or device == "cpu")
            if device == "cuda" and outcome in ("exit", "reported_failure"):
                case["error"] = "inference failed"
            target.write_text(json.dumps(case))
        if device == "cuda" and outcome.startswith("timeout"):
            raise subprocess.TimeoutExpired(command, a.timeout)
        return SimpleNamespace(returncode=0 if device == "cpu" or outcome in ("success", "reported_failure") else
                               -11 if outcome == "native" else 1)

    monkeypatch.setattr(benchmark.subprocess, "run", run)
    assert benchmark.main(cli + ["--devices", "cpu", "cuda"]) == (0 if outcome == "success" else 1)
    report = json.loads(prefix.with_suffix(".json").read_text())
    assert invocations == ["cpu", "cuda"]
    assert report["ok"] is (outcome == "success")
    assert report["payload_identity"] == {"audio_sha256": benchmark.fingerprint(a.audio),
                                           "workload_sha256": benchmark.fingerprint(a.workload)}
    assert report["cases"][0]["ok"] and len(report["cases"][0]["profiles"]) == 1
    last = report["cases"][1]
    assert last["ok"] is (outcome == "success")
    assert len(last["profiles"]) == (0 if outcome in ("native", "timeout") else 1)
    if outcome not in ("success", "reported_failure"):
        expected = "Worker timeout" if outcome.startswith("timeout") else "Worker exited"
        assert expected in last["worker_error"]
        if outcome == "native":
            assert "-11" in last["worker_error"]
    if outcome == "reported_failure":
        assert last["error"] == "inference failed"
    assert (work / "stt_cuda.log").read_text() == "mock cuda worker\n"


def test_parent_native_crash_with_truncated_json_still_exports_failure(cli, monkeypatch):
    a = benchmark.parse_args(cli)

    def crashed(command, **_kwargs):
        target = Path(command[command.index("--worker-output") + 1])
        if target.stem == "stt_cpu":
            target.write_text(json.dumps(case_report()))
            return SimpleNamespace(returncode=0)
        earlier = json.loads(a.output_prefix.with_suffix(".json").read_text())
        assert earlier["ok"] and len(earlier["cases"]) == 1
        target.write_text('{"stage": "stt", "profiles": [')
        return SimpleNamespace(returncode=-11)

    monkeypatch.setattr(benchmark.subprocess, "run", crashed)
    assert benchmark.main(cli + ["--devices", "cpu", "cuda"]) == 1
    report = json.loads(a.output_prefix.with_suffix(".json").read_text())
    assert report["ok"] is False and report["cases"][1]["ok"] is False
    assert report["cases"][0]["ok"] is True
    assert a.output_prefix.with_suffix(".csv").is_file()
    assert a.output_prefix.with_suffix(".md").is_file()