"""In-process Piper path: caching, option mapping, fallback and CLI equivalence."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from app.services import piper_inprocess, tts

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/piper/en_US-libritts_r-medium.onnx"


@pytest.fixture(autouse=True)
def _reset():
    piper_inprocess.reset()
    yield
    piper_inprocess.reset()


@pytest.fixture
def fake_piper(monkeypatch):
    loads = []
    configs = []

    class Chunk:
        audio_int16_array = np.array([0, 16384, -16384], dtype=np.int16)

    class Voice:
        session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

        def synthesize(self, text, config):
            configs.append(config)
            return [Chunk(), Chunk()]

    def load(path, use_cuda=False):
        loads.append((path, use_cuda))
        return Voice()

    module = ModuleType("piper")
    module.PiperVoice = SimpleNamespace(load=load)
    module.SynthesisConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "piper", module)
    return SimpleNamespace(loads=loads, configs=configs)


def test_voice_is_loaded_once_per_model_and_device(fake_piper):
    for _ in range(3):
        piper_inprocess.synthesize("hi", model_path="a.onnx", use_cuda=False, options={})
    piper_inprocess.synthesize("hi", model_path="b.onnx", use_cuda=True, options={})
    assert fake_piper.loads == [("a.onnx", False), ("b.onnx", True)]


def test_audio_is_concatenated_float32_and_overrides_only_forwarded(fake_piper):
    samples = piper_inprocess.synthesize(
        "hi", model_path="a.onnx", use_cuda=False, options={"length_scale": 1.25, "speaker": 3},
    )
    assert samples.dtype == np.float32
    assert samples.tolist() == [0.0, 0.5, -0.5, 0.0, 0.5, -0.5]
    config = fake_piper.configs[0]
    assert (config.length_scale, config.speaker_id) == (1.25, 3)
    assert config.noise_scale is None and config.noise_w_scale is None


def test_import_failure_is_sticky_and_reported_as_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "piper", None)
    for _ in range(2):
        with pytest.raises(piper_inprocess.InProcessUnavailable):
            piper_inprocess.synthesize("hi", model_path="a.onnx", use_cuda=False, options={})


def test_tts_uses_inprocess_only_when_enabled_and_falls_back_to_cli(monkeypatch, fake_piper):
    monkeypatch.setattr(tts.settings, "piper_inprocess_enabled", False)
    called = []

    def run(cmd, **kwargs):
        called.append(cmd)
        return SimpleNamespace(returncode=0, stdout=np.array([1000], dtype=np.int16).tobytes(), stderr=b"")

    monkeypatch.setattr(tts.subprocess, "run", run)
    tts._synthesize_piper("hello")
    assert called and not fake_piper.loads

    called.clear()
    monkeypatch.setattr(tts.settings, "piper_inprocess_enabled", True)
    result = tts._synthesize_piper("hello", options={"rate": 1.0})
    assert not called and len(result) == 6
    assert fake_piper.configs[-1].noise_scale is None  # voice defaults preserved

    monkeypatch.setitem(sys.modules, "piper", None)
    piper_inprocess.reset()
    tts._synthesize_piper("hello")
    assert called  # import failure falls back to the subprocess


def test_inprocess_runtime_error_falls_back_for_that_call(monkeypatch):
    monkeypatch.setattr(tts.settings, "piper_inprocess_enabled", True)

    def boom(*args, **kwargs):
        raise ValueError("bad phonemes")

    monkeypatch.setattr(piper_inprocess, "synthesize", boom)
    monkeypatch.setattr(
        tts.subprocess, "run",
        lambda *a, **k: SimpleNamespace(
            returncode=0, stdout=np.array([2000], dtype=np.int16).tobytes(), stderr=b"",
        ),
    )
    assert len(tts._synthesize_piper("hello")) == 1


@pytest.mark.skipif(
    not MODEL.exists() or shutil.which("piper") is None, reason="local Piper voice/CLI not available",
)
def test_real_voice_matches_cli_output(monkeypatch):
    monkeypatch.setattr(tts.settings, "piper_model_path", str(MODEL))
    monkeypatch.setattr(tts.settings, "piper_inprocess_enabled", False)
    cli = tts._synthesize_piper("Hello there, this is a short test.")
    monkeypatch.setattr(tts.settings, "piper_inprocess_enabled", True)
    inproc = tts._synthesize_piper("Hello there, this is a short test.")
    assert len(inproc) > 0
    assert abs(len(inproc) - len(cli)) <= 0.02 * len(cli)  # noise makes exact equality impossible
