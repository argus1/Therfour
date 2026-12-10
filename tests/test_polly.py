"""CPU-safe Amazon Polly adapter tests; AWS is never contacted."""

from __future__ import annotations

import io
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.core.config import Settings, settings
from app.models.schemas import UnsupportedError
from app.services import polly, tts


@pytest.fixture
def client(monkeypatch):
    fake = MagicMock()
    monkeypatch.setattr(polly, "_client", lambda region, timeout: fake)
    monkeypatch.setattr(settings, "polly_voice_id", "Joanna")
    monkeypatch.setattr(settings, "polly_engine", "neural")
    return fake


def _reply(client, pcm: bytes):
    client.synthesize_speech.return_value = {"AudioStream": io.BytesIO(pcm)}


def test_default_backend_unchanged_and_polly_opt_in():
    assert Settings.model_fields["tts_backend"].default == "f5_http"
    config = Settings(_env_file=None, _env_ignore_empty=True, tts_backend="polly")
    assert config.polly_engine == "neural" and config.polly_timeout_s > 0


def test_request_and_pcm_decoding(client):
    _reply(client, np.array([-32768, 0, 32767], dtype="<i2").tobytes())
    samples, rate = polly.synthesize("Hello there")
    assert rate == 16000 and samples.dtype == np.float32
    np.testing.assert_allclose(samples, [-1, 0, 32767 / 32768])
    request = client.synthesize_speech.call_args.kwargs
    assert request == {
        "Text": "Hello there", "TextType": "text", "OutputFormat": "pcm",
        "SampleRate": "16000", "VoiceId": "Joanna", "Engine": "neural",
    }


@pytest.mark.parametrize("pcm", [b"", b"x", b"\x00\x00\x00\x00"])
def test_empty_malformed_or_silent_audio_rejected(client, pcm):
    _reply(client, pcm)
    with pytest.raises(ValueError):
        polly.synthesize("Hello")


@pytest.mark.parametrize("text", ["", "   ", "x" * (polly.POLLY_MAX_CHARS + 1)])
def test_invalid_text_never_calls_aws(client, text):
    with pytest.raises(ValueError):
        polly.synthesize(text)
    client.synthesize_speech.assert_not_called()


@pytest.mark.asyncio
async def test_synthesizer_resamples_to_canonical_rate_and_reports_voice(client):
    _reply(client, (np.sin(np.linspace(0, 50, 1600)) * 8000).astype("<i2").tobytes())
    report = await tts.synthesize_with_observability(
        "Hello", language="en", synthesizer=tts.PollySpeechSynthesizer(),
    )
    assert report.ok and report.backend_name == "polly" and not report.fallback_used
    assert report.voice_id == "Joanna:neural"
    assert report.output_sample_rate_hz == tts.PIPER_SAMPLE_RATE
    assert report.samples is not None
    # 1600 samples at 16 kHz is 0.1 s, so about 2205 samples at 22.05 kHz.
    assert abs(len(report.samples) - 2205) <= 2


@pytest.mark.asyncio
async def test_aws_failure_is_fallback_eligible_and_message_is_not_leaked(client):
    client.synthesize_speech.side_effect = RuntimeError("secret-request-id-123")
    with pytest.raises(UnsupportedError) as excinfo:
        await tts.PollySpeechSynthesizer().synthesize("Hello")
    assert "secret-request-id-123" not in str(excinfo.value)


@pytest.mark.asyncio
async def test_polly_primary_falls_back_to_piper_per_session(client, monkeypatch):
    monkeypatch.setattr(settings, "tts_backend", "polly")
    monkeypatch.setattr(settings, "tts_fallback_backend", "piper")
    client.synthesize_speech.side_effect = RuntimeError("down")
    monkeypatch.setattr(
        tts, "_synthesize_piper", lambda *a, **k: np.ones(10, dtype=np.float32),
    )
    synthesizer = tts.build_session_synthesizer()
    assert isinstance(synthesizer, tts.SessionStickyFallbackSpeechSynthesizer)
    samples = await synthesizer.synthesize("Hello")
    assert len(samples) == 10
    assert synthesizer.fallback_active and synthesizer.backend_name == "piper"
    await synthesizer.synthesize("Again")
    assert client.synthesize_speech.call_count == 1
