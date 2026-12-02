"""CPU-safe Riva contract/failover tests, not claims about real model quality."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from app.core.config import Settings, settings
from app.models.schemas import TranscriptionResult, UnsupportedError
from app.services import riva, stt, tts


@pytest.fixture
def client(monkeypatch):
    client = MagicMock()
    messages = MagicMock()
    monkeypatch.setattr(riva, "import_module", lambda name: client if name == "riva.client" else messages)
    monkeypatch.setattr(settings, "riva_language_codes", {"en": "en-US", "es": "es-US"})
    monkeypatch.setattr(settings, "riva_tts_voices", {})
    monkeypatch.setattr(settings, "riva_timeout_s", 0.1)
    return client, messages


def test_defaults_remain_unchanged():
    config = Settings(_env_file=None, _env_ignore_empty=True)
    # Environment-independent schema defaults, not user dotenv values.
    assert Settings.model_fields["stt_primary_backend"].default == "whisper"
    assert Settings.model_fields["tts_backend"].default == "f5_http"
    assert config.riva_timeout_s > 0


@pytest.mark.parametrize("language,code,text", [
    ("en", "en-US", "Hello from the adapter"),
    ("es", "es-US", "Hola desde el adaptador"),
    ("es_US", "es-US", "Hola desde el adaptador"),
])
def test_asr_language_pcm_deadline_and_result(client, language, code, text):
    sdk, messages = client
    alternative = SimpleNamespace(transcript=text, confidence=0.85)
    sdk.ASRService.return_value.stub.Recognize.return_value = SimpleNamespace(
        results=[SimpleNamespace(alternatives=[alternative])],
    )
    audio = np.array([-2, -0.5, 0, 0.5, 2], dtype=np.float32)
    result = stt._RivaBackend().transcribe(audio, language)
    assert result.text == text
    assert result.language == code[:2]
    assert result.language_confidence == 0
    assert result.confidence == pytest.approx(0.85)
    assert result.backend_name == "riva"
    assert not result.fallback_used
    assert sdk.RecognitionConfig.call_args.kwargs["language_code"] == code
    assert sdk.RecognitionConfig.call_args.kwargs["sample_rate_hertz"] == 16000
    pcm = np.frombuffer(messages.RecognizeRequest.call_args.kwargs["audio"], dtype="<i2")
    assert pcm.tolist() == [-32767, -16383, 0, 16383, 32767]
    assert sdk.ASRService.return_value.stub.Recognize.call_args.kwargs["timeout"] == 0.1
    sdk.Auth.return_value.channel.close.assert_called_once()


@pytest.mark.parametrize("language", ["en", "es"])
@pytest.mark.asyncio
async def test_tts_language_voice_and_canonical_pcm(client, monkeypatch, language):
    sdk, messages = client
    code = {"en": "en-US", "es": "es-US"}[language]
    monkeypatch.setattr(settings, "riva_tts_voices", {code: "deployed-voice"})
    sdk.SpeechSynthesisService.return_value.stub.Synthesize.return_value.audio = np.array(
        [-32768, 0, 32767], dtype="<i2",
    ).tobytes()
    report = await tts.synthesize_with_observability(
        "Hello" if language == "en" else "Hola", language=language, voice="en_default",
        synthesizer=tts.RivaSpeechSynthesizer(),
    )
    assert report.ok and report.backend_name == "riva" and not report.fallback_used
    assert report.voice_id == "deployed-voice"
    samples = report.samples
    assert samples is not None
    assert samples.dtype == np.float32
    np.testing.assert_allclose(samples, [-1, 0, 32767 / 32768])
    request = messages.SynthesizeSpeechRequest.call_args.kwargs
    assert request["language_code"] == code
    assert request["voice_name"] == "deployed-voice"
    assert request["sample_rate_hz"] == tts.PIPER_SAMPLE_RATE
    assert sdk.SpeechSynthesisService.return_value.stub.Synthesize.call_args.kwargs["timeout"] == 0.1
    sdk.Auth.return_value.channel.close.assert_called_once()


@pytest.mark.parametrize("audio", [b"", b"x", b"\x00\x00"])
@pytest.mark.asyncio
async def test_invalid_tts_response_is_fallback_eligible(client, audio):
    sdk, _ = client
    sdk.SpeechSynthesisService.return_value.stub.Synthesize.return_value.audio = audio
    with pytest.raises(UnsupportedError):
        await tts.RivaSpeechSynthesizer().synthesize("Hello", language="en")
    sdk.Auth.return_value.channel.close.assert_called_once()


@pytest.mark.parametrize("audio", [np.array([]), np.array([np.nan]), np.zeros((2, 2))])
def test_invalid_asr_audio_never_opens_connection(client, audio):
    sdk, _ = client
    with pytest.raises(ValueError):
        riva.recognize(audio, "en")
    sdk.Auth.assert_not_called()


@pytest.mark.parametrize("failure", ["exception", "no_speech", "low_quality", "unsupported", "missing_sdk"])
@pytest.mark.asyncio
async def test_riva_asr_failures_use_whisper_stack(monkeypatch, failure):
    monkeypatch.setattr(settings, "stt_primary_backend", "riva")
    whisper = MagicMock()
    whisper.transcribe.return_value = TranscriptionResult(text="Fallback words", backend_name="faster-whisper")
    monkeypatch.setattr(stt, "_get_whisper_backend", lambda: whisper)
    if failure == "missing_sdk":
        def missing(name):
            raise ImportError("missing optional SDK")
        monkeypatch.setattr(riva, "import_module", missing)
    elif failure == "unsupported":
        monkeypatch.setattr(settings, "riva_language_codes", {})
    else:
        def recognize(*args):
            if failure == "exception":
                raise TimeoutError("deadline")
            return ("" if failure == "no_speech" else ".", "en", 0.5)
        monkeypatch.setattr(riva, "recognize", recognize)
    audio = np.zeros(16000, dtype=np.float32)
    result = await stt.transcribe(audio, "en")
    assert result.text == "Fallback words"
    assert result.backend_name == "faster-whisper"
    assert result.fallback_used
    whisper.transcribe.assert_called_once_with(audio, "en")


@pytest.mark.asyncio
async def test_riva_preserves_whisper_to_sherpa_fallback(monkeypatch):
    monkeypatch.setattr(settings, "stt_primary_backend", "riva")
    monkeypatch.setattr(settings, "stt_sherpa_fallback_enabled", True)
    monkeypatch.setattr(riva, "recognize", MagicMock(side_effect=RuntimeError("Riva offline")))
    whisper = MagicMock()
    whisper.transcribe.side_effect = RuntimeError("Whisper offline")
    sherpa = MagicMock()
    sherpa.transcribe.return_value = TranscriptionResult(text="Sherpa works", backend_name="sherpa-onnx")
    monkeypatch.setattr(stt, "_get_whisper_backend", lambda: whisper)
    monkeypatch.setattr(stt, "_get_sherpa_backend", lambda: sherpa)
    result = await stt.transcribe(np.zeros(16000), "en")
    assert result.backend_name == "sherpa-onnx"
    assert result.fallback_used


@pytest.mark.parametrize("session", [False, True])
@pytest.mark.asyncio
async def test_tts_mandatory_fallback_and_session_stickiness(client, monkeypatch, session):
    sdk, _ = client
    monkeypatch.setattr(settings, "tts_backend", "riva")
    monkeypatch.setattr(settings, "tts_fallback_backend", "none")
    sdk.SpeechSynthesisService.return_value.stub.Synthesize.side_effect = TimeoutError("deadline")
    fallback = AsyncMock(return_value=np.array([0.25, -0.25], dtype=np.float32))
    monkeypatch.setattr(tts.PiperSpeechSynthesizer, "synthesize", fallback)
    synthesizer = tts.build_session_synthesizer() if session else tts._build_synthesizer()
    for _ in range(2):
        report = await tts.synthesize_with_observability("hello", language="en", synthesizer=synthesizer)
        assert report.ok
        assert report.backend_name == "piper"
        assert report.fallback_used
    assert fallback.await_count == 2
    assert sdk.SpeechSynthesisService.return_value.stub.Synthesize.call_count == (1 if session else 2)


def test_default_backends_do_not_import_sdk(monkeypatch):
    monkeypatch.setattr(settings, "tts_backend", "piper")
    monkeypatch.setattr(settings, "stt_primary_backend", "whisper")
    import_sdk = MagicMock(side_effect=AssertionError("unexpected Riva import"))
    monkeypatch.setattr(riva, "import_module", import_sdk)
    whisper = MagicMock()
    monkeypatch.setattr(stt, "_get_whisper_backend", lambda: whisper)
    stt._transcribe(np.zeros(16000), "en", None)
    assert isinstance(tts._build_synthesizer(), tts.PiperSpeechSynthesizer)
    import_sdk.assert_not_called()


@pytest.mark.parametrize("language,text", [("en", "Hello from loopback"), ("es", "Hola desde loopback")])
@pytest.mark.asyncio
async def test_real_grpc_loopback_contract(monkeypatch, language, text):
    """Optional real SDK/protobuf/transport smoke, with synthetic stub responses."""
    grpc = pytest.importorskip("grpc")
    pytest.importorskip("riva.client")
    from riva.client.proto import riva_asr_pb2 as asr_pb, riva_asr_pb2_grpc as asr_grpc
    from riva.client.proto import riva_tts_pb2 as tts_pb, riva_tts_pb2_grpc as tts_grpc

    class ASR(asr_grpc.RivaSpeechRecognitionServicer):
        def Recognize(self, request, context):
            # gRPC's server deadline can round above the client's 1s timeout
            # (observed 1.009s on EC2); still require a finite, bounded deadline.
            assert 0 < context.time_remaining() <= 1.1
            assert request.config.language_code == {"en": "en-US", "es": "es-US"}[language]
            return asr_pb.RecognizeResponse(results=[asr_pb.SpeechRecognitionResult(
                alternatives=[asr_pb.SpeechRecognitionAlternative(transcript=text, confidence=0.9)],
            )])

    class TTS(tts_grpc.RivaSpeechSynthesisServicer):
        def Synthesize(self, request, context):
            assert 0 < context.time_remaining() <= 1.1
            assert request.sample_rate_hz == 22050
            assert request.language_code == {"en": "en-US", "es": "es-US"}[language]
            return tts_pb.SynthesizeSpeechResponse(audio=b"\x00\x40" * 2205)

    with ThreadPoolExecutor(max_workers=2) as pool:
        server = grpc.server(pool)
        asr_grpc.add_RivaSpeechRecognitionServicer_to_server(ASR(), server)
        tts_grpc.add_RivaSpeechSynthesisServicer_to_server(TTS(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        monkeypatch.setattr(settings, "riva_asr_server", f"127.0.0.1:{port}")
        monkeypatch.setattr(settings, "riva_tts_server", f"127.0.0.1:{port}")
        monkeypatch.setattr(settings, "riva_use_ssl", False)
        monkeypatch.setattr(settings, "riva_ssl_cert", None)
        monkeypatch.setattr(settings, "riva_timeout_s", 1.0)
        monkeypatch.setattr(settings, "riva_language_codes", {"en": "en-US", "es": "es-US"})
        monkeypatch.setattr(stt, "_get_whisper_backend", MagicMock(
            side_effect=AssertionError("loopback contract must not load a model"),
        ))
        try:
            result = await stt.transcribe(np.zeros(16000, dtype=np.float32), language, "riva")
            assert result.text == text
            assert not result.fallback_used
            samples = await tts.RivaSpeechSynthesizer().synthesize(text, language=language)
            np.testing.assert_allclose(samples, np.full(2205, 0.5, dtype=np.float32))
        finally:
            server.stop(0).wait()


@pytest.mark.parametrize("mode", ["deadline", "unavailable"])
@pytest.mark.asyncio
async def test_real_grpc_failures_fall_back_with_bounded_wait(monkeypatch, mode):
    grpc = pytest.importorskip("grpc")
    pytest.importorskip("riva.client")
    from riva.client.proto import riva_asr_pb2_grpc as asr_grpc
    from riva.client.proto import riva_tts_pb2_grpc as tts_grpc

    def fail(context):
        if mode == "unavailable":
            context.abort(grpc.StatusCode.UNAVAILABLE, "synthetic failure")
        cancelled = Event()
        context.add_callback(cancelled.set)
        cancelled.wait(timeout=2)
        context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "synthetic timeout")

    class ASR(asr_grpc.RivaSpeechRecognitionServicer):
        def Recognize(self, request, context):
            fail(context)

    class TTS(tts_grpc.RivaSpeechSynthesisServicer):
        def Synthesize(self, request, context):
            fail(context)

    with ThreadPoolExecutor(max_workers=2) as pool:
        server = grpc.server(pool)
        asr_grpc.add_RivaSpeechRecognitionServicer_to_server(ASR(), server)
        tts_grpc.add_RivaSpeechSynthesisServicer_to_server(TTS(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        monkeypatch.setattr(settings, "riva_asr_server", f"127.0.0.1:{port}")
        monkeypatch.setattr(settings, "riva_tts_server", f"127.0.0.1:{port}")
        monkeypatch.setattr(settings, "riva_use_ssl", False)
        monkeypatch.setattr(settings, "riva_ssl_cert", None)
        monkeypatch.setattr(settings, "riva_timeout_s", 0.05)
        monkeypatch.setattr(settings, "riva_language_codes", {"en": "en-US"})
        monkeypatch.setattr(settings, "tts_backend", "riva")
        whisper = MagicMock()
        whisper.transcribe.return_value = TranscriptionResult(text="Fallback works", backend_name="faster-whisper")
        monkeypatch.setattr(stt, "_get_whisper_backend", lambda: whisper)
        monkeypatch.setattr(tts.PiperSpeechSynthesizer, "synthesize", AsyncMock(
            return_value=np.array([0.25, -0.25], dtype=np.float32),
        ))
        try:
            start = perf_counter()
            result = await stt.transcribe(np.zeros(16000, dtype=np.float32), "en", "riva")
            report = await tts.synthesize_with_observability("Hello", language="en")
            assert perf_counter() - start < 1.5
            assert result.text == "Fallback works"
            assert result.fallback_used
            assert report.ok and report.fallback_used and report.backend_name == "piper"
        finally:
            server.stop(0).wait()