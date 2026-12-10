"""Call content and destinations must stay out of logs unless explicitly enabled."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from app.core import redaction
from app.core.config import settings
from app.models.schemas import TranscriptionResult
from app.services.telephony import CallSession

CALLER_SPEECH = "zebra-quartz my-private-struggle"
MODEL_REPLY = "mango-lantern thank you for sharing"


class _Socket:
    async def iter_text(self):  # pragma: no cover - unused
        if False:
            yield ""

    async def send_text(self, message: str) -> None:
        return None


async def _run_one_turn(monkeypatch) -> None:
    session = CallSession(_Socket())

    async def transcribe(_audio, language=None, preferred_backend=None):
        return TranscriptionResult(
            text=CALLER_SPEECH, language="en", confidence=0.95, language_confidence=0.95,
            transcript_quality_score=0.95, backend_name="faster-whisper",
            fallback_used=False, failure_reason="",
        )

    async def generate(_conversation, strategy=None, rag_allowed=None):
        return MODEL_REPLY

    async def synthesize(_text, *, language=None):
        return np.zeros(22050, dtype=np.float32)

    async def send_audio(_samples):
        return None

    monkeypatch.setattr("app.services.telephony.stt.transcribe", transcribe)
    monkeypatch.setattr("app.services.telephony.llm.generate", generate)
    monkeypatch.setattr("app.services.telephony.tts.synthesize", synthesize)
    monkeypatch.setattr(session, "_send_audio", send_audio)
    await session._run_turn(np.zeros(6000, dtype=np.float32))
    # In-memory turn events still carry text for the live session only.
    assert any(CALLER_SPEECH in event.model_dump_json() for event in session._canonical_turn_events)


@pytest.mark.asyncio
async def test_turn_logs_are_content_free_by_default(monkeypatch, caplog, tmp_path) -> None:
    monkeypatch.setattr(settings, "log_call_content", False)
    monkeypatch.chdir(tmp_path)
    with caplog.at_level(logging.DEBUG):
        await _run_one_turn(monkeypatch)

    assert "canonical_turn=" in caplog.text
    assert "Transcribed" in caplog.text
    for secret in (CALLER_SPEECH, MODEL_REPLY, "my-private-struggle", "mango-lantern"):
        assert secret not in caplog.text
    # The call must not create recordings or transcript exports.
    assert list(tmp_path.rglob("*")) == []


@pytest.mark.asyncio
async def test_turn_logs_include_content_only_when_enabled(monkeypatch, caplog) -> None:
    monkeypatch.setattr(settings, "log_call_content", True)
    with caplog.at_level(logging.INFO):
        await _run_one_turn(monkeypatch)

    assert CALLER_SPEECH in caplog.text
    assert MODEL_REPLY in caplog.text


def test_content_and_destination_masks(monkeypatch) -> None:
    monkeypatch.setattr(settings, "log_call_content", False)
    assert redaction.content("hello") == "<redacted len=5>"
    assert redaction.destination("+15551234567") == "+***67"
    assert redaction.destination("sip:alice@example.test") == "sip:<redacted>"
    assert redaction.destination("988") == "988"
    assert redaction.keys_only({"caller": "secret", "a": 1}) == "keys=a,caller"
    assert redaction.keys_only("secret") == "<redacted>"

    monkeypatch.setattr(settings, "log_call_content", True)
    assert redaction.content("hello") == "hello"
    assert redaction.destination("+15551234567") == "+15551234567"


def test_turn_event_redacts_only_free_text(monkeypatch) -> None:
    monkeypatch.setattr(settings, "log_call_content", False)
    payload = {
        "payload": {
            "input": {"text": {"text": "secret words"}, "language": {"code": "en"}},
            "processing": {"stt": {"transcript_text": "secret words", "backend_name": "w"}},
            "output": {"assistant_text": "private reply"},
        }
    }

    redacted = redaction.turn_event(payload)

    assert "secret" not in str(redacted) and "private" not in str(redacted)
    assert redacted["payload"]["input"]["language"]["code"] == "en"
    assert redacted["payload"]["processing"]["stt"]["backend_name"] == "w"
