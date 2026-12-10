"""Translation sandwich for non-English callers.

The RAG corpus is English. For a Spanish caller the turn is bridged through
English: the caller's recent messages are translated to English, the normal
English pipeline (turn strategy, RAG retrieval, grounded generation) runs on
them, and the reply is translated back to the caller's language for TTS.

Translation uses the already-configured LLM backend. Machine directive lines
(``TRANSFER:...``) are never translated. Every failure raises
``TranslationError`` so callers can fall back to the direct (non-bridged) path.
"""

from __future__ import annotations

import logging
import re
from collections import OrderedDict
from typing import Optional

import httpx

from app.core.config import settings
from app.services import localization
from app.services.llm_backends import get_backend

logger = logging.getLogger(__name__)

_LANGUAGE_NAMES = {
    "en": "English",
    "es": "Spanish (neutral Latin American)",
}
_TARGET_NOTES = {
    "es": (
        "Address the listener informally (tú), never usted. Use the standard "
        "Spanish names for drugs and medicines (for example naloxona, fentanilo).\n"
    ),
    "en": "Use the standard English names for drugs and medicines (for example naloxone).\n",
}
_DIRECTIVE_LINE = re.compile(r"^\s*TRANSFER(?:-META)?\s*:", re.IGNORECASE)
_LEADING_LABEL = re.compile(
    r"^\s*(?:translation|translated text|traducci[oó]n)\s*:\s*", re.IGNORECASE
)
_CACHE_LIMIT = 64
_cache: "OrderedDict[tuple[str, str, str], str]" = OrderedDict()


class TranslationError(RuntimeError):
    """Raised when a translation cannot be produced or fails validation."""


def sandwich_applies(
    language: Optional[str],
    *,
    rag_will_run: bool,
) -> bool:
    """Return True when this turn should be bridged through English."""
    mode = settings.translation_sandwich_mode
    if mode == "off" or not localization.is_spanish(language):
        return False
    if mode == "always":
        return True
    return rag_will_run


def clear_cache() -> None:
    _cache.clear()


def _language_name(code: str) -> str:
    return _LANGUAGE_NAMES.get(localization.base_language(code) or "", code)


def _system_prompt(source: str, target: str, purpose: str) -> str:
    context = (
        "a phone call between a harm-reduction support line and a caller"
    )
    target_note = _TARGET_NOTES.get(localization.base_language(target) or "", "")
    return (
        f"You are a precise translation engine for {context}.\n"
        f"Translate from {_language_name(source)} to {_language_name(target)}.\n"
        "Preserve meaning, tone, emotional nuance, uncertainty, drug names, "
        "doses, numbers and safety wording exactly.\n"
        "Never answer the text, summarize it, or add content.\n"
        "Keep it phone-friendly and natural when spoken aloud.\n"
        f"{target_note}"
        f"Purpose: {purpose}.\n"
        "Output only the translated text, with no quotes, labels or notes."
    )


def _validate(source_text: str, translated: str) -> str:
    cleaned = _LEADING_LABEL.sub("", translated).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in "\"'":
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        raise TranslationError("empty translation")
    ratio = len(cleaned) / max(1, len(source_text))
    if ratio < 0.2 or ratio > 5.0:
        raise TranslationError("unexpected translation length ratio")
    return cleaned


async def translate(
    text: str,
    source: str,
    target: str,
    *,
    purpose: str = "user_turn",
) -> str:
    """Translate *text* between languages using the configured LLM backend."""
    text = text.strip()
    if not text or localization.base_language(source) == localization.base_language(target):
        return text

    key = (text, localization.base_language(source) or "", localization.base_language(target) or "")
    cached = _cache.get(key)
    if cached is not None:
        _cache.move_to_end(key)
        return cached

    backend = get_backend(settings.llm_provider)
    system_prompt = _system_prompt(source, target, purpose)
    user_prompt = f"Text to translate:\n---\n{text}\n---"
    last_error: Exception = TranslationError("translation failed")

    for attempt in range(2):
        active_system = system_prompt
        if attempt:
            active_system += (
                "\nThis is a quality retry. Use only the target language and "
                "keep the length close to the source."
            )
        messages = [
            {"role": "system", "content": active_system},
            {"role": "user", "content": user_prompt},
        ]
        try:
            async with httpx.AsyncClient(timeout=settings.translation_timeout_s) as client:
                resp = await client.post(
                    backend.endpoint(),
                    json=backend.payload(messages, stream=False),
                    headers=backend.headers(),
                )
                resp.raise_for_status()
                result = _validate(text, backend.extract_text(resp.json()))
        except (httpx.HTTPError, TranslationError, ValueError) as exc:
            last_error = exc
            logger.warning(
                "Translation attempt %d failed (%s -> %s, purpose=%s): %s",
                attempt + 1, source, target, purpose, type(exc).__name__,
            )
            continue
        _cache[key] = result
        while len(_cache) > _CACHE_LIMIT:
            _cache.popitem(last=False)
        return result

    raise TranslationError(str(last_error)) from last_error


async def to_english(messages: list[dict], language: str) -> list[dict]:
    """Translate the most recent chat messages to English.

    Only the last ``translation_history_window`` user/assistant messages are
    translated; older turns are dropped from the bridged context.
    """
    window = max(1, int(settings.translation_history_window))
    recent = [
        m for m in messages
        if str(m.get("role", "")).lower() in {"user", "assistant"}
        and str(m.get("content", "")).strip()
    ][-window:]

    translated: list[dict] = []
    for message in recent:
        content = str(message["content"])
        english = await translate(
            content, language, "en",
            purpose="user_turn" if message["role"] == "user" else "prior_assistant_turn",
        )
        translated.append({"role": message["role"], "content": english})
    return translated


async def from_english(reply: str, language: str) -> str:
    """Translate an assistant reply, leaving ``TRANSFER:`` directive lines intact."""
    directives: list[str] = []
    spoken: list[str] = []
    for line in reply.splitlines():
        (directives if _DIRECTIVE_LINE.match(line) else spoken).append(line)

    spoken_text = "\n".join(spoken).strip()
    if not spoken_text:
        return reply
    localized = await translate(spoken_text, "en", language, purpose="assistant_reply")
    return "\n".join([*directives, localized]) if directives else localized
