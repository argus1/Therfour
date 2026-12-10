"""Content-free logging helpers.

Caller speech, model replies and transfer destinations are sensitive. They are
logged only as lengths/masks unless LOG_CALL_CONTENT=true is set for a local,
synthetic-data debugging session.
"""

from __future__ import annotations

from typing import Any

from app.core.config import settings

_CONTENT_KEYS = frozenset({"text", "transcript_text", "assistant_text"})


def content(text: object) -> str:
    """Return text for logs only when content logging is explicitly enabled."""
    if settings.log_call_content:
        return str(text)
    return f"<redacted len={len(str(text))}>"


def destination(value: object) -> str:
    """Mask phone numbers/SIP URIs; 3-4 digit emergency short codes stay visible."""
    text = str(value)
    if settings.log_call_content or (text.isdigit() and len(text) <= 4):
        return text
    if ":" in text and not text.startswith("+"):
        scheme = text.split(":", 1)[0]
        return f"{scheme}:<redacted>"
    return f"{text[:1] if text[:1] == '+' else ''}***{text[-2:]}"


def keys_only(mapping: object) -> str:
    """Describe a metadata mapping without its values."""
    if not isinstance(mapping, dict):
        return "<redacted>"
    return "keys=" + ",".join(sorted(str(key) for key in mapping))


def turn_event(payload: dict[str, Any]) -> dict[str, Any]:
    """Copy a canonical-turn dump with free-text fields replaced by lengths."""
    if settings.log_call_content:
        return payload

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: (f"<redacted len={len(item)}>"
                      if key in _CONTENT_KEYS and isinstance(item, str) else walk(item))
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [walk(item) for item in value]
        return value

    return walk(payload)
