"""LLM backend adapters used by the orchestration layer."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod

from app.core.config import settings


class LLMBackend(ABC):
    """Provider-agnostic interface for chat backends."""

    @abstractmethod
    def endpoint(self) -> str:
        """Return the full HTTP endpoint for chat requests."""

    @abstractmethod
    def payload(self, messages: list[dict[str, str]], *, stream: bool) -> dict:
        """Build provider-specific request payload."""

    @abstractmethod
    def extract_text(self, data: dict) -> str:
        """Extract final assistant text from a non-streaming response."""

    @abstractmethod
    def iter_stream_tokens(self, line: str) -> tuple[list[str], bool]:
        """Parse a streaming line into tokens and a done flag."""

    def headers(self) -> dict[str, str]:
        """Return provider-specific HTTP headers."""
        return {}

    @abstractmethod
    def model_name(self) -> str:
        """Return provider-configured model name for reporting."""


class OllamaBackend(LLMBackend):
    """Ollama adapter using /api/chat."""

    def endpoint(self) -> str:
        return f"{settings.ollama_base_url}/api/chat"

    def payload(self, messages: list[dict[str, str]], *, stream: bool) -> dict:
        options = {"temperature": settings.llm_temperature}
        for name in ("num_gpu", "num_ctx", "num_predict"):
            value = getattr(settings, f"ollama_{name}")
            if value is not None:
                options[name] = value
        payload = {
            "model": settings.ollama_model,
            "messages": messages,
            "stream": stream,
            "options": options,
        }
        if settings.ollama_keep_alive is not None:
            payload["keep_alive"] = settings.ollama_keep_alive
        return payload

    def extract_text(self, data: dict) -> str:
        return str(data.get("message", {}).get("content", ""))

    def iter_stream_tokens(self, line: str) -> tuple[list[str], bool]:
        if not line:
            return [], False
        data = json.loads(line)
        tokens: list[str] = []
        token = data.get("message", {}).get("content")
        if token:
            tokens.append(str(token))
        return tokens, bool(data.get("done"))

    def model_name(self) -> str:
        return settings.ollama_model


class OpenAICompatibleBackend(LLMBackend):
    """Shared wire format only; each provider owns its endpoint and credentials."""

    def payload(self, messages: list[dict[str, str]], *, stream: bool) -> dict:
        return {
            "model": self.model_name(),
            "messages": messages,
            "temperature": settings.llm_temperature,
            "stream": stream,
        }

    def extract_text(self, data: dict) -> str:
        choices = data.get("choices", [])
        if not choices:
            return ""
        return str(choices[0].get("message", {}).get("content", ""))

    def iter_stream_tokens(self, line: str) -> tuple[list[str], bool]:
        if not line or not line.startswith("data:"):
            return [], False

        payload_line = line[len("data:") :].strip()
        if payload_line == "[DONE]":
            return [], True

        data = json.loads(payload_line)
        choices = data.get("choices") or []
        delta = choices[0].get("delta", {}) if choices else {}
        token = delta.get("content")
        if token:
            return [str(token)], False
        return [], False

class LMStudioBackend(OpenAICompatibleBackend):
    """LM Studio adapter using OpenAI-compatible /chat/completions."""

    def endpoint(self) -> str:
        return f"{settings.lmstudio_base_url.rstrip('/')}/chat/completions"

    def model_name(self) -> str:
        return settings.lmstudio_model


class OpenAIBackend(OpenAICompatibleBackend):
    """OpenAI adapter using /chat/completions."""

    def endpoint(self) -> str:
        return f"{settings.openai_base_url.rstrip('/')}/chat/completions"

    def headers(self) -> dict[str, str]:
        api_key = settings.openai_api_key.strip()
        if not api_key:
            raise ValueError("OPENAI_API_KEY must be set when llm_provider=openai")
        return {"Authorization": f"Bearer {api_key}"}

    def model_name(self) -> str:
        return settings.openai_model


class NIMBackend(OpenAICompatibleBackend):
    """Opt-in NIM adapter; never inherits OpenAI endpoint/key defaults."""

    def endpoint(self) -> str:
        return f"{settings.nim_base_url.rstrip('/')}/chat/completions"

    def model_name(self) -> str:
        return settings.nim_model

    def payload(self, messages: list[dict[str, str]], *, stream: bool) -> dict:
        return {**super().payload(messages, stream=stream), "max_tokens": settings.nim_max_tokens}

    def headers(self) -> dict[str, str]:
        api_key = settings.nim_api_key.get_secret_value().strip()
        return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def get_backend(provider: str) -> LLMBackend:
    """Return a backend adapter for the configured provider."""
    normalized = provider.strip().lower()
    if normalized == "lmstudio":
        return LMStudioBackend()
    if normalized == "openai":
        return OpenAIBackend()
    if normalized == "nim":
        return NIMBackend()
    return OllamaBackend()


def llm_service_label(provider: str) -> str:
    """Return stable '<provider>/<model>' service label for health reporting."""
    backend = get_backend(provider)
    normalized = provider.strip().lower() or "ollama"
    return f"{normalized}/{backend.model_name()}"


def llm_timeout_seconds() -> float:
    """Return the effective provider request timeout in seconds."""
    configured = float(settings.llm_timeout)
    if configured > 0:
        return configured
    # Backward-compat fallback for existing deployments.
    return float(settings.ollama_timeout)