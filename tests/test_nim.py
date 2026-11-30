"""Offline NIM client contract tests; no server, models, or credentials required."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from app.core.config import Settings, settings
from app.services import llm, llm_backends, stt_confidence
from app.services.llm_backends import NIMBackend, OllamaBackend, get_backend, llm_service_label
from app.services.turn_strategy import TurnStrategy


@pytest.fixture(autouse=True)
def isolated_nim_settings(monkeypatch):
    for name in ("LLM_PROVIDER", "NIM_BASE_URL", "NIM_MODEL", "NIM_API_KEY", "NIM_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    configured = Settings(
        _env_file=None, llm_provider="nim", rag_enabled=False,
        transfer_services_enabled=False, llm_temperature=0.2, llm_timeout=17,
        openai_base_url="https://openai.invalid/v1", openai_api_key="openai-secret",
    )
    for module in (llm, llm_backends, stt_confidence):
        monkeypatch.setattr(module, "settings", configured)
    return configured


def test_nim_defaults_and_explicit_opt_in():
    configured = Settings(_env_file=None)
    assert configured.llm_provider == "ollama"
    assert configured.nim_base_url == "http://127.0.0.1:8000/v1"
    assert configured.nim_model == "meta/llama-3.1-8b-instruct"
    assert configured.nim_max_tokens == 256
    assert configured.nim_api_key.get_secret_value() == ""
    assert isinstance(get_backend(" NiM "), NIMBackend)
    assert NIMBackend().endpoint() == "http://127.0.0.1:8000/v1/chat/completions"


def test_nim_environment_configuration(monkeypatch):
    for name, value in {
        "LLM_PROVIDER": "nim", "NIM_BASE_URL": "https://nim.internal:8443/v1/",
        "NIM_MODEL": "private-model", "NIM_MAX_TOKENS": "96", "NIM_API_KEY": "nim-secret",
    }.items():
        monkeypatch.setenv(name, value)
    configured = Settings(_env_file=None)
    with patch.object(llm_backends, "settings", configured):
        backend = get_backend(configured.llm_provider)
        assert backend.endpoint() == "https://nim.internal:8443/v1/chat/completions"
        assert backend.model_name() == "private-model"
        assert backend.payload([], stream=False)["max_tokens"] == 96
        assert backend.headers() == {"Authorization": "Bearer nim-secret"}


@pytest.mark.parametrize("options", [
    {"nim_max_tokens": 0}, {"nim_max_tokens": -1}, {"nim_max_tokens": 4097},
    {"nim_max_tokens": 1.5}, {"nim_max_tokens": "invalid"},
    {"nim_base_url": ""}, {"nim_base_url": "localhost:8000/v1"},
    {"nim_base_url": "ftp://nim.internal/v1"}, {"nim_base_url": "http:///v1"},
    {"nim_base_url": "http://nim.internal:99999/v1"},
    {"nim_base_url": "http://nim.internal/v1?api_key=bad"},
    {"nim_base_url": "http://nim.internal/v1#bad"},
    {"nim_base_url": "http://user:password@nim.internal/v1"},
    {"nim_base_url": "http://nim internal/v1"},
    {"nim_model": ""}, {"nim_model": " \t "}, {"llm_provider": "nmi"},
])
def test_invalid_nim_configuration_rejected(options):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **options)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("limit", [1, 256, 4096])
def test_nim_payload_and_endpoint_are_independent(isolated_nim_settings, stream, limit):
    isolated_nim_settings.nim_max_tokens = limit
    messages = [{"role": "system", "content": "Keep routing directives."},
                {"role": "user", "content": "hello"}]
    backend = NIMBackend()
    assert backend.payload(messages, stream=stream) == {
        "model": "meta/llama-3.1-8b-instruct", "messages": messages,
        "temperature": 0.2, "stream": stream, "max_tokens": limit,
    }
    assert backend.headers() == {}  # Does not pick up the configured OpenAI key.
    assert "openai" not in backend.endpoint()


@pytest.mark.parametrize("key,expected", [
    ("", {}), ("  \t ", {}), (" nim-secret ", {"Authorization": "Bearer nim-secret"}),
])
def test_nim_optional_private_auth(isolated_nim_settings, key, expected):
    isolated_nim_settings.nim_api_key = SecretStr(key)
    assert NIMBackend().headers() == expected


@pytest.mark.parametrize("line,expected", [
    ("", ([], False)), (": keepalive", ([], False)), ("event: message", ([], False)),
    ('data: {"choices":[{"delta":{"role":"assistant"}}]}', ([], False)),
    ('data: {"choices":[{"delta":{"content":"Hello"}}]}', (["Hello"], False)),
    ('data: {"choices":[{"delta":{},"finish_reason":"length"}]}', ([], False)),
    ('data: {"choices":[],"usage":{"completion_tokens":256}}', ([], False)),
    ("data: [DONE]", ([], True)),
])
def test_nim_sse_contract(line, expected):
    assert NIMBackend().iter_stream_tokens(line) == expected


@pytest.mark.parametrize("data,expected", [
    ({"choices": [{"message": {"content": "TRANSFER:988\nConnecting now."}}]},
     "TRANSFER:988\nConnecting now."),
    ({"choices": []}, ""), ({}, ""), ({"choices": [{"message": {}}]}, ""),
])
def test_nim_nonstream_contract(data, expected):
    assert NIMBackend().extract_text(data) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("key", ["", "nim-secret"])
async def test_nim_common_generation_paths(isolated_nim_settings, monkeypatch, caplog, stream, key):
    configured = isolated_nim_settings
    configured.nim_api_key = SecretStr(key)
    configured.rag_enabled = True
    retrieved = MagicMock(contexts=[MagicMock()], strategy_used="standard",
                          selected_category="general", candidate_count=1, filtered_count=1)
    retrieve = MagicMock(return_value=retrieved)
    monkeypatch.setattr(llm.rag, "retrieve", retrieve)
    monkeypatch.setattr(llm.rag, "build_context_block", lambda _: "Synthetic retrieved context")
    answer = "TRANSFER:988\nConnecting now."
    sanitizer = MagicMock(side_effect=lambda text, **_: text)
    monkeypatch.setattr(llm, "_sanitize_post_generation_output", sanitizer)
    requests = []

    def respond(request):
        requests.append(request)
        if stream:
            return httpx.Response(200, text=(
                ': keepalive\n\ndata: {"choices":[{"delta":{"content":"TRANSFER:988\\n"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"Connecting now."}}]}\n\n'
                'data: {"choices":[],"usage":{}}\n\ndata: [DONE]\n\n'
                'data: {"choices":[{"delta":{"content":"ignored"}}]}\n\n'
            ))
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})

    real_client = httpx.AsyncClient
    with patch.object(llm.httpx, "AsyncClient", side_effect=lambda **kw: real_client(
        transport=httpx.MockTransport(respond), **kw,
    )) as factory:
        history = [{"role": "user", "content": "Please explain"}]
        if stream:
            result = "".join([token async for token in llm.generate_stream(
                history, strategy=TurnStrategy.EXPLANATION_RAG_OPTIONAL.value,
            )])
        else:
            result = await llm.generate(history, strategy=TurnStrategy.EXPLANATION_RAG_OPTIONAL.value)
    assert result == answer
    factory.assert_called_once_with(timeout=17.0)
    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == "http://127.0.0.1:8000/v1/chat/completions"
    assert request.headers.get("Authorization") == (f"Bearer {key}" if key else None)
    payload = json.loads(request.content)
    assert payload["max_tokens"] == 256
    assert payload["stream"] is stream
    system = "\n".join(m["content"] for m in payload["messages"] if m["role"] == "system")
    for expected in (llm.HARM_REDUCTION_SYSTEM_PROMPT, llm.SAFETY_GUARDRAILS,
                     llm.DETERMINISTIC_TURN_POLICY, llm.EXPLANATION_CONTRACT,
                     llm.RAG_GROUNDING_RULES, "Synthetic retrieved context"):
        assert expected in system
    assert payload["messages"][-1] == history[-1]
    retrieve.assert_called_once_with("Please explain")
    sanitizer.assert_called_once_with(answer, stream_mode=stream)
    for secret in ("nim-secret", "openai-secret"):
        assert secret not in request.content.decode()
        assert secret not in caplog.text
        assert secret not in llm_service_label("nim")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", ["timeout", "unauthorized"])
async def test_nim_failure_does_not_fall_back_or_leak_keys(
    isolated_nim_settings, caplog, stream, failure,
):
    isolated_nim_settings.nim_api_key = SecretStr("nim-secret")
    requests = []

    def respond(request):
        requests.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("synthetic timeout", request=request)
        return httpx.Response(401, json={"error": "synthetic unauthorized"})

    real_client = httpx.AsyncClient
    error = httpx.ReadTimeout if failure == "timeout" else httpx.HTTPStatusError
    with patch.object(llm.httpx, "AsyncClient", side_effect=lambda **kw: real_client(
        transport=httpx.MockTransport(respond), **kw,
    )):
        with pytest.raises(error) as caught:
            if stream:
                _ = [token async for token in llm.generate_stream([
                    {"role": "user", "content": "synthetic request"},
                ])]
            else:
                await llm.generate([{"role": "user", "content": "synthetic request"}])
    assert len(requests) == 1
    assert requests[0].url.host == "127.0.0.1"
    for secret in ("nim-secret", "openai-secret"):
        assert secret not in str(caught.value)
        assert secret not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", [
    TurnStrategy.RAPPORT_BUILDING.value,
    TurnStrategy.INFO_GATHERING_NO_RAG.value,
    TurnStrategy.UNDERSTANDING_CHECK_NO_RAG.value,
])
async def test_nim_retains_no_rag_turn_routing(isolated_nim_settings, strategy):
    isolated_nim_settings.rag_enabled = True
    with patch.object(llm.rag, "retrieve") as retrieve:
        turn = await llm._construct_turn(
            [{"role": "user", "content": "synthetic request"}], strategy=strategy,
        )
    retrieve.assert_not_called()
    assert turn.rag_used is False
    assert any(f"Turn strategy: {strategy}" in m["content"] for m in turn.messages)


def test_nim_key_redacted_from_settings_and_labels(isolated_nim_settings):
    isolated_nim_settings.nim_api_key = SecretStr("nim-secret")
    assert "nim-secret" not in repr(isolated_nim_settings)
    assert "nim-secret" not in isolated_nim_settings.model_dump_json()
    assert llm_service_label("nim") == "nim/meta/llama-3.1-8b-instruct"


@pytest.mark.parametrize("timeout,expected", [(12, 12), (0, 37), (-1, 37)])
def test_nim_shared_timeout(isolated_nim_settings, timeout, expected):
    isolated_nim_settings.llm_timeout = timeout
    isolated_nim_settings.ollama_timeout = 37
    assert llm_backends.llm_timeout_seconds() == expected


def test_provider_config_only_rollback(isolated_nim_settings):
    configured = isolated_nim_settings
    assert isinstance(get_backend(configured.llm_provider), NIMBackend)
    configured.llm_provider = "ollama"
    backend = get_backend(configured.llm_provider)
    assert isinstance(backend, OllamaBackend)
    assert backend.endpoint() == f"{configured.ollama_base_url}/api/chat"
    assert backend.model_name() == configured.ollama_model
    assert backend.headers() == {}
    payload = backend.payload([], stream=False)
    assert "max_tokens" not in payload
    assert llm_service_label(configured.llm_provider) == f"ollama/{configured.ollama_model}"


def test_health_nim_label_and_rollback(client, monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "nim")
    response = client.get("/health")
    assert response.json()["services"]["llm"] == "nim/meta/llama-3.1-8b-instruct"
    assert "secret" not in response.text
    monkeypatch.setattr(settings, "llm_provider", "ollama")
    assert client.get("/health").json()["services"]["llm"].startswith("ollama/")


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,expected_calls", [("nim", 0), ("ollama", 1)])
async def test_startup_bootstraps_only_ollama(monkeypatch, provider, expected_calls):
    from app import main
    monkeypatch.setattr(settings, "llm_provider", provider)
    monkeypatch.setattr(settings, "asterisk_enabled", False)
    monkeypatch.setattr(settings, "gpu_telemetry_enabled", False)
    bootstrap = AsyncMock()
    monkeypatch.setattr(main, "ensure_model_loaded", bootstrap)
    monkeypatch.setattr(main, "configure_gpu", MagicMock())
    monkeypatch.setattr(main, "initialize_tts", AsyncMock())
    async with main.lifespan(main.app):
        pass
    assert bootstrap.await_count == expected_calls


@pytest.mark.asyncio
async def test_confirmation_uses_nim_auth_and_shared_timeout(isolated_nim_settings):
    isolated_nim_settings.nim_api_key = SecretStr("nim-secret")
    response = MagicMock()
    response.json.return_value = {"choices": [{"message": {"content": "Confirm this?"}}]}
    client = AsyncMock()
    client.post.return_value = response
    with patch.object(stt_confidence.httpx, "AsyncClient") as factory:
        factory.return_value.__aenter__.return_value = client
        result = await stt_confidence._paraphrase_transcript("synthetic transcript")
    assert result == "Confirm this?"
    factory.assert_called_once_with(timeout=17.0)
    args = client.post.await_args
    assert args.args == ("http://127.0.0.1:8000/v1/chat/completions",)
    assert args.kwargs["headers"] == {"Authorization": "Bearer nim-secret"}
    assert args.kwargs["json"]["max_tokens"] == 256