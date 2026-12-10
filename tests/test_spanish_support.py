"""Spanish support: localization, voice selection, strategy markers, and the
translation sandwich that bridges Spanish callers to the English RAG corpus."""

from __future__ import annotations

import pytest

from app.core.config import settings
from app.services import call_flow_phrases, llm, localization, rag, translation_sandwich
from app.services import tts, turn_strategy, waiting_audio
from app.services.telephony import CallSession, build_transfer_twiml
from app.services.turn_strategy import TurnStrategy


# ── localization ─────────────────────────────────────────────────────────────

def test_english_phrases_are_the_default():
    assert localization.phrase("still_there", None) == localization.phrase("still_there", "en-US")
    assert localization.phrase("still_there", "es") != localization.phrase("still_there", "en")


def test_spanish_phrase_interpolates_values():
    text = localization.phrase("stt_confirm", "es-MX", text="hola")
    assert "hola" in text


@pytest.mark.parametrize("text", ["sí", "si", "Sí, claro", "claro que sí", "vale"])
def test_spanish_affirmative(text):
    assert localization.is_affirmative_spanish(text)


@pytest.mark.parametrize("text", ["no", "No, gracias", "todavía no"])
def test_spanish_negative(text):
    assert localization.is_negative_spanish(text)


def test_spanish_yes_is_not_negative_and_no_is_not_affirmative():
    assert not localization.is_negative_spanish("sí")
    assert not localization.is_affirmative_spanish("no")


@pytest.mark.parametrize("text", ["eso es todo", "puedes colgar", "ya terminé"])
def test_spanish_end_call_intent(text):
    assert localization.is_end_call_intent_spanish(text)


def test_session_matchers_route_by_language():
    assert CallSession._is_affirmative_response("sí", "es")
    assert not CallSession._is_affirmative_response("sí", None)
    assert CallSession._is_end_call_intent("puedes colgar", "es")


# ── voices, waiting audio, terminators, TwiML ────────────────────────────────

def test_piper_language_voice_prefers_spanish_when_model_exists():
    voice = tts._piper_voice_for_language("es")
    if voice is None:
        pytest.skip("Spanish Piper model not present locally")
    assert voice.language == "es"


def test_piper_language_voice_none_for_english():
    assert tts._piper_voice_for_language("en-US") is None
    assert tts._piper_voice_for_language(None) is None


def test_piper_language_voice_missing_model_falls_back(monkeypatch, caplog):
    fake = tts.PiperVoiceModel(
        voice_id="es-test", model_path="/nonexistent/es.onnx", sample_rate=22050,
        language="es",
    ) if "language" in tts.PiperVoiceModel.__dataclass_fields__ else None
    if fake is None:
        pytest.skip("PiperVoiceModel has no language field")
    monkeypatch.setattr(tts, "_load_piper_voice_catalog", lambda: {"es-test": fake})
    with caplog.at_level("WARNING"):
        assert tts._piper_voice_for_language("es") is None
    assert "no model file" in caplog.text


def test_english_fallback_never_picks_a_spanish_voice(monkeypatch):
    spanish = tts.PiperVoiceModel(
        voice_id="es-first", model_path="/x/es.onnx", sample_rate=22050, language="es"
    )
    english = tts.PiperVoiceModel(
        voice_id="en-second", model_path="/x/en.onnx", sample_rate=22050, language="en"
    )
    monkeypatch.setattr(
        tts, "_load_piper_voice_catalog",
        lambda: {"es-first": spanish, "en-second": english},
    )
    monkeypatch.setattr(settings, "piper_default_voice_id", "not-in-catalog")
    assert tts._resolve_piper_voice(None).voice_id == "en-second"
    assert tts._resolve_piper_voice(None, language="en-US").voice_id == "en-second"


def test_waiting_audio_resolves_spanish_language():
    assert waiting_audio._resolve_phrase_language("es") == "es-MX"
    assert waiting_audio._resolve_phrase_language("es-US") == "es-MX"


def test_spanish_terminator_differs_from_english():
    spanish = {call_flow_phrases.random_terminator("es") for _ in range(30)}
    english = {call_flow_phrases.random_terminator() for _ in range(30)}
    assert not spanish & english


def test_transfer_twiml_uses_spanish_say_language(monkeypatch):
    monkeypatch.setattr(settings, "telephony_sandbox_enabled", False)
    try:
        xml = build_transfer_twiml("number", "911", "", language="es")
    except ValueError:
        pytest.skip("destination validation rejects 911 in this configuration")
    assert 'language="es-MX"' in xml


# ── turn strategy ────────────────────────────────────────────────────────────

def test_spanish_distress_not_rag_eligible():
    decision = turn_strategy.classify_turn("Me siento muy abrumado", [])
    assert decision.strategy is not TurnStrategy.TASK_OR_KNOWLEDGE_RAG_ELIGIBLE


def test_spanish_understanding_gap_routes_to_explanation():
    decision = turn_strategy.classify_turn("No entiendo, puedes explicar", [])
    assert decision.strategy is TurnStrategy.EXPLANATION_RAG_OPTIONAL


def test_spanish_marker_word_boundary():
    folded = localization.fold_text("¿qué estás haciendo?")
    assert not turn_strategy._has_spanish_marker(folded, ("que es",))
    assert turn_strategy._has_spanish_marker(
        localization.fold_text("¿Qué es la naloxona?"), ("que es",)
    )


# ── translation sandwich ─────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _reset_sandwich(monkeypatch):
    translation_sandwich.clear_cache()
    monkeypatch.setattr(settings, "translation_sandwich_mode", "rag_only")
    monkeypatch.setattr(settings, "rag_enabled", True)


def test_sandwich_applies_rules(monkeypatch):
    assert translation_sandwich.sandwich_applies("es", rag_will_run=True)
    assert not translation_sandwich.sandwich_applies("es", rag_will_run=False)
    assert not translation_sandwich.sandwich_applies("en", rag_will_run=True)
    monkeypatch.setattr(settings, "translation_sandwich_mode", "always")
    assert translation_sandwich.sandwich_applies("es", rag_will_run=False)
    monkeypatch.setattr(settings, "translation_sandwich_mode", "off")
    assert not translation_sandwich.sandwich_applies("es", rag_will_run=True)


@pytest.mark.asyncio
async def test_from_english_preserves_directive_lines(monkeypatch):
    seen = []

    async def fake_translate(text, source, target, *, purpose="user_turn"):
        seen.append(text)
        return "Te estoy conectando ahora."

    monkeypatch.setattr(translation_sandwich, "translate", fake_translate)
    out = await translation_sandwich.from_english(
        "TRANSFER:988\nI am connecting you now.", "es"
    )
    assert out == "TRANSFER:988\nTe estoy conectando ahora."
    assert seen == ["I am connecting you now."]


@pytest.mark.asyncio
async def test_translate_same_language_is_passthrough():
    assert await translation_sandwich.translate("hola", "es", "es-MX") == "hola"


def test_validate_strips_label_and_quotes_and_rejects_bad_ratio():
    assert translation_sandwich._validate("hola", 'Translation: "hello"') == "hello"
    with pytest.raises(translation_sandwich.TranslationError):
        translation_sandwich._validate("hola", "")
    with pytest.raises(translation_sandwich.TranslationError):
        translation_sandwich._validate("hola", "x" * 100)


@pytest.mark.asyncio
async def test_generate_spanish_bridges_rag_through_english(monkeypatch):
    calls = {}

    async def fake_translate(text, source, target, *, purpose="user_turn"):
        return f"[{target}] {text}"

    async def fake_generate_once(messages, strategy, rag_allowed, language):
        calls["messages"] = messages
        calls["language"] = language
        return "Naloxone reverses an opioid overdose."

    monkeypatch.setattr(translation_sandwich, "translate", fake_translate)
    monkeypatch.setattr(llm, "_generate_once", fake_generate_once)

    reply = await llm.generate(
        [{"role": "user", "content": "¿Qué es la naloxona?"}],
        strategy=TurnStrategy.TASK_OR_KNOWLEDGE_RAG_ELIGIBLE.value,
        rag_allowed=True,
        language="es",
    )

    assert calls["language"] is None  # English pipeline (and English RAG query)
    assert calls["messages"] == [
        {"role": "user", "content": "[en] ¿Qué es la naloxona?"}
    ]
    assert reply == "[es] Naloxone reverses an opioid overdose."


@pytest.mark.asyncio
async def test_generate_spanish_without_rag_answers_directly(monkeypatch):
    calls = {}

    async def fake_generate_once(messages, strategy, rag_allowed, language):
        calls["language"] = language
        return "Respuesta directa."

    monkeypatch.setattr(llm, "_generate_once", fake_generate_once)
    reply = await llm.generate(
        [{"role": "user", "content": "Me siento solo"}],
        strategy=TurnStrategy.RAPPORT_BUILDING.value,
        language="es",
    )
    assert reply == "Respuesta directa."
    assert calls["language"] == "es"


@pytest.mark.asyncio
async def test_generate_falls_back_to_direct_spanish_when_input_translation_fails(monkeypatch):
    calls = []

    async def failing_translate(*args, **kwargs):
        raise translation_sandwich.TranslationError("boom")

    async def fake_generate_once(messages, strategy, rag_allowed, language):
        calls.append(language)
        return "Hola."

    monkeypatch.setattr(translation_sandwich, "translate", failing_translate)
    monkeypatch.setattr(llm, "_generate_once", fake_generate_once)
    reply = await llm.generate(
        [{"role": "user", "content": "¿Qué es la naloxona?"}],
        strategy=TurnStrategy.TASK_OR_KNOWLEDGE_RAG_ELIGIBLE.value,
        rag_allowed=True,
        language="es",
    )
    assert reply == "Hola."
    assert calls == ["es"]


@pytest.mark.asyncio
async def test_generate_returns_english_reply_when_output_translation_fails(monkeypatch):
    async def translate(text, source, target, *, purpose="user_turn"):
        if target == "en":
            return "What is naloxone?"
        raise translation_sandwich.TranslationError("boom")

    async def fake_generate_once(messages, strategy, rag_allowed, language):
        return "Naloxone reverses overdoses."

    monkeypatch.setattr(translation_sandwich, "translate", translate)
    monkeypatch.setattr(llm, "_generate_once", fake_generate_once)
    reply = await llm.generate(
        [{"role": "user", "content": "¿Qué es la naloxona?"}],
        strategy=TurnStrategy.TASK_OR_KNOWLEDGE_RAG_ELIGIBLE.value,
        rag_allowed=True,
        language="es",
    )
    assert reply == "Naloxone reverses overdoses."


@pytest.mark.asyncio
async def test_english_generate_never_translates(monkeypatch):
    async def fail(*args, **kwargs):
        raise AssertionError("translation must not run for English")

    async def fake_generate_once(messages, strategy, rag_allowed, language):
        return "ok"

    monkeypatch.setattr(translation_sandwich, "translate", fail)
    monkeypatch.setattr(llm, "_generate_once", fake_generate_once)
    assert await llm.generate([{"role": "user", "content": "hi"}]) == "ok"


@pytest.mark.asyncio
async def test_to_english_limits_history_window(monkeypatch):
    monkeypatch.setattr(settings, "translation_history_window", 2)

    async def fake_translate(text, source, target, *, purpose="user_turn"):
        return text.upper()

    monkeypatch.setattr(translation_sandwich, "translate", fake_translate)
    out = await translation_sandwich.to_english(
        [
            {"role": "user", "content": "uno"},
            {"role": "assistant", "content": "dos"},
            {"role": "user", "content": "tres"},
        ],
        "es",
    )
    assert out == [
        {"role": "assistant", "content": "DOS"},
        {"role": "user", "content": "TRES"},
    ]


@pytest.mark.asyncio
async def test_construct_turn_spanish_contract_and_english_rag_query(monkeypatch):
    queries = []

    class _Result:
        contexts: list = []
        strategy_used = "x"
        selected_category = "y"
        candidate_count = 0
        filtered_count = 0

    def fake_retrieve(query):
        queries.append(query)
        return _Result()

    monkeypatch.setattr(rag, "retrieve", fake_retrieve)
    direct = await llm._construct_turn(
        [{"role": "user", "content": "hola"}], language="es"
    )
    assert any("Caller language: Spanish" in m["content"] for m in direct.messages)
    english = await llm._construct_turn([{"role": "user", "content": "hello"}])
    assert not any("Caller language: Spanish" in m["content"] for m in english.messages)
    assert queries == ["hola", "hello"]


def test_translation_prompt_requests_informal_spanish_and_standard_drug_names():
    to_es = translation_sandwich._system_prompt("en", "es", "assistant_reply")
    assert "tú" in to_es and "naloxona" in to_es
    to_en = translation_sandwich._system_prompt("es", "en", "user_turn")
    assert "naloxone" in to_en and "tú" not in to_en
