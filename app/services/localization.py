"""Caller-language helpers: fixed call-flow phrases and yes/no matching.

English is the default and the fallback for every language that has no
catalog. Spanish (``es``) is the only additional language with fixed phrases.
"""

from __future__ import annotations

import re
import unicodedata

SPANISH = "es"
ENGLISH = "en"


def base_language(code: str | None) -> str:
    """Return the lowercase primary subtag (``es-US`` -> ``es``); ``en`` if unknown."""
    if not code:
        return ENGLISH
    primary = code.strip().lower().replace("_", "-").split("-", 1)[0]
    return primary or ENGLISH


def is_spanish(code: str | None) -> bool:
    return base_language(code) == SPANISH


def catalog_language(code: str | None) -> str:
    """Language whose phrase catalog applies to *code* (English fallback)."""
    return SPANISH if is_spanish(code) else ENGLISH


_PHRASES: dict[str, dict[str, str]] = {
    "are_we_done": {
        ENGLISH: "Are we done?",
        SPANISH: "¿Terminamos?",
    },
    "still_there": {
        ENGLISH: "Are you still there?",
        SPANISH: "¿Sigues ahí?",
    },
    "keep_going": {
        ENGLISH: "Okay, we can keep going. What else can I help with?",
        SPANISH: "De acuerdo, podemos seguir. ¿En qué más te puedo ayudar?",
    },
    "ask_end_or_continue": {
        ENGLISH: "Please say yes if you are ready to end, or no if you want to continue.",
        SPANISH: "Por favor, di sí si quieres terminar, o no si quieres seguir.",
    },
    "ask_yes_no": {
        ENGLISH: "I didn't catch that. Please say yes or no.",
        SPANISH: "No te escuché bien. Por favor, di sí o no.",
    },
    "transfer_clarify_connect": {
        ENGLISH: "I didn't quite catch that. Please say yes to connect or no to stay.",
        SPANISH: "No te escuché bien. Por favor, di sí para conectarte o no para quedarte.",
    },
    "transfer_clarify_yes_no": {
        ENGLISH: "Please say yes or no.",
        SPANISH: "Por favor, di sí o no.",
    },
    "transfer_declined": {
        ENGLISH: "Okay, I won't transfer you. I'm still here - please let me know how I can help.",
        SPANISH: "De acuerdo, no te voy a transferir. Sigo aquí; dime en qué te puedo ayudar.",
    },
    "reopen_clarify": {
        ENGLISH: (
            "Please say yes if you want me to return after the emergency line ends, "
            "or no if you do not."
        ),
        SPANISH: (
            "Por favor, di sí si quieres que vuelva a la línea cuando termine la llamada "
            "de emergencia, o no si no quieres."
        ),
    },
    "transfer_failed_direct": {
        ENGLISH: (
            "I was unable to complete the transfer to {target} right now. "
            "Please call directly if you are in immediate danger."
        ),
        SPANISH: (
            "No pude completar la transferencia a {target} en este momento. "
            "Por favor, llama directamente si estás en peligro inmediato."
        ),
    },
    "transfer_failed_emergency": {
        ENGLISH: (
            "I could not complete the transfer to {target} right now. "
            "If you are in immediate danger, call emergency services now."
        ),
        SPANISH: (
            "No pude completar la transferencia a {target} en este momento. "
            "Si estás en peligro inmediato, llama ahora a los servicios de emergencia."
        ),
    },
    "transfer_announce_911": {
        ENGLISH: "I am connecting you to 911 now.",
        SPANISH: "Te estoy conectando con el 911 ahora.",
    },
    "transfer_announce_988": {
        ENGLISH: "I am connecting you to 988 now.",
        SPANISH: "Te estoy conectando con el 988 ahora.",
    },
    "transfer_announce_generic": {
        ENGLISH: "I am connecting you now.",
        SPANISH: "Te estoy conectando ahora.",
    },
    "transfer_confirm_911": {
        ENGLISH: (
            "I'd like to connect you to 911 emergency services right now. "
            "Do I have your permission to do that?"
        ),
        SPANISH: (
            "Quiero conectarte ahora con los servicios de emergencia del 911. "
            "¿Me das tu permiso para hacerlo?"
        ),
    },
    "transfer_confirm_988": {
        ENGLISH: (
            "I'd like to connect you to the 988 Suicide and Crisis Lifeline right now. "
            "Do I have your permission to do that?"
        ),
        SPANISH: (
            "Quiero conectarte ahora con la línea 988 de prevención del suicidio y crisis. "
            "¿Me das tu permiso para hacerlo?"
        ),
    },
    "transfer_confirm_generic": {
        ENGLISH: "I'd like to transfer your call now. Do I have your permission to do that?",
        SPANISH: "Quiero transferir tu llamada ahora. ¿Me das tu permiso para hacerlo?",
    },
    "reopen_prompt_911": {
        ENGLISH: (
            "If the 911 operator ends the call first, should I come back on the line "
            "to check on you? Please say yes or no."
        ),
        SPANISH: (
            "Si el operador del 911 termina la llamada primero, ¿quieres que vuelva a la "
            "línea para ver cómo estás? Por favor, di sí o no."
        ),
    },
    "reopen_prompt_988": {
        ENGLISH: (
            "If the 988 counselor ends the call first, should I come back on the line "
            "to check on you? Please say yes or no."
        ),
        SPANISH: (
            "Si el consejero del 988 termina la llamada primero, ¿quieres que vuelva a la "
            "línea para ver cómo estás? Por favor, di sí o no."
        ),
    },
    "reopen_prompt_generic": {
        ENGLISH: (
            "If the transferred line ends first, should I come back on the line "
            "to check on you? Please say yes or no."
        ),
        SPANISH: (
            "Si la línea a la que te transfiero termina primero, ¿quieres que vuelva a la "
            "línea para ver cómo estás? Por favor, di sí o no."
        ),
    },
    "stt_confirm": {
        ENGLISH: (
            "I'm not sure if I heard you correctly. I think you said, {text}. "
            "Am I correct? Tell me yes or no."
        ),
        SPANISH: (
            "Puede que no te haya entendido bien. Creo que dijiste: {text}. "
            "¿Es correcto? Dime sí o no."
        ),
    },
    "stt_retry": {
        ENGLISH: "I see. I'm sorry, can you please say it again slowly and clearly?",
        SPANISH: "Entiendo. Lo siento, ¿puedes repetirlo despacio y con claridad?",
    },
    "stt_change_topic": {
        ENGLISH: (
            "I'm having a lot of difficulty understanding what you're trying to say. "
            "I hope you don't mind if we talk about something else. "
            "Tell me what else is on your mind."
        ),
        SPANISH: (
            "Me cuesta mucho entender lo que quieres decir. "
            "Espero que no te importe si hablamos de otra cosa. "
            "Cuéntame qué más tienes en mente."
        ),
    },
}


def phrase(key: str, language: str | None = None, **values: str) -> str:
    """Return the fixed phrase *key* for *language* (English fallback)."""
    variants = _PHRASES[key]
    text = variants.get(catalog_language(language)) or variants[ENGLISH]
    return text.format(**values) if values else text


def _fold(text: str) -> str:
    """Lowercase and strip accents for tolerant Spanish matching."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-zñ]+", _fold(text))


_ES_AFFIRMATIVE_PHRASES = (
    "por supuesto",
    "de acuerdo",
    "desde luego",
    "claro que si",
    "esta bien",
)
_ES_AFFIRMATIVE_TOKENS = {"claro", "vale", "correcto", "exacto", "adelante", "dale", "sip", "aja"}
_ES_NEGATIVE_PHRASES = ("para nada", "de ninguna manera")
_ES_NEGATIVE_TOKENS = {"no", "nop", "nunca", "negativo"}


def is_affirmative_spanish(text: str) -> bool:
    """Whole-word Spanish yes detection (``sí`` and a bare ``si`` only)."""
    tokens = _tokens(text)
    if not tokens:
        return False
    folded = " ".join(tokens)
    if any(p in folded for p in _ES_AFFIRMATIVE_PHRASES):
        return True
    if any(t in _ES_AFFIRMATIVE_TOKENS for t in tokens):
        return True
    # "sí" folds to "si", which also means "if"; accept it as the opening word
    # of an answer ("sí, por favor") or as a bare answer, not mid-sentence.
    return tokens[0] == "si" and len(tokens) <= 4


def is_negative_spanish(text: str) -> bool:
    tokens = _tokens(text)
    if not tokens:
        return False
    folded = " ".join(tokens)
    return any(t in _ES_NEGATIVE_TOKENS for t in tokens) or any(
        p in folded for p in _ES_NEGATIVE_PHRASES
    )


_ES_END_CALL_PHRASES = (
    "eso es todo",
    "es todo",
    "ya termine",
    "terminamos",
    "termina la llamada",
    "terminar la llamada",
    "finaliza la llamada",
    "finalizar la llamada",
    "cuelga",
    "puedes colgar",
    "puedes terminar la llamada",
    "no necesito nada mas",
    "no tengo mas preguntas",
    "ya no tengo mas preguntas",
)


def is_end_call_intent_spanish(text: str) -> bool:
    folded = " ".join(_tokens(text))
    return any(p in folded for p in _ES_END_CALL_PHRASES)


def fold_text(text: str) -> str:
    """Public accent-insensitive lowercase helper for marker matching."""
    return _fold(text)
