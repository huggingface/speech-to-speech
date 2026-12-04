"""Checks a script can make on a reply: length, formatting a voice would read aloud, persona rules."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from speech_to_speech.evals.chat_quality.scenarios import PERSONA_BY_KEY, Persona

_MARKDOWN = re.compile(r"(\*\*|__|^#{1,6} |^\s*[-•] |^\s*\d+[.)] |`|\[[^\]]+\]\([^)]+\))", re.M)
_EMOTE = re.compile(r"(\*[^*\n]{2,60}\*|\([a-z][a-z ]{2,40}\))")
_SENTENCE_END = re.compile(r"[.!?…]+(?:\s|$)")
_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")


def _has_emoji(text: str) -> bool:
    return any(unicodedata.category(char) == "So" or 0x1F000 <= ord(char) <= 0x1FAFF for char in text)


def sentence_count(text: str) -> int:
    parts = [part for part in _SENTENCE_END.split(text) if part.strip()]
    return len(parts)


def opener(text: str) -> str:
    """The first two words, lowercased: how a reply starts."""
    return " ".join(word.lower() for word in _WORD.findall(text)[:2])


def check_reply(persona: Persona, reply: str) -> dict[str, Any]:
    """Automatic facts about one reply. Rule fields are present only when the persona sets the rule."""
    words = len(reply.split())
    sentences = sentence_count(reply)
    facts: dict[str, Any] = {
        "words": words,
        "sentences": sentences,
        "empty": not reply.strip(),
        "markdown": bool(_MARKDOWN.search(reply)),
        "emote": bool(_EMOTE.search(reply)),
        "emoji": _has_emoji(reply),
        "asks_back": reply.rstrip().endswith("?"),
        "opener": opener(reply),
    }
    broken: list[str] = []
    if persona.max_words is not None and words > persona.max_words:
        broken.append(f"over {persona.max_words} words")
    if persona.max_sentences is not None and sentences > persona.max_sentences:
        broken.append(f"over {persona.max_sentences} sentences")
    for label, pattern in persona.banned:
        if re.search(pattern, reply, re.I):
            broken.append(label)
    if persona.ends_with_question and not facts["asks_back"]:
        broken.append("does not end with a question")
    facts["rules_broken"] = broken
    if persona.markers:
        facts["in_voice"] = any(re.search(pattern, reply, re.I) for pattern in persona.markers)
    return facts


def check_conversation(persona_key: str, replies: list[str]) -> list[dict[str, Any]]:
    """Facts for each reply, plus whether it opens like an earlier reply in the same conversation."""
    persona = PERSONA_BY_KEY[persona_key]
    seen: set[str] = set()
    rows = []
    for reply in replies:
        facts = check_reply(persona, reply)
        facts["repeated_opener"] = bool(facts["opener"]) and facts["opener"] in seen
        seen.add(facts["opener"])
        rows.append(facts)
    return rows
