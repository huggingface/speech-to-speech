import base64
import io
import re
import unicodedata
from collections.abc import Callable
from datetime import datetime, tzinfo
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests  # type: ignore[import-untyped]
from PIL import Image

from speech_to_speech.language_codes import LANGUAGE_NAMES as WHISPER_LANGUAGE_TO_LLM_LANGUAGE

SMART_PUNCT_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
)

SPEECHABLE_PATTERN = re.compile(
    r"[^\w\s.,!?;:'\"\-()\/\\@#%&*+=$€£¥₹₽¢\[\]{}<>~`^|…—–，。！？；：、｡؟،؛۔٪٫٬«»।॥\n\r\t]",
    flags=re.UNICODE,
)

MARKDOWN_HEADING_PATTERN = re.compile(r"^[ \t]{0,3}#{1,6}(?:[ \t]+|$)", flags=re.MULTILINE)
MARKDOWN_BULLET_PATTERN = re.compile(r"^[ \t]{0,3}[-*+][ \t]+", flags=re.MULTILINE)

# Protect complete code bodies while prose-only Markdown passes run. Fenced
# blocks are handled first so their backticks are not mistaken for inline code.
MARKDOWN_FENCED_CODE_PATTERN = re.compile(
    r"^[ \t]{0,3}`{3,}[^\r\n]*\r?\n(?P<body>.*?)(?:^[ \t]{0,3}`{3,}[ \t]*$)",
    flags=re.MULTILINE | re.DOTALL,
)
MARKDOWN_INLINE_CODE_PATTERN = re.compile(r"(?P<ticks>`{1,})(?P<body>[^\n]*?)(?P=ticks)")
MARKDOWN_FENCE_LINE_PATTERN = re.compile(
    r"^[ \t]{0,3}(?P<ticks>`{3,})(?P<rest>[^\r\n]*)$",
    flags=re.MULTILINE,
)

# Emphasis is removed only when the same delimiter run opens and closes it at
# conservative word boundaries. Intraword stars are preserved as operators.
# The body closes lazily so adjacent single-character spans ("*A* or *B*") match
# independently instead of merging into one span across the gap between them.
MARKDOWN_BOUNDARY_EMPHASIS_PATTERN = re.compile(
    r"(?<![\w*_])(?P<delimiter>\*{1,3}|_{1,2})(?![*_])"
    r"(?P<body>\S(?:[^\n]*?\S)??)(?P=delimiter)(?![\w*_])"
)


def _protect_markdown_code(text: str, *, keep_delimiters: bool) -> tuple[str, list[str]]:
    protected_code: list[str] = []

    def protect_code(match: re.Match[str]) -> str:
        token = f"\x00markdown-code-{len(protected_code)}\x00"
        protected_code.append(match.group(0) if keep_delimiters else match.group("body"))
        return token

    text = MARKDOWN_FENCED_CODE_PATTERN.sub(protect_code, text)
    text = MARKDOWN_INLINE_CODE_PATTERN.sub(protect_code, text)
    return text, protected_code


def _restore_markdown_code(text: str, protected_code: list[str]) -> str:
    for index, code_body in enumerate(protected_code):
        text = text.replace(f"\x00markdown-code-{index}\x00", code_body)
    return text


def _protect_matched_emphasis(text: str) -> tuple[str, list[str]]:
    protected_emphasis: list[str] = []

    def protect_emphasis(match: re.Match[str]) -> str:
        token = f"\x00markdown-emphasis-{len(protected_emphasis)}\x00"
        protected_emphasis.append(match.group(0))
        return token

    text = MARKDOWN_BOUNDARY_EMPHASIS_PATTERN.sub(protect_emphasis, text)
    return text, protected_emphasis


def _restore_matched_emphasis(text: str, protected_emphasis: list[str]) -> str:
    for index, emphasis in enumerate(protected_emphasis):
        text = text.replace(f"\x00markdown-emphasis-{index}\x00", emphasis)
    return text


def _has_unclosed_markdown_fence(text: str) -> bool:
    opening_ticks: int | None = None
    for match in MARKDOWN_FENCE_LINE_PATTERN.finditer(text):
        ticks = len(match.group("ticks"))
        rest = match.group("rest")
        if opening_ticks is None:
            # Backticks later on the same line make this an inline code span,
            # such as the issue's ```code``` example, rather than a fence.
            if "`" not in rest:
                opening_ticks = ticks
        elif ticks >= opening_ticks and not rest.strip():
            opening_ticks = None
    return opening_ticks is not None


# NLTK's Punkt tokenizer only ends a sentence at ASCII ". ? !", so CJK, Arabic,
# Urdu and Devanagari replies would otherwise stay one sentence until the stream
# ends. Split again after those terminators, keeping closing quotes and brackets
# with the sentence they close.
_NON_LATIN_SENTENCE_END_PATTERN = re.compile(r"[。！？｡؟۔।॥]+[」』）”’\"')»]*")


def _split_after_non_latin_terminators(sentence: str) -> list[str]:
    # Complete Markdown code and emphasis are already masked. A delimiter left
    # here may open a span that is still streaming, so leave the sentence whole,
    # as Punkt alone would, rather than send half a span to TTS.
    if "`" in sentence or "*" in sentence:
        return [sentence]
    parts: list[str] = []
    start = 0
    for match in _NON_LATIN_SENTENCE_END_PATTERN.finditer(sentence):
        parts.append(sentence[start : match.end()].strip())
        start = match.end()
    if not parts:
        return [sentence]
    remainder = sentence[start:].strip()
    if remainder:
        parts.append(remainder)
    return parts


def _rejoin_split_ascii_terminators(text: str, sentences: list[str]) -> list[str]:
    """Reattach adjacent ASCII `?`/`!` runs that Punkt splits without intervening whitespace."""
    if len(sentences) < 2:
        return sentences
    merged: list[str] = []
    cursor = 0
    prev_end = -1
    for sentence in sentences:
        pos = text.find(sentence, cursor)
        if pos == -1:
            merged.append(sentence)
            prev_end = -1
            continue
        end = pos + len(sentence)
        cursor = end
        if merged and pos == prev_end and merged[-1][-1:] in ("?", "!") and sentence[:1] in ("?", "!"):
            split_at = 0
            while split_at < len(sentence) and sentence[split_at] in ("?", "!"):
                split_at += 1
            merged[-1] += sentence[:split_at]
            remainder = sentence[split_at:].lstrip()
            if remainder:
                merged.append(remainder)
        else:
            merged.append(sentence)
        prev_end = end
    return merged


def sent_tokenize_preserving_markdown_code(
    text: str,
    tokenizer: Callable[[str], list[str]],
) -> list[str]:
    """Tokenize prose without splitting complete Markdown constructs."""
    if _has_unclosed_markdown_fence(text):
        return [text]
    protected_text, protected_code = _protect_markdown_code(text, keep_delimiters=True)
    protected_text, protected_emphasis = _protect_matched_emphasis(protected_text)
    sentences = _rejoin_split_ascii_terminators(protected_text, tokenizer(protected_text))
    return [
        _restore_markdown_code(_restore_matched_emphasis(part, protected_emphasis), protected_code)
        for sentence in sentences
        for part in _split_after_non_latin_terminators(sentence)
    ]


def remove_markdown(text: str) -> str:
    """Strip common Markdown delimiters while preserving the enclosed text.

    Must run on complete text, not per-token deltas: a delimiter run can arrive
    split across two streaming chunks.
    """
    text, protected_code = _protect_markdown_code(text, keep_delimiters=False)
    text = MARKDOWN_HEADING_PATTERN.sub("", text)
    text = MARKDOWN_BULLET_PATTERN.sub("", text)
    text = MARKDOWN_BOUNDARY_EMPHASIS_PATTERN.sub(r"\g<body>", text)
    return _restore_markdown_code(text, protected_code)


# Variation selectors only choose a glyph (emoji/text style, ideograph variants) and
# are not spoken; dropping them also removes the U+FE0F left by emoji.
_VARIATION_SELECTORS = frozenset([*range(0xFE00, 0xFE10), *range(0xE0100, 0xE01F0)])
_JOINERS = "\u200c\u200d"


def remove_unspeechable(text: str) -> str:
    """Keep only speechable characters: letters, digits, punctuation, whitespace.
    support unicode characters (english, arabic, chinese, japanese, korean, etc.)

    Combining marks (Indic vowel signs and viramas, Thai tone marks, Arabic
    harakat, decomposed accents) and the zero-width joiners that Persian and
    Indic scripts use inside words are kept next to the letters they modify.
    Marks that belong to an emoji (variation selectors, keycap enclosures) are
    dropped with it.

    Use remove_unspeechable_delta for a stream split across chunks. Markdown stripping is
    intentionally not included here -- unlike character filtering, it needs
    complete text (see remove_markdown), so callers apply it separately once a
    full sentence exists.
    """
    return remove_unspeechable_delta(text, None)[0]


def remove_unspeechable_delta(text: str, previous: str | None) -> tuple[str, str | None]:
    """Carry the last kept source character, or an empty string if it was dropped."""
    text = text.translate(SMART_PUNCT_TRANSLATION)
    kept: list[str] = []
    for index, char in enumerate(text):
        keep = SPEECHABLE_PATTERN.match(char) is None
        if not keep and previous != "":
            if char in _JOINERS and previous is not None:
                keep = unicodedata.category(previous)[0] in "LM"
            elif char in _JOINERS:
                following = text[index + 1 : index + 2]
                # First in a delta: the previous character is not known. Streamed emoji
                # sequences arrive one code point per delta, so a ZWJ that ends a delta
                # is dropped; a ZWNJ is kept for Persian.
                keep = unicodedata.category(following)[0] in "LM" if following else char == "\u200c"
            else:
                keep = unicodedata.category(char) in ("Mn", "Mc") and ord(char) not in _VARIATION_SELECTORS
        if keep:
            kept.append(char)
        previous = char if keep else ""
    return "".join(kept), previous


def format_language_instruction(lang_name: str) -> str:
    """Build the opt-in language instruction for ``--enable_lang_prompt``."""
    return f"Please reply to my message in {lang_name}."


def language_name_for_prompt(language_code: Optional[str], *, enable: bool) -> Optional[str]:
    """Resolve the language name injected into the system prompt when enabled."""
    if not enable:
        return None
    _, lang_name = resolve_auto_language(language_code)
    return lang_name


def format_current_date(now: datetime) -> str:
    """Build the ``--llm_current_date`` line, e.g. 'Today is Wednesday, November 4, 2026.'"""
    return f"Today is {now:%A}, {now:%B} {now.day}, {now.year}."


def current_date_for_prompt(*, enable: bool, timezone: Optional[tzinfo] = None) -> Optional[str]:
    """Today's date line for the system prompt; call per request so it rolls over at midnight."""
    if not enable:
        return None
    return format_current_date(datetime.now(timezone))


def prompt_timezone(name: Optional[str]) -> Optional[ZoneInfo]:
    """Resolve ``--llm_timezone`` to a ``ZoneInfo``, or ``None`` for the server's local time."""
    if not name:
        return None
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        raise ValueError(
            f"Unknown --llm_timezone {name!r}: use an IANA name like 'America/New_York' (on Windows, install 'tzdata')"
        ) from None


def resolve_auto_language(language_code: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Strip the ``-auto`` suffix and resolve the human-readable language name.

    Returns ``(clean_code, language_name)``.  ``language_name`` is non-None
    when the code (with or without ``-auto``) maps to a known language.
    """
    if not language_code:
        return language_code, None
    if language_code.endswith("-auto"):
        language_code = language_code[:-5]
    if language_code not in WHISPER_LANGUAGE_TO_LLM_LANGUAGE:
        return language_code, None
    return language_code, WHISPER_LANGUAGE_TO_LLM_LANGUAGE.get(language_code)


def image_url_to_pil(image_url: str) -> Image.Image:
    """Convert an image URL or base64 data URI to a PIL Image.

    Accepts:
    - 'data:image/...;base64,<b64>' data URIs
    - 'https://...`` or ``http://...' URLs (fetched with a 10s timeout)
    """
    if image_url.startswith("data:"):
        _, b64_data = image_url.split(",", 1)
        return Image.open(io.BytesIO(base64.b64decode(b64_data)))
    resp = requests.get(image_url, timeout=10)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content))
