import importlib
import sys
import types
from contextlib import ExitStack
from unittest import mock

import pytest
from nltk import sent_tokenize

from speech_to_speech.LLM.utils import (
    WHISPER_LANGUAGE_TO_LLM_LANGUAGE,
    remove_markdown,
    remove_unspeechable,
    resolve_auto_language,
    sent_tokenize_preserving_markdown_code,
)


def test_remove_unspeechable_normalizes_smart_apostrophes() -> None:
    assert remove_unspeechable("I’ll reply if here’s the plan.") == "I'll reply if here's the plan."


def test_remove_unspeechable_keeps_text_and_drops_emoji() -> None:
    assert remove_unspeechable("Hello 👋 lobster 🦞") == "Hello  lobster "


def test_remove_unspeechable_keeps_chinese_punctuation() -> None:
    text = "你好，今天怎么样？很好！停顿；说明：一、二。"
    assert remove_unspeechable(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "नमस्ते दुनिया",  # Hindi: viramas and vowel signs
        "สวัสดีครับ",  # Thai
        "வணக்கம்",  # Tamil
        "বাংলা ভাষা",  # Bengali
        "مَرْحَبًا",  # Arabic with harakat
        "می\u200cخواهم",  # Persian: ZWNJ separates the prefix from the stem
        "cafe\u0301",  # decomposed accent
    ],
)
def test_remove_unspeechable_keeps_combining_marks_and_joiners(text: str) -> None:
    assert remove_unspeechable(text) == text


def test_remove_unspeechable_keeps_marks_that_start_a_streamed_delta() -> None:
    # Tokens can split between a base letter and its vowel sign.
    assert "".join(remove_unspeechable(delta) for delta in ["क", "्ष", "म", "ा"]) == "क्षमा"


@pytest.mark.parametrize(
    "text",
    [
        "അവന്\u200d പോയി",  # Malayalam legacy chillu: the ZWJ comes before a space
        "ശ്\u200dരീ",  # Malayalam: ZWJ between the virama and the next consonant (kept before too)
        "അവന്\u200d",  # the ZWJ ends the text
    ],
)
def test_remove_unspeechable_keeps_joiners_that_end_a_word_part(text: str) -> None:
    assert remove_unspeechable(text) == text


@pytest.mark.parametrize(
    "deltas",
    [
        ["ශ්\u200d", "රී"],
        ["ශ", "්\u200d", "රී"],
        ["ශ්", "\u200dරී"],
        ["ශ්\u200dරී"],
    ],
)
def test_remove_unspeechable_keeps_joiners_when_the_word_is_streamed(deltas: list[str]) -> None:
    assert "".join(remove_unspeechable(delta) for delta in deltas) == "ශ්\u200dරී"


def test_remove_unspeechable_drops_joiners_that_follow_spaces_and_punctuation() -> None:
    assert remove_unspeechable("a \u200d b.\u200d") == "a  b."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("☀\ufe0f", ""),
        ("❤\ufe0f", ""),
        ("1\ufe0f\u20e3", "1"),
        ("👨\u200d👩\u200d👧", ""),
        ("👍\U0001f3fd", ""),
    ],
)
def test_remove_unspeechable_still_drops_emoji_sequences(text: str, expected: str) -> None:
    assert remove_unspeechable(text) == expected


def test_remove_unspeechable_drops_emoji_joiners_streamed_one_per_delta() -> None:
    deltas = ["👨", "\u200d", "👩", "\u200d", "👧"]
    assert "".join(remove_unspeechable(delta) for delta in deltas) == ""


# --- language name coverage ---------------------------------------------------------------
#
# A language code with no entry in WHISPER_LANGUAGE_TO_LLM_LANGUAGE resolves to a `None`
# language name, and both LLM backends gate the prompt on it:
#
#     if lang_name and self.enable_lang_prompt:
#         active_chat.add_item(make_user_message(f"Please reply to my message in {lang_name}."))
#
# so `--enable_lang_prompt` silently emits nothing for that language. Parakeet TDT is the
# default STT and reports 25 languages, of which only 8 overlapped the original 12-entry map.

# Modules that declare a SUPPORTED_LANGUAGES list of codes they can report.
_STT_HANDLER_MODULES = [
    "speech_to_speech.STT.parakeet_tdt_handler",
    "speech_to_speech.STT.whisper_stt_handler",
    "speech_to_speech.STT.mlx_audio_whisper_handler",
    "speech_to_speech.STT.lightning_whisper_mlx_handler",
    "speech_to_speech.STT.faster_whisper_handler",
    "speech_to_speech.STT.qwen3_asr_handler",
    "speech_to_speech.STT.nemo_asr_handler",
]

# These have no optional top-level dependency, so a skip here means something is wrong
# rather than merely uninstalled.
_ALWAYS_IMPORTABLE = {
    "speech_to_speech.STT.parakeet_tdt_handler",
    "speech_to_speech.STT.whisper_stt_handler",
    "speech_to_speech.STT.mlx_audio_whisper_handler",
    "speech_to_speech.STT.qwen3_asr_handler",
    # Importable via the stub above, so a skip here would mean the stub stopped working.
    "speech_to_speech.STT.faster_whisper_handler",
    "speech_to_speech.STT.nemo_asr_handler",
}


# Optional third-party modules stubbed purely so a handler's SUPPORTED_LANGUAGES stays
# checkable on CI. The list is a plain literal, so no real dependency is needed to read it,
# and without this the faster-whisper check would silently skip everywhere.
_STUBBABLE_DEPENDENCIES = {
    "speech_to_speech.STT.faster_whisper_handler": ("faster_whisper", "WhisperModel"),
}


def _supported_languages(module_name):
    stub = _STUBBABLE_DEPENDENCIES.get(module_name)
    with ExitStack() as stack:
        if stub is not None and stub[0] not in sys.modules:
            package, attribute = stub
            module = types.ModuleType(package)
            setattr(module, attribute, object)
            stack.enter_context(mock.patch.dict(sys.modules, {package: module}))
            stack.callback(sys.modules.pop, module_name, None)
        try:
            handler_module = importlib.import_module(module_name)
        except ImportError:
            return None
        return list(handler_module.SUPPORTED_LANGUAGES)


@pytest.mark.parametrize("module_name", _STT_HANDLER_MODULES)
def test_every_stt_language_has_an_llm_language_name(module_name):
    """Any language a bundled STT backend can report must be nameable for the prompt."""
    languages = _supported_languages(module_name)
    if languages is None:
        if module_name in _ALWAYS_IMPORTABLE:
            pytest.fail(f"{module_name} should be importable without optional extras")
        pytest.skip(f"{module_name} requires an optional dependency")

    missing = sorted(code for code in languages if code not in WHISPER_LANGUAGE_TO_LLM_LANGUAGE)
    assert missing == [], (
        f"{module_name} can report {missing}, which have no entry in "
        f"WHISPER_LANGUAGE_TO_LLM_LANGUAGE, so --enable_lang_prompt would emit no "
        f"instruction for them"
    )


def test_language_names_are_lowercase_and_non_empty():
    """The name is interpolated mid-sentence, so it must read as lowercase prose."""
    for code, name in WHISPER_LANGUAGE_TO_LLM_LANGUAGE.items():
        assert name and name == name.lower(), f"{code} -> {name!r}"
        # Multi-word names such as "haitian creole" are fine; punctuation is not.
        assert name.replace(" ", "").isalpha(), f"{code} -> {name!r}"
        assert name == name.strip(), f"{code} -> {name!r}"


def test_whisper_language_coverage_is_complete():
    """Whisper reports 100 languages; a missing name silently drops the prompt."""
    # Other backends add codes Whisper lacks (Qwen3-ASR reports Filipino as "fil"), hence at least.
    assert len(WHISPER_LANGUAGE_TO_LLM_LANGUAGE) >= 100
    # Spot-check languages that only Whisper-family backends can report.
    for code in ("ar", "tr", "he", "th", "yue", "haw"):
        assert code in WHISPER_LANGUAGE_TO_LLM_LANGUAGE


# --- resolve_auto_language ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("sv", ("sv", "swedish")),
        ("sv-auto", ("sv", "swedish")),
        ("ru-auto", ("ru", "russian")),
        ("no-auto", ("no", "norwegian")),
        ("lt", ("lt", "lithuanian")),
        ("en-auto", ("en", "english")),
    ],
)
def test_resolve_auto_language_names_parakeet_languages(code, expected):
    assert resolve_auto_language(code) == expected


@pytest.mark.parametrize("code", [None, ""])
def test_resolve_auto_language_passes_through_empty_codes(code):
    assert resolve_auto_language(code) == (code, None)


def test_resolve_auto_language_returns_no_name_for_unknown_code():
    """Unknown codes still round-trip the code, they just cannot be named."""
    assert resolve_auto_language("xx-auto") == ("xx", None)


def test_markdown_for_speech():
    for text, expected in [
        ("**bold** and *italic* text", "bold and italic text"),
        ("__bold__ and _italic_ text", "bold and italic text"),
        ("You got grade *A* or *B* today", "You got grade A or B today"),
        ("*a* and *b*", "a and b"),
        ("_a_ and _b_", "a and b"),
        ("**A** and **B**", "A and B"),
        ("*a* *b* *c*", "a b c"),
        ("* first\n* second\n* third", "first\nsecond\nthird"),
        ("- one\n- two", "one\ntwo"),
        ("# Title\nsome text", "Title\nsome text"),
        ("### Subheading", "Subheading"),
        ("**bold with `code`**", "bold with code"),
        ("`inline`", "inline"),
        ("Use `*args` and `**kwargs`.", "Use *args and **kwargs."),
        ("Match `*.py` files.", "Match *.py files."),
        ("```python\n*args = values\n# keep_this\n**literal**\n```", "*args = values\n# keep_this\n**literal**\n"),
        ("```python\nname = 'Alice'\n```", "name = 'Alice'\n"),
        ("```\ncode\n```", "code\n"),
        ("```code```", "code"),
    ]:
        assert remove_markdown(text) == expected


def test_markdown_preserves_literal_text():
    for text in [
        "function_call_output",
        "#include <stdio.h>",
        "2 * 3 * 4",
        "2*3 = 6",
        "x*y",
        "5**2 = 25",
        "2*3 + 4*5",
        "5**2 + 3**4",
        "x*y and a*b",
        "x*y*z",
        "x**y**z",
        "力*質量*時間",
        "скорость*время*путь",
        "α*β*γ",
        "a*β*c",
        "*args",
        "**kwargs",
        "_private",
        "file*.txt",
        "Price is $5* tax.",
        "force*mass*time",
        "`unclosed",
        "Do you mean snake case**?",
    ]:
        assert remove_markdown(text) == text


def test_remove_markdown_is_streaming_safe_across_split_deltas() -> None:
    """remove_markdown must be applied to complete text, not per-delta: a
    delimiter pair split across two deltas (*ita / lic*) has nothing to match
    on its own, so callers accumulate first and strip once, as tested here."""
    deltas = ["*ita", "lic* is a word."]
    accumulated = "".join(deltas)
    assert remove_markdown(accumulated) == "italic is a word."


def test_sentence_tokenization_preserves_complete_emphasis_pairs() -> None:
    assert sent_tokenize_preserving_markdown_code("**Let me check.**", sent_tokenize) == ["**Let me check.**"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("你好。我很好。今天天气很好。", ["你好。", "我很好。", "今天天气很好。"]),
        ("你好！我很好？谢谢。", ["你好！", "我很好？", "谢谢。"]),
        ("こんにちは。元気ですか？はい。", ["こんにちは。", "元気ですか？", "はい。"]),
        ("本当ですか！？すごいですね。", ["本当ですか！？", "すごいですね。"]),
        ("नमन। आप कैसे हैं? मैं ठीक हूँ।", ["नमन।", "आप कैसे हैं?", "मैं ठीक हूँ।"]),
        ("مرحبا؟ كيف حالك؟ أنا بخير.", ["مرحبا؟", "كيف حالك؟", "أنا بخير."]),
        ("میں ٹھیک ہوں۔ آپ کیسے ہیں؟ شکریہ۔", ["میں ٹھیک ہوں۔", "آپ کیسے ہیں؟", "شکریہ۔"]),
        ("قال: «هل الموعد غداً؟» نعم، بالتأكيد.", ["قال: «هل الموعد غداً؟»", "نعم، بالتأكيد."]),
        ("Hello. How are you? 你好。再见。", ["Hello.", "How are you?", "你好。", "再见。"]),
        # Closing quotes and brackets stay with the sentence they close.
        ('他说："今天很好。"然后走了。', ['他说："今天很好。"', "然后走了。"]),
        ("他说：「你好。」然后走了。", ["他说：「你好。」", "然后走了。"]),
        ("你好。(see note) 再见。", ["你好。", "(see note) 再见。"]),
        ("(unclosed note 你好。再见。", ["(unclosed note 你好。", "再见。"]),
        ("（注：これは例です。）次に進みます。", ["（注：これは例です。）", "次に進みます。"]),
        ("他说：“今天很好。”然后走了。", ["他说：“今天很好。”", "然后走了。"]),
        ("こんにちは。今日はいい天気ですね。", ["こんにちは。", "今日はいい天気ですね。"]),
    ],
)
def test_sentence_tokenization_splits_after_non_latin_terminators(text: str, expected: list[str]) -> None:
    assert sent_tokenize_preserving_markdown_code(text, sent_tokenize) == expected


def test_sentence_tokenization_keeps_unfinished_cjk_sentence_as_remainder() -> None:
    assert sent_tokenize_preserving_markdown_code("你好。我很", sent_tokenize) == ["你好。", "我很"]


def test_sentence_tokenization_does_not_split_markdown_code_on_cjk_terminators() -> None:
    text = "运行 `print('a。b')` 即可。然后重启。"
    assert sent_tokenize_preserving_markdown_code(text, sent_tokenize) == ["运行 `print('a。b')` 即可。", "然后重启。"]


@pytest.mark.parametrize(
    "text",
    [
        "你好。运行 `print('a。b",
        "你好。运行 ``print('a。b')`",
        "你好。**重要。",
        "你好。**重要。**です。然后",
    ],
)
def test_sentence_tokenization_leaves_unmatched_markdown_to_punkt(text: str) -> None:
    """A leftover delimiter may open a span that is still streaming, so the sentence
    stays whole, exactly as it did before the non-Latin pass existed."""
    assert sent_tokenize_preserving_markdown_code(text, sent_tokenize) == [text]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("**Heads up. The store", ["**Heads up. The store"]),
        ("Sure! **Heads up. The store closes at nine.*", ["Sure!", "**Heads up. The store closes at nine.*"]),
        ("Hi. Please *wait. Do", ["Hi.", "Please *wait. Do"]),
        ("Hi. Type `stop now. Then", ["Hi.", "Type `stop now. Then"]),
        ("Hi. **One *two*. Three", ["Hi.", "**One *two*. Three"]),
        # Emphasis cannot cross a newline, so the first line is final.
        ("*Terms apply. Ask us.\nBye. See", ["*Terms apply.", "Ask us.", "Bye.", "See"]),
        # Not opening delimiters.
        ("5 * 3 is 15. Next", ["5 * 3 is 15.", "Next"]),
        ("Use 5**2. Next", ["Use 5**2.", "Next"]),
    ],
)
def test_sentence_tokenization_keeps_an_open_markdown_span_whole(text: str, expected: list[str]) -> None:
    assert sent_tokenize_preserving_markdown_code(text, sent_tokenize) == expected


@pytest.mark.parametrize(
    "text",
    [
        "كيف حالك؟",
        "مرحبا، كيف حالك؛ هل تريد المتابعة؟",
        "الجرعة ٣٫٥ ملغ بنسبة ١٢٫٥٪ لعدد ١٠٬٥٠٠ عينة.",
        "قال: «نعم، هذا صحيح».",
        "میں ٹھیک ہوں۔ شکریہ۔",
        "नमन।",
        "॥",
        "ｺﾝﾆﾁﾊ｡",
    ],
)
def test_remove_unspeechable_keeps_arabic_devanagari_and_halfwidth_terminators(text: str) -> None:
    assert remove_unspeechable(text) == text


@pytest.mark.parametrize("text", ["  Hello there. How are you?", "He said (hello. Then left. Bye.", "Wow!😊 Next."])
def test_sentence_tokenization_is_unchanged_for_latin_text(text: str) -> None:
    assert sent_tokenize_preserving_markdown_code(text, sent_tokenize) == sent_tokenize(text)
