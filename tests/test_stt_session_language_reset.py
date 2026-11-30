"""A finished conversation's detected language must not reach the next client."""

import pytest

from speech_to_speech.STT.base_stt_handler import BaseSTTHandler
from speech_to_speech.STT.parakeet_tdt_handler import ParakeetTDTSTTHandler
from speech_to_speech.STT.qwen3_asr_handler import Qwen3ASRSTTHandler


@pytest.mark.parametrize("configured,expected", [(None, None), ("auto", None), ("de", "de")])
def test_session_end_restores_configured_language_and_clears_revisions(configured, expected):
    handler = object.__new__(BaseSTTHandler)
    handler.start_language = configured
    handler.last_language = "fr"
    handler._completed_final_revision_keys = {"turn_1:0": None}

    handler.on_session_end()

    assert handler.last_language == expected
    assert handler._completed_final_revision_keys == {}


@pytest.mark.parametrize("configured", [None, "auto", "de"])
def test_parakeet_discards_detected_language_even_when_configured(configured):
    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.start_language = configured
    handler.last_language = "fr"
    handler.enable_live_transcription = False

    handler.on_session_end()

    assert handler.last_language is None


@pytest.mark.parametrize("language", ["de", "German", " DE "])
def test_qwen3_records_the_configured_language(language):
    """The base reset restores `start_language`, so a handler has to set it for a fixed
    language to survive the session."""
    handler = object.__new__(Qwen3ASRSTTHandler)

    handler.configure_language(language)

    assert handler.start_language == "de"
    assert handler.forced_language == "de"

    handler.last_language = "fr"
    handler.on_session_end()
    assert handler.last_language == "de"


def test_qwen3_auto_does_not_survive_as_a_code():
    handler = object.__new__(Qwen3ASRSTTHandler)
    handler.configure_language("auto")
    handler.last_language = "de"

    handler.on_session_end()

    assert handler.last_language is None
    # Would otherwise be reported as "auto-auto".
    assert handler._final_language_code(None) == "en-auto"


def test_session_reset_without_language_configuration():
    handler = object.__new__(BaseSTTHandler)
    handler.on_session_end()
    assert handler.last_language is None


def test_reset_session_language_is_callable_on_its_own():
    handler = object.__new__(BaseSTTHandler)
    handler.start_language = "fr"
    handler.last_language = "ja"
    handler.reset_session_language()
    assert handler.last_language == "fr"
