"""Stabilization of cumulative STT hypotheses into append-only deltas.

Whitespace-delimited languages confirm words; scripts without word
separators (Chinese, Japanese, Thai, ...) fall back to a character-level
confirmed prefix. Both paths hold back their speculative edge and withhold
deltas that would contradict text already sent.
"""

from speech_to_speech.api.openai_realtime.handlers.conversation import (
    _next_transcription_delta,
    _stable_transcript_chars,
)
from speech_to_speech.api.openai_realtime.input_state import InputItemState
from speech_to_speech.pipeline.events import PartialTranscriptionEvent


class TestStableTranscriptChars:
    def test_extends_previous_hypothesis(self):
        assert _stable_transcript_chars("今天", "今天天气") == "今"

    def test_holds_back_last_matching_character(self):
        assert _stable_transcript_chars("今天天气", "今天天气不错") == "今天天"

    def test_truncates_on_revision(self):
        assert _stable_transcript_chars("今天天气", "今天气不好") == "今"

    def test_full_previous_shorter_current(self):
        assert _stable_transcript_chars("今天天气不错", "今天天气") == "今天天"

    def test_case_insensitive(self):
        assert _stable_transcript_chars("ABC", "abcdef") == "ab"


class TestNextTranscriptionDeltaWordPath:
    def test_emits_first_confirmed_word(self):
        # "hello" alone is the speculative edge and stays held back; a second
        # matching word confirms it.
        assert _next_transcription_delta("hello world", "hello world today", "") == "hello"

    def test_prepends_space_between_words(self):
        assert (
            _next_transcription_delta("hello world today", "hello world today is", "hello")
            == " world"
        )

    def test_single_word_hypothesis_emits_nothing(self):
        assert _next_transcription_delta("hello", "hello world today", "") is None

    def test_withholds_when_emitted_word_was_revised(self):
        # "hello" was sent as a confirmed word, the hypothesis no longer
        # starts with it: nothing may contradict the wire.
        assert _next_transcription_delta("hello there", "hello?", "hello") is None

    def test_word_path_owns_multitoken_text_with_nothing_new(self):
        # Two tokens on both sides, nothing new confirmed yet: no character
        # fallback for whitespace-delimited languages.
        assert _next_transcription_delta("hello wor", "hello world", "") is None


class TestNextTranscriptionDeltaCharPath:
    def test_streams_chinese_character_deltas(self):
        deltas = []
        prefix = ""
        previous = ""
        for hypothesis in ("今天", "今天天气", "今天天气不错"):
            delta = _next_transcription_delta(previous, hypothesis, prefix)
            if previous and delta:
                deltas.append(delta)
                prefix += delta
            previous = hypothesis
        assert deltas == ["今", "天天"]
        assert prefix == "今天天"

    def test_streams_japanese_character_deltas(self):
        assert _next_transcription_delta("こんにちは", "こんにちは世界", "") == "こんにち"

    def test_withholds_when_emitted_characters_were_revised(self):
        # "今天天" reached the wire, the hypothesis revised away from it.
        assert _next_transcription_delta("今天气不好", "今天气不好啊", "今天天") is None

    def test_no_delta_when_nothing_new_is_confirmed(self):
        # The last matching character is always held back.
        assert _next_transcription_delta("今天天", "今天天四", "今天天") is None


class TestPartialTranscriptionHandler:
    def _input_item(self, service, conn_id):
        st = service._state(conn_id)
        item_id = "item_transcription_test"
        st.current_input_item_id = item_id
        st.input_items[item_id] = InputItemState()
        return item_id

    def _deltas(self, service, conn_id, text):
        events = service.conversation.on_partial_transcription(
            conn_id, PartialTranscriptionEvent(delta=text)
        )
        return [
            event.delta
            for event in events
            if event.type == "conversation.item.input_audio_transcription.delta"
        ]

    def test_chinese_hypotheses_stream_character_deltas(self, service, conn_id):
        self._input_item(service, conn_id)
        # The first hypothesis has nothing to be confirmed against.
        assert self._deltas(service, conn_id, "今天") == []
        assert self._deltas(service, conn_id, "今天天气") == ["今"]
        assert self._deltas(service, conn_id, "今天天气不错") == ["天天"]

        st = service._state(conn_id)
        item = st.input_items["item_transcription_test"]
        assert item.transcript_prefix == "今天天"
        assert item.latest_transcript == "今天天气不错"

    def test_english_hypotheses_stream_word_deltas(self, service, conn_id):
        self._input_item(service, conn_id)
        assert self._deltas(service, conn_id, "hello") == []
        assert self._deltas(service, conn_id, "hello world") == []
        assert self._deltas(service, conn_id, "hello world today") == ["hello"]
        assert self._deltas(service, conn_id, "hello world today is") == [" world"]

    def test_repeated_hypothesis_is_ignored(self, service, conn_id):
        self._input_item(service, conn_id)
        self._deltas(service, conn_id, "今天")
        assert self._deltas(service, conn_id, "今天") == []

    def test_revised_prefix_is_withheld(self, service, conn_id):
        self._input_item(service, conn_id)
        assert self._deltas(service, conn_id, "今天") == []
        assert self._deltas(service, conn_id, "今天天气") == ["今"]
        assert self._deltas(service, conn_id, "今天天气不") == ["天天"]
        # The revision drops characters that already reached the wire.
        assert self._deltas(service, conn_id, "今天气不好") == []
        item = service._state(conn_id).input_items["item_transcription_test"]
        assert item.transcript_prefix == "今天天"

    def test_unknown_item_is_ignored(self, service, conn_id):
        assert self._deltas(service, conn_id, "今天") == []
