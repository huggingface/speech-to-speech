"""Tests that the faster-whisper STT handler reports the spoken language.

`process()` unpacked `segments, info = self.model.transcribe(...)` and then never used
`info`, yielding `Transcription` without a `language_code`. The field defaults to `None`, and
`resolve_auto_language(None)` returns `(None, None)`, so the LLM backends' language prompt

    if lang_name and self.enable_lang_prompt:

could never fire with this backend, and TTS handlers that switch voice per turn never saw a
language. faster-whisper detects the language and exposes it on `info.language`.

The reported language is always `info.language`, never the request: faster-whisper does not
always honour a requested language. An English-only checkpoint (`tiny.en`, the default)
overrides any request to `en`, so reporting the request would drive the LLM and TTS in a
language the audio was never transcribed in.

`faster_whisper` is an optional extra, so it is stubbed and these tests run anywhere.
"""

from __future__ import annotations

import importlib
import sys
import types
from queue import Queue

import numpy as np
import pytest
from openai.types.realtime import RealtimeSessionCreateRequest

from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
from speech_to_speech.api.openai_realtime.service import RealtimeService
from speech_to_speech.LLM.utils import resolve_auto_language
from speech_to_speech.pipeline.events import SpeechStartedEvent, SpeechStoppedEvent
from speech_to_speech.pipeline.messages import Transcription, VADAudio
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.STT.transcription_notifier import TranscriptionNotifier


class FakeInfo:
    def __init__(self, language=None, language_probability=None):
        if language is not None:
            self.language = language
        if language_probability is not None:
            self.language_probability = language_probability


class FakeSegment:
    def __init__(self, text, start=0.0, end=1.0):
        self.text = text
        self.start = start
        self.end = end


class FakeWhisperModel:
    """Stand-in for faster_whisper.WhisperModel; records transcribe() kwargs."""

    def __init__(self, model_name, device=None, compute_type=None):
        self.calls: list[dict] = []
        self.segments = [FakeSegment(" Hello there.")]
        self.info = FakeInfo(language="en", language_probability=0.99)

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return iter(self.segments), self.info


@pytest.fixture
def handler_module(monkeypatch):
    """Import the handler with its optional dependency stubbed out."""
    fake_pkg = types.ModuleType("faster_whisper")
    fake_pkg.WhisperModel = FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_pkg)
    monkeypatch.delitem(sys.modules, "speech_to_speech.STT.faster_whisper_handler", raising=False)

    module = importlib.import_module("speech_to_speech.STT.faster_whisper_handler")

    yield module

    sys.modules.pop("speech_to_speech.STT.faster_whisper_handler", None)


def make_handler(handler_module, *, language="en", segments=None, info=None):
    handler = object.__new__(handler_module.FasterWhisperSTTHandler)
    gen_kwargs = {"return_timestamps": False}
    if language is not ...:
        gen_kwargs["language"] = language
    handler.setup(model_name="tiny", gen_kwargs=gen_kwargs)
    if segments is not None:
        handler.model.segments = segments
    if info is not None:
        handler.model.info = info
    return handler


def vad_audio():
    return VADAudio(audio=np.zeros(16000, dtype=np.float32), turn_id="turn_1", turn_revision=1)


def run(handler):
    return list(handler.process(vad_audio()))


# --- the reported language must be the one actually used ----------------------------------


@pytest.mark.parametrize("detected", ["de", "en", "fr"])
def test_pinned_request_reports_actual_decoded_language(handler_module, detected):
    handler = make_handler(handler_module, language="de", info=FakeInfo(language=detected))

    outputs = run(handler)

    assert len(outputs) == 1
    assert isinstance(outputs[0], Transcription)
    assert outputs[0].text == "Hello there."
    assert outputs[0].turn_id == "turn_1"
    assert outputs[0].turn_revision == 1
    assert outputs[0].language_code == detected
    assert handler.model.calls[0]["language"] == "de"


@pytest.mark.parametrize("selected,reported", [("es", "es"), ("auto", "es-auto")])
def test_session_selection_overrides_setup_language(handler_module, selected, reported):
    handler = make_handler(handler_module, language="en", info=FakeInfo(language="es"))
    audio = vad_audio()
    audio.runtime_config = RuntimeConfig(
        session=RealtimeSessionCreateRequest(
            type="realtime",
            audio={"input": {"transcription": {"language": selected}}},
        )
    )
    (output,) = handler.process(audio)
    sent = handler.model.calls[0]
    if selected == "auto":
        assert "language" not in sent
    else:
        assert sent["language"] == selected
    assert output.language_code == reported
    assert handler.start_language == "en"


def test_detected_language_is_reported_with_the_auto_suffix(handler_module):
    handler = make_handler(
        handler_module,
        language="auto",
        info=FakeInfo(language="sv", language_probability=0.91),
    )

    assert run(handler)[0].language_code == "sv-auto"


def test_reported_language_resolves_to_an_llm_language_name(handler_module):
    """The whole point: the LLM language prompt can now actually fire."""
    handler = make_handler(handler_module, language="auto", info=FakeInfo(language="de"))

    assert resolve_auto_language(run(handler)[0].language_code) == ("de", "german")


@pytest.mark.parametrize("code", ["ar", "tr", "he", "th", "yue"])
def test_languages_outside_the_original_map_now_resolve(handler_module, code):
    """faster-whisper reports ~100 languages; the name map has to cover them."""
    handler = make_handler(handler_module, language="auto", info=FakeInfo(language=code))

    resolved_code, name = resolve_auto_language(run(handler)[0].language_code)

    assert resolved_code == code
    assert name, f"{code} has no LLM language name, so no prompt would be emitted"


# --- setup must not consume the caller's configuration ------------------------------------


@pytest.mark.parametrize("language,timestamps", [("auto", False), ("de", True)])
def test_setup_preserves_callers_generation_options(handler_module, language, timestamps):
    kwargs = {"return_timestamps": timestamps, "language": language}
    original = kwargs.copy()
    handler = object.__new__(handler_module.FasterWhisperSTTHandler)
    handler.setup(model_name="tiny", gen_kwargs=kwargs)
    assert kwargs == original


# --- "auto" must not reach transcribe() ---------------------------------------------------


@pytest.mark.parametrize("value", ["auto", "AUTO", " auto ", ..., None])
def test_auto_language_is_omitted_and_detection_reported(handler_module, value):
    handler = make_handler(handler_module, language=value, info=FakeInfo(language="fr"))
    assert handler.start_language is None
    assert "language" not in handler.gen_kwargs
    assert run(handler)[0].language_code == "fr-auto"
    assert "language" not in handler.model.calls[0]


def test_invalid_language_is_passed_through_rather_than_silently_auto(handler_module):
    """An unrecognised value must reach faster-whisper so it fails loudly."""
    handler = make_handler(handler_module, language="not-a-language", info=FakeInfo(language="en"))

    assert handler.start_language == "not-a-language"
    run(handler)
    assert handler.model.calls[0]["language"] == "not-a-language"


# --- degenerate detection output ----------------------------------------------------------


@pytest.mark.parametrize(
    "requested,info,expected",
    [
        ("de", FakeInfo(), "de"),
        ("auto", FakeInfo(), None),
        ("de", FakeInfo(language=""), "de"),
    ],
)
def test_missing_detection_falls_back_to_request(handler_module, requested, info, expected):
    handler = make_handler(handler_module, language=requested, info=info)
    assert run(handler)[0].language_code == expected


@pytest.mark.parametrize("segments", [[], [FakeSegment("   ")]], ids=["no-segments", "blank-segment"])
def test_empty_transcription_yields_only_an_empty_final(handler_module, segments):
    handler = make_handler(handler_module, segments=segments)
    progressive = vad_audio()
    progressive.mode = "progressive"

    assert list(handler.process(progressive)) == []
    [final] = run(handler)
    assert isinstance(final, Transcription)
    assert (final.text, final.turn_id, final.turn_revision) == ("", "turn_1", 1)


def test_empty_transcription_closes_the_realtime_input_item(handler_module):
    """A cough must not leave the client waiting for the end of the user's turn."""
    tracker = SpeculativeTurnTracker()
    prompts: Queue = Queue()
    service = RealtimeService(text_prompt_queue=prompts, speculative_turns=tracker)
    conn_id = service.register()
    pipeline_events: Queue = Queue()
    notifier = object.__new__(TranscriptionNotifier)
    notifier.setup(text_output_queue=pipeline_events)
    handler = make_handler(handler_module, segments=[])

    turn_id, revision = tracker.start_turn()
    turn = {"turn_id": turn_id, "turn_revision": revision}
    pipeline_events.put(SpeechStartedEvent(**turn))
    pipeline_events.put(SpeechStoppedEvent(duration_s=1.0, audio_end_ms=1000, **turn))
    for output in handler.process(VADAudio(audio=np.zeros(16000, dtype=np.float32), **turn)):
        list(notifier.process(output))
    sent = []
    while not pipeline_events.empty():
        sent.extend(service.dispatch_pipeline_event(conn_id, pipeline_events.get_nowait()))

    assert [event.type for event in sent] == [
        "input_audio_buffer.speech_started",
        "input_audio_buffer.speech_stopped",
        "input_audio_buffer.committed",
        "conversation.item.created",
        "conversation.item.input_audio_transcription.completed",
    ]
    assert sent[-1].transcript == ""
    assert prompts.empty()  # Nothing was said, so nothing is answered.
    service.unregister(conn_id)


def test_segment_text_is_joined_and_stripped(handler_module):
    handler = make_handler(
        handler_module,
        language="en",
        segments=[FakeSegment(" Hello"), FakeSegment(" there.")],
    )

    assert run(handler)[0].text == "Hello  there."


def test_timing_logs_only_final_transcriptions(handler_module):
    handler = make_handler(handler_module)
    handler._last_time = 0.01

    final = run(handler)
    audio = vad_audio()
    audio.mode = "progressive"
    partial = list(handler.process(audio))

    assert handler.should_log_timing(final[0])
    assert not handler.should_log_timing(partial[0])
