import io
import logging
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from openai.types.realtime.session_update_event import SessionUpdateEvent
from rich.text import Text

from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
from speech_to_speech.pipeline.messages import PartialTranscription, Transcription, VADAudio
from speech_to_speech.STT import parakeet_tdt_handler
from speech_to_speech.STT.parakeet_tdt_handler import ParakeetTDTSTTHandler
from speech_to_speech.STT.smart_progressive_streaming import SmartProgressiveStreamingHandler


def test_show_progressive_transcription_returns_combined_text(monkeypatch):
    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.streaming_handler = SimpleNamespace(
        transcribe_incremental=lambda audio: SimpleNamespace(
            fixed_text="I just wanted",
            active_text="to check in",
        )
    )
    monkeypatch.setattr(parakeet_tdt_handler.console, "print", lambda *args, **kwargs: None)

    result = handler._show_progressive_transcription(np.zeros(16000, dtype=np.float32))

    assert result == "I just wanted to check in"


def test_live_transcription_clears_terminal_line_before_each_update(monkeypatch):
    calls = []

    class FakeConsole:
        is_terminal = True
        width = 80

        def __init__(self):
            self.file = io.StringIO()

        def print(self, *args, **kwargs):
            calls.append((args, kwargs))

    handler = object.__new__(ParakeetTDTSTTHandler)
    handler._live_transcription_active = False
    fake_console = FakeConsole()
    monkeypatch.setattr(parakeet_tdt_handler, "console", fake_console)

    handler._print_live_transcription(Text("Live: first"), "first")
    handler._print_live_transcription(Text("Live: second"), "second")
    handler._clear_live_transcription_line()

    assert [args[0].plain for args, _ in calls] == ["Live: first", "Live: second"]
    assert [kwargs for _, kwargs in calls] == [{"end": ""}, {"end": ""}]
    assert fake_console.file.getvalue() == "\r\x1b[2K\r\r\x1b[2K\r\r\x1b[2K"
    assert handler._live_transcription_active is False


def test_live_transcription_truncates_terminal_updates(monkeypatch):
    calls = []

    class FakeConsole:
        is_terminal = True
        width = 14

        def __init__(self):
            self.file = io.StringIO()

        def print(self, *args, **kwargs):
            calls.append((args, kwargs))

    handler = object.__new__(ParakeetTDTSTTHandler)
    handler._live_transcription_active = False
    monkeypatch.setattr(parakeet_tdt_handler, "console", FakeConsole())

    handler._print_live_transcription(Text("Live: abcdefghijklmnopqrstuvwxyz"), "abcdefghijklmnopqrstuvwxyz")

    printed_text = calls[0][0][0]
    assert printed_text.plain == "Live: abcdef\u2026"
    assert len(printed_text.plain) == 13


def test_live_transcription_uses_lines_for_non_terminal_logs(monkeypatch):
    calls = []

    class FakeConsole:
        is_terminal = False

        def print(self, *args, **kwargs):
            calls.append((args, kwargs))

    handler = object.__new__(ParakeetTDTSTTHandler)
    handler._live_transcription_active = False
    monkeypatch.setattr(parakeet_tdt_handler, "console", FakeConsole())

    handler._print_live_transcription(Text("Live: first"), "first")

    assert calls == [((Text("Live: first"),), {})]
    assert handler._live_transcription_active is False


def test_process_yields_partial_tagged_tuple(monkeypatch):
    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.enable_live_transcription = True
    handler.processing_final = False

    handler._compute_lock_context = lambda *args, **kwargs: nullcontext(True)
    handler._show_progressive_transcription = lambda audio: "partial text"
    monkeypatch.setattr(parakeet_tdt_handler.console, "print", lambda *args, **kwargs: None)

    result = list(handler.process(VADAudio(audio=np.zeros(16000, dtype=np.float32), mode="progressive")))

    assert len(result) == 1
    assert isinstance(result[0], PartialTranscription)
    assert result[0].text == "partial text"


def test_progressive_update_skips_busy_mlx_lock_without_warning(caplog):
    from concurrent.futures import ThreadPoolExecutor

    from speech_to_speech.utils import mlx_lock

    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.enable_live_transcription = True
    handler.processing_final = False
    handler.backend = "mlx"
    handler._show_progressive_transcription = lambda audio: pytest.fail("progressive STT ran without the lock")

    def transcribe():
        result = list(handler.process(VADAudio(audio=np.zeros(16000, dtype=np.float32), mode="progressive")))
        with mlx_lock.MLXLockContext(handler_name="ParakeetSTT-Final", timeout=0.01) as acquired:
            assert not acquired
        return result

    with ThreadPoolExecutor(1) as worker, mlx_lock.MLXLockContext(), caplog.at_level(logging.DEBUG):
        result = worker.submit(transcribe).result(2)

    assert result == []
    assert "ParakeetSTT-Progressive: Failed to acquire MLX lock" in caplog.text
    # Callers that cannot skip their work still report a busy lock as a warning.
    assert [record.getMessage().split(":")[0] for record in caplog.records if record.levelno >= logging.WARNING] == [
        "ParakeetSTT-Final"
    ]


def test_process_yields_final_transcript(monkeypatch):
    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.enable_live_transcription = False
    handler.backend = "nano_parakeet"
    handler.last_language = "en"
    handler.start_language = None

    handler._compute_lock_context = lambda *args, **kwargs: nullcontext(True)
    handler._process_nano_parakeet = lambda audio_input: "I am here."
    handler._detect_language_from_text = lambda text: "en"
    monkeypatch.setattr(parakeet_tdt_handler.console, "print", lambda *args, **kwargs: None)

    result = list(handler.process(VADAudio(audio=np.zeros(16000, dtype=np.float32))))

    assert len(result) == 1
    assert isinstance(result[0], Transcription)
    assert result[0].text == "I am here."
    assert result[0].language_code == "en-auto"


@pytest.mark.parametrize("backend", ["nano_parakeet", "mlx"])
@pytest.mark.parametrize("detected_language", ["en", None])
def test_configured_language_does_not_relabel_decoded_text(monkeypatch, backend, detected_language):
    calls = []
    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.enable_live_transcription = False
    handler.backend = backend
    handler.streaming_handler = None
    handler.start_language = "es"
    handler.last_language = "es"
    handler._detect_language_from_text = lambda text: detected_language

    handler._compute_lock_context = lambda *args, **kwargs: nullcontext(True)
    text = "This is a complete English sentence."
    if backend == "nano_parakeet":

        def transcribe(audio):
            calls.append(("transcribe", audio))
            return text

        handler.model = SimpleNamespace(transcribe=transcribe)
    else:
        fake_mx = SimpleNamespace(array=lambda audio, dtype: audio, float32="float32")
        monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=fake_mx))
        monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

        def decode_chunk(audio, verbose=False):
            calls.append(("decode_chunk", audio, verbose))
            return SimpleNamespace(text=text)

        handler.model = SimpleNamespace(decode_chunk=decode_chunk)
    monkeypatch.setattr(parakeet_tdt_handler.console, "print", lambda *args, **kwargs: None)

    result = list(handler.process(VADAudio(audio=np.zeros(16000, dtype=np.float32), mode="final")))

    assert len(calls) == 1
    assert calls[0][0] == ("transcribe" if backend == "nano_parakeet" else "decode_chunk")
    assert result[0].text == text
    assert result[0].language_code == (f"{detected_language}-auto" if detected_language else None)


def test_mlx_live_final_detects_combined_text_without_using_configured_language(monkeypatch):
    calls = []
    fake_mx = SimpleNamespace(array=lambda audio, dtype: audio, float32="float32")
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.backend = "mlx"
    handler.enable_live_transcription = True
    handler.processing_final = False
    handler._live_turn_key = ("turn_1", 0)
    handler.start_language = "es"
    handler.last_language = None
    handler.streaming_handler = SimpleNamespace(fixed_sentences=["This is"], fixed_end_time=0.5, reset=lambda: None)
    handler._detect_language_from_text = lambda text: "en"

    handler._compute_lock_context = lambda *args, **kwargs: nullcontext(True)

    def decode_chunk(audio, verbose=False):
        calls.append((len(audio), verbose))
        return SimpleNamespace(text="a complete English sentence.")

    handler.model = SimpleNamespace(decode_chunk=decode_chunk)
    monkeypatch.setattr(parakeet_tdt_handler.console, "print", lambda *args, **kwargs: None)

    result = list(
        handler.process(
            VADAudio(audio=np.zeros(16000, dtype=np.float32), mode="final", turn_id="turn_1", turn_revision=0)
        )
    )

    assert calls == [(8000, False)]
    assert result[0].text == "This is a complete English sentence."
    assert result[0].language_code == "en-auto"


@pytest.mark.parametrize("backend", ["nano_parakeet", "mlx"])
@pytest.mark.parametrize(
    ("selected_language", "detected_language", "expected_language"),
    [(None, "en", "en"), ("auto", "en", "en"), ("auto", None, None)],
)
def test_session_auto_reset_does_not_report_setup_language(
    monkeypatch, backend, selected_language, detected_language, expected_language
):
    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.enable_live_transcription = False
    handler.backend = backend
    handler.start_language = "fr"
    handler.last_language = None

    handler._compute_lock_context = lambda *args, **kwargs: nullcontext(True)
    handler._process_nano_parakeet = lambda audio: "This is a complete English sentence."
    handler._process_mlx_final = lambda audio: "This is a complete English sentence."
    handler._detect_language_from_text = lambda text: detected_language
    monkeypatch.setattr(parakeet_tdt_handler.console, "print", lambda *args, **kwargs: None)

    runtime_config = RuntimeConfig()
    if selected_language is not None:
        update = SessionUpdateEvent.model_validate(
            {
                "type": "session.update",
                "session": {"type": "realtime", "audio": {"input": {"transcription": {"language": selected_language}}}},
            }
        )
        runtime_config.apply_session_update(update.session)

    result = list(
        handler.process(VADAudio(audio=np.zeros(16000, dtype=np.float32), runtime_config=runtime_config, mode="final"))
    )

    assert result[0].language_code == (f"{expected_language}-auto" if expected_language else None)
    assert handler.last_language == expected_language


def test_session_auto_reset_keeps_transcript_when_language_detection_fails(monkeypatch):
    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.enable_live_transcription = False
    handler.backend = "nano_parakeet"
    handler.start_language = "fr"
    handler.last_language = None

    handler._compute_lock_context = lambda *args, **kwargs: nullcontext(True)
    handler._process_nano_parakeet = lambda audio: "This is a complete English sentence."

    def failed_detection(text):
        raise RuntimeError("language detector unavailable")

    handler._detect_language_from_text = failed_detection
    monkeypatch.setattr(parakeet_tdt_handler.console, "print", lambda *args, **kwargs: None)

    runtime_config = RuntimeConfig()
    update = SessionUpdateEvent.model_validate(
        {
            "type": "session.update",
            "session": {"type": "realtime", "audio": {"input": {"transcription": {"language": "auto"}}}},
        }
    )
    runtime_config.apply_session_update(update.session)

    result = list(
        handler.process(VADAudio(audio=np.zeros(16000, dtype=np.float32), runtime_config=runtime_config, mode="final"))
    )

    assert result[0].text == "This is a complete English sentence."
    assert result[0].language_code is None
    assert handler.last_language is None


def test_parakeet_timing_logs_only_final_transcriptions():
    handler = object.__new__(ParakeetTDTSTTHandler)
    handler._times = [0.01]

    assert handler.timing_log_level == logging.INFO
    assert handler.should_log_timing(Transcription(text="I am here.", language_code="en"))
    assert not handler.should_log_timing(PartialTranscription(text="I am"))


def test_final_transcription_resets_live_streaming_state(monkeypatch):
    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.enable_live_transcription = True
    handler.backend = "nano_parakeet"
    handler.last_language = "en"
    handler.start_language = None
    handler.processing_final = False
    handler._live_turn_key = (None, None)
    reset_calls = []
    handler.streaming_handler = SimpleNamespace(reset=lambda: reset_calls.append(True))

    handler._compute_lock_context = lambda *args, **kwargs: nullcontext(True)
    handler._process_nano_parakeet = lambda audio_input: "I am here."
    handler._detect_language_from_text = lambda text: "en"
    monkeypatch.setattr(parakeet_tdt_handler.console, "print", lambda *args, **kwargs: None)

    result = list(handler.process(VADAudio(audio=np.zeros(16000, dtype=np.float32), mode="final")))

    assert len(result) == 1
    assert isinstance(result[0], Transcription)
    assert handler.processing_final is False
    assert reset_calls == [True]


def test_turn_change_resets_live_streaming_state_before_progressive(monkeypatch):
    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.enable_live_transcription = True
    handler.processing_final = False
    handler._live_turn_key = ("turn_1", 0)
    reset_calls = []
    handler.streaming_handler = SimpleNamespace(reset=lambda: reset_calls.append(True))

    handler._compute_lock_context = lambda *args, **kwargs: nullcontext(True)
    handler._show_progressive_transcription = lambda audio: "new partial"
    monkeypatch.setattr(parakeet_tdt_handler.console, "print", lambda *args, **kwargs: None)

    result = list(
        handler.process(
            VADAudio(
                audio=np.zeros(16000, dtype=np.float32),
                mode="progressive",
                turn_id="turn_2",
                turn_revision=0,
            )
        )
    )

    assert reset_calls == [True]
    assert len(result) == 1
    assert isinstance(result[0], PartialTranscription)
    assert result[0].text == "new partial"


def test_mlx_final_ignores_fixed_text_that_exceeds_current_audio(monkeypatch):
    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.enable_live_transcription = True
    handler.backend = "mlx"
    handler.last_language = "en"
    handler.start_language = None
    handler.processing_final = False
    handler._live_turn_key = ("turn_3", 0)
    handler.streaming_handler = SimpleNamespace(
        fixed_sentences=["stale previous transcript"],
        fixed_end_time=10.0,
        reset=lambda: None,
    )

    handler._compute_lock_context = lambda *args, **kwargs: nullcontext(True)
    handler._process_mlx = lambda audio_input: "new short turn"
    handler._detect_language_from_text = lambda text: "en"
    monkeypatch.setattr(parakeet_tdt_handler.console, "print", lambda *args, **kwargs: None)

    result = list(
        handler.process(
            VADAudio(
                audio=np.zeros(16000, dtype=np.float32),
                mode="final",
                turn_id="turn_3",
                turn_revision=0,
            )
        )
    )

    assert len(result) == 1
    assert isinstance(result[0], Transcription)
    assert result[0].text == "new short turn"


def test_final_transcription_prevents_stale_fixed_window_on_next_progressive(monkeypatch):
    class Model:
        def __init__(self):
            self.progressive_window_lengths = []

        def transcribe(self, audio, timestamps=True):
            self.progressive_window_lengths.append(len(audio))
            return SimpleNamespace(text="new partial", timestamp={"segment": []})

    model = Model()
    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.enable_live_transcription = True
    handler.backend = "nano_parakeet"
    handler.last_language = "en"
    handler.start_language = None
    handler.processing_final = False
    handler.streaming_handler = SmartProgressiveStreamingHandler(model)
    handler.streaming_handler.fixed_sentences = ["previous fixed sentence"]
    handler.streaming_handler.fixed_end_time = 10.0
    handler.streaming_handler.last_transcribed_length = 20 * 16000

    handler._compute_lock_context = lambda *args, **kwargs: nullcontext(True)
    handler._process_nano_parakeet = lambda audio_input: "previous final"
    monkeypatch.setattr(parakeet_tdt_handler.console, "print", lambda *args, **kwargs: None)

    final_result = list(handler.process(VADAudio(audio=np.zeros(16000, dtype=np.float32), mode="final")))
    progressive_audio = np.zeros(852 * 16, dtype=np.float32)
    progressive_result = list(handler.process(VADAudio(audio=progressive_audio, mode="progressive")))

    assert len(final_result) == 1
    assert isinstance(final_result[0], Transcription)
    assert model.progressive_window_lengths == [len(progressive_audio)]
    assert len(progressive_result) == 1
    assert isinstance(progressive_result[0], PartialTranscription)
    assert progressive_result[0].text == "new partial"


def test_on_session_end_resets_streaming_state():
    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.start_language = "en"
    handler.enable_live_transcription = True
    handler.processing_final = True
    reset_calls = []
    handler.streaming_handler = SimpleNamespace(reset=lambda: reset_calls.append(True))

    handler.on_session_end()

    assert handler.processing_final is False
    assert handler.last_language is None
    assert reset_calls == [True]


@pytest.mark.parametrize("outcome", ["timeout", "empty", "partial", "error"])
def test_superseded_progressive_attempt_cleans_recreated_latency(monkeypatch, outcome):
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue

    import speech_to_speech.utils.mlx_lock as mlx_lock
    from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
    from speech_to_speech.pipeline.turn_latency import TurnLatencyStore
    from speech_to_speech.VAD.vad_handler import VADHandler
    from tests.turns import reopen

    revisions = SpeculativeTurnTracker()
    turn_id, revision = revisions.start_turn()
    store = TurnLatencyStore()
    current = store.get_or_create_for_turn(turn_id, revision + 1)
    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.backend = "mlx"
    handler.enable_live_transcription = True
    handler.processing_final = False
    handler.speculative_turns = revisions
    handler.turn_latency_store = store
    handler.queue_in = Queue()
    old = VADAudio(audio=np.zeros(1600, dtype=np.float32), mode="progressive", turn_id=turn_id, turn_revision=revision)
    assert handler.should_process_input(old)
    handler.queue_in.put(old.model_copy(update={"mode": "final"}))
    store.get_or_create_for_turn(turn_id, revision)

    vad = object.__new__(VADHandler)
    vad.speculative_turns = revisions
    vad.turn_latency_store = store
    vad.queue_out = handler.queue_in

    def supersede_before_tracker_binding(*args):
        assert reopen(revisions, turn_id, revision) == revision + 1
        vad.before_emit_output(old.model_copy(update={"turn_revision": revision + 1}))
        assert store.pending_for_turn(turn_id, revision) is None

    monkeypatch.setattr(handler, "_prepare_live_transcription_turn", supersede_before_tracker_binding)

    def transcribe(audio):
        if outcome == "error":
            raise RuntimeError("controlled progressive failure")
        return "old partial" if outcome == "partial" else ""

    monkeypatch.setattr(handler, "_show_progressive_transcription", transcribe)
    if outcome == "timeout":
        with ThreadPoolExecutor(1) as worker, mlx_lock.MLXLockContext():
            outputs = worker.submit(list, handler.process(old)).result(2)
    else:
        outputs = list(handler.process(old))

    for output in outputs:
        assert not handler.should_emit_output(output)
    assert store._pending_turn == {(turn_id, revision + 1): current}


def test_progressive_interval_can_change_between_updates():
    model = SimpleNamespace(transcribe=lambda audio, timestamps: SimpleNamespace(text=""))
    handler = SmartProgressiveStreamingHandler(model, emission_interval=0.5)
    updates = handler.transcribe_progressive(np.zeros(32000))
    assert next(updates).timestamp == 0.5

    handler.emission_interval = 0.25
    remaining = list(updates)
    assert [update.timestamp for update in remaining] == [0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    assert [update.is_final for update in remaining] == [False] * 5 + [True]


def test_progressive_final_stops_even_if_the_caller_extends_the_recording():
    model = SimpleNamespace(transcribe=lambda audio, timestamps: SimpleNamespace(text=""))
    audio = np.zeros(4000)
    updates = SmartProgressiveStreamingHandler(model, emission_interval=0.5).transcribe_progressive(audio)
    assert next(updates).is_final
    audio.resize(8000, refcheck=False)
    assert list(updates) == []


def test_negative_provider_alignment_slices_the_original_recording():
    decoded_lengths = []

    def transcribe(audio, timestamps):
        decoded_lengths.append(len(audio))
        segments = [{"end": -0.1}, {"end": 0.9}] if len(decoded_lengths) == 1 else []
        return SimpleNamespace(text="", timestamp={"segment": segments})

    handler = SmartProgressiveStreamingHandler(
        SimpleNamespace(transcribe=transcribe), emission_interval=0.5, max_window_size=0.5, sentence_buffer=0.1
    )
    list(handler.transcribe_progressive(np.zeros(32000)))
    assert decoded_lengths == [8000, 0, 0, 0, 1600]
