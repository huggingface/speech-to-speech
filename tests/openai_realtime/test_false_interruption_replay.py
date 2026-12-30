"""Tests for false-interruption recovery: a reply cut by noise carries on in a new response."""

from __future__ import annotations

import asyncio
import base64
import time
from contextlib import asynccontextmanager, contextmanager
from queue import Empty, Queue
from threading import Event as ThreadingEvent
from threading import Thread
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from openai.types.responses import ResponseFunctionToolCall

from speech_to_speech.api.openai_realtime import false_interruption
from speech_to_speech.api.openai_realtime import websocket_router as router_module
from speech_to_speech.api.openai_realtime.false_interruption import (
    PIPELINE_SAMPLE_RATE,
    RetainedAudio,
    apply_fade_in,
    contains_any_word,
    count_interruption_words,
    replay_plan,
    resume_rewind_samples,
)
from speech_to_speech.api.openai_realtime.handlers.response import _split_transcript
from speech_to_speech.api.openai_realtime.pipeline_unit import SessionState
from speech_to_speech.api.openai_realtime.service import RealtimeService
from speech_to_speech.api.openai_realtime.transports import WebSocketTransport
from speech_to_speech.LLM.chat import Chat, make_assistant_message, make_user_message
from speech_to_speech.pipeline.control import SESSION_END, PipelineControlMessage
from speech_to_speech.pipeline.events import (
    AssistantOutputEvent,
    AssistantResponseDoneEvent,
    AssistantToolCallReadyEvent,
    AudioInputCompletedEvent,
    ResponseGenerationDoneEvent,
    SpeechStartedEvent,
    SpeechStoppedEvent,
    TranscriptionCompletedEvent,
    TranscriptionFailedEvent,
)
from speech_to_speech.pipeline.history import ResponseHistory
from speech_to_speech.pipeline.messages import AUDIO_RESPONSE_DONE, AssistantToolCallPart, AudioOutput
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker, TurnPhase
from tests.openai_realtime.conftest import make_pipeline_unit

RATE = PIPELINE_SAMPLE_RATE
TRANSCRIBED = "conversation.item.input_audio_transcription.completed"
INPUT_LIFECYCLE = ["input_audio_buffer.speech_stopped", "input_audio_buffer.committed", "conversation.item.created"]
CALL_OUTPUT = {
    "type": "conversation.item.create",
    "item": {"type": "function_call_output", "call_id": "call_score", "output": '{"score": 10}'},
}


def _tone(samples: int, amplitude: int = 8000) -> bytes:
    return np.full(samples, amplitude, dtype=np.int16).tobytes()


def _silence(samples: int) -> bytes:
    return np.zeros(samples, dtype=np.int16).tobytes()


def _make_unit(*, min_words: int = 1, timeout_ms: int = 2000, speculative: bool = False, always_words=()):
    unit = make_pipeline_unit()
    unit.service = RealtimeService(
        text_prompt_queue=unit.text_prompt_queue,
        should_listen=unit.should_listen,
        speculative_turns=SpeculativeTurnTracker() if speculative else None,
        min_interruption_words=min_words,
        false_interruption_timeout_ms=timeout_ms,
        always_interrupt_words=always_words,
    )
    return unit


def _wait_for(predicate, *, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and not predicate():
        time.sleep(0.01)
    assert predicate()


async def _await_for(predicate, *, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and not predicate():
        await asyncio.sleep(0.01)
    assert predicate()


class _BoundedWS:
    """A test WebSocket whose reads time out: a missing event fails the test instead of hanging it."""

    def __init__(self, ws) -> None:
        self._ws = ws
        self._events: Queue = Queue()
        Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        try:
            while True:
                self._events.put(self._ws.receive_json())
        except BaseException as closed:  # noqa: BLE001
            self._events.put(closed)

    def receive_json(self, timeout_s: float = 5.0) -> dict:
        try:
            event = self._events.get(timeout=timeout_s)
        except Empty:
            raise AssertionError("No event from the server in time") from None
        if isinstance(event, BaseException):
            raise event
        return event

    def send_json(self, data: dict) -> None:
        self._ws.send_json(data)


def _drain_until(ws, event_type: str, *, timeout_s: float = 2.0) -> list[dict]:
    events: list[dict] = []
    deadline = time.monotonic() + timeout_s
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            ev = ws.receive_json(remaining)
        except AssertionError:
            break
        events.append(ev)
        if ev["type"] == event_type:
            return events
    raise AssertionError(f"Timed out waiting for {event_type}; received {[e['type'] for e in events]}")


def _state(unit):
    return unit.service._state(unit.session.session_id)


@contextmanager
def _ws_session(
    *,
    ask: str | None = None,
    min_words: int = 1,
    timeout_ms: int = 2000,
    speculative: bool = False,
    always_words=(),
):
    """Connect a client and yield ``(unit, ws, st, chat)``, with *ask* as the user's question in the chat."""
    unit = _make_unit(min_words=min_words, timeout_ms=timeout_ms, speculative=speculative, always_words=always_words)
    stop_event = ThreadingEvent()
    app = router_module.create_app(pool=[unit], stop_event=stop_event)
    try:
        with TestClient(app) as client, client.websocket_connect("/v1/realtime") as raw_ws:
            ws = _BoundedWS(raw_ws)
            ws.receive_json()  # session.created
            st = _state(unit)
            if ask:
                st.runtime_config.chat.add_item(make_user_message(ask))
            yield unit, ws, st, st.runtime_config.chat
    finally:
        stop_event.set()


@asynccontextmanager
async def _rtc_session(*, ask: str, min_words: int = 1):
    """Attach a WebRTC transport without a peer and yield ``(unit, st, chat, rtc)``."""
    pytest.importorskip("aiortc")
    from speech_to_speech.api.openai_realtime.webrtc_session import WebRTCSession

    unit = _make_unit(min_words=min_words)
    sid = unit.service.register()
    pc = Mock(sctp=None, close=AsyncMock())
    pc.getTransceivers.return_value = []
    rtc = WebRTCSession(pc, on_client_event=AsyncMock(), on_audio=Mock(), on_open=AsyncMock(), on_closed=Mock())
    unit.session = SessionState(transport=rtc, session_id=sid)
    st = _state(unit)
    st.runtime_config.chat.add_item(make_user_message(ask))
    stop_event = ThreadingEvent()
    app = router_module.create_app(pool=[unit], stop_event=stop_event)
    try:
        async with app.router.lifespan_context(app):
            try:
                yield unit, st, st.runtime_config.chat, rtc
            finally:
                stop_event.set()
    finally:
        await rtc.close()


def _buffered_s(rtc) -> float:
    from speech_to_speech.api.openai_realtime.webrtc_session import WEBRTC_SAMPLE_RATE

    return rtc._track.buffered_bytes / 2 / WEBRTC_SAMPLE_RATE


def _types(events: list[dict]) -> list[str]:
    return [ev["type"] for ev in events]


def _added_id(events: list[dict]) -> str:
    return next(ev["item"]["id"] for ev in events if ev["type"] == "response.output_item.added")


def _cancelled(events: list[dict]) -> bool:
    return any(ev["type"] == "response.done" and ev["response"]["status"] == "cancelled" for ev in events)


def _replayed_s(events: list[dict], rate: int = RATE) -> float:
    pcm = b"".join(base64.b64decode(ev["delta"]) for ev in events if ev["type"] == "response.output_audio.delta")
    return len(pcm) / 2 / rate


def _transcript(events: list[dict]) -> str:
    return "".join(ev["delta"] for ev in events if ev["type"] == "response.output_audio_transcript.delta")


def _history(chat: Chat) -> list[tuple[str, str | None, str]]:
    return [(m.role, m.status, m.content[0].text) for m in chat.buffer]


def _open_turn(unit, final_ms: int = 500):
    """Start the user turn a reply answers; return the tracker and the turn."""
    tracker = unit.service.speculative_turns
    turn = tracker.start_turn()
    tracker.segment_finalized(final_ms, output_hold_ms=0)
    return tracker, turn


def _queue_reply(unit, rk: str, segments: list[tuple[str, bytes]], *, turn=None) -> str:
    """Queue a whole reply: every sentence with its audio, then the terminals."""
    chat = _state(unit).runtime_config.chat
    full = " ".join(text for text, _ in segments)
    hist = ResponseHistory.capture(
        chat, [make_assistant_message(full)], after_item_id=chat.history_anchor_id(), complete=True
    )
    t_id, t_rev = turn or (None, None)
    for text, pcm in segments:
        unit.output_queue.put(
            AssistantOutputEvent(text=text, response_key=rk, turn_id=t_id, turn_revision=t_rev, history=hist)
        )
        unit.output_queue.put(AudioOutput(audio=pcm, response_key=rk))
    unit.output_queue.put(AssistantResponseDoneEvent(response_key=rk, turn_id=t_id, turn_revision=t_rev, history=hist))
    unit.output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, response_key=rk))
    return full


def _play(unit, ws, segments: list[tuple[str, bytes]], *, turn=None, timeout_s: float = 2.0) -> tuple[str, str]:
    """Deliver a whole reply, which the client has yet to play; return its item id and its text."""
    full = _queue_reply(unit, "rk", segments, turn=turn)
    return _added_id(_drain_until(ws, "response.done", timeout_s=timeout_s)), full


def _stream(unit, rk: str, text: str, samples: int = RATE * 2, *, turn=None, seq=None, history=None) -> None:
    """Queue one sentence of a reply that is still generating."""
    t_id, t_rev = turn or (None, None)
    gen = unit.cancel_scope.generation
    unit.output_queue.put(
        AssistantOutputEvent(
            text=text,
            response_key=rk,
            turn_id=t_id,
            turn_revision=t_rev,
            cancel_generation=gen,
            output_sequence=seq,
            history=history,
        )
    )
    if samples:
        unit.output_queue.put(AudioOutput(audio=_tone(samples), response_key=rk, cancel_generation=gen))


def _start_reply(unit, ws, text: str, samples: int = RATE * 2, **kwargs) -> str:
    """Deliver the first sentence of a reply that is still generating; return its item id."""
    _stream(unit, "rk", text, samples, **kwargs)
    return _added_id(_drain_until(ws, "response.output_audio.delta"))


def _finish_stream(unit, rk: str, *, turn=None, status="completed", reason=None, history=None) -> None:
    t_id, t_rev = turn or (None, None)
    gen = unit.cancel_scope.generation
    unit.output_queue.put(
        AssistantResponseDoneEvent(
            status=status,
            reason=reason,
            response_key=rk,
            turn_id=t_id,
            turn_revision=t_rev,
            cancel_generation=gen,
            history=history,
        )
    )
    unit.output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, response_key=rk, cancel_generation=gen))


def _truncate(ws, item_id: str, audio_end_ms: int) -> None:
    ws.send_json(
        {"type": "conversation.item.truncate", "item_id": item_id, "content_index": 0, "audio_end_ms": audio_end_ms}
    )


def _start_cough(unit, ws, turn_id: str, *, rev: int = 0, item_id=None, played_ms=None) -> list[dict]:
    """Speech starts; optionally the client reports how much of *item_id* it played."""
    unit.text_output_queue.put(SpeechStartedEvent(turn_id=turn_id, turn_revision=rev))
    events = _drain_until(ws, "input_audio_buffer.speech_started")
    if item_id is not None:
        _truncate(ws, item_id, played_ms)
        _wait_for(lambda: _state(unit).assistant_audio_cuts.get(item_id) == played_ms * RATE // 1000)
    return events


def _end_speech(unit, turn_id: str, transcript: str = "", *, rev: int = 0, **kwargs) -> None:
    """Speech stops and its final transcript arrives."""
    unit.text_output_queue.put(SpeechStoppedEvent(turn_id=turn_id, turn_revision=rev, duration_s=0.3))
    unit.text_output_queue.put(
        TranscriptionCompletedEvent(transcript=transcript, turn_id=turn_id, turn_revision=rev, **kwargs)
    )


def _finish_cough(
    unit, ws, turn_id: str, *, transcript: str = "", rev: int = 0, drain: str | None = "response.done"
) -> list[dict]:
    """Speech stops and is transcribed; return the events up to *drain*."""
    _end_speech(unit, turn_id, transcript, rev=rev)
    return _drain_until(ws, drain) if drain else []


def _retrieve(ws, item_id: str, *, expect_error: bool = False) -> dict:
    ws.send_json({"type": "conversation.item.retrieve", "item_id": item_id})
    return _drain_until(ws, "error" if expect_error else "conversation.item.retrieved")[-1][
        "error" if expect_error else "item"
    ]


def _td_update(**td) -> dict:
    return {
        "type": "session.update",
        "session": {"type": "realtime", "audio": {"input": {"turn_detection": {"type": "server_vad", **td}}}},
    }


# ── Pure helpers ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", 0),
        ("   \t\n ", 0),
        ("... ?!", 0),
        ("yeah", 1),
        ("don't", 1),
        ("wait a second", 3),
        ("c'est bon", 2),
        ("¡Sí!", 1),
        ("مرحبا بك", 2),
        ("嗯", 1),
        ("等一下", 3),
        ("ちょっと", 4),
    ],
)
def test_count_interruption_words_is_multilingual(text: str, expected: int) -> None:
    assert count_interruption_words(text) == expected


@pytest.mark.parametrize(
    ("text", "words", "expected"),
    [
        ("Stop!", ["stop"], True),
        ("okay, STOP.", ["wait", "Stop"], True),
        ("I stopped", ["stop"], False),
        ("non-stop", ["stop"], False),
        ("Wait--", ["wait"], True),
        ("Hold on.", ["hold on"], True),
        ("hold", ["hold on"], False),
        ("Arrête !", ["arre\u0302te"], True),
        ("Don’t", ["don't"], True),
        ("СТОЙ", ["стой"], True),
        ("等一下。", ["等一下"], True),
        ("等等", ["等一下"], False),
        # Hindi "stop" and "Raka" differ only in their vowel signs.
        ("रुको!", ["रुको"], True),
        ("राका", ["रुको"], False),
        ("", ["stop"], False),
        ("stop", [], False),
    ],
)
def test_contains_any_word_matches_whole_words_in_any_language(text: str, words: list[str], expected: bool) -> None:
    assert contains_any_word(text, words) is expected


def test_resume_rewind_snaps_to_word_gap_and_start() -> None:
    assert resume_rewind_samples(_tone(RATE), int(0.4 * RATE)) == 0
    pcm = _tone(RATE) + _silence(int(0.1 * RATE)) + _tone(int(0.3 * RATE))
    assert RATE <= resume_rewind_samples(pcm, int(1.4 * RATE)) <= int(1.1 * RATE)
    assert resume_rewind_samples(_tone(RATE) + _silence(int(0.4 * RATE)), int(1.4 * RATE)) >= int(1.35 * RATE)

    faded = np.frombuffer(apply_fade_in(_tone(1000, amplitude=10000)), dtype=np.int16)
    assert faded[0] == 0 and 0 < faded[80] < 10000 and faded[200] == 10000


@pytest.mark.parametrize("played", [0, 1, RATE // 2, RATE, RATE + 7, int(1.5 * RATE), 2 * RATE, 3 * RATE])
def test_split_transcript_puts_every_word_in_exactly_one_half(played: int) -> None:
    # The last sentence was delivered as text only: its audio is still to come.
    segments = [["Hello wide world.", RATE, RATE], ["Second sentence here.", RATE, RATE], ["Pending third.", 0, 0]]
    heard, unheard = _split_transcript(segments, played)
    rest = " ".join(text for text, _start, _end in unheard if text)
    assert f"{heard} {rest}".split() == "Hello wide world. Second sentence here. Pending third.".split()
    # Unheard audio starts at the cut and runs to the end of what was delivered.
    ranges = [(start, end) for _text, start, end in unheard if end > start]
    assert not ranges or (ranges[0][0] == min(played, 2 * RATE) and ranges[-1][1] == 2 * RATE)


def test_replay_plan_leads_in_without_transcript_and_never_skips_audio() -> None:
    audio = RetainedAudio("item_1")
    audio.append(_tone(RATE) + _silence(RATE // 10) + _tone(RATE))
    cut = int(1.5 * RATE)
    unheard = [("sentence two.", cut, audio.end), ("Text only.", audio.end, audio.end)]

    parts = replay_plan(unheard, cut, audio)
    assert parts is not None
    assert [text for text, _pcm in parts] == ["", "sentence two.", "Text only."]
    # The lead-in restarts in the quiet gap before the cut; the rest is the audio after it.
    assert 0 < len(parts[0][1]) // 2 <= cut - RATE and len(parts[1][1]) // 2 == audio.end - cut and parts[2][1] == b""

    # Audio that is not all retained is not replayed in part.
    assert replay_plan(unheard, cut, None) is None
    assert replay_plan(unheard, cut, RetainedAudio("item_1", start=cut + 1, pcm=bytearray(audio.pcm))) is None
    assert replay_plan(unheard, cut, RetainedAudio("item_1", pcm=bytearray(audio.pcm[:-2]))) is None
    # Text whose audio was never delivered needs no retained audio.
    assert replay_plan([("Text only.", cut, cut)], cut, None) == [("Text only.", b"")]


def test_chat_shows_a_continuation_joined_to_the_item_it_continues() -> None:
    chat = Chat(10)
    chat.add_item(make_user_message("What is the capital of France?"))
    chat.add_heard_assistant_message("item_1", "The capital of France")
    chat.add_heard_assistant_message("item_2", "is Paris.", status="completed", continues="item_1")
    assert [m.status for m in chat.buffer[1:]] == ["incomplete", "completed"]
    assert chat.to_transformers_chat()[1:] == [{"role": "assistant", "content": "The capital of France is Paris."}]
    resp = chat.to_responses_api_chat()
    assert [m["role"] for m in resp] == ["user", "assistant"] and resp[1]["status"] == "completed"
    assert resp[1]["content"][0]["text"] == "The capital of France is Paris."

    # Each item is still its own: cutting or deleting one leaves the other alone.
    chat.truncate_assistant_message("item_2", "is")
    assert chat.to_transformers_chat()[1]["content"] == "The capital of France is"
    chat.truncate_assistant_message("item_2", "")
    assert chat.to_transformers_chat()[1]["content"] == "The capital of France"
    chat.truncate_assistant_message("item_2", "is Paris.")
    assert chat.to_transformers_chat()[1]["content"] == "The capital of France is Paris."
    chat.delete_item("item_1")
    assert chat.to_transformers_chat()[1:] == [{"role": "assistant", "content": "is Paris."}]


def test_chat_keeps_unrelated_consecutive_assistant_messages_apart() -> None:
    # Only a marked continuation is joined: other sessions' prompts are unchanged.
    chat = Chat(10)
    chat.add_item(make_user_message("Say it twice."))
    chat.add_heard_assistant_message("a1", "Hello.")
    chat.add_heard_assistant_message("a2", "Hello.", status="completed")
    assert [m["content"] for m in chat.to_transformers_chat()[1:]] == ["Hello.", "Hello."]
    assert [m["content"][0]["text"] for m in chat.to_responses_api_chat()[1:]] == ["Hello.", "Hello."]


def test_chat_joins_a_continuation_only_to_its_own_reply() -> None:
    def rendered(chat: Chat) -> list[str]:
        texts = [message["content"] for message in chat.to_transformers_chat()[1:]]
        assert [message["content"][0]["text"] for message in chat.to_responses_api_chat()[1:]] == texts
        return texts

    def chat_with_reply_in_three_items() -> Chat:
        chat = Chat(10)
        chat.add_item(make_user_message("Hi"))
        chat.add_heard_assistant_message("item_0", "Unrelated answer.", status="completed")
        chat.add_heard_assistant_message("item_1", "One")
        chat.add_heard_assistant_message("item_2", "two", continues="item_1")
        chat.add_heard_assistant_message("item_3", "three.", status="completed", continues="item_2")
        return chat

    chat = chat_with_reply_in_three_items()
    assert rendered(chat) == ["Unrelated answer.", "One two three."]
    # Without its first item, the rest of the reply is not glued to the answer before it.
    chat.delete_item("item_1")
    assert rendered(chat) == ["Unrelated answer.", "two three."]

    chat = chat_with_reply_in_three_items()
    chat.truncate_assistant_message("item_1", "")
    assert rendered(chat) == ["Unrelated answer.", "two three."]
    chat.truncate_assistant_message("item_1", "One")
    assert rendered(chat) == ["Unrelated answer.", "One two three."]
    chat.delete_item("item_2")
    assert rendered(chat) == ["Unrelated answer.", "One three."]


# ── A cough during a reply ─────────────────────────────────────────────────


def test_cough_during_playback_resumes_with_a_standard_event_sequence() -> None:
    with _ws_session(ask="Explain photosynthesis.", speculative=True) as (unit, ws, _st, chat):
        tracker, turn = _open_turn(unit)
        segments = [
            ("Plants convert sunlight into energy.", _tone(RATE * 2) + _silence(RATE // 10)),
            ("Chlorophyll absorbs light in the leaves.", _tone(RATE * 2)),
        ]
        item_1, full = _play(unit, ws, segments, turn=turn)

        t2, r2 = tracker.start_turn()
        started = _start_cough(unit, ws, t2, rev=r2, item_id=item_1, played_ms=2000)
        input_item = started[-1]["item_id"]
        assert _retrieve(ws, item_1)["content"][0]["transcript"] == "Plants convert sunlight into"

        # Smart Turn judged the noise unfinished: its long reopen grace does not delay the reply.
        tracker.segment_finalized(1500, output_hold_ms=60_000)
        resumed = _finish_cough(unit, ws, t2, rev=r2)
        types = _types(resumed)
        # The noise is a normal, unanswered input item: started, stopped, committed, transcribed.
        # Then the rest of the reply, as a new response and item.
        assert types[:5] == [*INPUT_LIFECYCLE, TRANSCRIBED, "response.created"]
        assert {ev.get("item_id") or ev["item"]["id"] for ev in resumed[:4]} == {input_item}
        assert resumed[3]["transcript"] == "" and "input_audio_buffer.cleared" not in types
        item_2 = _added_id(resumed)
        assert item_2 != item_1 and resumed[-1]["response"]["status"] == "completed"
        assert _transcript(resumed) == "energy. Chlorophyll absorbs light in the leaves."
        assert 2.1 <= _replayed_s(resumed) <= 2.75  # The unplayed 2.1 s, restarted at most 600 ms early.

        # Each item holds what was heard of it; a model is shown the reply once, whole.
        assert _history(chat) == [
            ("user", None, "Explain photosynthesis."),
            ("assistant", "incomplete", "Plants convert sunlight into"),
            ("assistant", "completed", "energy. Chlorophyll absorbs light in the leaves."),
        ]
        assert chat.to_transformers_chat()[1:] == [{"role": "assistant", "content": full}]
        resp = chat.to_responses_api_chat()
        assert len(resp) == 2 and resp[1]["status"] == "completed" and resp[1]["content"][0]["text"] == full
        assert _retrieve(ws, item_1)["status"] == "incomplete" and _retrieve(ws, item_2)["status"] == "completed"
        assert _retrieve(ws, input_item)["content"][0]["transcript"] == ""
        assert unit.text_prompt_queue.empty()


def test_cough_while_generating_holds_output_then_streams_on() -> None:
    with _ws_session(ask="Tell me a story.", speculative=True) as (unit, ws, st, chat):
        tracker, turn = _open_turn(unit, 1000)
        s1, s2, s3 = "Once upon a time.", "A robot learned to listen.", "And finished every sentence."
        _start_reply(unit, ws, s1, turn=turn, seq=0)
        gen = unit.cancel_scope.generation

        t2, r2 = tracker.start_turn()
        assert _cancelled(_start_cough(unit, ws, t2, rev=r2))
        # Playback is cut, but the generation and its turn live on.
        assert st.suspended is not None and st.suspended.response_key == "rk"
        assert unit.cancel_scope.generation == gen and not unit.cancel_scope.discarding and tracker.is_latest(*turn)

        # More of the reply arrives while the noise is checked: none of it reaches the client.
        _stream(unit, "rk", s2, samples=RATE, turn=turn, seq=1)
        tracker.segment_finalized(2000, output_hold_ms=800)
        resumed = _finish_cough(unit, ws, t2, rev=r2, drain="response.output_audio_transcript.delta")
        assert _types(resumed)[:5] == [*INPUT_LIFECYCLE, TRANSCRIBED, "response.created"]
        # The noise closed its turn at once, without the reopen grace, so it cannot reopen under the reply.
        assert tracker.phase == TurnPhase.CLOSED and not tracker.can_reopen(2100)

        # The held sentence follows the replay, and the generation streams on live.
        full = f"{s1} {s2} {s3}"
        hist = ResponseHistory.capture(
            chat, [make_assistant_message(full)], after_item_id=chat.history_anchor_id(), complete=True
        )
        _stream(unit, "rk", s3, samples=RATE, turn=turn, seq=2, history=hist)
        _finish_stream(unit, "rk", turn=turn, history=hist)
        tail = resumed + _drain_until(ws, "response.done")
        assert _transcript(tail) == full and tail[-1]["response"]["status"] == "completed"
        assert _replayed_s(tail) == pytest.approx(4.0)  # 2 s sent again, 1 s held, 1 s live.
        assert hist.wait_until_resolved(1.0)
        # Nothing of the first response had been heard, so the reply is one item in history.
        assert _history(chat) == [("user", None, "Tell me a story."), ("assistant", "completed", full)]
        assert st.suspended is None and st.detached_response_key is None and not tracker.is_latest(*turn)


def test_real_interruption_cancels_the_suspended_reply() -> None:
    with _ws_session(ask="Start.", min_words=2, speculative=True) as (unit, ws, st, chat):
        tracker, turn = _open_turn(unit)
        _start_reply(unit, ws, "Long reply.", turn=turn)
        gen = unit.cancel_scope.generation

        t2, r2 = tracker.start_turn()
        _start_cough(unit, ws, t2, rev=r2)
        assert unit.cancel_scope.generation == gen
        tracker.segment_finalized(1500, output_hold_ms=0)
        _end_speech(unit, t2, "Stop please", rev=r2)
        unit.text_prompt_queue.get(timeout=2)
        assert unit.cancel_scope.generation == gen + 1 and st.suspended is None
        assert "rk" in st.closed_response_keys and not tracker.is_latest(*turn)
        assert _history(chat)[-1] == ("user", None, "Stop please")


def test_late_transcript_is_never_talked_over() -> None:
    # The transcript is due within the timeout after speech stops. Past it the
    # interruption stands, so a slow transcript cannot arrive under a resumed reply.
    with _ws_session(ask="Explain.", timeout_ms=80) as (unit, ws, st, chat):
        _start_reply(unit, ws, "First part. Second part.")
        gen = unit.cancel_scope.generation

        _start_cough(unit, ws, "turn_late")
        time.sleep(0.12)
        assert st.suspended is not None  # While the user is still speaking nothing times out.
        unit.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_late", turn_revision=0, duration_s=0.5))
        _wait_for(lambda: st.suspended is None)
        assert unit.cancel_scope.generation == gen + 1 and "rk" in st.closed_response_keys

        unit.text_output_queue.put(
            TranscriptionCompletedEvent(transcript="Stop please.", turn_id="turn_late", turn_revision=0)
        )
        events = _drain_until(ws, TRANSCRIBED)
        assert "response.created" not in _types(events) and "response.output_audio.delta" not in _types(events)
        unit.text_prompt_queue.get(timeout=2)
        assert _history(chat)[-1] == ("user", None, "Stop please.") and not st.in_response


def test_transcript_within_the_timeout_still_decides() -> None:
    with _ws_session(timeout_ms=150) as (unit, ws, st, _chat):
        _start_reply(unit, ws, "Long answer.")
        _start_cough(unit, ws, "turn_1")
        time.sleep(0.2)  # Speech longer than the timeout: the clock starts when it stops.
        unit.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_1", turn_revision=0, duration_s=0.2))
        time.sleep(0.05)
        assert st.suspended is not None and st.suspended.deadline is not None
        unit.text_output_queue.put(TranscriptionCompletedEvent(transcript="", turn_id="turn_1", turn_revision=0))
        _finish_stream(unit, "rk")
        assert _drain_until(ws, "response.done")[-1]["response"]["status"] == "completed"


@pytest.mark.parametrize("kind", ["discarded", "failed"])
def test_discarded_segment_and_failed_transcription_resume(kind: str) -> None:
    with _ws_session() as (unit, ws, _st, chat):
        item_1, full = _play(unit, ws, [("Keep listening to me.", _tone(RATE * 3))])
        _start_cough(unit, ws, "turn_p", item_id=item_1, played_ms=1000)
        if kind == "discarded":
            # VAD drops the segment (a phantom trigger): no transcript will follow its stop.
            unit.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_p", turn_revision=0, discarded=True))
        else:
            unit.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_p", turn_revision=0, duration_s=0.3))
            unit.text_output_queue.put(TranscriptionFailedEvent(message="stt err", turn_id="turn_p", turn_revision=0))
        resumed = _drain_until(ws, "response.done")
        # A failed transcription is published as such. A dropped segment's item is closed like an
        # empty transcript, so the client can read it back. Either way the reply carries on.
        terminal = TRANSCRIBED if kind == "discarded" else TRANSCRIBED.replace("completed", "failed")
        assert _types(resumed)[:5] == [*INPUT_LIFECYCLE, terminal, "response.created"]
        assert _replayed_s(resumed) >= 2.0 and chat.to_transformers_chat()[-1]["content"] == full
        if kind == "discarded":
            assert resumed[3]["transcript"] == ""
            assert _retrieve(ws, resumed[3]["item_id"])["content"][0]["transcript"] == ""


def test_backchannel_below_the_word_count_is_published_but_not_answered() -> None:
    with _ws_session(ask="Go on.", min_words=2, speculative=True) as (unit, ws, _st, chat):
        tracker, turn = _open_turn(unit)
        item_1, full = _play(unit, ws, [("First point. Second point.", _tone(RATE * 3))], turn=turn)

        t2, r2 = tracker.start_turn()
        started = _start_cough(unit, ws, t2, rev=r2, item_id=item_1, played_ms=1500)
        # The reply carries on at once, without waiting out the turn's long reopen grace.
        tracker.segment_finalized(1000, output_hold_ms=60_000)
        resumed = _finish_cough(unit, ws, t2, rev=r2, transcript="yeah")
        completed = next(ev for ev in resumed if ev["type"] == TRANSCRIBED)
        assert completed["transcript"] == "yeah" and completed["item_id"] == started[-1]["item_id"]
        assert _types(resumed).index(TRANSCRIBED) < _types(resumed).index("response.created")
        assert unit.text_prompt_queue.empty()
        assert [m.role for m in chat.buffer] == ["user", "assistant", "assistant"]
        assert chat.to_transformers_chat()[1:] == [{"role": "assistant", "content": full}]
        # The client was sent the item, so it can read and delete it like any other.
        assert _retrieve(ws, completed["item_id"])["content"][0]["transcript"] == "yeah"
        ws.send_json({"type": "conversation.item.delete", "item_id": completed["item_id"]})
        _drain_until(ws, "conversation.item.deleted")
        assert _retrieve(ws, completed["item_id"], expect_error=True)["type"] == "conversation_item_not_found"


@pytest.mark.parametrize("per_session", [False, True], ids=["server default", "session.update"])
def test_listed_word_below_the_word_count_interrupts(per_session: bool) -> None:
    with _ws_session(min_words=3, always_words=() if per_session else ["stop"]) as (unit, ws, st, _chat):
        if per_session:
            ws.send_json(_td_update(always_interrupt_words=["stop"]))
            _drain_until(ws, "session.updated")
        _start_reply(unit, ws, "A long story.")
        gen = unit.cancel_scope.generation

        _start_cough(unit, ws, "turn_okay")
        _finish_cough(unit, ws, "turn_okay", transcript="Okay.", drain="response.created")
        assert unit.cancel_scope.generation == gen and unit.text_prompt_queue.empty()

        _start_cough(unit, ws, "turn_stop")
        _finish_cough(unit, ws, "turn_stop", transcript="Stop!", drain=None)
        assert unit.text_prompt_queue.get(timeout=2).turn_id == "turn_stop"
        assert st.suspended is None and unit.cancel_scope.generation == gen + 1


def test_no_word_is_special_by_default() -> None:
    with _ws_session(min_words=3) as (unit, ws, _st, _chat):
        _start_reply(unit, ws, "A long story.")
        gen = unit.cancel_scope.generation
        _start_cough(unit, ws, "turn_stop")
        _finish_cough(unit, ws, "turn_stop", transcript="Stop!", drain="response.created")
        assert unit.cancel_scope.generation == gen and unit.text_prompt_queue.empty()


def test_word_then_more_speech_decides_on_the_whole_sentence() -> None:
    # "Wait" alone is below two words. Speech that resumes before the turn is
    # closed reopens it, and the whole sentence decides.
    with _ws_session(min_words=2, speculative=True) as (unit, ws, st, chat):
        tracker, turn = _open_turn(unit)
        _start_reply(unit, ws, "Long answer.", turn=turn)
        gen = unit.cancel_scope.generation

        t2, r2 = tracker.start_turn()
        _start_cough(unit, ws, t2, rev=r2)
        tracker.segment_finalized(1000, output_hold_ms=1000)
        # VAD is already checking resumed speech when the first transcript arrives.
        assert tracker.speech_candidate_started(1100)
        _end_speech(unit, t2, "Wait", rev=r2)
        _wait_for(lambda: st.suspended is not None and st.suspended.dismissed)
        time.sleep(0.05)
        assert st.suspended is not None and not st.in_response and unit.cancel_scope.generation == gen

        reopen_id, reopen_rev, reopened = tracker.speech_started(1200)
        assert reopened and reopen_id == t2
        unit.text_output_queue.put(SpeechStartedEvent(turn_id=reopen_id, turn_revision=reopen_rev, reopened=True))
        tracker.segment_finalized(1800, output_hold_ms=0)
        _end_speech(unit, reopen_id, "Wait stop that", rev=reopen_rev)
        unit.text_prompt_queue.get(timeout=2)
        assert unit.cancel_scope.generation == gen + 1 and st.suspended is None
        assert any(m.role == "user" and m.content[0].text == "Wait stop that" for m in chat.buffer)


def test_speech_after_a_dismissed_word_interrupts_the_resumed_reply_anew() -> None:
    with _ws_session(min_words=2, speculative=True) as (unit, ws, st, _chat):
        tracker, turn = _open_turn(unit)
        _start_reply(unit, ws, "Long answer here.", turn=turn)

        t2, r2 = tracker.start_turn()
        _start_cough(unit, ws, t2, rev=r2)
        tracker.segment_finalized(1000, output_hold_ms=1000)
        _finish_cough(unit, ws, t2, rev=r2, transcript="Wait", drain="response.output_audio.delta")
        assert st.in_response and st.suspended is None

        # The dismissed turn is closed, so more speech is a new turn with its own speech_started.
        t3, r3, reopened = tracker.speech_started(1500)
        assert not reopened and t3 != t2
        assert _cancelled(_start_cough(unit, ws, t3, rev=r3))
        tracker.segment_finalized(2200, output_hold_ms=0)
        _end_speech(unit, t3, "stop that", rev=r3)
        unit.text_prompt_queue.get(timeout=2)
        assert st.suspended is None and "rk" in st.closed_response_keys


def test_interrupting_turn_is_transcribed_without_the_smart_turn_delay() -> None:
    # Smart Turn delays a turn that looks unfinished. A reply waiting on the
    # turn's transcript makes it urgent: the delay would only lengthen the pause.
    with _ws_session(speculative=True) as (unit, ws, st, _chat):
        tracker = unit.service.speculative_turns
        t1, r1 = tracker.start_turn()
        tracker.segment_finalized(500, output_hold_ms=0, processing_delay_ms=600)
        assert tracker.processing_deadline(t1, r1) > time.monotonic()
        _start_reply(unit, ws, "Long answer.", turn=(t1, r1))

        t2, r2 = tracker.start_turn()
        _start_cough(unit, ws, t2, rev=r2)
        tracker.segment_finalized(1500, output_hold_ms=2000, processing_delay_ms=600)
        assert tracker.processing_deadline(t2, r2) == 0.0

        # The next turn is delayed as usual.
        _end_speech(unit, t2, "Stop that", rev=r2)
        _wait_for(lambda: st.suspended is None)
        t3, r3 = tracker.start_turn()
        tracker.segment_finalized(2500, output_hold_ms=0, processing_delay_ms=600)
        assert tracker.processing_deadline(t3, r3) > time.monotonic()


# ── What ends a suspension ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "client_event",
    [
        {"type": "response.cancel"},
        {"type": "response.create"},
        {
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
        },
        _td_update(min_interruption_words=0),
        _td_update(interrupt_response=False),
    ],
    ids=["response.cancel", "response.create", "conversation.item.create", "recovery disabled", "barge-in disabled"],
)
def test_client_action_during_the_check_lets_the_interruption_stand(client_event: dict) -> None:
    with _ws_session() as (unit, ws, st, _chat):
        _start_reply(unit, ws, "Speaking.")
        gen = unit.cancel_scope.generation
        _start_cough(unit, ws, "turn_c")
        assert st.suspended is not None

        ws.send_json(client_event)
        _wait_for(lambda: st.suspended is None)
        assert unit.cancel_scope.generation > gen and "rk" in st.closed_response_keys
        if client_event["type"] == "response.cancel":
            # The empty transcript that follows no longer brings the reply back.
            assert "response.created" not in _types(_finish_cough(unit, ws, "turn_c", drain=TRANSCRIBED))


def test_speech_that_never_stops_does_not_hold_the_reply_for_good(monkeypatch: pytest.MonkeyPatch) -> None:
    # A microphone muted mid-noise sends no end of speech. The reply's generation
    # must not stay suspended, with its output held, until the session ends.
    monkeypatch.setattr(false_interruption, "MAX_SUSPENDED_S", 0.15)
    with _ws_session() as (unit, ws, st, _chat):
        _start_reply(unit, ws, "Speaking.")
        gen = unit.cancel_scope.generation
        _start_cough(unit, ws, "turn_m")
        assert st.suspended is not None and st.suspended.deadline is None
        _wait_for(lambda: st.suspended is None)
        assert unit.cancel_scope.generation == gen + 1 and "rk" in st.closed_response_keys


@pytest.mark.parametrize(
    ("stop", "min_words", "transcript"),
    [("truncate", 1, ""), ("response.cancel", 1, ""), ("response.cancel", 2, "Okay.")],
)
def test_reply_the_client_stopped_itself_is_not_sent_again(stop: str, min_words: int, transcript: str) -> None:
    # An app's stop button while the finished reply is still playing: no speech, and no response open to cancel.
    with _ws_session(ask="Count.", min_words=min_words) as (unit, ws, st, chat):
        item_1, _ = _play(unit, ws, [("One two three", _tone(RATE * 2)), ("four five six.", _tone(RATE * 2))])
        unit.session.transport._playback_end -= 1.0  # The client has played 1 s of the 4 s.
        if stop == "truncate":
            _truncate(ws, item_1, 1000)
        else:
            ws.send_json({"type": "response.cancel"})
        _retrieve(ws, item_1)
        assert st.retained_audio is None

        _start_cough(unit, ws, "turn_k")
        assert st.suspended is None
        events = _finish_cough(unit, ws, "turn_k", transcript=transcript, drain=TRANSCRIBED)
        assert "response.created" not in _types(events) and not st.in_response
        assert all("four" not in message["content"] for message in chat.to_transformers_chat())
        if transcript:
            assert unit.text_prompt_queue.get(timeout=2).turn_id == "turn_k"
            assert _history(chat)[-1] == ("user", None, transcript)


def test_reply_that_was_really_interrupted_never_comes_back() -> None:
    with _ws_session(ask="Explain.") as (unit, ws, st, chat):
        item_1, _ = _play(
            unit, ws, [("Old reply first part.", _tone(RATE * 2)), ("Old reply second part.", _tone(RATE * 2))]
        )
        _start_cough(unit, ws, "turn_1", item_id=item_1, played_ms=1000)
        assert st.suspended is not None
        _finish_cough(unit, ws, "turn_1", transcript="Stop please", drain=TRANSCRIBED)
        assert st.suspended is None and st.retained_audio is None
        unit.text_prompt_queue.get(timeout=1)
        unit.service.close_pending_responses(st.session_id)

        # Audio outside the conversation plays, and a cough interrupts it.
        ws.send_json({"type": "response.create", "response": {"conversation": "none", "instructions": "Say hi."}})
        _drain_until(ws, "response.created")
        rk = unit.text_prompt_queue.get(timeout=1).response_key
        unit.output_queue.put(AssistantOutputEvent(text="Hi there, how are you?", response_key=rk))
        unit.output_queue.put(AudioOutput(audio=_tone(RATE * 3), response_key=rk))
        unit.output_queue.put(AssistantResponseDoneEvent(response_key=rk))
        unit.output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, response_key=rk))
        _drain_until(ws, "response.done")
        _start_cough(unit, ws, "turn_2")
        assert st.suspended is None
        assert "response.created" not in _types(_finish_cough(unit, ws, "turn_2", drain=TRANSCRIBED))
        assert [m["content"] for m in chat.to_transformers_chat()[1:]] == ["Old reply", "Stop please"]


def test_speech_answered_without_a_transcript_always_interrupts() -> None:
    # With audio sent straight to the model there is no transcript to dismiss the turn with.
    with _ws_session() as (unit, ws, st, _chat):
        _start_reply(unit, ws, "Speaking.")
        gen = unit.cancel_scope.generation
        _start_cough(unit, ws, "turn_a")
        assert st.suspended is not None
        unit.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_a", turn_revision=0, duration_s=0.5))
        unit.text_output_queue.put(
            AudioInputCompletedEvent(audio=np.zeros(RATE // 2, dtype=np.float32), turn_id="turn_a", turn_revision=0)
        )
        # The interruption stands, and the user's own request survives the cancellation.
        request = unit.text_prompt_queue.get(timeout=2)
        assert st.suspended is None and unit.cancel_scope.generation == gen + 1
        assert st.pending_response_keys == {request.response_key} and "rk" in st.closed_response_keys


def test_server_without_speech_to_text_does_not_offer_recovery() -> None:
    unit = _make_unit(min_words=1)
    unit.service.transcribes_speech = False
    sid = unit.service.register()
    assert unit.service.session_min_interruption_words(sid) == 0
    enable = unit.service.parse_client_event(_td_update(min_interruption_words=1))
    assert unit.service.handle_session_update(sid, enable).error.type == "invalid_request_error"
    disable = unit.service.parse_client_event(_td_update(min_interruption_words=0))
    assert unit.service.handle_session_update(sid, disable) is None


def test_default_disabled_cancels_at_once_and_retains_nothing() -> None:
    with _ws_session(min_words=0) as (unit, ws, st, _chat):
        _start_reply(unit, ws, "Default mode.", samples=RATE)
        gen = unit.cancel_scope.generation
        assert st.retained_audio is None
        _start_cough(unit, ws, "turn_d")
        _wait_for(lambda: unit.cancel_scope.generation == gen + 1)
        assert st.suspended is None and "rk" in st.closed_response_keys


# ── Replies the interruption caught before any audio, or with tools ────────


def test_cough_before_the_first_audio_keeps_the_whole_reply() -> None:
    with _ws_session(ask="Say hi.") as (unit, ws, _st, chat):
        _stream(unit, "rk", "Hello there!", samples=0)
        _drain_until(ws, "response.output_audio_transcript.delta")

        _start_cough(unit, ws, "turn_z")
        assert [m.role for m in chat.buffer] == ["user"]
        unit.output_queue.put(
            AudioOutput(audio=_tone(RATE), response_key="rk", cancel_generation=unit.cancel_scope.generation)
        )
        _finish_stream(unit, "rk")
        resumed = _finish_cough(unit, ws, "turn_z")
        assert _transcript(resumed) == "Hello there!" and _replayed_s(resumed) == pytest.approx(1.0)
        assert _history(chat) == [("user", None, "Say hi."), ("assistant", "completed", "Hello there!")]


def test_queued_reply_is_requested_again_after_a_cough() -> None:
    # The user's question is transcribed and its reply queued, but nothing was
    # delivered when the noise starts. The reply is cancelled as usual, then requested again.
    with _ws_session() as (unit, ws, st, chat):
        unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_1", turn_revision=0))
        _end_speech(unit, "turn_1", "Raconte-moi une histoire.", language_code="fr")
        _drain_until(ws, TRANSCRIBED)
        first = unit.text_prompt_queue.get(timeout=1)
        assert st.response_pending and first.response_key in st.pending_response_keys

        _start_cough(unit, ws, "turn_2")
        _wait_for(lambda: first.response_key in st.closed_response_keys)
        assert st.suspended is not None and st.suspended.reissue and unit.text_prompt_queue.empty()

        resumed = _finish_cough(unit, ws, "turn_2", drain="response.created")
        assert _types(resumed)[:4] == [*INPUT_LIFECYCLE, TRANSCRIBED]
        again = unit.text_prompt_queue.get(timeout=1)
        assert again.response_key != first.response_key and st.in_response and st.suspended is None
        # It keeps the language detected in the speech it answers.
        assert first.language_code == again.language_code == "fr"
        assert _history(chat) == [("user", None, "Raconte-moi une histoire.")]


def test_requested_response_without_output_is_requested_again() -> None:
    with _ws_session(ask="Greet me.") as (unit, ws, st, _chat):
        ws.send_json({"type": "response.create", "response": {"instructions": "Be brief."}})
        _drain_until(ws, "response.created")
        first = unit.text_prompt_queue.get(timeout=1)

        assert _cancelled(_start_cough(unit, ws, "turn_g"))
        resumed = _finish_cough(unit, ws, "turn_g", drain="response.created")
        again = unit.text_prompt_queue.get(timeout=1)
        assert again.response_key != first.response_key and again.response.instructions == "Be brief."
        assert resumed[-1]["response"]["status"] == "in_progress" and st.in_response

    # Real words instead: the interruption stands and only the user's turn is answered.
    with _ws_session() as (unit, ws, st, _chat):
        ws.send_json({"type": "response.create"})
        _drain_until(ws, "response.created")
        unit.text_prompt_queue.get(timeout=1)
        _start_cough(unit, ws, "turn_g")
        _finish_cough(unit, ws, "turn_g", transcript="Never mind.", drain=TRANSCRIBED)
        assert unit.text_prompt_queue.get(timeout=2).turn_id == "turn_g" and unit.text_prompt_queue.empty()
        assert st.suspended is None


def test_resumed_reply_keeps_the_format_voice_and_metadata_it_was_requested_with() -> None:
    params = {
        "audio": {"output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "coral"}},
        "metadata": {"tag": "quiz"},
    }
    with _ws_session(ask="Quiz me.") as (unit, ws, _st, _chat):
        ws.send_json({"type": "response.create", "response": params})
        _drain_until(ws, "response.created")
        rk = unit.text_prompt_queue.get(timeout=1).response_key
        # The reply finishes generating before the client has played it.
        _queue_reply(unit, rk, [("First half here.", _tone(RATE * 2)), ("Second half.", _tone(RATE * 2))])
        first = _drain_until(ws, "response.done")
        assert _replayed_s(first, 24_000) == pytest.approx(4.0, abs=0.01)

        _start_cough(unit, ws, "turn_f", item_id=_added_id(first), played_ms=2000)
        resumed = _finish_cough(unit, ws, "turn_f")
        created = next(ev["response"] for ev in resumed if ev["type"] == "response.created")
        assert created["metadata"] == {"tag": "quiz"} and created["audio"]["output"]["voice"] == "coral"
        assert 2.0 <= _replayed_s(resumed, 24_000) <= 2.65


def _tool_part() -> AssistantToolCallPart:
    return AssistantToolCallPart(
        tool=ResponseFunctionToolCall(
            id="fc_score", type="function_call", call_id="call_score", name="get_score", arguments='{"user":"a"}'
        )
    )


def _queue_tool_call(unit, rk: str, *, turn=None, seq: int = 1) -> None:
    """A tool call reaches the service early on the side channel and again in order."""
    t_id, t_rev = turn or (None, None)
    tags = {"turn_id": t_id, "turn_revision": t_rev, "cancel_generation": unit.cancel_scope.generation}
    unit.text_output_queue.put(
        AssistantToolCallReadyEvent(part=_tool_part(), output_sequence=seq, response_key=rk, **tags)
    )
    unit.output_queue.put(AssistantOutputEvent(parts=[_tool_part()], output_sequence=seq, response_key=rk, **tags))


def test_tool_call_generated_during_the_check_is_delivered_once_on_resume() -> None:
    with _ws_session(ask="Check my score.", speculative=True) as (unit, ws, _st, chat):
        tracker, turn = _open_turn(unit)
        _start_reply(unit, ws, "Checking your score.", samples=RATE, turn=turn, seq=0)

        t1, r1 = tracker.start_turn()
        _start_cough(unit, ws, t1, rev=r1)
        _queue_tool_call(unit, "rk", turn=turn)
        _finish_stream(unit, "rk", turn=turn)
        tracker.segment_finalized(1000, output_hold_ms=0)
        resumed = _finish_cough(unit, ws, t1, rev=r1)
        calls = [ev for ev in resumed if ev["type"] == "response.function_call_arguments.done"]
        assert len(calls) == 1 and calls[0]["call_id"] == "call_score" and calls[0]["name"] == "get_score"
        assert _types(resumed).index("response.created") < _types(resumed).index(calls[0]["type"])
        assert [item["type"] for item in resumed[-1]["response"]["output"]] == ["message", "function_call"]

        # Its output attaches, and a model sees the speech and the call as one turn.
        ws.send_json(CALL_OUTPUT)
        assert _drain_until(ws, "conversation.item.created")[-1]["item"]["call_id"] == "call_score"
        rendered = chat.to_transformers_chat()
        assert [m["role"] for m in rendered] == ["user", "assistant", "tool"]
        assert rendered[1]["content"] == "Checking your score." and len(rendered[1]["tool_calls"]) == 1


def test_tool_output_during_a_resumed_reply_does_not_start_the_follow_up_early() -> None:
    # A resumed reply's speech enters history when its response ends. A
    # follow-up generated before then would not see what was just said.
    with _ws_session(ask="Check my score.", speculative=True) as (unit, ws, st, chat):
        tracker, turn = _open_turn(unit)
        item_1 = _start_reply(unit, ws, "Checking your score.", samples=RATE, turn=turn, seq=0)

        t1, r1 = tracker.start_turn()
        _start_cough(unit, ws, t1, rev=r1, item_id=item_1, played_ms=500)
        _queue_tool_call(unit, "rk", turn=turn)
        unit.text_output_queue.put(
            ResponseGenerationDoneEvent(
                response_key="rk", call_ids=["call_score"], turn_id=turn[0], turn_revision=turn[1]
            )
        )
        tracker.segment_finalized(1000, output_hold_ms=0)
        _finish_cough(unit, ws, t1, rev=r1, drain="response.function_call_arguments.done")
        _wait_for(lambda: "rk" in st.generation_done_tool_calls)
        # The client answers the call while the reply's audio is still going out.
        ws.send_json(CALL_OUTPUT)
        _wait_for(lambda: any(item.type == "function_call_output" for item in chat.buffer))
        assert st.tool_followup_prefetch_request is None and unit.text_prompt_queue.empty()

        _finish_stream(unit, "rk", turn=turn)
        _drain_until(ws, "response.done")
        rendered = chat.to_transformers_chat()
        assert [m["role"] for m in rendered] == ["user", "assistant", "tool"]
        assert rendered[1]["content"] == "Checking your score." and len(rendered[1]["tool_calls"]) == 1


def test_tool_call_generated_during_a_real_interruption_is_never_delivered() -> None:
    with _ws_session() as (unit, ws, _st, chat):
        _start_reply(unit, ws, "Checking...", samples=RATE, seq=0)
        gen = unit.cancel_scope.generation
        _start_cough(unit, ws, "turn_td")
        _queue_tool_call(unit, "rk")
        time.sleep(0.05)
        events = _finish_cough(unit, ws, "turn_td", transcript="Never mind", drain=TRANSCRIBED)
        assert "response.function_call_arguments.done" not in _types(events)
        assert not any(getattr(item, "call_id", None) == "call_score" for item in chat.buffer)
        assert unit.cancel_scope.generation == gen + 1


@pytest.mark.parametrize("finished", [False, True])
def test_reply_with_a_delivered_tool_call_is_interrupted_as_usual(finished: bool) -> None:
    # The client is running the call: its output, not a replay, carries the conversation on.
    with _ws_session() as (unit, ws, st, _chat):
        _stream(unit, "rk", "Checking your score right now.", samples=RATE * 3, seq=0)
        _queue_tool_call(unit, "rk")
        if finished:
            _finish_stream(unit, "rk")
        _drain_until(ws, "response.done" if finished else "response.function_call_arguments.done")
        gen = unit.cancel_scope.generation
        assert not finished or st.retained_audio is None
        _start_cough(unit, ws, "turn_t")
        if not finished:
            _wait_for(lambda: unit.cancel_scope.generation == gen + 1 and "rk" in st.closed_response_keys)
        assert st.suspended is None


# ── Repeated coughs, long replies, playback reports ────────────────────────


def test_second_cough_during_the_replay_resumes_again() -> None:
    three = [
        ("First sentence.", _tone(RATE * 2)),
        ("Middle sentence.", _tone(RATE * 2)),
        ("Last one.", _tone(RATE * 2)),
    ]
    with _ws_session(ask="Three sentences.") as (unit, ws, _st, chat):
        item_1, full = _play(unit, ws, three)
        _start_cough(unit, ws, "turn_a", item_id=item_1, played_ms=2000)
        first = _finish_cough(unit, ws, "turn_a")
        item_2 = _added_id(first)
        lead_in_ms = round((_replayed_s(first) - 4.0) * 1000)
        # The second item played its lead-in and all of the middle sentence.
        _start_cough(unit, ws, "turn_b", item_id=item_2, played_ms=lead_in_ms + 2000)
        item_3 = _added_id(_finish_cough(unit, ws, "turn_b"))

        assert len({item_1, item_2, item_3}) == 3
        assert _history(chat) == [
            ("user", None, "Three sentences."),
            ("assistant", "incomplete", "First sentence."),
            ("assistant", "incomplete", "Middle sentence."),
            ("assistant", "completed", "Last one."),
        ]
        assert chat.to_transformers_chat()[1:] == [{"role": "assistant", "content": full}]
        for item_id, status in ((item_1, "incomplete"), (item_2, "incomplete"), (item_3, "completed")):
            assert _retrieve(ws, item_id)["status"] == status

        # A real interruption later cuts the last item only.
        _truncate(ws, item_3, 0)
        _wait_for(lambda: len(chat.buffer) == 3)
        assert chat.to_transformers_chat()[1]["content"] == "First sentence. Middle sentence."
        ws.send_json({"type": "conversation.item.delete", "item_id": item_1})
        _drain_until(ws, "conversation.item.deleted")
        assert chat.to_transformers_chat()[1:] == [{"role": "assistant", "content": "Middle sentence."}]


@pytest.mark.parametrize("generating", [False, True])
def test_second_cough_before_the_new_item_plays_keeps_one_assistant_message(generating: bool) -> None:
    # Nothing of the second item was heard, so the third carries on from the
    # first: a model must still be shown one assistant message.
    with _ws_session(ask="Count.") as (unit, ws, _st, chat):
        if generating:
            item_1 = _start_reply(unit, ws, "One two", seq=0)
        else:
            item_1, _ = _play(unit, ws, [("One two", _tone(RATE * 2)), ("three four.", _tone(RATE * 2))])
        _start_cough(unit, ws, "turn_a", item_id=item_1, played_ms=2000)
        if generating:
            _stream(unit, "rk", "three four.", seq=1)
        first = _finish_cough(
            unit, ws, "turn_a", drain="response.output_audio.delta" if generating else "response.done"
        )
        _start_cough(unit, ws, "turn_b", item_id=_added_id(first), played_ms=0)
        if generating:
            _finish_stream(unit, "rk")
        _finish_cough(unit, ws, "turn_b")
        assert chat.to_transformers_chat()[1:] == [{"role": "assistant", "content": "One two three four."}]


def _slow_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every audio write take a moment, so a replay is still going out when the next event arrives."""
    send = WebSocketTransport.send_audio_chunk

    async def slow_send(self, *args, **kwargs) -> None:
        await send(self, *args, **kwargs)
        await asyncio.sleep(0.005)

    monkeypatch.setattr(WebSocketTransport, "send_audio_chunk", slow_send)


@pytest.mark.parametrize("generating", [False, True])
def test_noise_during_the_replay_is_handled_at_once_and_skips_nothing(
    monkeypatch: pytest.MonkeyPatch, generating: bool
) -> None:
    _slow_connection(monkeypatch)
    opening, held, end = "Opening words here.", "Held meanwhile.", "And the end."
    with _ws_session(ask="A long story.") as (unit, ws, _st, chat):
        if generating:
            item_1 = _start_reply(unit, ws, opening, samples=RATE * 20, seq=0)
        else:
            reply = [(opening, _tone(RATE * 20)), (held, _tone(RATE)), (end, _tone(RATE))]
            item_1, _ = _play(unit, ws, reply, timeout_s=10)
        _start_cough(unit, ws, "turn_a", item_id=item_1, played_ms=10_000)
        if generating:
            _stream(unit, "rk", held, samples=RATE, seq=1)
        first = _finish_cough(unit, ws, "turn_a", drain="response.output_audio.delta")

        # Speech starts while 12 s of the reply are still being sent again. It does not wait for them.
        first += _start_cough(unit, ws, "turn_b", item_id=_added_id(first), played_ms=200)
        assert _replayed_s(first) < 5.0 and _cancelled(first)
        if generating:
            _stream(unit, "rk", end, samples=RATE, seq=2)
            _finish_stream(unit, "rk")
        # It was noise again. What was sent is replayed from where the client
        # stopped, and what was not sent yet follows: nothing is skipped.
        second = _finish_cough(unit, ws, "turn_b", drain=None) or _drain_until(ws, "response.done", timeout_s=10)
        assert second[-1]["response"]["status"] == "completed"
        # The 10 s left of the first sentence with its lead-in, then both later ones.
        assert 11.8 <= _replayed_s(second) <= 12.65
        assert _transcript(second).split() == f"words here. {held} {end}".split()
        assert chat.to_transformers_chat()[1]["content"] == f"{opening} {held} {end}"


@pytest.mark.parametrize("how", ["speech", "response.cancel"])
def test_replay_is_cancelled_like_live_output(monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    _slow_connection(monkeypatch)
    with _ws_session(ask="A long story.", min_words=2) as (unit, ws, st, chat):
        reply = [("Opening words here.", _tone(RATE * 2)), ("The long rest.", _tone(RATE * 20))]
        item_1, _ = _play(unit, ws, reply, timeout_s=10)
        _start_cough(unit, ws, "turn_a", item_id=item_1, played_ms=1000)
        _finish_cough(unit, ws, "turn_a", transcript="Oh.", drain="response.output_audio.delta")
        gen = unit.cancel_scope.generation

        if how == "speech":
            _start_cough(unit, ws, "turn_b")
            _finish_cough(unit, ws, "turn_b", transcript="Stop it please", drain=TRANSCRIBED)
            rk = unit.text_prompt_queue.get(timeout=2).response_key
        else:
            ws.send_json({"type": "response.cancel"})
            assert _cancelled(_drain_until(ws, "response.done"))
            rk = "rk_next"
        # The rest of the replay is dropped, and its end marker settles the
        # cancellation as a cancelled generation's does.
        _wait_for(lambda: unit.cancel_scope.generation == gen + 1 and not unit.cancel_scope.discarding)
        assert st.suspended is None and st.retained_audio is None and not st.in_response
        _queue_reply(unit, rk, [("Stopped.", _tone(RATE))])
        answer = _drain_until(ws, "response.done")
        assert _transcript(answer) == "Stopped." and _replayed_s(answer) == pytest.approx(1.0)
        assert "The long rest." not in " ".join(str(message["content"]) for message in chat.to_transformers_chat())


def test_noise_before_the_resumed_reply_has_new_output_keeps_its_generation() -> None:
    with _ws_session(ask="Tell me a story.") as (unit, ws, st, chat):
        item_1 = _start_reply(unit, ws, "Once upon a time.", seq=0)
        gen = unit.cancel_scope.generation
        # Noise in a gap of the speech synthesis: the client had played all that was delivered,
        # so the resumed response opens with nothing to send yet.
        _start_cough(unit, ws, "turn_a", item_id=item_1, played_ms=2000)
        _finish_cough(unit, ws, "turn_a", drain="response.created")

        # More noise before the next sentence arrives: the generation is kept, not started over.
        _start_cough(unit, ws, "turn_b")
        assert st.suspended is not None and st.suspended.response_key == "rk" and not st.suspended.reissue
        assert unit.cancel_scope.generation == gen
        _stream(unit, "rk", "There was a fox.", samples=RATE, seq=1)
        _finish_stream(unit, "rk")
        resumed = _finish_cough(unit, ws, "turn_b")
        assert _transcript(resumed) == "There was a fox." and resumed[-1]["response"]["status"] == "completed"
        assert unit.text_prompt_queue.empty()
        assert chat.to_transformers_chat()[1]["content"] == "Once upon a time. There was a fox."


def test_unheard_audio_whose_words_count_as_heard_is_sent_again() -> None:
    # The client had played all that was delivered of a sentence still being
    # synthesized, so all its words count as heard. The rest of its audio
    # follows in an item without transcript, which more noise can cut again.
    with _ws_session(ask="Tell me the number.") as (unit, ws, st, chat):
        item_1 = _start_reply(unit, ws, "It is 1999 2024 3050.", samples=RATE * 4, seq=0)
        _wait_for(lambda: sum(segment[1] for segment in st.assistant_audio_segments[item_1]) == RATE * 4)
        _start_cough(unit, ws, "turn_a", item_id=item_1, played_ms=4000)
        tags = {"response_key": "rk", "cancel_generation": unit.cancel_scope.generation}
        unit.output_queue.put(AudioOutput(audio=_tone(RATE * 3), **tags))
        _finish_stream(unit, "rk")
        first = _finish_cough(unit, ws, "turn_a")
        assert _transcript(first) == "" and _replayed_s(first) == pytest.approx(3.0)

        _start_cough(unit, ws, "turn_b", item_id=_added_id(first), played_ms=1000)
        second = _finish_cough(unit, ws, "turn_b")
        assert 2.0 <= _replayed_s(second) <= 2.65 and second[-1]["response"]["status"] == "completed"
        assert chat.to_transformers_chat()[1]["content"] == "It is 1999 2024 3050."


def test_playback_report_for_the_cut_item_after_resume_is_ignored() -> None:
    # Playback carried on in the new item, so the old one's cut is final:
    # a late report must not open a gap or an overlap between the two.
    with _ws_session(ask="What is the code?") as (unit, ws, _st, chat):
        item_1, full = _play(unit, ws, [("The code is seven", _tone(RATE * 2)), ("seven nine.", _tone(RATE * 2))])
        _start_cough(unit, ws, "turn_r", item_id=item_1, played_ms=3000)
        item_2 = _added_id(_finish_cough(unit, ws, "turn_r"))
        assert chat.to_transformers_chat()[1]["content"] == full == "The code is seven seven nine."

        _truncate(ws, item_1, 1000)
        assert _retrieve(ws, item_1)["content"][0]["transcript"] == "The code is seven seven"
        assert _retrieve(ws, item_2)["content"][0]["transcript"] == "nine."
        assert chat.to_transformers_chat()[1]["content"] == full


@pytest.mark.parametrize("report_in_time", [True, False])
def test_playback_report_after_the_servers_estimate_ran_out_still_resumes(report_in_time: bool) -> None:
    # The server assumes playback starts when audio is sent. A client that
    # buffers plays later, and its own report says what was left.
    with _ws_session(ask="Count.") as (unit, ws, st, chat):
        item_1, full = _play(unit, ws, [("One two three", _tone(RATE)), ("four five six.", _tone(RATE))])
        unit.session.transport._playback_end = 0.0  # By the server's clock all of it has played.
        unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_p", turn_revision=0))
        _drain_until(ws, "input_audio_buffer.speech_started")
        assert st.suspended is not None and not st.suspended.confirmed
        if report_in_time:
            _truncate(ws, item_1, 1000)
            _wait_for(lambda: st.suspended is not None and st.suspended.confirmed)
            assert _transcript(_finish_cough(unit, ws, "turn_p")) == "four five six."
            assert chat.to_transformers_chat()[1:] == [{"role": "assistant", "content": full}]
        else:
            # A report that comes once the turn is answered resumes nothing.
            _finish_cough(unit, ws, "turn_p", transcript="Go on.", drain=TRANSCRIBED)
            _truncate(ws, item_1, 1000)
            _retrieve(ws, item_1)
            assert st.suspended is None and st.retained_audio is None


@pytest.mark.parametrize("closed_by", ["timeout", "recovery disabled"])
def test_playback_report_that_comes_too_late_resumes_nothing(closed_by: str) -> None:
    # Waiting for the client's report ends like any suspension: with the
    # transcript's timeout, or when the client turns recovery off.
    with _ws_session(ask="Count.", min_words=2, timeout_ms=100) as (unit, ws, st, chat):
        item_1, _ = _play(unit, ws, [("One two three", _tone(RATE)), ("four five six.", _tone(RATE))])
        unit.session.transport._playback_end = 0.0  # By the server's clock all of it has played.
        unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_p", turn_revision=0))
        _drain_until(ws, "input_audio_buffer.speech_started")
        if closed_by == "timeout":
            unit.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_p", turn_revision=0, duration_s=0.3))
            time.sleep(0.25)
        else:
            ws.send_json(_td_update(min_interruption_words=0))
            _drain_until(ws, "session.updated")
        _truncate(ws, item_1, 1000)
        _retrieve(ws, item_1)
        assert st.suspended is None and st.retained_audio is None

        if closed_by == "timeout":
            unit.text_output_queue.put(
                TranscriptionCompletedEvent(transcript="Yes.", turn_id="turn_p", turn_revision=0)
            )
            assert unit.text_prompt_queue.get(timeout=2).turn_id == "turn_p"
            assert _history(chat)[-1] == ("user", None, "Yes.")
        else:
            # A segment the VAD drops would bring a suspended reply back.
            unit.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_p", turn_revision=0, discarded=True))
            unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_q", turn_revision=0))
            assert "response.created" not in _types(_drain_until(ws, "input_audio_buffer.speech_started"))
        assert not st.in_response


@pytest.mark.parametrize(
    ("estimate_ran_out", "min_words", "transcript"), [(True, 2, "Yes."), (False, 2, "Yes."), (False, 1, "")]
)
def test_turn_after_a_fully_played_reply_is_never_dismissed(
    estimate_ran_out: bool, min_words: int, transcript: str
) -> None:
    # Nothing of the reply was left to carry on. A turn below the word count
    # is then an answer, not an interruption, and nothing is sent again.
    with _ws_session(ask="Ready?", min_words=min_words) as (unit, ws, st, chat):
        item_1, full = _play(unit, ws, [("Shall we start now?", _tone(RATE))])
        if estimate_ran_out:
            unit.session.transport._playback_end = 0.0
        unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_y", turn_revision=0))
        _drain_until(ws, "input_audio_buffer.speech_started")
        _truncate(ws, item_1, 1000)  # The client had played all of it.
        _retrieve(ws, item_1)
        events = _finish_cough(unit, ws, "turn_y", transcript=transcript, drain=TRANSCRIBED)
        _wait_for(lambda: st.suspended is None)
        assert "response.created" not in _types(events) and not st.in_response
        if transcript:
            assert unit.text_prompt_queue.get(timeout=2).turn_id == "turn_y"
        heard = [message["content"] for message in chat.to_transformers_chat()]
        assert heard == ["Ready?", full, transcript][: 3 if transcript else 2]


@pytest.mark.parametrize("estimate_left_s", [0.0, 0.3])
def test_text_that_never_got_audio_is_not_worth_dismissing_a_turn(estimate_left_s: float) -> None:
    # A finished reply carries on only with audio the client did not hear.
    with _ws_session(ask="Ready?", min_words=2) as (unit, ws, st, chat):
        item_1 = _start_reply(unit, ws, "Shall we start now?", samples=RATE, seq=0)
        _stream(unit, "rk", "Okay.", samples=0, seq=1)
        _finish_stream(unit, "rk")
        _drain_until(ws, "response.done")
        transport = unit.session.transport
        transport._playback_end = transport._clock() + estimate_left_s  # What the server takes for unplayed.
        if estimate_left_s:
            # The server's estimate confirms an interruption, but the client had played all the audio.
            _start_cough(unit, ws, "turn_y", item_id=item_1, played_ms=1000)
            assert st.suspended is not None and st.suspended.confirmed
        else:
            # Without a playback position that says so, the reply does not even count as cut.
            _start_cough(unit, ws, "turn_y")
            assert st.suspended is not None and not st.suspended.confirmed
        _end_speech(unit, "turn_y", "Yes.")
        assert unit.text_prompt_queue.get(timeout=2).turn_id == "turn_y"
        assert _history(chat)[-1] == ("user", None, "Yes.") and not st.in_response


def test_long_reply_resumes_from_where_the_client_stopped() -> None:
    # 130 s were sent ahead of playback and the client played one: nothing unheard is skipped.
    with _ws_session(ask="A long story.") as (unit, ws, _st, chat):
        reply = [("Opening words here.", _tone(RATE * 2)), ("The rest.", _tone(RATE * 128))]
        item_1, full = _play(unit, ws, reply, timeout_s=20)
        _start_cough(unit, ws, "turn_l", item_id=item_1, played_ms=1000)
        resumed = _finish_cough(unit, ws, "turn_l", drain=None) or _drain_until(ws, "response.done", timeout_s=20)
        assert 129.0 <= _replayed_s(resumed) <= 129.6
        assert chat.to_transformers_chat()[1:] == [{"role": "assistant", "content": full}]


@pytest.mark.parametrize(("min_words", "transcript"), [(1, ""), (2, "Wait")])
def test_audio_older_than_the_retained_window_is_not_replayed_in_part(
    monkeypatch: pytest.MonkeyPatch, min_words: int, transcript: str
) -> None:
    monkeypatch.setattr(false_interruption, "MAX_RETAINED_AUDIO_SAMPLES", RATE * 2)
    with _ws_session(min_words=min_words) as (unit, ws, st, chat):
        item_1, _ = _play(unit, ws, [("Opening words here.", _tone(RATE * 2)), ("The rest.", _tone(RATE * 4))])
        assert st.retained_audio.start == RATE * 4
        # The client stopped at 1 s, before the oldest retained sample.
        _start_cough(unit, ws, "turn_l", item_id=item_1, played_ms=1000)
        events = _finish_cough(unit, ws, "turn_l", transcript=transcript, drain=TRANSCRIBED)
        _wait_for(lambda: st.suspended is None)
        assert "response.created" not in _types(events) and not st.in_response
        if transcript:
            # A word below the count is answered like any turn: the reply cannot carry on in its place.
            assert unit.text_prompt_queue.get(timeout=2).turn_id == "turn_l"
            assert _history(chat)[-1] == ("user", None, transcript)


def test_recovery_enabled_mid_reply_applies_once_its_audio_is_covered() -> None:
    with _ws_session(min_words=0) as (unit, ws, st, _chat):
        item_1 = _start_reply(unit, ws, "First two seconds.")
        ws.send_json(_td_update(min_interruption_words=1, false_interruption_timeout_ms=1500))
        updated = _drain_until(ws, "session.updated")[-1]["session"]["audio"]["input"]["turn_detection"]
        assert updated["min_interruption_words"] == 1 and updated["false_interruption_timeout_ms"] == 1500
        _stream(unit, "rk", "Last two seconds.")
        _finish_stream(unit, "rk")
        _drain_until(ws, "response.done")
        assert st.retained_audio.start == RATE * 2  # Retained from the opt-in on.

        # Cut inside the retained part: recoverable.
        _start_cough(unit, ws, "turn_m", item_id=item_1, played_ms=3000)
        assert _transcript(_finish_cough(unit, ws, "turn_m")) == "seconds."


def test_session_options_are_validated_and_isolated() -> None:
    unit = _make_unit(min_words=0, timeout_ms=2000)
    sid_a, sid_b = unit.service.register(), unit.service.register()
    enable = unit.service.parse_client_event(_td_update(min_interruption_words=2, false_interruption_timeout_ms=1200))
    assert enable is not None and unit.service.handle_session_update(sid_a, enable) is None
    assert unit.service.session_min_interruption_words(sid_a) == 2
    assert unit.service.session_min_interruption_words(sid_b) == 0
    assert unit.service.session_false_interruption_timeout_s(sid_a) == pytest.approx(1.2)
    assert unit.service.session_false_interruption_timeout_s(sid_b) == pytest.approx(2.0)
    unit.service.always_interrupt_words = ("stop",)
    clear = unit.service.parse_client_event(_td_update(always_interrupt_words=[]))
    assert clear is not None and unit.service.handle_session_update(sid_a, clear) is None
    assert list(unit.service.session_always_interrupt_words(sid_a)) == []
    assert list(unit.service.session_always_interrupt_words(sid_b)) == ["stop"]
    for bad in (
        {"min_interruption_words": -1},
        {"min_interruption_words": True},
        {"false_interruption_timeout_ms": 0},
        {"always_interrupt_words": "stop"},
        {"always_interrupt_words": ["stop", 1]},
        {"always_interrupt_words": ["?"]},
    ):
        bad_event = unit.service.parse_client_event(_td_update(**bad))
        assert bad_event is not None
        assert unit.service.handle_session_update(sid_a, bad_event).error.type == "invalid_request_error"


def test_resumed_reply_that_hits_the_token_limit_is_kept_as_incomplete() -> None:
    with _ws_session(ask="Keep going.") as (unit, ws, _st, chat):
        _start_reply(unit, ws, "Opening line.")
        _start_cough(unit, ws, "turn_i")
        _stream(unit, "rk", "Partial ending.")
        _finish_stream(unit, "rk", status="incomplete", reason="max_output_tokens")
        resumed = _finish_cough(unit, ws, "turn_i")
        assert resumed[-1]["response"]["status"] == "incomplete"
        assert _retrieve(ws, _added_id(resumed))["status"] == "incomplete"
        assert chat.to_transformers_chat()[1]["content"] == "Opening line. Partial ending."


# ── Transports ─────────────────────────────────────────────────────────────


def test_disconnect_during_the_check_releases_the_pipeline() -> None:
    unit = _make_unit()
    stop_event = ThreadingEvent()
    app = router_module.create_app(pool=[unit], stop_event=stop_event)
    try:
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as raw_ws:
                ws = _BoundedWS(raw_ws)
                ws.receive_json()
                session, st = unit.session, _state(unit)
                _start_reply(unit, ws, "A long reply.")
                tags = {"response_key": "rk", "cancel_generation": unit.cancel_scope.generation}
                _start_cough(unit, ws, "turn_x")
                assert st.suspended is not None
            # The client is gone. What the generation still emits must not
            # stand in the way of the session end that frees the pipeline.
            _wait_for(lambda: session.released_at is not None)
            unit.output_queue.put(AudioOutput(audio=_tone(RATE), **tags))
            unit.output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, **tags))
            unit.output_queue.put(PipelineControlMessage(SESSION_END.kind, session_id=session.session_id))
            _wait_for(lambda: unit.session is None)
    finally:
        stop_event.set()


def test_client_that_never_reports_playback_resumes_from_the_servers_estimate() -> None:
    with _ws_session() as (unit, ws, _st, _chat):
        _play(unit, ws, [("Part one. Part two.", _tone(RATE * 4))])
        unit.session.transport._playback_end -= 2.0  # By the server's clock half of it has played.
        _start_cough(unit, ws, "turn_e")
        assert 2.0 <= _replayed_s(_finish_cough(unit, ws, "turn_e")) <= 2.65


@pytest.mark.asyncio
async def test_webrtc_resumes_from_the_track_position() -> None:
    # The track buffer is flushed by the cough and filled again by the replay.
    async with _rtc_session(ask="Hi") as (unit, st, chat, rtc):
        text = _queue_reply(unit, "rk", [("Hello there!", _tone(RATE * 2))])
        await _await_for(lambda: "rk" in st.closed_response_keys)
        assert _buffered_s(rtc) >= 1.9

        unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_rtc", turn_revision=0))
        await _await_for(lambda: st.suspended is not None)
        assert _buffered_s(rtc) == 0

        _end_speech(unit, "turn_rtc")
        await _await_for(lambda: st.suspended is None and not st.in_response)
        assert _buffered_s(rtc) >= 1.9
        assert _history(chat) == [("user", None, "Hi"), ("assistant", "completed", text)]


@pytest.mark.asyncio
async def test_webrtc_audio_the_client_cleared_is_not_sent_again() -> None:
    async with _rtc_session(ask="Count.", min_words=2) as (unit, st, chat, rtc):
        _queue_reply(unit, "rk", [("One two three", _tone(RATE * 2)), ("four five six.", _tone(RATE * 2))])
        await _await_for(lambda: "rk" in st.closed_response_keys)
        del rtc._track._buffer[: rtc._track.buffered_bytes // 4]  # The peer has played 1 s of the 4 s.
        # The user presses stop: the sequence the Realtime reference gives for cutting off audio.
        for event in ({"type": "response.cancel"}, {"type": "output_audio_buffer.clear"}):
            await router_module._dispatch_client_event(unit, st.session_id, event, rtc, transport_kind="webrtc")
        assert _buffered_s(rtc) == 0 and st.retained_audio is None

        unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_k", turn_revision=0))
        _end_speech(unit, "turn_k", "Thanks.")
        await _await_for(lambda: not unit.text_prompt_queue.empty())
        assert unit.text_prompt_queue.get(timeout=1).turn_id == "turn_k"
        assert _buffered_s(rtc) == 0 and st.suspended is None and not st.in_response
        assert _history(chat)[-1] == ("user", None, "Thanks.")
