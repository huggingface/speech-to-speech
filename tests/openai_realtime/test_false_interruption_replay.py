"""Tests for false-interruption recovery: a reply cut by noise carries on in a new response."""

from __future__ import annotations

import asyncio
import base64
import time
from contextlib import contextmanager
from queue import Empty, Queue
from threading import Event as ThreadingEvent
from threading import Thread
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from openai.types.responses import ResponseFunctionToolCall
from starlette.websockets import WebSocketState

from speech_to_speech.api.openai_realtime import false_interruption
from speech_to_speech.api.openai_realtime import websocket_router as router_module
from speech_to_speech.api.openai_realtime.false_interruption import (
    PIPELINE_SAMPLE_RATE,
    RetainedAudio,
    apply_fade_in,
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
INPUT_LIFECYCLE = [
    "input_audio_buffer.speech_stopped",
    "input_audio_buffer.committed",
    "conversation.item.created",
]


def _tone(samples: int, amplitude: int = 8000) -> bytes:
    return np.full(samples, amplitude, dtype=np.int16).tobytes()


def _silence(samples: int) -> bytes:
    return np.zeros(samples, dtype=np.int16).tobytes()


def _make_unit(*, min_words: int = 1, timeout_ms: int = 2000, speculative: bool = False):
    unit = make_pipeline_unit()
    unit.service = RealtimeService(
        text_prompt_queue=unit.text_prompt_queue,
        should_listen=unit.should_listen,
        speculative_turns=SpeculativeTurnTracker() if speculative else None,
        min_interruption_words=min_words,
        false_interruption_timeout_ms=timeout_ms,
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


@contextmanager
def _ws_session(*, min_words: int = 1, timeout_ms: int = 2000, speculative: bool = False):
    unit = _make_unit(min_words=min_words, timeout_ms=timeout_ms, speculative=speculative)
    stop_event = ThreadingEvent()
    app = router_module.create_app(pool=[unit], stop_event=stop_event)
    try:
        with TestClient(app) as client, client.websocket_connect("/v1/realtime") as raw_ws:
            ws = _BoundedWS(raw_ws)
            ws.receive_json()  # session.created
            assert unit.session is not None
            yield unit, ws, unit.session.session_id
    finally:
        stop_event.set()


def _types(events: list[dict]) -> list[str]:
    return [ev["type"] for ev in events]


def _added_id(events: list[dict]) -> str:
    return next(ev["item"]["id"] for ev in events if ev["type"] == "response.output_item.added")


def _replayed_s(events: list[dict]) -> float:
    pcm = b"".join(base64.b64decode(ev["delta"]) for ev in events if ev["type"] == "response.output_audio.delta")
    return len(pcm) / 2 / RATE


def _transcript(events: list[dict]) -> str:
    return "".join(ev["delta"] for ev in events if ev["type"] == "response.output_audio_transcript.delta")


def _history(chat: Chat) -> list[tuple[str, str | None, str]]:
    return [(m.role, m.status, m.content[0].text) for m in chat.buffer]


def _queue_reply(unit, sid: str, rk: str, segments: list[tuple[str, bytes]], *, turn=None) -> str:
    """Queue a whole reply: every sentence with its audio, then the terminals."""
    chat = unit.service._state(sid).runtime_config.chat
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


def _start_cough(unit, ws, sid: str, turn_id: str, *, rev: int = 0, item_id=None, played_ms=None) -> list[dict]:
    """Speech starts; optionally the client reports how much of *item_id* it played."""
    unit.text_output_queue.put(SpeechStartedEvent(turn_id=turn_id, turn_revision=rev))
    events = _drain_until(ws, "input_audio_buffer.speech_started")
    if item_id is not None:
        _truncate(ws, item_id, played_ms)
        st = unit.service._state(sid)
        _wait_for(lambda: st.assistant_audio_cuts.get(item_id) == played_ms * RATE // 1000)
    return events


def _finish_cough(
    unit, ws, turn_id: str, *, transcript: str = "", rev: int = 0, drain: str | None = "response.done"
) -> list[dict]:
    """Speech stops and its final transcript arrives."""
    unit.text_output_queue.put(SpeechStoppedEvent(turn_id=turn_id, turn_revision=rev, duration_s=0.3))
    unit.text_output_queue.put(TranscriptionCompletedEvent(transcript=transcript, turn_id=turn_id, turn_revision=rev))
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
    with _ws_session(speculative=True) as (unit, ws, sid):
        tracker = unit.service.speculative_turns
        chat = unit.service._state(sid).runtime_config.chat
        chat.add_item(make_user_message("Explain photosynthesis."))
        t1, r1 = tracker.start_turn()
        tracker.segment_finalized(500, output_hold_ms=0)
        full = _queue_reply(
            unit,
            sid,
            "rk",
            [
                ("Plants convert sunlight into energy.", _tone(RATE * 2) + _silence(RATE // 10)),
                ("Chlorophyll absorbs light in the leaves.", _tone(RATE * 2)),
            ],
            turn=(t1, r1),
        )
        item_1 = _added_id(_drain_until(ws, "response.done"))

        t2, r2 = tracker.start_turn()
        started = _start_cough(unit, ws, sid, t2, rev=r2, item_id=item_1, played_ms=2000)
        input_item = started[-1]["item_id"]
        assert _retrieve(ws, item_1)["content"][0]["transcript"] == "Plants convert sunlight into"

        # Smart Turn judged the noise unfinished: its long reopen grace does not delay the reply.
        tracker.segment_finalized(1500, output_hold_ms=60_000)
        resumed = _finish_cough(unit, ws, t2, rev=r2)
        types = _types(resumed)
        # The noise is a normal, unanswered input item: started, stopped, committed, transcribed.
        assert types[:4] == [*INPUT_LIFECYCLE, "conversation.item.input_audio_transcription.completed"]
        assert {ev.get("item_id") or ev["item"]["id"] for ev in resumed[:4]} == {input_item}
        assert resumed[3]["transcript"] == "" and "input_audio_buffer.cleared" not in types
        # Then the rest of the reply, as a new response and item.
        assert types[4] == "response.created" and resumed[-1]["response"]["status"] == "completed"
        item_2 = _added_id(resumed)
        assert item_2 != item_1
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
    with _ws_session(speculative=True) as (unit, ws, sid):
        tracker = unit.service.speculative_turns
        st = unit.service._state(sid)
        chat = st.runtime_config.chat
        chat.add_item(make_user_message("Tell me a story."))
        t1, r1 = tracker.start_turn()
        tracker.segment_finalized(1000, output_hold_ms=0)
        s1, s2, s3 = "Once upon a time.", "A robot learned to listen.", "And finished every sentence."
        _stream(unit, "rk", s1, turn=(t1, r1), seq=0)
        _drain_until(ws, "response.output_audio.delta")
        gen = unit.cancel_scope.generation

        t2, r2 = tracker.start_turn()
        cut = _start_cough(unit, ws, sid, t2, rev=r2)
        assert any(ev["type"] == "response.done" and ev["response"]["status"] == "cancelled" for ev in cut)
        # Playback is cut, but the generation and its turn live on.
        assert st.suspended is not None and st.suspended.response_key == "rk"
        assert unit.cancel_scope.generation == gen and not unit.cancel_scope.discarding and tracker.is_latest(t1, r1)

        # More of the reply arrives while the noise is checked: none of it reaches the client.
        _stream(unit, "rk", s2, samples=RATE, turn=(t1, r1), seq=1)
        tracker.segment_finalized(2000, output_hold_ms=800)
        resumed = _finish_cough(unit, ws, t2, rev=r2, drain="response.output_audio_transcript.delta")
        assert _types(resumed)[:5] == [
            *INPUT_LIFECYCLE,
            "conversation.item.input_audio_transcription.completed",
            "response.created",
        ]
        # The noise closed its turn at once, without the reopen grace, so it cannot reopen under the reply.
        assert tracker.phase == TurnPhase.CLOSED and not tracker.can_reopen(2100)

        # The held sentence follows the replay, and the generation streams on live.
        full = f"{s1} {s2} {s3}"
        hist = ResponseHistory.capture(
            chat, [make_assistant_message(full)], after_item_id=chat.history_anchor_id(), complete=True
        )
        _stream(unit, "rk", s3, samples=RATE, turn=(t1, r1), seq=2, history=hist)
        _finish_stream(unit, "rk", turn=(t1, r1), history=hist)
        tail = resumed + _drain_until(ws, "response.done")
        assert _transcript(tail) == full and tail[-1]["response"]["status"] == "completed"
        assert _replayed_s(tail) == pytest.approx(4.0)  # 2 s sent again, 1 s held, 1 s live.
        assert hist.wait_until_resolved(1.0)
        # Nothing of the first response had been heard, so the reply is one item in history.
        assert _history(chat) == [("user", None, "Tell me a story."), ("assistant", "completed", full)]
        assert st.suspended is None and st.detached_response_key is None and not tracker.is_latest(t1, r1)


def test_real_interruption_cancels_the_suspended_reply() -> None:
    with _ws_session(min_words=2, speculative=True) as (unit, ws, sid):
        tracker = unit.service.speculative_turns
        st = unit.service._state(sid)
        chat = st.runtime_config.chat
        chat.add_item(make_user_message("Start."))
        t1, r1 = tracker.start_turn()
        tracker.segment_finalized(500, output_hold_ms=0)
        _stream(unit, "rk", "Long reply.", turn=(t1, r1))
        _drain_until(ws, "response.output_audio.delta")
        gen = unit.cancel_scope.generation

        t2, r2 = tracker.start_turn()
        _start_cough(unit, ws, sid, t2, rev=r2)
        assert unit.cancel_scope.generation == gen
        tracker.segment_finalized(1500, output_hold_ms=0)
        _finish_cough(unit, ws, t2, rev=r2, transcript="Stop please", drain=None)
        _wait_for(lambda: not unit.text_prompt_queue.empty())
        assert unit.cancel_scope.generation == gen + 1 and st.suspended is None
        assert "rk" in st.closed_response_keys and not tracker.is_latest(t1, r1)
        assert _history(chat)[-1] == ("user", None, "Stop please")


def test_late_transcript_is_never_talked_over() -> None:
    # The transcript is due within the timeout after speech stops. Past it the
    # interruption stands, so a slow transcript cannot arrive under a resumed reply.
    with _ws_session(timeout_ms=80) as (unit, ws, sid):
        st = unit.service._state(sid)
        chat = st.runtime_config.chat
        chat.add_item(make_user_message("Explain."))
        _stream(unit, "rk", "First part. Second part.")
        _drain_until(ws, "response.output_audio.delta")
        gen = unit.cancel_scope.generation

        _start_cough(unit, ws, sid, "turn_late")
        time.sleep(0.12)
        assert st.suspended is not None  # While the user is still speaking nothing times out.
        unit.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_late", turn_revision=0, duration_s=0.5))
        _wait_for(lambda: st.suspended is None)
        assert unit.cancel_scope.generation == gen + 1 and "rk" in st.closed_response_keys

        unit.text_output_queue.put(
            TranscriptionCompletedEvent(transcript="Stop please.", turn_id="turn_late", turn_revision=0)
        )
        events = _drain_until(ws, "conversation.item.input_audio_transcription.completed")
        assert "response.created" not in _types(events) and "response.output_audio.delta" not in _types(events)
        _wait_for(lambda: not unit.text_prompt_queue.empty())
        assert _history(chat)[-1] == ("user", None, "Stop please.") and not st.in_response


def test_transcript_within_the_timeout_still_decides() -> None:
    with _ws_session(timeout_ms=150) as (unit, ws, sid):
        st = unit.service._state(sid)
        _stream(unit, "rk", "Long answer.")
        _drain_until(ws, "response.output_audio.delta")
        _start_cough(unit, ws, sid, "turn_1")
        time.sleep(0.2)  # Speech longer than the timeout: the clock starts when it stops.
        unit.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_1", turn_revision=0, duration_s=0.2))
        time.sleep(0.05)
        assert st.suspended is not None and st.suspended.deadline is not None
        unit.text_output_queue.put(TranscriptionCompletedEvent(transcript="", turn_id="turn_1", turn_revision=0))
        _finish_stream(unit, "rk")
        assert _drain_until(ws, "response.done")[-1]["response"]["status"] == "completed"


def test_discarded_segment_and_failed_transcription_resume() -> None:
    # VAD drops the segment (a phantom trigger): no transcript will follow its stop.
    with _ws_session() as (unit, ws, sid):
        full = _queue_reply(unit, sid, "rk", [("Keep listening to me.", _tone(RATE * 3))])
        item_1 = _added_id(_drain_until(ws, "response.done"))
        _start_cough(unit, ws, sid, "turn_p", item_id=item_1, played_ms=1000)
        unit.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_p", turn_revision=0, discarded=True))
        resumed = _drain_until(ws, "response.done")
        # Its item is closed like an empty transcript, so the client can read it back.
        assert _types(resumed)[:5] == [
            *INPUT_LIFECYCLE,
            "conversation.item.input_audio_transcription.completed",
            "response.created",
        ]
        assert resumed[3]["transcript"] == ""
        assert _retrieve(ws, resumed[3]["item_id"])["content"][0]["transcript"] == ""
        assert unit.service._state(sid).runtime_config.chat.to_transformers_chat()[-1]["content"] == full

    # A failed transcription is published as such, and the reply carries on.
    with _ws_session() as (unit, ws, sid):
        _queue_reply(unit, sid, "rk", [("Keep listening to me.", _tone(RATE * 3))])
        item_1 = _added_id(_drain_until(ws, "response.done"))
        _start_cough(unit, ws, sid, "turn_f", item_id=item_1, played_ms=1000)
        unit.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_f", turn_revision=0, duration_s=0.3))
        unit.text_output_queue.put(TranscriptionFailedEvent(message="stt err", turn_id="turn_f", turn_revision=0))
        resumed = _drain_until(ws, "response.done")
        assert _types(resumed)[:5] == [
            *INPUT_LIFECYCLE,
            "conversation.item.input_audio_transcription.failed",
            "response.created",
        ]
        assert any(ev["type"] == "response.output_audio.delta" for ev in resumed)


def test_backchannel_below_the_word_count_is_published_but_not_answered() -> None:
    with _ws_session(min_words=2, speculative=True) as (unit, ws, sid):
        tracker = unit.service.speculative_turns
        chat = unit.service._state(sid).runtime_config.chat
        chat.add_item(make_user_message("Go on."))
        t1, r1 = tracker.start_turn()
        tracker.segment_finalized(500, output_hold_ms=0)
        full = _queue_reply(unit, sid, "rk", [("First point. Second point.", _tone(RATE * 3))], turn=(t1, r1))
        item_1 = _added_id(_drain_until(ws, "response.done"))

        t2, r2 = tracker.start_turn()
        started = _start_cough(unit, ws, sid, t2, rev=r2, item_id=item_1, played_ms=1500)
        # The reply carries on at once, without waiting out the turn's long reopen grace.
        tracker.segment_finalized(1000, output_hold_ms=60_000)
        resumed = _finish_cough(unit, ws, t2, rev=r2, transcript="yeah")
        completed = next(ev for ev in resumed if ev["type"].endswith("input_audio_transcription.completed"))
        assert completed["transcript"] == "yeah" and completed["item_id"] == started[-1]["item_id"]
        assert _types(resumed).index(completed["type"]) < _types(resumed).index("response.created")
        assert unit.text_prompt_queue.empty()
        assert [m.role for m in chat.buffer] == ["user", "assistant", "assistant"]
        assert chat.to_transformers_chat()[1:] == [{"role": "assistant", "content": full}]
        # The client was sent the item, so it can read and delete it like any other.
        assert _retrieve(ws, completed["item_id"])["content"][0]["transcript"] == "yeah"
        ws.send_json({"type": "conversation.item.delete", "item_id": completed["item_id"]})
        _drain_until(ws, "conversation.item.deleted")
        assert _retrieve(ws, completed["item_id"], expect_error=True)["type"] == "conversation_item_not_found"


def test_word_then_more_speech_decides_on_the_whole_sentence() -> None:
    # "Wait" alone is below two words. Speech that resumes before the turn is
    # closed reopens it, and the whole sentence decides.
    with _ws_session(min_words=2, speculative=True) as (unit, ws, sid):
        tracker = unit.service.speculative_turns
        st = unit.service._state(sid)
        chat = st.runtime_config.chat
        t1, r1 = tracker.start_turn()
        tracker.segment_finalized(500, output_hold_ms=0)
        _stream(unit, "rk", "Long answer.", turn=(t1, r1))
        _drain_until(ws, "response.output_audio.delta")
        gen = unit.cancel_scope.generation

        t2, r2 = tracker.start_turn()
        _start_cough(unit, ws, sid, t2, rev=r2)
        tracker.segment_finalized(1000, output_hold_ms=1000)
        # VAD is already checking resumed speech when the first transcript arrives.
        assert tracker.speech_candidate_started(1100)
        _finish_cough(unit, ws, t2, rev=r2, transcript="Wait", drain=None)
        _wait_for(lambda: st.suspended is not None and st.suspended.dismissed)
        time.sleep(0.05)
        assert st.suspended is not None and not st.in_response and unit.cancel_scope.generation == gen

        reopen_id, reopen_rev, reopened = tracker.speech_started(1200)
        assert reopened and reopen_id == t2
        unit.text_output_queue.put(SpeechStartedEvent(turn_id=reopen_id, turn_revision=reopen_rev, reopened=True))
        tracker.segment_finalized(1800, output_hold_ms=0)
        _finish_cough(unit, ws, reopen_id, rev=reopen_rev, transcript="Wait stop that", drain=None)
        _wait_for(lambda: not unit.text_prompt_queue.empty())
        assert unit.cancel_scope.generation == gen + 1 and st.suspended is None
        assert any(m.role == "user" and m.content[0].text == "Wait stop that" for m in chat.buffer)


def test_speech_after_a_dismissed_word_interrupts_the_resumed_reply_anew() -> None:
    with _ws_session(min_words=2, speculative=True) as (unit, ws, sid):
        tracker = unit.service.speculative_turns
        st = unit.service._state(sid)
        t1, r1 = tracker.start_turn()
        tracker.segment_finalized(500, output_hold_ms=0)
        _stream(unit, "rk", "Long answer here.", turn=(t1, r1))
        _drain_until(ws, "response.output_audio.delta")

        t2, r2 = tracker.start_turn()
        _start_cough(unit, ws, sid, t2, rev=r2)
        tracker.segment_finalized(1000, output_hold_ms=1000)
        _finish_cough(unit, ws, t2, rev=r2, transcript="Wait", drain="response.output_audio.delta")
        assert st.in_response and st.suspended is None

        # The dismissed turn is closed, so more speech is a new turn with its own speech_started.
        t3, r3, reopened = tracker.speech_started(1500)
        assert not reopened and t3 != t2
        cut = _start_cough(unit, ws, sid, t3, rev=r3)
        assert any(ev["type"] == "response.done" and ev["response"]["status"] == "cancelled" for ev in cut)
        tracker.segment_finalized(2200, output_hold_ms=0)
        _finish_cough(unit, ws, t3, rev=r3, transcript="stop that", drain=None)
        _wait_for(lambda: not unit.text_prompt_queue.empty())
        assert st.suspended is None and "rk" in st.closed_response_keys


def test_interrupting_turn_is_transcribed_without_the_smart_turn_delay() -> None:
    # Smart Turn delays a turn that looks unfinished. A reply waiting on the
    # turn's transcript makes it urgent: the delay would only lengthen the pause.
    with _ws_session(speculative=True) as (unit, ws, sid):
        tracker = unit.service.speculative_turns
        t1, r1 = tracker.start_turn()
        tracker.segment_finalized(500, output_hold_ms=0, processing_delay_ms=600)
        assert tracker.processing_deadline(t1, r1) > time.monotonic()
        _stream(unit, "rk", "Long answer.", turn=(t1, r1))
        _drain_until(ws, "response.output_audio.delta")

        t2, r2 = tracker.start_turn()
        _start_cough(unit, ws, sid, t2, rev=r2)
        tracker.segment_finalized(1500, output_hold_ms=2000, processing_delay_ms=600)
        assert tracker.processing_deadline(t2, r2) == 0.0

        # The next turn is delayed as usual.
        _finish_cough(unit, ws, t2, rev=r2, transcript="Stop that", drain=None)
        _wait_for(lambda: unit.service._state(sid).suspended is None)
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
    with _ws_session() as (unit, ws, sid):
        st = unit.service._state(sid)
        _stream(unit, "rk", "Speaking.")
        _drain_until(ws, "response.output_audio.delta")
        gen = unit.cancel_scope.generation
        _start_cough(unit, ws, sid, "turn_c")
        assert st.suspended is not None

        ws.send_json(client_event)
        _wait_for(lambda: st.suspended is None)
        assert unit.cancel_scope.generation > gen and "rk" in st.closed_response_keys
        if client_event["type"] == "response.cancel":
            # The empty transcript that follows no longer brings the reply back.
            events = _finish_cough(unit, ws, "turn_c", drain="conversation.item.input_audio_transcription.completed")
            assert "response.created" not in _types(events)


def test_speech_that_never_stops_does_not_hold_the_reply_for_good(monkeypatch: pytest.MonkeyPatch) -> None:
    # A microphone muted mid-noise sends no end of speech. The reply's generation
    # must not stay suspended, with its output held, until the session ends.
    monkeypatch.setattr(false_interruption, "MAX_SUSPENDED_S", 0.15)
    with _ws_session() as (unit, ws, sid):
        st = unit.service._state(sid)
        _stream(unit, "rk", "Speaking.")
        _drain_until(ws, "response.output_audio.delta")
        gen = unit.cancel_scope.generation
        _start_cough(unit, ws, sid, "turn_m")
        assert st.suspended is not None and st.suspended.deadline is None
        _wait_for(lambda: st.suspended is None)
        assert unit.cancel_scope.generation == gen + 1 and "rk" in st.closed_response_keys


def test_reply_the_client_stopped_itself_is_not_replayed_by_a_later_cough() -> None:
    # An app's stop button: the client reports where it stopped, with no speech and no response to cancel.
    with _ws_session() as (unit, ws, sid):
        st = unit.service._state(sid)
        chat = st.runtime_config.chat
        chat.add_item(make_user_message("Explain."))
        _queue_reply(unit, sid, "rk", [("First sentence here.", _tone(RATE * 2)), ("Second one.", _tone(RATE * 2))])
        item_1 = _added_id(_drain_until(ws, "response.done"))
        _truncate(ws, item_1, 1000)
        _wait_for(lambda: st.retained_audio is None)

        _start_cough(unit, ws, sid, "turn_s")
        assert st.suspended is None
        events = _finish_cough(unit, ws, "turn_s", drain="conversation.item.input_audio_transcription.completed")
        assert "response.created" not in _types(events) and not st.in_response
        # The server's stale playback estimate may trim history further, as before this feature.
        assert all("Second" not in message["content"] for message in chat.to_transformers_chat())


@pytest.mark.parametrize(("min_words", "transcript"), [(1, ""), (2, "Okay.")])
def test_reply_the_client_cancelled_while_it_played_is_not_sent_again(min_words: int, transcript: str) -> None:
    # The reply had finished generating. The user presses stop: response.cancel with no response open.
    with _ws_session(min_words=min_words) as (unit, ws, sid):
        st = unit.service._state(sid)
        chat = st.runtime_config.chat
        chat.add_item(make_user_message("Count."))
        _queue_reply(unit, sid, "rk", [("One two three", _tone(RATE * 2)), ("four five six.", _tone(RATE * 2))])
        item_1 = _added_id(_drain_until(ws, "response.done"))
        unit.session.transport._playback_end -= 1.0  # The client has played 1 s of the 4 s.
        ws.send_json({"type": "response.cancel"})
        _retrieve(ws, item_1)
        assert st.retained_audio is None

        _start_cough(unit, ws, sid, "turn_k")
        assert st.suspended is None
        events = _finish_cough(
            unit, ws, "turn_k", transcript=transcript, drain="conversation.item.input_audio_transcription.completed"
        )
        assert "response.created" not in _types(events) and not st.in_response
        if transcript:
            _wait_for(lambda: not unit.text_prompt_queue.empty())
            assert unit.text_prompt_queue.get(timeout=1).turn_id == "turn_k"
            assert _history(chat)[-1] == ("user", None, transcript)


def test_reply_that_was_really_interrupted_never_comes_back() -> None:
    with _ws_session() as (unit, ws, sid):
        st = unit.service._state(sid)
        chat = st.runtime_config.chat
        chat.add_item(make_user_message("Explain."))
        _queue_reply(
            unit, sid, "rk", [("Old reply first part.", _tone(RATE * 2)), ("Old reply second part.", _tone(RATE * 2))]
        )
        item_1 = _added_id(_drain_until(ws, "response.done"))
        _start_cough(unit, ws, sid, "turn_1", item_id=item_1, played_ms=1000)
        assert st.suspended is not None
        _finish_cough(
            unit, ws, "turn_1", transcript="Stop please", drain="conversation.item.input_audio_transcription.completed"
        )
        assert st.suspended is None and st.retained_audio is None
        unit.text_prompt_queue.get(timeout=1)
        unit.service.close_pending_responses(sid)

        # Audio outside the conversation plays, and a cough interrupts it.
        ws.send_json({"type": "response.create", "response": {"conversation": "none", "instructions": "Say hi."}})
        _drain_until(ws, "response.created")
        request = unit.text_prompt_queue.get(timeout=1)
        unit.output_queue.put(AssistantOutputEvent(text="Hi there, how are you?", response_key=request.response_key))
        unit.output_queue.put(AudioOutput(audio=_tone(RATE * 3), response_key=request.response_key))
        unit.output_queue.put(AssistantResponseDoneEvent(response_key=request.response_key))
        unit.output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, response_key=request.response_key))
        _drain_until(ws, "response.done")
        _start_cough(unit, ws, sid, "turn_2")
        assert st.suspended is None
        events = _finish_cough(unit, ws, "turn_2", drain="conversation.item.input_audio_transcription.completed")
        assert "response.created" not in _types(events)
        assert [m["content"] for m in chat.to_transformers_chat()[1:]] == ["Old reply", "Stop please"]


def test_speech_answered_without_a_transcript_always_interrupts() -> None:
    # With audio sent straight to the model there is no transcript to dismiss the turn with.
    with _ws_session() as (unit, ws, sid):
        st = unit.service._state(sid)
        _stream(unit, "rk", "Speaking.")
        _drain_until(ws, "response.output_audio.delta")
        gen = unit.cancel_scope.generation
        _start_cough(unit, ws, sid, "turn_a")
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
    with _ws_session(min_words=0) as (unit, ws, sid):
        st = unit.service._state(sid)
        _stream(unit, "rk", "Default mode.", samples=RATE)
        _drain_until(ws, "response.output_audio.delta")
        gen = unit.cancel_scope.generation
        assert st.retained_audio is None
        _start_cough(unit, ws, sid, "turn_d")
        _wait_for(lambda: unit.cancel_scope.generation == gen + 1)
        assert st.suspended is None and "rk" in st.closed_response_keys


def test_fully_played_reply_is_not_replayed() -> None:
    with _ws_session() as (unit, ws, sid):
        st = unit.service._state(sid)
        chat = st.runtime_config.chat
        chat.add_item(make_user_message("Say it."))
        full = _queue_reply(unit, sid, "rk", [("All of it was heard.", _tone(RATE))])
        item_1 = _added_id(_drain_until(ws, "response.done"))
        # The server's estimate says audio was still playing; the client reports it had all played.
        _start_cough(unit, ws, sid, "turn_e", item_id=item_1, played_ms=1000)
        events = _finish_cough(unit, ws, "turn_e", drain="conversation.item.input_audio_transcription.completed")
        _wait_for(lambda: st.suspended is None)
        assert "response.created" not in _types(events) and not st.in_response
        assert chat.to_transformers_chat()[1:] == [{"role": "assistant", "content": full}]


# ── Replies the interruption caught before any audio, or with tools ────────


def test_cough_before_the_first_audio_keeps_the_whole_reply() -> None:
    with _ws_session() as (unit, ws, sid):
        chat = unit.service._state(sid).runtime_config.chat
        chat.add_item(make_user_message("Say hi."))
        _stream(unit, "rk", "Hello there!", samples=0)
        _drain_until(ws, "response.output_audio_transcript.delta")

        _start_cough(unit, ws, sid, "turn_z")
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
    with _ws_session() as (unit, ws, sid):
        st = unit.service._state(sid)
        chat = st.runtime_config.chat
        unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_1", turn_revision=0))
        unit.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_1", turn_revision=0, duration_s=1.0))
        unit.text_output_queue.put(
            TranscriptionCompletedEvent(transcript="Tell me a story.", turn_id="turn_1", turn_revision=0)
        )
        _drain_until(ws, "conversation.item.input_audio_transcription.completed")
        first = unit.text_prompt_queue.get(timeout=1)
        assert st.response_pending and first.response_key in st.pending_response_keys

        _start_cough(unit, ws, sid, "turn_2")
        _wait_for(lambda: first.response_key in st.closed_response_keys)
        assert st.suspended is not None and st.suspended.reissue and unit.text_prompt_queue.empty()

        resumed = _finish_cough(unit, ws, "turn_2", drain="response.created")
        assert _types(resumed)[:4] == [*INPUT_LIFECYCLE, "conversation.item.input_audio_transcription.completed"]
        again = unit.text_prompt_queue.get(timeout=1)
        assert again.response_key != first.response_key and st.in_response and st.suspended is None
        assert _history(chat) == [("user", None, "Tell me a story.")]


def test_queued_reply_keeps_its_detected_language_when_requested_again() -> None:
    with _ws_session() as (unit, ws, sid):
        unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_1", turn_revision=0))
        unit.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_1", turn_revision=0, duration_s=1.0))
        unit.text_output_queue.put(
            TranscriptionCompletedEvent(
                transcript="Raconte-moi une histoire.", language_code="fr", turn_id="turn_1", turn_revision=0
            )
        )
        _drain_until(ws, "conversation.item.input_audio_transcription.completed")
        assert unit.text_prompt_queue.get(timeout=1).language_code == "fr"
        _start_cough(unit, ws, sid, "turn_2")
        _finish_cough(unit, ws, "turn_2", drain="response.created")
        assert unit.text_prompt_queue.get(timeout=1).language_code == "fr"


def test_requested_response_without_output_is_requested_again() -> None:
    with _ws_session() as (unit, ws, sid):
        st = unit.service._state(sid)
        st.runtime_config.chat.add_item(make_user_message("Greet me."))
        ws.send_json({"type": "response.create", "response": {"instructions": "Be brief."}})
        _drain_until(ws, "response.created")
        first = unit.text_prompt_queue.get(timeout=1)

        cut = _start_cough(unit, ws, sid, "turn_g")
        assert any(ev["type"] == "response.done" and ev["response"]["status"] == "cancelled" for ev in cut)
        resumed = _finish_cough(unit, ws, "turn_g", drain="response.created")
        again = unit.text_prompt_queue.get(timeout=1)
        assert again.response_key != first.response_key and again.response.instructions == "Be brief."
        assert resumed[-1]["response"]["status"] == "in_progress" and st.in_response

    # Real words instead: the interruption stands and only the user's turn is answered.
    with _ws_session() as (unit, ws, sid):
        st = unit.service._state(sid)
        ws.send_json({"type": "response.create"})
        _drain_until(ws, "response.created")
        unit.text_prompt_queue.get(timeout=1)
        _start_cough(unit, ws, sid, "turn_g")
        _finish_cough(
            unit, ws, "turn_g", transcript="Never mind.", drain="conversation.item.input_audio_transcription.completed"
        )
        _wait_for(lambda: not unit.text_prompt_queue.empty())
        assert unit.text_prompt_queue.get(timeout=1).turn_id == "turn_g" and unit.text_prompt_queue.empty()
        assert st.suspended is None


def test_resumed_reply_keeps_the_format_voice_and_metadata_it_was_requested_with() -> None:
    def audio_s(events: list[dict]) -> float:
        pcm = b"".join(base64.b64decode(ev["delta"]) for ev in events if ev["type"] == "response.output_audio.delta")
        return len(pcm) / 2 / 24_000

    with _ws_session() as (unit, ws, sid):
        unit.service._state(sid).runtime_config.chat.add_item(make_user_message("Quiz me."))
        ws.send_json(
            {
                "type": "response.create",
                "response": {
                    "audio": {"output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "coral"}},
                    "metadata": {"tag": "quiz"},
                },
            }
        )
        _drain_until(ws, "response.created")
        rk = unit.text_prompt_queue.get(timeout=1).response_key
        # The reply finishes generating before the client has played it.
        _queue_reply(unit, sid, rk, [("First half here.", _tone(RATE * 2)), ("Second half.", _tone(RATE * 2))])
        first = _drain_until(ws, "response.done")
        assert audio_s(first) == pytest.approx(4.0, abs=0.01)

        _start_cough(unit, ws, sid, "turn_f", item_id=_added_id(first), played_ms=2000)
        resumed = _finish_cough(unit, ws, "turn_f")
        created = next(ev["response"] for ev in resumed if ev["type"] == "response.created")
        assert created["metadata"] == {"tag": "quiz"} and created["audio"]["output"]["voice"] == "coral"
        assert 2.0 <= audio_s(resumed) <= 2.65


def _tool_part() -> AssistantToolCallPart:
    return AssistantToolCallPart(
        tool=ResponseFunctionToolCall(
            id="fc_score", type="function_call", call_id="call_score", name="get_score", arguments='{"user":"a"}'
        )
    )


def _queue_tool_call(unit, rk: str, *, turn=None, seq: int = 1) -> None:
    """A tool call reaches the service early on the side channel and again in order."""
    t_id, t_rev = turn or (None, None)
    gen = unit.cancel_scope.generation
    unit.text_output_queue.put(
        AssistantToolCallReadyEvent(
            part=_tool_part(),
            output_sequence=seq,
            turn_id=t_id,
            turn_revision=t_rev,
            cancel_generation=gen,
            response_key=rk,
        )
    )
    unit.output_queue.put(
        AssistantOutputEvent(
            parts=[_tool_part()],
            output_sequence=seq,
            turn_id=t_id,
            turn_revision=t_rev,
            cancel_generation=gen,
            response_key=rk,
        )
    )


def test_tool_call_generated_during_the_check_is_delivered_once_on_resume() -> None:
    with _ws_session(speculative=True) as (unit, ws, sid):
        chat = unit.service._state(sid).runtime_config.chat
        chat.add_item(make_user_message("Check my score."))
        turns = unit.service.speculative_turns
        t0, r0 = turns.start_turn()
        turns.segment_finalized(500, output_hold_ms=0)
        _stream(unit, "rk", "Checking your score.", samples=RATE, turn=(t0, r0), seq=0)
        _drain_until(ws, "response.output_audio.delta")

        t1, r1 = turns.start_turn()
        _start_cough(unit, ws, sid, t1, rev=r1)
        _queue_tool_call(unit, "rk", turn=(t0, r0))
        _finish_stream(unit, "rk", turn=(t0, r0))
        turns.segment_finalized(1000, output_hold_ms=0)
        resumed = _finish_cough(unit, ws, t1, rev=r1)
        calls = [ev for ev in resumed if ev["type"] == "response.function_call_arguments.done"]
        assert len(calls) == 1 and calls[0]["call_id"] == "call_score" and calls[0]["name"] == "get_score"
        assert _types(resumed).index("response.created") < _types(resumed).index(calls[0]["type"])
        assert [item["type"] for item in resumed[-1]["response"]["output"]] == ["message", "function_call"]

        # Its output attaches, and a model sees the speech and the call as one turn.
        ws.send_json(
            {
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": "call_score", "output": '{"score": 10}'},
            }
        )
        assert _drain_until(ws, "conversation.item.created")[-1]["item"]["call_id"] == "call_score"
        rendered = chat.to_transformers_chat()
        assert [m["role"] for m in rendered] == ["user", "assistant", "tool"]
        assert rendered[1]["content"] == "Checking your score." and len(rendered[1]["tool_calls"]) == 1


def test_tool_output_during_a_resumed_reply_does_not_start_the_follow_up_early() -> None:
    # A resumed reply's speech enters history when its response ends. A
    # follow-up generated before then would not see what was just said.
    with _ws_session(speculative=True) as (unit, ws, sid):
        st = unit.service._state(sid)
        chat = st.runtime_config.chat
        chat.add_item(make_user_message("Check my score."))
        turns = unit.service.speculative_turns
        t0, r0 = turns.start_turn()
        turns.segment_finalized(500, output_hold_ms=0)
        _stream(unit, "rk", "Checking your score.", samples=RATE, turn=(t0, r0), seq=0)
        item_1 = _added_id(_drain_until(ws, "response.output_audio.delta"))

        t1, r1 = turns.start_turn()
        _start_cough(unit, ws, sid, t1, rev=r1, item_id=item_1, played_ms=500)
        _queue_tool_call(unit, "rk", turn=(t0, r0))
        unit.text_output_queue.put(
            ResponseGenerationDoneEvent(response_key="rk", call_ids=["call_score"], turn_id=t0, turn_revision=r0)
        )
        turns.segment_finalized(1000, output_hold_ms=0)
        _finish_cough(unit, ws, t1, rev=r1, drain="response.function_call_arguments.done")
        _wait_for(lambda: "rk" in st.generation_done_tool_calls)
        # The client answers the call while the reply's audio is still going out.
        ws.send_json(
            {
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": "call_score", "output": '{"score": 10}'},
            }
        )
        _wait_for(lambda: any(item.type == "function_call_output" for item in chat.buffer))
        assert st.tool_followup_prefetch_request is None and unit.text_prompt_queue.empty()

        _finish_stream(unit, "rk", turn=(t0, r0))
        _drain_until(ws, "response.done")
        rendered = chat.to_transformers_chat()
        assert [m["role"] for m in rendered] == ["user", "assistant", "tool"]
        assert rendered[1]["content"] == "Checking your score." and len(rendered[1]["tool_calls"]) == 1


def test_tool_call_generated_during_a_real_interruption_is_never_delivered() -> None:
    with _ws_session() as (unit, ws, sid):
        chat = unit.service._state(sid).runtime_config.chat
        _stream(unit, "rk", "Checking...", samples=RATE, seq=0)
        _drain_until(ws, "response.output_audio.delta")
        gen = unit.cancel_scope.generation
        _start_cough(unit, ws, sid, "turn_td")
        _queue_tool_call(unit, "rk")
        time.sleep(0.05)
        events = _finish_cough(
            unit, ws, "turn_td", transcript="Never mind", drain="conversation.item.input_audio_transcription.completed"
        )
        assert "response.function_call_arguments.done" not in _types(events)
        assert not any(getattr(item, "call_id", None) == "call_score" for item in chat.buffer)
        assert unit.cancel_scope.generation == gen + 1


def test_reply_that_delivered_a_tool_call_is_interrupted_as_usual() -> None:
    with _ws_session() as (unit, ws, sid):
        st = unit.service._state(sid)
        _stream(unit, "rk", "Checking your score.", samples=RATE, seq=0)
        _queue_tool_call(unit, "rk")
        _drain_until(ws, "response.function_call_arguments.done")
        gen = unit.cancel_scope.generation
        _start_cough(unit, ws, sid, "turn_t")
        _wait_for(lambda: unit.cancel_scope.generation == gen + 1)
        assert st.suspended is None and "rk" in st.closed_response_keys


def test_finished_reply_that_ended_in_a_tool_call_is_not_replayed() -> None:
    # The client is running the call: its output, not a replay, carries the conversation on.
    with _ws_session() as (unit, ws, sid):
        st = unit.service._state(sid)
        _stream(unit, "rk", "Checking your score right now.", samples=RATE * 3, seq=0)
        _queue_tool_call(unit, "rk")
        _finish_stream(unit, "rk")
        _drain_until(ws, "response.done")
        assert st.retained_audio is None
        _start_cough(unit, ws, sid, "turn_t")
        assert st.suspended is None


# ── Repeated coughs, long replies, playback reports ────────────────────────


def test_second_cough_during_the_replay_resumes_again() -> None:
    three = [
        ("First sentence.", _tone(RATE * 2)),
        ("Middle sentence.", _tone(RATE * 2)),
        ("Last one.", _tone(RATE * 2)),
    ]
    with _ws_session() as (unit, ws, sid):
        chat = unit.service._state(sid).runtime_config.chat
        chat.add_item(make_user_message("Three sentences."))
        full = _queue_reply(unit, sid, "rk", three)
        item_1 = _added_id(_drain_until(ws, "response.done"))
        _start_cough(unit, ws, sid, "turn_a", item_id=item_1, played_ms=2000)
        first = _finish_cough(unit, ws, "turn_a")
        item_2 = _added_id(first)
        lead_in_ms = round((_replayed_s(first) - 4.0) * 1000)
        # The second item played its lead-in and all of the middle sentence.
        _start_cough(unit, ws, sid, "turn_b", item_id=item_2, played_ms=lead_in_ms + 2000)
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


def test_second_cough_before_the_new_item_plays_keeps_one_assistant_message() -> None:
    # Nothing of the second item was heard, so the third carries on from the
    # first: a model must still be shown one assistant message.
    with _ws_session() as (unit, ws, sid):
        chat = unit.service._state(sid).runtime_config.chat
        chat.add_item(make_user_message("Count."))
        full = _queue_reply(unit, sid, "rk", [("One two", _tone(RATE * 2)), ("three four.", _tone(RATE * 2))])
        item_1 = _added_id(_drain_until(ws, "response.done"))
        _start_cough(unit, ws, sid, "turn_a", item_id=item_1, played_ms=2000)
        item_2 = _added_id(_finish_cough(unit, ws, "turn_a"))
        _start_cough(unit, ws, sid, "turn_b", item_id=item_2, played_ms=0)
        _finish_cough(unit, ws, "turn_b")
        assert chat.to_transformers_chat()[1:] == [{"role": "assistant", "content": full}]

    # The same while the reply is still generating.
    with _ws_session() as (unit, ws, sid):
        chat = unit.service._state(sid).runtime_config.chat
        chat.add_item(make_user_message("Count."))
        _stream(unit, "rk", "One two", seq=0)
        item_1 = _added_id(_drain_until(ws, "response.output_audio.delta"))
        _start_cough(unit, ws, sid, "turn_a", item_id=item_1, played_ms=2000)
        _stream(unit, "rk", "three four.", seq=1)
        item_2 = _added_id(_finish_cough(unit, ws, "turn_a", drain="response.output_audio.delta"))
        _start_cough(unit, ws, sid, "turn_b", item_id=item_2, played_ms=0)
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


def test_speech_during_the_replay_does_not_wait_for_all_of_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _slow_connection(monkeypatch)
    with _ws_session() as (unit, ws, sid):
        chat = unit.service._state(sid).runtime_config.chat
        chat.add_item(make_user_message("A long story."))
        full = _queue_reply(
            unit, sid, "rk", [("Opening words here.", _tone(RATE * 2)), ("The long rest.", _tone(RATE * 20))]
        )
        item_1 = _added_id(_drain_until(ws, "response.done", timeout_s=10))
        _start_cough(unit, ws, sid, "turn_a", item_id=item_1, played_ms=1000)
        first = _finish_cough(unit, ws, "turn_a", drain="response.output_audio.delta")
        item_2 = _added_id(first)

        # Speech starts while 21 s of the reply are still being sent again.
        unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_b", turn_revision=0))
        first += _drain_until(ws, "input_audio_buffer.speech_started")
        assert _replayed_s(first) < 5.0
        assert first[-2]["type"] == "response.done" and first[-2]["response"]["status"] == "cancelled"

        # It was noise again. What was sent is replayed from where the client
        # stopped, and what was not sent yet follows: nothing is skipped.
        _truncate(ws, item_2, 200)
        _wait_for(lambda: unit.service._state(sid).assistant_audio_cuts.get(item_2) == RATE // 5)
        second = _finish_cough(unit, ws, "turn_b", drain=None) or _drain_until(ws, "response.done", timeout_s=10)
        assert second[-1]["response"]["status"] == "completed"
        assert _replayed_s(second) >= 20.8
        assert chat.to_transformers_chat()[1:] == [{"role": "assistant", "content": full}]


def test_noise_during_the_replay_of_a_reply_still_generating_skips_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    _slow_connection(monkeypatch)
    with _ws_session() as (unit, ws, sid):
        chat = unit.service._state(sid).runtime_config.chat
        chat.add_item(make_user_message("A long story."))
        _stream(unit, "rk", "Opening words here.", samples=RATE * 20, seq=0)
        item_1 = _added_id(_drain_until(ws, "response.output_audio.delta"))
        _start_cough(unit, ws, sid, "turn_a", item_id=item_1, played_ms=10_000)
        _stream(unit, "rk", "Held meanwhile.", samples=RATE, seq=1)
        first = _finish_cough(unit, ws, "turn_a", drain="response.output_audio.delta")
        item_2 = _added_id(first)

        unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_b", turn_revision=0))
        first += _drain_until(ws, "input_audio_buffer.speech_started")
        assert _replayed_s(first) < 5.0
        _truncate(ws, item_2, 200)
        _wait_for(lambda: unit.service._state(sid).assistant_audio_cuts.get(item_2) == RATE // 5)
        _stream(unit, "rk", "And the end.", samples=RATE, seq=2)
        _finish_stream(unit, "rk")
        second = _finish_cough(unit, ws, "turn_b", drain=None) or _drain_until(ws, "response.done", timeout_s=10)
        assert second[-1]["response"]["status"] == "completed"
        # The 10 s left of the first sentence, less what was heard of its replay, then both later ones.
        assert 11.8 <= _replayed_s(second) <= 12.65
        assert _transcript(first + second).split() == "words here. Held meanwhile. And the end.".split()
        assert chat.to_transformers_chat()[1]["content"] == "Opening words here. Held meanwhile. And the end."


@pytest.mark.parametrize("how", ["speech", "response.cancel"])
def test_replay_is_cancelled_like_live_output(monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    _slow_connection(monkeypatch)
    with _ws_session(min_words=2) as (unit, ws, sid):
        st = unit.service._state(sid)
        chat = st.runtime_config.chat
        chat.add_item(make_user_message("A long story."))
        _queue_reply(unit, sid, "rk", [("Opening words here.", _tone(RATE * 2)), ("The long rest.", _tone(RATE * 20))])
        item_1 = _added_id(_drain_until(ws, "response.done", timeout_s=10))
        _start_cough(unit, ws, sid, "turn_a", item_id=item_1, played_ms=1000)
        _finish_cough(unit, ws, "turn_a", transcript="Oh.", drain="response.output_audio.delta")
        gen = unit.cancel_scope.generation

        if how == "speech":
            _start_cough(unit, ws, sid, "turn_b")
            _finish_cough(
                unit,
                ws,
                "turn_b",
                transcript="Stop it please",
                drain="conversation.item.input_audio_transcription.completed",
            )
            _wait_for(lambda: not unit.text_prompt_queue.empty())
            rk = unit.text_prompt_queue.get(timeout=1).response_key
        else:
            ws.send_json({"type": "response.cancel"})
            assert _drain_until(ws, "response.done")[-1]["response"]["status"] == "cancelled"
            rk = "rk_next"
        # The rest of the replay is dropped, and its end marker settles the
        # cancellation as a cancelled generation's does.
        _wait_for(lambda: unit.cancel_scope.generation == gen + 1 and not unit.cancel_scope.discarding)
        assert st.suspended is None and st.retained_audio is None and not st.in_response
        _queue_reply(unit, sid, rk, [("Stopped.", _tone(RATE))])
        answer = _drain_until(ws, "response.done")
        assert _transcript(answer) == "Stopped." and _replayed_s(answer) == pytest.approx(1.0)
        assert "The long rest." not in " ".join(str(message["content"]) for message in chat.to_transformers_chat())


def test_noise_before_the_resumed_reply_has_new_output_keeps_its_generation() -> None:
    with _ws_session() as (unit, ws, sid):
        st = unit.service._state(sid)
        chat = st.runtime_config.chat
        chat.add_item(make_user_message("Tell me a story."))
        _stream(unit, "rk", "Once upon a time.", seq=0)
        item_1 = _added_id(_drain_until(ws, "response.output_audio.delta"))
        gen = unit.cancel_scope.generation
        # Noise in a gap of the speech synthesis: the client had played all that was delivered,
        # so the resumed response opens with nothing to send yet.
        _start_cough(unit, ws, sid, "turn_a", item_id=item_1, played_ms=2000)
        _finish_cough(unit, ws, "turn_a", drain="response.created")

        # More noise before the next sentence arrives: the generation is kept, not started over.
        _start_cough(unit, ws, sid, "turn_b")
        assert st.suspended is not None and st.suspended.response_key == "rk" and not st.suspended.reissue
        assert unit.cancel_scope.generation == gen
        _stream(unit, "rk", "There was a fox.", samples=RATE, seq=1)
        _finish_stream(unit, "rk")
        resumed = _finish_cough(unit, ws, "turn_b")
        assert _transcript(resumed) == "There was a fox." and resumed[-1]["response"]["status"] == "completed"
        assert unit.text_prompt_queue.empty()
        assert chat.to_transformers_chat()[1:] == [
            {"role": "assistant", "content": "Once upon a time. There was a fox."}
        ]


def test_playback_report_for_the_cut_item_after_resume_is_ignored() -> None:
    # Playback carried on in the new item, so the old one's cut is final:
    # a late report must not open a gap or an overlap between the two.
    with _ws_session() as (unit, ws, sid):
        chat = unit.service._state(sid).runtime_config.chat
        chat.add_item(make_user_message("What is the code?"))
        full = _queue_reply(unit, sid, "rk", [("The code is seven", _tone(RATE * 2)), ("seven nine.", _tone(RATE * 2))])
        item_1 = _added_id(_drain_until(ws, "response.done"))
        _start_cough(unit, ws, sid, "turn_r", item_id=item_1, played_ms=3000)
        item_2 = _added_id(_finish_cough(unit, ws, "turn_r"))
        assert chat.to_transformers_chat()[1]["content"] == full == "The code is seven seven nine."

        _truncate(ws, item_1, 1000)
        assert _retrieve(ws, item_1)["content"][0]["transcript"] == "The code is seven seven"
        assert _retrieve(ws, item_2)["content"][0]["transcript"] == "nine."
        assert chat.to_transformers_chat()[1]["content"] == full


def test_playback_report_after_the_servers_estimate_ran_out_still_resumes() -> None:
    # The server assumes playback starts when audio is sent. A client that
    # buffers plays later, and its own report says what was left.
    two = [("One two three", _tone(RATE)), ("four five six.", _tone(RATE))]
    with _ws_session() as (unit, ws, sid):
        st = unit.service._state(sid)
        chat = st.runtime_config.chat
        chat.add_item(make_user_message("Count."))
        full = _queue_reply(unit, sid, "rk", two)
        item_1 = _added_id(_drain_until(ws, "response.done"))
        unit.session.transport._playback_end = 0.0  # By the server's clock all of it has played.

        unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_p", turn_revision=0))
        _drain_until(ws, "input_audio_buffer.speech_started")
        assert st.suspended is None
        _truncate(ws, item_1, 1000)
        _wait_for(lambda: st.suspended is not None)
        assert _transcript(_finish_cough(unit, ws, "turn_p")) == "four five six."
        assert chat.to_transformers_chat()[1:] == [{"role": "assistant", "content": full}]

    # A report that comes once the turn is answered resumes nothing.
    with _ws_session() as (unit, ws, sid):
        st = unit.service._state(sid)
        _queue_reply(unit, sid, "rk", two)
        item_1 = _added_id(_drain_until(ws, "response.done"))
        unit.session.transport._playback_end = 0.0
        unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_p", turn_revision=0))
        _finish_cough(
            unit, ws, "turn_p", transcript="Go on.", drain="conversation.item.input_audio_transcription.completed"
        )
        _truncate(ws, item_1, 1000)
        _retrieve(ws, item_1)
        assert st.suspended is None and st.retained_audio is None


@pytest.mark.parametrize("estimate_ran_out", [True, False])
def test_one_word_answer_after_the_reply_was_fully_played_is_answered(estimate_ran_out: bool) -> None:
    # Below the word count, but nothing of the reply was left to carry on:
    # the turn is an answer, not an interruption.
    with _ws_session(min_words=2) as (unit, ws, sid):
        st = unit.service._state(sid)
        chat = st.runtime_config.chat
        chat.add_item(make_user_message("Ready?"))
        full = _queue_reply(unit, sid, "rk", [("Shall we start now?", _tone(RATE))])
        item_1 = _added_id(_drain_until(ws, "response.done"))
        if estimate_ran_out:
            unit.session.transport._playback_end = 0.0
        unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_y", turn_revision=0))
        _drain_until(ws, "input_audio_buffer.speech_started")
        _truncate(ws, item_1, 1000)  # The client had played all of it.
        _retrieve(ws, item_1)
        _finish_cough(
            unit, ws, "turn_y", transcript="Yes.", drain="conversation.item.input_audio_transcription.completed"
        )
        _wait_for(lambda: not unit.text_prompt_queue.empty())
        assert unit.text_prompt_queue.get(timeout=1).turn_id == "turn_y" and st.suspended is None
        assert [message["content"] for message in chat.to_transformers_chat()] == ["Ready?", full, "Yes."]


def test_long_reply_resumes_from_where_the_client_stopped() -> None:
    # 130 s were sent ahead of playback and the client played one: nothing unheard is skipped.
    with _ws_session() as (unit, ws, sid):
        chat = unit.service._state(sid).runtime_config.chat
        chat.add_item(make_user_message("A long story."))
        full = _queue_reply(
            unit, sid, "rk", [("Opening words here.", _tone(RATE * 2)), ("The rest.", _tone(RATE * 128))]
        )
        item_1 = _added_id(_drain_until(ws, "response.done", timeout_s=20))
        _start_cough(unit, ws, sid, "turn_l", item_id=item_1, played_ms=1000)
        resumed = _finish_cough(unit, ws, "turn_l", drain=None) or _drain_until(ws, "response.done", timeout_s=20)
        assert 129.0 <= _replayed_s(resumed) <= 129.6
        assert chat.to_transformers_chat()[1:] == [{"role": "assistant", "content": full}]


def test_audio_older_than_the_retained_window_is_not_replayed_in_part(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(false_interruption, "MAX_RETAINED_AUDIO_SAMPLES", RATE * 2)
    with _ws_session() as (unit, ws, sid):
        st = unit.service._state(sid)
        _queue_reply(unit, sid, "rk", [("Opening words here.", _tone(RATE * 2)), ("The rest.", _tone(RATE * 4))])
        item_1 = _added_id(_drain_until(ws, "response.done"))
        assert st.retained_audio.start == RATE * 4
        # The client stopped at 1 s, before the oldest retained sample.
        _start_cough(unit, ws, sid, "turn_l", item_id=item_1, played_ms=1000)
        events = _finish_cough(unit, ws, "turn_l", drain="conversation.item.input_audio_transcription.completed")
        _wait_for(lambda: st.suspended is None)
        assert "response.created" not in _types(events) and not st.in_response

    # A word below the count is then answered like any turn: the reply cannot carry on in its place.
    with _ws_session(min_words=2) as (unit, ws, sid):
        st = unit.service._state(sid)
        chat = st.runtime_config.chat
        _queue_reply(unit, sid, "rk", [("Opening words here.", _tone(RATE * 2)), ("The rest.", _tone(RATE * 4))])
        item_1 = _added_id(_drain_until(ws, "response.done"))
        _start_cough(unit, ws, sid, "turn_l", item_id=item_1, played_ms=1000)
        _finish_cough(
            unit, ws, "turn_l", transcript="Wait", drain="conversation.item.input_audio_transcription.completed"
        )
        _wait_for(lambda: not unit.text_prompt_queue.empty())
        assert unit.text_prompt_queue.get(timeout=1).turn_id == "turn_l" and st.suspended is None
        assert _history(chat)[-1] == ("user", None, "Wait")


def test_recovery_enabled_mid_reply_applies_once_its_audio_is_covered() -> None:
    with _ws_session(min_words=0) as (unit, ws, sid):
        st = unit.service._state(sid)
        _stream(unit, "rk", "First two seconds.")
        item_1 = _added_id(_drain_until(ws, "response.output_audio.delta"))
        ws.send_json(_td_update(min_interruption_words=1, false_interruption_timeout_ms=1500))
        updated = _drain_until(ws, "session.updated")[-1]["session"]["audio"]["input"]["turn_detection"]
        assert updated["min_interruption_words"] == 1 and updated["false_interruption_timeout_ms"] == 1500
        _stream(unit, "rk", "Last two seconds.")
        _finish_stream(unit, "rk")
        _drain_until(ws, "response.done")
        assert st.retained_audio.start == RATE * 2  # Retained from the opt-in on.

        # Cut inside the retained part: recoverable.
        _start_cough(unit, ws, sid, "turn_m", item_id=item_1, played_ms=3000)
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
    for bad in ({"min_interruption_words": -1}, {"min_interruption_words": True}, {"false_interruption_timeout_ms": 0}):
        bad_event = unit.service.parse_client_event(_td_update(**bad))
        assert bad_event is not None
        assert unit.service.handle_session_update(sid_a, bad_event).error.type == "invalid_request_error"


def test_resumed_reply_that_hits_the_token_limit_is_kept_as_incomplete() -> None:
    with _ws_session() as (unit, ws, sid):
        chat = unit.service._state(sid).runtime_config.chat
        chat.add_item(make_user_message("Keep going."))
        _stream(unit, "rk", "Opening line.")
        _drain_until(ws, "response.output_audio.delta")
        _start_cough(unit, ws, sid, "turn_i")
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
                session = unit.session
                assert session is not None
                sid = session.session_id
                _stream(unit, "rk", "A long reply.")
                _drain_until(ws, "response.output_audio.delta")
                gen = unit.cancel_scope.generation
                _start_cough(unit, ws, sid, "turn_x")
                assert unit.service._state(sid).suspended is not None
            # The client is gone. What the generation still emits must not
            # stand in the way of the session end that frees the pipeline.
            _wait_for(lambda: session.released_at is not None)
            unit.output_queue.put(AudioOutput(audio=_tone(RATE), response_key="rk", cancel_generation=gen))
            unit.output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, response_key="rk", cancel_generation=gen))
            unit.output_queue.put(PipelineControlMessage(SESSION_END.kind, session_id=sid))
            _wait_for(lambda: unit.session is None)
    finally:
        stop_event.set()


@pytest.mark.asyncio
async def test_webrtc_audio_the_client_cleared_is_not_sent_again() -> None:
    from speech_to_speech.api.openai_realtime.webrtc_session import WEBRTC_SAMPLE_RATE, WebRTCSession

    unit = _make_unit(min_words=2)
    sid = unit.service.register()
    st = unit.service._state(sid)
    pc = Mock(sctp=None, close=AsyncMock())
    pc.getTransceivers.return_value = []
    rtc = WebRTCSession(pc, on_client_event=AsyncMock(), on_audio=Mock(), on_open=AsyncMock(), on_closed=Mock())
    unit.session = SessionState(transport=rtc, session_id=sid)
    chat = st.runtime_config.chat
    chat.add_item(make_user_message("Count."))
    stop_event = ThreadingEvent()
    app = router_module.create_app(pool=[unit], stop_event=stop_event)
    async with app.router.lifespan_context(app):
        _queue_reply(unit, sid, "rk", [("One two three", _tone(RATE * 2)), ("four five six.", _tone(RATE * 2))])
        await _await_for(lambda: "rk" in st.closed_response_keys)
        del rtc._track._buffer[: WEBRTC_SAMPLE_RATE * 2]  # The peer has played 1 s of the 4 s.
        # The user presses stop: the sequence the Realtime reference gives for cutting off audio.
        for event in ({"type": "response.cancel"}, {"type": "output_audio_buffer.clear"}):
            await router_module._dispatch_client_event(unit, sid, event, rtc, transport_kind="webrtc")
        assert rtc._track.buffered_bytes == 0 and st.retained_audio is None

        unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_k", turn_revision=0))
        unit.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_k", turn_revision=0, duration_s=0.3))
        unit.text_output_queue.put(TranscriptionCompletedEvent(transcript="Thanks.", turn_id="turn_k", turn_revision=0))
        await _await_for(lambda: not unit.text_prompt_queue.empty())
        assert unit.text_prompt_queue.get(timeout=1).turn_id == "turn_k"
        assert rtc._track.buffered_bytes == 0 and st.suspended is None and not st.in_response
        assert _history(chat)[-1] == ("user", None, "Thanks.")
        stop_event.set()
    await rtc.close()


@pytest.mark.asyncio
async def test_webrtc_and_websocket_resume_from_the_server_side_playback_position() -> None:
    from speech_to_speech.api.openai_realtime.webrtc_session import WEBRTC_SAMPLE_RATE, WebRTCSession

    # WebRTC: the track buffer is flushed by the cough and filled again by the replay.
    unit = _make_unit()
    sid = unit.service.register()
    st = unit.service._state(sid)
    pc = Mock(sctp=None, close=AsyncMock())
    pc.getTransceivers.return_value = []
    rtc = WebRTCSession(pc, on_client_event=AsyncMock(), on_audio=Mock(), on_open=AsyncMock(), on_closed=Mock())
    unit.session = SessionState(transport=rtc, session_id=sid)
    chat = st.runtime_config.chat
    chat.add_item(make_user_message("Hi"))
    stop_event = ThreadingEvent()
    app = router_module.create_app(pool=[unit], stop_event=stop_event)
    async with app.router.lifespan_context(app):
        text = _queue_reply(unit, sid, "rk_rtc", [("Hello there!", _tone(RATE * 2))])
        await _await_for(lambda: "rk_rtc" in st.closed_response_keys)
        assert rtc._track.buffered_bytes >= WEBRTC_SAMPLE_RATE * 2 * 1.9

        unit.text_output_queue.put(SpeechStartedEvent(turn_id="turn_rtc", turn_revision=0))
        await _await_for(lambda: st.suspended is not None)
        assert rtc._track.buffered_bytes == 0

        unit.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_rtc", turn_revision=0, duration_s=0.2))
        unit.text_output_queue.put(TranscriptionCompletedEvent(transcript="", turn_id="turn_rtc", turn_revision=0))
        await _await_for(lambda: st.suspended is None and not st.in_response)
        assert rtc._track.buffered_bytes >= WEBRTC_SAMPLE_RATE * 2 * 1.9
        assert _history(chat) == [("user", None, "Hi"), ("assistant", "completed", text)]
        stop_event.set()
    await rtc.close()

    # WebSocket client that never reports playback: the server's estimate is used.
    clock_now = [100.0]

    class _FakeWS:
        application_state = WebSocketState.CONNECTED

        def __init__(self) -> None:
            self.sent: list[dict] = []

        async def send_json(self, data: dict) -> None:
            self.sent.append(data)

        async def close(self) -> None:
            pass

    unit2 = _make_unit()
    sid2 = unit2.service.register()
    st2 = unit2.service._state(sid2)
    fake_ws = _FakeWS()
    unit2.session = SessionState(transport=WebSocketTransport(fake_ws, clock=lambda: clock_now[0]), session_id=sid2)
    stop_event2 = ThreadingEvent()
    app2 = router_module.create_app(pool=[unit2], stop_event=stop_event2)
    async with app2.router.lifespan_context(app2):
        _queue_reply(unit2, sid2, "rk_est", [("Part one. Part two.", _tone(RATE * 4))])
        await _await_for(lambda: "rk_est" in st2.closed_response_keys)
        clock_now[0] += 2.0
        sent_before = len(fake_ws.sent)
        unit2.text_output_queue.put(SpeechStartedEvent(turn_id="turn_e", turn_revision=0))
        await _await_for(lambda: st2.suspended is not None)
        unit2.text_output_queue.put(SpeechStoppedEvent(turn_id="turn_e", turn_revision=0, duration_s=0.2))
        unit2.text_output_queue.put(TranscriptionCompletedEvent(transcript="", turn_id="turn_e", turn_revision=0))
        await _await_for(lambda: any(ev["type"] == "response.done" for ev in fake_ws.sent[sent_before:]))
        assert 2.0 <= _replayed_s(fake_ws.sent[sent_before:]) <= 2.65
        stop_event2.set()
