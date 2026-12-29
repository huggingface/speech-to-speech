"""Client-ended turns: ``turn_detection: null`` with ``input_audio_buffer.commit`` (#908).

The end-to-end tests run the real router, VAD handler, STT base handler and
notifier. The VAD model fails the test if it is ever asked about manual audio,
and the fake STT waits for each test to release its transcript, so ordering
does not depend on timing.
"""

import base64
import threading
from queue import Queue
from threading import Event

import numpy as np
import pytest
import torch
from starlette.testclient import TestClient

import speech_to_speech.api.openai_realtime.websocket_router as router_module
from speech_to_speech.api.openai_realtime.handlers import audio as audio_module
from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
from speech_to_speech.api.openai_realtime.service import CHUNK_SIZE_BYTES, RealtimeService
from speech_to_speech.api.openai_realtime.websocket_router import create_app
from speech_to_speech.pipeline.events import (
    AudioInputCompletedEvent,
    InputAudioCommittedEvent,
    TranscriptionCompletedEvent,
)
from speech_to_speech.pipeline.messages import (
    AUDIO_RESPONSE_DONE,
    AudioOutput,
    CommittedInputAudio,
    SpeechDetectionDisabled,
    Transcription,
    TranscriptionFailure,
    VADAudio,
)
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker, TurnPhase
from speech_to_speech.STT.base_stt_handler import BaseSTTHandler
from speech_to_speech.STT.transcription_notifier import TranscriptionNotifier
from speech_to_speech.VAD.vad_handler import VADHandler
from tests.openai_realtime.conftest import make_pipeline_unit
from tests.openai_realtime.realtime_contract import assert_openai_schema, parse_wire_events
from tests.test_vad_iterator import _FakeVADModel

SPEECH = [0.9] * 20
SILENCE = [0.1] * 10


def _pcm(samples: int, value: int = 1000) -> bytes:
    return np.full(samples, value, dtype="<i2").tobytes()


def _session_update(turn_detection) -> dict:
    return {
        "type": "session.update",
        "session": {"type": "realtime", "audio": {"input": {"turn_detection": turn_detection}}},
    }


def _update(service, conn_id, turn_detection) -> None:
    assert service.handle_session_update(conn_id, service.parse_client_event(_session_update(turn_detection))) is None


def _make_vad(monkeypatch, tracker, probabilities=(), text_output_queue=None, queue_in=None, queue_out=None, stop=None):
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: (_FakeVADModel(list(probabilities)), None))
    listening = Event()
    listening.set()
    return VADHandler(
        stop or Event(),
        queue_in or Queue(),
        queue_out or Queue(),
        setup_kwargs={
            "should_listen": listening,
            "speculative_turns": tracker,
            "text_output_queue": text_output_queue,
            "smart_turn": False,
        },
    )


# ── Session configuration ─────────────────────────────────────────────


def test_only_an_explicit_null_selects_manual_turns(service):
    conn_id = service.register()
    cfg = service._state(conn_id).runtime_config
    assert not cfg.manual_turn_detection
    assert cfg.create_response_enabled and cfg.interrupt_response_enabled

    # An update about something else says nothing about turn detection.
    other = {"type": "session.update", "session": {"type": "realtime", "audio": {"input": {}}}}
    assert service.handle_session_update(conn_id, service.parse_client_event(other)) is None
    assert not cfg.manual_turn_detection

    _update(service, conn_id, None)
    assert cfg.manual_turn_detection
    assert not cfg.create_response_enabled and not cfg.interrupt_response_enabled
    assert service.handle_session_update(conn_id, service.parse_client_event(other)) is None
    assert cfg.manual_turn_detection

    _update(service, conn_id, {"type": "server_vad"})
    assert not cfg.manual_turn_detection
    assert cfg.create_response_enabled and cfg.interrupt_response_enabled


# ── Input buffer ──────────────────────────────────────────────────────


@pytest.mark.parametrize("rate", [16000, 24000])
def test_commit_returns_all_appended_audio_once(service, conn_id, rate):
    _update(service, conn_id, None)
    # 150 ms is 2400 samples at 16 kHz, which is not a whole number of VAD chunks.
    assert service.append_pcm(conn_id, _pcm(rate * 150 // 1000), rate) == []
    assert service.handle_audio_commit(conn_id) == ([], None)
    first = service.take_committed_audio(conn_id)
    assert len(first.audio) == 2400 * 2
    assert first.commit_index == 1

    assert service.append_pcm(conn_id, _pcm(512, 7), 16000) == []
    assert service.handle_audio_commit(conn_id) == ([], None)
    second = service.take_committed_audio(conn_id)
    assert (second.audio, second.commit_index) == (_pcm(512, 7), 2)


def test_too_short_commit_is_rejected_and_keeps_the_audio(service, conn_id):
    _update(service, conn_id, None)
    service.append_pcm(conn_id, _pcm(256), 16000)
    _, error = service.handle_audio_commit(conn_id)
    assert error.error.type == "input_audio_buffer_commit_empty"
    service.append_pcm(conn_id, _pcm(256), 16000)
    assert service.handle_audio_commit(conn_id) == ([], None)
    assert service.take_committed_audio(conn_id).audio == _pcm(512)


def test_clear_drops_uncommitted_audio(service, conn_id):
    _update(service, conn_id, None)
    service.append_pcm(conn_id, _pcm(1000), 24000)
    cleared = service.handle_audio_clear(conn_id)
    assert cleared.type == "input_audio_buffer.cleared"
    assert_openai_schema([cleared])
    _, error = service.handle_audio_commit(conn_id)
    assert error.error.type == "input_audio_buffer_commit_empty"


def test_clear_is_accepted_with_server_vad(service, conn_id):
    # Open WebUI sends clear on mute with server VAD and ends the call on an error (#1030).
    service.append_pcm(conn_id, _pcm(700), 16000)
    cleared = service.handle_audio_clear(conn_id)
    assert cleared.type == "input_audio_buffer.cleared"
    assert_openai_schema([cleared])
    st = service._state(conn_id)
    assert st.audio_remainder == b""
    assert not st.audio_buffer_has_data


async def test_clear_with_server_vad_drops_audio_the_vad_has_not_read():
    unit = make_pipeline_unit()
    conn_id = unit.service.register()
    rt_cfg = unit.service._state(conn_id).runtime_config
    committed = CommittedInputAudio(audio=_pcm(512), commit_index=1, runtime_config=rt_cfg)
    unit.input_queue.put((_pcm(512), rt_cfg))
    unit.input_queue.put(committed)
    unit.input_queue.put((_pcm(512), rt_cfg))
    sent = []

    class _Transport:
        kind = "websocket"

        async def send_events(self, events):
            sent.extend(events)

    await router_module._dispatch_client_event(
        unit, conn_id, {"type": "input_audio_buffer.clear"}, _Transport(), transport_kind="websocket"
    )

    assert [event.type for event in sent] == ["input_audio_buffer.cleared"]
    assert unit.input_queue.get_nowait() is committed
    assert unit.input_queue.empty()


def test_uncommitted_audio_keeps_only_the_newest(service, conn_id, monkeypatch, caplog):
    monkeypatch.setattr(audio_module, "MAX_UNCOMMITTED_AUDIO_BYTES", 2 * CHUNK_SIZE_BYTES)
    _update(service, conn_id, None)
    for value in (1, 2, 3, 4):
        service.append_pcm(conn_id, _pcm(512, value), 16000)
    service.handle_audio_commit(conn_id)
    assert service.take_committed_audio(conn_id).audio == _pcm(512, 3) + _pcm(512, 4)
    assert caplog.text.count("Uncommitted input audio is full") == 1


@pytest.mark.parametrize("before,after", [(None, {"type": "server_vad"}), ({"type": "server_vad"}, None)])
def test_changing_mode_discards_uncommitted_audio(service, conn_id, before, after):
    _update(service, conn_id, before)
    service.append_pcm(conn_id, _pcm(700), 16000)
    _update(service, conn_id, after)
    _, error = service.handle_audio_commit(conn_id)
    assert error.error.type == "input_audio_buffer_commit_empty"


# ── VAD handler ───────────────────────────────────────────────────────


def test_committed_audio_becomes_one_final_turn_without_detection(monkeypatch):
    tracker, events = SpeculativeTurnTracker(), Queue()
    # The fake model has no probabilities left, so running it would raise.
    vad = _make_vad(monkeypatch, tracker, text_output_queue=events)
    cfg = RuntimeConfig()
    [audio] = vad.process(CommittedInputAudio(audio=_pcm(800), commit_index=1, runtime_config=cfg))
    assert (audio.mode, len(audio.audio), audio.processing_delay_s) == ("final", 800, 0.0)
    assert audio.runtime_config is cfg
    [committed] = events.queue
    assert isinstance(committed, InputAudioCommittedEvent)
    assert (committed.commit_index, committed.duration_s) == (1, 0.05)
    assert (committed.turn_id, committed.turn_revision) == (audio.turn_id, audio.turn_revision)

    # A quick second commit does not make the first one stale.
    [second] = vad.process(CommittedInputAudio(audio=_pcm(800), commit_index=2))
    assert second.turn_id != audio.turn_id
    assert tracker.is_latest(audio.turn_id, audio.turn_revision)
    assert tracker.is_latest(second.turn_id, second.turn_revision)


def test_committed_audio_reaches_streaming_stt_and_diarization(monkeypatch):
    calls = []

    class Sink:
        def start_turn(self, turn_id, revision):
            calls.append(("start", turn_id))

        def append_audio(self, audio):
            calls.append(("append", len(audio)))

        def commit_boundary(self, turn_id, revision):
            calls.append(("commit", turn_id))

    class Worker:
        def append_audio(self, audio, start_sample):
            calls.append(("speakers", len(audio), start_sample))

        def finalize(self, start_sample, end_sample):
            calls.append(("finalize", start_sample, end_sample))
            return self

        def with_prefix(self, prefix, offset):
            assert (prefix, offset) == (None, 0)
            return None

    vad = _make_vad(monkeypatch, SpeculativeTurnTracker())
    vad.streaming_stt_sink, vad.diarization_worker = Sink(), Worker()
    list(vad.process(CommittedInputAudio(audio=_pcm(512), commit_index=1)))
    calls.clear()
    list(vad.process(CommittedInputAudio(audio=_pcm(24000), commit_index=2)))
    assert calls == [
        ("start", "turn_2"),
        ("append", 32000),
        ("append", 16000),
        ("commit", "turn_2"),
        ("speakers", 24000, 512),
        ("finalize", 512, 24512),
    ]


def test_disabling_detection_closes_unfinished_speech(monkeypatch, runtime_config):
    tracker, events = SpeculativeTurnTracker(), Queue()
    service = RealtimeService(text_prompt_queue=Queue(), speculative_turns=tracker)
    conn_id = service.register()
    service._state(conn_id).runtime_config = runtime_config
    vad = _make_vad(monkeypatch, tracker, SPEECH + SPEECH + SILENCE, events)
    for _ in SPEECH:
        assert list(vad.process((_pcm(512), runtime_config))) == []
    _update(service, conn_id, None)
    assert list(vad.process(SpeechDetectionDisabled())) == []
    sent = [e for event in list(events.queue) for e in service.dispatch_pipeline_event(conn_id, event)]
    events.queue.clear()
    # The client sees the item it was told about close, with nothing heard.
    assert [event.type for event in sent] == [
        "input_audio_buffer.speech_started",
        "input_audio_buffer.speech_stopped",
        "input_audio_buffer.committed",
        "conversation.item.created",
        "conversation.item.input_audio_transcription.completed",
    ]
    assert sent[-1].transcript == ""
    assert tracker.phase is TurnPhase.CLOSED

    # Nothing is left to abandon, and detection works again when it returns.
    assert list(vad.process(SpeechDetectionDisabled())) == []
    assert events.empty()
    _update(service, conn_id, {"type": "server_vad"})
    audio = [out for _ in SPEECH + SILENCE for out in vad.process((_pcm(512), runtime_config))]
    assert [out.mode for out in audio] == ["final"]


# ── Service without an STT stage ──────────────────────────────────────


def test_direct_audio_commit_is_answered_only_on_request(conn_id, service, runtime_config, text_prompt_queue):
    _update(service, conn_id, None)
    service.append_pcm(conn_id, _pcm(512), 16000)
    service.handle_audio_commit(conn_id)
    committed = service.take_committed_audio(conn_id)
    turn = {"turn_id": "turn_1", "turn_revision": 0}
    create = service.parse_client_event({"type": "response.create"})
    assert service.handle_response_create(conn_id, create) is None
    service.dispatch_pipeline_event(
        conn_id, InputAudioCommittedEvent(commit_index=committed.commit_index, duration_s=0.032, **turn)
    )
    assert service.response.take_deferred_response(conn_id) is None
    service.dispatch_pipeline_event(
        conn_id,
        AudioInputCompletedEvent(
            audio=np.zeros(512, dtype=np.float32), audio_sample_rate=16000, audio_duration_s=0.032, **turn
        ),
    )
    assert text_prompt_queue.empty()
    [item] = runtime_config.chat.buffer
    assert item.content[0].type == "input_audio"
    assert service.response.take_deferred_response(conn_id) is create


def test_out_of_band_response_does_not_wait_for_speech(service, conn_id, text_prompt_queue):
    _update(service, conn_id, None)
    service.append_pcm(conn_id, _pcm(512), 16000)
    service.handle_audio_commit(conn_id)
    service.take_committed_audio(conn_id)
    event = service.parse_client_event(
        {"type": "response.create", "response": {"conversation": "none", "instructions": "Say hi."}}
    )
    assert service.handle_response_create(conn_id, event).type == "response.created"
    assert text_prompt_queue.qsize() == 1


def test_lost_transcript_does_not_hold_later_responses(service, conn_id):
    _update(service, conn_id, None)
    for index in (1, 2):
        service.append_pcm(conn_id, _pcm(512), 16000)
        service.handle_audio_commit(conn_id)
        service.take_committed_audio(conn_id)
        service.dispatch_pipeline_event(
            conn_id, InputAudioCommittedEvent(commit_index=index, turn_id=f"turn_{index}", turn_revision=0)
        )
    create = service.parse_client_event({"type": "response.create"})
    assert service.handle_response_create(conn_id, create) is None
    service.dispatch_pipeline_event(
        conn_id, TranscriptionCompletedEvent(transcript="Second", turn_id="turn_2", turn_revision=0)
    )
    assert service.response.take_deferred_response(conn_id) is create
    assert service._state(conn_id).unsettled_commits == {}


# ── End to end over the WebSocket ─────────────────────────────────────


class _ScriptedSTT(BaseSTTHandler):
    """Transcribes each turn with the next text the test puts on ``transcripts``."""

    def setup(self, speculative_turns, transcripts, heard):
        self.speculative_turns = speculative_turns
        self.transcripts = transcripts
        self.heard = heard

    def process(self, vad_audio: VADAudio):
        self.heard.append(len(vad_audio.audio))
        text = self.transcripts.get(timeout=5)
        if isinstance(text, Exception):
            yield TranscriptionFailure(
                message=str(text), turn_id=vad_audio.turn_id, turn_revision=vad_audio.turn_revision
            )
        else:
            yield Transcription.from_audio(vad_audio, text, "en")


class _Pipeline:
    def __init__(self, monkeypatch):
        self.stop = Event()
        self.transcripts, self.heard = Queue(), []
        tracker = SpeculativeTurnTracker()
        self.unit = make_pipeline_unit()
        self.unit.service.speculative_turns = tracker
        speech, texts = Queue(), Queue()
        vad = _make_vad(
            monkeypatch,
            tracker,
            SPEECH + SILENCE,
            self.unit.text_output_queue,
            self.unit.input_queue,
            speech,
            self.stop,
        )
        stt = _ScriptedSTT(self.stop, speech, texts, setup_args=(tracker, self.transcripts, self.heard))
        # SESSION_END travels on from here to the output queue, as it does through the real chain.
        notifier = TranscriptionNotifier(
            self.stop, texts, self.unit.output_queue, setup_args=(self.unit.text_output_queue,)
        )
        self.threads = [threading.Thread(target=handler.run, daemon=True) for handler in (vad, stt, notifier)]
        for thread in self.threads:
            thread.start()
        self.app = create_app(pool=[self.unit], stop_event=self.stop)

    def request(self):
        return self.unit.text_prompt_queue.get(timeout=5)

    def finish(self, request) -> None:
        self.unit.output_queue.put(
            AudioOutput(
                audio=AUDIO_RESPONSE_DONE,
                response_key=request.response_key,
                cancel_generation=self.unit.cancel_scope.generation,
            )
        )

    def close(self) -> None:
        self.stop.set()
        for thread in self.threads:
            thread.join(5)


@pytest.fixture
def pipeline(monkeypatch):
    pipeline = _Pipeline(monkeypatch)
    yield pipeline
    pipeline.close()


class _Client:
    def __init__(self, ws):
        self.ws = ws
        self.seen: list[dict] = []
        self.until("session.created")

    def send(self, event_type, **fields):
        self.ws.send_json({"type": event_type, **fields})

    def until(self, event_type) -> dict:
        while True:
            event = self.ws.receive_json()
            self.seen.append(event)
            if event["type"] == event_type:
                return event

    def types(self) -> list[str]:
        return [event["type"] for event in self.seen]

    def use_manual_turns(self):
        self.ws.send_json(_session_update(None))
        self.until("session.updated")
        self.seen.clear()

    def speak(self, samples=512 * 30):
        self.send("input_audio_buffer.append", audio=base64.b64encode(_pcm(samples)).decode())

    def pending_events(self) -> list[str]:
        """Return the events sent so far, using an unknown item as a marker."""
        start = len(self.seen)
        self.send("conversation.item.retrieve", item_id="marker")
        self.until("error")
        return self.types()[start:-1]


@pytest.fixture
def client(pipeline):
    with TestClient(pipeline.app) as test_client, test_client.websocket_connect("/v1/realtime") as ws:
        yield _Client(ws)


def _user_texts(request) -> list[str]:
    return [item.content[0].text for item in request.runtime_config.chat.buffer if item.role == "user"]


def test_push_to_talk_turn(client, pipeline):
    client.use_manual_turns()
    client.speak(16384)
    assert client.pending_events() == []
    # A push-to-talk client sends both at once; the answer must use this speech.
    client.seen.clear()
    client.send("input_audio_buffer.commit")
    client.send("response.create")
    client.until("conversation.item.created")
    assert client.pending_events() == []
    assert pipeline.unit.text_prompt_queue.empty()

    pipeline.transcripts.put("What time is it?")
    client.until("response.created")
    request = pipeline.request()
    assert _user_texts(request) == ["What time is it?"]
    pipeline.finish(request)
    assert client.until("response.done")["response"]["status"] == "completed"

    events = [event for event in client.seen if event["type"] != "error"]
    assert [event["type"] for event in events] == [
        "input_audio_buffer.committed",
        "conversation.item.created",
        "conversation.item.input_audio_transcription.completed",
        "response.created",
        "response.done",
    ]
    item_id = events[0]["item_id"]
    assert events[1]["item"]["id"] == events[2]["item_id"] == item_id
    assert events[2]["usage"]["seconds"] == pytest.approx(16384 / 16000)
    assert pipeline.heard == [16384]
    parse_wire_events(events)


def test_commit_alone_creates_no_response(client, pipeline):
    client.use_manual_turns()
    for text in ("First part.", "Second part."):
        client.speak()
        client.send("input_audio_buffer.commit")
        pipeline.transcripts.put(text)
        client.until("conversation.item.input_audio_transcription.completed")
    assert client.pending_events() == []
    assert pipeline.unit.text_prompt_queue.empty()

    client.send("response.create")
    client.until("response.created")
    assert _user_texts(pipeline.request()) == ["First part.", "Second part."]


@pytest.mark.parametrize("outcome", ["", RuntimeError("provider down")], ids=["empty", "failed"])
def test_waiting_response_starts_when_nothing_was_transcribed(client, pipeline, outcome):
    client.use_manual_turns()
    client.speak()
    client.send("input_audio_buffer.commit")
    client.send("response.create", response={"instructions": "Say hi."})
    pipeline.transcripts.put(outcome)
    client.until("response.created")
    assert _user_texts(pipeline.request()) == []


def test_waiting_response_blocks_another_and_can_be_cancelled(client, pipeline):
    client.use_manual_turns()
    client.speak()
    client.send("input_audio_buffer.commit")
    client.send("response.create")
    client.send("response.create", event_id="second")
    error = client.until("error")["error"]
    assert (error["type"], error["event_id"]) == ("conversation_already_has_active_response", "second")

    client.send("response.cancel")
    pipeline.transcripts.put("Never mind.")
    client.until("conversation.item.input_audio_transcription.completed")
    assert client.pending_events() == []
    assert pipeline.unit.text_prompt_queue.empty()


def test_error_of_a_waiting_response_names_its_client_event(client, pipeline):
    client.use_manual_turns()
    client.speak()
    client.send("input_audio_buffer.commit")
    orphan = {"type": "function_call_output", "call_id": "unknown", "output": "{}"}
    client.send("response.create", event_id="bad", response={"input": [orphan]})
    pipeline.transcripts.put("Hello")
    error = client.until("error")["error"]
    assert (error["type"], error["event_id"]) == ("invalid_input_item", "bad")


def test_deleting_the_committed_item_releases_the_waiting_response(client, pipeline):
    client.use_manual_turns()
    client.speak()
    client.send("input_audio_buffer.commit")
    item_id = client.until("input_audio_buffer.committed")["item_id"]
    client.send("response.create")
    client.send("conversation.item.delete", item_id=item_id)
    client.until("conversation.item.deleted")
    pipeline.transcripts.put("Forget this")
    client.until("response.created")
    assert _user_texts(pipeline.request()) == []


def test_commit_during_a_response_does_not_interrupt_it(client, pipeline):
    client.use_manual_turns()
    client.speak()
    client.send("input_audio_buffer.commit")
    client.send("response.create")
    pipeline.transcripts.put("One")
    response_id = client.until("response.created")["response"]["id"]
    request = pipeline.request()

    client.speak()
    client.send("input_audio_buffer.commit")
    pipeline.transcripts.put("Two")
    client.until("conversation.item.input_audio_transcription.completed")
    generation = pipeline.unit.cancel_scope.generation
    pipeline.unit.output_queue.put(
        AudioOutput(audio=_pcm(512), response_key=request.response_key, cancel_generation=generation)
    )
    client.until("response.output_audio.delta")
    pipeline.finish(request)
    done = client.until("response.done")["response"]
    assert (done["id"], done["status"]) == (response_id, "completed")

    client.send("response.create")
    client.until("response.created")
    assert _user_texts(pipeline.request())[-1] == "Two"


def test_server_vad_returns_after_manual_turns(client, pipeline):
    client.use_manual_turns()
    client.speak()
    client.send("input_audio_buffer.commit")
    pipeline.transcripts.put("Manual")
    client.until("conversation.item.input_audio_transcription.completed")

    client.ws.send_json(_session_update({"type": "server_vad"}))
    client.until("session.updated")
    client.speak(512 * len(SPEECH + SILENCE))
    client.until("input_audio_buffer.speech_started")
    pipeline.transcripts.put("Detected")
    # The server answers by itself again.
    assert _user_texts(pipeline.request()) == ["Manual", "Detected"]
