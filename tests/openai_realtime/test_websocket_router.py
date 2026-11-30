"""Integration tests for api.openai_realtime.websocket_router.

Uses Starlette's synchronous TestClient with WebSocket support to exercise
the full FastAPI app produced by ``create_app``. Each test gets a fresh
PipelineUnit pool (size 1, matching the single-session semantics of the
old tests) so there is no cross-test state.
"""

import asyncio
import base64
import time
from queue import Empty, Queue
from threading import Event as ThreadingEvent
from types import SimpleNamespace

import numpy as np
import pytest
from openai.types.realtime import RealtimeConversationItemFunctionCall, RealtimeConversationItemFunctionCallOutput
from starlette.testclient import TestClient

import speech_to_speech.api.openai_realtime.websocket_router as router_module
from speech_to_speech.api.openai_realtime.service import CHUNK_SIZE_BYTES
from speech_to_speech.api.openai_realtime.tool_followup import (
    TOOL_FOLLOWUP_COVERED,
    TOOL_FOLLOWUP_METADATA_KEY,
    TOOL_INPUT_METADATA_KEY,
)
from speech_to_speech.api.openai_realtime.websocket_router import create_app
from speech_to_speech.LLM.chat import make_assistant_message, make_user_message
from speech_to_speech.LLM.language_model import LanguageModelHandler
from speech_to_speech.LLM.lm_output_processor import LMOutputProcessor
from speech_to_speech.pipeline import language_detection
from speech_to_speech.pipeline.control import SESSION_END, PipelineControlMessage, is_control_message
from speech_to_speech.pipeline.events import (
    AssistantOutputEvent,
    AssistantResponseDoneEvent,
    AssistantToolCallReadyEvent,
    AudioInputCompletedEvent,
    PartialTranscriptionEvent,
    PipelineEvent,
    ResponseFailedEvent,
    ResponseGenerationDoneEvent,
    SpeechStartedEvent,
    SpeechStoppedEvent,
    TokenUsageEvent,
    TranscriptionCompletedEvent,
    TranscriptionFailedEvent,
)
from speech_to_speech.pipeline.history import ResponseHistory
from speech_to_speech.pipeline.messages import (
    AUDIO_RESPONSE_DONE,
    PIPELINE_END,
    AssistantTextPart,
    AssistantToolCallPart,
    AudioOutput,
    EndOfResponse,
    GenerateResponseRequest,
    LLMResponseChunk,
    ResponsePrefetchTransaction,
    TTSInput,
)
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.speech_languages import SpeechLanguageCapabilities
from speech_to_speech.TTS.qwen3_tts_handler import Qwen3TTSHandler
from tests.openai_realtime.conftest import make_pipeline_unit
from tests.test_response_overrides import _RecordingLocalHandler
from tests.turns import reopen

from .realtime_contract import (
    assert_response_lifecycle_contract,
    parse_wire_events,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("direct_audio", [False, True])
def test_manual_response_mode_delivers_one_reply_per_explicit_request(setup, direct_audio):
    app, service, _, output_queue, text_output_queue, *_ = setup
    tracker = SpeculativeTurnTracker()
    service.speculative_turns = tracker
    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime") as ws:
            ws.receive_json()
            ws.send_json(
                {
                    "type": "session.update",
                    "session": {
                        "type": "realtime",
                        "audio": {
                            "input": {
                                "turn_detection": {
                                    "type": "server_vad",
                                    "create_response": False,
                                    "interrupt_response": True,
                                }
                            }
                        },
                    },
                }
            )
            updated = ws.receive_json()
            assert updated["type"] == "session.updated"
            assert updated["session"]["audio"]["input"]["turn_detection"]["create_response"] is False
            for number in (1, 2):
                turn_id, revision = tracker.start_turn()
                turn = {"turn_id": turn_id, "turn_revision": revision}
                text_output_queue.put(SpeechStartedEvent(**turn))
                started = ws.receive_json()
                assert started["type"] == "input_audio_buffer.speech_started"
                tracker.segment_finalized(number * 100)
                text_output_queue.put(SpeechStoppedEvent(duration_s=0.1, **turn))
                text_output_queue.put(
                    AudioInputCompletedEvent(audio=np.zeros(1600, dtype=np.float32), audio_duration_s=0.1, **turn)
                    if direct_audio
                    else TranscriptionCompletedEvent(transcript=f"Question {number}", **turn)
                )
                terminals = [ws.receive_json() for _ in range(3 if direct_audio else 4)]
                assert [event["type"] for event in terminals[:3]] == [
                    "input_audio_buffer.speech_stopped",
                    "input_audio_buffer.committed",
                    "conversation.item.created",
                ]
                assert terminals[1]["item_id"] == terminals[2]["item"]["id"] == started["item_id"]
                if not direct_audio:
                    assert terminals[-1]["type"] == "conversation.item.input_audio_transcription.completed"
                    assert terminals[-1]["item_id"] == started["item_id"]
                assert service.text_prompt_queue.empty()
                ws.send_json({"type": "response.create"})
                created = ws.receive_json()
                assert created["type"] == "response.created"
                request = service.text_prompt_queue.get(timeout=1)
                assert request.turn_id == turn["turn_id"]
                output_queue.put(AssistantOutputEvent(text=f"Answer {number}", response_key=request.response_key))
                output_queue.put(AudioOutput(audio=_pcm_bytes(256), response_key=request.response_key))
                output_queue.put(AssistantResponseDoneEvent(response_key=request.response_key))
                output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, response_key=request.response_key))
                emitted = []
                while not emitted or emitted[-1]["type"] != "response.done":
                    emitted.append(ws.receive_json())
                assert all(event["type"] != "response.created" for event in emitted)
                assert emitted[-1]["response"]["id"] == created["response"]["id"]
                assert emitted[-1]["response"]["status"] == "completed"
                assert any(event["type"] == "response.output_audio.delta" for event in emitted)
                assert service.text_prompt_queue.empty()


@pytest.fixture(autouse=True)
def short_drain_timeout(monkeypatch):
    """Shorten the SESSION_END drain warning threshold so tests don't wait 10s.

    The constant only controls when the release task logs a warning about a
    slow-draining unit. The quarantine timeout
    (SESSION_END_QUARANTINE_TIMEOUT_S) is left at its real value so units
    stay unavailable until SESSION_END actually drains; tests that exercise the
    quarantine shorten it themselves.
    """
    monkeypatch.setattr(router_module, "SESSION_END_DRAIN_TIMEOUT_S", 0.1)


@pytest.fixture
def setup():
    """Return (app, service, input_queue, output_queue, text_output_queue,
    should_listen, stop_event, response_playing, cancel_scope) for a pool of one.

    There is no real handler chain in this fixture, so SESSION_END enqueued by
    the route handler on disconnect never reaches output_queue. Tests that need
    the release task to complete (verifying unit.session is cleared and the
    service unregistered) must drain SESSION_END themselves — see
    `_simulate_session_end_drain` below.
    """
    unit = make_pipeline_unit()
    stop_event = ThreadingEvent()
    app = create_app(pool=[unit], stop_event=stop_event)
    return (
        app,
        unit.service,
        unit.input_queue,
        unit.output_queue,
        unit.text_output_queue,
        unit.should_listen,
        stop_event,
        unit.response_playing,
        unit.cancel_scope,
    )


def _simulate_session_end_drain(input_queue: Queue, output_queue: Queue, timeout: float = 1.0) -> None:
    """Wait for SESSION_END to land in input_queue (from the route handler's
    release path) and forward it to output_queue — simulating the handler chain.
    The send loop will then observe SESSION_END and set `session.drained`,
    letting the release task complete (unregister + clear `unit.session`).
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            item = input_queue.get(timeout=0.05)
        except Empty:
            continue
        if isinstance(item, PipelineControlMessage) and is_control_message(item, SESSION_END.kind):
            output_queue.put(item)
            return
    raise AssertionError("SESSION_END did not appear on input_queue within timeout")


def _resume_speech(monkeypatch, service, tracker, *, after_hold_check: bool) -> None:
    """Start a speech candidate now, or once the send loop's next hold check passes.

    VAD runs on its own thread, so resumed speech can start between that check
    and the output's commit.
    """
    if not after_hold_check:
        assert tracker.speech_candidate_started(1100)
        return
    hold_check = service.is_turn_output_held
    resumed = ThreadingEvent()

    def check_then_resume(event):
        held = hold_check(event)
        if not held and not resumed.is_set():
            resumed.set()
            assert tracker.speech_candidate_started(1100)
        return held

    monkeypatch.setattr(service, "is_turn_output_held", check_then_resume)


def _pcm_bytes(n_samples: int) -> bytes:
    return b"\x00" * (n_samples * 2)


# ===================================================================
# Connection
# ===================================================================


class TestConnection:
    def test_connect_receives_session_created(self, setup):
        app, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                msg = ws.receive_json()
                assert msg["type"] == "session.created"
                assert msg["event_id"].startswith("event_")
                assert msg["session"]["id"].startswith("session_")

    def test_selects_realtime_subprotocol_for_browser_sdk(self, setup):
        app, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect(
                "/v1/realtime",
                subprotocols=[
                    "realtime",
                    "openai-insecure-api-key.test-key",
                    "openai-agents-sdk.0.14.3",
                ],
            ) as ws:
                assert ws.accepted_subprotocol == "realtime"
                assert ws.receive_json()["type"] == "session.created"

    def test_second_connection_rejected(self, setup):
        app, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws1:
                ws1.receive_json()  # session.created
                with client.websocket_connect("/v1/realtime") as ws2:
                    msg = ws2.receive_json()
                    assert msg["type"] == "error"
                    # Rejection uses the stateless build_error_event helper —
                    # the error type identifies pool exhaustion specifically.
                    assert msg["error"]["type"] == "session_limit_reached"


# ===================================================================
# Client event dispatch
# ===================================================================


class TestClientEventDispatch:
    def test_audio_append_forwarded_to_input_queue(self, setup):
        app, _, input_queue, *_ = setup
        audio_b64 = base64.b64encode(_pcm_bytes(512)).decode("ascii")
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                ws.send_json(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": audio_b64,
                    }
                )
                time.sleep(0.1)
                item = input_queue.get(timeout=1)
                assert isinstance(item, tuple) and len(item) == 2
                chunk, rt_cfg = item
                assert isinstance(chunk, bytes)
                assert len(chunk) == CHUNK_SIZE_BYTES

    def test_session_update_applied(self, setup):
        app, service, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                ws.send_json(
                    {
                        "type": "session.update",
                        "session": {
                            "type": "realtime",
                            "audio": {"output": {"voice": "coral"}},
                        },
                    }
                )
                time.sleep(0.1)
                cid = list(service._conns)[0]
                assert service._state(cid).runtime_config.session.audio.output.voice == "coral"

    def test_session_update_receives_session_updated_confirmation(self, setup):
        """The OpenAI Realtime protocol requires a session.updated reply to
        every successful session.update, unless there is an error:
        https://platform.openai.com/docs/api-reference/realtime-server-events/session/updated
        """
        app, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                ws.send_json(
                    {
                        "type": "session.update",
                        "session": {
                            "type": "realtime",
                            "audio": {"output": {"voice": "coral"}},
                        },
                    }
                )
                msg = ws.receive_json()
                assert msg["type"] == "session.updated"
                assert msg["event_id"].startswith("event_")
                assert msg["session"]["audio"]["output"]["voice"] == "coral"

    def test_conversation_item_create_returns_events(self, setup):
        app, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                ws.send_json(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "ping"}],
                        },
                    }
                )
                msg = ws.receive_json()
                assert msg["type"] == "conversation.item.created"
                assert msg["item"]["content"][0]["text"] == "ping"

    def test_openwebui_history_snapshot_id_is_accepted(self, setup):
        app, service, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime?model=faster-qwen3-tts") as ws:
                ws.receive_json()
                ws.send_json(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "id": "chat_context_1",
                            "type": "message",
                            "role": "system",
                            "content": [{"type": "input_text", "text": "Current chat snapshot"}],
                        },
                    }
                )
                event = ws.receive_json()
                assert event["type"] == "conversation.item.created"
                assert event["item"]["id"] == "chat_context_1"
                config = next(iter(service._conns.values())).runtime_config
                assert config.chat.to_transformers_chat()[0]["content"] == "Current chat snapshot"

    def test_response_create_error_when_active(self, setup):
        app, service, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                conn_id = list(service._conns.keys())[0]
                service.response._ensure_response(conn_id)
                ws.send_json({"type": "response.create", "event_id": "client_create_1"})
                msg = ws.receive_json()
                assert msg["type"] == "error"
                assert "another response is in progress" in msg["error"]["message"].lower()
                assert msg["error"]["event_id"] == "client_create_1"
                assert msg["event_id"] != "client_create_1"

    def test_prefetched_output_waits_until_response_created_send_completes(self, setup, monkeypatch):
        app, service, _, output_queue, *_ = setup
        created_send_started = ThreadingEvent()
        release_created_send = ThreadingEvent()
        send_attempts: list[list[str]] = []
        original_send_events = router_module.WebSocketTransport.send_events

        async def blocked_send_events(transport, events):
            event_types = [event.type for event in events]
            send_attempts.append(event_types)
            if event_types == ["response.created"]:
                created_send_started.set()
                while not release_created_send.is_set():
                    await asyncio.sleep(0.001)
            await original_send_events(transport, events)

        monkeypatch.setattr(router_module.WebSocketTransport, "send_events", blocked_send_events)
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                conn_id = list(service._conns)[0]
                st = service._state(conn_id)
                request = GenerateResponseRequest(
                    runtime_config=st.runtime_config, prefetch_transaction=ResponsePrefetchTransaction()
                )
                st.tool_followup_prefetch_request = request
                st.tool_followup_prefetch_origin_response_key = "response_origin"
                st.mark_response_pending(request.response_key)
                proposal = ResponseHistory.capture(
                    st.runtime_config.chat,
                    [make_assistant_message("prefetched")],
                    after_item_id=st.runtime_config.chat.history_anchor_id(),
                    complete=True,
                )
                output_queue.put(
                    AssistantOutputEvent(text="prefetched", response_key=request.response_key, history=proposal)
                )

                # Give the send loop time to encounter and hold the output.
                time.sleep(0.1)
                assert st.runtime_config.chat.buffer == []
                ws.send_json(
                    {
                        "type": "response.create",
                        "response": {"metadata": {"s2s_demo_create_id": "create_followup"}},
                    }
                )

                assert created_send_started.wait(timeout=1.0)
                try:
                    # Keep the transport blocked long enough for the independent
                    # send loop to run. It must not even attempt the buffered
                    # delta until response.created has reached the transport.
                    time.sleep(0.1)
                    assert send_attempts == [["response.created"]]
                finally:
                    release_created_send.set()

                created = ws.receive_json()
                item_added = ws.receive_json()
                part_added = ws.receive_json()
                delta = ws.receive_json()
                assert created["type"] == "response.created"
                assert created["response"]["metadata"] == {"s2s_demo_create_id": "create_followup"}
                assert item_added["type"] == "response.output_item.added"
                assert part_added["type"] == "response.content_part.added"
                assert delta["type"] == "response.output_audio_transcript.delta"
                assert delta["delta"] == "prefetched"
                assert [item.content[0].text for item in st.runtime_config.chat.buffer] == ["prefetched"]

    def test_early_tool_call_waits_until_response_created_send_completes(self, setup, monkeypatch):
        app, service, _, _, text_output_queue, *_ = setup
        created_send_started = ThreadingEvent()
        release_created_send = ThreadingEvent()
        send_attempts: list[list[str]] = []
        original_send_events = router_module.WebSocketTransport.send_events

        async def blocked_send_events(transport, events):
            event_types = [event.type for event in events]
            send_attempts.append(event_types)
            if event_types == ["response.created"]:
                created_send_started.set()
                while not release_created_send.is_set():
                    await asyncio.sleep(0.001)
            await original_send_events(transport, events)

        monkeypatch.setattr(router_module.WebSocketTransport, "send_events", blocked_send_events)
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                ws.send_json({"type": "response.create"})
                assert created_send_started.wait(timeout=1.0)
                conn_id = list(service._conns)[0]
                response_key = service._state(conn_id).current_response_key
                text_output_queue.put(
                    AssistantToolCallReadyEvent(
                        response_key=response_key,
                        output_sequence=0,
                        part=AssistantToolCallPart(
                            tool={
                                "type": "function_call",
                                "call_id": "call_early",
                                "name": "lookup",
                                "arguments": "{}",
                            }
                        ),
                    )
                )

                try:
                    time.sleep(0.1)
                    assert send_attempts == [["response.created"]]
                finally:
                    release_created_send.set()

                assert ws.receive_json()["type"] == "response.created"
                added = ws.receive_json()
                assert added["type"] == "response.output_item.added"
                assert added["item"]["call_id"] == "call_early"
                tool = ws.receive_json()
                assert tool["type"] == "response.function_call_arguments.done"
                assert tool["call_id"] == "call_early"
                item_done = ws.receive_json()
                assert item_done["type"] == "response.output_item.done"
                assert item_done["item"]["call_id"] == "call_early"

    def test_failed_prefetch_logical_done_bypasses_output_gate_and_forces_fresh_create(self, setup):
        app, service, _, output_queue, text_output_queue, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                conn_id = list(service._conns)[0]
                st = service._state(conn_id)
                origin_key = "response_origin"
                st.generation_done_tool_calls[origin_key] = {"call_1"}
                request = GenerateResponseRequest(
                    runtime_config=st.runtime_config,
                    prefetch_transaction=ResponsePrefetchTransaction(),
                )
                st.tool_followup_prefetch_request = request
                st.tool_followup_prefetch_origin_response_key = origin_key
                st.mark_response_pending(request.response_key)

                # The LM marks failed hidden work unclaimable synchronously;
                # queue dispatch may still race the client event task.
                assert request.prefetch_transaction is not None
                request.prefetch_transaction.discard()
                output_queue.put(ResponseFailedEvent(message="hidden failure", response_key=request.response_key))
                text_output_queue.put(
                    ResponseGenerationDoneEvent(
                        response_key=request.response_key,
                        succeeded=False,
                    )
                )
                ws.send_json({"type": "response.create"})
                created = ws.receive_json()
                assert created["type"] == "response.created"
                replacement = service.text_prompt_queue.get_nowait()
                assert isinstance(replacement, GenerateResponseRequest)
                assert replacement.response_key != request.response_key
                assert request.response_key in st.closed_response_keys

    def test_response_cancel_returns_events(self, setup):
        app, service, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                conn_id = list(service._conns.keys())[0]
                service.response._ensure_response(conn_id)
                ws.send_json({"type": "response.cancel"})
                assert ws.receive_json()["type"] == "response.done"

    def test_response_cancel_closes_message_lifecycle(self, setup):
        app, _, _, output_queue, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                output_queue.put(AssistantOutputEvent(text="partial"))
                streamed = [ws.receive_json() for _ in range(4)]
                assert [event["type"] for event in streamed] == [
                    "response.created",
                    "response.output_item.added",
                    "response.content_part.added",
                    "response.output_audio_transcript.delta",
                ]

                ws.send_json({"type": "response.cancel"})
                terminal = [ws.receive_json() for _ in range(4)]
                assert [event["type"] for event in terminal] == [
                    "response.output_audio_transcript.done",
                    "response.content_part.done",
                    "response.output_item.done",
                    "response.done",
                ]
                assert terminal[2]["item"]["status"] == "incomplete"
                assert terminal[3]["response"]["status"] == "cancelled"
                assert terminal[2]["item"] == terminal[3]["response"]["output"][0]

    def test_response_cancel_flushes_queues(self, setup):
        app, service, _, output_queue, text_output_queue, _, _, response_playing, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                conn_id = list(service._conns.keys())[0]
                service.response._ensure_response(conn_id)
                response_playing.set()
                output_queue.put(_pcm_bytes(256))
                output_queue.put(_pcm_bytes(256))
                output_queue.put(AssistantOutputEvent(text="stale"))
                ws.send_json({"type": "response.cancel"})
                # Event-driven wakeup (#692) can deliver a chunk that already left
                # the queue before cancel runs; drain until the cancel terminal.
                while True:
                    event = ws.receive_json()
                    if event["type"] == "response.done":
                        break
                time.sleep(0.1)
                assert output_queue.empty()
                assert text_output_queue.empty()
                assert not response_playing.is_set()
                assert cancel_scope.discarding

    def test_response_cancel_spurious_does_not_set_discarding(self, setup):
        """response.cancel when no response is active must NOT enable discarding,
        otherwise it would stick True forever (no __RESPONSE_DONE__ to clear it)."""
        app, service, _, _, _, _, _, _, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                assert not service._state(list(service._conns.keys())[0]).in_response
                ws.send_json({"type": "response.cancel"})
                time.sleep(0.1)
                assert not cancel_scope.discarding

    def test_response_cancel_clears_pending_implicit_response(self, setup):
        app, service, _, _, _, _, _, _, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                conn_id = list(service._conns.keys())[0]
                generation = cancel_scope.generation
                service.dispatch_pipeline_event(
                    conn_id,
                    AudioInputCompletedEvent(
                        audio=np.zeros(1600, dtype=np.float32),
                        audio_duration_s=0.1,
                    ),
                )
                state = service._state(conn_id)
                assert state.response_pending is True
                assert not service.text_prompt_queue.empty()
                pending_key = next(iter(state.pending_response_keys))
                assert pending_key in service.turn_latency_store._trackers

                ws.send_json({"type": "response.cancel"})
                time.sleep(0.1)

                assert cancel_scope.generation == generation + 1
                assert service.text_prompt_queue.empty()
                assert state.response_pending is False
                assert state.pending_response_keys == set()
                assert service.turn_latency_store._trackers == {}
                assert len(service.turn_latency_store._session_keys) == 0

                ws.send_json({"type": "response.create"})
                assert ws.receive_json()["type"] == "response.created"

    def test_response_cancel_late_audio_is_discarded(self, setup):
        """Audio arriving after response.cancel is silently dropped (discard guard)."""
        app, service, _, output_queue, _, _, _, response_playing, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                conn_id = list(service._conns.keys())[0]
                service.response._ensure_response(conn_id)
                response_playing.set()
                ws.send_json({"type": "response.cancel"})
                assert ws.receive_json()["type"] == "response.done"
                time.sleep(0.1)
                assert cancel_scope.discarding
                output_queue.put(_pcm_bytes(256))
                time.sleep(0.15)
                # No response.created or audio delta should appear; only
                # __RESPONSE_DONE__ will eventually clear the guard.
                output_queue.put(AUDIO_RESPONSE_DONE)
                time.sleep(0.15)
                assert not cancel_scope.discarding

    def test_unknown_event_returns_error(self, setup):
        app, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                ws.send_json({"type": "bogus.event"})
                msg = ws.receive_json()
                assert msg["type"] == "error"


# ===================================================================
# Send loop (pipeline -> client)
# ===================================================================


class TestSendLoop:
    @pytest.mark.parametrize("partial_count", [0, 5])
    def test_completed_tool_answer_rejects_duplicate_with_side_channel_backlog(self, setup, partial_count):
        app, service, _, output_queue, text_output_queue, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                conn_id = next(iter(service._conns))
                state = service._state(conn_id)
                chat = state.runtime_config.chat
                chat.add_item(make_user_message("Find flights."))
                chat.add_ordered_function_call(
                    RealtimeConversationItemFunctionCall(
                        type="function_call", call_id="call_1", name="lookup", arguments="{}"
                    )
                )
                chat.append_tool_output(
                    "call_1",
                    RealtimeConversationItemFunctionCallOutput(
                        type="function_call_output", call_id="call_1", output="Flights are ready."
                    ),
                )
                ws.send_json({"type": "response.create", "response": {"output_modalities": ["text"]}})
                assert ws.receive_json()["type"] == "response.created"
                request = service.text_prompt_queue.get_nowait()

                # Use the real local completion path to compute the consumed IDs.
                handler = object.__new__(_RecordingLocalHandler)
                handler.cancel_scope = handler.speculative_turns = handler.compactor = None
                handler.enable_lang_prompt = False
                handler.tokenizer = SimpleNamespace(encode=lambda _text: [])
                handler.emit_text = True
                chunks = list(handler.process(request))
                terminal = next(chunk for chunk in chunks if isinstance(chunk, EndOfResponse))
                assert terminal.input_tool_call_ids == ["call_1"]
                processor = object.__new__(LMOutputProcessor)
                processor.setup(text_output_queue=text_output_queue)
                tts = object.__new__(Qwen3TTSHandler)
                tts.speculative_turns = None

                # Non-interrupting speech can backlog ordinary partials ahead of
                # logical completion while this short answer drains in order.
                service.dispatch_pipeline_event(conn_id, SpeechStartedEvent(interrupt_response=False))
                for index in range(partial_count):
                    text_output_queue.put(PartialTranscriptionEvent(delta="And hotels " + "please " * index))
                for chunk in chunks:
                    if hasattr(chunk, "response"):
                        chunk.response = request.response
                    for event in processor.process(chunk):
                        if isinstance(event, EndOfResponse):
                            for output in tts.process(event):
                                output_queue.put(tts.output_for_queue(output, event))
                        else:
                            output_queue.put(event)

                while True:
                    event = ws.receive_json()
                    if event["type"] == "response.done":
                        answer = event["response"]
                        break
                assert answer["status"] == "completed" and answer["output"]
                assert answer["metadata"][TOOL_INPUT_METADATA_KEY] == '["call_1"]'
                assert "call_1" in state.answered_tool_call_ids
                ws.send_json(
                    {
                        "type": "response.create",
                        "response": {"metadata": {TOOL_FOLLOWUP_METADATA_KEY: '["call_1"]'}},
                    }
                )
                while True:
                    event = ws.receive_json()
                    if event["type"] in {"error", "response.created"}:
                        break
                assert event["type"] == "error"
                assert event["error"]["type"] == TOOL_FOLLOWUP_COVERED
                assert service.text_prompt_queue.empty()

    def test_audio_output_ignores_session_end_control_message(self, setup):
        app, _, _, output_queue, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                output_queue.put(SESSION_END)
                output_queue.put(_pcm_bytes(256))

                msg1 = ws.receive_json()
                assert msg1["type"] == "response.created"
                msg2 = ws.receive_json()
                assert msg2["type"] == "response.output_item.added"
                msg3 = ws.receive_json()
                assert msg3["type"] == "response.content_part.added"
                msg4 = ws.receive_json()
                assert msg4["type"] == "response.output_audio.delta"

    def test_audio_output_sends_response_created_and_delta(self, setup):
        app, _, _, output_queue, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                output_queue.put(_pcm_bytes(256))
                msg1 = ws.receive_json()
                assert msg1["type"] == "response.created"
                assert msg1["response"]["status"] == "in_progress"
                msg2 = ws.receive_json()
                assert msg2["type"] == "response.output_item.added"
                msg3 = ws.receive_json()
                assert msg3["type"] == "response.content_part.added"
                msg4 = ws.receive_json()
                assert msg4["type"] == "response.output_audio.delta"
                assert "delta" in msg4
                assert {msg2["response_id"], msg3["response_id"], msg4["response_id"]} == {msg1["response"]["id"]}
                assert msg2["item"]["id"] == msg3["item_id"] == msg4["item_id"]
                assert msg3["content_index"] == msg4["content_index"] == 0
                assert msg2["output_index"] == msg3["output_index"] == msg4["output_index"] == 0

    def test_audio_output_batches_immediately_available_chunks(self, setup):
        app, _, _, output_queue, *_ = setup
        chunks = [b"\x01\x00" * 256, b"\x02\x00" * 256]

        async def enqueue_available_chunks():
            # No await: both chunks must be queued before the send loop resumes.
            for chunk in chunks:
                output_queue.put(chunk)
            output_queue.put(PIPELINE_END)

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                assert client.portal is not None
                client.portal.call(enqueue_available_chunks)

                msg1 = ws.receive_json()
                assert msg1["type"] == "response.created"

                msg2 = ws.receive_json()
                assert msg2["type"] == "response.output_item.added"
                msg3 = ws.receive_json()
                assert msg3["type"] == "response.content_part.added"
                msg4 = ws.receive_json()
                assert msg4["type"] == "response.output_audio.delta"
                decoded = base64.b64decode(msg4["delta"])
                assert decoded == b"".join(chunks)

                terminal = [ws.receive_json() for _ in range(4)]
                assert [event["type"] for event in terminal] == [
                    "response.output_audio.done",
                    "response.content_part.done",
                    "response.output_item.done",
                    "response.done",
                ]
                assert_response_lifecycle_contract(
                    parse_wire_events([msg1, msg2, msg3, msg4, *terminal]),
                    wants_audio=True,
                    expected_status="completed",
                )

    def test_audio_output_delivers_chunk_before_next_chunk_is_produced(self, setup):
        app, _, _, output_queue, *_ = setup
        chunks = [b"\x01\x00" * 256, b"\x02\x00" * 256]
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                output_queue.put(chunks[0])

                opening = [ws.receive_json() for _ in range(4)]
                assert [event["type"] for event in opening] == [
                    "response.created",
                    "response.output_item.added",
                    "response.content_part.added",
                    "response.output_audio.delta",
                ]
                assert base64.b64decode(opening[-1]["delta"]) == chunks[0]

                # Receiving A establishes delivery before B even exists in the queue.
                output_queue.put(chunks[1])
                output_queue.put(PIPELINE_END)
                second = ws.receive_json()
                assert second["type"] == "response.output_audio.delta"
                assert base64.b64decode(second["delta"]) == chunks[1]

                terminal = [ws.receive_json() for _ in range(4)]
                assert [event["type"] for event in terminal] == [
                    "response.output_audio.done",
                    "response.content_part.done",
                    "response.output_item.done",
                    "response.done",
                ]
                assert_response_lifecycle_contract(
                    parse_wire_events([*opening, second, *terminal]),
                    wants_audio=True,
                    expected_status="completed",
                )

    def test_end_marker_sends_finish_events(self, setup):
        app, _, _, output_queue, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                output_queue.put(_pcm_bytes(256))
                ws.receive_json()  # response.created
                ws.receive_json()  # output_item.added
                ws.receive_json()  # content_part.added
                ws.receive_json()  # audio delta
                output_queue.put(PIPELINE_END)
                terminal = [ws.receive_json() for _ in range(4)]
                assert [event["type"] for event in terminal] == [
                    "response.output_audio.done",
                    "response.content_part.done",
                    "response.output_item.done",
                    "response.done",
                ]

    def test_text_output_sends_pipeline_events(self, setup):
        app, _, _, _, text_output_queue, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                text_output_queue.put(SpeechStartedEvent())
                msg = ws.receive_json()
                assert msg["type"] == "input_audio_buffer.speech_started"
                assert msg["audio_start_ms"] == 0

    def test_failed_transcription_reaches_client_after_reopen_grace(self, setup):
        app, service, _, _, text_output_queue, *_ = setup
        tracker = SpeculativeTurnTracker()
        service.speculative_turns = tracker
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                tracker.start_turn()
                text_output_queue.put(SpeechStartedEvent(turn_id="turn_1", turn_revision=0))
                started = ws.receive_json()
                assert started["type"] == "input_audio_buffer.speech_started"

                tracker.start_reopen_grace("turn_1", 0, grace_s=0.05)
                text_output_queue.put(SpeechStoppedEvent(turn_id="turn_1", turn_revision=0))
                text_output_queue.put(TranscriptionFailedEvent(message="STT failed", turn_id="turn_1", turn_revision=0))

                stopped = ws.receive_json()
                committed = ws.receive_json()
                created = ws.receive_json()
                failed = ws.receive_json()
                assert [stopped["type"], committed["type"], created["type"], failed["type"]] == [
                    "input_audio_buffer.speech_stopped",
                    "input_audio_buffer.committed",
                    "conversation.item.created",
                    "conversation.item.input_audio_transcription.failed",
                ]
                assert started["item_id"] == stopped["item_id"] == failed["item_id"]
                assert tracker.phase.value == "closed"
                assert tracker._committed == set()
                assert tracker.begin_reopen_candidate("turn_1", 0) is None

    @pytest.mark.parametrize("resume_after_hold_check", [False, True], ids=["before_queue", "after_hold_check"])
    def test_held_answer_keeps_receiving_audio_that_reopens_its_turn(self, setup, monkeypatch, resume_after_hold_check):
        app, service, input_queue, output_queue, text_output_queue, *_ = setup
        tracker = SpeculativeTurnTracker()
        service.speculative_turns = tracker
        audio_b64 = base64.b64encode(_pcm_bytes(512)).decode("ascii")
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                tracker.speech_started(0)
                tracker.segment_finalized(1000)
                # Resumed speech arrives after the grace, as the answer is queued.
                _resume_speech(monkeypatch, service, tracker, after_hold_check=resume_after_hold_check)
                output_queue.put(AssistantOutputEvent(text="Stale answer.", turn_id="turn_1", turn_revision=0))
                time.sleep(0.05)

                # VAD needs more audio to confirm the speech; the held answer
                # must not stop the server from receiving it.
                ws.send_json({"type": "input_audio_buffer.append", "audio": audio_b64})
                assert input_queue.get(timeout=1)
                assert tracker.speech_started(1300) == ("turn_1", 1, True)
                text_output_queue.put(SpeechStartedEvent(turn_id="turn_1", turn_revision=1))
                output_queue.put(AssistantOutputEvent(text="Revised answer.", turn_id="turn_1", turn_revision=1))

                messages = [ws.receive_json()]
                for _ in range(10):
                    if "Revised answer." in str(messages[-1]):
                        break
                    messages.append(ws.receive_json())
                assert "Revised answer." in str(messages[-1])
                assert messages[0]["type"] == "input_audio_buffer.speech_started"
                assert "Stale answer." not in str(messages)
                assert not tracker.is_committed("turn_1", 0)

    @pytest.mark.parametrize("resume_after_hold_check", [False, True], ids=["before_queue", "after_hold_check"])
    def test_held_tool_call_is_dropped_when_its_turn_reopens(self, setup, monkeypatch, resume_after_hold_check):
        app, service, _, output_queue, text_output_queue, *_ = setup
        tracker = SpeculativeTurnTracker()
        service.speculative_turns = tracker
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                tracker.speech_started(0)
                tracker.segment_finalized(1000)
                ws.send_json({"type": "response.create"})
                assert ws.receive_json()["type"] == "response.created"
                response_key = service._state(list(service._conns)[0]).current_response_key
                # A tool-call-only answer never commits in TTS, so its early
                # side-channel copy and its ordered copy both reach the send loop.
                _resume_speech(monkeypatch, service, tracker, after_hold_check=resume_after_hold_check)
                part = AssistantToolCallPart(
                    tool={"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"}
                )
                turn = {"turn_id": "turn_1", "turn_revision": 0}
                text_output_queue.put(
                    AssistantToolCallReadyEvent(response_key=response_key, output_sequence=0, part=part, **turn)
                )
                output_queue.put(
                    AssistantOutputEvent(response_key=response_key, output_sequence=0, parts=[part], **turn)
                )
                time.sleep(0.05)

                assert tracker.speech_started(1300) == ("turn_1", 1, True)
                text_output_queue.put(SpeechStartedEvent(turn_id="turn_1", turn_revision=1))
                messages = [ws.receive_json()]
                while messages[-1]["type"] != "input_audio_buffer.speech_started" and len(messages) < 10:
                    messages.append(ws.receive_json())
                assert messages[-1]["type"] == "input_audio_buffer.speech_started"
                assert "call_1" not in str(messages)
                assert not tracker.is_committed("turn_1", 0)

    def test_barge_in_discard_clears_after_response_done(self, setup):
        """After barge-in sets discarding=True, __RESPONSE_DONE__ must clear it back to False."""
        app, service, _, output_queue, text_output_queue, _, _, response_playing, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                conn_id = list(service._conns.keys())[0]
                service.response._ensure_response(conn_id)
                response_playing.set()
                # Trigger barge-in
                text_output_queue.put(SpeechStartedEvent())
                types = {ws.receive_json()["type"], ws.receive_json()["type"]}
                assert types == {"input_audio_buffer.speech_started", "response.done"}
                time.sleep(0.1)
                assert cancel_scope.discarding
                output_queue.put(AUDIO_RESPONSE_DONE)
                time.sleep(0.15)
                assert not cancel_scope.discarding

    def test_speech_started_cancels_pending_implicit_response(self, setup):
        app, service, _, output_queue, text_output_queue, _, _, response_playing, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                conn_id = list(service._conns.keys())[0]
                stale_generation = cancel_scope.generation
                service.dispatch_pipeline_event(
                    conn_id,
                    AudioInputCompletedEvent(
                        audio=np.zeros(1600, dtype=np.float32),
                        audio_duration_s=0.1,
                    ),
                )
                state = service._state(conn_id)
                assert service.text_prompt_queue.qsize() == 1
                pending_key = next(iter(state.pending_response_keys))
                assert pending_key in service.turn_latency_store._trackers

                text_output_queue.put(SpeechStartedEvent())
                msg = ws.receive_json()

                assert msg["type"] == "input_audio_buffer.speech_started"
                time.sleep(0.15)
                assert cancel_scope.discarding
                assert cancel_scope.generation == stale_generation + 1
                assert service.text_prompt_queue.empty()
                assert state.response_pending is False
                assert state.in_response is False
                assert pending_key in state.closed_response_keys
                assert service.turn_latency_store._trackers == {}
                assert len(service.turn_latency_store._session_keys) == 0
                assert not response_playing.is_set()

                output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, cancel_generation=stale_generation))
                time.sleep(0.15)
                assert not cancel_scope.discarding

    def test_speech_started_does_not_cancel_pending_when_internal_non_interrupt(self, setup):
        app, service, _, _, text_output_queue, _, _, _, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                conn_id = list(service._conns.keys())[0]
                service._state(conn_id).response_pending = True

                text_output_queue.put(SpeechStartedEvent(interrupt_response=False))
                msg = ws.receive_json()

                assert msg["type"] == "input_audio_buffer.speech_started"
                time.sleep(0.15)
                assert not cancel_scope.discarding
                assert service._state(conn_id).response_pending is True

    def test_stale_cleanup_cancels_active_response_before_next_response(self, setup):
        app, service, _, output_queue, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                conn_id = list(service._conns.keys())[0]
                response_a = "response_a"
                response_b = "response_b"
                service.response._ensure_response(conn_id, response_a)
                state = service._state(conn_id)
                state.mark_response_pending(response_b)
                output_queue.put(
                    AudioOutput(
                        audio=AUDIO_RESPONSE_DONE,
                        response_key=response_a,
                        cleanup_only=True,
                    )
                )
                output_queue.put(AssistantOutputEvent(text="fresh", response_key=response_b))
                output_queue.put(AssistantResponseDoneEvent(response_key=response_b))
                output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, response_key=response_b))

                messages = []
                while len([message for message in messages if message["type"] == "response.done"]) < 2:
                    messages.append(ws.receive_json())

                done = [message for message in messages if message["type"] == "response.done"]
                assert [message["response"]["status"] for message in done] == ["cancelled", "completed"]
                assert any(
                    message["type"] == "response.output_audio_transcript.delta" and message["delta"] == "fresh"
                    for message in messages
                )
                assert state.in_response is False
                assert state.response_pending is False
                assert state.pending_response_keys == set()

    def test_stale_pending_terminal_discards_only_its_latency_tracker(self, setup):
        app, service, _, output_queue, *_ = setup
        tracker = SpeculativeTurnTracker()
        service.speculative_turns = tracker
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                conn_id = next(iter(service._conns))
                requests = []
                tracker.start_turn()
                for revision in (0, 1):
                    if revision:
                        reopen(tracker)
                    service.dispatch_pipeline_event(
                        conn_id,
                        SpeechStartedEvent(
                            turn_id="turn_1", turn_revision=revision, interrupt_response=False, reopened=revision == 1
                        ),
                    )
                    service.turn_latency_store.get_or_create_for_turn("turn_1", revision).record_stt(0.12)
                    service.dispatch_pipeline_event(
                        conn_id,
                        TranscriptionCompletedEvent(transcript="Hello", turn_id="turn_1", turn_revision=revision),
                    )
                    requests.append(service.text_prompt_queue.get_nowait())
                stale, current = requests

                # The stale LLM request produces a cleanup-only terminal which
                # passes through the output processor and TTS to the router.
                handler = object.__new__(LanguageModelHandler)
                handler.cancel_scope = None
                handler.speculative_turns = tracker
                processor = object.__new__(LMOutputProcessor)
                processor.setup(speculative_turns=tracker)
                tts = object.__new__(Qwen3TTSHandler)
                tts.speculative_turns = tracker
                for chunk in handler.process(stale):
                    for terminal in processor.process(chunk):
                        assert terminal.cleanup_only
                        for output in tts.process(terminal):
                            output_queue.put(tts.output_for_queue(output, terminal))

                state = service._state(conn_id)
                deadline = time.monotonic() + 2.0
                while stale.response_key not in state.closed_response_keys and time.monotonic() < deadline:
                    time.sleep(0.01)

                assert stale.response_key in state.closed_response_keys
                assert stale.response_key not in state.pending_response_keys
                assert service.turn_latency_store.get_response(stale.response_key) is None
                assert current.response_key in state.pending_response_keys
                assert service.turn_latency_store.get_response(current.response_key).stt_s == 0.12

    def test_stale_cleanup_preserves_pending_token_usage_globally(self, setup):
        app, service, _, output_queue, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                conn_id = next(iter(service._conns))
                response_key = "cancelled_pending_response"
                state = service._state(conn_id)
                state.mark_response_pending(response_key)
                output_queue.put(TokenUsageEvent(response_key=response_key, input_tokens=11, output_tokens=7))
                output_queue.put(
                    AudioOutput(
                        audio=AUDIO_RESPONSE_DONE,
                        response_key=response_key,
                        cleanup_only=True,
                    )
                )

                deadline = time.monotonic() + 1.0
                while response_key not in state.closed_response_keys and time.monotonic() < deadline:
                    time.sleep(0.01)

                assert response_key in state.closed_response_keys
                assert state.pending_token_usage == {}
                assert service.total_usage.input_tokens == 11
                assert service.total_usage.output_tokens == 7

    def test_stale_tagged_audio_is_dropped_after_interruption(self, setup):
        app, _, _, output_queue, _, _, _, _, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                stale_generation = cancel_scope.generation
                cancel_scope.cancel()
                current_generation = cancel_scope.generation
                output_queue.put(AudioOutput(audio=_pcm_bytes(64), cancel_generation=stale_generation))
                output_queue.put(AudioOutput(audio=_pcm_bytes(512), cancel_generation=current_generation))

                assert ws.receive_json()["type"] == "response.created"
                assert ws.receive_json()["type"] == "response.output_item.added"
                assert ws.receive_json()["type"] == "response.content_part.added"
                delta = ws.receive_json()

                assert delta["type"] == "response.output_audio.delta"
                assert len(base64.b64decode(delta["delta"])) == len(_pcm_bytes(512))

    def test_stale_response_failure_does_not_leak_into_current_response(self, setup):
        app, _, _, output_queue, _, _, _, _, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                stale_event = ResponseFailedEvent(message="stale failure", response_key="stale")
                stale_event.cancel_generation = cancel_scope.generation
                cancel_scope.cancel()
                response_key = "fresh"
                output_queue.put(stale_event)
                output_queue.put(
                    AssistantOutputEvent(
                        text="fresh response",
                        response_key=response_key,
                        cancel_generation=cancel_scope.generation,
                    )
                )
                output_queue.put(
                    AssistantResponseDoneEvent(
                        response_key=response_key,
                        cancel_generation=cancel_scope.generation,
                    )
                )
                output_queue.put(
                    AudioOutput(
                        audio=AUDIO_RESPONSE_DONE,
                        response_key=response_key,
                        cancel_generation=cancel_scope.generation,
                    )
                )

                messages = []
                while not messages or messages[-1]["type"] != "response.done":
                    messages.append(ws.receive_json())

                assert not any(message["type"] == "error" for message in messages)
                assert messages[-1]["response"]["usage"]["total_tokens"] == 0

    def test_cancelled_usage_on_ordered_path_does_not_leak_into_next_response(self, setup):
        app, service, _, output_queue, _, _, _, _, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                conn_id = list(service._conns)[0]
                stale_generation = cancel_scope.generation
                service.response._ensure_response(conn_id, "cancelled")
                ws.send_json({"type": "response.cancel"})
                assert ws.receive_json()["type"] == "response.done"

                output_queue.put(
                    TokenUsageEvent(
                        input_tokens=11,
                        output_tokens=7,
                        response_key="cancelled",
                        cancel_generation=stale_generation,
                    )
                )
                deadline = time.monotonic() + 1
                while service.total_usage.input_tokens != 11 and time.monotonic() < deadline:
                    time.sleep(0.01)

                output_queue.put(
                    AudioOutput(
                        audio=AUDIO_RESPONSE_DONE,
                        response_key="cancelled",
                        cancel_generation=stale_generation,
                    )
                )
                deadline = time.monotonic() + 1
                while cancel_scope.discarding and time.monotonic() < deadline:
                    time.sleep(0.01)

                output_queue.put(AssistantOutputEvent(text="fresh", response_key="fresh"))
                output_queue.put(AssistantResponseDoneEvent(response_key="fresh"))
                output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, response_key="fresh"))
                messages = []
                while not messages or messages[-1]["type"] != "response.done":
                    messages.append(ws.receive_json())

                assert service.total_usage.input_tokens == 11
                assert service.total_usage.output_tokens == 7
                assert messages[-1]["response"]["usage"]["total_tokens"] == 0

    def test_cancelled_response_key_cannot_reopen_while_idle(self, setup):
        app, service, _, output_queue, _, _, _, _, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created

                ws.send_json({"type": "response.create"})
                assert ws.receive_json()["type"] == "response.created"
                request = service.text_prompt_queue.get_nowait()
                ws.send_json({"type": "response.cancel"})
                assert ws.receive_json()["type"] == "response.done"

                # The cancelled request may only begin processing after cancel,
                # so generation alone cannot distinguish this output as stale.
                current_generation = cancel_scope.generation
                output_queue.put(
                    AssistantOutputEvent(
                        text="late response",
                        response_key=request.response_key,
                        cancel_generation=current_generation,
                    )
                )
                output_queue.put(
                    AssistantResponseDoneEvent(
                        response_key=request.response_key,
                        cancel_generation=current_generation,
                    )
                )
                output_queue.put(
                    AudioOutput(
                        audio=AUDIO_RESPONSE_DONE,
                        response_key=request.response_key,
                        cancel_generation=current_generation,
                    )
                )
                time.sleep(0.15)

                state = service._state(list(service._conns.keys())[0])
                assert not state.in_response
                assert service.total_usage.responses_completed == 0
                assert output_queue.empty()

    def test_partial_failed_response_drains_audio_before_failed_done(self, setup):
        app, _, _, output_queue, _, _, _, _, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                response_key = "response_1"
                generation = cancel_scope.generation
                output_queue.put(
                    AssistantOutputEvent(
                        parts=[AssistantTextPart(text="partial response")],
                        response_key=response_key,
                        cancel_generation=generation,
                    )
                )
                output_queue.put(
                    AudioOutput(
                        audio=_pcm_bytes(256),
                        response_key=response_key,
                        cancel_generation=generation,
                    )
                )

                messages = []
                while not any(message["type"] == "response.output_audio.delta" for message in messages):
                    messages.append(ws.receive_json())

                output_queue.put(
                    AudioOutput(
                        audio=_pcm_bytes(128),
                        response_key=response_key,
                        cancel_generation=generation,
                    )
                )
                output_queue.put(
                    ResponseFailedEvent(
                        message="provider stream failed",
                        response_key=response_key,
                        cancel_generation=generation,
                    )
                )
                output_queue.put(
                    AudioOutput(
                        audio=AUDIO_RESPONSE_DONE,
                        response_key=response_key,
                        cancel_generation=generation,
                    )
                )

                while not messages or messages[-1]["type"] != "response.done":
                    messages.append(ws.receive_json())

                created = [message for message in messages if message["type"] == "response.created"]
                deltas = [message for message in messages if message["type"] == "response.output_audio.delta"]
                errors = [message for message in messages if message["type"] == "error"]
                assert len(created) == 1
                assert len(deltas) == 2
                assert len(errors) == 1
                assert messages[-1]["response"]["id"] == created[0]["response"]["id"]
                assert messages[-1]["response"]["status"] == "failed"
                assert messages.index(errors[0]) < messages.index(messages[-1])

    def test_current_generation_text_survives_stuck_discarding(self, setup):
        """Regression: a fresh response's transcript must survive a stuck discard guard.

        A superseded speculative turn can leave ``cancel_scope.discarding`` stuck True
        (its TTS dropped the stale ``EndOfResponse`` without emitting AUDIO_RESPONSE_DONE,
        so ``response_done()`` never cleared the flag). The next response's audio is tagged
        with the current generation and streams fine, but the assistant text used to be
        blanket-dropped while discarding — leaving audio + ``response.done`` with no
        ``response.output_audio_transcript.done``. The text is now discarded by the same
        generation-aware rule as audio, so a current-generation transcript is kept.
        """
        app, _, _, output_queue, _, _, _, _, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                cancel_scope.cancel()  # discarding=True, generation bumped; sentinel never arrived
                current_generation = cancel_scope.generation
                assert cancel_scope.discarding

                output_queue.put(AssistantOutputEvent(text="hello there", cancel_generation=current_generation))
                output_queue.put(AudioOutput(audio=_pcm_bytes(256), cancel_generation=current_generation))
                output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, cancel_generation=current_generation))

                types: list[str] = []
                transcript = None
                for _ in range(8):
                    msg = ws.receive_json()
                    types.append(msg["type"])
                    if msg["type"] == "response.output_audio_transcript.done":
                        transcript = msg["transcript"]
                    if msg["type"] == "response.done":
                        break
                assert "response.output_audio_transcript.done" in types
                assert transcript == "hello there"

    def test_audio_batching_preserves_ordered_output_boundaries(self, setup):
        app, _, _, output_queue, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                response_key = "response_1"
                output_queue.put(
                    AssistantOutputEvent(
                        response_key=response_key,
                        parts=[AssistantTextPart(text="before")],
                    )
                )
                output_queue.put(
                    AssistantOutputEvent(
                        response_key=response_key,
                        parts=[
                            AssistantToolCallPart(
                                tool={
                                    "type": "function_call",
                                    "call_id": "c1",
                                    "name": "tool",
                                    "arguments": "{}",
                                }
                            )
                        ],
                    )
                )
                output_queue.put(
                    AssistantOutputEvent(
                        response_key=response_key,
                        parts=[AssistantTextPart(text="after")],
                    )
                )
                output_queue.put(AssistantResponseDoneEvent(response_key=response_key))
                # The first text segment intentionally produces no audio. The
                # later segment must still retain its post-tool output index.
                output_queue.put(
                    AudioOutput(
                        audio=_pcm_bytes(256),
                        response_key=response_key,
                    )
                )
                output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, response_key=response_key))

                messages = []
                while not messages or messages[-1]["type"] != "response.done":
                    messages.append(ws.receive_json())

                response_events = [message for message in messages if message["type"].startswith("response.")]
                assert [message["type"] for message in response_events] == [
                    "response.created",
                    "response.output_item.added",
                    "response.content_part.added",
                    "response.output_audio_transcript.delta",
                    "response.output_audio_transcript.done",
                    "response.content_part.done",
                    "response.output_item.done",
                    "response.output_item.added",
                    "response.function_call_arguments.done",
                    "response.output_item.done",
                    "response.output_item.added",
                    "response.content_part.added",
                    "response.output_audio_transcript.delta",
                    "response.output_audio.delta",
                    "response.output_audio.done",
                    "response.output_audio_transcript.done",
                    "response.content_part.done",
                    "response.output_item.done",
                    "response.done",
                ]
                item_events = response_events[1:-1]
                assert [message["output_index"] for message in item_events] == [0] * 6 + [1] * 3 + [2] * 8
                output = response_events[-1]["response"]["output"]
                assert [item["type"] for item in output] == ["message", "function_call", "message"]
                for message in item_events:
                    item_id = message["item"]["id"] if "item" in message else message["item_id"]
                    assert output[message["output_index"]]["id"] == item_id
                assert [item["content"][0]["transcript"] for item in output if item["type"] == "message"] == [
                    "before",
                    "after",
                ]

                # The same stream, checked against the OpenAI SDK's own models
                # and the documented lifecycle rules.
                assert_response_lifecycle_contract(
                    parse_wire_events(response_events), wants_audio=True, expected_status="completed"
                )

    def test_early_tool_in_text_only_response_closes_the_message_over_the_socket(self, setup):
        """The maintainer's repro, driven through the real transport.

        Text-only output, the tool exposed early on the side channel, then the
        ordered text, tool, text, then a client ``response.cancel`` while the
        second message is still open. The first message finished streaming, so
        its lifecycle must close at the tool boundary and keep ``completed``
        through ``response.done``; only the open message may be ``incomplete``.
        """
        app, service, _, output_queue, text_output_queue, *_ = setup
        tool = AssistantToolCallPart(tool={"type": "function_call", "call_id": "c1", "name": "tool", "arguments": "{}"})
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                ws.send_json({"type": "response.create", "response": {"output_modalities": ["text"]}})
                created = ws.receive_json()
                assert created["type"] == "response.created"
                assert created["response"]["output_modalities"] == ["text"]
                conn_id = list(service._conns)[0]
                response_key = service._state(conn_id).current_response_key

                # Side channel first, then the ordered stream catches up.
                text_output_queue.put(
                    AssistantToolCallReadyEvent(response_key=response_key, output_sequence=1, part=tool)
                )
                output_queue.put(
                    AssistantOutputEvent(
                        response_key=response_key,
                        output_sequence=0,
                        parts=[AssistantTextPart(text="before")],
                    )
                )
                output_queue.put(AssistantOutputEvent(response_key=response_key, output_sequence=1, parts=[tool]))
                output_queue.put(
                    AssistantOutputEvent(
                        response_key=response_key,
                        output_sequence=2,
                        parts=[AssistantTextPart(text="after")],
                    )
                )

                # Wait until the second message is open on the wire, then cancel.
                messages = [created]
                while not (messages[-1]["type"] == "response.output_text.delta" and messages[-1]["output_index"] == 2):
                    messages.append(ws.receive_json())
                ws.send_json({"type": "response.cancel"})
                while messages[-1]["type"] != "response.done":
                    messages.append(ws.receive_json())

                response_events = [message for message in messages if message["type"].startswith("response.")]
                assert_response_lifecycle_contract(
                    parse_wire_events(response_events),
                    wants_audio=False,
                    expected_status="cancelled",
                )
                closes = [
                    (message["output_index"], message["item"]["status"])
                    for message in response_events
                    if message["type"] == "response.output_item.done"
                ]
                assert closes == [(0, "completed"), (1, "completed"), (2, "incomplete")]
                final = response_events[-1]["response"]["output"]
                assert [item["status"] for item in final] == ["completed", "completed", "incomplete"]
                # The first message closed at the tool boundary, before the
                # second message was even announced.
                types = [message["type"] for message in response_events]
                first_close = types.index("response.output_item.done")
                second_message_added = [
                    i
                    for i, message in enumerate(response_events)
                    if message["type"] == "response.output_item.added" and message["output_index"] == 2
                ][0]
                assert first_close < second_message_added

    def test_whitespace_only_audio_response_completes_without_output_identity(self, setup):
        app, service, _, output_queue, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                conn_id = list(service._conns.keys())[0]
                response_key = "response_whitespace"
                service._state(conn_id).mark_response_pending(response_key)
                output_queue.put(
                    AssistantOutputEvent(
                        response_key=response_key,
                        parts=[AssistantTextPart(text="   \n")],
                    )
                )
                output_queue.put(AssistantResponseDoneEvent(response_key=response_key))
                output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, response_key=response_key))

                messages = []
                while not messages or messages[-1]["type"] != "response.done":
                    messages.append(ws.receive_json())

                assert [message["type"] for message in messages] == ["response.created", "response.done"]
                assert messages[-1]["response"]["output"] == []
                assert not service._state(conn_id).in_response

    def test_response_keys_keep_consecutive_silent_responses_separate(self, setup):
        app, service, _, output_queue, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                conn_id = list(service._conns.keys())[0]
                state = service._state(conn_id)
                for response_key, text in (("response_1", "first"), ("response_2", "second")):
                    state.mark_response_pending(response_key)
                    output_queue.put(AssistantOutputEvent(response_key=response_key, text=text))
                    output_queue.put(AssistantResponseDoneEvent(response_key=response_key))
                    output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, response_key=response_key))

                messages = []
                while sum(message["type"] == "response.done" for message in messages) < 2:
                    messages.append(ws.receive_json())

                done = [message for message in messages if message["type"] == "response.done"]
                assert len(done) == 2
                assert [
                    message["delta"]
                    for message in messages
                    if message["type"] == "response.output_audio_transcript.delta"
                ] == ["first", "second"]
                assert [item["content"][0]["transcript"] for item in done[0]["response"]["output"]] == ["first"]
                assert [item["content"][0]["transcript"] for item in done[1]["response"]["output"]] == ["second"]
                first_done_index = messages.index(done[0])
                second_created_index = next(
                    index
                    for index, message in enumerate(messages)
                    if index > first_done_index and message["type"] == "response.created"
                )
                assert first_done_index < second_created_index

    def test_stale_tagged_response_done_does_not_finish_current_response(self, setup):
        app, service, _, output_queue, _, _, _, _, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                conn_id = list(service._conns.keys())[0]
                stale_generation = cancel_scope.generation
                service.response._ensure_response(conn_id)
                service.finish_response(conn_id, status="cancelled")
                cancel_scope.cancel()
                current_response_id, _ = service.response._ensure_response(conn_id)

                output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, cancel_generation=stale_generation))
                time.sleep(0.15)

                state = service._state(conn_id)
                assert state.in_response
                assert state.current_response_id == current_response_id

    def test_response_done_observes_ordered_usage_despite_text_backlog(self, setup):
        app, service, _, output_queue, text_output_queue, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                conn_id = list(service._conns.keys())[0]
                response_key = "response_1"

                for _ in range(5):
                    text_output_queue.put(PipelineEvent(type="test_backlog"))

                output_queue.put(
                    AssistantOutputEvent(
                        response_key=response_key,
                        text="",
                        tools=[{"type": "function_call", "call_id": "c1", "name": "f1", "arguments": "{}"}],
                    )
                )
                output_queue.put(TokenUsageEvent(response_key=response_key, input_tokens=10, output_tokens=5))
                output_queue.put(AssistantResponseDoneEvent(response_key=response_key))
                output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, response_key=response_key))

                assert ws.receive_json()["type"] == "response.created"
                assert ws.receive_json()["type"] == "response.output_item.added"
                assert ws.receive_json()["type"] == "response.function_call_arguments.done"
                assert ws.receive_json()["type"] == "response.output_item.done"
                done = ws.receive_json()
                assert done["type"] == "response.done"
                assert done["response"]["usage"]["input_tokens"] == 10
                assert done["response"]["usage"]["output_tokens"] == 5

                assert service.total_usage.input_tokens == 10
                assert service.total_usage.output_tokens == 5
                assert service._state(conn_id).response_usage.input_tokens == 0
                assert service._state(conn_id).response_usage.output_tokens == 0

    def test_speech_started_does_not_cancel_when_interrupt_disabled(self, setup):
        """With interrupt_response=False, speech during playback should NOT cancel or flush."""
        from openai.types.realtime.realtime_audio_input_turn_detection import ServerVad

        app, service, _, output_queue, text_output_queue, _, _, response_playing, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()  # session.created
                conn_id = list(service._conns.keys())[0]
                service._state(conn_id).runtime_config.session.audio.input.turn_detection = ServerVad(
                    type="server_vad",
                    interrupt_response=False,
                )
                _, response_item_id = service.response._ensure_response(conn_id)
                response_playing.set()
                text_output_queue.put(SpeechStartedEvent())
                msg = ws.receive_json()
                assert msg["type"] == "input_audio_buffer.speech_started"
                time.sleep(0.15)
                assert response_playing.is_set(), "response_playing should remain set"
                assert not cancel_scope.discarding, "cancel_scope should not be discarding"
                assert service._state(conn_id).in_response, "response should still be active"
                assert service._state(conn_id).current_item_id == response_item_id


# ===================================================================
# Cleanup
# ===================================================================


class TestCleanup:
    def test_new_connection_resets_discard_after_invalidating_generation(self, setup):
        """connect-time _clean_unit cancels+resets: stale work is invalidated, discarding cleared."""
        app, _, *_rest, cancel_scope = setup
        cancel_scope.cancel()
        assert cancel_scope.discarding
        assert cancel_scope.generation == 1
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                assert not cancel_scope.discarding
                assert cancel_scope.generation == 2

    def test_disconnect_bumps_cancel_scope_generation(self, setup):
        """_clean_unit() on disconnect calls cancel() so in-flight generations go stale."""
        app, _, _, _, _, _, _, _, cancel_scope = setup
        assert cancel_scope.generation == 0
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                assert cancel_scope.generation == 1
            # disconnect triggers _clean_unit again + drain (short timeout in tests)
            time.sleep(0.3)
        assert cancel_scope.generation == 2

    def test_disconnect_unregisters(self, setup):
        app, service, input_queue, output_queue, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                assert len(service._conns) == 1
            # Simulate the handler chain consuming SESSION_END so the release
            # task can complete and unregister the session.
            _simulate_session_end_drain(input_queue, output_queue)
            time.sleep(0.3)
            assert len(service._conns) == 0

    def test_last_disconnect_cancels_and_clears_response_state(self, setup):
        app, service, input_queue, output_queue, _, _, _, response_playing, cancel_scope = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                conn_id = list(service._conns.keys())[0]
                service.response._ensure_response(conn_id)
                response_playing.set()
                output_queue.put(_pcm_bytes(256))
                output_queue.put(AssistantOutputEvent(text="stale"))
            _simulate_session_end_drain(input_queue, output_queue)
            time.sleep(0.3)

        assert not cancel_scope.discarding
        assert cancel_scope.generation == 2
        assert not response_playing.is_set()
        assert output_queue.empty()

    def test_disconnect_drains_output_held_for_unclaimed_prefetch(self):
        unit = _make_unit(0)
        app = create_app(pool=[unit], stop_event=ThreadingEvent())
        cleanup: list[str] = []
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                assert unit.session is not None
                conn_id = unit.session.session_id
                st = unit.service._state(conn_id)
                transaction = ResponsePrefetchTransaction()
                request = GenerateResponseRequest(
                    runtime_config=st.runtime_config,
                    prefetch_transaction=transaction,
                )
                st.tool_followup_prefetch_request = request
                st.tool_followup_prefetch_origin_response_key = "response_origin"
                st.mark_response_pending(request.response_key)
                transaction.complete(lambda: cleanup.append("committed"))
                unit.output_queue.put(
                    TokenUsageEvent(response_key=request.response_key, input_tokens=11, output_tokens=4)
                )
                unit.output_queue.put(
                    TokenUsageEvent(response_key=request.response_key, input_tokens=6, output_tokens=2)
                )
                unit.output_queue.put(AssistantOutputEvent(text="queued", response_key=request.response_key))
                time.sleep(0.1)
                assert isinstance(unit.session.pending_output_item, TokenUsageEvent)

            _simulate_session_end_drain(unit.input_queue, unit.output_queue)
            time.sleep(0.3)

            assert unit.session is None
            assert list(unit.service._conns) == []
            transaction.claim()
            assert cleanup == []
            assert unit.service.total_usage.input_tokens == 17
            assert unit.service.total_usage.output_tokens == 6


# ===================================================================
# Drain / release robustness
# ===================================================================


class TestDrainRelease:
    def test_barge_in_flush_preserves_completed_audio_input(self):
        q: Queue = Queue()
        audio_event = AudioInputCompletedEvent(audio=np.zeros(1600, dtype=np.float32), audio_duration_s=0.1)
        q.put(AssistantOutputEvent(text="stale"))
        q.put(audio_event)

        router_module._flush_queue(q, preserve=router_module._keep_user_text_event)

        assert q.get_nowait() is audio_event
        assert q.empty()

    def test_barge_in_flush_preserves_transcription_failure(self):
        q: Queue = Queue()
        failure_event = TranscriptionFailedEvent(
            message="transcription request timed out",
            turn_id="turn_1",
            turn_revision=0,
        )
        q.put(AssistantOutputEvent(text="stale"))
        q.put(failure_event)

        router_module._flush_queue(q, preserve=router_module._keep_user_text_event)

        assert q.get_nowait() is failure_event
        assert q.empty()

    def test_barge_in_flush_preserves_session_end(self):
        """The output_queue flush on barge-in must not swallow an in-flight
        SESSION_END — losing it would leave the release task waiting forever."""
        q: Queue = Queue()
        q.put(_pcm_bytes(10))
        q.put(PipelineControlMessage(SESSION_END.kind, session_id="sess_a"))
        q.put(_pcm_bytes(10))
        router_module._flush_queue(q, preserve=router_module._keep_cancel_bookkeeping)
        assert is_control_message(q.get_nowait(), SESSION_END.kind)
        assert q.empty()

    def test_quarantine_keeps_unit_unclaimable_when_session_end_never_drains(self, setup, monkeypatch):
        """With no handler chain, SESSION_END never reaches output_queue; past
        the quarantine timeout the session is unregistered (no more chat
        mutation or billing) but the unit must NOT become claimable — its
        handlers could still emit the old session's output."""
        monkeypatch.setattr(router_module, "SESSION_END_QUARANTINE_TIMEOUT_S", 0.2)
        app, service, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
            time.sleep(0.8)
            assert len(service._conns) == 0
            pool = client.get("/v1/pool").json()
            assert pool["in_use"] == 1
            assert pool["units"][0]["state"] == "stuck"
            assert pool["units"][0]["stuck_for_s"] >= 0
            with client.websocket_connect("/v1/realtime") as ws2:
                msg = ws2.receive_json()
                assert msg["type"] == "error"
                assert msg["error"]["type"] == "session_limit_reached"

    def test_quarantined_unit_returns_to_pool_after_late_drain(self, setup, monkeypatch):
        """If SESSION_END eventually drains after the quarantine kicked in, the
        chain has proven itself clean and the unit becomes claimable again."""
        monkeypatch.setattr(router_module, "SESSION_END_QUARANTINE_TIMEOUT_S", 0.2)
        app, service, input_queue, output_queue, *_ = setup
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
            time.sleep(0.8)
            assert client.get("/v1/pool").json()["units"][0]["state"] == "stuck"
            # Late drain: the wedged "handler chain" finally forwards SESSION_END.
            _simulate_session_end_drain(input_queue, output_queue)
            time.sleep(0.3)
            assert client.get("/v1/pool").json()["in_use"] == 0
            with client.websocket_connect("/v1/realtime") as ws2:
                assert ws2.receive_json()["type"] == "session.created"

    def test_stale_session_end_does_not_satisfy_next_sessions_drain(self):
        """A SESSION_END tagged with a force-released session's id must not set
        `drained` for the session that claimed the unit afterwards."""
        unit = _make_unit(0)
        app = create_app(pool=[unit], stop_event=ThreadingEvent())
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                assert unit.session is not None
                unit.output_queue.put(PipelineControlMessage(SESSION_END.kind, session_id="sess_stale"))
                time.sleep(0.3)
                assert not unit.session.drained.is_set()
                unit.output_queue.put(PipelineControlMessage(SESSION_END.kind, session_id=unit.session.session_id))
                time.sleep(0.3)
                assert unit.session.drained.is_set()

    def test_register_failure_still_releases_unit(self, setup, monkeypatch):
        """An exception during session setup (after the claim) must not leak the
        slot: the finally still enqueues SESSION_END and spawns the release task."""
        app, service, input_queue, output_queue, *_ = setup

        def _boom():
            raise RuntimeError("register failed")

        monkeypatch.setattr(service, "register", _boom)
        with TestClient(app) as client:
            try:
                with client.websocket_connect("/v1/realtime"):
                    pass
            except Exception:
                pass
            _simulate_session_end_drain(input_queue, output_queue)
            time.sleep(0.3)
            assert client.get("/v1/pool").json()["in_use"] == 0


# ===================================================================
# Pool semantics (new in pool refactor)
# ===================================================================


def _make_unit(index: int):
    return make_pipeline_unit(index=index)


class TestPool:
    @pytest.mark.parametrize(
        ("warm_auto", "supports_auto"),
        [(False, True), (True, False), (True, True)],
        ids=["disabled-default", "enabled-without-auto", "enabled-with-auto"],
    )
    def test_startup_warms_detector_only_if_enabled_and_a_unit_accepts_auto(self, warm_auto, supports_auto):
        units = [_make_unit(0), _make_unit(1)]
        units[0].service.stt_auto_reset_supported = False
        units[1].service.stt_auto_reset_supported = supports_auto
        detector = language_detection.warm_language_detector
        detector.cache_clear()
        kwargs = {"warm_auto_language_detector": True} if warm_auto else {}
        app = create_app(pool=units, stop_event=ThreadingEvent(), **kwargs)
        expected_warm = warm_auto and supports_auto
        with TestClient(app):
            assert detector.cache_info().misses == int(expected_warm)
            if expected_warm:
                service = units[1].service
                conn_id = service.register()
                update = service.parse_client_event(
                    {
                        "type": "session.update",
                        "session": {"type": "realtime", "audio": {"input": {"transcription": {"language": "auto"}}}},
                    }
                )
                assert service.handle_session_update(conn_id, update) is None
                processor = LMOutputProcessor.__new__(LMOutputProcessor)
                processor.setup()
                outputs = processor.process(
                    LLMResponseChunk(
                        text="I can help you find the train station in London.",
                        language_code="es",
                        runtime_config=service._state(conn_id).runtime_config,
                    )
                )
                assert next(item for item in outputs if isinstance(item, TTSInput)).tts_language_code == "en"
                assert detector.cache_info().misses == 1

    @pytest.mark.parametrize(
        ("stt_languages", "tts_languages", "selection", "shared", "selectable"),
        [
            ({"en", "es"}, {"en", "fr"}, True, ["en"], ["en"]),
            ({"en", "es"}, {"en", "es"}, False, ["en", "es"], []),
            (None, {"en"}, True, None, None),
            ({"en"}, None, True, None, None),
            (None, None, False, None, []),
            (set(), {"en"}, True, [], []),
            ({"es"}, {"en"}, True, [], []),
        ],
    )
    def test_language_capabilities_preserve_unknown_and_separate_coverage_from_selection(
        self, stt_languages, tts_languages, selection, shared, selectable
    ):
        unit = _make_unit(0)
        service = unit.service
        service.stt_language_capabilities = SpeechLanguageCapabilities(
            None if stt_languages is None else frozenset(stt_languages), selection, True
        )
        service.tts_language_capabilities = SpeechLanguageCapabilities(
            None if tts_languages is None else frozenset(tts_languages), True, None
        )
        service.stt_supported_languages = stt_languages
        service.tts_supported_languages = tts_languages
        service.stt_auto_reset_supported = False
        app = create_app(pool=[unit, _make_unit(1)], stop_event=ThreadingEvent())
        with TestClient(app) as client:
            response = client.get("/v1/realtime/capabilities")
            assert response.status_code == 200
            pipelines = response.json()["pipelines"]
            assert [pipeline["index"] for pipeline in pipelines] == [0, 1]
            discovered = pipelines[0]

            def codes(languages):
                return None if languages is None else [language["code"] for language in languages]

            assert codes(discovered["stt"]["languages"]) == (None if stt_languages is None else sorted(stt_languages))
            assert codes(discovered["tts"]["languages"]) == (None if tts_languages is None else sorted(tts_languages))
            assert codes(discovered["conversation"]["languages"]) == shared
            assert codes(discovered["conversation"]["selectable_languages"]) == selectable
            assert discovered["stt"]["supports_language_selection"] is selection
            assert discovered["stt"]["supports_auto"] is True
            assert discovered["tts"]["supports_auto"] is None
            assert discovered["conversation"]["session_auto_supported"] is False
            assert pipelines[1]["conversation"]["languages"] is None
            assert client.get("/v1/pool").json()["in_use"] == 0
            assert service.get_usage()["connections"] == 0
            with client.websocket_connect("/v1/realtime") as ws:
                ws.receive_json()
                assert client.get("/v1/realtime/capabilities").json() == response.json()
                for language in discovered["conversation"]["selectable_languages"] or []:
                    ws.send_json(
                        {
                            "type": "session.update",
                            "session": {
                                "type": "realtime",
                                "audio": {"input": {"transcription": {"language": language["name"].title()}}},
                            },
                        }
                    )
                    updated = ws.receive_json()
                    assert updated["type"] == "session.updated"
                    assert updated["session"]["audio"]["input"]["transcription"]["language"] == language["code"]

    def test_pool_endpoint_reports_idle_state(self):
        pool = [_make_unit(0), _make_unit(1)]
        app = create_app(pool=pool, stop_event=ThreadingEvent())
        with TestClient(app) as client:
            r = client.get("/v1/pool")
            assert r.status_code == 200
            data = r.json()
            assert data["size"] == 2
            assert data["in_use"] == 0
            assert [u["session_id"] for u in data["units"]] == [None, None]

    def test_two_clients_claim_two_slots_third_rejected(self):
        pool = [_make_unit(0), _make_unit(1)]
        app = create_app(pool=pool, stop_event=ThreadingEvent())
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws1:
                ws1.receive_json()  # session.created
                with client.websocket_connect("/v1/realtime") as ws2:
                    ws2.receive_json()  # session.created (different unit)
                    with client.websocket_connect("/v1/realtime") as ws3:
                        msg = ws3.receive_json()
                        assert msg["type"] == "error"
                        assert msg["error"]["type"] == "session_limit_reached"
                    # Pool now reports 2 in_use
                    r = client.get("/v1/pool")
                    assert r.json()["in_use"] == 2

    def test_usage_aggregates_errors_by_type_across_units(self):
        pool = [_make_unit(0), _make_unit(1)]
        pool[0].service.total_usage.record_error("foo")
        pool[0].service.total_usage.record_error("foo")
        pool[1].service.total_usage.record_error("bar")
        app = create_app(pool=pool, stop_event=ThreadingEvent())
        with TestClient(app) as client:
            data = client.get("/v1/usage").json()
            assert data["errors_by_type"] == {"foo": 2, "bar": 1}
            assert data["total_errors"] == 3


@pytest.mark.parametrize("reason", ["max_output_tokens", "content_filter"])
def test_partial_incomplete_response_drains_audio_before_done(setup, reason):
    app, _, _, output_queue, _, _, _, _, cancel_scope = setup
    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime") as ws:
            ws.receive_json()  # session.created
            output_rate = 24000
            ws.send_json(
                {
                    "type": "session.update",
                    "session": {
                        "type": "realtime",
                        "audio": {"output": {"format": {"type": "audio/pcm", "rate": output_rate}}},
                    },
                }
            )
            assert ws.receive_json()["type"] == "session.updated"
            response_key = "incomplete_response"
            generation = cancel_scope.generation
            for item in [
                AssistantOutputEvent(text="partial response", response_key=response_key, cancel_generation=generation),
                AudioOutput(audio=_pcm_bytes(256), response_key=response_key, cancel_generation=generation),
                AudioOutput(audio=_pcm_bytes(128), response_key=response_key, cancel_generation=generation),
                AssistantResponseDoneEvent(
                    response_key=response_key,
                    cancel_generation=generation,
                    status="incomplete",
                    reason=reason,
                ),
                AudioOutput(audio=AUDIO_RESPONSE_DONE, response_key=response_key, cancel_generation=generation),
            ]:
                output_queue.put(item)

            messages = []
            while not messages or messages[-1]["type"] != "response.done":
                messages.append(ws.receive_json())
            response = messages[-1]["response"]
            assert response["status"] == "incomplete"
            assert response["status_details"]["reason"] == reason
            assert response["status_details"].get("error") is None
            assert not any(message["type"] == "error" for message in messages)
            pcm = b"".join(
                base64.b64decode(message["delta"])
                for message in messages
                if message["type"] == "response.output_audio.delta"
            )
            # The router may batch chunks; count samples instead of deltas.
            assert len(pcm) == round(384 * output_rate / 16000) * 2
            assert sum(message["type"] == "response.output_audio.done" for message in messages) == 1
            parsed = parse_wire_events(messages)
            assert_response_lifecycle_contract(parsed, wants_audio=True, expected_status="incomplete")


def test_visemes_precede_matching_audio_and_survive_batch_boundaries(setup):
    from speech_to_speech.pipeline.visemes import Viseme

    app, _, _, output_queue, *_ = setup
    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime") as ws:
            ws.receive_json()
            output_queue.put(AudioOutput(audio=_pcm_bytes(256), visemes=[Viseme(viseme=21, start_s=0, end_s=0.016)]))
            output_queue.put(AudioOutput(audio=_pcm_bytes(256), visemes=[Viseme(viseme=6, start_s=0.016, end_s=0.032)]))
            output_queue.put(AUDIO_RESPONSE_DONE)
            events = []
            while not events or events[-1]["type"] != "response.done":
                events.append(ws.receive_json())
            kinds = [event["type"] for event in events]
            assert kinds[:7] == [
                "response.created",
                "response.output_item.added",
                "response.content_part.added",
                "speech_to_speech.output_audio.visemes",
                "response.output_audio.delta",
                "speech_to_speech.output_audio.visemes",
                "response.output_audio.delta",
            ]
            first, second = events[3], events[5]
            assert first["visemes"] == [{"viseme": 21, "start_s": 0.0, "end_s": 0.016}]
            assert second["visemes"] == [{"viseme": 6, "start_s": 0.016, "end_s": 0.032}]
            assert first["response_id"] == second["response_id"] == events[0]["response"]["id"]
            assert first["item_id"] == second["item_id"] == events[4]["item_id"] == events[6]["item_id"]
            assert first["output_index"] == first["content_index"] == 0
            assert base64.b64decode(events[4]["delta"]) == _pcm_bytes(256)
            assert base64.b64decode(events[6]["delta"]) == _pcm_bytes(256)


def test_cancelled_audio_does_not_publish_visemes(setup):
    from speech_to_speech.pipeline.visemes import Viseme

    app, _, _, output_queue, _, _, _, _, scope = setup
    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime") as ws:
            ws.receive_json()
            scope.cancel()
            output_queue.put(
                AudioOutput(
                    audio=_pcm_bytes(256),
                    cancel_generation=0,
                    visemes=[Viseme(viseme=21, start_s=0, end_s=0.016)],
                )
            )
            output_queue.put(AudioOutput(audio=_pcm_bytes(256), cancel_generation=scope.generation))
            output_queue.put(AudioOutput(audio=AUDIO_RESPONSE_DONE, cancel_generation=scope.generation))
            events = []
            while not events or events[-1]["type"] != "response.done":
                events.append(ws.receive_json())
            assert not any(event["type"] == "speech_to_speech.output_audio.visemes" for event in events)


def test_cancellation_while_visemes_send_does_not_restart_audio(setup, monkeypatch):
    from speech_to_speech.pipeline.visemes import Viseme

    app, service, _, output_queue, _, _, _, _, scope = setup
    visemes_sent = ThreadingEvent()
    release_send = ThreadingEvent()
    audio_sends = []
    original_events = router_module.WebSocketTransport.send_events
    original_audio = router_module.WebSocketTransport.send_audio_chunk

    async def hold_after_visemes(transport, events):
        await original_events(transport, events)
        if any(event.type == "speech_to_speech.output_audio.visemes" for event in events):
            visemes_sent.set()
            while not release_send.is_set():
                await asyncio.sleep(0.001)

    async def observe_audio(transport, *args, **kwargs):
        audio_sends.append(args)
        await original_audio(transport, *args, **kwargs)

    monkeypatch.setattr(router_module.WebSocketTransport, "send_events", hold_after_visemes)
    monkeypatch.setattr(router_module.WebSocketTransport, "send_audio_chunk", observe_audio)
    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime") as ws:
            ws.receive_json()
            ws.send_json({"type": "response.create"})
            assert ws.receive_json()["type"] == "response.created"
            conn_id = list(service._conns)[0]
            response_key = service._state(conn_id).current_response_key
            output_queue.put(
                AudioOutput(
                    audio=_pcm_bytes(256),
                    response_key=response_key,
                    cancel_generation=scope.generation,
                    visemes=[Viseme(viseme=21, start_s=0, end_s=0.016)],
                )
            )
            assert visemes_sent.wait(timeout=1)
            try:
                events = [ws.receive_json() for _ in range(3)]
                assert events[-1]["type"] == "speech_to_speech.output_audio.visemes"
                ws.send_json({"type": "response.cancel"})
                while ws.receive_json()["type"] != "response.done":
                    pass
            finally:
                release_send.set()
            time.sleep(0.1)
            assert audio_sends == []
            assert not service._state(conn_id).in_response


def test_response_cancel_unblocks_pending_speculative_output_during_reopen_grace():
    unit, tracker = _make_unit(0), SpeculativeTurnTracker()
    unit.service.speculative_turns = tracker
    with TestClient(create_app(pool=[unit], stop_event=ThreadingEvent())) as client:
        with client.websocket_connect("/v1/realtime") as ws:
            ws.receive_json()
            assert unit.session is not None
            state = unit.service._state(unit.session.session_id)
            turn_id, rev = tracker.start_turn()
            tracker.start_reopen_grace(turn_id, rev, grace_s=1.0)
            state.mark_response_pending("resp_spec")

            unit.output_queue.put(
                AssistantOutputEvent(
                    text="stale",
                    response_key="resp_spec",
                    turn_id=turn_id,
                    turn_revision=rev,
                    cancel_generation=unit.cancel_scope.generation,
                )
            )
            deadline = time.monotonic() + 1.0
            while unit.session.pending_output_item is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert isinstance(unit.session.pending_output_item, AssistantOutputEvent)

            started_at = time.monotonic()
            ws.send_json({"type": "response.cancel"})
            ws.send_json({"type": "response.create"})
            assert ws.receive_json()["type"] == "response.created"
            fresh_key, fresh_gen = state.current_response_key, unit.cancel_scope.generation
            for item in (
                AssistantOutputEvent(text="fresh", response_key=fresh_key, cancel_generation=fresh_gen),
                AssistantResponseDoneEvent(response_key=fresh_key, cancel_generation=fresh_gen),
                AudioOutput(audio=AUDIO_RESPONSE_DONE, response_key=fresh_key, cancel_generation=fresh_gen),
            ):
                unit.output_queue.put(item)

            events = []
            while not events or events[-1]["type"] != "response.done":
                events.append(ws.receive_json())
            assert time.monotonic() - started_at < 0.5
            assert [e["delta"] for e in events if e["type"] == "response.output_audio_transcript.delta"] == ["fresh"]
            assert events[-1]["response"]["status"] == "completed"


def test_response_cancel_does_not_park_generation_done_during_reopen_grace():
    unit, tracker = _make_unit(0), SpeculativeTurnTracker()
    unit.service.speculative_turns = tracker
    with TestClient(create_app(pool=[unit], stop_event=ThreadingEvent())) as client:
        with client.websocket_connect("/v1/realtime") as ws:
            ws.receive_json()
            assert unit.session is not None
            state = unit.service._state(unit.session.session_id)
            turn_id, rev = tracker.start_turn()
            tracker.start_reopen_grace(turn_id, rev, grace_s=1.0)
            state.mark_response_pending("resp_spec")
            stale_gen = unit.cancel_scope.generation

            ws.send_json({"type": "response.cancel"})
            deadline = time.monotonic() + 1.0
            while not unit.cancel_scope.is_stale(stale_gen) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert unit.cancel_scope.is_stale(stale_gen)

            unit.text_output_queue.put(
                ResponseGenerationDoneEvent(
                    response_key="resp_spec",
                    succeeded=False,
                    turn_id=turn_id,
                    turn_revision=rev,
                    cancel_generation=stale_gen,
                )
            )
            deadline = time.monotonic() + 1.0
            while not unit.text_output_queue.empty() and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.03)
            assert unit.session.pending_text_output_items == []
            assert router_module._send_loop_wait_timeout(unit) == router_module.SEND_LOOP_WAIT_TIMEOUT_S
