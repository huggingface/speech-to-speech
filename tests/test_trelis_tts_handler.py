import json
from queue import Queue
from threading import Event, Thread

import numpy as np
import pytest
from websockets.sync.server import serve

from speech_to_speech.LLM.lm_output_processor import LMOutputProcessor
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.events import (
    AssistantOutputEvent,
    AssistantResponseDoneEvent,
    ResponseFailedEvent,
    TokenUsageEvent,
)
from speech_to_speech.pipeline.messages import (
    AUDIO_RESPONSE_DONE,
    PIPELINE_END,
    AudioOutput,
    EndOfResponse,
    LLMResponseChunk,
    TTSInput,
)
from speech_to_speech.TTS import trelis_tts_handler as trelis


@pytest.fixture
def stream(monkeypatch):
    received = Queue()
    closed = Event()

    def provider(ws):
        try:
            ws.send(json.dumps({"type": "ready", "sample_rate": 24000}))
            for message in ws:
                event = json.loads(message)
                received.put(event)
                if event.get("text") == "Fail ":
                    ws.send(json.dumps({"type": "error", "message": "private provider detail"}))
                    continue
                if event["type"] == "text":
                    ws.send(np.full(1920, 1000, dtype="<i2").tobytes())
                if event["type"] == "end":
                    ws.send(json.dumps({"type": "done"}))
        finally:
            closed.set()

    with serve(provider, "127.0.0.1", 0) as server:
        port = server.socket.getsockname()[1]
        monkeypatch.setattr(trelis, "_ENDPOINT", f"ws://127.0.0.1:{port}/speech")
        monkeypatch.setenv("TRELIS_API_KEY", "test")
        server_thread = Thread(target=server.serve_forever)
        server_thread.start()
        scope = CancelScope()
        handler = trelis.TrelisTTSHandler(
            Event(), Queue(), Queue(), setup_args=(Event(),), setup_kwargs={"cancel_scope": scope}
        )
        worker = Thread(target=handler.run)
        worker.start()
        try:
            yield handler, received, closed
        finally:
            handler.stop_event.set()
            handler.queue_in.put(PIPELINE_END)
            worker.join(3)
            server.shutdown()
            server_thread.join(3)
            assert not worker.is_alive()


def test_audio_before_next_word_and_one_flush_per_response(stream):
    handler, received, closed = stream
    processor = LMOutputProcessor(Event(), Queue(), handler.queue_in)

    def send(message):
        for item in processor.process(message):
            handler.queue_in.put(item)

    send(LLMResponseChunk(text="Good", response_key="reply"))
    assert isinstance(handler.queue_out.get(timeout=3), AssistantOutputEvent)
    first = handler.queue_out.get(timeout=3)
    assert isinstance(first, AudioOutput) and first.response_key == "reply" and first.audio.any()
    send(LLMResponseChunk(text="morning.", response_key="reply"))
    send(EndOfResponse(response_key="reply"))
    samples = [first.audio]
    while True:
        item = handler.queue_out.get(timeout=3)
        if isinstance(item, AssistantResponseDoneEvent):
            break
        if isinstance(item, AssistantOutputEvent):
            assert item.continues_audio and item.text == "morning."
        else:
            samples.append(item.audio)
    assert len(np.concatenate(samples)) == 2560
    assert handler.queue_out.get(timeout=3).audio == AUDIO_RESPONSE_DONE
    assert closed.wait(3)
    assert [received.get_nowait() for _ in range(4)] == [
        {"type": "text", "text": "Good "},
        {"type": "text", "text": "morning. "},
        {"type": "flush"},
        {"type": "end"},
    ]


@pytest.mark.parametrize("failure", [False, True])
def test_interrupt_or_failure_closes_without_flushing_and_next_turn_works(stream, failure):
    handler, received, closed = stream
    handler.queue_in.put(TTSInput(text="Stop", cancel_generation=0, response_key="first"))
    assert received.get(timeout=3)["type"] == "text"
    if failure:
        handler.queue_in.put(TokenUsageEvent(response_key="first"))
        handler.queue_in.put(ResponseFailedEvent(response_key="first"))
    else:
        handler.cancel_scope.cancel()
    assert closed.wait(3)
    assert received.empty()
    handler.queue_in.put(EndOfResponse(response_key="first", cancel_generation=0))
    handler.queue_in.put(TTSInput(text="Next", response_key="second"))
    handler.queue_in.put(EndOfResponse(response_key="second"))
    assert received.get(timeout=3) == {"type": "text", "text": "Next "}
    assert received.get(timeout=3)["type"] == "flush"
    assert received.get(timeout=3)["type"] == "end"


def test_provider_failure_reported_once_and_remaining_words_skipped(stream):
    handler, received, closed = stream
    handler.queue_in.put(TTSInput(text="Fail", response_key="bad"))
    failure = handler.queue_out.get(timeout=3)
    assert isinstance(failure, ResponseFailedEvent)
    assert failure.response_key == "bad" and "private" not in failure.message
    handler.queue_in.put(TTSInput(text="Skip", response_key="bad"))
    handler.queue_in.put(EndOfResponse(response_key="bad"))
    assert handler.queue_out.get(timeout=3).audio == AUDIO_RESPONSE_DONE
    assert closed.wait(3)
    assert received.get_nowait()["text"] == "Fail "
    assert received.empty()
