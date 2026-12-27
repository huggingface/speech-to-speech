"""Unit tests for the chat-completions LLM backend.

These run without a GPU or a hosted server: the OpenAI client is faked at the
module level, so the streaming/non-streaming parse logic and the format
converters are exercised purely in-process.

Run with pytest, or standalone:  python tests/test_chat_completions_backend.py
"""

from __future__ import annotations

import base64
import io
import json
import queue
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx2
import numpy as np
import pytest
from openai import APIConnectionError, InternalServerError, NotFoundError, RateLimitError
from openai.types.realtime.conversation_item import (
    RealtimeConversationItemFunctionCall,
    RealtimeConversationItemFunctionCallOutput,
    RealtimeConversationItemUserMessage,
)
from openai.types.realtime.realtime_conversation_item_user_message import Content as UserContent
from openai.types.realtime.realtime_response_create_params import RealtimeResponseCreateParams
from openai.types.realtime.realtime_session_create_request import RealtimeSessionCreateRequest
from openai.types.responses import ResponseFunctionToolCall

import speech_to_speech.LLM.base_openai_compatible_language_model as base_mod
import speech_to_speech.LLM.chat_completions_language_model as ccm
from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
from speech_to_speech.LLM.chat import (
    Chat,
    make_assistant_message,
    make_system_message,
    make_user_audio_message,
    make_user_message,
)
from speech_to_speech.LLM.chat_completions_language_model import (
    ChatCompletionsApiModelHandler,
    _to_chat_tool_choice,
    _to_chat_tools,
)
from speech_to_speech.LLM.lm_output_processor import LMOutputProcessor
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.events import AssistantOutputEvent, ResponseFailedEvent
from speech_to_speech.pipeline.messages import (
    EndOfResponse,
    GenerateResponseRequest,
    LLMResponseChunk,
    ResponsePrefetchTransaction,
    TokenUsage,
    TTSInput,
)
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from tests.llm_history import close_llm_runners as close_llm_runners
from tests.llm_history import drive_llm, mock_async_client
from tests.turns import reopen

# ── Fakes ────────────────────────────────────────────────────────────────────


class _FakeStream:
    """Iterable stand-in for openai.Stream; yields preset chunks."""

    def __init__(self, chunks):
        self._chunks = chunks

    def __iter__(self):
        return iter(self._chunks)

    def close(self):
        pass


# Make the handler's ``isinstance(resp, Stream)`` check recognise our fake as a
# stream. Non-streaming fakes stay plain SimpleNamespace, so they still take the
# non-stream branch.
ccm.Stream = _FakeStream


class _FakeCompletions:
    def __init__(self):
        self.next_result = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return self.next_result


class _FakeChat:
    def __init__(self):
        self.completions = _FakeCompletions()


class _FakeClient:
    def __init__(self, *a, **k):
        self.chat = _FakeChat()
        self.last_options = None

    def with_options(self, **kwargs):
        self.last_options = kwargs
        return self


def _make_handler(
    stream=True,
    *,
    base_url="http://fake/v1",
    reasoning_effort=None,
    enable_lang_prompt=False,
    audio_input=False,
    audio_content_type="input_audio",
):
    """Build a handler whose warmup hits the fake client (no network)."""
    orig_openai = base_mod.OpenAI
    orig_async_client = ChatCompletionsApiModelHandler._make_async_client
    base_mod.OpenAI = _FakeClient
    # A streaming handler warms up through its async client.
    ChatCompletionsApiModelHandler._make_async_client = mock_async_client
    try:
        h = ChatCompletionsApiModelHandler(
            threading.Event(),
            queue.Queue(),
            queue.Queue(),
            setup_kwargs=dict(
                model_name="test-model",
                base_url=base_url,
                api_key="k",
                stream=stream,
                disable_thinking=True,
                reasoning_effort=reasoning_effort,
                enable_lang_prompt=enable_lang_prompt,
                compact_history=False,
                audio_input=audio_input,
                audio_content_type=audio_content_type,
            ),
        )
    finally:
        base_mod.OpenAI = orig_openai
        ChatCompletionsApiModelHandler._make_async_client = orig_async_client
    h._make_async_client = lambda: mock_async_client(h)
    return h


def test_warmup_uses_request_scoped_sdk_retries():
    handler = _make_handler()

    assert handler.client.chat.completions.last_kwargs["max_completion_tokens"] == 64
    assert handler.client.last_options == {"max_retries": base_mod.WARMUP_MAX_RETRIES}


@pytest.mark.parametrize(
    "audio_input,audio_content_type", [(False, "input_audio"), (True, "input_audio"), (True, "audio_url")]
)
def test_warmup_uses_selected_input_format(audio_input, audio_content_type):
    handler = _make_handler(audio_input=audio_input, audio_content_type=audio_content_type)

    kwargs = handler.client.chat.completions.last_kwargs
    user = kwargs["messages"][-1]
    if not audio_input:
        assert user["content"] == "Hello"
        return

    (part,) = user["content"]
    assert part["type"] == audio_content_type
    if audio_content_type == "input_audio":
        assert part["input_audio"]["format"] == "wav"
        data = part["input_audio"]["data"]
    else:
        prefix, data = part["audio_url"]["url"].split(",", 1)
        assert prefix == "data:audio/wav;base64"

    with wave.open(io.BytesIO(base64.b64decode(data))) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) == (16000, 1, 2, 1600)
        assert wav.readframes(1600) == bytes(3200)


def _chunk(content=None, tool_calls=None, usage=None):
    choices = []
    if content is not None or tool_calls is not None:
        choices = [SimpleNamespace(delta=SimpleNamespace(content=content, tool_calls=tool_calls), finish_reason=None)]
    return SimpleNamespace(choices=choices, usage=usage)


def _tc_delta(index, id=None, name=None, arguments=None):
    return SimpleNamespace(index=index, id=id, function=SimpleNamespace(name=name, arguments=arguments))


def _drive(
    handler,
    *,
    tools=None,
    tool_choice=None,
    user="Hallo",
    chat=None,
    response=None,
    instructions="Du bist ein Roboter.",
    language_code="de",
):
    chat = chat or Chat(10)
    if user:
        chat.add_item(make_user_message(user))
    session = RealtimeSessionCreateRequest(type="realtime", instructions=instructions)
    if tools is not None:
        session.tools = tools
    if tool_choice is not None:
        session.tool_choice = tool_choice
    rc = RuntimeConfig(chat=chat, session=session)
    req = GenerateResponseRequest(
        runtime_config=rc, response=response, language_code=language_code, turn_id="turn_1", turn_revision=0
    )
    text, tools_out, usage, end = "", [], None, None
    for out in drive_llm(handler, req):
        if isinstance(out, LLMResponseChunk):
            text += out.text
            tools_out += list(out.tools)
        elif isinstance(out, TokenUsage):
            usage = (out.input_tokens, out.output_tokens)
        elif isinstance(out, EndOfResponse):
            end = out
    return text, tools_out, usage, chat, end


# ── Empty completions ────────────────────────────────────────────────────────


def _finish(reason):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=None), finish_reason=reason)],
        usage=None,
    )


def _empty_completion_logs(caplog):
    return [record.getMessage() for record in caplog.records if "LLM completed without output" in record.getMessage()]


def test_empty_completion_logs_the_provider_terminal_but_no_conversation_text(caplog):
    handler = _make_handler(stream=True)
    handler.client.chat.completions.next_result = _FakeStream([_finish("stop")])

    with caplog.at_level("WARNING"):
        text, tools, _, _, end = _drive(handler, user="secret question", instructions="secret instructions")

    assert (text, tools, end.error, end.status) == ("", [], None, "completed")
    [message] = _empty_completion_logs(caplog)
    assert "finish_reason=stop" in message
    assert "last_item=user" in message
    assert "secret" not in message


@pytest.mark.parametrize(
    "chunks",
    [
        [_chunk(content="Hello."), _finish("stop")],
        [_chunk(tool_calls=[_tc_delta(0, id="c1", name="f", arguments="{}")]), _finish("tool_calls")],
    ],
    ids=["text", "tool_only"],
)
def test_completion_with_output_is_not_reported_empty(caplog, chunks):
    handler = _make_handler(stream=True)
    handler.client.chat.completions.next_result = _FakeStream(chunks)

    with caplog.at_level("WARNING"):
        _drive(handler)

    assert _empty_completion_logs(caplog) == []


def test_cancelled_generation_is_not_reported_empty(caplog):
    handler = _make_handler(stream=True)
    scope = CancelScope()
    handler.cancel_scope = scope

    def cancel_then_finish():
        scope.cancel()
        yield _finish("stop")

    handler.client.chat.completions.next_result = _FakeStream(cancel_then_finish())

    with caplog.at_level("WARNING"):
        _drive(handler)

    assert _empty_completion_logs(caplog) == []


# ── Converter tests ──────────────────────────────────────────────────────────


def test_to_chat_tools_flat_to_nested():
    out = _to_chat_tools([{"type": "function", "name": "f", "description": "d", "parameters": {"type": "object"}}])
    assert out == [
        {"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}
    ]


def test_to_chat_tools_passthrough_and_none():
    nested = [{"type": "function", "function": {"name": "f"}}]
    assert _to_chat_tools(nested) == nested
    assert _to_chat_tools(None) is None
    assert _to_chat_tools([]) is None


def test_to_chat_tool_choice():
    assert _to_chat_tool_choice("auto") == "auto"
    assert _to_chat_tool_choice("required") == "required"
    assert _to_chat_tool_choice({"type": "function", "name": "f"}) == {"type": "function", "function": {"name": "f"}}


def test_build_extra_body_variants():
    f = ChatCompletionsApiModelHandler._build_extra_body
    assert f("http://x/v1", True, None) == {"chat_template_kwargs": {"enable_thinking": False}}
    assert f("http://x/v1", True, "none") == {"reasoning_effort": "none"}  # explicit effort wins
    assert f("https://api.openai.com/v1", True, "none") == {"reasoning_effort": "none"}
    assert f("https://api.openai.com/v1/", True, "none") == {"reasoning_effort": "none"}
    assert f(None, True, "none") == {"reasoning_effort": "none"}
    assert f("http://x/v1", True, "") == {"chat_template_kwargs": {"enable_thinking": False}}  # empty effort ignored
    assert f("http://x/v1", False, None) is None
    assert f(None, True, None) is None


def test_chat_completions_keeps_system_announcement_after_assistant():
    chat = Chat(5)
    chat.add_item(make_user_message("Weather?"))
    chat.add_item(make_assistant_message("Sunny."))
    chat.add_item(make_system_message("Run 21 finished."))

    messages = ChatCompletionsApiModelHandler._chat_messages(chat)

    assert [m["role"] for m in messages] == ["user", "assistant", "system"]
    assert messages[-1]["content"] == "Run 21 finished."


@pytest.mark.parametrize("stream", [False, True])
def test_retry_when_provider_rejects_mid_history_system_role(stream):
    handler = _make_handler(stream=stream)
    chat = Chat(5)
    chat.add_item(make_assistant_message("Sunny."))
    announcement = chat.add_item(make_system_message("Run 21 finished."))
    chat.add_item(
        RealtimeConversationItemUserMessage(
            type="message",
            role="user",
            content=[
                UserContent(type="input_text", text="Which run?"),
                UserContent(type="input_image", image_url="https://example.test/run.png"),
            ],
        )
    )
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        if len(requests) == 1:
            raise NotFoundError(
                "Error code: 404",
                response=httpx2.Response(404, request=httpx2.Request("POST", "https://example.test")),
                body="System message must be at the beginning.",
            )
        if stream:
            return _FakeStream([_chunk(content="Run 21."), _finish("stop")])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Run 21.", tool_calls=[]), finish_reason="stop")],
            usage=None,
        )

    handler.client.chat.completions.create = create
    text, _, _, _, end = _drive(handler, chat=chat, user=None, tool_choice="none")
    assert end.error is None
    assert text == "Run 21."
    native, framed = requests
    assert [m["role"] for m in native["messages"]] == ["system", "assistant", "system", "user"]
    assert framed["messages"] == [
        *native["messages"][:2],
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "[System message]\nRun 21 finished.\n[/System message]\nWhich run?"},
                {"type": "image_url", "image_url": {"url": "https://example.test/run.png"}},
            ],
        },
    ]
    assert {k: v for k, v in framed.items() if k != "messages"} == {k: v for k, v in native.items() if k != "messages"}
    assert chat.get_item(announcement.id).role == "system"


@pytest.mark.parametrize("error,attempts", [("model not found", 1), ("System message must be at the beginning.", 2)])
def test_template_fallback_propagates_provider_errors(error, attempts):
    handler = _make_handler(stream=False)
    chat = Chat(5)
    chat.add_item(make_user_message("Hello"))
    chat.add_item(make_system_message("Run 21 finished."))
    requests = []

    def reject(**kwargs):
        requests.append(kwargs)
        raise NotFoundError(
            error, response=httpx2.Response(404, request=httpx2.Request("POST", "https://example.test")), body=None
        )

    handler.client.chat.completions.create = reject
    _, _, _, _, end = _drive(handler, chat=chat, user=None)
    assert error in end.error
    assert len(requests) == attempts


def test_chat_messages_encodes_tool_arguments_as_string():
    """to_transformers_chat emits arguments as a dict; the chat API needs a string."""
    chat = Chat(10)
    chat.add_item(make_user_message("Kopf links"))
    chat.add_item(
        RealtimeConversationItemFunctionCall(
            type="function_call", name="move_head", arguments='{"direction": "left"}', call_id="call_1", id="fc_1"
        )
    )
    chat.add_item(
        RealtimeConversationItemFunctionCallOutput(type="function_call_output", call_id="call_1", output="ok")
    )
    messages = ChatCompletionsApiModelHandler._chat_messages(chat)
    tool_call_msgs = [m for m in messages if m.get("tool_calls")]
    assert tool_call_msgs, "expected an assistant message carrying tool_calls"
    args = tool_call_msgs[0]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(args, str), f"arguments must be a JSON string, got {type(args)}"
    assert json.loads(args) == {"direction": "left"}


def test_chat_messages_strips_tool_output_name():
    """to_transformers_chat adds a tool name for HF templates; Chat Completions
    tool messages only accept role/tool_call_id/content."""
    chat = Chat(10)
    chat.add_item(make_user_message("Search for x"))
    chat.add_item(
        RealtimeConversationItemFunctionCall(
            type="function_call",
            name="search",
            arguments='{"q": "x"}',
            call_id="call_1",
            id="fc_1",
            status="completed",
        )
    )
    chat.add_item(
        RealtimeConversationItemFunctionCallOutput(type="function_call_output", call_id="call_1", output="found")
    )

    messages = ChatCompletionsApiModelHandler._chat_messages(chat)
    tool_message = [m for m in messages if m.get("role") == "tool"][0]
    assert tool_message == {"role": "tool", "tool_call_id": "call_1", "content": "found"}


def test_chat_messages_converts_image_and_text_parts_to_chat_shape():
    """to_transformers_chat emits Realtime-shaped parts (input_text / input_image
    with a bare-string image_url); the Chat Completions API needs text / image_url
    with a nested object."""
    chat = Chat(10)
    chat.add_item(
        RealtimeConversationItemUserMessage(
            type="message",
            role="user",
            content=[
                UserContent(type="input_text", text="What is this?"),
                UserContent(type="input_image", image_url="https://example.com/img.png", detail="auto"),
            ],
        )
    )
    messages = ChatCompletionsApiModelHandler._chat_messages(chat)
    user = [m for m in messages if m.get("role") == "user"][0]
    assert isinstance(user["content"], list)
    parts = {p["type"]: p for p in user["content"]}
    assert parts["text"]["text"] == "What is this?"
    assert parts["image_url"]["image_url"] == {"url": "https://example.com/img.png", "detail": "auto"}
    # No Realtime-shaped parts leak through.
    assert all(p["type"] not in ("input_text", "input_image") for p in user["content"])


def test_chat_messages_converts_audio_to_llama_cpp_shape():
    chat = Chat(10)
    chat.add_item(make_user_audio_message("abc123"))

    messages = ChatCompletionsApiModelHandler._chat_messages(chat)

    assert messages == [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": "abc123",
                        "format": "wav",
                    },
                }
            ],
        }
    ]


def test_chat_messages_converts_audio_to_base64_data_url_shape():
    chat = Chat(10)
    chat.add_item(make_user_audio_message("abc123"))

    messages = ChatCompletionsApiModelHandler._chat_messages(chat, audio_content_type="audio_url")

    assert messages == [
        {
            "role": "user",
            "content": [
                {
                    "type": "audio_url",
                    "audio_url": {
                        "url": "data:audio/wav;base64,abc123",
                    },
                }
            ],
        }
    ]


# ── Streaming / non-streaming parse tests ─────────────────────────────────────


def test_chat_completions_backend_processes_audio_without_responses_api():
    handler = _make_handler(stream=False)
    handler.client.chat.completions.next_result = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="I heard you.", refusal=None, tool_calls=[]),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=4),
    )
    cfg = RuntimeConfig(
        chat=Chat(5),
        session=RealtimeSessionCreateRequest(type="realtime", instructions="You are helpful."),
    )

    outputs = list(
        drive_llm(
            handler,
            GenerateResponseRequest(
                runtime_config=cfg,
                audio=np.zeros(1600, dtype=np.float32),
                audio_sample_rate=16000,
            ),
        )
    )

    captured = handler.client.chat.completions.last_kwargs
    assert captured["messages"][-1]["content"][0]["type"] == "input_audio"
    assert captured["max_tokens"] == 256
    assert captured["temperature"] == 0.0
    assert any(isinstance(output, LLMResponseChunk) and output.text == "I heard you." for output in outputs)
    assert any(isinstance(output, TokenUsage) for output in outputs)
    assert cfg.chat.buffer[0].content[0].type == "input_audio"


def test_chat_completions_backend_uses_configured_audio_url_payload():
    handler = _make_handler(stream=False)
    handler.audio_content_type = "audio_url"
    cfg = RuntimeConfig(
        chat=Chat(5),
        session=RealtimeSessionCreateRequest(type="realtime", instructions="You are helpful."),
    )

    list(
        handler.process(
            GenerateResponseRequest(
                runtime_config=cfg,
                audio=np.zeros(1600, dtype=np.float32),
                audio_sample_rate=16000,
            )
        )
    )

    audio_part = handler.client.chat.completions.last_kwargs["messages"][-1]["content"][0]
    assert audio_part["type"] == "audio_url"
    assert audio_part["audio_url"]["url"].startswith("data:audio/wav;base64,UklGR")


def test_cancel_keepalive_stream_releases_next_request(monkeypatch):
    reading, release = threading.Event(), threading.Event()
    requests = []

    class Provider(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            requests.append(self.client_address)
            chunk = {
                "id": "test",
                "choices": [{"index": 0, "delta": {"content": "Ready."}, "finish_reason": "stop"}],
            }
            payload = b"data: " + json.dumps(chunk).encode() + b"\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if len(requests) == 1:
                self.send_header("Connection", "close")
            else:
                self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                if len(requests) == 1:
                    reading.set()
                    while not release.wait(0.05):
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                self.wfile.write(payload)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    serving = threading.Thread(target=server.serve_forever)
    serving.start()
    monkeypatch.setattr(ChatCompletionsApiModelHandler, "warmup", lambda self: None)
    handler = ChatCompletionsApiModelHandler(
        threading.Event(),
        queue.Queue(),
        queue.Queue(),
        setup_kwargs={
            "base_url": f"http://127.0.0.1:{server.server_port}/v1",
            "api_key": "none",
            "cancel_scope": CancelScope(),
        },
    )
    handler.request_timeout = 0.6
    response = RealtimeResponseCreateParams(output_modalities=["text"])
    outputs = []
    worker = threading.Thread(target=lambda: outputs.append(_drive(handler, response=response)))
    try:
        worker.start()
        assert reading.wait(2)
        handler.cancel_scope.cancel()
        worker.join(1)
        assert not worker.is_alive(), "cancelled turn is still reading SSE keep-alives"
        assert outputs[0][-1].error is None
        for _ in range(2):
            text, _, _, _, end = _drive(handler, response=response)
            assert text == "Ready."
            assert end.error is None
        assert len(requests) == 3
        assert requests[1] == requests[2], "ordinary turns did not reuse the HTTP connection"
    finally:
        release.set()
        worker.join(2)
        handler.cleanup()
        server.shutdown()
        server.server_close()
        serving.join()


@pytest.mark.parametrize("interrupt", ["stop", "cancel"])
def test_interrupted_stream_does_not_flush_a_partial_tool_call(caplog, interrupt):
    h = _make_handler(stream=True)
    h.cancel_scope = CancelScope()

    def chunks():
        yield _chunk(tool_calls=[_tc_delta(0, id="srv_1", name="search_docs", arguments='{"query": "bo')])
        # The turn is interrupted while the provider is still sending arguments.
        h.stop_event.set() if interrupt == "stop" else h.cancel_scope.cancel()
        yield _chunk(tool_calls=[_tc_delta(0, arguments="ld")])

    h.client.chat.completions.create = lambda **k: _FakeStream(chunks())
    with caplog.at_level("WARNING"):
        _text, tools, _usage, chat, end = _drive(
            h,
            tools=[{"type": "function", "name": "search_docs", "parameters": {"type": "object"}}],
            tool_choice="required",
        )

    assert tools == [], "an abandoned stream must not surface truncated tool arguments"
    assert end.error is None
    assert end.history is None or not end.history.complete
    assert [item.type for item in chat.buffer] == ["message"]
    assert "without a finish_reason" not in caplog.text


def test_streaming_text_and_usage():
    h = _make_handler(stream=True)
    h.client.chat.completions.create = lambda **k: _FakeStream(
        [
            _chunk(content="Hallo. "),
            _chunk(content="Wie geht es dir?"),
            _chunk(usage=SimpleNamespace(prompt_tokens=12, completion_tokens=5)),
        ]
    )
    text, tools, usage, chat, _end = _drive(h)
    assert "Hallo" in text and "Wie geht es dir" in text
    assert usage == (12, 5)
    assert tools == []
    # assistant text was stored back into the conversation history
    assert any(getattr(i, "role", None) == "assistant" for i in chat.buffer)


class _RecordingDeltas:
    """Provider chunks that record how many have been consumed so far."""

    def __init__(self, deltas: list[str]):
        self.chunks = [_chunk(content=d) for d in deltas]
        self.chunks.append(_chunk(usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1)))
        self.consumed = 0

    def __iter__(self):
        for chunk in self.chunks:
            self.consumed += 1
            yield chunk


def _stream_spoken_reply(deltas: list[str], language_code: str) -> list[tuple[str, int]]:
    """Drive a streamed audio reply; return (chunk text, provider chunks consumed when it was emitted)."""
    h = _make_handler(stream=True)
    h.stream_batch_sentences = 1
    provider = _RecordingDeltas(deltas)
    h.client.chat.completions.create = lambda **k: _FakeStream(provider)
    chat = Chat(10)
    chat.add_item(make_user_message("hi"))
    rc = RuntimeConfig(chat=chat, session=RealtimeSessionCreateRequest(type="realtime", instructions="x"))
    req = GenerateResponseRequest(
        runtime_config=rc, response=None, language_code=language_code, turn_id="turn_1", turn_revision=0
    )
    return [
        (out.text, provider.consumed) for out in drive_llm(h, req) if isinstance(out, LLMResponseChunk) and out.text
    ]


def test_streaming_flushes_chinese_sentences_as_they_complete():
    """NLTK never ends a sentence at '。', so a Chinese reply used to reach TTS as one
    chunk after the whole stream finished instead of sentence by sentence."""
    emitted = _stream_spoken_reply(["你好。我很", "好。今天天气", "不错。"], "zh")
    assert emitted == [("你好。", 1), ("我很好。", 2), ("今天天气不错。", 4)]


def test_streaming_flushes_arabic_sentences_as_they_complete():
    """'؟' is stripped by remove_unspeechable and ignored by NLTK, so an Arabic reply used
    to reach TTS as one chunk after the whole stream finished."""
    emitted = _stream_spoken_reply(["مرحبا؟ كيف ", "حالك؟ أنا ", "بخير"], "ar")
    assert emitted == [("مرحبا؟", 1), ("كيف حالك؟", 2), ("أنا بخير", 4)]


@pytest.mark.parametrize(
    ("deltas", "expected"),
    [
        (["运行 `print('a。b", "')` 即可。然后重启。"], ["运行 print('a。b') 即可。", "然后重启。"]),
        (["运行 ``print('a。b')`", "` 即可。然后重启。"], ["运行 print('a。b') 即可。", "然后重启。"]),
        (["**重要。", "** 然后重启。"], ["重要。 然后重启。"]),
    ],
)
def test_streaming_does_not_split_markdown_spans_that_are_still_open(deltas, expected):
    """A '。' inside code or emphasis whose closing delimiter has not arrived is not a boundary."""
    assert [text for text, _ in _stream_spoken_reply(deltas, "zh")] == expected


def test_streaming_strips_markdown_delimiters_split_across_deltas():
    """A '*' pair can arrive split across two token deltas (e.g. '*ita' / 'lic*').
    remove_markdown must not run per-delta -- it has to see the reassembled
    sentence, or the delimiters leak straight to TTS."""
    h = _make_handler(stream=True)
    h.client.chat.completions.create = lambda **k: _FakeStream(
        [
            _chunk(content="This is *ita"),
            _chunk(content="lic* text. "),
            _chunk(content="Second sentence."),
            _chunk(usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1)),
        ]
    )
    text, _tools, _usage, _chat, _end = _drive(h)
    assert "*" not in text
    assert "This is italic text." in text
    assert "Second sentence." in text


@pytest.mark.parametrize(
    ("deltas", "expected"),
    [
        (["ශ්", "\u200d", "රී"], "ශ්\u200dරී"),
        (["അവന്", "\u200d പോയി"], "അവന്\u200d പോയി"),
        (list("👨‍👩‍👧"), ""),
        (["a 👨", "\u200db"], "a b"),
        (["👨", "\u0301", "\u200d", "b"], "b"),
    ],
)
def test_streaming_joiners(deltas, expected):
    h = _make_handler(stream=True)
    h.client.chat.completions.create = lambda **k: _FakeStream([_chunk(content=d) for d in deltas])
    text, *_ = _drive(h)
    assert text == expected


def test_streaming_preserves_fenced_code_body_until_closing_fence():
    h = _make_handler(stream=True)
    h.client.chat.completions.create = lambda **k: _FakeStream(
        [
            _chunk(content="```python\n"),
            _chunk(content="def f(*args, **kwargs):\n"),
            _chunk(content="    return 1.\n"),
            _chunk(content="```\nDone."),
            _chunk(usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1)),
        ]
    )

    text, tools, _usage, _chat, _end = _drive(h)

    assert "```" not in text
    assert "python" not in text
    assert "def f(*args, **kwargs):" in text
    assert "return 1." in text
    assert "Done." in text
    assert tools == []


def test_streaming_tool_call_accumulates_arguments():
    h = _make_handler(stream=True)
    # Arguments arrive split across deltas, as real servers stream them.
    h.client.chat.completions.create = lambda **k: _FakeStream(
        [
            _chunk(tool_calls=[_tc_delta(0, id="srv_1", name="search_docs", arguments='{"query": "**bo')]),
            _chunk(tool_calls=[_tc_delta(0, arguments='ld** _italic_ x*y"}')]),
            _chunk(usage=SimpleNamespace(prompt_tokens=20, completion_tokens=8)),
        ]
    )
    text, tools, usage, chat, _end = _drive(
        h,
        tools=[{"type": "function", "name": "search_docs", "parameters": {"type": "object"}}],
        tool_choice="required",
    )
    assert len(tools) == 1
    tc = tools[0]
    assert isinstance(tc, ResponseFunctionToolCall)
    assert tc.name == "search_docs"
    assert tc.call_id.startswith("call_") and len(tc.call_id) <= 32
    # Markdown cleanup only applies to spoken text, never structured tool arguments.
    assert json.loads(tc.arguments) == {"query": "**bold** _italic_ x*y"}
    assert usage == (20, 8)
    # the function_call was stored in history with a freshly minted call_id
    assert chat._pending_tool_calls, "tool call should be recorded in chat history"


def test_streaming_preserves_text_tool_text_order():
    h = _make_handler(stream=True)
    h.client.chat.completions.create = lambda **kwargs: _FakeStream(
        [
            _chunk(content="Before"),
            _chunk(tool_calls=[_tc_delta(0, id="srv_1", name="lookup", arguments='{"q":')]),
            _chunk(content="\u200d After.", tool_calls=[_tc_delta(0, arguments='"x"}')]),
        ]
    )
    chat = Chat(10)
    chat.add_item(make_user_message("go"))
    session = RealtimeSessionCreateRequest(type="realtime", instructions="Use tools.")
    session.tools = [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}]
    request = GenerateResponseRequest(runtime_config=RuntimeConfig(chat=chat, session=session))

    outputs = list(drive_llm(h, request))

    output_parts = [part.type for output in outputs if isinstance(output, LLMResponseChunk) for part in output.parts]
    assert output_parts == ["text", "tool_call", "text"]
    assert [out.text for out in outputs if isinstance(out, LLMResponseChunk) and out.text] == ["Before", "After."]
    call = next(item for item in chat.buffer if isinstance(item, RealtimeConversationItemFunctionCall))
    assert json.loads(call.arguments) == {"q": "x"}
    chat.add_item(
        RealtimeConversationItemFunctionCallOutput(
            type="function_call_output",
            call_id=call.call_id,
            output="done",
        )
    )
    assert [item.type for item in chat.buffer] == [
        "message",
        "message",
        "function_call",
        "message",
        "function_call_output",
    ]
    messages = h._serialize(chat)
    assert [message["role"] for message in messages] == ["user", "assistant", "tool", "assistant"]
    assert messages[1]["content"] == "Before"
    assert [tool_call["function"]["name"] for tool_call in messages[1]["tool_calls"]] == ["lookup"]


def test_prefetch_defers_irreversible_chat_cleanup_until_claim():
    handler = _make_handler(stream=False)
    chat = Chat(1)
    old_message = chat.add_item(make_user_message("old turn"))
    image_message = chat.add_item(
        RealtimeConversationItemUserMessage(
            type="message",
            role="user",
            content=[UserContent(type="input_image", image_url="data:image/jpeg;base64,abc")],
        )
    )
    session = RealtimeSessionCreateRequest(type="realtime", instructions="Describe the image.")
    transaction = ResponsePrefetchTransaction()
    request = GenerateResponseRequest(
        runtime_config=RuntimeConfig(chat=chat, session=session),
        prefetch_transaction=transaction,
    )

    list(drive_llm(handler, request))

    assert any(item.id == old_message.id for item in chat.buffer)
    live_image = next(item for item in chat.buffer if item.id == image_message.id)
    assert live_image.content[0].type == "input_image"

    transaction.claim()

    assert not any(item.id == old_message.id for item in chat.buffer)
    live_image = next(item for item in chat.buffer if item.id == image_message.id)
    assert live_image.content == []


def test_prefetch_cleanup_failure_restores_consumed_image_and_history(monkeypatch):
    handler = _make_handler(stream=False)
    chat = Chat(1)
    old_message = chat.add_item(make_user_message("old turn"))
    image_message = chat.add_item(
        RealtimeConversationItemUserMessage(
            type="message",
            role="user",
            content=[UserContent(type="input_image", image_url="data:image/jpeg;base64,abc")],
        )
    )
    session = RealtimeSessionCreateRequest(type="realtime", instructions="Describe the image.")
    transaction = ResponsePrefetchTransaction()
    request = GenerateResponseRequest(
        runtime_config=RuntimeConfig(chat=chat, session=session),
        prefetch_transaction=transaction,
    )
    list(drive_llm(handler, request))

    def fail_after_image_strip(compactor=None):
        live_image = next(item for item in chat.buffer if item.id == image_message.id)
        assert live_image.content == []
        raise RuntimeError("trim failed")

    monkeypatch.setattr(chat, "trim_if_needed", fail_after_image_strip)

    with pytest.raises(RuntimeError, match="trim failed"):
        transaction.claim()

    assert any(item.id == old_message.id for item in chat.buffer)
    live_image = next(item for item in chat.buffer if item.id == image_message.id)
    assert live_image.content[0].type == "input_image"


def test_tool_call_recorded_before_chunk_is_emitted():
    """Regression: a fast client can return function_call_output before the
    deferred end-of-turn write-back runs. The call must already be in history
    the instant its chunk is yielded, otherwise the output is rejected with
    'No function_call with call_id ... found' and the model re-issues the call."""
    h = _make_handler(stream=True)
    h.client.chat.completions.create = lambda **k: _FakeStream(
        [
            _chunk(content="Sure."),
            _chunk(tool_calls=[_tc_delta(0, id="srv_1", name="camera_snapshot", arguments="{}")]),
            _chunk(usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2)),
        ]
    )
    chat = Chat(10)
    chat.add_item(make_user_message("take a photo"))
    session = RealtimeSessionCreateRequest(type="realtime", instructions="Du bist ein Roboter.")
    session.tools = [{"type": "function", "name": "camera_snapshot", "parameters": {"type": "object"}}]
    rc = RuntimeConfig(chat=chat, session=session)
    req = GenerateResponseRequest(runtime_config=rc, language_code="de", turn_id="t", turn_revision=0)

    emitted_call_id = None
    for out in drive_llm(h, req):
        if isinstance(out, LLMResponseChunk) and out.tools:
            emitted_call_id = out.tools[0].call_id
            # At the moment the client receives the call, it must exist in history.
            assert emitted_call_id in chat._pending_tool_calls, (
                "function_call must be recorded BEFORE its chunk is forwarded to the client"
            )
            # A fast client returning the output here must pair cleanly (no raise).
            chat.add_item(
                RealtimeConversationItemFunctionCallOutput(
                    type="function_call_output", call_id=emitted_call_id, output="ok"
                )
            )
    assert emitted_call_id is not None, "a tool call should have been emitted"
    assert chat._has_call_id_in_buffer(emitted_call_id), "call+output should be paired in the buffer"
    assert req.response_key in chat._provisional_generations
    chat.finalize_provisional_generation(req.response_key)
    assert chat._provisional_generations == {}


def test_cancelled_text_tool_turn_rolls_back_ordered_call():
    h = _make_handler(stream=True)
    scope = CancelScope()
    h.cancel_scope = scope
    h.client.chat.completions.create = lambda **kwargs: _FakeStream(
        [_chunk(tool_calls=[_tc_delta(0, id="srv_1", name="camera_snapshot", arguments="{}")])]
    )
    chat = Chat(10)
    user = chat.add_item(make_user_message("take a photo"))
    session = RealtimeSessionCreateRequest(type="realtime", instructions="Use tools.")
    session.tools = [{"type": "function", "name": "camera_snapshot", "parameters": {"type": "object"}}]
    request = GenerateResponseRequest(
        runtime_config=RuntimeConfig(chat=chat, session=session),
        turn_id="t",
        turn_revision=0,
    )
    generation = drive_llm(h, request)

    while True:
        output = next(generation)
        if isinstance(output, LLMResponseChunk) and output.tools:
            break
    assert chat.has_pending_tool_calls()
    assert request.response_key in chat._provisional_generations

    scope.cancel()
    remaining = list(generation)

    assert any(isinstance(output, EndOfResponse) for output in remaining)
    assert chat.buffer == [user]
    assert not chat.has_pending_tool_calls()
    assert chat._provisional_generations == {}


def test_non_streaming_tool_call():
    h = _make_handler(stream=False)
    h.client.chat.completions.create = lambda **k: SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="**Checking.**",
                    tool_calls=[
                        SimpleNamespace(
                            id="srv_9",
                            function=SimpleNamespace(
                                name="search_docs", arguments='{"query": "**bold** _italic_ x*y"}'
                            ),
                        )
                    ],
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3),
    )
    text, tools, usage, chat, _end = _drive(
        h,
        tools=[{"type": "function", "name": "search_docs", "parameters": {"type": "object"}}],
        tool_choice="required",
    )
    assert text == "Checking."
    assert len(tools) == 1 and tools[0].name == "search_docs"
    assert json.loads(tools[0].arguments) == {"query": "**bold** _italic_ x*y"}
    assert usage == (7, 3)


def test_streaming_refusal_is_spoken_and_stored():
    """A refusal streams as delta.refusal (content None); it must be surfaced as
    assistant text and written to history, not silently dropped."""
    h = _make_handler(stream=True)
    h.client.chat.completions.create = lambda **k: _FakeStream(
        [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=None, refusal="I cannot help with that.", tool_calls=None),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            _chunk(usage=SimpleNamespace(prompt_tokens=4, completion_tokens=6)),
        ]
    )
    text, tools, usage, chat, _end = _drive(h)
    assert "I cannot help with that." in text
    assert any(getattr(i, "role", None) == "assistant" for i in chat.buffer)


def test_non_streaming_refusal_is_spoken_and_stored():
    h = _make_handler(stream=False)
    h.client.chat.completions.create = lambda **k: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=None, refusal="No can do.", tool_calls=[]))],
        usage=SimpleNamespace(prompt_tokens=2, completion_tokens=2),
    )
    text, tools, usage, chat, _end = _drive(h)
    assert text == "No can do."
    assert any(getattr(i, "role", None) == "assistant" for i in chat.buffer)


def test_non_streaming_empty_choices_completes_cleanly():
    """A valid response with no choices (e.g. content filter) completes with no
    assistant text and no error, instead of raising IndexError."""
    h = _make_handler(stream=False)
    h.client.chat.completions.create = lambda **k: SimpleNamespace(
        choices=[], usage=SimpleNamespace(prompt_tokens=1, completion_tokens=0)
    )
    text, tools, usage, chat, end = _drive(h)
    assert text == ""
    assert tools == []
    assert end is not None and end.error is None  # clean end, not a generation failure


def test_tools_converted_to_chat_format_on_request():
    """The request sent to the server must carry Chat-Completions-shaped tools."""
    h = _make_handler(stream=True)
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return _FakeStream([_chunk(content="ok.")])

    h.client.chat.completions.create = fake_create
    _drive(h, tools=[{"type": "function", "name": "f", "parameters": {"type": "object"}}], tool_choice="auto")
    assert captured["tools"] == [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    assert captured["tool_choice"] == "auto"
    assert captured["stream"] is True
    assert captured["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize("base_url", [None, "https://api.openai.com/v1"])
def test_official_openai_request_includes_configured_reasoning_effort_with_tools(base_url):
    h = _make_handler(stream=True, base_url=base_url, reasoning_effort="none")
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return _FakeStream([_chunk(content="ok.")])

    h.client.chat.completions.create = fake_create
    _drive(h, tools=[{"type": "function", "name": "f", "parameters": {"type": "object"}}])

    assert captured["extra_body"] == {"reasoning_effort": "none"}
    assert captured["tools"] == [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]


# ── Text-only (output_modalities=["text"]) ────────────────────────────────────


def test_text_only_streaming_preserves_raw_deltas():
    """With output_modalities=["text"], deltas are forwarded verbatim: no
    remove_unspeechable (emoji/markdown survive) and no sentence batching."""
    h = _make_handler(stream=True)
    h.client.chat.completions.create = lambda **k: _FakeStream(
        [
            _chunk(content="# Title 🎉\n"),
            _chunk(content="- one\n- two 😀\n"),
            _chunk(usage=SimpleNamespace(prompt_tokens=3, completion_tokens=4)),
        ]
    )
    text, tools, usage, chat, end = _drive(h, response=RealtimeResponseCreateParams(output_modalities=["text"]))
    # Raw markdown layout and emoji preserved end-to-end.
    assert text == "# Title 🎉\n- one\n- two 😀\n"
    assert tools == []
    assert usage == (3, 4)
    # Raw assistant text is committed to history (not the filtered TTS string).
    assert any(getattr(i, "role", None) == "assistant" for i in chat.buffer), "assistant turn should be stored"


def test_text_only_tool_call_in_same_delta_not_dropped():
    """In text-only mode a delta can carry both content and a tool_call fragment;
    the tool_call must still be accumulated despite the verbatim-forward `continue`."""
    h = _make_handler(stream=True)
    h.client.chat.completions.create = lambda **k: _FakeStream(
        [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="Looking it up. ",
                            tool_calls=[_tc_delta(0, id="srv_1", name="search", arguments='{"q":"x"}')],
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            _chunk(usage=SimpleNamespace(prompt_tokens=5, completion_tokens=5)),
        ]
    )
    text, tools, usage, chat, _end = _drive(
        h,
        tools=[{"type": "function", "name": "search", "parameters": {"type": "object"}}],
        response=RealtimeResponseCreateParams(output_modalities=["text"]),
    )
    assert "Looking it up." in text
    assert len(tools) == 1 and tools[0].name == "search"  # not dropped by the text-only continue
    assert json.loads(tools[0].arguments) == {"q": "x"}


def test_non_streaming_text_only_preserves_symbols():
    h = _make_handler(stream=False)
    h.client.chat.completions.create = lambda **k: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="**bold** 🎉", tool_calls=[]))],
        usage=SimpleNamespace(prompt_tokens=2, completion_tokens=2),
    )
    text, tools, usage, chat, end = _drive(h, response=RealtimeResponseCreateParams(output_modalities=["text"]))
    assert text == "**bold** 🎉"  # symbols not stripped


# ── Native tool-call markup leaked as content ─────────────────────────────────


def _stream_events(chunks):
    events = list(ccm._iter_chat_stream_events(_FakeStream(chunks)))
    spoken = "".join(e.text for e in events if isinstance(e, ccm.TextDelta))
    messages = [e.content[0].text for e in events if isinstance(e, ccm.AssistantMessage)]
    tools = [e.item for e in events if isinstance(e, ccm.ToolCall)]
    return spoken, messages, tools


def _tool_chunk():
    return _chunk(tool_calls=[_tc_delta(0, id="srv_1", name="search", arguments='{"q":"x"}')])


def test_streaming_drops_leaked_tool_call_tag_and_keeps_tool_call():
    """vLLM (qwen3_xml parser, tool_choice=required) streams "<tool_call>\\n\\n" as
    content alongside the structured tool call; nothing of it must be spoken."""
    h = _make_handler(stream=True)
    h.client.chat.completions.create = lambda **k: _FakeStream(
        [
            _chunk(content="<tool_call>\n\n"),
            _tool_chunk(),
            _chunk(usage=SimpleNamespace(prompt_tokens=5, completion_tokens=5)),
        ]
    )
    text, tools, _usage, chat, _end = _drive(
        h,
        tools=[{"type": "function", "name": "search", "parameters": {"type": "object"}}],
        tool_choice="required",
    )
    assert text == ""
    assert len(tools) == 1 and tools[0].name == "search"
    assert not any(getattr(i, "role", None) == "assistant" for i in chat.buffer)

    spoken, messages, tools = _stream_events([_chunk(content="<tool_call>\n\n"), _tool_chunk()])
    assert spoken == ""
    assert messages == []
    assert [t.name for t in tools] == ["search"]


def test_streaming_drops_tool_call_tag_split_across_chunks():
    spoken, messages, tools = _stream_events([_chunk(content="<tool_"), _chunk(content="call>\n"), _tool_chunk()])
    assert spoken == ""
    assert messages == []
    assert [t.name for t in tools] == ["search"]


@pytest.mark.parametrize(
    "pieces",
    [["\n <tool_call>\n"], ["\n", " <tool_call>", "\n"], ["\n ", "<tool_", "call>\n"]],
)
def test_streaming_drops_whitespace_around_tool_call_tag(pieces):
    events = list(ccm._iter_chat_stream_events(_FakeStream([*(_chunk(content=p) for p in pieces), _tool_chunk()])))
    assert not any(isinstance(e, ccm.TextDelta) for e in events)
    assert not any(isinstance(e, ccm.AssistantMessage) for e in events)
    assert [e.item.name for e in events if isinstance(e, ccm.ToolCall)] == ["search"]


def test_streaming_keeps_leading_whitespace_of_real_text():
    spoken, messages, _tools = _stream_events([_chunk(content=" "), _chunk(content="Hi there")])
    assert spoken == " Hi there"
    assert messages == [" Hi there"]


@pytest.mark.parametrize(
    "chunks",
    [
        [_chunk(content="<tool_"), _tool_chunk(), _chunk(content="call>\n")],
        [
            _chunk(content="<tool_", tool_calls=[_tc_delta(0, id="srv_1", name="search", arguments='{"q":"x"}')]),
            _chunk(content="call>\n"),
        ],
    ],
)
def test_streaming_tool_delta_does_not_flush_pending_tag_prefix(chunks):
    spoken, messages, tools = _stream_events(chunks)
    assert spoken == ""
    assert messages == []
    assert [t.name for t in tools] == ["search"]


def test_streaming_resolved_tag_prefix_keeps_text_tool_order():
    events = list(
        ccm._iter_chat_stream_events(_FakeStream([_chunk(content="<tool_"), _tool_chunk(), _chunk(content="x")]))
    )
    order = [
        (type(e).__name__, getattr(e, "text", None) or getattr(getattr(e, "item", None), "name", None))
        for e in events
        if isinstance(e, (ccm.TextDelta, ccm.ToolCall))
    ]
    assert order == [("TextDelta", "<tool_"), ("ToolCall", "search"), ("TextDelta", "x")]


def test_streaming_keeps_text_before_tool_call_tag():
    spoken, messages, tools = _stream_events([_chunk(content="Sure! <tool_call>"), _tool_chunk()])
    assert spoken == "Sure! "
    assert messages == ["Sure! "]
    assert [t.name for t in tools] == ["search"]


@pytest.mark.parametrize(
    "pieces",
    [["a < b"], ["a <", " b"], ["a ", "<", " b"], ["x <tool", " y"]],
)
def test_streaming_keeps_non_tag_angle_brackets(pieces):
    spoken, messages, _tools = _stream_events([_chunk(content=p) for p in pieces])
    assert spoken == "".join(pieces)
    assert messages == ["".join(pieces)]


def test_streaming_drops_trailing_tool_call_end_tag():
    spoken, messages, _tools = _stream_events([_chunk(content="Done."), _chunk(content="</tool_call>")])
    assert spoken == "Done."
    assert messages == ["Done."]


def test_non_streaming_drops_leaked_tool_call_tag():
    h = _make_handler(stream=False)
    h.client.chat.completions.create = lambda **k: SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="<tool_call>\n\n",
                    tool_calls=[
                        SimpleNamespace(id="srv_1", function=SimpleNamespace(name="search", arguments='{"q":"x"}'))
                    ],
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=2, completion_tokens=2),
    )
    text, tools, _usage, chat, _end = _drive(
        h,
        tools=[{"type": "function", "name": "search", "parameters": {"type": "object"}}],
        tool_choice="required",
    )
    assert text == ""
    assert len(tools) == 1 and tools[0].name == "search"
    assert not any(getattr(i, "role", None) == "assistant" for i in chat.buffer)


_LITERAL_TAG = "Example: <tool_call> is a literal tag."


def _assistant_history(chat):
    return [part.text for i in chat.buffer if getattr(i, "role", None) == "assistant" for part in i.content]


def test_streaming_keeps_literal_tool_call_tag_without_tools():
    h = _make_handler(stream=True)
    h.client.chat.completions.create = lambda **k: _FakeStream(
        [
            _chunk(content="Example: <tool_"),
            _chunk(content="call> is a literal tag."),
            _chunk(usage=SimpleNamespace(prompt_tokens=2, completion_tokens=2)),
        ]
    )
    text, tools, _usage, chat, _end = _drive(h, response=RealtimeResponseCreateParams(output_modalities=["text"]))
    assert text == _LITERAL_TAG
    assert tools == []
    assert _assistant_history(chat) == [_LITERAL_TAG]


def test_non_streaming_keeps_literal_tool_call_tag_without_tools():
    h = _make_handler(stream=False)
    h.client.chat.completions.create = lambda **k: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=_LITERAL_TAG, tool_calls=[]))],
        usage=SimpleNamespace(prompt_tokens=2, completion_tokens=2),
    )
    text, tools, _usage, chat, _end = _drive(h, response=RealtimeResponseCreateParams(output_modalities=["text"]))
    assert text == _LITERAL_TAG
    assert tools == []
    assert _assistant_history(chat) == [_LITERAL_TAG]


# ── tool_choice decoupled from tools ──────────────────────────────────────────


def test_tool_choice_sent_without_tools():
    """A session-level tool_choice must reach the server even when no tools list
    is supplied (e.g. tool_choice="none" to suppress tool use)."""
    h = _make_handler(stream=True)
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return _FakeStream([_chunk(content="ok.")])

    h.client.chat.completions.create = fake_create
    _drive(h, tool_choice="none")
    assert "tools" not in captured
    assert captured["tool_choice"] == "none"


# ── Error propagation ─────────────────────────────────────────────────────────


def test_empty_input_emits_failed_end_of_response():
    """No instructions and no conversation input → terminating EndOfResponse with
    an error, instead of an opaque provider 400."""
    h = _make_handler(stream=True)
    called = {"n": 0}

    def fake_create(**kwargs):
        called["n"] += 1
        return _FakeStream([_chunk(content="should not happen")])

    h.client.chat.completions.create = fake_create
    # Empty chat + empty instructions => nothing to send.
    text, tools, usage, chat, end = _drive(h, user="", instructions="", chat=Chat(10))
    assert called["n"] == 0, "no API call should be made when there is nothing to send"
    assert end is not None and end.error is not None
    assert text == ""


def test_generation_error_emits_failed_end_of_response():
    """An exception during generation is caught and surfaced on EndOfResponse.error
    so the response is closed instead of leaving the pipeline stuck."""
    h = _make_handler(stream=True)

    def boom(**kwargs):
        raise RuntimeError("kaboom")

    h.client.chat.completions.create = boom
    text, tools, usage, chat, end = _drive(h)
    assert end is not None and end.error is not None
    assert "kaboom" in end.error
    assert text == base_mod.PROVIDER_FAILURE_FALLBACK


def _api_error_response(status_code):
    request = httpx2.Request("POST", "https://provider.example/v1/chat/completions")
    return httpx2.Response(status_code, request=request)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (APIConnectionError(request=httpx2.Request("POST", "https://provider.example")), "Connection error"),
        (RateLimitError("rate limited", response=_api_error_response(429), body=None), "rate limited"),
        (InternalServerError("server failed", response=_api_error_response(500), body=None), "server failed"),
    ],
)
def test_provider_failure_before_output_speaks_fallback_then_fails_without_history(error, message):
    h = _make_handler(stream=True)

    def fail(**kwargs):
        raise error

    h.client.chat.completions.create = fail
    chat = Chat(10)
    chat.add_item(make_user_message("Hallo"))
    runtime_config = RuntimeConfig(
        chat=chat,
        session=RealtimeSessionCreateRequest(type="realtime", instructions="Du bist ein Roboter."),
    )
    request = GenerateResponseRequest(
        runtime_config=runtime_config,
        language_code="de",
        turn_id="t",
        turn_revision=0,
    )

    outputs = list(h.process(request))

    assert [type(output) for output in outputs] == [LLMResponseChunk, EndOfResponse]
    assert outputs[0].text == base_mod.PROVIDER_FAILURE_FALLBACK
    assert outputs[0].language_code is None
    assert outputs[1].error is not None and message in outputs[1].error
    assert [getattr(item, "role", None) for item in chat.buffer] == ["user"]

    processor = LMOutputProcessor.__new__(LMOutputProcessor)
    processor.setup()
    pipeline_outputs = [processed for output in outputs for processed in processor.process(output)]
    assert [type(output) for output in pipeline_outputs] == [
        AssistantOutputEvent,
        TTSInput,
        ResponseFailedEvent,
        EndOfResponse,
    ]


@pytest.mark.parametrize("stream", [False, True])
def test_image_rejected_by_text_only_backend_does_not_break_later_turns(stream):
    """A backend without vision rejects the image once; the image must not stay in
    history, or every later text turn is rejected too."""
    h = _make_handler(stream=stream)
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        if "image_url" in json.dumps(kwargs["messages"]):
            raise InternalServerError(
                "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj",
                response=_api_error_response(500),
                body=None,
            )
        text = "The server could not process the photo." if len(requests) == 2 else "Dublin."
        if stream:
            return _FakeStream([_chunk(content=text)])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=[]), finish_reason="stop")],
            usage=None,
        )

    h.client.chat.completions.create = create
    chat = Chat(10)
    chat.add_item(make_user_message("Hello"))
    chat.add_item(
        RealtimeConversationItemUserMessage(
            type="message",
            role="user",
            content=[UserContent(type="input_image", image_url="data:image/jpeg;base64,abc")],
        )
    )
    text, _, _, _, end = _drive(h, user="How many fingers?", chat=chat)
    assert text == "The server could not process the photo."
    assert end is not None and end.error is None
    assert len(requests) == 2
    assert "image_url" not in json.dumps(requests[1]["messages"])
    assert "image input is not supported" in json.dumps(requests[1]["messages"])
    assert requests[1]["tool_choice"] == "none"

    text, _, _, _, end = _drive(h, user="What is the capital of Ireland?", chat=chat)
    assert end is not None and end.error is None
    assert text == "Dublin."
    assert len(requests) == 3
    assert "image_url" not in json.dumps(requests[2]["messages"])
    user_texts = [
        p.text for i in chat.buffer if getattr(i, "role", None) == "user" for p in i.content if p.type == "input_text"
    ]
    assert "Hello" in user_texts


def test_cancelled_provider_failure_does_not_emit_fallback():
    scope = CancelScope()
    h = _make_handler(stream=True)
    h.cancel_scope = scope

    def fail(**kwargs):
        scope.cancel()
        raise RuntimeError("cancelled request failed")

    h.client.chat.completions.create = fail
    text, tools, usage, chat, end = _drive(h)

    assert text == ""
    assert end is not None and "cancelled request failed" in end.error
    assert not any(getattr(item, "role", None) == "assistant" for item in chat.buffer)


def test_stale_provider_failure_does_not_emit_fallback():
    tracker = SpeculativeTurnTracker()
    tracker.start_turn()
    h = _make_handler(stream=True)
    h.speculative_turns = tracker

    def fail(**kwargs):
        reopen(tracker)
        raise RuntimeError("stale request failed")

    h.client.chat.completions.create = fail
    text, tools, usage, chat, end = _drive(h)

    assert text == ""
    assert end is not None and "stale request failed" in end.error
    assert not any(getattr(item, "role", None) == "assistant" for item in chat.buffer)


# ── Out-of-band (conversation="none") responses ───────────────────────────────


def test_out_of_band_does_not_commit_to_default_conversation():
    """Out-of-band output is emitted but never written back to the default chat."""
    h = _make_handler(stream=True)
    h.client.chat.completions.create = lambda **k: _FakeStream(
        [_chunk(content="Background note."), _chunk(usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))]
    )
    chat = Chat(10)
    text, tools, usage, chat, end = _drive(
        h, chat=chat, response=RealtimeResponseCreateParams(conversation="none", output_modalities=["text"])
    )
    assert "Background note." in text
    # Default conversation keeps only the seeded user turn — no assistant commit.
    assert not any(getattr(i, "role", None) == "assistant" for i in chat.buffer)


def test_chat_backend_keeps_injected_context_with_session_instructions():
    handler = _make_handler(stream=False)
    chat = Chat(10)
    snapshot = make_system_message("CURRENT CHAT SNAPSHOT")
    chat.add_item(snapshot)

    for _ in range(2):
        _drive(handler, chat=chat, instructions="SESSION INSTRUCTIONS")
        prompt = handler.client.chat.completions.last_kwargs["messages"][0]["content"]
        assert "SESSION INSTRUCTIONS" in prompt
        assert prompt.count("CURRENT CHAT SNAPSHOT") == 1
        assert chat.init_chat_message is snapshot
        assert snapshot.content[0].text == "CURRENT CHAT SNAPSHOT"


@pytest.mark.parametrize(
    "enabled, code, expected", [(True, "sv-auto", "swedish"), (False, "sv-auto", None), (True, "xx-auto", None)]
)
def test_language_instruction_in_sent_system_prompt(enabled, code, expected):
    handler = _make_handler(stream=False, enable_lang_prompt=enabled)
    _drive(handler, language_code=code, user="Hej, hur mar du?", instructions="You are a robot.")
    messages = handler.client.chat.completions.last_kwargs["messages"]
    prefix = "Please reply to my message in "
    instructions = [m["content"] for m in messages if m["role"] == "system" and isinstance(m["content"], str)]
    if expected:
        assert any(f"{prefix}{expected}." in content for content in instructions)
    else:
        assert all(prefix not in content for content in instructions)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
