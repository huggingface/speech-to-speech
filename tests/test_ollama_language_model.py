"""Tests for the Ollama native ``/api/chat`` LLM backend.

The backend exists because some Ollama builds -- ``hailo-ollama`` among them -- reject
``stream: true`` on the OpenAI-compatible ``/v1/chat/completions`` endpoint. Without
streaming the whole reply must finish before any audio plays, so a long answer can exceed
the request timeout. ``/api/chat`` streams, but speaks newline-delimited JSON with its own
field names.

No server is needed: the HTTP client is replaced with a transport that replays canned
responses, so these run anywhere.
"""

from __future__ import annotations

import json

import httpx
import pytest

from speech_to_speech.backend_registry import LLM_BACKENDS
from speech_to_speech.LLM.base_openai_compatible_language_model import (
    AssistantMessage,
    TextDelta,
    ToolCall,
    Usage,
)
from speech_to_speech.LLM.ollama_language_model import (
    OllamaApiModelHandler,
    _ollama_messages,
    _usage_from,
    ollama_chat_endpoint,
)


def make_handler(**attrs):
    """Build a handler without setup(), so no server or warmup is needed."""
    handler = object.__new__(OllamaApiModelHandler)
    handler.model_name = "qwen3:1.7b"
    handler.stream = True
    handler.gen_kwargs = {}
    handler.endpoint = "http://localhost:8000/api/chat"
    for key, value in attrs.items():
        setattr(handler, key, value)
    return handler


def ndjson_response(*chunks) -> httpx.Response:
    body = "".join(json.dumps(chunk) + "\n" for chunk in chunks)
    return httpx.Response(200, text=body)


# --- endpoint derivation ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("http://localhost:8000/v1", "http://localhost:8000/api/chat"),
        ("http://localhost:8000/v1/", "http://localhost:8000/api/chat"),
        ("http://localhost:11434", "http://localhost:11434/api/chat"),
        ("http://host:8000/api/chat", "http://host:8000/api/chat"),
        ("https://box.local:443/v1", "https://box.local:443/api/chat"),
    ],
)
def test_endpoint_is_derived_from_the_openai_base_url(base_url, expected):
    """The same server hosts both APIs, so either spelling of the flag must work."""
    assert ollama_chat_endpoint(base_url) == expected


# --- message adaptation -------------------------------------------------------------------


def test_content_parts_are_flattened_to_text():
    messages = _ollama_messages([{"role": "user", "content": [{"type": "input_text", "text": "hi there"}]}])

    assert messages == [{"role": "user", "content": "hi there"}]


def test_non_text_parts_are_dropped_with_a_warning(caplog):
    """/api/chat takes no audio and carries images out of band, so parts cannot pass through."""
    with caplog.at_level("WARNING"):
        messages = _ollama_messages(
            [
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": "look"}, {"type": "input_image", "image_url": "x"}],
                }
            ]
        )

    assert messages[0]["content"] == "look"
    assert "input_image" in caplog.text


def test_tool_call_arguments_are_sent_as_an_object():
    """Chat Completions JSON-encodes arguments; Ollama rejects the string form."""
    messages = _ollama_messages(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}],
            }
        ]
    )

    assert messages[0]["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}


def test_undecodable_tool_arguments_become_an_empty_object(caplog):
    with caplog.at_level("WARNING"):
        messages = _ollama_messages(
            [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": "not json"}}]}]
        )

    assert messages[0]["tool_calls"][0]["function"]["arguments"] == {}


# --- streaming ----------------------------------------------------------------------------


def test_stream_yields_deltas_then_the_full_message():
    handler = make_handler()
    response = ndjson_response(
        {"message": {"role": "assistant", "content": "Hello"}, "done": False},
        {"message": {"role": "assistant", "content": " there."}, "done": False},
        {"message": {"role": "assistant", "content": ""}, "done": True, "prompt_eval_count": 11, "eval_count": 4},
    )

    events = list(handler._iter_stream_events(response))

    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Hello", " there."]
    message = next(e for e in events if isinstance(e, AssistantMessage))
    assert message.content[0].text == "Hello there."


def test_stream_reports_token_usage_from_the_final_chunk():
    """Ollama names these prompt_eval_count/eval_count, not prompt_tokens/completion_tokens."""
    handler = make_handler()
    response = ndjson_response(
        {"message": {"content": "hi"}, "done": False},
        {"message": {"content": ""}, "done": True, "prompt_eval_count": 42, "eval_count": 7},
    )

    usage = next(e for e in handler._iter_stream_events(response) if isinstance(e, Usage))

    assert (usage.input_tokens, usage.output_tokens) == (42, 7)


def test_stream_normalizes_tool_calls():
    handler = make_handler()
    response = ndjson_response(
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}],
            },
            "done": True,
        },
    )

    call = next(e for e in handler._iter_stream_events(response) if isinstance(e, ToolCall))

    assert call.item.name == "f"
    assert json.loads(call.item.arguments) == {"a": 1}


def test_blank_lines_in_the_stream_are_ignored():
    handler = make_handler()
    response = httpx.Response(200, text='\n{"message": {"content": "ok"}, "done": true}\n\n')

    assert [e.text for e in handler._iter_stream_events(response) if isinstance(e, TextDelta)] == ["ok"]


def test_an_error_object_in_the_stream_raises():
    """Ollama reports some failures in the body with status 200."""
    handler = make_handler()
    response = ndjson_response({"error": "model not found"})

    with pytest.raises(RuntimeError, match="model not found"):
        list(handler._iter_stream_events(response))


# --- non-streaming ------------------------------------------------------------------------


def test_non_streaming_body_is_normalized():
    handler = make_handler(stream=False)
    body = {"message": {"role": "assistant", "content": "Hi."}, "done": True, "prompt_eval_count": 3, "eval_count": 2}

    events = list(handler._iter_response_events(body))

    assert next(e for e in events if isinstance(e, TextDelta)).text == "Hi."
    assert next(e for e in events if isinstance(e, AssistantMessage)).content[0].text == "Hi."
    assert next(e for e in events if isinstance(e, Usage)).input_tokens == 3


def test_usage_is_absent_when_the_server_reports_no_counts():
    assert _usage_from({"done": True}) is None


# --- request building ---------------------------------------------------------------------


def test_request_sends_stream_true_and_the_model():
    """The whole point of this backend: /api/chat accepts the streaming flag."""
    sent = {}

    def capture(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return ndjson_response({"message": {"content": "ok"}, "done": True})

    handler = make_handler(_http=httpx.Client(transport=httpx.MockTransport(capture)))
    handler._request([{"role": "user", "content": "hi"}], {})

    assert sent["stream"] is True
    assert sent["model"] == "qwen3:1.7b"
    assert sent["messages"] == [{"role": "user", "content": "hi"}]


def test_gen_kwargs_are_sent_as_ollama_options():
    sent = {}

    def capture(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return ndjson_response({"message": {"content": "ok"}, "done": True})

    handler = make_handler(
        gen_kwargs={"temperature": 0.2, "unset": None},
        _http=httpx.Client(transport=httpx.MockTransport(capture)),
    )
    handler._request([{"role": "user", "content": "hi"}], {})

    assert sent["options"] == {"temperature": 0.2}


def test_tool_choice_is_dropped():
    """Ollama has no tool_choice; sending it would be silently ignored."""
    handler = make_handler()

    optional_kwargs = handler._build_optional_kwargs(
        [{"type": "function", "name": "f", "parameters": {}}], {"type": "function", "name": "f"}
    )

    assert "tool_choice" not in optional_kwargs
    assert optional_kwargs["tools"][0]["function"]["name"] == "f"


def test_http_error_surfaces_the_response_body():
    """A bare status code hides the reason; the body is what says what went wrong."""

    def fail(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="streaming not supported on this endpoint")

    handler = make_handler(_http=httpx.Client(transport=httpx.MockTransport(fail)))

    with pytest.raises(RuntimeError, match="streaming not supported"):
        handler._request([{"role": "user", "content": "hi"}], {})


def test_streaming_response_is_closeable():
    """The base registers api_response.close() as the cancellation abort hook."""

    def ok(request: httpx.Request) -> httpx.Response:
        return ndjson_response({"message": {"content": "ok"}, "done": True})

    handler = make_handler(_http=httpx.Client(transport=httpx.MockTransport(ok)))
    response = handler._request([{"role": "user", "content": "hi"}], {})

    assert hasattr(response, "close")
    response.close()


# --- registry wiring ----------------------------------------------------------------------


def test_backend_is_registered_as_an_llm_option():
    spec = LLM_BACKENDS["ollama"]

    assert spec.kind == "llm"
    assert spec.config_prefix == "responses_api"


def test_factory_keeps_the_handler_module_lazy():
    import sys

    sys.modules.pop("speech_to_speech.LLM.ollama_language_model", None)

    assert LLM_BACKENDS["ollama"].create_handler is not None
    assert "speech_to_speech.LLM.ollama_language_model" not in sys.modules
