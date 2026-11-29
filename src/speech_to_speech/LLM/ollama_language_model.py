"""LLM handler for Ollama's native ``/api/chat`` endpoint.

Ollama serves two APIs. The OpenAI-compatible ``/v1/chat/completions`` endpoint is what
:class:`ChatCompletionsApiModelHandler` speaks, but some builds -- notably ``hailo-ollama``,
which runs the model on a Hailo NPU -- reject ``stream: true`` there with
``400 streaming not supported on this endpoint. Use /api/chat endpoint instead.`` Without
streaming the whole reply must finish generating before any audio plays, so a long answer
adds its full generation time to the turn and can exceed the request timeout outright.

This handler talks to ``/api/chat`` directly over HTTP, which does stream, and normalizes
its newline-delimited JSON into the same provider events the base class consumes. Only the
transport and wire format differ: serialization, tool calls, history and cancellation are
inherited.

Scope: text conversations and tool calls. Ollama carries images out of band in a per-message
``images`` array rather than as content parts, and ``/api/chat`` takes no audio at all, so
multimodal parts are flattened to their text and anything non-text is dropped with a warning.
Use the ``chat-completions`` backend for a multimodal server.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx
from openai.types.realtime.realtime_conversation_item_assistant_message import (
    Content as AssistantContent,
)

from speech_to_speech.LLM.base_openai_compatible_language_model import (
    AssistantMessage,
    ProviderEvent,
    TextDelta,
    ToolCall,
    Usage,
)
from speech_to_speech.LLM.chat import Chat
from speech_to_speech.LLM.chat_completions_language_model import ChatCompletionsApiModelHandler
from speech_to_speech.LLM.compaction_prompt import CompactGenerateFn

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://localhost:11434/v1"


def ollama_chat_endpoint(base_url: str) -> str:
    """Map an OpenAI-compatible base URL to the sibling native ``/api/chat`` endpoint.

    The same server hosts both, so ``http://host:8000/v1`` becomes
    ``http://host:8000/api/chat``. A base URL that already points at the native API is
    returned unchanged, so either spelling works in ``--responses_api_base_url``.
    """
    parsed = urlparse(base_url)
    path = parsed.path.rstrip("/")
    if path.endswith("/api/chat"):
        return base_url
    if path.endswith("/v1"):
        path = path[: -len("/v1")]
    return urlunparse(parsed._replace(path=f"{path}/api/chat", params="", query="", fragment=""))


def _text_of(content: Any) -> str:
    """Flatten a Realtime/Chat content value to plain text, dropping non-text parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    texts: list[str] = []
    dropped: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            texts.append(str(part))
            continue
        part_type = part.get("type")
        if part_type in ("input_text", "text", "output_text"):
            texts.append(part.get("text") or "")
        else:
            dropped.append(str(part_type))
    if dropped:
        logger.warning("Ollama /api/chat takes text only; dropping content parts: %s", ", ".join(sorted(set(dropped))))
    return "".join(texts)


def _ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Adapt Chat Completions messages to what ``/api/chat`` accepts.

    Two differences matter: content must be a plain string, and tool-call arguments are a
    JSON object rather than the JSON-encoded string Chat Completions uses.
    """
    adapted: list[dict[str, Any]] = []
    for message in messages:
        out: dict[str, Any] = {"role": message.get("role", "user"), "content": _text_of(message.get("content"))}
        tool_calls = message.get("tool_calls")
        if tool_calls:
            out["tool_calls"] = [
                {
                    "function": {
                        "name": (call.get("function") or {}).get("name", ""),
                        "arguments": _decode_arguments((call.get("function") or {}).get("arguments")),
                    }
                }
                for call in tool_calls
            ]
        if message.get("role") == "tool" and message.get("tool_call_id"):
            # Ollama matches tool results positionally and rejects unknown keys on some
            # builds, so the name is kept (when present) and the id is not forwarded.
            name = message.get("name")
            if name:
                out["name"] = name
        adapted.append(out)
    return adapted


def _decode_arguments(arguments: Any) -> dict[str, Any]:
    """Return tool-call arguments as an object; Ollama rejects the JSON-string form."""
    if isinstance(arguments, dict):
        return arguments
    if not arguments:
        return {}
    try:
        decoded = json.loads(arguments)
    except (TypeError, ValueError):
        logger.warning("Could not decode tool-call arguments as JSON; sending an empty object")
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _usage_from(chunk: dict[str, Any]) -> Usage | None:
    """Ollama reports token counts on its final chunk under its own key names."""
    prompt_tokens = chunk.get("prompt_eval_count")
    output_tokens = chunk.get("eval_count")
    if prompt_tokens is None and output_tokens is None:
        return None
    return Usage(input_tokens=int(prompt_tokens or 0), output_tokens=int(output_tokens or 0))


def _tool_calls_from(message: dict[str, Any]) -> Iterator[ToolCall]:
    """Normalize ``message.tool_calls`` from an Ollama response."""
    from openai.types.responses import ResponseFunctionToolCall

    from speech_to_speech.utils.utils import _generate_id

    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        name = function.get("name")
        if not name:
            continue
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments or {}, ensure_ascii=False)
        yield ToolCall(
            item=ResponseFunctionToolCall(
                type="function_call",
                name=name,
                arguments=arguments or "{}",
                call_id=_generate_id("call"),
                id=_generate_id("fc"),
                status="completed",
            )
        )


def _raise_for_error(payload: dict[str, Any]) -> None:
    """Ollama reports failures as a JSON body with an ``error`` key, not only by status."""
    error = payload.get("error")
    if error:
        raise RuntimeError(f"Ollama /api/chat error: {error}")


class OllamaApiModelHandler(ChatCompletionsApiModelHandler):
    """LLM handler that streams from Ollama's native ``/api/chat`` endpoint.

    Inherits request orchestration, cancellation, sentence batching and history handling
    from the base; overrides only the transport and the wire format.
    """

    # ── setup ─────────────────────────────────────────────────────────────────

    def setup(self, *args: Any, **kwargs: Any) -> None:
        # The HTTP client must exist before super().setup(), which calls warmup().
        base_url = kwargs.get("base_url") or DEFAULT_BASE_URL
        kwargs["base_url"] = base_url
        self.endpoint = ollama_chat_endpoint(base_url)
        timeout_s = float(kwargs.get("request_timeout_s", 20.0))
        self._http = httpx.Client(timeout=httpx.Timeout(timeout_s, connect=min(10.0, timeout_s)))
        logger.info("Ollama backend using %s", self.endpoint)
        super().setup(*args, **kwargs)

    def cleanup(self) -> None:
        http = getattr(self, "_http", None)
        if http is not None:
            http.close()
        super_cleanup = getattr(super(), "cleanup", None)
        if callable(super_cleanup):
            super_cleanup()

    # ── transport ─────────────────────────────────────────────────────────────

    def _payload(self, messages: list[dict[str, Any]], optional_kwargs: dict[str, Any], *, stream: bool) -> dict:
        payload: dict[str, Any] = {"model": self.model_name, "messages": messages, "stream": stream}
        tools = optional_kwargs.get("tools")
        if tools:
            payload["tools"] = tools
        options = {key: value for key, value in self.gen_kwargs.items() if value is not None}
        if options:
            payload["options"] = options
        return payload

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Issue a non-streaming request and return the decoded body."""
        response = self._http.post(self.endpoint, json=payload)
        response.raise_for_status()
        body = response.json()
        _raise_for_error(body)
        return body

    def _post_stream(self, payload: dict[str, Any]) -> httpx.Response:
        """Open a streaming request, surfacing an error body instead of a bare status."""
        request = self._http.build_request("POST", self.endpoint, json=payload)
        response = self._http.send(request, stream=True)
        if response.status_code >= 400:
            # The body holds the actual reason; it must be read before the status is raised.
            response.read()
            detail = response.text.strip()
            response.close()
            raise RuntimeError(f"Ollama /api/chat returned {response.status_code}: {detail}")
        return response

    # ── base hooks ────────────────────────────────────────────────────────────

    def warmup(self) -> None:
        logger.info(f"Warming up {self.__class__.__name__}")
        start = time.time()
        self._post(
            {
                "model": self.model_name,
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": False,
            }
        )
        logger.info(f"{self.__class__.__name__}:  warmed up! time: {(time.time() - start):.3f} s")

    def _build_compaction_generate_fn(self) -> CompactGenerateFn:
        def generate(system: str, user: str) -> str:
            body = self._post(
                {
                    "model": self.model_name,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "stream": False,
                }
            )
            return (body.get("message") or {}).get("content") or ""

        return generate

    def _serialize(self, active_chat: Chat) -> list[dict[str, Any]]:
        return _ollama_messages(super()._serialize(active_chat))

    def _build_optional_kwargs(self, req_tools: Any, req_tool_choice: Any) -> dict[str, Any]:
        # Ollama has no tool_choice; forcing a call is not expressible, so it is dropped
        # rather than sent and silently ignored.
        optional_kwargs = super()._build_optional_kwargs(req_tools, None)
        if req_tool_choice is not None:
            logger.debug("Ollama /api/chat has no tool_choice; ignoring %r", req_tool_choice)
        return optional_kwargs

    def _request(self, api_input: list[dict[str, Any]], optional_kwargs: dict[str, Any]) -> Any:
        payload = self._payload(api_input, optional_kwargs, stream=self.stream)
        if not self.stream:
            return self._post(payload)
        return self._post_stream(payload)

    def _iter_stream_events(self, api_response: Any) -> Iterator[ProviderEvent]:
        """Normalize the newline-delimited JSON stream from ``/api/chat``."""
        text_segment = ""
        usage: Usage | None = None
        final_message: dict[str, Any] = {}

        for line in api_response.iter_lines():
            if not line.strip():
                continue
            chunk = json.loads(line)
            _raise_for_error(chunk)
            message = chunk.get("message") or {}
            piece = message.get("content") or ""
            if piece:
                text_segment += piece
                yield TextDelta(text=piece)
            if message.get("tool_calls"):
                final_message = message
            if chunk.get("done"):
                usage = _usage_from(chunk)

        if text_segment:
            yield AssistantMessage(content=[AssistantContent(type="output_text", text=text_segment)])
        yield from _tool_calls_from(final_message)
        if usage is not None:
            yield usage

    def _iter_response_events(self, api_response: Any) -> Iterator[ProviderEvent]:
        """Normalize a non-streaming ``/api/chat`` body."""
        message = api_response.get("message") or {}
        usage = _usage_from(api_response)
        if usage is not None:
            yield usage
        content = message.get("content") or ""
        if content:
            yield AssistantMessage(content=[AssistantContent(type="output_text", text=content)])
            yield TextDelta(text=content)
        yield from _tool_calls_from(message)

    def on_session_end(self) -> None:
        logger.debug("Ollama API language model session state reset")
