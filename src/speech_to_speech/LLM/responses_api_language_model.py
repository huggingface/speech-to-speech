from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from typing import Any, Literal

from openai import Stream
from openai.types.realtime.realtime_conversation_item_assistant_message import (
    Content as AssistantContent,
)
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseErrorEvent,
    ResponseFailedEvent,
    ResponseFunctionToolCall,
    ResponseIncompleteEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseReasoningItem,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseReasoningTextDeltaEvent,
    ResponseTextDeltaEvent,
)

from speech_to_speech.LLM.base_openai_compatible_language_model import (
    AssistantMessage,
    BaseOpenAICompatibleHandler,
    ProviderEvent,
    ProviderResponseEnd,
    ReasoningDelta,
    TextDelta,
    ToolCall,
    Usage,
)
from speech_to_speech.LLM.chat import Chat
from speech_to_speech.LLM.chat_completions_language_model import (
    _build_chat_optional_kwargs,
    _chat_messages,
    _iter_chat_response_events,
    _iter_chat_stream_events,
    _request_chat_completions,
)
from speech_to_speech.LLM.compaction_prompt import CompactGenerateFn
from speech_to_speech.utils.utils import _generate_id

logger = logging.getLogger(__name__)


def _reasoning_parts(item: ResponseReasoningItem) -> Iterator[tuple[Literal["reasoning", "summary"], int, str]]:
    for index, part in enumerate(item.content or []):
        if isinstance(part.text, str) and part.text:
            yield "reasoning", index, part.text
    for index, summary in enumerate(item.summary):
        if isinstance(summary.text, str) and summary.text:
            yield "summary", index, summary.text


def _response_end(response: Any, *, status: str | None = None) -> ProviderResponseEnd:
    status = status or getattr(response, "status", None)
    if status == "incomplete":
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        if reason not in ("max_output_tokens", "content_filter"):
            # Compatible servers may omit the reason or use an extension.
            # Preserve the status without inventing a Realtime reason.
            reason = None
        return ProviderResponseEnd(status="incomplete", reason=reason)
    if status == "failed":
        error = getattr(response, "error", None)
        return ProviderResponseEnd(status="failed", error=getattr(error, "message", None))
    return ProviderResponseEnd(finish_reason=status)


class ResponsesApiModelHandler(BaseOpenAICompatibleHandler):
    """LLM handler that talks to an OpenAI ``/v1/responses`` server."""

    @classmethod
    def _build_extra_body(
        cls,
        base_url: str | None,
        disable_thinking: bool,
        reasoning_effort: str | None,
    ) -> dict[str, Any] | None:
        """Keep Responses reasoning out of the Chat-Completions-shaped extra body."""
        return super()._build_extra_body(
            base_url,
            disable_thinking=disable_thinking and not reasoning_effort,
            reasoning_effort=None,
        )

    def _reasoning_kwargs(self, reasoning_effort: str | None = None) -> dict[str, Any]:
        effort = reasoning_effort or self.reasoning_effort
        if not effort:
            return {}
        return {"reasoning": {"effort": effort}}

    def warmup(self) -> None:
        logger.info(f"Warming up {self.__class__.__name__}")
        start = time.time()
        self._send_warmup(
            lambda client: client.responses.create(
                model=self.model_name,
                input=[
                    {
                        "type": "message",
                        "role": "system",
                        "content": [{"type": "input_text", "text": "You are a helpful assistant"}],
                    },
                    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello"}]},
                ],
                timeout=self.request_timeout,
                max_output_tokens=64,
                **self._reasoning_kwargs(),
            )
        )
        end = time.time()
        logger.info(f"{self.__class__.__name__}:  warmed up! time: {(end - start):.3f} s")

    def _build_compaction_generate_fn(self) -> CompactGenerateFn:
        """Return a generate fn that calls the Responses API for compaction."""
        client = self.client
        model_name = self.model_name
        timeout = self.request_timeout
        reasoning_kwargs = self._reasoning_kwargs()

        def generate(system: str, user: str) -> str:
            response = client.responses.create(
                model=model_name,
                input=[
                    {
                        "type": "message",
                        "role": "system",
                        "content": [{"type": "input_text", "text": system}],
                    },
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": user}],
                    },
                ],
                timeout=timeout,
                **reasoning_kwargs,
            )
            return response.output_text

        return generate

    def _build_audio_optional_kwargs(
        self,
        max_output_tokens: int | None,
        req_tools: Any,
        req_tool_choice: Any,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        kwargs = _build_chat_optional_kwargs(req_tools, req_tool_choice, reasoning_effort)
        kwargs.setdefault("max_tokens", max_output_tokens or self.audio_max_tokens)
        kwargs.setdefault("temperature", self.audio_temperature)
        return kwargs

    def _serialize_audio(self, active_chat: Chat) -> list[dict[str, Any]]:
        return _chat_messages(active_chat, audio_content_type=self.audio_content_type)

    def _request_audio(
        self,
        api_input: list[dict[str, Any]],
        optional_kwargs: dict[str, Any],
        *,
        client: Any = None,
    ) -> Any:
        return _request_chat_completions(
            client=client or self.client,
            model_name=self.model_name,
            messages=api_input,
            stream=self.stream,
            extra_body=self._extra_body,
            timeout=self.request_timeout,
            optional_kwargs=optional_kwargs,
        )

    def _iter_audio_events(self, api_response: Any) -> Iterator[ProviderEvent]:
        if self.stream:
            yield from _iter_chat_stream_events(api_response)
        else:
            yield from _iter_chat_response_events(api_response)

    # ── base hooks ──────────────────────────────────────────────────────────--

    def _serialize(self, active_chat: Chat) -> Any:
        return active_chat.to_responses_api_chat()

    def _build_optional_kwargs(
        self,
        req_tools: Any,
        req_tool_choice: Any,
        reasoning_effort: str | None = None,
        max_output_tokens: int | None = None,
    ) -> dict[str, Any]:
        optional_kwargs = self._reasoning_kwargs(reasoning_effort)
        if reasoning_effort:
            # Mirror _build_extra_body: an explicit effort drops the startup
            # chat_template_kwargs.enable_thinking=false, which vLLM would
            # otherwise honour over reasoning.effort.
            optional_kwargs["extra_body"] = None
        if req_tools is not None:
            optional_kwargs["tools"] = req_tools
        if req_tool_choice is not None:
            optional_kwargs["tool_choice"] = req_tool_choice
        if max_output_tokens is not None:
            optional_kwargs["max_output_tokens"] = max_output_tokens
        return optional_kwargs

    def _request(self, api_input: Any, optional_kwargs: dict[str, Any], *, client: Any = None) -> Any:
        create_kwargs = dict(optional_kwargs)
        extra_body = create_kwargs.pop("extra_body", self._extra_body)
        return (client or self.client).responses.create(
            model=self.model_name,
            input=api_input,
            stream=self.stream,
            extra_body=extra_body,
            timeout=self.request_timeout,
            **create_kwargs,
        )

    @staticmethod
    def _assistant_content(content: Any) -> list[AssistantContent]:
        return [
            AssistantContent(type="output_text", text=c.text if c.type == "output_text" else c.refusal) for c in content
        ]

    def _iter_stream_events(self, api_response: Stream) -> Iterator[ProviderEvent]:
        saw_terminal = False
        history_item_ids: dict[int, str] = {}
        reasoning_text: dict[tuple[str, str, int], str] = {}

        def reasoning_delta(
            item_id: str, kind: Literal["reasoning", "summary"], index: int, text: str, *, full: bool = False
        ) -> Iterator[ProviderEvent]:
            key = (item_id, kind, index)
            previous = reasoning_text.get(key, "")
            # Completed items repeat their streamed text. Send only a missing
            # suffix, or the whole part when the provider did not stream it.
            delta = text[len(previous) :] if full and text.startswith(previous) else "" if full and previous else text
            if not delta:
                return
            prefix = "\n\n" if not previous and any(k[1] == kind for k in reasoning_text) else ""
            reasoning_text[key] = previous + delta
            yield ReasoningDelta(text=prefix + delta, kind=kind)

        for raw_event in api_response:
            if isinstance(raw_event, ResponseReasoningTextDeltaEvent):
                yield from reasoning_delta(
                    raw_event.item_id,
                    "reasoning",
                    raw_event.content_index,
                    raw_event.delta,
                )
            elif isinstance(raw_event, ResponseReasoningSummaryTextDeltaEvent):
                yield from reasoning_delta(
                    raw_event.item_id,
                    "summary",
                    raw_event.summary_index,
                    raw_event.delta,
                )
            elif isinstance(raw_event, ResponseTextDeltaEvent):
                yield TextDelta(text=raw_event.delta)
            elif isinstance(raw_event, ResponseOutputItemDoneEvent):
                item = raw_event.item
                if isinstance(item, ResponseFunctionToolCall):
                    if item.status == "incomplete":
                        continue
                    event = self._tool_call(item)
                    assert event.item.id is not None
                    history_item_ids[raw_event.output_index] = event.item.id
                    yield event
                elif isinstance(item, ResponseReasoningItem):
                    history_item_ids[raw_event.output_index] = item.id
                    for kind, index, text in _reasoning_parts(item):
                        yield from reasoning_delta(item.id, kind, index, text, full=True)
                    yield item
                elif isinstance(item, ResponseOutputMessage):
                    message_id = _generate_id("msg")
                    history_item_ids[raw_event.output_index] = message_id
                    yield AssistantMessage(
                        content=self._assistant_content(item.content), id=message_id, response_item=item
                    )
            elif isinstance(raw_event, (ResponseCompletedEvent, ResponseIncompleteEvent, ResponseFailedEvent)):
                saw_terminal = True
                usage = getattr(raw_event.response, "usage", None)
                if usage:
                    yield Usage(input_tokens=usage.input_tokens or 0, output_tokens=usage.output_tokens or 0)
                ending = _response_end(raw_event.response, status=raw_event.type.removeprefix("response."))
                ending.history_item_order = [history_item_ids[index] for index in sorted(history_item_ids)]
                yield ending
            elif isinstance(raw_event, ResponseErrorEvent):
                saw_terminal = True
                yield ProviderResponseEnd(status="failed", error=raw_event.message)
        if not saw_terminal:
            logger.warning("Responses stream ended without a terminal event")
            yield ProviderResponseEnd(
                history_item_order=[history_item_ids[index] for index in sorted(history_item_ids)]
            )

    def _iter_response_events(self, api_response: Any) -> Iterator[ProviderEvent]:
        reasoning_kinds_seen: set[str] = set()
        usage = api_response.usage
        if usage:
            yield Usage(input_tokens=usage.input_tokens or 0, output_tokens=usage.output_tokens or 0)
        yield _response_end(api_response)
        for message in api_response.output:
            if isinstance(message, ResponseFunctionToolCall):
                yield self._tool_call(message)
            elif isinstance(message, ResponseReasoningItem):
                for kind, _index, text in _reasoning_parts(message):
                    yield ReasoningDelta(text=("\n\n" if kind in reasoning_kinds_seen else "") + text, kind=kind)
                    reasoning_kinds_seen.add(kind)
                yield message
            elif isinstance(message, ResponseOutputMessage):
                yield AssistantMessage(content=self._assistant_content(message.content), response_item=message)
                # Text-only keeps every character; the base applies remove_unspeechable
                # for audio. Only output_text parts are spoken (refusals are stored).
                raw = "".join(c.text for c in message.content if c.type == "output_text")
                yield TextDelta(text=raw)
            else:
                logger.warning(f"Not supported message type: {message.type}")

    @staticmethod
    def _tool_call(item: ResponseFunctionToolCall) -> ToolCall:
        # Realtime clients keep their existing local identifiers; manual
        # Responses replay uses the untouched provider payload instead.
        return ToolCall(
            item=item.model_copy(update={"id": _generate_id("fc"), "call_id": _generate_id("call")}),
            response_item=item,
        )

    def on_session_end(self) -> None:
        logger.debug("OpenAI API language model session state reset")
