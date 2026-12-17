from __future__ import annotations

from collections.abc import Iterator
from queue import Empty
from typing import Any, cast

from speech_to_speech.pipeline.control import PipelineControlMessage
from speech_to_speech.pipeline.events import AssistantOutputEvent, ResponseFailedEvent, TokenUsageEvent
from speech_to_speech.pipeline.handler_types import TTSIn, TTSOut
from speech_to_speech.pipeline.messages import EndOfResponse, TTSInput
from speech_to_speech.TTS.base_tts_handler import BaseTTSHandler


class StreamingTextTTSHandler(BaseTTSHandler):
    """Run one synthesis per contiguous span of spoken text, across LLM chunks."""

    streams_text_input = True
    _print_assistant_text = False
    _pending: TTSIn | PipelineControlMessage | bytes | None = None
    _failed_response: tuple[str | None, int | None] | None = None

    def _next_input(self) -> TTSIn | PipelineControlMessage | bytes:
        # Return the boundary to the normal loop for history, tools and cleanup.
        if self._pending is not None:
            item, self._pending = self._pending, None
            return item
        return super()._next_input()

    def _text_stream(self, first: TTSInput) -> Iterator[str | None]:
        """Yield complete words, or None while waiting so audio can keep flowing."""
        yield first.text
        while True:
            try:
                # As in BaseHandler._run_loop, ordered events share the typed queue.
                item: Any = self.queue_in.get_nowait()
            except Empty:
                yield None
                continue
            if isinstance(item, (AssistantOutputEvent, TokenUsageEvent)) and item.response_key == first.response_key:
                if isinstance(item, AssistantOutputEvent):
                    if item.tools:
                        break
                    item.continues_audio = True
                for output in self.process_pipeline_event(item):
                    self.queue_out.put(output)
                continue
            if isinstance(item, TTSInput) and (
                item.response_key,
                item.cancel_generation,
                item.turn_id,
                item.turn_revision,
            ) == (first.response_key, first.cancel_generation, first.turn_id, first.turn_revision):
                if self.should_process_input(item):
                    yield item.text
                continue
            break
        self._pending = item

    def _synthesize_input(self, tts_input: TTSInput) -> Iterator[TTSOut]:
        identity = (tts_input.response_key, tts_input.cancel_generation)
        if identity == self._failed_response or not tts_input.text.strip():
            return
        try:
            yield from self._synthesize_stream(tts_input, self._text_stream(tts_input))
        except Exception:
            # Avoid reconnecting (and potentially billing) on every remaining word.
            if self.stop_event.is_set() or self._is_stale(tts_input.cancel_generation, tts_input):
                return
            self._failed_response = identity
            failure = ResponseFailedEvent(
                message="Streaming speech generation failed",
                turn_id=tts_input.turn_id,
                turn_revision=tts_input.turn_revision,
                cancel_generation=tts_input.cancel_generation,
                response_key=tts_input.response_key,
            )
            self.queue_out.put(cast(TTSOut, failure))
            raise

    def _discard_stream(self) -> bool:
        item = self._pending
        return isinstance(item, (bytes, PipelineControlMessage, ResponseFailedEvent)) or (
            isinstance(item, EndOfResponse) and (item.cleanup_only or item.error is not None)
        )

    def _synthesize_stream(self, first: TTSInput, text: Iterator[str | None]) -> Iterator[TTSOut]:
        raise NotImplementedError

    def _on_end_of_response(self, end: EndOfResponse) -> None:
        self._failed_response = None

    def on_session_end(self) -> None:
        self._failed_response = None
