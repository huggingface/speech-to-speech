from __future__ import annotations

import base64
import json
import logging
import time
from typing import TYPE_CHECKING, Any, Literal, cast

from openai.types.realtime import (
    ConversationItem,
    ConversationItemTruncateEvent,
    RealtimeConversationItemFunctionCall,
    RealtimeConversationItemFunctionCallOutput,
    RealtimeResponse,
    ResponseAudioDeltaEvent,
    ResponseAudioDoneEvent,
    ResponseAudioTranscriptDeltaEvent,
    ResponseAudioTranscriptDoneEvent,
    ResponseContentPartAddedEvent,
    ResponseContentPartDoneEvent,
    ResponseCreatedEvent,
    ResponseCreateEvent,
    ResponseDoneEvent,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseTextDeltaEvent,
    ResponseTextDoneEvent,
)
from openai.types.realtime.conversation_item import RealtimeConversationItemAssistantMessage
from openai.types.realtime.realtime_conversation_item_assistant_message import Content
from openai.types.realtime.realtime_response import Audio, AudioOutput
from openai.types.realtime.realtime_response_status import Error as RealtimeResponseStatusError
from openai.types.realtime.realtime_response_status import RealtimeResponseStatus
from openai.types.realtime.realtime_response_usage import RealtimeResponseUsage
from openai.types.realtime.realtime_response_usage_input_token_details import (
    CachedTokensDetails,
    RealtimeResponseUsageInputTokenDetails,
)
from openai.types.realtime.realtime_response_usage_output_token_details import (
    RealtimeResponseUsageOutputTokenDetails,
)
from openai.types.realtime.response_content_part_added_event import Part as AddedContentPart
from openai.types.realtime.response_content_part_done_event import Part as DoneContentPart

from speech_to_speech.api.openai_realtime.false_interruption import (
    RetainedAudio,
    SuspendedReply,
    count_interruption_words,
    replay_plan,
)
from speech_to_speech.api.openai_realtime.handlers.audio import PIPELINE_SAMPLE_RATE
from speech_to_speech.api.openai_realtime.handlers.base import RealtimeBaseHandler
from speech_to_speech.api.openai_realtime.reasoning import SpeechToSpeechReasoningDeltaEvent
from speech_to_speech.api.openai_realtime.runtime_config import validate_reasoning
from speech_to_speech.api.openai_realtime.tool_followup import (
    TOOL_FOLLOWUP_ACK_LIMIT,
    TOOL_FOLLOWUP_BATCH_PENDING,
    TOOL_FOLLOWUP_COVERED,
    TOOL_FOLLOWUP_METADATA_KEY,
    TOOL_FOLLOWUP_WAIT,
    TOOL_INPUT_METADATA_KEY,
    tool_call_ids,
)
from speech_to_speech.LLM.chat import ChatItemError, add_supported_item
from speech_to_speech.pipeline.events import (
    AssistantOutputEvent,
    AssistantResponseDoneEvent,
    AssistantToolCallReadyEvent,
    AudioInputCompletedEvent,
    PipelineEvent,
    ResponseGenerationDoneEvent,
    SpeechStartedEvent,
    SpeechStoppedEvent,
    TranscriptionCompletedEvent,
    TranscriptionFailedEvent,
)
from speech_to_speech.pipeline.messages import (
    AssistantReasoningPart,
    AssistantTextPart,
    AssistantToolCallPart,
    GenerateResponseRequest,
    ResponsePrefetchTransaction,
)
from speech_to_speech.pipeline.speculative_turns import TurnGateAction, TurnOutputHeld, TurnPhase
from speech_to_speech.pipeline.transcript_logging import log_exception
from speech_to_speech.pipeline.turn_latency import TURN_LATENCY_METADATA_KEY
from speech_to_speech.utils.utils import _generate_id, is_out_of_band, response_wants_audio

if TYPE_CHECKING:
    from speech_to_speech.api.openai_realtime.service import ConnState, ServerEvent, _ResponseStatus, _StatusReason

logger = logging.getLogger(__name__)

# Played audio is mapped back to transcript for this many recent audio items.
_AUDIO_ITEM_HISTORY = 32
# Speaking rate assumed for a cancelled segment before enough finished speech
# exists to measure one. Slower than typical TTS, so fewer words are kept.
_FALLBACK_CHARS_PER_SECOND = 12


def _split_transcript(segments: list[list[Any]], played_samples: int) -> tuple[str, list[tuple[str, int, int]]]:
    """Split an item's transcript at the first *played_samples* of its audio.

    Each segment is ``[text, delivered_samples, duration_samples]``: transcript
    text, the audio delivered after it, and the audio the whole text takes.
    The two differ only for a segment whose synthesis was cancelled.
    Fully played segments are heard whole. In the segment playing at the cutoff,
    words are heard in proportion to its played duration, by characters, and
    only when they fit completely, so unheard words are never kept.

    Returns the heard transcript and, for the rest, ``(text, start, end)``: each
    unheard text with the range of delivered samples that follows the cutoff.
    Every word is in exactly one of the two.
    """
    heard: list[str] = []
    unheard: list[tuple[str, int, int]] = []
    remaining = played_samples
    end = 0
    for text, delivered, duration in segments:
        start, end = end, end + delivered
        if unheard or delivered <= 0 or remaining <= 0:
            unheard.append((text, start, end))
        elif remaining >= duration:
            heard.append(text)
            remaining -= duration
        else:
            budget = len(text) * remaining / duration
            words = text.split()
            kept = used = 0
            for word in words:
                used += len(word) + (1 if kept else 0)
                if used > budget:
                    break
                kept += 1
            heard.append(" ".join(words[:kept]))
            unheard.append((" ".join(words[kept:]), start + min(remaining, delivered), end))
    return " ".join(part for part in heard if part), unheard


def _heard_transcript(segments: list[list[Any]], played_samples: int) -> str:
    """Return the transcript heard within the first *played_samples* of audio."""
    return _split_transcript(segments, played_samples)[0]


def _log_heard(item_id: str, segments: list[list[Any]], heard: str, source: str) -> None:
    """Log what an interrupted reply keeps in model history."""
    if logger.isEnabledFor(logging.DEBUG):
        full = " ".join(segment[0] for segment in segments if segment[0])
        logger.debug(
            "Interrupted reply %s kept in history (%s): %r, dropped %d of %d chars",
            item_id,
            source,
            heard,
            max(0, len(full) - len(heard)),
            len(full),
        )


class ResponseHandler(RealtimeBaseHandler):
    """Owns the response lifecycle: create, cancel, finish, and ID management."""

    # ── ID / state helpers ────────────────────────

    def _ensure_response(self, conn_id: str, response_key: str | None = None) -> tuple[str, str]:
        """Ensure a response and output item exist, creating them if needed."""
        st = self._state(conn_id)
        effective_response_key = response_key or st.current_response_key
        if (
            st.current_response_id is not None
            and response_key is not None
            and st.current_response_key is not None
            and response_key != st.current_response_key
        ):
            raise RuntimeError("Cannot attach output to a different active response")
        if st.current_response_id is None:
            st.current_response_id = _generate_id("resp")
            st.current_response_key = response_key
            self._start_item(conn_id)
            st.in_response = True
        elif st.current_response_key is None:
            st.current_response_key = response_key
        st.clear_pending_response(effective_response_key)
        return st.current_response_id, self._current_item_id(conn_id)

    def _log_turn_latency(self, st: ConnState, status: _ResponseStatus, response_key: str | None) -> None:
        assert status != "in_progress", "Latency is only finalized for terminal responses"
        tracker = self._service.turn_latency_store.pop(
            response_key,
            session_id=st.session_id,
            tool_call_ids=[call.call_id for call in st.pending_function_calls.values() if call.call_id is not None]
            if status == "completed" and not is_out_of_band(st.current_response_params)
            else (),
        )
        if tracker is None:
            return
        if tracker.speech_anchor is not None and (status != "completed" or not st.pending_function_calls):
            tracker.speech_anchor.close()
        tracker.status = status
        line = tracker.format_log_line()
        if line:
            logger.info("%s response_key=%s", line, response_key)

    def _end_response(self, conn_id: str, status: _ResponseStatus = "completed", *, suspend: bool = False) -> None:
        """Reset the response state. *suspend* keeps its generation and turn alive."""
        st = self._state(conn_id)
        completed_response_key = st.current_response_key
        if status == "cancelled":
            st.response_usage.responses_cancelled += 1
        else:
            st.response_usage.responses_completed += 1
        self._service.total_usage += st.response_usage
        self._log_turn_latency(st, status, completed_response_key)
        logger.info(
            "Response done (status=%s) — this response: input_tokens=%d, output_tokens=%d, audio=%.2fs"
            " | cumulative: input_tokens=%d, output_tokens=%d, audio=%.2fs",
            status,
            st.response_usage.input_tokens,
            st.response_usage.output_tokens,
            st.response_usage.audio_duration_s,
            self._service.total_usage.input_tokens,
            self._service.total_usage.output_tokens,
            self._service.total_usage.audio_duration_s,
        )
        st.response_usage.reset()
        if not suspend and self._service.speculative_turns is not None:
            self._service.speculative_turns.close(
                st.current_response_turn_id,
                st.current_response_turn_revision,
            )
        completed_with_tools = bool(st.pending_function_calls)
        if (
            status == "completed"
            and completed_response_key is not None
            and completed_with_tools
            and not is_out_of_band(st.current_response_params)
            and completed_response_key not in st.generation_done_tool_calls
        ):
            # The side-channel can trail the ordered TTS terminal when its
            # queue is backlogged. Remember only successfully completed tool
            # responses so that late logical completion remains actionable.
            st.completed_tool_response_keys[completed_response_key] = None
            while len(st.completed_tool_response_keys) > 128:
                st.completed_tool_response_keys.pop(next(iter(st.completed_tool_response_keys)))
        elif status != "completed":
            self.discard_tool_followup_prefetch(conn_id, origin_response_key=completed_response_key)
            if completed_response_key is not None:
                st.completed_tool_response_keys.pop(completed_response_key, None)
        st.current_response_id = None
        st.current_response_key = None
        st.current_response_turn_id = None
        st.current_response_turn_revision = None
        st.response_failed = False
        st.response_incomplete = False
        st.response_incomplete_reason = None
        st.response_error_type = None
        st.current_item_id = None
        st.content_index = 0
        st.in_response = False
        st.continued_item_id = None
        if st.pending_function_calls or status == "failed":
            # The client runs these calls and their output carries the
            # conversation on, so this reply's audio is not sent again. Nor is
            # the audio of a reply that failed, which history does not keep.
            st.retained_audio = None
        if suspend:
            # Roll history back as for any interruption, without tombstoning
            # the key: the generation's later output stays deliverable.
            self._service.history.close(conn_id, completed_response_key)
            st.clear_pending_response(completed_response_key)
            st.detached_response_key = completed_response_key
        else:
            self._service.close_response_key(conn_id, completed_response_key)
        st.current_response_params = None
        st.pending_assistant_item_id = None
        st.pending_assistant_output_index = None
        st.next_output_index = 0
        st.current_output_index = None
        st.current_output_kind = None
        st.audio_output_started = False
        st.output_audio_resampler = None
        st.output_audio_resampler_key = None
        st.pending_text_outputs = []
        st.pending_function_calls = {}
        st.finished_function_call_indices = set()
        st.next_assistant_output_sequence = 0
        st.pending_early_tool_calls = {}

    @staticmethod
    def _prefetch_matches(event: ResponseCreateEvent) -> bool:
        """Whether a standard create can adopt generation made from session defaults."""
        response = event.response
        if response is None:
            return True
        fields = response.model_dump(exclude_unset=True)
        # Metadata is response bookkeeping and does not affect model or TTS
        # output. Any other per-response override requires a fresh generation.
        return set(fields).issubset({"metadata"})

    def is_response_output_blocked(self, conn_id: str, response_key: str | None) -> bool:
        """Return whether output must remain private from the client."""
        st = self._state(conn_id)
        request = st.tool_followup_prefetch_request
        return response_key is not None and (
            request is not None
            and response_key == request.response_key
            or response_key == st.response_created_pending_key
            or (st.suspended is not None and response_key == st.suspended.response_key)
        )

    def mark_response_created_sent(self, conn_id: str, response_key: str | None) -> None:
        """Release output only after the matching response.created send completes."""
        st = self._state(conn_id)
        if response_key is not None and st.response_created_pending_key == response_key:
            st.response_created_pending_key = None

    def maybe_start_tool_followup_prefetch(self, conn_id: str) -> bool:
        """Speculatively generate after every tool output, without opening a response."""
        st = self._state(conn_id)
        if (
            st.tool_followup_prefetch_request is not None
            or st.deferred_items
            or st.runtime_config.chat.has_pending_tool_calls()
            # A resumed reply's speech enters history when its response ends.
            # A follow-up generated before then would not see it.
            or st.carries_on_reply
        ):
            return False

        origin_response_key = next(
            (key for key, call_ids in st.generation_done_tool_calls.items() if call_ids),
            None,
        )
        queue = self._queue(conn_id)
        if origin_response_key is None or queue is None:
            return False

        reference, source, anchor = self._service.response_latency_context(
            conn_id, origin_call_ids=st.generation_done_tool_calls[origin_response_key]
        )
        turn_id, turn_revision, speech_stopped_at_s = reference
        request = GenerateResponseRequest(
            runtime_config=st.runtime_config,
            turn_id=turn_id,
            turn_revision=turn_revision,
            speech_stopped_at_s=speech_stopped_at_s,
            prefetch_transaction=ResponsePrefetchTransaction(),
        )
        self._service.bind_response_latency_tracker(
            conn_id,
            request.response_key,
            turn_id=request.turn_id,
            turn_revision=request.turn_revision,
            parent_response_key=origin_response_key if source == "tool" else None,
            source=source,
            speech_anchor=anchor,
        )
        st.tool_followup_prefetch_request = request
        st.tool_followup_prefetch_origin_response_key = origin_response_key
        st.mark_response_pending(request.response_key)
        queue.put(request)
        logger.debug("Started internal tool follow-up prefetch")
        return True

    def discard_tool_followup_prefetch(
        self,
        conn_id: str,
        *,
        origin_response_key: str | None = None,
    ) -> None:
        """Invalidate unclaimed speculative work while preserving tool inputs."""
        st = self._state(conn_id)
        request = st.tool_followup_prefetch_request
        if request is None:
            if origin_response_key is not None:
                st.generation_done_tool_calls.pop(origin_response_key, None)
                st.completed_tool_response_keys.pop(origin_response_key, None)
            return
        if origin_response_key is not None and st.tool_followup_prefetch_origin_response_key != origin_response_key:
            st.generation_done_tool_calls.pop(origin_response_key, None)
            st.completed_tool_response_keys.pop(origin_response_key, None)
            return

        queue = self._queue(conn_id)
        if queue is not None:
            # Avoid making a replacement response wait behind speculation that
            # has not reached the LM worker yet. If the worker already owns it,
            # response-key tombstoning below still suppresses every output.
            with queue.mutex:
                try:
                    queue.queue.remove(request)
                except ValueError:
                    pass
                else:
                    queue.not_full.notify()
        if request.prefetch_transaction is not None:
            request.prefetch_transaction.discard()
        self._service.close_response_key(conn_id, request.response_key)
        st.generation_done_tool_calls.pop(request.response_key, None)
        st.completed_tool_response_keys.pop(request.response_key, None)
        st.tool_followup_prefetch_request = None
        st.tool_followup_prefetch_origin_response_key = None
        if origin_response_key is not None:
            st.generation_done_tool_calls.pop(origin_response_key, None)
            st.completed_tool_response_keys.pop(origin_response_key, None)

    def _claim_tool_followup_prefetch(
        self,
        conn_id: str,
        event: ResponseCreateEvent,
    ) -> ServerEvent | None:
        """Expose an internal prefetch as the response requested by the client."""
        st = self._state(conn_id)
        request = st.tool_followup_prefetch_request
        assert request is not None
        if request.prefetch_transaction is not None:
            try:
                claim_succeeded = request.prefetch_transaction.claim()
            except Exception as exc:
                # Deferred image/history cleanup runs at the standard create
                # boundary. A failure must not escape the transport or leave
                # the hidden response occupying the session indefinitely.
                log_exception(logger, "Failed to commit tool follow-up prefetch history", exc)
                self.discard_tool_followup_prefetch(
                    conn_id,
                    origin_response_key=st.tool_followup_prefetch_origin_response_key,
                )
                # The failure belongs to invisible speculative work. Returning
                # None lets this same standard response.create fall through to
                # fresh generation without exposing the prefetch failure.
                return None
            if not claim_succeeded:
                self.discard_tool_followup_prefetch(
                    conn_id,
                    origin_response_key=st.tool_followup_prefetch_origin_response_key,
                )
                return None

        origin_response_key = st.tool_followup_prefetch_origin_response_key
        st.tool_followup_prefetch_request = None
        st.tool_followup_prefetch_origin_response_key = None
        if origin_response_key is not None:
            st.generation_done_tool_calls.pop(origin_response_key, None)
            st.completed_tool_response_keys.pop(origin_response_key, None)
        st.in_response = True
        st.clear_pending_response(request.response_key)
        st.current_response_params = event.response
        st.current_response_id = _generate_id("resp")
        st.current_response_key = request.response_key
        st.current_response_turn_id = request.turn_id
        st.current_response_turn_revision = request.turn_revision
        st.response_created_pending_key = request.response_key
        self._start_item(conn_id)
        logger.debug("Standard response.create claimed internal tool follow-up prefetch")
        return ResponseCreatedEvent(
            type="response.created",
            event_id=self._next_event_id(),
            response=self._build_response(conn_id, "in_progress"),
        )

    def on_response_generation_done(
        self,
        conn_id: str,
        event: ResponseGenerationDoneEvent,
    ) -> list[ServerEvent]:
        """Record logical LM completion independently of downstream TTS."""
        if event.response_key is None:
            return []
        st = self._state(conn_id)
        prefetch_request = st.tool_followup_prefetch_request
        if not event.succeeded and prefetch_request is not None and prefetch_request.response_key == event.response_key:
            # A hidden failure must remain invisible. Remove it now so the
            # client's later standard response.create starts fresh generation
            # instead of claiming an already-failed speculative response.
            self.discard_tool_followup_prefetch(
                conn_id,
                origin_response_key=st.tool_followup_prefetch_origin_response_key,
            )
            return []
        if event.response_key in st.closed_response_keys:
            if event.response_key not in st.completed_tool_response_keys:
                return []
            st.completed_tool_response_keys.pop(event.response_key, None)
        if st.in_response and st.current_response_key not in (None, event.response_key):
            if prefetch_request is not None and prefetch_request.response_key == event.response_key:
                # A prefetched follow-up can finish its own LM pass while the
                # origin response is still delivering TTS. Remember its tool
                # calls for the next round, but do not touch the origin's
                # deferred inputs or start another speculative response.
                if event.succeeded and event.call_ids:
                    st.generation_done_tool_calls[event.response_key] = set(event.call_ids)
                    while len(st.generation_done_tool_calls) > 128:
                        st.generation_done_tool_calls.pop(next(iter(st.generation_done_tool_calls)))
                return []
            # A newer response already owns the slot and its deferred items.
            # This late signal cannot open another follow-up or flush that
            # response's conversation inputs.
            return []
        if not event.succeeded:
            self.discard_tool_followup_prefetch(conn_id, origin_response_key=event.response_key)
            return []
        if st.current_response_key == event.response_key and is_out_of_band(st.current_response_params):
            # Out-of-band output is absent from the default Chat. It therefore
            # cannot seed a tool follow-up prefetch against that conversation.
            return []
        events = self._service.conversation.flush_deferred_items(
            conn_id,
            tool_followup_inputs_only=True,
            defer_acknowledgements=True,
        )
        if event.call_ids:
            st.generation_done_tool_calls[event.response_key] = set(event.call_ids)
            while len(st.generation_done_tool_calls) > 128:
                st.generation_done_tool_calls.pop(next(iter(st.generation_done_tool_calls)))
            self.maybe_start_tool_followup_prefetch(conn_id)
        return events

    def _start_item(self, conn_id: str) -> str:
        """Generate a new item ID, reset content index, and store it."""
        st = self._state(conn_id)
        item_id = _generate_id("item")
        st.current_item_id = item_id
        st.content_index = 0
        st.input_audio_duration_s = 0.0
        return item_id

    def _current_item_id(self, conn_id: str) -> str:
        return self._state(conn_id).current_item_id or self._start_item(conn_id)

    def _ensure_assistant_output_item(
        self,
        conn_id: str,
        item_id: str,
    ) -> tuple[str, int]:
        """Reserve the assistant item used by the outbound audio stream."""
        st = self._state(conn_id)
        if st.pending_assistant_item_id is not None and st.pending_assistant_output_index is not None:
            return st.pending_assistant_item_id, st.pending_assistant_output_index

        output_index, item_id = self._output_part_context(conn_id, "text", preferred_item_id=item_id)
        st.pending_text_outputs.append({"item_id": item_id, "output_index": output_index, "parts": []})
        st.pending_assistant_item_id = item_id
        st.pending_assistant_output_index = output_index
        if st.last_item_id is None:
            self._service.conversation.record_acknowledged_item(conn_id, item_id)
        return item_id, output_index

    def _next_content_index(self, conn_id: str) -> int:
        """Return the index of the output item's sole audio content part."""
        return self._state(conn_id).content_index

    def _output_part_context(
        self,
        conn_id: str,
        kind: Literal["text", "tool_call"],
        *,
        preferred_item_id: str | None = None,
    ) -> tuple[int, str]:
        """Return a stable output index and item id for an ordered part.

        Consecutive text chunks share one assistant output item. Every tool
        call starts a new item, and text after a tool starts a new assistant
        item, preserving order even when parts arrive in separate events.
        """
        st = self._state(conn_id)
        if (
            kind == "text"
            and st.current_output_kind == "text"
            and st.current_output_index is not None
            and st.current_item_id is not None
        ):
            return st.current_output_index, st.current_item_id

        if preferred_item_id is not None:
            item_id = preferred_item_id
            st.current_item_id = item_id
            st.content_index = 0
        else:
            item_id = self._current_item_id(conn_id) if st.next_output_index == 0 else self._start_item(conn_id)
        output_index = st.next_output_index
        st.next_output_index += 1
        st.current_output_index = output_index
        st.current_output_kind = kind
        return output_index, item_id

    def _build_response(
        self,
        conn_id: str,
        status: _ResponseStatus,
        reason: _StatusReason | None = None,
    ) -> RealtimeResponse:
        """Build a fully-populated RealtimeResponse from the current connection state."""
        st = self._state(conn_id)
        status_details = None
        if reason or status in ("completed", "cancelled", "incomplete", "failed"):
            error = (
                RealtimeResponseStatusError(type=st.response_error_type or "response_failed")
                if status == "failed"
                else None
            )
            status_details = RealtimeResponseStatus(type=status, reason=reason, error=error)  # type: ignore[arg-type]

        rp = st.current_response_params
        metadata = dict(rp.metadata) if rp and rp.metadata else {}
        # Only the server can report which tool results reached the model.
        metadata.pop(TOOL_INPUT_METADATA_KEY, None)
        if status == "completed" and not is_out_of_band(rp):
            tool_inputs = st.response_tool_inputs.get(st.current_response_key or "", set())
            value = json.dumps(sorted(tool_inputs), separators=(",", ":"))
            if tool_inputs and len(metadata) < 16 and len(value) <= 512:
                metadata[TOOL_INPUT_METADATA_KEY] = value
        if status != "in_progress":
            # Terminal latency metadata is server-owned, even when no measurement exists.
            metadata.pop(TURN_LATENCY_METADATA_KEY, None)
        if status != "in_progress" and st.current_response_key is not None and len(metadata) < 16:
            tracker = self._service.turn_latency_store.get_response(st.current_response_key)
            if tracker is not None:
                latency_value = json.dumps(
                    tracker.metadata_payload(
                        response_key=st.current_response_key,
                        status=status,
                    ),
                    separators=(",", ":"),
                    sort_keys=True,
                )
                if len(latency_value) <= 512:
                    metadata[TURN_LATENCY_METADATA_KEY] = latency_value

        voice: str | None = None
        if rp and rp.audio and rp.audio.output and rp.audio.output.voice:
            voice = self._response_voice_id(rp.audio.output.voice)
        if not voice:
            audio_cfg = st.runtime_config.session.audio
            audio_output = audio_cfg.output if audio_cfg is not None else None
            voice = self._response_voice_id(audio_output.voice) if audio_output is not None else None

        # Out-of-band responses are not threaded into any conversation: report a null id.
        conversation_id = None if is_out_of_band(rp) else st.conversation_id

        # Report the modality this response was resolved to, using the same
        # helper the event path uses, so the field and the events come from one
        # decision. The two values are exclusive: "audio" already means audio
        # plus its transcript.
        output_modalities: list[Literal["text", "audio"]] = ["audio"] if response_wants_audio(rp) else ["text"]

        return RealtimeResponse(
            id=st.current_response_id,
            object="realtime.response",
            status=status,
            status_details=status_details,
            audio=Audio(output=AudioOutput(voice=voice)),  # type: ignore[arg-type]
            conversation_id=conversation_id,
            metadata=metadata or None,
            output_modalities=output_modalities,
            output=self._build_output_items(conn_id, status),
            usage=RealtimeResponseUsage(
                input_token_details=RealtimeResponseUsageInputTokenDetails(
                    audio_tokens=0,
                    cached_tokens=0,
                    # The Agents SDK (>= 0.21) rejects a null entry here.
                    cached_tokens_details=CachedTokensDetails(audio_tokens=0, image_tokens=0, text_tokens=0),
                    image_tokens=0,
                    text_tokens=st.response_usage.input_tokens,
                ),
                input_tokens=st.response_usage.input_tokens,
                output_token_details=RealtimeResponseUsageOutputTokenDetails(
                    audio_tokens=0,
                    text_tokens=st.response_usage.output_tokens,
                ),
                output_tokens=st.response_usage.output_tokens,
                total_tokens=st.response_usage.input_tokens + st.response_usage.output_tokens,
            ),
        )

    def _record_audio_output_items(self, conn_id: str, output: list[ConversationItem]) -> None:
        """Remember which delivered assistant messages were audio, bounded by retained history."""
        st = self._state(conn_id)
        retained_ids = st.runtime_config.chat.item_ids()
        audio_ids = {item_id: None for item_id in st.audio_output_item_ids if item_id in retained_ids}
        for item in output:
            if (
                isinstance(item, RealtimeConversationItemAssistantMessage)
                and item.id is not None
                and any(part.type == "output_audio" for part in item.content)
            ):
                audio_ids[item.id] = None
        st.audio_output_item_ids = audio_ids

    @staticmethod
    def _response_voice_id(voice: object | None) -> str | None:
        """Return the protocol string for a built-in or custom voice."""
        if isinstance(voice, str):
            return voice
        voice_id = getattr(voice, "id", None)
        return voice_id if isinstance(voice_id, str) else None

    # Annotated with ConversationItem (the SDK's own 9-type item union) rather
    # than the two types actually produced: list is invariant, so a narrower
    # element type is rejected where RealtimeResponse.output is assigned.
    def _build_output_items(self, conn_id: str, status: _ResponseStatus) -> list[ConversationItem]:
        """Build response.output in the same item order used by streaming events,
        per the OpenAI Realtime protocol - see
        https://platform.openai.com/docs/api-reference/realtime-server-events/session/updated
        ("response.done will also have the complete data we need to call our function").
        """
        st = self._state(conn_id)
        assistant_status: Literal["completed", "incomplete"] = "completed" if status == "completed" else "incomplete"
        output_by_index: dict[int, ConversationItem] = {}
        for pending in st.pending_text_outputs:
            output_index = int(pending["output_index"])
            # A message already closed keeps the status its output_item.done carried.
            item_status = cast(Literal["completed", "incomplete"], pending.get("status", assistant_status))
            output_by_index[output_index] = self._build_message_item(
                pending,
                response_wants_audio(st.current_response_params),
                item_status,
            )

        for output_index, call in st.pending_function_calls.items():
            if call.status in ("completed", "incomplete"):
                call_status = call.status
            elif status == "completed":
                call_status = "completed"
            else:
                call_status = "incomplete"
            output_by_index[output_index] = call.model_copy(update={"object": "realtime.item", "status": call_status})
        return [output_by_index[index] for index in sorted(output_by_index)]

    @staticmethod
    def _assistant_text(pending: dict[str, object], wants_audio: bool) -> str:
        """Assemble transcript parts using the active output modality's semantics."""
        parts = pending["parts"]
        assert isinstance(parts, list)
        if wants_audio:
            return " ".join(str(part).strip() for part in parts if str(part).strip())
        return "".join(str(part) for part in parts)

    def _build_message_item(
        self,
        pending: dict[str, object],
        wants_audio: bool,
        status: Literal["completed", "incomplete"],
    ) -> RealtimeConversationItemAssistantMessage:
        text = self._assistant_text(pending, wants_audio)
        content = (
            Content(type="output_audio", transcript=text) if wants_audio else Content(type="output_text", text=text)
        )
        return RealtimeConversationItemAssistantMessage(
            type="message",
            role="assistant",
            id=str(pending["item_id"]),
            object="realtime.item",
            status=status,
            content=[content],
        )

    def _begin_message_output(
        self,
        conn_id: str,
        pending: dict[str, object],
        wants_audio: bool,
    ) -> list[ServerEvent]:
        """Open one assistant message and its single content part."""
        if pending.get("lifecycle_started"):
            return []
        pending["lifecycle_started"] = True
        resp_id, _ = self._ensure_response(conn_id)
        item_id = str(pending["item_id"])
        output_index = cast(int, pending["output_index"])
        item = RealtimeConversationItemAssistantMessage(
            type="message",
            role="assistant",
            id=item_id,
            object="realtime.item",
            status="in_progress",
            content=[],
        )
        part = (
            AddedContentPart(type="audio", audio="", transcript="")
            if wants_audio
            else AddedContentPart(type="text", text="")
        )
        return [
            ResponseOutputItemAddedEvent(
                type="response.output_item.added",
                event_id=self._next_event_id(),
                item=item,
                output_index=output_index,
                response_id=resp_id,
            ),
            ResponseContentPartAddedEvent(
                type="response.content_part.added",
                event_id=self._next_event_id(),
                content_index=0,
                item_id=item_id,
                output_index=output_index,
                part=part,
                response_id=resp_id,
            ),
        ]

    def _finish_message_output(
        self,
        conn_id: str,
        pending: dict[str, object],
        status: Literal["completed", "incomplete"],
        wants_audio: bool,
        response_key: str | None = None,
    ) -> list[ServerEvent]:
        """Close one assistant message after its modality-specific done events."""
        if pending.get("lifecycle_done"):
            return []
        events = self._begin_message_output(conn_id, pending, wants_audio)
        resp_id, _ = self._ensure_response(conn_id, response_key)
        item_id = str(pending["item_id"])
        output_index = cast(int, pending["output_index"])
        text = self._assistant_text(pending, wants_audio)
        if wants_audio:
            if text:
                events.append(
                    ResponseAudioTranscriptDoneEvent(
                        type="response.output_audio_transcript.done",
                        event_id=self._next_event_id(),
                        content_index=0,
                        item_id=item_id,
                        output_index=output_index,
                        response_id=resp_id,
                        transcript=text,
                    )
                )
            part = DoneContentPart(type="audio", audio="", transcript=text)
        else:
            events.append(
                ResponseTextDoneEvent(
                    type="response.output_text.done",
                    event_id=self._next_event_id(),
                    content_index=0,
                    item_id=item_id,
                    output_index=output_index,
                    response_id=resp_id,
                    text=text,
                )
            )
            part = DoneContentPart(type="text", text=text)
        item = self._build_message_item(pending, wants_audio, status)
        events.extend(
            [
                ResponseContentPartDoneEvent(
                    type="response.content_part.done",
                    event_id=self._next_event_id(),
                    content_index=0,
                    item_id=item_id,
                    output_index=output_index,
                    part=part,
                    response_id=resp_id,
                ),
                ResponseOutputItemDoneEvent(
                    type="response.output_item.done",
                    event_id=self._next_event_id(),
                    item=item,
                    output_index=output_index,
                    response_id=resp_id,
                ),
            ]
        )
        pending["status"] = status
        pending["lifecycle_done"] = True
        return events

    def _finish_current_message_output(
        self,
        conn_id: str,
        response_key: str | None = None,
    ) -> list[ServerEvent]:
        """Close the active message before the next output item begins."""
        st = self._state(conn_id)
        output_index = st.pending_assistant_output_index
        if output_index is None and st.current_output_kind == "text":
            output_index = st.current_output_index
        if output_index is None:
            return []
        pending = next(
            (
                item
                for item in st.pending_text_outputs
                if int(item["output_index"]) == output_index and not item.get("lifecycle_done")
            ),
            None,
        )
        if pending is None:
            return []
        wants_audio = response_wants_audio(st.current_response_params)
        events = self.finish_audio_output(conn_id, response_key) if wants_audio else []
        events.extend(
            self._finish_message_output(
                conn_id,
                pending,
                "completed",
                wants_audio,
                response_key,
            )
        )
        return events

    # ── Public handlers ───────────────────────────

    def handle_response_create(
        self, conn_id: str, event: ResponseCreateEvent, *, language_code: str | None = None
    ) -> ServerEvent | None:
        """Trigger a response.

        Returns a ``ResponseCreatedEvent`` on success, a ``RealtimeErrorEvent``
        on failure, or ``None`` if there is no text_prompt_queue or the response
        waits for committed speech (see ``take_deferred_response``).
        *language_code* is the detected language of the speech it answers, for
        a response the server requests itself.
        """
        st = self._state(conn_id)
        if event.response:
            if event.response.tool_choice and not isinstance(event.response.tool_choice, str):
                return self.make_error(
                    message="Only string tool_choice values are supported for now (auto, required, none).",
                    _type="tool_choice_not_supported",
                )
            reasoning_error = validate_reasoning(event.response)
            if reasoning_error is not None:
                return self.make_error(message=reasoning_error, _type="invalid_request_error")
        metadata = event.response.metadata if event.response else None
        followup_ids = tool_call_ids(metadata.get(TOOL_FOLLOWUP_METADATA_KEY)) if metadata else set()
        if not is_out_of_band(event.response) and followup_ids and followup_ids <= st.answered_tool_call_ids.keys():
            return self.make_error("Tool results already used by a completed response.", TOOL_FOLLOWUP_COVERED)
        turns = self._service.speculative_turns
        if (
            not is_out_of_band(event.response)
            and followup_ids
            and turns is not None
            and turns.phase in {TurnPhase.LISTENING, TurnPhase.SOFT_ENDED}
        ):
            return self.make_error("User input has not committed yet.", TOOL_FOLLOWUP_WAIT)
        prefetch_request = st.tool_followup_prefetch_request if not st.in_response else None
        if prefetch_request is not None:
            if self._prefetch_matches(event):
                claimed = self._claim_tool_followup_prefetch(conn_id, event)
                if claimed is not None:
                    return claimed
                prefetch_request = None
        replacing_prefetch = prefetch_request is not None
        if st.in_response or st.deferred_response is not None or (st.response_pending and not replacing_prefetch):
            return self.make_error(
                message="Cannot create response while another response is in progress or pending.",
                _type="conversation_already_has_active_response",
            )

        out_of_band = is_out_of_band(event.response)
        if not out_of_band and st.settled_commit_index < st.input_commits:
            # A push-to-talk client sends this right after its commit. The
            # speech it wants answered is still being transcribed.
            st.deferred_response = event
            st.deferred_response_commit = st.input_commits
            return None

        # In-band: response.input items are added to the default conversation here so
        # they appear in history. Out-of-band: leave the default conversation untouched —
        # the input rides along on the request and seeds a throwaway chat in the LM.
        input_items: list[ConversationItem] = []
        if not out_of_band:
            input_items = list(event.response.input) if event.response and event.response.input else []
            candidate_chat = st.runtime_config.chat.copy(deep=True)
            try:
                for input_item in input_items:
                    add_supported_item(candidate_chat, input_item.model_copy(deep=True))
            except ChatItemError as exc:
                return self.make_error(message=str(exc), _type="invalid_input_item")
            if candidate_chat.has_incomplete_tool_batch():
                # Clients that request a follow-up after every tool result rely on
                # this to get one reply for a batch of parallel calls. Any other
                # response is generated while tools run.
                return self.make_error(
                    message="Cannot create a response while function call outputs are pending.",
                    _type=TOOL_FOLLOWUP_BATCH_PENDING,
                )

        if replacing_prefetch:
            # The speculative request used session defaults. Validate a
            # replacement before discarding otherwise reusable work.
            origin_response_key = st.tool_followup_prefetch_origin_response_key
            self.discard_tool_followup_prefetch(conn_id)
            if origin_response_key is not None:
                st.generation_done_tool_calls.pop(origin_response_key, None)
                st.completed_tool_response_keys.pop(origin_response_key, None)
            if st.response_pending:
                return self.make_error(
                    message="Cannot create response while another response is pending.",
                    _type="conversation_already_has_active_response",
                )

        if not out_of_band:
            for input_item in input_items:
                self._service.conversation._append_item(conn_id, input_item)
            # A normal in-band create has consumed the current conversation.
            # Any delayed logical-done marker for the prior tool response must
            # not manufacture a second follow-up behind this one.
            st.completed_tool_response_keys.clear()
            st.generation_done_tool_calls.clear()

        cfg = st.runtime_config
        queue = self._queue(conn_id)
        reference, source, anchor = self._service.response_latency_context(conn_id)
        turn_id, turn_revision, speech_stopped_at_s = reference
        # Without turn detection no turn is speculative, and a later commit must
        # not make this response stale: only the client cancels it.
        untracked = out_of_band or cfg.manual_turn_detection
        request = GenerateResponseRequest(
            runtime_config=cfg,
            response=event.response,
            language_code=language_code,
            turn_id=None if untracked else turn_id,
            turn_revision=None if untracked else turn_revision,
            speech_stopped_at_s=None if out_of_band else speech_stopped_at_s,
        )
        if not out_of_band:
            parent_call_id = next(
                (
                    item.call_id
                    for item in reversed(candidate_chat.buffer)
                    if isinstance(item, RealtimeConversationItemFunctionCallOutput)
                ),
                None,
            )
            self._service.bind_response_latency_tracker(
                conn_id,
                request.response_key,
                turn_id=turn_id,
                turn_revision=turn_revision,
                parent_call_id=parent_call_id if source == "tool" else None,
                source=source,
                speech_anchor=anchor,
            )
        st.in_response = True
        st.clear_pending_response(request.response_key)
        st.current_response_params = event.response
        st.current_response_id = _generate_id("resp")
        st.current_response_key = request.response_key
        st.current_response_turn_id = request.turn_id
        st.current_response_turn_revision = request.turn_revision
        st.response_created_pending_key = request.response_key
        self._start_item(conn_id)

        if queue:
            # Out-of-band responses carry no turn identity: a null turn_id makes every
            # speculative-turn staleness gate treat them as always-latest, so a new user
            # turn mid-generation can never silently drop their output.
            queue.put(request)
        logger.debug("response.create received, LLM generation triggered")
        return ResponseCreatedEvent(
            type="response.created",
            event_id=self._next_event_id(),
            response=self._build_response(conn_id, "in_progress"),
        )

    def take_deferred_response(self, conn_id: str) -> ResponseCreateEvent | None:
        """Return a waiting ``response.create`` once the speech committed before it is settled."""
        st = self._state(conn_id)
        if st.deferred_response is None or st.settled_commit_index < st.deferred_response_commit:
            return None
        event, st.deferred_response = st.deferred_response, None
        return event

    def handle_response_cancel(self, conn_id: str) -> list[ServerEvent]:
        """Cancel the in-progress response and re-enable listening."""
        self._state(conn_id).deferred_response = None
        if not self._state(conn_id).in_response:
            self._service.close_pending_responses(conn_id)
        events = self.finish_response(conn_id, status="cancelled", reason="client_cancelled")
        self._service.close_pending_responses(conn_id)
        events.extend(self._service.conversation.flush_deferred_items(conn_id))
        should_listen = self._should_listen(conn_id)
        if should_listen:
            should_listen.set()
        logger.info("Response cancelled, listening re-enabled")
        return events

    # ── Played assistant audio ────────────────────

    def _audio_segments(self, conn_id: str, item_id: str) -> list[list[Any]]:
        st = self._state(conn_id)
        segments_by_item = st.assistant_audio_segments
        segments = segments_by_item.get(item_id)
        if segments is None:
            segments = segments_by_item[item_id] = []
            while len(segments_by_item) > _AUDIO_ITEM_HISTORY:
                oldest = next(iter(segments_by_item))
                del segments_by_item[oldest]
                st.assistant_audio_cuts.pop(oldest, None)
        return segments

    def _record_audio_text(self, conn_id: str, item_id: str, text: str) -> None:
        """Record transcript that precedes its audio on the ordered output queue."""
        segments = self._audio_segments(conn_id, item_id)
        if segments and segments[-1][1] == 0:
            # TTS may synthesize consecutive transcript parts as one batch.
            segments[-1][0] = f"{segments[-1][0]} {text}".strip()
        else:
            segments.append([text, 0, 0])

    def record_audio_samples(self, conn_id: str, item_id: str, samples: int) -> None:
        """Record pipeline-rate assistant audio delivered to the transport."""
        if samples <= 0:
            return
        segments = self._audio_segments(conn_id, item_id)
        if not segments:
            segments.append(["", 0, 0])
        segments[-1][1] += samples
        segments[-1][2] += samples

    def _samples_per_char(self, conn_id: str, unfinished: list[Any]) -> float:
        """Measure this session's speaking rate from completely synthesized segments."""
        chars = samples = 0
        for segments in self._state(conn_id).assistant_audio_segments.values():
            for segment in segments:
                # A duration estimated at cancel is not measured speech.
                if segment is not unfinished and segment[0] and segment[1] and segment[1] == segment[2]:
                    chars += len(segment[0])
                    samples += segment[2]
        if samples < PIPELINE_SAMPLE_RATE:
            return PIPELINE_SAMPLE_RATE / _FALLBACK_CHARS_PER_SECOND
        return samples / chars

    def _heard_output(
        self,
        conn_id: str,
        open_item_id: str | None,
    ) -> list[tuple[str, str]]:
        """Return ``(item_id, heard text)`` for speech a cancelled response delivered.

        The last segment of the item whose audio was still streaming may not
        have been fully synthesized, so its duration is estimated from the
        session's speaking rate instead of the audio delivered so far.
        """
        st = self._state(conn_id)
        if is_out_of_band(st.current_response_params) or not response_wants_audio(st.current_response_params):
            return []
        messages: list[tuple[str, str]] = []
        for pending in st.pending_text_outputs:
            item_id = str(pending["item_id"])
            segments = st.assistant_audio_segments.get(item_id, [])
            if item_id == open_item_id and segments and segments[-1][1]:
                unfinished = segments[-1]
                estimate = round(len(unfinished[0]) * self._samples_per_char(conn_id, unfinished))
                unfinished[2] = max(unfinished[1], estimate)
            text = _heard_transcript(segments, sum(segment[1] for segment in segments))
            if text:
                messages.append((item_id, text))
        return messages

    def _keep_delivered_calls(self, conn_id: str) -> dict[str, tuple[list[str], str | None]]:
        """Keep the function calls a cancelled response delivered to the client.

        Every call here was sent with its full arguments, so the client is
        already running it: its output must still attach and the model must
        remember making it. A call that was still waiting for the response's
        outcome (one a local model wrote as text) is closed as ``completed``,
        which is how the client learns it was kept. Returns, for each message
        of the response, the kept calls before it and the next one after it,
        in output order.
        """
        st = self._state(conn_id)
        if is_out_of_band(st.current_response_params):
            return {}
        calls = {call.call_id: call for call in st.pending_function_calls.values() if call.call_id is not None}
        if st.carries_on_reply:
            kept_ids = set(calls)  # Written to history when delivered, see on_assistant_output.
        else:
            kept_ids = self._service.history.keep_delivered_calls(conn_id, st.current_response_key, calls)
        kept = [
            (output_index, call.call_id)
            for output_index, call in sorted(st.pending_function_calls.items())
            if call.call_id in kept_ids
        ]
        for call_id in kept_ids:
            calls[call_id].status = "completed"
        around: dict[str, tuple[list[str], str | None]] = {}
        for pending in st.pending_text_outputs:
            position = int(pending["output_index"])
            around[str(pending["item_id"])] = (
                [call_id for index, call_id in kept if index < position],
                next((call_id for index, call_id in kept if index > position), None),
            )
        return around

    def _truncate_audio_item(self, conn_id: str, item_id: str, played_samples: int, source: str) -> None:
        """Cut one ended assistant item's history to its first *played_samples*."""
        st = self._state(conn_id)
        segments = st.assistant_audio_segments.get(item_id)
        if not segments:
            return
        if st.in_response and any(str(pending["item_id"]) == item_id for pending in st.pending_text_outputs):
            # Active output is still being written; its cancellation retains
            # only delivered speech, and a later truncate can cut it further.
            logger.debug("Ignoring truncation of in-progress assistant item %s", item_id)
            return
        delivered = sum(segment[1] for segment in segments)
        played_samples = min(max(0, played_samples), delivered)
        if delivered - played_samples < PIPELINE_SAMPLE_RATE // 1000:
            # Positions arrive in whole milliseconds, so the end of audio that
            # is not a whole millisecond long is reported slightly short.
            played_samples = delivered
        if played_samples == st.assistant_audio_cuts.get(item_id, delivered):
            return
        # Cuts are measured from the original segments, so a client position
        # replaces an earlier server estimate instead of compounding it.
        st.assistant_audio_cuts[item_id] = played_samples
        text = _heard_transcript(segments, played_samples)
        st.runtime_config.chat.truncate_assistant_message(item_id, text)
        _log_heard(item_id, segments, text, source)

    def handle_conversation_item_truncate(self, conn_id: str, event: ConversationItemTruncateEvent) -> None:
        """Remove the unplayed part of an assistant reply from model history."""
        st = self._state(conn_id)
        audio = st.retained_audio
        if audio is not None and audio.item_id == event.item_id and st.suspended is None:
            # No speech is being settled for this item, so the client stopped
            # it itself: its audio must not be sent again.
            st.retained_audio = None
        played_samples = event.audio_end_ms * PIPELINE_SAMPLE_RATE // 1000
        self._truncate_audio_item(conn_id, event.item_id, played_samples, "client playback position")
        # The server's estimate may have taken the item for played when speech
        # started. This report is the client's own account of what was left.
        self._confirm_cut(st)

    def truncate_unplayed_audio(self, conn_id: str, unplayed_ms: float) -> None:
        """Remove audio the client did not play from the newest items."""
        remaining = round(unplayed_ms * PIPELINE_SAMPLE_RATE / 1000)
        st = self._state(conn_id)
        for item_id, segments in reversed(list(st.assistant_audio_segments.items())):
            if remaining <= 0:
                break
            end = st.assistant_audio_cuts.get(item_id, sum(segment[1] for segment in segments))
            unplayed = min(remaining, end)
            if unplayed:
                self._truncate_audio_item(conn_id, item_id, end - unplayed, "unplayed audio discarded")
                remaining -= unplayed

    def finish_audio_output(
        self,
        conn_id: str,
        response_key: str | None = None,
        *,
        flush: bool = True,
    ) -> list[ServerEvent]:
        """Close one synthesized assistant audio item exactly once."""
        st = self._state(conn_id)
        if response_key is not None and st.current_response_key not in (None, response_key):
            return []
        if (
            not st.audio_output_started
            or st.pending_assistant_item_id is None
            or st.pending_assistant_output_index is None
        ):
            return []
        item_id = st.pending_assistant_item_id
        output_index = st.pending_assistant_output_index
        resp_id, _ = self._ensure_response(conn_id, response_key)
        events: list[ServerEvent] = []
        if st.output_audio_resampler is not None:
            if flush and not st.response_failed:
                tail = st.output_audio_resampler.flush()
                if tail:
                    events.append(
                        ResponseAudioDeltaEvent(
                            type="response.output_audio.delta",
                            event_id=self._next_event_id(),
                            content_index=0,
                            delta=base64.b64encode(tail).decode("ascii"),
                            item_id=item_id,
                            output_index=output_index,
                            response_id=resp_id,
                        )
                    )
            st.output_audio_resampler = None
            st.output_audio_resampler_key = None
        st.audio_output_started = False
        st.pending_assistant_item_id = None
        st.pending_assistant_output_index = None
        events.append(
            ResponseAudioDoneEvent(
                type="response.output_audio.done",
                event_id=self._next_event_id(),
                content_index=0,
                item_id=item_id,
                output_index=output_index,
                response_id=resp_id,
            )
        )
        return events

    def finish_response(
        self,
        conn_id: str,
        status: _ResponseStatus = "completed",
        reason: _StatusReason | None = None,
        *,
        response_key: str | None = None,
        interrupting_turn_id: str | None = None,
    ) -> list[ServerEvent]:
        """Close the current response (audio/text done + response done).

        An audio response emits ``response.output_audio.done`` only when audio
        actually streamed: a response whose output is just a function call, or
        one whose TTS produced no samples, has no audio stream to close. Either
        way one terminal transcript event follows for each ordered assistant
        message. Text-only responses likewise close each assistant message,
        whatever the final status.

        *interrupting_turn_id* names the speech that cancels the response. With
        false-interruption recovery on, the reply is then suspended for that
        turn's transcript to settle instead of being dropped.
        """
        st = self._state(conn_id)
        events: list[ServerEvent] = []
        if response_key is not None and st.current_response_key not in (None, response_key):
            return events
        if st.in_response:
            # Audio for this item was still streaming; finishing it clears the id.
            open_item_id = st.pending_assistant_item_id
            if status == "completed" and st.response_failed:
                status = "failed"
            elif status == "completed" and st.response_incomplete:
                status = "incomplete"
                reason = st.response_incomplete_reason
            resp_id, _ = self._ensure_response(conn_id)
            wants_audio = response_wants_audio(st.current_response_params)
            if wants_audio and st.pending_text_outputs:
                events.extend(self.finish_audio_output(conn_id, response_key, flush=status == "completed"))
            item_status: Literal["completed", "incomplete"] = "completed" if status == "completed" else "incomplete"
            for pending in st.pending_text_outputs:
                events.extend(self._finish_message_output(conn_id, pending, item_status, wants_audio, response_key))
            # A response that carries a suspended reply on writes its history
            # from what it delivered, whatever its status.
            carried_on = st.carries_on_reply and status in ("completed", "incomplete")
            # Before the terminal response is built: a kept call is listed as completed.
            kept_calls = self._keep_delivered_calls(conn_id) if status == "cancelled" or carried_on else {}
            terminal_response = self._build_response(conn_id, status, reason)
            function_outputs = {
                getattr(item, "call_id", None): item
                for item in (terminal_response.output or [])
                if getattr(item, "type", None) == "function_call"
            }
            for output_index, call in sorted(st.pending_function_calls.items()):
                if output_index in st.finished_function_call_indices:
                    continue
                item = function_outputs.get(call.call_id)
                if item is None:
                    continue
                events.append(
                    ResponseOutputItemDoneEvent(
                        type="response.output_item.done",
                        event_id=self._next_event_id(),
                        item=item,
                        output_index=output_index,
                        response_id=resp_id,
                    )
                )
            events.append(
                ResponseDoneEvent(
                    type="response.done",
                    event_id=self._next_event_id(),
                    response=terminal_response,
                )
            )
            if not is_out_of_band(st.current_response_params):
                self._record_audio_output_items(conn_id, terminal_response.output or [])
            tool_inputs = st.response_tool_inputs.pop(st.current_response_key or "", set())
            if status == "completed" and terminal_response.output and not is_out_of_band(st.current_response_params):
                for call_id in sorted(tool_inputs):
                    st.answered_tool_call_ids.pop(call_id, None)
                    st.answered_tool_call_ids[call_id] = None
                while len(st.answered_tool_call_ids) > TOOL_FOLLOWUP_ACK_LIMIT:
                    st.answered_tool_call_ids.pop(next(iter(st.answered_tool_call_ids)))
            if status == "completed" and not carried_on:
                st.runtime_config.chat.bind_assistant_item_ids(
                    st.current_response_key,
                    terminal_response.output or [],
                )
                self._service.history.finalize(conn_id, st.current_response_key)
            if status == "cancelled":
                heard = self._heard_output(conn_id, open_item_id)
            elif carried_on:
                heard = [
                    (str(pending["item_id"]), text)
                    for pending in st.pending_text_outputs
                    if (text := self._assistant_text(pending, wants_audio))
                ]
            else:
                heard = []
            anchor = self._service.history.anchor(conn_id, st.current_response_key)
            continued_item_id = st.continued_item_id
            suspended = self._suspended_reply(conn_id, interrupting_turn_id) if status == "cancelled" else None
            if status == "cancelled" and (suspended is None or suspended.item_id is None):
                st.retained_audio = None  # Cancelled for good: its audio is never sent again.
            # Ending the response closes its key, which rolls back unfinalized
            # history before deferred client items are applied below.
            self._end_response(conn_id, status, suspend=suspended is not None and suspended.response_key is not None)
            st.suspended = suspended or st.suspended
            # Speech already delivered stays in history, cut to its audio; a
            # client truncate or WebRTC playback position can cut it further.
            for index, (item_id, text) in enumerate(heard):
                before, following = kept_calls.get(item_id, ([], None))
                st.runtime_config.chat.add_heard_assistant_message(
                    item_id,
                    text,
                    after_item_id=anchor,
                    kept_calls_before=before,
                    kept_call_after=following,
                    status="completed" if status == "completed" else "incomplete",
                    continues=continued_item_id if index == 0 else None,
                )
                if status == "cancelled":
                    _log_heard(item_id, st.assistant_audio_segments.get(item_id, []), text, "audio sent before cancel")
        # Apply any client items that arrived mid-generation now that in_response
        # is cleared and the generation's own write-back has landed. Done outside
        # the in_response guard so a stray terminal call still drains the buffer.
        events.extend(
            self._service.conversation.flush_pending_item_acks(
                conn_id,
                revalidate_tool_outputs=status in ("cancelled", "failed", "incomplete"),
            )
        )
        events.extend(self._service.conversation.flush_deferred_items(conn_id))
        return events

    # ── False-interruption recovery ───────────────

    def retain_audio(self, conn_id: str, item_id: str, pcm: bytes) -> None:
        """Keep the audio delivered for *item_id*, so its unplayed part can be sent again."""
        st = self._state(conn_id)
        if self._service.session_min_interruption_words(conn_id) <= 0:
            st.retained_audio = None
            return
        if is_out_of_band(st.current_response_params):
            return
        # The caller has already counted this audio as delivered.
        start = sum(segment[1] for segment in st.assistant_audio_segments.get(item_id, [])) - len(pcm) // 2
        audio = st.retained_audio
        if audio is None or audio.item_id != item_id or audio.end != start:
            audio = st.retained_audio = RetainedAudio(item_id, start=start, response_params=st.current_response_params)
        audio.append(pcm)

    def _suspended_reply(self, conn_id: str, turn_id: str | None) -> SuspendedReply | None:
        """Describe the response that speech in *turn_id* is cancelling, if it can be recovered."""
        st = self._state(conn_id)
        if (
            turn_id is None
            or st.suspended is not None
            or self._service.session_min_interruption_words(conn_id) <= 0
            or is_out_of_band(st.current_response_params)
            or not response_wants_audio(st.current_response_params)
            or st.response_failed
            # The client is already running these calls, which carry the conversation on.
            or st.pending_function_calls
        ):
            return None
        if not st.pending_text_outputs and not st.carries_on_reply:
            # Nothing was delivered yet: the generation is cancelled as usual
            # and requested again if the turn is dismissed.
            return self._suspend(SuspendedReply(turn_id, reissue=True, response_params=st.current_response_params))
        turns = self._service.speculative_turns
        turn = (st.current_response_turn_id, st.current_response_turn_revision)
        if st.current_response_key is None or (turns is not None and not turns.is_latest(*turn)):
            return None  # The rest of its output cannot be held back, or is dropped as stale.
        return self._suspend(
            SuspendedReply(
                turn_id,
                # A response that carries a reply on may have sent nothing of
                # its own yet. Its generation is kept all the same.
                item_id=str(st.pending_text_outputs[-1]["item_id"]) if st.pending_text_outputs else None,
                response_key=st.current_response_key,
                response_turn=turn,
                response_params=st.current_response_params,
                next_output_sequence=st.next_assistant_output_sequence,
                continues=st.continued_item_id,
            )
        )

    def _suspend(self, reply: SuspendedReply) -> SuspendedReply:
        """Make the interrupting turn's transcript urgent: a reply now waits on it."""
        if reply.confirmed and self._service.speculative_turns is not None:
            self._service.speculative_turns.expedite(reply.turn_id)
        return reply

    def _release_turn(self) -> None:
        """No reply waits on the interrupting turn any more."""
        if self._service.speculative_turns is not None:
            self._service.speculative_turns.expedite(None)

    def suspend_idle_reply(self, conn_id: str, event: SpeechStartedEvent) -> None:
        """Remember a reply that speech interrupts while no response is open.

        A queued reply has delivered nothing: the caller cancels it and it is
        requested again if the turn is dismissed. A finished reply the client
        was still playing has unheard audio to send again. Whether it was
        still playing may only show in the client's playback report, so the
        newest finished reply is suspended either way.
        """
        st = self._state(conn_id)
        if st.suspended is not None or st.in_response:
            return
        # Whatever happens below, this speech ends the playback of the retained
        # audio: unless its reply is suspended for it, it is never sent again.
        audio, st.retained_audio = st.retained_audio, None
        if event.turn_id is None or event.reopened or self._service.session_min_interruption_words(conn_id) <= 0:
            return
        prefetch = st.tool_followup_prefetch_request
        if st.pending_response_keys - ({prefetch.response_key} if prefetch is not None else set()):
            st.suspended = self._suspend(
                SuspendedReply(event.turn_id, reissue=True, language_code=st.last_input_language_code)
            )
            return
        # Only the newest audio item can be the one this speech cut.
        if audio is not None and audio.item_id == next(reversed(st.assistant_audio_segments), None):
            st.retained_audio = audio
            st.suspended = SuspendedReply(
                event.turn_id,
                item_id=audio.item_id,
                response_params=audio.response_params,
                continues=st.runtime_config.chat.continued_reply(audio.item_id),
                confirmed=False,
            )
            self._confirm_cut(st)

    def _confirm_cut(self, st: ConnState) -> None:
        """Note that a playback position shows the speech cut a suspended finished reply short."""
        reply = st.suspended
        if reply is None or reply.confirmed or reply.item_id not in st.assistant_audio_cuts:
            return  # No position yet: neither the server's estimate nor the client reported one.
        _heard, unheard, _cut = self._split_at_cut(st, reply.item_id)
        if any(end > start for _text, start, end in unheard):
            reply.confirmed = True
            self._suspend(reply)

    @staticmethod
    def _split_at_cut(st: ConnState, item_id: str) -> tuple[str, list[tuple[str, int, int]], int]:
        """Split *item_id* where its playback stopped: heard transcript, unheard rest, cut sample."""
        segments = st.assistant_audio_segments.get(item_id, [])
        cut = st.assistant_audio_cuts.get(item_id, sum(segment[1] for segment in segments))
        heard, unheard = _split_transcript(segments, cut)
        return heard, unheard, cut

    def _replay_parts(self, st: ConnState, reply: SuspendedReply) -> tuple[str, list[tuple[str, bytes]] | None]:
        """Return what was heard of the cut item and the parts that carry it on (see ``replay_plan``).

        The parts are ``None`` when the reply cannot carry on. A reply still
        generating always can, with new output, unless its unplayed audio is no
        longer retained. A finished one needs audio the client did not hear:
        transcript that never got audio is no reason to dismiss a turn.
        """
        if reply.item_id is None:
            return "", []  # Nothing had been delivered when it was suspended.
        heard, unheard, cut = self._split_at_cut(st, reply.item_id)
        audio = st.retained_audio
        parts = replay_plan(unheard, cut, audio if audio is not None and audio.item_id == reply.item_id else None)
        if reply.response_key is None and not any(pcm for _text, pcm in parts or []):
            parts = None
        return heard, parts

    def _can_carry_on(self, st: ConnState, reply: SuspendedReply) -> bool:
        """Whether *reply* has anything to send if its interruption is dismissed."""
        if reply.reissue:
            return True
        if not reply.confirmed:
            return False  # The reply had been played, as far as anyone reported.
        return self._replay_parts(st, reply)[1] is not None

    def note_interrupting_event(self, conn_id: str, event: PipelineEvent) -> bool:
        """Advance a suspended reply with an event of the turn that interrupted it.

        Returns ``True`` when the interruption stands and the reply must be dropped.
        """
        st = self._state(conn_id)
        reply = st.suspended
        if reply is None:
            return False
        if isinstance(event, SpeechStartedEvent):
            # Speech carries on, in the same turn or a new one: its transcript decides.
            reply.turn_id, reply.deadline, reply.dismissed = event.turn_id, None, False
            self._suspend(reply)
            return event.turn_id is None
        if isinstance(event, AudioInputCompletedEvent) and event.turn_id == reply.turn_id:
            return True  # Speech that is answered without a transcript cannot be dismissed.
        if (
            not isinstance(event, (SpeechStoppedEvent, TranscriptionCompletedEvent, TranscriptionFailedEvent))
            or event.turn_id != reply.turn_id
            or self._service._is_stale_turn_event(event)
        ):
            return False
        if isinstance(event, SpeechStoppedEvent) and not event.discarded:
            reply.deadline = time.monotonic() + self._service.session_false_interruption_timeout_s(conn_id)
            return False
        if isinstance(event, TranscriptionCompletedEvent) and count_interruption_words(
            event.transcript
        ) >= self._service.session_min_interruption_words(conn_id):
            return True
        # Too few words, a failed transcription, or a segment VAD dropped: the
        # turn is dismissed. Without anything for the reply to carry on with,
        # it is an ordinary turn instead.
        reply.dismissed = self._can_carry_on(st, reply)
        return not reply.dismissed

    def drop_suspended(self, conn_id: str, *, playback_stopped: bool = False) -> SuspendedReply | None:
        """Let an interruption stand: forget the suspended reply and close its generation.

        With *playback_stopped* the client cut the newest reply's audio off
        itself, so that audio is forgotten even when no reply is suspended.
        """
        st = self._state(conn_id)
        reply, st.suspended = st.suspended, None
        if reply is not None or playback_stopped:
            # A reply that was really interrupted, or stopped, never comes back.
            st.retained_audio = None
        if reply is None:
            return None
        self._release_turn()
        if reply.response_key is not None:
            self._service.close_response_key(conn_id, reply.response_key)
            if self._service.speculative_turns is not None:
                self._service.speculative_turns.close(*reply.response_turn)
        return reply

    def resume_suspended(self, conn_id: str) -> tuple[list[ServerEvent], list[tuple[str, bytes]]] | None:
        """Open the response that carries a suspended reply on from where it was cut.

        Returns its opening events and the ``(transcript, pcm)`` parts to send
        again, ahead of any output its generation still holds. Returns
        ``None``, leaving the reply suspended, when nothing of it can be sent.
        """
        st = self._state(conn_id)
        reply = st.suspended
        assert reply is not None and not reply.reissue
        heard, parts = self._replay_parts(st, reply)
        if parts is None:
            return None
        st.suspended = None
        self._release_turn()
        # The cut item is final from here: playback carries on in a new item,
        # so a later playback report for the old one no longer applies.
        st.retained_audio = None
        if reply.item_id is not None:
            st.assistant_audio_segments.pop(reply.item_id, None)
            st.assistant_audio_cuts.pop(reply.item_id, None)
        st.current_response_id = _generate_id("resp")
        # A reply whose generation had ended gets a key for the output that is
        # sent again, which is then held and cancelled like any other output.
        # The detached key marks this response as one that carries a reply on.
        st.current_response_key = st.detached_response_key = reply.response_key or _generate_id("resumed")
        st.current_response_turn_id, st.current_response_turn_revision = reply.response_turn
        st.current_response_params = reply.response_params
        # The transcript sent again takes the sequence numbers just before the
        # generation's next one, so a tool call that followed it stays behind it.
        st.next_assistant_output_sequence = reply.next_output_sequence - sum(bool(text) for text, _pcm in parts)
        st.in_response = True
        # With nothing heard of the cut item, the new one takes its place.
        st.continued_item_id = reply.item_id if heard else reply.continues
        self._start_item(conn_id)
        created = ResponseCreatedEvent(
            type="response.created",
            event_id=self._next_event_id(),
            response=self._build_response(conn_id, "in_progress"),
        )
        return [created], parts

    def reissue_suspended(self, conn_id: str) -> ServerEvent | None:
        """Request again a reply that was interrupted before any of it was delivered."""
        st = self._state(conn_id)
        reply, st.suspended = st.suspended, None
        assert reply is not None
        self._release_turn()
        params = reply.response_params
        if params is not None and params.input:
            # Its input items entered the conversation with the first request.
            params = params.model_copy(update={"input": None})
        return self.handle_response_create(
            conn_id,
            ResponseCreateEvent(type="response.create", response=params),
            language_code=reply.language_code,
        )

    # ── Pipeline event handlers ───────────────────

    def _accept_turn_output(self, conn_id: str, event: AssistantOutputEvent | AssistantResponseDoneEvent) -> bool:
        """Commit the event's turn and write its history, or report it stale."""
        if self._service.speculative_turns is not None:
            # VAD can start resumed speech after the send loop's hold check, so
            # check again and commit under one lock.
            decision = self._service.speculative_turns.gate(event.turn_id, event.turn_revision, commit=True)
            if decision.action is TurnGateAction.HOLD:
                raise TurnOutputHeld
            if decision.action is TurnGateAction.DROP:
                logger.debug("Dropping stale assistant output for turn=%s rev=%s", event.turn_id, event.turn_revision)
                return False
        self._service.history.accept(conn_id, event.response_key)
        st = self._state(conn_id)
        if st.current_response_turn_id is None and event.turn_id is not None:
            st.current_response_turn_id = event.turn_id
            st.current_response_turn_revision = event.turn_revision
        return True

    def on_assistant_output(
        self,
        conn_id: str,
        event: AssistantOutputEvent,
        *,
        _early_tool_call: bool = False,
    ) -> list[ServerEvent]:
        """Translate ordered assistant output into OpenAI Realtime events."""
        if not self._accept_turn_output(conn_id, event):
            return []
        st = self._state(conn_id)
        # Accepting this output commits the turn it answers. The user item that
        # prompted it is permanent from here, so it is published first.
        events: list[ServerEvent] = self._service.audio.resolve_input_terminals(conn_id)
        output_sequence = event.output_sequence
        if output_sequence is not None:
            if output_sequence < st.next_assistant_output_sequence:
                # The side channel already exposed this tool call. Its ordered
                # copy still marks the point where preceding audio is complete.
                if any(isinstance(part, AssistantToolCallPart) for part in event.parts):
                    return events + self._finish_current_message_output(conn_id, event.response_key)
                logger.debug("Dropping duplicate assistant output sequence %d", output_sequence)
                return events
            if output_sequence > st.next_assistant_output_sequence:
                # Ordered output should not skip a model part. Holding it would
                # deadlock the TTS queue, so preserve legacy delivery and make
                # the discontinuity visible in logs.
                logger.warning(
                    "Assistant output sequence jumped from %d to %d",
                    st.next_assistant_output_sequence,
                    output_sequence,
                )
        wants_audio = response_wants_audio(st.current_response_params)
        meaningful_parts = [
            part
            for part in event.parts
            if isinstance(part, AssistantToolCallPart)
            or (isinstance(part, AssistantTextPart) and (bool(part.text.strip()) if wants_audio else bool(part.text)))
            or (
                isinstance(part, AssistantReasoningPart)
                and bool(part.text)
                and st.runtime_config.reasoning_text_enabled
            )
        ]
        if meaningful_parts:
            response_was_missing = st.current_response_id is None
            resp_id, _ = self._ensure_response(conn_id, event.response_key)
            if response_was_missing:
                events.append(
                    ResponseCreatedEvent(
                        type="response.created",
                        event_id=self._next_event_id(),
                        response=self._build_response(conn_id, "in_progress"),
                    )
                )
            self._service._apply_pending_token_usage(conn_id, event.response_key)
        for part in meaningful_parts:
            if isinstance(part, AssistantReasoningPart):
                events.append(
                    SpeechToSpeechReasoningDeltaEvent(
                        event_id=self._next_event_id(),
                        response_id=resp_id,
                        delta=part.text,
                        kind=part.kind,
                    )
                )
            elif isinstance(part, AssistantTextPart):
                text = part.text.strip() if wants_audio else part.text
                if not text:
                    continue
                output_idx, item_id = self._output_part_context(conn_id, "text")
                if st.pending_text_outputs and st.pending_text_outputs[-1]["output_index"] == output_idx:
                    pending = st.pending_text_outputs[-1]
                else:
                    st.pending_text_outputs.append({"item_id": item_id, "output_index": output_idx, "parts": []})
                    pending = st.pending_text_outputs[-1]
                events.extend(self._begin_message_output(conn_id, pending, wants_audio))
                parts = pending["parts"]
                assert isinstance(parts, list)
                if wants_audio:
                    st.pending_assistant_item_id = item_id
                    st.pending_assistant_output_index = output_idx
                    delta = (" " if parts else "") + text
                    parts.append(text)
                    self._record_audio_text(conn_id, item_id, text)
                    events.append(
                        ResponseAudioTranscriptDeltaEvent(
                            type="response.output_audio_transcript.delta",
                            event_id=self._next_event_id(),
                            content_index=0,
                            delta=delta,
                            item_id=item_id,
                            output_index=output_idx,
                            response_id=resp_id,
                        )
                    )
                else:
                    parts.append(text)
                    events.append(
                        ResponseTextDeltaEvent(
                            type="response.output_text.delta",
                            event_id=self._next_event_id(),
                            content_index=0,
                            item_id=item_id,
                            output_index=output_idx,
                            response_id=resp_id,
                            delta=text,
                        )
                    )
                self._service.conversation.record_acknowledged_item(conn_id, item_id)
            elif isinstance(part, AssistantToolCallPart):
                # An early tool call defers closing the message only while TTS
                # still owes it audio. Text-only output has nothing to wait for,
                # so it closes here; otherwise it would only close at response
                # end, carrying the terminal status instead of its own.
                if not _early_tool_call or not wants_audio:
                    events.extend(self._finish_current_message_output(conn_id, event.response_key))
                tool = part.tool
                accounting = st.input_turn_accounting.get(event.turn_id) if event.turn_id is not None else None
                tracker = self._service.turn_latency_store.get_response(st.current_response_key)
                # New input can supersede speech timing while generation keeps
                # its original turn. Calls inherit this response's eligibility.
                speech_stopped_at_s = (
                    accounting.speech_stopped_at_s
                    if accounting is not None and tracker is not None and tracker.speech_anchor is not None
                    else None
                )
                st.input_turn_by_call_id[tool.call_id] = (
                    event.turn_id,
                    event.turn_revision,
                    speech_stopped_at_s,
                )
                while len(st.input_turn_by_call_id) > 128:
                    st.input_turn_by_call_id.pop(next(iter(st.input_turn_by_call_id)))
                function_item_id = tool.id or _generate_id("item")
                output_idx, function_item_id = self._output_part_context(
                    conn_id,
                    "tool_call",
                    preferred_item_id=function_item_id,
                )
                st.response_usage.tool_calls += 1
                pending_call = RealtimeConversationItemFunctionCall(
                    type="function_call",
                    object="realtime.item",
                    id=function_item_id,
                    call_id=tool.call_id,
                    name=tool.name,
                    arguments=tool.arguments,
                    status=tool.status or "completed",
                )
                events.append(
                    ResponseOutputItemAddedEvent(
                        type="response.output_item.added",
                        event_id=self._next_event_id(),
                        item=pending_call.model_copy(update={"arguments": "", "status": "in_progress"}),
                        output_index=output_idx,
                        response_id=resp_id,
                    )
                )
                events.append(
                    ResponseFunctionCallArgumentsDoneEvent(
                        type="response.function_call_arguments.done",
                        event_id=self._next_event_id(),
                        call_id=tool.call_id,
                        name=tool.name,
                        arguments=tool.arguments,
                        item_id=function_item_id,
                        output_index=output_idx,
                        response_id=resp_id,
                    )
                )
                if pending_call.status in ("completed", "incomplete"):
                    events.append(
                        ResponseOutputItemDoneEvent(
                            type="response.output_item.done",
                            event_id=self._next_event_id(),
                            item=pending_call,
                            output_index=output_idx,
                            response_id=resp_id,
                        )
                    )
                    st.finished_function_call_indices.add(output_idx)
                # Same item_id as the event above, so a client can correlate the
                # streamed arguments with the item that lands in response.output.
                # Explicitly in-progress calls receive output_item.done at
                # response close, once the outcome is known.
                st.pending_function_calls[output_idx] = pending_call
                if st.carries_on_reply and st.runtime_config.chat.get_item(function_item_id) is None:
                    # No history proposal is written for this response, so the
                    # call is recorded here for its output to attach to.
                    st.runtime_config.chat.add_ordered_function_call(pending_call.model_copy(deep=True))
                self._service.conversation.record_acknowledged_item(conn_id, function_item_id)
        if output_sequence is not None:
            st.pending_early_tool_calls.pop(output_sequence, None)
            st.next_assistant_output_sequence = max(st.next_assistant_output_sequence, output_sequence + 1)
            if not _early_tool_call:
                events.extend(self._flush_early_tool_calls(conn_id))
        return events

    def on_assistant_tool_call_ready(
        self,
        conn_id: str,
        event: AssistantToolCallReadyEvent,
    ) -> list[ServerEvent]:
        """Expose a sequenced tool call while preceding TTS is still running."""
        st = self._state(conn_id)
        if event.output_sequence < st.next_assistant_output_sequence:
            return []
        st.pending_early_tool_calls[event.output_sequence] = event
        return self._flush_early_tool_calls(conn_id)

    def _flush_early_tool_calls(self, conn_id: str) -> list[ServerEvent]:
        st = self._state(conn_id)
        events: list[ServerEvent] = []
        while st.next_assistant_output_sequence in st.pending_early_tool_calls:
            ready = st.pending_early_tool_calls[st.next_assistant_output_sequence]
            assert isinstance(ready, AssistantToolCallReadyEvent)
            emitted = self.on_assistant_output(
                conn_id,
                AssistantOutputEvent(
                    history=ready.history,
                    parts=[*ready.reasoning, ready.part],
                    turn_id=ready.turn_id,
                    turn_revision=ready.turn_revision,
                    cancel_generation=ready.cancel_generation,
                    response_key=ready.response_key,
                    output_sequence=ready.output_sequence,
                ),
                _early_tool_call=True,
            )
            events.extend(emitted)
        return events

    def on_assistant_response_done(
        self,
        conn_id: str,
        event: AssistantResponseDoneEvent,
    ) -> list[ServerEvent]:
        """Record that all ordered text/tool output for one response was emitted."""
        if not self._accept_turn_output(conn_id, event):
            return []
        st = self._state(conn_id)
        response_was_missing = st.current_response_id is None
        response_id, _ = self._ensure_response(conn_id, event.response_key)
        if (
            event.status == "completed"
            and event.response_key is not None
            and event.input_tool_call_ids
            and not is_out_of_band(st.current_response_params)
        ):
            # This event precedes the terminal on the same queue. The logical
            # completion side channel can still be behind transcription events.
            st.response_tool_inputs[event.response_key] = set(event.input_tool_call_ids)
        if event.status == "incomplete":
            st.response_incomplete = True
            st.response_incomplete_reason = event.reason
        events = self.finish_audio_output(conn_id, event.response_key)
        events.extend(
            [
                ResponseCreatedEvent(
                    type="response.created",
                    event_id=self._next_event_id(),
                    response=self._build_response(conn_id, "in_progress"),
                )
            ]
            if response_was_missing
            else []
        )
        self._service._apply_pending_token_usage(conn_id, event.response_key)
        if st.runtime_config.reasoning_text_enabled:
            events.extend(
                SpeechToSpeechReasoningDeltaEvent(
                    event_id=self._next_event_id(),
                    response_id=response_id,
                    delta=part.text,
                    kind=part.kind,
                )
                for part in event.reasoning
                if part.text
            )
        return events
