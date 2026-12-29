import logging
from collections.abc import Mapping
from queue import Queue
from threading import Event as ThreadingEvent
from typing import Any, Callable, Literal, Optional, TypeVar, Union, cast

from openai.types.realtime import (
    ConversationItem,
    ConversationItemCreatedEvent,
    ConversationItemCreateEvent,
    ConversationItemDeletedEvent,
    ConversationItemDeleteEvent,
    ConversationItemInputAudioTranscriptionCompletedEvent,
    ConversationItemInputAudioTranscriptionDeltaEvent,
    ConversationItemInputAudioTranscriptionFailedEvent,
    ConversationItemRetrieveEvent,
    ConversationItemTruncateEvent,
    InputAudioBufferAppendEvent,
    InputAudioBufferClearedEvent,
    InputAudioBufferClearEvent,
    InputAudioBufferCommitEvent,
    InputAudioBufferCommittedEvent,
    InputAudioBufferSpeechStartedEvent,
    InputAudioBufferSpeechStoppedEvent,
    OutputAudioBufferClearEvent,
    RealtimeConversationItemFunctionCall,
    RealtimeConversationItemFunctionCallOutput,
    RealtimeConversationItemUserMessage,
    RealtimeError,
    RealtimeErrorEvent,
    ResponseAudioDeltaEvent,
    ResponseAudioDoneEvent,
    ResponseAudioTranscriptDeltaEvent,
    ResponseAudioTranscriptDoneEvent,
    ResponseCancelEvent,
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
    SessionCreatedEvent,
    SessionUpdatedEvent,
    SessionUpdateEvent,
)
from openai.types.realtime.conversation_item_input_audio_transcription_completed_event import (
    UsageTranscriptTextUsageDuration,
)
from openai.types.realtime.realtime_response_create_params import RealtimeResponseCreateParams
from openai.types.realtime.realtime_server_event import ConversationItemRetrieved
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from speech_to_speech.api.openai_realtime.false_interruption import RetainedAudio, SuspendedReply
from speech_to_speech.api.openai_realtime.handlers import (
    AudioHandler,
    ConversationHandler,
    HistoryCommitError,
    HistoryHandler,
    ResponseHandler,
    SessionHandler,
)
from speech_to_speech.api.openai_realtime.input_state import (
    InputItemState,
    PendingInputTerminal,
    SpeechToSpeechInputAudioTranscriptionSnapshotEvent,
)
from speech_to_speech.api.openai_realtime.reasoning import (
    ResponseCreate,
    SessionRequest,
    SessionUpdate,
    SpeechToSpeechReasoningDeltaEvent,
)
from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
from speech_to_speech.api.openai_realtime.visemes import SpeechToSpeechVisemesEvent
from speech_to_speech.LLM.chat import Chat, make_user_audio_message, make_user_message
from speech_to_speech.LLM.utils import WHISPER_LANGUAGE_TO_LLM_LANGUAGE
from speech_to_speech.pipeline.events import (
    AssistantOutputEvent,
    AssistantResponseDoneEvent,
    AssistantToolCallReadyEvent,
    AudioInputCompletedEvent,
    InputAudioCommittedEvent,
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
from speech_to_speech.pipeline.messages import CommittedInputAudio, GenerateResponseRequest
from speech_to_speech.pipeline.queue_types import TextPromptItem
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker, TurnGateAction, TurnPhase
from speech_to_speech.pipeline.transcript_logging import log_exception, transcript_for_log
from speech_to_speech.pipeline.turn_latency import SpeechLatencyAnchor, TurnLatencyStore
from speech_to_speech.speech_languages import SpeechLanguageCapabilities
from speech_to_speech.utils.request_tracing import log_response_binding
from speech_to_speech.utils.utils import _generate_id, audio_to_wav_base64

logger = logging.getLogger(__name__)

# Speculative turn work that stops being relevant once its turn is superseded.
_TURN_INPUT_EVENTS = (
    PartialTranscriptionEvent,
    TranscriptionCompletedEvent,
    TranscriptionFailedEvent,
    AudioInputCompletedEvent,
)
# Assistant output additionally waits for resumed speech and the reopen grace.
_TURN_OUTPUT_EVENTS = (
    AssistantOutputEvent,
    AssistantResponseDoneEvent,
    AssistantToolCallReadyEvent,
    ResponseGenerationDoneEvent,
    ResponseFailedEvent,
)

PIPELINE_SAMPLE_RATE = 16000
CHUNK_SAMPLES = 512
BYTES_PER_SAMPLE = 2
CHUNK_SIZE_BYTES = CHUNK_SAMPLES * BYTES_PER_SAMPLE

_ResponseStatus = Literal["completed", "cancelled", "failed", "incomplete", "in_progress"]
_StatusReason = Literal["turn_detected", "client_cancelled", "max_output_tokens", "content_filter"]

_EVENT_TYPE_TO_MODEL: dict[str, type[BaseModel]] = {
    "input_audio_buffer.append": InputAudioBufferAppendEvent,
    "input_audio_buffer.commit": InputAudioBufferCommitEvent,
    "input_audio_buffer.clear": InputAudioBufferClearEvent,
    "output_audio_buffer.clear": OutputAudioBufferClearEvent,
    "session.update": SessionUpdate,
    "conversation.item.create": ConversationItemCreateEvent,
    "conversation.item.delete": ConversationItemDeleteEvent,
    "conversation.item.truncate": ConversationItemTruncateEvent,
    "conversation.item.retrieve": ConversationItemRetrieveEvent,
    "response.create": ResponseCreate,
    "response.cancel": ResponseCancelEvent,
}

ClientEvent = Union[
    InputAudioBufferAppendEvent,
    InputAudioBufferCommitEvent,
    InputAudioBufferClearEvent,
    OutputAudioBufferClearEvent,
    SessionUpdateEvent,
    ConversationItemCreateEvent,
    ConversationItemDeleteEvent,
    ConversationItemTruncateEvent,
    ConversationItemRetrieveEvent,
    ResponseCreateEvent,
    ResponseCancelEvent,
]

ServerEvent = Union[
    SpeechToSpeechReasoningDeltaEvent,
    SpeechToSpeechVisemesEvent,
    SessionCreatedEvent,
    SessionUpdatedEvent,
    RealtimeErrorEvent,
    InputAudioBufferSpeechStartedEvent,
    InputAudioBufferSpeechStoppedEvent,
    InputAudioBufferCommittedEvent,
    InputAudioBufferClearedEvent,
    ConversationItemCreatedEvent,
    ConversationItemDeletedEvent,
    ConversationItemRetrieved,
    ConversationItemInputAudioTranscriptionDeltaEvent,
    ConversationItemInputAudioTranscriptionCompletedEvent,
    ConversationItemInputAudioTranscriptionFailedEvent,
    SpeechToSpeechInputAudioTranscriptionSnapshotEvent,
    ResponseCreatedEvent,
    ResponseDoneEvent,
    ResponseAudioDeltaEvent,
    ResponseAudioDoneEvent,
    ResponseAudioTranscriptDeltaEvent,
    ResponseAudioTranscriptDoneEvent,
    ResponseContentPartAddedEvent,
    ResponseContentPartDoneEvent,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseTextDeltaEvent,
    ResponseTextDoneEvent,
]


_UsageMetricsT = TypeVar("_UsageMetricsT", bound="UsageMetrics")


class UsageMetrics(BaseModel):
    """Per-response usage counters.

    Supports ``+=`` for rolling per-response metrics into a global total
    and ``reset()`` for clearing per-response state after rollup.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    audio_duration_s: float = 0.0
    responses_completed: int = 0
    responses_cancelled: int = 0
    tool_calls: int = 0
    turns: int = 0

    def __iadd__(self: _UsageMetricsT, other: "UsageMetrics") -> _UsageMetricsT:
        for field in UsageMetrics.model_fields:
            setattr(self, field, getattr(self, field) + getattr(other, field))
        return self

    def reset(self) -> None:
        for field, info in UsageMetrics.model_fields.items():
            setattr(self, field, info.default)


class GlobalUsageMetrics(UsageMetrics):
    """Server-wide metrics that extend per-response counters with
    connection and error tracking."""

    connections: int = 0
    # connection duration in seconds.
    # latency tts, llm, vad, stt (mean, max, p90)
    errors_by_type: dict[str, int] = Field(default_factory=dict)

    def record_error(self, error_type: str) -> None:
        self.errors_by_type[error_type] = self.errors_by_type.get(error_type, 0) + 1

    @property
    def total_errors(self) -> int:
        return sum(self.errors_by_type.values())


InputTurnReference = tuple[str | None, int | None, float | None]


class InputTurnAccounting(BaseModel):
    """Chat and usage attributed to an input turn, independent of its lifecycle."""

    user_item_id: str | None = None
    audio_duration_s: float = 0.0
    speech_stopped_at_s: float | None = None


class ConnState(BaseModel):
    """Per-connection mutable state, including all protocol-level IDs."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    session_id: str = Field(default_factory=lambda: _generate_id("session"))
    conversation_id: str = Field(default_factory=lambda: _generate_id("conv"))
    runtime_config: RuntimeConfig = Field(default_factory=RuntimeConfig)
    in_response: bool = False
    response_pending: bool = False
    pending_response_keys: set[str] = Field(default_factory=set)
    closed_response_keys: dict[str, None] = Field(default_factory=dict)
    audio_buffer_has_data: bool = False
    audio_remainder: bytes = b""
    # Pipeline-rate audio waiting for the client's commit (``turn_detection: null``).
    uncommitted_audio: bytearray = Field(default_factory=bytearray)
    uncommitted_audio_truncated: bool = False
    # Client commits are numbered so that response.create can wait for the
    # transcripts of the turns committed before it.
    input_commits: int = 0
    settled_commit_index: int = 0
    unsettled_commits: dict[str, int] = Field(default_factory=dict)
    deferred_response: ResponseCreateEvent | None = None
    deferred_response_commit: int = 0
    input_audio_resampler: Any = None
    input_audio_resampler_rate: int | None = None
    current_response_id: Optional[str] = None
    current_response_key: Optional[str] = None
    # Stable response ownership does not change when newer speech arrives.
    current_response_turn_id: Optional[str] = None
    current_response_turn_revision: Optional[int] = None
    response_failed: bool = False
    response_incomplete: bool = False
    response_incomplete_reason: Literal["max_output_tokens", "content_filter"] | None = None
    response_error_type: Optional[str] = None
    current_item_id: Optional[str] = None
    content_index: int = 0
    current_input_item_id: Optional[str] = None
    # Input transcription can overlap across turns. Route pipeline events back
    # to their originating protocol item and keep append-only state per item.
    input_item_by_turn_revision: dict[tuple[str, int | None], str] = Field(default_factory=dict)
    input_items: dict[str, InputItemState] = Field(default_factory=dict)
    # An input item stays speculative until its turn is committed. Its stop and
    # transcription terminals wait here so a revision the pipeline later
    # supersedes never reaches a client that cannot retract it.
    pending_input_terminals: dict[str, PendingInputTerminal] = Field(default_factory=dict)
    input_audio_duration_s: float = 0.0
    last_item_id: Optional[str] = None
    acknowledged_item_ids: list[str] = Field(default_factory=list)
    deleted_input_turn_ids: dict[str, None] = Field(default_factory=dict)
    # Final transcript sent to the client for each published speech item. The
    # chat may hold different text (speaker annotations) or nothing (empty
    # transcripts), so conversation.item.retrieve answers from here.
    published_input_transcripts: dict[str, str] = Field(default_factory=dict)
    # Speech items of turns dismissed as false interruptions. Like an empty
    # transcript they never enter the chat, but the client was sent them.
    dismissed_input_item_ids: set[str] = Field(default_factory=set)
    # Delivered assistant messages that were audio. The chat holds their text,
    # so retrieval restores the output_audio shape the client saw.
    audio_output_item_ids: dict[str, None] = Field(default_factory=dict)
    current_response_params: RealtimeResponseCreateParams | None = None
    pending_assistant_item_id: Optional[str] = None
    pending_assistant_output_index: Optional[int] = None
    next_output_index: int = 0
    current_output_index: int | None = None
    current_output_kind: Literal["text", "tool_call"] | None = None
    audio_output_started: bool = False
    output_audio_resampler: Any = None
    output_audio_resampler_key: tuple[str, str, int] | None = None
    # Each entry contains one message's identity, text parts, and lifecycle
    # flags. Kept as plain internal data to avoid coupling connection state to
    # protocol event models.
    pending_text_outputs: list[dict[str, Any]] = Field(default_factory=list)
    # Recent assistant audio items, oldest first: transcript segments with the
    # pipeline-rate samples delivered after each. Truncation maps a playback
    # position back to the transcript the user heard.
    assistant_audio_segments: dict[str, list[list[Any]]] = Field(default_factory=dict)
    # Played position (pipeline samples) each truncated assistant item was cut to.
    assistant_audio_cuts: dict[str, int] = Field(default_factory=dict)
    # False-interruption recovery (see false_interruption.py): audio delivered
    # for the newest audio item, and the reply an unsettled interruption cut.
    retained_audio: RetainedAudio | None = None
    suspended: SuspendedReply | None = None
    # Generation of a suspended reply. From its suspension on, its history is
    # written from what is delivered, as an interrupted reply's is.
    detached_response_key: str | None = None
    # While a response carries a suspended reply on: the item its first
    # message continues. That is none when nothing of the cut item was heard
    # and it began the reply.
    continued_item_id: str | None = None
    # Language detected in the speech the newest implicit response answers.
    last_input_language_code: str | None = None
    # Keyed by output index so response.done can preserve interleaving with
    # assistant message items.
    pending_function_calls: dict[int, RealtimeConversationItemFunctionCall] = Field(default_factory=dict)
    # Function items normally finish with their arguments; explicitly
    # in-progress items finish only when the enclosing response terminates.
    finished_function_call_indices: set[int] = Field(default_factory=set)
    # Tool calls can arrive on the LM side channel before preceding text has
    # crossed the ordered TTS queue. Sequence them here so their later ordered
    # events only finalize audio.
    next_assistant_output_sequence: int = 0
    pending_early_tool_calls: dict[int, Any] = Field(default_factory=dict)
    response_usage: UsageMetrics = Field(default_factory=UsageMetrics)
    pending_token_usage: dict[str, tuple[int, int]] = Field(default_factory=dict)
    # The tracker owns the current turn and revision. This map holds only the
    # chat/usage effects that a later accepted revision may replace.
    input_turn_accounting: dict[str, InputTurnAccounting] = Field(default_factory=dict)
    # Immutable ownership of supplied input, not a second lifecycle cursor.
    # Speech onset never updates these; only supplied input and accepted tool
    # calls establish which turn a later generation can actually answer.
    input_turn_by_item_id: dict[str, InputTurnReference] = Field(default_factory=dict)
    input_turn_by_call_id: dict[str, InputTurnReference] = Field(default_factory=dict)
    speech_latency_anchors: dict[tuple[str, int | None], SpeechLatencyAnchor] = Field(default_factory=dict)
    response_tool_inputs: dict[str, set[str]] = Field(default_factory=dict)
    # Recent acknowledgements outlive history trimming, with bounded retention.
    answered_tool_call_ids: dict[str, None] = Field(default_factory=dict)
    # Client conversation.item.create items that arrived while a response was
    # generating. Applying them mid-generation races the LLM handler's chat
    # write-back (cross-thread), so they are buffered here and flushed in order
    # once the response completes. See ConversationHandler.flush_deferred_items.
    deferred_items: list[ConversationItem | ConversationItemDeleteEvent] = Field(default_factory=list)
    # Preserve the standard insertion anchor supplied with deferred function
    # outputs so an image/output sequence can be applied in the intended order.
    # The anchor does not imply that the output owns the preceding image.
    deferred_function_output_previous_item_ids: dict[str, str | None] = Field(default_factory=dict)
    # Tool outputs may be added to the internal chat at logical LM completion
    # so follow-up generation can overlap TTS. Their protocol acknowledgements
    # remain ordered behind the origin response's still-buffered output.
    pending_item_acks: list[ConversationItem] = Field(default_factory=list)
    generation_done_tool_calls: dict[str, set[str]] = Field(default_factory=dict)
    completed_tool_response_keys: dict[str, None] = Field(default_factory=dict)
    tool_followup_prefetch_request: GenerateResponseRequest | None = None
    tool_followup_prefetch_origin_response_key: str | None = None
    # A client-triggered response is not visible until its response.created
    # frame has finished sending. Pipeline output is held behind this key so a
    # fast or already-buffered generation cannot overtake that lifecycle event.
    response_created_pending_key: str | None = None

    def mark_response_pending(self, response_key: str) -> None:
        """Track an implicit response from queueing until its first output."""
        self.closed_response_keys.pop(response_key, None)
        self.pending_response_keys.add(response_key)
        self.response_pending = True

    def clear_pending_response(self, response_key: str | None = None) -> None:
        """Clear one queued response, or every queued response on cancellation."""
        if response_key is None:
            self.pending_response_keys.clear()
        else:
            self.pending_response_keys.discard(response_key)
        self.response_pending = bool(self.pending_response_keys)

    def close_response_key(self, response_key: str | None) -> None:
        """Tombstone a finished key so output arriving after cancellation stays stale."""
        if response_key is None:
            self.response_pending = bool(self.pending_response_keys)
            return
        self.pending_response_keys.discard(response_key)
        self.pending_token_usage.pop(response_key, None)
        self.closed_response_keys[response_key] = None
        if response_key == self.detached_response_key:
            self.detached_response_key = None
        while len(self.closed_response_keys) > 128:
            self.closed_response_keys.pop(next(iter(self.closed_response_keys)))
        self.response_pending = bool(self.pending_response_keys)

    @property
    def carries_on_reply(self) -> bool:
        """Whether the open response carries a suspended reply on."""
        return self.current_response_key is not None and self.current_response_key == self.detached_response_key

    def published_outside_chat(self, item_id: str) -> bool:
        """Whether the client was sent this speech item although it never entered the chat."""
        transcript = self.published_input_transcripts.get(item_id)
        return transcript == "" or (transcript is not None and item_id in self.dismissed_input_item_ids)


class RealtimeService:
    """Translates between OpenAI Realtime protocol events and internal pipeline messages.

    Each PipelineUnit owns one instance and uses it for whichever WebSocket or
    WebRTC session currently claims that unit. Per-session response and audio
    state is keyed by connection id.
    """

    def __init__(
        self,
        text_prompt_queue: Queue[TextPromptItem] | None = None,
        should_listen: ThreadingEvent | None = None,
        chat_size: int = 10,
        speculative_turns: SpeculativeTurnTracker | None = None,
        turn_latency_store: TurnLatencyStore | None = None,
        default_instructions: str | None = None,
        min_interruption_words: int = 0,
        false_interruption_timeout_ms: int = 2000,
    ) -> None:
        self.text_prompt_queue = text_prompt_queue
        self.should_listen = should_listen
        self._chat_size = chat_size
        self.speculative_turns = speculative_turns
        self.turn_latency_store = turn_latency_store or TurnLatencyStore()
        if speculative_turns is not None:
            speculative_turns.wait_observer = self.turn_latency_store.record_smart_wait
        self._default_instructions = default_instructions
        self.min_interruption_words = max(0, min_interruption_words)
        self.false_interruption_timeout_ms = max(1, false_interruption_timeout_ms)
        # False when the pipeline has no STT: nothing would settle an interruption.
        self.transcribes_speech: bool = True
        # None means the active backend does not declare a complete language set.
        self.stt_supported_languages: set[str] | None = None
        self.tts_supported_languages: set[str] | None = None
        self.stt_language_capabilities = SpeechLanguageCapabilities()
        self.tts_language_capabilities = SpeechLanguageCapabilities()
        self.stt_auto_reset_supported: bool = True
        # True replaces a session language the STT model does not cover with "auto" instead of refusing it.
        self.stt_unsupported_language_auto: bool = False
        self._conns: dict[str, ConnState] = {}
        self.total_usage = GlobalUsageMetrics()

        self.history = HistoryHandler(self)
        self.audio = AudioHandler(self)
        self.session = SessionHandler(self)
        self.response = ResponseHandler(self)
        self.conversation = ConversationHandler(self)

        self._pipeline_dispatch: dict[type[PipelineEvent], Callable[..., list[ServerEvent]]] = {
            SpeechStartedEvent: self.audio.on_speech_started,
            SpeechStoppedEvent: self.audio.on_speech_stopped,
            InputAudioCommittedEvent: self.audio.on_input_committed,
            PartialTranscriptionEvent: self.conversation.on_partial_transcription,
            TranscriptionCompletedEvent: self._on_transcription_completed,
            TranscriptionFailedEvent: self._on_transcription_failed,
            AudioInputCompletedEvent: self._on_audio_input_completed,
            ResponseGenerationDoneEvent: self.response.on_response_generation_done,
            AssistantToolCallReadyEvent: self.response.on_assistant_tool_call_ready,
            ResponseFailedEvent: self._on_response_failed,
        }

    def get_language_capabilities(self) -> dict[str, Any]:
        """Describe coverage separately from valid named session selections."""

        def languages(codes: frozenset[str] | set[str] | None) -> list[dict[str, str | None]] | None:
            if codes is None:
                return None
            return [{"code": code, "name": WHISPER_LANGUAGE_TO_LLM_LANGUAGE.get(code)} for code in sorted(codes)]

        def describe(capabilities: SpeechLanguageCapabilities) -> dict[str, Any]:
            return {
                "languages": languages(capabilities.languages),
                "supports_language_selection": capabilities.supports_language_selection,
                "supports_auto": capabilities.supports_auto,
            }

        stt, tts = self.stt_language_capabilities, self.tts_language_capabilities
        shared = None if stt.languages is None or tts.languages is None else stt.languages & tts.languages
        selectable: set[str] | None = None
        for capabilities, allowed in (
            (stt, self.stt_supported_languages),
            (tts, self.tts_supported_languages),
        ):
            if not capabilities.supports_language_selection:
                selectable = set()
                break
            for known in (capabilities.languages, allowed):
                if known is not None:
                    selectable = set(known) if selectable is None else selectable.intersection(known)
        # A partial known set cannot establish complete coverage for a selector.
        if selectable and shared is None:
            selectable = None
        return {
            "stt": describe(stt),
            "tts": describe(tts),
            "conversation": {
                "languages": languages(shared),
                "selectable_languages": languages(selectable),
                "session_auto_supported": self.stt_auto_reset_supported,
            },
        }

    # ── Connection lifecycle ─────────────────────

    def session_min_interruption_words(self, conn_id: str) -> int:
        cfg = self._state(conn_id).runtime_config
        # Recovery needs a transcript to decide on and speech that interrupts.
        if not self.transcribes_speech or not cfg.interrupt_response_enabled:
            return 0
        return self.min_interruption_words if cfg.min_interruption_words is None else cfg.min_interruption_words

    def session_false_interruption_timeout_s(self, conn_id: str) -> float:
        override = self._state(conn_id).runtime_config.false_interruption_timeout_ms
        return (self.false_interruption_timeout_ms if override is None else override) / 1000.0

    def register(self) -> str:
        """Register a new connection and return its session_id."""
        if self.speculative_turns:
            self.speculative_turns.reset()
        state = ConnState(
            runtime_config=RuntimeConfig(
                chat=Chat(self._chat_size),
                session=SessionRequest(
                    type="realtime",
                    instructions=self._default_instructions,
                ),
            )
        )
        state.runtime_config.bind_trace_session(state.session_id)
        self._conns[state.session_id] = state
        self.total_usage.connections += 1
        return state.session_id

    def unregister(self, conn_id: str) -> None:
        self.history.close_session(conn_id)
        st = self._conns.pop(conn_id, None)
        if st is not None:
            # Suppress any in-flight compaction splice so a daemon worker can't
            # mutate a Chat tied to a closed session, and don't make further
            # billable LLM calls on its behalf once the splice is suppressed.
            st.runtime_config.chat.close()
            for input_tokens, output_tokens in st.pending_token_usage.values():
                st.response_usage.input_tokens += input_tokens
                st.response_usage.output_tokens += output_tokens
            self.total_usage += st.response_usage
            self.turn_latency_store.clear_session(conn_id)
            logger.info(
                "Session %s unregistered — cumulative: input_tokens=%d, output_tokens=%d, audio=%.2fs",
                conn_id,
                self.total_usage.input_tokens,
                self.total_usage.output_tokens,
                self.total_usage.audio_duration_s,
            )

    def _state(self, conn_id: str) -> ConnState:
        return self._conns[conn_id]

    def bind_response_latency_tracker(
        self,
        conn_id: str,
        response_key: str,
        *,
        turn_id: str | None = None,
        turn_revision: int | None = None,
        parent_response_key: str | None = None,
        parent_call_id: str | None = None,
        source: Literal["speech", "client", "tool"] = "speech",
        speech_anchor: SpeechLatencyAnchor | None = None,
    ) -> None:
        existing = self.turn_latency_store.get_response(response_key)
        tracker = self.turn_latency_store.get_or_create_response(
            response_key,
            turn_id=turn_id,
            turn_revision=turn_revision,
            session_id=conn_id,
            parent_response_key=parent_response_key,
            parent_call_id=parent_call_id,
        )
        tracker.source = source
        if existing is None:
            log_response_binding(
                session_id=self._state(conn_id).session_id,
                response_key=response_key,
                turn_id=turn_id,
                turn_revision=turn_revision,
                source=source,
            )
        if source == "speech" and speech_anchor is None and turn_id is not None:
            speech_anchor = self._state(conn_id).speech_latency_anchors.get((turn_id, turn_revision))
        tracker.speech_anchor = speech_anchor
        if speech_anchor is not None:
            speech_anchor.requested = True

    # ── Client event parsing ─────────────────────

    @staticmethod
    def _next_event_id() -> str:
        return _generate_id("event")

    def parse_client_event(self, raw: Mapping[str, object]) -> Optional[ClientEvent]:
        raw_type = raw.get("type")
        event_type: Optional[str] = raw_type if isinstance(raw_type, str) else None
        if event_type is None:
            logger.warning("Client event missing 'type' field")
            return None
        model_cls = _EVENT_TYPE_TO_MODEL.get(event_type)
        if model_cls is None:
            logger.warning(f"Unknown client event type: {event_type}")
            return None
        try:
            return model_cls.model_validate(raw)  # type: ignore[return-value]
        except ValidationError as exc:
            log_exception(logger, f"Invalid {event_type} payload", exc)
            return None

    # ── Client event handlers ────────────────────

    def build_session_created(self, conn_id: str) -> SessionCreatedEvent:
        return self.session.build_session_created(conn_id)

    def build_session_updated(self, conn_id: str) -> SessionUpdatedEvent:
        return self.session.build_session_updated(conn_id)

    def handle_session_update(self, conn_id: str, event: SessionUpdateEvent) -> Optional[RealtimeErrorEvent]:
        cfg = self._state(conn_id).runtime_config
        was_manual = cfg.manual_turn_detection
        error = self.session.handle_session_update(conn_id, event)
        if cfg.manual_turn_detection != was_manual:
            # Audio received in one mode is never a turn in the other.
            self.audio.reset_input_buffer(conn_id)
        if error is None:
            # A prefetch captured the previous session configuration.
            self.response.discard_tool_followup_prefetch(conn_id)
            self.response.maybe_start_tool_followup_prefetch(conn_id)
        return error

    def handle_audio_append(self, conn_id: str, event: InputAudioBufferAppendEvent) -> list[bytes]:
        return self.audio.handle_audio_append(conn_id, event)

    def append_pcm(self, conn_id: str, pcm_bytes: bytes, src_rate: int) -> list[bytes]:
        return self.audio.append_pcm(conn_id, pcm_bytes, src_rate)

    def handle_audio_commit(self, conn_id: str) -> tuple[list[bytes], RealtimeErrorEvent | None]:
        return self.audio.handle_audio_commit(conn_id)

    def take_committed_audio(self, conn_id: str) -> CommittedInputAudio:
        return self.audio.take_committed_audio(conn_id)

    def handle_audio_clear(self, conn_id: str) -> InputAudioBufferClearedEvent | RealtimeErrorEvent:
        return self.audio.handle_audio_clear(conn_id)

    def begin_audio_response(
        self,
        conn_id: str,
        response_key: str | None = None,
    ) -> tuple[str, str, list[ServerEvent]]:
        return self.audio.begin_audio_response(conn_id, response_key)

    def begin_audio_output(
        self,
        conn_id: str,
        response_key: str | None = None,
        samples: int = 0,
        pcm: bytes = b"",
    ) -> tuple[str, str, int, list[ServerEvent]]:
        return self.audio.begin_audio_output(conn_id, response_key, samples, pcm)

    def encode_audio_chunk(
        self,
        conn_id: str,
        audio: bytes,
        response_key: str | None = None,
    ) -> list[ServerEvent]:
        return self.audio.encode_audio_chunk(conn_id, audio, response_key)

    def finish_audio_output(
        self,
        conn_id: str,
        response_key: str | None = None,
    ) -> list[ServerEvent]:
        return self.response.finish_audio_output(conn_id, response_key)

    def handle_response_create(self, conn_id: str, event: ResponseCreateEvent) -> ServerEvent | None:
        return self.response.handle_response_create(conn_id, event)

    def handle_conversation_item_truncate(self, conn_id: str, event: ConversationItemTruncateEvent) -> None:
        self.response.handle_conversation_item_truncate(conn_id, event)

    def truncate_unplayed_audio(self, conn_id: str, unplayed_ms: float) -> None:
        self.response.truncate_unplayed_audio(conn_id, unplayed_ms)

    def handle_response_cancel(self, conn_id: str) -> list[ServerEvent]:
        return self.response.handle_response_cancel(conn_id)

    def finish_response(
        self,
        conn_id: str,
        status: _ResponseStatus = "completed",
        reason: _StatusReason | None = None,
        response_key: str | None = None,
    ) -> list[ServerEvent]:
        return self.response.finish_response(conn_id, status, reason, response_key=response_key)

    def close_pending_responses(self, conn_id: str) -> None:
        """Cancel queued responses without losing usage already reported by their LMs."""
        st = self._state(conn_id)
        # Close eligibility before discarding private prefetch work removes
        # its tracker/key. Ordinary prefetch replacement keeps its anchor.
        for response_key in tuple(st.pending_response_keys):
            tracker = self.turn_latency_store.get_response(response_key)
            if tracker is not None and tracker.speech_anchor is not None:
                tracker.speech_anchor.close()
        self.response.discard_tool_followup_prefetch(conn_id)
        for response_key in tuple(st.pending_response_keys):
            self.close_response_key(conn_id, response_key)
        st.generation_done_tool_calls.clear()
        st.completed_tool_response_keys.clear()
        if not st.in_response:
            # A side-channel tool call can be waiting for the first ordered
            # output of an implicit response. Do not let it attach to the next
            # response after that queued generation is cancelled.
            st.next_assistant_output_sequence = 0
            st.pending_early_tool_calls.clear()
        st.response_pending = bool(st.pending_response_keys)

    def close_response_key(self, conn_id: str, response_key: str | None) -> None:
        """Close a response, preserving usage and discarding unfinished timings."""
        st = self._state(conn_id)
        if response_key is not None:
            input_tokens, output_tokens = st.pending_token_usage.pop(response_key, (0, 0))
            self.total_usage.input_tokens += input_tokens
            self.total_usage.output_tokens += output_tokens
            self.turn_latency_store.discard_response(response_key, session_id=conn_id)
        self.history.close(conn_id, response_key)
        st.close_response_key(response_key)

    def handle_conversation_item_create(self, conn_id: str, event: ConversationItemCreateEvent) -> list[ServerEvent]:
        if self._state(conn_id).tool_followup_prefetch_request is not None:
            # Any item after the final tool output changes the context captured
            # by the speculative request. The eventual response.create must
            # generate from the updated conversation instead.
            self.response.discard_tool_followup_prefetch(conn_id)
        events = self.conversation.handle_conversation_item_create(conn_id, event)
        self.response.maybe_start_tool_followup_prefetch(conn_id)
        return events

    def handle_conversation_item_delete(self, conn_id: str, event: ConversationItemDeleteEvent) -> list[ServerEvent]:
        # Hidden follow-up work captured the old history; it cannot be reused.
        self.response.discard_tool_followup_prefetch(conn_id)
        return self.conversation.handle_conversation_item_delete(conn_id, event)

    def handle_conversation_item_retrieve(
        self, conn_id: str, event: ConversationItemRetrieveEvent
    ) -> list[ServerEvent]:
        return self.conversation.handle_conversation_item_retrieve(conn_id, event)

    def dispatch_pipeline_event(self, conn_id: str, event: PipelineEvent) -> list[ServerEvent]:
        """Route an internal pipeline event to the appropriate handler."""
        events = self._route_pipeline_event(conn_id, event)
        if isinstance(event, (TranscriptionCompletedEvent, TranscriptionFailedEvent, AudioInputCompletedEvent)):
            # Also when the event was dropped, for example because the client
            # deleted the item: nothing more will come for that turn.
            self.audio.settle_input_commit(conn_id, event.turn_id, event.turn_revision)
        return events

    def _route_pipeline_event(self, conn_id: str, event: PipelineEvent) -> list[ServerEvent]:
        # Provider-reported usage is billable accounting, not client-visible
        # assistant output. Cancellation must not make it stale.
        if isinstance(event, TokenUsageEvent):
            return self._on_token_usage(conn_id, event)

        if isinstance(event, (AssistantOutputEvent, AssistantToolCallReadyEvent)):
            # A TTS failure can overtake assistant content that the LLM already
            # queued for the same response. Do not publish text or tools after
            # that response has been marked failed.
            st = self._state(conn_id)
            event_response_key = event.response_key
            failed_response_owns_event = st.response_failed and (
                event_response_key is None or event_response_key == st.current_response_key
            )
            if failed_response_owns_event:
                logger.info("Ignoring %s after response failure", event.type)
                return []

        if isinstance(event, _TURN_INPUT_EVENTS) and event.turn_id in self._state(conn_id).deleted_input_turn_ids:
            self.turn_latency_store.discard_pending_turn(event.turn_id, event.turn_revision)
            return []

        if self._is_stale_turn_event(event):
            history = getattr(event, "history", None)
            if history is not None:
                history.resolve()
            if isinstance(event, (TranscriptionCompletedEvent, TranscriptionFailedEvent)):
                self.turn_latency_store.discard_pending_turn(event.turn_id, event.turn_revision)
            logger.info(
                "Ignoring stale %s for turn=%s rev=%s",
                event.type,
                getattr(event, "turn_id", None),
                getattr(event, "turn_revision", None),
            )
            return []

        try:
            self.history.stage(conn_id, event)
            if isinstance(event, AssistantOutputEvent):
                return self.response.on_assistant_output(conn_id, event)
            if isinstance(event, AssistantResponseDoneEvent):
                return self.response.on_assistant_response_done(conn_id, event)
            handler = self._pipeline_dispatch.get(type(event))
            if handler is None:
                logger.debug("Unhandled pipeline event type: %s", type(event).__name__)
                return []
            return handler(conn_id, event)
        except HistoryCommitError as exc:
            log_exception(logger, "History acceptance failed", exc)
            return self._on_response_failed(
                conn_id,
                ResponseFailedEvent(
                    response_key=getattr(event, "response_key", None),
                    turn_id=getattr(event, "turn_id", None),
                    turn_revision=getattr(event, "turn_revision", None),
                    message=str(exc),
                ),
            )

    def is_turn_output_held(self, event: object) -> bool:
        """Whether assistant output must wait for its speculative turn to settle.

        The send loop keeps a held event queued and retries it, so checking
        resumed speech and the reopen grace never blocks the event loop.
        """
        if self.speculative_turns is None or not isinstance(event, _TURN_OUTPUT_EVENTS):
            return False
        decision = self.speculative_turns.gate(event.turn_id, event.turn_revision)
        return decision.action is TurnGateAction.HOLD

    def _is_stale_turn_event(self, event: PipelineEvent) -> bool:
        if self.speculative_turns is None or not isinstance(event, (*_TURN_INPUT_EVENTS, *_TURN_OUTPUT_EVENTS)):
            return False
        return not self.speculative_turns.is_latest(
            getattr(event, "turn_id", None),
            getattr(event, "turn_revision", None),
        )

    def response_input_turn(self, conn_id: str, *, origin_call_ids: set[str] | None = None) -> InputTurnReference:
        return self._response_input(conn_id, origin_call_ids=origin_call_ids)[0]

    def response_latency_context(
        self, conn_id: str, *, origin_call_ids: set[str] | None = None
    ) -> tuple[InputTurnReference, Literal["speech", "client", "tool"], SpeechLatencyAnchor | None]:
        reference, continuation = self._response_input(conn_id, origin_call_ids=origin_call_ids)
        if origin_call_ids is not None:
            # A rebuilt prefetch still has the original generation ownership,
            # but a user item supplied after those calls supersedes its timing.
            for item in reversed(self._state(conn_id).runtime_config.chat.copy().buffer):
                if isinstance(item, RealtimeConversationItemFunctionCall):
                    if item.call_id in origin_call_ids:
                        break
                elif isinstance(item, RealtimeConversationItemUserMessage):
                    if self._state(conn_id).input_turn_by_item_id.get(item.id or "") != reference:
                        return (reference[0], reference[1], None), "client", None
                    break
        anchor = (
            self._state(conn_id).speech_latency_anchors.get((reference[0], reference[1]))
            if reference[0] is not None and (not continuation or reference[2] is not None)
            else None
        )
        if anchor is not None and anchor.available and (continuation or not anchor.requested):
            return reference, "tool" if continuation else "speech", anchor
        # Identity still follows input for speculative gates; only the timing
        # anchor is ineligible. A previous answer is not fresh speech input.
        return (reference[0], reference[1], None), "tool" if continuation else "client", None

    def _response_input(
        self, conn_id: str, *, origin_call_ids: set[str] | None = None
    ) -> tuple[InputTurnReference, bool]:
        """Resolve generation ownership from supplied conversation input.

        A listening cursor is not input to generation. Tool continuations keep
        their call's ownership unless a user message follows the call, or a
        newer turn closes without one; an unassociated origin stays untagged.
        Unknown client input must not inherit an older speech association.
        """
        st = self._state(conn_id)
        reference: InputTurnReference = (None, None, None)
        continuation = origin_call_ids is not None
        if origin_call_ids is not None:
            references = {st.input_turn_by_call_id.get(call_id, (None, None, None)) for call_id in origin_call_ids}
            if len(references) == 1:
                reference = references.pop()
        else:
            tool_reference: InputTurnReference | None = None
            unconsumed_tool_output = False
            for item in reversed(st.runtime_config.chat.copy().buffer):
                if isinstance(item, RealtimeConversationItemFunctionCallOutput):
                    unconsumed_tool_output |= item.call_id not in st.answered_tool_call_ids
                    if tool_reference is None:
                        tool_reference = st.input_turn_by_call_id.get(item.call_id, (None, None, None))
                    continue
                if isinstance(item, RealtimeConversationItemUserMessage):
                    # A message that follows the tool call is input this
                    # response answers too, so it takes that message's turn.
                    reference = st.input_turn_by_item_id.get(item.id or "", (None, None, None))
                    break
                if isinstance(item, RealtimeConversationItemFunctionCall) and tool_reference is not None:
                    reference = tool_reference
                    continuation = unconsumed_tool_output
                    break
            else:
                if tool_reference is not None:
                    reference = tool_reference
                    continuation = unconsumed_tool_output
        turns = self.speculative_turns
        if turns is None or reference[0] is None:
            return reference, continuation
        # Once a newer turn has closed (for example after an empty or failed
        # transcript), no speech is waiting on this response, so it moves to
        # that turn instead of being dropped as stale with its origin. Read
        # the turn before the phase: speech that starts in between shows as
        # LISTENING.
        current = turns.current_turn()
        if current == reference[:2] or turns.phase != TurnPhase.CLOSED:
            return reference, continuation
        return (current[0], current[1], None), continuation

    def record_input_turn(
        self, conn_id: str, item_id: str, turn_id: str | None, revision: int | None, stopped_at_s: float | None
    ) -> None:
        """Attach the supplied revision to its chat item; never advance lifecycle."""
        st = self._state(conn_id)
        retained_ids = {item.id for item in st.runtime_config.chat.copy().buffer}
        st.input_turn_by_item_id = {
            key: value for key, value in st.input_turn_by_item_id.items() if key in retained_ids
        }
        st.input_turn_by_item_id[item_id] = (turn_id, revision, stopped_at_s)
        if turn_id is not None:
            st.speech_latency_anchors.setdefault((turn_id, revision), SpeechLatencyAnchor())
            while len(st.speech_latency_anchors) > 128:
                st.speech_latency_anchors.pop(next(iter(st.speech_latency_anchors)))

    def _input_turn_accounting(self, conn_id: str, turn_id: str | None) -> InputTurnAccounting | None:
        if turn_id is None:
            return None
        records = self._state(conn_id).input_turn_accounting
        if turn_id not in records:
            # A new input turn cannot revise the preceding turn's chat entry.
            records.clear()
            records[turn_id] = InputTurnAccounting()
        return records[turn_id]

    # ── STT → LM bridge ────────────────────────────

    def _on_transcription_completed(self, conn_id: str, event: TranscriptionCompletedEvent) -> list[ServerEvent]:
        """Handle a final STT transcription: emit protocol event, append to chat, trigger LM."""
        st = self._state(conn_id)
        protocol_item_id = self.audio._input_item_id(conn_id, event.turn_id, event.turn_revision)
        completed_events = self.conversation.on_transcription_completed(conn_id, event)
        if not completed_events:
            self.turn_latency_store.discard_pending_turn(event.turn_id, event.turn_revision)
            return []
        input_duration_s = cast(UsageTranscriptTextUsageDuration, completed_events[0].usage).seconds
        self.response.discard_tool_followup_prefetch(conn_id)
        st.generation_done_tool_calls.clear()
        st.completed_tool_response_keys.clear()
        accounting = self._input_turn_accounting(conn_id, event.turn_id)
        if accounting is not None:
            st.response_usage.audio_duration_s -= accounting.audio_duration_s
            accounting.audio_duration_s = input_duration_s
            accounting.speech_stopped_at_s = event.speech_stopped_at_s

        cfg = st.runtime_config
        # A turn that only interrupted a reply and had too few words is
        # published to the client, but neither enters the chat nor is answered.
        # ``note_interrupting_event`` decided that before this event was dispatched.
        dismissed = (
            st.suspended is not None
            and st.suspended.dismissed
            and event.turn_id is not None
            and st.suspended.turn_id == event.turn_id
        )
        transcript = "" if dismissed else event.transcript
        # A reopened turn keeps its item, so a later revision can undo this.
        if dismissed:
            st.dismissed_input_item_ids.add(completed_events[0].item_id)
        else:
            st.dismissed_input_item_ids.discard(completed_events[0].item_id)
        if transcript and event.speaker_attribution is not None:
            transcript = event.speaker_attribution.for_llm(transcript)
        user_item_id = accounting.user_item_id if accounting is not None else None
        user_message = make_user_message(transcript)
        if protocol_item_id is not None:
            user_message.id = protocol_item_id
        if transcript:
            if accounting is not None and user_item_id:
                replaced = cfg.chat.replace_user_message_text(user_item_id, transcript)
                if not replaced:
                    item = cfg.chat.add_item(user_message)
                    accounting.user_item_id = item.id
            else:
                item = cfg.chat.add_item(user_message)
                if accounting is not None:
                    accounting.user_item_id = item.id
            supplied_item_id = accounting.user_item_id if accounting is not None else item.id
            if supplied_item_id is not None:
                self.record_input_turn(
                    conn_id, supplied_item_id, event.turn_id, event.turn_revision, event.speech_stopped_at_s
                )
        elif accounting is not None and user_item_id:
            cfg.chat.remove_user_message(user_item_id)
            accounting.user_item_id = None

        queue = self.text_prompt_queue
        if queue and transcript and cfg.create_response_enabled:
            request = GenerateResponseRequest(
                runtime_config=cfg,
                language_code=event.language_code,
                turn_id=event.turn_id,
                turn_revision=event.turn_revision,
                speech_stopped_at_s=event.speech_stopped_at_s,
            )
            self.bind_response_latency_tracker(
                conn_id,
                request.response_key,
                turn_id=event.turn_id,
                turn_revision=event.turn_revision,
            )
            st.mark_response_pending(request.response_key)
            st.last_input_language_code = event.language_code
            queue.put(request)
        else:
            self.turn_latency_store.discard_pending_turn(event.turn_id, event.turn_revision)

        # The chat now holds this revision's text, but the client only learns
        # about the user item once the turn is committed. A revision superseded
        # before then is replaced in the chat and discarded here.
        self.audio.hold_input_terminal(
            conn_id,
            completed_events[0].item_id,
            event.turn_id,
            event.turn_revision,
            terminal=completed_events[0],
        )
        return self.audio.resolve_input_terminals(conn_id)

    def _on_transcription_failed(self, conn_id: str, event: TranscriptionFailedEvent) -> list[ServerEvent]:
        """Surface a final STT failure without creating conversation or LLM work."""
        self.turn_latency_store.discard_pending_turn(event.turn_id, event.turn_revision)
        st = self._state(conn_id)
        current_input_item_id = st.current_input_item_id
        failed_events = self.conversation.on_transcription_failed(conn_id, event)
        if not failed_events:
            return []
        owns_current_input = failed_events[0].item_id == current_input_item_id
        if owns_current_input and self.should_listen is not None:
            self.should_listen.set()
        accounting = st.input_turn_accounting.get(event.turn_id) if event.turn_id is not None else None
        if accounting is not None:
            if accounting.user_item_id is not None:
                st.runtime_config.chat.remove_user_message(accounting.user_item_id)
                accounting.user_item_id = None
            st.response_usage.audio_duration_s -= accounting.audio_duration_s
            accounting.audio_duration_s = 0.0
        self.audio.hold_input_terminal(
            conn_id,
            failed_events[0].item_id,
            event.turn_id,
            event.turn_revision,
            terminal=failed_events[0],
        )
        return self.audio.resolve_input_terminals(conn_id)

    def _on_audio_input_completed(self, conn_id: str, event: AudioInputCompletedEvent) -> list[ServerEvent]:
        """Record final input audio and queue its realtime LM request."""
        st = self._state(conn_id)
        protocol_item_id = self.audio._input_item_id(conn_id, event.turn_id, event.turn_revision)
        self.audio.release_input_item_state(conn_id, event.turn_id, event.turn_revision)
        self.response.discard_tool_followup_prefetch(conn_id)
        st.generation_done_tool_calls.clear()
        st.completed_tool_response_keys.clear()
        accounting = self._input_turn_accounting(conn_id, event.turn_id)
        if accounting is not None:
            st.response_usage.audio_duration_s -= accounting.audio_duration_s
            accounting.audio_duration_s = event.audio_duration_s
            accounting.speech_stopped_at_s = event.speech_stopped_at_s

        st.input_audio_duration_s = event.audio_duration_s
        st.response_usage.audio_duration_s += event.audio_duration_s

        if not st.runtime_config.create_response_enabled:
            # Retain speech independently of generation so response.create can
            # answer it later, including multiple turns before a request.
            item = make_user_audio_message(audio_to_wav_base64(event.audio, event.audio_sample_rate))
            if accounting is not None and accounting.user_item_id is not None:
                st.runtime_config.chat.remove_user_message(accounting.user_item_id)
                item.id = accounting.user_item_id
            if protocol_item_id is not None:
                item.id = protocol_item_id
            retained_item = st.runtime_config.chat.add_item(item)
            if accounting is not None:
                accounting.user_item_id = retained_item.id
            if retained_item.id is not None:
                self.record_input_turn(
                    conn_id, retained_item.id, event.turn_id, event.turn_revision, event.speech_stopped_at_s
                )
            self.turn_latency_store.discard_pending_turn(event.turn_id, event.turn_revision)
            return self.audio.resolve_input_terminals(conn_id)

        queue = self.text_prompt_queue
        if queue:
            input_item_id = protocol_item_id or _generate_id("msg")
            self.record_input_turn(
                conn_id, input_item_id, event.turn_id, event.turn_revision, event.speech_stopped_at_s
            )
            request = GenerateResponseRequest(
                runtime_config=st.runtime_config,
                input_item_id=input_item_id,
                audio=event.audio,
                audio_sample_rate=event.audio_sample_rate,
                turn_id=event.turn_id,
                turn_revision=event.turn_revision,
                speech_stopped_at_s=event.speech_stopped_at_s,
            )
            self.bind_response_latency_tracker(
                conn_id,
                request.response_key,
                turn_id=event.turn_id,
                turn_revision=event.turn_revision,
            )
            st.mark_response_pending(request.response_key)
            queue.put(request)
        return self.audio.resolve_input_terminals(conn_id)

    # ── Metrics ────────────────────────────────────

    def _on_token_usage(self, conn_id: str, event: TokenUsageEvent) -> list[ServerEvent]:
        """Accumulate usage only on the response identified by the event."""
        st = self._state(conn_id)
        if event.response_key is not None and event.response_key in st.closed_response_keys:
            self.total_usage.input_tokens += event.input_tokens
            self.total_usage.output_tokens += event.output_tokens
            return []
        if event.response_key is not None and not (
            st.in_response and st.current_response_key in (None, event.response_key)
        ):
            pending_input, pending_output = st.pending_token_usage.get(event.response_key, (0, 0))
            st.pending_token_usage[event.response_key] = (
                pending_input + event.input_tokens,
                pending_output + event.output_tokens,
            )
            return []
        st.response_usage.input_tokens += event.input_tokens
        st.response_usage.output_tokens += event.output_tokens
        logger.info(
            "Token usage (response): input=%d, output=%d",
            st.response_usage.input_tokens,
            st.response_usage.output_tokens,
        )
        return []

    def _apply_pending_token_usage(self, conn_id: str, response_key: str | None) -> None:
        """Attach usage queued before an implicit response became visible."""
        if response_key is None:
            return
        st = self._state(conn_id)
        input_tokens, output_tokens = st.pending_token_usage.pop(response_key, (0, 0))
        if not (input_tokens or output_tokens):
            return
        st.response_usage.input_tokens += input_tokens
        st.response_usage.output_tokens += output_tokens
        logger.info(
            "Token usage (response): input=%d, output=%d",
            st.response_usage.input_tokens,
            st.response_usage.output_tokens,
        )

    def _on_response_failed(self, conn_id: str, event: ResponseFailedEvent) -> list[ServerEvent]:
        """Surface a generation failure and defer terminal output to the audio sentinel.

        Emitted when generation failed (e.g. invalid out-of-band input, or the
        provider rejecting an empty context). A top-level ``error`` event carries
        the human-readable reason — ``response.done.status_details.error`` only
        has code/type, no message. The matching audio terminal closes the response
        after any already-queued partial audio has drained.

        Keyed failures may arrive after a preceding response clears the
        connection-global pending flag. They still announce and fail their own
        response; stale generations are discarded by the router. Unkeyed late
        failures remain gated on active/pending state for compatibility.
        """
        logger.info("Response failed: %s", transcript_for_log(event.message))
        st = self._state(conn_id)
        if event.response_key is None and not (st.in_response or st.response_pending):
            return []
        if (
            st.in_response
            and event.response_key is not None
            and st.current_response_key not in (None, event.response_key)
        ):
            return []
        events: list[ServerEvent] = []
        if not st.in_response:
            _, _, created_events = self.audio.begin_audio_response(conn_id, event.response_key)
            events.extend(created_events)
        elif st.current_response_key is None:
            self.response._ensure_response(conn_id, event.response_key)
        if st.response_failed:
            return events
        if event.response_key is not None:
            self.history.reject(conn_id, event.response_key)
        st.response_failed = True
        st.response_error_type = "response_failed"
        events.extend(self.response.finish_audio_output(conn_id, event.response_key))
        events.append(self.make_error(event.message, "response_failed"))
        return events

    def get_usage(self) -> dict[str, Any]:
        """Return cumulative usage metrics across all completed responses."""
        data = self.total_usage.model_dump()
        data["total_tokens"] = data["input_tokens"] + data["output_tokens"]
        data["total_errors"] = self.total_usage.total_errors
        return data

    # ── Error ───────────────────────────────────

    def make_error(self, message: str, _type: str) -> RealtimeErrorEvent:
        self.total_usage.record_error(_type)
        return build_error_event(message, _type)


def build_error_event(message: str, error_type: str) -> RealtimeErrorEvent:
    """Construct a RealtimeErrorEvent without touching any service-instance state.

    Used by the websocket route handler on pool rejection, where no unit's
    service should be charged with the error in its usage metrics.
    """
    return RealtimeErrorEvent(
        type="error",
        error=RealtimeError(message=message, type=error_type),
        event_id=_generate_id("event"),
    )
