from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sized
from queue import Empty
from threading import Lock, Thread
from time import perf_counter
from typing import Any, Literal, Optional, Protocol, runtime_checkable
from zoneinfo import ZoneInfo

import torch
from jinja2 import TemplateError
from nltk import sent_tokenize
from openai.types.realtime.realtime_conversation_item_assistant_message import (
    RealtimeConversationItemAssistantMessage,
)
from openai.types.realtime.realtime_conversation_item_function_call import (
    RealtimeConversationItemFunctionCall,
)
from openai.types.realtime.realtime_response_create_params import RealtimeResponseCreateParams
from openai.types.responses import ResponseFunctionToolCall
from pydantic import BaseModel, ConfigDict, Field
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    Pipeline,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
    pipeline,
)

from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
from speech_to_speech.baseHandler import BaseHandler
from speech_to_speech.LLM.chat import (
    Chat,
    ChatItemError,
    build_active_chat,
    make_assistant_message,
)
from speech_to_speech.LLM.compaction_prompt import CompactGenerateFn, build_compactor
from speech_to_speech.LLM.text_prompt import build_text_system_prompt
from speech_to_speech.LLM.tool_call.function_call import (
    JSON_TOOL_CALL_END,
    JSON_TOOL_CALL_ENTER,
    extract_function_calls_from_text,
    find_json_tool_call_end,
    parse_json_tool_call_block,
)
from speech_to_speech.LLM.tool_call.function_tool import FunctionTool
from speech_to_speech.LLM.tool_call.tool_prompt import END_CODE, ENTER_CODE, build_block_regex, build_tool_system_prompt
from speech_to_speech.LLM.utils import (
    current_date_for_prompt,
    image_url_to_pil,
    language_name_for_prompt,
    prompt_timezone,
    remove_markdown,
    remove_unspeechable,
    resolve_auto_language,
    sent_tokenize_preserving_markdown_code,
)
from speech_to_speech.LLM.voice_prompt import build_voice_system_prompt
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.handler_types import LLMIn, LLMOut
from speech_to_speech.pipeline.history import ResponseHistory
from speech_to_speech.pipeline.messages import (
    AssistantOutputPart,
    AssistantTextPart,
    AssistantToolCallPart,
    EndOfResponse,
    GenerateResponseRequest,
    LLMResponseChunk,
    ResponsePrefetchTransaction,
    TokenUsage,
)
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker, TurnGateAction
from speech_to_speech.pipeline.transcript_logging import log_exception, transcript_for_log
from speech_to_speech.pipeline.turn_latency import active_turn_latency_tracker, bind_active_turn_latency_tracker
from speech_to_speech.utils.mlx_lock import MLXLockContext, suspend_mlx_lock
from speech_to_speech.utils.utils import TORCH_DEVICES, is_out_of_band, resolve_device, response_wants_audio

try:
    import mlx.core as mx
    from mlx_lm import generate as mlx_generate
    from mlx_lm import load as mlx_load
    from mlx_lm import stream_generate as mlx_stream_generate
    from mlx_lm.generate import generation_stream as mlx_lm_stream

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

try:
    from mlx_vlm import load as mlx_vlm_load
    from mlx_vlm import stream_generate as mlx_vlm_stream_generate
    from mlx_vlm.generate import generation_stream as mlx_vlm_stream

    HAS_MLX_VLM = True
except ImportError:
    HAS_MLX_VLM = False

logger = logging.getLogger(__name__)

# OpenAI's Realtime API lets a response start from system instructions alone,
# as when the agent greets first or checks in on a caller who has not spoken.
# Some chat templates reject that conversation: Qwen3.5's needs a user message,
# Mistral's an assistant turn to follow one.
_PLACEHOLDER_USER_TURN = "..."
# Must match the role Chat.to_transformers_chat() emits for user messages
# (TransformersUserMessage hardcodes "user"), not the configurable --user_role:
# checking the latter would miss real turns and backfill on every call.
_SERIALIZED_USER_ROLE = "user"


def _ensure_user_turn(messages: list[dict[str, Any]], template: Any) -> list[dict[str, Any]]:
    """Add a placeholder user turn only when *template* rejects *messages* without one.

    Most templates render a conversation without a user turn, and a needless
    placeholder degrades their replies, so it is added only on rejection. It
    goes right after the system messages, where roles still alternate.
    """
    if any(m.get("role") == _SERIALIZED_USER_ROLE for m in messages):
        return messages
    try:
        template.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return messages
    except TemplateError:
        pass
    first_turn = next((i for i, m in enumerate(messages) if m.get("role") != "system"), len(messages))
    placeholder = {"role": _SERIALIZED_USER_ROLE, "content": _PLACEHOLDER_USER_TURN}
    return [*messages[:first_turn], placeholder, *messages[first_turn:]]


def _add_chat_eos(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> None:
    """Keep model stop tokens and also stop at the tokenizer's chat boundary."""
    # Qwen3.5-4B and -9B end chat turns with <|im_end|>, but their model configs
    # only stop on <|endoftext|>, so generation can continue into the user's next turn.
    chat_eos = tokenizer.eos_token_id
    if chat_eos is None:
        return
    eos = model.generation_config.eos_token_id
    if eos is None:
        model.generation_config.eos_token_id = chat_eos
    elif isinstance(eos, int):
        if eos != chat_eos:
            model.generation_config.eos_token_id = [eos, chat_eos]
    elif chat_eos not in eos:
        model.generation_config.eos_token_id = [*eos, chat_eos]


@runtime_checkable
class _Tokenizer(Protocol):
    """Minimal interface the base class needs from any tokenizer."""

    def encode(self, text: str, /, **kwargs: Any) -> list[int] | Sized: ...


@runtime_checkable
class _Processor(Protocol):
    """Minimal interface the VLM handler needs from any processor."""

    tokenizer: _Tokenizer

    def apply_chat_template(self, conversation: Any, /, **kwargs: Any) -> Any: ...
    def __call__(self, **kwargs: Any) -> Any: ...


class _CancelCriteria(StoppingCriteria):
    """Stopping criteria that can be signalled externally to abort generation."""

    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def reset(self) -> None:
        self._cancelled = False

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
        return self._cancelled


class _GenerationWorker:
    """A Transformers generation thread and the error it raised, if any."""

    def __init__(self, streamer: TextIteratorStreamer) -> None:
        self.streamer = streamer
        self.thread: Thread | None = None
        self.error: Exception | None = None


class StreamContext(BaseModel):
    """Mutable accumulator passed through ``_stream_tokens`` so the caller
    can read back generation state after the iterator is exhausted."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    stream_exhausted: bool = False
    cancelled: bool = False
    stopped: bool = False
    raw_generated_text: str = ""
    llm_start_s: float | None = None
    generated_text: str = ""
    printable_text: str = ""
    tools: list[ResponseFunctionToolCall] = Field(default_factory=list)
    function_tools: list[FunctionTool] = Field(default_factory=list)
    block_regex: Optional[str] = None
    enter_code: Optional[str] = None
    end_code: Optional[str] = None
    input_tokens: int = 0
    sentence_batch: list[str] = Field(default_factory=list)
    turn_id: str | None = None
    turn_revision: int | None = None
    speech_stopped_at_s: float | None = None
    cancel_generation: int | None = None
    output_parts: list[AssistantOutputPart] = Field(default_factory=list)
    prefetch_transaction: ResponsePrefetchTransaction | None = None

    @property
    def interrupted(self) -> bool:
        """True when generation ended early for any reason."""
        return self.cancelled or self.stopped


class BaseLanguageModelHandler(BaseHandler[LLMIn, LLMOut], ABC):
    """Abstract base for text-only and vision language model handlers.

    Holds shared pipeline logic (streaming, tool extraction, chat management)
    and delegates model-specific behaviour to two abstract hooks:
    ``_load_model`` and ``_generate``.
    """

    _cancel_criteria: _CancelCriteria
    _mlx_generation_stream: mx.Stream | mx.ThreadLocalStream | None = None
    streamer: Iterable[str]
    tokenizer: _Tokenizer
    current_date: bool = False
    current_date_tz: ZoneInfo | None = None

    def setup(
        self,
        model_name: str = "Qwen/Qwen3.5-4B",
        device: str = "auto",
        torch_dtype: str = "float16",
        gen_kwargs: dict[str, Any] = {},
        user_role: str = "user",
        cancel_scope: CancelScope | None = None,
        speculative_turns: SpeculativeTurnTracker | None = None,
        backend: Literal["transformers", "mlx"] = "transformers",
        enable_thinking: bool = False,
        stream_batch_sentences: int = 3,
        enable_lang_prompt: bool = False,
        compact_history: bool = False,
        current_date: bool = False,
        timezone: Optional[str] = None,
        **_kwargs: Any,
    ) -> None:
        if backend == "transformers":
            device = resolve_device(device, TORCH_DEVICES, "Transformers LLM")
        self.backend = backend
        self.cancel_scope = cancel_scope
        self.speculative_turns = speculative_turns
        self.device = device
        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.stream_batch_sentences = max(1, stream_batch_sentences)
        self.enable_lang_prompt = enable_lang_prompt
        self.current_date = current_date
        self.current_date_tz = prompt_timezone(timezone)

        self._load_model(model_name, device, torch_dtype, gen_kwargs)

        self.user_role = user_role
        # A response and background compaction share this handler's model and
        # tokenizer. Keep them separate even while a gate releases the GPU.
        self._generation_lock = Lock()
        self.compactor = build_compactor(self._build_compaction_generate_fn()) if compact_history else None

    def _turn_is_latest(self, turn_id: str | None, turn_revision: int | None) -> bool:
        return self.speculative_turns is None or self.speculative_turns.is_latest(turn_id, turn_revision)

    def _turn_output_allowed(
        self, turn_id: str | None, turn_revision: int | None, *, hold_for_grace: bool = True
    ) -> bool:
        tracker = self.speculative_turns
        if tracker is None:
            return True
        if self._mlx_generation_stream is None:
            return tracker.wait_for_gate(turn_id, turn_revision, hold_for_grace=hold_for_grace)
        while True:
            decision = tracker.gate(turn_id, turn_revision, hold_for_grace=hold_for_grace)
            if decision.action is not TurnGateAction.HOLD:
                return decision.action is TurnGateAction.ACCEPT
            with suspend_mlx_lock(self._mlx_generation_stream):
                if not tracker.wait_for_gate(turn_id, turn_revision, hold_for_grace=hold_for_grace):
                    return False
            # The revision may have changed while reacquiring the MLX lock.

    @abstractmethod
    def _load_model(
        self,
        model_name: str,
        device: str,
        torch_dtype: str,
        gen_kwargs: dict[str, Any],
    ) -> None:
        """Load the model, tokenizer, and any backend-specific resources."""

    def _build_compaction_generate_fn(self) -> CompactGenerateFn:
        """Return a ``(system, user) -> text`` callable for compaction.

        Subclasses must override this when ``compact_history=True`` is used.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement _build_compaction_generate_fn. "
            "Override it or pass compact_history=False."
        )

    @abstractmethod
    def _generate(
        self,
        chat: Chat,
        language_code: Optional[str],
        gen: int | None,
        ctx: StreamContext,
        runtime_config: RuntimeConfig | None = None,
        response: RealtimeResponseCreateParams | None = None,
    ) -> Iterator[LLMResponseChunk]:
        """Run model generation, stream sentence chunks, set ``ctx.input_tokens``."""

    # ------------------------------------------------------------------
    # Generation lifecycle helpers
    # ------------------------------------------------------------------

    def _finish_mlx_generation(self, token_iter: Any) -> None:
        """Close the MLX generator to release resources immediately."""
        # The generating thread owns the stream, including cleanup on discard.
        token_iter.close()
        try:
            mx.clear_cache()
        except Exception:
            pass

    def _start_transformers_generation(
        self, streamer: TextIteratorStreamer, generate: Callable[[], object]
    ) -> _GenerationWorker:
        """Run *generate* on a thread under the Transformers lock.

        ``generate()`` feeds *streamer*, which only ends when generation finishes. If it
        raises, the streamer would never end and the reader would wait forever, so the
        error is stored and the streamer is ended here.
        """
        lock = self._generation_lock
        tracker = active_turn_latency_tracker()
        worker = _GenerationWorker(streamer)

        def run() -> None:
            try:
                with lock:
                    if tracker is not None:
                        tracker.start_llm()
                    generate()
            except Exception as exc:
                worker.error = exc
                # Discard unfinalized cached tokens before ending the streamer so a
                # failed turn neither decodes broken tokens nor emits a tail.
                streamer.token_cache = []
                streamer.print_len = 0
                try:
                    streamer.end()
                except Exception:
                    # Fallback if a streamer still raises inside end(); reset its
                    # state and queue the stop marker directly so the reader wakes up.
                    streamer.token_cache = []
                    streamer.print_len = 0
                    streamer.next_tokens_are_prompt = True
                    streamer.on_finalized_text("", stream_end=True)

        worker.thread = Thread(target=run)
        worker.thread.start()
        return worker

    def _finish_transformers_generation(self, worker: _GenerationWorker, ctx: StreamContext) -> None:
        """Stop generation, drain unfinished output, join the thread, and surface its error."""
        self._cancel_criteria.cancel()
        # TextIteratorStreamer consumes its end marker once; reading again waits
        # for its queue timeout even though generation has already finished.
        if not ctx.stream_exhausted:
            try:
                for _ in worker.streamer:
                    pass
            except Empty:
                pass
        if worker.thread is not None:
            worker.thread.join(timeout=5.0)
        if worker.error is None:
            return
        # A failure after generation already ended the streamer queues a second end
        # marker that nobody reads. Remove it, or the next turn would stop on it.
        try:
            while True:
                worker.streamer.text_queue.get_nowait()
        except Empty:
            pass
        if ctx.interrupted:
            # The response is ending anyway, so the error is only logged.
            log_exception(logger, "Transformers generation failed after the response was interrupted", worker.error)
            return
        raise RuntimeError(f"Transformers generation failed: {worker.error}") from worker.error

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _apply_instructions(
        self,
        chat: Chat,
        instructions: Optional[str],
        raw_tools: list[Any] | None,
        tool_choice: Optional[str],
        ctx: StreamContext | None = None,
        wants_audio: bool = True,
        *,
        language_name: str | None = None,
        current_date: str | None = None,
    ) -> None:
        raw_tools = raw_tools or []

        function_tools = [FunctionTool(**t.model_dump()) for t in raw_tools if t.type == "function"]
        if not instructions and not language_name and not function_tools and not current_date:
            return

        build_system_prompt = build_voice_system_prompt if wants_audio else build_text_system_prompt

        if function_tools and tool_choice != "none":
            tool_section = build_tool_system_prompt(function_tools, text_only=not wants_audio)
            full_instructions = build_system_prompt(
                instructions or "",
                tool_section=tool_section,
                language_name=language_name,
                current_date=current_date,
            )
            block_regex = build_block_regex()
            enter_code = ENTER_CODE
            end_code = END_CODE
        elif function_tools:
            # tool_choice="none": tools exist but this response must not call them.
            # Models that saw earlier tool calls may still emit one; keep detecting
            # tool blocks so they are stripped from speech, but expose no tools so
            # nothing gets executed.
            full_instructions = build_system_prompt(
                instructions or "", language_name=language_name, current_date=current_date
            )
            block_regex = build_block_regex()
            enter_code = ENTER_CODE
            end_code = END_CODE
            function_tools = []
        else:
            full_instructions = build_system_prompt(
                instructions or "", language_name=language_name, current_date=current_date
            )
            block_regex = None
            enter_code = None
            end_code = None

        chat.prepend_instructions(full_instructions)

        if ctx is not None:
            ctx.function_tools = function_tools
            ctx.block_regex = block_regex
            ctx.enter_code = enter_code
            ctx.end_code = end_code

    def _process_printable_text(
        self,
        printable_text: str,
        language_code: Optional[str],
        tools: list[ResponseFunctionToolCall],
        ctx: StreamContext,
        runtime_config: RuntimeConfig | None = None,
        response: RealtimeResponseCreateParams | None = None,
    ) -> tuple[list[LLMResponseChunk], list[ResponseFunctionToolCall], str]:
        """Extract complete code blocks and return complete sentences to yield.

        Returns ``(chunks_to_yield, updated_tools, remaining_printable_text)``.
        Each element in *chunks_to_yield* is an :class:`LLMResponseChunk`
        ready to be yielded to the downstream pipeline.

        Sentences are accumulated in ``ctx.sentence_batch`` and only yielded
        when the batch reaches ``self.stream_batch_sentences``.
        """
        chunks: list[LLMResponseChunk] = []
        text_only = not response_wants_audio(response)

        def text_chunk(text: str) -> LLMResponseChunk:
            return LLMResponseChunk(
                text=text,
                language_code=language_code,
                runtime_config=runtime_config,
                response=response,
                turn_id=ctx.turn_id,
                turn_revision=ctx.turn_revision,
                speech_stopped_at_s=ctx.speech_stopped_at_s,
                cancel_generation=ctx.cancel_generation,
            )

        # Tool-call blocks we recognise: the prompted ``<code>name(...)</code>``
        # form, plus the ``<tool_call>{json}</tool_call>`` form many models fall
        # back to. Only active when tools are in play.
        markers: list[tuple[str, str, str]] = []
        if ctx.enter_code and ctx.end_code:
            markers = [(ctx.enter_code, ctx.end_code, "code"), (JSON_TOOL_CALL_ENTER, JSON_TOOL_CALL_END, "json")]

        while True:
            found = [(printable_text.index(m[0]), m) for m in markers if m[0] in printable_text]
            if not found:
                break
            idx, (enter, end, kind) = min(found, key=lambda f: f[0])
            before = printable_text[:idx]
            code_and_after = printable_text[idx:]
            if text_only and before:
                chunks.append(text_chunk(before))
            elif before.strip():
                before = remove_unspeechable(before)
                for s in sent_tokenize_preserving_markdown_code(before, sent_tokenize):
                    ctx.sentence_batch.append(remove_markdown(s))
            if ctx.sentence_batch:
                chunks.append(text_chunk(" ".join(ctx.sentence_batch)))
                ctx.sentence_batch = []
            if kind == "json":
                block_end = find_json_tool_call_end(code_and_after)
            else:
                block_end = code_and_after.index(end) + len(end) if ctx.block_regex and end in code_and_after else None
            if block_end is None:
                # Preserve the incomplete block until more streamed text arrives.
                return chunks, tools, code_and_after

            complete_block = code_and_after[:block_end]
            printable_text = code_and_after[block_end:]
            if kind == "code":
                assert ctx.block_regex is not None
                _, func_calls = extract_function_calls_from_text(complete_block, ctx.block_regex)
            else:
                func_calls = parse_json_tool_call_block(complete_block)
            parsed_tools: list[ResponseFunctionToolCall] = []
            for fc in func_calls:
                try:
                    tool_call = fc.to_realtime_function_tool_call(ctx.function_tools)
                except ValueError as e:
                    logger.warning("Skipping invalid tool call: %s", e)
                    continue
                tools.append(tool_call)
                parsed_tools.append(tool_call)
            if parsed_tools:
                chunks.append(
                    LLMResponseChunk(
                        parts=[AssistantToolCallPart(tool=tool_call) for tool_call in parsed_tools],
                        language_code=language_code,
                        runtime_config=runtime_config,
                        response=response,
                        turn_id=ctx.turn_id,
                        turn_revision=ctx.turn_revision,
                        speech_stopped_at_s=ctx.speech_stopped_at_s,
                        cancel_generation=ctx.cancel_generation,
                    )
                )

        if printable_text and text_only:
            # Stream every character known not to begin a tool block. Retain only
            # the longest suffix that could become ``<code>`` in the next token.
            # This keeps text-only output verbatim without exposing tool syntax.
            pending_marker = ""
            for enter, _end, _kind in markers:
                max_prefix_length = min(len(enter) - 1, len(printable_text))
                for prefix_length in range(max_prefix_length, len(pending_marker), -1):
                    if printable_text.endswith(enter[:prefix_length]):
                        pending_marker = printable_text[-prefix_length:]
                        break
            if pending_marker:
                printable_text = printable_text[: -len(pending_marker)]
            if printable_text:
                chunks.append(text_chunk(printable_text))
            return chunks, tools, pending_marker

        if printable_text:
            printable_text = remove_unspeechable(printable_text)
            trailing_whitespace = printable_text[len(printable_text.rstrip()) :]
            sentences = sent_tokenize_preserving_markdown_code(printable_text, sent_tokenize)
            if len(sentences) > 1:
                for s in sentences[:-1]:
                    ctx.sentence_batch.append(remove_markdown(s))
                    if len(ctx.sentence_batch) >= self.stream_batch_sentences:
                        chunks.append(text_chunk(" ".join(ctx.sentence_batch)))
                        ctx.sentence_batch = []
                printable_text = sentences[-1] + trailing_whitespace

        return chunks, tools, printable_text

    @staticmethod
    def _ordered_output_items(
        parts: list[AssistantOutputPart], *, wants_audio: bool
    ) -> list[RealtimeConversationItemAssistantMessage | RealtimeConversationItemFunctionCall]:
        """Build the history proposal in the same order as emitted model parts."""
        text_parts: list[str] = []
        items: list[RealtimeConversationItemAssistantMessage | RealtimeConversationItemFunctionCall] = []

        def flush_text() -> None:
            if not text_parts:
                return
            separator = " " if wants_audio else ""
            text = separator.join(part for part in text_parts if part)
            if text:
                items.append(make_assistant_message(text))
            text_parts.clear()

        for part in parts:
            if isinstance(part, AssistantTextPart):
                text_parts.append(part.text)
                continue
            if not isinstance(part, AssistantToolCallPart):
                continue
            flush_text()
            tool = part.tool
            items.append(
                RealtimeConversationItemFunctionCall(
                    type="function_call",
                    id=tool.id,
                    call_id=tool.call_id,
                    name=tool.name,
                    arguments=tool.arguments,
                    status=tool.status,
                )
            )
        flush_text()

        return items

    def _check_stop(self, gen: int | None, ctx: StreamContext) -> bool:
        """Check whether generation should be aborted and mark the reason on *ctx*."""
        if ctx.prefetch_transaction is not None and ctx.prefetch_transaction.discarded:
            ctx.cancelled = True
            logger.info("LLM prefetch cancelled")
            return True
        if gen is not None and self.cancel_scope is not None and self.cancel_scope.is_stale(gen):
            ctx.cancelled = True
            logger.info("LLM generation cancelled (interruption)")
            return True
        if not self._turn_is_latest(ctx.turn_id, ctx.turn_revision):
            ctx.cancelled = True
            logger.info("LLM generation cancelled (stale speculative turn)")
            return True
        if self.stop_event.is_set():
            ctx.stopped = True
            logger.info("LLM generation stopped (shutdown)")
            return True
        return False

    def _stream_tokens(
        self,
        token_iter: Iterator[Any],
        gen: int | None,
        language_code: Optional[str],
        ctx: StreamContext,
        runtime_config: RuntimeConfig | None = None,
        response: RealtimeResponseCreateParams | None = None,
        *,
        generation_failed: Callable[[], bool] | None = None,
    ) -> Iterator[LLMResponseChunk]:
        """Consume *token_iter*, accumulate text in *ctx*, yield sentence chunks."""
        # Keep the parsing buffer raw: speech filtering can invalidate JSON or
        # change tool arguments. _process_printable_text filters audio prose only.
        wants_audio = response_wants_audio(response)
        while True:
            if (
                self._mlx_generation_stream is not None
                and ctx.prefetch_transaction is not None
                and ctx.prefetch_transaction.discarded
            ):
                ctx.cancelled = True
                break
            try:
                token = next(token_iter)
            except StopIteration:
                ctx.stream_exhausted = True
                break
            except Empty:
                if self._check_stop(gen, ctx):
                    break
                continue

            if self._check_stop(gen, ctx):
                break

            raw_text: str = token.text if hasattr(token, "text") else token
            if raw_text.strip() and ctx.llm_start_s is not None:
                tracker = active_turn_latency_tracker()
                if tracker is not None and tracker.llm_ttft_s is None:
                    tracker.record_llm_ttft(perf_counter() - ctx.llm_start_s)
            ctx.raw_generated_text += raw_text
            clean = raw_text if not wants_audio else remove_unspeechable(raw_text)
            ctx.generated_text += clean
            ctx.printable_text += raw_text
            chunks, ctx.tools, ctx.printable_text = self._process_printable_text(
                ctx.printable_text,
                language_code,
                ctx.tools,
                ctx,
                runtime_config,
                response,
            )
            if chunks and not self._turn_output_allowed(ctx.turn_id, ctx.turn_revision, hold_for_grace=not wants_audio):
                ctx.cancelled = True
                logger.info("LLM generation cancelled (stale speculative turn)")
                break
            yield from chunks

        failed = generation_failed is not None and generation_failed()
        if ctx.enter_code and ctx.end_code and not ctx.interrupted and not failed:
            # Pending tool syntax must not reach either the sentence-batch flush
            # below or process()'s final text chunk when generation ends early.
            for marker in (ctx.enter_code, JSON_TOOL_CALL_ENTER):
                if ctx.printable_text.startswith(marker):
                    ctx.printable_text = ""
                    break
                for length in range(min(len(marker) - 1, len(ctx.printable_text)), 0, -1):
                    if ctx.printable_text.endswith(marker[:length]):
                        ctx.printable_text = ctx.printable_text[:-length]
                        break

        if ctx.sentence_batch and not ctx.interrupted and not failed:
            if ctx.printable_text.strip():
                leftover = ctx.printable_text.strip()
                ctx.sentence_batch.append(remove_markdown(leftover) if wants_audio else leftover)
                ctx.printable_text = ""
            if not self._turn_output_allowed(ctx.turn_id, ctx.turn_revision, hold_for_grace=not wants_audio):
                ctx.cancelled = True
                logger.info("LLM generation cancelled (stale speculative turn)")
                return
            yield LLMResponseChunk(
                text=" ".join(ctx.sentence_batch),
                language_code=language_code,
                runtime_config=runtime_config,
                response=response,
                turn_id=ctx.turn_id,
                turn_revision=ctx.turn_revision,
                speech_stopped_at_s=ctx.speech_stopped_at_s,
                cancel_generation=ctx.cancel_generation,
            )
            ctx.sentence_batch = []

    # ------------------------------------------------------------------
    # Main pipeline entry point
    # ------------------------------------------------------------------

    def process(self, request: LLMIn) -> Iterator[LLMOut]:
        ctx = StreamContext()

        if not isinstance(request, GenerateResponseRequest):
            raise TypeError(f"Unexpected request type: {type(request)}")

        ctx.turn_id = request.turn_id
        ctx.turn_revision = request.turn_revision
        ctx.speech_stopped_at_s = request.speech_stopped_at_s
        gen = self.cancel_scope.generation if self.cancel_scope else None
        ctx.cancel_generation = gen
        ctx.prefetch_transaction = request.prefetch_transaction
        if not self._turn_is_latest(ctx.turn_id, ctx.turn_revision):
            logger.info("Skipping stale LLM request for turn=%s rev=%s", ctx.turn_id, ctx.turn_revision)
            yield EndOfResponse(
                turn_id=ctx.turn_id,
                turn_revision=ctx.turn_revision,
                cancel_generation=gen,
                response_key=request.response_key,
            )
            return

        runtime_config = request.runtime_config
        response = request.response
        original_chat = runtime_config.chat
        out_of_band = is_out_of_band(response)
        # Snapshot the end of the conversation before generating so this turn's
        # output is written back at its own position even when non-interrupting
        # speech appends a newer user message while the model is still running.
        active_chat = original_chat.copy(deep=True)
        history_anchor_id = active_chat.history_anchor_id()
        if out_of_band:
            try:
                active_chat = build_active_chat(active_chat, response)
            except ChatItemError as exc:
                log_exception(logger, "Out-of-band response rejected", exc, level=logging.INFO)
                yield EndOfResponse(
                    turn_id=ctx.turn_id,
                    turn_revision=ctx.turn_revision,
                    cancel_generation=gen,
                    response_key=request.response_key,
                    error=str(exc),
                )
                return
        language_code = request.language_code
        language_code, _ = resolve_auto_language(language_code)
        lang_name = language_name_for_prompt(language_code, enable=self.enable_lang_prompt)
        instructions = (
            response.instructions
            if response is not None and response.instructions is not None
            else runtime_config.session.instructions
        )
        tools = response.tools if response is not None and response.tools is not None else runtime_config.session.tools
        tool_choice = response.tool_choice if response and response.tool_choice else runtime_config.session.tool_choice
        self._apply_instructions(
            active_chat,
            instructions,
            tools,
            str(tool_choice) if tool_choice else None,
            ctx,
            response_wants_audio(response),
            language_name=lang_name,
            current_date=current_date_for_prompt(enable=self.current_date, timezone=self.current_date_tz),
        )

        # Images the model sees this turn; only these are stripped on write-back,
        # so an image a fast client injects mid-generation for the next turn
        # survives (it is not in this serialized snapshot).
        consumed_image_ids = active_chat.image_message_ids()
        generation_completed = False
        history = None if out_of_band else ResponseHistory.capture(original_chat, [], after_item_id=history_anchor_id)

        try:
            store = getattr(self, "turn_latency_store", None)
            tracker = store.get_response(request.response_key) if store else None
            llm_start_s = perf_counter()
            ctx.llm_start_s = llm_start_s
            if tracker is not None:
                tracker.record_llm_start(llm_start_s)
            try:
                with bind_active_turn_latency_tracker(tracker):
                    for chunk in self._generate(active_chat, language_code, gen, ctx, runtime_config, response):
                        chunk.selected_language = request.selected_language
                        chunk.response_key = request.response_key
                        chunk.prefetch_transaction = request.prefetch_transaction
                        new_parts = [part.model_copy(deep=True) for part in chunk.parts]
                        ctx.output_parts.extend(new_parts)
                        if not out_of_band and any(isinstance(part, AssistantToolCallPart) for part in new_parts):
                            chunk.history = ResponseHistory.capture(
                                original_chat,
                                self._ordered_output_items(
                                    ctx.output_parts, wants_audio=response_wants_audio(response)
                                ),
                                after_item_id=history_anchor_id,
                            )
                        yield chunk
            finally:
                # Publish the elapsed work before the failure handler yields a
                # terminal that can finish the response on another thread.
                if tracker is not None:
                    tracker.record_llm(perf_counter() - llm_start_s)

            if ctx.stopped:
                return

            turn_output_allowed = not ctx.cancelled and self._turn_output_allowed(
                ctx.turn_id, ctx.turn_revision, hold_for_grace=not response_wants_audio(response)
            )
            # Out-of-band responses still emit output, but never write back to the default
            # conversation (their context was a throwaway chat).
            commit_allowed = turn_output_allowed and not out_of_band
            trailing_chunk: LLMResponseChunk | None = None
            trailing_text = ctx.printable_text.strip() if response_wants_audio(response) else ctx.printable_text
            if turn_output_allowed and trailing_text:
                trailing_chunk = LLMResponseChunk(
                    text=remove_markdown(trailing_text) if response_wants_audio(response) else trailing_text,
                    language_code=language_code,
                    runtime_config=runtime_config,
                    response=response,
                    turn_id=ctx.turn_id,
                    turn_revision=ctx.turn_revision,
                    speech_stopped_at_s=ctx.speech_stopped_at_s,
                    cancel_generation=ctx.cancel_generation,
                    response_key=request.response_key,
                    prefetch_transaction=request.prefetch_transaction,
                    selected_language=request.selected_language,
                )
                ctx.output_parts.extend(part.model_copy(deep=True) for part in trailing_chunk.parts)
            if commit_allowed:
                history = ResponseHistory.capture(
                    original_chat,
                    self._ordered_output_items(ctx.output_parts, wants_audio=response_wants_audio(response)),
                    after_item_id=history_anchor_id,
                    complete=True,
                    consumed_image_ids=consumed_image_ids,
                    compactor=self.compactor,
                )
            generation_completed = turn_output_allowed
            logger.debug("Clean text: %s", transcript_for_log(ctx.generated_text))
            logger.info("Tools: %s", transcript_for_log(ctx.tools))

            if trailing_chunk is not None:
                yield trailing_chunk

            output_tokens = len(self.tokenizer.encode(ctx.raw_generated_text)) if ctx.raw_generated_text else 0
            if turn_output_allowed and (ctx.input_tokens or output_tokens):
                yield TokenUsage(
                    input_tokens=ctx.input_tokens,
                    output_tokens=output_tokens,
                    turn_id=ctx.turn_id,
                    turn_revision=ctx.turn_revision,
                    cancel_generation=ctx.cancel_generation,
                    response_key=request.response_key,
                )
        except Exception as exc:
            # Any generation failure must still terminate the response. Without this
            # the exception would escape process() and no EndOfResponse would be
            # emitted, leaving st.in_response stuck and locking every later response.
            log_exception(logger, "LLM generation failed; ending the current response", exc)
            if request.prefetch_transaction is not None:
                # The terminal is queued before this generator resumes into its
                # finally block, so publish failure before yielding it.
                request.prefetch_transaction.discard()
            yield EndOfResponse(
                history=history,
                turn_id=ctx.turn_id,
                turn_revision=ctx.turn_revision,
                cancel_generation=ctx.cancel_generation,
                response_key=request.response_key,
                error=f"Language model generation failed: {exc}",
            )
            return
        finally:
            if request.prefetch_transaction is not None and not generation_completed:
                # Make failed hidden work unclaimable before its asynchronous
                # logical-done notification reaches the realtime service.
                request.prefetch_transaction.discard()
        yield EndOfResponse(
            history=history,
            turn_id=ctx.turn_id,
            turn_revision=ctx.turn_revision,
            cancel_generation=ctx.cancel_generation,
            response_key=request.response_key,
            input_tool_call_ids=active_chat.tool_output_call_ids() if commit_allowed else [],
        )

    def on_session_end(self) -> None:
        logger.debug("Language model session state reset")


# ======================================================================
# Text-only LLM
# ======================================================================


class LanguageModelHandler(BaseLanguageModelHandler):
    """Text-only language model handler (transformers or MLX backend)."""

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    gen_kwargs: dict
    torch_dtype: torch.dtype
    pipe: Pipeline
    streamer: TextIteratorStreamer

    def setup(self, **kwargs: Any) -> None:  # type: ignore[override]
        super().setup(**kwargs)
        logger.info(f"LLM Backend: {self.backend}")
        self.warmup()

    def _load_model(self, model_name: str, device: str, torch_dtype: str, gen_kwargs: dict[str, Any]) -> None:

        logger.info("LLM Language Model Handler setup")

        if self.backend == "mlx":
            if not HAS_MLX:
                raise ImportError("mlx_lm is required for the 'mlx' backend. Install with: pip install mlx-lm")
            self._mlx_generation_stream = mlx_lm_stream
            self.model, self.tokenizer = mlx_load(model_name)  # type: ignore[assignment, misc]
            self.gen_kwargs = gen_kwargs
        else:
            self.torch_dtype = getattr(torch, torch_dtype)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)  # type: ignore[assignment]
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch_dtype, trust_remote_code=True
            ).to(device)  # type: ignore[arg-type]
            _add_chat_eos(self.model, self.tokenizer)
            self.pipe = pipeline(  # type: ignore[call-overload]
                "text-generation", model=self.model, tokenizer=self.tokenizer, device=device
            )
            self.streamer = TextIteratorStreamer(
                self.tokenizer,  # type: ignore[arg-type]
                skip_prompt=True,
                skip_special_tokens=True,
                timeout=1.0,
            )
            self._cancel_criteria = _CancelCriteria()
            self.gen_kwargs = {
                "streamer": self.streamer,
                "return_full_text": False,
                "stopping_criteria": StoppingCriteriaList([self._cancel_criteria]),
                **gen_kwargs,
            }

    def _generate(
        self,
        chat: Chat,
        language_code: Optional[str],
        gen: int | None,
        ctx: StreamContext,
        runtime_config: RuntimeConfig | None = None,
        response: RealtimeResponseCreateParams | None = None,
    ) -> Iterator[LLMResponseChunk]:
        chat_messages = _ensure_user_turn(chat.to_transformers_chat(), self.tokenizer)
        # Count the same prompt the model receives, generation prompt included.
        chat_input = self.tokenizer.apply_chat_template(
            chat_messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        ctx.input_tokens += len(chat_input if isinstance(chat_input, list) else chat_input["input_ids"])  # type: ignore[index]
        logger.debug("Prompt token count: %d", ctx.input_tokens)

        chat_prompt = self.tokenizer.apply_chat_template(
            chat_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

        if self.backend == "mlx":
            with self._generation_lock, MLXLockContext(handler_name="MLX-LLM"):
                tracker = active_turn_latency_tracker()
                if tracker is not None:
                    tracker.start_llm()
                token_iter = mlx_stream_generate(
                    self.model,  # type: ignore[arg-type]
                    self.tokenizer,  # type: ignore[arg-type]
                    chat_prompt,  # type: ignore[arg-type]
                    max_tokens=self.gen_kwargs["max_new_tokens"],
                )
                try:
                    yield from self._stream_tokens(token_iter, gen, language_code, ctx, runtime_config, response)
                finally:
                    self._finish_mlx_generation(token_iter)
        else:
            self._cancel_criteria.reset()
            if ctx.prefetch_transaction is not None:
                ctx.prefetch_transaction.register_abort(self._cancel_criteria.cancel)
            worker = self._start_transformers_generation(
                self.streamer, lambda: self.pipe(chat_prompt, **self.gen_kwargs)
            )
            yield from self._stream_tokens(
                self.streamer,
                gen,
                language_code,
                ctx,
                runtime_config,
                response,
                generation_failed=lambda: worker.error is not None,
            )
            self._finish_transformers_generation(worker, ctx)
            if self.device == "mps":
                torch.mps.empty_cache()

    def _build_compaction_generate_fn(self) -> CompactGenerateFn:
        if self.backend == "mlx":
            model = self.model
            tokenizer = self.tokenizer
            max_tokens = 1024

            def generate_mlx(system: str, user: str) -> str:
                messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
                prompt = tokenizer.apply_chat_template(  # type: ignore[union-attr]
                    messages, tokenize=False, add_generation_prompt=True
                )
                with self._generation_lock, MLXLockContext(handler_name="MLX-compact"):
                    return mlx_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False)  # type: ignore[arg-type]

            return generate_mlx
        else:
            pipe = self.pipe
            tokenizer = self.tokenizer
            gen_kwargs = {
                k: v
                for k, v in self.gen_kwargs.items()
                if k not in ("streamer", "stopping_criteria", "max_new_tokens", "return_full_text")
            }
            max_new_tokens = 1024
            lock = self._generation_lock

            def generate_transformers(system: str, user: str) -> str:
                messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
                prompt = tokenizer.apply_chat_template(  # type: ignore[union-attr]
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                with lock:
                    result = pipe(prompt, return_full_text=False, max_new_tokens=max_new_tokens, **gen_kwargs)
                return result[0]["generated_text"]  # type: ignore[index]

            return generate_transformers

    def warmup(self) -> None:
        logger.info(f"Warming up {self.__class__.__name__}")

        dummy_input_text = "Repeat the word 'home'."
        dummy_chat = [{"role": self.user_role, "content": dummy_input_text}]
        n_steps = 2

        if self.backend == "mlx":
            for _ in range(n_steps):
                prompt = self.tokenizer.apply_chat_template(dummy_chat, tokenize=False)
                mlx_generate(
                    self.model,  # type: ignore[arg-type]
                    self.tokenizer,  # type: ignore[arg-type]
                    prompt=prompt,  # type: ignore[arg-type]
                    max_tokens=self.gen_kwargs["max_new_tokens"],
                    verbose=False,
                )
        else:
            warmup_gen_kwargs = {
                "min_new_tokens": self.gen_kwargs["min_new_tokens"],
                "max_new_tokens": self.gen_kwargs["max_new_tokens"],
                **self.gen_kwargs,
            }

            if self.device == "cuda":
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                start_event.record()

            for _ in range(n_steps):
                thread = Thread(target=self.pipe, args=(dummy_chat,), kwargs=warmup_gen_kwargs)
                thread.start()
                for _ in self.streamer:
                    pass

            if self.device == "cuda":
                end_event.record()
                torch.cuda.synchronize()
                logger.info(
                    f"{self.__class__.__name__}:  warmed up! time: {start_event.elapsed_time(end_event) * 1e-3:.3f} s"
                )


# ======================================================================
# Vision Language Model (VLM)
# ======================================================================


class VisionLanguageModelHandler(BaseLanguageModelHandler):
    """Vision language model handler (transformers or MLX-VLM backend)."""

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    processor: _Processor
    gen_kwargs: dict
    torch_dtype: torch.dtype
    streamer: TextIteratorStreamer

    def setup(self, **kwargs: Any) -> None:  # type: ignore[override]
        super().setup(**kwargs)
        logger.info(f"VLM Backend: {self.backend}")

    def _load_model(self, model_name: str, device: str, torch_dtype: str, gen_kwargs: dict[str, Any]) -> None:

        logger.info("VLM Language Model Handler setup")

        if self.backend == "mlx":
            if not HAS_MLX_VLM:
                raise ImportError(
                    'mlx-vlm is required for MLX VLM models. Install with: pip install "speech-to-speech[mlx-lm]"'
                )
            self._mlx_generation_stream = mlx_vlm_stream
            self.model, self.processor = mlx_vlm_load(model_name)  # type: ignore[assignment]
            self.tokenizer = self.processor.tokenizer  # type: ignore[assignment]
            self.gen_kwargs = gen_kwargs
        else:
            # Unlike the text handler, this one has no warmup, so an invalid
            # sampling setting would otherwise first fail inside a turn.
            temperature = gen_kwargs.get("temperature")
            if gen_kwargs.get("do_sample") and temperature is not None and temperature <= 0:
                raise ValueError("Sampling requires a temperature above 0; set --llm_gen_temperature.")
            self.torch_dtype = getattr(torch, torch_dtype)
            self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)  # type: ignore[assignment]
            self.tokenizer = self.processor.tokenizer  # type: ignore[assignment]
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_name, torch_dtype=self.torch_dtype, trust_remote_code=True
            ).to(device)  # type: ignore[arg-type]
            _add_chat_eos(self.model, self.tokenizer)
            self.streamer = TextIteratorStreamer(
                self.tokenizer,  # type: ignore[arg-type]
                skip_prompt=True,
                skip_special_tokens=True,
                timeout=1.0,
            )
            self._cancel_criteria = _CancelCriteria()
            self.gen_kwargs = gen_kwargs

    def _generate(
        self,
        chat: Chat,
        language_code: Optional[str],
        gen: int | None,
        ctx: StreamContext,
        runtime_config: RuntimeConfig | None = None,
        response: RealtimeResponseCreateParams | None = None,
    ) -> Iterator[LLMResponseChunk]:
        prepared = chat.to_transformers_chat()
        if self.backend == "mlx":
            images, formatted_prompt = self._prepare_mlx_vlm_inputs(prepared)
            ctx.input_tokens += len(self.tokenizer.encode(formatted_prompt))
            logger.debug("MLX VLM prompt token count: %d", ctx.input_tokens)

            with self._generation_lock, MLXLockContext(handler_name="MLX-VLM"):
                tracker = active_turn_latency_tracker()
                if tracker is not None:
                    tracker.start_llm()
                token_iter = mlx_vlm_stream_generate(  # type: ignore[arg-type]
                    self.model,
                    self.processor,
                    formatted_prompt,
                    images or None,
                    max_tokens=self.gen_kwargs.get("max_new_tokens", 1024),
                    enable_thinking=self.enable_thinking,
                )
                try:
                    yield from self._stream_tokens(token_iter, gen, language_code, ctx, runtime_config, response)
                finally:
                    self._finish_mlx_generation(token_iter)
        else:
            inputs, input_tokens = self._prepare_vlm_inputs(prepared)
            ctx.input_tokens += input_tokens
            logger.debug("VLM prompt token count: %d", ctx.input_tokens)

            self._cancel_criteria.reset()
            if ctx.prefetch_transaction is not None:
                ctx.prefetch_transaction.register_abort(self._cancel_criteria.cancel)
            generate_kwargs = {
                **inputs,
                **self.gen_kwargs,
                "max_new_tokens": self.gen_kwargs.get("max_new_tokens", 1024),
                "streamer": self.streamer,
                "stopping_criteria": StoppingCriteriaList([self._cancel_criteria]),
            }
            worker = self._start_transformers_generation(
                self.streamer,
                lambda: self.model.generate(**generate_kwargs),  # type: ignore[union-attr,operator]
            )
            yield from self._stream_tokens(
                self.streamer,
                gen,
                language_code,
                ctx,
                runtime_config,
                response,
                generation_failed=lambda: worker.error is not None,
            )
            self._finish_transformers_generation(worker, ctx)
            if self.device == "mps":
                torch.mps.empty_cache()

    def _build_compaction_generate_fn(self) -> CompactGenerateFn:
        if self.backend == "mlx":
            model = self.model
            processor = self.processor
            tokenizer = self.tokenizer
            max_tokens = 1024

            def generate_mlx(system: str, user: str) -> str:
                messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
                formatted_prompt = processor.apply_chat_template(  # type: ignore[union-attr]
                    messages, tokenize=False, add_generation_prompt=True
                )
                with self._generation_lock, MLXLockContext(handler_name="MLX-VLM-compact"):
                    token_iter = mlx_vlm_stream_generate(  # type: ignore[arg-type]
                        model, processor, formatted_prompt, None, max_tokens=max_tokens
                    )
                    return "".join(t.text if hasattr(t, "text") else str(t) for t in token_iter)

            return generate_mlx
        else:
            model = self.model
            processor = self.processor
            tokenizer = self.tokenizer
            device = self.device
            max_new_tokens = 1024
            lock = self._generation_lock

            def generate_transformers(system: str, user: str) -> str:
                messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
                prompt = processor.apply_chat_template(  # type: ignore[union-attr]
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = processor(text=[prompt], return_tensors="pt", padding=True).to(device)  # type: ignore[operator]
                input_len = inputs["input_ids"].shape[1]
                with lock:
                    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)  # type: ignore[union-attr,operator]
                return str(tokenizer.decode(output_ids[0][input_len:], skip_special_tokens=True))  # type: ignore[union-attr]

            return generate_transformers

    def _prepare_vlm_inputs(self, chat_messages: list[dict[str, Any]]) -> tuple[Any, int]:
        images, text_prompt = self._vision_prompt(chat_messages, embed_images=True)
        inputs = self.processor(
            text=[text_prompt],
            images=images if images else None,
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        return inputs, len(inputs["input_ids"][0])

    def _prepare_mlx_vlm_inputs(self, chat_messages: list[dict[str, Any]]) -> tuple[list[Any], str]:
        return self._vision_prompt(chat_messages, embed_images=False)

    def _vision_prompt(self, chat_messages: list[dict[str, Any]], *, embed_images: bool) -> tuple[list[Any], str]:
        """MLX consumes image placeholders. Transformers also expects the decoded image in its chat-template input."""
        images = []
        converted_messages = []
        for msg in chat_messages:
            content = msg.get("content")
            if isinstance(content, list):
                parts = []
                for p in content:
                    if p.get("type") == "input_text":
                        parts.append({"type": "text", "text": p["text"]})
                    elif p.get("type") == "input_image":
                        image = image_url_to_pil(p["image_url"])
                        images.append(image)
                        parts.append({"type": "image", "image": image} if embed_images else {"type": "image"})
                converted_messages.append({"role": msg["role"], "content": parts})
            else:
                converted_messages.append(msg)

        formatted_prompt = self.processor.apply_chat_template(
            converted_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        return images, formatted_prompt
