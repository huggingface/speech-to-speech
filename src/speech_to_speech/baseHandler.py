from __future__ import annotations

# ruff: noqa: I001

import logging
from queue import Empty, Full, Queue
from threading import Event
from time import perf_counter
from typing import Any, Generic, Iterator, TypeVar, cast

import numpy as np

from speech_to_speech.pipeline.control import PipelineControlMessage, is_control_message, SESSION_END
from speech_to_speech.pipeline.events import PipelineEvent, TokenUsageEvent
from speech_to_speech.pipeline.log_context import pipeline_log_ctx
from speech_to_speech.pipeline.messages import (
    PIPELINE_END,
    AudioOutput,
    EndOfResponse,
    GenerateResponseRequest,
    TTSInput,
)
from speech_to_speech.pipeline.transcript_logging import log_exception

logger = logging.getLogger(__name__)

InT = TypeVar("InT")
OutT = TypeVar("OutT")


class BaseHandler(Generic[InT, OutT]):
    """
    Base class for pipeline parts. Each part of the pipeline has an input and an output queue.
    The `setup` method along with `setup_args` and `setup_kwargs` can be used to address the specific requirements of the implemented pipeline part.
    To stop a handler promptly, set stop_event and call wake().
    Objects placed in the input queue will be processed by the `process` method, and the yielded results will be placed in the output queue.
    `SESSION_END` is a soft control message used to reset per-session state without stopping the handler thread.
    The cleanup method handles stopping the handler, and PIPELINE_END is placed in the output queue.
    """

    # Longest an idle worker waits on an empty queue before re-checking stop_event
    # when nobody called wake(), for example after a bare stop_event.set().
    IDLE_POLL_S = 1.0

    def __init__(
        self,
        stop_event: Event,
        queue_in: Queue[InT | PipelineControlMessage | bytes],
        queue_out: Queue[OutT | PipelineControlMessage | bytes],
        setup_args: tuple[Any, ...] = (),
        setup_kwargs: dict[str, Any] = {},
    ) -> None:
        self.stop_event = stop_event
        self.queue_in = queue_in
        self.queue_out = queue_out
        self.pipeline_index: int | None = None
        try:
            self.setup(*setup_args, **setup_kwargs)
        except BaseException:
            try:
                self.cleanup()
            except BaseException:
                logger.warning("Handler cleanup failed after setup failure")
            raise
        # Only the latest duration is ever read, so keep one value instead of a list that grows per output.
        self._last_time: float = 0.0

    def setup(self, *arg: Any, **kwargs: Any) -> None:
        pass

    def process(self, input: InT) -> Iterator[OutT]:
        raise NotImplementedError

    def should_process_input(self, item: InT) -> bool:
        if isinstance(item, TTSInput) and item.prefetch_transaction is not None:
            prefetch_transaction = item.prefetch_transaction
            # Hidden follow-up LM work may overlap the origin TTS, but synthesis
            # itself starts only after the standard response.create claims it.
            # Discard releases this serial worker without entering a TTS backend.
            while not self.stop_event.is_set() and not prefetch_transaction.wait_until_resolved(0.05):
                pass
            if not prefetch_transaction.claimed:
                logger.debug("%s: dropping unclaimed prefetch input", self.__class__.__name__)
                return False
        cancel_scope = getattr(self, "cancel_scope", None)
        cancel_generation = getattr(item, "cancel_generation", None)
        if (
            cancel_scope is not None
            and cancel_generation is not None
            and not isinstance(item, (EndOfResponse, TokenUsageEvent))
            and cancel_scope.is_stale(cancel_generation)
        ):
            logger.debug(
                "%s: dropping stale input for cancel generation %s",
                self.__class__.__name__,
                cancel_generation,
            )
            return False
        return True

    def should_emit_output(self, output: OutT) -> bool:
        return True

    def before_emit_output(self, output: OutT) -> None:
        pass

    def output_for_queue(self, output: OutT, source_input: InT) -> OutT | AudioOutput:
        cancel_generation = getattr(source_input, "cancel_generation", None)
        response_key = getattr(source_input, "response_key", None)
        cleanup_only = getattr(source_input, "cleanup_only", False)
        if (cancel_generation is not None or response_key is not None or cleanup_only) and (
            isinstance(output, bytes) or hasattr(output, "tobytes")
        ):
            audio = cast(bytes | np.ndarray, output)
            return AudioOutput(
                audio=audio,
                cancel_generation=cancel_generation,
                response_key=response_key,
                cleanup_only=cleanup_only,
            )
        return output

    def process_pipeline_event(self, event: PipelineEvent) -> Iterator[Any]:
        """Forward ordered events, allowing downstream stages to flush audio first."""
        yield event

    def wake(self) -> None:
        """Wake an idle worker after setting ``stop_event``."""
        try:
            self.queue_in.put_nowait(PIPELINE_END)
        except Full:
            # A full queue already has work to wake the consumer.
            pass

    def run(self) -> None:
        try:
            self._run_loop()
        finally:
            try:
                self.cleanup()
            finally:
                self.queue_out.put(PIPELINE_END)

    def _run_loop(self) -> None:
        if self.pipeline_index is not None:
            pipeline_log_ctx.set(self.pipeline_index)
        logger.debug(f"{self.__class__.__name__}: Handler thread started")
        pending_history: EndOfResponse | None = None
        while not self.stop_event.is_set():
            try:
                # Idle safety net only. Producers wake the queue when work arrives and
                # wake() wakes it on shutdown, so a long timeout avoids idle spinning.
                item = self.queue_in.get(timeout=self.IDLE_POLL_S)
            except Empty:
                continue

            # A producer may deliver one last item after another thread requested stop.
            if self.stop_event.is_set():
                break

            if isinstance(item, PipelineControlMessage) and is_control_message(item, SESSION_END.kind):
                pending_history = None
                logger.debug(f"{self.__class__.__name__}: session end received")
                try:
                    self.on_session_end()
                except Exception as exc:
                    log_exception(logger, f"{self.__class__.__name__}: Error in on_session_end()", exc)
                self.queue_out.put(item)
                continue

            if isinstance(item, bytes) and item == PIPELINE_END:
                # sentinel signal to avoid queue deadlock
                logger.debug("Stopping thread")
                break

            if isinstance(item, PipelineControlMessage):
                logger.warning("%s: unexpected control message kind: %s", self.__class__.__name__, item.kind)
                continue

            typed_item = cast(InT, item)
            if isinstance(item, GenerateResponseRequest) and pending_history is not None:
                history = pending_history.history
                cancel_scope = getattr(self, "cancel_scope", None)
                tracker = getattr(self, "speculative_turns", None)
                # Read the next request only after the service decides the
                # previous history. Logical completion bypasses slow TTS.
                while history is not None and history.chat is item.runtime_config.chat:
                    if self.stop_event.is_set():
                        break
                    if (
                        cancel_scope is not None
                        and pending_history.cancel_generation is not None
                        and cancel_scope.is_stale(pending_history.cancel_generation)
                    ):
                        break
                    if tracker is not None and not tracker.is_latest(
                        pending_history.turn_id, pending_history.turn_revision
                    ):
                        break
                    if history.wait_until_resolved(0.05):
                        break
                pending_history = None
                if self.stop_event.is_set():
                    break
            if not self.should_process_input(typed_item):
                continue

            # Response events share the TTS queue with their audio. Forwarding
            # them here preserves the model's exact text/tool/audio order.
            if isinstance(item, PipelineEvent):
                for output in self.process_pipeline_event(item):
                    self.queue_out.put(output)
                continue

            start_time = perf_counter()
            try:
                for output in self.process(typed_item):
                    if not self.should_emit_output(output):
                        start_time = perf_counter()
                        continue
                    self._last_time = perf_counter() - start_time
                    if self.should_log_timing(output):
                        logger.log(self.timing_log_level, "%s: %.3f s", self.__class__.__name__, self.last_time)
                    self.before_emit_output(output)
                    queued_output = cast(
                        OutT | PipelineControlMessage | bytes,
                        self.output_for_queue(output, typed_item),
                    )
                    self.queue_out.put(queued_output)
                    if isinstance(typed_item, GenerateResponseRequest) and isinstance(queued_output, EndOfResponse):
                        pending_history = queued_output
                    start_time = perf_counter()
            except Exception as exc:
                log_exception(logger, f"{self.__class__.__name__}: Error in process()", exc)

    @property
    def last_time(self) -> float:
        return self._last_time

    @property
    def min_time_to_debug(self) -> float:
        return 0.001

    @property
    def timing_log_level(self) -> int:
        return logging.DEBUG

    def should_log_timing(self, output: OutT) -> bool:
        return self.last_time > self.min_time_to_debug

    def cleanup(self) -> None:
        pass

    def on_session_end(self) -> None:
        pass
