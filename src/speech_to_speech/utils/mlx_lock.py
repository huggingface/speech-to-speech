"""
Global MLX lock to prevent concurrent Metal/MLX model access.

The pipeline's MLX models (STT, LLM, TTS) share Apple Silicon Metal resources.
This module provides a global lock that all MLX handlers acquire before using
their models.

MLX 0.32.0 documents support for independent computations from multiple threads,
but that does not make the full speech pipeline safe without serialization. We
tested the pinned stack (mlx/metal 0.32.0, mlx-lm 0.31.3, mlx-audio 0.4.7) from
GitHub issue #386: two concurrent handlers were stable, while unrestricted
three-way STT/LLM/TTS load intermittently caused a Metal MMU GPU restart with
Lightning Whisper and a Parakeet decoder IndexError. Keep this lock until the
complete three-way pipeline is proven stable, not merely the MLX core runtime.

Issue #646 validation upgraded mlx/metal to 0.32.3 to fix frozen worker-thread
Qwen3-TTS sampling, retaining mlx-lm 0.31.3 and mlx-audio 0.4.7. On an M3 Pro,
all four unlocked three-way stress processes still failed: Parakeet raised a
decoder IndexError followed by GPU recovery errors, and Lightning Whisper Small
workloads triggered Metal GPU hangs. All four locked controls passed. The sampling
fix does not remove the need for this lock.
"""

import logging
import types
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from threading import TIMEOUT_MAX, Condition, current_thread, get_ident
from time import perf_counter
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from mlx.core import Stream, ThreadLocalStream

from speech_to_speech.pipeline.turn_latency import active_turn_latency_tracker

logger = logging.getLogger(__name__)

_condition = Condition()
_lock_owner_ident: int | None = None
_lock_owner_thread: str | None = None
_lock_owner_handler: str | None = None
_lock_acquired_at: float | None = None
_lock_depth = 0
# FIFO among final transcriptions and holders resuming after a handover.
_priority_waiters: deque[int] = deque()


def _owner_snapshot(now: float | None = None) -> str:
    if _lock_owner_ident is None:
        return "none"
    elapsed = ""
    if _lock_acquired_at is not None:
        elapsed = f" for {(now or perf_counter()) - _lock_acquired_at:.3f}s"
    return f"{_lock_owner_handler} on {_lock_owner_thread}{elapsed}"


def acquire_mlx_lock(
    timeout: float | None = None,
    handler_name: str = "Unknown",
    miss_log_level: int = logging.WARNING,
    priority: bool = False,
) -> bool:
    """
    Acquire the global MLX lock.

    Args:
        timeout: Optional timeout in seconds
        handler_name: Name of the handler acquiring the lock (for logging)
        miss_log_level: Level for a timed-out acquisition; callers that skip work when
            the lock is busy can lower it so routine misses are not reported as warnings
        priority: Short work that a long holder should let in between its steps
            (see ``hand_over_mlx_lock``)

    Returns:
        True if lock was acquired, False if timeout occurred
    """
    global _lock_acquired_at, _lock_depth, _lock_owner_handler, _lock_owner_ident, _lock_owner_thread
    if timeout == -1:
        timeout = None
    if timeout is not None:
        if not timeout >= 0:
            raise ValueError("timeout must be non-negative or -1")
        if timeout > TIMEOUT_MAX:
            raise OverflowError("timeout exceeds threading.TIMEOUT_MAX")
    ident = get_ident()

    def can_acquire() -> bool:
        if _lock_owner_ident is not None:
            return _lock_owner_ident == ident
        return not _priority_waiters or _priority_waiters[0] == ident

    start = perf_counter()
    with _condition:
        owner_before = _owner_snapshot()
        if priority:
            _priority_waiters.append(ident)
        try:
            acquired = _condition.wait_for(can_acquire, timeout=timeout)
            if acquired:
                if _lock_depth == 0:
                    _lock_owner_ident = ident
                    _lock_owner_thread = current_thread().name
                    _lock_owner_handler = handler_name
                    _lock_acquired_at = perf_counter()
                _lock_depth += 1
                depth = _lock_depth
        finally:
            if priority:
                _priority_waiters.remove(ident)
                if _lock_owner_ident is None:
                    # A timed-out waiter may have been first in line.
                    _condition.notify_all()
    wait_s = perf_counter() - start
    tracker = active_turn_latency_tracker()
    if tracker is not None:
        tracker.record_mlx_lock_wait(wait_s, handler_name)

    if acquired:
        if wait_s >= 0.25:
            logger.info(
                "%s: MLX lock acquired after %.2fs (previous_owner=%s, depth=%d)",
                handler_name,
                wait_s,
                owner_before,
                depth,
            )
        else:
            logger.debug(
                "%s: MLX lock acquired after %.3fs (previous_owner=%s, depth=%d)",
                handler_name,
                wait_s,
                owner_before,
                depth,
            )
    else:
        with _condition:
            owner_after = _owner_snapshot()
        logger.log(
            miss_log_level,
            "%s: Failed to acquire MLX lock after %.3fs (timeout=%s, owner=%s)",
            handler_name,
            wait_s,
            timeout,
            owner_after,
        )

    return acquired


def release_mlx_lock(handler_name: str = "Unknown") -> None:
    """
    Release the global MLX lock.

    Args:
        handler_name: Name of the handler releasing the lock (for logging)
    """
    global _lock_acquired_at, _lock_depth, _lock_owner_handler, _lock_owner_ident, _lock_owner_thread
    with _condition:
        if _lock_owner_ident != get_ident():
            logger.error("%s: MLX lock release requested by non-owner (owner=%s)", handler_name, _owner_snapshot())
            return
        _lock_depth -= 1
        if _lock_depth:
            return
        assert _lock_acquired_at is not None
        hold_s = perf_counter() - _lock_acquired_at
        _lock_owner_ident = _lock_owner_thread = _lock_owner_handler = _lock_acquired_at = None
        _condition.notify_all()
    tracker = active_turn_latency_tracker()
    if tracker is not None:
        tracker.record_mlx_lock_hold(hold_s, handler_name)
    logger.log(
        logging.INFO if hold_s >= 0.25 else logging.DEBUG,
        "%s: MLX lock released after holding %.2fs",
        handler_name,
        hold_s,
    )


def _synchronize_mlx(stream: "Stream | ThreadLocalStream | None" = None) -> None:
    try:
        import mlx.core as mx
    except ImportError:
        return
    mx.synchronize()
    if stream is not None:
        mx.synchronize(stream)


def hand_over_mlx_lock(handler_name: str = "Unknown") -> bool:
    """Between two steps of a long hold, let a waiting priority holder run first.

    A reply being synthesized holds the lock for seconds. A final transcription
    that arrives meanwhile, such as user speech over that reply, would wait all
    of it out. The owner calls this between steps, with no MLX work of its own
    in flight: if a priority waiter is queued, it finishes the GPU work,
    releases the lock, and takes it back after the waiter is done. Returns
    whether the lock was handed over.

    The resuming owner queues behind the waiting finals and ahead of ordinary
    work, so a queued LLM cannot interrupt synthesis midway through a reply.
    """
    with _condition:
        if not _priority_waiters or _lock_owner_ident != get_ident() or _lock_depth != 1:
            return False
    _synchronize_mlx()
    with _condition:
        if not _priority_waiters:  # All finals timed out during synchronization.
            return False
        release_mlx_lock(handler_name)
        acquire_mlx_lock(handler_name=handler_name, priority=True)
    return True


@contextmanager
def suspend_mlx_lock(stream: "Stream | ThreadLocalStream | None" = None) -> Iterator[None]:
    """Release the MLX lock while its owner blocks on non-MLX work, then re-acquire.

    Callers that suspend mid-generator (such as MLX TTS handlers yielding before
    a reopen-grace commit gate) must materialize any MLX arrays they need before
    yielding so no unevaluated Metal graph races another MLX handler.
    """
    with _condition:
        if _lock_owner_ident == get_ident() and _lock_depth > 0:
            depth = _lock_depth
            handler_name = _lock_owner_handler or "Unknown"
        else:
            depth = 0
            handler_name = "Unknown"
    if depth == 0:
        yield
        return
    _synchronize_mlx(stream)
    for _ in range(depth):
        release_mlx_lock(handler_name=handler_name)
    try:
        yield
    finally:
        for _ in range(depth):
            acquire_mlx_lock(handler_name=handler_name)


class MLXLockContext:
    """Context manager for MLX lock."""

    def __init__(
        self,
        handler_name: str = "Unknown",
        timeout: float | None = None,
        miss_log_level: int = logging.WARNING,
        priority: bool = False,
    ) -> None:
        self.handler_name = handler_name
        self.timeout = timeout
        self.miss_log_level = miss_log_level
        self.priority = priority
        self.acquired = False

    def __enter__(self) -> bool:
        self.acquired = acquire_mlx_lock(
            timeout=self.timeout,
            handler_name=self.handler_name,
            miss_log_level=self.miss_log_level,
            priority=self.priority,
        )
        return self.acquired

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> Literal[False]:
        if self.acquired:
            release_mlx_lock(handler_name=self.handler_name)
        return False  # Do not suppress exceptions
