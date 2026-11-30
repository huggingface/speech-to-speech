"""The MLX lock lets a final transcription in between the steps of a long hold."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from speech_to_speech.utils import mlx_lock
from speech_to_speech.utils.mlx_lock import (
    MLXLockContext,
    acquire_mlx_lock,
    hand_over_mlx_lock,
    release_mlx_lock,
    suspend_mlx_lock,
)


@pytest.mark.parametrize(
    "waiters, expected",
    [
        (["stt-final"], ["tts0", "stt-final", "tts1"]),
        (["llm"], ["tts0", "tts1", "llm"]),
        (["llm", "stt-final"], ["tts0", "stt-final", "tts1", "llm"]),
        (["stt-final", "llm"], ["tts0", "stt-final", "tts1", "llm"]),
    ],
)
def test_hand_over_between_tts_steps(monkeypatch, waiters, expected):
    order = []
    queued = threading.Event()
    wait = mlx_lock._condition.wait

    def observed_wait(timeout=None):
        queued.set()
        return wait(timeout)

    monkeypatch.setattr(mlx_lock._condition, "wait", observed_wait)

    def run(name):
        with MLXLockContext(handler_name=name, priority=name == "stt-final"):
            order.append(name)

    with ThreadPoolExecutor(len(waiters)) as workers:
        with MLXLockContext(handler_name="TTS"):
            order.append("tts0")
            jobs = []
            for name in waiters:
                queued.clear()
                jobs.append(workers.submit(run, name))
                assert queued.wait(2)  # Each waiter reached the condition in the requested order.
            assert hand_over_mlx_lock("TTS") == ("stt-final" in waiters)
            order.append("tts1")
        for job in jobs:
            job.result(2)
    assert order == expected


def test_hand_over_without_waiters_or_without_the_lock_does_nothing():
    assert hand_over_mlx_lock("TTS") is False
    with MLXLockContext(handler_name="TTS"):
        assert hand_over_mlx_lock("TTS") is False
        with MLXLockContext(handler_name="TTS"):
            # Held re-entrantly: releasing once would not free it.
            assert hand_over_mlx_lock("TTS") is False


def test_suspend_mlx_lock_releases_and_restores_reentrant_owner():
    def try_acquire(timeout: float) -> bool:
        got: list[bool] = []

        def run() -> None:
            ok = acquire_mlx_lock(timeout=timeout, handler_name="Other")
            got.append(ok)
            if ok:
                release_mlx_lock(handler_name="Other")

        t = threading.Thread(target=run)
        t.start()
        t.join(1.0)
        return got == [True]

    # Non-owner suspension must release the condition before yielding so
    # unrelated MLX threads can acquire an idle lock during the suspension.
    with suspend_mlx_lock():
        assert try_acquire(0.1) is True

    with MLXLockContext(handler_name="TTS"), MLXLockContext(handler_name="TTS"):
        with suspend_mlx_lock():
            assert try_acquire(0.1) is True
        assert try_acquire(0.02) is False


def test_zero_timeout_is_a_nonblocking_attempt():
    done = threading.Event()
    result = []

    def try_lock():
        with MLXLockContext(timeout=0, priority=True) as acquired:
            result.append(acquired)
        done.set()

    with MLXLockContext(timeout=0) as acquired:
        assert acquired
        waiter = threading.Thread(target=try_lock)
        waiter.start()
        finished_while_held = done.wait(1)
    waiter.join(1)
    assert finished_while_held and result == [False]
    with MLXLockContext(timeout=0) as acquired:
        assert acquired  # The timed-out priority waiter left the queue.
