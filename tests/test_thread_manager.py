"""Ctrl+C must reach the pipeline's SIGINT handler while the main thread waits on its workers."""

import signal
import time
from threading import Event

from speech_to_speech.utils.thread_manager import ThreadManager


class _CtrlCHandler:
    def __init__(self) -> None:
        self.stop_event = Event()
        self.stopped_by_signal = False

    def run(self) -> None:
        time.sleep(0.1)  # let the main thread reach wait()
        # Windows runs Ctrl+C handling on a thread other than the main one; raising here does the same.
        signal.raise_signal(signal.SIGINT)
        # Bounded so an unhandled signal fails the test instead of hanging it.
        self.stopped_by_signal = self.stop_event.wait(5)


def test_wait_lets_the_sigint_handler_stop_the_pipeline():
    handler = _CtrlCHandler()
    manager = ThreadManager([handler])
    previous = signal.signal(signal.SIGINT, lambda *_: manager.stop())
    try:
        manager.start()
        manager.wait()
    finally:
        signal.signal(signal.SIGINT, previous)
    assert handler.stopped_by_signal
