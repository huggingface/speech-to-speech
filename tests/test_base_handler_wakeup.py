import threading
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Event
from types import SimpleNamespace

import pytest

from speech_to_speech import configured_runtime as runtime
from speech_to_speech.baseHandler import BaseHandler
from speech_to_speech.pipeline.messages import PIPELINE_END
from speech_to_speech.utils.thread_manager import ThreadManager


class RecordingQueue(Queue):
    """Queue that records the timeout of every blocking get."""

    def __init__(self):
        super().__init__()
        self.timeouts = []
        self.get_started = Event()

    def get(self, block=True, timeout=None):
        self.timeouts.append(timeout)
        self.get_started.set()
        return super().get(block, timeout)


class EchoHandler(BaseHandler):
    def setup(self):
        self.cleaned = 0

    def process(self, item):
        yield item

    def cleanup(self):
        self.cleaned += 1


def make(idle_poll_s=None):
    handler = EchoHandler(Event(), RecordingQueue(), Queue())
    if idle_poll_s is not None:
        handler.IDLE_POLL_S = idle_poll_s
    thread = threading.Thread(target=handler.run, daemon=True)
    thread.start()
    assert handler.queue_in.get_started.wait(timeout=2)
    return handler, thread


def stopped_within(thread, seconds):
    thread.join(timeout=seconds)
    return not thread.is_alive()


def test_idle_worker_waits_for_a_long_timeout():
    handler, thread = make()
    time.sleep(0.4)
    handler.stop_event.set()
    handler.wake()
    assert stopped_within(thread, 2)
    assert handler.queue_in.timeouts
    assert all(timeout == BaseHandler.IDLE_POLL_S for timeout in handler.queue_in.timeouts)
    assert BaseHandler.IDLE_POLL_S >= 1.0
    # At the old 0.1 s poll this idle window made about four calls.
    assert len(handler.queue_in.timeouts) <= 2


def test_new_work_is_picked_up_without_waiting_for_the_idle_timeout():
    handler, thread = make(idle_poll_s=30.0)
    handler.queue_in.put("hello")
    assert handler.queue_out.get(timeout=1) == "hello"
    handler.stop_event.set()
    handler.wake()
    assert stopped_within(thread, 1)


def test_wake_stops_a_blocked_worker_promptly_and_cleans_up_once():
    handler, thread = make(idle_poll_s=30.0)
    handler.stop_event.set()
    handler.wake()
    assert stopped_within(thread, 1)
    assert handler.cleaned == 1
    assert handler.queue_out.get(timeout=1) == PIPELINE_END


def test_bare_stop_event_still_stops_within_the_idle_timeout():
    handler, thread = make(idle_poll_s=0.2)
    handler.stop_event.set()
    assert stopped_within(thread, 2)
    assert handler.cleaned == 1


def test_late_input_after_bare_stop_is_not_processed():
    handler, thread = make(idle_poll_s=30.0)
    handler.stop_event.set()
    handler.queue_in.put("late input")
    assert stopped_within(thread, 1)
    assert handler.cleaned == 1
    assert handler.queue_out.get_nowait() == PIPELINE_END


def test_wake_does_not_block_on_a_full_input_queue():
    handler = EchoHandler(Event(), Queue(maxsize=1), Queue())
    handler.queue_in.put("pending")
    handler.stop_event.set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            pool.submit(handler.wake).result(timeout=1)
        finally:
            # Unblock the caller even if a regression makes wake() wait for space.
            assert handler.queue_in.get_nowait() == "pending"


def test_thread_manager_stop_wakes_every_idle_worker():
    pairs = [make(idle_poll_s=30.0) for _ in range(3)]
    manager = ThreadManager([handler for handler, _ in pairs])
    manager.threads = [thread for _, thread in pairs]
    started = time.monotonic()
    manager.stop()
    assert time.monotonic() - started < 2
    assert not any(thread.is_alive() for _, thread in pairs)


def test_thread_manager_stop_accepts_handlers_without_wake():
    stop = Event()
    manager = ThreadManager([SimpleNamespace(stop_event=stop)])
    manager.stop()
    assert stop.is_set()


def test_configured_runtime_signal_stop_wakes_handlers():
    handler, thread = make(idle_poll_s=30.0)
    unit = runtime.ConfiguredRuntime(Event())
    unit._events.append(handler.stop_event)
    unit._handlers.append(handler)
    unit._handlers.append(SimpleNamespace())
    started = time.monotonic()
    unit._signal_stop()
    assert handler.stop_event.is_set()
    assert stopped_within(thread, 2)
    assert time.monotonic() - started < 2


@pytest.mark.parametrize("repeat", [2, 3])
def test_repeated_wake_is_harmless(repeat):
    handler, thread = make(idle_poll_s=30.0)
    handler.stop_event.set()
    for _ in range(repeat):
        handler.wake()
    assert stopped_within(thread, 1)
    assert handler.cleaned == 1
