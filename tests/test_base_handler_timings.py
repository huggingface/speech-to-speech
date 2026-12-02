from __future__ import annotations

from queue import Queue
from threading import Event
from typing import Iterator

import pytest

from speech_to_speech import baseHandler
from speech_to_speech.baseHandler import BaseHandler
from speech_to_speech.pipeline.messages import PIPELINE_END


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class _SteppingHandler(BaseHandler[int, int]):
    """Advances a fake clock before each output and records the timing seen at emission."""

    def setup(self, clock: _Clock, steps: list[float]) -> None:
        self.clock = clock
        self.steps = steps
        self.seen: list[float] = []

    def process(self, input: int) -> Iterator[int]:
        for index, step in enumerate(self.steps):
            self.clock.now += step
            yield index

    def before_emit_output(self, output: int) -> None:
        self.seen.append(self.last_time)


def test_handler_keeps_only_the_latest_output_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock()
    monkeypatch.setattr(baseHandler, "perf_counter", clock)
    queue_in: Queue = Queue()
    queue_out: Queue = Queue()
    handler = _SteppingHandler(Event(), queue_in, queue_out, setup_kwargs={"clock": clock, "steps": [0.25, 0.5]})
    assert handler.last_time == 0.0

    queue_in.put(1)
    queue_in.put(PIPELINE_END)
    handler.run()

    assert [queue_out.get_nowait() for _ in range(3)] == [0, 1, PIPELINE_END]
    assert handler.seen == [0.25, 0.5]
    assert handler.last_time == 0.5
    # The per-output history that grew for the server's lifetime is gone.
    assert not hasattr(handler, "_times")
