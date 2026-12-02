from __future__ import annotations

from queue import Queue
from threading import Event
from time import sleep
from typing import Iterator

from speech_to_speech.baseHandler import BaseHandler
from speech_to_speech.pipeline.messages import PIPELINE_END


class _ChunkingHandler(BaseHandler[int, int]):
    """Yields one output per requested chunk, as a TTS handler yields one per audio block."""

    def process(self, input: int) -> Iterator[int]:
        sleep(0.05)  # only the first output of each input is slow
        yield from range(input)


def _run(*inputs: int) -> tuple[_ChunkingHandler, list[object]]:
    queue_in: Queue = Queue()
    queue_out: Queue = Queue()
    handler = _ChunkingHandler(Event(), queue_in, queue_out)
    for item in (*inputs, PIPELINE_END):
        queue_in.put(item)
    handler.run()
    outputs = []
    while not queue_out.empty():
        outputs.append(queue_out.get_nowait())
    return handler, outputs


def test_handler_reports_the_latest_output_timing():
    # Only the latest duration is kept and read; the old list grew by one float per output.
    handler, outputs = _run(3)

    assert outputs == [0, 1, 2, PIPELINE_END]
    # The first output waited 50 ms; the last one did not.
    assert 0.0 <= handler.last_time < 0.05
