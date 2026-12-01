from __future__ import annotations

from queue import Queue
from threading import Event
from typing import Iterator

from speech_to_speech.baseHandler import BaseHandler
from speech_to_speech.pipeline.messages import PIPELINE_END


class _ChunkingHandler(BaseHandler[int, int]):
    """Yields one output per requested chunk, as a TTS handler yields one per audio block."""

    def process(self, input: int) -> Iterator[int]:
        yield from range(input)


def test_handler_keeps_only_the_latest_timing_not_one_per_output():
    # Every emitted output appended its duration to a list nobody trimmed; only the last entry is
    # ever read (last_time). A TTS stage emits ~31 blocks per second of speech, so a long-running
    # server held one float per block it had ever sent.
    queue_in: Queue = Queue()
    queue_out: Queue = Queue()
    handler = _ChunkingHandler(Event(), queue_in, queue_out)
    queue_in.put(5_000)
    queue_in.put(3)
    queue_in.put(PIPELINE_END)

    handler.run()

    outputs = []
    while not queue_out.empty():
        outputs.append(queue_out.get_nowait())
    assert outputs == [*range(5_000), *range(3), PIPELINE_END]
    assert len(handler._times) <= 1
    assert handler.last_time >= 0.0
