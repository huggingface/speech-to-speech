from __future__ import annotations

import json
import os
from collections.abc import Iterator
from threading import Event
from time import monotonic
from urllib.parse import urlencode

import numpy as np
import soxr
from websockets.sync.client import connect

from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.messages import TTSInput
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.TTS.pcm_blocks import PCMBlockBuffer
from speech_to_speech.TTS.streaming_text import StreamingTextTTSHandler

_ENDPOINT = "wss://api.trelis.com/v1/audio/speech/stream"


class TrelisTTSHandler(StreamingTextTTSHandler):
    """Bidirectional English speech via https://trelis.com/api/streaming-english-tts/."""

    def setup(
        self,
        should_listen: Event,
        voice: str = "aoife",
        gen_kwargs: dict[str, object] | None = None,
        cancel_scope: CancelScope | None = None,
        speculative_turns: SpeculativeTurnTracker | None = None,
    ) -> None:
        self.cancel_scope = cancel_scope
        self.speculative_turns = speculative_turns
        self._key = os.getenv("TRELIS_API_KEY")
        if not self._key:
            raise ValueError("Set TRELIS_API_KEY to use --tts trelis")
        self._url = _ENDPOINT + "?" + urlencode({"model": "streaming-text-to-speech-1-en", "voice": voice})

    def _synthesize_stream(self, first: TTSInput, text: Iterator[str | None]) -> Iterator[np.ndarray]:
        generation = first.cancel_generation
        if generation is None and self.cancel_scope is not None:
            generation = self.cancel_scope.generation

        def cancelled() -> bool:
            return self.stop_event.is_set() or self._is_stale(generation, first)

        timer = self._latency_timer(first, generation)
        blocks = PCMBlockBuffer(512)
        resampler = soxr.ResampleStream(24000, 16000, 1, dtype="int16", quality="LQ")
        headers = {"Authorization": f"Bearer {self._key}"}
        with connect(self._url, additional_headers=headers, open_timeout=10, close_timeout=0.25) as ws:
            ready = finished = False
            deadline = monotonic() + 30
            while not cancelled():
                if monotonic() > deadline:
                    raise TimeoutError("Timed out waiting for Trelis audio")
                chunk = None
                if ready and not finished:
                    try:
                        chunk = next(text)
                    except StopIteration:
                        if self._discard_stream() or cancelled():
                            return
                        ws.send(json.dumps({"type": "flush"}))
                        ws.send(json.dumps({"type": "end"}))
                        finished = True
                    if cancelled():
                        return
                    if chunk:
                        ws.send(json.dumps({"type": "text", "text": chunk.rstrip() + " "}))
                try:
                    message = ws.recv(timeout=0 if chunk else 0.01)
                except TimeoutError:
                    continue
                if isinstance(message, bytes):
                    if not ready or len(message) % 2:
                        raise ValueError("Invalid Trelis PCM16 frame")
                    if not message:
                        continue
                    deadline = monotonic() + 30
                    timer.first_provider_audio()
                    samples = resampler.resample_chunk(np.frombuffer(message, dtype="<i2"))
                    for block in blocks.push(samples):
                        if cancelled():
                            return
                        yield block
                    continue
                event = json.loads(message)
                if event["type"] == "ready" and event.get("sample_rate") == 24000:
                    ready = True
                elif event["type"] == "done" and finished:
                    if timer.provider_ttfa_s is None:
                        raise RuntimeError("Trelis returned no audio")
                    break
                elif event["type"] in {"ready", "done", "error"}:
                    raise RuntimeError("Trelis speech stream failed or returned an unexpected format")
            if cancelled():
                return
            yield from blocks.push(resampler.resample_chunk(np.empty(0, dtype=np.int16), last=True))
            yield from blocks.flush()
