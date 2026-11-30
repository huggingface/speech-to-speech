from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from speech_to_speech.pipeline.messages import TTSInput
from speech_to_speech.pipeline.turn_latency import TurnLatencyStore


class _FakeChat:
    class InferCodeParams:
        def __init__(self, **_kwargs: Any) -> None:
            pass


def _tone(samples: int = 24000) -> np.ndarray:
    return (0.3 * np.sin(np.arange(samples) / 50)).astype(np.float32)


@pytest.fixture
def chattts_modules(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "ChatTTS", SimpleNamespace(Chat=_FakeChat))
    from speech_to_speech.pipeline.console import console
    from speech_to_speech.TTS import chatTTS_handler
    from speech_to_speech.TTS.chatTTS_handler import ChatTTSHandler

    monkeypatch.setattr(console, "print", lambda *_a, **_k: None)
    return chatTTS_handler, ChatTTSHandler


def _handler(ChatTTSHandler, *, stream: bool, infer):
    handler = object.__new__(ChatTTSHandler)
    handler.stream = stream
    handler.chunk_size = 512
    handler.device = "cpu"
    handler.cancel_scope = None
    handler.speculative_turns = None
    handler.params_infer_code = None
    handler.model = SimpleNamespace(infer=infer)
    return handler


@pytest.mark.parametrize("stream", [False, True])
def test_latency_starts_at_provider_audio_and_survives_later_segments(monkeypatch, chattts_modules, stream):
    module, handler_type = chattts_modules
    now = 100.0
    monkeypatch.setattr("speech_to_speech.pipeline.turn_latency.perf_counter", lambda: now)

    original_push = module.soxr.ResampleStream.resample_chunk

    def slow_push(self, pcm, **kwargs):
        nonlocal now
        now += 0.35
        return original_push(self, pcm, **kwargs)

    def slow_resample(chunk, *, orig_sr, target_sr):
        nonlocal now
        now += 0.35
        return chunk[: int(len(chunk) * target_sr / orig_sr)]

    def streaming_chunks():
        nonlocal now
        now += provider_delay
        yield [_tone()]
        now += 0.85
        yield [_tone(12000)]

    def infer(*args, **kwargs):
        nonlocal now
        if stream:
            return streaming_chunks()
        now += provider_delay
        return [_tone()]

    monkeypatch.setattr(module.soxr.ResampleStream, "resample_chunk", slow_push)
    monkeypatch.setattr(module, "librosa", SimpleNamespace(resample=slow_resample))
    handler = _handler(handler_type, stream=stream, infer=infer)
    store = handler.turn_latency_store = TurnLatencyStore()
    tracker = store.get_or_create_response("resp-1", turn_id="turn_1", turn_revision=0)
    for text, provider_delay in [("hello", 0.05), ("later", 0.50)]:
        item = TTSInput(text=text, response_key="resp-1", turn_id="turn_1", turn_revision=0, speech_stopped_at_s=99)
        assert list(handler.process(item))
        assert tracker.tts_ttfa_s == pytest.approx(0.05)
        assert tracker.e2e_s == pytest.approx(1.40)
        now += 30


def test_empty_provider_chunk_leaves_latency_unset(monkeypatch, chattts_modules):
    chatTTS_handler, ChatTTSHandler = chattts_modules
    clock = [1.0]
    monkeypatch.setattr("speech_to_speech.pipeline.turn_latency.perf_counter", lambda: clock[0])

    handler = _handler(
        ChatTTSHandler, stream=True, infer=lambda *args, **kwargs: iter([[np.empty(0, dtype=np.float32)]])
    )
    store = handler.turn_latency_store = TurnLatencyStore()
    tracker = store.get_or_create_response("resp-3", turn_id="turn_3", turn_revision=0)

    assert list(handler.process(TTSInput(text="x", response_key="resp-3", speech_stopped_at_s=0.5))) == []
    assert tracker.tts_ttfa_s is None
    assert tracker.e2e_s is None
