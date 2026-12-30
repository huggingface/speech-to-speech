from __future__ import annotations

import numpy as np
import pytest

from speech_to_speech.pipeline.messages import PartialTranscription, Transcription, VADAudio
from speech_to_speech.pipeline.turn_latency import TurnLatencyStore
from speech_to_speech.STT import paraformer_handler, sense_voice_handler
from tests.test_paraformer_transcription_events import _handler as _paraformer_handler
from tests.test_sense_voice_transcription_events import _handler as _sensevoice_handler


def _vad_audio(mode: str = "final") -> VADAudio:
    return VADAudio(
        audio=np.zeros(16000, dtype=np.float32),
        mode=mode,
        turn_id="turn_1",
        turn_revision=2,
        created_at_s=124.0,
        speech_end_at_s=123.0,
    )


@pytest.fixture(autouse=True)
def _quiet_consoles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paraformer_handler.console, "print", lambda *args, **kwargs: None)
    monkeypatch.setattr(sense_voice_handler.console, "print", lambda *args, **kwargs: None)
    monkeypatch.setattr(paraformer_handler.torch.mps, "empty_cache", lambda: None)


@pytest.mark.parametrize(
    "module,make_handler",
    [
        (paraformer_handler, _paraformer_handler),
        (sense_voice_handler, _sensevoice_handler),
    ],
)
@pytest.mark.parametrize("mode,event_type", [("final", Transcription), ("progressive", PartialTranscription)])
def test_provider_latency_measures_final_generation(monkeypatch, module, make_handler, mode, event_type):
    now = 100.0
    monkeypatch.setattr(module, "perf_counter", lambda: now)
    handler = make_handler()
    store = handler.turn_latency_store = TurnLatencyStore()
    tracker = store.get_or_create_for_turn("turn_1", 2)
    target, method = (handler.model, "generate") if module is paraformer_handler else (handler, "_generate")
    generate = getattr(target, method)

    def timed_generate(*args, **kwargs):
        nonlocal now
        now += 0.15
        return generate(*args, **kwargs)

    monkeypatch.setattr(target, method, timed_generate)
    (event,) = handler.process(_vad_audio(mode))
    assert isinstance(event, event_type)
    assert tracker.stt_s == (pytest.approx(0.15) if mode == "final" else None)
