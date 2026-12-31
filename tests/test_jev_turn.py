import sys
from dataclasses import astuple
from pathlib import Path
from queue import Queue
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from speech_to_speech.arguments_classes.vad_arguments import VADHandlerArguments
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.VAD.smart_turn import MAX_AUDIO_SECONDS, MODEL_SAMPLE_RATE
from speech_to_speech.VAD.vad_handler import VADHandler


def _handler(monkeypatch, **settings):
    model = SimpleNamespace(reset_states=lambda: None)
    monkeypatch.setattr(torch.hub, "load", lambda *_args, **_kwargs: (model, None))
    handler = object.__new__(VADHandler)
    handler.setup(Event(), SpeculativeTurnTracker(), text_output_queue=Queue(), **settings)
    return handler


def _install_sdk(monkeypatch, results):
    loads, recordings = [], []
    responses = iter([0.0, *results])
    scorer = object()

    def load_tiny(path):
        loads.append(Path(path))
        return scorer

    def score_pcm(score, pcm):
        assert score is scorer
        recordings.append(np.frombuffer(pcm, dtype="<i2"))
        return next(responses)

    sdk = SimpleNamespace(load_tiny=load_tiny, score_pcm=score_pcm)
    monkeypatch.setitem(sys.modules, "qwen_audio_jev.turn_completion", sdk)
    return loads, recordings


def test_jev_loads_once_and_uses_existing_reopen_windows(monkeypatch, tmp_path):
    loads, recordings = _install_sdk(monkeypatch, [0.8, 0.81, float("nan")])
    handler = _handler(
        monkeypatch, smart_turn_backend="jev", smart_turn_model_path=str(tmp_path), smart_turn_threshold=0.8
    )
    np.testing.assert_array_equal(recordings.pop(), np.zeros(MODEL_SAMPLE_RATE))  # warmup
    audio = np.array([-2.0, -0.5, 0, 0.5, 1.0, 2.0], dtype=np.float32)
    assert handler._smart_turn_timing_ms(audio) == (2000, 600)
    assert handler._last_smart_turn_status == "incomplete"
    assert handler._smart_turn_timing_ms(audio) == (800, 0)
    assert handler._last_smart_turn_status == "complete"
    assert handler._smart_turn_timing_ms(audio) == (800, 0)
    assert handler._last_smart_turn_status == "failed"
    assert loads == [tmp_path]
    np.testing.assert_array_equal(recordings[0], [-32768, -16384, 0, 16384, 32767, 32767])


def test_jev_keeps_latest_audio_and_resamples_without_padding(monkeypatch, tmp_path):
    _, recordings = _install_sdk(monkeypatch, [0.1, 0.9])
    handler = _handler(monkeypatch, smart_turn_backend="jev", smart_turn_model_path=str(tmp_path))
    recordings.clear()  # discard warmup
    analyzer = handler.smart_turn_analyzer
    limit = MODEL_SAMPLE_RATE * MAX_AUDIO_SECONDS
    audio = np.zeros(limit + 1, dtype=np.float32)
    audio[0], audio[-1] = 1, -1
    analyzer.predict(audio, sample_rate=MODEL_SAMPLE_RATE)
    assert recordings[0].size == limit
    assert not recordings[0][0] and recordings[0][-1] == -32768
    analyzer.predict(np.ones(8000, dtype=np.float32), sample_rate=8000)
    assert recordings[1].size == MODEL_SAMPLE_RATE
    for bad in (np.zeros((2, 400)), np.array([]), np.array([np.nan])):
        with pytest.raises(ValueError):
            analyzer.predict(bad)
    assert len(recordings) == 2


def test_jev_requires_an_explicit_local_model_and_sdk(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "qwen_audio_jev.turn_completion", None)
    with pytest.raises(ValueError, match="smart_turn_model_path"):
        _handler(monkeypatch, smart_turn_backend="jev")
    with pytest.raises(FileNotFoundError, match="Jev"):
        _handler(monkeypatch, smart_turn_backend="jev", smart_turn_model_path=str(tmp_path / "missing"))
    with pytest.raises(ImportError, match="qwen-audio-jev"):
        _handler(monkeypatch, smart_turn_backend="jev", smart_turn_model_path=str(tmp_path))


def test_default_and_disabled_modes_do_not_require_jev(monkeypatch):
    monkeypatch.setitem(sys.modules, "qwen_audio_jev.turn_completion", None)
    sentinel = object()
    monkeypatch.setattr("speech_to_speech.VAD.smart_turn.SmartTurnAnalyzer", lambda **kwargs: sentinel)
    assert VADHandlerArguments().smart_turn_backend == "smart-turn"
    assert _handler(monkeypatch).smart_turn_analyzer is sentinel
    assert _handler(monkeypatch, smart_turn=False, smart_turn_backend="jev").smart_turn_analyzer is None
    with pytest.raises(ValueError, match="smart_turn_backend"):
        _handler(monkeypatch, smart_turn_backend="unknown")


def test_existing_positional_turn_arguments_keep_their_meaning():
    prefix = astuple(VADHandlerArguments())[:23]
    args = VADHandlerArguments(*prefix, "existing.onnx", 0.7, 1900, 450, 2, 256)
    assert args.smart_turn_model_path == "existing.onnx"
    assert args.smart_turn_threshold == 0.7
    assert args.barge_in_min_confident_speech_ms == 256
    assert args.smart_turn_backend == "smart-turn"
