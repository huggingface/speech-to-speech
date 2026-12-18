from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from speech_to_speech.pipeline.messages import TTSInput
from speech_to_speech.TTS import facebookmms_handler
from speech_to_speech.TTS.facebookmms_handler import FacebookMMSTTSHandler


class _FakeVitsModel:
    def __init__(self) -> None:
        self.from_pretrained_kwargs: dict = {}
        self.device = None

    def from_pretrained(self, _name: str, **kwargs):
        self.from_pretrained_kwargs = kwargs
        return self

    def to(self, device):
        self.device = device
        return self


@pytest.mark.parametrize("torch_dtype", ["float32", "float16", "bfloat16"])
def test_setup_loads_the_model_in_the_requested_dtype(monkeypatch: pytest.MonkeyPatch, torch_dtype: str) -> None:
    vits = _FakeVitsModel()
    monkeypatch.setattr(facebookmms_handler, "VitsModel", vits)
    monkeypatch.setattr(facebookmms_handler, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda _name: None))
    monkeypatch.setattr(FacebookMMSTTSHandler, "warmup", lambda self: None)

    handler = object.__new__(FacebookMMSTTSHandler)
    handler.setup(should_listen=None, device="cpu", torch_dtype=torch_dtype)

    assert vits.from_pretrained_kwargs["dtype"] is getattr(torch, torch_dtype)
    assert vits.device == "cpu"


def test_bfloat16_waveform_is_converted_before_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(facebookmms_handler.console, "print", lambda *_a, **_k: None)
    monkeypatch.setattr(
        facebookmms_handler,
        "librosa",
        SimpleNamespace(resample=lambda chunk, *, orig_sr, target_sr: np.asarray(chunk, dtype=np.float32)),
    )
    handler = object.__new__(FacebookMMSTTSHandler)
    handler.stream = True
    handler.chunk_size = 512
    handler.cancel_scope = None
    handler.speculative_turns = None
    handler.language = "en"
    handler._initial_language = "en"
    handler._initial_model_name = None
    handler.model_name = "facebook/mms-tts-eng"
    handler.model = SimpleNamespace(config=SimpleNamespace(sampling_rate=16000))
    waveform = torch.full((1, 1024), 0.25, dtype=torch.bfloat16)
    handler.generate_audio = lambda _text: waveform  # type: ignore[method-assign]

    blocks = list(handler.process(TTSInput(text="hello")))

    assert len(blocks) == 2
    assert all(block.dtype == np.int16 for block in blocks)
    assert int(blocks[0][0]) == 8192
