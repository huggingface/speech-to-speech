"""The whisper STT handler must not write its language into the shared default.

`setup` takes `gen_kwargs: dict[str, Any] = {}`, so every call that omits the
argument receives the same dict object. `setup` then stores `language` in it,
which means the value survives in the default for the life of the process and is
handed to the next handler built without an explicit `gen_kwargs`.
"""

from typing import Any

import pytest
import torch

from speech_to_speech.STT import whisper_stt_handler
from speech_to_speech.STT.whisper_stt_handler import WhisperSTTHandler


class _FakeConfig:
    num_mel_bins = 80


class _FakeModel:
    config = _FakeConfig()

    def to(self, device: str) -> "_FakeModel":
        return self

    def generate(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return torch.zeros((1, 4), dtype=torch.long)


@pytest.fixture
def stub_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the real `setup` run without downloading or loading a model."""
    monkeypatch.setattr(
        whisper_stt_handler.AutoProcessor, "from_pretrained", classmethod(lambda cls, *a, **k: object())
    )
    monkeypatch.setattr(
        whisper_stt_handler.AutoModelForSpeechSeq2Seq,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: _FakeModel()),
    )


def _make_handler(**setup_kwargs: Any) -> WhisperSTTHandler:
    handler = object.__new__(WhisperSTTHandler)
    handler.setup(device="cpu", torch_dtype="float32", **setup_kwargs)
    return handler


@pytest.mark.parametrize("language", [None, "auto", "AUTO", " Auto ", "ja"])
def test_default_generation_options_are_isolated_between_handlers(stub_transformers, language):
    defaults = WhisperSTTHandler.setup.__defaults__[-1]
    assert defaults == {}
    first = _make_handler(language="fr")
    second = _make_handler(language=language)
    assert first.gen_kwargs is not second.gen_kwargs
    assert defaults == {}
    assert first.gen_kwargs == {"language": "fr"}
    if language == "ja":
        assert second.gen_kwargs == {"language": "ja"}
    else:
        assert second.gen_kwargs == {}
        assert second.last_language is None
        if language is not None:
            assert second.start_language == "auto"


@pytest.mark.parametrize("language,options", [("fr", {"max_new_tokens": 128}), ("es", {"num_beams": 1})])
def test_explicit_generation_options_are_copied_before_adding_language(stub_transformers, language, options):
    original = options.copy()
    handler = _make_handler(language=language, gen_kwargs=options)
    assert options == original
    assert handler.gen_kwargs == {**original, "language": language}


def test_english_only_whisper_warms_up_and_transcribes_a_matching_session_hint(stub_transformers, monkeypatch, caplog):
    from types import SimpleNamespace

    import numpy as np
    from openai.types.realtime import RealtimeSessionCreateRequest

    from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
    from speech_to_speech.pipeline.messages import VADAudio

    monkeypatch.setattr(_FakeModel, "generation_config", SimpleNamespace(is_multilingual=False), raising=False)
    calls = []

    def generate(self, features, **kwargs):
        assert "language" not in kwargs and "task" not in kwargs
        calls.append(kwargs)
        return torch.zeros((1, 4), dtype=torch.long)

    monkeypatch.setattr(_FakeModel, "generate", generate)
    handler = _make_handler(language="en", gen_kwargs={"task": "transcribe", "max_new_tokens": 10})
    handler.prepare_model_inputs = lambda audio: audio
    handler.processor = SimpleNamespace(batch_decode=lambda *args, **kwargs: ["Hello"])
    config = RuntimeConfig(
        session=RealtimeSessionCreateRequest(
            type="realtime",
            audio={"input": {"transcription": {"language": "en"}}},
        )
    )
    audio = VADAudio(audio=np.zeros(16000), turn_id="t", turn_revision=0, runtime_config=config)
    (result,) = handler.process(audio)
    assert (result.text, result.language_code) == ("Hello", "en")
    assert "unsupported language" not in caplog.text
    assert calls == [{"max_new_tokens": 10}] * 3  # Two warmup steps and the client request.
