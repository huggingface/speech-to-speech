import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

from speech_to_speech.pipeline.messages import PartialTranscription, Transcription, VADAudio
from speech_to_speech.STT import paraformer_handler
from speech_to_speech.STT.paraformer_handler import ParaformerSTTHandler


class _FakeParaformerModel:
    def generate(self, audio):
        return [{"text": " 今 天 天 气 不 错 "}]


def _handler(*, language: str = "zh", device: str = "cpu"):
    handler = object.__new__(ParaformerSTTHandler)
    handler.model = _FakeParaformerModel()
    handler.language = language
    handler.device = device
    return handler


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        ("paraformer-zh", "zh"),
        ("paraformer-en", "en"),
        ("funasr/paraformer-en", "en"),
        ("paraformer-zh-streaming", "zh"),
        ("iic/speech_paraformer-large-vad-punc_asr_nat-en-16k-common-vocab10020", "en"),
        ("/models/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online", "zh"),
        ("paraformer", "zh"),
    ],
)
def test_setup_extracts_language_from_model_name(monkeypatch, model_name, expected):
    fake_model = MagicMock()
    fake_model.generate.return_value = [{"text": "warmup"}]
    fake_funasr = MagicMock()
    fake_funasr.AutoModel = MagicMock(return_value=fake_model)
    monkeypatch.setitem(sys.modules, "funasr", fake_funasr)
    monkeypatch.setattr(paraformer_handler.torch.mps, "empty_cache", lambda: None)

    handler = object.__new__(ParaformerSTTHandler)
    handler.setup(model_name=model_name, device="cpu")

    assert handler.language == expected


@pytest.mark.parametrize("model_name", ["paraformer-zh", "funasr/paraformer-en", "TMPDIR/paraformer-zh"])
def test_setup_passes_the_full_checkpoint_to_funasr(monkeypatch, tmp_path, model_name):
    """#929: a local directory or namespaced ID must reach FunASR unchanged."""
    model_name = model_name.replace("TMPDIR", str(tmp_path))
    fake_model = MagicMock()
    fake_model.generate.return_value = [{"text": "warmup"}]
    fake_funasr = MagicMock()
    fake_funasr.AutoModel = MagicMock(return_value=fake_model)
    monkeypatch.setitem(sys.modules, "funasr", fake_funasr)

    handler = object.__new__(ParaformerSTTHandler)
    handler.setup(model_name=model_name, device="cpu")

    fake_funasr.AutoModel.assert_called_once_with(model=model_name, device="cpu")


def test_progressive_paraformer_transcription_is_partial(monkeypatch):
    monkeypatch.setattr(paraformer_handler.console, "print", lambda *args, **kwargs: None)
    monkeypatch.setattr(paraformer_handler.torch.mps, "empty_cache", lambda: None)

    result = list(
        _handler().process(
            VADAudio(
                audio=np.zeros(16000, dtype=np.float32),
                mode="progressive",
                turn_id="turn_1",
                turn_revision=2,
            )
        )
    )

    assert len(result) == 1
    assert isinstance(result[0], PartialTranscription)
    assert result[0].text == "今天天气不错"
    assert result[0].turn_id == "turn_1"
    assert result[0].turn_revision == 2
    assert not hasattr(result[0], "language_code")


def test_final_paraformer_transcription_is_final(monkeypatch):
    monkeypatch.setattr(paraformer_handler.console, "print", lambda *args, **kwargs: None)
    monkeypatch.setattr(paraformer_handler.torch.mps, "empty_cache", lambda: None)

    result = list(
        _handler().process(
            VADAudio(
                audio=np.zeros(16000, dtype=np.float32),
                mode="final",
                turn_id="turn_1",
                turn_revision=2,
                created_at_s=124.0,
                speech_end_at_s=123.0,
            )
        )
    )

    assert len(result) == 1
    assert isinstance(result[0], Transcription)
    assert result[0].text == "今天天气不错"
    assert result[0].language_code == "zh"
    assert result[0].turn_id == "turn_1"
    assert result[0].turn_revision == 2
    assert result[0].speech_stopped_at_s == 123.0


def test_final_paraformer_transcription_uses_english_checkpoint_language(monkeypatch):
    monkeypatch.setattr(paraformer_handler.console, "print", lambda *args, **kwargs: None)
    monkeypatch.setattr(paraformer_handler.torch.mps, "empty_cache", lambda: None)

    result = list(
        _handler(language="en").process(
            VADAudio(
                audio=np.zeros(16000, dtype=np.float32),
                mode="final",
            )
        )
    )

    assert result[0].language_code == "en"


def test_paraformer_skips_mps_cache_clear_on_cpu(monkeypatch):
    monkeypatch.setattr(paraformer_handler.console, "print", lambda *args, **kwargs: None)

    def fail_if_called():
        raise AssertionError("torch.mps.empty_cache should not run on cpu")

    monkeypatch.setattr(paraformer_handler.torch.mps, "empty_cache", fail_if_called)

    result = list(
        _handler(device="cpu").process(
            VADAudio(
                audio=np.zeros(16000, dtype=np.float32),
                mode="final",
            )
        )
    )

    assert len(result) == 1
    assert isinstance(result[0], Transcription)


@pytest.mark.parametrize("mode", ["progressive", "final"])
@pytest.mark.parametrize(
    ("language", "model_text", "expected"),
    [
        # FunASR's Chinese timestamp path joins every token with a space; its
        # plain path does not. Both should produce compact Chinese and digits
        # while keeping English word boundaries.
        ("zh", " 今 天 天 气 不 错 ", "今天天气不错"),
        ("zh", "今天天气不错", "今天天气不错"),
        ("zh", "hello world how are you", "hello world how are you"),
        ("zh", "我 喜 欢 python 编 程", "我喜欢python编程"),
        ("zh", "我 喜 欢 machine learning 编 程", "我喜欢machine learning编程"),
        ("zh", "我 有 3 个", "我有3个"),
        ("zh", "我 有 3 4 个", "我有34个"),
        ("zh", "我有34个", "我有34个"),
        ("zh", "我 有 1 0 0 个", "我有100个"),
        ("zh", "3 . 1 4", "3.14"),
        ("zh", "今 天 ， 好 。", "今天，好。"),
        ("zh", "今天，好。", "今天，好。"),
        ("zh", "i have 3 apples", "i have 3 apples"),
        ("zh", "hello, world", "hello, world"),
        ("zh", "yes. next question", "yes. next question"),
        ("zh", "café au lait", "café au lait"),
        # FunASR's English SentencePiece checkpoints render spaces directly.
        ("en", " hello world how are you ", "hello world how are you"),
        ("en", "hello, world", "hello, world"),
        ("en", "yes. next question", "yes. next question"),
        ("en", "i have 3 apples", "i have 3 apples"),
        ("en", "café au lait", "café au lait"),
        ("en", "1 2 3", "1 2 3"),
    ],
)
def test_paraformer_preserves_english_spaces_and_compacts_chinese_tokens(
    monkeypatch, mode, language, model_text, expected
):
    monkeypatch.setattr(paraformer_handler.console, "print", lambda *args, **kwargs: None)
    handler = _handler(language=language)
    handler.model = MagicMock()
    handler.model.generate.return_value = [{"text": model_text}]

    result = list(handler.process(VADAudio(audio=np.zeros(16000, dtype=np.float32), mode=mode)))

    assert result[0].text == expected
