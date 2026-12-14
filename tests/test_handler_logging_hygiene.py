"""Handlers must not configure the root logger or write to stdout via print().

Library modules that call ``logging.basicConfig`` at import time reconfigure the
host application's logging (level, format, handlers). Secondary STT/TTS handlers
historically did this, and used ``print`` for setup/cleanup messages. These tests
pin the hygiene contract used by the rest of the package: module loggers only,
no import-time root configuration.
"""

from __future__ import annotations

import ast
import importlib
import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"

_HANDLERS_WITH_FORMER_BASIC_CONFIG = [
    "speech_to_speech/STT/paraformer_handler.py",
    "speech_to_speech/TTS/facebookmms_handler.py",
    "speech_to_speech/TTS/chatTTS_handler.py",
]

_HANDLERS_WITH_FORMER_PRINT = [
    "speech_to_speech/STT/paraformer_handler.py",
    "speech_to_speech/STT/faster_whisper_handler.py",
]


@pytest.mark.parametrize(
    "relative_path, forbidden",
    [(path, "logging.basicConfig") for path in _HANDLERS_WITH_FORMER_BASIC_CONFIG]
    + [(path, "print") for path in _HANDLERS_WITH_FORMER_PRINT],
)
def test_handler_avoids_global_logging_and_print(relative_path, forbidden):
    tree = ast.parse((_SRC_ROOT / relative_path).read_text(encoding="utf-8"))
    calls = [ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert forbidden not in calls


@pytest.mark.parametrize("relative_path", _HANDLERS_WITH_FORMER_BASIC_CONFIG)
def test_handler_import_does_not_configure_root_logging(relative_path, monkeypatch):
    sentinel = MagicMock()
    monkeypatch.setattr(logging, "basicConfig", sentinel)
    if relative_path.endswith("chatTTS_handler.py"):
        monkeypatch.setitem(sys.modules, "ChatTTS", MagicMock())
    module_name = relative_path.removesuffix(".py").replace("/", ".")
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    importlib.import_module(module_name)
    sentinel.assert_not_called()


def test_paraformer_setup_logs_model_name_instead_of_printing(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from speech_to_speech.STT.paraformer_handler import ParaformerSTTHandler

    fake_model = MagicMock()
    fake_model.generate.return_value = [{"text": "warmup"}]
    fake_auto_model = MagicMock(return_value=fake_model)
    fake_funasr = MagicMock()
    fake_funasr.AutoModel = fake_auto_model
    monkeypatch.setitem(sys.modules, "funasr", fake_funasr)

    handler = object.__new__(ParaformerSTTHandler)
    with caplog.at_level(logging.INFO, logger="speech_to_speech.STT.paraformer_handler"):
        handler.setup(model_name="paraformer-zh", device="cpu")

    assert "Loading Paraformer STT model: paraformer-zh" in caplog.text
    fake_auto_model.assert_called_once_with(model="paraformer-zh", device="cpu")


def test_faster_whisper_cleanup_logs_instead_of_printing(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", MagicMock())
    sys.modules.pop("speech_to_speech.STT.faster_whisper_handler", None)
    from speech_to_speech.STT.faster_whisper_handler import FasterWhisperSTTHandler

    handler = object.__new__(FasterWhisperSTTHandler)
    handler.model = object()

    with caplog.at_level(logging.INFO, logger="speech_to_speech.STT.faster_whisper_handler"):
        handler.cleanup()

    assert "Stopping FasterWhisperSTTHandler" in caplog.text
    assert not hasattr(handler, "model")
