"""Tests for the Hailo Whisper STT backend.

The backend runs a Whisper HEF on a Hailo NPU through the HailoRT Python bindings
(`hailo_platform`), which are not on PyPI and need the hardware anyway, so the bindings are
stubbed here and these tests run on any machine.

What is pinned down:

- HEF resolution: an explicit path is used verbatim and a missing one is an error rather
  than a silent download of a different model; the published build is downloaded once and
  reused; an interrupted download leaves nothing behind for a later run to treat as cached.
- Progressive windows are dropped. The NPU runs one turn at a time, so transcribing every
  partial window would queue work ahead of the final transcription the conversation waits on.
- The requested language is reported, and `auto` reports nothing: the Hailo Speech2Text API
  exposes no detected language, so any code would be a guess.
- The registry entry stays lazy and its flags normalize onto `setup()`'s parameters.
"""

from __future__ import annotations

import importlib
import sys
import types
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from speech_to_speech.arguments_classes.hailo_whisper_stt_arguments import (
    HailoWhisperSTTHandlerArguments,
)
from speech_to_speech.backend_registry import STT_BACKENDS
from speech_to_speech.pipeline.messages import TranscriptionFailure, VADAudio


class FakeSegment:
    def __init__(self, text: str) -> None:
        self.text = text
        self.start_sec = 0.0
        self.end_sec = 1.0


class FakeSpeech2TextTask:
    TRANSCRIBE = "transcribe-task"
    TRANSLATE = "translate-task"


class FakeSpeech2Text:
    """Stand-in for hailo_platform.genai.Speech2Text; records generate kwargs."""

    def __init__(self, vdevice, model_path):
        self.vdevice = vdevice
        self.model_path = model_path
        self.calls: list[dict] = []
        self.segments = [FakeSegment(" Hello"), FakeSegment(" there.")]
        self.released = False

    def generate_all_segments(self, **kwargs):
        self.calls.append(kwargs)
        return self.segments

    def release(self):
        self.released = True


class FakeVDeviceParams:
    def __init__(self) -> None:
        self.group_id = None


class FakeVDevice:
    instances: list["FakeVDevice"] = []

    def __init__(self, params):
        self.params = params
        self.released = False
        FakeVDevice.instances.append(self)

    @staticmethod
    def create_params():
        return FakeVDeviceParams()

    def release(self):
        self.released = True


@pytest.fixture
def handler_module(monkeypatch):
    """Import the handler with the HailoRT bindings stubbed out."""
    FakeVDevice.instances.clear()

    fake_platform = types.ModuleType("hailo_platform")
    fake_platform.VDevice = FakeVDevice  # type: ignore[attr-defined]
    fake_genai = types.ModuleType("hailo_platform.genai")
    fake_genai.Speech2Text = FakeSpeech2Text  # type: ignore[attr-defined]
    fake_genai.Speech2TextTask = FakeSpeech2TextTask  # type: ignore[attr-defined]
    fake_platform.genai = fake_genai  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "hailo_platform", fake_platform)
    monkeypatch.setitem(sys.modules, "hailo_platform.genai", fake_genai)
    monkeypatch.delitem(sys.modules, "speech_to_speech.STT.hailo_whisper_handler", raising=False)

    module = importlib.import_module("speech_to_speech.STT.hailo_whisper_handler")

    yield module

    sys.modules.pop("speech_to_speech.STT.hailo_whisper_handler", None)


def make_handler(handler_module, tmp_path: Path, **overrides):
    hef = tmp_path / "Whisper-Base.hef"
    hef.write_bytes(b"hef")
    handler = object.__new__(handler_module.HailoWhisperSTTHandler)
    kwargs = {"hef_path": str(hef), "language": "en"}
    kwargs.update(overrides)
    handler.setup(**kwargs)
    return handler


def vad_audio(mode=None, seconds: float = 1.0):
    return VADAudio(
        audio=np.zeros(int(16000 * seconds), dtype=np.float32),
        mode=mode,
        turn_id="turn_1",
        turn_revision=0,
    )


# --- HEF resolution -----------------------------------------------------------------------


def test_explicit_hef_path_is_used_verbatim(handler_module, tmp_path):
    hef = tmp_path / "custom.hef"
    hef.write_bytes(b"hef")

    assert handler_module.resolve_hef_path("base", str(hef)) == hef


def test_missing_explicit_hef_path_is_an_error(handler_module, tmp_path):
    """A typo must not quietly fetch a different model than the one asked for."""
    with pytest.raises(FileNotFoundError):
        handler_module.resolve_hef_path("base", str(tmp_path / "absent.hef"))


def test_unknown_model_name_lists_the_known_ones(handler_module):
    with pytest.raises(ValueError, match="tiny, base, small, medium"):
        handler_module.resolve_hef_path("large-v3", None)


def test_hef_is_downloaded_once_and_reused(handler_module, tmp_path, monkeypatch):
    monkeypatch.setenv("HAILO_HEF_CACHE", str(tmp_path))
    downloads: list[str] = []

    class FakeResponse:
        def __init__(self, url):
            downloads.append(url)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_bytes(self, chunk_size=None):
            yield b"hef-bytes"

    monkeypatch.setattr(handler_module.httpx, "stream", lambda method, url, **kw: FakeResponse(url))

    first = handler_module.resolve_hef_path("base", None)
    second = handler_module.resolve_hef_path("base", None)

    # Cached under the release, so a later release's same-named HEF is not mistaken for it.
    assert first == second == tmp_path / handler_module.HEF_RELEASE / "Whisper-Base.hef"
    assert first.read_bytes() == b"hef-bytes"
    assert downloads == [handler_module.HEF_URLS["base"]]


def test_interrupted_download_leaves_no_cached_hef(handler_module, tmp_path, monkeypatch):
    """A truncated file left in the cache would be loaded as a valid model by later runs."""
    monkeypatch.setenv("HAILO_HEF_CACHE", str(tmp_path))

    class FailingResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_bytes(self, chunk_size=None):
            yield b"partial"
            raise OSError("connection reset")

    monkeypatch.setattr(handler_module.httpx, "stream", lambda method, url, **kw: FailingResponse())

    with pytest.raises(OSError):
        handler_module.resolve_hef_path("base", None)

    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []


def test_cache_dir_honours_xdg_cache_home(handler_module, tmp_path, monkeypatch):
    monkeypatch.delenv("HAILO_HEF_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    assert handler_module.hef_cache_dir() == tmp_path / "speech-to-speech" / "hailo"


# --- device lifecycle ---------------------------------------------------------------------


def test_vdevice_joins_the_shared_group(handler_module, tmp_path):
    """Independent VDevice handles cannot share the NPU, so every runtime joins one group."""
    make_handler(handler_module, tmp_path)

    assert FakeVDevice.instances[-1].params.group_id == handler_module.SHARED_VDEVICE_GROUP_ID


def test_cleanup_releases_the_model_and_the_device(handler_module, tmp_path):
    handler = make_handler(handler_module, tmp_path)
    model, vdevice = handler.model, handler.vdevice

    handler.cleanup()

    assert model.released
    assert vdevice.released


def test_cleanup_waits_for_an_in_flight_transcription(handler_module, tmp_path):
    """Releasing the model mid-inference leaves the device needing a reset."""
    import threading

    handler = make_handler(handler_module, tmp_path)
    released_during_inference = []
    inference_started = threading.Event()
    finish_inference = threading.Event()

    def slow_generate(**kwargs):
        inference_started.set()
        finish_inference.wait(5)
        released_during_inference.append(handler.model.released)
        return [FakeSegment("done")]

    handler.model.generate_all_segments = slow_generate
    worker = threading.Thread(target=lambda: list(handler.process(vad_audio())))
    worker.start()
    assert inference_started.wait(5)

    cleanup = threading.Thread(target=handler.cleanup)
    cleanup.start()
    finish_inference.set()
    worker.join(10)
    cleanup.join(10)

    assert released_during_inference == [False], "the model was released while inference was running"
    assert handler.model.released if hasattr(handler, "model") else True


def test_cleanup_gives_up_rather_than_releasing_mid_inference(handler_module, tmp_path, monkeypatch, caplog):
    """When the wait expires, leaving the model open beats tearing it down under a running inference."""
    monkeypatch.setattr(handler_module, "CLEANUP_INFERENCE_TIMEOUT_S", 0.05)
    handler = make_handler(handler_module, tmp_path)
    model = handler.model
    handler._inference_lock.acquire()  # stand in for a transcription in progress

    with caplog.at_level("ERROR"):
        handler.cleanup()

    assert not model.released
    assert "may need to be reset" in caplog.text


def test_cleanup_is_safe_before_setup(handler_module):
    """The pipeline calls cleanup() on teardown even when setup() never got far."""
    handler = object.__new__(handler_module.HailoWhisperSTTHandler)

    handler.cleanup()


# --- transcription ------------------------------------------------------------------------


def test_segments_are_joined_into_one_transcription(handler_module, tmp_path):
    handler = make_handler(handler_module, tmp_path)

    outputs = list(handler.process(vad_audio()))

    assert len(outputs) == 1
    assert outputs[0].text == "Hello there."
    assert outputs[0].turn_id == "turn_1"


def test_audio_reaches_the_runtime_as_little_endian_float32(handler_module, tmp_path):
    """The runtime requires mono float32 in [-1, 1) at 16 kHz, little-endian."""
    handler = make_handler(handler_module, tmp_path)

    list(handler.process(vad_audio()))

    audio = handler.model.calls[0]["audio_data"]
    assert audio.dtype == np.dtype("<f4")
    assert audio.ndim == 1


def test_empty_transcription_emits_nothing(handler_module, tmp_path):
    handler = make_handler(handler_module, tmp_path)
    handler.model.segments = [FakeSegment("   ")]

    assert list(handler.process(vad_audio())) == []


@pytest.mark.parametrize(("seconds", "windows"), [(1.0, 1), (10.0, 1), (16.9, 2), (39.9, 4)])
def test_timeout_scales_with_the_number_of_windows(handler_module, tmp_path, seconds, windows):
    """The runtime's timeout covers all windows, which it transcribes one after another."""
    handler = make_handler(handler_module, tmp_path, timeout_ms=15000)

    list(handler.process(vad_audio(seconds=seconds)))

    assert handler.model.calls[0]["timeout_ms"] == 15000 * windows


def test_runtime_failure_is_reported_for_the_turn(handler_module, tmp_path):
    """A silent failure would leave the turn open to absorb the speech that follows."""
    handler = make_handler(handler_module, tmp_path)

    def timed_out(**kwargs):
        raise RuntimeError("generation timed out")

    handler.model.generate_all_segments = timed_out

    outputs = list(handler.process(vad_audio()))

    assert len(outputs) == 1
    assert isinstance(outputs[0], TranscriptionFailure)
    assert "generation timed out" in outputs[0].message
    assert (outputs[0].turn_id, outputs[0].turn_revision) == ("turn_1", 0)


def test_progressive_windows_are_dropped(handler_module, tmp_path):
    """The NPU runs one turn at a time; partial windows would delay the final transcription."""
    handler = make_handler(handler_module, tmp_path)

    assert handler.should_process_input(vad_audio(mode="progressive")) is False
    assert handler.should_process_input(vad_audio(mode="final")) is True


# --- language policy ----------------------------------------------------------------------


def test_requested_language_is_forwarded_and_reported(handler_module, tmp_path):
    handler = make_handler(handler_module, tmp_path, language="de")

    outputs = list(handler.process(vad_audio()))

    assert handler.model.calls[0]["language"] == "de"
    assert outputs[0].language_code == "de"


@pytest.mark.parametrize("requested", ["auto", "AUTO", " auto ", None])
def test_auto_detects_and_reports_no_language(handler_module, tmp_path, requested):
    """The Hailo API exposes no detected language, so reporting one would be a guess."""
    handler = make_handler(handler_module, tmp_path, language=requested)

    outputs = list(handler.process(vad_audio()))

    assert handler.model.calls[0]["language"] is None
    assert outputs[0].language_code is None


def test_translate_task_is_selected_by_name(handler_module, tmp_path):
    handler = make_handler(handler_module, tmp_path, task="translate")

    list(handler.process(vad_audio()))

    assert handler.model.calls[0]["task"] == FakeSpeech2TextTask.TRANSLATE


def test_declared_languages_match_the_shared_whisper_set(handler_module):
    from speech_to_speech.STT.faster_whisper_handler import SUPPORTED_LANGUAGES as WHISPER_LANGUAGES

    assert handler_module.SUPPORTED_LANGUAGES == WHISPER_LANGUAGES


# --- registry wiring ----------------------------------------------------------------------


def test_small_is_the_default_model():
    """The default must match between the flag and setup(), or a bare call loads another model."""
    import inspect

    from speech_to_speech.STT.hailo_whisper_handler import HailoWhisperSTTHandler

    flag_default = HailoWhisperSTTHandlerArguments().hailo_whisper_model_name
    setup_default = inspect.signature(HailoWhisperSTTHandler.setup).parameters["model_name"].default

    assert flag_default == setup_default == "small"


def test_backend_is_registered_as_an_stt_option():
    spec = STT_BACKENDS["hailo-whisper"]

    assert spec.kind == "stt"
    assert spec.config_type is HailoWhisperSTTHandlerArguments
    assert not spec.capabilities.streams_audio_chunks


def test_factory_keeps_the_handler_module_lazy():
    """Importing the registry must not pull in hailo_platform on machines without it."""
    sys.modules.pop("speech_to_speech.STT.hailo_whisper_handler", None)

    assert STT_BACKENDS["hailo-whisper"].create_handler is not None
    assert "speech_to_speech.STT.hailo_whisper_handler" not in sys.modules


def test_flags_normalize_onto_setup_parameters(handler_module):
    """Every prefixed flag must land on a parameter `setup()` actually accepts."""
    import inspect

    config = STT_BACKENDS["hailo-whisper"].normalize(HailoWhisperSTTHandlerArguments())
    accepted = set(inspect.signature(handler_module.HailoWhisperSTTHandler.setup).parameters)

    assert set(config) <= accepted
    assert {field.name for field in fields(HailoWhisperSTTHandlerArguments)} == {
        f"hailo_whisper_{name}" for name in config if name not in ("gen_kwargs", "language")
    } | {"language"}
