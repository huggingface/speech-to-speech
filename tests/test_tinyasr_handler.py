"""Unit tests for TinyASRSTTHandler shared singleton pool and edge-case handling."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from threading import Event

import numpy as np
import pytest

from speech_to_speech.pipeline.messages import Transcription, VADAudio
from speech_to_speech.STT.tinyasr_handler import TinyASRSTTHandler

REPO_ROOT = Path(__file__).resolve().parents[1]
TINYASR_LIB = REPO_ROOT / "assets" / "lib" / "libtinyasr.so"
TINYASR_MODEL = REPO_ROOT / "assets" / "models" / "tinyasr" / "en-ru-uk.tzf"
TINYASR_VAD = REPO_ROOT / "assets" / "models" / "tinyasr" / "silero_vad.onnx"


def _make_handler(language: str = "en") -> TinyASRSTTHandler:
    return TinyASRSTTHandler(
        Event(),
        Queue(),
        Queue(),
        setup_kwargs={
            "lib_path": str(TINYASR_LIB),
            "model_path": str(TINYASR_MODEL),
            "vad_path": str(TINYASR_VAD),
            "language": language,
            "beam_size": 1,
            "num_threads": 1,
            "max_concurrent_decodes": 2,
        },
    )


def _vad_audio(audio: np.ndarray, *, mode: str = "final", turn_id: str = "t1") -> VADAudio:
    return VADAudio(audio=audio, mode=mode, turn_id=turn_id, turn_revision=1)


@pytest.fixture(scope="module")
def tinyasr_assets_available():
    if not (TINYASR_LIB.is_file() and TINYASR_MODEL.is_file() and TINYASR_VAD.is_file()):
        pytest.skip("TinyASR native library or model assets not present")


class TestTinyASRSTTHandler:
    def test_setup_validation(self):
        with pytest.raises(ValueError, match="tinyasr_model_path"):
            TinyASRSTTHandler(Event(), Queue(), Queue())
        with pytest.raises(ValueError, match="non-negative"):
            TinyASRSTTHandler(
                Event(),
                Queue(),
                Queue(),
                setup_kwargs={
                    "model_path": str(TINYASR_MODEL),
                    "vad_path": str(TINYASR_VAD),
                    "beam_size": -1,
                },
            )

    def test_shared_singleton_model_pool_reuse(self, tinyasr_assets_available):
        h1 = _make_handler("en")
        h2 = _make_handler("en")
        assert h1.models is h2.models
        assert "en" in h1.models.languages

    def test_short_and_silent_audio_without_raising(self, tinyasr_assets_available):
        handler = _make_handler("en")
        # Ultra-short (< 0.15s) returns empty Transcription.
        short = np.zeros(int(0.05 * 16000), dtype=np.float32)
        results = list(handler.process(_vad_audio(short)))
        assert len(results) == 1
        assert isinstance(results[0], Transcription)
        assert results[0].text == ""

        # Empty array also returns empty Transcription.
        empty = np.zeros(0, dtype=np.float32)
        results = list(handler.process(_vad_audio(empty)))
        assert len(results) == 1
        assert isinstance(results[0], Transcription)
        assert results[0].text == ""

        # Progressive mode yields nothing.
        assert list(handler.process(_vad_audio(np.zeros(16000, dtype=np.float32), mode="progressive"))) == []

    def test_concurrent_calls_from_threads(self, tinyasr_assets_available):
        handler = _make_handler("en")
        silence = np.zeros(16000, dtype=np.float32)

        def run_one(idx: int) -> list[object]:
            return list(handler.process(_vad_audio(silence, turn_id=f"turn-{idx}")))

        with ThreadPoolExecutor(max_workers=4) as pool:
            all_results = list(pool.map(run_one, range(4)))

        for res in all_results:
            assert len(res) == 1
            assert isinstance(res[0], Transcription)
