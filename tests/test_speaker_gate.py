"""Unit tests for Hush ONNX denoiser, SpeakerVerificationGate, and visual engagement gates."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

from speech_to_speech.VAD.onnx_denoiser import OnnxStreamingDenoiser
from speech_to_speech.VAD.speaker_gate import SpeakerVerificationGate
from speech_to_speech.VAD.visual_gate import AlwaysEngagedGate, VisualEngagementGate

REPO_ROOT = Path(__file__).resolve().parents[1]
HUSH_MODEL_DIR = REPO_ROOT / "assets" / "models" / "hush"
HUSH_LIB_PATH = REPO_ROOT / "assets" / "lib" / "libweya_nc.so"


class TestOnnxStreamingDenoiser:
    @pytest.fixture
    def denoiser(self):
        if not HUSH_LIB_PATH.is_file() or not any(HUSH_MODEL_DIR.glob("*.tar.gz")):
            pytest.skip("Hush native library or model bundle not present")
        instance = OnnxStreamingDenoiser(HUSH_MODEL_DIR, library_path=HUSH_LIB_PATH, sample_rate=16000, strength=0.85)
        yield instance
        instance.close()

    def test_preserves_byte_length_for_silero_chunks(self, denoiser):
        rng = np.random.default_rng(0)
        for _ in range(5):
            pcm = rng.integers(-10000, 10000, size=512, dtype="<i2").tobytes()
            out = denoiser.process_pcm16(pcm)
            assert isinstance(out, bytes)
            assert len(out) == len(pcm)

    def test_preserves_byte_length_for_subframe_and_empty_chunks(self, denoiser):
        assert denoiser.process_pcm16(b"") == b""
        for samples in (73, 160, 250, 321):
            pcm = np.zeros(samples, dtype="<i2").tobytes()
            out = denoiser.process_pcm16(pcm)
            assert len(out) == len(pcm)

    def test_reset_clears_pending_state(self, denoiser):
        chunk = (np.sin(np.linspace(0, 20 * np.pi, 200)) * 8000).astype("<i2").tobytes()
        first = denoiser.process_pcm16(chunk)
        denoiser.reset()
        assert denoiser._pending.size == 0
        after_reset = denoiser.process_pcm16(chunk)
        assert len(after_reset) == len(first)

    def test_validation_errors(self):
        with pytest.raises(ValueError, match="16 kHz"):
            OnnxStreamingDenoiser(HUSH_MODEL_DIR, library_path=HUSH_LIB_PATH, sample_rate=8000)
        with pytest.raises(ValueError, match="denoiser_strength"):
            OnnxStreamingDenoiser(HUSH_MODEL_DIR, library_path=HUSH_LIB_PATH, strength=1.5)

    def test_odd_byte_length_raises(self, denoiser):
        with pytest.raises(ValueError, match="even number of bytes"):
            denoiser.process_pcm16(b"\x00\x01\x02")


class TestSpeakerVerificationGate:
    @staticmethod
    def _unit_vec(index: int, dim: int = 256) -> np.ndarray:
        vec = np.zeros(dim, dtype=np.float32)
        vec[index] = 1.0
        return vec

    @staticmethod
    def _audio(seconds: float, sample_rate: int = 16000) -> np.ndarray:
        return np.zeros(int(seconds * sample_rate), dtype=np.float32)

    def test_short_utterance_always_accepted(self):
        with patch("speech_to_speech.VAD.speaker_gate._onnx_session", return_value=MagicMock()):
            gate = SpeakerVerificationGate("unused.onnx", min_utterance_seconds=0.4)
            with patch.object(gate, "_embedding", side_effect=AssertionError("should not embed short audio")):
                accepted, score = gate.is_main_speaker(self._audio(0.2))
        assert accepted is True
        assert score == 1.0

    def test_dynamic_lock_on_and_reset_session(self):
        speaker_a = self._unit_vec(0)
        speaker_b = self._unit_vec(1)
        embeddings = iter([speaker_a, speaker_a, speaker_b, speaker_b, speaker_b])

        with patch("speech_to_speech.VAD.speaker_gate._onnx_session", return_value=MagicMock()):
            gate = SpeakerVerificationGate(
                "unused.onnx",
                threshold=0.65,
                auto_lock_first_speaker=True,
                min_enroll_seconds=1.0,
                min_utterance_seconds=0.4,
            )
            with patch.object(gate, "_embedding", side_effect=lambda _audio: next(embeddings)):
                # First utterance >= 1.0s locks speaker A.
                assert gate.is_main_speaker(self._audio(1.2)) == (True, 1.0)
                # Same speaker accepted.
                accepted, sim = gate.is_main_speaker(self._audio(0.6))
                assert accepted is True
                assert sim == pytest.approx(1.0)
                # Different speaker rejected.
                accepted, sim = gate.is_main_speaker(self._audio(0.6))
                assert accepted is False
                assert sim == pytest.approx(0.0)
                # Reset clears dynamic enrollment so speaker B can lock on.
                gate.reset_session()
                assert gate.is_main_speaker(self._audio(1.2)) == (True, 1.0)
                accepted, sim = gate.is_main_speaker(self._audio(0.6))
                assert accepted is True
                assert sim == pytest.approx(1.0)

    def test_static_enrollment_persists_across_reset(self, tmp_path: Path):
        wav_path = tmp_path / "enroll.wav"
        sf.write(wav_path, np.zeros(16000, dtype=np.float32), 16000)

        speaker_a = self._unit_vec(0)
        speaker_b = self._unit_vec(1)
        embeddings = iter([speaker_a, speaker_b, speaker_a])

        with (
            patch("speech_to_speech.VAD.speaker_gate._onnx_session", return_value=MagicMock()),
            patch.object(SpeakerVerificationGate, "_embedding", side_effect=lambda _audio: next(embeddings)),
        ):
            gate = SpeakerVerificationGate("unused.onnx", enrollment_wav_path=wav_path, threshold=0.65)
            gate.reset_session()
            # Static enrollment must survive reset_session().
            accepted, sim = gate.is_main_speaker(self._audio(0.6))
            assert accepted is False
            assert sim == pytest.approx(0.0)
            accepted, sim = gate.is_main_speaker(self._audio(0.6))
            assert accepted is True
            assert sim == pytest.approx(1.0)


class TestVisualGates:
    def test_visual_engagement_gate_toggle(self):
        gate = VisualEngagementGate()
        assert gate.is_engaged() is True
        gate.set_engaged(False)
        assert gate.is_engaged() is False
        gate.set_engaged(True)
        assert gate.is_engaged() is True

        initially_false = VisualEngagementGate(initially_engaged=False)
        assert initially_false.is_engaged() is False

    def test_always_engaged_gate(self):
        gate = AlwaysEngagedGate()
        assert gate.is_engaged() is True
