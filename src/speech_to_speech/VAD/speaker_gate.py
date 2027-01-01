"""WeSpeaker ResNet34-LM verification with session-local enrollment state."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_SESSION_LOCK = threading.Lock()
_SESSIONS: dict[str, object] = {}


def _onnx_session(model_path: str | Path):
    path = str(Path(model_path).expanduser().resolve())
    with _SESSION_LOCK:
        session = _SESSIONS.get(path)
        if session is not None:
            return session
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("WeSpeaker model must expose one input and one output.")
        if inputs[0].shape[-1] != 80 or outputs[0].shape[-1] != 256:
            raise ValueError("Expected WeSpeaker fbank input width 80 and embedding width 256.")
        _SESSIONS[path] = session
        logger.info("Loaded shared CPU WeSpeaker model %s", path)
        return session


def _mono_16k(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    waveform = np.asarray(audio)
    if waveform.ndim == 2:
        if waveform.shape[1] <= 8:
            waveform = waveform.mean(axis=1)
        elif waveform.shape[0] <= 8:
            waveform = waveform.mean(axis=0)
        else:
            raise ValueError("Speaker audio must be mono or have a small channel dimension.")
    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if waveform.size and np.max(np.abs(waveform)) > 1.5:
        waveform = waveform / 32768.0
    if sample_rate != 16000:
        from scipy.signal import resample_poly

        divisor = np.gcd(sample_rate, 16000)
        waveform = resample_poly(waveform, 16000 // divisor, sample_rate // divisor).astype(np.float32)
    return np.ascontiguousarray(waveform, dtype=np.float32)


class SpeakerVerificationGate:
    """Compare utterance embeddings with static or first-speaker enrollment."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        enrollment_wav_path: str | Path | None = None,
        threshold: float = 0.65,
        auto_lock_first_speaker: bool = True,
        min_enroll_seconds: float = 1.0,
        min_utterance_seconds: float = 0.4,
        sample_rate: int = 16000,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("speaker_threshold must be between 0 and 1.")
        if min_enroll_seconds <= 0 or min_utterance_seconds < 0:
            raise ValueError("Speaker enrollment durations must be positive.")
        self.session = _onnx_session(model_path)
        self.threshold = threshold
        self.auto_lock_first_speaker = auto_lock_first_speaker
        self.min_enroll_seconds = min_enroll_seconds
        self.min_utterance_seconds = min_utterance_seconds
        self.sample_rate = sample_rate
        self._lock = threading.RLock()
        self._static_enrollment = enrollment_wav_path is not None
        self._enrollment: np.ndarray | None = None
        if enrollment_wav_path is not None:
            import soundfile as sf

            path = Path(enrollment_wav_path).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Speaker enrollment WAV does not exist: {path}")
            audio, sr = sf.read(path, dtype="float32", always_2d=True)
            self._enrollment = self._embedding(_mono_16k(audio, sr))
            logger.info("Loaded static speaker enrollment from %s", path)

    @staticmethod
    def _fbank(audio: np.ndarray) -> np.ndarray:
        import torch
        from torchaudio.compliance.kaldi import fbank

        waveform = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).reshape(1, -1)
        features = fbank(
            waveform,
            num_mel_bins=80,
            sample_frequency=16000,
            frame_length=25.0,
            frame_shift=10.0,
            dither=0.0,
            window_type="hamming",
            use_energy=False,
            snip_edges=True,
        )
        if features.shape[0] == 0:
            return np.empty((0, 80), dtype=np.float32)
        features = features - features.mean(dim=0, keepdim=True)
        return np.ascontiguousarray(features.numpy(), dtype=np.float32)

    def _embedding(self, audio: np.ndarray) -> np.ndarray:
        features = self._fbank(audio)
        if not len(features):
            raise ValueError("Cannot extract a speaker embedding from empty audio.")
        input_meta = self.session.get_inputs()[0]
        embedding = np.asarray(self.session.run(None, {input_meta.name: features[None, :, :]})[0], dtype=np.float32)
        vector = embedding.reshape(-1)
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError("WeSpeaker returned an invalid speaker embedding.")
        return np.ascontiguousarray(vector / norm, dtype=np.float32)

    def is_main_speaker(self, utterance_float32: np.ndarray) -> tuple[bool, float]:
        audio = _mono_16k(utterance_float32, self.sample_rate)
        duration_s = len(audio) / self.sample_rate
        # Short bursts carry too little speaker evidence to reject safely.
        if duration_s < self.min_utterance_seconds:
            return True, 1.0
        candidate = self._embedding(audio)
        with self._lock:
            if self._enrollment is None:
                if self.auto_lock_first_speaker and duration_s >= self.min_enroll_seconds:
                    self._enrollment = candidate
                    logger.info("Locked the first speaker for this Realtime session (%.2fs)", duration_s)
                return True, 1.0
            similarity = float(np.dot(self._enrollment, candidate))
            accepted = similarity >= self.threshold
            if not accepted:
                logger.info("Speaker gate rejected utterance (cosine similarity %.3f)", similarity)
            return accepted, similarity

    def reset_session(self) -> None:
        with self._lock:
            if not self._static_enrollment:
                self._enrollment = None
