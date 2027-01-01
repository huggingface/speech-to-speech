"""Per-stream Hush denoising using the project's small native ONNX wrapper.

Hush exposes immutable model weights and independent streaming sessions through
``libweya_nc``.  Its frame API is 160 samples at 16 kHz, while Realtime feeds
Silero 512-sample chunks.  This adapter keeps the native frame clock continuous
and returns exactly the number of samples supplied on every call.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_MODEL_LOCK = threading.Lock()
_MODELS: dict[tuple[str, str], tuple[ctypes.CDLL, int]] = {}


def _default_library_path() -> Path:
    root = Path(__file__).resolve().parents[2]
    candidates = (root / "assets/lib/libweya_nc.so", root / "assets/lib/libweya_nc.dylib")
    return next((path for path in candidates if path.is_file()), candidates[0])


def _bundle_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser().resolve()
    if candidate.is_dir():
        bundles = sorted(candidate.glob("*.tar.gz"))
        if len(bundles) != 1:
            raise FileNotFoundError(f"Expected one Hush .tar.gz model bundle in {candidate}.")
        candidate = bundles[0]
    if not candidate.is_file():
        raise FileNotFoundError(f"Hush model bundle does not exist: {candidate}")
    return candidate


def _load_model(library_path: str | Path, model_path: str | Path) -> tuple[ctypes.CDLL, int]:
    library = Path(library_path).expanduser().resolve()
    bundle = _bundle_path(model_path)
    key = (str(library), str(bundle))
    with _MODEL_LOCK:
        existing = _MODELS.get(key)
        if existing is not None:
            return existing
        if not library.is_file():
            raise FileNotFoundError(f"Hush native library does not exist: {library}")
        lib = ctypes.CDLL(os.fspath(library))
        lib.weya_nc_model_load_from_path.argtypes = [ctypes.c_char_p]
        lib.weya_nc_model_load_from_path.restype = ctypes.c_void_p
        lib.weya_nc_model_free.argtypes = [ctypes.c_void_p]
        lib.weya_nc_model_free.restype = None
        lib.weya_nc_session_create.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_float]
        lib.weya_nc_session_create.restype = ctypes.c_void_p
        lib.weya_nc_session_free.argtypes = [ctypes.c_void_p]
        lib.weya_nc_session_free.restype = None
        lib.weya_nc_get_frame_length.argtypes = [ctypes.c_void_p]
        lib.weya_nc_get_frame_length.restype = ctypes.c_size_t
        lib.weya_nc_process_frame.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
        lib.weya_nc_process_frame.restype = ctypes.c_float
        lib.weya_nc_reset.argtypes = [ctypes.c_void_p]
        lib.weya_nc_reset.restype = None
        handle = lib.weya_nc_model_load_from_path(os.fsencode(bundle))
        if not handle:
            raise RuntimeError(f"Hush could not load model bundle {bundle}.")
        _MODELS[key] = (lib, int(handle))
        logger.info("Loaded shared Hush model bundle %s", bundle)
        return _MODELS[key]


class OnnxStreamingDenoiser:
    """Streaming Hush adapter with one native session and frame state per caller."""

    def __init__(
        self,
        model_dir_or_path: str | Path,
        *,
        library_path: str | Path | None = None,
        sample_rate: int = 16000,
        strength: float = 0.85,
    ) -> None:
        if sample_rate != 16000:
            raise ValueError("The bundled Hush model requires 16 kHz audio.")
        if not 0.0 <= strength <= 1.0:
            raise ValueError("denoiser_strength must be between 0 and 1.")
        self.sample_rate = sample_rate
        self.strength = strength
        library_path = library_path or _default_library_path()
        self._lib, self._model = _load_model(library_path, model_dir_or_path)
        # ``atten_lim_db`` is a suppression ceiling: 100 dB is effectively
        # unlimited; zero preserves the input.  Map the public 0..1 knob to it.
        self._session = self._lib.weya_nc_session_create(self._model, sample_rate, ctypes.c_float(100.0 * strength))
        if not self._session:
            raise RuntimeError("Hush could not create a streaming session.")
        self.frame_length = int(self._lib.weya_nc_get_frame_length(self._session))
        if self.frame_length <= 0:
            self._lib.weya_nc_session_free(self._session)
            raise RuntimeError("Hush returned an invalid frame length.")
        self._pending = np.empty(0, dtype=np.float32)
        self._lock = threading.Lock()

    def process_pcm16(self, chunk: bytes) -> bytes:
        """Denoise one PCM16 chunk, returning exactly its original byte length."""
        if len(chunk) % 2:
            raise ValueError("PCM16 audio must contain an even number of bytes.")
        if not chunk:
            return chunk
        pcm = np.frombuffer(chunk, dtype="<i2")
        incoming = pcm.astype(np.float32) / 32768.0
        with self._lock:
            prior_samples = len(self._pending)
            combined = np.concatenate((self._pending, incoming)) if prior_samples else incoming
            frame_count = len(combined) // self.frame_length
            processed_samples = frame_count * self.frame_length
            output = np.empty(processed_samples, dtype=np.float32)
            for frame_index in range(frame_count):
                start = frame_index * self.frame_length
                frame = np.ascontiguousarray(combined[start : start + self.frame_length], dtype=np.float32)
                frame_out = np.empty(self.frame_length, dtype=np.float32)
                self._lib.weya_nc_process_frame(
                    self._session,
                    frame.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    frame_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                output[start : start + self.frame_length] = frame_out

            current_processed = output[prior_samples:]
            tail = combined[processed_samples:]
            self._pending = tail.copy()
            # A sub-frame tail is emitted as-is. It is still included in the
            # next native frame, preserving the model's continuous frame state.
            result = np.concatenate((current_processed, tail))
            if len(result) != len(incoming):
                raise RuntimeError("Hush stream framing lost audio samples.")
            result_i16 = np.clip(np.rint(result * 32768.0), -32768, 32767).astype("<i2")
            return result_i16.tobytes()

    def reset(self) -> None:
        with self._lock:
            self._lib.weya_nc_reset(self._session)
            self._pending = np.empty(0, dtype=np.float32)

    def close(self) -> None:
        with self._lock:
            if self._session:
                self._lib.weya_nc_session_free(self._session)
                self._session = 0
