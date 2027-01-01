"""TinyASR file-transcription adapter backed by a shared Rust C library."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Iterator

import numpy as np

from speech_to_speech.pipeline.handler_types import STTIn, STTOut
from speech_to_speech.pipeline.messages import Transcription, TranscriptionFailure
from speech_to_speech.STT.base_stt_handler import BaseSTTHandler

logger = logging.getLogger(__name__)


@dataclass
class _TinyASRModel:
    library: ctypes.CDLL
    handle: int
    languages: tuple[str, ...]
    threads: int
    decode_semaphore: threading.BoundedSemaphore


_MODELS_LOCK = threading.Lock()
_TINYASR_MODELS: dict[tuple[str, str, str], _TinyASRModel] = {}


def _bundled_library() -> Path:
    root = Path(__file__).resolve().parents[2]
    for name in ("libtinyasr.so", "libtinyasr.dylib", "tinyasr.dll"):
        candidate = root / "assets" / "lib" / name
        if candidate.is_file():
            return candidate
    return root / "assets" / "lib" / "libtinyasr.so"


def _load_shared_model(
    lib_path: str | Path,
    weights_path: str | Path,
    vad_path: str | Path,
    *,
    num_threads: int,
    max_concurrent_decodes: int,
) -> _TinyASRModel:
    paths = tuple(str(Path(path).expanduser().resolve()) for path in (lib_path, weights_path, vad_path))
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(f"TinyASR artifact does not exist: {path}")
    if num_threads < 1 or max_concurrent_decodes < 1:
        raise ValueError("TinyASR thread and concurrency limits must be positive.")
    with _MODELS_LOCK:
        existing = _TINYASR_MODELS.get(paths)
        if existing is not None:
            if existing.threads != num_threads:
                logger.warning(
                    "TinyASR weights are already shared with %d native thread(s); ignoring requested count %d",
                    existing.threads,
                    num_threads,
                )
            return existing

        library = ctypes.CDLL(paths[0])
        library.tinyasr_load_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        library.tinyasr_load_file.restype = ctypes.c_void_p
        library.tinyasr_free.argtypes = [ctypes.c_void_p]
        library.tinyasr_free.restype = None
        library.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        library.tinyasr_set_threads.restype = None
        library.tinyasr_lang_count.argtypes = [ctypes.c_void_p]
        library.tinyasr_lang_count.restype = ctypes.c_uint32
        library.tinyasr_lang.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        library.tinyasr_lang.restype = ctypes.c_char_p
        library.tinyasr_file_new.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        library.tinyasr_file_new.restype = ctypes.c_void_p
        library.tinyasr_file_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        library.tinyasr_file_push.restype = None
        library.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        library.tinyasr_file_finish.restype = None
        library.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        library.tinyasr_file_next.restype = ctypes.c_char_p
        library.tinyasr_file_free.argtypes = [ctypes.c_void_p]
        library.tinyasr_file_free.restype = None

        error = ctypes.create_string_buffer(1024)
        handle = library.tinyasr_load_file(os.fsencode(paths[1]), os.fsencode(paths[2]), error, len(error))
        if not handle:
            reason = error.value.decode("utf-8", errors="replace") or "unknown model-load error"
            raise RuntimeError(f"TinyASR model load failed: {reason}")
        library.tinyasr_set_threads(handle, num_threads)
        languages = tuple(
            (library.tinyasr_lang(handle, index) or b"").decode("utf-8", errors="replace")
            for index in range(library.tinyasr_lang_count(handle))
        )
        model = _TinyASRModel(
            library=library,
            handle=int(handle),
            languages=languages,
            threads=num_threads,
            decode_semaphore=threading.BoundedSemaphore(max_concurrent_decodes),
        )
        _TINYASR_MODELS[paths] = model
        logger.info("Loaded shared TinyASR model pack (%s)", ", ".join(languages))
        return model


def _word_text(json_payload: bytes) -> str:
    try:
        segments = json.loads(json_payload)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return ""
    if isinstance(segments, dict):
        segments = segments.get("words", [])
    if not isinstance(segments, list):
        return ""
    words = [str(item.get("text", "")).strip() for item in segments if isinstance(item, dict)]
    return " ".join(word for word in words if word).strip()


class TinyASRSTTHandler(BaseSTTHandler):
    """Final-utterance STT using TinyASR's exact v10 C API."""

    def setup(
        self,
        lib_path: str | None = None,
        model_path: str | None = None,
        vad_path: str | None = None,
        language: str = "en",
        beam_size: int = 2,
        num_threads: int = 1,
        max_concurrent_decodes: int = 4,
        gen_kwargs: dict[str, Any] | None = None,
    ) -> None:
        del gen_kwargs
        if not model_path or not vad_path:
            raise ValueError("TinyASR requires tinyasr_model_path and tinyasr_vad_path.")
        if beam_size < 0:
            raise ValueError("tinyasr_beam_size must be non-negative.")
        self.sample_rate = 16000
        self.start_language = language.strip().lower()
        self.last_language = self.start_language
        self.beam_size = beam_size
        self.minimum_audio_seconds = 0.15
        self.models = _load_shared_model(
            lib_path or _bundled_library(),
            model_path,
            vad_path,
            num_threads=num_threads,
            max_concurrent_decodes=max_concurrent_decodes,
        )
        if self.start_language not in {code.lower() for code in self.models.languages}:
            raise ValueError(f"TinyASR language {self.start_language!r} is not present in the configured model pack.")

    def process(self, vad_audio: STTIn) -> Iterator[STTOut]:
        if vad_audio.mode == "progressive":
            return
        started = perf_counter()
        audio = np.asarray(vad_audio.audio)
        if audio.ndim > 1:
            audio = audio.reshape(-1)
        audio = np.asarray(audio, dtype=np.float32)
        if audio.size and float(np.max(np.abs(audio))) > 1.5:
            audio = audio / 32768.0
        audio = np.ascontiguousarray(np.clip(audio, -1.0, 1.0), dtype=np.float32)
        language = self.start_language
        runtime_language = vad_audio.runtime_config.selected_language if vad_audio.runtime_config else None
        if runtime_language and runtime_language.lower() != "auto":
            requested = runtime_language.strip().lower()
            if requested in {code.lower() for code in self.models.languages}:
                language = requested
        if len(audio) / self.sample_rate < self.minimum_audio_seconds:
            yield Transcription.from_audio(vad_audio, "", language)
            return

        error = ctypes.create_string_buffer(1024)
        file_handle = None
        try:
            with self.models.decode_semaphore:
                file_handle = self.models.library.tinyasr_file_new(
                    self.models.handle,
                    language.encode("utf-8"),
                    self.beam_size,
                    error,
                    len(error),
                )
                if not file_handle:
                    reason = error.value.decode("utf-8", errors="replace") or "decoder creation failed"
                    raise RuntimeError(reason)
                self.models.library.tinyasr_file_push(
                    file_handle,
                    audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    len(audio),
                )
                pieces: list[bytes] = []
                while True:
                    part = self.models.library.tinyasr_file_next(file_handle)
                    if part is None:
                        break
                    pieces.append(part)
                self.models.library.tinyasr_file_finish(file_handle)
                while True:
                    part = self.models.library.tinyasr_file_next(file_handle)
                    if part is None:
                        break
                    pieces.append(part)
                text = " ".join(filter(None, (_word_text(part) for part in pieces))).strip()
        except Exception:
            logger.exception("TinyASR final transcription failed")
            yield TranscriptionFailure(
                message="Local transcription failed.",
                turn_id=vad_audio.turn_id,
                turn_revision=vad_audio.turn_revision,
                speech_stopped_at_s=vad_audio.speech_end_at_s,
            )
            return
        finally:
            if file_handle:
                self.models.library.tinyasr_file_free(file_handle)

        store = getattr(self, "turn_latency_store", None)
        if store is not None:
            tracker = store.get_or_create_for_turn(vad_audio.turn_id, vad_audio.turn_revision)
            if tracker is not None:
                tracker.record_stt(perf_counter() - started)
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        logger.info(
            "TinyASR final STT turn=%s rev=%s samples=%d audio=%.3fs rms=%.4f peak=%.4f pieces=%d inference=%.3fs chars=%d",
            vad_audio.turn_id,
            vad_audio.turn_revision,
            len(audio),
            len(audio) / self.sample_rate,
            rms,
            peak,
            len(pieces),
            perf_counter() - started,
            len(text),
        )
        yield Transcription.from_audio(vad_audio, text, language)
