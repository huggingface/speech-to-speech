from __future__ import annotations

import logging
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Iterator

import httpx
import numpy as np
from rich.console import Console

from speech_to_speech.pipeline.handler_types import STTIn, STTOut
from speech_to_speech.pipeline.messages import Transcription, TranscriptionFailure
from speech_to_speech.pipeline.transcript_logging import transcript_for_log
from speech_to_speech.STT.base_stt_handler import BaseSTTHandler

console = Console()

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000

# The Hailo Whisper HEFs are mixed-precision ports of the OpenAI checkpoints, so they cover
# Whisper's own language set. Listed explicitly rather than imported from another handler,
# so the STT language-coverage test compares two independent sources.
SUPPORTED_LANGUAGES = [
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo",
    "br", "bs", "ca", "cs", "cy", "da", "de", "el", "en", "es",
    "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu", "ha", "haw",
    "he", "hi", "hr", "ht", "hu", "hy", "id", "is", "it", "ja",
    "jw", "ka", "kk", "km", "kn", "ko", "la", "lb", "ln", "lo",
    "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt",
    "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt",
    "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "so", "sq",
    "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl",
    "tr", "tt", "uk", "ur", "uz", "vi", "yi", "yo", "yue", "zh",
]  # fmt: skip

# Published Hailo Model Zoo GenAI builds; see
# https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst
# The HEFs are built per HailoRT release and should match the installed runtime. Every
# release publishes them under the same file names, so downloads are cached per release.
HEF_RELEASE = "v5.5.0"
HEF_URLS = {
    "tiny": f"https://dev-public.hailo.ai/{HEF_RELEASE}/blob/Whisper-Tiny.hef",
    "base": f"https://dev-public.hailo.ai/{HEF_RELEASE}/blob/Whisper-Base.hef",
    "small": f"https://dev-public.hailo.ai/{HEF_RELEASE}/blob/Whisper-Small.hef",
    "medium": f"https://dev-public.hailo.ai/{HEF_RELEASE}/blob/Whisper-Medium.hef",
}

# All Hailo runtimes in this process must join the same VDevice group, or the second one
# to open the device fails: the NPU is not shared across independent VDevice handles.
SHARED_VDEVICE_GROUP_ID = "SHARED"

# The model's own audio window. Longer turns are split by the runtime into this many
# sequential inferences, which is the main cost driver for long utterances.
AUDIO_WINDOW_S = 10.0

# How long cleanup() waits for an in-flight transcription before giving up. Releasing the
# model while the accelerator is still running one leaves the device unresponsive to the
# next process, so this is bounded by the generation timeout rather than set tight.
CLEANUP_INFERENCE_TIMEOUT_S = 30.0


def hef_cache_dir() -> Path:
    """The directory downloaded HEFs live in, honouring HAILO_HEF_CACHE and XDG_CACHE_HOME."""
    override = os.environ.get("HAILO_HEF_CACHE")
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    return Path(base).expanduser() / "speech-to-speech" / "hailo"


def resolve_hef_path(model_name: str, hef_path: str | None, download_timeout_s: float = 600.0) -> Path:
    """Return a local HEF path, downloading the published build once if needed.

    An explicit ``hef_path`` is used as is and must exist; a missing file is an error
    rather than a silent fall back to a download, so a typo does not quietly fetch a
    different model than the one asked for.
    """
    if hef_path:
        resolved = Path(hef_path).expanduser()
        if not resolved.is_file():
            raise FileNotFoundError(f"Hailo Whisper HEF not found: {resolved}")
        return resolved

    try:
        url = HEF_URLS[model_name]
    except KeyError as exc:
        choices = ", ".join(HEF_URLS)
        raise ValueError(
            f"Unknown Hailo Whisper model {model_name!r}; choose one of: {choices}, "
            "or pass an explicit --hailo_whisper_hef_path."
        ) from exc

    cached = hef_cache_dir() / HEF_RELEASE / url.rsplit("/", 1)[-1]
    if cached.is_file():
        return cached

    cached.parent.mkdir(parents=True, exist_ok=True)
    # Download to a sibling temp file and rename, so an interrupted download never
    # leaves a truncated HEF that later runs would treat as cached.
    partial = cached.with_suffix(cached.suffix + ".partial")
    logger.info("Downloading Hailo Whisper %s HEF from %s to %s", model_name, url, cached)
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=download_timeout_s) as response:
            response.raise_for_status()
            with open(partial, "wb") as handle:
                for chunk in response.iter_bytes(chunk_size=1 << 20):
                    handle.write(chunk)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.rename(cached)
    logger.info("Hailo Whisper HEF ready at %s", cached)
    return cached


class HailoWhisperSTTHandler(BaseSTTHandler):
    """Speech to text with a Whisper HEF running on a Hailo NPU.

    Only completed turns are transcribed. Progressive windows are dropped: the NPU runs
    one turn at a time, so transcribing every partial window would queue work ahead of
    the final transcription that the conversation actually waits on.

    Language policy: a forced language is passed to the model and reported as is. With
    ``auto`` the model detects the language itself, but the Hailo Speech2Text API does
    not report what it detected, so no language code is forwarded downstream.
    """

    # The language requested at setup; ``None`` means auto-detect. Declared here so an
    # instance built without setup() (as tests do) still resolves a language.
    start_language: Any = None

    def setup(
        self,
        model_name: str = "small",
        hef_path: str | None = None,
        task: str = "transcribe",
        repetition_penalty: float = 1.0,
        timeout_ms: int = 15000,
        download_timeout_s: float = 600.0,
        language: str | None = "en",
        gen_kwargs: dict[str, Any] = {},
    ) -> None:
        if gen_kwargs:
            logger.warning("Hailo Whisper takes no generation kwargs; ignoring %s", sorted(gen_kwargs))

        try:
            from hailo_platform import VDevice
            from hailo_platform.genai import Speech2Text, Speech2TextTask
        except ImportError as exc:
            # HailoRT is not on PyPI, so there is no extra to point at: it ships with the
            # HailoRT installer and its wheel must be installed into this environment.
            raise ImportError(
                "The 'hailo-whisper' STT backend needs the HailoRT Python bindings "
                "(hailo_platform). They are not on PyPI: install the hailort wheel that "
                "ships with your HailoRT release into this environment, or create the "
                "virtualenv with --system-site-packages so a system-wide install is "
                f"visible. Original import error: {exc}"
            ) from exc

        # Held for the duration of each inference so cleanup() cannot release the model
        # out from under a transcription that is still running on the accelerator.
        self._inference_lock = Lock()
        self.start_language = self._normalize_language(language)
        self.task = Speech2TextTask.TRANSLATE if task == "translate" else Speech2TextTask.TRANSCRIBE
        self.repetition_penalty = repetition_penalty
        self.timeout_ms = timeout_ms

        resolved_hef = resolve_hef_path(model_name, hef_path, download_timeout_s)

        params = VDevice.create_params()
        params.group_id = SHARED_VDEVICE_GROUP_ID
        self.vdevice = VDevice(params)
        try:
            self.model = Speech2Text(self.vdevice, str(resolved_hef))
        except BaseException:
            self.vdevice.release()
            raise
        logger.info("Hailo Whisper %s loaded from %s", model_name, resolved_hef)

    @staticmethod
    def _normalize_language(language: Any) -> Any:
        """Return the language to transcribe with; ``None`` means auto-detect.

        Only ``None`` and a case-insensitive ``"auto"`` mean "detect". Anything else is
        passed through untouched so the runtime rejects an invalid language loudly
        rather than this silently falling back to auto-detection.
        """
        if isinstance(language, str) and language.strip().lower() == "auto":
            return None
        return language

    def should_process_input(self, item: STTIn) -> bool:
        if getattr(item, "mode", None) == "progressive":
            logger.debug("Hailo Whisper does not transcribe progressive windows; dropping one")
            return False
        return super().should_process_input(item)

    def process(self, vad_audio: STTIn) -> Iterator[STTOut]:
        # The VAD already emits mono float32 in [-1, 1) at 16 kHz, which is what the
        # runtime wants; only the explicit little-endian view is still needed.
        audio = np.ascontiguousarray(vad_audio.audio, dtype="<f4")
        duration_s = len(audio) / SAMPLE_RATE
        windows = max(1, -(-len(audio) // int(AUDIO_WINDOW_S * SAMPLE_RATE)))
        if windows > 1:
            logger.debug(
                "Turn is %.2f s; the runtime will split it into %d %.0f s windows",
                duration_s,
                windows,
                AUDIO_WINDOW_S,
            )

        start = perf_counter()
        try:
            with self._inference_lock:
                # The runtime's timeout covers the whole call, and the windows run one after
                # another, so a fixed timeout would fail every turn past a model-dependent
                # length (two windows already exceed 15 s on medium).
                segments = self.model.generate_all_segments(
                    audio_data=audio,
                    task=self.task,
                    language=self.start_language,
                    repetition_penalty=self.repetition_penalty,
                    timeout_ms=self.timeout_ms * windows,
                )
        except Exception as exc:
            # Reported rather than only logged, so the turn is closed downstream instead of
            # staying open and absorbing the following speech into an ever longer retry.
            logger.error(
                "Hailo Whisper failed on a %.2f s turn after %.1f s: %s",
                duration_s,
                perf_counter() - start,
                exc,
            )
            yield TranscriptionFailure(
                message=f"Hailo Whisper transcription failed: {exc}",
                turn_id=vad_audio.turn_id,
                turn_revision=vad_audio.turn_revision,
                speech_stopped_at_s=vad_audio.created_at_s,
            )
            return
        logger.debug(
            "Hailo Whisper transcription took %.3f s for %.2f s of audio",
            perf_counter() - start,
            duration_s,
        )

        pred_text = "".join(segment.text for segment in segments or []).strip()
        if not pred_text:
            logger.debug("no text detected. skipping...")
            return

        logger.debug("Hailo Whisper transcript: %s", transcript_for_log(pred_text))
        console.print(f"[yellow]USER: {pred_text}")
        yield Transcription(
            text=pred_text,
            language_code=self.start_language,
            turn_id=vad_audio.turn_id,
            turn_revision=vad_audio.turn_revision,
            speech_stopped_at_s=vad_audio.created_at_s,
        )

    def cleanup(self) -> None:
        logger.info("Stopping HailoWhisperSTTHandler")
        lock = getattr(self, "_inference_lock", None)
        if lock is not None and not lock.acquire(timeout=CLEANUP_INFERENCE_TIMEOUT_S):
            # Releasing now is worse than not releasing at all: tearing the model down
            # mid-inference is what leaves the device needing a reset before the next
            # process can open it. Leave it to process exit and say so.
            logger.error(
                "A transcription was still running after %.0fs; leaving the Hailo model open "
                "rather than releasing it mid-inference. The device may need to be reset.",
                CLEANUP_INFERENCE_TIMEOUT_S,
            )
            return
        try:
            self._release()
        finally:
            if lock is not None:
                lock.release()

    def _release(self) -> None:
        model = getattr(self, "model", None)
        if model is not None:
            try:
                model.release()
            except Exception as exc:
                logger.warning("Error releasing Hailo Speech2Text: %s", exc)
            del self.model
        vdevice = getattr(self, "vdevice", None)
        if vdevice is not None:
            try:
                vdevice.release()
            except Exception as exc:
                logger.warning("Error releasing Hailo VDevice: %s", exc)
            del self.vdevice
