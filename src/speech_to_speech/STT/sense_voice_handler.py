from __future__ import annotations

import logging
from time import perf_counter
from typing import Any, Iterator

import numpy as np
import torch

from speech_to_speech.pipeline.console import console
from speech_to_speech.pipeline.handler_types import STTIn, STTOut
from speech_to_speech.pipeline.messages import PartialTranscription, Transcription
from speech_to_speech.speech_languages import sense_voice_language_ids
from speech_to_speech.STT.base_stt_handler import BaseSTTHandler

logger = logging.getLogger(__name__)


class SenseVoiceSTTHandler(BaseSTTHandler):
    """Transcribe VAD segments with FunASR's SenseVoiceSmall checkpoint."""

    def setup(
        self,
        model_name: str = "FunAudioLLM/SenseVoiceSmall",
        device: str = "cuda",
        language: str = "auto",
        gen_kwargs: dict[str, Any] | None = None,
    ) -> None:
        try:
            from funasr import AutoModel
            from funasr.utils.postprocess_utils import rich_transcription_postprocess
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "SenseVoice STT requires the optional 'sensevoice' extra. "
                'Install it with `pip install "speech-to-speech[sensevoice]"`.'
            ) from exc

        self.device = device
        self.language = language
        self.gen_kwargs = dict(gen_kwargs or {})
        self._postprocess = rich_transcription_postprocess
        self.model = AutoModel(model=model_name, hub="hf", device=device, disable_update=True)
        self.warmup()

    def _generate(self, audio: np.ndarray, language: str | None = None) -> str:
        result = self.model.generate(
            audio,
            cache={},
            language=self.language if language is None else language,
            use_itn=True,
            **self.gen_kwargs,
        )
        return self._postprocess(result[0]["text"]).strip()

    def warmup(self) -> None:
        logger.info("Warming up %s", self.__class__.__name__)
        self._generate(np.zeros(16000, dtype=np.float32))

    def _empty_cache(self) -> None:
        if isinstance(self.device, str) and self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif self.device == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def process(self, vad_audio: STTIn) -> Iterator[STTOut]:
        started_at_s = perf_counter()
        selected = vad_audio.runtime_config.selected_language if vad_audio.runtime_config else None
        # A custom checkpoint may expose no language table. Keep its startup behavior.
        if selected is not None and selected not in sense_voice_language_ids(self.model):
            selected = None
        pred_text = self._generate(vad_audio.audio, selected)
        self._empty_cache()
        console.print(f"[yellow]USER: {pred_text}")

        if vad_audio.mode == "progressive":
            yield PartialTranscription.from_audio(vad_audio, pred_text)
            return

        self._record_final_stt(vad_audio, perf_counter() - started_at_s)
        yield Transcription(
            text=pred_text,
            turn_id=vad_audio.turn_id,
            turn_revision=vad_audio.turn_revision,
            speech_stopped_at_s=vad_audio.speech_end_at_s,
        )
