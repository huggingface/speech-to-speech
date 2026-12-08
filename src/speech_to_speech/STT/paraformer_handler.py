from __future__ import annotations

import logging
import re
from time import perf_counter
from typing import Any, Iterator

import numpy as np
import torch

from speech_to_speech.pipeline.console import console
from speech_to_speech.pipeline.handler_types import STTIn, STTOut
from speech_to_speech.pipeline.messages import PartialTranscription, Transcription
from speech_to_speech.STT.base_stt_handler import BaseSTTHandler
from speech_to_speech.utils.utils import TORCH_DEVICES, resolve_device

logger = logging.getLogger(__name__)

_LATIN = r"A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u024F"

# FunASR's English SentencePiece checkpoints already return rendered spacing,
# whereas Chinese checkpoints' timestamp path joins every token with a space
# ("我 有 3 4 个") while their plain path does not ("我有34个"). For non-English
# checkpoints, drop token spaces except word boundaries between Latin/digit runs
# (still collapsing split multi-digit numbers like "3 4" -> "34") and after
# ASCII sentence punctuation before a Latin letter.
_ZH_TOKEN_SPACE = re.compile(
    rf"(?<![{_LATIN}0-9',.;:!?])\s+"
    rf"|\s+(?![{_LATIN}0-9'])"
    r"|(?<=\d)\s+(?=\d)"
    rf"|(?<=[,.;:!?])\s+(?![{_LATIN}])"
)


def _join_tokens(text: str, language: str = "zh") -> str:
    stripped = text.strip()
    if language == "en":
        return stripped
    return _ZH_TOKEN_SPACE.sub("", stripped)


class ParaformerSTTHandler(BaseSTTHandler):
    """
    Handles the Speech To Text generation using a Paraformer model.
    The default for this model is set to Chinese.
    This model was contributed by @wuhongsheng.
    """

    def setup(
        self,
        model_name: str = "paraformer-zh",
        device: str = "cuda",
        gen_kwargs: dict[str, Any] = {},
    ) -> None:
        logger.info("Loading Paraformer STT model: %s", model_name)
        if len(model_name.split("/")) > 1:
            model_name = model_name.split("/")[-1]
        self.language = model_name.split("-")[1] if "-" in model_name else "zh"
        self.device = resolve_device(device, TORCH_DEVICES, "Paraformer STT")
        try:
            from funasr import AutoModel
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Paraformer STT requires the optional 'paraformer' extra. "
                "Install it with `pip install speech-to-speech[paraformer]`."
            ) from exc
        self.model = AutoModel(model=model_name, device=self.device)
        self.warmup()

    def warmup(self) -> None:
        logger.info(f"Warming up {self.__class__.__name__}")

        # 2 warmup steps for no compile or compile mode with CUDA graphs capture
        n_steps = 1
        dummy_input = np.array([0] * 512, dtype=np.float32)
        for _ in range(n_steps):
            _ = _join_tokens(self.model.generate(dummy_input)[0]["text"], self.language)

    def process(self, vad_audio: STTIn) -> Iterator[STTOut]:
        logger.debug("infering paraformer...")

        started_at_s = perf_counter()
        pred_text = _join_tokens(self.model.generate(vad_audio.audio)[0]["text"], self.language)
        # Same idea as ChatTTSHandler: MPS cache clear only on Apple Silicon.
        if self.device == "mps":
            torch.mps.empty_cache()

        logger.debug("finished paraformer inference")
        console.print(f"[yellow]USER: {pred_text}")

        if vad_audio.mode == "progressive":
            yield PartialTranscription(
                text=pred_text,
                turn_id=vad_audio.turn_id,
                turn_revision=vad_audio.turn_revision,
            )
            return

        self._record_final_stt(vad_audio, perf_counter() - started_at_s)
        yield Transcription(
            text=pred_text,
            language_code=self.language,
            turn_id=vad_audio.turn_id,
            turn_revision=vad_audio.turn_revision,
            speech_stopped_at_s=vad_audio.speech_end_at_s,
        )
