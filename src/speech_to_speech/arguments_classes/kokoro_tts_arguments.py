from dataclasses import dataclass
from typing import Optional

from speech_to_speech.arguments_classes._fields import option


@dataclass
class KokoroTTSHandlerArguments:
    kokoro_model_name: Optional[str] = option(
        None,
        "The Kokoro TTS model to use. Auto-selects based on device: 'mlx-community/Kokoro-82M-bf16' for MPS, 'hexgrad/Kokoro-82M' for CUDA/CPU.",
    )
    kokoro_device: str = option(
        "auto",
        "The device to run Kokoro TTS on. Options: 'auto', 'cuda', 'npu', 'mps', 'cpu'. Default is 'auto' (MPS on Mac, otherwise CUDA, then NPU, then CPU).",
    )
    kokoro_voice: str = option(
        "bm_fable",
        "The voice to use for synthesis. See VOICES.md in the Kokoro repo for options. Default is 'bm_fable' (British male).",
    )
    kokoro_lang_code: str = option(
        "b", "Language code: 'a' for American English, 'b' for British English, 'j' for Japanese, etc. Default is 'b'."
    )
    kokoro_speed: float = option(
        1.0, "Speech speed multiplier. Values > 1.0 speed up, < 1.0 slow down. Default is 1.0."
    )
    kokoro_blocksize: int = option(512, "The audio chunk size in samples for streaming output. Default is 512.")
