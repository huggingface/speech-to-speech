from dataclasses import dataclass, field
from typing import Optional

from speech_to_speech.arguments_classes._fields import option


@dataclass
class MLXAudioWhisperSTTHandlerArguments:
    mlx_audio_whisper_model_name: str = option(
        "mlx-community/whisper-large-v3-turbo",
        "The pretrained MLX Audio Whisper model to use. Default is 'mlx-community/whisper-large-v3-turbo'.",
    )
    mlx_audio_whisper_gen_kwargs: dict = field(
        default_factory=dict,
        metadata={"help": "Additional generation kwargs to pass to the model. Default is an empty dict."},
    )
    language: Optional[str] = option(
        "en", "The conversation language, or 'auto' to detect it per utterance. Default is 'en'."
    )
