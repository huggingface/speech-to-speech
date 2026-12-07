"""Arguments for the optional Wav2Vec2 speech-to-viseme stage."""

from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option


@dataclass
class Wav2Vec2STVHandlerArguments:
    enable_visemes: bool = option(False, "Generate timed visemes for assistant audio.")
    stv_model_name: str = option(
        "bookbot/wav2vec2-ljspeech-gruut", "Phoneme-recognition checkpoint used for visemes. The default is English."
    )
    stv_device: str = option("auto", "Viseme model device: auto, cuda, npu, mps, or cpu.")
