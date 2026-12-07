from dataclasses import dataclass, field

from speech_to_speech.arguments_classes._fields import option


@dataclass
class KittenTTSHandlerArguments:
    kitten_model_name: str = option(
        "KittenML/kitten-tts-mini-0.8",
        "The KittenTTS ONNX model repository or local repository directory to use. Default is 'KittenML/kitten-tts-mini-0.8'.",
    )
    kitten_device: str = field(
        default="cpu",
        metadata={"help": "KittenTTS runs on CPU.", "choices": ["cpu"]},
    )
    kitten_voice: str = option("Bruno", "The voice to use for synthesis. Default is 'Bruno'.")
