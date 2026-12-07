from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option


@dataclass
class OrukeetSTTHandlerArguments:
    orukeet_model_name: str = option("oruk/orukeet", "The Orukeet NeMo ASR repository. Default is 'oruk/orukeet'.")
    orukeet_checkpoint_filename: str = option(
        "orukeet-v0.1.0.nemo", "The NeMo checkpoint filename in the repository. Default is 'orukeet-v0.1.0.nemo'."
    )
    orukeet_checkpoint_revision: str = option(
        "555136b50265a132d4cea0d35560c26fc4f657ab",
        "The Hugging Face revision that contains the NeMo checkpoint. Default is '555136b50265a132d4cea0d35560c26fc4f657ab'.",
    )
    orukeet_device: str = option(
        "auto",
        "The device to run on. Options: 'auto' (CUDA, then NPU, then CPU), 'cuda', 'npu', 'cpu'. Default is 'auto'.",
    )
    orukeet_language: str = option(
        "auto",
        "Fallback language code when text language detection does not return a code. Default is 'auto' (reports 'en' until the first detection).",
    )
