from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option


@dataclass
class ParakeetUnifiedSTTHandlerArguments:
    parakeet_unified_model_name: str = option(
        "nvidia/parakeet-unified-en-0.6b",
        "The NeMo Parakeet Unified ASR checkpoint. Default is 'nvidia/parakeet-unified-en-0.6b'.",
    )
    parakeet_unified_device: str = option(
        "auto",
        "The device to run on. Options: 'auto' (CUDA, then NPU, then CPU), 'cuda', 'npu', 'cpu'. Default is 'auto'.",
    )
    parakeet_unified_language: str = option(
        "en", "The language code reported with each final transcription. Default is 'en'."
    )
