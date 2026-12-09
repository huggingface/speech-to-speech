from dataclasses import dataclass
from typing import Optional

from speech_to_speech.arguments_classes._fields import option


@dataclass
class ParakeetTDTSTTHandlerArguments:
    """
    Arguments for the Parakeet TDT Speech-to-Text handler.

    Parakeet TDT 0.6B v3 is a 600M parameter multilingual ASR model from NVIDIA.
    - On MPS (Apple Silicon): Uses mlx-audio with mlx-community/parakeet-tdt-0.6b-v3
    - On CUDA/CPU: Uses nano-parakeet (pure PyTorch) with nvidia/parakeet-tdt-0.6b-v3
    """

    parakeet_tdt_model_name: Optional[str] = option(
        None,
        "The Parakeet TDT model to use. Defaults to 'mlx-community/parakeet-tdt-0.6b-v3' "
        "for MPS or 'nvidia/parakeet-tdt-0.6b-v3' for CUDA/CPU.",
    )
    parakeet_tdt_device: str = option(
        "auto",
        "Device to run the model on. 'auto' will use MPS on macOS, otherwise CUDA, then NPU, then CPU. "
        "Options: 'auto', 'cuda', 'npu', 'mps', 'cpu'. Default is 'auto'.",
    )
    parakeet_tdt_language: Optional[str] = option(
        None,
        "Accepted for compatibility with existing commands. Parakeet decoders always select the language "
        "automatically; this value does not constrain transcription or replace detected language metadata. "
        "Use 'auto' or leave unset for automatic language detection.",
    )
