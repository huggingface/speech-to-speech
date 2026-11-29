from dataclasses import dataclass, field
from typing import Optional


@dataclass
class HailoWhisperSTTHandlerArguments:
    hailo_whisper_model_name: str = field(
        default="small",
        metadata={
            "choices": ("tiny", "base", "small", "medium"),
            "help": (
                "The Hailo Whisper model to run on the NPU. One of ('tiny', 'base', 'small', 'medium').\n"
                "            Selects which HEF is downloaded when --hailo_whisper_hef_path is not given.\n"
                "            Default is 'small'."
            ),
        },
    )
    hailo_whisper_hef_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Path to a compiled Whisper HEF. When omitted, the HEF for "
                "--hailo_whisper_model_name is downloaded once into the cache directory "
                "(override with the HAILO_HEF_CACHE environment variable) and reused."
            )
        },
    )
    hailo_whisper_task: str = field(
        default="transcribe",
        metadata={
            "choices": ("transcribe", "translate"),
            "help": "Whisper task: 'transcribe' keeps the spoken language, 'translate' produces English. Default is 'transcribe'.",
        },
    )
    hailo_whisper_repetition_penalty: float = field(
        default=1.0,
        metadata={"help": "Repetition penalty applied during decoding. 1.0 disables it. Default is 1.0."},
    )
    hailo_whisper_timeout_ms: int = field(
        default=15000,
        metadata={
            "help": "Inference timeout in milliseconds per 10 s window of a turn; longer turns get "
            "one such allowance per window. Default is 15000."
        },
    )
    hailo_whisper_download_timeout_s: float = field(
        default=600.0,
        metadata={"help": "Timeout in seconds for the one-time HEF download. Default is 600.0."},
    )
    language: Optional[str] = field(
        default="en",
        metadata={
            "help": (
                "The language of the speech to transcribe, as an ISO-639-1 code such as 'en'.\n"
                "            Use 'auto' to let the model detect the language of each turn. The Hailo\n"
                "            Speech2Text API does not report which language it detected, so with 'auto'\n"
                "            no language code is forwarded to the LLM and TTS. Default is 'en'."
            )
        },
    )
