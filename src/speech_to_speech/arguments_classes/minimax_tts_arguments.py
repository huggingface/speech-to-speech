from dataclasses import dataclass
from typing import Optional

from speech_to_speech.arguments_classes._fields import option


@dataclass
class MiniMaxTTSHandlerArguments:
    minimax_tts_api_key: Optional[str] = option(
        None, "MiniMax API key for TTS. Defaults to the MINIMAX_API_KEY environment variable."
    )
    minimax_tts_base_url: str = option(
        "https://api.minimax.io",
        "Base URL for the MiniMax API. "
        "Use 'https://api.minimaxi.com' for the mainland China endpoint. "
        "Default is 'https://api.minimax.io'.",
    )
    minimax_tts_model: str = option(
        "speech-2.8-hd",
        "MiniMax TTS model to use. "
        "Options: 'speech-2.8-hd' (default), "
        "'speech-2.8-turbo' (faster). "
        "Default is 'speech-2.8-hd'.",
    )
    minimax_tts_voice: str = option(
        "English_Graceful_Lady", "MiniMax system or custom voice ID. Default is 'English_Graceful_Lady'."
    )
    minimax_tts_speed: float = option(1.0, "Speech speed for MiniMax TTS. Range: [0.5, 2.0]. Default is 1.0.")
    minimax_tts_vol: float = option(1.0, "Volume for MiniMax TTS. Range: (0, 10]. Default is 1.0.")
    minimax_tts_pitch: int = option(0, "Pitch adjustment for MiniMax TTS. Range: [-12, 12]. Default is 0.")
    minimax_tts_blocksize: int = option(512, "Pipeline audio chunk size in samples. Default is 512.")

    minimax_tts_timeout: float = option(
        30.0, "Total timeout in seconds for one MiniMax synthesis request. Must be > 0."
    )
