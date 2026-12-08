from dataclasses import dataclass
from typing import Optional

from speech_to_speech.arguments_classes._fields import option


@dataclass
class OpenAIRealtimeSTTHandlerArguments:
    """Connection settings for an OpenAI Realtime transcription session."""

    openai_realtime_stt_base_url: str = option(
        "wss://api.openai.com/v1", "Base URL for the OpenAI Realtime API, including /v1."
    )
    openai_realtime_stt_api_key: Optional[str] = option(
        None, "Optional bearer token. OPENAI_API_KEY is used for the official endpoint when unset."
    )
    openai_realtime_stt_model: str = option("gpt-live-transcribe", "Realtime transcription model identifier.")
    openai_realtime_stt_language: Optional[str] = option(None, "Optional language hint for the transcription session.")
    openai_realtime_stt_audio_sample_rate: int = option(
        24000, "PCM sample rate; hosted OpenAI Realtime requires 24000."
    )
    openai_realtime_stt_connect_timeout: float = option(
        10.0, "WebSocket connection and session-setup timeout in seconds."
    )
    openai_realtime_stt_final_timeout: float = option(
        60.0, "Maximum wait for the committed final transcript in seconds."
    )
