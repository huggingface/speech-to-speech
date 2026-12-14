from dataclasses import dataclass
from typing import Optional

from speech_to_speech.arguments_classes._fields import option


@dataclass
class OpenAICompatibleTTSHandlerArguments:
    """Connection and audio settings for an OpenAI-compatible TTS server."""

    openai_tts_base_url: str = option(
        "http://localhost:8091/v1", "Base URL of the OpenAI-compatible server, including /v1."
    )
    openai_tts_api_key: Optional[str] = option(
        None, "Optional bearer token. If unset, OPENAI_API_KEY is used when available."
    )
    openai_tts_model: str = option(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "Model identifier sent to POST /audio/speech."
    )
    openai_tts_voice: str = option("aiden", "Voice name sent with speech requests.")
    openai_tts_voice_override: Optional[str] = option(
        None,
        "If set, always send this voice to the TTS server and ignore voices requested by realtime clients. "
        "Use when the server's voice names differ from the client's (e.g. a non-Qwen TTS engine).",
    )
    openai_tts_language: Optional[str] = option(
        None, "Optional fixed language value forwarded unchanged with every speech request."
    )
    openai_tts_task_type: Optional[str] = option(
        None, "Optional vLLM-Omni task type such as CustomVoice, VoiceDesign, or Base."
    )
    openai_tts_instructions: Optional[str] = option(None, "Optional voice style instructions for compatible servers.")
    openai_tts_response_format: str = option(
        "pcm", "Audio response format. The adapter currently supports pcm and wav."
    )
    openai_tts_sample_rate: int = option(24000, "Sample rate of raw PCM returned by the server. Qwen3-TTS uses 24000.")
    openai_tts_speed: float = option(1.0, "Speech speed for compatible non-streaming endpoints.")
    openai_tts_stream: bool = option(False, "Opt in to the vLLM-Omni stream=true extension.")
    openai_tts_timeout: float = option(300.0, "HTTP request timeout in seconds.")
    openai_tts_blocksize: int = option(512, "Pipeline output chunk size in 16 kHz samples.")
