from dataclasses import dataclass
from typing import Optional

from speech_to_speech.arguments_classes._fields import option


@dataclass
class VLLMRealtimeSTTHandlerArguments:
    """Connection settings for vLLM's experimental Realtime transcription API."""

    vllm_realtime_stt_base_url: str = option(
        "ws://localhost:8000/v1", "Base URL for vLLM's Realtime API, including /v1."
    )
    vllm_realtime_stt_api_key: Optional[str] = option(None, "Optional bearer token for the vLLM endpoint.")
    vllm_realtime_stt_model: str = option(
        "Qwen/Qwen3-ASR-1.7B", "Realtime-capable model identifier; must match a model served by the vLLM endpoint."
    )
    vllm_realtime_stt_audio_sample_rate: int = option(16000, "PCM sample rate; current vLLM Realtime requires 16000.")
    vllm_realtime_stt_connect_timeout: float = option(
        10.0, "WebSocket connection and session-setup timeout in seconds."
    )
    vllm_realtime_stt_final_timeout: float = option(
        60.0, "Maximum wait for transcription.done after the final commit in seconds."
    )
