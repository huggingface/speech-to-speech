from dataclasses import dataclass
from typing import Literal, Optional

from speech_to_speech.arguments_classes._fields import option
from speech_to_speech.arguments_classes.language_model_base_arguments import LanguageModelBaseArguments


@dataclass
class ResponsesApiLanguageModelHandlerArguments(LanguageModelBaseArguments):
    model_name: str = option(
        "gpt-5.6-terra",
        "The model to use with the OpenAI-compatible API. Default is 'gpt-5.6-terra', "
        "which is not audio-capable; --stt none requires an explicitly selected audio-input model.",
    )
    responses_api_api_key: Optional[str] = option(
        None, "API key used to authenticate access to the OpenAI-compatible API. Default is None."
    )
    responses_api_base_url: Optional[str] = option(
        None, "Base URL for the OpenAI-compatible API endpoint. Default is None (uses OpenAI)."
    )
    responses_api_uds: Optional[str] = option(
        None,
        "Path of a unix domain socket to reach the OpenAI-compatible server through, e.g. a llama-server "
        "started with --host /path/to/llama.sock. The socket replaces the TCP connection; the base URL "
        "still gives the path and defaults to http://localhost/v1. Default is None (TCP).",
    )
    responses_api_stream: bool = option(
        True,
        "The stream parameter typically indicates whether data should be transmitted in a continuous flow rather"
        " than in a single, complete response, often used for handling large or real-time data.Default is True",
    )
    responses_api_disable_thinking: bool = option(
        True,
        "Disable provider-side thinking/reasoning when supported by the OpenAI-compatible backend. "
        "For Together Qwen3.5 models this sends chat_template_kwargs.enable_thinking=false.",
    )
    responses_api_reasoning_effort: Optional[str] = option(
        "none",
        "Reasoning effort for the OpenAI-compatible API. The Responses backend sends "
        "reasoning={'effort': <value>}; Chat Completions sends reasoning_effort. Default is 'none', "
        "preserving the previous gpt-5.4-mini reasoning behavior. Pass an empty value to omit it for models "
        "without reasoning support, such as gpt-4.1.",
    )
    responses_api_audio_max_tokens: int = option(
        256, "Maximum chat completion tokens for audio-input LLM requests. Default is 256."
    )
    responses_api_audio_temperature: float = option(
        0.0, "Chat completion temperature for audio-input LLM requests. Default is 0.0."
    )
    responses_api_audio_content_type: Literal["input_audio", "audio_url"] = option(
        "input_audio",
        "Chat Completions content representation for audio: 'input_audio' embeds WAV base64 directly; "
        "'audio_url' sends a base64 data URL. Default is 'input_audio'.",
    )
    responses_api_audio_history_turns: int = option(
        1,
        "Number of recent completed audio user turns retained in history. Older audio is replaced with "
        "a role-preserving placeholder. Set to 0 to replace every completed audio turn. Default is 1.",
    )
    responses_api_request_timeout_s: float = option(
        20.0,
        "Timeout in seconds for each request to the OpenAI-compatible API, including warmup and history "
        "compaction. It bounds every wait for data: the first response bytes and each gap between streamed "
        "chunks; the connect timeout stays capped at 10s. The OpenAI SDK retries a timed-out turn request "
        "twice, so a provider that never responds takes about 3x this value before the fallback reply. Raise "
        "it for slow upstreams such as agent servers that run tools before replying. Default is 20.0.",
    )
