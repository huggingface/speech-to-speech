"""Configuration for the optional shared ZeroGPU model worker."""

from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option
from speech_to_speech.arguments_classes.language_model_base_arguments import LanguageModelBaseArguments


@dataclass
class ZeroGPUSTTArguments:
    zerogpu_stt_model_name: str = option(
        "nvidia/parakeet-tdt-0.6b-v3", "Parakeet model loaded by the ZeroGPU application."
    )


@dataclass
class ZeroGPULLMArguments(LanguageModelBaseArguments):
    compact_history: bool = option(False, "Background compaction is not supported by the experimental ZeroGPU backend.")
    stream_batch_sentences: int = option(1, "Sentences per streamed batch.")
    zerogpu_llm_gen_max_new_tokens: int = option(128, "Maximum generated tokens per response.")
    zerogpu_llm_gen_do_sample: bool = option(False, "Sample generated tokens.")


@dataclass
class ZeroGPUTTSArguments:
    zerogpu_tts_backend: str | None = option(
        None, "Native TTS backend selected by the initialized ZeroGPU runtime (qwen3 or kokoro)."
    )
    zerogpu_tts_model_name: str | None = option(
        None, "Must match the model initialized in the worker; defaults to its model."
    )
    zerogpu_tts_voice: str | None = option(None, "Voice ID understood by the selected TTS backend.")
    zerogpu_tts_language: str | None = option(None, "Speech language; defaults to the selected backend's language.")
