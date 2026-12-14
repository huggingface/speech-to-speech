from dataclasses import dataclass, field

from speech_to_speech.arguments_classes._fields import option


@dataclass
class FasterWhisperSTTHandlerArguments:
    faster_whisper_stt_model_name: str = option(
        "tiny.en",
        "The pretrained Faster Whisper model to use.\n"
        "            One of ('tiny', 'tiny.en', 'base', 'base.en', 'small', 'small.en', "
        "'distil-small.en', 'medium', 'medium.en', 'distil-medium.en', 'large-v1', 'large-v2', "
        "'large-v3', 'large', 'distil-large-v2', 'distil-large-v3').\n"
        "            Default is 'small'.",
    )
    faster_whisper_stt_device: str = option(
        "auto",
        """The device type on which the model will run.
            One of ('cpu', 'cuda', 'auto').
            Default is 'auto'.""",
    )
    faster_whisper_stt_compute_type: str = field(
        default="auto",
        metadata={
            "help": """The data type to use for computation.
            One of ('default', 'auto', 'int8', 'int8_float32', 'int8_float16', 'int8_bfloat16', 'int16', 'float16', 'float32', 'bfloat16')
            Default is 'auto'.
            Refer to 'https://opennmt.net/CTranslate2/quantization.html#quantize-on-model-loading'"""
        },
    )
    faster_whisper_stt_gen_max_new_tokens: int = option(
        128, "The maximum number of new tokens to generate. Default is 128."
    )
    faster_whisper_stt_gen_beam_size: int = option(
        1, "The number of beams for beam search. Default is 1, implying greedy decoding."
    )
    faster_whisper_stt_gen_return_timestamps: bool = option(
        False, "Whether to return timestamps with transcriptions. Default is False."
    )
    faster_whisper_stt_gen_task: str = option(
        "transcribe", "The task to perform, typically 'transcribe' for transcription. Default is 'transcribe'."
    )
    faster_whisper_stt_gen_language: str = option(
        "en",
        "The language of the speech to transcribe. Default is 'en' for English.\n"
        "            Use 'auto' to detect the language of each turn and forward it to "
        "the LLM and TTS.\n"
        "            Auto-detection requires a multilingual checkpoint: an English-only "
        "model such as the\n"
        "            default 'tiny.en' always resolves to English, whatever is requested.",
    )
