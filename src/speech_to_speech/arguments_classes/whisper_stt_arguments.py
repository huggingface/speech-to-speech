from dataclasses import dataclass
from typing import Optional

from speech_to_speech.arguments_classes._fields import option


@dataclass
class WhisperSTTHandlerArguments:
    stt_model_name: str = option(
        "distil-whisper/distil-large-v3",
        "The pretrained Whisper model to use. Default is 'distil-whisper/distil-large-v3'.",
    )
    stt_device: str = option(
        "cuda",
        "The device type on which the model will run: 'auto' (first available of CUDA, NPU, XPU, MPS, CPU), 'cuda', 'npu', 'xpu', 'mps', or 'cpu'. Default is 'cuda'.",
    )
    stt_torch_dtype: str = option(
        "float16",
        "The PyTorch data type for the model and input tensors. One of `float32` (full-precision), `float16` or `bfloat16` (both half-precision).",
    )
    stt_compile_mode: Optional[str] = option(
        None,
        "Compile mode for torch compile. Either 'default', 'reduce-overhead' and 'max-autotune'. Default is None (no compilation)",
    )
    stt_gen_max_new_tokens: int = option(128, "The maximum number of new tokens to generate. Default is 128.")
    stt_gen_num_beams: int = option(1, "The number of beams for beam search. Default is 1, implying greedy decoding.")
    stt_gen_return_timestamps: bool = option(
        False, "Whether to return timestamps with transcriptions. Default is False."
    )
    stt_gen_task: str = option(
        "transcribe", "The task to perform, typically 'transcribe' for transcription. Default is 'transcribe'."
    )
    language: Optional[str] = option(
        "en",
        """The language for the conversation.
            Choose between 'en' (english), 'fr' (french), 'es' (spanish),
            'zh' (chinese), 'ko' (korean), 'ja' (japanese), 'hi' (hindi) or 'None'.
            If using 'auto', the language is automatically detected and can
            change during the conversation. Default is 'en'.""",
    )
