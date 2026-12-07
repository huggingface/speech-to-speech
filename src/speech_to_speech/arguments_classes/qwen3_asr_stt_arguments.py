from dataclasses import dataclass
from typing import Optional

from speech_to_speech.arguments_classes._fields import option


@dataclass
class Qwen3ASRSTTHandlerArguments:
    qwen3_asr_model_name: str = option(
        "Qwen/Qwen3-ASR-0.6B-hf",
        "The Qwen3-ASR checkpoint to load through Transformers. "
        "'Qwen/Qwen3-ASR-1.7B-hf' is more accurate and needs about 4 GB of VRAM. "
        "Default is 'Qwen/Qwen3-ASR-0.6B-hf'.",
    )
    qwen3_asr_revision: Optional[str] = option(
        None, "Hub branch, tag, or commit for both the Qwen3-ASR processor and weights. Defaults to main."
    )
    qwen3_asr_device: str = option(
        "auto",
        "The device to run on. Options: 'auto' (first available of CUDA, NPU, XPU, MPS, CPU), 'cuda', 'npu', 'xpu', 'mps', 'cpu'. Default is 'auto'.",
    )
    qwen3_asr_torch_dtype: str = option(
        "auto",
        "The model dtype. 'auto' picks bfloat16 on CUDA, float16 on MPS and float32 on CPU. "
        "Also accepts 'float32', 'float16' or 'bfloat16'. Default is 'auto'.",
    )
    qwen3_asr_language: str = option(
        "auto",
        "The language of the speech as an ISO code ('en', 'fr', 'zh', ...) or a name ('English'). "
        "'auto' lets the model identify the language of each final turn and forwards it to the LLM "
        "and TTS. Default is 'auto'.",
    )
    qwen3_asr_prompt: Optional[str] = option(
        None,
        "Optional context or hotwords that bias the transcription, "
        "for example 'Vocabulary: Quilter, apostle.'. Default is None.",
    )
    qwen3_asr_gen_max_new_tokens: int = option(
        256, "The maximum number of tokens to generate per turn. Default is 256."
    )
