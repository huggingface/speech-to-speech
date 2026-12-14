from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option
from speech_to_speech.arguments_classes.language_model_base_arguments import LanguageModelBaseArguments

MLX_DEFAULT_LM_MODEL = "mlx-community/Qwen3.5-4B-4bit"


@dataclass
class LanguageModelHandlerArguments(LanguageModelBaseArguments):
    llm_device: str = option(
        "auto", "The device type on which the model will run. 'auto' selects an available GPU or CPU."
    )
    llm_torch_dtype: str = option(
        "float16",
        "The PyTorch data type for the model and input tensors. One of `float32` (full-precision), `float16` or `bfloat16` (both half-precision).",
    )
    llm_gen_max_new_tokens: int = option(
        1024, "Maximum number of new tokens to generate in a single completion. Default is 1024."
    )
    llm_gen_min_new_tokens: int = option(
        0, "Minimum number of new tokens to generate in a single completion. Default is 0."
    )
    llm_gen_temperature: float = option(
        0.0, "Controls the randomness of the output. Set to 0.0 for deterministic (repeatable) outputs. Default is 0.0."
    )
    llm_gen_do_sample: bool = option(
        False, "Whether to use sampling; set this to False for deterministic outputs. Default is False."
    )
    llm_is_vlm: bool = option(
        False,
        "Set to True when using a Vision Language Model (VLM) that accepts image inputs. "
        "Loads AutoProcessor + AutoModelForImageTextToText instead of the default text-only model. "
        "Default is False.",
    )


@dataclass
class MLXLanguageModelHandlerArguments(LanguageModelHandlerArguments):
    model_name: str = option(MLX_DEFAULT_LM_MODEL, "The MLX language model to use. Defaults to 4-bit Qwen3.5-4B.")
    llm_device: str = option("mps", "Device for the MLX backend on Apple Silicon. Default is 'mps'.")
