from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option


@dataclass
class FacebookMMSTTSHandlerArguments:
    facebook_mms_model_name: str | None = option(
        None, "Optional model override. By default, select the Facebook MMS model from --tts_language."
    )
    tts_language: str = option("en", "The language code for the TTS model. Default is 'en' for English.")
    facebook_mms_device: str = option(
        "cuda",
        "The device to use for the TTS model: 'auto' (first available of CUDA, NPU, XPU, MPS, CPU), 'cuda', 'npu', 'xpu', 'mps', or 'cpu'. Default is 'cuda'.",
    )
    facebook_mms_torch_dtype: str = option(
        "float32", "The torch data type to use for the TTS model. Default is 'float32'."
    )
