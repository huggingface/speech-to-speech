from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option


@dataclass
class ParaformerSTTHandlerArguments:
    paraformer_stt_model_name: str = option(
        "paraformer-zh",
        "The pretrained model to use. Default is 'paraformer-zh'. Can be choose from https://github.com/modelscope/FunASR",
    )
    paraformer_stt_device: str = option(
        "cuda",
        "The device type on which the model will run: 'auto' (first available of CUDA, NPU, XPU, MPS, CPU), 'cuda', 'npu', 'xpu', 'mps', or 'cpu'. Default is 'cuda'.",
    )
