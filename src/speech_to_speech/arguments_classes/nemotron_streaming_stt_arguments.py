from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option


@dataclass
class NemotronStreamingSTTHandlerArguments:
    nemotron_streaming_model_name: str = option(
        "nvidia/nemotron-speech-streaming-en-0.6b",
        "The NeMo Nemotron streaming ASR checkpoint. Default is 'nvidia/nemotron-speech-streaming-en-0.6b'. Use 'nvidia/nemotron-3.5-asr-streaming-0.6b' for multilingual detection per utterance or 'mehdi-hf/nemotron-asr-streaming-farsi' for Persian.",
    )
    nemotron_streaming_device: str = option(
        "auto",
        "The device to run on. Options: 'auto' (CUDA, then NPU, then CPU), 'cuda', 'npu', 'cpu'. Default is 'auto'.",
    )
    nemotron_streaming_language: str = option(
        "en",
        "Fallback language code when the checkpoint does not emit a language tag. The English-only checkpoint always reports this value. Nemotron 3.5 reports the detected tag per utterance. The Persian checkpoint always uses the fa-IR prompt and reports fa. Default is 'en'.",
    )
