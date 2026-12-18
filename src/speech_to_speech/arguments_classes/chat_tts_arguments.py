from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option


@dataclass
class ChatTTSHandlerArguments:
    chat_tts_stream: bool = option(True, "The tts mode is stream Default is 'stream'.")
    chat_tts_device: str = option(
        "auto",
        "The device to be used for speech synthesis: 'auto' (ChatTTS picks CUDA/NPU, else CPU), "
        "'cuda', 'npu', 'mps', or 'cpu'. Default is 'auto'.",
    )
    chat_tts_chunk_size: int = option(
        512,
        "Sets the size of the audio data chunk processed per cycle, balancing playback latency and CPU load.. Default is 512。.",
    )
