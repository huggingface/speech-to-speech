from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option


@dataclass
class SenseVoiceSTTHandlerArguments:
    sense_voice_stt_model_name: str = option(
        "FunAudioLLM/SenseVoiceSmall",
        "The Hugging Face model ID or local path for SenseVoice. "
        "Default is 'FunAudioLLM/SenseVoiceSmall'. See https://huggingface.co/FunAudioLLM/SenseVoiceSmall",
    )
    sense_voice_stt_device: str = option("cuda", "The device type on which the model will run. Default is 'cuda'.")
    sense_voice_stt_language: str = option(
        "auto", "Decoding language: auto, zh, en, yue, ja, or ko. Default is 'auto'."
    )
