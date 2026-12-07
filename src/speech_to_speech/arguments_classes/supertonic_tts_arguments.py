from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option


@dataclass
class SupertonicTTSHandlerArguments:
    supertonic_tts_voice: str = option("M1", "Voice style for Supertonic TTS (M1-M5 or F1-F5). Default is M1.")
    supertonic_tts_lang: str = option(
        "na", "Language code for Supertonic TTS (default: 'na' for auto/language-agnostic)."
    )
    supertonic_tts_speed: float = option(1.0, "Speed modifier for Supertonic TTS (0.7 to 2.0). Default is 1.0.")
    supertonic_tts_blocksize: int = option(512, "Audio chunk size in samples for streaming output. Default is 512.")
