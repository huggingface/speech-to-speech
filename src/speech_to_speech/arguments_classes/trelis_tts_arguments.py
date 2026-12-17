from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option


@dataclass
class TrelisTTSHandlerArguments:
    trelis_tts_voice: str = option("aoife", "English Trelis voice (aoife, maya or oliver).")
