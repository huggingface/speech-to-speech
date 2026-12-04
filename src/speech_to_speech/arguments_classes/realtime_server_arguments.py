from dataclasses import dataclass, field

from speech_to_speech.api.openai_realtime.idle_timer import IDLE_TEMPLATES
from speech_to_speech.arguments_classes._fields import option


@dataclass
class RealtimeServerArguments:
    host: str = option(
        "127.0.0.1",
        "Host interface for the Realtime server. Default is 127.0.0.1. Pass 0.0.0.0 explicitly "
        "to expose the unauthenticated API on the network.",
    )
    idle_filler_templates: list[str] = field(
        default_factory=lambda: list(IDLE_TEMPLATES),
        metadata={
            "nargs": "+",
            "help": "Check-in lines the server picks from when turn_detection.idle_timeout_ms fires and the "
            "caller has gone quiet. One is drawn at random per timeout. Use '...' for pauses - no TTS backend "
            "parses SSML, so break tags would be spoken aloud.",
        },
    )
    port: int = option(8765, "Port for the Realtime HTTP/WebSocket server. Default is 8765.")


@dataclass
class LocalRealtimeServerArguments:
    port: int = option(8765, "Loopback port for the local Realtime server and audio client. Default is 8765.")
