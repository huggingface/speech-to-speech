from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option


@dataclass
class RealtimeServerArguments:
    host: str = option(
        "127.0.0.1",
        "Host interface for the Realtime server. Default is 127.0.0.1. Pass 0.0.0.0 explicitly "
        "to expose the unauthenticated API on the network.",
    )
    port: int = option(8765, "Port for the Realtime HTTP/WebSocket server. Default is 8765.")


@dataclass
class LocalRealtimeServerArguments:
    port: int = option(8765, "Loopback port for the local Realtime server and audio client. Default is 8765.")
