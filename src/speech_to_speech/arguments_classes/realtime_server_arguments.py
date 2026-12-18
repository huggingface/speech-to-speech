from dataclasses import dataclass, field
from typing import Optional

from speech_to_speech.arguments_classes._fields import option


@dataclass
class RealtimeServerArguments:
    host: str = option(
        "127.0.0.1",
        "Host interface for the Realtime server. Default is 127.0.0.1. Pass 0.0.0.0 explicitly "
        "to expose the API on the network, and set --api_key unless a gateway in front controls access.",
    )
    port: int = option(8765, "Port for the Realtime HTTP/WebSocket server. Default is 8765.")
    # repr=False keeps the key out of logged or printed arguments.
    api_key: Optional[str] = field(
        default=None,
        repr=False,
        metadata={
            "help": "API key that every HTTP request and WebSocket handshake must present, as "
            "'Authorization: Bearer <key>' or the 'openai-insecure-api-key.<key>' WebSocket subprotocol. "
            "When unset, SPEECH_TO_SPEECH_API_KEY is used; prefer the variable, since command lines are "
            "visible to other local users. Use letters, digits and !#$%%&'*+-.^_`|~ only, for example "
            "the output of `openssl rand -hex 32`; an empty key or other characters stop serve at startup. "
            "Default is None: no authentication."
        },
    )


@dataclass
class LocalRealtimeServerArguments:
    port: int = option(8765, "Loopback port for the local Realtime server and audio client. Default is 8765.")
