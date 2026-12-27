from dataclasses import dataclass
from typing import Optional

from speech_to_speech.arguments_classes._fields import option

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
UDS_WITH_HOST_OR_PORT = "--uds serves on a unix socket; it cannot be combined with --host or --port."


@dataclass
class RealtimeServerArguments:
    host: str = option(
        DEFAULT_HOST,
        "Host interface for the Realtime server. Default is 127.0.0.1. Pass 0.0.0.0 explicitly "
        "to expose the unauthenticated API on the network.",
    )
    port: int = option(DEFAULT_PORT, "Port for the Realtime HTTP/WebSocket server. Default is 8765.")
    uds: Optional[str] = option(
        None,
        "Path of a unix domain socket to serve the Realtime HTTP/WebSocket API on, instead of --host and "
        "--port. Any local user who can reach the socket file can use the unauthenticated API: restrict "
        "access with the permissions of its directory. Default is None (TCP).",
    )

    def __post_init__(self) -> None:
        if self.uds is not None and (self.host, self.port) != (DEFAULT_HOST, DEFAULT_PORT):
            raise ValueError(UDS_WITH_HOST_OR_PORT)


@dataclass
class LocalRealtimeServerArguments:
    port: int = option(DEFAULT_PORT, "Loopback port for the local Realtime server and audio client. Default is 8765.")
    uds: Optional[str] = option(
        None,
        "Path of a unix domain socket for the local Realtime server and audio client, instead of the "
        "loopback port. Default is None (TCP).",
    )
