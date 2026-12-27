import logging
import os
import stat
import threading
from threading import Event

import uvicorn

from speech_to_speech.api.openai_realtime.llm_proxy import LLMProxyConfig
from speech_to_speech.api.openai_realtime.pipeline_unit import PipelineUnit
from speech_to_speech.api.openai_realtime.websocket_router import create_app

logger = logging.getLogger(__name__)


class RealtimeServer:
    """
    Pipeline handler for the OpenAI Realtime API mode.

    Owns a pool of isolated PipelineUnits and a single uvicorn server.
    The websocket route claims the next free unit on each accept and releases
    it on disconnect; once all units are in use, further connections are rejected.
    """

    def __init__(
        self,
        stop_event: Event,
        pool: list[PipelineUnit],
        host: str = "0.0.0.0",
        port: int = 8765,
        llm_proxy_config: LLMProxyConfig | None = None,
        *,
        uds: str | None = None,
        warm_auto_language_detector: bool = False,
    ) -> None:
        if not pool:
            raise ValueError("RealtimeServer requires at least one PipelineUnit in the pool")
        self.stop_event = stop_event
        self.pool = pool
        self.host = host
        self.port = port
        self.uds = uds
        self.llm_proxy_config = llm_proxy_config
        self.warm_auto_language_detector = warm_auto_language_detector

    def run(self) -> None:
        """Start the FastAPI/uvicorn server (called from a ThreadManager thread)."""
        app = create_app(
            pool=self.pool,
            stop_event=self.stop_event,
            llm_proxy_config=self.llm_proxy_config,
            warm_auto_language_detector=self.warm_auto_language_detector,
        )

        if self.uds is None:
            logger.info(
                f"OpenAI Realtime API starting on ws://{self.host}:{self.port}/v1/realtime (pool size {len(self.pool)})"
            )
            config = uvicorn.Config(
                app,
                host=self.host,
                port=self.port,
                log_level="info",
            )
        else:
            logger.info(
                f"OpenAI Realtime API starting on unix socket {self.uds}, path /v1/realtime "
                f"(pool size {len(self.pool)})"
            )
            config = uvicorn.Config(app, uds=self.uds, log_level="info")
        server = uvicorn.Server(config)

        server.install_signal_handlers = lambda: None  # type: ignore[attr-defined]

        def _watch_stop() -> None:
            self.stop_event.wait()
            server.should_exit = True

        watcher = threading.Thread(target=_watch_stop, daemon=True)
        watcher.start()

        try:
            server.run()
        finally:
            # A bind/startup failure must also stop the model threads. During a
            # normal shutdown the event is already set by ThreadManager.
            self.stop_event.set()
            if self.uds is not None:
                _remove_socket_file(self.uds)


def _remove_socket_file(path: str) -> None:
    """Remove the server's socket file; Python before 3.13 leaves it behind."""
    try:
        if stat.S_ISSOCK(os.lstat(path).st_mode):
            os.unlink(path)
    except FileNotFoundError:
        pass
