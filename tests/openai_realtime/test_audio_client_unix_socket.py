"""The packaged audio client reaching a Realtime server through a unix socket."""

from __future__ import annotations

import asyncio
import threading
from threading import Event

from fastapi import FastAPI, WebSocket

import speech_to_speech.api.openai_realtime.audio_client as audio_client_module
import speech_to_speech.api.openai_realtime.server as server_module
from speech_to_speech.api.openai_realtime.audio_client import RealtimeAudioClientConfig
from speech_to_speech.api.openai_realtime.server import RealtimeServer
from speech_to_speech.cli import parse_talk_arguments
from tests.openai_realtime.test_server_unix_socket import _wait_for_socket, socket_path  # noqa: F401


def test_audio_client_websocket_goes_through_the_unix_socket(monkeypatch, socket_path):  # noqa: F811
    seen = {}

    def create_app(**_kwargs) -> FastAPI:
        app = FastAPI()

        @app.websocket("/v1/realtime")
        async def realtime(websocket: WebSocket) -> None:
            seen.update(
                path=websocket.url.path,
                model=websocket.query_params.get("model"),
                authorization=websocket.headers.get("authorization"),
            )
            await websocket.accept()
            await websocket.send_text('{"type": "session.created"}')
            await websocket.close()

        return app

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(server_module, "create_app", create_app)
    stop_event = Event()
    thread = threading.Thread(target=RealtimeServer(stop_event, [object()], uds=socket_path).run)
    thread.start()
    config = RealtimeAudioClientConfig(url="ws://localhost/v1/realtime", uds=socket_path)

    async def first_event() -> bytes:
        client = audio_client_module._make_client(config)
        connect_kwargs = audio_client_module._connect_kwargs(config)
        async with client.realtime.connect(model=config.model, **connect_kwargs) as conn:
            return await conn.recv_bytes()

    try:
        _wait_for_socket(socket_path, thread)
        assert asyncio.run(first_event()) == b'{"type": "session.created"}'
    finally:
        stop_event.set()
        thread.join(10)
    assert seen == {"path": "/v1/realtime", "model": "local", "authorization": "Bearer local"}


def test_audio_client_without_a_unix_socket_connects_as_before():
    assert audio_client_module._connect_kwargs(RealtimeAudioClientConfig()) == {}


def test_talk_passes_the_unix_socket_to_the_client():
    assert parse_talk_arguments(["--uds", "/run/s2s/realtime.sock"]).uds == "/run/s2s/realtime.sock"
    assert parse_talk_arguments([]).uds is None
