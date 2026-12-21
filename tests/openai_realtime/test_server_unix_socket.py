"""The Realtime server listening on a unix domain socket instead of TCP."""

from __future__ import annotations

import asyncio
import os
import stat
import tempfile
import threading
import time
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import httpx2
import pytest
from fastapi import FastAPI, WebSocket
from websockets.asyncio.client import unix_connect

import speech_to_speech.api.openai_realtime.server as server_module
from speech_to_speech.api.openai_realtime.server import RealtimeServer
from speech_to_speech.arguments_classes.realtime_server_arguments import RealtimeServerArguments
from speech_to_speech.s2s_pipeline import build_local_pipeline, build_pipeline, parse_arguments


@pytest.fixture
def socket_path():
    # Socket paths are limited to about 100 bytes; pytest's tmp_path can be longer.
    with tempfile.TemporaryDirectory(prefix="s2s-uds-") as directory:
        yield str(Path(directory) / "realtime.sock")


def _echo_app(**_kwargs) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.websocket("/v1/realtime")
    async def realtime(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.send_text(await websocket.receive_text())
        await websocket.close()

    return app


def _wait_for_socket(path: str, thread: threading.Thread) -> None:
    deadline = time.monotonic() + 10
    while not (os.path.exists(path) and stat.S_ISSOCK(os.stat(path).st_mode)):
        assert thread.is_alive(), "the server stopped before listening"
        assert time.monotonic() < deadline, "the server never created its socket"
        time.sleep(0.02)


def test_server_answers_http_and_websocket_on_the_unix_socket(monkeypatch, socket_path):
    monkeypatch.setattr(server_module, "create_app", _echo_app)
    stop_event = Event()
    server = RealtimeServer(stop_event, [object()], uds=socket_path)
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        _wait_for_socket(socket_path, thread)

        with httpx2.Client(transport=httpx2.HTTPTransport(uds=socket_path)) as client:
            assert client.get("http://localhost/health").json() == {"status": "ok"}

        async def echo() -> str:
            async with unix_connect(socket_path, "ws://localhost/v1/realtime") as websocket:
                await websocket.send("ping")
                return str(await websocket.recv())

        assert asyncio.run(echo()) == "ping"
    finally:
        stop_event.set()
        thread.join(10)
    assert not thread.is_alive()
    assert not os.path.exists(socket_path), "the socket file outlived the server"


def test_server_replaces_a_stale_socket_file(monkeypatch, socket_path):
    import socket

    stale = socket.socket(socket.AF_UNIX)
    stale.bind(socket_path)
    stale.close()  # A crashed run leaves the file without a listener.
    monkeypatch.setattr(server_module, "create_app", _echo_app)
    stop_event = Event()
    thread = threading.Thread(target=RealtimeServer(stop_event, [object()], uds=socket_path).run)
    thread.start()
    try:
        _wait_for_socket(socket_path, thread)
        with httpx2.Client(transport=httpx2.HTTPTransport(uds=socket_path)) as client:
            assert client.get("http://localhost/health").status_code == 200
    finally:
        stop_event.set()
        thread.join(10)


def test_server_without_a_socket_keeps_tcp(monkeypatch):
    seen = {}

    class DummyServer:
        def __init__(self, config):
            seen.update(host=config.host, port=config.port, uds=config.uds)
            self.should_exit = False

        def run(self):
            return None

    monkeypatch.setattr(server_module, "create_app", lambda **_kwargs: object())
    monkeypatch.setattr(server_module.uvicorn, "Server", DummyServer)
    RealtimeServer(Event(), [object()], host="127.0.0.1", port=9876).run()

    assert seen == {"host": "127.0.0.1", "port": 9876, "uds": None}


def test_uds_cannot_be_combined_with_host_or_port():
    assert RealtimeServerArguments(uds="/run/s2s.sock").uds == "/run/s2s.sock"
    with pytest.raises(ValueError, match="--uds"):
        RealtimeServerArguments(uds="/run/s2s.sock", host="0.0.0.0")
    with pytest.raises(ValueError, match="--uds"):
        RealtimeServerArguments(uds="/run/s2s.sock", port=9000)


def test_serve_passes_the_unix_socket_to_the_server(monkeypatch):
    args = parse_arguments(["--uds", "/run/s2s/realtime.sock"])
    unit = SimpleNamespace(handlers=[])
    monkeypatch.setattr("speech_to_speech.s2s_pipeline._build_pipeline_unit", lambda **_kwargs: unit)

    server = build_pipeline(args, Event()).handlers[-1]

    assert isinstance(server, RealtimeServer)
    assert server.uds == "/run/s2s/realtime.sock"


def test_serve_without_a_unix_socket_keeps_tcp(monkeypatch):
    args = parse_arguments([])
    unit = SimpleNamespace(handlers=[])
    monkeypatch.setattr("speech_to_speech.s2s_pipeline._build_pipeline_unit", lambda **_kwargs: unit)

    server = build_pipeline(args, Event()).handlers[-1]

    assert (server.host, server.port, server.uds) == ("127.0.0.1", 8765, None)


def test_local_serves_and_connects_through_the_unix_socket(monkeypatch):
    args = parse_arguments(["--uds", "/run/s2s/realtime.sock"], command="local")
    unit = SimpleNamespace(handlers=[])
    monkeypatch.setattr("speech_to_speech.s2s_pipeline._build_pipeline_unit", lambda **_kwargs: unit)

    server, client = build_local_pipeline(args, Event()).handlers

    assert server.uds == "/run/s2s/realtime.sock"
    assert client.config.uds == "/run/s2s/realtime.sock"
    assert client.config.url == "ws://localhost/v1/realtime"


def test_local_rejects_a_unix_socket_with_a_port():
    with pytest.raises(ValueError, match="--uds"):
        parse_arguments(["--uds", "/run/s2s/realtime.sock", "--port", "9000"], command="local")


@pytest.mark.parametrize(
    "argv",
    [
        ["--uds", "/run/s2s.sock", "--port", "8765"],
        ["--uds", "/run/s2s.sock", "--port=8765"],
        ["--host", "127.0.0.1", "--uds", "/run/s2s.sock"],
    ],
)
def test_serve_rejects_a_unix_socket_with_an_explicit_default_host_or_port(argv):
    with pytest.raises(ValueError, match="--uds"):
        parse_arguments(argv)


def test_local_rejects_a_unix_socket_with_an_explicit_default_port():
    with pytest.raises(ValueError, match="--uds"):
        parse_arguments(["--uds", "/run/s2s.sock", "--port", "8765"], command="local")


@pytest.mark.parametrize("command", ["serve", "local"])
def test_host_and_port_without_a_unix_socket_are_still_accepted(command):
    argv = ["--port", "8765"] if command == "local" else ["--host", "127.0.0.1", "--port", "8765"]
    assert parse_arguments(argv, command=command).realtime_server_kwargs.uds is None


def test_json_config_rejects_a_unix_socket_with_an_explicit_default_port(tmp_path):
    path = tmp_path / "pipeline.json"
    path.write_text('{"uds": "/run/s2s.sock", "port": 8765}')
    with pytest.raises(ValueError, match="--uds"):
        parse_arguments([str(path)])
    path.write_text('{"uds": "/run/s2s.sock"}')
    assert parse_arguments([str(path)]).realtime_server_kwargs.uds == "/run/s2s.sock"
