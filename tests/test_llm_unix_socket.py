"""LLM turns against a real provider that listens on a unix domain socket.

llama-server, for one, binds a unix socket when its ``--host`` ends in
``.sock``. The socket replaces the TCP connection; the base URL still gives
the request path.
"""

from __future__ import annotations

import json
import queue
import socketserver
import tempfile
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

import speech_to_speech.LLM.base_openai_compatible_language_model as base_mod
from speech_to_speech.LLM.chat_completions_language_model import ChatCompletionsApiModelHandler
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.messages import LLMResponseChunk
from speech_to_speech.s2s_pipeline import parse_arguments
from tests.llm_history import drive_llm
from tests.test_llm_stream_connection_reuse import BACKENDS, REPLY, _chat_events, _plain_reply, _request


class _UnixProvider:
    """Serve ``events`` as a chunked SSE body on a unix socket."""

    def __init__(self, events: list[bytes]) -> None:
        self._dir = tempfile.TemporaryDirectory(prefix="s2s-uds-")
        self.path = str(Path(self._dir.name) / "llm.sock")
        self.connections = 0
        self.requests: list[tuple[str, str | None]] = []
        provider = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self):
                provider.connections += 1
                super().setup()

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                provider.requests.append((self.path, self.headers["Host"]))
                self.send_response(200)
                if not body.get("stream"):
                    reply = json.dumps(_plain_reply(self.path)).encode()
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(reply)))
                    self.end_headers()
                    self.wfile.write(reply)
                    return
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for data in [*events, b"data: [DONE]\n\n"]:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        self._server = socketserver.ThreadingUnixStreamServer(self.path, Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
        self._dir.cleanup()


def _handler(handler_cls, provider: _UnixProvider, monkeypatch, *, warmup: bool = False, **setup_kwargs):
    if not warmup:
        monkeypatch.setattr(handler_cls, "warmup", lambda self: None)
    return handler_cls(
        threading.Event(),
        queue.Queue(),
        queue.Queue(),
        setup_kwargs={"uds": provider.path, "cancel_scope": CancelScope(), **setup_kwargs},
    )


@pytest.mark.parametrize(("handler_cls", "events"), BACKENDS)
def test_streamed_turns_go_through_the_unix_socket(handler_cls, events, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = _UnixProvider(events)
    handler = _handler(handler_cls, provider, monkeypatch, warmup=True)
    try:
        for turn in range(3):
            outputs = list(drive_llm(handler, _request(turn)))
            assert "".join(o.text for o in outputs if isinstance(o, LLMResponseChunk)) == REPLY
            assert outputs[-1].error is None
        assert len(provider.requests) == 4, "expected the warmup and three turns"
        assert provider.connections == 1, "the turns did not share one socket connection"
        endpoint = "/v1/chat/completions" if handler_cls is ChatCompletionsApiModelHandler else "/v1/responses"
        assert all(request == (endpoint, "localhost") for request in provider.requests)
    finally:
        handler.cleanup()
        provider.close()


def test_unix_socket_without_api_key_or_base_url_targets_a_local_server(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = _UnixProvider(_chat_events())
    handler = _handler(ChatCompletionsApiModelHandler, provider, monkeypatch)
    try:
        assert handler.client.api_key == "none"
        assert str(handler.client.base_url) == base_mod.UDS_DEFAULT_BASE_URL + "/"
    finally:
        handler.cleanup()
        provider.close()


def test_unix_socket_keeps_the_base_url_path(monkeypatch):
    provider = _UnixProvider(_chat_events())
    handler = _handler(
        ChatCompletionsApiModelHandler,
        provider,
        monkeypatch,
        base_url="http://llama.internal/api/v1",
        api_key="secret",
    )
    try:
        outputs = list(drive_llm(handler, _request(0)))
        assert outputs[-1].error is None
        assert provider.requests == [("/api/v1/chat/completions", "llama.internal")]
    finally:
        handler.cleanup()
        provider.close()


def test_unix_socket_clients_keep_idle_connections_for_the_pause_between_turns(monkeypatch):
    seen = []
    for name in ("HTTPTransport", "AsyncHTTPTransport"):
        transport_cls = getattr(base_mod.httpx2, name)
        monkeypatch.setattr(
            base_mod.httpx2,
            name,
            lambda *, uds, limits, _cls=transport_cls: seen.append((uds, limits)) or _cls(uds=uds, limits=limits),
        )
    provider = _UnixProvider(_chat_events())
    handler = _handler(ChatCompletionsApiModelHandler, provider, monkeypatch, warmup=True)
    try:
        list(drive_llm(handler, _request(0)))
        assert [(uds, limits.keepalive_expiry) for uds, limits in seen] == [
            (provider.path, base_mod.KEEPALIVE_EXPIRY_S)
        ] * 2
    finally:
        handler.cleanup()
        provider.close()


@pytest.mark.parametrize("backend", ["responses-api", "chat-completions"])
def test_cli_passes_the_unix_socket_to_the_llm_backend(backend):
    args = parse_arguments(["--llm_backend", backend, "--responses_api_uds", "/run/llm/llama.sock"])
    assert args.llm_backend.config["uds"] == "/run/llm/llama.sock"


@pytest.mark.parametrize("backend", ["responses-api", "chat-completions"])
def test_cli_keeps_tcp_without_a_unix_socket(backend):
    args = parse_arguments(["--llm_backend", backend])
    assert args.llm_backend.config["uds"] is None
