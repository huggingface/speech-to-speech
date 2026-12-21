"""The LLM proxy reaching its upstream provider through a unix domain socket."""

from __future__ import annotations

import socketserver
import tempfile
import threading
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from speech_to_speech.arguments_classes.chat_completions_language_model_arguments import (
    ChatCompletionsLanguageModelHandlerArguments,
)
from speech_to_speech.arguments_classes.module_arguments import ModuleArguments
from speech_to_speech.backend_registry import LLM_BACKENDS, BackendSelection
from speech_to_speech.s2s_pipeline import build_llm_proxy_config
from tests.openai_realtime.test_llm_proxy import CHAT_BODY, FakeUpstream, SSEScript, _make_app, _proxy_config


@pytest.fixture
def unix_upstream():
    """``FakeUpstream``'s request handler, served on a unix socket."""
    upstream = FakeUpstream()
    with tempfile.TemporaryDirectory(prefix="s2s-uds-") as directory:
        upstream.uds = str(Path(directory) / "llm.sock")
        server = socketserver.ThreadingUnixStreamServer(upstream.uds, upstream._server.RequestHandlerClass)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield upstream
        finally:
            server.shutdown()
            server.server_close()
            upstream.close()


def test_proxy_forwards_a_request_through_the_unix_socket(unix_upstream):
    app = _make_app(_proxy_config(upstream_base_url=None, upstream_uds=unix_upstream.uds))
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=CHAT_BODY)
    assert r.status_code == 200
    assert r.json() == {"id": "chatcmpl-1", "object": "chat.completion", "choices": []}

    (request,) = unix_upstream.requests
    assert request["path"] == "/v1/chat/completions"
    assert request["headers"]["Host"] == "localhost"
    assert request["body"]["model"] == "server-model"


def test_proxy_streams_through_the_unix_socket_under_the_base_url_path(unix_upstream):
    frames = [b'data: {"choices": []}\n\n', b"data: [DONE]\n\n"]
    unix_upstream.responder = lambda request: SSEScript(frames=[(0.0, frame) for frame in frames])
    config = _proxy_config(upstream_base_url="http://llama.internal/api/v1", upstream_uds=unix_upstream.uds)
    app = _make_app(config)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json={**CHAT_BODY, "stream": True})
    assert r.status_code == 200
    assert r.content == b"".join(frames)
    (request,) = unix_upstream.requests
    assert (request["path"], request["headers"]["Host"]) == ("/api/v1/chat/completions", "llama.internal")


@pytest.mark.parametrize("uds", ["/run/llm/llama.sock", None])
def test_proxy_config_follows_the_backend_unix_socket(uds):
    module_kwargs = ModuleArguments(enable_llm_proxy=True, llm_backend="chat-completions")
    lm_kwargs = ChatCompletionsLanguageModelHandlerArguments(responses_api_uds=uds)
    spec = LLM_BACKENDS["chat-completions"]

    config = build_llm_proxy_config(module_kwargs, BackendSelection(spec, spec.normalize(lm_kwargs)))

    assert config.upstream_uds == uds
