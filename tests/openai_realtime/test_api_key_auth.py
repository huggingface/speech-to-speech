"""Optional API key for the Realtime server (#955).

With no key configured every route stays open. With a key, every HTTP request
and WebSocket handshake must present it before a route runs or a pipeline
slot is claimed.
"""

import hmac
import logging
from threading import Event as ThreadingEvent

import pytest
from starlette.testclient import TestClient, WebSocketDenialResponse

import speech_to_speech.api.openai_realtime.websocket_router as router_module
from speech_to_speech.api.openai_realtime.auth import API_KEY_ENV, APIKeyMiddleware, resolve_api_key
from speech_to_speech.api.openai_realtime.websocket_router import create_app
from speech_to_speech.arguments_classes.realtime_server_arguments import RealtimeServerArguments
from tests.openai_realtime.conftest import make_pipeline_unit

SECRET = "s2s-test-secret-7f3a"
SUBPROTOCOL = "openai-insecure-api-key."

PROTECTED_HTTP_ROUTES = [
    ("GET", "/v1/pool"),
    ("GET", "/v1/usage"),
    ("GET", "/v1/realtime/capabilities"),
    ("POST", "/v1/realtime/calls"),
    ("DELETE", "/v1/realtime/calls/call_unknown"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/responses"),
    ("GET", "/openapi.json"),
]


@pytest.fixture
def unit():
    return make_pipeline_unit()


@pytest.fixture
def client(unit):
    app = create_app(pool=[unit], stop_event=ThreadingEvent(), api_key=SECRET)
    with TestClient(app) as test_client:
        yield test_client


def _assert_unauthorized(response) -> None:
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "invalid_api_key"


def _refused_handshake(client: TestClient, url: str = "/v1/realtime", **kwargs) -> WebSocketDenialResponse:
    with pytest.raises(WebSocketDenialResponse) as refused:
        with client.websocket_connect(url, **kwargs):
            pass
    return refused.value


# ---------------------------------------------------------------------------
# Default: no key, no change
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("api_key", [None, ""])
def test_without_a_key_routes_stay_open(unit, api_key):
    app = create_app(pool=[unit], stop_event=ThreadingEvent(), api_key=api_key)
    with TestClient(app) as test_client:
        assert test_client.get("/v1/pool").status_code == 200
        with test_client.websocket_connect("/v1/realtime") as ws:
            assert ws.receive_json()["type"] == "session.created"


# ---------------------------------------------------------------------------
# WebSocket handshake
# ---------------------------------------------------------------------------


def test_handshake_without_key_is_refused_before_claiming_a_slot(client, unit):
    _assert_unauthorized(_refused_handshake(client))
    assert unit.session is None
    assert client.get("/v1/pool", headers={"Authorization": f"Bearer {SECRET}"}).json()["in_use"] == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"headers": {"Authorization": "Bearer wrong-key"}}, id="wrong-bearer"),
        pytest.param({"headers": {"Authorization": SECRET}}, id="no-scheme"),
        pytest.param({"headers": {"Authorization": f"Basic {SECRET}"}}, id="basic-scheme"),
        pytest.param({"headers": {"Authorization": "Bearer "}}, id="empty-bearer"),
        pytest.param({"headers": {"Authorization": "Bearer ключ".encode()}}, id="non-ascii"),
        pytest.param({"subprotocols": ["realtime", f"{SUBPROTOCOL}wrong-key"]}, id="wrong-subprotocol"),
        pytest.param({"subprotocols": ["realtime", SECRET]}, id="bare-subprotocol"),
    ],
)
def test_handshake_with_invalid_credentials_is_refused(client, unit, kwargs):
    _assert_unauthorized(_refused_handshake(client, **kwargs))
    assert unit.session is None


def test_query_string_key_is_not_accepted(client):
    _assert_unauthorized(_refused_handshake(client, f"/v1/realtime?api_key={SECRET}"))


@pytest.mark.parametrize("scheme", ["Bearer", "bearer", "BEARER"])
def test_handshake_with_bearer_header_is_accepted(client, scheme):
    with client.websocket_connect("/v1/realtime", headers={"Authorization": f"{scheme} {SECRET}"}) as ws:
        assert ws.receive_json()["type"] == "session.created"


def test_browser_subprotocol_key_is_accepted_and_not_echoed(client):
    # Browsers cannot set WebSocket headers, so the stock @openai/agents
    # browser transport sends the key as a subprotocol.
    subprotocols = ["realtime", f"{SUBPROTOCOL}{SECRET}", "openai-agents-sdk.0.21.0"]
    with client.websocket_connect("/v1/realtime", subprotocols=subprotocols) as ws:
        assert ws.accepted_subprotocol == "realtime"
        assert ws.receive_json()["type"] == "session.created"


# ---------------------------------------------------------------------------
# HTTP routes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("method", "path"), PROTECTED_HTTP_ROUTES)
@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="missing"),
        pytest.param({"Authorization": "Bearer wrong-key"}, id="wrong"),
        pytest.param({"Sec-WebSocket-Protocol": f"{SUBPROTOCOL}wrong-key"}, id="wrong-subprotocol"),
    ],
)
def test_http_routes_require_the_key(client, method, path, headers):
    _assert_unauthorized(client.request(method, path, headers=headers))


@pytest.mark.parametrize(
    ("method", "path", "expected_status"),
    [
        ("GET", "/v1/pool", 200),
        # A non-SDP body reaches the WebRTC route's own content-type check.
        ("POST", "/v1/realtime/calls", 415 if router_module.WEBRTC_AVAILABLE else 501),
        ("DELETE", "/v1/realtime/calls/call_unknown", 404),
        # The LLM proxy is disabled in this app, so passing the gate reaches its 501.
        ("POST", "/v1/chat/completions", 501),
    ],
)
def test_http_routes_run_with_the_key(client, method, path, expected_status):
    response = client.request(method, path, headers={"Authorization": f"Bearer {SECRET}"})
    assert response.status_code == expected_status


# ---------------------------------------------------------------------------
# Secret handling
# ---------------------------------------------------------------------------


def test_key_is_compared_in_constant_time(client, monkeypatch):
    calls = []
    compare_digest = hmac.compare_digest

    def recording_compare_digest(a, b):
        calls.append((a, b))
        return compare_digest(a, b)

    monkeypatch.setattr(hmac, "compare_digest", recording_compare_digest)
    with client.websocket_connect("/v1/realtime", headers={"Authorization": f"Bearer {SECRET}"}) as ws:
        ws.receive_json()

    assert calls == [(SECRET.encode(), SECRET.encode())]


def test_keys_never_reach_the_logs(client, caplog):
    caplog.set_level(logging.DEBUG)
    rejected_key = "rejected-key-4b1e"

    _refused_handshake(client, headers={"Authorization": f"Bearer {rejected_key}"})
    _refused_handshake(client, subprotocols=["realtime", f"{SUBPROTOCOL}{rejected_key}"])
    client.get("/v1/pool", headers={"Authorization": f"Bearer {rejected_key}"})
    with client.websocket_connect("/v1/realtime", headers={"Authorization": f"Bearer {SECRET}"}) as ws:
        ws.receive_json()

    assert "Rejected unauthenticated" in caplog.text
    assert SECRET not in caplog.text
    assert rejected_key not in caplog.text


def test_server_arguments_repr_hides_the_key():
    assert SECRET not in repr(RealtimeServerArguments(api_key=SECRET))


async def test_handshake_is_closed_with_policy_violation_without_denial_extension():
    # ASGI servers that lack the WebSocket Denial Response extension answer a
    # close before accept with HTTP 403.
    sent = []

    async def route(scope, receive, send):
        raise AssertionError("the route must not run")

    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "websocket", "path": "/v1/realtime", "headers": [], "client": ("127.0.0.1", 50000)}
    await APIKeyMiddleware(route, api_key=SECRET)(scope, receive, send)

    assert [(message["type"], message.get("code")) for message in sent] == [("websocket.close", 1008)]


def test_middleware_requires_a_key():
    with pytest.raises(ValueError):
        APIKeyMiddleware(lambda scope, receive, send: None, api_key="")


# ---------------------------------------------------------------------------
# Key resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("configured", "environ", "expected"),
    [
        pytest.param("from-flag", {API_KEY_ENV: "from-env"}, "from-flag", id="flag-wins"),
        pytest.param(None, {API_KEY_ENV: "from-env"}, "from-env", id="env-fallback"),
        pytest.param(None, {API_KEY_ENV: "from-env\n"}, "from-env", id="env-trailing-newline"),
        pytest.param(None, {}, None, id="unset"),
        pytest.param("", {API_KEY_ENV: ""}, None, id="empty"),
        pytest.param("  ", {}, None, id="blank"),
    ],
)
def test_resolve_api_key(configured, environ, expected):
    assert resolve_api_key(configured, environ) == expected


def test_resolve_api_key_reads_the_process_environment(monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "from-env")
    assert resolve_api_key(None) == "from-env"
    assert API_KEY_ENV == "SPEECH_TO_SPEECH_API_KEY"
