"""Optional shared API key for the Realtime server.

With a key configured, every HTTP request and WebSocket handshake must present
it before any route runs, so a refused WebSocket never claims a pipeline unit.
Clients present it the way OpenAI Realtime clients already do: an
``Authorization: Bearer <key>`` header (Python SDK, WebRTC SDP offer), or the
``openai-insecure-api-key.<key>`` WebSocket subprotocol that browser SDKs send
because browsers cannot set WebSocket headers. Query-string keys are not
accepted because access logs print the query. Neither the expected nor a
presented key is ever logged.
"""

import hmac
import logging
import os
from collections.abc import Mapping

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocket

logger = logging.getLogger(__name__)

API_KEY_ENV = "SPEECH_TO_SPEECH_API_KEY"
API_KEY_SUBPROTOCOL_PREFIX = "openai-insecure-api-key."
_WEBSOCKET_DENIAL_EXTENSION = "websocket.http.response"


def resolve_api_key(configured: str | None, environ: Mapping[str, str] | None = None) -> str | None:
    """Return the configured key, else ``SPEECH_TO_SPEECH_API_KEY``.

    Surrounding whitespace is dropped, and an empty result means no key, so an
    empty variable or option leaves authentication off instead of accepting an
    empty token.
    """
    env = os.environ if environ is None else environ
    key = (configured or env.get(API_KEY_ENV) or "").strip()
    return key or None


def _presented_keys(scope: Scope) -> list[str]:
    """Collect the keys a request offers, from the bearer header and the WebSocket subprotocols."""
    headers = Headers(scope=scope)
    keys = []
    scheme, _, credentials = headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer":
        keys.append(credentials.strip())
    for protocol in ",".join(headers.getlist("sec-websocket-protocol")).split(","):
        protocol = protocol.strip()
        if protocol.startswith(API_KEY_SUBPROTOCOL_PREFIX):
            keys.append(protocol.removeprefix(API_KEY_SUBPROTOCOL_PREFIX))
    return keys


class APIKeyMiddleware:
    """ASGI middleware that refuses HTTP requests and WebSocket handshakes without the API key.

    HTTP requests get 401 with ``WWW-Authenticate: Bearer`` and an OpenAI-style
    ``invalid_api_key`` error body. WebSocket handshakes get the same 401 through
    the WebSocket Denial Response extension, or, on servers without it, a close
    before accept, which the server answers with HTTP 403.
    """

    def __init__(self, app: ASGIApp, api_key: str) -> None:
        if not api_key:
            raise ValueError("APIKeyMiddleware requires a non-empty API key")
        self.app = app
        self._api_key = api_key.encode()

    def _is_authorized(self, scope: Scope) -> bool:
        # Bytes keep compare_digest valid for any header value; on two str
        # arguments it raises TypeError for non-ASCII input.
        return any(hmac.compare_digest(key.encode(), self._api_key) for key in _presented_keys(scope))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket") or self._is_authorized(scope):
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        logger.warning(
            f"Rejected unauthenticated {scope['type']} request to {scope['path']} "
            f"from {client[0] if client else 'unknown client'}"
        )
        response = JSONResponse(
            {
                "error": {
                    "message": "Missing or invalid API key.",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            },
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
        if scope["type"] == "http":
            await response(scope, receive, send)
            return
        websocket = WebSocket(scope, receive, send)
        if _WEBSOCKET_DENIAL_EXTENSION in scope.get("extensions", {}):
            await websocket.send_denial_response(response)
        else:
            await websocket.close(code=1008)
