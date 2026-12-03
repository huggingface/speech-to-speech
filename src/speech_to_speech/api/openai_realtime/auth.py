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
import re
from collections.abc import Mapping

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocket
from websockets.exceptions import InvalidStatus

logger = logging.getLogger(__name__)

API_KEY_ENV = "SPEECH_TO_SPEECH_API_KEY"
API_KEY_SUBPROTOCOL_PREFIX = "openai-insecure-api-key."
_WEBSOCKET_DENIAL_EXTENSION = "websocket.http.response"
# RFC 9110 token characters: the only ones a browser accepts in a WebSocket
# subprotocol, and all of them are safe in an Authorization header.
_API_KEY_PATTERN = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
# Statuses of a handshake that the server refused rather than failed to answer:
# 401 from this middleware, 403 from servers without the denial extension.
_REFUSED_HANDSHAKE_STATUSES = (401, 403)


def validate_api_key(key: str) -> str:
    """Return *key* if every client can present it, else raise ``ValueError``.

    The messages never include the key.
    """
    if not key:
        raise ValueError(f"The API key is set but empty; unset it (and {API_KEY_ENV}) to run without authentication.")
    if not _API_KEY_PATTERN.fullmatch(key):
        raise ValueError(
            "The API key may only use letters, digits and !#$%&'*+-.^_`|~, which every client can send; "
            "generate one with `openssl rand -hex 32`."
        )
    return key


def resolve_api_key(configured: str | None, environ: Mapping[str, str] | None = None) -> str | None:
    """Return the configured key, else ``SPEECH_TO_SPEECH_API_KEY``, else ``None``.

    Only a key that is absent everywhere leaves authentication off. Surrounding
    whitespace is dropped, and a key that is set but blank (a missing secret, an
    unset variable in a compose file) raises instead of starting an open
    server, as does a key that clients cannot send.
    """
    env = os.environ if environ is None else environ
    key = configured if configured is not None else env.get(API_KEY_ENV)
    if key is None:
        return None
    return validate_api_key(key.strip())


def is_refused_handshake(exc: BaseException) -> bool:
    """Whether a client's WebSocket handshake error is a refusal that retrying will not fix."""
    return isinstance(exc, InvalidStatus) and exc.response.status_code in _REFUSED_HANDSHAKE_STATUSES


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
        self.app = app
        self._api_key = validate_api_key(api_key).encode("ascii")

    def _is_authorized(self, scope: Scope) -> bool:
        # Starlette decodes header values as latin-1, so encoding back gives the
        # exact bytes the client sent. Comparing bytes also keeps compare_digest
        # from raising TypeError on non-ASCII input.
        return any(hmac.compare_digest(key.encode("latin-1"), self._api_key) for key in _presented_keys(scope))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket") or self._is_authorized(scope):
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        # The path arrives percent-decoded and is chosen by an unauthenticated
        # client: %r escapes line breaks, and the precision caps its length.
        logger.warning(
            "Rejected unauthenticated %s request to %.200r from %.100r",
            scope["type"],
            scope["path"],
            client[0] if client else "unknown client",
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
