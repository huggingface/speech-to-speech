"""The WebSocket route keeps a client event that arrives as its shutdown poll expires.

While it waits for the client, the route wakes every ``CLIENT_RECEIVE_POLL_S``
to check ``stop_event``. It used to do that with ``asyncio.wait_for``, which
cancels the pending receive at every deadline. Starlette's ``TestClient`` feeds
the app from an anyio memory stream, and that stream gives a message directly
to the receive waiting for it: a cancellation that reaches the receive after
the hand-over, before it has run again, takes the message with it. A test that
sent an event about one poll interval after the previous one occasionally never
got its reply and hung.

The test runs the route as a bare ASGI app on the same kind of stream and
blocks the event loop across a poll deadline, so the hand-over and the deadline
are handled in the same loop iteration, in a chosen order, every time.
"""

import asyncio
import json
import math
import time
from threading import Event as ThreadingEvent

import anyio
import pytest

import speech_to_speech.api.openai_realtime.websocket_router as router_module
from tests.openai_realtime.conftest import make_pipeline_unit

# How long before and after the poll deadline the event loop is held.
_MARGIN_S = 0.02
_REPLY_TIMEOUT_S = 5.0

_SCOPE = {
    "type": "websocket",
    "asgi": {"version": "3.0"},
    "scheme": "ws",
    "path": "/v1/realtime",
    "raw_path": b"/v1/realtime",
    "root_path": "",
    "query_string": b"",
    "headers": [],
    "client": ("testclient", 50000),
    "server": ("testserver", 80),
    "subprotocols": [],
    "state": {},
}


# Which order lost the event depended on how asyncio.wait_for cancels: hand-over
# first on Python 3.12+ (the timeout cancels the route's own task), deadline
# first on 3.11 (it cancels a wrapper task once the route has woken up).
@pytest.mark.asyncio
@pytest.mark.parametrize("hand_over", ["before_deadline", "after_deadline"])
async def test_client_event_handed_over_at_a_poll_deadline_is_dispatched(hand_over):
    loop = asyncio.get_running_loop()
    app = router_module.create_app(pool=[make_pipeline_unit()], stop_event=ThreadingEvent())
    # The same stream Starlette's TestClient passes to the app as its ASGI receive.
    to_app, app_receive = anyio.create_memory_object_stream(math.inf)
    from_app: asyncio.Queue = asyncio.Queue()
    client_event = {
        "type": "websocket.receive",
        "text": json.dumps({"type": "conversation.item.retrieve", "item_id": "missing"}),
    }

    def hold_loop_across_poll_deadline() -> None:
        if hand_over == "before_deadline":
            # Runs first in the next loop iteration, ahead of the expired poll timer.
            loop.call_soon(to_app.send_nowait, client_event)
        else:
            # Due after the poll timer, and both are overdue once the loop resumes.
            loop.call_later(1.5 * _MARGIN_S, to_app.send_nowait, client_event)
        time.sleep(2 * _MARGIN_S)

    receive_calls = 0

    async def receive():
        nonlocal receive_calls
        receive_calls += 1
        if receive_calls == 2:
            # The first call returned websocket.connect. This one is the route
            # starting to wait for a client event, one poll interval before
            # its first deadline.
            loop.call_later(router_module.CLIENT_RECEIVE_POLL_S - _MARGIN_S, hold_loop_across_poll_deadline)
        return await app_receive.receive()

    async def send(message) -> None:
        from_app.put_nowait(message)

    async def next_server_event() -> dict:
        message = await asyncio.wait_for(from_app.get(), timeout=_REPLY_TIMEOUT_S)
        assert message["type"] == "websocket.send"
        return json.loads(message["text"])

    with to_app, app_receive:
        to_app.send_nowait({"type": "websocket.connect"})
        route = asyncio.ensure_future(app(_SCOPE, receive, send))
        try:
            assert (await asyncio.wait_for(from_app.get(), timeout=_REPLY_TIMEOUT_S))["type"] == "websocket.accept"
            assert (await next_server_event())["type"] == "session.created"

            try:
                reply = await next_server_event()
            except TimeoutError:
                pytest.fail("the client event handed over at the poll deadline was never dispatched")
            assert reply["type"] == "error"
            assert "missing" in reply["error"]["message"]
        finally:
            to_app.send_nowait({"type": "websocket.disconnect", "code": 1000})
            await asyncio.wait_for(route, timeout=_REPLY_TIMEOUT_S)
            # No handler chain drains SESSION_END here, so end the release wait.
            release_tasks = [task for task in router_module._release_tasks if task.get_loop() is loop]
            for task in release_tasks:
                task.cancel()
            await asyncio.gather(*release_tasks, return_exceptions=True)
