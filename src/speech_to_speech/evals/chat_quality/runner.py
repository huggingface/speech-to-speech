"""Hold each scripted conversation with a running Realtime server, in text, and keep the replies."""

from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any

from speech_to_speech.evals.chat_quality.scenarios import CONVERSATIONS, PERSONA_BY_KEY

RESPONSE_TIMEOUT_S = 120.0


@dataclass
class RunnerConfig:
    url: str = "ws://127.0.0.1:8765/v1/realtime"
    headers: dict[str, str] = field(default_factory=dict)
    concurrency: int = 3
    connect_attempts: int = 30


async def _reply(ws: Any) -> tuple[str, str | None]:
    await ws.send(json.dumps({"type": "response.create"}))
    while True:
        event = json.loads(await asyncio.wait_for(ws.recv(), RESPONSE_TIMEOUT_S))
        if event.get("type") != "response.done":
            continue
        body = event.get("response") or {}
        text = ""
        for item in body.get("output") or []:
            if item.get("type") == "message":
                for part in item.get("content") or []:
                    text += part.get("text") or part.get("transcript") or ""
        return text.strip(), body.get("status")


async def run_conversation(config: RunnerConfig, persona_key: str, conversation_key: str) -> dict[str, Any]:
    import websockets

    turns: list[dict[str, Any]] = []
    async with websockets.connect(config.url, max_size=None, additional_headers=config.headers or None) as ws:
        session = {
            "type": "realtime",
            "instructions": PERSONA_BY_KEY[persona_key].instructions,
            "audio": {"input": {"turn_detection": None}},
        }
        await ws.send(json.dumps({"type": "session.update", "session": session}))
        for user in CONVERSATIONS[conversation_key]:
            item = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": user}]}
            await ws.send(json.dumps({"type": "conversation.item.create", "item": item}))
            reply, status = await _reply(ws)
            turns.append({"user": user, "reply": reply, "status": status})
    return {"turns": turns}


async def run_all(
    config: RunnerConfig,
    reps: int,
    *,
    personas: tuple[str, ...] | None = None,
    conversations: tuple[str, ...] | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Run every persona with every conversation ``reps`` times, ``config.concurrency`` at a time."""
    jobs = [
        (persona, conversation, rep)
        for persona in (personas or tuple(PERSONA_BY_KEY))
        for conversation in (conversations or tuple(CONVERSATIONS))
        for rep in range(reps)
    ]
    random.Random(seed).shuffle(jobs)
    semaphore = asyncio.Semaphore(config.concurrency)
    results: list[dict[str, Any]] = []

    async def one(persona: str, conversation: str, rep: int) -> None:
        async with semaphore:
            started = time.monotonic()
            row: dict[str, Any] = {"persona": persona, "conversation": conversation, "rep": rep}
            for _attempt in range(config.connect_attempts):
                try:
                    row.update(await run_conversation(config, persona, conversation))
                    row.pop("crash", None)
                    break
                except Exception as exc:  # noqa: BLE001 - recorded in the report
                    row["crash"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                    # The server frees a pipeline slot shortly after a client disconnects.
                    if "slots are in use" not in str(exc):
                        break
                    await asyncio.sleep(2)
            row["seconds"] = round(time.monotonic() - started, 1)
            results.append(row)

    await asyncio.gather(*(one(*job) for job in jobs))
    return sorted(results, key=lambda r: (r["persona"], r["conversation"], r["rep"]))
