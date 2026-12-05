"""Hold each scripted conversation with a running Realtime server, in text, and keep the replies."""

from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any

from speech_to_speech.evals.chat_quality.scenarios import PERSONA_BY_KEY, conversations_for

RESPONSE_TIMEOUT_S = 120.0


@dataclass
class RunnerConfig:
    url: str = "ws://127.0.0.1:8765/v1/realtime"
    headers: dict[str, str] = field(default_factory=dict)
    concurrency: int = 3
    connect_attempts: int = 30


MAX_TOOL_ROUNDS = 3


async def _reply(ws: Any) -> tuple[str, list[tuple[str, str]], str | None]:
    """One response: its spoken text, its tool calls as (name, call id), and its status."""
    await ws.send(json.dumps({"type": "response.create"}))
    while True:
        event = json.loads(await asyncio.wait_for(ws.recv(), RESPONSE_TIMEOUT_S))
        if event.get("type") != "response.done":
            continue
        body = event.get("response") or {}
        text = ""
        calls: list[tuple[str, str]] = []
        for item in body.get("output") or []:
            if item.get("type") == "message":
                for part in item.get("content") or []:
                    text += part.get("text") or part.get("transcript") or ""
            elif item.get("type") == "function_call":
                calls.append((item["name"], item["call_id"]))
        return text.strip(), calls, body.get("status")


async def run_conversation(config: RunnerConfig, persona_key: str, conversation_key: str) -> dict[str, Any]:
    import websockets

    persona = PERSONA_BY_KEY[persona_key]
    turns: list[dict[str, Any]] = []
    async with websockets.connect(config.url, max_size=None, additional_headers=config.headers or None) as ws:
        session: dict[str, Any] = {
            "type": "realtime",
            "instructions": persona.instructions,
            "audio": {"input": {"turn_detection": None}},
        }
        if persona.tools:
            session["tools"] = list(persona.tools)
        await ws.send(json.dumps({"type": "session.update", "session": session}))
        for user, expected_tool in conversations_for(persona_key)[conversation_key]:
            item = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": user}]}
            await ws.send(json.dumps({"type": "conversation.item.create", "item": item}))
            spoken: list[str] = []
            called: list[str] = []
            status = None
            for _ in range(MAX_TOOL_ROUNDS):
                text, calls, status = await _reply(ws)
                if text:
                    spoken.append(text)
                called += [name for name, _call_id in calls]
                if not calls:
                    break
                for name, call_id in calls:
                    output = json.dumps(persona.tool_results.get(name, {}))
                    result = {"type": "function_call_output", "call_id": call_id, "output": output}
                    await ws.send(json.dumps({"type": "conversation.item.create", "item": result}))
            turn: dict[str, Any] = {"user": user, "reply": " ".join(spoken), "status": status}
            if persona.tools:
                turn |= {"calls": called, "expected_tool": expected_tool}
            turns.append(turn)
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
        for conversation in conversations_for(persona)
        if conversations is None or conversation in conversations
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
