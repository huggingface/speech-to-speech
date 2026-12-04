"""Time to first token and tokens/s of an OpenAI-compatible chat endpoint under concurrency.

Each request is a streamed voice-style turn: a system prompt, a conversation history padded to
a target prompt size, and a short user question. Two history modes:

- ``warm``: every request in a stream shares its history prefix with the previous one, as a
  growing conversation does, so the server's prefix cache applies.
- ``cold``: the history starts with a unique nonce, so the whole prompt is prefilled.

Usage:
    uv run --with httpx python scripts/llm_compare/bench_latency.py \
        --base-url http://localhost:8000/v1 --model NAME --out report.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
import uuid
from typing import Any

import httpx

SYSTEM = (
    "You are Reachy, a friendly desk robot with a camera, a head you can move and antennas. "
    "You help the person in front of you with small everyday things and keep them company. "
    "Your replies are spoken aloud: answer in one to three short sentences, plain text only."
)
QUESTIONS = [
    "What's a quick way to cool down a cup of tea?",
    "Why is the sky red at sunset?",
    "Give me one tip for sleeping better.",
    "How do I keep basil alive on a windowsill?",
    "What should I cook with eggs and spinach?",
    "Explain what a leap year is.",
    "How far away is the moon?",
    "What's a good stretch for a stiff neck?",
]
FILLER_TOPICS = ["plants", "cooking", "the weather", "music", "trains", "the ocean", "chess", "birds", "coffee"]


def _history(target_tokens: int, rng: random.Random, nonce: str | None) -> list[dict[str, str]]:
    """Fake earlier turns worth roughly ``target_tokens`` (about 4 characters per token)."""
    messages: list[dict[str, str]] = []
    if nonce:
        messages += [
            {"role": "user", "content": f"My session code is {nonce}."},
            {"role": "assistant", "content": "Got it."},
        ]
    chars = 0
    while chars < target_tokens * 4:
        topic = rng.choice(FILLER_TOPICS)
        user = f"Tell me something about {topic}, number {rng.randint(1, 10**6)}."
        reply = f"Here is a thought about {topic}. " + " ".join(
            f"Fact {rng.randint(1, 10**6)} about {topic} is worth knowing." for _ in range(6)
        )
        messages += [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]
        chars += len(user) + len(reply)
    return messages


async def _one(client: httpx.AsyncClient, args: argparse.Namespace, messages: list[dict[str, str]]) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": args.model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": args.max_tokens,
        "temperature": 0.7,
    }
    if args.extra_body:
        body.update(json.loads(args.extra_body))
    start = time.perf_counter()
    first = last = None
    usage: dict[str, Any] = {}
    text = ""
    async with client.stream("POST", f"{args.base_url}/chat/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = delta.get("content") or ""
                if piece or delta.get("tool_calls"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    text += piece
    end = time.perf_counter()
    out_tokens = usage.get("completion_tokens") or 0
    decode = (last - first) if first and last and last > first else None
    return {
        "ttft_s": (first - start) if first else None,
        "total_s": end - start,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": out_tokens,
        "decode_tps": (out_tokens - 1) / decode if decode and out_tokens > 1 else None,
        "chars": len(text),
    }


async def _stream(
    client: httpx.AsyncClient, args: argparse.Namespace, prompt_tokens: int, mode: str, seed: int
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    nonce = uuid.uuid4().hex
    history = _history(prompt_tokens, rng, nonce)
    results = []
    for turn in range(args.turns + 1):
        if mode == "cold" and turn:
            history = _history(prompt_tokens, rng, uuid.uuid4().hex)
        messages = [{"role": "system", "content": SYSTEM}, *history, {"role": "user", "content": rng.choice(QUESTIONS)}]
        result = await _one(client, args, messages)
        if mode == "warm":
            history = messages[1:] + [{"role": "assistant", "content": "Sure, here you go."}]
        # In warm mode the first turn only fills the prefix cache.
        if not (mode == "warm" and turn == 0) and not (mode == "cold" and turn == args.turns):
            results.append(result)
    return results


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, round(q * (len(values) - 1)))]


async def _cell(args: argparse.Namespace, prompt_tokens: int, mode: str, concurrency: int) -> dict[str, Any]:
    limits = httpx.Limits(max_connections=concurrency + 4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600), limits=limits) as client:
        start = time.perf_counter()
        streams = await asyncio.gather(
            *(_stream(client, args, prompt_tokens, mode, seed) for seed in range(concurrency)),
            return_exceptions=True,
        )
        wall = time.perf_counter() - start
    errors = [repr(s) for s in streams if isinstance(s, BaseException)]
    rows = [r for s in streams if not isinstance(s, BaseException) for r in s]
    ttft = [r["ttft_s"] for r in rows if r["ttft_s"] is not None]
    tps = [r["decode_tps"] for r in rows if r["decode_tps"]]
    return {
        "prompt_tokens_target": prompt_tokens,
        "mode": mode,
        "concurrency": concurrency,
        "requests": len(rows),
        "errors": errors[:3],
        "error_count": len(errors),
        "prompt_tokens_mean": statistics.fmean(r["prompt_tokens"] or 0 for r in rows) if rows else None,
        "cached_tokens_mean": statistics.fmean(r["cached_tokens"] or 0 for r in rows) if rows else None,
        "completion_tokens_mean": statistics.fmean(r["completion_tokens"] for r in rows) if rows else None,
        "ttft_p50_s": _pct(ttft, 0.5),
        "ttft_p95_s": _pct(ttft, 0.95),
        "ttft_max_s": max(ttft) if ttft else None,
        "decode_tps_p50": _pct(tps, 0.5),
        "aggregate_tps": sum(r["completion_tokens"] for r in rows) / wall if rows else None,
        "wall_s": wall,
        "rows": rows,
    }


async def _main(args: argparse.Namespace) -> None:
    cells = []
    for prompt_tokens in args.prompt_tokens:
        for mode in args.modes:
            for concurrency in args.concurrency:
                cell = await _cell(args, prompt_tokens, mode, concurrency)
                cells.append(cell)
                print(
                    f"prompt~{prompt_tokens:>6} {mode:4} c={concurrency:<3} "
                    f"ttft p50 {cell['ttft_p50_s'] or -1:.3f}s p95 {cell['ttft_p95_s'] or -1:.3f}s  "
                    f"decode p50 {cell['decode_tps_p50'] or -1:.1f} tok/s  "
                    f"aggregate {cell['aggregate_tps'] or -1:.1f} tok/s  "
                    f"out {cell['completion_tokens_mean'] or -1:.0f} tok  errors {cell['error_count']}",
                    flush=True,
                )
    with open(args.out, "w") as handle:
        json.dump({"label": args.label, "model": args.model, "notes": args.notes, "cells": cells}, handle, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--notes", default="")
    parser.add_argument("--extra-body", help="JSON merged into each request, e.g. chat_template_kwargs")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--turns", type=int, default=3, help="measured requests per stream")
    parser.add_argument("--prompt-tokens", type=int, nargs="+", default=[2000, 40000])
    parser.add_argument("--modes", nargs="+", default=["warm", "cold"], choices=["warm", "cold"])
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32, 64])
    asyncio.run(_main(parser.parse_args()))
