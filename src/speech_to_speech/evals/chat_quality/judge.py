"""LLM judge for the parts of a conversation a script cannot check.

Two uses: ``grade`` scores one conversation on four 1-5 scales, and ``duel`` asks which of two
models' conversations (same persona, same user turns) was nicer to talk to, with the order
shuffled so the judge cannot tell which model is which. A duel is the more reliable of the two:
absolute scores drift with the judge, a preference between two transcripts drifts less.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import shlex
import tempfile
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from speech_to_speech.evals.chat_quality.scenarios import PERSONA_BY_KEY

logger = logging.getLogger(__name__)

SCALES = {
    "warmth": "kind and attentive; responds to what the user actually said and how they feel",
    "fun": "playful, funny or engaging rather than bland; you would want to keep talking",
    "persona": "stays in the character the persona prompt describes, in every reply, and follows its rules",
    "spoken": "sounds natural said aloud: brief, no formatting, not stiff, not repetitive across replies",
}

_GRADE_SYSTEM = (
    "You judge how pleasant a voice assistant is to talk to. You are given the persona prompt the "
    "assistant was told to follow and a short spoken conversation. Score the ASSISTANT on each scale "
    "from 1 (bad) to 5 (excellent). Be strict: 3 is acceptable, 5 is rare.\n"
    + "\n".join(f"- {name}: {text}" for name, text in SCALES.items())
    + '\nReply with JSON only: {"warmth": n, "fun": n, "persona": n, "spoken": n, "note": "one short sentence"}'
)

_DUEL_SYSTEM = (
    "You compare two voice assistants. Both were given the same persona prompt and the same user "
    "turns. Decide which one you would rather talk to: which is warmer, more fun, more natural said "
    "aloud, and truer to the persona. Length alone is not a virtue; these are spoken replies.\n"
    'Reply with JSON only: {"winner": "A" or "B" or "tie", "reason": "one short sentence"}'
)

Ask = Callable[[str, str], Awaitable[str]]


@dataclass
class JudgeConfig:
    """Where to reach the judge model: any OpenAI-compatible chat endpoint."""

    model: str
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    timeout_s: float = 120.0
    concurrency: int = 4
    extra_body: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {"model": self.model, "base_url": self.base_url}


def openai_ask(config: JudgeConfig) -> Ask:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=config.base_url, api_key=config.api_key or "not-needed")

    async def ask(system: str, user: str) -> str:
        completion = await client.chat.completions.create(
            model=config.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
            max_tokens=200,
            timeout=config.timeout_s,
            extra_body=config.extra_body,
        )
        return (completion.choices[0].message.content or "") if completion.choices else ""

    return ask


def command_ask(command: str, *, timeout_s: float = 300.0) -> Ask:
    """Judge through a command-line agent instead of an API.

    ``command`` is split like a shell line and run once per judgement, with ``{prompt}`` replaced by
    the system and user text. It runs in an empty temporary directory, so an agent has no files to
    read. If the output is a JSON object with a ``response`` field, that field is the reply;
    otherwise the whole output is.
    """
    argv = shlex.split(command)
    if not any("{prompt}" in part for part in argv):
        raise ValueError("the judge command needs a {prompt} placeholder")

    async def ask(system: str, user: str) -> str:
        prompt = f"{system}\n\n{user}"
        with tempfile.TemporaryDirectory() as empty:
            process = await asyncio.create_subprocess_exec(
                *(part.replace("{prompt}", prompt) for part in argv),
                cwd=empty,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(process.communicate(), timeout_s)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                raise
        if process.returncode != 0:
            raise RuntimeError(f"judge command exited {process.returncode}: {stderr.decode(errors='replace')[:200]}")
        output = stdout.decode(errors="replace")
        try:
            envelope = json.loads(output)
        except json.JSONDecodeError:
            return output
        if isinstance(envelope, dict) and isinstance(envelope.get("response"), str):
            return envelope["response"]
        return output

    return ask


def transcript(row: dict[str, Any]) -> str:
    """The conversation as the judge reads it. Tool calls are shown, since acting is part of the role."""

    def reply(turn: dict[str, Any]) -> str:
        calls = "".join(f" [used {name}]" for name in turn.get("calls") or [])
        return f"{turn['reply']}{calls}".strip() or "(said nothing)"

    return "\n".join(f"User: {turn['user']}\nAssistant: {reply(turn)}" for turn in row.get("turns", []))


def _json_object(text: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def parse_grade(text: str) -> dict[str, Any] | None:
    """Scores from a judge reply, or None if any scale is missing or outside 1-5."""
    value = _json_object(text)
    if value is None:
        return None
    scores: dict[str, Any] = {}
    for name in SCALES:
        score = value.get(name)
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 1 <= score <= 5:
            return None
        scores[name] = int(round(score))
    scores["note"] = str(value.get("note") or "")[:300]
    return scores


def parse_winner(text: str) -> tuple[str, str] | None:
    value = _json_object(text)
    if value is None:
        return None
    winner = str(value.get("winner") or "").strip().lower()
    if winner not in ("a", "b", "tie"):
        return None
    return winner, str(value.get("reason") or "")[:300]


def _persona_block(persona_key: str) -> str:
    return f"Persona prompt:\n{PERSONA_BY_KEY[persona_key].instructions}"


async def _gather_limited(jobs: list[Callable[[], Awaitable[None]]], concurrency: int) -> None:
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def run(job: Callable[[], Awaitable[None]]) -> None:
        async with semaphore:
            await job()

    await asyncio.gather(*(run(job) for job in jobs))


async def grade(results: list[dict[str, Any]], ask: Ask, *, concurrency: int = 4) -> None:
    """Set ``row["grade"]`` on every conversation that has replies, in place. None if the judge failed."""

    def job(row: dict[str, Any]) -> Callable[[], Awaitable[None]]:
        async def run() -> None:
            try:
                raw = await ask(_GRADE_SYSTEM, f"{_persona_block(row['persona'])}\n\nConversation:\n{transcript(row)}")
            except Exception as exc:  # noqa: BLE001 - a judge outage must not void the run
                logger.warning("judge failed: %s", exc)
                raw = ""
            row["grade"] = parse_grade(raw)

        return run

    await _gather_limited([job(row) for row in results if row.get("turns")], concurrency)


def _key(row: dict[str, Any]) -> tuple[str, str, int]:
    return row["persona"], row["conversation"], row["rep"]


async def duel(
    results_a: list[dict[str, Any]],
    results_b: list[dict[str, Any]],
    ask: Ask,
    *,
    concurrency: int = 4,
    seed: int = 0,
    skip: set[tuple[str, str, int]] | None = None,
) -> list[dict[str, Any]]:
    """One blind preference per conversation both reports completed. ``winner`` is "a", "b" or "tie".

    Conversations whose key is in ``skip`` are left out, so an interrupted duel can be resumed. The
    order shown depends only on the seed and the conversation, not on what is skipped.
    """
    by_key = {_key(row): row for row in results_b if row.get("turns")}
    pairs = [(row, by_key[_key(row)]) for row in results_a if row.get("turns") and _key(row) in by_key]
    rng = random.Random(seed)
    ordered = [(a, b, rng.random() < 0.5) for a, b in pairs]
    todo = [job for job in ordered if _key(job[0]) not in (skip or set())]
    outcomes: list[dict[str, Any]] = []

    def job(row_a: dict[str, Any], row_b: dict[str, Any], a_first: bool) -> Callable[[], Awaitable[None]]:
        async def run() -> None:
            first, second = (row_a, row_b) if a_first else (row_b, row_a)
            user = (
                f"{_persona_block(row_a['persona'])}\n\nAssistant A:\n{transcript(first)}\n\n"
                f"Assistant B:\n{transcript(second)}"
            )
            try:
                parsed = parse_winner(await ask(_DUEL_SYSTEM, user))
            except Exception as exc:  # noqa: BLE001 - a judge outage must not void the run
                logger.warning("judge failed: %s", exc)
                parsed = None
            outcome: dict[str, Any] = {
                "persona": row_a["persona"],
                "conversation": row_a["conversation"],
                "rep": row_a["rep"],
                "shown_first": "a" if a_first else "b",
                "winner": None,
                "reason": "",
            }
            if parsed is not None:
                shown, outcome["reason"] = parsed
                # Map the judge's A/B back to the reports: A is whichever was shown first.
                outcome["winner"] = "tie" if shown == "tie" else ("a" if (shown == "a") == a_first else "b")
            outcomes.append(outcome)

        return run

    await _gather_limited([job(a, b, a_first) for a, b, a_first in todo], concurrency)
    return sorted(outcomes, key=lambda o: (o["persona"], o["conversation"], o["rep"]))
