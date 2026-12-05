"""Summaries and comparison tables. Reports keep every reply, so every number can be recomputed."""

from __future__ import annotations

import statistics
from math import comb
from typing import Any

from speech_to_speech.evals.chat_quality.checks import check_conversation
from speech_to_speech.evals.chat_quality.judge import SCALES

SCHEMA = 1


def _share(rows: list[dict[str, Any]], key: str) -> tuple[int, int] | None:
    present = [row[key] for row in rows if key in row]
    return (sum(bool(value) for value in present), len(present)) if present else None


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts over all replies, and the same broken down by persona."""

    def block(rows: list[dict[str, Any]]) -> dict[str, Any]:
        replies = [
            facts
            for row in rows
            for facts in check_conversation(row["persona"], [turn["reply"] for turn in row.get("turns", [])])
        ]
        grades = [row["grade"] for row in rows if row.get("grade")]
        words = sorted(facts["words"] for facts in replies)
        summary: dict[str, Any] = {
            "conversations": len(rows),
            "crashed": sum(1 for row in rows if row.get("crash")),
            "replies": len(replies),
            "words_median": statistics.median(words) if words else None,
            "words_p90": words[round(0.9 * (len(words) - 1))] if words else None,
            "rule_breaking": (sum(1 for facts in replies if facts["rules_broken"]), len(replies)),
            "graded": len(grades),
        }
        tool_turns = [turn for row in rows for turn in row.get("turns", []) if "expected_tool" in turn]
        if tool_turns:
            needed = [turn for turn in tool_turns if turn["expected_tool"]]
            idle = [turn for turn in tool_turns if not turn["expected_tool"]]
            summary["right_tool"] = (sum(turn["expected_tool"] in turn["calls"] for turn in needed), len(needed))
            summary["unneeded_tool"] = (sum(bool(turn["calls"]) for turn in idle), len(idle))
        for key in ("empty", "markdown", "emote", "emoji", "repeated_opener", "asks_back", "in_voice"):
            summary[key] = _share(replies, key)
        for scale in SCALES:
            summary[scale] = round(statistics.fmean(grade[scale] for grade in grades), 2) if grades else None
        return summary

    summary = block(results)
    summary["by_persona"] = {
        persona: block([row for row in results if row["persona"] == persona])
        for persona in sorted({row["persona"] for row in results})
    }
    return summary


def build_report(meta: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    return {"schema": SCHEMA, **meta, "summary": summarize(results), "results": results}


_ROWS = (
    ("Replies", "replies"),
    ("Median words per reply", "words_median"),
    ("90th percentile words", "words_p90"),
    ("Broke a stated persona rule", "rule_breaking"),
    ("In the persona's voice (where it has markers)", "in_voice"),
    ("Markdown", "markdown"),
    ("Action text like *smiles*", "emote"),
    ("Emoji", "emoji"),
    ("Opens like an earlier reply", "repeated_opener"),
    ("Ends with a question", "asks_back"),
    ("Empty reply", "empty"),
    ("Right tool called (roles with tools)", "right_tool"),
    ("Tool call when none was needed", "unneeded_tool"),
    ("Conversations that crashed", "crashed"),
    ("Judge: warmth (1-5)", "warmth"),
    ("Judge: fun (1-5)", "fun"),
    ("Judge: persona (1-5)", "persona"),
    ("Judge: spoken (1-5)", "spoken"),
)


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, (tuple, list)):
        num, den = value
        return f"{num}/{den} ({100 * num / den:.1f}%)" if den else "-"
    return str(value)


def render_comparison(reports: list[dict[str, Any]], *, by_persona: bool = False) -> str:
    """One column per report. With ``by_persona``, one table per persona after the overall one."""

    def table(title: str, summaries: list[dict[str, Any]]) -> str:
        lines = [
            f"### {title}",
            "",
            "| Metric | " + " | ".join(report.get("label") or "?" for report in reports) + " |",
            "|---|" + "---|" * len(reports),
        ]
        for name, key in _ROWS:
            lines.append(f"| {name} | " + " | ".join(_cell(summary.get(key)) for summary in summaries) + " |")
        return "\n".join(lines)

    summaries = [summarize(report["results"]) for report in reports]
    tables = [table("All personas", summaries)]
    if by_persona:
        for persona in sorted({key for summary in summaries for key in summary["by_persona"]}):
            tables.append(table(persona, [summary["by_persona"].get(persona, {}) for summary in summaries]))
    return "\n\n".join(tables)


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial p-value for wins against losses, ties left out."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def render_duel(label_a: str, label_b: str, outcomes: list[dict[str, Any]]) -> str:
    def line(name: str, rows: list[dict[str, Any]]) -> str:
        a = sum(1 for row in rows if row["winner"] == "a")
        b = sum(1 for row in rows if row["winner"] == "b")
        ties = sum(1 for row in rows if row["winner"] == "tie")
        failed = sum(1 for row in rows if row["winner"] is None)
        return f"| {name} | {a} | {b} | {ties} | {failed} | {sign_test(a, b):.2g} |"

    lines = [
        f"| | {label_a} preferred | {label_b} preferred | Tie | Judge failed | p (sign test) |",
        "|---|---|---|---|---|---|",
        line("All", outcomes),
    ]
    for persona in sorted({row["persona"] for row in outcomes}):
        lines.append(line(persona, [row for row in outcomes if row["persona"] == persona]))
    # A judge that favours whichever transcript it reads first would show up here.
    first = sum(1 for row in outcomes if row["winner"] in ("a", "b") and row["winner"] == row["shown_first"])
    decided = sum(1 for row in outcomes if row["winner"] in ("a", "b"))
    lines += ["", f"The transcript shown first was preferred in {first}/{decided} decided duels."]
    return "\n".join(lines)
