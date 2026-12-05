"""Judge chat-quality reports in batches, for a judge that reads files rather than serving an API.

``prepare`` writes blinded batch files: each holds several conversation pairs (same persona, same
user turns, one from each report) labelled A and B in a shuffled order, plus the instructions. The
key that says which label is which report is written to a separate file the judge never sees.
``collect`` reads the judge's verdict files back, maps A/B to the reports and writes a duel file
and graded copies of both reports in the formats the chat-quality eval prints.

    python scripts/llm_compare/judge_batches.py prepare a.json b.json --dir batches --size 24
    # the judge reads batches/batch_NNN.md and writes batches/verdict_NNN.json
    python scripts/llm_compare/judge_batches.py collect a.json b.json --dir batches --judge NAME
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path
from typing import Any

from speech_to_speech.evals.chat_quality.judge import SCALES, transcript
from speech_to_speech.evals.chat_quality.report import build_report, render_comparison, render_duel
from speech_to_speech.evals.chat_quality.scenarios import PERSONA_BY_KEY

INSTRUCTIONS = """\
You are judging how pleasant two voice assistants are to talk to. Everything they say is spoken
aloud by a speech synthesizer. Below are {count} items. In each item both assistants were given the
same persona prompt and the same user turns. Which assistant is A and which is B changes from item
to item, so judge every item on its own.

For each item:
1. Score each assistant from 1 (bad) to 5 (excellent) on four scales. Be strict: 3 is acceptable,
   5 is rare.
{scales}
2. Pick the one you would rather talk to: "A", "B" or "tie". Length alone is not a virtue; these are
   spoken replies. Use "tie" only when you really cannot choose.

Write your verdicts as one JSON array with exactly {count} objects, in item order:
{{"id": <item id>, "A": {{"warmth": n, "fun": n, "persona": n, "spoken": n}},
 "B": {{"warmth": n, "fun": n, "persona": n, "spoken": n}}, "winner": "A" | "B" | "tie",
 "reason": "one short sentence"}}
"""


def _key(row: dict[str, Any]) -> tuple[str, str, int]:
    return row["persona"], row["conversation"], row["rep"]


def _pairs(report_a: dict[str, Any], report_b: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    by_key = {_key(row): row for row in report_b["results"] if row.get("turns")}
    return [(row, by_key[_key(row)]) for row in report_a["results"] if row.get("turns") and _key(row) in by_key]


def prepare(args: argparse.Namespace) -> None:
    report_a, report_b = (json.loads(Path(p).read_text()) for p in (args.report_a, args.report_b))
    rng = random.Random(args.seed)
    items = []
    for item_id, (row_a, row_b) in enumerate(_pairs(report_a, report_b)):
        items.append({"id": item_id, "key": list(_key(row_a)), "a_first": rng.random() < 0.5, "rows": (row_a, row_b)})
    # Mix personas and conversations within a batch so no batch is all one kind.
    rng.shuffle(items)
    directory = Path(args.dir)
    directory.mkdir(parents=True, exist_ok=True)
    scales = "\n".join(f"   - {name}: {text}" for name, text in SCALES.items())
    key: dict[str, Any] = {}
    for start in range(0, len(items), args.size):
        batch = items[start : start + args.size]
        number = start // args.size
        parts = [INSTRUCTIONS.format(count=len(batch), scales=scales)]
        for item in batch:
            first, second = item["rows"] if item["a_first"] else item["rows"][::-1]
            parts.append(
                f"## Item {item['id']}\n\nPersona prompt:\n{PERSONA_BY_KEY[item['key'][0]].instructions}\n\n"
                f"### Assistant A\n{transcript(first)}\n\n### Assistant B\n{transcript(second)}\n"
            )
            key[str(item["id"])] = {"key": item["key"], "a_first": item["a_first"], "batch": number}
        (directory / f"batch_{number:03d}.md").write_text("\n".join(parts))
    (directory / "key.private.json").write_text(json.dumps(key))
    print(f"{len(items)} items in {len(list(directory.glob('batch_*.md')))} batches under {directory}")


def _scores(value: Any) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    scores = {}
    for name in SCALES:
        score = value.get(name)
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 1 <= score <= 5:
            return None
        scores[name] = int(round(score))
    return scores


def collect(args: argparse.Namespace) -> None:
    report_a, report_b = (json.loads(Path(p).read_text()) for p in (args.report_a, args.report_b))
    directory = Path(args.dir)
    key = json.loads((directory / "key.private.json").read_text())
    rows_a = {_key(row): row for row in report_a["results"]}
    rows_b = {_key(row): row for row in report_b["results"]}
    outcomes = []
    seen: set[str] = set()
    bad = 0
    for path in sorted(directory.glob("verdict_*.json")):
        try:
            verdicts = json.loads(path.read_text())
        except json.JSONDecodeError:
            print(f"unreadable: {path.name}")
            continue
        for verdict in verdicts if isinstance(verdicts, list) else []:
            item = key.get(str(verdict.get("id"))) if isinstance(verdict, dict) else None
            winner = str(verdict.get("winner") or "").lower() if item else ""
            score_first, score_second = (_scores(verdict.get(label)) for label in ("A", "B")) if item else (None, None)
            if (
                not item
                or str(verdict["id"]) in seen
                or winner not in ("a", "b", "tie")
                or not score_first
                or not score_second
            ):
                bad += 1
                continue
            seen.add(str(verdict["id"]))
            persona, conversation, rep = item["key"]
            a_first = item["a_first"]
            reason = str(verdict.get("reason") or "")[:300]
            rows_a[(persona, conversation, rep)]["grade"] = {**(score_first if a_first else score_second), "note": ""}
            rows_b[(persona, conversation, rep)]["grade"] = {**(score_second if a_first else score_first), "note": ""}
            outcomes.append(
                {
                    "persona": persona,
                    "conversation": conversation,
                    "rep": rep,
                    "shown_first": "a" if a_first else "b",
                    "winner": "tie" if winner == "tie" else ("a" if (winner == "a") == a_first else "b"),
                    "reason": reason,
                }
            )
    outcomes.sort(key=lambda o: (o["persona"], o["conversation"], o["rep"]))
    labels = (report_a.get("label") or "a", report_b.get("label") or "b")
    judge = {"command": args.judge}
    (directory / "duel.json").write_text(
        json.dumps({"a": labels[0], "b": labels[1], "judge": judge, "outcomes": outcomes}, indent=1, ensure_ascii=False)
    )
    graded = []
    for report, name in ((report_a, "graded_a.json"), (report_b, "graded_b.json")):
        meta = {k: v for k, v in report.items() if k not in ("schema", "summary", "results")} | {"judge": judge}
        graded.append(build_report(meta, report["results"]))
        (directory / name).write_text(json.dumps(graded[-1], indent=1, ensure_ascii=False))
    print(f"{len(outcomes)} of {len(key)} items judged, {bad} verdicts unusable\n")
    print(render_duel(*labels, outcomes))
    print()
    for conversation in sorted({o["conversation"] for o in outcomes}):
        rows = [o for o in outcomes if o["conversation"] == conversation]
        a, b = (sum(1 for o in rows if o["winner"] == side) for side in ("a", "b"))
        print(f"{conversation}: {labels[0]} {a}, {labels[1]} {b}, tie {len(rows) - a - b}")
    margins = [
        statistics.fmean(
            rows_a[tuple(o[k] for k in ("persona", "conversation", "rep"))]["grade"][scale] for o in outcomes
        )
        - statistics.fmean(
            rows_b[tuple(o[k] for k in ("persona", "conversation", "rep"))]["grade"][scale] for o in outcomes
        )
        for scale in SCALES
    ]
    print("\nmean score difference, a minus b:", dict(zip(SCALES, (round(m, 2) for m in margins))))
    print()
    print(render_comparison(graded, by_persona=args.by_persona))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, func in (("prepare", prepare), ("collect", collect)):
        command = commands.add_parser(name)
        command.add_argument("report_a")
        command.add_argument("report_b")
        command.add_argument("--dir", required=True)
        command.set_defaults(func=func)
    commands.choices["prepare"].add_argument("--size", type=int, default=24)
    commands.choices["prepare"].add_argument("--seed", type=int, default=0)
    commands.choices["collect"].add_argument("--judge", default="batch judge", help="judge name stored in the outputs")
    commands.choices["collect"].add_argument("--by-persona", action="store_true")
    arguments = parser.parse_args()
    arguments.func(arguments)
