"""How pleasant a model is to talk to, through a running Realtime server.

    run      hold every persona x conversation and save the replies with automatic checks
    grade    add LLM-judge scores (warmth, fun, persona, spoken) to a report
    duel     blind preference between two reports, conversation by conversation
    compare  print reports side by side

The server needs a real LLM only; see the tool-use eval's ``fake-speech`` and ``server-config``
commands for a text-only server.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from speech_to_speech.evals.chat_quality.judge import Ask, JudgeConfig, command_ask, duel, grade, openai_ask
from speech_to_speech.evals.chat_quality.report import build_report, render_comparison, render_duel
from speech_to_speech.evals.chat_quality.runner import RunnerConfig, run_all
from speech_to_speech.evals.chat_quality.scenarios import PERSONA_BY_KEY, conversations_for

DEFAULT_URL = "ws://127.0.0.1:8765/v1/realtime"


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def _save(path: str, report: dict) -> None:
    Path(path).write_text(json.dumps(report, indent=1, ensure_ascii=False))


def _judge(args: argparse.Namespace) -> tuple[Ask, dict] | None:
    """The judge to ask and how to describe it in reports, or None after printing why not."""
    if bool(args.judge_command) == bool(args.judge_model):
        print("give exactly one of --judge-model or --judge-command", file=sys.stderr)
        return None
    if args.judge_command:
        return command_ask(args.judge_command), {"command": args.judge_name or args.judge_command.split()[0]}
    key = None
    if args.judge_api_key_env:
        key = os.environ.get(args.judge_api_key_env, "").strip()
        if not key:
            print(f"{args.judge_api_key_env} is not set", file=sys.stderr)
            return None
    extra = json.loads(args.judge_extra_body) if args.judge_extra_body else None
    config = JudgeConfig(model=args.judge_model, base_url=args.judge_base_url, api_key=key, extra_body=extra)
    return openai_ask(config), config.to_dict()


def _run(args: argparse.Namespace) -> int:
    headers = {}
    if args.token_env:
        token = os.environ.get(args.token_env, "").strip()
        if not token:
            print(f"{args.token_env} is not set", file=sys.stderr)
            return 2
        headers["Authorization"] = f"Bearer {token}"
    config = RunnerConfig(url=args.url, headers=headers, concurrency=args.concurrency)
    started = datetime.now(timezone.utc).isoformat()
    results = asyncio.run(
        run_all(
            config,
            args.reps,
            personas=tuple(args.personas) if args.personas else None,
            conversations=tuple(args.conversations) if args.conversations else None,
            seed=args.seed,
        )
    )
    meta = {"label": args.label, "url": args.url, "reps": args.reps, "started_at": started, "notes": args.notes}
    report = build_report(meta, results)
    _save(args.out, report)
    print(render_comparison([report], by_persona=True))
    return 0


def _grade(args: argparse.Namespace) -> int:
    judge = _judge(args)
    if judge is None:
        return 2
    ask, described = judge
    report = _load(args.report)
    todo = [row for row in report["results"] if not row.get("grade")] if args.resume else report["results"]
    asyncio.run(grade(todo, ask, concurrency=args.judge_concurrency))
    meta = {k: v for k, v in report.items() if k not in ("schema", "summary", "results")}
    meta["judge"] = described
    report = build_report(meta, report["results"])
    _save(args.out or args.report, report)
    print(render_comparison([report], by_persona=True))
    return 0


def _duel(args: argparse.Namespace) -> int:
    judge = _judge(args)
    if judge is None:
        return 2
    ask, described = judge
    report_a, report_b = _load(args.report_a), _load(args.report_b)
    done: list[dict] = []
    if args.resume and args.out and Path(args.out).exists():
        done = [o for o in _load(args.out)["outcomes"] if o["winner"] is not None]
    outcomes = asyncio.run(
        duel(
            report_a["results"],
            report_b["results"],
            ask,
            concurrency=args.judge_concurrency,
            seed=args.seed,
            skip={(o["persona"], o["conversation"], o["rep"]) for o in done},
        )
    )
    outcomes = sorted(done + outcomes, key=lambda o: (o["persona"], o["conversation"], o["rep"]))
    labels = (report_a.get("label") or "a", report_b.get("label") or "b")
    if args.out:
        _save(args.out, {"a": labels[0], "b": labels[1], "judge": described, "outcomes": outcomes})
    print(render_duel(*labels, outcomes))
    return 0


def _compare(args: argparse.Namespace) -> int:
    print(render_comparison([_load(path) for path in args.reports], by_persona=args.by_persona))
    return 0


def _add_judge_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--judge-model", help="model name on an OpenAI-compatible endpoint")
    parser.add_argument(
        "--judge-command",
        help="judge through a command-line agent instead: a command with a {prompt} placeholder",
    )
    parser.add_argument("--judge-name", help="how to name a --judge-command judge in reports")
    parser.add_argument("--resume", action="store_true", help="only judge what has no verdict yet")
    parser.add_argument("--judge-base-url", help="OpenAI-compatible base URL, ending in /v1")
    parser.add_argument("--judge-api-key-env", help="env var holding the judge API key")
    parser.add_argument("--judge-concurrency", type=int, default=4)
    parser.add_argument("--judge-extra-body", help="JSON merged into judge requests, e.g. to turn thinking off")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m speech_to_speech.evals.chat_quality",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="hold the conversations and save a report")
    run.add_argument("--url", default=DEFAULT_URL)
    run.add_argument("--out", required=True, help="report JSON path")
    run.add_argument("--label", default="", help="name shown in tables")
    run.add_argument("--reps", type=int, default=3, help="repetitions of each persona x conversation")
    run.add_argument("--personas", nargs="+", choices=sorted(PERSONA_BY_KEY))
    run.add_argument(
        "--conversations",
        nargs="+",
        choices=sorted({key for persona in PERSONA_BY_KEY for key in conversations_for(persona)}),
    )
    run.add_argument("--concurrency", type=int, default=3, help="keep below the server's num_pipelines")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--token-env", help="env var holding a bearer token for the server, if it needs one")
    run.add_argument("--notes", default="", help="free text stored in the report (model, template, commit)")
    run.set_defaults(func=_run)

    grade_cmd = commands.add_parser("grade", help="add judge scores to a report, in place")
    grade_cmd.add_argument("report")
    grade_cmd.add_argument("--out", help="write the graded report here instead of in place")
    _add_judge_arguments(grade_cmd)
    grade_cmd.set_defaults(func=_grade)

    duel_cmd = commands.add_parser("duel", help="blind preference between two reports")
    duel_cmd.add_argument("report_a")
    duel_cmd.add_argument("report_b")
    duel_cmd.add_argument("--out", help="save every outcome and the judge's reasons")
    duel_cmd.add_argument("--seed", type=int, default=0)
    _add_judge_arguments(duel_cmd)
    duel_cmd.set_defaults(func=_duel)

    compare = commands.add_parser("compare", help="print reports side by side")
    compare.add_argument("reports", nargs="+")
    compare.add_argument("--by-persona", action="store_true")
    compare.set_defaults(func=_compare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
