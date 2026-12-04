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

from speech_to_speech.evals.chat_quality.judge import JudgeConfig, duel, grade, openai_ask
from speech_to_speech.evals.chat_quality.report import build_report, render_comparison, render_duel
from speech_to_speech.evals.chat_quality.runner import RunnerConfig, run_all
from speech_to_speech.evals.chat_quality.scenarios import CONVERSATIONS, PERSONA_BY_KEY

DEFAULT_URL = "ws://127.0.0.1:8765/v1/realtime"


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def _save(path: str, report: dict) -> None:
    Path(path).write_text(json.dumps(report, indent=1, ensure_ascii=False))


def _judge_config(args: argparse.Namespace) -> JudgeConfig | None:
    key = None
    if args.judge_api_key_env:
        key = os.environ.get(args.judge_api_key_env, "").strip()
        if not key:
            print(f"{args.judge_api_key_env} is not set", file=sys.stderr)
            return None
    extra = json.loads(args.judge_extra_body) if args.judge_extra_body else None
    return JudgeConfig(
        model=args.judge_model,
        base_url=args.judge_base_url,
        api_key=key,
        concurrency=args.judge_concurrency,
        extra_body=extra,
    )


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
    config = _judge_config(args)
    if config is None:
        return 2
    report = _load(args.report)
    asyncio.run(grade(report["results"], openai_ask(config), concurrency=config.concurrency))
    meta = {k: v for k, v in report.items() if k not in ("schema", "summary", "results")}
    meta["judge"] = config.to_dict()
    report = build_report(meta, report["results"])
    _save(args.report, report)
    print(render_comparison([report], by_persona=True))
    return 0


def _duel(args: argparse.Namespace) -> int:
    config = _judge_config(args)
    if config is None:
        return 2
    report_a, report_b = _load(args.report_a), _load(args.report_b)
    outcomes = asyncio.run(
        duel(
            report_a["results"],
            report_b["results"],
            openai_ask(config),
            concurrency=config.concurrency,
            seed=args.seed,
        )
    )
    labels = (report_a.get("label") or "a", report_b.get("label") or "b")
    if args.out:
        _save(args.out, {"a": labels[0], "b": labels[1], "judge": config.to_dict(), "outcomes": outcomes})
    print(render_duel(*labels, outcomes))
    return 0


def _compare(args: argparse.Namespace) -> int:
    print(render_comparison([_load(path) for path in args.reports], by_persona=args.by_persona))
    return 0


def _add_judge_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--judge-model", required=True)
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
    run.add_argument("--conversations", nargs="+", choices=sorted(CONVERSATIONS))
    run.add_argument("--concurrency", type=int, default=3, help="keep below the server's num_pipelines")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--token-env", help="env var holding a bearer token for the server, if it needs one")
    run.add_argument("--notes", default="", help="free text stored in the report (model, template, commit)")
    run.set_defaults(func=_run)

    grade_cmd = commands.add_parser("grade", help="add judge scores to a report, in place")
    grade_cmd.add_argument("report")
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
