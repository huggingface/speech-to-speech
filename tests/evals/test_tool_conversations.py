"""Tool-conversation eval: metrics, comparison and the runner against a scripted server."""

import asyncio
import json
import stat

import pytest

from speech_to_speech.evals.tool_conversations.__main__ import main
from speech_to_speech.evals.tool_conversations.report import (
    build_report,
    fisher_exact,
    render_comparison,
    render_report,
    summarize,
)
from speech_to_speech.evals.tool_conversations.runner import RunnerConfig, run_set
from speech_to_speech.evals.tool_conversations.scenarios import CONVERSATIONS, RESULTS, Turn


def _user(index, expected, *rounds):
    return {
        "kind": "user",
        "index": index,
        "ask": "?",
        "expected_tool": expected,
        "rounds": [{"text": text, "calls": calls} for text, calls in rounds],
    }


def test_summary_counts_each_outcome():
    results = [
        {
            "conversation": 0,
            "rep": 0,
            "errors": [],
            "turns": [
                _user(0, "get_weather", ("I'll check.", [])),  # said it, no call, on the first turn
                _user(1, "dance", ("Sure!", ["dance"])),  # spoke before an expression tool
                _user(2, "get_time", ("", ["get_time"]), ("It's two.", [])),
                _user(3, None, ("", ["search_web"]), ("Lima.", [])),  # call when none was needed
                _user(4, "set_timer", ("Done. <call:set_timer{minutes:3}>", [])),  # markup spoken
                {"kind": "late_result", "tool": "research_report", "text": "Ready!", "calls": []},
            ],
        },
        {"conversation": 1, "rep": 0, "crash": "ConnectionClosedError: boom"},
    ]
    s = summarize(results)
    assert (s["tool_turns"], s["right_tool"], s["said_no_call"]) == (4, 2, 2)
    assert (s["first_tool_turns"], s["first_turn_misses"]) == (1, 1)
    assert (s["spoke_first"], s["expression_turns"], s["spoke_first_expression"]) == (1, 1, 1)
    assert (s["free_turns"], s["extra_call"], s["call_markup_spoken"]) == (1, 1, 1)
    assert (s["late_results"], s["late_result_spoken"], s["late_results_with_recall"]) == (1, 1, 0)
    assert (s["conversations"], s["crashed"]) == (2, 1)


def test_argument_scores_distinguish_selection_schema_and_values():
    timer = _user(0, "set_timer")
    timer["expected_arguments"] = {"minutes": 10}
    retries = [
        '{"minutes":60,"label":"eggs"}',
        "{}",
        '{"minutes":10}',
        '{"minutes":"10","label":"eggs"}',
        '{"minutes":10,"label":"eggs","extra":NaN}',
        "{",
        "[]",
        "",
    ]
    timer["rounds"] = [
        {
            "text": "",
            "calls": ["get_time", "set_timer"],
            "arguments": ['{"city":"Tokyo"}', '{"minutes":10,"label":"eggs"}'],
        },
        {"text": "", "calls": ["set_timer"] * len(retries), "arguments": retries},
    ]
    search = _user(1, "search_web")
    search["rounds"] = [{"text": "", "calls": ["search_web"], "arguments": ['{"query":"lunar landing"}']}]
    miss = _user(2, "get_weather", ("Sorry.", []))
    miss["expected_arguments"] = {"city": "Lisbon"}
    s = summarize([{"turns": [timer, search, miss]}])
    assert (s["right_tool"], s["tool_turns"]) == (2, 3)
    assert (s["valid_arguments"], s["argument_calls"]) == (3, 10)
    assert (s["correct_arguments"], s["scored_argument_calls"]) == (1, 9)


def test_argument_values_accept_any_listed_alternative():
    weather = _user(0, "get_weather")
    # A report stores the scenario's tuple of accepted values as a JSON list.
    weather["expected_arguments"] = {"city": ["Quebec", "Quebec City"]}
    weather["rounds"] = [
        {
            "text": "",
            "calls": ["get_weather"] * 3,
            "arguments": ['{"city":"quebec city"}', '{"city":"Quebec"}', '{"city":"Montreal"}'],
        }
    ]
    s = summarize([{"turns": [weather]}])
    assert (s["correct_arguments"], s["scored_argument_calls"]) == (2, 3)


_FALLBACK = "I'm having trouble responding right now. Please try again."


def _failed_turns_row():
    failed = _user(0, "set_timer", (_FALLBACK, []))
    failed["rounds"][0]["status"] = "failed"
    called_then_failed = _user(1, "get_time", ("", ["get_time"]), (_FALLBACK, []))
    called_then_failed["rounds"][1]["status"] = "failed"
    free = _user(2, None, (_FALLBACK, []))
    free["rounds"][0]["status"] = "failed"
    answered = _user(3, "dance", ("", ["dance"]))
    answered["rounds"][0]["status"] = "completed"
    late = {"kind": "late_result", "tool": "research_report", "text": _FALLBACK, "calls": [], "status": "failed"}
    return {
        "conversation": 0,
        "rep": 0,
        "errors": ["response_failed"] * 4,
        "turns": [failed, called_then_failed, free, answered, late],
    }


def test_failed_responses_are_counted_apart_from_model_behaviour():
    s = summarize([_failed_turns_row()])
    assert (s["failed_turns"], s["attempted_turns"]) == (4, 5)
    # Only the completed turn is scored; the fallback apology is not "said it, no call".
    assert (s["right_tool"], s["tool_turns"], s["said_no_call"]) == (1, 1, 0)
    assert (s["user_turns"], s["free_turns"], s["late_results"]) == (1, 0, 0)


def test_comparison_recounts_reports_from_their_turns():
    row = _failed_turns_row()
    stale = summarize([row])
    stale.update(failed_turns=0, tool_turns=3, said_no_call=2)  # as written before failed turns were set apart
    table = render_comparison(
        [{"label": "with turns", "summary": stale, "results": [row]}, {"label": "summary only", "summary": stale}]
    )
    assert "| Said it, no call | 0/1 (0.0%) | 2/3 (66.7%) p=1 |" in table
    assert "| Turns whose response failed | 4/5 (80.0%) | 0/5 (0.0%) p=0.048 |" in table


def test_fisher_exact_matches_known_values():
    assert fisher_exact(5, 5, 5, 5) == pytest.approx(1.0)
    assert fisher_exact(0, 10, 10, 0) == pytest.approx(1.0825e-05, rel=1e-3)
    assert fisher_exact(4, 172, 0, 176) == pytest.approx(0.1229, rel=1e-2)


def test_comparison_renders_one_column_per_report():
    current = {"label": "new", "summary": summarize([])}
    legacy = {"label": "old", "summary": dict(current["summary"])}
    for key in ("valid_arguments", "argument_calls", "correct_arguments", "scored_argument_calls"):
        del legacy["summary"][key]
    current["summary"].update(valid_arguments=1, argument_calls=2, correct_arguments=1, scored_argument_calls=2)
    assert "| Expected argument values matched | - |" in render_report(legacy)
    for reports, cells in (([legacy, current], "- | 1/2 (50.0%)"), ([current, legacy], "1/2 (50.0%) | -")):
        table = render_comparison(reports)
        assert table.splitlines()[0] == f"| Metric | {reports[0]['label']} | {reports[1]['label']} |"
        assert f"| Expected argument values matched | {cells} |" in table


class _ScriptedServer:
    """Emits a report call and a weather call, then records when the client returns each result."""

    def __init__(self):
        self.received = []

    async def handler(self, ws):
        responses = 0
        async for message in ws:
            event = json.loads(message)
            self.received.append(event)
            if event["type"] != "response.create":
                continue
            responses += 1
            if responses == 1:
                output = [{"type": "function_call", "name": "research_report", "call_id": "call_r", "arguments": "{}"}]
            elif responses == 2:
                output = [
                    {
                        "type": "function_call",
                        "name": "get_weather",
                        "call_id": "call_w",
                        "arguments": '{"city":" LISBON "}',
                    }
                ]
            else:
                output = [{"type": "message", "content": [{"type": "output_text", "text": f"reply {responses}"}]}]
            await ws.send(json.dumps({"type": "response.done", "response": {"status": "completed", "output": output}}))


def test_runner_sends_the_long_running_result_two_turns_later():
    import websockets

    server = _ScriptedServer()
    conversation = (Turn("Write a report.", "research_report"), CONVERSATIONS[0][0], Turn("And now?", None))

    async def scenario():
        async with websockets.serve(server.handler, "127.0.0.1", 0) as ws_server:
            port = ws_server.sockets[0].getsockname()[1]
            return await run_set(RunnerConfig(url=f"ws://127.0.0.1:{port}"), (conversation,), reps=1)

    [row] = asyncio.run(scenario())
    kinds = [turn["kind"] for turn in row["turns"]]
    assert kinds == ["user", "user", "late_result", "user"]
    outputs = [e["item"] for e in server.received if e.get("item", {}).get("type") == "function_call_output"]
    assert [(o["call_id"], json.loads(o["output"])) for o in outputs] == [
        ("call_w", RESULTS["get_weather"]),
        ("call_r", RESULTS["research_report"]),
    ]
    s = summarize([row])
    assert (s["right_tool"], s["late_results"], s["late_result_spoken"]) == (2, 1, 1)
    assert (s["valid_arguments"], s["argument_calls"]) == (1, 2)
    assert (s["correct_arguments"], s["scored_argument_calls"]) == (1, 1)


def test_server_config_is_private_and_points_speech_at_the_stand_in(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_KEY", "secret-value")
    path = tmp_path / "cfg.json"
    assert (
        main(
            [
                "server-config",
                "--out",
                str(path),
                "--model",
                "m",
                "--base-url",
                "http://llm/v1",
                "--api-key-env",
                "LLM_KEY",
                "--speech-port",
                "9999",
            ]
        )
        == 0
    )
    config = json.loads(path.read_text())
    assert config["openai_tts_base_url"] == config["openai_stt_base_url"] == "http://127.0.0.1:9999/v1"
    assert config["responses_api_api_key"] == "secret-value"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize(
    "late_calls, expected", [(None, "-"), ([], "0/1 (0.0%)"), (["research_report"] * 2, "1/1 (100.0%)")]
)
def test_late_recall_rate_counts_each_late_result_once(late_calls, expected):
    turns = [_user(0, None, ("", ["research_report"] * 2))]
    if late_calls is not None:
        turns.append({"kind": "late_result", "text": "", "calls": late_calls})
    report = build_report({"label": "test"}, [{"turns": turns}])
    assert f"| Late results that trigger another long-running tool call | {expected} |" in render_report(report)


@pytest.mark.parametrize(
    "legacy_count, late_calls, expected",
    [
        (2, [], "0/1 (0.0%)"),
        (1, [], "0/1 (0.0%)"),
        (1, ["research_report", "research_report"], "1/1 (100.0%)"),
        (2, None, "-"),
    ],
)
def test_compare_cli_reconstructs_legacy_late_recall_only_from_raw_turns(
    tmp_path, capsys, legacy_count, late_calls, expected
):
    legacy = tmp_path / "legacy.json"
    current = tmp_path / "current.json"
    valid = {"kind": "late_result", "text": "", "calls": ["research_report"]}
    current.write_text(json.dumps(build_report({"label": "current"}, [{"turns": [valid]}])))
    summary = summarize([{"turns": [valid]}])
    del summary["late_results_with_recall"]
    summary["repeated_long_running"] = legacy_count
    report = {"label": "legacy", "summary": summary}
    if late_calls is not None:
        user_calls = [] if late_calls else ["research_report"] * legacy_count
        report["results"] = [
            {"turns": [_user(0, None, ("", user_calls)), {"kind": "late_result", "text": "", "calls": late_calls}]}
        ]
    legacy.write_text(json.dumps(report))

    for paths, expected_cells in (
        ([legacy, current], f"{expected} | 1/1 (100.0%)" + (" p=1" if late_calls is not None else "")),
        ([current, legacy], f"1/1 (100.0%) | {expected}" + (" p=1" if late_calls is not None else "")),
    ):
        assert main(["compare", *map(str, paths)]) == 0
        output = capsys.readouterr().out
        assert f"| Late results that trigger another long-running tool call | {expected_cells} |" in output
        assert "| Late result spoken | 0/1 (0.0%) | 0/1 (0.0%) p=1 |" in output


def test_failed_late_results_are_left_out_of_the_recall_rate_in_legacy_comparisons():
    done = {"kind": "late_result", "text": "", "calls": [], "status": "completed"}
    failed = {"kind": "late_result", "text": "Sorry.", "calls": ["research_report"], "status": "failed"}
    current = build_report({"label": "current"}, [{"turns": [done, failed]}])
    # A report from before either rule: the old counter name, with the failed reply counted as a recall.
    summary = summarize([{"turns": [done, {**failed, "status": "completed"}]}])
    summary["repeated_long_running"] = summary.pop("late_results_with_recall")
    del summary["failed_turns"], summary["attempted_turns"]
    recounted = {"label": "legacy", "summary": summary, "results": current["results"]}
    summary_only = {"label": "legacy", "summary": summary}

    recall, failures = "| Late results that trigger another long-running tool call |", "| Turns whose response failed |"
    table = render_comparison([recounted, current])
    assert f"{recall} 0/1 (0.0%) | 0/1 (0.0%) p=1 |" in table
    assert f"{failures} 1/2 (50.0%) | 1/2 (50.0%) p=1 |" in table
    table = render_comparison([summary_only, current])
    assert f"{recall} - | 0/1 (0.0%) |" in table
    assert f"{failures} - | 1/2 (50.0%) |" in table


@pytest.mark.parametrize("candidate_set", ["conversations", "first-turns", None])
def test_compare_cli_warns_only_for_different_declared_scenario_sets(tmp_path, capsys, candidate_set):
    counts = summarize([])
    before = tmp_path / "before.json"
    after = tmp_path / "after.json"
    before.write_text(json.dumps({"label": "before", "summary": counts, "scenario_set": "first-turns"}))
    candidate = {"label": "after", "summary": counts}
    if candidate_set is not None:
        candidate["scenario_set"] = candidate_set
    after.write_text(json.dumps(candidate))

    assert main(["compare", str(before), str(after)]) == 0
    output = capsys.readouterr().out
    assert "| Metric | before | after |" in output
    if candidate_set == "conversations":
        warning = "> **WARNING:** before uses scenario set 'first-turns', while after uses 'conversations'."
        assert output.startswith(warning)
        assert "\n\n| Metric | before | after |" in output
    else:
        assert "WARNING" not in output
