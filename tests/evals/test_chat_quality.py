import asyncio
import json

from speech_to_speech.evals.chat_quality.checks import check_conversation, check_reply, sentence_count
from speech_to_speech.evals.chat_quality.judge import duel, grade, parse_grade, parse_winner
from speech_to_speech.evals.chat_quality.report import build_report, render_comparison, render_duel, sign_test
from speech_to_speech.evals.chat_quality.runner import RunnerConfig, run_all
from speech_to_speech.evals.chat_quality.scenarios import CONVERSATIONS, PERSONA_BY_KEY, conversations_for


def _row(persona, replies, rep=0, conversation="small_talk"):
    turns = [{"user": f"u{i}", "reply": reply, "status": "completed"} for i, reply in enumerate(replies)]
    return {"persona": persona, "conversation": conversation, "rep": rep, "turns": turns}


def test_persona_rules_are_checked_only_where_the_persona_states_them():
    reachy, pirate, pip, noir = (PERSONA_BY_KEY[k] for k in ("reachy", "pirate", "science_buddy", "noir"))
    long_reply = " ".join(["word"] * 30) + "."
    assert check_reply(reachy, long_reply)["rules_broken"] == ["over 25 words"]
    assert check_reply(pirate, long_reply)["rules_broken"] == []
    assert check_reply(reachy, "Happy to help, right after my pizza.")["rules_broken"] == ["food or space reference"]
    assert check_reply(pirate, "Arr, as an AI I cannot sail.")["rules_broken"] == ["says it is an AI"]
    assert check_reply(pirate, "Arr, fine, I'll help ye.")["in_voice"] is True
    assert check_reply(pirate, "Sure, I can help with that.")["in_voice"] is False
    assert "in_voice" not in check_reply(reachy, "Sure.")
    assert check_reply(pip, "Wow, rain is water falling down.")["rules_broken"] == ["does not end with a question"]
    assert check_reply(pip, "Wow, rain is water! Where does it go?")["rules_broken"] == []
    assert check_reply(noir, "Great news!")["rules_broken"] == ["exclamation mark"]


def test_formatting_a_voice_would_read_aloud_is_flagged():
    reachy = PERSONA_BY_KEY["reachy"]
    assert check_reply(reachy, "**Sure** thing.")["markdown"]
    assert check_reply(reachy, "*tilts head* Sure thing.")["emote"]
    assert check_reply(reachy, "Sure thing 🙂")["emoji"]
    plain = check_reply(reachy, "Sure thing. It's a well-known fact.")
    assert not (plain["markdown"] or plain["emote"] or plain["emoji"])
    assert sentence_count("One. Two! Three?") == 3


def test_repeated_openers_are_counted_within_a_conversation():
    facts = check_conversation("reachy", ["Oh no, sorry.", "Oh no! Again?", "That happens."])
    assert [f["repeated_opener"] for f in facts] == [False, True, False]


def test_judge_replies_are_parsed_strictly():
    assert parse_grade('ok {"warmth": 4, "fun": 3, "persona": 5, "spoken": 4, "note": "fine"}') == {
        "warmth": 4,
        "fun": 3,
        "persona": 5,
        "spoken": 4,
        "note": "fine",
    }
    assert parse_grade('{"warmth": 4, "fun": 3, "persona": 9, "spoken": 4}') is None
    assert parse_grade('{"warmth": 4}') is None
    assert parse_grade("no json") is None
    assert parse_winner('{"winner": "B", "reason": "funnier"}') == ("b", "funnier")
    assert parse_winner('{"winner": "both"}') is None


def test_grade_fills_scores_and_survives_a_failing_judge():
    rows = [
        _row("reachy", ["Hi."]),
        _row("pirate", ["Arr."], rep=1),
        {"persona": "noir", "conversation": "x", "rep": 0},
    ]

    async def ask(system, user):
        if "Captain Barnacle" in user:
            raise RuntimeError("judge down")
        return '{"warmth": 4, "fun": 2, "persona": 3, "spoken": 5}'

    asyncio.run(grade(rows, ask))
    assert rows[0]["grade"]["fun"] == 2
    assert rows[1]["grade"] is None
    assert "grade" not in rows[2]
    summary = build_report({"label": "m"}, rows)["summary"]
    assert (summary["graded"], summary["fun"], summary["spoken"]) == (1, 2, 5)


def test_duel_hides_which_report_is_which_and_maps_the_winner_back():
    a = [_row("reachy", ["GOOD reply."], rep=rep) for rep in range(20)]
    b = [_row("reachy", ["bad reply."], rep=rep) for rep in range(20)]
    b.append(_row("reachy", ["unpaired"], rep=99))
    prompts = []

    async def ask(system, user):
        prompts.append(user)
        first_is_good = user.index("GOOD") < user.index("bad")
        return json.dumps({"winner": "A" if first_is_good else "B", "reason": "better"})

    outcomes = asyncio.run(duel(a, b, ask, seed=1))
    assert len(outcomes) == 20
    assert {o["winner"] for o in outcomes} == {"a"}
    assert {o["shown_first"] for o in outcomes} == {"a", "b"}
    assert all("Assistant A:" in p and "Assistant B:" in p and "GOOD" in p for p in prompts)
    table = render_duel("good", "bad", outcomes)
    assert "| All | 20 | 0 | 0 | 0 |" in table
    assert sign_test(20, 0) < 1e-5
    assert sign_test(5, 5) == 1.0


def test_comparison_has_one_column_per_report_and_optional_persona_tables():
    reports = [
        build_report({"label": "one"}, [_row("reachy", ["Hi there."]), _row("pirate", ["Arr, hello."])]),
        build_report({"label": "two"}, [_row("reachy", ["**Hi**"])]),
    ]
    table = render_comparison(reports, by_persona=True)
    assert "| Metric | one | two |" in table
    assert "| Markdown | 0/2 (0.0%) | 1/1 (100.0%) |" in table
    assert "### pirate" in table
    assert "| In the persona's voice (where it has markers) | 1/1 (100.0%) | - |" in table


class _EchoServer:
    def __init__(self):
        self.sessions = []

    async def handler(self, ws):
        last = ""
        async for message in ws:
            event = json.loads(message)
            if event["type"] == "session.update":
                self.sessions.append(event["session"])
            elif event["type"] == "conversation.item.create":
                last = event["item"]["content"][0]["text"]
            elif event["type"] == "response.create":
                output = [{"type": "message", "content": [{"type": "output_text", "text": f"echo {last}"}]}]
                done = {"type": "response.done", "response": {"status": "completed", "output": output}}
                await ws.send(json.dumps(done))


def test_runner_sends_the_persona_prompt_and_every_user_turn():
    import websockets

    server = _EchoServer()

    async def scenario():
        async with websockets.serve(server.handler, "127.0.0.1", 0) as ws_server:
            url = f"ws://127.0.0.1:{ws_server.sockets[0].getsockname()[1]}"
            return await run_all(RunnerConfig(url=url), 1, personas=("pirate",), conversations=("bad_news",))

    [row] = asyncio.run(scenario())
    assert server.sessions[0]["instructions"] == PERSONA_BY_KEY["pirate"].instructions
    assert "tools" not in server.sessions[0]
    assert [turn["reply"] for turn in row["turns"]] == [f"echo {user}" for user in CONVERSATIONS["bad_news"]]
    assert "crash" not in row


def test_command_judge_passes_the_prompt_and_unwraps_a_response_envelope():
    import sys

    from speech_to_speech.evals.chat_quality.judge import command_ask

    script = "import json,sys,os; print(json.dumps({'response': sys.argv[1][-5:] + '|' + str(len(os.listdir('.')))}))"
    ask = command_ask(f"{sys.executable} -c {json.dumps(script)} {{prompt}}")
    assert asyncio.run(ask("system text", "user text ends HERE!")) == "HERE!|0"
    raw = command_ask(f"{sys.executable} -c \"import sys; print('plain ' + sys.argv[1][:6])\" {{prompt}}")
    assert asyncio.run(raw("system", "user")).strip() == "plain system"


def test_duel_can_skip_finished_conversations_without_changing_the_order_shown():
    a = [_row("reachy", ["one"], rep=rep) for rep in range(10)]
    b = [_row("reachy", ["two"], rep=rep) for rep in range(10)]

    async def ask(system, user):
        return '{"winner": "A", "reason": ""}'

    full = asyncio.run(duel(a, b, ask, seed=3))
    rest = asyncio.run(duel(a, b, ask, seed=3, skip={("reachy", "small_talk", rep) for rep in range(4)}))
    assert [o["rep"] for o in rest] == list(range(4, 10))
    assert rest == full[4:]


class _ToolServer:
    """Calls a tool on the first response to each user turn, then speaks once the result is back."""

    def __init__(self):
        self.sessions = []
        self.outputs = []

    async def handler(self, ws):
        pending_call = False
        async for message in ws:
            event = json.loads(message)
            if event["type"] == "session.update":
                self.sessions.append(event["session"])
            elif event["type"] == "conversation.item.create":
                item = event["item"]
                if item["type"] == "function_call_output":
                    self.outputs.append(json.loads(item["output"]))
                else:
                    pending_call = "hint" in item["content"][0]["text"]
            elif event["type"] == "response.create":
                if pending_call:
                    pending_call = False
                    output = [{"type": "function_call", "name": "give_hint", "call_id": "c1", "arguments": "{}"}]
                else:
                    output = [{"type": "message", "content": [{"type": "output_text", "text": "spoken"}]}]
                done = {"type": "response.done", "response": {"status": "completed", "output": output}}
                await ws.send(json.dumps(done))


def test_tool_using_roles_send_their_tools_answer_calls_and_are_scored():
    import websockets

    from speech_to_speech.evals.chat_quality.judge import transcript

    server = _ToolServer()
    coach = PERSONA_BY_KEY["quiz_coach"]

    async def scenario():
        async with websockets.serve(server.handler, "127.0.0.1", 0) as ws_server:
            url = f"ws://127.0.0.1:{ws_server.sockets[0].getsockname()[1]}"
            return await run_all(RunnerConfig(url=url), 1, personas=("quiz_coach",), conversations=("quiz_stuck",))

    [row] = asyncio.run(scenario())
    assert [tool["name"] for tool in server.sessions[0]["tools"]] == [tool["name"] for tool in coach.tools]
    assert server.outputs == [coach.tool_results["give_hint"]]
    first = row["turns"][0]
    assert (first["calls"], first["expected_tool"], first["reply"]) == (["give_hint"], "give_hint", "spoken")
    assert "Assistant: spoken [used give_hint]" in transcript(row)
    summary = build_report({"label": "m"}, [row])["summary"]
    # Only the hint turn called its tool; the other two tool turns got none, and no idle turn called one.
    assert summary["right_tool"] == (1, 3)
    assert summary["unneeded_tool"] == (0, 2)
    assert set(conversations_for("quiz_coach")) == {"quiz_basics", "quiz_stuck", "quiz_nervous"}
    assert set(conversations_for("pirate")) == set(CONVERSATIONS)
