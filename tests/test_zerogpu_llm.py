"""State/cancellation tests with no downloaded models or GPU allocation."""

from queue import Queue
from threading import Event, Thread
from types import ModuleType

import pytest

from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
from speech_to_speech.LLM.chat import make_user_message
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.messages import EndOfResponse, GenerateResponseRequest, LLMResponseChunk


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [1, 2, 3]

    def encode(self, text):
        return list(text.encode())


@pytest.fixture
def adapter(monkeypatch):
    from speech_to_speech.LLM import zerogpu_handler as module

    worker = ModuleType("fake_worker")
    worker.get_tokenizer = lambda: Tokenizer()
    worker.get_model_ids = lambda: {"llm": "Qwen/Qwen3.5-4B"}
    worker.cancelled = Event()
    worker.cleaned = Event()
    monkeypatch.setattr(module, "runtime", worker)
    return module, worker


def handler(module, scope, *, enable_thinking=False):
    return module.ZeroGPULLMHandler(
        Event(),
        Queue(),
        Queue(),
        setup_kwargs={
            "device": "cpu",
            "cancel_scope": scope,
            "gen_kwargs": {"max_new_tokens": 16},
            "enable_thinking": enable_thinking,
            "stream_batch_sentences": 1,
        },
    )


def request(runtime, key="response-1"):
    return GenerateResponseRequest(
        runtime_config=runtime, language_code="en", response_key=key, response={"output_modalities": ["text"]}
    )


def test_history_stays_host_owned_and_next_turn_sees_it(adapter):
    module, worker = adapter
    seen = []

    def tokens(messages, kwargs, *, cancelled=None):
        seen.append(messages)
        yield "Your name is Ada."

    worker.tokens = tokens
    runtime = RuntimeConfig()
    runtime.chat.add_item(make_user_message("My name is Ada."))
    h = handler(module, CancelScope())
    results = list(h.process(request(runtime)))
    terminal = results[-1]
    assert isinstance(terminal, EndOfResponse) and terminal.error is None
    assert terminal.history.chat is runtime.chat
    assert terminal.history.complete
    assert "".join(x.text for x in results if isinstance(x, LLMResponseChunk)) == "Your name is Ada."
    assert len(runtime.chat.to_transformers_chat()) == 1  # Service, not worker, commits.
    terminal.history.write("response-1")
    terminal.history.clean_up("response-1")
    runtime.chat.add_item(make_user_message("What is my name?"))
    second = list(h.process(request(runtime, "response-2")))
    assert second[-1].error is None
    assert any(m["role"] == "assistant" and "Ada" in str(m["content"]) for m in seen[1])


def test_qwen_tool_followup_reaches_worker_and_client(adapter):
    from openai.types.realtime import (
        RealtimeConversationItemFunctionCall,
        RealtimeConversationItemFunctionCallOutput,
        RealtimeSessionCreateRequest,
    )

    module, worker = adapter
    config = RuntimeConfig(
        session=RealtimeSessionCreateRequest(
            type="realtime",
            tools=[{"type": "function", "name": "check_weather", "description": "Check the forecast."}],
        )
    )
    config.chat.add_item(make_user_message("Check the weather."))
    config.chat.add_item(
        RealtimeConversationItemFunctionCall(type="function_call", name="check_weather", arguments="{}", call_id="w1")
    )
    config.chat.add_item(
        RealtimeConversationItemFunctionCallOutput(type="function_call_output", call_id="w1", output="Sunny")
    )
    config.chat.add_item(make_user_message("Has the weather changed?"))
    h = handler(module, CancelScope())
    h.tokenizer.chat_template = "<tool_call><function=example>"

    def tokens(messages, kwargs, *, cancelled=None):
        system = messages[0]["content"]
        assert messages[0]["role"] == "system"
        assert "check_weather" in system and "Check the forecast." in system
        assert any(m["role"] == "assistant" and m["content"] == "<code>check_weather()</code>" for m in messages)
        assert any(m["role"] == "tool" and m["tool_call_id"] == "w1" and m["content"] == "Sunny" for m in messages)
        yield "<tool_call>\n<function=check_weather>\n</function>\n</tool_call>"

    worker.tokens = tokens
    results = list(h.process(request(config)))
    assert results[-1].error is None
    assert [t.name for chunk in results if isinstance(chunk, LLMResponseChunk) for t in chunk.tools] == [
        "check_weather"
    ]


def test_interrupt_while_waiting_for_first_token_cancels_worker(adapter):
    module, worker = adapter
    started = Event()

    def tokens(messages, kwargs, *, cancelled=None):
        started.set()
        from time import monotonic, sleep

        deadline = monotonic() + 2
        try:
            while not cancelled():
                assert monotonic() < deadline
                sleep(0.005)
            worker.cancelled.set()
            return
            yield
        finally:
            worker.cleaned.set()

    worker.tokens = tokens
    scope = CancelScope()
    runtime = RuntimeConfig()
    runtime.chat.add_item(make_user_message("Start a long reply"))
    results = []
    t = Thread(target=lambda: results.extend(handler(module, scope).process(request(runtime))))
    t.start()
    assert started.wait(1)
    scope.cancel()
    t.join(1)
    assert not t.is_alive()
    assert worker.cancelled.wait(1) and worker.cleaned.wait(1)
    assert not any(isinstance(x, LLMResponseChunk) for x in results)
    assert isinstance(results[-1], EndOfResponse)
    assert not results[-1].history.complete
    assert len(runtime.chat.to_transformers_chat()) == 1


def test_gpu_failure_emits_terminal_error_instead_of_sticking_response(adapter):
    module, worker = adapter

    def tokens(messages, kwargs, *, cancelled=None):
        raise RuntimeError("allocation failed")
        yield

    worker.tokens = tokens
    runtime = RuntimeConfig()
    runtime.chat.add_item(make_user_message("Hello"))
    results = list(handler(module, CancelScope()).process(request(runtime)))
    assert isinstance(results[-1], EndOfResponse)
    assert "allocation failed" in results[-1].error


@pytest.fixture
def worker_tokens():
    """Run the real worker prompt and generation code with a fake GPU model."""
    import ast
    from contextlib import nullcontext
    from pathlib import Path
    from queue import Empty
    from types import SimpleNamespace

    class Inputs(dict):
        def to(self, device):
            return self

    worker_templates = []

    class WorkerTokenizer(Tokenizer):
        eos_token_id = 0

        def apply_chat_template(self, messages, **kwargs):
            worker_templates.append((messages, kwargs))
            return "prompt"

        def __call__(self, *args, **kwargs):
            return Inputs()

    class Streamer:
        def __init__(self, *args, **kwargs):
            self.queue = Queue()

        def __next__(self):
            value = self.queue.get(timeout=0.2)
            if value is None:
                raise StopIteration
            return value

        def end(self):
            self.queue.put(None)

    class Model:
        def generate(self, streamer, stopping_criteria, **kwargs):
            assert "enable_thinking" not in kwargs
            streamer.queue.put("The answer is ")
            if not stopping_criteria[0](None, None):
                streamer.queue.put("42.")
            streamer.end()

    tree = ast.parse((Path(__file__).parents[1] / "src/speech_to_speech/zerogpu/_worker.py").read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_tokens"]
    namespace = dict(
        _assert_gpu=lambda model: None,
        llm_model=Model(),
        llm_tokenizer=WorkerTokenizer(),
        Event=Event,
        Thread=Thread,
        Empty=Empty,
        time=SimpleNamespace(monotonic=lambda: 10),
        StoppingCriteria=object,
        StoppingCriteriaList=list,
        TextIteratorStreamer=Streamer,
        torch=SimpleNamespace(inference_mode=nullcontext),
    )
    exec(compile(tree, "worker.py", "exec"), namespace)
    return namespace["_tokens"], worker_templates


@pytest.mark.parametrize("expired,abandoned", [(True, False), (False, False), (True, True)])
def test_worker_deadline_is_failure_not_successful_partial_history(
    adapter, tmp_path, worker_tokens, expired, abandoned
):
    """Run real worker generation and native history handling with a fake GPU model."""
    module, worker = adapter
    marker = tmp_path / "abandoned"
    if abandoned:
        marker.touch()

    tokens, _ = worker_tokens
    worker.tokens = lambda messages, options, **kwargs: tokens(
        messages, options, deadline=9 if expired else 11, abandoned_path=marker
    )
    if abandoned:
        # The host has already cancelled this request; do not turn it into a
        # worker timeout if abandonment and the deadline coincide.
        assert list(worker.tokens([], {})) == ["The answer is "]
        return
    config = RuntimeConfig()
    config.chat.add_item(make_user_message("What is the answer?"))
    results = list(handler(module, CancelScope()).process(request(config)))
    terminal = results[-1]
    assert isinstance(terminal, EndOfResponse)
    if expired:
        assert "GPU lease deadline" in terminal.error
        assert not terminal.history.complete
    else:
        assert terminal.error is None
        assert terminal.history.complete
        assert "".join(chunk.text for chunk in results if isinstance(chunk, LLMResponseChunk)) == "The answer is 42."


def test_zero_gpu_generation_counts_a_latency_round(adapter):
    from speech_to_speech.LLM.language_model import StreamContext
    from speech_to_speech.pipeline.turn_latency import TurnLatencyTracker, bind_active_turn_latency_tracker

    module, worker = adapter

    def tokens(*args, **kwargs):
        yield "Hello."

    worker.tokens = tokens
    config = RuntimeConfig()
    config.chat.add_item(make_user_message("Hello"))
    tracker = TurnLatencyTracker()
    h = handler(module, CancelScope())
    ctx = StreamContext()
    with bind_active_turn_latency_tracker(tracker):
        list(h._generate(config.chat, "en", None, ctx))
    assert tracker.llm_rounds == 1


@pytest.mark.parametrize("enable_thinking", [False, True])
def test_input_tokens_include_the_generation_prompt_the_worker_sends(adapter, worker_tokens, enable_thinking):
    from speech_to_speech.LLM.language_model import StreamContext

    module, worker = adapter

    class TemplateTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
            ids = [1] * len(messages)
            if add_generation_prompt:
                ids += [2] if enable_thinking else [2, 3, 4]
            return ids

    tokens, worker_templates = worker_tokens
    worker.tokens = lambda messages, options, **kwargs: tokens(messages, options)
    config = RuntimeConfig()
    config.chat.add_item(make_user_message("Hello"))
    h = handler(module, CancelScope(), enable_thinking=enable_thinking)
    h.tokenizer = TemplateTokenizer()
    ctx = StreamContext()
    list(h._generate(config.chat, "en", None, ctx))
    assert h.gen_kwargs == {"max_new_tokens": 16}
    [(messages, template_kwargs)] = worker_templates
    assert template_kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": enable_thinking}
    expected = h.tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking
    )
    assert ctx.input_tokens == len(expected)


def _registry_handler(**options):
    from speech_to_speech.arguments_classes.zerogpu_arguments import ZeroGPULLMArguments
    from speech_to_speech.backend_registry import LLM_BACKENDS, BackendSelection, HandlerContext, create_backend_handler
    from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker

    spec = LLM_BACKENDS["zerogpu"]
    context = HandlerContext(
        stop_event=Event(),
        queue_in=Queue(),
        queue_out=Queue(),
        text_output_queue=Queue(),
        should_listen=Event(),
        cancel_scope=CancelScope(),
        speculative_turns=SpeculativeTurnTracker(),
        pipeline_index=0,
        sample_rate=16000,
        enable_live_transcription=False,
    )
    return create_backend_handler(BackendSelection(spec, spec.normalize(ZeroGPULLMArguments(**options))), context)


def test_current_date_flags_reach_zero_gpu_handler(adapter):
    from zoneinfo import ZoneInfo

    module, worker = adapter
    seen = []

    def tokens(messages, kwargs, *, cancelled=None):
        seen.append(messages)
        yield "Hi."

    worker.tokens = tokens
    h = _registry_handler(llm_current_date=True, llm_timezone="America/New_York")
    assert h.current_date is True
    assert h.current_date_tz == ZoneInfo("America/New_York")
    config = RuntimeConfig()
    config.chat.add_item(make_user_message("What day is it?"))
    assert list(h.process(request(config)))[-1].error is None
    assert seen[0][0]["role"] == "system"
    assert str(seen[0][0]["content"]).startswith("Today is ")


def test_zero_gpu_rejects_invalid_timezone(adapter):
    with pytest.raises(ValueError, match="Unknown --llm_timezone 'Not/AZone'"):
        _registry_handler(llm_current_date=True, llm_timezone="Not/AZone")
