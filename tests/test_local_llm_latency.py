from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event, Lock, get_ident
from types import SimpleNamespace

import pytest
from openai.types.realtime import RealtimeSessionCreateRequest

import speech_to_speech.LLM.language_model as language_model
from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
from speech_to_speech.LLM.chat import Chat, make_user_message
from speech_to_speech.LLM.language_model import LanguageModelHandler, VisionLanguageModelHandler
from speech_to_speech.LLM.lm_output_processor import LMOutputProcessor
from speech_to_speech.pipeline.messages import (
    EndOfResponse,
    GenerateResponseRequest,
    LLMResponseChunk,
    ResponsePrefetchTransaction,
)
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.pipeline.turn_latency import TurnLatencyStore
from speech_to_speech.utils.mlx_lock import MLXLockContext


def _mlx_handler(handler_type):
    handler = object.__new__(handler_type)
    handler.backend = "mlx"
    handler._generation_lock = Lock()
    handler.model = object()
    handler.tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, tokenize, **kwargs: [1] if tokenize else "prompt",
        encode=lambda text: [],
    )
    handler.processor = handler.tokenizer
    handler.enable_thinking = False
    handler.gen_kwargs = {"max_new_tokens": 16}
    handler.cancel_scope = None
    handler.speculative_turns = None
    handler.stop_event = Event()
    handler.enable_lang_prompt = False
    handler.compactor = None
    handler.stream_batch_sentences = 1
    return handler


@pytest.mark.parametrize("tail", [". How are you?", ""])
@pytest.mark.parametrize("handler_type", [LanguageModelHandler, VisionLanguageModelHandler])
def test_local_ttft_precedes_sentence_batching_and_trailing_reply(monkeypatch, tail, handler_type):
    clock = [10.0]

    def tokens(*args, **kwargs):
        yield SimpleNamespace(text=" ")
        clock[0] = 10.05
        yield SimpleNamespace(text="Hello")
        clock[0] = 10.25
        if tail:
            yield SimpleNamespace(text=tail)
            clock[0] = 10.75
            yield SimpleNamespace(text=" Goodbye.")

    monkeypatch.setattr(language_model, "perf_counter", lambda: clock[0])
    monkeypatch.setattr("speech_to_speech.pipeline.turn_latency.perf_counter", lambda: clock[0])
    monkeypatch.setattr(language_model, "mlx_stream_generate", tokens, raising=False)
    monkeypatch.setattr(language_model, "mlx_vlm_stream_generate", tokens, raising=False)
    monkeypatch.setattr(language_model, "MLXLockContext", lambda **kwargs: nullcontext(True), raising=False)
    monkeypatch.setattr(language_model, "mx", SimpleNamespace(clear_cache=lambda: None), raising=False)

    def unexpected_mps_cleanup():
        pytest.fail("MLX generation called the PyTorch MPS allocator")

    monkeypatch.setattr(language_model.torch.mps, "empty_cache", unexpected_mps_cleanup)
    handler = _mlx_handler(handler_type)
    store = handler.turn_latency_store = TurnLatencyStore()
    chat = Chat(10)
    chat.add_item(make_user_message("Hi"))
    request = GenerateResponseRequest(
        runtime_config=RuntimeConfig(chat=chat, session=RealtimeSessionCreateRequest(type="realtime")),
        turn_id="turn_1",
        turn_revision=0,
    )
    tracker = store.get_or_create_response(request.response_key, turn_id="turn_1", turn_revision=0)

    processor = object.__new__(LMOutputProcessor)
    processor.setup()
    processor.turn_latency_store = store
    outputs = []
    for output in handler.process(request):
        outputs.append(output)
        list(processor.process(output))

    assert any(isinstance(output, LLMResponseChunk) and "Hello" in output.text for output in outputs)
    assert tracker.llm_ttft_s == pytest.approx(0.05)
    assert tracker.llm_first_tts_s == pytest.approx(0.25)
    assert tracker.llm_s == pytest.approx(0.75 if tail else 0.25)
    assert tracker.llm_total_s == pytest.approx(0.75 if tail else 0.25)
    assert tracker.llm_rounds == 1


@pytest.mark.parametrize("handler_type", [LanguageModelHandler, VisionLanguageModelHandler])
@pytest.mark.parametrize("interrupt", [None, "cancel", "shutdown"])
def test_transformers_generation_honors_settings_and_reuses_streamer(monkeypatch, handler_type, interrupt):
    handler = object.__new__(handler_type)
    handler.backend = "transformers"
    handler.device = "cpu"
    handler.tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, tokenize, **kwargs: [1] if tokenize else "prompt",
        encode=lambda text: [1],
    )
    handler.streamer = language_model.TextIteratorStreamer(handler.tokenizer, timeout=0.01)
    handler._cancel_criteria = language_model._CancelCriteria()
    handler._generation_lock = Lock()
    handler.cancel_scope = language_model.CancelScope()
    handler.speculative_turns = None
    handler.stop_event = Event()
    handler.enable_lang_prompt = False
    handler.compactor = None
    handler.stream_batch_sentences = 1
    handler.gen_kwargs = {
        "max_new_tokens": 16,
        "min_new_tokens": 2,
        "do_sample": True,
        "temperature": 0.7,
        "eos_token_id": 7,
    }
    store = handler.turn_latency_store = TurnLatencyStore()
    reads_after_end = []
    consumed_end = [False]
    queue_get = handler.streamer.text_queue.get

    def get(**kwargs):
        if consumed_end[0]:
            reads_after_end.append(True)
        value = queue_get(**kwargs)
        if value == handler.streamer.stop_signal:
            consumed_end[0] = True
        return value

    monkeypatch.setattr(handler.streamer.text_queue, "get", get)
    turns = [interrupt, None]
    generation_calls = []

    def generate(*args, **kwargs):
        generation_calls.append(kwargs)
        mode = turns.pop(0)
        if mode == "cancel":
            handler.cancel_scope.cancel()
        elif mode == "shutdown":
            handler.stop_event.set()
        handler.streamer.on_finalized_text("Discarded. " if mode else "Hello. ")
        handler.streamer.on_finalized_text("Pending. " if mode else "", stream_end=True)

    handler.pipe = generate
    handler.model = SimpleNamespace(generate=generate)
    if handler_type is VisionLanguageModelHandler:
        handler._prepare_vlm_inputs = lambda prepared: ({}, 1)

    for turn in range(2):
        handler.stop_event.clear()
        consumed_end[0] = False
        chat = Chat(10)
        chat.add_item(make_user_message("Hi"))
        request = GenerateResponseRequest(
            runtime_config=RuntimeConfig(chat=chat, session=RealtimeSessionCreateRequest(type="realtime")),
        )
        tracker = store.get_or_create_response(request.response_key)
        outputs = list(handler.process(request))
        assert {key: generation_calls[-1].get(key) for key in handler.gen_kwargs} == handler.gen_kwargs
        if handler_type is VisionLanguageModelHandler:
            assert generation_calls[-1]["streamer"] is handler.streamer
            assert generation_calls[-1]["stopping_criteria"] == [handler._cancel_criteria]
        if turn == 0 and interrupt == "shutdown":
            assert not outputs
        else:
            assert isinstance(outputs[-1], EndOfResponse)
            assert outputs[-1].error is None
        assert handler._cancel_criteria(None, None)
        text = "".join(output.text for output in outputs if isinstance(output, LLMResponseChunk))
        assert "Discarded" not in text and "Pending" not in text
        if turn or interrupt is None:
            assert text == "Hello."
            assert tracker.llm_s is not None
        assert handler.streamer.text_queue.empty()
    assert not reads_after_end


@pytest.mark.parametrize("temperature", [None, 0.7])
def test_vision_sampling_requires_positive_temperature_before_loading(monkeypatch, temperature):
    from speech_to_speech.arguments_classes.language_model_arguments import LanguageModelHandlerArguments
    from speech_to_speech.backend_registry import normalize_dataclass_config

    args = LanguageModelHandlerArguments(llm_gen_do_sample=True)
    if temperature is not None:
        args.llm_gen_temperature = temperature
    gen_kwargs = normalize_dataclass_config(args, "llm")["gen_kwargs"]

    class Loaded(Exception):
        pass

    def from_pretrained(*args, **kwargs):
        raise Loaded

    monkeypatch.setattr(language_model.AutoProcessor, "from_pretrained", from_pretrained)
    handler = object.__new__(VisionLanguageModelHandler)
    handler.backend = "transformers"

    expected = Loaded if temperature else ValueError
    with pytest.raises(expected):
        handler._load_model("model", "cpu", "float32", gen_kwargs)


def test_transformers_stops_at_chat_end_before_generating_another_role(monkeypatch, tmp_path):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    vocab = {"prompt": 0, "chat_end": 1, "doc_end": 2, "answer": 3, "user": 4, "pad": 5}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab)), eos_token="chat_end", pad_token="pad"
    )
    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=len(vocab), n_embd=8, n_layer=1, n_head=1, bos_token_id=0, eos_token_id=2, pad_token_id=5)
    ).eval()
    # A completed assistant turn (3, 1), then an invented user turn (4, 2).
    continuation = [3, 1, 4, 2]
    kwargs = dict(
        max_new_tokens=4,
        do_sample=False,
        prefix_allowed_tokens_fn=lambda _, ids: [continuation[len(ids) - 1]],
    )
    tokenizer.save_pretrained(tmp_path)
    model.save_pretrained(tmp_path)
    text = object.__new__(LanguageModelHandler)
    text.backend = "transformers"
    text._load_model(str(tmp_path), "cpu", "float32", {})
    assert text.pipe("prompt", return_tensors=True, **kwargs)[0]["generated_token_ids"] == [0, 3, 1]

    handler = object.__new__(VisionLanguageModelHandler)
    handler.backend = "transformers"
    processor = SimpleNamespace(tokenizer=tokenizer)
    monkeypatch.setattr(language_model.AutoProcessor, "from_pretrained", lambda *args, **kwargs: processor)
    monkeypatch.setattr(language_model.AutoModelForImageTextToText, "from_pretrained", lambda *args, **kwargs: model)
    handler._load_model("model", "cpu", "float32", {})
    prompt = torch.tensor([[0]])
    assert model.generate(prompt, **kwargs).tolist() == [[0, 3, 1]]
    # Explicit generation overrides still take precedence.
    assert model.generate(prompt, eos_token_id=2, **kwargs).tolist() == [[0, 3, 1, 4, 2]]
    continuation[1] = 2
    assert model.generate(prompt, **kwargs).tolist() == [[0, 3, 2]]


@pytest.mark.parametrize("handler_type", [LanguageModelHandler, VisionLanguageModelHandler])
@pytest.mark.parametrize("discard", [False, True])
def test_mlx_generation_releases_lock_at_held_gate_and_owns_it_through_cleanup(monkeypatch, handler_type, discard):
    handler = _mlx_handler(handler_type)
    tracker = handler.speculative_turns = SpeculativeTurnTracker()
    turn_id, revision = tracker.start_turn()
    tracker._PENDING_REOPEN_HOLD_S = 10
    tracker.begin_reopen_candidate(turn_id, revision)
    waiting = Event()
    wait_for_gate = tracker.wait_for_gate

    def wait(*args, **kwargs):
        waiting.set()
        return wait_for_gate(*args, **kwargs)

    monkeypatch.setattr(tracker, "wait_for_gate", wait)
    monkeypatch.setattr(language_model, "MLXLockContext", MLXLockContext, raising=False)
    stream = handler._mlx_generation_stream = object()
    synchronized = []
    cache_ownership = []

    def other_can_acquire():
        with MLXLockContext(timeout=0.05) as acquired:
            return acquired

    def clear_cache():
        cache_ownership.append(not probe.submit(other_can_acquire).result(2))

    monkeypatch.setattr("speech_to_speech.utils.mlx_lock._synchronize_mlx", synchronized.append)
    mx = SimpleNamespace(clear_cache=clear_cache)
    monkeypatch.setattr(language_model, "mx", mx, raising=False)

    stream_threads = []

    def tokens(*args, **kwargs):
        stream_threads.append(get_ident())
        try:
            yield SimpleNamespace(text="First. ")
            yield SimpleNamespace(text="Second. ")
            if discard:
                pytest.fail("advanced a discarded MLX prefetch")
        finally:
            stream_threads.append(get_ident())

    monkeypatch.setattr(language_model, "mlx_stream_generate", tokens, raising=False)
    monkeypatch.setattr(language_model, "mlx_vlm_stream_generate", tokens, raising=False)
    chat = Chat(10)
    chat.add_item(make_user_message("Hi"))
    transaction = ResponsePrefetchTransaction()
    ctx = language_model.StreamContext(turn_id=turn_id, turn_revision=revision, prefetch_transaction=transaction)
    with ThreadPoolExecutor(1) as probe, ThreadPoolExecutor(1) as worker:
        output = worker.submit(list, handler._generate(chat, None, None, ctx))
        try:
            assert waiting.wait(2)
            assert other_can_acquire()
            if discard:
                transaction.discard()
                assert len(stream_threads) == 1
            assert handler._generation_lock.locked()  # Compaction shares the suspended generator's model.
        finally:
            tracker.cancel_reopen_candidate(turn_id)
        assert [chunk.text for chunk in output.result(2)] == ["First."]
        assert ctx.printable_text.strip() == "Second."
    assert ctx.cancelled == discard
    assert len(stream_threads) == 2 and stream_threads[0] == stream_threads[1]
    assert synchronized == [stream]
    assert cache_ownership == [True]


def test_incremental_audio_releases_words_and_holds_split_tool_syntax():
    handler = _mlx_handler(LanguageModelHandler)
    handler.stream_tts_text = True
    ctx = language_model.StreamContext(enter_code="<code>", end_code="</code>", block_regex="(.*?)")
    chunks, _, tail = handler._process_printable_text("Hel", "en", [], ctx)
    assert not chunks
    chunks, _, tail = handler._process_printable_text(tail + "lo 🌞 there <co", "en", [], ctx)
    assert [chunk.text.split() for chunk in chunks] == [["Hello", "there"]]
    assert tail == "<co"
    chunks, _, tail = handler._process_printable_text(tail + "de>secret arguments ", "en", [], ctx)
    assert not chunks
    assert tail == "<code>secret arguments "
