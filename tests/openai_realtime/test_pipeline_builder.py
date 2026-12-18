import sys
from threading import Event
from types import SimpleNamespace

import pytest

from speech_to_speech.api.openai_realtime.audio_client import RealtimeAudioClient
from speech_to_speech.api.openai_realtime.auth import API_KEY_ENV
from speech_to_speech.api.openai_realtime.server import RealtimeServer
from speech_to_speech.s2s_pipeline import build_local_pipeline, build_pipeline, parse_arguments


def _default_args():
    original_argv = sys.argv[:]
    try:
        sys.argv = ["speech-to-speech"]
        return parse_arguments()
    finally:
        sys.argv = original_argv


def test_serve_builds_pipeline_unit_pool(monkeypatch):
    args = _default_args()
    args.module_kwargs.num_pipelines = 2
    unit_handlers = [object(), object()]
    units = [SimpleNamespace(handlers=[handler]) for handler in unit_handlers]
    calls = []

    def fake_build_pipeline_unit(**kwargs):
        calls.append(kwargs)
        return units[kwargs["index"]]

    monkeypatch.setattr("speech_to_speech.s2s_pipeline._build_pipeline_unit", fake_build_pipeline_unit)
    stop_event = Event()
    manager = build_pipeline(args, stop_event)

    assert manager.handlers[:2] == unit_handlers
    assert len(manager.handlers) == 3
    assert isinstance(manager.handlers[-1], RealtimeServer)
    assert manager.handlers[-1].pool == units
    assert manager.handlers[-1].stop_event is stop_event
    assert manager.handlers[-1].warm_auto_language_detector is True
    assert [call["index"] for call in calls] == [0, 1]


def test_local_composes_loopback_client_with_same_server_builder(monkeypatch):
    args = _default_args()
    args.realtime_server_kwargs.host = "192.0.2.10"
    args.realtime_server_kwargs.port = 9876
    args.local_audio_kwargs.local_audio_playback_buffer_ms = 240
    args.local_audio_kwargs.verbose = True
    args.local_audio_kwargs.local_audio_vad_threshold = 0.8
    args.local_audio_kwargs.local_audio_interrupt_response = False
    pipeline_handler = object()
    unit = SimpleNamespace(handlers=[pipeline_handler])
    monkeypatch.setattr("speech_to_speech.s2s_pipeline._build_pipeline_unit", lambda **_kwargs: unit)

    manager = build_local_pipeline(args, Event())

    assert manager.handlers[0] is pipeline_handler
    server = manager.handlers[1]
    client = manager.handlers[2]
    assert isinstance(server, RealtimeServer)
    assert isinstance(client, RealtimeAudioClient)
    assert server.pool == [unit]
    assert server.host == "127.0.0.1"
    assert server.port == 9876
    assert server.warm_auto_language_detector is False
    assert client.config.url == f"ws://127.0.0.1:{server.port}/v1/realtime"
    assert client.config.api_key == "local"
    assert client.config.playback_buffer_ms == 240
    assert client.config.conversation_only is False
    assert client.config.vad_threshold == 0.8
    assert client.config.interrupt_response is False


def _create_app_kwargs(monkeypatch, **server_kwargs):
    """Run a RealtimeServer against stubbed app and uvicorn; return what it passed to create_app."""
    import speech_to_speech.api.openai_realtime.server as server_module

    seen = {}

    def fake_create_app(**kwargs):
        seen.update(kwargs)
        return object()

    class DummyServer:
        def __init__(self, _config):
            self.should_exit = False

        def run(self):
            return None

    monkeypatch.setattr(server_module, "create_app", fake_create_app)
    monkeypatch.setattr(server_module.uvicorn, "Server", DummyServer)
    RealtimeServer(Event(), [object()], **server_kwargs).run()
    return seen


@pytest.mark.parametrize("warm_auto", [False, True])
def test_realtime_server_forwards_auto_detector_warmup_flag(monkeypatch, warm_auto):
    seen = _create_app_kwargs(monkeypatch, warm_auto_language_detector=warm_auto)

    assert seen["warm_auto_language_detector"] is warm_auto


@pytest.mark.parametrize("api_key", [None, "server-key"])
def test_realtime_server_forwards_api_key(monkeypatch, api_key):
    assert _create_app_kwargs(monkeypatch, api_key=api_key)["api_key"] == api_key


def test_serve_passes_the_api_key_to_the_server(monkeypatch):
    args = _default_args()
    args.realtime_server_kwargs.api_key = "server-key"
    monkeypatch.setattr(
        "speech_to_speech.s2s_pipeline._build_pipeline_unit", lambda **_kwargs: SimpleNamespace(handlers=[object()])
    )

    server = build_pipeline(args, Event()).handlers[-1]

    assert isinstance(server, RealtimeServer)
    assert server.api_key == "server-key"


def test_local_server_stays_open_when_the_api_key_environment_is_set(monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "env-key")
    args = parse_arguments([], command="local")
    monkeypatch.setattr(
        "speech_to_speech.s2s_pipeline._build_pipeline_unit", lambda **_kwargs: SimpleNamespace(handlers=[object()])
    )

    manager = build_local_pipeline(args, Event())

    server, client = manager.handlers[1], manager.handlers[2]
    assert server.api_key is None
    assert client.config.api_key == "local"


@pytest.mark.parametrize("threshold", [-0.1, 1.5, float("nan"), float("inf"), float("-inf")])
def test_local_rejects_invalid_vad_threshold_before_loading_models(monkeypatch, threshold):
    args = parse_arguments([f"--local_audio_vad_threshold={threshold}"], command="local")

    def unexpected_model_load(*_args, **_kwargs):
        pytest.fail("Invalid VAD thresholds must be rejected before loading models")

    monkeypatch.setattr("speech_to_speech.s2s_pipeline.build_pipeline", unexpected_model_load)

    with pytest.raises(ValueError, match="vad_threshold"):
        build_local_pipeline(args, Event())


def test_local_resolves_backend_specific_playback_buffer_defaults(monkeypatch):
    unit = SimpleNamespace(handlers=[object()])
    monkeypatch.setattr("speech_to_speech.s2s_pipeline._build_pipeline_unit", lambda **_kwargs: unit)

    cases = [
        (["--tts", "qwen3"], 0),
        (["--tts", "openai"], 196),
        (["--tts", "openai", "--playback-buffer-ms", "0"], 0),
        (["--tts", "openai", "--playback-buffer-ms", "240"], 240),
    ]
    for argv, expected_buffer_ms in cases:
        args = parse_arguments(argv, command="local")
        manager = build_local_pipeline(args, Event())
        client = manager.handlers[-1]

        assert isinstance(client, RealtimeAudioClient)
        assert client.config.playback_buffer_ms == expected_buffer_ms


def test_local_phonon_offers_loaded_voices_and_preserves_configured_voice(monkeypatch):
    from speech_to_speech.TTS.phonon_tts_handler import PhononTTSHandler

    handler = PhononTTSHandler.__new__(PhononTTSHandler)
    handler.voices = ["Maeve", "Zoey", "default"]
    handler.voice = "Zoey"
    unit = SimpleNamespace(handlers=[handler])
    monkeypatch.setattr("speech_to_speech.s2s_pipeline._build_pipeline_unit", lambda **_kwargs: unit)
    args = parse_arguments(["--tts", "phonon"], command="local")
    manager = build_local_pipeline(args, Event())
    assert manager.handlers[-1].config.voice == "Zoey"
    assert manager.handlers[-1].config.voice_choices == ["default", "Maeve", "Zoey"]


def test_failed_handler_setup_cleans_and_preserves_original_error():
    from queue import Queue

    import pytest

    from speech_to_speech.baseHandler import BaseHandler

    cleaned = []
    original = RuntimeError("original setup error")

    class FailingHandler(BaseHandler):
        def setup(self):
            raise original

        def cleanup(self):
            cleaned.append(True)
            raise RuntimeError("cleanup error")

    with pytest.raises(RuntimeError) as exc:
        FailingHandler(Event(), Queue(), Queue())
    assert exc.value is original
    assert cleaned == [True]


def test_pipeline_ledger_records_handlers_before_later_factory_failure(monkeypatch):
    import pytest

    from speech_to_speech import s2s_pipeline

    args = _default_args()
    ledger = []
    vad = SimpleNamespace()
    monkeypatch.setattr(s2s_pipeline, "VADHandler", lambda *args, **kwargs: vad)
    monkeypatch.setattr(
        s2s_pipeline, "create_backend_handler", lambda *args: (_ for _ in ()).throw(ValueError("failure"))
    )
    with pytest.raises(ValueError):
        s2s_pipeline._build_pipeline_unit(
            index=0,
            stop_event=Event(),
            module_kwargs=args.module_kwargs,
            vad_handler_kwargs=args.vad_handler_kwargs,
            stt_backend=args.stt_backend,
            llm_backend=args.llm_backend,
            tts_backend=args.tts_backend,
            resource_ledger=ledger,
        )
    assert ledger == [vad]


def test_remote_handler_closes_owned_client_once():
    from speech_to_speech.LLM.base_openai_compatible_language_model import BaseOpenAICompatibleHandler
    from speech_to_speech.LLM.responses_api_language_model import ResponsesApiModelHandler

    closed = []
    handler = object.__new__(ResponsesApiModelHandler)
    handler.client = SimpleNamespace(close=lambda: closed.append(True))
    BaseOpenAICompatibleHandler.cleanup(handler)
    BaseOpenAICompatibleHandler.cleanup(handler)
    assert closed == [True]


def test_remote_warmup_failure_closes_allocated_client_and_keeps_error(monkeypatch):
    from queue import Queue

    import pytest

    from speech_to_speech.LLM.responses_api_language_model import ResponsesApiModelHandler

    original = RuntimeError("warmup failure")
    closed = []
    monkeypatch.setattr(
        "speech_to_speech.LLM.base_openai_compatible_language_model.OpenAI",
        lambda **kwargs: SimpleNamespace(close=lambda: closed.append(True)),
    )
    monkeypatch.setattr(ResponsesApiModelHandler, "warmup", lambda self: (_ for _ in ()).throw(original))
    with pytest.raises(RuntimeError) as exc:
        ResponsesApiModelHandler(Event(), Queue(), Queue(), setup_kwargs={"api_key": "test"})
    assert exc.value is original
    assert closed == [True]


def test_diarizer_ledger_registration_precedes_warmup(monkeypatch):
    import pytest

    from speech_to_speech import s2s_pipeline
    from speech_to_speech.diarization import StreamingDiarizer

    args = _default_args()
    args.module_kwargs.diarization_model_name = "test-model"
    ledger = []
    vad = SimpleNamespace()
    diarizer = SimpleNamespace(
        sample_rate=args.vad_handler_kwargs.sample_rate, warmup=lambda: (_ for _ in ()).throw(ValueError("warmup"))
    )
    monkeypatch.setattr(s2s_pipeline, "VADHandler", lambda *args, **kwargs: vad)
    monkeypatch.setattr(s2s_pipeline, "resolve_device", lambda *args: "cpu")
    monkeypatch.setattr(StreamingDiarizer, "from_pretrained", lambda *args, **kwargs: diarizer)
    with pytest.raises(ValueError):
        s2s_pipeline._build_pipeline_unit(
            index=0,
            stop_event=Event(),
            module_kwargs=args.module_kwargs,
            vad_handler_kwargs=args.vad_handler_kwargs,
            stt_backend=args.stt_backend,
            llm_backend=args.llm_backend,
            tts_backend=args.tts_backend,
            resource_ledger=ledger,
        )
    assert ledger == [vad, diarizer]


def test_build_pipeline_unit_wires_response_playing_into_vad(monkeypatch):
    from speech_to_speech import s2s_pipeline

    args = parse_arguments(["--stt", "openai", "--llm_backend", "chat-completions", "--tts", "openai"])
    vad_setup_kwargs = {}

    class DummyVAD:
        def __init__(self, *_args, **kwargs):
            vad_setup_kwargs.update(kwargs.get("setup_kwargs", {}))
            self.sample_rate = 16000

    class DummyHandler:
        def __init__(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr(s2s_pipeline, "VADHandler", DummyVAD)
    monkeypatch.setattr(s2s_pipeline, "TranscriptionNotifier", DummyHandler)
    monkeypatch.setattr("speech_to_speech.LLM.lm_output_processor.LMOutputProcessor", DummyHandler)
    monkeypatch.setattr(s2s_pipeline, "create_backend_handler", lambda *_args, **_kwargs: DummyHandler())

    unit = s2s_pipeline._build_pipeline_unit(
        index=0,
        stop_event=Event(),
        module_kwargs=args.module_kwargs,
        vad_handler_kwargs=args.vad_handler_kwargs,
        stt_backend=args.stt_backend,
        llm_backend=args.llm_backend,
        tts_backend=args.tts_backend,
    )

    assert vad_setup_kwargs["response_playing"] is unit.response_playing
    assert unit.handlers[0].has_pending_playback == unit.has_pending_playback
