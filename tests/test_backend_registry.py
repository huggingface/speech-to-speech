import subprocess
import sys
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from queue import Queue
from threading import Event
from types import SimpleNamespace

import pytest
from openai.types.realtime import RealtimeErrorEvent, SessionUpdateEvent

import speech_to_speech.s2s_pipeline as s2s_pipeline
from speech_to_speech.arguments_classes.module_arguments import ModuleArguments
from speech_to_speech.arguments_classes.vad_arguments import VADHandlerArguments
from speech_to_speech.backend_registry import (
    LLM_BACKENDS,
    STT_BACKENDS,
    TTS_BACKENDS,
    BackendCapabilities,
    BackendSelection,
    BackendSpec,
    HandlerContext,
    build_backend_registry,
    create_backend_handler,
)
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.s2s_pipeline import (
    build_llm_proxy_config,
    parse_arguments,
    prepare_all_args,
    prepare_module_args,
)
from speech_to_speech.speech_languages import SpeechLanguageCapabilities, backend_language_capabilities


@dataclass
class FakeArguments:
    fake_option: str = "default"


def _context() -> HandlerContext:
    return HandlerContext(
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
        live_transcription_update_interval=0.5,
    )


def _factory(_context, config):
    return config


def test_builtin_registry_lookup_and_cli_choices_share_one_catalog():
    module_fields = {config_field.name: config_field for config_field in fields(ModuleArguments)}

    assert tuple(STT_BACKENDS) == module_fields["stt"].metadata["choices"]
    assert tuple(LLM_BACKENDS) == module_fields["llm_backend"].metadata["choices"]
    assert tuple(TTS_BACKENDS) == module_fields["tts"].metadata["choices"]
    assert STT_BACKENDS["parakeet-tdt"].kind == "stt"
    assert STT_BACKENDS["openai"].kind == "stt"
    assert STT_BACKENDS["openai-realtime"].capabilities.streams_audio_chunks
    assert STT_BACKENDS["vllm-realtime"].capabilities.streams_audio_chunks
    assert not STT_BACKENDS["openai"].capabilities.streams_audio_chunks
    assert LLM_BACKENDS["responses-api"].kind == "llm"


@pytest.mark.parametrize(
    ("model_name", "supported_languages", "expected"),
    [
        ("/models/english-checkpoint", ["en"], {"en"}),
        ("/models/multilingual.en", ["en", "es"], {"en", "es"}),
    ],
)
def test_session_language_validation_uses_loaded_faster_whisper_capabilities(model_name, supported_languages, expected):
    selection = BackendSelection(STT_BACKENDS["faster-whisper"], {"model_name": model_name})
    handler = SimpleNamespace(model=SimpleNamespace(supported_languages=supported_languages))

    assert s2s_pipeline._stt_session_languages(selection, handler) == expected
    coverage = backend_language_capabilities("stt", "faster-whisper", selection.config, handler)
    assert coverage.languages == ({"en"} if expected == {"en"} else None)
    assert coverage.supports_auto is (False if expected == {"en"} else None)
    assert TTS_BACKENDS["qwen3"].kind == "tts"
    assert TTS_BACKENDS["openai"].kind == "tts"
    assert TTS_BACKENDS["supertonic"].required_extra == "supertonic"
    assert LLM_BACKENDS["responses-api"].capabilities.supports_llm_proxy
    assert LLM_BACKENDS["chat-completions"].capabilities.supports_llm_proxy
    assert LLM_BACKENDS["chat-completions"].capabilities.supports_audio_input
    assert not LLM_BACKENDS["transformers"].capabilities.supports_audio_input
    assert STT_BACKENDS["none"].capabilities.bypasses_transcription_notifier
    assert not STT_BACKENDS["whisper"].capabilities.bypasses_transcription_notifier


def test_parakeet_session_language_selection_remains_unsupported():
    selection = BackendSelection(STT_BACKENDS["parakeet-tdt"], {})

    assert s2s_pipeline._stt_session_languages(selection, SimpleNamespace()) == set()


@pytest.mark.parametrize(
    ("cli", "language", "expected_error"),
    [
        (["--tts", "openai"], "es", None),
        (["--tts", "openai"], "mt", None),
        (["--tts", "openai"], "no", "not supported by the active STT"),
        (["--tts", "openai"], "zh", "not supported by the active STT"),
        (["--stt", "openai", "--tts", "pocket"], "en", None),
        (["--stt", "openai", "--tts", "pocket"], "es", "not supported by the active TTS"),
        (["--stt", "openai", "--tts", "chatTTS"], "zh", None),
        (["--stt", "paraformer", "--tts", "openai"], "zh", None),
        (["--stt", "paraformer", "--tts", "openai"], "cn", "not supported by the active STT"),
        (["--stt", "openai-realtime", "--tts", "openai"], "es", 'send "auto"'),
        (["--stt", "openai-realtime", "--openai_realtime_stt_language", "en", "--tts", "openai"], "en", None),
        (["--stt", "openai-realtime", "--openai_realtime_stt_language", "en", "--tts", "openai"], "es", "startup"),
        (["--stt", "vllm-realtime", "--stt_supported_languages", "en", "es", "--tts", "openai"], "en", None),
    ],
)
def test_session_language_hint_keeps_bundled_settings_atomic(monkeypatch, tmp_path, cli, language, expected_error):
    from starlette.testclient import TestClient

    from speech_to_speech.api.openai_realtime.websocket_router import create_app
    from speech_to_speech.STT.parakeet_tdt_handler import ParakeetTDTSTTHandler
    from speech_to_speech.TTS.pocket_tts_handler import PocketTTSHandler

    args = parse_arguments(cli)
    handlers = [SimpleNamespace() for _ in range(6)]
    if args.stt_backend.name == "parakeet-tdt":
        handlers[1] = ParakeetTDTSTTHandler.__new__(ParakeetTDTSTTHandler)
        handlers[1].model_name = "nvidia/parakeet-tdt-0.6b-v3"
    if args.stt_backend.name == "paraformer":
        (tmp_path / "README.md").write_text("---\nlanguage:\n- cn\n---\n")
        handlers[1].model = SimpleNamespace(model_path=tmp_path)
    if args.tts_backend.name == "pocket":
        handlers[-1] = PocketTTSHandler.__new__(PocketTTSHandler)
        handlers[-1].language = "english"
        handlers[-1].is_farsi = False
    monkeypatch.setattr(s2s_pipeline, "_build_handlers", lambda **_kwargs: handlers)
    unit = s2s_pipeline._build_pipeline_unit(
        index=0,
        stop_event=Event(),
        module_kwargs=args.module_kwargs,
        vad_handler_kwargs=args.vad_handler_kwargs,
        stt_backend=args.stt_backend,
        llm_backend=args.llm_backend,
        tts_backend=args.tts_backend,
    )
    with TestClient(create_app(pool=[unit], stop_event=Event())) as client:
        pipeline = client.get("/v1/realtime/capabilities").json()["pipelines"][0]
        assert pipeline["conversation"]["selectable_languages"] == []
        if args.stt_backend.name == "paraformer":
            assert pipeline["stt"]["languages"] == [{"code": "zh", "name": "chinese"}]
        with client.websocket_connect("/v1/realtime") as ws:
            ws.receive_json()
            ws.send_json(
                {
                    "type": "session.update",
                    "session": {
                        "type": "realtime",
                        "instructions": "Keep replies short.",
                        "audio": {"input": {"transcription": {"language": language}}},
                    },
                }
            )
            result = ws.receive_json()
            if expected_error is None:
                assert result["type"] == "session.updated"
                assert result["session"]["instructions"] == "Keep replies short."
                assert result["session"]["audio"]["input"]["transcription"]["language"] == language
            else:
                assert result["type"] == "error"
                assert expected_error in result["error"]["message"]
                ws.send_json({"type": "session.update", "session": {"type": "realtime"}})
                assert ws.receive_json()["session"]["instructions"] != "Keep replies short."


def test_language_coverage_uses_loaded_metadata_and_native_language_tables():
    from speech_to_speech.STT.parakeet_tdt_handler import ParakeetTDTSTTHandler
    from speech_to_speech.TTS.kokoro_handler import KOKORO_NATIVE_LANGUAGES, KokoroTTSHandler
    from speech_to_speech.TTS.phonon_tts_handler import PhononTTSHandler
    from speech_to_speech.TTS.pocket_tts_handler import PocketTTSHandler
    from speech_to_speech.TTS.qwen3_tts_handler import Qwen3TTSHandler
    from speech_to_speech.TTS.supertonic_tts_handler import SupertonicTTSHandler

    # English-only Distil-Whisper retains its teacher's multilingual decoder tokens.
    whisper = SimpleNamespace(
        model=SimpleNamespace(
            generation_config=SimpleNamespace(is_multilingual=True, lang_to_id={"<|en|>": 1, "<|es|>": 2})
        )
    )
    capability = backend_language_capabilities("stt", "whisper", {}, whisper)
    assert capability.languages is None
    assert capability.supports_auto is None

    parakeet = ParakeetTDTSTTHandler.__new__(ParakeetTDTSTTHandler)
    for model, languages, auto in (
        (
            "nvidia/parakeet-tdt-0.6b-v3",
            set("bg hr cs da nl en et fi fr de el hu it lv lt mt pl pt ro sk sl es sv ru uk".split()),
            True,
        ),
        ("nvidia/parakeet-tdt-0.6b-v2", {"en"}, False),
        ("/models/custom-parakeet", None, None),
    ):
        parakeet.model_name = model
        capability = backend_language_capabilities("stt", "parakeet-tdt", {}, parakeet)
        assert capability.languages == languages
        assert not capability.supports_language_selection
        assert capability.supports_auto is auto

    pocket = PocketTTSHandler.__new__(PocketTTSHandler)
    pocket.language = "english"
    pocket.is_farsi = True
    assert backend_language_capabilities("tts", "pocket", {}, pocket) == SpeechLanguageCapabilities(
        frozenset({"fa"}), False, False
    )
    phonon = PhononTTSHandler.__new__(PhononTTSHandler)
    phonon.language = "en"
    phonon.model = SimpleNamespace(languages=["English", "French"])
    assert backend_language_capabilities("tts", "phonon", {}, phonon).languages == {"en", "fr"}
    kokoro = KokoroTTSHandler.__new__(KokoroTTSHandler)
    assert backend_language_capabilities("tts", "kokoro", {}, kokoro).languages == KOKORO_NATIVE_LANGUAGES
    qwen = Qwen3TTSHandler.__new__(Qwen3TTSHandler)
    assert backend_language_capabilities("tts", "qwen3", {}, qwen).languages is None
    qwen.model = SimpleNamespace(model=SimpleNamespace(get_supported_languages=lambda: ["Auto", "English", "Spanish"]))
    languages = backend_language_capabilities("tts", "qwen3", {}, qwen).languages
    assert languages == {"en", "es"}
    qwen.model = SimpleNamespace(
        config=SimpleNamespace(talker_config={"codec_language_id": {"german": 5, "beijing_dialect": 6}})
    )
    assert backend_language_capabilities("tts", "qwen3", {}, qwen).languages == {"de"}
    supertonic = SupertonicTTSHandler.__new__(SupertonicTTSHandler)
    supertonic.lang = "na"
    capability = backend_language_capabilities("tts", "supertonic", {}, supertonic)
    assert "na" not in capability.languages
    assert capability.supports_auto is True
    assert not backend_language_capabilities("tts", "minimax", {}, SimpleNamespace()).supports_language_selection


@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize("read_only_metadata", [False, True])
def test_remote_language_declarations_drive_discovery_and_validation(monkeypatch, declared, read_only_metadata):
    from starlette.testclient import TestClient

    from speech_to_speech.api.openai_realtime.websocket_router import create_app

    cli = ["--stt", "openai", "--tts", "openai"]
    if declared:
        cli += [
            "--stt_supported_languages",
            " EN ",
            "Spanish",
            "en",
            "--tts_supported_languages",
            "English",
            "French",
            "--stt_auto_language_supported",
            "true",
            "--tts_auto_language_supported",
            "false",
        ]
    args = parse_arguments(cli)
    prepare_all_args(args)
    handlers = [SimpleNamespace() for _ in range(6)]
    if read_only_metadata:

        class Handler:
            @property
            def language_capabilities(self):
                return SpeechLanguageCapabilities()

        handlers[1] = Handler()
    monkeypatch.setattr(s2s_pipeline, "_build_handlers", lambda **kwargs: handlers)
    unit = s2s_pipeline._build_pipeline_unit(
        index=0,
        stop_event=Event(),
        module_kwargs=args.module_kwargs,
        vad_handler_kwargs=args.vad_handler_kwargs,
        stt_backend=args.stt_backend,
        llm_backend=args.llm_backend,
        tts_backend=args.tts_backend,
    )
    assert handlers[1].language_capabilities == SpeechLanguageCapabilities()
    assert handlers[-1].language_capabilities == SpeechLanguageCapabilities()
    with TestClient(create_app(pool=[unit], stop_event=Event())) as client:
        capability = client.get("/v1/realtime/capabilities").json()["pipelines"][0]
        assert capability["stt"]["supports_auto"] is (True if declared else None)
        assert capability["tts"]["supports_auto"] is (False if declared else None)
        assert capability["conversation"]["selectable_languages"] == (
            [{"code": "en", "name": "english"}] if declared else None
        )
        with client.websocket_connect("/v1/realtime") as ws:
            ws.receive_json()
            for language, expected in (
                (" English ", "session.updated"),
                ("es", "error" if declared else "session.updated"),
            ):
                ws.send_json(
                    {
                        "type": "session.update",
                        "session": {"type": "realtime", "audio": {"input": {"transcription": {"language": language}}}},
                    }
                )
                result = ws.receive_json()
                assert result["type"] == expected
                if expected == "error":
                    assert "TTS" in result["error"]["message"]


@pytest.mark.parametrize("invalid", [["auto"], [" "]])
def test_language_coverage_declarations_reject_sentinels_before_loading_models(invalid):
    args = parse_arguments(["--stt_supported_languages", *invalid])
    with pytest.raises(ValueError, match="Language coverage"):
        prepare_all_args(args)


def test_language_overrides_replace_inferred_metadata_and_preserve_decoder_limits(monkeypatch, caplog):
    args = parse_arguments(
        [
            "--stt",
            "faster-whisper",
            "--tts",
            "chatTTS",
            "--stt_supported_languages",
            "en",
            "fr",
            "--stt_auto_language_supported",
            "true",
            "--tts_supported_languages",
            "English",
            "--tts_auto_language_supported",
            "false",
        ]
    )
    prepare_all_args(args)
    stt = SimpleNamespace(model=SimpleNamespace(supported_languages=["en"]))
    monkeypatch.setattr(
        s2s_pipeline,
        "_build_handlers",
        lambda **kwargs: [SimpleNamespace(), stt, *[SimpleNamespace() for _ in range(4)]],
    )
    unit = s2s_pipeline._build_pipeline_unit(
        index=0,
        stop_event=Event(),
        module_kwargs=args.module_kwargs,
        vad_handler_kwargs=args.vad_handler_kwargs,
        stt_backend=args.stt_backend,
        llm_backend=args.llm_backend,
        tts_backend=args.tts_backend,
    )
    assert stt.language_capabilities.languages == {"en"}
    assert unit.service.stt_language_capabilities == SpeechLanguageCapabilities(frozenset({"en", "fr"}), True, True)
    assert unit.service.tts_language_capabilities == SpeechLanguageCapabilities(frozenset({"en"}), False, False)
    assert unit.service.stt_supported_languages == unit.service.tts_supported_languages == {"en"}
    for kind in ("stt", "tts"):
        for flag in ("supported_languages", "auto_language_supported"):
            assert f"--{kind}_{flag}" in caplog.text


def test_local_checkpoint_advertises_its_own_languages(tmp_path):
    (tmp_path / "README.md").write_text("---\nlanguage: [de, eo]\n---\n# Custom checkpoint\n")
    capabilities = backend_language_capabilities("stt", "parakeet-tdt", {}, SimpleNamespace(model_name=str(tmp_path)))
    expected = SpeechLanguageCapabilities(frozenset({"de", "eo"}), False, True)
    assert capabilities == expected
    paraformer = SimpleNamespace(model=SimpleNamespace(model_path=tmp_path))
    assert backend_language_capabilities("stt", "paraformer", {"model_name": "alias"}, paraformer) == expected


@pytest.mark.parametrize(
    ("model_name", "supported_languages", "accepted"),
    [
        ("/models/english-checkpoint", ["en"], False),
        ("/models/multilingual.en", ["en", "es"], True),
    ],
)
@pytest.mark.parametrize("optional_workers", [False, True])
def test_faster_whisper_loaded_languages_control_session_update(
    monkeypatch, model_name, supported_languages, accepted, optional_workers
):
    args = parse_arguments(
        ["--stt", "faster-whisper", "--tts", "openai", "--faster_whisper_stt_model_name", model_name]
    )
    stt_handler = SimpleNamespace(model=SimpleNamespace(supported_languages=supported_languages))
    handlers = [SimpleNamespace(), stt_handler, *[SimpleNamespace() for _ in range(4)]]
    if optional_workers:
        handlers.insert(1, SimpleNamespace())
        handlers.append(SimpleNamespace())
        args.module_kwargs.enable_visemes = True
    monkeypatch.setattr(s2s_pipeline, "_build_handlers", lambda **_kwargs: handlers)
    unit = s2s_pipeline._build_pipeline_unit(
        index=0,
        stop_event=Event(),
        module_kwargs=args.module_kwargs,
        vad_handler_kwargs=args.vad_handler_kwargs,
        stt_backend=args.stt_backend,
        llm_backend=args.llm_backend,
        tts_backend=args.tts_backend,
    )
    unit.service.tts_supported_languages = {"en", "es"}
    conn_id = unit.service.register()
    update = SessionUpdateEvent.model_validate(
        {
            "type": "session.update",
            "session": {"type": "realtime", "audio": {"input": {"transcription": {"language": "es"}}}},
        }
    )

    result = unit.service.handle_session_update(conn_id, update)

    if accepted:
        assert result is None
        assert unit.service.build_session_updated(conn_id).session.audio.input.transcription.language == "es"
    else:
        assert isinstance(result, RealtimeErrorEvent)
        assert "STT" in result.error.message
        assert unit.service._state(conn_id).runtime_config.selected_language is None


@pytest.mark.parametrize(
    ("is_multilingual", "language", "accepted"),
    [(False, "en", True), (False, "es", False), (True, "es", True), (None, "es", True)],
)
def test_transformers_whisper_session_language_uses_loaded_generation_config(
    monkeypatch, is_multilingual, language, accepted
):
    args = parse_arguments(["--stt", "whisper", "--tts", "openai"])
    stt_handler = SimpleNamespace(
        model=SimpleNamespace(generation_config=SimpleNamespace(is_multilingual=is_multilingual))
    )
    monkeypatch.setattr(
        s2s_pipeline,
        "_build_handlers",
        lambda **_kwargs: [
            SimpleNamespace(),
            stt_handler,
            SimpleNamespace(),
            SimpleNamespace(),
            SimpleNamespace(),
            SimpleNamespace(),
        ],
    )
    unit = s2s_pipeline._build_pipeline_unit(
        index=0,
        stop_event=Event(),
        module_kwargs=args.module_kwargs,
        vad_handler_kwargs=args.vad_handler_kwargs,
        stt_backend=args.stt_backend,
        llm_backend=args.llm_backend,
        tts_backend=args.tts_backend,
    )
    unit.service.tts_supported_languages = {"en", "es"}
    conn_id = unit.service.register()
    update = SessionUpdateEvent.model_validate(
        {
            "type": "session.update",
            "session": {"type": "realtime", "audio": {"input": {"transcription": {"language": language}}}},
        }
    )

    result = unit.service.handle_session_update(conn_id, update)

    if accepted:
        assert result is None
        assert unit.service.build_session_updated(conn_id).session.audio.input.transcription.language == language
    else:
        assert isinstance(result, RealtimeErrorEvent)
        assert "STT" in result.error.message
        assert unit.service._state(conn_id).runtime_config.selected_language is None


@pytest.mark.parametrize(("setup_language", "rejected"), [("en", True), (None, False)])
def test_openai_realtime_stt_auto_reset_is_rejected_only_when_setup_hint_cannot_be_cleared(
    monkeypatch, setup_language, rejected
):
    cli = ["--stt", "openai-realtime", "--tts", "openai"]
    if setup_language is not None:
        cli.extend(["--openai_realtime_stt_language", setup_language])
    args = parse_arguments(cli)
    monkeypatch.setattr(s2s_pipeline, "_build_handlers", lambda **_kwargs: [SimpleNamespace() for _ in range(6)])
    unit = s2s_pipeline._build_pipeline_unit(
        index=0,
        stop_event=Event(),
        module_kwargs=args.module_kwargs,
        vad_handler_kwargs=args.vad_handler_kwargs,
        stt_backend=args.stt_backend,
        llm_backend=args.llm_backend,
        tts_backend=args.tts_backend,
    )
    conn_id = unit.service.register()
    update = SessionUpdateEvent.model_validate(
        {
            "type": "session.update",
            "session": {"type": "realtime", "audio": {"input": {"transcription": {"language": "Auto"}}}},
        }
    )

    error = unit.service.handle_session_update(conn_id, update)

    if rejected:
        assert isinstance(error, RealtimeErrorEvent)
        assert "Auto" in error.error.message and "STT" in error.error.message
        assert unit.service._state(conn_id).runtime_config.selected_language is None
    else:
        assert error is None
        assert unit.service.build_session_updated(conn_id).session.audio.input.transcription.language == "auto"


def test_omnivoice_tts_backend_is_registered_as_optional():
    spec = TTS_BACKENDS["omnivoice"]

    assert spec.kind == "tts"
    assert spec.required_extra == "omnivoice"


@pytest.mark.parametrize(("num_threads", "expected_threads", "tail_ms"), [(None, 4, None), (2, 2, 120)])
def test_phonon_cli_and_registry_construct_native_handler(monkeypatch, num_threads, expected_threads, tail_ms):
    from speech_to_speech.TTS.phonon_tts_handler import PhononTTSHandler

    loaded = []
    thread_counts = []

    def load(**kwargs):
        loaded.append(kwargs)
        return SimpleNamespace(sample_rate=24000, voices=["voice-a"])

    monkeypatch.setitem(sys.modules, "ptts", SimpleNamespace(TTS=load, set_num_threads=thread_counts.append))
    args = parse_arguments(
        [
            "--tts",
            "phonon",
            "--phonon_tts_model_name",
            "/models/test",
            "--phonon_tts_voice",
            "voice-a",
            "--phonon_tts_language",
            "fr",
            "--phonon_tts_revision",
            "revision",
            "--phonon_tts_blocksize",
            "256",
        ]
        + (["--phonon_tts_num_threads", str(num_threads)] if num_threads is not None else [])
        + (["--phonon_tts_max_trailing_silence_ms", str(tail_ms)] if tail_ms is not None else [])
    )
    assert args.tts_backend.spec.required_extra == "phonon"
    assert args.tts_backend.config == {
        "model_name": "/models/test",
        "revision": "revision",
        "voice": "voice-a",
        "language": "fr",
        "quant": "q8",
        "blocksize": 256,
        "num_threads": expected_threads,
        "max_trailing_silence_ms": tail_ms,
        "gen_kwargs": {},
    }
    handler = create_backend_handler(args.tts_backend, _context())
    assert isinstance(handler, PhononTTSHandler)
    assert handler.max_trailing_silence_ms == tail_ms
    assert loaded == [{"config": "/models/test", "revision": "revision", "lang": "fr", "quant": "q8", "device": "cpu"}]
    assert thread_counts == [expected_threads]


def test_phonon_missing_dependency_reports_install_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "ptts", None)
    args = parse_arguments(["--tts", "phonon", "--phonon_tts_model_name", "/models/test"])
    with pytest.raises(ImportError, match=r"speech-to-speech\[phonon\]"):
        create_backend_handler(args.tts_backend, _context())


def test_phonon_stays_on_cpu_when_global_device_is_set():
    args = parse_arguments(["--tts", "phonon", "--device", "mps"])
    prepare_all_args(args)
    assert "device" not in args.tts_backend.config


@pytest.mark.parametrize(("normalizer", "expected"), [("en", {"en"}), ("fr", {"fr"}), ("none", set())])
@pytest.mark.parametrize("enable_visemes", [False, True])
def test_phonon_session_languages_match_fixed_normalizer(monkeypatch, normalizer, expected, enable_visemes):
    args = parse_arguments(["--stt", "openai", "--tts", "phonon", "--phonon_tts_language", normalizer])
    args.module_kwargs.enable_visemes = enable_visemes
    handlers = [SimpleNamespace() for _ in range(5)] + [SimpleNamespace(language=normalizer)]
    if enable_visemes:
        handlers.append(SimpleNamespace())
    monkeypatch.setattr(s2s_pipeline, "_build_handlers", lambda **kwargs: handlers)
    unit = s2s_pipeline._build_pipeline_unit(
        index=0,
        stop_event=Event(),
        module_kwargs=args.module_kwargs,
        vad_handler_kwargs=args.vad_handler_kwargs,
        stt_backend=args.stt_backend,
        llm_backend=args.llm_backend,
        tts_backend=args.tts_backend,
    )
    assert unit.service.tts_supported_languages == expected


def test_sensevoice_stt_backend_is_registered_with_its_optional_extra():
    spec = STT_BACKENDS["sense-voice"]

    assert spec.kind == "stt"
    assert spec.config_prefix == "sense_voice_stt"
    assert spec.required_extra == "sensevoice"


def test_sensevoice_cli_config_is_normalized_for_the_handler():
    args = parse_arguments(
        [
            "--stt",
            "sense-voice",
            "--sense_voice_stt_device",
            "cpu",
            "--sense_voice_stt_language",
            "yue",
        ]
    )

    assert args.stt_backend.name == "sense-voice"
    assert args.stt_backend.config == {
        "model_name": "FunAudioLLM/SenseVoiceSmall",
        "device": "cpu",
        "language": "yue",
        "gen_kwargs": {},
    }


def test_omnivoice_cli_config_is_normalized_for_the_handler():
    args = parse_arguments(
        [
            "--tts",
            "omnivoice",
            "--omnivoice_model_name",
            "local/omnivoice",
            "--omnivoice_device",
            "xpu",
            "--omnivoice_dtype",
            "bfloat16",
            "--omnivoice_ref_audio",
            "voice.wav",
            "--omnivoice_ref_text",
            "Reference transcript.",
            "--omnivoice_num_steps",
            "16",
            "--omnivoice_speed",
            "1.25",
            "--omnivoice_blocksize",
            "256",
        ]
    )

    assert args.tts_backend.name == "omnivoice"
    assert args.tts_backend.config == {
        "model_name": "local/omnivoice",
        "device": "xpu",
        "dtype": "bfloat16",
        "ref_audio": "voice.wav",
        "ref_text": "Reference transcript.",
        "voice_clone_prompt": None,
        "ref_voices_dir": None,
        "instruct": None,
        "language": None,
        "num_steps": 16,
        "speed": 1.25,
        "blocksize": 256,
        "gen_kwargs": {},
    }


def test_irodori_cli_config_is_normalized_for_the_handler():
    args = parse_arguments(
        [
            "--tts",
            "irodori",
            "--irodori_model_name",
            "local/model.safetensors",
            "--irodori_device",
            "mps",
            "--irodori_caption",
            "落ち着いた男性の声",
            "--irodori_num_steps",
            "8",
        ]
    )

    assert args.tts_backend.name == "irodori"
    # Not on PyPI, so there is no extra for the import error to name.
    assert args.tts_backend.spec.required_extra is None
    assert args.tts_backend.config == {
        "model_name": "local/model.safetensors",
        "device": "mps",
        "caption": "落ち着いた男性の声",
        "ref_audio": None,
        "num_steps": 8,
        "blocksize": 512,
        "gen_kwargs": {},
    }


def test_registry_rejects_duplicate_names_and_wrong_kinds():
    spec = BackendSpec("fake", "stt", FakeArguments, _factory)

    with pytest.raises(ValueError, match="Duplicate stt backend name"):
        build_backend_registry("stt", [spec, spec])
    with pytest.raises(ValueError, match="expected 'llm'"):
        build_backend_registry("llm", [spec])


def test_supertonic_cli_config_is_normalized_for_the_handler():
    args = parse_arguments(
        [
            "--tts",
            "supertonic",
            "--supertonic_tts_voice",
            "F3",
            "--supertonic_tts_lang",
            "fr",
            "--supertonic_tts_speed",
            "1.2",
            "--supertonic_tts_blocksize",
            "256",
        ]
    )

    assert args.tts_backend.name == "supertonic"
    assert args.tts_backend.config == {
        "voice": "F3",
        "lang": "fr",
        "speed": 1.2,
        "blocksize": 256,
        "gen_kwargs": {},
    }


def test_audio_input_validation_uses_registry_capability_not_backend_name():
    spec = BackendSpec(
        "future-audio-backend",
        "llm",
        FakeArguments,
        _factory,
        capabilities=BackendCapabilities(supports_audio_input=True),
    )
    selection = BackendSelection(spec, spec.normalize(FakeArguments()))
    module_args = ModuleArguments(stt="none", llm_backend=selection.name)

    prepare_module_args(module_args, selection)


@pytest.mark.parametrize("stt", ["none", "faster-whisper"])
def test_audio_input_mode_reaches_api_handler_config(stt):
    args = parse_arguments(["--stt", stt, "--llm_backend", "chat-completions"])
    prepare_all_args(args)
    assert args.llm_backend.config.get("audio_input", False) is (stt == "none")


def test_llm_proxy_validation_uses_registry_capability():
    args = parse_arguments(["--llm_backend", "transformers"])

    with pytest.raises(ValueError, match="proxy support.*responses-api.*chat-completions"):
        build_llm_proxy_config(args.module_kwargs, args.llm_backend)


def test_llm_proxy_validation_happens_before_pipeline_construction(monkeypatch):
    constructed = False

    def fake_build_pipeline(*_args, **_kwargs):
        nonlocal constructed
        constructed = True

    monkeypatch.setattr(s2s_pipeline, "setup_logger", lambda _level: None)
    monkeypatch.setattr(s2s_pipeline, "build_pipeline", fake_build_pipeline)

    with pytest.raises(ValueError, match="proxy support.*responses-api.*chat-completions"):
        s2s_pipeline.run_pipeline_command(
            "serve",
            ["--llm_backend", "transformers", "--enable_llm_proxy"],
        )

    assert not constructed


def test_test_backend_only_needs_config_factory_and_registry_entry():
    calls = []

    def factory(context, config):
        calls.append((context, config))
        return "handler"

    registry = build_backend_registry(
        "stt",
        [BackendSpec("fake", "stt", FakeArguments, factory, config_prefix="fake")],
    )
    parsed_config = FakeArguments(fake_option="selected")
    spec = registry["fake"]
    selection = BackendSelection(spec, spec.normalize(parsed_config))

    assert create_backend_handler(selection, _context()) == "handler"
    assert selection.config == {"option": "selected", "gen_kwargs": {}}
    assert parsed_config.fake_option == "selected"
    assert calls[0][1] is selection.config


@pytest.mark.parametrize("backend", ["openai", "drama3"])
def test_openai_tts_backend_constructs_through_registry(monkeypatch, backend):
    from speech_to_speech.TTS.drama3_handler import Drama3TTSHandler
    from speech_to_speech.TTS.openai_compatible_handler import OpenAICompatibleTTSHandler

    monkeypatch.setattr(OpenAICompatibleTTSHandler, "warmup", lambda self: None)
    args = parse_arguments(["--tts", backend])
    context = _context()
    tts = create_backend_handler(args.tts_backend, context)

    assert type(tts) is (Drama3TTSHandler if backend == "drama3" else OpenAICompatibleTTSHandler)
    assert tts.cancel_scope is context.cancel_scope
    assert tts.speculative_turns is context.speculative_turns


def test_openai_tts_factory_receives_assistant_language_opt_in(monkeypatch):
    captured = {}

    class FakeHandler:
        def __init__(self, *_args, setup_kwargs, **_kwargs):
            captured.update(setup_kwargs)

    monkeypatch.setattr("speech_to_speech.backend_registry._load_handler", lambda *_args: FakeHandler)
    context = replace(_context(), detect_llm_output_language=True)
    create_backend_handler(parse_arguments(["--tts", "openai"]).tts_backend, context)

    assert captured["detect_llm_output_language"] is True


def test_qwen3_tts_factory_receives_assistant_language_opt_in(monkeypatch):
    captured = {}

    class FakeHandler:
        def __init__(self, *_args, setup_kwargs, **_kwargs):
            captured.update(setup_kwargs)

    monkeypatch.setattr("speech_to_speech.backend_registry._load_handler", lambda *_args: FakeHandler)
    context = replace(_context(), detect_llm_output_language=True)
    create_backend_handler(parse_arguments(["--tts", "qwen3"]).tts_backend, context)

    assert captured["detect_llm_output_language"] is True


def test_openai_stt_backend_constructs_through_registry(monkeypatch):
    from speech_to_speech.STT.openai_compatible_handler import OpenAICompatibleSTTHandler

    monkeypatch.setattr(OpenAICompatibleSTTHandler, "warmup", lambda self: None)
    args = parse_arguments(["--stt", "openai"])
    stt = create_backend_handler(args.stt_backend, _context())

    assert isinstance(stt, OpenAICompatibleSTTHandler)


def test_nemotron_stt_profile_and_terms_construct_through_registry(monkeypatch):
    from speech_to_speech.STT.openai_compatible_handler import OpenAICompatibleSTTHandler

    monkeypatch.setattr(OpenAICompatibleSTTHandler, "warmup", lambda self: None)
    args = parse_arguments(
        [
            "--stt",
            "openai",
            "--openai_stt_profile",
            "nemotron",
            "--openai_stt_model",
            "native-model",
            "--openai_stt_context_terms",
            "Reachy Mini",
            "Pollen Robotics",
            "Hugging Face",
            "--openai_stt_max_window_s",
            "30",
            "--openai_stt_max_output_tokens",
            "512",
            "--openai_stt_instruction",
            "Audio transcription. Output: transcript only.",
            "--openai_stt_drop_filler_only",
            "true",
        ]
    )
    stt = create_backend_handler(args.stt_backend, _context())
    assert stt.profile == "nemotron"
    assert stt.instruction == "Audio transcription. Output: transcript only."
    assert stt.drop_filler_only is True
    assert stt.endpoint_url.endswith("/v1/chat/completions")
    assert stt.context_terms == ("Reachy Mini", "Pollen Robotics", "Hugging Face")
    assert stt.max_window_s == 30
    assert stt.max_output_tokens == 512


@pytest.mark.parametrize("live", [False, True])
def test_windowed_http_stt_configuration_reaches_handler_and_vad(monkeypatch, live):
    from speech_to_speech.STT.openai_compatible_handler import OpenAICompatibleSTTHandler

    class DummyHandler:
        def __init__(self, *_args, **kwargs):
            self.__dict__.update(kwargs.get("setup_kwargs", {}))

    monkeypatch.setattr(OpenAICompatibleSTTHandler, "warmup", lambda self: None)
    monkeypatch.setattr(s2s_pipeline, "VADHandler", DummyHandler)
    monkeypatch.setattr(s2s_pipeline, "TranscriptionNotifier", DummyHandler)
    monkeypatch.setattr("speech_to_speech.LLM.lm_output_processor.LMOutputProcessor", DummyHandler)
    args = parse_arguments(["--stt", "openai", "--openai_stt_max_window_s", "120"])
    args.module_kwargs.enable_live_transcription = live
    other = BackendSpec("dummy", "llm", FakeArguments, lambda *_args: object())
    selection = BackendSelection(other, other.normalize(FakeArguments()))
    handlers = s2s_pipeline._build_handlers(
        stop_event=Event(),
        should_listen=Event(),
        recv_audio_chunks_queue=Queue(),
        spoken_prompt_queue=Queue(),
        stt_output_queue=Queue(),
        text_prompt_queue=Queue(),
        lm_response_queue=Queue(),
        lm_processed_queue=Queue(),
        send_audio_chunks_queue=Queue(),
        text_output_queue=Queue(),
        module_kwargs=args.module_kwargs,
        vad_handler_kwargs=VADHandlerArguments(enable_realtime_transcription=live),
        stt_backend=args.stt_backend,
        llm_backend=selection,
        tts_backend=selection,
        speculative_turns=SpeculativeTurnTracker(),
        cancel_scope=CancelScope(),
        pipeline_index=0,
    )
    assert handlers[0].transcription_window_samples == 120 * 16000
    assert handlers[0].enable_realtime_transcription == live
    stt = next(h for h in handlers if isinstance(h, OpenAICompatibleSTTHandler))
    assert stt.max_window_s == 120
    assert stt.window_partials_enabled == live


@pytest.mark.parametrize(
    ("backend_name", "expected_type", "expected_rate"),
    [
        ("openai-realtime", "OpenAIRealtimeSTTHandler", 24000),
        ("vllm-realtime", "VLLMRealtimeSTTHandler", 16000),
    ],
)
def test_streaming_stt_backends_parse_and_construct_through_registry(
    backend_name,
    expected_type,
    expected_rate,
):
    args = parse_arguments(["--stt", backend_name])

    handler = create_backend_handler(args.stt_backend, _context())

    assert type(handler).__name__ == expected_type
    assert handler.audio_sample_rate == expected_rate
    assert args.stt_backend.config["base_url"].endswith("/v1")
    handler.cleanup()


def test_streaming_stt_backend_is_attached_to_vad_without_changing_notifier_path(monkeypatch):
    class DummyHandler:
        def __init__(self, *_args, **_kwargs):
            pass

    class DummyNotifier(DummyHandler):
        pass

    streaming_handler = object()

    def stt_factory(_context, _config):
        return streaming_handler

    def other_factory(_context, _config):
        return object()

    stt_spec = BackendSpec(
        "streaming-stt",
        "stt",
        FakeArguments,
        stt_factory,
        capabilities=BackendCapabilities(streams_audio_chunks=True),
    )
    llm_spec = BackendSpec("future-llm", "llm", FakeArguments, other_factory)
    tts_spec = BackendSpec("future-tts", "tts", FakeArguments, other_factory)

    monkeypatch.setattr(s2s_pipeline, "VADHandler", DummyHandler)
    monkeypatch.setattr(s2s_pipeline, "TranscriptionNotifier", DummyNotifier)
    monkeypatch.setattr("speech_to_speech.LLM.lm_output_processor.LMOutputProcessor", DummyHandler)

    handlers = s2s_pipeline._build_handlers(
        stop_event=Event(),
        should_listen=Event(),
        recv_audio_chunks_queue=Queue(),
        spoken_prompt_queue=Queue(),
        stt_output_queue=Queue(),
        text_prompt_queue=Queue(),
        lm_response_queue=Queue(),
        lm_processed_queue=Queue(),
        send_audio_chunks_queue=Queue(),
        text_output_queue=Queue(),
        module_kwargs=ModuleArguments(),
        vad_handler_kwargs=VADHandlerArguments(),
        stt_backend=BackendSelection(stt_spec, stt_spec.normalize(FakeArguments())),
        llm_backend=BackendSelection(llm_spec, llm_spec.normalize(FakeArguments())),
        tts_backend=BackendSelection(tts_spec, tts_spec.normalize(FakeArguments())),
        speculative_turns=SpeculativeTurnTracker(),
        cancel_scope=CancelScope(),
        pipeline_index=0,
    )

    assert handlers[0].streaming_stt_sink is streaming_handler
    assert any(isinstance(handler, DummyNotifier) for handler in handlers)


def test_new_stt_backend_gets_transcription_notifier_by_default(monkeypatch):
    stt_contexts = []

    class DummyHandler:
        def __init__(self, *_args, **_kwargs):
            pass

    class DummyNotifier(DummyHandler):
        pass

    def stt_factory(context, _config):
        stt_contexts.append(context)
        return object()

    def other_factory(_context, _config):
        return object()

    stt_spec = BackendSpec("future-stt", "stt", FakeArguments, stt_factory)
    llm_spec = BackendSpec("future-llm", "llm", FakeArguments, other_factory)
    tts_spec = BackendSpec("future-tts", "tts", FakeArguments, other_factory)
    stt_output_queue = Queue()
    text_prompt_queue = Queue()

    monkeypatch.setattr(s2s_pipeline, "VADHandler", DummyHandler)
    monkeypatch.setattr(s2s_pipeline, "TranscriptionNotifier", DummyNotifier)
    monkeypatch.setattr("speech_to_speech.LLM.lm_output_processor.LMOutputProcessor", DummyHandler)

    handlers = s2s_pipeline._build_handlers(
        stop_event=Event(),
        should_listen=Event(),
        recv_audio_chunks_queue=Queue(),
        spoken_prompt_queue=Queue(),
        stt_output_queue=stt_output_queue,
        text_prompt_queue=text_prompt_queue,
        lm_response_queue=Queue(),
        lm_processed_queue=Queue(),
        send_audio_chunks_queue=Queue(),
        text_output_queue=Queue(),
        module_kwargs=ModuleArguments(),
        vad_handler_kwargs=VADHandlerArguments(),
        stt_backend=BackendSelection(stt_spec, stt_spec.normalize(FakeArguments())),
        llm_backend=BackendSelection(llm_spec, llm_spec.normalize(FakeArguments())),
        tts_backend=BackendSelection(tts_spec, tts_spec.normalize(FakeArguments())),
        speculative_turns=SpeculativeTurnTracker(),
        cancel_scope=CancelScope(),
        pipeline_index=0,
    )

    assert stt_contexts[0].queue_out is stt_output_queue
    assert any(isinstance(handler, DummyNotifier) for handler in handlers)


def test_parser_carries_only_selected_normalized_configs():
    args = parse_arguments(
        [
            "--stt",
            "mlx-audio-whisper",
            "--mlx_audio_whisper_model_name",
            "custom/whisper",
            "--language",
            "auto",
            "--llm_backend",
            "transformers",
            "--llm_gen_max_new_tokens",
            "64",
            "--tts",
            "pocket",
            "--pocket_tts_voice",
            "alba",
            "--pocket_tts_language",
            "french_24l",
        ]
    )

    assert args.stt_backend.name == "mlx-audio-whisper"
    assert args.stt_backend.config == {
        "model_name": "custom/whisper",
        "language": "auto",
        "gen_kwargs": {},
    }
    assert args.llm_backend.name == "transformers"
    assert args.llm_backend.config["gen_kwargs"]["max_new_tokens"] == 64
    assert args.tts_backend.name == "pocket"
    assert args.tts_backend.config["voice"] == "alba"
    assert args.tts_backend.config["language"] == "french_24l"
    assert not hasattr(args, "whisper_stt_handler_kwargs")
    assert not hasattr(args, "qwen3_tts_handler_kwargs")


def test_facebook_mms_options_are_normalized_for_handler_setup(monkeypatch):
    from speech_to_speech.TTS.facebookmms_handler import FacebookMMSTTSHandler

    captured = {}

    def fake_setup(self, _should_listen, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(FacebookMMSTTSHandler, "setup", fake_setup)
    args = parse_arguments(
        [
            "--tts",
            "facebookMMS",
            "--tts_language",
            "fr",
            "--facebook_mms_model_name",
            "acme/custom-mms",
        ]
    )

    assert args.tts_backend.config["language"] == "fr"
    assert "tts_language" not in args.tts_backend.config
    create_backend_handler(args.tts_backend, _context())
    assert captured["language"] == "fr"
    assert captured["model_name"] == "acme/custom-mms"


def test_facebook_mms_handler_honors_model_override(monkeypatch):
    from speech_to_speech.TTS.facebookmms_handler import FacebookMMSTTSHandler

    load_calls = []
    monkeypatch.setattr(
        FacebookMMSTTSHandler,
        "load_model",
        lambda self, language, model_name=None: load_calls.append((language, model_name)),
    )
    monkeypatch.setattr(FacebookMMSTTSHandler, "warmup", lambda self: None)
    handler = FacebookMMSTTSHandler.__new__(FacebookMMSTTSHandler)

    handler.setup(Event(), model_name="acme/custom-mms", language="fr", device="cpu")

    assert load_calls == [("fr", "acme/custom-mms")]
    assert handler._initial_model_name == "acme/custom-mms"


def test_facebook_mms_restores_custom_model_when_returning_to_initial_language(monkeypatch):
    from speech_to_speech.pipeline.messages import TTSInput
    from speech_to_speech.TTS.facebookmms_handler import FacebookMMSTTSHandler

    load_calls = []

    def fake_load_model(self, language, model_name=None):
        load_calls.append((language, model_name))
        self.language = language
        self.model_name = model_name or f"default/{language}"

    monkeypatch.setattr(FacebookMMSTTSHandler, "load_model", fake_load_model)
    monkeypatch.setattr(FacebookMMSTTSHandler, "generate_audio", lambda self, _text: None)
    handler = FacebookMMSTTSHandler.__new__(FacebookMMSTTSHandler)
    handler._initial_language = "en"
    handler._initial_model_name = "acme/custom-mms"
    handler.language = "en"
    handler.model_name = "acme/custom-mms"
    handler.cancel_scope = None

    list(handler.process(TTSInput(text="Bonjour", language_code="fr")))
    list(handler.process(TTSInput(text="Hello", language_code="en")))

    assert load_calls == [("fr", None), ("en", "acme/custom-mms")]


def test_facebook_mms_session_reset_restores_custom_model_for_same_language(monkeypatch):
    from speech_to_speech.TTS.facebookmms_handler import FacebookMMSTTSHandler

    load_calls = []
    monkeypatch.setattr(
        FacebookMMSTTSHandler,
        "load_model",
        lambda self, language, model_name=None: load_calls.append((language, model_name)),
    )
    handler = FacebookMMSTTSHandler.__new__(FacebookMMSTTSHandler)
    handler._initial_language = "en"
    handler._initial_model_name = "acme/custom-mms"
    handler.language = "en"
    handler.model_name = "facebook/mms-tts-eng"

    handler.on_session_end()

    assert load_calls == [("en", "acme/custom-mms")]


def test_parser_warning_ignores_known_options_for_inactive_backends(caplog):
    args = parse_arguments(
        [
            "--stt",
            "parakeet-tdt",
            "--mlx_audio_whisper_model_name",
            "unused/whisper",
            "--language=auto",
            "--tts",
            "qwen3",
            "--pocket_tts_voice",
            "alba",
        ]
    )

    assert args.stt_backend.name == "parakeet-tdt"
    assert args.tts_backend.name == "qwen3"
    assert args.stt_backend.config["language"] is None
    assert "mlx_audio_whisper_model_name" not in args.stt_backend.config
    assert "pocket_tts_voice" not in args.tts_backend.config
    assert "--language" in caplog.text
    assert "--mlx_audio_whisper_model_name" in caplog.text
    assert "--pocket_tts_voice" in caplog.text
    assert "unused/whisper" not in caplog.text


def test_parser_still_rejects_unknown_options():
    with pytest.raises(ValueError, match="--unknown_backend_option"):
        parse_arguments(["--unknown_backend_option", "value"])


@pytest.mark.parametrize("selector", ["--stt", "--llm_backend", "--tts"])
def test_parser_reports_invalid_backend_selectors_with_argparse(selector, capsys):
    with pytest.raises(SystemExit, match="2"):
        parse_arguments([selector, "not-a-backend"])

    stderr = capsys.readouterr().err
    assert "usage: speech-to-speech serve" in stderr
    assert "invalid choice: 'not-a-backend'" in stderr


@pytest.mark.parametrize("backend_name", ["whisper", "whisper-mlx", "mlx-audio-whisper"])
def test_common_language_flag_reaches_compatible_stt_backends(backend_name, caplog):
    args = parse_arguments(["--stt", backend_name, "--language", "de"])

    assert args.stt_backend.config["language"] == "de"
    assert "Ignoring options for inactive backends" not in caplog.text


@pytest.mark.parametrize(
    ("kind", "backend_name"),
    [
        *(("stt", name) for name in STT_BACKENDS),
        *(("llm", name) for name in LLM_BACKENDS),
        *(("tts", name) for name in TTS_BACKENDS),
    ],
)
def test_global_device_only_updates_device_aware_builtin_configs(kind, backend_name):
    selector = {"stt": "--stt", "llm": "--llm_backend", "tts": "--tts"}[kind]
    argv = ["--device", "cpu", selector, backend_name]
    if kind == "stt" and backend_name == "none":
        argv.extend(["--llm_backend", "chat-completions"])

    args = parse_arguments(argv)
    field_name = f"{kind}_backend"
    before = deepcopy(getattr(args, field_name).config)

    prepare_all_args(args)

    expected = deepcopy(before)
    if "device" in expected:
        expected["device"] = "cpu"
    assert getattr(args, field_name).config == expected


def test_global_device_does_not_reach_mlx_audio_whisper_setup(monkeypatch):
    from speech_to_speech.STT.mlx_audio_whisper_handler import MLXAudioWhisperSTTHandler

    captured = {}

    def fake_setup(self, model_name, language, gen_kwargs):
        captured.update(model_name=model_name, language=language, gen_kwargs=gen_kwargs)

    monkeypatch.setattr(MLXAudioWhisperSTTHandler, "setup", fake_setup)
    args = parse_arguments(
        [
            "--device",
            "mps",
            "--stt",
            "mlx-audio-whisper",
            "--language",
            "auto",
        ]
    )
    prepare_all_args(args)

    create_backend_handler(args.stt_backend, _context())

    assert captured == {
        "model_name": "mlx-community/whisper-large-v3-turbo",
        "language": "auto",
        "gen_kwargs": {},
    }


def test_registry_import_keeps_backend_modules_lazy():
    # A fresh process observes the initial import without clearing its evidence
    # or disturbing the backend modules used by other tests.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import speech_to_speech.backend_registry

eager_backends = [
    name for name in sys.modules
    if name.startswith(("speech_to_speech.STT.", "speech_to_speech.TTS."))
    or (name.startswith("speech_to_speech.LLM.") and name.endswith("language_model"))
]
assert not eager_backends, f"Registry imported backend modules: {eager_backends}"
""",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_dependency_error_names_backend_and_required_extra():
    def missing(_context, _config):
        raise ImportError("missing package")

    spec = BackendSpec(
        "optional",
        "tts",
        FakeArguments,
        missing,
        required_extra="optional-extra",
    )
    selection = BackendSelection(spec, spec.normalize(FakeArguments()))

    with pytest.raises(ImportError, match=r"optional.*tts.*speech-to-speech\[optional-extra\]"):
        create_backend_handler(selection, _context())


@pytest.mark.parametrize("option", ["--live_transcription_min_silence_ms", "--parakeet_tdt_compute_type"])
def test_removed_ineffective_options_are_rejected(option):
    with pytest.raises(ValueError, match=option):
        parse_arguments([option, "500" if "silence" in option else "float32"])


@pytest.mark.parametrize("enabled", [False, True])
def test_viseme_stage_is_optional_and_connected_after_tts(monkeypatch, enabled):
    contexts = {}

    class DummyHandler:
        def __init__(self, *_args, **kwargs):
            self.queue_in = kwargs["queue_in"]
            self.queue_out = kwargs["queue_out"]
            self.setup_kwargs = kwargs.get("setup_kwargs", {})

    def factory(name):
        def build(context, _config):
            contexts[name] = context
            return object()

        return build

    monkeypatch.setattr(s2s_pipeline, "VADHandler", DummyHandler)
    monkeypatch.setattr(s2s_pipeline, "TranscriptionNotifier", DummyHandler)
    monkeypatch.setattr("speech_to_speech.LLM.lm_output_processor.LMOutputProcessor", DummyHandler)
    monkeypatch.setattr("speech_to_speech.STV.w2v_stv_handler.Wav2Vec2STVHandler", DummyHandler)
    specs = [BackendSpec(name, name, FakeArguments, factory(name)) for name in ("stt", "llm", "tts")]
    output_queue = Queue()
    cancel_scope = CancelScope()
    handlers = s2s_pipeline._build_handlers(
        stop_event=Event(),
        should_listen=Event(),
        recv_audio_chunks_queue=Queue(),
        spoken_prompt_queue=Queue(),
        stt_output_queue=Queue(),
        text_prompt_queue=Queue(),
        lm_response_queue=Queue(),
        lm_processed_queue=Queue(),
        send_audio_chunks_queue=output_queue,
        text_output_queue=Queue(),
        module_kwargs=ModuleArguments(enable_visemes=enabled, stv_device="cpu"),
        vad_handler_kwargs=VADHandlerArguments(),
        stt_backend=BackendSelection(specs[0], specs[0].normalize(FakeArguments())),
        llm_backend=BackendSelection(specs[1], specs[1].normalize(FakeArguments())),
        tts_backend=BackendSelection(specs[2], specs[2].normalize(FakeArguments())),
        speculative_turns=SpeculativeTurnTracker(),
        cancel_scope=cancel_scope,
        pipeline_index=0,
    )
    if enabled:
        assert handlers[-1].queue_in is contexts["tts"].queue_out
        assert handlers[-1].queue_out is output_queue
        assert handlers[-1].setup_kwargs["cancel_scope"] is cancel_scope
    else:
        assert contexts["tts"].queue_out is output_queue


def test_viseme_cli_and_json_configuration(tmp_path):
    import json

    argv = ["--enable_visemes", "--stv_device", "cpu", "--stv_model_name", "custom/phonemes"]
    config = tmp_path / "visemes.json"
    config.write_text(json.dumps({"enable_visemes": True, "stv_device": "cpu", "stv_model_name": "custom/phonemes"}))
    for args in (parse_arguments(argv), parse_arguments([str(config)])):
        assert args.module_kwargs.enable_visemes
        assert args.module_kwargs.stv_device == "cpu"
        assert args.module_kwargs.stv_model_name == "custom/phonemes"
    assert not parse_arguments([]).module_kwargs.enable_visemes


def test_pocket_farsi_model_cli_routes_to_setup():
    args = parse_arguments(
        [
            "--tts",
            "pocket",
            "--pocket_tts_model_name",
            "mehdi-hf/pocket-tts-farsi-v2",
            "--pocket_tts_voice",
            "/voices/farsi.wav",
            "--pocket_tts_temperature",
            "0.3",
            "--pocket_tts_eos_threshold",
            "-2",
        ]
    )
    assert args.tts_backend.name == "pocket"
    assert args.tts_backend.config["model_name"] == "mehdi-hf/pocket-tts-farsi-v2"
    assert args.tts_backend.config["voice"] == "/voices/farsi.wav"
    assert args.tts_backend.config["temperature"] == 0.3
    assert args.tts_backend.config["eos_threshold"] == -2.0
