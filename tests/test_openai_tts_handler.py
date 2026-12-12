from __future__ import annotations

import asyncio
import io
import json
import socket
from queue import Queue
from threading import Event, Thread, current_thread
from time import perf_counter

import numpy as np
import pytest
from openai.types.realtime import RealtimeSessionCreateRequest, ResponseCreateEvent, SessionUpdateEvent
from openai.types.realtime.realtime_response_create_params import RealtimeResponseCreateParams
from scipy.io import wavfile
from scipy.signal import resample_poly

from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
from speech_to_speech.api.openai_realtime.service import RealtimeService
from speech_to_speech.LLM.lm_output_processor import LMOutputProcessor
from speech_to_speech.pipeline import language_detection
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.control import SESSION_END
from speech_to_speech.pipeline.events import ResponseFailedEvent
from speech_to_speech.pipeline.messages import (
    AUDIO_RESPONSE_DONE,
    PIPELINE_END,
    AudioOutput,
    EndOfResponse,
    GenerateResponseRequest,
    LLMResponseChunk,
    TTSInput,
)
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.TTS import openai_compatible_handler as tts_module
from speech_to_speech.TTS.drama3_handler import Drama3TTSHandler
from speech_to_speech.TTS.openai_compatible_handler import (
    HttpSpeechOperation,
    OpenAICompatibleTTSHandler,
    SpeechRequestCancelled,
)
from tests.turns import reopen


class _FakeSpeechOperation:
    instances: list["_FakeSpeechOperation"] = []
    startup_action = None
    startup_error: Exception | None = None
    failure_after_chunks: int | None = None
    response_bytes: bytes | None = None

    def __init__(self, **kwargs) -> None:
        self.payload = kwargs["payload"]
        self.cancelled = False
        type(self).instances.append(self)

    def iter_bytes(self, cancel_check):
        if type(self).startup_action is not None:
            type(self).startup_action()
        if type(self).startup_error is not None:
            raise type(self).startup_error
        encoded = type(self).response_bytes
        if encoded is None:
            samples = np.arange(2400, dtype="<i2")
            encoded = samples.tobytes()
        for index, offset in enumerate(range(0, len(encoded), 301)):
            if self.cancelled:
                raise SpeechRequestCancelled
            if type(self).failure_after_chunks == index:
                raise tts_module.SpeechRequestError("speech stream failed")
            if cancel_check():
                self.cancel()
                return
            yield encoded[offset : offset + 301]

    def cancel(self) -> None:
        self.cancelled = True


class _CountingSpeculativeTurnTracker(SpeculativeTurnTracker):
    def __init__(self) -> None:
        super().__init__()
        self.commit_calls = 0

    def wait_for_gate(self, turn_id: str | None, revision: int | None, **kwargs) -> bool:
        self.commit_calls += kwargs.get("commit", False)
        return super().wait_for_gate(turn_id, revision, **kwargs)


def _reset_fake_speech_operation() -> None:
    _FakeSpeechOperation.instances.clear()
    _FakeSpeechOperation.startup_action = None
    _FakeSpeechOperation.startup_error = None
    _FakeSpeechOperation.failure_after_chunks = None
    _FakeSpeechOperation.response_bytes = None


def _openai_tts_handler(
    monkeypatch,
    *,
    backend: str = "openai",
    cancel_scope: CancelScope | None = None,
    speculative_turns: SpeculativeTurnTracker | None = None,
) -> OpenAICompatibleTTSHandler:
    _reset_fake_speech_operation()
    monkeypatch.setattr(tts_module, "HttpSpeechOperation", _FakeSpeechOperation)
    handler_class = Drama3TTSHandler if backend == "drama3" else OpenAICompatibleTTSHandler
    handler = handler_class(
        Event(),
        queue_in=Queue(),
        queue_out=Queue(),
        setup_args=(Event(),),
        setup_kwargs={
            "blocksize": 512,
            "cancel_scope": cancel_scope,
            "speculative_turns": speculative_turns,
        },
    )
    _reset_fake_speech_operation()
    return handler


def test_openai_tts_warmup_uses_configured_request(monkeypatch):
    _reset_fake_speech_operation()
    monkeypatch.setattr(tts_module, "HttpSpeechOperation", _FakeSpeechOperation)

    OpenAICompatibleTTSHandler(
        Event(),
        queue_in=Queue(),
        queue_out=Queue(),
        setup_args=(Event(),),
        setup_kwargs={
            "base_url": "http://speech.example/v1",
            "api_key": "test-key",
            "model": "test-model",
            "voice": "test-voice",
            "language": "English",
            "sample_rate": 24000,
            "stream": True,
            "timeout": 12,
            "blocksize": 512,
        },
    )

    assert len(_FakeSpeechOperation.instances) == 1
    operation = _FakeSpeechOperation.instances[0]
    assert operation.payload == {
        "model": "test-model",
        "input": "Warmup",
        "voice": "test-voice",
        "response_format": "pcm",
        "stream_format": "audio",
        "stream": True,
        "language": "English",
    }
    assert operation.cancelled is False


def test_openai_tts_warmup_http_failure_aborts_construction(monkeypatch):
    transport = tts_module.httpx2.MockTransport(lambda request: tts_module.httpx2.Response(404, request=request))
    client = tts_module.httpx2.AsyncClient(transport=transport)
    monkeypatch.setattr(tts_module.httpx2, "AsyncClient", lambda **kwargs: client)

    with pytest.raises(tts_module.SpeechRequestError, match="speech server returned HTTP 404"):
        OpenAICompatibleTTSHandler(
            Event(),
            queue_in=Queue(),
            queue_out=Queue(),
            setup_args=(Event(),),
            setup_kwargs={"sample_rate": 24000, "blocksize": 512},
        )


def test_openai_tts_streams_resampled_pcm_with_short_tail(monkeypatch):
    handler = _openai_tts_handler(monkeypatch, cancel_scope=CancelScope())
    handler.model = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    handler.voice = "aiden"
    handler.language = "English"

    chunks = list(handler.process(TTSInput(text="Hello", language_code="de")))

    assert chunks
    assert all(isinstance(chunk, np.ndarray) for chunk in chunks)
    assert all(chunk.dtype == np.int16 and chunk.ndim == 1 and 0 < chunk.size <= 512 for chunk in chunks)
    assert sum(chunk.size for chunk in chunks) == 1600
    payload = _FakeSpeechOperation.instances[0].payload
    assert payload["input"] == "Hello"
    assert payload["voice"] == "aiden"
    assert payload["language"] == "English"
    assert "stream" not in payload
    assert payload["stream_format"] == "audio"


def test_openai_tts_does_not_infer_language_from_pipeline(monkeypatch):
    handler = _openai_tts_handler(monkeypatch)

    assert list(handler.process(TTSInput(text="Hello", language_code="en")))

    payload = _FakeSpeechOperation.instances[0].payload
    assert "language" not in payload


def test_openai_tts_auto_setup_stays_auto_without_assistant_detection(monkeypatch):
    handler = _openai_tts_handler(monkeypatch)
    handler.language = "Auto"

    assert list(handler.process(TTSInput(text="Hello", language_code="en")))

    assert _FakeSpeechOperation.instances[0].payload["language"] == "Auto"


@pytest.mark.parametrize(
    ("session_language", "setup_language", "detected_language", "expected_language"),
    [
        (None, "Auto", "en", "English"),
        ("auto", "Auto", "en", "English"),
        ("auto", "Auto", "es", "Spanish"),
        ("auto", "Auto", "hi", "Auto"),  # Unsupported by Qwen3-TTS; keep explicit auto.
        ("auto", "Auto", "ca", "Auto"),
        ("es", "Auto", "en", "English"),
        ("en", "Auto", "es", "Spanish"),
        ("en", "Auto", "nl", "English"),  # Qwen3-TTS cannot speak Dutch; keep the session language.
        (None, "French", "en", "French"),
    ],
)
def test_detected_assistant_language_reaches_openai_tts_payload(
    monkeypatch, session_language, setup_language, detected_language, expected_language
):
    monkeypatch.setattr(language_detection, "warm_language_detector", lambda: object())
    monkeypatch.setattr(language_detection, "detect_language_from_text", lambda *args, **kwargs: detected_language)
    handler = _openai_tts_handler(monkeypatch)
    handler.language = setup_language
    handler.detect_llm_output_language = True
    processor = LMOutputProcessor.__new__(LMOutputProcessor)
    processor.setup(detect_llm_output_language=True)
    session = RealtimeSessionCreateRequest(type="realtime")
    if session_language is not None:
        session = RealtimeSessionCreateRequest(
            type="realtime", audio={"input": {"transcription": {"language": session_language}}}
        )
    config = RuntimeConfig(session=session)

    outputs = list(
        processor.process(
            LLMResponseChunk(
                text="I can help you find the nearest train station.",
                language_code="fr",  # STT language must not override the assistant's language.
                runtime_config=config,
            )
        )
    )
    list(handler.process(next(item for item in outputs if isinstance(item, TTSInput))))

    assert _FakeSpeechOperation.instances[0].payload["language"] == expected_language
    assert config.selected_language == session_language  # STT keeps the session selection.


def test_omitted_language_keeps_auto_for_short_first_batch_and_prior_assistant_fallback(monkeypatch):
    monkeypatch.setattr(language_detection, "warm_language_detector", lambda: object())
    monkeypatch.setattr(
        language_detection,
        "detect_language_from_text",
        lambda text, *args, **kwargs: "en" if "nearest train station" in text else None,
    )
    handler = _openai_tts_handler(monkeypatch)
    handler.language = "Auto"
    handler.detect_llm_output_language = True
    processor = LMOutputProcessor.__new__(LMOutputProcessor)
    processor.setup(detect_llm_output_language=True)
    config = RuntimeConfig()

    def speak(text):
        outputs = list(processor.process(LLMResponseChunk(text=text, language_code="es", runtime_config=config)))
        tts_input = next(item for item in outputs if isinstance(item, TTSInput))
        list(handler.process(tts_input))
        return tts_input

    first = speak("Sure.")
    later = speak("I can help you find the nearest train station.")
    list(processor.process(EndOfResponse()))
    speak("Sí.")

    assert first.tts_language_code is None
    assert later.tts_language_code == "en"  # Local TTS still receives later detection.
    assert [operation.payload["language"] for operation in _FakeSpeechOperation.instances] == [
        "Auto",
        "Auto",
        "English",
    ]


def test_omitted_language_keeps_qwen_auto_for_unsupported_detected_language(monkeypatch):
    monkeypatch.setattr(language_detection, "warm_language_detector", lambda: object())
    monkeypatch.setattr(language_detection, "detect_language_from_text", lambda *args, **kwargs: "ca")
    handler = _openai_tts_handler(monkeypatch)
    handler.language = "Auto"
    handler.detect_llm_output_language = True
    processor = LMOutputProcessor.__new__(LMOutputProcessor)
    processor.setup(detect_llm_output_language=True)
    config = RuntimeConfig()

    outputs = list(
        processor.process(
            LLMResponseChunk(
                text="Puc ajudar-te a trobar l'estació de tren més propera.",
                language_code="es",
                runtime_config=config,
            )
        )
    )
    list(handler.process(next(item for item in outputs if isinstance(item, TTSInput))))

    assert _FakeSpeechOperation.instances[0].payload["language"] == "Auto"


def test_explicit_auto_keeps_qwen_auto_for_unsupported_prior_assistant_language(monkeypatch):
    monkeypatch.setattr(language_detection, "warm_language_detector", lambda: object())
    monkeypatch.setattr(
        language_detection,
        "detect_language_from_text",
        lambda text, *args, **kwargs: "hi" if "railway station" in text else None,
    )
    handler = _openai_tts_handler(monkeypatch)
    handler.language = "Auto"
    handler.detect_llm_output_language = True
    processor = LMOutputProcessor.__new__(LMOutputProcessor)
    processor.setup(detect_llm_output_language=True)
    config = RuntimeConfig(
        session=RealtimeSessionCreateRequest(type="realtime", audio={"input": {"transcription": {"language": "auto"}}})
    )

    def speak(text):
        outputs = list(processor.process(LLMResponseChunk(text=text, runtime_config=config)))
        tts_input = next(item for item in outputs if isinstance(item, TTSInput))
        list(handler.process(tts_input))
        return tts_input

    speak("Main aapko nearest railway station dhoondhne mein madad kar sakta hoon.")
    list(processor.process(EndOfResponse()))
    fallback = speak("Sure.")

    assert fallback.tts_language_code == "hi"  # Inconclusive first batch reuses the prior assistant language.
    assert [operation.payload["language"] for operation in _FakeSpeechOperation.instances] == ["Auto", "Auto"]


def test_first_response_uses_session_selected_language(monkeypatch):
    handler = _openai_tts_handler(monkeypatch)
    handler.language = "English"
    runtime_config = RuntimeConfig(
        session=RealtimeSessionCreateRequest(
            type="realtime",
            audio={"input": {"transcription": {"language": "es"}}},
        )
    )

    assert list(handler.process(TTSInput(text="Hola", runtime_config=runtime_config)))

    assert _FakeSpeechOperation.instances[0].payload["language"] == "Spanish"


def test_explicit_auto_replaces_setup_language_for_short_first_reply(monkeypatch):
    handler = _openai_tts_handler(monkeypatch)
    handler.language = "English"
    runtime_config = RuntimeConfig(
        session=RealtimeSessionCreateRequest(
            type="realtime",
            audio={"input": {"transcription": {"language": "auto"}}},
        )
    )

    assert list(handler.process(TTSInput(text="Sure.", language_code=None, runtime_config=runtime_config)))

    assert _FakeSpeechOperation.instances[0].payload["language"] == "Auto"
    assert handler.language == "English"


@pytest.mark.parametrize(
    ("answer", "expected_language"),
    [
        ("我可以帮助您找到最近的火车站，并说明如何购买前往市中心的车票。", "Chinese"),
        ("私は最寄りの駅を探して、市内への切符を購入する方法を説明することができます。", "Japanese"),
        ("가장 가까운 기차역을 찾고 시내로 가는 표를 구매하는 방법을 안내해 드릴 수 있습니다.", "Korean"),
    ],
)
def test_auto_tts_detects_asian_language_after_english_at_request_boundary(monkeypatch, answer, expected_language):
    handler = _openai_tts_handler(monkeypatch)
    handler.model = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    processor = LMOutputProcessor.__new__(LMOutputProcessor)
    processor.setup()
    config = RuntimeConfig(
        session=RealtimeSessionCreateRequest(type="realtime", audio={"input": {"transcription": {"language": "auto"}}})
    )

    for text in ("I can help you find the nearest train station in the city.", answer):
        outputs = list(processor.process(LLMResponseChunk(text=text, language_code="en", runtime_config=config)))
        tts_input = next(item for item in outputs if isinstance(item, TTSInput))
        list(handler.process(tts_input))
        list(processor.process(EndOfResponse()))

    assert [operation.payload["language"] for operation in _FakeSpeechOperation.instances] == [
        "English",
        expected_language,
    ]


def test_mid_response_update_applies_to_next_response(monkeypatch):
    handler = _openai_tts_handler(monkeypatch)
    handler.model = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    processor = LMOutputProcessor.__new__(LMOutputProcessor)
    processor.setup()
    config = RuntimeConfig(
        session=RealtimeSessionCreateRequest(type="realtime", audio={"input": {"transcription": {"language": "es"}}})
    )

    def speak(text: str, turn_id: str) -> None:
        outputs = list(processor.process(LLMResponseChunk(text=text, runtime_config=config, turn_id=turn_id)))
        list(handler.process(next(item for item in outputs if isinstance(item, TTSInput))))

    speak("Hola.", "turn-1")
    config.session.audio.input.transcription.language = "de"
    speak("¿Cómo estás?", "turn-1")
    list(processor.process(EndOfResponse(turn_id="turn-1")))
    speak("Guten Tag.", "turn-2")

    assert [operation.payload["language"] for operation in _FakeSpeechOperation.instances] == [
        "Spanish",
        "Spanish",
        "German",
    ]


def test_queued_tts_input_keeps_response_selection(monkeypatch):
    handler = _openai_tts_handler(monkeypatch)
    handler.model = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    processor = LMOutputProcessor.__new__(LMOutputProcessor)
    processor.setup()
    config = RuntimeConfig(
        session=RealtimeSessionCreateRequest(type="realtime", audio={"input": {"transcription": {"language": "es"}}})
    )

    def pending_input(text: str) -> TTSInput:
        outputs = list(processor.process(LLMResponseChunk(text=text, language_code="es", runtime_config=config)))
        return next(item for item in outputs if isinstance(item, TTSInput))

    first = pending_input("I can help you find the train station in London.")
    config.session.audio.input.transcription.language = "auto"
    list(handler.process(first))

    second = pending_input("The station is on the next street.")
    config.session.audio.input.transcription.language = "de"
    list(handler.process(second))

    assert [operation.payload["language"] for operation in _FakeSpeechOperation.instances] == ["Spanish", "Spanish"]


def test_pending_response_uses_selection_at_response_create(monkeypatch):
    handler = _openai_tts_handler(monkeypatch)
    handler.model = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    processor = LMOutputProcessor.__new__(LMOutputProcessor)
    processor.setup()
    queue = Queue()
    service = RealtimeService(text_prompt_queue=queue)
    conn_id = service.register()
    config = service._state(conn_id).runtime_config

    def select(language: str) -> None:
        update = SessionUpdateEvent.model_validate(
            {
                "type": "session.update",
                "session": {"type": "realtime", "audio": {"input": {"transcription": {"language": language}}}},
            }
        )
        assert service.handle_session_update(conn_id, update) is None

    def create_response() -> GenerateResponseRequest:
        service.handle_response_create(
            conn_id, ResponseCreateEvent(type="response.create", response={"conversation": "none"})
        )
        return queue.get_nowait()

    def speak(text: str, request: GenerateResponseRequest) -> None:
        items = list(
            processor.process(
                LLMResponseChunk(
                    text=text,
                    response_key=request.response_key,
                    runtime_config=config,
                    selected_language=request.selected_language,
                )
            )
        )
        tts_input = next(item for item in items if isinstance(item, TTSInput))
        list(handler.process(tts_input))

    select("es")
    first_request = create_response()
    assert first_request.selected_language == "es"
    select("de")
    assert first_request.selected_language == "es"
    speak("Hola.", first_request)
    select("fr")
    speak("¿Cómo estás?", first_request)
    list(processor.process(EndOfResponse(response_key=first_request.response_key)))
    service.response._end_response(conn_id)
    next_request = create_response()
    assert next_request.selected_language == "fr"
    speak("Bonjour.", next_request)

    assert [operation.payload["language"] for operation in _FakeSpeechOperation.instances] == [
        "Spanish",
        "Spanish",
        "French",
    ]


@pytest.mark.parametrize(("backend", "sample_rate"), [("openai", 24000), ("openai", 44100), ("drama3", 44100)])
def test_openai_tts_streaming_resampler_is_chunk_invariant_and_anti_aliased(monkeypatch, backend, sample_rate):
    handler = _openai_tts_handler(monkeypatch, backend=backend)
    duration_s = 0.2
    timeline = np.arange(int(sample_rate * duration_s)) / sample_rate
    passband = np.round(16000 * np.sin(2 * np.pi * 1000 * timeline)).astype(np.int16)
    stopband = np.round(16000 * np.sin(2 * np.pi * 10000 * timeline)).astype(np.int16)

    def resample(samples, chunk_sizes):
        chunks = []
        offset = 0
        for chunk_size in chunk_sizes:
            chunks.append(samples[offset : offset + chunk_size])
            offset += chunk_size
        chunks.append(samples[offset:])
        return np.concatenate(list(handler._resample_to_blocks(iter(chunks), sample_rate)))

    passband_streamed = resample(passband, [1, 301, 17, 1024, 3])
    passband_single = resample(passband, [])
    stopband_streamed = resample(stopband, [299, 2, 777, 31])

    np.testing.assert_array_equal(passband_streamed, passband_single)
    assert np.sqrt(np.mean(passband_streamed.astype(np.float64) ** 2)) > 10000
    assert np.sqrt(np.mean(stopband_streamed.astype(np.float64) ** 2)) < 500


@pytest.mark.parametrize("final_with_input", [False, True])
def test_openai_tts_44100_resampler_matches_whole_signal(final_with_input):
    samples = np.random.default_rng(44100).integers(-32768, 32768, size=4411).astype(np.float64)
    # Full-scale plateaus also exercise saturation after filtering.
    samples[1500:1700] = 32767
    samples[1700:1900] = -32768
    resampler = tts_module._StreamingFIRResampler(44100, 16000)
    chunks = np.array_split(samples, [1, 1477, 2953])
    parts = [resampler.push(chunk) for chunk in chunks[:-1]]
    parts.append(resampler.push(chunks[-1], final=final_with_input))
    # Pin per-push availability as well as the complete signal's numerical result.
    assert [part.size for part in parts] == [0, 526, 536, 539 if final_with_input else 529]
    if not final_with_input:
        assert resampler.push(np.empty(0)).size == 0
        tail = resampler.push(np.empty(0), final=True)
        assert tail.size == 10
        parts.append(tail)
    output = np.concatenate(parts)
    reference = np.clip(np.round(resample_poly(samples, 16000, 44100)), -32768, 32767).astype(np.int16)
    assert output.dtype == np.int16
    np.testing.assert_allclose(output.astype(np.int32), reference.astype(np.int32), rtol=0, atol=1)


def test_openai_tts_vllm_stream_extension_is_opt_in(monkeypatch):
    handler = _openai_tts_handler(monkeypatch)
    handler.stream = True

    assert list(handler.process(TTSInput(text="Hello")))

    payload = _FakeSpeechOperation.instances[0].payload
    assert payload["stream"] is True
    assert payload["stream_format"] == "audio"


@pytest.mark.parametrize("scope", ["session", "response"])
def test_openai_tts_preserves_custom_voice_id(monkeypatch, scope):
    handler = _openai_tts_handler(monkeypatch)
    voice = {"id": f"voice_{scope}"}
    audio = {"output": {"voice": voice}}
    if scope == "session":
        config = RuntimeConfig(session=RealtimeSessionCreateRequest(type="realtime", audio=audio))
        item = TTSInput(text="Hello", runtime_config=config)
    else:
        item = TTSInput(text="Hello", response=RealtimeResponseCreateParams(audio=audio))
    assert list(handler.process(item))
    assert _FakeSpeechOperation.instances[0].payload["voice"] == voice


def _voice_override_handler(monkeypatch, voice_override: str | None) -> OpenAICompatibleTTSHandler:
    _reset_fake_speech_operation()
    monkeypatch.setattr(tts_module, "HttpSpeechOperation", _FakeSpeechOperation)
    return OpenAICompatibleTTSHandler(
        Event(),
        queue_in=Queue(),
        queue_out=Queue(),
        setup_args=(Event(),),
        setup_kwargs={"voice": "configured", "voice_override": voice_override, "blocksize": 512},
    )


def _voice_inputs() -> dict[str, TTSInput]:
    return {
        "response": TTSInput(
            text="Hello",
            response=RealtimeResponseCreateParams(audio={"output": {"voice": "Aiden"}}),
        ),
        "session": TTSInput(
            text="Hello",
            runtime_config=RuntimeConfig(
                session=RealtimeSessionCreateRequest(type="realtime", audio={"output": {"voice": "Ryan"}})
            ),
        ),
        "none": TTSInput(text="Hello"),
    }


@pytest.mark.parametrize("voice_override", [None, "", "   "])
def test_openai_tts_without_voice_override_prefers_client_voice(monkeypatch, voice_override):
    handler = _voice_override_handler(monkeypatch, voice_override)

    assert handler.voice_override is None
    assert _FakeSpeechOperation.instances[0].payload["voice"] == "configured"
    _reset_fake_speech_operation()
    for tts_input in _voice_inputs().values():
        assert list(handler.process(tts_input))

    assert [operation.payload["voice"] for operation in _FakeSpeechOperation.instances] == [
        "Aiden",
        "Ryan",
        "configured",
    ]


def test_openai_tts_voice_override_ignores_client_voices(monkeypatch):
    handler = _voice_override_handler(monkeypatch, " Magpie-Multilingual.EN-US.Aria ")

    assert _FakeSpeechOperation.instances[0].payload["voice"] == "Magpie-Multilingual.EN-US.Aria"
    _reset_fake_speech_operation()
    for tts_input in _voice_inputs().values():
        assert list(handler.process(tts_input))

    assert [operation.payload["voice"] for operation in _FakeSpeechOperation.instances] == [
        "Magpie-Multilingual.EN-US.Aria"
    ] * 3


def test_openai_tts_invalid_custom_voice_emits_failure(monkeypatch):
    handler = _openai_tts_handler(monkeypatch)
    response = RealtimeResponseCreateParams(
        audio={"output": {"voice": {"id": ""}}},
    )

    assert list(handler.process(TTSInput(text="Hello", response=response, response_key="response-1"))) == []
    assert _FakeSpeechOperation.instances == []
    failure = handler.queue_out.get_nowait()
    assert isinstance(failure, ResponseFailedEvent)
    assert failure.message == "speech request failed"
    assert failure.response_key == "response-1"


_REJECTED_VOICE_HINT = (
    "(hint: the server may not know this voice; see --openai_tts_voice and --openai_tts_voice_override)"
)


def _failed_message(handler: OpenAICompatibleTTSHandler, tts_input: TTSInput) -> str:
    assert list(handler.process(tts_input)) == []
    failure = handler.queue_out.get_nowait()
    assert isinstance(failure, ResponseFailedEvent)
    return failure.message


def _server_rejects_request(status_code: int | None) -> None:
    if status_code is None:
        _FakeSpeechOperation.startup_error = tts_module.SpeechRequestError("speech request timed out")
    else:
        _FakeSpeechOperation.startup_error = tts_module.SpeechRequestError(
            f"speech server returned HTTP {status_code}", status_code=status_code
        )


def _rejecting_voice_handler(
    monkeypatch, status_code: int | None, voice_override: str | None = None
) -> OpenAICompatibleTTSHandler:
    handler = _voice_override_handler(monkeypatch, voice_override)
    _reset_fake_speech_operation()
    _server_rejects_request(status_code)
    return handler


@pytest.mark.parametrize(("source", "voice"), [("response", "Aiden"), ("session", "Ryan")])
def test_openai_tts_rejected_client_voice_names_voice_and_flags(monkeypatch, source, voice):
    handler = _rejecting_voice_handler(monkeypatch, 400)

    message = _failed_message(handler, _voice_inputs()[source])

    assert message == f"speech server returned HTTP 400 for client voice '{voice}' {_REJECTED_VOICE_HINT}"


def test_openai_tts_rejected_client_custom_voice_id_is_named(monkeypatch):
    handler = _rejecting_voice_handler(monkeypatch, 400)
    response = RealtimeResponseCreateParams(audio={"output": {"voice": {"id": "voice_custom"}}})

    message = _failed_message(handler, TTSInput(text="Hello", response=response))

    assert message == f"speech server returned HTTP 400 for client voice 'voice_custom' {_REJECTED_VOICE_HINT}"


@pytest.mark.parametrize(
    ("status_code", "hinted"),
    [(400, True), (404, True), (422, True), (401, False), (403, False), (429, False), (500, False), (None, False)],
)
def test_openai_tts_voice_hint_only_for_rejection_statuses(monkeypatch, status_code, hinted):
    handler = _rejecting_voice_handler(monkeypatch, status_code)

    message = _failed_message(handler, _voice_inputs()["response"])

    assert ("client voice" in message) is hinted
    assert ("--openai_tts_voice_override" in message) is hinted


@pytest.mark.parametrize("source", ["none", "same_as_configured"])
def test_openai_tts_rejected_configured_voice_keeps_plain_message(monkeypatch, source):
    handler = _rejecting_voice_handler(monkeypatch, 400)
    tts_inputs = _voice_inputs()
    tts_inputs["same_as_configured"] = TTSInput(
        text="Hello",
        response=RealtimeResponseCreateParams(audio={"output": {"voice": "configured"}}),
    )

    assert _failed_message(handler, tts_inputs[source]) == "speech server returned HTTP 400"
    assert _FakeSpeechOperation.instances[0].payload["voice"] == "configured"


def test_openai_tts_voice_override_rejection_keeps_plain_message(monkeypatch):
    handler = _rejecting_voice_handler(monkeypatch, 400, voice_override="narrator")

    assert _failed_message(handler, _voice_inputs()["response"]) == "speech server returned HTTP 400"
    assert _FakeSpeechOperation.instances[0].payload["voice"] == "narrator"


def test_openai_tts_rejected_client_voice_name_is_escaped_and_truncated(monkeypatch):
    handler = _rejecting_voice_handler(monkeypatch, 400)
    response = RealtimeResponseCreateParams(audio={"output": {"voice": "bad\nvoice" + "x" * 200}})

    message = _failed_message(handler, TTSInput(text="Hello", response=response))

    assert "\n" not in message
    assert message.startswith("speech server returned HTTP 400 for client voice 'bad\\nvoice" + "x" * 55 + "...'")


def test_openai_tts_drama3_does_not_hint_at_openai_voice_flags(monkeypatch):
    handler = _openai_tts_handler(monkeypatch, backend="drama3")
    _server_rejects_request(400)

    assert _failed_message(handler, _voice_inputs()["session"]) == "speech server returned HTTP 400"


def test_openai_tts_rejected_client_voice_keeps_provider_body_out_of_logs_and_events(monkeypatch, caplog):
    provider_detail = "provider-secret-detail"
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return tts_module.httpx2.Response(
            400,
            headers={"Content-Type": "application/json"},
            json={"error": {"message": f"voice 'alloy' not found, {provider_detail}"}},
            request=request,
        )

    client = tts_module.httpx2.AsyncClient(transport=tts_module.httpx2.MockTransport(respond))
    monkeypatch.setattr(tts_module.httpx2, "AsyncClient", lambda **kwargs: client)
    monkeypatch.setattr(OpenAICompatibleTTSHandler, "warmup", lambda self: None)
    handler = OpenAICompatibleTTSHandler(
        Event(),
        queue_in=Queue(),
        queue_out=Queue(),
        setup_args=(Event(),),
        setup_kwargs={"voice": "configured", "blocksize": 512},
    )
    response = RealtimeResponseCreateParams(audio={"output": {"voice": "alloy"}})

    with caplog.at_level("ERROR"):
        message = _failed_message(handler, TTSInput(text="Hello", response=response))

    assert requests[0]["voice"] == "alloy"
    assert message == f"speech server returned HTTP 400 for client voice 'alloy' {_REJECTED_VOICE_HINT}"
    assert provider_detail not in message
    assert provider_detail not in caplog.text
    assert "client voice 'alloy'" in caplog.text


def _wav_payload(samples, *, unknown_length):
    encoded = io.BytesIO()
    wavfile.write(encoded, 24000, np.arange(samples, dtype=np.int16))
    data = bytearray(encoded.getvalue())
    if unknown_length:
        data[4:8] = data[40:44] = bytes([255]) * 4
    return bytes(data)


@pytest.mark.parametrize("response_format", ["pcm", "wav"])
def test_openai_tts_yields_audio_before_response_eof(monkeypatch, response_format):
    release_response = Event()
    response_finished = Event()
    received_payload: dict[str, object] = {}
    setup = {"sample_rate": 24000, "blocksize": 512}
    if response_format == "wav":
        setup["response_format"] = "wav"
        data = _wav_payload(4800, unknown_length=True)
        boundary = 44 + 2400 * 2
        first, rest = data[:boundary], data[boundary:]
    else:
        first, rest = np.arange(2400, dtype="<i2").tobytes(), b""

    class GatedAudioStream(tts_module.httpx2.AsyncByteStream):
        async def __aiter__(self):
            yield first
            while not release_response.is_set():
                await asyncio.sleep(0.01)
            if rest:
                yield rest
            response_finished.set()

        async def aclose(self) -> None:
            pass

    def respond(request):
        received_payload.update(json.loads(request.content))
        return tts_module.httpx2.Response(
            200,
            headers={"Content-Type": f"audio/{response_format}"},
            stream=GatedAudioStream(),
            request=request,
        )

    transport = tts_module.httpx2.MockTransport(respond)
    client = tts_module.httpx2.AsyncClient(transport=transport)
    monkeypatch.setattr(tts_module.httpx2, "AsyncClient", lambda **kwargs: client)
    monkeypatch.setattr(OpenAICompatibleTTSHandler, "warmup", lambda self: None)
    handler = OpenAICompatibleTTSHandler(
        Event(),
        queue_in=Queue(),
        queue_out=Queue(),
        setup_args=(Event(),),
        setup_kwargs=setup,
    )

    generation = handler.process(TTSInput(text="Hello"))
    try:
        first_audio = next(generation)
        finished_before_first_audio = response_finished.is_set()
    finally:
        release_response.set()
    remaining_audio = list(generation)

    assert isinstance(first_audio, np.ndarray)
    assert remaining_audio
    assert finished_before_first_audio is False
    assert response_finished.is_set()
    expected_payload = {
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "input": "Hello",
        "voice": "aiden",
        "response_format": response_format,
    }
    if response_format == "pcm":
        expected_payload["stream_format"] = "audio"
    assert received_payload == expected_payload


def test_openai_tts_http_failure_before_audio_does_not_commit(monkeypatch):
    tracker = _CountingSpeculativeTurnTracker()
    tracker.start_turn()
    handler = _openai_tts_handler(monkeypatch, speculative_turns=tracker)
    _FakeSpeechOperation.startup_error = tts_module.SpeechRequestError("speech server returned HTTP 500")

    chunks = list(
        handler.process(
            TTSInput(
                text="Hello",
                turn_id="turn_1",
                turn_revision=0,
                response_key="response-1",
            )
        )
    )

    assert chunks == []
    assert tracker.commit_calls == 0
    assert not tracker.is_committed("turn_1", 0)
    failure = handler.queue_out.get_nowait()
    assert isinstance(failure, ResponseFailedEvent)
    assert failure.message == "speech server returned HTTP 500"
    assert failure.turn_id == "turn_1"
    assert failure.turn_revision == 0
    assert failure.response_key == "response-1"


def test_openai_tts_stale_keyed_terminal_becomes_cleanup(monkeypatch):
    tracker = SpeculativeTurnTracker()
    tracker.start_turn()
    handler = _openai_tts_handler(monkeypatch, speculative_turns=tracker)
    terminal = EndOfResponse(
        response_key="response-1",
        turn_id="turn_1",
        turn_revision=0,
        cancel_generation=7,
    )
    reopen(tracker)

    outputs = list(handler.process(terminal))
    queued = handler.output_for_queue(outputs[0], terminal)

    assert outputs == [AUDIO_RESPONSE_DONE]
    assert terminal.cleanup_only is True
    assert isinstance(queued, AudioOutput)
    assert queued.response_key == "response-1"
    assert queued.cancel_generation == 7
    assert queued.cleanup_only is True


def test_openai_tts_failure_after_audio_emits_response_failure(monkeypatch):
    handler = _openai_tts_handler(monkeypatch)
    _FakeSpeechOperation.failure_after_chunks = 8
    generation = handler.process(TTSInput(text="Hello", turn_id="turn-1", turn_revision=0))

    first_audio = next(generation)
    remaining = list(generation)

    assert isinstance(first_audio, np.ndarray)
    assert remaining == []
    failure = handler.queue_out.get_nowait()
    assert isinstance(failure, ResponseFailedEvent)
    assert failure.message == "speech stream failed"
    assert failure.turn_id == "turn-1"
    assert failure.turn_revision == 0


def test_openai_tts_serializes_failure_after_emitted_audio(monkeypatch):
    handler = _openai_tts_handler(monkeypatch)
    _FakeSpeechOperation.failure_after_chunks = 8
    handler.queue_in.put(
        TTSInput(
            text="Hello",
            turn_id="turn-1",
            turn_revision=0,
            cancel_generation=3,
            response_key="response-1",
        )
    )
    handler.queue_in.put(
        EndOfResponse(
            turn_id="turn-1",
            turn_revision=0,
            cancel_generation=3,
            response_key="response-1",
        )
    )
    handler.queue_in.put(PIPELINE_END)

    thread = Thread(target=handler.run)
    thread.start()
    thread.join(timeout=1)

    assert not thread.is_alive()
    outputs = []
    while not handler.queue_out.empty():
        outputs.append(handler.queue_out.get_nowait())
    audio_indexes = [
        index
        for index, output in enumerate(outputs)
        if isinstance(output, AudioOutput) and isinstance(output.audio, np.ndarray)
    ]
    failure_index = next(index for index, output in enumerate(outputs) if isinstance(output, ResponseFailedEvent))
    done_index = next(
        index
        for index, output in enumerate(outputs)
        if isinstance(output, AudioOutput) and isinstance(output.audio, bytes) and output.audio == AUDIO_RESPONSE_DONE
    )

    assert audio_indexes
    assert max(audio_indexes) < failure_index < done_index


def test_openai_tts_suppresses_remaining_chunks_after_failure_until_response_end(monkeypatch):
    handler = _openai_tts_handler(monkeypatch)
    _FakeSpeechOperation.startup_error = tts_module.SpeechRequestError("speech server returned HTTP 500")
    tts_input = TTSInput(
        text="Hello",
        turn_id="turn-1",
        turn_revision=0,
        cancel_generation=3,
    )

    assert list(handler.process(tts_input)) == []
    assert len(_FakeSpeechOperation.instances) == 1
    assert list(handler.process(tts_input)) == []
    assert len(_FakeSpeechOperation.instances) == 1

    assert list(
        handler.process(
            EndOfResponse(
                turn_id="turn-1",
                turn_revision=0,
                cancel_generation=3,
            )
        )
    ) == [AUDIO_RESPONSE_DONE]
    _FakeSpeechOperation.startup_error = None
    assert list(handler.process(tts_input))
    assert len(_FakeSpeechOperation.instances) == 2


def test_openai_tts_failure_does_not_suppress_another_response(monkeypatch):
    handler = _openai_tts_handler(monkeypatch)
    _FakeSpeechOperation.startup_error = tts_module.SpeechRequestError("speech server returned HTTP 500")

    assert (
        list(
            handler.process(
                TTSInput(
                    text="First",
                    turn_id="turn-1",
                    turn_revision=0,
                    cancel_generation=3,
                    response_key="response-1",
                )
            )
        )
        == []
    )
    _FakeSpeechOperation.startup_error = None

    chunks = list(
        handler.process(
            TTSInput(
                text="Second",
                turn_id="turn-1",
                turn_revision=0,
                cancel_generation=3,
                response_key="response-2",
            )
        )
    )

    assert chunks
    assert len(_FakeSpeechOperation.instances) == 2
    assert _FakeSpeechOperation.instances[1].payload["input"] == "Second"


def test_openai_tts_does_not_merge_queued_responses(monkeypatch):
    handler = _openai_tts_handler(monkeypatch)
    second = TTSInput(
        text="Second",
        turn_id="turn-1",
        turn_revision=0,
        cancel_generation=3,
        response_key="response-2",
    )
    handler.queue_in.put(second)

    first_chunks = list(
        handler.process(
            TTSInput(
                text="First",
                turn_id="turn-1",
                turn_revision=0,
                cancel_generation=3,
                response_key="response-1",
            )
        )
    )

    assert first_chunks
    assert _FakeSpeechOperation.instances[0].payload["input"] == "First"
    assert handler.queue_in.get_nowait() is second


def test_openai_tts_empty_success_response_emits_failure(monkeypatch):
    handler = _openai_tts_handler(monkeypatch)
    _FakeSpeechOperation.response_bytes = b""

    assert list(handler.process(TTSInput(text="Hello", response_key="response-1"))) == []

    failure = handler.queue_out.get_nowait()
    assert isinstance(failure, ResponseFailedEvent)
    assert failure.message == "speech endpoint returned no audio"
    assert failure.response_key == "response-1"


@pytest.mark.parametrize("unknown_length", [False, True])
def test_openai_tts_decodes_wav_stream(monkeypatch, unknown_length):
    handler = _openai_tts_handler(monkeypatch)
    handler.response_format = "wav"
    handler.stream = False
    _FakeSpeechOperation.response_bytes = _wav_payload(2400, unknown_length=unknown_length)
    chunks = list(handler.process(TTSInput(text="Hello")))
    assert chunks
    assert all(chunk.dtype == np.int16 and chunk.ndim == 1 and 0 < chunk.size <= 512 for chunk in chunks)
    assert sum(chunk.size for chunk in chunks) == 1600
    payload = _FakeSpeechOperation.instances[0].payload
    assert payload["response_format"] == "wav"
    assert "stream" not in payload


def test_openai_tts_cancellation_before_audio_does_not_commit(monkeypatch):
    tracker = _CountingSpeculativeTurnTracker()
    tracker.start_turn()
    cancel_scope = CancelScope()
    handler = _openai_tts_handler(
        monkeypatch,
        cancel_scope=cancel_scope,
        speculative_turns=tracker,
    )
    _FakeSpeechOperation.startup_action = cancel_scope.cancel

    chunks = list(
        handler.process(
            TTSInput(
                text="Hello",
                turn_id="turn_1",
                turn_revision=0,
                cancel_generation=cancel_scope.generation,
            )
        )
    )

    assert chunks == []
    assert tracker.commit_calls == 0
    assert not tracker.is_committed("turn_1", 0)
    assert _FakeSpeechOperation.instances[0].cancelled is True


def test_openai_tts_first_emitted_audio_commits_exactly_once(monkeypatch):
    tracker = _CountingSpeculativeTurnTracker()
    tracker.start_turn()
    handler = _openai_tts_handler(monkeypatch, speculative_turns=tracker)

    chunks = list(
        handler.process(
            TTSInput(
                text="Hello",
                turn_id="turn_1",
                turn_revision=0,
            )
        )
    )

    assert chunks
    assert tracker.commit_calls == 1
    assert tracker.is_committed("turn_1", 0)


def test_openai_tts_reopened_during_startup_suppresses_old_revision(monkeypatch):
    tracker = _CountingSpeculativeTurnTracker()
    tracker.start_turn()
    handler = _openai_tts_handler(monkeypatch, speculative_turns=tracker)

    _FakeSpeechOperation.startup_action = lambda: reopen(tracker)

    chunks = list(
        handler.process(
            TTSInput(
                text="Hello",
                turn_id="turn_1",
                turn_revision=0,
            )
        )
    )

    assert chunks == []
    assert tracker.commit_calls == 0
    assert not tracker.is_committed("turn_1", 0)
    assert _FakeSpeechOperation.instances[0].cancelled is True


@pytest.mark.parametrize(("backend", "sample_rate"), [("openai", 24000), ("openai", 44100), ("drama3", 44100)])
@pytest.mark.parametrize("action", ["cancel", "teardown"])
def test_active_speech_operation_closes_on_interruption(monkeypatch, backend, sample_rate, action):
    scope = CancelScope()
    handler = _openai_tts_handler(monkeypatch, backend=backend, cancel_scope=scope if action == "cancel" else None)
    handler.sample_rate = sample_rate
    item = TTSInput(text="Hello", cancel_generation=scope.generation if action == "cancel" else None)
    generation = handler.process(item)
    assert isinstance(next(generation), np.ndarray)
    operation = _FakeSpeechOperation.instances[0]
    if action == "cancel":
        scope.cancel()
    else:
        handler.on_session_end()
    assert list(generation) == []
    assert operation.cancelled is True
    assert handler._active_operation is None
    assert handler.queue_out.empty()


def test_http_speech_cancellation_after_completion_is_harmless(monkeypatch):
    transport = tts_module.httpx2.MockTransport(
        lambda request: tts_module.httpx2.Response(200, content=b"\x00\x00", request=request)
    )
    client = tts_module.httpx2.AsyncClient(transport=transport)
    monkeypatch.setattr(tts_module.httpx2, "AsyncClient", lambda **kwargs: client)
    operation = HttpSpeechOperation(
        endpoint_url="http://localhost:8000/v1/audio/speech",
        api_key=None,
        payload={"input": "hello"},
        timeout_s=2,
    )

    assert list(operation.iter_bytes(lambda: False)) == [b"\x00\x00"]
    assert client.is_closed
    operation.cancel()
    operation.cancel()

    assert client.is_closed


def test_http_speech_cancellation_during_client_construction_prevents_dispatch(monkeypatch):
    construction_started = Event()
    resume_construction = Event()
    cancelled = Event()
    worker_observed_cancellation = Event()
    stream_calls = 0

    class BlockingClient:
        def __init__(self, **kwargs) -> None:
            del kwargs
            construction_started.set()
            assert resume_construction.wait(1)

        def stream(self, *args, **kwargs):
            nonlocal stream_calls
            del args, kwargs
            stream_calls += 1
            raise AssertionError("cancelled operation must not enter client.stream()")

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(tts_module.httpx2, "AsyncClient", BlockingClient)
    operation = HttpSpeechOperation(
        endpoint_url="http://localhost:8000/v1/audio/speech",
        api_key=None,
        payload={"input": "hello"},
        timeout_s=2,
    )
    errors: list[BaseException] = []

    def cancel_check() -> bool:
        if not cancelled.is_set():
            return False
        if current_thread().name == "tts-http-reader":
            worker_observed_cancellation.set()
        else:
            assert worker_observed_cancellation.wait(1)
        return True

    def consume() -> None:
        try:
            list(operation.iter_bytes(cancel_check))
        except BaseException as exc:
            errors.append(exc)

    thread = Thread(target=consume)
    thread.start()
    assert construction_started.wait(1)
    cancelled.set()
    resume_construction.set()
    thread.join(timeout=1)

    assert not thread.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], SpeechRequestCancelled)
    assert worker_observed_cancellation.is_set()
    assert stream_calls == 0


def test_http_speech_timeout_is_a_total_deadline(monkeypatch):
    closed = Event()

    class TricklingResponse:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args) -> None:
            del args
            await self.aclose()

        async def aclose(self) -> None:
            closed.set()

        def raise_for_status(self) -> None:
            pass

        async def aiter_bytes(self):
            while not closed.wait(0.01):
                yield b"\x00\x00"
                await asyncio.sleep(0)

    response = TricklingResponse()

    class TricklingClient:
        def __init__(self, **kwargs) -> None:
            del kwargs

        def stream(self, *args, **kwargs):
            del args, kwargs
            return response

        async def aclose(self) -> None:
            await response.aclose()

    monkeypatch.setattr(tts_module.httpx2, "AsyncClient", TricklingClient)
    operation = HttpSpeechOperation(
        endpoint_url="http://localhost:8000/v1/audio/speech",
        api_key=None,
        payload={"input": "hello"},
        timeout_s=0.05,
    )

    started_at_s = perf_counter()
    with pytest.raises(tts_module.SpeechRequestError, match="speech request timed out"):
        list(operation.iter_bytes(lambda: False))

    assert closed.is_set()
    assert perf_counter() - started_at_s < 0.5


@pytest.mark.parametrize(
    "content_type,body,error",
    [
        ("application/json; charset=utf-8", b'{"error":"upstream failure"}', "a non-audio response"),
        ("application/problem+json", b'{"error":"upstream failure"}', "a non-audio response"),
        ("text/plain", b"upstream failure", "a non-audio response"),
        ("audio/mpeg", b"ID3 invalid for raw PCM", "mp3 audio for requested pcm format"),
    ],
)
def test_openai_tts_unexpected_content_emits_failure(monkeypatch, content_type, body, error):
    transport = tts_module.httpx2.MockTransport(
        lambda request: tts_module.httpx2.Response(
            200,
            headers={"Content-Type": content_type},
            content=body,
            request=request,
        )
    )
    client = tts_module.httpx2.AsyncClient(transport=transport)
    monkeypatch.setattr(tts_module.httpx2, "AsyncClient", lambda **kwargs: client)
    monkeypatch.setattr(OpenAICompatibleTTSHandler, "warmup", lambda self: None)
    handler = OpenAICompatibleTTSHandler(
        Event(),
        queue_in=Queue(),
        queue_out=Queue(),
        setup_args=(Event(),),
        setup_kwargs={"sample_rate": 24000, "blocksize": 512},
    )

    assert list(handler.process(TTSInput(text="Hello", response_key="response-1"))) == []

    failure = handler.queue_out.get_nowait()
    assert isinstance(failure, ResponseFailedEvent)
    assert failure.message == f"speech endpoint returned {error}"
    assert failure.response_key == "response-1"


@pytest.mark.parametrize(
    ("response_format", "content_type"),
    [
        ("pcm", "audio/pcm; rate=24000"),
        ("pcm", "audio/L16"),
        ("wav", "audio/wav"),
        ("wav", "application/x-wav"),
        ("pcm", None),
        ("wav", "application/octet-stream"),
    ],
)
def test_http_speech_accepts_matching_or_ambiguous_content_types(response_format, content_type):
    headers = {} if content_type is None else {"Content-Type": content_type}
    operation = HttpSpeechOperation(
        endpoint_url="http://localhost:8000/v1/audio/speech",
        api_key=None,
        payload={"input": "hello", "response_format": response_format},
        timeout_s=1,
    )

    operation._validate_content_type(tts_module.httpx2.Response(200, headers=headers))


@pytest.mark.parametrize(
    ("response_format", "content_type", "actual_format"),
    [
        ("pcm", "audio/mpeg", "mp3"),
        ("pcm", "audio/wav", "wav"),
        ("wav", "audio/pcm", "pcm"),
        ("wav", "audio/flac", "flac"),
    ],
)
def test_http_speech_rejects_known_audio_format_mismatches(response_format, content_type, actual_format):
    operation = HttpSpeechOperation(
        endpoint_url="http://localhost:8000/v1/audio/speech",
        api_key=None,
        payload={"input": "hello", "response_format": response_format},
        timeout_s=1,
    )

    with pytest.raises(
        tts_module.SpeechRequestError,
        match=f"speech endpoint returned {actual_format} audio for requested {response_format} format",
    ):
        operation._validate_content_type(tts_module.httpx2.Response(200, headers={"Content-Type": content_type}))


def test_http_speech_validates_against_decoder_format_when_payload_is_overridden():
    operation = HttpSpeechOperation(
        endpoint_url="http://localhost:8000/v1/audio/speech",
        api_key=None,
        payload={"input": "hello", "response_format": "mp3"},
        timeout_s=1,
        response_format="pcm",
    )

    with pytest.raises(
        tts_module.SpeechRequestError,
        match="speech endpoint returned mp3 audio for requested pcm format",
    ):
        operation._validate_content_type(tts_module.httpx2.Response(200, headers={"Content-Type": "audio/mpeg"}))


def test_http_speech_cancellation_closes_transport_before_response_headers():
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    host, port = listener.getsockname()
    request_received = Event()
    connection_closed = Event()
    cancelled = Event()

    def serve_stalled_response() -> None:
        connection, _ = listener.accept()
        with connection:
            request = b""
            while b"\r\n\r\n" not in request:
                data = connection.recv(4096)
                if not data:
                    return
                request += data
            request_received.set()
            while connection.recv(4096):
                pass
            connection_closed.set()

    server_thread = Thread(target=serve_stalled_response, daemon=True)
    server_thread.start()
    operation = HttpSpeechOperation(
        endpoint_url=f"http://{host}:{port}/v1/audio/speech",
        api_key=None,
        payload={"input": "hello"},
        timeout_s=30,
    )
    errors: list[BaseException] = []

    def consume() -> None:
        try:
            list(operation.iter_bytes(cancelled.is_set))
        except BaseException as exc:
            errors.append(exc)

    consumer = Thread(target=consume)
    consumer.start()

    try:
        assert request_received.wait(1)
        cancelled.set()
        consumer.join(timeout=1)

        assert not consumer.is_alive()
        assert len(errors) == 1
        assert isinstance(errors[0], SpeechRequestCancelled)
        assert connection_closed.wait(1)
        assert operation._worker_task is None
        assert operation._worker_loop is None
    finally:
        listener.close()
        server_thread.join(timeout=1)


def test_openai_tts_cancellation_unblocks_a_stalled_socket_and_session_end(monkeypatch):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    host, port = listener.getsockname()
    headers_sent = Event()
    release_server = Event()

    def serve_stalled_response() -> None:
        connection, _ = listener.accept()
        with connection:
            request = b""
            while b"\r\n\r\n" not in request:
                data = connection.recv(4096)
                if not data:
                    return
                request += data
            connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nTransfer-Encoding: chunked\r\n\r\n")
            headers_sent.set()
            release_server.wait(5)

    server_thread = Thread(target=serve_stalled_response, daemon=True)
    server_thread.start()
    cancel_scope = CancelScope()
    monkeypatch.setattr(OpenAICompatibleTTSHandler, "warmup", lambda self: None)
    handler = OpenAICompatibleTTSHandler(
        Event(),
        queue_in=Queue(),
        queue_out=Queue(),
        setup_args=(Event(),),
        setup_kwargs={
            "base_url": f"http://{host}:{port}/v1",
            "sample_rate": 24000,
            "blocksize": 512,
            "timeout": 30,
            "cancel_scope": cancel_scope,
        },
    )
    handler.queue_in.put(
        TTSInput(
            text="Hello",
            cancel_generation=cancel_scope.generation,
        )
    )
    handler_thread = Thread(target=handler.run, daemon=True)
    handler_thread.start()

    try:
        assert headers_sent.wait(1)
        cancel_scope.cancel()
        handler.queue_in.put(SESSION_END)
        handler.queue_in.put(PIPELINE_END)

        assert handler.queue_out.get(timeout=1) == SESSION_END
        handler_thread.join(timeout=1)
        assert not handler_thread.is_alive()
        assert handler.queue_out.get_nowait() == PIPELINE_END
    finally:
        release_server.set()
        listener.close()
        server_thread.join(timeout=1)


@pytest.mark.parametrize("outcome", ["expire", "reopen", "cancel"])
def test_openai_tts_speculative_reopen_grace(monkeypatch, outcome):
    tracker, scope = SpeculativeTurnTracker(), CancelScope()
    turn_id, rev, _ = tracker.speech_started(0)
    tracker.segment_finalized(1000, output_hold_ms=80 if outcome == "expire" else 300)
    handler = _openai_tts_handler(monkeypatch, cancel_scope=scope, speculative_turns=tracker)

    request_started = Event()
    _FakeSpeechOperation.startup_action = request_started.set
    done, outputs = Event(), []
    tts_input = TTSInput(text="Hello.", turn_id=turn_id, turn_revision=rev, cancel_generation=scope.generation)

    thread = Thread(target=lambda: (outputs.extend(handler.process(tts_input)), done.set()))
    thread.start()
    try:
        assert request_started.wait(0.5)
        assert not done.wait(0.02)
        assert outputs == [] and not tracker.is_committed(turn_id, rev)
        if outcome == "reopen":
            reopen(tracker, turn_id, rev)
        elif outcome == "cancel":
            scope.cancel()
        assert done.wait(1.0)
    finally:
        thread.join(timeout=1.0)

    if outcome == "expire":
        assert len(outputs) >= 1 and tracker.is_committed(turn_id, rev)
    else:
        assert outputs == [] and not tracker.is_committed(turn_id, rev)
        assert _FakeSpeechOperation.instances[-1].cancelled is True
        if outcome == "cancel":
            assert tracker.can_reopen(1100) and tracker.speech_started(1100) == (turn_id, 1, True)
