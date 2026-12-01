from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, fields
from importlib import import_module
from queue import Queue
from threading import Event
from typing import Any, Literal

from speech_to_speech.arguments_classes.chat_completions_language_model_arguments import (
    ChatCompletionsLanguageModelHandlerArguments,
)
from speech_to_speech.arguments_classes.chat_tts_arguments import ChatTTSHandlerArguments
from speech_to_speech.arguments_classes.drama3_tts_arguments import Drama3TTSHandlerArguments
from speech_to_speech.arguments_classes.facebookmms_tts_arguments import FacebookMMSTTSHandlerArguments
from speech_to_speech.arguments_classes.faster_whisper_stt_arguments import (
    FasterWhisperSTTHandlerArguments,
)
from speech_to_speech.arguments_classes.irodori_tts_arguments import IrodoriTTSHandlerArguments
from speech_to_speech.arguments_classes.kitten_tts_arguments import KittenTTSHandlerArguments
from speech_to_speech.arguments_classes.kokoro_tts_arguments import KokoroTTSHandlerArguments
from speech_to_speech.arguments_classes.language_model_arguments import (
    LanguageModelHandlerArguments,
    MLXLanguageModelHandlerArguments,
)
from speech_to_speech.arguments_classes.minimax_tts_arguments import MiniMaxTTSHandlerArguments
from speech_to_speech.arguments_classes.mlx_audio_whisper_arguments import (
    MLXAudioWhisperSTTHandlerArguments,
)
from speech_to_speech.arguments_classes.nemotron_streaming_stt_arguments import (
    NemotronStreamingSTTHandlerArguments,
)
from speech_to_speech.arguments_classes.omnivoice_tts_arguments import OmniVoiceTTSHandlerArguments
from speech_to_speech.arguments_classes.openai_realtime_stt_arguments import OpenAIRealtimeSTTHandlerArguments
from speech_to_speech.arguments_classes.openai_stt_arguments import OpenAICompatibleSTTHandlerArguments
from speech_to_speech.arguments_classes.openai_tts_arguments import OpenAICompatibleTTSHandlerArguments
from speech_to_speech.arguments_classes.orukeet_stt_arguments import OrukeetSTTHandlerArguments
from speech_to_speech.arguments_classes.paraformer_stt_arguments import ParaformerSTTHandlerArguments
from speech_to_speech.arguments_classes.parakeet_tdt_arguments import (
    ParakeetTDTSTTHandlerArguments,
)
from speech_to_speech.arguments_classes.parakeet_unified_stt_arguments import (
    ParakeetUnifiedSTTHandlerArguments,
)
from speech_to_speech.arguments_classes.phonon_tts_arguments import PhononTTSHandlerArguments
from speech_to_speech.arguments_classes.pocket_tts_arguments import PocketTTSHandlerArguments
from speech_to_speech.arguments_classes.qwen3_asr_stt_arguments import Qwen3ASRSTTHandlerArguments
from speech_to_speech.arguments_classes.qwen3_tts_arguments import Qwen3TTSHandlerArguments
from speech_to_speech.arguments_classes.responses_api_language_model_arguments import (
    ResponsesApiLanguageModelHandlerArguments,
)
from speech_to_speech.arguments_classes.sense_voice_stt_arguments import SenseVoiceSTTHandlerArguments
from speech_to_speech.arguments_classes.supertonic_tts_arguments import SupertonicTTSHandlerArguments
from speech_to_speech.arguments_classes.vllm_realtime_stt_arguments import VLLMRealtimeSTTHandlerArguments
from speech_to_speech.arguments_classes.whisper_stt_arguments import WhisperSTTHandlerArguments
from speech_to_speech.arguments_classes.zerogpu_arguments import (
    ZeroGPULLMArguments,
    ZeroGPUSTTArguments,
    ZeroGPUTTSArguments,
)
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker

BackendKind = Literal["stt", "llm", "tts"]
BackendConfig = dict[str, Any]

logger = logging.getLogger(__name__)


@dataclass
class EmptyBackendArguments:
    """Argument placeholder for a backend with no backend-specific options."""


@dataclass(frozen=True)
class BackendCapabilities:
    """Construction details that affect stage composition, not backend selection."""

    bypasses_transcription_notifier: bool = False
    supports_audio_input: bool = False
    supports_llm_proxy: bool = False
    streams_audio_chunks: bool = False


@dataclass(frozen=True)
class HandlerContext:
    """Pipeline-local state made available to every registered factory."""

    stop_event: Event
    queue_in: Queue[Any]
    queue_out: Queue[Any]
    text_output_queue: Queue[Any]
    should_listen: Event
    cancel_scope: CancelScope
    speculative_turns: SpeculativeTurnTracker
    pipeline_index: int
    sample_rate: int
    enable_live_transcription: bool
    live_transcription_update_interval: float
    detect_llm_output_language: bool = False


HandlerFactory = Callable[[HandlerContext, Mapping[str, Any]], Any]
ConfigNormalizer = Callable[[Any], BackendConfig]


@dataclass(frozen=True)
class BackendSpec:
    """Static construction metadata for one built-in backend."""

    name: str
    kind: BackendKind
    config_type: type[Any]
    create_handler: HandlerFactory
    config_prefix: str | None = None
    normalize_config: ConfigNormalizer | None = None
    required_extra: str | None = None
    capabilities: BackendCapabilities = field(default_factory=BackendCapabilities)

    def normalize(self, config: Any) -> BackendConfig:
        if not isinstance(config, self.config_type):
            raise TypeError(f"Backend {self.name!r} expects {self.config_type.__name__}, got {type(config).__name__}.")
        normalizer = self.normalize_config
        if normalizer is not None:
            return normalizer(config)
        return normalize_dataclass_config(config, self.config_prefix)


@dataclass(frozen=True)
class BackendSelection:
    """A selected registry entry and its normalized configuration."""

    spec: BackendSpec
    config: BackendConfig

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def kind(self) -> BackendKind:
        return self.spec.kind

    def copy_for_pipeline(self) -> BackendSelection:
        return BackendSelection(self.spec, deepcopy(self.config))


def normalize_dataclass_config(config: Any, prefix: str | None = None) -> BackendConfig:
    """Return handler kwargs without mutating the parsed argument dataclass."""

    normalized: BackendConfig = {}
    generation: BackendConfig = {}
    marker = f"{prefix}_" if prefix else None

    for config_field in fields(config):
        name = config_field.name
        value = deepcopy(getattr(config, name))
        if marker and name.startswith(marker):
            name = name[len(marker) :]
        if name == "gen_kwargs" and isinstance(value, Mapping):
            generation.update(value)
        elif name.startswith("gen_"):
            generation[name[len("gen_") :]] = value
        else:
            normalized[name] = value

    normalized["gen_kwargs"] = generation
    return normalized


def _normalize_facebook_mms_config(config: Any) -> BackendConfig:
    normalized = normalize_dataclass_config(config, "facebook_mms")
    normalized["language"] = normalized.pop("tts_language")
    return normalized


def build_backend_registry(kind: BackendKind, specs: Iterable[BackendSpec]) -> dict[str, BackendSpec]:
    """Build an explicit registry and reject ambiguous entries eagerly."""

    registry: dict[str, BackendSpec] = {}
    for spec in specs:
        if spec.kind != kind:
            raise ValueError(f"Backend {spec.name!r} has kind {spec.kind!r}; expected {kind!r}.")
        if spec.name in registry:
            raise ValueError(f"Duplicate {kind} backend name: {spec.name!r}.")
        registry[spec.name] = spec
    return registry


def _optional_dependency_error(selection: BackendSelection, exc: BaseException) -> ImportError | None:
    extra = selection.spec.required_extra
    if extra is None:
        return None
    return ImportError(
        f"Backend {selection.name!r} ({selection.kind}) requires optional dependencies. "
        f'Install them with `pip install "speech-to-speech[{extra}]"`. '
        f"Original import error: {exc}"
    )


def create_backend_handler(selection: BackendSelection, context: HandlerContext) -> Any:
    """Construct a handler and turn lazy dependency failures into actionable errors."""

    try:
        return selection.spec.create_handler(context, selection.config)
    except ImportError as exc:
        dependency_error = _optional_dependency_error(selection, exc)
        if dependency_error is None:
            raise
        raise dependency_error from exc


def _load_handler(module_name: str, class_name: str) -> type[Any]:
    try:
        module = import_module(module_name)
    except RuntimeError as exc:
        # Some optional packages fail at import time with RuntimeError rather
        # than ImportError when a native dependency is unavailable.
        raise ImportError(f"Could not import backend module {module_name!r}: {exc}") from exc
    return getattr(module, class_name)


def _construct(
    target: str, context: HandlerContext, kwargs: dict[str, Any], *, setup_args: tuple[Any, ...] | None = None
) -> Any:
    module, handler = target.rsplit(".", 1)
    handler_class = _load_handler(f"speech_to_speech.{module}", handler)
    return handler_class(
        context.stop_event,
        queue_in=context.queue_in,
        queue_out=context.queue_out,
        setup_kwargs=kwargs,
        **({"setup_args": setup_args} if setup_args is not None else {}),
    )


def _batch_stt(
    name: str,
    config: type[Any],
    target: str,
    prefix: str,
    extra: str | None = None,
    *,
    live: bool = False,
    detect_language: bool = False,
) -> BackendSpec:
    def create(context: HandlerContext, options: Mapping[str, Any]) -> Any:
        kwargs = dict(options)
        if live:
            kwargs.update(
                enable_live_transcription=context.enable_live_transcription,
                live_transcription_update_interval=context.live_transcription_update_interval,
            )
        if detect_language:
            kwargs["detect_language_from_text"] = True
        instance = _construct(f"STT.{target}", context, kwargs, setup_args=None if live else ())
        instance.speculative_turns = context.speculative_turns
        return instance

    return BackendSpec(name, "stt", config, create, config_prefix=prefix, required_extra=extra)


def _nemo_stt(name: str, config: type[Any], prefix: str, *, detect_language: bool = False) -> BackendSpec:
    return _batch_stt(
        name, config, "nemo_asr_handler.NemoASRSTTHandler", prefix, "nemo", detect_language=detect_language
    )


def _streaming_stt(name: str, config: type[Any], target: str, prefix: str) -> BackendSpec:
    def create(context: HandlerContext, options: Mapping[str, Any]) -> Any:
        kwargs = dict(options)
        kwargs.pop("gen_kwargs", None)
        kwargs.update(speculative_turns=context.speculative_turns, pipeline_index=context.pipeline_index)
        return _construct(f"STT.{target}", context, kwargs)

    return BackendSpec(name, "stt", config, create, prefix, capabilities=BackendCapabilities(streams_audio_chunks=True))


def _create_audio_input(context: HandlerContext, _config: Mapping[str, Any]) -> Any:
    return _construct(
        "LLM.audio_input_notifier.AudioInputNotifier",
        context,
        {
            "sample_rate": context.sample_rate,
            "speculative_turns": context.speculative_turns,
            "text_output_queue": context.text_output_queue,
        },
    )


def _local_tts(
    name: str,
    config: type[Any],
    target: str,
    prefix: str | None,
    extra: str | None = None,
    *,
    normalize: ConfigNormalizer | None = None,
    assistant_language: bool = False,
) -> BackendSpec:
    def create(context: HandlerContext, options: Mapping[str, Any]) -> Any:
        kwargs = dict(options, cancel_scope=context.cancel_scope, speculative_turns=context.speculative_turns)
        if assistant_language:
            kwargs["detect_llm_output_language"] = context.detect_llm_output_language
        return _construct(f"TTS.{target}", context, kwargs, setup_args=(context.should_listen,))

    return BackendSpec(
        name, "tts", config, create, config_prefix=prefix, normalize_config=normalize, required_extra=extra
    )


def _llm(
    name: str,
    config: type[Any],
    target: str,
    prefix: str,
    extra: str | None = None,
    *,
    local: bool = False,
    proxy: bool = False,
    audio: bool = False,
) -> BackendSpec:
    def create(context: HandlerContext, options: Mapping[str, Any]) -> Any:
        kwargs = dict(options, cancel_scope=context.cancel_scope, speculative_turns=context.speculative_turns)
        module, handler = target.rsplit(".", 1)
        if local:
            if kwargs.pop("is_vlm", False):
                handler = "VisionLanguageModelHandler"
            if name == "mlx-lm":
                kwargs["backend"] = "mlx"
        return _construct(f"LLM.{module}.{handler}", context, kwargs, setup_args=None if local else ())

    return BackendSpec(
        name,
        "llm",
        config,
        create,
        prefix,
        required_extra=extra,
        capabilities=BackendCapabilities(supports_llm_proxy=proxy, supports_audio_input=audio),
    )


STT_BACKENDS = build_backend_registry(
    "stt",
    [
        _batch_stt("zerogpu", ZeroGPUSTTArguments, "zerogpu_handler.ZeroGPUSTTHandler", "zerogpu_stt", extra="zerogpu"),
        BackendSpec(
            "none",
            "stt",
            EmptyBackendArguments,
            _create_audio_input,
            capabilities=BackendCapabilities(bypasses_transcription_notifier=True),
        ),
        _batch_stt("whisper", WhisperSTTHandlerArguments, "whisper_stt_handler.WhisperSTTHandler", "stt"),
        _batch_stt(
            "whisper-mlx",
            WhisperSTTHandlerArguments,
            "lightning_whisper_mlx_handler.LightningWhisperSTTHandler",
            "stt",
            extra="whisper-mlx",
        ),
        _batch_stt(
            "mlx-audio-whisper",
            MLXAudioWhisperSTTHandlerArguments,
            "mlx_audio_whisper_handler.MLXAudioWhisperSTTHandler",
            "mlx_audio_whisper",
        ),
        _batch_stt(
            "faster-whisper",
            FasterWhisperSTTHandlerArguments,
            "faster_whisper_handler.FasterWhisperSTTHandler",
            "faster_whisper_stt",
            extra="faster-whisper",
        ),
        _batch_stt(
            "parakeet-tdt",
            ParakeetTDTSTTHandlerArguments,
            "parakeet_tdt_handler.ParakeetTDTSTTHandler",
            "parakeet_tdt",
            live=True,
        ),
        _nemo_stt("parakeet-unified", ParakeetUnifiedSTTHandlerArguments, "parakeet_unified"),
        _nemo_stt("nemotron-streaming", NemotronStreamingSTTHandlerArguments, "nemotron_streaming"),
        _nemo_stt("orukeet", OrukeetSTTHandlerArguments, "orukeet", detect_language=True),
        _batch_stt(
            "paraformer",
            ParaformerSTTHandlerArguments,
            "paraformer_handler.ParaformerSTTHandler",
            "paraformer_stt",
            extra="paraformer",
        ),
        _batch_stt(
            "sense-voice",
            SenseVoiceSTTHandlerArguments,
            "sense_voice_handler.SenseVoiceSTTHandler",
            "sense_voice_stt",
            extra="sensevoice",
        ),
        _batch_stt("qwen3-asr", Qwen3ASRSTTHandlerArguments, "qwen3_asr_handler.Qwen3ASRSTTHandler", "qwen3_asr"),
        _batch_stt(
            "openai",
            OpenAICompatibleSTTHandlerArguments,
            "openai_compatible_handler.OpenAICompatibleSTTHandler",
            "openai_stt",
        ),
        _streaming_stt(
            "openai-realtime",
            OpenAIRealtimeSTTHandlerArguments,
            "streaming_handler.OpenAIRealtimeSTTHandler",
            "openai_realtime_stt",
        ),
        _streaming_stt(
            "vllm-realtime",
            VLLMRealtimeSTTHandlerArguments,
            "streaming_handler.VLLMRealtimeSTTHandler",
            "vllm_realtime_stt",
        ),
    ],
)

LLM_BACKENDS = build_backend_registry(
    "llm",
    [
        _llm("zerogpu", ZeroGPULLMArguments, "zerogpu_handler.ZeroGPULLMHandler", "zerogpu_llm", "zerogpu"),
        _llm("transformers", LanguageModelHandlerArguments, "language_model.LanguageModelHandler", "llm", local=True),
        _llm(
            "mlx-lm",
            MLXLanguageModelHandlerArguments,
            "language_model.LanguageModelHandler",
            "llm",
            "mlx-lm",
            local=True,
        ),
        _llm(
            "responses-api",
            ResponsesApiLanguageModelHandlerArguments,
            "responses_api_language_model.ResponsesApiModelHandler",
            "responses_api",
            proxy=True,
        ),
        _llm(
            "chat-completions",
            ChatCompletionsLanguageModelHandlerArguments,
            "chat_completions_language_model.ChatCompletionsApiModelHandler",
            "responses_api",
            proxy=True,
            audio=True,
        ),
    ],
)

TTS_BACKENDS = build_backend_registry(
    "tts",
    [
        _local_tts(
            "zerogpu",
            ZeroGPUTTSArguments,
            "zerogpu_handler.ZeroGPUTTSHandler",
            "zerogpu_tts",
            assistant_language=True,
            extra="zerogpu",
        ),
        _local_tts("chatTTS", ChatTTSHandlerArguments, "chatTTS_handler.ChatTTSHandler", "chat_tts", extra="chattts"),
        _local_tts(
            "facebookMMS",
            FacebookMMSTTSHandlerArguments,
            "facebookmms_handler.FacebookMMSTTSHandler",
            None,
            normalize=_normalize_facebook_mms_config,
        ),
        _local_tts(
            "omnivoice",
            OmniVoiceTTSHandlerArguments,
            "omnivoice_handler.OmniVoiceTTSHandler",
            "omnivoice",
            extra="omnivoice",
        ),
        _local_tts(
            "pocket", PocketTTSHandlerArguments, "pocket_tts_handler.PocketTTSHandler", "pocket_tts", extra="pocket"
        ),
        _local_tts(
            "phonon", PhononTTSHandlerArguments, "phonon_tts_handler.PhononTTSHandler", "phonon_tts", extra="phonon"
        ),
        _local_tts("kokoro", KokoroTTSHandlerArguments, "kokoro_handler.KokoroTTSHandler", "kokoro", extra="kokoro"),
        _local_tts(
            "kitten", KittenTTSHandlerArguments, "kitten_tts_handler.KittenTTSHandler", "kitten", extra="kitten"
        ),
        _local_tts(
            "qwen3", Qwen3TTSHandlerArguments, "qwen3_tts_handler.Qwen3TTSHandler", "qwen3_tts", assistant_language=True
        ),
        _local_tts(
            "openai",
            OpenAICompatibleTTSHandlerArguments,
            "openai_compatible_handler.OpenAICompatibleTTSHandler",
            "openai_tts",
            assistant_language=True,
        ),
        _local_tts("drama3", Drama3TTSHandlerArguments, "drama3_handler.Drama3TTSHandler", "drama3"),
        _local_tts("irodori", IrodoriTTSHandlerArguments, "irodori_tts_handler.IrodoriTTSHandler", "irodori"),
        _local_tts("minimax", MiniMaxTTSHandlerArguments, "minimax_tts_handler.MiniMaxTTSHandler", "minimax_tts"),
        _local_tts(
            "supertonic",
            SupertonicTTSHandlerArguments,
            "supertonic_tts_handler.SupertonicTTSHandler",
            "supertonic_tts",
            extra="supertonic",
        ),
    ],
)
