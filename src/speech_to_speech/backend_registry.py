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
from speech_to_speech.arguments_classes.nvidia_nim_tts_arguments import NvidiaNimTTSHandlerArguments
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
from speech_to_speech.arguments_classes.tinyasr_arguments import TinyASRSTTHandlerArguments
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
    target: str,
    context: HandlerContext,
    setup_kwargs: dict[str, Any],
    setup_args: tuple[Any, ...] = (),
) -> Any:
    """Load ``speech_to_speech.<module>.<Class>`` and build it on the pipeline's queues."""
    module, class_name = target.rsplit(".", 1)
    handler_class = _load_handler(f"speech_to_speech.{module}", class_name)
    return handler_class(
        context.stop_event,
        queue_in=context.queue_in,
        queue_out=context.queue_out,
        setup_args=setup_args,
        setup_kwargs=setup_kwargs,
    )


def _batch_stt(
    name: str,
    config_type: type[Any],
    handler: str,
    *,
    config_prefix: str,
    required_extra: str | None = None,
    live_transcription: bool = False,
    detect_language_from_text: bool = False,
) -> BackendSpec:
    def create(context: HandlerContext, config: Mapping[str, Any]) -> Any:
        setup_kwargs = dict(config)
        if live_transcription:
            setup_kwargs["enable_live_transcription"] = context.enable_live_transcription
        if detect_language_from_text:
            setup_kwargs["detect_language_from_text"] = True
        stt = _construct(f"STT.{handler}", context, setup_kwargs)
        stt.speculative_turns = context.speculative_turns
        return stt

    return BackendSpec(name, "stt", config_type, create, config_prefix=config_prefix, required_extra=required_extra)


def _streaming_stt(name: str, config_type: type[Any], handler: str, *, config_prefix: str) -> BackendSpec:
    def create(context: HandlerContext, config: Mapping[str, Any]) -> Any:
        setup_kwargs = dict(config)
        setup_kwargs.pop("gen_kwargs", None)
        setup_kwargs.update(speculative_turns=context.speculative_turns, pipeline_index=context.pipeline_index)
        return _construct(f"STT.{handler}", context, setup_kwargs)

    return BackendSpec(
        name,
        "stt",
        config_type,
        create,
        config_prefix=config_prefix,
        capabilities=BackendCapabilities(streams_audio_chunks=True),
    )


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


def _local_llm(
    name: str,
    config_type: type[Any],
    *,
    config_prefix: str,
    required_extra: str | None = None,
    backend: str | None = None,
) -> BackendSpec:
    def create(context: HandlerContext, config: Mapping[str, Any]) -> Any:
        setup_kwargs = dict(config, cancel_scope=context.cancel_scope, speculative_turns=context.speculative_turns)
        is_vlm = setup_kwargs.pop("is_vlm", False)
        if backend is not None:
            setup_kwargs["backend"] = backend
        handler = "VisionLanguageModelHandler" if is_vlm else "LanguageModelHandler"
        return _construct(f"LLM.language_model.{handler}", context, setup_kwargs)

    return BackendSpec(name, "llm", config_type, create, config_prefix=config_prefix, required_extra=required_extra)


def _remote_llm(
    name: str,
    config_type: type[Any],
    handler: str,
    *,
    config_prefix: str,
    required_extra: str | None = None,
    supports_llm_proxy: bool = False,
    supports_audio_input: bool = False,
) -> BackendSpec:
    def create(context: HandlerContext, config: Mapping[str, Any]) -> Any:
        setup_kwargs = dict(config, cancel_scope=context.cancel_scope, speculative_turns=context.speculative_turns)
        return _construct(f"LLM.{handler}", context, setup_kwargs)

    return BackendSpec(
        name,
        "llm",
        config_type,
        create,
        config_prefix=config_prefix,
        required_extra=required_extra,
        capabilities=BackendCapabilities(
            supports_llm_proxy=supports_llm_proxy,
            supports_audio_input=supports_audio_input,
        ),
    )


def _tts(
    name: str,
    config_type: type[Any],
    handler: str,
    *,
    config_prefix: str | None = None,
    required_extra: str | None = None,
    normalize_config: ConfigNormalizer | None = None,
    detect_llm_output_language: bool = False,
) -> BackendSpec:
    def create(context: HandlerContext, config: Mapping[str, Any]) -> Any:
        setup_kwargs = dict(config, cancel_scope=context.cancel_scope, speculative_turns=context.speculative_turns)
        if detect_llm_output_language:
            setup_kwargs["detect_llm_output_language"] = context.detect_llm_output_language
        return _construct(f"TTS.{handler}", context, setup_kwargs, setup_args=(context.should_listen,))

    return BackendSpec(
        name,
        "tts",
        config_type,
        create,
        config_prefix=config_prefix,
        normalize_config=normalize_config,
        required_extra=required_extra,
    )


STT_BACKENDS = build_backend_registry(
    "stt",
    [
        _batch_stt(
            "zerogpu",
            ZeroGPUSTTArguments,
            "zerogpu_handler.ZeroGPUSTTHandler",
            config_prefix="zerogpu_stt",
            required_extra="zerogpu",
        ),
        BackendSpec(
            "none",
            "stt",
            EmptyBackendArguments,
            _create_audio_input,
            capabilities=BackendCapabilities(bypasses_transcription_notifier=True),
        ),
        _batch_stt("whisper", WhisperSTTHandlerArguments, "whisper_stt_handler.WhisperSTTHandler", config_prefix="stt"),
        _batch_stt(
            "whisper-mlx",
            WhisperSTTHandlerArguments,
            "lightning_whisper_mlx_handler.LightningWhisperSTTHandler",
            config_prefix="stt",
            required_extra="whisper-mlx",
        ),
        _batch_stt(
            "mlx-audio-whisper",
            MLXAudioWhisperSTTHandlerArguments,
            "mlx_audio_whisper_handler.MLXAudioWhisperSTTHandler",
            config_prefix="mlx_audio_whisper",
        ),
        _batch_stt(
            "faster-whisper",
            FasterWhisperSTTHandlerArguments,
            "faster_whisper_handler.FasterWhisperSTTHandler",
            config_prefix="faster_whisper_stt",
            required_extra="faster-whisper",
        ),
        _batch_stt(
            "parakeet-tdt",
            ParakeetTDTSTTHandlerArguments,
            "parakeet_tdt_handler.ParakeetTDTSTTHandler",
            config_prefix="parakeet_tdt",
            live_transcription=True,
        ),
        _batch_stt(
            "parakeet-unified",
            ParakeetUnifiedSTTHandlerArguments,
            "nemo_asr_handler.NemoASRSTTHandler",
            config_prefix="parakeet_unified",
            required_extra="nemo",
        ),
        _batch_stt(
            "nemotron-streaming",
            NemotronStreamingSTTHandlerArguments,
            "nemo_asr_handler.NemoASRSTTHandler",
            config_prefix="nemotron_streaming",
            required_extra="nemo",
        ),
        _batch_stt(
            "orukeet",
            OrukeetSTTHandlerArguments,
            "nemo_asr_handler.NemoASRSTTHandler",
            config_prefix="orukeet",
            required_extra="nemo",
            detect_language_from_text=True,
        ),
        _batch_stt(
            "paraformer",
            ParaformerSTTHandlerArguments,
            "paraformer_handler.ParaformerSTTHandler",
            config_prefix="paraformer_stt",
            required_extra="paraformer",
        ),
        _batch_stt(
            "sense-voice",
            SenseVoiceSTTHandlerArguments,
            "sense_voice_handler.SenseVoiceSTTHandler",
            config_prefix="sense_voice_stt",
            required_extra="sensevoice",
        ),
        _batch_stt(
            "tinyasr",
            TinyASRSTTHandlerArguments,
            "tinyasr_handler.TinyASRSTTHandler",
            config_prefix="tinyasr",
        ),
        _batch_stt(
            "qwen3-asr", Qwen3ASRSTTHandlerArguments, "qwen3_asr_handler.Qwen3ASRSTTHandler", config_prefix="qwen3_asr"
        ),
        _batch_stt(
            "openai",
            OpenAICompatibleSTTHandlerArguments,
            "openai_compatible_handler.OpenAICompatibleSTTHandler",
            config_prefix="openai_stt",
        ),
        _streaming_stt(
            "openai-realtime",
            OpenAIRealtimeSTTHandlerArguments,
            "streaming_handler.OpenAIRealtimeSTTHandler",
            config_prefix="openai_realtime_stt",
        ),
        _streaming_stt(
            "vllm-realtime",
            VLLMRealtimeSTTHandlerArguments,
            "streaming_handler.VLLMRealtimeSTTHandler",
            config_prefix="vllm_realtime_stt",
        ),
    ],
)

LLM_BACKENDS = build_backend_registry(
    "llm",
    [
        _remote_llm(
            "zerogpu",
            ZeroGPULLMArguments,
            "zerogpu_handler.ZeroGPULLMHandler",
            config_prefix="zerogpu_llm",
            required_extra="zerogpu",
        ),
        _local_llm("transformers", LanguageModelHandlerArguments, config_prefix="llm"),
        _local_llm(
            "mlx-lm",
            MLXLanguageModelHandlerArguments,
            config_prefix="llm",
            required_extra="mlx-lm",
            backend="mlx",
        ),
        _remote_llm(
            "responses-api",
            ResponsesApiLanguageModelHandlerArguments,
            "responses_api_language_model.ResponsesApiModelHandler",
            config_prefix="responses_api",
            supports_llm_proxy=True,
        ),
        _remote_llm(
            "chat-completions",
            ChatCompletionsLanguageModelHandlerArguments,
            "chat_completions_language_model.ChatCompletionsApiModelHandler",
            config_prefix="responses_api",
            supports_llm_proxy=True,
            supports_audio_input=True,
        ),
    ],
)

TTS_BACKENDS = build_backend_registry(
    "tts",
    [
        _tts(
            "zerogpu",
            ZeroGPUTTSArguments,
            "zerogpu_handler.ZeroGPUTTSHandler",
            config_prefix="zerogpu_tts",
            required_extra="zerogpu",
            detect_llm_output_language=True,
        ),
        _tts(
            "chatTTS",
            ChatTTSHandlerArguments,
            "chatTTS_handler.ChatTTSHandler",
            config_prefix="chat_tts",
            required_extra="chattts",
        ),
        _tts(
            "facebookMMS",
            FacebookMMSTTSHandlerArguments,
            "facebookmms_handler.FacebookMMSTTSHandler",
            normalize_config=_normalize_facebook_mms_config,
        ),
        _tts(
            "omnivoice",
            OmniVoiceTTSHandlerArguments,
            "omnivoice_handler.OmniVoiceTTSHandler",
            config_prefix="omnivoice",
            required_extra="omnivoice",
        ),
        _tts(
            "pocket",
            PocketTTSHandlerArguments,
            "pocket_tts_handler.PocketTTSHandler",
            config_prefix="pocket_tts",
            required_extra="pocket",
        ),
        _tts(
            "phonon",
            PhononTTSHandlerArguments,
            "phonon_tts_handler.PhononTTSHandler",
            config_prefix="phonon_tts",
            required_extra="phonon",
        ),
        _tts(
            "kokoro",
            KokoroTTSHandlerArguments,
            "kokoro_handler.KokoroTTSHandler",
            config_prefix="kokoro",
            required_extra="kokoro",
        ),
        _tts(
            "kitten",
            KittenTTSHandlerArguments,
            "kitten_tts_handler.KittenTTSHandler",
            config_prefix="kitten",
            required_extra="kitten",
        ),
        _tts(
            "qwen3",
            Qwen3TTSHandlerArguments,
            "qwen3_tts_handler.Qwen3TTSHandler",
            config_prefix="qwen3_tts",
            detect_llm_output_language=True,
        ),
        _tts(
            "openai",
            OpenAICompatibleTTSHandlerArguments,
            "openai_compatible_handler.OpenAICompatibleTTSHandler",
            config_prefix="openai_tts",
            detect_llm_output_language=True,
        ),
        _tts("drama3", Drama3TTSHandlerArguments, "drama3_handler.Drama3TTSHandler", config_prefix="drama3"),
        _tts("irodori", IrodoriTTSHandlerArguments, "irodori_tts_handler.IrodoriTTSHandler", config_prefix="irodori"),
        _tts(
            "minimax", MiniMaxTTSHandlerArguments, "minimax_tts_handler.MiniMaxTTSHandler", config_prefix="minimax_tts"
        ),
        _tts(
            "nvidia_nim",
            NvidiaNimTTSHandlerArguments,
            "nvidia_nim_tts_handler.NvidiaNimTTSHandler",
            config_prefix="nvidia_nim_tts",
        ),
        _tts(
            "supertonic",
            SupertonicTTSHandlerArguments,
            "supertonic_tts_handler.SupertonicTTSHandler",
            config_prefix="supertonic_tts",
            required_extra="supertonic",
        ),
    ],
)
