import argparse
import json
import logging
import os
import signal
import sys
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from pathlib import Path
from queue import Queue
from sys import modules, platform
from threading import Event
from types import FrameType
from typing import Any, Literal, Optional, Sequence

import nltk
import torch
from transformers import HfArgumentParser

from speech_to_speech.api.openai_realtime.pipeline_unit import NotifyingQueue, OutputSignal, PipelineUnit
from speech_to_speech.arguments_classes.language_model_arguments import MLX_DEFAULT_LM_MODEL
from speech_to_speech.arguments_classes.local_audio_arguments import LocalAudioArguments
from speech_to_speech.arguments_classes.module_arguments import ModuleArguments
from speech_to_speech.arguments_classes.realtime_server_arguments import (
    UDS_WITH_HOST_OR_PORT,
    LocalRealtimeServerArguments,
    RealtimeServerArguments,
)
from speech_to_speech.arguments_classes.vad_arguments import VADHandlerArguments
from speech_to_speech.backend_registry import (
    LLM_BACKENDS,
    STT_BACKENDS,
    TTS_BACKENDS,
    BackendSelection,
    BackendSpec,
    HandlerContext,
    create_backend_handler,
)
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.console import console, model_startup_output
from speech_to_speech.pipeline.queue_types import (
    AudioInItem,
    AudioOutItem,
    LMOutItem,
    STTOutItem,
    TextEventItem,
    TextPromptItem,
    TTSInItem,
    VADOutItem,
)
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.pipeline.transcript_logging import (
    set_log_transcripts,
    warn_if_log_transcripts_enabled,
)
from speech_to_speech.pipeline.turn_latency import TurnLatencyStore
from speech_to_speech.speech_languages import (
    SpeechLanguageCapabilities,
    backend_language_capabilities,
    normalize_language,
)
from speech_to_speech.STT.transcription_notifier import TranscriptionNotifier
from speech_to_speech.tts_level_settings import TTS_LEVEL_RANGES, level_error
from speech_to_speech.utils.thread_manager import ThreadManager
from speech_to_speech.utils.utils import resolve_device
from speech_to_speech.VAD.vad_handler import VADHandler

# Ensure that the necessary NLTK resources are available
try:
    nltk.data.find("tokenizers/punkt_tab")
except (LookupError, OSError):
    nltk.download("punkt_tab")
try:
    nltk.data.find("taggers/averaged_perceptron_tagger_eng")
except (LookupError, OSError):
    nltk.download("averaged_perceptron_tagger_eng")

# caching allows ~50% compilation time reduction
# see https://docs.google.com/document/d/1y5CRfMLdwEoF1nTk9q8qEu1mgMUuUtvhklPKJ2emLU8/edit#heading=h.o2asbxsrp1ma
CURRENT_DIR = Path(__file__).resolve().parent
os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(CURRENT_DIR, "tmp")

logger = logging.getLogger(__name__)
logging.getLogger("numba").setLevel(logging.WARNING)  # quiet down numba logs

OPENAI_TTS_PLAYBACK_BUFFER_MS = 196.0


def _mac_preset_defaults(llm_backend: str) -> dict[str, Any]:
    """Return macOS parser defaults, leaving explicit arguments free to override them."""

    defaults: dict[str, Any] = {
        "stt": "parakeet-tdt",
        "llm_backend": "mlx-lm",
        "tts": "qwen3",
        "stt_device": "mps",
        "diarization_device": "mps",
        "paraformer_stt_device": "mps",
        "facebook_mms_device": "mps",
        "qwen3_tts_device": "mps",
    }
    if llm_backend not in {"responses-api", "chat-completions"}:
        defaults["llm_device"] = "mps"
        if llm_backend == "mlx-lm":
            defaults["model_name"] = MLX_DEFAULT_LM_MODEL
    return defaults


@dataclass
class ParsedArguments:
    module_kwargs: ModuleArguments
    realtime_server_kwargs: RealtimeServerArguments
    local_audio_kwargs: LocalAudioArguments
    vad_handler_kwargs: VADHandlerArguments
    stt_backend: BackendSelection
    llm_backend: BackendSelection
    tts_backend: BackendSelection


def build_llm_proxy_config(
    module_kwargs: ModuleArguments,
    llm_backend: BackendSelection,
) -> Any:
    """Build proxy settings from the selected LLM's normalized configuration."""
    from speech_to_speech.api.openai_realtime.llm_proxy import LLMProxyConfig

    if not llm_backend.spec.capabilities.supports_llm_proxy:
        supported = ", ".join(name for name, spec in LLM_BACKENDS.items() if spec.capabilities.supports_llm_proxy)
        raise ValueError(
            f"The LLM proxy requires a backend with proxy support; choose one of: {supported}. "
            f"Got {llm_backend.name!r}."
        )
    config = llm_backend.config
    return LLMProxyConfig(
        enabled=module_kwargs.enable_llm_proxy,
        llm_backend=module_kwargs.llm_backend,
        upstream_base_url=config["base_url"],
        upstream_api_key=config["api_key"],
        upstream_uds=config["uds"],
        model_name=config["model_name"],
        connect_timeout_s=module_kwargs.llm_proxy_connect_timeout_s,
    )


def _explicit_cli_options(parser: argparse.ArgumentParser, args: list[str], names: set[str]) -> set[str]:
    """Which of the destinations *names* the command line sets, even to their default value.

    argparse fills in a default only for an attribute the namespace lacks, so a
    sentinel left in place means the option was not given.
    """
    unset = object()
    namespace, _ = parser.parse_known_args(args, namespace=argparse.Namespace(**dict.fromkeys(names, unset)))
    return {name for name in names if getattr(namespace, name) is not unset}


def _parse_selected_cli_configs(
    parser: HfArgumentParser,
    pipeline_args: list[str],
    selected_specs: Sequence[BackendSpec],
) -> tuple[Any, ...]:
    """Parse selected configs while accepting legacy options for inactive backends."""

    *parsed, remaining = parser.parse_args_into_dataclasses(
        args=pipeline_args,
        return_remaining_strings=True,
    )
    if not remaining:
        return tuple(parsed)

    selected_types = {spec.config_type for spec in selected_specs}
    inactive_types: list[type[Any]] = []
    for registry in (STT_BACKENDS, LLM_BACKENDS, TTS_BACKENDS):
        for spec in registry.values():
            if spec.config_type not in selected_types and spec.config_type not in inactive_types:
                inactive_types.append(spec.config_type)

    compatibility_parser = HfArgumentParser(
        tuple(inactive_types),  # type: ignore[arg-type]
        add_help=False,
        allow_abbrev=False,
        conflict_handler="resolve",
    )
    known_options = compatibility_parser._option_string_actions
    _, unknown = compatibility_parser.parse_known_args(remaining)
    if unknown:
        raise ValueError(f"Some specified arguments are not used by the HfArgumentParser: {unknown}")

    ignored_options = sorted({token.split("=", 1)[0] for token in remaining if token.split("=", 1)[0] in known_options})
    logger.warning(
        "Ignoring options for inactive backends: %s",
        ", ".join(ignored_options),
    )
    return tuple(parsed)


def parse_arguments(
    argv: Sequence[str] | None = None,
    *,
    command: Literal["serve", "local"] = "serve",
) -> ParsedArguments:
    module_defaults = ModuleArguments()
    assert module_defaults.stt is not None
    assert module_defaults.llm_backend is not None
    assert module_defaults.tts is not None

    pipeline_args = list(sys.argv[1:] if argv is None else argv)
    _is_json = len(pipeline_args) == 1 and pipeline_args[0].endswith(".json")
    pipeline_json: dict[str, Any] | None = None
    if _is_json:
        with open(pipeline_args[0]) as _f:
            pipeline_json = json.load(_f)
        _mac_preset_enabled = bool(pipeline_json.get("mac_optimal_settings", False))
        _llm_name = pipeline_json.get("llm_backend") or (
            "mlx-lm" if _mac_preset_enabled else module_defaults.llm_backend
        )
        if _mac_preset_enabled:
            pipeline_json = {**_mac_preset_defaults(_llm_name), **pipeline_json}
        _stt_name = pipeline_json.get("stt") or module_defaults.stt
        _tts_name = pipeline_json.get("tts") or module_defaults.tts
    else:
        _pre = argparse.ArgumentParser(prog=f"speech-to-speech {command}", add_help=False)
        _pre.add_argument("--mac-optimal-settings", action="store_true")
        _pre.add_argument("--stt", choices=tuple(STT_BACKENDS))
        _pre.add_argument("--llm_backend", "--llm-backend", choices=tuple(LLM_BACKENDS))
        _pre.add_argument("--tts", choices=tuple(TTS_BACKENDS))
        _pre_args = _pre.parse_known_args(pipeline_args)[0]
        _mac_preset_enabled = _pre_args.mac_optimal_settings
        _stt_name = _pre_args.stt or module_defaults.stt
        _llm_name = _pre_args.llm_backend or ("mlx-lm" if _mac_preset_enabled else module_defaults.llm_backend)
        _tts_name = _pre_args.tts or module_defaults.tts

    selected_specs = []
    for registry, name in (
        (STT_BACKENDS, _stt_name),
        (LLM_BACKENDS, _llm_name),
        (TTS_BACKENDS, _tts_name),
    ):
        try:
            selected_specs.append(registry[name])
        except KeyError as exc:
            choices = ", ".join(registry)
            raise ValueError(f"Unsupported backend {name!r}; choose one of: {choices}.") from exc

    logger.debug(
        "Backend pre-parse: stt=%s, llm=%s, tts=%s",
        _stt_name,
        _llm_name,
        _tts_name,
    )

    server_arguments_class = RealtimeServerArguments if command == "serve" else LocalRealtimeServerArguments
    argument_classes: list[type[Any]] = [
        ModuleArguments,
        server_arguments_class,
    ]
    if command == "local":
        argument_classes.append(LocalAudioArguments)
    argument_classes.extend(
        [
            VADHandlerArguments,
            *(spec.config_type for spec in selected_specs),
        ]
    )
    parser = HfArgumentParser(tuple(argument_classes), prog=f"speech-to-speech {command}")  # type: ignore[arg-type]
    mac_action = parser._option_string_actions.pop("--mac_optimal_settings")
    mac_action.option_strings = [option for option in mac_action.option_strings if option != "--mac_optimal_settings"]
    if _mac_preset_enabled:
        parser.set_defaults(**_mac_preset_defaults(_llm_name))

    if _is_json:
        assert pipeline_json is not None
        parsed = parser.parse_dict(pipeline_json, allow_extra_keys=True)
    else:
        parsed = _parse_selected_cli_configs(parser, pipeline_args, selected_specs)

    # Build a {type: instance} lookup so field assignment is order-independent.
    by_type: dict[type, Any] = {type(obj): obj for obj in parsed}
    if by_type[server_arguments_class].uds is not None:
        if _is_json:
            assert pipeline_json is not None
            explicit = {"host", "port"} & pipeline_json.keys()
        else:
            explicit = _explicit_cli_options(parser, pipeline_args, {"host", "port"})
        if explicit:
            raise ValueError(UDS_WITH_HOST_OR_PORT)
    logger.debug("Parsed %d argument classes: %s", len(by_type), [t.__name__ for t in by_type])
    if command == "serve":
        realtime_server_kwargs = by_type[RealtimeServerArguments]
    else:
        realtime_server_kwargs = RealtimeServerArguments(
            host="127.0.0.1",
            port=by_type[LocalRealtimeServerArguments].port,
            uds=by_type[LocalRealtimeServerArguments].uds,
        )

    module_kwargs = by_type[ModuleArguments]
    if module_kwargs.diarization and module_kwargs.diarization_model_name is None:
        module_kwargs.diarization_model_name = "nvidia/Nemotron-3-Diarization"
    module_kwargs.stt = _stt_name
    module_kwargs.llm_backend = _llm_name
    module_kwargs.tts = _tts_name
    args = ParsedArguments(
        module_kwargs=module_kwargs,
        realtime_server_kwargs=realtime_server_kwargs,
        local_audio_kwargs=by_type.get(LocalAudioArguments, LocalAudioArguments()),
        vad_handler_kwargs=by_type[VADHandlerArguments],
        stt_backend=BackendSelection(
            selected_specs[0], selected_specs[0].normalize(by_type[selected_specs[0].config_type])
        ),
        llm_backend=BackendSelection(
            selected_specs[1], selected_specs[1].normalize(by_type[selected_specs[1].config_type])
        ),
        tts_backend=BackendSelection(
            selected_specs[2], selected_specs[2].normalize(by_type[selected_specs[2].config_type])
        ),
    )
    return args


def setup_logger(log_level: str) -> None:
    global logger
    from speech_to_speech.pipeline.log_context import PipelineLogFilter

    logging.basicConfig(
        level=log_level.upper(),
        format="%(asctime)s - %(pipeline_prefix)s%(name)s - %(levelname)s - %(message)s",
    )
    # Attach the filter to every existing handler so each LogRecord gets a
    # `pipeline_prefix` attribute (matching the format string above).
    pipeline_filter = PipelineLogFilter()
    for h in logging.getLogger().handlers:
        h.addFilter(pipeline_filter)

    logger = logging.getLogger(__name__)

    # torch compile logs
    if log_level == "debug":
        torch._logging.set_logs(graph_breaks=True, recompiles=True, cudagraphs=True)


def check_mac_settings(module_kwargs: ModuleArguments) -> None:
    if platform == "darwin":
        if module_kwargs.device == "cuda":
            raise ValueError("Cannot use CUDA on macOS. Please set the device to 'cpu' or 'mps'.")
        if module_kwargs.llm_backend != "mlx-lm":
            logger.warning(
                "For macOS users, it is recommended to use mlx-lm. You can activate it by passing --llm_backend mlx-lm."
            )
        if module_kwargs.tts not in ("pocket", "phonon", "kokoro", "omnivoice", "irodori", "qwen3"):
            logger.warning(
                "For macOS users, it is recommended to use qwen3 for TTS "
                "(pocket, phonon, kokoro, omnivoice, and irodori are also valid options)."
            )


def validate_torch_num_threads(value: Any) -> None:
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError(f"--torch_num_threads must be a positive integer; got {value!r}.")


def apply_torch_num_threads(module_kwargs: ModuleArguments) -> None:
    """Apply an explicit --torch_num_threads; with it unset, leave PyTorch's thread count alone."""
    if module_kwargs.torch_num_threads is not None:
        torch.set_num_threads(module_kwargs.torch_num_threads)


def prepare_module_args(module_kwargs: ModuleArguments, llm_backend: BackendSelection) -> None:
    validate_torch_num_threads(module_kwargs.torch_num_threads)
    for key in TTS_LEVEL_RANGES:
        if error := level_error(key, getattr(module_kwargs, key)):
            raise ValueError(f"--{error}")
    for kind in ("stt", "tts"):
        declared = getattr(module_kwargs, f"{kind}_supported_languages")
        if declared is not None:
            normalized = SpeechLanguageCapabilities(languages=frozenset(declared)).languages
            setattr(module_kwargs, f"{kind}_supported_languages", sorted(normalized or ()))
    if module_kwargs.diarization_model_name and module_kwargs.stt == "none":
        raise ValueError("Speaker-aware conversation requires an STT backend; --stt none does not produce transcripts.")
    if module_kwargs.diarization_model_name and not 0 < module_kwargs.diarization_threshold < 1:
        raise ValueError("--diarization_threshold must be between 0 and 1.")
    if module_kwargs.min_interruption_words < 0:
        raise ValueError("--min_interruption_words must not be negative.")
    if module_kwargs.false_interruption_timeout_ms <= 0:
        raise ValueError("--false_interruption_timeout_ms must be greater than 0.")
    if module_kwargs.min_interruption_words > 0 and module_kwargs.stt == "none":
        raise ValueError("--min_interruption_words requires an STT backend; --stt none does not produce transcripts.")
    if module_kwargs.tts is None:
        module_kwargs.tts = "qwen3"
    if module_kwargs.stt == "none" and not llm_backend.spec.capabilities.supports_audio_input:
        supported = ", ".join(name for name, spec in LLM_BACKENDS.items() if spec.capabilities.supports_audio_input)
        raise ValueError(f"--stt none requires an audio-input LLM backend; choose one of: {supported}.")
    if module_kwargs.enable_llm_proxy and not llm_backend.spec.capabilities.supports_llm_proxy:
        supported = ", ".join(name for name, spec in LLM_BACKENDS.items() if spec.capabilities.supports_llm_proxy)
        raise ValueError(
            f"The LLM proxy requires a backend with proxy support; choose one of: {supported}. "
            f"Got {llm_backend.name!r}."
        )
    if platform == "darwin":
        check_mac_settings(module_kwargs)


def prepare_all_args(args: ParsedArguments) -> None:
    """Validate selectors and apply the global device to selected configs only."""

    prepare_module_args(args.module_kwargs, args.llm_backend)
    if args.module_kwargs.stt == "none":
        args.llm_backend = replace(
            args.llm_backend,
            config={**args.llm_backend.config, "audio_input": True},
        )
    if args.module_kwargs.device is None:
        return
    for field_name in ("stt_backend", "llm_backend", "tts_backend"):
        selection = getattr(args, field_name)
        if "device" not in selection.config:
            continue
        config = {**selection.config, "device": args.module_kwargs.device}
        setattr(args, field_name, replace(selection, config=config))


def _build_handlers(
    *,
    stop_event: Event,
    should_listen: Event,
    recv_audio_chunks_queue: Queue[AudioInItem],
    spoken_prompt_queue: Queue[VADOutItem],
    stt_output_queue: Queue[STTOutItem],
    text_prompt_queue: Queue[TextPromptItem],
    lm_response_queue: Queue[LMOutItem],
    lm_processed_queue: Queue[TTSInItem],
    send_audio_chunks_queue: Queue[AudioOutItem],
    text_output_queue: Queue[TextEventItem],
    module_kwargs: ModuleArguments,
    vad_handler_kwargs: VADHandlerArguments,
    stt_backend: BackendSelection,
    llm_backend: BackendSelection,
    tts_backend: BackendSelection,
    speculative_turns: SpeculativeTurnTracker,
    cancel_scope: CancelScope,
    pipeline_index: int,
    response_playing: Event | None = None,
    resource_ledger: list[Any] | None = None,
) -> list[Any]:
    """Build a handler chain: VAD → STT/AudioInput → LM → TTS."""
    from speech_to_speech.LLM.lm_output_processor import LMOutputProcessor

    vad = VADHandler(
        stop_event,
        queue_in=recv_audio_chunks_queue,
        queue_out=spoken_prompt_queue,
        setup_args=(should_listen,),
        setup_kwargs={
            **{
                config_field.name: deepcopy(getattr(vad_handler_kwargs, config_field.name))
                for config_field in fields(vad_handler_kwargs)
            },
            "text_output_queue": text_output_queue,
            "speculative_turns": speculative_turns,
            "response_playing": response_playing,
        },
    )

    if resource_ledger is not None:
        resource_ledger.append(vad)
    # Loading Silero sets PyTorch to one thread for the whole process. Re-apply an explicit
    # --torch_num_threads after every VAD build, before the other models load and warm up.
    apply_torch_num_threads(module_kwargs)

    side_handlers: list[Any] = []
    if module_kwargs.diarization_model_name:
        from speech_to_speech.diarization import StreamingDiarizer
        from speech_to_speech.diarization.streaming import DIARIZATION_DEVICES
        from speech_to_speech.diarization.worker import DiarizationWorker

        diarization_device = resolve_device(
            module_kwargs.device or module_kwargs.diarization_device,
            DIARIZATION_DEVICES,
            "Nemotron diarization",
        )
        if diarization_device == "cpu":
            logger.warning(
                "Diarization is using CPU; sustained speech can outpace inference and disable speaker labels "
                "until reconnect. CUDA, NPU, or MPS is recommended for live sessions."
            )
        diarizer = StreamingDiarizer.from_pretrained(
            module_kwargs.diarization_model_name,
            revision=module_kwargs.diarization_revision,
            device=diarization_device,
            dtype=module_kwargs.diarization_dtype,
            streaming_mode=module_kwargs.diarization_streaming_mode,
            threshold=module_kwargs.diarization_threshold,
        )
        if resource_ledger is not None:
            resource_ledger.append(diarizer)
        if diarizer.sample_rate != vad_handler_kwargs.sample_rate:
            raise ValueError("Diarization and VAD must use the same audio sample rate.")
        diarizer.warmup()
        logger.info(
            "Diarization ready: device=%s mode=%s; speaker labels will accompany completed transcriptions",
            diarization_device,
            module_kwargs.diarization_streaming_mode,
        )
        vad.diarization_worker = DiarizationWorker(diarizer, stop_event)
        if resource_ledger is not None:
            # The worker takes ownership after all model preparation succeeds.
            resource_ledger.remove(diarizer)
            resource_ledger.append(vad.diarization_worker)
        side_handlers.append(vad.diarization_worker)

    needs_notifier = not stt_backend.spec.capabilities.bypasses_transcription_notifier
    stt_queue_out: Queue[Any] = stt_output_queue if needs_notifier else text_prompt_queue
    stt_context = HandlerContext(
        stop_event=stop_event,
        queue_in=spoken_prompt_queue,
        queue_out=stt_queue_out,
        text_output_queue=text_output_queue,
        should_listen=should_listen,
        cancel_scope=cancel_scope,
        speculative_turns=speculative_turns,
        pipeline_index=pipeline_index,
        sample_rate=vad_handler_kwargs.sample_rate,
        enable_live_transcription=module_kwargs.enable_live_transcription,
    )
    stt_handler = create_backend_handler(stt_backend, stt_context)
    if resource_ledger is not None:
        resource_ledger.append(stt_handler)
    if stt_backend.spec.capabilities.streams_audio_chunks:
        vad.streaming_stt_sink = stt_handler
    if stt_backend.name == "openai" and stt_backend.config.get("max_window_s") is not None:
        vad.transcription_window_samples = int(stt_backend.config["max_window_s"] * vad.sample_rate)
        stt_handler.window_partials_enabled = module_kwargs.enable_live_transcription
    speech_input_handlers = [stt_handler]
    if needs_notifier:
        transcription_notifier = TranscriptionNotifier(
            stop_event,
            queue_in=stt_output_queue,
            queue_out=text_prompt_queue,  # type: ignore[arg-type]
            setup_kwargs={
                "text_output_queue": text_output_queue,
                "should_listen": should_listen,
            },
        )
        if resource_ledger is not None:
            resource_ledger.append(transcription_notifier)
        speech_input_handlers.append(transcription_notifier)

    def handler_context(queue_in: Queue[Any], queue_out: Queue[Any]) -> HandlerContext:
        return HandlerContext(
            stop_event=stop_event,
            queue_in=queue_in,
            queue_out=queue_out,
            text_output_queue=text_output_queue,
            should_listen=should_listen,
            cancel_scope=cancel_scope,
            speculative_turns=speculative_turns,
            pipeline_index=pipeline_index,
            sample_rate=vad_handler_kwargs.sample_rate,
            enable_live_transcription=module_kwargs.enable_live_transcription,
            detect_llm_output_language=module_kwargs.detect_llm_output_language,
        )

    lm_context = handler_context(text_prompt_queue, lm_response_queue)
    lm = create_backend_handler(
        llm_backend,
        lm_context,
    )

    if resource_ledger is not None:
        resource_ledger.append(lm)

    lm_processor = LMOutputProcessor(
        stop_event,
        queue_in=lm_response_queue,
        queue_out=lm_processed_queue,
        setup_kwargs={
            "speculative_turns": speculative_turns,
            "text_output_queue": text_output_queue,
            "detect_llm_output_language": module_kwargs.detect_llm_output_language,
            "cancel_scope": cancel_scope,
        },
    )

    if resource_ledger is not None:
        resource_ledger.append(lm_processor)

    tts_output_queue: Queue[AudioOutItem] = Queue() if module_kwargs.enable_visemes else send_audio_chunks_queue
    tts_context = handler_context(lm_processed_queue, tts_output_queue)
    tts = create_backend_handler(
        tts_backend,
        tts_context,
    )
    if module_kwargs.tts_level_target_db is not None:
        tts.tts_level_target_db = module_kwargs.tts_level_target_db
        tts.tts_level_max_gain_db = module_kwargs.tts_level_max_gain_db
        tts.tts_level_attack_ms = module_kwargs.tts_level_attack_ms
        tts.tts_level_release_ms = module_kwargs.tts_level_release_ms

    if resource_ledger is not None:
        resource_ledger.append(tts)

    handlers = [vad, *side_handlers, *speech_input_handlers, lm, lm_processor, tts]
    if module_kwargs.enable_visemes:
        from speech_to_speech.STV.w2v_stv_handler import Wav2Vec2STVHandler

        handlers.append(
            Wav2Vec2STVHandler(
                stop_event,
                queue_in=tts_output_queue,
                queue_out=send_audio_chunks_queue,
                setup_kwargs={
                    "model_name": module_kwargs.stv_model_name,
                    "device": module_kwargs.device or module_kwargs.stv_device,
                    "cancel_scope": cancel_scope,
                },
            )
        )
        if resource_ledger is not None:
            resource_ledger.append(handlers[-1])
    return handlers


def _stt_session_languages(selection: BackendSelection, handler: Any) -> set[str] | None:
    if selection.name == "zerogpu":
        return set(handler.language_capabilities.languages)
    if selection.name == "nemotron-streaming" and getattr(handler, "_is_farsi", False):
        return {"fa"}
    if selection.name == "faster-whisper":
        supported = getattr(getattr(handler, "model", None), "supported_languages", None)
        return set(supported) if supported is not None else None
    if selection.name == "whisper":
        generation_config = getattr(getattr(handler, "model", None), "generation_config", None)
        return {"en"} if getattr(generation_config, "is_multilingual", None) is False else None
    if selection.name == "qwen3-asr":
        return set(modules[type(handler).__module__].SUPPORTED_LANGUAGES)
    if selection.name == "openai-realtime":
        configured = selection.config.get("language")
        if isinstance(configured, str) and configured.strip():
            return {normalize_language(configured)}
    if selection.name in {
        "parakeet-tdt",
        "parakeet-unified",
        "paraformer",
        "openai-realtime",
        "vllm-realtime",
    }:
        return set()
    return None


def _build_pipeline_unit(
    *,
    index: int,
    stop_event: Event,
    module_kwargs: ModuleArguments,
    vad_handler_kwargs: VADHandlerArguments,
    stt_backend: BackendSelection,
    llm_backend: BackendSelection,
    tts_backend: BackendSelection,
    resource_ledger: list[Any] | None = None,
) -> "PipelineUnit":
    """Build one isolated pipeline with its own state and queues.

    Returns a PipelineUnit that lives inside RealtimeServer's pool. Handler instances
    are returned in `unit.handlers`; the caller threads them via ThreadManager. No uvicorn
    is created here — the single server is owned by RealtimeServer.
    """
    from speech_to_speech.api.openai_realtime.service import RealtimeService

    # Per-unit copies isolate any setup-time mutation performed by third-party libraries.
    vad_kw = deepcopy(vad_handler_kwargs)
    stt_selection = stt_backend.copy_for_pipeline()
    llm_selection = llm_backend.copy_for_pipeline()
    tts_selection = tts_backend.copy_for_pipeline()

    should_listen = Event()
    response_playing = Event()
    cancel_scope = CancelScope()
    speculative_turns = SpeculativeTurnTracker()
    turn_latency_store = TurnLatencyStore()
    speculative_turns.wait_observer = turn_latency_store.record_smart_wait
    output_signal = OutputSignal()
    recv_audio_chunks_queue: Queue[AudioInItem] = Queue()
    send_audio_chunks_queue: Queue[AudioOutItem] = NotifyingQueue(signal=output_signal)
    spoken_prompt_queue: Queue[VADOutItem] = Queue()
    stt_output_queue: Queue[STTOutItem] = Queue()
    text_prompt_queue: Queue[TextPromptItem] = Queue()
    lm_response_queue: Queue[LMOutItem] = Queue()
    lm_processed_queue: Queue[TTSInItem] = Queue()
    text_output_queue: Queue[TextEventItem] = NotifyingQueue(signal=output_signal)

    chat_size = llm_selection.config.get("chat_size", 10)
    default_instructions = llm_selection.config.get("init_chat_prompt")

    service = RealtimeService(
        text_prompt_queue=text_prompt_queue,
        should_listen=should_listen,
        chat_size=chat_size,
        speculative_turns=speculative_turns,
        turn_latency_store=turn_latency_store,
        default_instructions=default_instructions,
        min_interruption_words=module_kwargs.min_interruption_words,
        false_interruption_timeout_ms=module_kwargs.false_interruption_timeout_ms,
    )

    if module_kwargs.enable_live_transcription and not stt_selection.spec.capabilities.streams_audio_chunks:
        vad_kw.enable_realtime_transcription = True
        vad_kw.realtime_processing_pause = module_kwargs.live_transcription_update_interval

    handlers = _build_handlers(
        stop_event=stop_event,
        should_listen=should_listen,
        recv_audio_chunks_queue=recv_audio_chunks_queue,
        spoken_prompt_queue=spoken_prompt_queue,
        stt_output_queue=stt_output_queue,
        text_prompt_queue=text_prompt_queue,
        lm_response_queue=lm_response_queue,
        lm_processed_queue=lm_processed_queue,
        send_audio_chunks_queue=send_audio_chunks_queue,
        text_output_queue=text_output_queue,
        module_kwargs=module_kwargs,
        vad_handler_kwargs=vad_kw,
        stt_backend=stt_selection,
        llm_backend=llm_selection,
        tts_backend=tts_selection,
        speculative_turns=speculative_turns,
        cancel_scope=cancel_scope,
        pipeline_index=index,
        response_playing=response_playing,
        **({"resource_ledger": resource_ledger} if resource_ledger is not None else {}),
    )
    for h in handlers:
        h.pipeline_index = index
        h.turn_latency_store = turn_latency_store

    # Validate only against language sets already known to the active backends.
    # The fixed suffix is STT → [notifier] → LM → processor → TTS → [visemes].
    tts_index = -2 if module_kwargs.enable_visemes else -1
    stt_index = tts_index - (3 if stt_selection.spec.capabilities.bypasses_transcription_notifier else 4)
    stt_handler = handlers[stt_index]
    service.stt_supported_languages = _stt_session_languages(stt_selection, stt_handler)
    service.transcribes_speech = module_kwargs.stt != "none"
    if module_kwargs.stt_unsupported_language not in {"reject", "auto"}:
        raise ValueError("--stt_unsupported_language must be 'reject' or 'auto'")
    service.stt_unsupported_language_auto = module_kwargs.stt_unsupported_language == "auto"
    setup_language = stt_selection.config.get("language")
    service.stt_auto_reset_supported = not (
        stt_selection.name == "openai-realtime" and isinstance(setup_language, str) and bool(setup_language.strip())
    )

    tts_handler = handlers[tts_index]
    tts_module = modules[type(tts_handler).__module__]
    if tts_selection.name == "zerogpu":
        service.tts_supported_languages = set(tts_handler.supported_languages)
    elif tts_selection.name == "kokoro":
        service.tts_supported_languages = {"en", "ja", "zh", "fr", "es", "it", "pt", "hi"}
    elif tts_selection.name == "facebookMMS":
        service.tts_supported_languages = set(tts_module.WHISPER_LANGUAGE_TO_FACEBOOK_LANGUAGE)
    elif tts_selection.name == "supertonic":
        service.tts_supported_languages = set(tts_module.SUPERTONIC_LANGUAGE_CODES)
    elif tts_selection.name == "qwen3":
        service.tts_supported_languages = {code for code in tts_module.QWEN3_LANGUAGE_ALIASES if len(code) == 2}
    elif tts_selection.name in {"chatTTS", "pocket"}:
        service.tts_supported_languages = set()
    elif tts_selection.name == "phonon":
        # The preview runtime fixes text normalization at model load. Allow
        # the configured language, but reject session changes we cannot honor.
        language = tts_handler.language
        service.tts_supported_languages = {language} if language != "none" else set()

    for selection, handler in ((stt_selection, stt_handler), (tts_selection, tts_handler)):
        kind = selection.kind
        capabilities = backend_language_capabilities(kind, selection.name, selection.config, handler)
        if not isinstance(getattr(handler, "language_capabilities", None), SpeechLanguageCapabilities):
            handler.language_capabilities = capabilities
        declared = getattr(module_kwargs, f"{kind}_supported_languages")
        automatic = getattr(module_kwargs, f"{kind}_auto_language_supported")
        if declared is not None:
            if capabilities.languages is not None and capabilities.languages != frozenset(declared):
                logger.warning(
                    "--%s_supported_languages overrides %s coverage %s with %s",
                    kind,
                    selection.name,
                    sorted(capabilities.languages),
                    declared,
                )
            capabilities = replace(capabilities, languages=frozenset(declared))
        if automatic is not None:
            if capabilities.supports_auto is not None and capabilities.supports_auto != automatic:
                logger.warning(
                    "--%s_auto_language_supported overrides %s auto support %s with %s",
                    kind,
                    selection.name,
                    capabilities.supports_auto,
                    automatic,
                )
            capabilities = replace(capabilities, supports_auto=automatic)
        setattr(service, f"{kind}_language_capabilities", capabilities)
        if capabilities.languages is not None:
            allowed = getattr(service, f"{kind}_supported_languages")
            known = set(capabilities.languages)
            # A covered input hint is compatible even when the adapter cannot force
            # the language. Nonempty decoder limits (including a fixed upstream hint) still apply.
            if allowed == set() and not capabilities.supports_language_selection:
                allowed = known
            setattr(service, f"{kind}_supported_languages", known if allowed is None else allowed & known)

    unit = PipelineUnit(
        index=index,
        service=service,
        cancel_scope=cancel_scope,
        should_listen=should_listen,
        response_playing=response_playing,
        input_queue=recv_audio_chunks_queue,
        output_queue=send_audio_chunks_queue,
        text_output_queue=text_output_queue,
        text_prompt_queue=text_prompt_queue,
        output_signal=output_signal,
        handlers=handlers,
    )
    handlers[0].has_pending_playback = unit.has_pending_playback
    return unit


def build_pipeline(
    args: ParsedArguments,
    stop_event: Event,
    *,
    host: str | None = None,
    warm_auto_language_detector: bool = True,
) -> ThreadManager:
    """Build a pool of pipeline units behind one server."""
    from speech_to_speech.api.openai_realtime.server import RealtimeServer

    module_kwargs = args.module_kwargs
    pool = [
        _build_pipeline_unit(
            index=index,
            stop_event=stop_event,
            module_kwargs=module_kwargs,
            vad_handler_kwargs=args.vad_handler_kwargs,
            stt_backend=args.stt_backend,
            llm_backend=args.llm_backend,
            tts_backend=args.tts_backend,
        )
        for index in range(module_kwargs.num_pipelines)
    ]

    server = RealtimeServer(
        stop_event=stop_event,
        pool=pool,
        host=host or args.realtime_server_kwargs.host,
        port=args.realtime_server_kwargs.port,
        uds=args.realtime_server_kwargs.uds,
        llm_proxy_config=(
            build_llm_proxy_config(module_kwargs, args.llm_backend) if module_kwargs.enable_llm_proxy else None
        ),
        warm_auto_language_detector=warm_auto_language_detector,
    )

    handlers: list[Any] = []
    for unit in pool:
        handlers.extend(unit.handlers)
    handlers.append(server)
    return ThreadManager(handlers)


def build_local_pipeline(args: ParsedArguments, stop_event: Event) -> ThreadManager:
    """Compose the canonical server and audio client over a forced loopback URL."""

    from speech_to_speech.api.openai_realtime.audio_client import (
        RealtimeAudioClient,
        RealtimeAudioClientConfig,
        load_realtime_tool_module,
        local_realtime_url,
    )

    local_audio = args.local_audio_kwargs
    playback_buffer_ms = local_audio.local_audio_playback_buffer_ms
    if playback_buffer_ms is None:
        playback_buffer_ms = OPENAI_TTS_PLAYBACK_BUFFER_MS if args.tts_backend.name == "openai" else 0.0
    tools: list[dict[str, Any]] = []
    tool_executor = None
    tool_response_create = True
    if local_audio.local_audio_tool_module:
        tools, tool_executor, tool_response_create = load_realtime_tool_module(local_audio.local_audio_tool_module)
    # Validate the client config before loading models.
    client_config = RealtimeAudioClientConfig(
        url=local_realtime_url(args.realtime_server_kwargs.port, args.realtime_server_kwargs.uds),
        uds=args.realtime_server_kwargs.uds,
        api_key="local",
        chunk_size=local_audio.local_audio_chunk_size,
        playback_buffer_ms=playback_buffer_ms,
        input_device=local_audio.local_audio_input_device,
        output_device=local_audio.local_audio_output_device,
        print_json=local_audio.local_audio_print_json,
        verbose=local_audio.verbose,
        block_mic_during_playback=local_audio.local_audio_block_mic_during_playback,
        vad_threshold=local_audio.local_audio_vad_threshold,
        interrupt_response=local_audio.local_audio_interrupt_response,
        echo_cancellation=local_audio.local_audio_echo_cancellation,
        tools=tools,
        tool_executor=tool_executor,
        tool_response_create=tool_response_create,
    )
    server_manager = build_pipeline(args, stop_event, host="127.0.0.1", warm_auto_language_detector=False)
    if args.tts_backend.name == "phonon":
        from speech_to_speech.TTS.phonon_tts_handler import PhononTTSHandler

        for handler in server_manager.handlers:
            if isinstance(handler, PhononTTSHandler):
                voice_choices = list(handler.voices)
                if "default" in voice_choices:
                    voice_choices.remove("default")
                    voice_choices.insert(0, "default")
                client_config = replace(client_config, voice=handler.voice, voice_choices=voice_choices)
                break
    client = RealtimeAudioClient(stop_event, client_config)
    return ThreadManager([*server_manager.handlers, client])


def run_pipeline_command(command: Literal["serve", "local"], argv: Sequence[str]) -> None:
    """Run the server alone or compose it with the loopback audio client."""

    args = parse_arguments(argv, command=command)

    from speech_to_speech.pipeline.console import conversation_output

    conversation_only = command == "local" and not (
        args.local_audio_kwargs.verbose or args.local_audio_kwargs.local_audio_print_json
    )
    with conversation_output(conversation_only):
        _run_parsed_pipeline_command(command, args)


def _run_parsed_pipeline_command(command: Literal["serve", "local"], args: ParsedArguments) -> None:
    """Run a parsed command with its terminal display policy already applied."""

    setup_logger(args.module_kwargs.log_level)
    # Set the transcript gate and warn before any conversation is processed, so an operator
    # sees the notice ahead of the first turn rather than after content is already logged.
    set_log_transcripts(args.module_kwargs.log_transcripts)
    warn_if_log_transcripts_enabled()

    if args.module_kwargs.num_pipelines < 1:
        raise ValueError(f"--num_pipelines must be >= 1, got {args.module_kwargs.num_pipelines}")

    prepare_all_args(args)
    # On Apple Silicon, all MLX inference serializes through a global lock (utils/mlx_lock.py).
    # The progressive STT path uses a short timeout and drops work under contention, producing
    # a flood of warnings without affecting final transcripts. With a pool, pre-emptively turn
    # it off so logs stay readable; the final STT path is unaffected. Non-darwin platforms
    # don't share this lock, so leave their live transcription alone.
    if args.module_kwargs.num_pipelines > 1 and platform == "darwin" and args.module_kwargs.enable_live_transcription:
        logger.info(
            "MLX contention: --num_pipelines=%d > 1 on Apple Silicon → disabling live transcription "
            "(progressive STT contends on the global MLX lock)",
            args.module_kwargs.num_pipelines,
        )
        args.module_kwargs.enable_live_transcription = False

    stop_event = Event()
    with model_startup_output(command == "local" and console.quiet):
        pipeline_manager = (
            build_local_pipeline(args, stop_event) if command == "local" else build_pipeline(args, stop_event)
        )

    # Set up graceful shutdown handler
    shutdown_requested = [False]  # Use list for nonlocal mutation

    def signal_handler(_sig: int, _frame: Optional[FrameType]) -> None:
        if not shutdown_requested[0]:
            shutdown_requested[0] = True
            console.print("\n[yellow]Shutting down gracefully...[/yellow]")
            pipeline_manager.stop()
            console.print("[green]✓ Pipeline stopped successfully[/green]")

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        pipeline_manager.start()
        pipeline_manager.wait()
    except KeyboardInterrupt:
        if not shutdown_requested[0]:
            console.print("\n[yellow]Shutting down gracefully...[/yellow]")
            pipeline_manager.stop()
            console.print("[green]✓ Pipeline stopped successfully[/green]")


def main() -> None:
    """Compatibility entry point for direct module execution."""

    from speech_to_speech.cli import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()
