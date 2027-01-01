from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from queue import Queue
from threading import Event
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
from speech_to_speech.baseHandler import BaseHandler
from speech_to_speech.pipeline.events import SpeechStartedEvent, SpeechStoppedEvent, TranscriptionCompletedEvent
from speech_to_speech.pipeline.handler_types import VADIn, VADOut
from speech_to_speech.pipeline.messages import ManualAudioCommit, VADAudio
from speech_to_speech.pipeline.queue_types import TextEventItem
from speech_to_speech.pipeline.speaker_metadata import PendingSpeakerAttribution
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.utils.utils import int2float
from speech_to_speech.VAD.vad_iterator import VADIterator

if TYPE_CHECKING:
    from speech_to_speech.VAD.firered_vad_iterator import FireRedVadIterator

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from speech_to_speech.diarization.worker import DiarizationWorker


@dataclass
class _PendingShortSegment:
    audio: np.ndarray
    active_ms: float
    start_ms: int
    end_ms: int


# Fragments with less active speech than this are treated as noise and never
# held for stitching, so sub-threshold bursts cannot sum past the speech-start
# threshold and fire a false barge-in.
_SHORT_SEGMENT_MIN_FRAGMENT_MS = 100


# Optional import for audio enhancement
try:
    from df.enhance import enhance, init_df

    HAS_DF = True
except (ImportError, ModuleNotFoundError) as e:
    HAS_DF = False
    logger.debug("DeepFilterNet not available for optional audio enhancement: %s", e)


class VADHandler(BaseHandler[VADIn, VADOut]):
    """Emit speech audio at segment end, with optional cumulative snapshots during capture."""

    def setup(
        self,
        should_listen: Event,
        speculative_turns: SpeculativeTurnTracker,
        thresh: float = 0.6,
        sample_rate: int = 16000,
        min_silence_ms: int = 64,
        min_speech_ms: int = 384,
        barge_in_ms: int = 0,
        min_speech_continuation_ms: int = 192,
        max_speech_ms: float = float("inf"),
        speech_pad_ms: int = 30,
        audio_enhancement: bool = False,
        enable_realtime_transcription: bool = False,
        realtime_processing_pause: float = 0.5,
        text_output_queue: Queue[TextEventItem] | None = None,
        speculative_reopen_ms: int = 800,
        unanswered_reopen_ms: int = 7000,
        short_segment_merge_ms: int = 0,
        smart_turn: bool = True,
        smart_turn_model_path: str | None = None,
        smart_turn_threshold: float = 0.5,
        smart_turn_max_wait_ms: int = 2000,
        smart_turn_incomplete_delay_ms: int = 600,
        smart_turn_cpu_count: int = 1,
        vad: str = "silero",
        vad_firered_model_dir: str | None = None,
        vad_firered_use_gpu: bool = False,
        confident_thresh: float = 0.9,
        min_confident_speech_ms: int = 0,
        idle_after_s: float = 0.0,
        idle_min_speech_ms: int = 0,
        idle_min_confident_speech_ms: int = 0,
        response_playing: Event | None = None,
        has_pending_playback: Callable[[], bool] | None = None,
        barge_in_min_confident_speech_ms: int = 0,
        denoiser_library_path: str | None = None,
        denoiser_model_path: str | None = None,
        denoiser_strength: float = 0.85,
        speaker_model_path: str | None = None,
        enrollment_wav_path: str | None = None,
        speaker_threshold: float = 0.65,
        auto_lock_first_speaker: bool = True,
        speaker_min_enroll_seconds: float = 1.0,
        enable_visual_gate: bool = False,
    ) -> None:
        if not 0 < confident_thresh <= 1:
            raise ValueError("confident_thresh must be in (0, 1]")
        if barge_in_ms < 0:
            raise ValueError("barge_in_ms must not be negative")
        if barge_in_min_confident_speech_ms < 0:
            raise ValueError("barge_in_min_confident_speech_ms must not be negative")
        if min(min_confident_speech_ms, idle_min_speech_ms, idle_min_confident_speech_ms) < 0 or idle_after_s < 0:
            raise ValueError("Confident-speech and idle turn-opening settings must not be negative")
        if barge_in_min_confident_speech_ms > 0 and min_confident_speech_ms <= 0:
            raise ValueError("barge_in_min_confident_speech_ms requires min_confident_speech_ms > 0")
        if (idle_after_s or idle_min_speech_ms or idle_min_confident_speech_ms) and min_confident_speech_ms <= 0:
            raise ValueError("Idle turn-opening settings require min_confident_speech_ms > 0")
        if vad not in {"silero", "silero-gated"} and min_confident_speech_ms > 0:
            raise ValueError("min_confident_speech_ms requires the silero VAD, which reports speech probabilities")
        self.min_confident_speech_ms = min_confident_speech_ms
        self.idle_after_s = idle_after_s
        self.idle_min_speech_ms = idle_min_speech_ms
        self.idle_min_confident_speech_ms = idle_min_confident_speech_ms
        # Audio time of the last accepted segment; with the last finished response it dates idleness.
        self._last_accept_audio_ms = 0
        self.should_listen = should_listen
        self.response_playing = response_playing if response_playing is not None else Event()
        self.has_pending_playback = has_pending_playback
        self.sample_rate = sample_rate
        self.min_silence_ms = min_silence_ms
        self.min_speech_ms = min_speech_ms
        self.barge_in_ms = barge_in_ms
        self.barge_in_min_confident_speech_ms = barge_in_min_confident_speech_ms
        self.min_speech_continuation_ms = self._resolve_min_speech_continuation_ms(
            self.min_speech_ms,
            min_speech_continuation_ms,
        )
        self.max_speech_ms = max_speech_ms
        self.enable_realtime_transcription = enable_realtime_transcription
        self.realtime_processing_pause = realtime_processing_pause
        self.text_output_queue = text_output_queue
        self.speculative_turns = speculative_turns
        self.speculative_reopen_ms = speculative_reopen_ms
        self.short_segment_merge_ms = max(0, short_segment_merge_ms)
        self._last_turn_detection: dict | None = None
        self.smart_turn_analyzer = None
        self.smart_turn_max_wait_ms = smart_turn_max_wait_ms
        self.smart_turn_incomplete_delay_ms = smart_turn_incomplete_delay_ms
        self._configured_smart_turn_threshold = smart_turn_threshold
        self._configured_smart_turn_max_wait_ms = smart_turn_max_wait_ms
        self._configured_smart_turn_incomplete_delay_ms = smart_turn_incomplete_delay_ms
        self._smart_turn_default_enabled = smart_turn
        self._runtime_smart_turn_enabled = smart_turn
        self._manual_turn_detection = False
        self._manual_commit_flushing = False
        if smart_turn:
            if smart_turn_max_wait_ms <= 0:
                raise ValueError(f"smart_turn_max_wait_ms must be greater than 0, got {smart_turn_max_wait_ms}")
            if smart_turn_incomplete_delay_ms < 0:
                raise ValueError(
                    f"smart_turn_incomplete_delay_ms must be at least 0, got {smart_turn_incomplete_delay_ms}"
                )
            from speech_to_speech.VAD.smart_turn import SmartTurnAnalyzer

            self.smart_turn_analyzer = SmartTurnAnalyzer(
                model_path=smart_turn_model_path,
                threshold=smart_turn_threshold,
                cpu_count=smart_turn_cpu_count,
            )
        self.unanswered_reopen_ms = max(
            self.speculative_reopen_ms,
            unanswered_reopen_ms,
            self.smart_turn_max_wait_ms if smart_turn else 0,
        )
        self.speculative_turns.configure_reopen(self.unanswered_reopen_ms)
        self.vad = vad
        self.model = None
        self.iterator: VADIterator | FireRedVadIterator
        if vad == "firered":
            from speech_to_speech.VAD.firered_vad_iterator import FireRedVadIterator, load_firered_streamer

            if not vad_firered_model_dir:
                raise ValueError("--vad firered requires --vad_firered_model_dir")
            streamer = load_firered_streamer(
                vad_firered_model_dir,
                use_gpu=vad_firered_use_gpu,
                speech_threshold=thresh,
                min_silence_duration_ms=min_silence_ms,
                speech_pad_ms=speech_pad_ms,
            )
            self.iterator = FireRedVadIterator(
                streamer,
                threshold=thresh,
                sampling_rate=sample_rate,
                min_silence_duration_ms=min_silence_ms,
                speech_pad_ms=speech_pad_ms,
            )
        elif vad in {"silero", "silero-gated"}:
            self.model, _ = torch.hub.load(
                "snakers4/silero-vad:master",
                "silero_vad",
                trust_repo=True,
                skip_validation=True,
                # Silero's default TorchScript loader needs torch.jit.load, removed in PyTorch 2.16.
                onnx=not hasattr(torch.jit, "load"),
            )
            self.iterator = VADIterator(
                self.model,
                threshold=thresh,
                sampling_rate=sample_rate,
                min_silence_duration_ms=min_silence_ms,
                speech_pad_ms=speech_pad_ms,
                confident_threshold=confident_thresh,
            )
        else:
            raise ValueError(f"Unknown VAD backend {vad!r}. Choose silero or firered.")
        # session.update may override these; on_session_end restores the configured values.
        self._configured_threshold = self.iterator.threshold
        self._configured_min_silence_samples = self.iterator.min_silence_samples
        self._default_unanswered_reopen_ms = self.unanswered_reopen_ms
        self.denoiser = None
        if denoiser_model_path:
            from speech_to_speech.VAD.onnx_denoiser import OnnxStreamingDenoiser

            self.denoiser = OnnxStreamingDenoiser(
                denoiser_model_path,
                library_path=denoiser_library_path,
                sample_rate=sample_rate,
                strength=denoiser_strength,
            )
        self.speaker_gate = None
        if speaker_model_path:
            from speech_to_speech.VAD.speaker_gate import SpeakerVerificationGate

            self.speaker_gate = SpeakerVerificationGate(
                speaker_model_path,
                enrollment_wav_path=enrollment_wav_path,
                threshold=speaker_threshold,
                auto_lock_first_speaker=auto_lock_first_speaker,
                min_enroll_seconds=speaker_min_enroll_seconds,
                sample_rate=sample_rate,
            )
        if enable_visual_gate:
            from speech_to_speech.VAD.visual_gate import VisualEngagementGate

            self.visual_gate = VisualEngagementGate()
        else:
            from speech_to_speech.VAD.visual_gate import AlwaysEngagedGate

            self.visual_gate = AlwaysEngagedGate()
        self.audio_enhancement = audio_enhancement
        if audio_enhancement:
            if not HAS_DF:
                logger.error(
                    "Audio enhancement requested but DeepFilterNet is not available. Disabling audio enhancement."
                )
                self.audio_enhancement = False
            else:
                self.enhanced_model, self.df_state, _ = init_df()

        # State for progressive audio release
        self.last_process_time: float = 0.0

        # Cumulative sample counter for audio_start_ms / audio_end_ms
        self._total_samples: int = 0
        # Bounded raw PCM history lets final VAD segments report input and
        # post-denoiser levels without retaining or logging audio content.
        self._raw_audio_history = bytearray()
        self._raw_audio_history_start_sample = 0
        self._raw_audio_history_max_samples = self.sample_rate * 120

        # Throttled logging state (summary once per second)
        self._last_log_time = 0.0
        self._log_chunks = 0
        self._log_speech_starts = 0
        self._log_speech_ends = 0
        self._log_progressive_yields = 0
        self._speech_started_emitted = False
        self._speculative_audio_prefix: np.ndarray | None = None
        # Optional snapshot cadence in input samples, independent of live transcription.
        self.transcription_window_samples: int | None = None
        self._last_window_snapshot_samples = 0
        self._window_check_after_samples = 0
        self._speculative_raw_audio_prefix: np.ndarray | None = None
        self._pending_short_segment: _PendingShortSegment | None = None
        self.streaming_stt_sink: Any | None = None
        self._streaming_pre_speech = bytearray()
        self.diarization_worker: DiarizationWorker | None = None
        self._diarization_streaming = False
        self._speculative_speaker_prefix: PendingSpeakerAttribution | None = None

    @property
    def _audio_ms(self) -> int:
        """Cumulative audio received so far, in milliseconds."""
        return int(self._total_samples / self.sample_rate * 1000)

    def _apply_runtime_turn_detection(self, runtime_config: RuntimeConfig | None = None) -> None:
        """Check RuntimeConfig for turn_detection changes and apply them."""
        if runtime_config is None:
            return
        session = runtime_config.session
        audio = session.audio
        audio_input = audio.input if audio is not None else None
        td_raw = audio_input.turn_detection if audio_input is not None else None
        explicit = bool(audio_input and "turn_detection" in getattr(audio_input, "model_fields_set", set()))
        # Compatibility with clients still sending the beta top-level field.
        if not explicit and "turn_detection" in getattr(session, "model_fields_set", set()):
            td_raw = getattr(session, "turn_detection", None)
            explicit = True
        if td_raw is None and not explicit:
            return

        if td_raw is None:
            td = {"type": "none"}
        elif hasattr(td_raw, "model_dump"):
            td = td_raw.model_dump(exclude_none=True)
        elif isinstance(td_raw, dict):
            td = td_raw
        else:
            logger.warning("Unexpected turn_detection type: %s", type(td_raw))
            return
        if td == self._last_turn_detection:
            return
        self._last_turn_detection = dict(td)
        mode = td.get("type", "server_vad")
        self.iterator.threshold = self._configured_threshold
        self.iterator.min_silence_samples = self._configured_min_silence_samples
        self._runtime_smart_turn_enabled = self._smart_turn_default_enabled
        self.smart_turn_max_wait_ms = self._configured_smart_turn_max_wait_ms
        self.smart_turn_incomplete_delay_ms = self._configured_smart_turn_incomplete_delay_ms
        if self.smart_turn_analyzer is not None:
            self.smart_turn_analyzer.threshold = self._configured_smart_turn_threshold

        if mode == "none":
            self._manual_turn_detection = True
            if not self._manual_commit_flushing:
                self.iterator.min_silence_samples = self.sample_rate * 60
            logger.info("Realtime turn detection set to manual commit mode")
            return

        self._manual_turn_detection = False
        if mode not in {"server_vad", "semantic_vad"}:
            logger.warning("Unknown turn_detection type %r; applying server_vad defaults", mode)
            mode = "server_vad"
        if "threshold" in td:
            threshold = float(np.clip(td["threshold"], 0.0, 1.0))
            self.iterator.threshold = threshold
            logger.info("VAD threshold updated to %.3f", threshold)
        if "silence_duration_ms" in td:
            silence_ms = max(100, int(td["silence_duration_ms"]))
            self.iterator.min_silence_samples = int(self.sample_rate * silence_ms / 1000)
            logger.info("VAD silence duration updated to %dms", silence_ms)

        if mode == "semantic_vad":
            self._runtime_smart_turn_enabled = self.smart_turn_analyzer is not None
            eagerness = td.get("eagerness", "medium") or "medium"
            settings = {
                "low": (0.78, 2800),
                "medium": (0.60, 1800),
                "auto": (0.60, 1800),
                "high": (0.42, 900),
            }
            turn_threshold, wait_ms = settings.get(eagerness, settings["medium"])
            if self.smart_turn_analyzer is not None:
                self.smart_turn_analyzer.threshold = turn_threshold
            self.smart_turn_max_wait_ms = wait_ms
            self.smart_turn_incomplete_delay_ms = min(self._configured_smart_turn_incomplete_delay_ms, wait_ms)
            self.speculative_turns.configure_reopen(max(self.speculative_reopen_ms, wait_ms))
            logger.info("Smart Turn eagerness=%s threshold=%.2f max_wait=%dms", eagerness, turn_threshold, wait_ms)
        else:
            self._runtime_smart_turn_enabled = False
            self.speculative_turns.configure_reopen(max(self.speculative_reopen_ms, self.unanswered_reopen_ms))

    def _manual_commit(self, runtime_config: RuntimeConfig | None) -> Iterator[VADOut]:
        """Flush an active Silero segment when turn_detection is explicitly null."""
        self._apply_runtime_turn_detection(runtime_config)
        if not self._manual_turn_detection or not self.should_listen.is_set() or not self.iterator.triggered:
            return
        self._manual_commit_flushing = True
        self.iterator.min_silence_samples = self._configured_min_silence_samples
        silence = np.zeros(512, dtype="<i2").tobytes()
        max_chunks = max(4, int(np.ceil(max(self._configured_min_silence_samples, 1600) / 512)) + 4)
        try:
            for _ in range(max_chunks):
                yield from self._process_audio_chunk((silence, runtime_config))
                if not self.iterator.triggered:
                    break
        finally:
            self._manual_commit_flushing = False
            if self._manual_turn_detection:
                self.iterator.min_silence_samples = self.sample_rate * 60

    def _speech_buffer_duration_ms(self) -> float:
        if not hasattr(self.iterator, "speech_buffer"):
            return 0.0
        buffer_samples = sum(len(t) for t in self.iterator.speech_buffer())
        return buffer_samples / self.sample_rate * 1000

    def _current_active_speech_duration_ms(self) -> float:
        active_speech_samples = getattr(self.iterator, "active_speech_samples", 0)
        return active_speech_samples / self.sample_rate * 1000

    def _last_utterance_active_speech_duration_ms(self) -> float:
        active_speech_samples = getattr(self.iterator, "last_utterance_active_speech_samples", 0)
        return active_speech_samples / self.sample_rate * 1000

    @staticmethod
    def _resolve_min_speech_continuation_ms(min_speech_ms: int, min_speech_continuation_ms: int) -> int:
        if min_speech_continuation_ms <= 0:
            return min_speech_ms
        return min(
            min_speech_ms,
            max(_SHORT_SEGMENT_MIN_FRAGMENT_MS, min_speech_continuation_ms),
        )

    def _is_response_playing(self) -> bool:
        event = getattr(self, "response_playing", None)
        if event is not None and event.is_set():
            return True
        pending = getattr(self, "has_pending_playback", None)
        return pending is not None and pending()

    def _barge_in_speech_min_ms(self) -> int:
        barge_in_ms = getattr(self, "barge_in_ms", 0)
        return barge_in_ms if barge_in_ms > 0 else self.min_speech_ms

    def _active_speech_min_ms(self, start_ms: int) -> float:
        """Active speech needed to start: less to continue a reopenable turn, barge_in_ms while playing."""
        if self.speculative_turns.has_speech_candidate() or self.speculative_turns.can_reopen(start_ms):
            return self.min_speech_continuation_ms
        if self._is_response_playing():
            return self._barge_in_speech_min_ms()
        return self.min_speech_ms

    def _should_score_new_turn(self, start_ms: int, *, stitched: bool = False) -> bool:
        return (
            getattr(self, "min_confident_speech_ms", 0) > 0
            and not self._speech_started_emitted
            and not stitched
            and not self.speculative_turns.has_speech_candidate()
            and not self.speculative_turns.can_reopen(start_ms)
        )

    def _last_utterance_confident_speech_duration_ms(self) -> float:
        confident_speech_samples = getattr(self.iterator, "last_utterance_confident_speech_samples", 0)
        return confident_speech_samples / self.sample_rate * 1000

    def _idle_s(self, start_ms: int) -> float:
        """Seconds since the last accepted segment or finished assistant response, whichever is later."""
        idle_s = max(0, start_ms - self._last_accept_audio_ms) / 1000
        since_response = self.speculative_turns.seconds_since_response_closed()
        return idle_s if since_response is None else min(idle_s, since_response)

    def _new_turn_score(self, active_ms: float, confident_ms: float, start_ms: int) -> tuple[float, float]:
        """Score a new-turn candidate; it opens at 1.0 or more. Returns (score, idle seconds).

        Confident speech counts against min_confident_speech_ms and the rest of the active
        speech against min_speech_ms (or barge_in_ms while a response is playing or buffered
        for playback), so a few very confident chunks open a turn alone, enough ordinary ones
        do too, and mixtures add up. After idle_after_s of nothing, the idle pair replaces
        both requirements where it is set.
        """
        idle_s = self._idle_s(start_ms)
        min_speech_ms: float = self.min_speech_ms
        min_confident_ms: float = self.min_confident_speech_ms
        barge_in_ms = getattr(self, "barge_in_ms", 0)
        barge_in_confident_ms = getattr(self, "barge_in_min_confident_speech_ms", 0)
        if self._is_response_playing() and (barge_in_ms > 0 or barge_in_confident_ms > 0):
            min_speech_ms = barge_in_ms or min_speech_ms
            min_confident_ms = barge_in_confident_ms or min_confident_ms
        elif self.idle_after_s > 0 and idle_s > self.idle_after_s:
            min_speech_ms = self.idle_min_speech_ms or min_speech_ms
            min_confident_ms = self.idle_min_confident_speech_ms or min_confident_ms
        # A zero effective minimum disables duration filtering for VAD-detected speech.
        if min_speech_ms == 0:
            return 1.0, idle_s
        confident_ms = min(confident_ms, active_ms)
        return (active_ms - confident_ms) / min_speech_ms + confident_ms / min_confident_ms, idle_s

    def _ensure_turn_for_speech_start(self, audio_start_ms: int) -> tuple[str, int, bool]:
        turn_id, revision, reopened = self.speculative_turns.speech_started(audio_start_ms)
        if not reopened and revision == 0 and not self._speech_started_emitted:
            self._speculative_audio_prefix = None
            self._last_window_snapshot_samples = 0
            self._window_check_after_samples = 0
            self._speculative_raw_audio_prefix = None
            self._speculative_speaker_prefix = None
        return turn_id, revision, reopened

    def _current_turn_metadata(self) -> tuple[str | None, int | None]:
        return self.speculative_turns.current_turn()

    def _notify_streaming_turn(self, turn_id: str | None, turn_revision: int | None) -> None:
        sink = getattr(self, "streaming_stt_sink", None)
        if sink is None:
            return
        try:
            sink.start_turn(turn_id, turn_revision)
        except Exception:
            logger.exception("VAD: failed to mark the streaming STT turn")

    def _stream_audio_chunk(self, audio_chunk: bytes, *, speech_active: bool) -> None:
        sink = getattr(self, "streaming_stt_sink", None)
        if sink is None:
            return
        pad_bytes = getattr(self.iterator, "pre_speech_samples", self.iterator.speech_pad_samples) * 2
        if not speech_active:
            # Retain padding and any speech awaiting detector confirmation,
            # without sending idle microphone audio to the provider.
            self._streaming_pre_speech.extend(audio_chunk)
            del self._streaming_pre_speech[: max(0, len(self._streaming_pre_speech) - pad_bytes)]
            return
        if self._streaming_pre_speech:
            del self._streaming_pre_speech[: max(0, len(self._streaming_pre_speech) - pad_bytes)]
            audio_chunk = bytes(self._streaming_pre_speech) + audio_chunk
            self._streaming_pre_speech.clear()
        try:
            sink.append_audio(audio_chunk)
        except Exception:
            logger.exception("VAD: failed to enqueue a streaming STT audio chunk")

    def _discard_streaming_utterance(self) -> None:
        worker = getattr(self, "diarization_worker", None)
        if worker is not None and self._diarization_streaming:
            worker.discard_utterance()
            self._diarization_streaming = False
        sink = getattr(self, "streaming_stt_sink", None)
        if sink is None:
            return
        try:
            sink.discard_utterance()
        except Exception:
            logger.exception("VAD: failed to discard a rejected streaming STT utterance")

    def _commit_streaming_turn(self, turn_id: str | None, turn_revision: int | None) -> None:
        sink = getattr(self, "streaming_stt_sink", None)
        if sink is None:
            return
        try:
            sink.commit_boundary(turn_id, turn_revision)
        except Exception:
            logger.exception("VAD: failed to commit the streaming STT turn boundary")

    def _combined_turn_audio(self, current_segment: np.ndarray) -> np.ndarray:
        if self._speculative_audio_prefix is None:
            return current_segment
        return np.concatenate((self._speculative_audio_prefix, current_segment))

    def _stream_diarization(self, audio: np.ndarray, vad_output: list[torch.Tensor] | None, *, active: bool) -> None:
        worker = getattr(self, "diarization_worker", None)
        if worker is None or not active:
            return
        if not self._diarization_streaming:
            # Use the iterator's actual onset buffer, including its exact
            # pre-roll. Subsequent chunks are deltas, never progressive repeats.
            onset = vad_output if vad_output else self.iterator.speech_buffer()
            if onset:
                audio = torch.cat(onset).cpu().numpy()
            self._diarization_streaming = True
        worker.append_audio(audio, self._total_samples - len(audio))

    def _speaker_pending(self, segment_samples: int) -> PendingSpeakerAttribution | None:
        worker = getattr(self, "diarization_worker", None)
        if worker is None:
            return None
        current = worker.finalize(max(0, self._total_samples - segment_samples), self._total_samples)
        self._diarization_streaming = False
        prefix = getattr(self, "_speculative_speaker_prefix", None)
        offset = (
            len(self._speculative_audio_prefix) / self.sample_rate if self._speculative_audio_prefix is not None else 0
        )
        return current.with_prefix(prefix, offset)

    def _combined_raw_turn_audio(self, current_segment: np.ndarray) -> np.ndarray:
        if self._speculative_raw_audio_prefix is None:
            return current_segment.copy()
        return np.concatenate((self._speculative_raw_audio_prefix, current_segment))

    def _short_segment_merge_window_ms(self) -> int:
        return int(getattr(self, "short_segment_merge_ms", 0))

    def _segment_duration_ms(self, segment: np.ndarray) -> float:
        return len(segment) / self.sample_rate * 1000

    def _segment_start_ms(self, segment: np.ndarray, end_ms: int) -> int:
        return max(0, end_ms - int(self._segment_duration_ms(segment)))

    def _short_segment_gap_ms(self, start_ms: int) -> float:
        if self._pending_short_segment is None:
            return float("inf")
        return max(0, start_ms - self._pending_short_segment.end_ms)

    def _can_merge_pending_short_segment(self, start_ms: int) -> bool:
        return (
            self._pending_short_segment is not None
            and self._short_segment_merge_window_ms() > 0
            and self._short_segment_gap_ms(start_ms) <= self._short_segment_merge_window_ms()
        )

    def _effective_active_speech_for_start(self, start_ms: int, active_ms: float) -> tuple[int, float]:
        # A live fragment below the noise floor never counts the held segment
        # toward the speech-start threshold, mirroring the finalization path.
        if active_ms < _SHORT_SEGMENT_MIN_FRAGMENT_MS:
            return start_ms, active_ms
        if not self._can_merge_pending_short_segment(start_ms):
            return start_ms, active_ms
        assert self._pending_short_segment is not None
        return self._pending_short_segment.start_ms, self._pending_short_segment.active_ms + active_ms

    def _merge_pending_short_segment(
        self,
        segment: np.ndarray,
        active_ms: float,
        end_ms: int,
    ) -> tuple[np.ndarray, float, int, bool]:
        start_ms = self._segment_start_ms(segment, end_ms)
        if not self._can_merge_pending_short_segment(start_ms):
            self._discard_expired_pending_short_segment(start_ms)
            return segment, active_ms, start_ms, False

        pending = self._pending_short_segment
        assert pending is not None
        # Reinsert the silence between the two segments so the stitched audio
        # keeps its acoustic gap and its length matches the audio-clock span.
        gap_samples = int(self._short_segment_gap_ms(start_ms) * self.sample_rate / 1000)
        self._pending_short_segment = None
        parts = [pending.audio]
        if gap_samples > 0:
            parts.append(np.zeros(gap_samples, dtype=segment.dtype))
        parts.append(segment)
        merged = np.concatenate(parts)
        return merged, pending.active_ms + active_ms, pending.start_ms, True

    def _hold_short_segment(self, segment: np.ndarray, active_ms: float, start_ms: int, end_ms: int) -> None:
        self._pending_short_segment = _PendingShortSegment(
            audio=segment,
            active_ms=active_ms,
            start_ms=start_ms,
            end_ms=end_ms,
        )
        logger.info(
            "VAD: holding short segment=%.0fms active=%.0fms (active_min=%sms, merge_max=%sms)",
            self._segment_duration_ms(segment),
            active_ms,
            self.min_speech_ms,
            self._short_segment_merge_window_ms(),
        )

    def _discard_pending_short_segment(self, reason: str = "expired") -> None:
        pending = self._pending_short_segment
        if pending is None:
            return
        self._pending_short_segment = None
        self._discard_streaming_utterance()
        logger.info(
            "VAD: discarding held short segment=%.0fms active=%.0fms (%s, active_min=%sms)",
            self._segment_duration_ms(pending.audio),
            pending.active_ms,
            reason,
            self.min_speech_ms,
        )

    def _discard_expired_pending_short_segment(self, next_start_ms: int | None = None) -> None:
        pending = self._pending_short_segment
        if pending is None or self._short_segment_merge_window_ms() <= 0:
            return
        reference_ms = self._audio_ms if next_start_ms is None else next_start_ms
        gap_ms = max(0, reference_ms - pending.end_ms)
        if gap_ms > self._short_segment_merge_window_ms():
            self._discard_pending_short_segment("merge window elapsed")

    def before_emit_output(self, output: VADOut) -> None:
        if isinstance(output, VADAudio):
            self._drop_superseded_vad_audio(output)

    def _drop_superseded_vad_audio(self, latest: VADAudio) -> int:
        if not hasattr(self.queue_out, "mutex") or not hasattr(self.queue_out, "queue"):
            return 0

        dropped = 0
        dropped_finals: list[tuple[str | None, int | None]] = []
        with self.queue_out.mutex:
            kept: list[Any] = []
            while self.queue_out.queue:
                queued_item = self.queue_out.queue.popleft()
                if isinstance(queued_item, VADAudio) and self._vad_audio_is_superseded(
                    queued_item,
                    latest,
                ):
                    dropped += 1
                    if queued_item.mode == "final":
                        dropped_finals.append((queued_item.turn_id, queued_item.turn_revision))
                else:
                    kept.append(queued_item)
            self.queue_out.queue.extend(kept)
            if dropped:
                self.queue_out.not_full.notify_all()

        store = getattr(self, "turn_latency_store", None)
        if store is not None:
            for turn_id, revision in dropped_finals:
                store.discard_pending_turn(turn_id, revision)

        if dropped:
            logger.debug(
                "VAD: dropped %d superseded audio chunk(s) before enqueueing turn=%s rev=%s mode=%s",
                dropped,
                latest.turn_id,
                latest.turn_revision,
                latest.mode,
            )
        return dropped

    def _vad_audio_is_superseded(self, queued_item: VADAudio, latest: VADAudio) -> bool:
        if queued_item.turn_id is None or queued_item.turn_revision is None:
            return False
        if not self.speculative_turns.is_latest(
            queued_item.turn_id,
            queued_item.turn_revision,
        ):
            return True
        return (
            queued_item.mode == "progressive"
            and queued_item.turn_id == latest.turn_id
            and queued_item.turn_revision == latest.turn_revision
        )

    def _smart_turn_timing_ms(self, audio: np.ndarray) -> tuple[int, int]:
        """Return the response grace and pre-processing delay for this endpoint."""
        analyzer = getattr(self, "smart_turn_analyzer", None)
        if analyzer is None or not self._runtime_smart_turn_enabled:
            self._last_smart_turn_status = "disabled"
            self._last_smart_turn_analysis_s = None
            return self.speculative_reopen_ms, 0

        started_at_s = time.perf_counter()
        try:
            result = analyzer.predict(audio, sample_rate=self.sample_rate)
        except Exception:
            self._last_smart_turn_status = "failed"
            self._last_smart_turn_analysis_s = max(0.0, time.perf_counter() - started_at_s)
            # A transient classifier failure falls back to the ordinary short
            # speculative window instead of delaying the response for seconds.
            logger.exception("Smart Turn inference failed; using the default speculative reopen grace")
            return self.speculative_reopen_ms, 0

        self._last_smart_turn_analysis_s = max(0.0, time.perf_counter() - started_at_s)
        if result.complete:
            self._last_smart_turn_status = "complete"
            logger.info(
                "Smart Turn: complete (p=%.3f, %.1fms); using %dms speculative reopen grace",
                result.probability,
                result.inference_ms,
                self.speculative_reopen_ms,
            )
            return self.speculative_reopen_ms, 0

        processing_delay_ms = min(self.smart_turn_incomplete_delay_ms, self.smart_turn_max_wait_ms)
        self._last_smart_turn_status = "incomplete"
        logger.info(
            "Smart Turn: incomplete (p=%.3f, %.1fms); using %dms speculative reopen grace "
            "and delaying processing by %dms",
            result.probability,
            result.inference_ms,
            self.smart_turn_max_wait_ms,
            processing_delay_ms,
        )
        return self.smart_turn_max_wait_ms, processing_delay_ms

    def process(self, audio_chunk: VADIn) -> Iterator[VADOut]:
        if isinstance(audio_chunk, ManualAudioCommit):
            yield from self._manual_commit(audio_chunk.runtime_config)
            return
        runtime_config = audio_chunk[1] if isinstance(audio_chunk, tuple) else None
        raw_audio = audio_chunk[0] if isinstance(audio_chunk, tuple) else audio_chunk
        self._apply_runtime_turn_detection(runtime_config)
        if not self.should_listen.is_set():
            return
        self._remember_raw_audio(raw_audio)
        processed_audio = self.denoiser.process_pcm16(raw_audio) if self.denoiser is not None else raw_audio
        yield from self._process_audio_chunk((processed_audio, runtime_config))

    def _remember_raw_audio(self, raw_audio: bytes) -> None:
        """Keep a bounded PCM window aligned with the processed sample cursor."""
        if not raw_audio:
            return
        sample_count = len(raw_audio) // 2
        self._raw_audio_history.extend(raw_audio[: sample_count * 2])
        excess_samples = len(self._raw_audio_history) // 2 - self._raw_audio_history_max_samples
        if excess_samples > 0:
            del self._raw_audio_history[: excess_samples * 2]
        end_sample = self._total_samples + sample_count
        self._raw_audio_history_start_sample = end_sample - len(self._raw_audio_history) // 2

    def _raw_audio_for_segment(self, end_sample: int, sample_count: int) -> np.ndarray | None:
        start_sample = end_sample - sample_count
        history_end_sample = self._raw_audio_history_start_sample + len(self._raw_audio_history) // 2
        if start_sample < self._raw_audio_history_start_sample or end_sample > history_end_sample:
            return None
        start = (start_sample - self._raw_audio_history_start_sample) * 2
        stop = start + sample_count * 2
        pcm = np.frombuffer(self._raw_audio_history[start:stop], dtype="<i2")
        return pcm.astype(np.float32) / 32768.0

    @staticmethod
    def _audio_level_stats(audio: np.ndarray | None) -> tuple[float | None, float | None]:
        if audio is None or not audio.size:
            return None, None
        values = np.asarray(audio, dtype=np.float32).reshape(-1)
        return float(np.sqrt(np.mean(np.square(values)))), float(np.max(np.abs(values)))

    def _process_audio_chunk(self, audio_chunk: VADIn) -> Iterator[VADOut]:
        runtime_config = None
        if isinstance(audio_chunk, tuple):
            audio_chunk, runtime_config = audio_chunk
        self._apply_runtime_turn_detection(runtime_config)

        # Normal listening mode
        audio_int16 = np.frombuffer(audio_chunk, dtype=np.int16)
        if audio_int16.size == 0:
            return
        self._log_chunks += 1
        self._total_samples += len(audio_int16)
        audio_float32 = int2float(audio_int16)
        was_triggered = self.iterator.triggered
        received_at_s = time.perf_counter()
        vad_output = self.iterator(torch.from_numpy(audio_float32))
        decision_at_s = time.perf_counter()
        is_triggered_now = self.iterator.triggered

        if (
            getattr(self, "streaming_stt_sink", None) is not None
            or getattr(self, "diarization_worker", None) is not None
        ) and self._pending_short_segment is not None:
            # Expiry follows the new segment's start, not the advancing clock
            # while it is speaking. Clear rejected PCM before forwarding more.
            if vad_output:
                duration_ms = sum(len(chunk) for chunk in vad_output) / self.sample_rate * 1000
            elif is_triggered_now:
                duration_ms = self._speech_buffer_duration_ms()
            else:
                duration_ms = 0.0
            self._discard_expired_pending_short_segment(max(0, self._audio_ms - int(duration_ms)))

        # Keep the triggering chunk, trailing silence, and bounded gaps between
        # held fragments. Already-streamed gap audio is never sent as padding again.
        self._stream_audio_chunk(
            audio_chunk,
            speech_active=was_triggered
            or is_triggered_now
            or bool(vad_output)
            or self._pending_short_segment is not None,
        )

        self._stream_diarization(
            audio_float32,
            vad_output,
            active=was_triggered or is_triggered_now or bool(vad_output) or self._pending_short_segment is not None,
        )

        # Deferred speech_started: only emit once active VAD speech reaches the valid speech threshold.
        if is_triggered_now and not self._speech_started_emitted:
            segment_samples = sum(len(t) for t in self.iterator.buffer)
            segment_duration_ms = segment_samples / self.sample_rate * 1000
            active_speech_duration_ms = self._current_active_speech_duration_ms()
            speech_buffer_duration_ms = self._speech_buffer_duration_ms()
            start_ms = max(0, self._audio_ms - int(speech_buffer_duration_ms))
            effective_start_ms, effective_active_speech_duration_ms = self._effective_active_speech_for_start(
                start_ms,
                active_speech_duration_ms,
            )
            self.speculative_turns.speech_candidate_started(effective_start_ms)
            active_speech_min_ms = self._active_speech_min_ms(effective_start_ms)
            accepted = effective_active_speech_duration_ms >= active_speech_min_ms
            stitched = effective_active_speech_duration_ms > active_speech_duration_ms
            if self._should_score_new_turn(effective_start_ms, stitched=stitched):
                confident_ms = getattr(self.iterator, "confident_speech_samples", 0) / self.sample_rate * 1000
                score, idle_s = self._new_turn_score(active_speech_duration_ms, confident_ms, effective_start_ms)
                accepted = score >= 1.0
                if accepted:
                    logger.info(
                        "VAD: new-turn score=%.2f (active=%.0fms, confident=%.0fms, idle=%.0fs)",
                        score,
                        active_speech_duration_ms,
                        confident_ms,
                        idle_s,
                    )
            if accepted:
                turn_id, turn_revision, reopened = self._ensure_turn_for_speech_start(effective_start_ms)
                self._speech_started_emitted = True
                self._log_speech_starts += 1
                logger.info(
                    "Speech started (confirmed, active=%.0fms, min=%.0fms, segment=%.0fms, turn=%s rev=%s)",
                    effective_active_speech_duration_ms,
                    active_speech_min_ms,
                    segment_duration_ms,
                    turn_id,
                    turn_revision,
                )
                if self.text_output_queue:
                    self.text_output_queue.put(
                        SpeechStartedEvent(
                            audio_start_ms=effective_start_ms,
                            turn_id=turn_id,
                            turn_revision=turn_revision,
                            reopened=reopened,
                        )
                    )
                self._notify_streaming_turn(turn_id, turn_revision)
        elif not is_triggered_now and vad_output is None:
            self._discard_expired_pending_short_segment()

        # Log a summary once per second instead of every chunk
        now = time.time()
        if now - self._last_log_time >= 1.0:
            state = "SPEAKING" if is_triggered_now else "silent"
            logger.debug(
                f"VAD: {self._log_chunks} chunks/s | {state} | "
                f"starts={self._log_speech_starts} ends={self._log_speech_ends} progressive={self._log_progressive_yields}"
            )
            self._log_chunks = 0
            self._log_speech_starts = 0
            self._log_speech_ends = 0
            self._log_progressive_yields = 0
            self._last_log_time = now

        # Emit requested snapshots or finalize a detected speech segment.
        yield from self._process_realtime(vad_output, runtime_config, received_at_s, decision_at_s)

    def _process_realtime(
        self,
        vad_output: list[torch.Tensor] | None,
        runtime_config: RuntimeConfig | None = None,
        received_at_s: float | None = None,
        decision_at_s: float | None = None,
    ) -> Iterator[VADOut]:
        """Emit cumulative progressive snapshots and handle detected speech ends."""
        window_samples = getattr(self, "transcription_window_samples", None)
        # Within a segment the turn grows by at most the audio received, so
        # window-only checks skip recounting the whole buffer until one can be due.
        window_check = window_samples is not None and self._total_samples >= self._window_check_after_samples
        # Check if we're currently in a speech segment.
        if (
            (self.enable_realtime_transcription or window_check)
            and self.speaker_gate is None
            and hasattr(self.iterator, "buffer")
            and len(self.iterator.buffer) > 0
        ):
            current_time = time.time()
            duration_ms = self._speech_buffer_duration_ms()
            segment_samples = round(duration_ms * self.sample_rate / 1000)
            prefix_samples = len(self._speculative_audio_prefix) if self._speculative_audio_prefix is not None else 0
            turn_samples = prefix_samples + segment_samples
            window_due = window_samples is not None and (
                turn_samples >= self._last_window_snapshot_samples + window_samples
            )
            if window_samples is not None and not window_due:
                self._window_check_after_samples = (
                    self._total_samples + self._last_window_snapshot_samples + window_samples - turn_samples
                )
            progressive_pause = self._progressive_processing_pause(duration_ms)

            # Yield accumulated audio periodically while speaking
            if window_due or (
                self.enable_realtime_transcription and (current_time - self.last_process_time) >= progressive_pause
            ):
                array = torch.cat(self.iterator.speech_buffer()).cpu().numpy()
                duration_ms = len(array) / self.sample_rate * 1000
                active_speech_duration_ms = self._current_active_speech_duration_ms()
                start_ms = max(0, self._audio_ms - int(duration_ms))

                admitted = active_speech_duration_ms >= self._active_speech_min_ms(start_ms)
                if getattr(self, "min_confident_speech_ms", 0) > 0:
                    admitted = self._speech_started_emitted
                if admitted:
                    self._log_progressive_yields += 1
                    logger.debug(
                        "VAD: yielding progressive audio (segment=%.0fms, active=%.0fms, interval=%.2fs)",
                        duration_ms,
                        active_speech_duration_ms,
                        progressive_pause,
                    )
                    turn_id, turn_revision = self._current_turn_metadata()
                    self._last_window_snapshot_samples = turn_samples
                    yield VADAudio(
                        audio=self._combined_turn_audio(array),
                        runtime_config=runtime_config,
                        mode="progressive",
                        turn_id=turn_id,
                        turn_revision=turn_revision,
                    )
                    self.last_process_time = current_time

        # Handle end of speech
        if vad_output is not None:
            # A new prefix or stitched segment can outgrow received audio.
            self._window_check_after_samples = 0
            if len(vad_output) == 0:
                logger.info("VAD: phantom trigger (empty buffer), closing speech pair")
                if self._speech_started_emitted and self.text_output_queue:
                    turn_id, turn_revision = self._current_turn_metadata()
                    self.text_output_queue.put(
                        SpeechStoppedEvent(
                            audio_end_ms=self._audio_ms,
                            turn_id=turn_id,
                            turn_revision=turn_revision,
                            discarded=True,
                        )
                    )
                if self._speech_started_emitted:
                    self.speculative_turns.segment_discarded()
                else:
                    self.speculative_turns.speech_candidate_cancelled()
                self._speech_started_emitted = False
                if self._pending_short_segment is None:
                    self._discard_streaming_utterance()
                self._discard_expired_pending_short_segment()
                return

            array = torch.cat(vad_output).cpu().numpy()
            end_ms = self._audio_ms
            raw_active_ms = self._last_utterance_active_speech_duration_ms()
            active_speech_duration_ms = raw_active_ms
            stitched_short_segment = False
            # Fragments below the noise floor never merge with or replace a
            # held segment; the pending segment's own expiry handles it.
            if raw_active_ms >= _SHORT_SEGMENT_MIN_FRAGMENT_MS:
                array, active_speech_duration_ms, start_ms, stitched_short_segment = self._merge_pending_short_segment(
                    array,
                    active_speech_duration_ms,
                    end_ms,
                )
            else:
                start_ms = self._segment_start_ms(array, end_ms)
            duration_ms = self._segment_duration_ms(array)
            min_active_ms = 0.0 if self._speech_started_emitted else self._active_speech_min_ms(start_ms)

            duration_exceeds_limit = duration_ms > self.max_speech_ms
            too_little_speech = active_speech_duration_ms < min_active_ms
            # A new turn can be scored on how confident its speech was instead of on active time
            # alone. Continuations and stitched fragments keep the plain active-time rule.
            if self._should_score_new_turn(start_ms, stitched=stitched_short_segment):
                confident_ms = self._last_utterance_confident_speech_duration_ms()
                score, idle_s = self._new_turn_score(raw_active_ms, confident_ms, start_ms)
                too_little_speech = score < 1.0
                logger.info(
                    "VAD: new-turn score=%.2f (active=%.0fms, confident=%.0fms, idle=%.0fs)",
                    score,
                    raw_active_ms,
                    confident_ms,
                    idle_s,
                )
            if too_little_speech or duration_exceeds_limit:
                held_for_merge = False
                if (
                    self._short_segment_merge_window_ms() > 0
                    and raw_active_ms >= _SHORT_SEGMENT_MIN_FRAGMENT_MS
                    and too_little_speech
                    and duration_ms <= self.max_speech_ms
                ):
                    self._hold_short_segment(array, active_speech_duration_ms, start_ms, end_ms)
                    held_for_merge = True
                else:
                    turn_id, turn_revision = self._current_turn_metadata()
                    logger.info(
                        "VAD: discarding segment=%.0fms active=%.0fms (active_min=%sms, segment_max=%sms, "
                        "turn=%s rev=%s speech_started=%s)",
                        duration_ms,
                        active_speech_duration_ms,
                        min_active_ms,
                        self.max_speech_ms,
                        turn_id,
                        turn_revision,
                        self._speech_started_emitted,
                    )
                if not held_for_merge and self._pending_short_segment is None:
                    self._discard_streaming_utterance()
                if self._speech_started_emitted and self.text_output_queue:
                    turn_id, turn_revision = self._current_turn_metadata()
                    self.text_output_queue.put(
                        SpeechStoppedEvent(
                            audio_end_ms=self._audio_ms,
                            turn_id=turn_id,
                            turn_revision=turn_revision,
                            discarded=True,
                        )
                    )
                if self._speech_started_emitted:
                    self.speculative_turns.segment_discarded()
                else:
                    self.speculative_turns.speech_candidate_cancelled()
                self._speech_started_emitted = False
            else:
                candidate_audio = self._combined_turn_audio(array)
                visual_ok = self.visual_gate.is_engaged()
                speaker_ok, speaker_score = (
                    self.speaker_gate.is_main_speaker(candidate_audio)
                    if self.speaker_gate is not None
                    else (True, 1.0)
                )
                if not visual_ok or not speaker_ok:
                    turn_id, turn_revision = self._current_turn_metadata()
                    logger.info(
                        "VAD: dropping unverified utterance (visual=%s, speaker_similarity=%.3f)",
                        visual_ok,
                        speaker_score,
                    )
                    if self.text_output_queue:
                        self.text_output_queue.put(
                            SpeechStoppedEvent(
                                duration_s=len(candidate_audio) / self.sample_rate,
                                audio_end_ms=end_ms,
                                turn_id=turn_id,
                                turn_revision=turn_revision,
                                discarded=True,
                            )
                        )
                        self.text_output_queue.put(
                            TranscriptionCompletedEvent(
                                transcript="",
                                turn_id=turn_id,
                                turn_revision=turn_revision,
                            )
                        )
                    self.speculative_turns.segment_discarded()
                    self._speech_started_emitted = False
                    self._speculative_audio_prefix = None
                    self._speculative_raw_audio_prefix = None
                    self._speculative_speaker_prefix = None
                    self._pending_short_segment = None
                    self._discard_streaming_utterance()
                    self.should_listen.set()
                    return
                if stitched_short_segment:
                    logger.info(
                        "VAD: stitched short segment(s) into segment=%.0fms active=%.0fms",
                        duration_ms,
                        active_speech_duration_ms,
                    )
                if not self._speech_started_emitted:
                    turn_id, turn_revision, reopened = self._ensure_turn_for_speech_start(start_ms)
                    if self.text_output_queue:
                        self.text_output_queue.put(
                            SpeechStartedEvent(
                                audio_start_ms=start_ms,
                                turn_id=turn_id,
                                turn_revision=turn_revision,
                                reopened=reopened,
                                interrupt_response=False,
                            )
                        )
                    self._notify_streaming_turn(turn_id, turn_revision)
                else:
                    turn_id, turn_revision = self._current_turn_metadata()
                self._log_speech_ends += 1
                self._last_accept_audio_ms = end_ms
                logger.info(
                    "Speech soft-ended (segment=%.0fms, active=%.0fms, turn=%s rev=%s)",
                    duration_ms,
                    active_speech_duration_ms,
                    turn_id,
                    turn_revision,
                )
                # Smart Turn's grace and processing delay run from finalization, so
                # its inference and any audio enhancement happen inside both windows.
                finalized_at = time.monotonic()
                analysis_audio = self._combined_raw_turn_audio(array)
                reopen_grace_ms, processing_delay_ms = self._smart_turn_timing_ms(analysis_audio)
                store = getattr(self, "turn_latency_store", None)
                tracker = store.get_or_create_for_turn(turn_id, turn_revision) if store is not None else None
                speech_end_at_s = None
                speech_end_sample = getattr(self.iterator, "last_speech_end_sample", None)
                if speech_end_sample is not None and received_at_s is not None and decision_at_s is not None:
                    # Estimate speech end from the final chunk's sample-to-clock anchor.
                    # This excludes upstream queue/network delay, not VAD or Smart Turn work.
                    speech_end_at_s = received_at_s - max(0, self._total_samples - speech_end_sample) / self.sample_rate
                    if tracker is not None:
                        tracker.vad_decision_s = max(0.0, decision_at_s - speech_end_at_s)
                if tracker is not None:
                    tracker.smart_turn_status = self._last_smart_turn_status
                    tracker.smart_turn_analysis_s = self._last_smart_turn_analysis_s
                    if tracker.smart_turn_status != "disabled":
                        tracker.smart_turn_grace_s = reopen_grace_ms / 1000.0
                        tracker.smart_turn_processing_delay_s = processing_delay_ms / 1000.0
                        tracker.smart_turn_wait_s = 0.0
                raw_segment = self._raw_audio_for_segment(self._total_samples, len(array))
                raw_rms, raw_peak = self._audio_level_stats(raw_segment)
                denoised_rms, denoised_peak = self._audio_level_stats(array)
                if self.audio_enhancement:
                    array = self._apply_audio_enhancement(array)
                output_array = self._combined_turn_audio(array)
                logger.info(
                    "VAD final audio turn=%s rev=%s start_ms=%d end_ms=%d samples=%d duration=%.3fs "
                    "raw_rms=%s raw_peak=%s processed_rms=%s processed_peak=%s denoiser=%s raw_aligned=%s",
                    turn_id,
                    turn_revision,
                    start_ms,
                    end_ms,
                    len(array),
                    len(array) / self.sample_rate,
                    "na" if raw_rms is None else f"{raw_rms:.4f}",
                    "na" if raw_peak is None else f"{raw_peak:.4f}",
                    "na" if denoised_rms is None else f"{denoised_rms:.4f}",
                    "na" if denoised_peak is None else f"{denoised_peak:.4f}",
                    self.denoiser is not None,
                    raw_segment is not None,
                )
                speaker_pending = self._speaker_pending(len(array))
                combined_duration_s = len(output_array) / self.sample_rate
                if self.text_output_queue:
                    self.text_output_queue.put(
                        SpeechStoppedEvent(
                            duration_s=combined_duration_s,
                            audio_end_ms=end_ms,
                            turn_id=turn_id,
                            turn_revision=turn_revision,
                        )
                    )
                self._speculative_audio_prefix = output_array
                self._speculative_speaker_prefix = speaker_pending
                self._speculative_raw_audio_prefix = analysis_audio
                # The grace only delays response commits. Resumed speech
                # follows the existing candidate/revision flow and makes
                # this revision stale before assistant output is released.
                self.speculative_turns.segment_finalized(
                    end_ms,
                    output_hold_ms=reopen_grace_ms,
                    processing_delay_ms=processing_delay_ms,
                    finalized_at=finalized_at,
                )
                # Queue the provider boundary before yielding downstream. The
                # next microphone chunk can then never overtake this commit.
                self._commit_streaming_turn(turn_id, turn_revision)
                yield VADAudio(
                    audio=output_array,
                    speaker_pending=speaker_pending,
                    runtime_config=runtime_config,
                    mode="final",
                    turn_id=turn_id,
                    turn_revision=turn_revision,
                    # Consumers count this from message creation: pass what remains.
                    processing_delay_s=max(0.0, finalized_at + processing_delay_ms / 1000.0 - time.monotonic()),
                    speech_end_at_s=speech_end_at_s,
                )
                self.last_process_time = 0.0
                self._speech_started_emitted = False

    def _progressive_processing_pause(self, duration_ms: float) -> float:
        base_pause = max(0.0, self.realtime_processing_pause)
        duration_s = duration_ms / 1000.0
        if duration_s < 8.0:
            multiplier = 1.0
        elif duration_s < 15.0:
            multiplier = 2.0
        elif duration_s < 30.0:
            multiplier = 4.0
        else:
            multiplier = 6.0
        return min(base_pause * multiplier, 2.0)

    def _apply_audio_enhancement(self, array: np.ndarray) -> np.ndarray:
        """Apply audio enhancement if enabled."""
        import torchaudio

        if self.sample_rate != self.df_state.sr():
            audio_float32 = torchaudio.functional.resample(
                torch.from_numpy(array),
                orig_freq=self.sample_rate,
                new_freq=self.df_state.sr(),
            )
            enhanced = enhance(
                self.enhanced_model,
                self.df_state,
                audio_float32.unsqueeze(0),
            )
            enhanced = torchaudio.functional.resample(
                enhanced,
                orig_freq=self.df_state.sr(),
                new_freq=self.sample_rate,
            )
        else:
            enhanced = enhance(self.enhanced_model, self.df_state, torch.from_numpy(array))
        return enhanced.numpy().squeeze()

    def on_session_end(self):
        if self.denoiser is not None:
            self.denoiser.reset()
        if self.speaker_gate is not None:
            self.speaker_gate.reset_session()
        if hasattr(self.visual_gate, "set_engaged"):
            self.visual_gate.set_engaged(True)
        worker = getattr(self, "diarization_worker", None)
        if worker is not None:
            worker.reset_session()
        self._diarization_streaming = False
        self._speculative_speaker_prefix = None
        streaming_stt_sink = getattr(self, "streaming_stt_sink", None)
        if streaming_stt_sink is not None:
            streaming_stt_sink.cancel_session()
        self._streaming_pre_speech.clear()
        self.iterator.reset_states()
        self.iterator.threshold = self._configured_threshold
        self.iterator.min_silence_samples = self._configured_min_silence_samples
        self._last_turn_detection = None
        self._manual_turn_detection = False
        self._manual_commit_flushing = False
        self._runtime_smart_turn_enabled = self._smart_turn_default_enabled
        self.smart_turn_max_wait_ms = self._configured_smart_turn_max_wait_ms
        self.smart_turn_incomplete_delay_ms = self._configured_smart_turn_incomplete_delay_ms
        if self.smart_turn_analyzer is not None:
            self.smart_turn_analyzer.threshold = self._configured_smart_turn_threshold
        self.speculative_turns.configure_reopen(self._default_unanswered_reopen_ms)
        self._pending_short_segment = None
        self.iterator.buffer = []
        self.last_process_time = 0.0
        self._total_samples = 0
        self._raw_audio_history.clear()
        self._raw_audio_history_start_sample = 0
        self._last_accept_audio_ms = 0
        self._speech_started_emitted = False
        self._speculative_audio_prefix = None
        self._last_window_snapshot_samples = 0
        self._window_check_after_samples = 0
        self._speculative_raw_audio_prefix = None
        self.speculative_turns.reset()
        self.should_listen.set()
        logger.debug("VAD session state reset")

    def cleanup(self) -> None:
        if self.denoiser is not None:
            self.denoiser.close()

    @property
    def min_time_to_debug(self) -> float:
        return 0.00001
