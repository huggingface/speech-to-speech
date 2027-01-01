from typing import Any

from openai.types.realtime import RealtimeSessionCreateRequest
from openai.types.realtime.realtime_audio_config import RealtimeAudioConfig
from openai.types.realtime.realtime_audio_config_input import RealtimeAudioConfigInput
from openai.types.realtime.realtime_audio_config_output import RealtimeAudioConfigOutput
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator

from speech_to_speech.api.openai_realtime.reasoning import SessionRequest
from speech_to_speech.LLM.chat import Chat
from speech_to_speech.utils.request_tracing import safe_identifier

# OpenAI Realtime ``reasoning.effort`` levels, plus ``none`` so clients can also
# switch reasoning off on providers that support it (e.g. gpt-5.x, HF router).
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")

SEMANTIC_VAD_EAGERNESS_PRESETS: dict[str, tuple[float, int]] = {
    "low": (0.78, 2800),
    "medium": (0.60, 1800),
    "auto": (0.60, 1800),
    "high": (0.42, 900),
}


def reasoning_effort_of(params: Any) -> str | None:
    """Read ``reasoning.effort`` from a Realtime session or response config.

    Events parsed by the service carry it as a plain dict (see ``reasoning.py``);
    a config built from the SDK's own classes carries a model. Handle both.
    """
    reasoning = getattr(params, "reasoning", None) if params is not None else None
    if reasoning is None:
        return None
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else getattr(reasoning, "effort", None)
    return effort or None


def validate_reasoning(params: Any) -> str | None:
    """Return an error message when ``params.reasoning`` is malformed, else ``None``."""
    reasoning = getattr(params, "reasoning", None) if params is not None else None
    if reasoning is None:
        return None
    if isinstance(reasoning, dict):
        effort = reasoning.get("effort")
    elif isinstance(reasoning, BaseModel):
        effort = getattr(reasoning, "effort", None)
    else:
        return "reasoning must be an object."
    if effort is not None and effort not in REASONING_EFFORTS:
        return f"Invalid reasoning.effort {effort!r}; expected one of: {', '.join(REASONING_EFFORTS)}."
    return None


def _turn_detection_of(params: Any) -> Any:
    audio = getattr(params, "audio", None) if params is not None else None
    input_audio = getattr(audio, "input", None) if audio is not None else None
    return getattr(input_audio, "turn_detection", None) if input_audio is not None else None


def _turn_detection_value(td: Any, name: str) -> Any:
    if td is None:
        return None
    return td.get(name) if isinstance(td, dict) else getattr(td, name, None)


def _extract_turn_detection_update(update: BaseModel) -> tuple[bool, Any]:
    """Return ``(present, raw_value)`` from either GA or legacy beta path."""
    if "audio" in update.model_fields_set and update.audio is not None:
        audio = update.audio
        if "input" in getattr(audio, "model_fields_set", set()) and audio.input is not None:
            input_audio = audio.input
            if "turn_detection" in getattr(input_audio, "model_fields_set", set()):
                return True, input_audio.turn_detection
    extra = getattr(update, "model_extra", None) or {}
    if isinstance(extra, dict) and "turn_detection" in extra:
        return True, extra["turn_detection"]
    return False, None


def normalize_turn_detection(td: Any) -> dict[str, Any] | None:
    """Normalize a GA or legacy beta ``turn_detection`` value to a dict or ``None``."""
    if td is None:
        return None
    data = td.model_dump(exclude_none=True) if isinstance(td, BaseModel) else dict(td)
    td_type = data.get("type")
    if td_type == "none":
        return None
    if td_type is not None:
        data["type"] = td_type
    if "threshold" in data and data["threshold"] is not None:
        data["threshold"] = max(0.0, min(1.0, float(data["threshold"])))
    if "silence_duration_ms" in data and data["silence_duration_ms"] is not None:
        data["silence_duration_ms"] = max(100, int(data["silence_duration_ms"]))
    if "eagerness" in data and isinstance(data["eagerness"], str):
        eagerness = data["eagerness"].strip().lower()
        if eagerness in SEMANTIC_VAD_EAGERNESS_PRESETS:
            data["eagerness"] = eagerness
    return data


def validate_false_interruption(params: Any, *, transcribes_speech: bool = True) -> str | None:
    """Return an error message when per-session false-interruption options are invalid."""
    td = _turn_detection_of(params)
    if td is None:
        return None
    min_words = _turn_detection_value(td, "min_interruption_words")
    if min_words is not None and (isinstance(min_words, bool) or not isinstance(min_words, int) or min_words < 0):
        return "turn_detection.min_interruption_words must be a non-negative integer."
    if min_words and not transcribes_speech:
        return "turn_detection.min_interruption_words requires a server with speech-to-text."
    timeout_ms = _turn_detection_value(td, "false_interruption_timeout_ms")
    if timeout_ms is not None and (isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms <= 0):
        return "turn_detection.false_interruption_timeout_ms must be a positive integer."
    return None


def resolve_reasoning_effort(runtime_config: Any, response: Any = None) -> str | None:
    """Effective per-request effort: ``response.create`` overrides the session.

    ``None`` means the client set nothing and the backend's startup default applies.
    """
    session = getattr(runtime_config, "session", None) if runtime_config is not None else None
    return reasoning_effort_of(response) or reasoning_effort_of(session)


def _apply_update(current: BaseModel, update: BaseModel) -> None:
    """Apply explicitly-set fields from *update* onto *current* in-place,
    recursing into nested BaseModel children so partial nested updates
    don't overwrite unset fields.

    Only fields present in update.model_fields_set (i.e. actually
    sent by the client) are considered.
    """
    for field_name in update.model_fields_set:
        new_val = getattr(update, field_name)
        old_val = getattr(current, field_name, None)
        if isinstance(new_val, BaseModel) and isinstance(old_val, BaseModel):
            _apply_update(old_val, new_val)
        else:
            setattr(current, field_name, new_val)


class RuntimeConfig(BaseModel):
    """
    Shared mutable configuration written by the RealtimeService on
    session.update and read by pipeline handlers (VAD, LLM, TTS) during
    processing.  Python's GIL makes simple attribute reads/writes atomic,
    so no explicit locking is needed for primitive values.

    The canonical state lives in 'session' (a full
    'RealtimeSessionCreateRequest').
    """

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    chat: Chat = Field(default_factory=lambda: Chat(10))
    session: SessionRequest = Field(
        default_factory=lambda: SessionRequest(type="realtime"),
        validate_default=True,
    )
    last_assistant_language: str | None = Field(default=None, exclude=True)
    _trace_session_id: str | None = PrivateAttr(default=None)

    @property
    def trace_session_id(self) -> str | None:
        """Server ownership, separate from client-editable session parameters."""
        return self._trace_session_id

    def bind_trace_session(self, session_id: str) -> None:
        """Label remote-request traces with the owning server session (set once at registration)."""
        if safe_identifier(session_id) is None:
            raise ValueError("invalid server trace session ID")
        self._trace_session_id = session_id

    @field_validator("session", mode="before")
    @classmethod
    def _accept_sdk_session(cls, v: Any) -> Any:
        return SessionRequest.of(v) if isinstance(v, RealtimeSessionCreateRequest) else v

    @field_validator("session", mode="after")
    @classmethod
    def _ensure_audio_structure(cls, v: SessionRequest) -> SessionRequest:
        """Guarantee 'audio.input' and 'audio.output' are never None."""
        if v.audio is None:
            v.audio = RealtimeAudioConfig()
        if v.audio.input is None:
            v.audio.input = RealtimeAudioConfigInput()
        if v.audio.output is None:
            v.audio.output = RealtimeAudioConfigOutput()
        return v

    @property
    def create_response_enabled(self) -> bool:
        """Whether finalized speech should automatically schedule generation.

        Preserve the existing automatic default when the flag is omitted.
        """
        assert self.session.audio is not None and self.session.audio.input is not None
        td = self.session.audio.input.turn_detection
        value = td.get("create_response") if isinstance(td, dict) else getattr(td, "create_response", None)
        return value if value is not None else True

    @property
    def interrupt_response_enabled(self) -> bool:
        """Whether barge-in should cancel an active response.

        Reads 'turn_detection.interrupt_response' from the session config,
        handling both Pydantic models ('ServerVad') and plain dicts.
        Defaults to 'True' (OpenAI API default).
        """
        assert self.session.audio is not None and self.session.audio.input is not None
        td = self.session.audio.input.turn_detection
        if td is None:
            return True
        if hasattr(td, "interrupt_response"):
            val = td.interrupt_response
        elif isinstance(td, dict):
            val = td.get("interrupt_response", True)
        else:
            return True
        return val if val is not None else True

    @property
    def min_interruption_words(self) -> int | None:
        """Per-session override for false-interruption word threshold, or ``None`` for server default."""
        val = _turn_detection_value(_turn_detection_of(self.session), "min_interruption_words")
        return val if isinstance(val, int) and not isinstance(val, bool) else None

    @property
    def false_interruption_timeout_ms(self) -> int | None:
        """Per-session override for false-interruption grace timeout (ms), or ``None`` for server default."""
        val = _turn_detection_value(_turn_detection_of(self.session), "false_interruption_timeout_ms")
        return val if isinstance(val, int) and not isinstance(val, bool) else None

    @property
    def turn_detection_mode(self) -> str:
        """Effective turn detection mode: ``"none"``, ``"semantic_vad"``, or ``"server_vad"``."""
        td = _turn_detection_of(self.session)
        if td is None:
            return "none"
        td_type = _turn_detection_value(td, "type")
        if td_type == "none":
            return "none"
        if td_type == "semantic_vad":
            return "semantic_vad"
        return "server_vad"

    @property
    def smart_turn_enabled(self) -> bool:
        """Whether Smart Turn EOT detection is active for this session."""
        return self.turn_detection_mode == "semantic_vad"

    @property
    def smart_turn_eagerness_params(self) -> tuple[float, int]:
        """Return ``(threshold, max_pause_ms)`` for the current semantic_vad eagerness."""
        eagerness = _turn_detection_value(_turn_detection_of(self.session), "eagerness")
        if isinstance(eagerness, str):
            preset = SEMANTIC_VAD_EAGERNESS_PRESETS.get(eagerness.strip().lower())
            if preset is not None:
                return preset
        return SEMANTIC_VAD_EAGERNESS_PRESETS["auto"]

    @property
    def vad_threshold(self) -> float | None:
        val = _turn_detection_value(_turn_detection_of(self.session), "threshold")
        if val is None or isinstance(val, bool):
            return None
        return max(0.0, min(1.0, float(val)))

    @property
    def vad_min_silence_ms(self) -> int | None:
        val = _turn_detection_value(_turn_detection_of(self.session), "silence_duration_ms")
        if val is None or isinstance(val, bool):
            return None
        return max(100, int(val))

    @property
    def input_audio_transcription_snapshots_enabled(self) -> bool:
        """Whether the client has opted in to replaceable speculative transcript snapshots.

        Reads 'extensions' from the session config. Defaults to 'False'.
        """
        extensions = getattr(self.session, "extensions", None)
        return (
            isinstance(extensions, (list, tuple, set))
            and "speech_to_speech.input_audio_transcription.snapshot" in extensions
        )

    @property
    def reasoning_text_enabled(self) -> bool:
        """Whether this client wants the provider's readable reasoning output."""
        extensions = getattr(self.session, "extensions", None)
        return isinstance(extensions, (list, tuple, set)) and "speech_to_speech.reasoning.delta" in extensions

    def apply_session_update(self, update: RealtimeSessionCreateRequest) -> None:
        """Merge non-None, explicitly-set fields from 'update' into the
        current 'session', preserving any fields not present in the update."""
        # ``reasoning`` arrives as a plain dict, which _apply_update would
        # replace wholesale; merge its keys so a partial object (e.g. ``{}``)
        # keeps the current effort. ``null`` still resets.
        old_reasoning = getattr(self.session, "reasoning", None)
        new_reasoning = getattr(update, "reasoning", None)
        if (
            "reasoning" in update.model_fields_set
            and isinstance(new_reasoning, dict)
            and isinstance(old_reasoning, dict)
        ):
            setattr(update, "reasoning", {**old_reasoning, **new_reasoning})
        _apply_update(self.session, update)
        has_td, raw_td = _extract_turn_detection_update(update)
        if has_td:
            assert self.session.audio is not None and self.session.audio.input is not None
            self.session.audio.input.turn_detection = normalize_turn_detection(raw_td)

    @property
    def selected_language(self) -> str | None:
        audio = self.session.audio
        input_audio = audio.input if audio is not None else None
        transcription = input_audio.transcription if input_audio is not None else None
        language = transcription.language if transcription is not None else None
        if isinstance(language, str) and language.strip().lower() == "auto":
            return "auto"
        return language
