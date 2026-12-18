from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import math
import os
import wave
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from threading import Event, Lock, RLock, Thread, current_thread
from time import perf_counter
from typing import Any, Iterator, Literal

import anyio
import httpx2
import numpy as np

from speech_to_speech.pipeline.handler_types import STTIn, STTOut
from speech_to_speech.pipeline.log_context import pipeline_log_ctx
from speech_to_speech.pipeline.messages import (
    PartialTranscription,
    Transcription,
    TranscriptionFailure,
    VADAudio,
)
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.STT.base_stt_handler import BaseSTTHandler
from speech_to_speech.utils.request_tracing import HttpRequestContext, HttpRequestTrace

logger = logging.getLogger(__name__)

PIPELINE_SAMPLE_RATE = 16000
OPENAI_BASE_URL = "https://api.openai.com/v1"
# A model caught in a repetition loop writes one word until its token limit. Fast speech is
# about 25 characters per second, so only such output is this long for its audio.
RUNAWAY_CHARS_PER_SECOND = 40
RUNAWAY_MIN_CHARS = 200


def is_runaway_transcript(text: str, audio_s: float) -> bool:
    """True for more text than speech of this length could produce."""
    return len(text) > max(RUNAWAY_MIN_CHARS, RUNAWAY_CHARS_PER_SECOND * audio_s)


class TranscriptionRequestError(RuntimeError):
    """Sanitized HTTP/protocol failure safe to surface to a client."""


class TranscriptionRequestCancelled(RuntimeError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"transcription request cancelled: {reason}")


@dataclass(frozen=True)
class HttpTranscriptionResult:
    text: str
    language: str | None = None
    request_ids: tuple[str, ...] = field(default=(), repr=False, compare=False)


@dataclass
class HttpTranscriptionOperation:
    """One cancellable HTTP request, independent of endpoint capacity."""

    endpoint_url: str
    api_key: str | None
    model: str | None
    wav_bytes: bytes
    language: str | None
    response_format: str
    timeout_s: float
    extra_fields: dict[str, Any] | None = None
    trace: HttpRequestTrace | None = field(default=None, repr=False)
    speech_contexts: str | None = None
    prompt: str | None = None
    _cancelled: Event = field(default_factory=Event, init=False, repr=False)
    _transport_lock: Any = field(default_factory=Lock, init=False, repr=False)
    _cancel_reason: str = field(default="superseded", init=False, repr=False)
    _worker_loop: asyncio.AbstractEventLoop | None = field(default=None, init=False, repr=False)
    _worker_task: asyncio.Task[HttpTranscriptionResult] | None = field(default=None, init=False, repr=False)
    _worker_cancel_scope: anyio.CancelScope | None = field(default=None, init=False, repr=False)

    def run(self, cancel_check: Callable[[], bool] = lambda: False) -> HttpTranscriptionResult:
        self._raise_if_cancelled(cancel_check)
        result: Future[HttpTranscriptionResult] = Future()
        done = Event()
        worker = Thread(target=self._run_http, args=(result, done), name="stt-http-reader", daemon=True)
        worker.start()
        try:
            while not done.wait(0.05):
                self._raise_if_cancelled(cancel_check)
            self._raise_if_cancelled(cancel_check)
            return result.result()
        finally:
            if not done.is_set():
                self.cancel("shutdown")
            worker.join()

    def _run_http(self, result: Future[HttpTranscriptionResult], done: Event) -> None:
        loop: asyncio.AbstractEventLoop | None = None
        try:
            loop = asyncio.new_event_loop()
            task = loop.create_task(self._request_with_cancel_scope())
            with self._transport_lock:
                self._worker_loop = loop
                self._worker_task = task
            result.set_result(loop.run_until_complete(task))
        except asyncio.CancelledError:
            result.set_exception(TranscriptionRequestCancelled(self._cancel_reason))
        except Exception as exc:
            result.set_exception(exc)
        finally:
            with self._transport_lock:
                self._worker_loop = None
                self._worker_task = None
            try:
                if loop is not None:
                    loop.close()
            finally:
                done.set()

    def cancel(self, reason: str = "superseded") -> None:
        with self._transport_lock:
            if self._cancelled.is_set():
                return
            self._cancel_reason = reason
            self._cancelled.set()
            loop, scope = self._worker_loop, self._worker_cancel_scope
        if loop is not None and scope is not None:
            try:
                loop.call_soon_threadsafe(scope.cancel)
            except RuntimeError:
                # Completion may close the loop after the snapshot above.
                pass

    def _raise_if_cancelled(self, cancel_check: Callable[[], bool]) -> None:
        if cancel_check():
            self.cancel("superseded")
        if self._cancelled.is_set():
            raise TranscriptionRequestCancelled(self._cancel_reason)

    async def _request_with_cancel_scope(self) -> HttpTranscriptionResult:
        # A connection handoff can consume a single Task.cancel(). Keep cancellation
        # effective at later upload/read checkpoints until the request has settled.
        with anyio.CancelScope() as scope:
            with self._transport_lock:
                self._worker_cancel_scope = scope
                if self._cancelled.is_set():
                    scope.cancel()
            try:
                return await self._request_async()
            finally:
                with self._transport_lock:
                    self._worker_cancel_scope = None
        raise TranscriptionRequestCancelled(self._cancel_reason)

    async def _request_async(self) -> HttpTranscriptionResult:
        trace = self.trace
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if trace is not None:
            headers.update(trace.headers())
        client = httpx2.AsyncClient(timeout=self.timeout_s)
        try:
            if trace is not None:
                trace.dispatch()
            response = await client.post(self.endpoint_url, headers=headers, **self._request_kwargs())
            response.raise_for_status()
            result = self._parse_response(response.content, response.headers.get("content-type", ""))
            return replace(result, request_ids=(trace.request_id,)) if trace is not None else result
        except httpx2.HTTPStatusError as exc:
            raise TranscriptionRequestError(self._rejection_message(exc.response)) from exc
        except httpx2.TimeoutException as exc:
            raise TranscriptionRequestError("transcription request timed out") from exc
        except httpx2.HTTPError as exc:
            raise TranscriptionRequestError(f"transcription transport failed: {type(exc).__name__}") from exc
        finally:
            # Repeated cancellation must not interrupt release of the HTTP transport.
            with anyio.CancelScope(shield=True):
                await client.aclose()

    def _request_kwargs(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "response_format": self.response_format,
            **(self.extra_fields or {}),
        }
        if self.model:
            data["model"] = self.model
        if self.language:
            if self.model == "gpt-transcribe":
                data["languages[]"] = self.language
            else:
                data["language"] = self.language
        if self.speech_contexts:
            data["speech_contexts"] = self.speech_contexts
        if self.prompt:
            data["prompt"] = self.prompt

        return {"data": data, "files": {"file": ("audio.wav", self.wav_bytes, "audio/wav")}}

    @staticmethod
    def _rejection_message(response: httpx2.Response) -> str:
        message = f"transcription server returned HTTP {response.status_code}"
        if response.status_code == 413:
            return (
                f"{message}: request exceeds the server upload limit; use shorter transcription windows "
                "or increase the server upload limit"
            )
        if response.status_code != 400:
            return message
        try:
            payload = response.json()
        except (ValueError, UnicodeError):
            return message
        error = payload.get("error") if isinstance(payload, dict) else None
        detail = error.get("message") if isinstance(error, dict) else None
        if not isinstance(detail, str):
            return message
        # Classify known vLLM validation errors, never echo arbitrary provider text
        # (which can contain credentials, audio content, or internal server paths).
        if detail.startswith("Audio exceeds maximum allowed duration of "):
            return (
                f"{message}: audio exceeds the server duration limit; use shorter transcription windows "
                "or increase VLLM_MAX_AUDIO_DECODE_DURATION_S on the server"
            )
        if detail.startswith("Maximum file size exceeded"):
            return (
                f"{message}: audio exceeds the server file size limit; use shorter transcription windows "
                "or increase the server upload limit"
            )
        return message

    def _parse_response(self, body: bytes, content_type: str) -> HttpTranscriptionResult:
        if self.response_format == "text" or "text/plain" in content_type:
            return HttpTranscriptionResult(text=body.decode("utf-8").strip(), language=self.language)
        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TranscriptionRequestError("transcription server returned an invalid JSON response") from exc
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str):
            raise TranscriptionRequestError("transcription response is missing a string 'text' field")
        language = None
        languages = payload.get("languages")
        if isinstance(languages, list):
            for detected_language in languages:
                if isinstance(detected_language, dict) and isinstance(detected_language.get("code"), str):
                    language = detected_language["code"]
                    break
        if language is None and isinstance(payload.get("language"), str):
            language = payload["language"]
        return HttpTranscriptionResult(
            text=text,
            language=language or self.language,
        )


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"unsupported JSON constant {constant}")


def _validate_speech_contexts(speech_contexts: str) -> None:
    message = 'STT speech_contexts must be a JSON array like [{"phrases": ["word"], "boost": 3.0}]'
    try:
        contexts = json.loads(speech_contexts, parse_constant=_reject_json_constant)
    except ValueError as exc:
        raise ValueError(f"{message}: invalid JSON") from exc
    if not isinstance(contexts, list) or not contexts:
        raise ValueError(message)
    for context in contexts:
        if not isinstance(context, dict):
            raise ValueError(message)
        phrases = context.get("phrases")
        if (
            not isinstance(phrases, list)
            or not phrases
            or not all(isinstance(phrase, str) and phrase.strip() for phrase in phrases)
        ):
            raise ValueError(f"{message}: each entry needs a nonempty 'phrases' list of strings")
        if "boost" in context:
            boost = context["boost"]
            try:
                valid_boost = not isinstance(boost, bool) and isinstance(boost, (int, float)) and math.isfinite(boost)
            except OverflowError:
                valid_boost = False
            if not valid_boost:
                raise ValueError(f"{message}: 'boost' must be a number")


@dataclass(eq=False)
class _TranscriptionRequest:
    source: VADAudio
    session_generation: int
    operation: HttpTranscriptionOperation | None = None
    cancelled: bool = False
    elapsed_s: float | None = None
    trace_context: HttpRequestContext | None = None


@dataclass
class _WindowedTurn:
    """Completed, non-overlapping audio prefix; the outstanding tail stays revisable."""

    language: str | None
    end: int = 0
    fingerprint: bytes = b""
    results: list[HttpTranscriptionResult] = field(default_factory=list)


class OpenAICompatibleSTTHandler(BaseSTTHandler):
    """Per-pipeline asynchronous STT with turn and session lifecycle ownership."""

    # Bound retained utterances behind a stalled request, independently of server capacity.
    _MAX_PENDING_FINAL_REQUESTS = 8

    def setup(
        self,
        base_url: str = "http://localhost:8000/v1",
        api_key: str | None = None,
        model: str | None = "nvidia/parakeet-tdt-0.6b-v3",
        language: str | None = None,
        response_format: str = "json",
        timeout: float = 60.0,
        speculative_turns: SpeculativeTurnTracker | None = None,
        final_revision_settle_s: float = 0.0,
        gen_kwargs: dict[str, Any] | None = None,
        max_window_s: float | None = None,
        profile: str = "transcription",
        recognition_context: str = "",
        context_terms: list[str] | None = None,
        max_output_tokens: int = 384,
        instruction: str = "",
        drop_filler_only: bool = False,
        speech_contexts: str | None = None,
        prompt: str | None = None,
    ) -> None:
        if profile not in {"transcription", "nemotron"}:
            raise ValueError("OpenAI-compatible STT profile must be 'transcription' or 'nemotron'")
        if profile == "transcription" and (recognition_context or context_terms or instruction.strip()):
            raise ValueError("STT instruction and recognition context require the nemotron profile")
        if profile == "transcription" and drop_filler_only:
            raise ValueError("STT drop_filler_only requires the nemotron profile")
        if profile == "nemotron" and (speech_contexts is not None or prompt is not None):
            raise ValueError("STT speech_contexts and prompt require the transcription profile")
        if speech_contexts is not None:
            _validate_speech_contexts(speech_contexts)
        if context_terms is not None and not isinstance(context_terms, (list, tuple)):
            raise ValueError("STT context_terms must be a list of nonempty strings")
        if profile == "nemotron" and (response_format != "json" or not model or gen_kwargs):
            raise ValueError("Nemotron STT requires a model, json responses, and no gen_kwargs overrides")
        if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int) or max_output_tokens < 1:
            raise ValueError("STT max_output_tokens must be a positive integer")
        if response_format not in {"json", "text"}:
            raise ValueError("OpenAI-compatible STT response_format must be 'json' or 'text'")
        if timeout <= 0:
            raise ValueError("OpenAI-compatible STT timeout must be > 0")
        if max_window_s is not None and (not math.isfinite(max_window_s) or max_window_s < 1):
            raise ValueError("OpenAI-compatible STT max_window_s must be finite and at least 1 second")
        model = (model.strip() or None) if model else None
        language = (language.strip() or None) if language else None
        if profile == "nemotron" and model is None:
            raise ValueError("Nemotron STT requires a model")
        if model is None and language is None:
            raise ValueError("OpenAI-compatible STT requires either a model or language")

        self.base_url = base_url.rstrip("/")
        self.endpoint_url = f"{self.base_url}/audio/transcriptions"
        self.profile = profile
        self.recognition_context = recognition_context.strip()
        self.context_terms = tuple(context_terms or ())
        self.max_output_tokens = max_output_tokens
        self.instruction = instruction.strip()
        self.drop_filler_only = drop_filler_only
        self.speech_contexts = speech_contexts or None
        self.prompt = prompt or None
        if profile == "nemotron":
            from speech_to_speech.STT.nemotron_transcribe import build_prompt

            build_prompt(self.recognition_context, self.context_terms, language, self.instruction)
            self.endpoint_url = f"{self.base_url}/chat/completions"
        self.api_key = api_key
        if self.api_key is None and self.base_url == OPENAI_BASE_URL:
            self.api_key = os.getenv("OPENAI_API_KEY")
        self.model = model
        self.language = language
        self.response_format = response_format
        self.timeout = timeout
        self.speculative_turns = speculative_turns
        self.final_revision_settle_s = final_revision_settle_s
        self.gen_kwargs = gen_kwargs or {}
        self.max_window_s = max_window_s
        # Direct callers submitting progressive inputs keep their existing behavior.
        # Pipeline construction disables captions for internal window-only snapshots.
        self.window_partials_enabled = True
        self._windowed_turns: dict[str, _WindowedTurn] = {}
        self._request_lock = RLock()
        self._session_generation = 0
        self._closed = False
        self._pending_finals: deque[_TranscriptionRequest] = deque()
        self._pending_progressive: _TranscriptionRequest | None = None
        self._active: dict[str, _TranscriptionRequest] = {}
        self._workers_running: set[str] = set()
        self._progressive_thread: Thread | None = None
        self._final_thread: Thread | None = None
        self.warmup()

    def warmup(self) -> None:
        """Validate the configured transcription endpoint before accepting sessions."""
        logger.info("Warming up %s", self.__class__.__name__)
        started_at_s = perf_counter()
        self._make_operation(np.zeros(PIPELINE_SAMPLE_RATE, dtype=np.float32)).run()
        logger.info(
            "%s warmed up in %.3fs",
            self.__class__.__name__,
            perf_counter() - started_at_s,
        )

    def process(self, vad_audio: STTIn) -> Iterator[STTOut]:
        mode: Literal["progressive", "final"] = "progressive" if vad_audio.mode == "progressive" else "final"
        failed_requests: list[_TranscriptionRequest] = []
        failure_message = "transcription worker could not start"
        with self._request_lock:
            request = _TranscriptionRequest(
                vad_audio, self._session_generation, trace_context=self._trace_context(vad_audio)
            )
            if not self._request_is_current(request):
                return
            for active in self._active.values():
                if not self._request_is_current(active):
                    self._cancel_request(active, "superseded")
            self._pending_finals = deque(r for r in self._pending_finals if self._request_is_current(r))
            retained_turns = {
                r.source.turn_id
                for r in [*self._active.values(), *self._pending_finals, request, self._pending_progressive]
                if r is not None
                if r.session_generation == self._session_generation
            }
            self._windowed_turns = {k: v for k, v in self._windowed_turns.items() if k in retained_turns}
            final_requests = [*self._pending_finals]
            if "final" in self._active:
                final_requests.append(self._active["final"])
            key = self._revision_key(vad_audio)
            if key is not None and any(
                self._revision_key(r.source) == key and self._request_is_current(r) for r in final_requests
            ):
                return
            if mode == "progressive":
                # Only the latest cumulative window is useful once this lane is free.
                self._pending_progressive = request
            else:
                for progressive in (self._pending_progressive, self._active.get("progressive")):
                    if progressive is not None and progressive.source.turn_id == vad_audio.turn_id:
                        self._cancel_request(progressive, "final_received")
                if len(self._pending_finals) >= self._MAX_PENDING_FINAL_REQUESTS:
                    failed_requests = [request]
                    failure_message = "transcription queue is full"
                else:
                    self._pending_finals.append(request)
            if not failed_requests:
                try:
                    self._start_worker(mode)
                except Exception:
                    if mode == "final":
                        failed_requests = list(self._pending_finals)
                        self._pending_finals.clear()
                    else:
                        failed_requests = [request]
                        self._pending_progressive = None
        for failed in failed_requests:
            self._publish_failure(failed, failure_message)
        # The handler must remain free to process SESSION_END and new revisions.
        yield from ()

    def _start_worker(self, mode: Literal["progressive", "final"]) -> None:
        if mode in self._workers_running:
            return
        thread = Thread(target=self._worker, args=(mode,), name=f"openai-stt-{mode}", daemon=True)
        setattr(self, f"_{mode}_thread", thread)
        self._workers_running.add(mode)
        try:
            thread.start()
        except Exception:
            self._workers_running.discard(mode)
            setattr(self, f"_{mode}_thread", None)
            raise

    def _worker(self, mode: str) -> None:
        if self.pipeline_index is not None:
            pipeline_log_ctx.set(self.pipeline_index)
        try:
            while True:
                with self._request_lock:
                    if mode == "final":
                        request = self._pending_finals.popleft() if self._pending_finals else None
                    else:
                        request, self._pending_progressive = self._pending_progressive, None
                    if request is None or self._closed:
                        self._workers_running.discard(mode)
                        return
                    if not self._request_is_current(request):
                        continue
                    self._active[mode] = request
                try:
                    self._run_request(request)
                finally:
                    with self._request_lock:
                        self._active.pop(mode, None)
        finally:
            with self._request_lock:
                if getattr(self, f"_{mode}_thread") is current_thread():
                    self._workers_running.discard(mode)

    def _run_request(self, request: _TranscriptionRequest) -> None:
        source = request.source
        started_at_s = perf_counter()
        try:
            if not self._request_is_current(request):
                return
            selected = source.runtime_config.selected_language if source.runtime_config else None
            if self.max_window_s is not None:
                result = self._transcribe_windows(request, selected)
                if result is None:
                    return
            else:
                result = self._transcribe_audio(request, source.audio, selected)
        except TranscriptionRequestCancelled:
            return
        except Exception as exc:
            message = str(exc) if isinstance(exc, TranscriptionRequestError) else "transcription request failed"
            self._publish_failure(request, message)
            return

        if self.profile == "nemotron" and self.drop_filler_only:
            from speech_to_speech.STT.nemotron_transcribe import is_filler_only

            # Filter the assembled transcript without changing cached window text.
            if is_filler_only(result.text):
                result = replace(result, text="")

        output: STTOut
        if source.mode == "progressive":
            output = PartialTranscription.from_audio(source, result.text)
        else:
            output = Transcription.from_audio(source, result.text, result.language)
        elapsed = perf_counter() - started_at_s
        request.elapsed_s = elapsed
        if self._publish_output(request, output):
            if request.trace_context is not None:
                request.trace_context.accepted_stt_result(result.request_ids)
            self._last_time = elapsed
            logger.info(
                "OpenAI-compatible STT request completed turn=%s rev=%s mode=%s in %.3fs",
                source.turn_id,
                source.turn_revision,
                source.mode,
                elapsed,
            )

    def _transcribe_audio(
        self, request: _TranscriptionRequest, audio: np.ndarray, selected: str | None = None
    ) -> HttpTranscriptionResult:
        if selected is None:
            operation = self._make_operation(audio)
        else:
            operation = self._make_operation(
                audio, language=None if selected == "auto" else selected, use_setup_language=False
            )
        if request.trace_context is None:
            request.trace_context = self._trace_context(request.source)
        operation.trace = HttpRequestTrace(request.trace_context)
        with self._request_lock:
            request.operation = operation
            if not self._request_is_current(request):
                operation.cancel("superseded")
                raise TranscriptionRequestCancelled("superseded")
        result = operation.run(cancel_check=lambda: not self._request_is_current(request))
        # audio.size is what the WAV encoder writes; a mono row of shape (1, n) has len 1.
        if is_runaway_transcript(result.text, audio.size / PIPELINE_SAMPLE_RATE):
            # Fail the turn like any other bad response instead of sending the loop to the LLM.
            raise TranscriptionRequestError("transcription response is a runaway repetition")
        return result

    @staticmethod
    def _trace_context(source: VADAudio) -> HttpRequestContext:
        return HttpRequestContext(
            "stt",
            session_id=source.runtime_config.trace_session_id if source.runtime_config is not None else None,
            turn_id=source.turn_id,
            turn_revision=source.turn_revision,
            mode="progressive" if source.mode == "progressive" else "final",
        )

    @staticmethod
    def _audio_fingerprint(audio: np.ndarray) -> bytes:
        return hashlib.sha256(np.ascontiguousarray(audio).data.cast("B")).digest()

    @staticmethod
    def _window_end(audio: np.ndarray, start: int, maximum: int) -> int:
        end = start + maximum
        frame = PIPELINE_SAMPLE_RATE // 10
        left = end - min(5 * PIPELINE_SAMPLE_RATE, maximum // 4)
        count = (end - left) // frame
        if count == 0:
            return end
        frames = audio[left : left + count * frame].reshape(count, frame)
        energy = np.square(frames.astype(np.float64)).mean(axis=1)
        # The quietest frame need not be silence. Its midpoint still gives a
        # hard bound and exact sample coverage when speech has no pauses.
        return left + int(np.argmin(energy)) * frame + frame // 2

    def _transcribe_windows(
        self, request: _TranscriptionRequest, selected: str | None
    ) -> HttpTranscriptionResult | None:
        source = request.source
        audio = np.asarray(source.audio).squeeze()
        if audio.ndim != 1:
            raise ValueError("STT audio must be mono")
        language = self.language if selected is None else None if selected == "auto" else selected
        with self._request_lock:
            if not self._request_is_current(request):
                raise TranscriptionRequestCancelled("superseded")
            state = self._windowed_turns.get(source.turn_id) if source.turn_id is not None else None
            if (
                state is None
                or state.language != selected
                or len(audio) < state.end
                or (state.end and self._audio_fingerprint(audio[: state.end]) != state.fingerprint)
            ):
                # VAD's resumed prefix is normally unchanged. Enhancement or a
                # changed language hint can invalidate it: bound the recompute
                # rather than joining text recognized from different audio.
                state = _WindowedTurn(selected)
                if source.turn_id is not None:
                    self._windowed_turns[source.turn_id] = state
            start = state.end
            results = list(state.results)
        assert self.max_window_s is not None
        maximum = int(self.max_window_s * PIPELINE_SAMPLE_RATE)
        progressive = source.mode == "progressive"
        while len(audio) - start > maximum or (progressive and len(audio) - start == maximum):
            end = self._window_end(audio, start, maximum)
            result = self._transcribe_audio(request, audio[start:end], selected)
            with self._request_lock:
                if not self._request_is_current(request):
                    raise TranscriptionRequestCancelled("superseded")
                state.results.append(result)
                state.end = end
                state.fingerprint = self._audio_fingerprint(audio[:end])
            results.append(result)
            start = end
        if progressive and not self.window_partials_enabled:
            return None
        if start < len(audio):
            results.append(self._transcribe_audio(request, audio[start:], selected))
        text = ""

        def cjk(character: str) -> bool:
            # Includes fullwidth punctuation such as "\uff0c", which often precedes a quiet cut.
            return (
                "\u3000" <= character <= "\u30ff"
                or "\u3400" <= character <= "\u9fff"
                or "\uff00" <= character <= "\uffef"
            )

        for result in results:
            part = result.text.strip()
            if not part:
                continue
            # Preserve ordinary word separators; CJK text need not gain spaces
            # at the newly introduced internal boundaries, including auto mode.
            separator = "" if text and cjk(text[-1]) and cjk(part[0]) else " "
            text = f"{text}{separator if text else ''}{part}"
        detected = next((r.language for r in reversed(results) if r.language), language)
        return HttpTranscriptionResult(
            text=text,
            language=detected,
            request_ids=tuple(dict.fromkeys(request_id for result in results for request_id in result.request_ids)),
        )

    def _publish_failure(self, request: _TranscriptionRequest, message: str) -> None:
        if not self._request_is_current(request):
            return
        source = request.source
        if source.mode == "progressive":
            logger.warning(
                "OpenAI-compatible progressive STT failed turn=%s rev=%s: %s",
                source.turn_id,
                source.turn_revision,
                message,
            )
            return
        logger.error(
            "OpenAI-compatible STT failed turn=%s rev=%s: %s",
            source.turn_id,
            source.turn_revision,
            message,
        )
        self._publish_output(
            request,
            TranscriptionFailure(
                message=message,
                turn_id=source.turn_id,
                turn_revision=source.turn_revision,
                speech_stopped_at_s=source.speech_end_at_s,
            ),
        )

    def _publish_output(self, request: _TranscriptionRequest, output: STTOut) -> bool:
        # Waiting for a speculative reopen must not hold the teardown lock.
        if not self._request_is_current(request) or not self.should_emit_output(output):
            return False
        with self._request_lock:
            if not self._request_is_current(request):
                return False
            self.before_emit_output(output)
            if isinstance(output, Transcription) and request.elapsed_s is not None:
                store = getattr(self, "turn_latency_store", None)
                tracker = store.get_or_create_for_turn(output.turn_id, output.turn_revision) if store else None
                if tracker is not None:
                    tracker.record_stt(request.elapsed_s)
            self.queue_out.put(self.output_for_queue(output, request.source))
            return True

    def _request_is_current(self, request: _TranscriptionRequest) -> bool:
        with self._request_lock:
            if self._closed or self.stop_event.is_set() or request.cancelled:
                return False
            if request.session_generation != self._session_generation:
                return False
            source = request.source
            if self._is_completed_final_revision(source):
                return False
            tracker = self.speculative_turns
            return tracker is None or tracker.is_latest(source.turn_id, source.turn_revision)

    @staticmethod
    def _cancel_request(request: _TranscriptionRequest, reason: str) -> None:
        request.cancelled = True
        if request.operation is not None:
            request.operation.cancel(reason)

    def on_session_end(self) -> None:
        with self._request_lock:
            self._session_generation += 1
            self._pending_finals.clear()
            self._pending_progressive = None
            self._windowed_turns.clear()
            for request in self._active.values():
                self._cancel_request(request, "session_end")
            super().on_session_end()

    def cleanup(self) -> None:
        with self._request_lock:
            self._closed = True
            self._session_generation += 1
            self._pending_finals.clear()
            self._pending_progressive = None
            self._windowed_turns.clear()
            for request in self._active.values():
                self._cancel_request(request, "shutdown")
            workers = (self._final_thread, self._progressive_thread)
        for worker in workers:
            if worker is not None and worker is not current_thread():
                worker.join(timeout=2)

    def _make_operation(
        self,
        audio: np.ndarray,
        *,
        language: str | None = None,
        use_setup_language: bool = True,
    ) -> HttpTranscriptionOperation:
        if self.profile == "nemotron":
            from speech_to_speech.STT.nemotron_transcribe import NemotronTranscriptionOperation, build_prompt

            selected_language = self.language if use_setup_language else language
            return NemotronTranscriptionOperation(
                endpoint_url=self.endpoint_url,
                api_key=self.api_key,
                model=self.model,
                wav_bytes=self._encode_wav(audio),
                language=selected_language,
                response_format="json",
                timeout_s=self.timeout,
                prompt=build_prompt(self.recognition_context, self.context_terms, selected_language, self.instruction),
                max_output_tokens=self.max_output_tokens,
            )
        extra_fields = self.gen_kwargs.copy()
        if not use_setup_language:
            extra_fields.pop("language", None)
            extra_fields.pop("languages[]", None)
        return HttpTranscriptionOperation(
            endpoint_url=self.endpoint_url,
            api_key=self.api_key,
            model=self.model,
            wav_bytes=self._encode_wav(audio),
            language=self.language if use_setup_language else language,
            response_format=self.response_format,
            timeout_s=self.timeout,
            extra_fields=extra_fields,
            speech_contexts=self.speech_contexts,
            prompt=self.prompt,
        )

    @staticmethod
    def _encode_wav(audio: np.ndarray) -> bytes:
        waveform = np.asarray(audio).squeeze()
        if waveform.ndim != 1:
            raise ValueError(f"STT audio must be mono, got shape {waveform.shape}")
        if np.issubdtype(waveform.dtype, np.floating):
            pcm = np.clip(waveform, -1.0, 1.0)
            pcm = np.round(pcm * 32767.0).astype("<i2")
        else:
            pcm = np.clip(waveform, -32768, 32767).astype("<i2")

        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(PIPELINE_SAMPLE_RATE)
            wav.writeframes(pcm.tobytes())
        return output.getvalue()
