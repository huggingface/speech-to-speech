"""Server-VAD idle timer for `turn_detection.idle_timeout_ms`.

Once a model response has finished playing, OpenAI's Realtime server waits for
the configured idle period and, if no speech arrives, emits
`input_audio_buffer.timeout_triggered`, commits the silent segment, and creates
a response - which is what lets an agent re-engage a caller who has gone quiet.

Kept free of I/O and of any clock of its own so it can be reasoned about (and
tested) as plain arithmetic; the router supplies `now` and owns the events.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Optional

from openai.types.realtime.realtime_response_create_params import RealtimeResponseCreateParams

# Ellipses are the only pause control available: no TTS handler parses SSML, so
# break tags would be read out loud, while "..." synthesises as real silence
# (~1.2s under Pocket, against ~0.16s for a comma).
IDLE_TEMPLATES: tuple[str, ...] = (
    "So... umm... are you still there?",
    "Hmm... still with me?",
    "So... take your time... I'm still here.",
    "Umm... just checking you're still on the line.",
    "So... whenever you're ready...",
    "Hmm... did I lose you there?",
)

IDLE_NUDGE = (
    "The caller has gone silent and may have stepped away or be waiting on you. "
    "Do not repeat or rephrase your previous turn. Say exactly this, keeping the "
    "'...' pauses, and nothing more:\n{template}"
)


def idle_response_instructions(
    session_instructions: Optional[str],
    templates: Optional[Sequence[str]] = None,
    rng: Optional[random.Random] = None,
) -> str:
    """Instructions for the response created when the idle timeout fires.

    The check-in line is drawn from :data:`IDLE_TEMPLATES` rather than left to
    the model: asked to "vary the wording", a small model reliably picks the
    same phrasing every turn, so the caller hears one stock line all call.

    Per-response instructions replace the session ones rather than adding to
    them, so the session persona is carried over here explicitly - sending the
    nudge on its own would drop the agent's voice for that turn.
    """
    template = (rng or random).choice(tuple(templates) if templates else IDLE_TEMPLATES)
    nudge = IDLE_NUDGE.format(template=template)
    base = (session_instructions or "").strip()
    if not base:
        return nudge
    return f"{base}\n\n{nudge}"


def idle_response_params(
    session_instructions: Optional[str],
    templates: Optional[Sequence[str]] = None,
    rng: Optional[random.Random] = None,
) -> RealtimeResponseCreateParams:
    """Response parameters for the prompt sent when the idle timeout fires.

    Tools are suppressed with ``tool_choice="none"``: a check-in must not act
    on the caller's behalf. Left with the session tools the model answers its
    own pending question instead of the caller - seen live as the idle prompt
    invoking transferCall right after the agent had offered to transfer, which
    both ended the call and emitted a turn with no text, so no audio.

    Suppression rides on ``tool_choice`` rather than an empty ``tools`` list
    because the LLM layer resolves tools as ``response.tools if response and
    response.tools else session.tools`` - an empty list is falsy and would fall
    straight back to the session tools.
    """
    return RealtimeResponseCreateParams(
        instructions=idle_response_instructions(session_instructions, templates, rng),
        tool_choice="none",
    )


class IdleTimer:
    """Tracks a single pending idle deadline.

    Fires at most once per :meth:`arm` - the router polls in a loop, so a timer
    that stayed expired would re-trigger on every pass.
    """

    __slots__ = ("_armed_at", "_deadline")

    def __init__(self) -> None:
        self._deadline: Optional[float] = None
        self._armed_at: Optional[float] = None

    def arm(self, now: float, timeout_ms: Optional[int]) -> None:
        """Start (or restart) the countdown.

        A ``timeout_ms`` of None or non-positive leaves the timer disarmed,
        which is the common case: most sessions never set the field.
        """
        if timeout_ms is None or timeout_ms <= 0:
            self.disarm()
            return
        self._armed_at = now
        self._deadline = now + (timeout_ms / 1000.0)

    def disarm(self) -> None:
        self._deadline = None
        self._armed_at = None

    @property
    def armed(self) -> bool:
        return self._deadline is not None

    @property
    def deadline(self) -> Optional[float]:
        """Monotonic time the timer fires at, or None when disarmed or fired."""
        return self._deadline

    def expired_at(self, now: float, response_active: bool = False) -> bool:
        """True exactly once, on the first poll at or past the deadline.

        Clears only the deadline: callers fire, then build the protocol event
        from :meth:`silent_span_ms`, so the arming time has to outlive firing.

        While a response is in flight the deadline is held rather than
        consumed - the model holding the floor is not the caller going quiet,
        so that stretch must not count towards the idle window. Holding rather
        than clearing matters because a response spanning the deadline would
        otherwise swallow the timeout outright. In practice the
        response-complete path re-arms, so the window is measured afresh from
        the end of the response.
        """
        if response_active:
            return False
        if self._deadline is None or now < self._deadline:
            return False
        self._deadline = None
        return True

    def silent_span_ms(self, now: float) -> int:
        """Milliseconds since arming - the silent stretch the event reports."""
        if self._armed_at is None:
            return 0
        return max(0, int(round((now - self._armed_at) * 1000)))
