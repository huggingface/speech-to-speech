from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from threading import Condition
from typing import NamedTuple

logger = logging.getLogger(__name__)


class TurnPhase(str, Enum):
    LISTENING = "listening"
    SOFT_ENDED = "soft_ended"
    ANSWERING = "answering"
    CLOSED = "closed"


class TurnGateAction(str, Enum):
    ACCEPT = "accept"
    DROP = "drop"
    HOLD = "hold"


@dataclass(frozen=True)
class TurnGate:
    """Decision for turn-tagged work; a HOLD carries its monotonic deadline."""

    action: TurnGateAction
    deadline: float | None = None


class TurnOutputHeld(Exception):
    """Output reached its commit while its turn was held; keep it queued."""


_ACCEPT = TurnGate(TurnGateAction.ACCEPT)
_DROP = TurnGate(TurnGateAction.DROP)


class _TurnReference(NamedTuple):
    turn_id: str
    revision: int


class SpeculativeTurnTracker:
    """Thread-safe conversation cursor for raw-audio speculative turns."""

    _PENDING_REOPEN_HOLD_S = 2.0
    _ABORT_POLL_S = 0.02

    def __init__(self) -> None:
        self._condition = Condition()
        self._sequence = 0
        self._current: _TurnReference | None = None
        self._committed: set[_TurnReference] = set()
        # Both deadlines belong to the current revision. A pending candidate may
        # outlive its output hold until VAD confirms or cancels it.
        self._pending_reopen: float | None = None
        self._reopen_grace: float | None = None
        self._phase: TurnPhase | None = None
        self._last_final_audio_ms: int | None = None
        self._processing_deadline: float | None = None
        self._expedited_turn_id: str | None = None
        self._unanswered_reopen_ms = 7000
        self._last_response_closed_at: float | None = None
        self.wait_observer: Callable[[str, int, float, float], None] | None = None

    @property
    def phase(self) -> TurnPhase | None:
        with self._condition:
            return self._phase

    def current_turn(self) -> tuple[str | None, int | None]:
        with self._condition:
            if self._current is None:
                return None, None
            return self._current.turn_id, self._current.revision

    def configure_reopen(self, unanswered_reopen_ms: int) -> None:
        with self._condition:
            self._unanswered_reopen_ms = max(0, unanswered_reopen_ms)

    def can_reopen(self, audio_ms: int) -> bool:
        """Use streamed-audio time, not wall time, for the unanswered-turn cap."""
        with self._condition:
            return self._can_reopen_locked(audio_ms)

    def _can_reopen_locked(self, audio_ms: int) -> bool:
        return (
            self._current is not None
            and self._phase == TurnPhase.SOFT_ENDED
            and self._last_final_audio_ms is not None
            and max(0, audio_ms - self._last_final_audio_ms) <= self._unanswered_reopen_ms
        )

    def speech_candidate_started(self, audio_ms: int) -> bool:
        """Hold output while VAD checks whether a resumed fragment is speech."""
        with self._condition:
            if self._pending_reopen is not None:
                return True
            if not self._can_reopen_locked(audio_ms):
                return False
            assert self._current is not None
            return self.begin_reopen_candidate(self._current.turn_id, self._current.revision) is not None

    def speech_candidate_cancelled(self) -> None:
        with self._condition:
            if self._current is not None:
                self.cancel_reopen_candidate(self._current.turn_id)

    def has_speech_candidate(self) -> bool:
        with self._condition:
            return self._pending_reopen is not None

    def speech_started(self, audio_ms: int) -> tuple[str, int, bool]:
        """Choose a new turn or reopen the unanswered current turn atomically."""
        with self._condition:
            if self._current is not None and self._phase == TurnPhase.LISTENING:
                return self._current.turn_id, self._current.revision, False
            if self._current is not None and (self._pending_reopen is not None or self._can_reopen_locked(audio_ms)):
                turn_id, revision = self._current
                candidate = self.begin_reopen_candidate(turn_id, revision)
                if candidate is not None and self.confirm_reopen_candidate(turn_id, revision, candidate):
                    return turn_id, candidate, True
            turn_id, revision = self.start_turn()
            return turn_id, revision, False

    def segment_finalized(
        self,
        audio_ms: int,
        output_hold_ms: int = 0,
        processing_delay_ms: int = 0,
        *,
        finalized_at: float | None = None,
    ) -> None:
        """Record audio timing and both Smart Turn deadlines for this revision.

        Both windows run from *finalized_at* (``time.monotonic()``, default
        now), so Smart Turn inference after VAD finalization does not extend them.
        """
        with self._condition:
            if self._current is None or self._phase in (TurnPhase.ANSWERING, TurnPhase.CLOSED):
                return
            self._phase = TurnPhase.SOFT_ENDED
            self._last_final_audio_ms = audio_ms
            started_at = time.monotonic() if finalized_at is None else finalized_at
            self._processing_deadline = started_at + max(0, processing_delay_ms) / 1000.0
            self.start_reopen_grace(
                self._current.turn_id,
                self._current.revision,
                max(0, output_hold_ms) / 1000.0,
                started_at=started_at,
            )
            self._condition.notify_all()

    def segment_discarded(self) -> None:
        """End detected speech that VAD cannot release as a valid segment."""
        with self._condition:
            self.speech_candidate_cancelled()
            if self._phase == TurnPhase.LISTENING:
                self._phase = TurnPhase.SOFT_ENDED
                self._condition.notify_all()

    def processing_deadline(self, turn_id: str | None, revision: int | None) -> float | None:
        """Return the monotonic deadline, or None for legacy unfinalized input."""
        with self._condition:
            if turn_id is None or revision is None or self._current != (turn_id, revision):
                return None
            if turn_id == self._expedited_turn_id:
                return 0.0  # Due at once.
            return self._processing_deadline

    def expedite(self, turn_id: str | None) -> None:
        """Process this turn's speech as soon as it ends, without Smart Turn's delay.

        A reply the turn interrupted waits on its transcript, so the usual
        saving from delaying a turn that may continue is not worth the pause.
        """
        with self._condition:
            self._expedited_turn_id = turn_id
            self._condition.notify_all()

    def start_turn(self) -> tuple[str, int]:
        """Advance the conversation cursor and return the new turn metadata."""
        with self._condition:
            self._sequence += 1
            self._current = _TurnReference(f"turn_{self._sequence}", 0)
            self._phase = TurnPhase.LISTENING
            self._last_final_audio_ms = None
            self._processing_deadline = None
            self._pending_reopen = None
            self._reopen_grace = None
            logger.debug("Started speculative turn %s", self._current.turn_id)
            self._condition.notify_all()
            return self._current.turn_id, self._current.revision

    def is_latest(self, turn_id: str | None, revision: int | None) -> bool:
        if turn_id is None or revision is None:
            return True
        with self._condition:
            return self._current == (turn_id, revision) or (turn_id, revision) in self._committed

    def gate(
        self,
        turn_id: str | None,
        revision: int | None,
        *,
        hold_for_grace: bool = True,
        hold_until: float | None = None,
        commit: bool = False,
    ) -> TurnGate:
        """Decide without waiting whether turn-tagged work may proceed.

        HOLD lasts while VAD checks resumed speech, during the reopen grace
        when *hold_for_grace* is set, and until *hold_until*. Committed work
        is never held. With *commit*, ACCEPT commits the turn.
        """
        if turn_id is None or revision is None:
            return _ACCEPT
        with self._condition:
            return self._gate_locked(turn_id, revision, hold_for_grace, hold_until, commit)

    def wait_for_gate(
        self,
        turn_id: str | None,
        revision: int | None,
        *,
        hold_for_grace: bool = True,
        hold_until: float | None = None,
        commit: bool = False,
        observe_wait: bool = True,
        should_abort: Callable[[], bool] | None = None,
    ) -> bool:
        """Block a worker thread until :meth:`gate` accepts or drops the work.

        Never call this from the event loop; it waits on tracker state changes
        and falls back to the hold deadline. When *should_abort* is supplied, it
        is checked under the tracker lock before committing so cancelled work
        never marks an unheard turn as committed.
        """
        if turn_id is None or revision is None:
            return True
        with self._condition:
            grace_wait_started_at_s: float | None = None
            while True:
                if should_abort is not None and should_abort():
                    if grace_wait_started_at_s is not None and self.wait_observer is not None:
                        self.wait_observer(turn_id, revision, grace_wait_started_at_s, time.perf_counter())
                    return False
                decision = self._gate_locked(turn_id, revision, hold_for_grace, hold_until, commit)
                if decision.action is not TurnGateAction.HOLD:
                    if grace_wait_started_at_s is not None and self.wait_observer is not None:
                        self.wait_observer(turn_id, revision, grace_wait_started_at_s, time.perf_counter())
                    return decision.action is TurnGateAction.ACCEPT
                assert decision.deadline is not None
                waiting_for_grace = (
                    observe_wait
                    and hold_until is None
                    and (self._pending_reopen is None or self._pending_reopen <= time.monotonic())
                )
                if waiting_for_grace:
                    if grace_wait_started_at_s is None:
                        grace_wait_started_at_s = time.perf_counter()
                elif grace_wait_started_at_s is not None:
                    if self.wait_observer is not None:
                        self.wait_observer(turn_id, revision, grace_wait_started_at_s, time.perf_counter())
                    grace_wait_started_at_s = None
                remaining_s = max(0.0, decision.deadline - time.monotonic())
                wait_s = min(remaining_s, self._ABORT_POLL_S) if should_abort is not None else remaining_s
                self._condition.wait(wait_s)

    def start_reopen_grace(
        self,
        turn_id: str | None,
        revision: int | None,
        grace_s: float,
        *,
        started_at: float | None = None,
    ) -> None:
        if turn_id is None or revision is None or grace_s <= 0:
            return
        with self._condition:
            if self._current != (turn_id, revision) or self._phase in (TurnPhase.ANSWERING, TurnPhase.CLOSED):
                return
            deadline = (time.monotonic() if started_at is None else started_at) + grace_s
            if self._reopen_grace is None or deadline > self._reopen_grace:
                self._reopen_grace = deadline
                logger.debug(
                    "Started speculative reopen grace for turn %s revision %d: %.0fms",
                    turn_id,
                    revision,
                    grace_s * 1000,
                )
                self._condition.notify_all()

    def close(self, turn_id: str | None, revision: int | None) -> None:
        """Release committed state after a response reaches its terminal event.

        A closed turn that is still current stays answered: tool follow-ups
        and client-requested responses for it remain valid, and it cannot
        reopen. The next turn makes it stale.
        """
        # Stamped for every finished response, including ones with no user turn (a greeting).
        self._last_response_closed_at = time.monotonic()
        if turn_id is None or revision is None:
            return
        with self._condition:
            key = _TurnReference(turn_id, revision)
            if key not in self._committed:
                return
            self._committed.remove(key)
            if self._current == key:
                self._phase = TurnPhase.CLOSED
                self._processing_deadline = None
            self._condition.notify_all()

    def seconds_since_response_closed(self) -> float | None:
        """Wall-clock seconds since the last response reached its terminal event, if any."""
        closed_at = self._last_response_closed_at
        return None if closed_at is None else max(0.0, time.monotonic() - closed_at)

    def is_current_turn(self, turn_id: str | None) -> bool:
        """Return whether *turn_id* is the conversation's current turn at any revision."""
        with self._condition:
            return self._current is not None and self._current.turn_id == turn_id

    def is_committed(self, turn_id: str | None, revision: int | None = None) -> bool:
        if turn_id is None:
            return False
        with self._condition:
            if self._phase is TurnPhase.CLOSED and self._current is not None and self._current.turn_id == turn_id:
                return revision is None or self._current.revision == revision
            if revision is not None:
                return (turn_id, revision) in self._committed
            return any(reference.turn_id == turn_id for reference in self._committed)

    def begin_reopen_candidate(self, turn_id: str | None, revision: int | None) -> int | None:
        if turn_id is None or revision is None:
            return None
        with self._condition:
            if self._current != (turn_id, revision) or self._phase in (TurnPhase.ANSWERING, TurnPhase.CLOSED):
                return None
            candidate_revision = revision + 1
            if self._pending_reopen is not None:
                return candidate_revision
            self._pending_reopen = time.monotonic() + self._PENDING_REOPEN_HOLD_S
            logger.debug(
                "Started speculative reopen candidate for turn %s revision %d -> %d",
                turn_id,
                revision,
                candidate_revision,
            )
            self._condition.notify_all()
            return candidate_revision

    def confirm_reopen_candidate(
        self,
        turn_id: str | None,
        base_revision: int | None,
        candidate_revision: int | None,
    ) -> bool:
        if turn_id is None or base_revision is None or candidate_revision is None:
            return False
        with self._condition:
            if (
                self._pending_reopen is None
                or self._current != (turn_id, base_revision)
                or candidate_revision != base_revision + 1
            ):
                return False
            if self._phase in (TurnPhase.ANSWERING, TurnPhase.CLOSED):
                self._pending_reopen = None
                self._condition.notify_all()
                return False
            self._current = _TurnReference(turn_id, candidate_revision)
            self._phase = TurnPhase.LISTENING
            self._processing_deadline = None
            self._pending_reopen = None
            self._reopen_grace = None
            logger.debug(
                "Confirmed speculative reopen candidate for turn %s revision %d",
                turn_id,
                candidate_revision,
            )
            self._condition.notify_all()
            return True

    def cancel_reopen_candidate(self, turn_id: str | None, candidate_revision: int | None = None) -> None:
        if turn_id is None:
            return
        with self._condition:
            if self._pending_reopen is None or self._current is None or self._current.turn_id != turn_id:
                return
            if candidate_revision is not None and self._current.revision + 1 != candidate_revision:
                return
            self._pending_reopen = None
            logger.debug("Cancelled speculative reopen candidate for turn %s", turn_id)
            self._condition.notify_all()

    def _gate_locked(
        self,
        turn_id: str,
        revision: int,
        hold_for_grace: bool,
        hold_until: float | None,
        commit: bool,
    ) -> TurnGate:
        key = _TurnReference(turn_id, revision)
        if key in self._committed:
            return _ACCEPT
        if key != self._current:
            return _DROP
        now = time.monotonic()
        deadlines = (hold_until, self._pending_reopen, self._reopen_grace if hold_for_grace else None)
        deadline = min((end for end in deadlines if end is not None and end > now), default=None)
        if deadline is not None:
            return TurnGate(TurnGateAction.HOLD, deadline)
        if commit:
            self._committed.add(key)
            self._phase = TurnPhase.ANSWERING
            self._processing_deadline = None
            self._reopen_grace = None
            logger.debug("Committed speculative turn %s revision %d", turn_id, revision)
            self._condition.notify_all()
        return _ACCEPT

    def reset(self) -> None:
        with self._condition:
            self._sequence = 0
            self._current = None
            self._phase = None
            self._last_final_audio_ms = None
            self._processing_deadline = None
            self._expedited_turn_id = None
            self._last_response_closed_at = None
            self._committed.clear()
            self._pending_reopen = None
            self._reopen_grace = None
            self._condition.notify_all()
