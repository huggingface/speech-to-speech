"""Recovery from false interruptions: a reply cut by speech that proved to be noise.

Speech that starts during a reply stops playback at once, as any barge-in does.
With ``min_interruption_words`` set, the reply itself is suspended instead of
cancelled: its generation keeps running with its output held back. The
interrupting turn's own transcript then decides. With enough words the
interruption stands and the reply is dropped, and so it does with fewer when one
of them is in ``always_interrupt_words``. Otherwise the turn is closed as
unanswered and the rest of the reply is sent again as a new response.
"""

from __future__ import annotations

import re
import time
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

PIPELINE_SAMPLE_RATE = 16_000
RESUME_REWIND_MAX_MS = 600
RESUME_FADE_IN_MS = 10
# Ten minutes of 16 kHz PCM16 (19 MB). A longer reply is replayed only from its newest part.
MAX_RETAINED_AUDIO_SAMPLES = PIPELINE_SAMPLE_RATE * 600
# A reply is never kept suspended longer than this. Input that never ends, such
# as a microphone muted mid-noise, would otherwise hold it for good.
MAX_SUSPENDED_S = 30.0

_REWIND_WINDOW_MS = 20
_REWIND_STEP_MS = 10
_QUIET_RMS_THRESHOLD = 150.0
# Individual CJK characters or Unicode letter/digit words (internal apostrophes/hyphens kept).
_WORD_RE = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿]|[^\W_]+(?:['’-][^\W_]+)*")
_CJK_RE = re.compile(r"([぀-ヿ㐀-䶿一-鿿豈-﫿])")


def count_interruption_words(text: str) -> int:
    """Count spoken words across space-delimited and CJK scripts."""
    return len(_WORD_RE.findall(text)) if text else 0


def normalize_words(text: str) -> str:
    """Return the words of *text*, case-folded and separated by single spaces.

    Combining marks stay part of their word, and each CJK character is a word.
    """
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'").replace("--", " ")
    kept = (c if c.isalnum() or c in "'-" or unicodedata.category(c).startswith("M") else " " for c in text)
    words = (word.strip("'-") for word in _CJK_RE.sub(r" \1 ", "".join(kept)).split())
    return " ".join(word for word in words if word)


def contains_any_word(text: str, words: Iterable[str]) -> bool:
    """Whether *text* has one of *words* (or phrases) as whole words, in any case."""
    spoken = f" {normalize_words(text)} "
    return any(f" {normalize_words(word)} " in spoken for word in words)


def resume_rewind_samples(
    pcm: bytes | bytearray,
    cut_samples: int,
    *,
    sample_rate: int = PIPELINE_SAMPLE_RATE,
    max_rewind_ms: int = RESUME_REWIND_MAX_MS,
) -> int:
    """Rewind up to *max_rewind_ms* before *cut_samples* to a quiet word gap."""
    cut = min(max(0, cut_samples), len(pcm) // 2)
    max_rewind = max(0, int(max_rewind_ms * sample_rate / 1000))
    if cut <= 0 or max_rewind == 0:
        return cut
    if cut <= max_rewind:
        return 0
    search_start = cut - max_rewind
    win = max(1, int(_REWIND_WINDOW_MS * sample_rate / 1000))
    step = max(1, int(_REWIND_STEP_MS * sample_rate / 1000))
    region = np.frombuffer(pcm, dtype=np.int16, count=cut - search_start, offset=search_start * 2).astype(np.float32)
    if region.size < win:
        return search_start
    frames = np.lib.stride_tricks.sliding_window_view(region, win)[::step]
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    quiet = np.flatnonzero(rms <= _QUIET_RMS_THRESHOLD)
    idx = int(quiet[-1]) if quiet.size else int(np.argmin(rms))
    return search_start + idx * step + win // 2


def apply_fade_in(pcm: bytes, *, sample_rate: int = PIPELINE_SAMPLE_RATE, fade_ms: int = RESUME_FADE_IN_MS) -> bytes:
    """Apply a short linear fade-in to PCM16 mono audio to avoid splice clicks."""
    fade = min(len(pcm) // 2, max(0, int(fade_ms * sample_rate / 1000)))
    if fade <= 1:
        return pcm
    samples = np.frombuffer(pcm, dtype=np.int16).copy()
    ramp = np.linspace(0.0, 1.0, fade, endpoint=False, dtype=np.float32)
    samples[:fade] = np.round(samples[:fade].astype(np.float32) * ramp).astype(np.int16)
    return samples.tobytes()


@dataclass
class RetainedAudio:
    """Pipeline-rate PCM16 delivered for the newest assistant audio item."""

    item_id: str
    start: int = 0  # Item sample that ``pcm`` begins at.
    pcm: bytearray = field(default_factory=bytearray)
    # Parameters of the response that delivered the item. The response that
    # carries it on uses them again.
    response_params: Any = None

    @property
    def end(self) -> int:
        return self.start + len(self.pcm) // 2

    def append(self, chunk: bytes) -> None:
        self.pcm.extend(chunk)
        excess = len(self.pcm) // 2 - MAX_RETAINED_AUDIO_SAMPLES
        # Trim in blocks: dropping the head moves the whole buffer.
        if excess >= MAX_RETAINED_AUDIO_SAMPLES // 20:
            del self.pcm[: excess * 2]
            self.start += excess

    def slice(self, start: int, end: int) -> bytes:
        return bytes(self.pcm[(start - self.start) * 2 : (end - self.start) * 2]) if end > start else b""


@dataclass
class SuspendedReply:
    """A reply whose interruption is not settled yet.

    ``turn_id`` names the interrupting turn. ``item_id`` is the audio item the
    interruption cut, and ``response_key`` the generation still running behind
    it (``None`` once it had finished). With ``reissue`` nothing had been
    delivered yet, so the generation was cancelled and is requested again.
    """

    turn_id: str | None
    item_id: str | None = None
    response_key: str | None = None
    response_turn: tuple[str | None, int | None] = (None, None)
    response_params: Any = None
    next_output_sequence: int = 0
    # First item of the reply the cut item belongs to, if it carried an earlier item on.
    continues: str | None = None
    reissue: bool = False
    # Language of the speech a reissued reply answers, as its first request carried it.
    language_code: str | None = None
    # Set when the interrupting speech stops: its transcript is due by then.
    deadline: float | None = None
    # The interruption stands at the latest by then, whatever the speech does.
    give_up_at: float = field(default_factory=lambda: time.monotonic() + MAX_SUSPENDED_S)
    # The turn had too few words. The reply carries on as soon as the turn is
    # closed, which waits only for resumed speech that VAD is still checking.
    dismissed: bool = False
    # False while nothing shows that the speech cut the reply short: the server
    # took a finished reply for played, and only the client's playback report
    # can still say otherwise. Such a turn is not hurried, and is dismissed
    # only if that report comes before it is settled.
    confirmed: bool = True


def replay_plan(
    unheard: list[tuple[str, int, int]],
    cut: int,
    audio: RetainedAudio | None,
) -> list[tuple[str, bytes]] | None:
    """Return the ``(transcript, pcm)`` parts that carry an item on from sample *cut*.

    *unheard* lists the transcript not heard yet with the delivered sample
    range of its audio. Playback restarts at a quiet gap just before *cut*, so
    the first part repeats a little heard audio and has no transcript. Returns
    ``None`` when the audio after *cut* is not all retained: replaying the
    part that is would skip speech.
    """
    end = max((segment_end for _text, _start, segment_end in unheard), default=cut)
    if end <= cut:
        return [(text, b"") for text, _start, _end in unheard if text]
    if audio is None or audio.start > cut or audio.end < end:
        return None
    resume = audio.start + resume_rewind_samples(audio.pcm, cut - audio.start)
    parts = [("", audio.slice(resume, cut))] if resume < cut else []
    parts.extend((text, audio.slice(max(start, cut), segment_end)) for text, start, segment_end in unheard)
    parts = [(text, pcm) for text, pcm in parts if text or pcm]
    if resume > 0:
        first = next(index for index, (_text, pcm) in enumerate(parts) if pcm)
        parts[first] = (parts[first][0], apply_fade_in(parts[first][1]))
    return parts
