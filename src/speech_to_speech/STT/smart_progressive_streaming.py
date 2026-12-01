#!/usr/bin/env python3
"""
Smart Progressive Streaming Handler

Provides frequent partial transcriptions (every 500ms) with:
- Growing window up to 15s for accuracy
- Sentence-boundary-aware window sliding for audio > 15s
- Fixed sentences + active transcription
"""

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Generator

import numpy as np


@dataclass
class PartialTranscription:
    """Result from progressive streaming."""

    fixed_text: str  # Sentences that won't change
    active_text: str  # Current partial transcription
    timestamp: float  # Current position in audio
    is_final: bool  # True if this is the last update


@dataclass
class _SentenceWindow:
    fixed_sentences: list[str] = field(default_factory=list)
    fixed_end_time: float = 0.0


class SmartProgressiveStreamingHandler:
    """
    Smart progressive streaming with sentence-aware window management.

    Strategy:
    1. Emit partial transcriptions every 500ms
    2. Use growing window (up to 15s) for better accuracy
    3. When audio > 15s, slide window using sentence boundaries:
       - Keep completed sentences as "fixed"
       - Only re-transcribe the "active" portion
    """

    def __init__(
        self,
        model: Any,
        emission_interval: float = 0.5,
        max_window_size: float = 15.0,
        sentence_buffer: float = 2.0,
    ) -> None:
        """
        Args:
            model: Parakeet model with sentence alignment
            emission_interval: Emit partial transcription every N seconds (default 500ms)
            max_window_size: Maximum window size before sliding (default 15s)
            sentence_buffer: Keep last N seconds of sentences in active window (default 2s)
        """
        self.model = model
        self.emission_interval = emission_interval
        self.max_window_size = max_window_size
        self.sentence_buffer = sentence_buffer
        self.sample_rate = 16000

        # State for incremental streaming
        self.reset()

    def reset(self) -> None:
        """Reset state for new streaming session."""
        self._window = _SentenceWindow()
        self.last_transcribed_length = 0

    @property
    def fixed_sentences(self) -> list[str]:
        return self._window.fixed_sentences

    @fixed_sentences.setter
    def fixed_sentences(self, sentences: list[str]) -> None:
        self._window.fixed_sentences = sentences

    @property
    def fixed_end_time(self) -> float:
        return self._window.fixed_end_time

    @fixed_end_time.setter
    def fixed_end_time(self, seconds: float) -> None:
        self._window.fixed_end_time = seconds

    def _decode_window(self, audio_window: np.ndarray) -> Any:
        """
        Decode an audio window and return an object with:
          - text: full transcript for the window
          - sentences: list of objects with .text and .end (seconds)
        """
        if hasattr(self.model, "decode_chunk"):
            import mlx.core as mx

            audio_mx = mx.array(audio_window, dtype=mx.float32)
            return self.model.decode_chunk(audio_mx, verbose=False)

        # nano-parakeet: use timestamps from transcribe
        result = self.model.transcribe(audio_window, timestamps=True)
        segments = result.timestamp.get("segment", []) if hasattr(result, "timestamp") else []
        sentences = [SimpleNamespace(text=seg.get("segment", "").strip(), end=seg.get("end", 0.0)) for seg in segments]
        return SimpleNamespace(text=getattr(result, "text", ""), sentences=sentences)

    def transcribe_incremental(self, audio: np.ndarray) -> PartialTranscription:
        """
        Transcribe audio incrementally (for live streaming).

        Call this repeatedly with growing audio buffer.
        Returns a single PartialTranscription for current state.
        """
        samples = len(audio)
        if samples < self.sample_rate * 0.5 or samples == self.last_transcribed_length:
            return PartialTranscription(" ".join(self.fixed_sentences), "", samples / self.sample_rate, False)
        self.last_transcribed_length = samples
        return self._transcribe_window(self._window, audio, is_final=False)

    def _transcribe_window(
        self, window: _SentenceWindow, audio: np.ndarray, *, is_final: bool, stop: int | None = None
    ) -> PartialTranscription:
        start = int(window.fixed_end_time * self.sample_rate)
        samples = audio[start:stop]
        result = self._decode_window(samples)
        duration = (len(samples) if stop is None else stop - start) / self.sample_rate
        if duration >= self.max_window_size and len(result.sentences) > 1:
            newly_fixed = []
            end = window.fixed_end_time
            for sentence in result.sentences:
                if not sentence.end < duration - self.sentence_buffer:
                    break
                newly_fixed.append(sentence.text.strip())
                end = window.fixed_end_time + sentence.end
            if newly_fixed:
                window.fixed_sentences.extend(newly_fixed)
                window.fixed_end_time = end
                result = self._decode_window(audio[int(window.fixed_end_time * self.sample_rate) : stop])

        return PartialTranscription(
            " ".join(window.fixed_sentences),
            result.text.strip(),
            (len(audio) if stop is None else stop) / self.sample_rate,
            is_final,
        )

    def transcribe_progressive(self, audio: np.ndarray) -> Generator[PartialTranscription, None, None]:
        """Decode a whole recording with independent state for this iterator."""
        window = _SentenceWindow()
        end = 0
        while end < len(audio):
            remaining = (len(audio) - end) / self.sample_rate
            final = remaining <= self.emission_interval
            end = len(audio) if final else min(len(audio), end + int(self.emission_interval * self.sample_rate))
            yield self._transcribe_window(window, audio, is_final=final, stop=end)
            if final:
                return


def demo_smart_progressive() -> None:
    """Demonstrate smart progressive streaming."""
    import time

    import soundfile as sf
    from mlx_audio.stt.generate import load_model

    print("=" * 80)
    print("SMART PROGRESSIVE STREAMING DEMO")
    print("=" * 80)
    print("\nFeatures:")
    print("  • Partial updates every 500ms")
    print("  • Growing window up to 15s")
    print("  • Sentence-aware window sliding for long audio")
    print()

    # Load model
    print("Loading model...")
    model = load_model("mlx-community/parakeet-tdt-0.6b-v3")

    # Load audio
    audio, sr = sf.read("reachy-voice-test.wav")
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        from scipy import signal

        audio = signal.resample(audio, int(len(audio) * 16000 / sr))
    audio = audio.astype(np.float32)

    # Test cases
    test_cases = [
        (audio, "Short (5.8s)"),
        (np.concatenate([audio] * 3), "Medium (17.5s) - exceeds 15s window"),
        (np.concatenate([audio] * 5), "Long (29.1s) - multiple sentence fixings"),
    ]

    for test_audio, label in test_cases:
        duration = len(test_audio) / 16000

        print(f"\n{'=' * 80}")
        print(f"TEST: {label} - Duration: {duration:.1f}s")
        print("=" * 80)

        handler = SmartProgressiveStreamingHandler(
            model,
            emission_interval=0.5,  # 500ms updates
            max_window_size=15.0,  # Max 15s window
            sentence_buffer=2.0,  # Keep 2s of sentences in active window
        )

        print("\nProgressive transcriptions (showing every 4th update for readability):")
        print()

        update_count = 0
        start_time = time.perf_counter()

        for result in handler.transcribe_progressive(test_audio):
            update_count += 1

            # Show every other update (every 1s) to keep output manageable
            if update_count % 2 == 0 or result.is_final:
                elapsed = time.perf_counter() - start_time
                marker = "FINAL" if result.is_final else f"Update {update_count}"

                print(f"[{result.timestamp:5.1f}s | {elapsed:.3f}s elapsed] {marker}:")

                if result.fixed_text:
                    print(f"  Fixed:  {result.fixed_text[:70]}...")
                print(f"  Active: {result.active_text[:70]}...")
                print()

        total_time = time.perf_counter() - start_time
        print(f"Total updates: {update_count}")
        print(f"Total time: {total_time:.3f}s ({total_time / duration:.3f}s per audio second)")

    print("\n" + "=" * 80)
    print("KEY INSIGHTS")
    print("=" * 80)
    print("""
1. Frequent updates (500ms):
   - User sees transcription building in real-time
   - Low latency feel

2. Growing window (up to 15s):
   - Better accuracy with more context
   - No arbitrary chunking for short audio

3. Sentence-aware sliding (for audio > 15s):
   - Completed sentences become "fixed"
   - Only active portion re-transcribed
   - Maintains accuracy while managing window size

4. Performance:
   - Processing happens DURING user speaking
   - Final result available immediately when user stops
    """)


if __name__ == "__main__":
    demo_smart_progressive()
