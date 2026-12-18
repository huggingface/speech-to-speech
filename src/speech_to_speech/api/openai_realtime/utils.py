import numpy as np

from speech_to_speech.utils.pcm_resampler import StreamingFIR


class StreamingPcm16Resampler(StreamingFIR):
    """Stateful PCM16 resampler whose output is independent of chunk boundaries."""

    def __init__(self, from_rate: int, to_rate: int) -> None:
        super().__init__(from_rate, to_rate)
        self.from_rate, self.to_rate = from_rate, to_rate

    def push(self, audio_int16: bytes) -> bytes:
        """Resample complete PCM16 samples, retaining filter state across fragments."""
        if len(audio_int16) % 2:
            raise ValueError("PCM16 audio must contain complete samples")
        if not audio_int16:
            return b""
        if self._up == self._down:
            self._input_samples += len(audio_int16) // 2
            self._output_samples = self._input_samples
            return audio_int16
        samples = np.frombuffer(audio_int16, dtype="<i2")
        return self._process(samples, final=False).astype("<i2", copy=False).tobytes()

    def flush(self) -> bytes:
        """Finish with zero padding, preserving the input duration."""
        if self._up == self._down or not self._input_samples:
            return b""
        return self._process(np.empty(0, dtype=np.float64), final=True).astype("<i2", copy=False).tobytes()

    @property
    def pending_output_samples(self) -> int:
        """Number of samples withheld until the input stream is finished."""
        target = (self._input_samples * self.to_rate + self.from_rate - 1) // self.from_rate
        return max(0, target - self._output_samples)
