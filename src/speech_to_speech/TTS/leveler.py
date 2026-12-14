"""Optional streaming RMS leveling for mono 16 kHz PCM16 speech."""

import math

import numpy as np

from speech_to_speech.pipeline.handler_types import TTSOut
from speech_to_speech.pipeline.messages import AUDIO_RESPONSE_DONE, PIPELINE_END, AudioOutput

_SAMPLE_RATE = 16_000
_GATE_POWER = 10 ** (-50 / 10)
_CEILING = math.floor(32768 * 10 ** (-1 / 20))
_KNEE = 0.8 * _CEILING


class SpeechLeveler:
    """One instance per TTS input. Never buffer a block or modify provider audio."""

    def __init__(self, target_db: float):
        self.target_db = target_db
        self.power: float | None = None
        self.gain = 1.0

    def process(self, output: TTSOut) -> TTSOut:
        audio = output.audio if isinstance(output, AudioOutput) else output
        if isinstance(audio, bytes):
            if audio in (AUDIO_RESPONSE_DONE, PIPELINE_END) or len(audio) % 2:
                return output
            samples = np.frombuffer(audio, dtype="<i2")
        else:
            samples = audio
        if samples.dtype != np.int16 or not samples.size:
            return output

        # Bound the analysis window even for backends that yield a whole waveform.
        pcm = samples.astype(np.float64).reshape(-1)
        for start in range(0, pcm.size, 512):
            self._level(pcm[start : start + 512])
        result = np.rint(pcm).astype(np.int16).reshape(samples.shape)
        leveled = result.tobytes() if isinstance(audio, bytes) else result
        if isinstance(output, AudioOutput):
            return output.model_copy(update={"audio": leveled})
        return leveled

    def _level(self, block: np.ndarray) -> None:
        power = float(np.mean(block * block)) / 32768**2
        if power < _GATE_POWER:
            return

        # Track voiced power over 300 ms and slew gain over 80 ms. Use elapsed
        # audio time, not the number of blocks, so short tails count proportionally.
        duration = block.size / _SAMPLE_RATE
        if self.power is None:
            self.power = power
        else:
            self.power += (power - self.power) * (1 - math.exp(-duration / 0.3))
        gain_db = min(9.0, max(-2.0, self.target_db - 10 * math.log10(self.power)))
        previous = self.gain
        self.gain += (10 ** (gain_db / 20) - previous) * (1 - math.exp(-duration / 0.08))
        block *= np.linspace(previous, self.gain, block.size, endpoint=False)

        # A soft knee leaves ordinary samples untouched and bounds both polarities.
        mask = np.abs(block) > _KNEE
        peaks = block[mask]
        width = _CEILING - _KNEE
        block[mask] = np.sign(peaks) * (_KNEE + width * np.tanh((np.abs(peaks) - _KNEE) / width))
