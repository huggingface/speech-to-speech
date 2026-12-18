"""Optional streaming RMS leveling for mono 16 kHz PCM16 speech."""

import math

import numpy as np

from speech_to_speech.pipeline.handler_types import TTSOut
from speech_to_speech.pipeline.messages import AUDIO_RESPONSE_DONE, PIPELINE_END, AudioOutput
from speech_to_speech.tts_level_settings import DEFAULT_ATTACK_MS, DEFAULT_MAX_GAIN_DB, DEFAULT_RELEASE_MS, level_error

_SAMPLE_RATE = 16_000
_CEILING = math.floor(32768 * 10 ** (-1 / 20))
_FRAME = 512
_ONSET_CAP_DB = 6.0
_ONSET_MARGIN_DB = 5.0
_ONSET_RELEASE = _SAMPLE_RATE // 1000  # 1 ms
_RELEASE_SECONDS = 0.070
# No lookahead into the next provider block. A peak at the very first sample
# needs immediate attenuation. Release carries across blocks.
_TIME = np.arange(_FRAME) / _SAMPLE_RATE
_ATTACK = np.exp(-_TIME / 0.002)
_RELEASE = np.exp(-_TIME / _RELEASE_SECONDS)
_RELEASE_STEP = math.exp(-1 / (_SAMPLE_RATE * _RELEASE_SECONDS))


# Fractional-delay FIRs for the three points between consecutive PCM samples.
# Evaluate just the detector at 4x, leaving the audio stream at its native rate.
_FIR = np.sinc(np.arange(-40, 41) / 4) * np.kaiser(81, 5)
_PHASES = [phase / phase.sum() for phase in (_FIR[1::4], _FIR[2::4], _FIR[3::4])]
# An upper bound from the absolute tap weights avoids unnecessary filtering.
_SAFE_PEAK = _CEILING / max(float(np.abs(phase).sum()) for phase in _PHASES)


def _peak_envelope(block: np.ndarray) -> np.ndarray:
    """Estimate sub-sample peaks using the available samples on both sides."""
    peaks = np.abs(block)
    if block.size > 1 and peaks.max() > _SAFE_PEAK:
        padded = np.pad(block, 9, mode="edge")
        between = np.maximum.reduce([np.abs(np.correlate(padded, phase, "valid")) for phase in _PHASES])
        peaks[:-1] = np.maximum(peaks[:-1], between)
        peaks[1:] = np.maximum(peaks[1:], between)
    return peaks


class SpeechLeveler:
    """One instance per TTS input. Never buffer a block or modify provider audio."""

    def __init__(
        self,
        target_db: float,
        *,
        max_gain_db: float = DEFAULT_MAX_GAIN_DB,
        attack_ms: float = DEFAULT_ATTACK_MS,
        release_ms: float = DEFAULT_RELEASE_MS,
    ):
        for name, value in (
            ("tts_level_target_db", target_db),
            ("tts_level_max_gain_db", max_gain_db),
            ("tts_level_attack_ms", attack_ms),
            ("tts_level_release_ms", release_ms),
        ):
            if error := level_error(name, value):
                raise ValueError(error)
        self.target_db = target_db
        self.max_gain_db = max_gain_db
        self.attack_s = attack_ms / 1000
        self.release_s = release_ms / 1000
        # The temporary onset lift must respect a slow release too.
        self.onset_cap_db = min(max_gain_db, _ONSET_CAP_DB * min(1.0, DEFAULT_RELEASE_MS / release_ms))
        self.power = 0.0
        self.weight = 0.0
        self.gain_db = 0.0
        self.applied_db = 0.0
        self.reduction = 0.0
        self.onset_db = 0.0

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
        for start in range(0, pcm.size, _FRAME):
            self._level(pcm[start : start + _FRAME])
        result = np.rint(pcm).astype(np.int16).reshape(samples.shape)
        leveled = result.tobytes() if isinstance(audio, bytes) else result
        if isinstance(output, AudioOutput):
            return output.model_copy(update={"audio": leveled})
        return leveled

    def _level(self, block: np.ndarray) -> None:
        duration = block.size / _SAMPLE_RATE
        power = float(np.mean(block * block)) / 32768**2

        # Energy is a proxy for speech. Freeze the estimate in likely gaps
        # and fade the correction between -45 and -35 dBFS.
        db = 10 * math.log10(max(1e-12, power))
        activity = min(1.0, max(0.0, (db + 45) / 10))
        onset_db = 0.0
        if db >= -38:
            # Normalize for observed speech duration. A weak first consonant
            # should not have the weight of an entire window.
            # If the first strong vowel is over 9 dB above the estimate,
            # discard the weak lead-in. Do not reset mid-phrase.
            if self.weight < 0.5 and power * self.weight > 8 * self.power:
                self.power = self.weight = 0.0
            alpha = -math.expm1(-duration / 0.25)
            self.power += alpha * (power - self.power)
            self.weight += alpha * (1 - self.weight)
            level = 10 * math.log10(self.power / self.weight)
            desired = min(self.max_gain_db, max(-2.0, self.target_db - level))
            # Attack turns down louder speech. Release restores gain as it
            # gets quieter. Both control the RMS stage only.
            tau = self.attack_s if desired < self.gain_db else self.release_s
            change = (desired - self.gain_db) * -math.expm1(-duration / tau)
            # Bound the slopes even for very short time constants.
            self.gain_db += min(16 * duration, max(-30 * duration, change))

            # Restrict the extra gain to the first ~400 ms of active speech.
            if self.weight < 0.8 and 0 <= self.gain_db < self.onset_cap_db:
                onset_db = self._onset_lift(block, db, level)

        # Return to unity at a zero if possible. Otherwise crossfade even
        # into quiet blocks, respecting the duration of short fragments.
        if activity == 0 and (block[0] == 0 or (self.applied_db == 0 and self.onset_db == 0)):
            self.applied_db = self.onset_db = 0.0
            self.reduction *= math.exp(-duration / _RELEASE_SECONDS)
            return
        change = self.gain_db * activity - self.applied_db
        end_db = self.applied_db + change * min(1.0, duration / 0.020)
        ramp = np.linspace(self.applied_db, end_db, block.size, endpoint=False)
        if self.onset_db or onset_db:
            # Keep the normal ramp independent. If a loud vowel follows,
            # release the temporary gain in 1 ms, even across short blocks.
            if db >= self.target_db - _ONSET_MARGIN_DB:
                n = min(block.size, _ONSET_RELEASE)
                change = -min(self.onset_db, _ONSET_CAP_DB * n / _ONSET_RELEASE)
            else:
                # A full 6 dB lift takes at least 50 ms to rise and 25 ms to fall.
                n = block.size
                change = min(120 * duration, max(-240 * duration, onset_db - self.onset_db))
            ramp[:n] += np.linspace(self.onset_db, self.onset_db + change, n, endpoint=False)
            self.onset_db += change
            # A fading onset lift can overlap the rising main gain.
            np.minimum(ramp, self.max_gain_db, out=ramp)
        block *= np.power(10.0, ramp / 20)
        self.applied_db = end_db
        self._limit(block)

    def _onset_lift(self, block: np.ndarray, db: float, level: float) -> float:
        # A quiet vowel can finish before the ordinary ramp catches up.
        # Leave 5 dB for emphasis and fade the extra lift near the noise floor.
        boost = min(self.onset_cap_db, db + 36, self.target_db - _ONSET_MARGIN_DB - max(db, level))
        if boost <= self.gain_db:
            return 0.0

        # First differences emphasize fricatives. Taper the boost smoothly
        # as difference power rises from 1/8 to 1/2 of the signal power.
        delta = np.diff(block)
        ratio = np.dot(delta, delta) / np.dot(block, block)
        cap = 10 * math.log10(0.5 / max(0.125, ratio))
        return max(0.0, min(boost, cap) - self.gain_db)

    def _limit(self, block: np.ndarray) -> None:
        # Reduce the gain around a peak instead of clipping individual samples.
        n = block.size
        peaks = _peak_envelope(block)
        if peaks.max() <= _CEILING:
            block *= 1 - self.reduction * _RELEASE[:n]
            self.reduction *= math.exp(-n / (_SAMPLE_RATE * _RELEASE_SECONDS))
            return
        required = 1.0 - _CEILING / np.maximum(_CEILING, peaks)
        attack = _ATTACK[:n]
        release = _RELEASE[:n]
        # Each pass propagates the largest exponentially decaying reduction.
        # Run backwards for the attack, then forwards for the release.
        ahead = np.maximum.accumulate(required[::-1] / attack) * attack
        ahead[-1] = max(ahead[-1], self.reduction)
        envelope = np.maximum.accumulate(ahead[::-1] / release) * release
        block *= 1.0 - envelope
        self.reduction = float(envelope[-1]) * _RELEASE_STEP
