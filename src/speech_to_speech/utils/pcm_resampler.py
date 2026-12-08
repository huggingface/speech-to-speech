import numpy as np
from scipy.signal import firwin, upfirdn


class StreamingFIR:
    """Stateful anti-aliased resampler with stable output across input chunks."""

    def __init__(self, source_rate: int, target_rate: int) -> None:
        if source_rate <= 0 or target_rate <= 0:
            raise ValueError("sample rates must be positive")
        self.source_rate = source_rate
        self.target_rate = target_rate
        gcd = int(np.gcd(source_rate, target_rate))
        self._up = target_rate // gcd
        self._down = source_rate // gcd
        self._input_samples = 0
        self._output_samples = 0
        self._history = np.empty(0, dtype=np.float64)

        if self._up == self._down:
            self._taps = np.ones(1, dtype=np.float64)
            self._delay = 0
            return

        max_rate = max(self._up, self._down)
        half_length = 10 * max_rate
        self._taps = (
            firwin(
                2 * half_length + 1,
                cutoff=1.0 / max_rate,
                window=("kaiser", 5.0),
            )
            * self._up
        )
        self._delay = (self._taps.size - 1) // 2

    def _process(self, samples: np.ndarray, *, final: bool = False) -> np.ndarray:
        """Filter just the retained input and new samples on an aligned polyphase grid."""
        incoming = np.asarray(samples, dtype=np.float64).reshape(-1)
        # History starts on an input-sample boundary in the global upsampled grid.
        origin = (self._input_samples - self._history.size) * self._up
        self._input_samples += incoming.size
        if self._up == self._down:
            self._output_samples = self._input_samples
            return self._to_int16(incoming)

        source = np.concatenate((self._history, incoming))
        if final:
            target_total = (self._input_samples * self._up + self._down - 1) // self._down
        else:
            # Emit only samples whose centered FIR has all its required input.
            target_total = max(0, (self._input_samples * self._up - self._delay + self._down - 1) // self._down)
        count = target_total - self._output_samples
        if count > 0 and source.size:
            # Align the local polyphase grid with delay + k * down globally.
            prepad = (origin - self._delay) % self._down
            taps = np.pad(self._taps, (prepad, 0)) if prepad else self._taps
            filtered = upfirdn(taps, source, up=self._up, down=self._down)
            start = (self._delay + self._output_samples * self._down - origin + prepad) // self._down
            output = filtered[start : start + count]
        else:
            output = np.empty(0, dtype=np.float64)

        # Keep only the FIR's input support, copying to release the full chunk.
        history_size = (self._taps.size - 1 + self._up - 1) // self._up + 1
        self._history = source[-history_size:].copy() if not final else np.empty(0, dtype=np.float64)
        self._output_samples += output.size
        return self._to_int16(output)

    @staticmethod
    def _to_int16(samples: np.ndarray) -> np.ndarray:
        return np.clip(np.round(samples), -32768, 32767).astype(np.int16)
