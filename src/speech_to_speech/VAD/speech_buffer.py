"""Audio and exact sample counts retained around one detected speech segment."""

from collections import deque

import torch


class SpeechBuffer:
    """Subclasses call _reset_buffer() from reset_states() to create this state."""

    def _reset_buffer(self) -> None:
        self.triggered = False
        self.buffer: list[torch.Tensor] = []
        self.prefix_buffer: list[torch.Tensor] = []
        self.active_speech_samples = 0
        self.last_utterance_active_speech_samples = 0
        self._pre_speech_buffer: deque[torch.Tensor] = deque()
        self._pre_speech_samples = 0

    @staticmethod
    def _num_samples(chunk: torch.Tensor) -> int:
        return len(chunk[0]) if chunk.dim() == 2 else len(chunk)

    def _trim_pre_speech_buffer(self, keep_samples: int) -> None:
        keep_samples = max(0, keep_samples)
        while self._pre_speech_buffer and self._pre_speech_samples > keep_samples:
            first = self._pre_speech_buffer.popleft()
            count = self._num_samples(first)
            removed = min(count, self._pre_speech_samples - keep_samples)
            if removed < count:
                tail = first[:, removed:] if first.dim() == 2 else first[removed:]
                self._pre_speech_buffer.appendleft(tail)
            self._pre_speech_samples -= removed

    def _remember_pre_speech(self, chunk: torch.Tensor, keep_samples: int) -> None:
        self._pre_speech_buffer.append(chunk)
        self._pre_speech_samples += self._num_samples(chunk)
        self._trim_pre_speech_buffer(keep_samples)

    def _begin_utterance(self, chunk: torch.Tensor, active_samples: int) -> None:
        self.triggered = True
        self.prefix_buffer = list(self._pre_speech_buffer)
        self._pre_speech_buffer.clear()
        self._pre_speech_samples = 0
        self.buffer.append(chunk)
        self.active_speech_samples = active_samples

    def speech_buffer(self) -> list[torch.Tensor]:
        return [*self.prefix_buffer, *self.buffer]

    def _end_utterance(self) -> list[torch.Tensor]:
        spoken = self.speech_buffer()
        self.triggered = False
        self.last_utterance_active_speech_samples = self.active_speech_samples
        self.active_speech_samples = 0
        self.buffer = []
        self.prefix_buffer = []
        return spoken
