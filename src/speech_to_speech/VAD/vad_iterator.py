import torch

from speech_to_speech.VAD.speech_buffer import SpeechBuffer

# Bound noise history while idle, independently of the utterance-end delay.
_MODEL_RESET_IDLE_MS = 500


class VADIterator(SpeechBuffer):
    def __init__(
        self,
        model,
        threshold: float = 0.5,
        sampling_rate: int = 16000,
        min_silence_duration_ms: int = 300,
        speech_pad_ms: int = 30,
        confident_threshold: float = 0.9,
    ) -> None:
        """
        Mainly taken from https://github.com/snakers4/silero-vad
        Class for stream imitation

        Parameters
        ----------
        model: preloaded .jit/.onnx silero VAD model

        threshold: float (default - 0.5)
            Speech threshold. Silero VAD outputs speech probabilities for each audio chunk, probabilities ABOVE this value are considered as SPEECH.
            It is better to tune this parameter for each dataset separately, but "lazy" 0.5 is pretty good for most datasets.

        sampling_rate: int (default - 16000)
            Currently silero VAD models support 8000 and 16000 sample rates

        min_silence_duration_ms: int (default - 300 milliseconds)
            In the end of each speech chunk wait for min_silence_duration_ms before separating it

        speech_pad_ms: int (default - 30 milliseconds)
            Retain up to speech_pad_ms of audio before VAD triggers and prepend it
            to the detected speech chunk

        confident_threshold: float (default - 0.9)
            Chunks at or above this probability are also counted as confident speech.
            It does not change what is detected, only what is reported per utterance.
        """

        self.model = model
        self.threshold = threshold
        self.confident_threshold = confident_threshold
        self.sampling_rate = sampling_rate

        if sampling_rate not in [8000, 16000]:
            raise ValueError("VADIterator does not support sampling rates other than [8000, 16000]")

        self.min_silence_samples = int(sampling_rate * min_silence_duration_ms / 1000)
        self.speech_pad_samples = int(sampling_rate * speech_pad_ms / 1000)
        self._model_reset_idle_samples = int(sampling_rate * _MODEL_RESET_IDLE_MS / 1000)
        self.reset_states()

    @property
    def neg_threshold(self) -> float:
        """Probability below which speech counts as silence.

        Like upstream silero, floored at 0.01: with a threshold of 0.15 or
        less, ``threshold - 0.15`` is a bound no probability falls under, so
        speech would never end.
        """
        return max(self.threshold - 0.15, 0.01)

    def reset_states(self) -> None:
        self.model.reset_states()
        self._model_idle_samples = 0
        self._reset_buffer()
        self.temp_end = 0
        self.last_speech_end_sample: int | None = None
        self.current_sample = 0
        # The part of the active speech that scored at or above confident_threshold.
        self.confident_speech_samples = 0
        self.last_utterance_confident_speech_samples = 0

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> list[torch.Tensor] | None:
        """
        x: torch.Tensor
            audio chunk (see examples in repo)

        return_seconds: bool (default - False)
            whether return timestamps in seconds (default - samples)
        """

        if not torch.is_tensor(x):
            try:
                x = torch.Tensor(x)
            except Exception:
                raise TypeError("Audio cannot be casted to tensor. Cast it manually")

        window_size_samples = self._num_samples(x)
        self.current_sample += window_size_samples

        speech_prob = self.model(x, self.sampling_rate).item()

        if (speech_prob >= self.threshold) and not self.triggered:
            self._model_idle_samples = 0
            self._begin_utterance(x, window_size_samples)
            self.last_utterance_active_speech_samples = 0
            self.confident_speech_samples = window_size_samples if speech_prob >= self.confident_threshold else 0
            self.last_utterance_confident_speech_samples = 0
            return None

        if not self.triggered:
            self._remember_pre_speech(x, self.speech_pad_samples)
            if speech_prob < self.neg_threshold:
                self._model_idle_samples += window_size_samples
                if self._model_idle_samples >= self._model_reset_idle_samples:
                    # Reset inference history only: padding and the session
                    # sample clock must survive for the next speech segment.
                    self.model.reset_states()
                    self._model_idle_samples = 0
            else:
                self._model_idle_samples = 0
            return None

        if self.triggered:
            self.buffer.append(x)
            if speech_prob >= self.neg_threshold:
                self.active_speech_samples += window_size_samples
                if speech_prob >= self.confident_threshold:
                    self.confident_speech_samples += window_size_samples
                if self.temp_end:
                    self.temp_end = 0
                    return None

            if speech_prob < self.neg_threshold:
                if not self.temp_end:
                    self.temp_end = self.current_sample
                if self.current_sample - self.temp_end < self.min_silence_samples:
                    return None

                # End of speech: keep the final low-confidence chunks that were
                # observed before VAD decided the utterance was done.
                self.last_speech_end_sample = self.temp_end - window_size_samples
                self.temp_end = 0
                spoken_utterance = self._end_utterance()
                self.last_utterance_confident_speech_samples = self.confident_speech_samples
                self.confident_speech_samples = 0
                self.model.reset_states()
                self._model_idle_samples = 0
                return spoken_utterance

        return None
