import pytest
import torch

from speech_to_speech.VAD.vad_iterator import VADIterator


class _FakeVADModel:
    def __init__(self, probs: list[float]) -> None:
        self._probs = iter(probs)

    def reset_states(self) -> None:
        pass

    def __call__(self, x: torch.Tensor, sampling_rate: int) -> torch.Tensor:
        return torch.tensor(next(self._probs), dtype=torch.float32)


def _finish_utterance(iterator: VADIterator, silence_chunk: torch.Tensor):
    spoken_utterance = None
    for _ in range(5):
        spoken_utterance = iterator(silence_chunk)
        if spoken_utterance is not None:
            break
    return spoken_utterance


def _iterator(probabilities, speech_pad_ms=0):
    return VADIterator(
        model=_FakeVADModel(probabilities),
        threshold=0.5,
        sampling_rate=16000,
        min_silence_duration_ms=100,
        speech_pad_ms=speech_pad_ms,
    )


@pytest.mark.parametrize(
    "probabilities,padding,values,trailing",
    [
        ([0.9, 0.9], 0, [1, 2], [0] * 5),
        ([0.1, 0.1, 0.9, 0.9], 64, [1, 2, 3, 4], [0] * 5),
        ([0.9, 0.1, 0.1, 0.9], 0, [1, 8, 9, 2], [0] * 5),
        ([0.9, 0.9], 64, [1, 2], [10, 11, 12, 13, 14]),
    ],
    ids=["trigger", "pre-speech-padding", "resumed-speech", "trailing-samples"],
)
def test_final_utterance_keeps_every_accepted_chunk_in_order(probabilities, padding, values, trailing):
    iterator = _iterator(probabilities + [0.1] * 5, padding)
    chunks = [torch.full((512,), float(value)) for value in values + trailing]
    for chunk in chunks[:-1]:
        assert iterator(chunk) is None
    utterance = iterator(chunks[-1])
    assert utterance is not None
    torch.testing.assert_close(torch.stack(utterance), torch.stack(chunks), rtol=0, atol=0)
    assert iterator.last_speech_end_sample == len(values) * 512


def test_speech_buffer_keeps_prefix_out_of_active_speech_buffer() -> None:
    iterator = _iterator([0.1, 0.1, 0.9], speech_pad_ms=32)

    older_chunk = torch.ones(512)
    latest_pre_speech_chunk = torch.ones(512) * 2
    triggering_chunk = torch.ones(512) * 3

    assert iterator(older_chunk) is None
    assert iterator(latest_pre_speech_chunk) is None
    assert iterator(triggering_chunk) is None

    assert len(iterator.buffer) == 1
    assert torch.equal(iterator.buffer[0], triggering_chunk)

    speech_buffer = iterator.speech_buffer()
    assert len(speech_buffer) == 2
    assert torch.equal(speech_buffer[0], latest_pre_speech_chunk)
    assert torch.equal(speech_buffer[1], triggering_chunk)


def test_active_speech_samples_include_hysteresis_band_and_exclude_trailing_silence() -> None:
    iterator = _iterator([0.1, 0.9, 0.4, 0.1, 0.1, 0.1, 0.1, 0.1], speech_pad_ms=512)

    pre_speech_chunk = torch.ones(512)
    speech_chunk = torch.ones(512) * 2
    maintained_speech_chunk = torch.ones(512) * 3
    silence_chunk = torch.zeros(512)

    assert iterator(pre_speech_chunk) is None
    assert iterator(speech_chunk) is None
    assert iterator(maintained_speech_chunk) is None
    assert iterator.active_speech_samples == 1024

    spoken_utterance = _finish_utterance(iterator, silence_chunk)

    assert spoken_utterance is not None
    assert iterator.last_utterance_active_speech_samples == 1024
    assert iterator.active_speech_samples == 0
    assert len(spoken_utterance) > 2


@pytest.mark.parametrize("threshold", [0.1, 0.15, 0.5])
def test_speech_ends_after_silence_at_any_threshold(threshold) -> None:
    iterator = VADIterator(
        model=_FakeVADModel([0.9] * 4 + [0.0] * 10),
        threshold=threshold,
        sampling_rate=16000,
        min_silence_duration_ms=100,
        speech_pad_ms=0,
    )
    chunk = torch.ones(512)
    for _ in range(4):
        assert iterator(chunk) is None

    utterance = _finish_utterance(iterator, torch.zeros(512))

    assert utterance is not None
    assert iterator.last_speech_end_sample == 4 * 512
