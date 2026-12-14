from queue import Queue
from threading import Event

import numpy as np
import pytest

from speech_to_speech.pipeline.messages import AUDIO_RESPONSE_DONE, AudioOutput, EndOfResponse, TTSInput
from speech_to_speech.s2s_pipeline import parse_arguments, prepare_all_args
from speech_to_speech.TTS.base_tts_handler import BaseTTSHandler


class Synth(BaseTTSHandler):
    _print_assistant_text = False

    def _synthesize_input(self, tts_input):
        yield from self.blocks


@pytest.fixture
def synth():
    return Synth(Event(), Queue(), Queue())


def test_leveling_is_opt_in_and_resets_per_input(synth):
    quiet = np.full(512, 3000, dtype=np.int16)
    synth.blocks = [quiet] * 50
    item = TTSInput(text="Hello")
    assert all(block is quiet for block in synth.process(item))

    synth.tts_level_target_db = -15
    first, *rest = synth.process(item)
    assert first[0] == 3000 < first[-1] < rest[-1][-1]
    assert rest[-1][-1] == pytest.approx(32768 * 10 ** (-15 / 20), abs=2)
    np.testing.assert_array_equal(next(synth.process(item)), first)
    assert list(synth.process(EndOfResponse())) == [AUDIO_RESPONSE_DONE]
    assert np.all(quiet == 3000)


def test_leveler_limits_peaks_without_boosting_silence_or_losing_metadata(synth):
    synth.tts_level_target_db = -15
    quiet = np.full(512, 1000, dtype=np.int16)
    noise = np.array([0, 10, -10, 0], dtype=np.int16)
    peaks = AudioOutput(
        audio=np.array([32767, -32768], dtype=np.int16).tobytes(), response_key="r", cancel_generation=3
    )
    synth.blocks = [quiet] * 50 + [noise, peaks]
    *speech, pause, tagged = synth.process(TTSInput(text="Hello"))
    assert speech[-1][-1] == pytest.approx(1000 * 10 ** (9 / 20), abs=1)
    np.testing.assert_array_equal(pause, noise)
    assert tagged.response_key == "r" and tagged.cancel_generation == 3
    positive, negative = np.frombuffer(tagged.audio, dtype="<i2")
    assert 29000 < positive <= 32768 * 10 ** (-1 / 20)
    assert negative == -positive


def test_leveler_tracks_fading_speech_in_a_single_large_block(synth):
    synth.tts_level_target_db = -15
    t = np.arange(4 * 16000) / 16000
    tone = np.sin(2 * np.pi * 250 * t)
    synth.blocks = [(tone * np.where(t < 2, 12000, 3200)).astype(np.int16)]
    (pcm,) = synth.process(TTSInput(text="Hello"))
    assert pcm.dtype == np.int16 and pcm.shape == t.shape
    rms = np.sqrt(np.mean(pcm.astype(float).reshape(4, -1) ** 2, axis=1))
    # The loud half reaches the -2 dB attenuation cap. The quiet half catches up.
    assert rms[1] == pytest.approx(12000 / np.sqrt(2) * 10 ** (-2 / 20), rel=0.01)
    assert rms[-1] == pytest.approx(32768 * 10 ** (-15 / 20), rel=0.08)


def test_level_target_cli():
    assert parse_arguments([]).module_kwargs.tts_level_target_db is None
    args = parse_arguments(["--tts_level_target_db", "-15"])
    prepare_all_args(args)
    assert args.module_kwargs.tts_level_target_db == -15
    for invalid in (0, -51, float("nan"), float("inf")):
        args.module_kwargs.tts_level_target_db = invalid
        with pytest.raises(ValueError, match="tts_level_target_db"):
            prepare_all_args(args)
