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


def _rms_db(samples):
    return 10 * np.log10(np.mean((samples.astype(float) / 32768) ** 2))


@pytest.mark.parametrize("blocksize", [160, 512, 1024])
def test_quiet_onset_does_not_overdrive_the_first_vowel(synth, blocksize):
    # Three soft frames followed by an already loud vowel, then a pause
    # and the same vowel again. The first word should keep its relative level.
    tone = np.sin(2 * np.pi * 250 * np.arange(512) / 16000)
    vowel = np.tile(tone * 11000, 7)
    pcm = np.concatenate((np.tile(tone * 800, 3), vowel, np.zeros(8192), vowel)).astype(np.int16)
    synth.blocks = [pcm[i : i + blocksize] for i in range(0, pcm.size, blocksize)]
    synth.tts_level_target_db = -15
    rendered = list(synth.process(TTSInput(text="Sure. Sure.")))
    assert [len(x) for x in rendered] == [len(x) for x in synth.blocks]
    result = np.concatenate(rendered)
    first, second = result[3 * 512 : 10 * 512], result[-vowel.size :]
    assert _rms_db(first) - _rms_db(vowel) < 1.5
    assert abs(_rms_db(first) - _rms_db(second)) < 1.5


def test_near_silence_does_not_toggle_the_full_boost(synth):
    # A quiet gap either side of -50 dBFS after sustained soft speech.
    synth.tts_level_target_db = -15
    synth.blocks = [np.full(512, 1000, dtype=np.int16)] * 50
    synth.blocks += [np.full(512, v, dtype=np.int16) for v in (100, 105, 100, 105)]
    result = list(synth.process(TTSInput(text="We did it!")))
    assert result[-5][-1] > 2700
    # The entry can fade, but no step or repeated boost during the pause.
    pause = np.concatenate(result[-4:]).astype(float)
    assert np.max(np.abs(np.diff(pause))) <= 6
    assert np.array_equal(pause[512:], np.concatenate(synth.blocks[-3:]))


def test_breath_does_not_drive_up_gain_for_next_word(synth):
    synth.tts_level_target_db = -15
    speech = np.full(512, 5800, dtype=np.int16)
    breath = np.full(512, 300, dtype=np.int16)
    synth.blocks = [speech] * 24 + [breath] * 8 + [speech]
    frames = list(synth.process(TTSInput(text="Moment, bitte.")))
    assert abs(_rms_db(np.concatenate(frames[-9:-1])) - _rms_db(breath)) < 0.1
    assert abs(_rms_db(frames[-1]) - _rms_db(speech)) < 0.1


def test_limiter_reduces_gain_around_intersample_peaks(synth):
    from scipy.signal import resample_poly

    # Peaks are halfway between 16 kHz samples. Sample-only limiting misses them.
    tone = np.sin(np.arange(512) * (np.pi / 2) + np.pi / 4)
    frame = (tone * 32500).astype(np.int16)
    synth.tts_level_target_db = _rms_db(frame)
    synth.blocks = [frame] * 4
    result = np.concatenate(list(synth.process(TTSInput(text="Test"))))
    reconstructed = resample_poly(result.astype(float), 4, 1)
    assert np.max(np.abs(reconstructed[512:-512])) < 32768 * 10 ** (-0.9 / 20)
    assert np.max(np.abs(result.astype(float))) > 19000


@pytest.mark.parametrize("blocksize", [80, 160, 512, 1024])
def test_quiet_opening_vowel_gets_a_head_start_without_lifting_hiss(synth, blocksize):
    # Two onsets of equal RMS. A high-frequency lead-in should still get
    # only the slow ramp. Both lead into the same stronger syllable.
    synth.tts_level_target_db = -15
    t = np.arange(2560) / 16000
    vowel = np.sin(2 * np.pi * 250 * t)
    hiss = np.sin(2 * np.pi * 3750 * t)
    following = np.tile(vowel * 4200, 3)

    def render(lead):
        pcm = np.concatenate((lead * 2300, following)).astype(np.int16)
        synth.blocks = [pcm[i : i + blocksize] for i in range(0, len(pcm), blocksize)]
        result = np.concatenate(list(synth.process(TTSInput(text="We did it."))))
        return _rms_db(result[: len(t)]) - _rms_db(pcm[: len(t)]), result[len(t) :]

    soft_gain, after_soft = render(vowel)
    hiss_gain, after_hiss = render(hiss)
    assert 4 < soft_gain <= 6.1
    assert hiss_gain < 2
    # The extra startup gain must not change the later gain estimate.
    assert abs(_rms_db(after_soft[-2560:]) - _rms_db(after_hiss[-2560:])) < 0.1


@pytest.mark.parametrize("blocksize", [160, 512])
def test_temporary_lift_releases_when_a_loud_vowel_arrives(synth, blocksize):
    synth.tts_level_target_db = -15
    tone = np.sin(2 * np.pi * 250 * np.arange(2560) / 16000)
    pcm = np.concatenate((2300 * tone, 14000 * tone)).astype(np.int16)
    synth.blocks = [pcm[i : i + blocksize] for i in range(0, len(pcm), blocksize)]
    result = np.concatenate(list(synth.process(TTSInput(text="We won!"))))
    assert _rms_db(result[:2560]) - _rms_db(pcm[:2560]) > 4
    # The onset boost has gone by the first full peak of the loud vowel.
    assert 1.0 < 20 * np.log10(abs(int(result[2576])) / 14000) < 3.0
    assert np.max(np.abs(result.astype(float))) <= 32768 * 10 ** (-1 / 20)


@pytest.mark.parametrize("command", ["serve", "local"])
def test_level_controls_cli(command):
    options = [
        "--tts_level_target_db",
        "-16",
        "--tts_level_max_gain_db",
        "3",
        "--tts_level_attack_ms",
        "50",
        "--tts_level_release_ms",
        "250",
    ]
    args = parse_arguments(options, command=command)
    prepare_all_args(args)
    m = args.module_kwargs
    assert (m.tts_level_target_db, m.tts_level_max_gain_db, m.tts_level_attack_ms, m.tts_level_release_ms) == (
        -16,
        3,
        50,
        250,
    )


@pytest.mark.parametrize(
    "field, invalid",
    [
        ("tts_level_max_gain_db", -1),
        ("tts_level_max_gain_db", 10),
        ("tts_level_attack_ms", 0),
        ("tts_level_release_ms", 10001),
        ("tts_level_attack_ms", float("nan")),
        ("tts_level_release_ms", float("inf")),
    ],
)
def test_level_control_ranges(field, invalid):
    args = parse_arguments(["--tts_level_target_db", "-16"])
    setattr(args.module_kwargs, field, invalid)
    with pytest.raises(ValueError, match=field):
        prepare_all_args(args)


def test_timing_controls_alone_leave_leveling_off(synth):
    synth.tts_level_attack_ms = 50
    synth.tts_level_release_ms = 250
    synth.tts_level_max_gain_db = 3
    data = np.full(16000, 2300, dtype=np.int16)
    synth.blocks = [data]
    assert next(synth.process(TTSInput(text="Untouched"))) is data


@pytest.mark.parametrize("max_gain", [0, 1.5, 3, 9])
@pytest.mark.parametrize("size", [80, 512, 1024])
def test_max_gain_includes_onset_lift(synth, max_gain, size):
    # Cover a quiet opening, the handoff to the slow ramp and sustained gain.
    synth.tts_level_target_db = -15
    synth.tts_level_max_gain_db = max_gain
    synth.blocks = [np.full(size, 1800, dtype=np.int16)] * (32000 // size)
    y = np.concatenate(list(synth.process(TTSInput(text="We made it."))))
    limit = round(1800 * 10 ** (max_gain / 20))
    assert y[0] == 1800
    assert y[-1] == limit
    assert np.max(y) <= limit


def test_timing_controls_have_independent_directions(synth):
    synth.tts_level_target_db = -15
    synth.tts_level_max_gain_db = 4
    synth.blocks = [np.repeat(np.array([2200, 8600, 2200], dtype=np.int16), 64 * 512)]

    def levels(attack_ms, release_ms):
        synth.tts_level_attack_ms = attack_ms
        synth.tts_level_release_ms = release_ms
        (pcm,) = synth.process(TTSInput(text="Soft, loud, soft."))
        return _rms_db(pcm[72 * 512 : 80 * 512]), _rms_db(pcm[144 * 512 : 152 * 512])

    # A short attack pulls down the loud section sooner. A short release
    # brings the level back up sooner on the following quiet section.
    assert levels(50, 100)[0] < levels(1000, 100)[0] - 3
    assert levels(100, 50)[1] > levels(100, 1000)[1] + 3


def test_long_release_slows_startup_and_slow_attack_keeps_peak_protection(synth):
    synth.tts_level_target_db = -15
    synth.tts_level_release_ms = 2000
    synth.tts_level_attack_ms = 10000
    quiet = np.full(10 * 16000, 2000, dtype=np.int16)
    peak = np.array([32767, -32768], dtype=np.int16)
    synth.blocks = [quiet, peak]
    y, z = synth.process(TTSInput(text="Ready? Go!"))
    assert _rms_db(y[:1600]) - _rms_db(quiet[:1600]) < 1
    assert _rms_db(y[-1600:]) - _rms_db(quiet[-1600:]) > 8
    assert np.max(np.abs(z.astype(float))) <= 32768 * 10 ** (-1 / 20)
