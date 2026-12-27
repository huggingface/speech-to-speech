import base64
import io
import wave

import numpy as np
import pytest

from speech_to_speech.utils.utils import audio_to_wav_base64


@pytest.mark.parametrize(
    ("audio", "expected"),
    [
        (np.array([[1000, 3000], [-400, -200], [42, -42]], dtype=np.int16), [2000, -300, 0]),
        (np.array([[100], [-32768], [32767]], dtype=np.int16), [100, -32768, 32767]),
        (np.array([[0.25, 0.75], [-1, -1]], dtype=np.float32), [16383, -32767]),
    ],
)
def test_wav_downmix_preserves_input_scale(audio, expected):
    encoded = audio_to_wav_base64(audio, 16000)
    with wave.open(io.BytesIO(base64.b64decode(encoded)), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 16000
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    np.testing.assert_array_equal(pcm, expected)
