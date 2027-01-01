"""Repeated known-audio checks for the configured VAD and TinyASR path."""

from __future__ import annotations

import logging
import re
import wave
from pathlib import Path
from queue import Queue
from threading import Event

import numpy as np
from scipy.signal import resample_poly

from speech_to_speech.pipeline.messages import Transcription, VADAudio
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.STT.tinyasr_handler import TinyASRSTTHandler
from speech_to_speech.VAD.speaker_gate import SpeakerVerificationGate
from speech_to_speech.VAD.vad_handler import VADHandler

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS = REPO_ROOT / "assets"
FIXTURE = REPO_ROOT / "test-flow" / "verification-data" / "realtime-known-phrase.wav"
EXPECTED_TEXT = FIXTURE.with_suffix(".txt").read_text().strip()


def _read_fixture_16k() -> np.ndarray:
    with wave.open(str(FIXTURE), "rb") as audio_file:
        if (audio_file.getnchannels(), audio_file.getsampwidth(), audio_file.getframerate()) != (1, 2, 24000):
            raise AssertionError("Verification fixture must be mono PCM16 at 24 kHz.")
        pcm24 = np.frombuffer(audio_file.readframes(audio_file.getnframes()), dtype="<i2")
    return np.clip(resample_poly(pcm24.astype(np.float32), 2, 3), -32768, 32767).astype("<i2")


def _configured_vad(should_listen: Event, tracker: SpeculativeTurnTracker, text_events: Queue) -> VADHandler:
    return VADHandler(
        Event(),
        Queue(),
        Queue(),
        setup_args=(should_listen, tracker),
        setup_kwargs={
            "text_output_queue": text_events,
            "thresh": 0.35,
            "sample_rate": 16000,
            "min_silence_ms": 350,
            "min_speech_ms": 384,
            "smart_turn": True,
            "smart_turn_model_path": str(ASSETS / "models" / "smart-turn-v3.2-cpu.onnx"),
            "smart_turn_threshold": 0.6,
            "denoiser_library_path": str(ASSETS / "lib" / "libweya_nc.so"),
            "denoiser_model_path": str(ASSETS / "models" / "hush"),
            "denoiser_strength": 0.85,
            "speaker_model_path": None,
        },
    )


def _configured_stt() -> TinyASRSTTHandler:
    return TinyASRSTTHandler(
        Event(),
        Queue(),
        Queue(),
        setup_kwargs={
            "lib_path": str(ASSETS / "lib" / "libtinyasr.so"),
            "model_path": str(ASSETS / "models" / "tinyasr" / "en-ru-uk.tzf"),
            "vad_path": str(ASSETS / "models" / "tinyasr" / "silero_vad.onnx"),
            "language": "en",
            "beam_size": 2,
            "num_threads": 1,
            "max_concurrent_decodes": 4,
        },
    )


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _read_reference_voice_16k() -> np.ndarray:
    """Decode the repository's independent reference speech as a second voice source."""
    import soundfile as sf
    import soxr

    reference_path = REPO_ROOT / "src" / "speech_to_speech" / "TTS" / "ref_audio.wav"
    speech, sample_rate = sf.read(reference_path, dtype="float32", always_2d=True)
    mono_16k = soxr.resample(speech.mean(axis=1), sample_rate, 16000)
    pcm16 = np.clip(mono_16k * 32767, -32768, 32767).astype("<i2")
    # The source begins directly with speech; provide consistent pre-roll and a
    # full VAD end-of-turn silence interval for this microphone-path replay.
    return np.concatenate((np.zeros(8000, dtype="<i2"), pcm16, np.zeros(12800, dtype="<i2")))


def _run_one_fixture(vad: VADHandler, stt: TinyASRSTTHandler, pcm16: np.ndarray) -> tuple[str, int]:
    outputs: list[VADAudio] = []
    # The configured Silero iterator consumes exact 512-sample, 16 kHz frames.
    for offset in range(0, len(pcm16), 512):
        frame = pcm16[offset : offset + 512]
        if len(frame) < 512:
            frame = np.pad(frame, (0, 512 - len(frame)))
        outputs.extend(item for item in vad.process(frame.astype("<i2", copy=False).tobytes()) if isinstance(item, VADAudio))

    final_segments = [item for item in outputs if item.mode == "final"]
    if not final_segments:
        return "", 0
    if len({item.turn_id for item in final_segments}) != 1:
        return "", 0

    # Latest revision represents the settled utterance when VAD reopened it.
    final_segment = max(final_segments, key=lambda item: item.turn_revision or 0)
    transcriptions = [item for item in stt.process(final_segment) if isinstance(item, Transcription)]
    transcript = transcriptions[-1].text if transcriptions else ""
    # Stand in for the downstream LLM/TTS stages without making provider calls.
    stub_reply_count = int(bool(transcript.strip()))
    if stub_reply_count:
        tracker = vad.speculative_turns
        tracker.gate(final_segment.turn_id, final_segment.turn_revision, hold_for_grace=False, commit=True)
        tracker.close(final_segment.turn_id, final_segment.turn_revision)
    return transcript, stub_reply_count


def test_known_phrase_survives_fifty_local_multiturn_replays(caplog) -> None:
    """Run ten five-turn sessions through real Hush, Silero, Smart Turn and TinyASR."""
    if not FIXTURE.is_file():
        raise FileNotFoundError(f"Generate the verification WAV first: {FIXTURE}")
    pcm16 = _read_fixture_16k()
    should_listen = Event()
    should_listen.set()
    tracker = SpeculativeTurnTracker()
    vad = _configured_vad(should_listen, tracker, Queue())
    stt = _configured_stt()
    successes = 0
    replies = 0
    failures: list[tuple[int, int, str]] = []
    caplog.set_level(logging.INFO, logger="speech_to_speech.VAD.vad_handler")
    caplog.set_level(logging.INFO, logger="speech_to_speech.STT.tinyasr_handler")
    try:
        for session_index in range(10):
            if session_index:
                vad.on_session_end()
            for turn_index in range(5):
                transcript, reply_count = _run_one_fixture(vad, stt, pcm16)
                if _words(transcript) == _words(EXPECTED_TEXT):
                    successes += 1
                    replies += reply_count
                else:
                    failures.append((session_index + 1, turn_index + 1, "transcript differed from known phrase"))
    finally:
        vad.cleanup()

    assert successes == 50, f"Only {successes}/50 turns had a final transcript. Failures: {failures}"
    assert replies == 50, f"Expected one stubbed downstream reply per recognized turn, got {replies}/50."
    assert "VAD final audio turn=turn_1 rev=0" in caplog.text
    assert "raw_rms=" in caplog.text and "processed_rms=" in caplog.text
    assert "TinyASR final STT turn=turn_1 rev=0 samples=" in caplog.text


def test_fixed_segment_tinyasr_is_repeatable_with_and_without_hush() -> None:
    """Separate recognition repeatability from VAD segmentation for one fixed WAV."""
    pcm16 = _read_fixture_16k()
    expected = _words(EXPECTED_TEXT)
    should_listen = Event()
    should_listen.set()
    vad = _configured_vad(should_listen, SpeculativeTurnTracker(), Queue())
    stt = _configured_stt()
    try:
        for mode in ("raw", "hush"):
            for repeat in range(5):
                audio = pcm16
                if mode == "hush":
                    vad.denoiser.reset()
                    chunks = [
                        vad.denoiser.process_pcm16(pcm16[offset : offset + 512].astype("<i2", copy=False).tobytes())
                        for offset in range(0, len(pcm16), 512)
                    ]
                    audio = np.frombuffer(b"".join(chunks), dtype="<i2")
                stt_outputs = [
                    item
                    for item in stt.process(
                        VADAudio(
                            audio=audio.astype(np.float32) / 32768.0,
                            mode="final",
                            turn_id=f"{mode}_{repeat}",
                            turn_revision=0,
                        )
                    )
                    if isinstance(item, Transcription)
                ]
                transcript = stt_outputs[-1].text if stt_outputs else ""
                assert _words(transcript) == expected, f"{mode} fixed segment repeat {repeat + 1}: {transcript!r}"
    finally:
        vad.cleanup()


def test_audio_robustness_quiet_and_noise_and_rejects_silence() -> None:
    pcm16 = _read_fixture_16k()
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.01, len(pcm16))
    variants = {
        "normal": pcm16,
        "quiet_minus_12db": np.clip(pcm16.astype(np.float32) * 0.2512, -32768, 32767).astype("<i2"),
        "light_noise": np.clip(pcm16.astype(np.float32) + noise * 32768, -32768, 32767).astype("<i2"),
        "silence": np.zeros_like(pcm16),
        "noise_only": np.clip(noise * 32768, -32768, 32767).astype("<i2"),
    }
    should_listen = Event()
    should_listen.set()
    vad = _configured_vad(should_listen, SpeculativeTurnTracker(), Queue())
    stt = _configured_stt()
    try:
        outcomes: dict[str, tuple[str, int]] = {}
        for name, audio in variants.items():
            vad.on_session_end()
            outcomes[name] = _run_one_fixture(vad, stt, audio)
    finally:
        vad.cleanup()

    expected = _words(EXPECTED_TEXT)
    for name in ("normal", "quiet_minus_12db", "light_noise"):
        transcript, replies = outcomes[name]
        assert _words(transcript) == expected, f"{name} speech was not transcribed as the known phrase"
        assert replies == 1, f"{name} speech should produce exactly one stub reply"
    for name in ("silence", "noise_only"):
        transcript, replies = outcomes[name]
        assert not transcript.strip(), f"{name} unexpectedly transcribed as {transcript!r}"
        assert replies == 0, f"{name} should not produce a reply"


def test_different_speech_sources_alternate_across_four_turns() -> None:
    """Alternate generated and independent repository speech in one VAD session."""
    fixture_a = _read_fixture_16k()
    fixture_b = _read_reference_voice_16k()
    source_gate = SpeakerVerificationGate(
        ASSETS / "models" / "wespeaker" / "wespeaker_resnet34_lm.onnx",
        enrollment_wav_path=FIXTURE,
        threshold=0.45,
        auto_lock_first_speaker=False,
        min_utterance_seconds=0.1,
    )
    same_source, same_similarity = source_gate.is_main_speaker(fixture_a.astype(np.float32) / 32768.0)
    different_source, cross_similarity = source_gate.is_main_speaker(fixture_b.astype(np.float32) / 32768.0)
    assert same_source and same_similarity >= 0.45
    assert not different_source and cross_similarity < 0.45
    should_listen = Event()
    should_listen.set()
    vad = _configured_vad(should_listen, SpeculativeTurnTracker(), Queue())
    stt = _configured_stt()
    outcomes: list[tuple[str, int]] = []
    try:
        for audio in (fixture_a, fixture_b, fixture_a, fixture_b):
            outcomes.append(_run_one_fixture(vad, stt, audio))
    finally:
        vad.cleanup()

    expected_a = _words(EXPECTED_TEXT)
    expected_b_terms = {
        "confused",
        "super",
        "short",
        "timelines",
        "reinforcement",
        "learning",
        "verifiable",
        "outcomes",
        "doomed",
    }
    for index, (transcript, replies) in enumerate(outcomes):
        terms = set(_words(transcript))
        if index % 2 == 0:
            assert _words(transcript) == expected_a, f"generated source turn {index + 1} did not match"
        else:
            assert expected_b_terms <= terms, f"reference source turn {index + 1} lost expected content"
        assert replies == 1, f"turn {index + 1} did not produce exactly one stub reply"
