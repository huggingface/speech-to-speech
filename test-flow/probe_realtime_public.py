"""Run a five-turn known-audio check against the public Realtime WebSocket.

Usage from the speech-to-speech repository root:
    uv run python test-flow/probe_realtime_public.py

The script sends only the checked-in WAV fixture. It never prints transcript
contents, audio payloads, or credentials.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import time
import wave
from pathlib import Path
from typing import Any

from websockets.sync.client import connect

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE = REPO_ROOT / "test-flow" / "verification-data" / "realtime-known-phrase.wav"
DEFAULT_TEXT = DEFAULT_FIXTURE.with_suffix(".txt")
DEFAULT_URL = "wss://speak.junctionai.online/v1/realtime"
CLIENT_CHUNK_SAMPLES = 2400  # 100 ms at the browser test's 24 kHz input rate.


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def receive_event(socket: Any, timeout_s: float = 15.0) -> dict[str, Any]:
    raw = socket.recv(timeout=timeout_s)
    if not isinstance(raw, str):
        raise RuntimeError("Realtime endpoint returned a non-text WebSocket frame.")
    event = json.loads(raw)
    if not isinstance(event, dict):
        raise RuntimeError("Realtime endpoint returned a malformed event.")
    return event


def wait_for_event(socket: Any, expected_type: str) -> dict[str, Any]:
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        event = receive_event(socket, max(0.1, deadline - time.monotonic()))
        if event.get("type") == "error":
            raise RuntimeError(f"Realtime endpoint returned an error before {expected_type}.")
        if event.get("type") == expected_type:
            return event
    raise TimeoutError(f"Timed out waiting for {expected_type}.")


def read_fixture(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 24000):
            raise ValueError("The public probe fixture must be mono PCM16 at 24 kHz.")
        return audio.readframes(audio.getnframes()), audio.getframerate()


def send_fixture_turn(socket: Any, pcm: bytes, sample_rate: int) -> tuple[str, str, int, str | None]:
    transcript = ""
    response_status = "missing"
    audio_delta_count = 0
    terminal_error: str | None = None

    for offset in range(0, len(pcm), CLIENT_CHUNK_SAMPLES * 2):
        chunk = pcm[offset : offset + CLIENT_CHUNK_SAMPLES * 2]
        socket.send(
            json.dumps(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(chunk).decode("ascii"),
                }
            )
        )
        time.sleep((len(chunk) // 2) / sample_rate)

    deadline = time.monotonic() + 45.0
    while time.monotonic() < deadline:
        event = receive_event(socket, max(0.1, deadline - time.monotonic()))
        event_type = event.get("type")
        if event_type == "conversation.item.input_audio_transcription.completed":
            transcript = str(event.get("transcript", ""))
        elif event_type == "conversation.item.input_audio_transcription.failed":
            terminal_error = "transcription_failed"
        elif event_type in {"response.output_audio.delta", "response.audio.delta"}:
            audio_delta_count += 1
        elif event_type == "response.done":
            response = event.get("response")
            response_status = str(response.get("status", "unknown")) if isinstance(response, dict) else "unknown"
            break
        elif event_type == "error":
            terminal_error = "protocol_error"

    return transcript, response_status, audio_delta_count, terminal_error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL, help="Public Realtime WebSocket URL.")
    parser.add_argument("--turns", type=int, default=5, help="Number of repeated turns (default: 5).")
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE, help="Mono 24 kHz PCM16 WAV fixture.")
    parser.add_argument("--expected-text", type=Path, default=DEFAULT_TEXT, help="Text file containing fixture words.")
    args = parser.parse_args()
    if args.turns < 1:
        parser.error("--turns must be positive")

    pcm, sample_rate = read_fixture(args.fixture)
    expected = words(args.expected_text.read_text(encoding="utf-8"))
    passed = 0
    with connect(args.url, open_timeout=15.0, close_timeout=5.0, max_size=8 * 1024 * 1024) as socket:
        wait_for_event(socket, "session.created")
        socket.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "type": "realtime",
                        "audio": {
                            "input": {"format": {"type": "audio/pcm", "rate": sample_rate}},
                            "output": {"format": {"type": "audio/pcm", "rate": sample_rate}},
                        },
                    },
                }
            )
        )
        wait_for_event(socket, "session.updated")

        for turn in range(1, args.turns + 1):
            transcript, response_status, audio_delta_count, terminal_error = send_fixture_turn(socket, pcm, sample_rate)
            transcript_matches = words(transcript) == expected
            turn_ok = (
                transcript_matches
                and response_status == "completed"
                and audio_delta_count > 0
                and terminal_error is None
            )
            passed += int(turn_ok)
            print(
                f"turn {turn}: {'PASS' if turn_ok else 'FAIL'} "
                f"transcript_match={transcript_matches} response={response_status} "
                f"audio_deltas={audio_delta_count} error={terminal_error or 'none'}"
            )

    print(f"summary: {passed}/{args.turns} turns passed")
    return 0 if passed == args.turns else 1


if __name__ == "__main__":
    raise SystemExit(main())
