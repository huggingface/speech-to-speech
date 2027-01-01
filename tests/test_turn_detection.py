import asyncio
import json
import os
import sys
import websockets

WS_URL = os.getenv("REALTIME_WS_URL", "ws://127.0.0.1:8765/v1/realtime")
API_KEY = os.getenv("REALTIME_API_KEY", "")

TEST_CASES = [
    {
        "name": "Acoustic server_vad",
        "turn_detection": {"type": "server_vad", "threshold": 0.5, "silence_duration_ms": 400},
    },
    {
        "name": "Semantic VAD - low eagerness",
        "turn_detection": {"type": "semantic_vad", "threshold": 0.4, "silence_duration_ms": 350, "eagerness": "low"},
    },
    {
        "name": "Semantic VAD - high eagerness",
        "turn_detection": {"type": "semantic_vad", "threshold": 0.35, "silence_duration_ms": 300, "eagerness": "high"},
    },
    {
        "name": "Manual commit (turn_detection: null)",
        "turn_detection": None,
    },
]


def extract_td(session_obj: dict):
    audio_in = session_obj.get("audio", {}).get("input", {})
    return audio_in["turn_detection"] if "turn_detection" in audio_in else session_obj.get("turn_detection")


async def wait_for(ws, event_type: str, timeout: float = 5.0) -> dict:
    async def _loop():
        while True:
            ev = json.loads(await ws.recv())
            if ev.get("type") == "error":
                raise RuntimeError(f"Server error: {ev.get('error')}")
            if ev.get("type") == event_type:
                return ev

    return await asyncio.wait_for(_loop(), timeout=timeout)


async def main() -> None:
    headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
    async with websockets.connect(WS_URL, additional_headers=headers) as ws:
        await wait_for(ws, "session.created")
        print("[PASS] session.created")
        for idx, case in enumerate(TEST_CASES, 1):
            await ws.send(json.dumps({
                "type": "session.update",
                "session": {"type": "realtime", "audio": {"input": {"turn_detection": case["turn_detection"]}}},
            }))
            updated = await wait_for(ws, "session.updated")
            actual = extract_td(updated.get("session", {}))
            if case["turn_detection"] is None:
                assert actual is None, f"Expected None, got {actual}"
            else:
                for k, v in case["turn_detection"].items():
                    assert actual.get(k) == v, f"{case['name']} mismatch on {k}: expected {v!r}, got {actual.get(k)!r}"
            print(f"[PASS {idx}/{len(TEST_CASES)}] {case['name']} -> {actual}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        sys.exit(1)
