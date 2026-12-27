import argparse
import base64
import importlib.util
import json
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import pytest


@pytest.mark.asyncio
async def test_load_summary_counts_only_completed_responses(monkeypatch, tmp_path, caplog):
    script = Path(__file__).resolve().parents[1] / "scripts" / "synthetic_conversation_realtime_client.py"
    spec = importlib.util.spec_from_file_location("synthetic_conversation_realtime_client", script)
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)

    pcm = b"\x01\x00"
    events = [{"type": "session.created"}]
    events.extend(
        {"type": "response.done", "response": {"status": status}} for status in ("failed", "cancelled", "incomplete")
    )
    events.extend(
        [
            {"type": "response.done", "response": {}},
            {"type": "error", "error": {"message": "server error"}},
            {"type": "response.output_audio.delta", "delta": base64.b64encode(pcm).decode()},
            {"type": "response.done", "response": {"status": "completed"}},
        ]
    )

    class Socket:
        async def recv(self):
            return json.dumps(events.pop(0))

        async def send(self, message):
            pass

    @asynccontextmanager
    async def connect(*args, **kwargs):
        yield Socket()

    monkeypatch.setattr(client.websockets, "connect", connect)
    monkeypatch.setattr(client, "PROMPTS", ["test prompt"])
    monkeypatch.setenv("HF_TOKEN", "test-token")
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    client.write_wav(prompts_dir / "prompt_000.wav", pcm)
    args = argparse.Namespace(
        log_dir=tmp_path, url="ws://localhost", lb_url=None, clients=1, turns=6, interval=0, response_timeout=1
    )

    with caplog.at_level("INFO", logger=client.logger.name):
        await client.run_all(args)

    assert "completed=1/6 errors=5" in caplog.text
    assert "cancelled=1 failed=1 incomplete=1 invalid_status=1" in caplog.text
    assert "1 total turns completed across pool" in caplog.text
    assert "5 total turn errors across pool" in caplog.text
    assert not events
    with wave.open(str(tmp_path / "client_000" / "conversation.wav"), "rb") as output:
        assert output.readframes(output.getnframes()) == pcm
