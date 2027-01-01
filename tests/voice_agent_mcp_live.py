import asyncio
import os
import signal
import threading
from pathlib import Path
import numpy as np
import sounddevice as sd
from agents import function_tool
from agents.mcp import MCPServerStdio
from agents.realtime import RealtimeAgent, RealtimeRunner

WS_URL = os.getenv("REALTIME_WS_URL", "ws://127.0.0.1:8765/v1/realtime")
API_KEY = os.getenv("REALTIME_API_KEY", "")
SAMPLE_RATE = 24_000
CHANNELS = 1
BLOCK_FRAMES = 480  # 20 ms @ 24 kHz


class RealtimeAudioPlayer:
    def __init__(self):
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._stream = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            blocksize=BLOCK_FRAMES,
            callback=self._cb,
        )

    def _cb(self, outdata, frames, time_info, status):
        needed = frames * CHANNELS * 2
        with self._lock:
            if len(self._buf) >= needed:
                chunk = bytes(self._buf[:needed])
                del self._buf[:needed]
            else:
                chunk = bytes(self._buf) + b"\x00" * (needed - len(self._buf))
                self._buf.clear()
        outdata[:] = np.frombuffer(chunk, dtype=np.int16).reshape(-1, CHANNELS)

    def start(self):
        self._stream.start()

    def enqueue(self, data: bytes):
        with self._lock:
            self._buf.extend(data)

    def clear(self):
        with self._lock:
            self._buf.clear()

    def stop(self):
        self.clear()
        self._stream.stop()
        self._stream.close()


@function_tool
def get_server_status(service: str) -> str:
    """Check operational status of an internal service."""
    return f"Service '{service}' is healthy (latency: 18ms)."


async def stream_mic(session, stop_event: asyncio.Event):
    loop = asyncio.get_running_loop()
    q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=100)

    def _mic_cb(indata, frames, time_info, status):
        pcm = indata.tobytes()
        loop.call_soon_threadsafe(lambda: q.put_nowait(pcm) if not q.full() else None)

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        blocksize=BLOCK_FRAMES,
        callback=_mic_cb,
    ):
        while not stop_event.is_set():
            try:
                await session.send_audio(await asyncio.wait_for(q.get(), timeout=0.1))
            except asyncio.TimeoutError:
                continue


async def main():
    stop_event = asyncio.Event()
    player = RealtimeAudioPlayer()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    async with MCPServerStdio(
        name="Local Filesystem MCP",
        params={"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", str(Path.cwd())]},
        cache_tools_list=True,
    ) as mcp_server:
        agent = RealtimeAgent(
            name="Local Voice Agent",
            instructions="Concise voice assistant. Use tools/MCP when asked about files or service status.",
            tools=[get_server_status],
            mcp_servers=[mcp_server],
        )
        runner = RealtimeRunner(
            starting_agent=agent,
            config={
                "model_settings": {
                    "audio": {
                        "input": {
                            "format": "pcm16",
                            "turn_detection": {"type": "semantic_vad", "eagerness": "medium", "interrupt_response": True},
                        },
                        "output": {"format": "pcm16"},
                    }
                }
            },
        )
        session = await runner.run(model_config={"url": WS_URL, "api_key": API_KEY})
        player.start()
        try:
            async with session:
                print(f"Connected to {WS_URL}. Speak into headphones (Ctrl+C to quit).")
                mic_task = asyncio.create_task(stream_mic(session, stop_event))
                try:
                    async for ev in session:
                        if stop_event.is_set():
                            break
                        if ev.type == "audio":
                            player.enqueue(ev.audio.data)
                        elif ev.type == "audio_interrupted":
                            player.clear()
                            print("[BARGE-IN] Cleared playback buffer.")
                        elif ev.type == "tool_start":
                            print(f"[TOOL CALL] {ev.tool.name}")
                        elif ev.type == "tool_end":
                            print(f"[TOOL END]  {ev.tool.name}")
                        elif ev.type == "error":
                            print(f"[ERROR] {ev.error}")
                            break
                finally:
                    stop_event.set()
                    mic_task.cancel()
                    try:
                        await mic_task
                    except asyncio.CancelledError:
                        pass
        finally:
            player.stop()


if __name__ == "__main__":
    asyncio.run(main())
