import asyncio
import os
from pathlib import Path
from agents import function_tool
from agents.mcp import MCPServerStdio
from agents.realtime import RealtimeAgent, RealtimeRunner

WS_URL = os.getenv("REALTIME_WS_URL", "ws://127.0.0.1:8765/v1/realtime")
API_KEY = os.getenv("REALTIME_API_KEY", "")


@function_tool
def get_server_status(service: str) -> str:
    """Check operational status of an internal service."""
    return f"Service '{service}' is healthy (latency: 18ms)."


async def main() -> None:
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
        audio_chunks: list[bytes] = []
        async with session:
            await session.send_message("List files in the current directory and check status of 'stt-worker'.")
            async for event in session:
                if event.type == "tool_start":
                    print(f"[TOOL CALL] {event.tool.name}")
                elif event.type == "tool_end":
                    print(f"[TOOL END]  {event.tool.name} -> {str(event.output)[:120]}")
                elif event.type == "audio":
                    audio_chunks.append(event.audio.data)
                elif event.type == "error":
                    raise RuntimeError(f"Agent error: {event.error}")
                elif event.type == "agent_end":
                    break
        total = sum(len(c) for c in audio_chunks)
        assert total > 0, "Expected non-empty PCM16 audio response!"
        Path("agent_reply.pcm").write_bytes(b"".join(audio_chunks))
        print(f"[PASS] Received {total} bytes PCM16 audio -> agent_reply.pcm")


if __name__ == "__main__":
    asyncio.run(main())
