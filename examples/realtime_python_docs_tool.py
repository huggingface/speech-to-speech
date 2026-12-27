"""Use Context.dev to answer voice questions from the Python documentation."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any

import httpx2

from speech_to_speech.api.openai_realtime.audio_client import ToolResult

logger = logging.getLogger(__name__)

DOCS_HOST = "docs.python.org"
MAX_RESULTS = 3
TOOLS = [
    {
        "type": "function",
        "name": "search_python_docs",
        "description": "Look up a Python API in the official documentation. Returns titles, snippets and links.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Python API or topic to look up."}},
            "required": ["query"],
            "additionalProperties": False,
        },
    }
]


async def execute_tool(name: str, arguments: dict[str, Any]) -> ToolResult:
    """Return short documentation excerpts for a spoken follow-up."""
    if name != TOOLS[0]["name"]:
        raise ValueError(f"Unknown tool: {name}")
    query = arguments.get("query")
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 500:
        return ToolResult({"error": "Provide a Python documentation query of 1–500 characters."})
    key = os.environ.get("CONTEXT_DEV_API_KEY", "").strip()
    if not key or not key.isascii() or not key.isprintable():
        return ToolResult({"error": "Set CONTEXT_DEV_API_KEY to use Python documentation search."})

    query = query.strip()
    try:
        async with httpx2.AsyncClient(timeout=12.0, follow_redirects=False) as client:
            response = await client.post(
                "https://api.context.dev/v1/search",
                headers={"Authorization": f"Bearer {key}"},
                json={"query": query, "index": {"id": "web", "includeDomains": [DOCS_HOST]}, "limit": MAX_RESULTS},
            )
    except httpx2.RequestError:
        logger.warning("Context.dev documentation search is unreachable")
        return ToolResult({"query": query, "error": "Documentation search is temporarily unreachable."})
    if response.status_code != 200:
        logger.warning("Context.dev documentation search returned HTTP %d", response.status_code)
        return ToolResult({"query": query, "error": f"Documentation search failed (HTTP {response.status_code})."})

    try:
        data = response.json()
    except ValueError:
        data = None
    hits = data.get("results") if isinstance(data, dict) else None
    if not isinstance(hits, list):
        logger.warning("Context.dev documentation search returned an invalid response")
        return ToolResult({"query": query, "error": "Documentation search returned an invalid response."})

    results = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        url, title, snippet = (hit.get(field) for field in ("url", "title", "description"))
        # A domain filter can include subdomains. Keep only links on the exact HTTPS host.
        if not isinstance(url, str) or not url.startswith(f"https://{DOCS_HOST}/"):
            continue
        if not isinstance(title, str) or not title.strip():
            continue
        results.append({"title": title[:120], "snippet": snippet[:400] if isinstance(snippet, str) else "", "url": url})
        if len(results) == MAX_RESULTS:
            break
    return ToolResult(
        {
            "query": query,
            "searched_at": datetime.now(timezone.utc).date().isoformat(),
            "answer": None,
            "results": results,
        }
    )
