import json

import httpx2
import pytest

from speech_to_speech.api.openai_realtime.audio_client import load_realtime_tool_module


@pytest.fixture
def requests(monkeypatch):
    seen = []

    def install(response):
        def handle(request):
            seen.append(request)
            if isinstance(response, Exception):
                raise response
            return response

        client = httpx2.AsyncClient
        monkeypatch.setattr(
            httpx2, "AsyncClient", lambda **kwargs: client(transport=httpx2.MockTransport(handle), **kwargs)
        )

    monkeypatch.setenv("CONTEXT_DEV_API_KEY", "fixture-key")
    return seen, install


@pytest.mark.asyncio
async def test_search_only_returns_python_documentation(requests):
    seen, install = requests
    hit = {"title": "pathlib", "description": "A path", "url": "https://docs.python.org/3/library/pathlib.html"}
    hits = [
        None,
        {**hit, "url": "https://docs.python.org.example.org/"},
        {**hit, "url": "https://docs.python.org@other.example/"},
        {**hit, "url": "http://docs.python.org/"},
        hit,
        {"title": "Index", "url": "https://docs.python.org/3/"},
    ]
    install(httpx2.Response(200, json={"results": hits}))
    tools, execute, followup = load_realtime_tool_module("examples.realtime_python_docs_tool")
    assert not seen and followup
    assert tools[0]["parameters"]["additionalProperties"] is False
    result = await execute(tools[0]["name"], {"query": " pathlib "})
    assert result.create_response and result.output["answer"] is None
    assert result.output["results"] == [
        {"title": "pathlib", "snippet": "A path", "url": hit["url"]},
        {"title": "Index", "snippet": "", "url": "https://docs.python.org/3/"},
    ]
    (request,) = seen
    assert request.method == "POST" and str(request.url) == "https://api.context.dev/v1/search"
    assert request.headers["Authorization"] == "Bearer fixture-key"
    assert json.loads(request.content) == {
        "query": "pathlib",
        "index": {"id": "web", "includeDomains": ["docs.python.org"]},
        "limit": 3,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [0, 4])
async def test_empty_and_bounded_results(requests, count):
    seen, install = requests
    hit = {"title": "x" * 180, "description": "y" * 600, "url": "https://docs.python.org/3/"}
    install(httpx2.Response(200, json={"results": [hit] * count}))
    _, execute, _ = load_realtime_tool_module("examples.realtime_python_docs_tool")
    result = await execute("search_python_docs", {"query": "pathlib"})
    assert len(result.output["results"]) == min(count, 3)
    for item in result.output["results"]:
        assert len(item["title"]) == 120 and len(item["snippet"]) == 400
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_no_request_for_invalid_arguments_or_missing_key(requests, monkeypatch):
    seen, install = requests
    install(httpx2.Response(200, json={"results": []}))
    _, execute, _ = load_realtime_tool_module("examples.realtime_python_docs_tool")
    with pytest.raises(ValueError, match="Unknown tool"):
        await execute("other", {"query": "pathlib"})
    for query in (" ", None, "x" * 501):
        assert "error" in (await execute("search_python_docs", {"query": query})).output
    monkeypatch.delenv("CONTEXT_DEV_API_KEY")
    result = await execute("search_python_docs", {"query": "pathlib"})
    assert "CONTEXT_DEV_API_KEY" in result.output["error"]
    assert not seen


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(307, headers={"Location": "https://other.example/"}),
        httpx2.Response(401, text="fixture-key"),
        httpx2.Response(429),
        httpx2.Response(503),
        httpx2.Response(200, text="not JSON"),
        httpx2.Response(200, json={"results": {}}),
        httpx2.ReadTimeout("fixture-key"),
    ],
)
async def test_failures_do_not_forward_secrets_or_retry(requests, response, caplog):
    seen, install = requests
    install(response)
    _, execute, _ = load_realtime_tool_module("examples.realtime_python_docs_tool")
    result = await execute("search_python_docs", {"query": "pathlib"})
    assert result.create_response and "error" in result.output
    assert result.output["query"] == "pathlib"
    assert "fixture-key" not in caplog.text
    assert "fixture-key" not in result.output["error"]
    assert len(seen) == 1
