import base64
import io

import pytest
import safehttpx
from PIL import Image

from speech_to_speech.LLM.utils import HF_DOMAIN_WHITELIST, image_url_to_pil

# safehttpx is built on httpx2 from 0.2 and on httpx before that; both expose the same API.
http = getattr(safehttpx, "httpx2", None) or safehttpx.httpx


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 3), "red").save(buffer, format="PNG")
    return buffer.getvalue()


def test_data_uri_is_decoded_without_a_request(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("a data URI must not trigger a request")

    monkeypatch.setattr(safehttpx, "get_sync", fail)
    image = image_url_to_pil("data:image/png;base64," + base64.b64encode(_png_bytes()).decode("ascii"))
    assert image.size == (2, 3)


def test_url_is_fetched_with_safehttpx(monkeypatch):
    calls = []

    def fake_get_sync(url, **kwargs):
        calls.append((url, kwargs))
        return http.Response(200, content=_png_bytes(), request=http.Request("GET", url))

    monkeypatch.setattr(safehttpx, "get_sync", fake_get_sync)
    image = image_url_to_pil("https://example.com/image.png")
    assert image.size == (2, 3)
    assert calls == [
        (
            "https://example.com/image.png",
            {"domain_whitelist": HF_DOMAIN_WHITELIST, "timeout": 10, "follow_redirects": True},
        )
    ]


@pytest.mark.parametrize(
    "url",
    [
        "https://huggingface.co/datasets/org/repo/resolve/main/image.png",
        "https://cdn-lfs.hf.co/repos/image.png",
    ],
)
def test_hugging_face_hosts_skip_the_public_address_check(monkeypatch, url):
    def fail(*args, **kwargs):
        raise AssertionError("a Hugging Face host must not be resolved for validation")

    # Even if the host would resolve to an internal address, as it can inside
    # Hugging Face infrastructure, the URL is fetched.
    monkeypatch.setattr(safehttpx, "resolve_public_ips", fail, raising=False)
    monkeypatch.setattr(safehttpx, "validate_url", fail)
    real_client = http.Client
    local = http.MockTransport(lambda request: http.Response(200, content=_png_bytes()))
    monkeypatch.setattr(http, "Client", lambda transport=None: real_client(transport=local))
    assert image_url_to_pil(url).size == (2, 3)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/image.png",
        "http://localhost/image.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/image.png",
    ],
)
def test_non_public_urls_are_rejected(url):
    with pytest.raises(ValueError, match="failed validation"):
        image_url_to_pil(url)
