"""openai_chat 补强：模型名后缀与 flow2api 响应样本回归。"""

import asyncio
import base64
import io
import json

import aiohttp
import aiohttp.web

from core.net import URLFetchPolicy
from core.output_spec import OutputIntent
from core.providers.base import ProviderSettings
from core.providers.openai_chat import (
    OpenAIChatImageBackend,
    _flow_ratio_word,
    _flow_resolution_word,
    _media_refs_from_sse_text,
)


def _png_bytes(width: int = 64, height: int = 64) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (max(1, width), max(1, height)), (120, 200, 90)).save(buffer, format="PNG")
    return buffer.getvalue()


PNG_BYTES = _png_bytes()
B64_PNG = base64.b64encode(PNG_BYTES).decode()


def _settings(base_url: str, **kw) -> ProviderSettings:
    values = {
        "id": "mock",
        "template_key": "openai_chat",
        "base_url": base_url,
        "api_keys": ["sk-test"],
        "model": "gemini-3.1-flash-image",
        "max_retries": 1,
    }
    values.update(kw)
    return ProviderSettings(**values)


async def _start(app):
    runner = aiohttp.web.AppRunner(app)
    await runner.setup()
    site = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return f"http://127.0.0.1:{port}", runner


def test_flow_word_helpers():
    assert _flow_ratio_word("9:16", "") == "portrait"
    assert _flow_ratio_word(None, "1080x1920") == "portrait"
    assert _flow_ratio_word("3:2", "") == "three-two"
    assert _flow_ratio_word("7:5", "") == ""
    assert _flow_resolution_word("3840x2160", "") == "4k"
    assert _flow_resolution_word("2048x1152", "") == "2k"
    assert _flow_resolution_word("1024x1024", "2K") == "2k"
    assert _flow_resolution_word("1024x1024", "") == ""


def test_request_model_name_switches():
    backend = OpenAIChatImageBackend(_settings("http://127.0.0.1:9/v1"))
    base = "gemini-3.1-flash-image"
    assert backend._request_model_name(
        base, size="1080x1920", resolution="", aspect_ratio="9:16", extra_body={},
    ) == base
    assert backend._request_model_name(
        base, size="1080x1920", resolution="", aspect_ratio="9:16",
        extra_body={"append_ratio_to_model": True},
    ) == "gemini-3.1-flash-image-portrait"
    assert backend._request_model_name(
        base, size="2048x1152", resolution="", aspect_ratio="9:16",
        extra_body={"append_ratio_to_model": True, "append_resolution_to_model": True},
    ) == "gemini-3.1-flash-image-portrait-2k"
    suffixed = "gemini-3.1-flash-image-portrait"
    assert backend._request_model_name(
        suffixed, size="1080x1920", resolution="", aspect_ratio="9:16",
        extra_body={"append_ratio_to_model": True},
    ) == suffixed


def test_sse_media_refs_sample():
    chunk = {"choices": [{"delta": {"content": "![img](https://cdn.example.com/fife/abc.png)"}}]}
    text = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n"
    assert _media_refs_from_sse_text(text) == ["https://cdn.example.com/fife/abc.png"]


def test_stream_generate_uses_suffixed_model():
    async def scenario():
        state = {}
        app = aiohttp.web.Application()

        async def chat(request):
            state["json"] = await request.json()
            chunk = {"choices": [{"delta": {"content": f"![img](data:image/png;base64,{B64_PNG})"}}]}
            body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n"
            return aiohttp.web.Response(text=body, content_type="text/event-stream")

        app.router.add_post("/v1/chat/completions", chat)
        origin, runner = await _start(app)
        backend = OpenAIChatImageBackend(
            _settings(
                origin,
                generate_request_mode="stream",
                extra_body={"append_ratio_to_model": True},
            ),
            policy=URLFetchPolicy(trusted_origins=frozenset({origin})),
        )
        try:
            results = await backend.generate(
                "a portrait", intent=OutputIntent(exact_size="1080x1920"),
            )
        finally:
            await backend.close()
            await runner.cleanup()
        assert results[0].data == PNG_BYTES
        assert state["json"]["model"] == "gemini-3.1-flash-image-portrait"
        assert state["json"]["stream"] is True

    asyncio.run(scenario())


def test_nonstream_generate_downloads_fife_url():
    async def scenario():
        state = {}
        app = aiohttp.web.Application()

        async def chat(request):
            state["json"] = await request.json()
            origin = f"{request.scheme}://{request.host}"
            body = {"choices": [{"message": {"content": f"![img]({origin}/fife.png)"}}]}
            return aiohttp.web.json_response(body)

        async def serve_image(request):
            return aiohttp.web.Response(body=PNG_BYTES, content_type="image/png")

        app.router.add_post("/v1/chat/completions", chat)
        app.router.add_get("/fife.png", serve_image)
        origin, runner = await _start(app)
        backend = OpenAIChatImageBackend(
            _settings(origin, generate_request_mode="non_stream"),
            policy=URLFetchPolicy(trusted_origins=frozenset({origin})),
        )
        try:
            results = await backend.generate("a picture")
        finally:
            await backend.close()
            await runner.cleanup()
        assert results[0].data == PNG_BYTES
        assert state["json"]["model"] == "gemini-3.1-flash-image"
        assert state["json"]["stream"] is False

    asyncio.run(scenario())
