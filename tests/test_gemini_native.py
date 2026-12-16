"""GeminiNativeBackend 的本地 aiohttp 模拟服务测试。"""

import asyncio
import base64
import io
from pathlib import Path

import aiohttp
import aiohttp.web

from core.net import URLFetchPolicy
from core.output_spec import OutputIntent
from core.providers.base import ProviderSettings
from core.providers.gemini_native import (
    GeminiNativeBackend,
    build_gemini_payload,
    normalize_gemini_base_url,
    parse_gemini_response,
)


def _png_bytes(width: int = 64, height: int = 64) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (max(1, width), max(1, height)), (90, 120, 200)).save(buffer, format="PNG")
    return buffer.getvalue()


PNG_BYTES = _png_bytes()
B64_PNG = base64.b64encode(PNG_BYTES).decode()


def _settings(base_url: str, **kw) -> ProviderSettings:
    values = {
        "id": "mock",
        "template_key": "gemini_native",
        "base_url": base_url,
        "api_keys": ["sk-test"],
        "model": "gemini-test",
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


def test_normalize_base_url():
    assert normalize_gemini_base_url("https://generativelanguage.googleapis.com/v1beta/models") == \
        "https://generativelanguage.googleapis.com/v1beta/models"
    assert normalize_gemini_base_url("https://gw.example.com/v1") == \
        "https://gw.example.com/v1beta/models"
    assert normalize_gemini_base_url("https://gw.example.com/v1/chat/completions") == \
        "https://gw.example.com/v1beta/models"
    assert normalize_gemini_base_url("https://gw.example.com") == \
        "https://gw.example.com/v1beta/models"


def test_build_and_parse_payload():
    payload = build_gemini_payload(
        "a cat", [(PNG_BYTES, "image/png")],
        aspect_ratio="9:16", image_size="2K", thinking_level="high",
    )
    config = payload["generationConfig"]
    assert config["responseModalities"] == ["TEXT", "IMAGE"]
    assert config["imageConfig"] == {"aspectRatio": "9:16", "imageSize": "2K"}
    assert config["thinkingConfig"] == {"thinkingLevel": "high"}
    parts = payload["contents"][0]["parts"]
    assert parts[0] == {"text": "a cat"}
    assert parts[1]["inlineData"]["mimeType"] == "image/png"
    assert parts[1]["inlineData"]["data"] == B64_PNG

    response = {"candidates": [{"content": {"parts": [
        {"thought": True, "text": "thinking"},
        {"inlineData": {"mimeType": "image/png", "data": B64_PNG}},
    ]}}]}
    images, refs = parse_gemini_response(response)
    assert images == [PNG_BYTES]
    assert refs == []

    text_only = {"candidates": [{"content": {"parts": [
        {"text": f"here: ![img](data:image/png;base64,{B64_PNG})"},
    ]}}]}
    images, refs = parse_gemini_response(text_only)
    assert images == []
    assert refs and refs[0].startswith("data:image/png;base64,")


def test_generate_inline_data(tmp_path):
    async def scenario():
        state = {}
        app = aiohttp.web.Application()

        async def handler(request):
            state["json"] = await request.json()
            state["goog_key"] = request.headers.get("x-goog-api-key")
            state["auth"] = request.headers.get("Authorization")
            body = {"candidates": [{"content": {"parts": [
                {"inlineData": {"mimeType": "image/png", "data": B64_PNG}},
            ]}}]}
            return aiohttp.web.json_response(body)

        app.router.add_post("/v1beta/models/{model}:generateContent", handler)
        origin, runner = await _start(app)
        backend = GeminiNativeBackend(
            _settings(f"{origin}/v1", thinking_level="high"),
            policy=URLFetchPolicy(trusted_origins=frozenset({origin})),
        )
        try:
            results = await backend.generate(
                "a cat", intent=OutputIntent(exact_size="1080x1920"),
            )
        finally:
            await backend.close()
            await runner.cleanup()
        assert results[0].data == PNG_BYTES
        assert results[0].model == "gemini-test"
        assert state["goog_key"] == "sk-test"
        assert state["auth"] == "Bearer sk-test"
        config = state["json"]["generationConfig"]
        assert config["imageConfig"]["aspectRatio"] == "9:16"
        assert config["imageConfig"]["imageSize"] == "2K"
        assert config["thinkingConfig"] == {"thinkingLevel": "high"}

    asyncio.run(scenario())


def test_edit_sends_inline_reference(tmp_path):
    src = tmp_path / "input.png"
    src.write_bytes(PNG_BYTES)

    async def scenario():
        state = {}
        app = aiohttp.web.Application()

        async def handler(request):
            state["json"] = await request.json()
            body = {"candidates": [{"content": {"parts": [
                {"inlineData": {"mimeType": "image/png", "data": B64_PNG}},
            ]}}]}
            return aiohttp.web.json_response(body)

        app.router.add_post("/v1beta/models/{model}:generateContent", handler)
        origin, runner = await _start(app)
        backend = GeminiNativeBackend(
            _settings(origin),
            policy=URLFetchPolicy(trusted_origins=frozenset({origin})),
        )
        try:
            results = await backend.edit("make it blue", [Path(src)])
        finally:
            await backend.close()
            await runner.cleanup()
        assert results[0].data == PNG_BYTES
        parts = state["json"]["contents"][0]["parts"]
        assert parts[0] == {"text": "make it blue"}
        assert parts[1]["inlineData"]["data"] == B64_PNG

    asyncio.run(scenario())


def test_http_error_detail(tmp_path):
    async def scenario():
        app = aiohttp.web.Application()

        async def handler(request):
            await request.read()
            return aiohttp.web.json_response(
                {"error": {"message": "bad prompt rejected", "status": "INVALID_ARGUMENT"}},
                status=400,
            )

        app.router.add_post("/v1beta/models/{model}:generateContent", handler)
        origin, runner = await _start(app)
        backend = GeminiNativeBackend(_settings(origin))
        raised = ""
        try:
            await backend.generate("x")
        except RuntimeError as exc:
            raised = str(exc)
        finally:
            await backend.close()
            await runner.cleanup()
        assert "bad prompt rejected" in raised

    asyncio.run(scenario())
