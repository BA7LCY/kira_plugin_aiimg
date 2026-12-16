"""FlowToolsBackend 的本地 aiohttp 模拟服务测试（按 flow2api 归一化返回形状）。"""

import asyncio
import base64
import io

import aiohttp
import aiohttp.web
import pytest

from core.net import URLFetchPolicy
from core.provider_registry import ProviderRegistry
from core.providers.base import FormatMismatchError, ProviderSettings
from core.providers.flow_tools import (
    FlowToolsBackend,
    build_flow_payload,
    extract_layers,
    extract_segments,
    normalize_flow_base_url,
    sniff_image_ext,
    try_decode_media_image,
)
from core.settings import FIELD_META, TEMPLATE_CATALOG
from core.tool_exposure import wants_tool


def _png_bytes(width: int = 64, height: int = 64) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (max(1, width), max(1, height)), (90, 120, 200)).save(buffer, format="PNG")
    return buffer.getvalue()


PNG_BYTES = _png_bytes()
B64_PNG = base64.b64encode(PNG_BYTES).decode()
SVG_TEXT = '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><rect width="10" height="10"/></svg>'


def _settings(base_url: str, **kw) -> ProviderSettings:
    values = {
        "id": "flow-mock",
        "template_key": "flow_tools",
        "base_url": base_url,
        "api_keys": ["sk-test"],
        "model": "",
        "timeout": 30,
        "max_retries": 1,
        "supports_edit": False,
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


def _make_app(state: dict) -> aiohttp.web.Application:
    app = aiohttp.web.Application()

    async def segments(request):
        state["segments_auth"] = request.headers.get("Authorization")
        if state["segments_auth"] != "Bearer sk-test":
            return aiohttp.web.json_response({"error": {"message": "bad key"}}, status=401)
        state["segments_json"] = await request.json()
        return aiohttp.web.json_response({
            "mediaId": "m-seg",
            "segments": [
                {"box": [10, 20, 300, 400], "label": "cat", "priority": 1},
                {"box": [320.0, 40.0, 500.0, 460.0], "label": "dog", "priority": 2},
            ],
            "frontendRpc": "CsdYNb",
        })

    async def decompose(request):
        state["decompose_json"] = await request.json()
        origin = state.get("origin", "")
        return aiohttp.web.json_response({
            "mediaId": "m-dec",
            "layers": [
                {"index": 0, "name": "bg", "mediaId": "l0", "url": f"{origin}/layer0.png"},
                {"index": 1, "name": "fg", "mediaId": "l1", "url": f"{origin}/layer1.png"},
            ],
            "frontendRpc": "b7qELb",
        })

    async def upsample(request):
        body = await request.json()
        state["upsample_json"] = body
        resolution = str(body.get("resolution") or "2k")
        origin = state.get("origin", "")
        if resolution == "4k":
            result = f"{origin}/big.png"
        elif resolution == "8k":
            result = B64_PNG
        else:
            result = "not-a-media-value"
        return aiohttp.web.json_response({
            "mediaId": "m-up",
            "resolution": "UPSAMPLE_IMAGE_RESOLUTION_" + resolution.upper().replace("K", "K"),
            "result": result,
        })

    async def svg_generate(request):
        state["svg_json"] = await request.json()
        return aiohttp.web.json_response({
            "svg": SVG_TEXT,
            "mediaId": "m-svg-gen",
            "layers": [{"index": 0, "name": "main", "mimeType": "image/svg+xml", "mediaId": "sl0"}],
            "frontendRpc": "NY6MHc",
        })

    async def svg_fetch(request):
        media_id = request.match_info["media_id"]
        return aiohttp.web.json_response({
            "svg": SVG_TEXT,
            "mediaId": media_id,
            "layers": [{"index": 0, "name": "main", "mimeType": "image/svg+xml", "mediaId": "sl0"}],
            "frontendRpc": "IeYTke",
        })

    def png_response(request):
        return aiohttp.web.Response(body=PNG_BYTES, content_type="image/png")

    app.router.add_post("/v1/flow/images/segments", segments)
    app.router.add_post("/v1/flow/images/decompose-layers", decompose)
    app.router.add_post("/v1/flow/images/upsample", upsample)
    app.router.add_post("/v1/flow/images/svg", svg_generate)
    app.router.add_get("/v1/flow/images/svg/{media_id}", svg_fetch)
    app.router.add_get("/layer0.png", png_response)
    app.router.add_get("/layer1.png", png_response)
    app.router.add_get("/big.png", png_response)
    return app


def _backend(origin: str, **kw) -> FlowToolsBackend:
    return FlowToolsBackend(
        _settings(origin, **kw),
        policy=URLFetchPolicy(trusted_origins=frozenset({origin})),
    )


def test_normalize_flow_base_url():
    assert normalize_flow_base_url("https://x.test") == "https://x.test/v1"
    assert normalize_flow_base_url("https://x.test/v1/") == "https://x.test/v1"
    assert normalize_flow_base_url("https://x.test/v1beta") == "https://x.test/v1"
    assert normalize_flow_base_url("https://x.test/v1/flow/images/segments") == "https://x.test/v1"
    assert normalize_flow_base_url("https://x.test/v1/flow/images") == "https://x.test/v1"
    assert normalize_flow_base_url("") == ""


def test_build_flow_payload_precedence():
    both = build_flow_payload("segment", image_data_url="data:image/png;base64,AAA", media_id="m1")
    assert both == {"mediaId": "m1"}
    only_image = build_flow_payload("decompose", image_data_url="data:image/png;base64,AAA")
    assert only_image == {"image": "data:image/png;base64,AAA"}
    up = build_flow_payload("upsample", media_id="m1", resolution="4K", aspect_ratio="16:9")
    assert up == {"resolution": "4k", "mediaId": "m1", "aspectRatio": "16:9"}
    svg = build_flow_payload("svg_generate", prompt="a fox", reference_media_ids=[" r1 ", "", "r2"])
    assert svg == {"prompt": "a fox", "referenceMediaIds": ["r1", "r2"]}
    assert build_flow_payload("svg_fetch", media_id="m1") == {}


def test_extract_helpers_and_decode():
    segments = extract_segments({"segments": [{"box": [1.9, 2.1, 3, 4], "label": "a", "priority": 2.0}]})
    assert segments == [{"box": [1, 2, 3, 4], "label": "a", "priority": 2}]
    assert extract_segments(None) == []
    layers = extract_layers({"layers": [{"name": "bg", "url": "u"}]})
    assert layers[0]["index"] == 0 and layers[0]["name"] == "bg" and layers[0]["mediaId"] == ""
    assert extract_layers({"layers": "x"}) == []

    assert try_decode_media_image(f"data:image/png;base64,{B64_PNG}") == PNG_BYTES
    assert try_decode_media_image(B64_PNG) == PNG_BYTES
    assert try_decode_media_image(SVG_TEXT) == SVG_TEXT.encode("utf-8")
    assert try_decode_media_image("hello") is None
    assert sniff_image_ext(PNG_BYTES) == "png"
    assert sniff_image_ext(SVG_TEXT.encode("utf-8")) == "svg"
    assert sniff_image_ext(b"\xff\xd8\xff\xe0rest") == "jpeg"
    assert sniff_image_ext(b"plain bytes") == ""


def test_template_catalog_entry():
    entry = next(item for item in TEMPLATE_CATALOG if item["key"] == "flow_tools")
    assert entry["kind"] == "image"
    assert "base_url" in entry["fields"] and "api_keys" in entry["fields"]
    assert "timeout" in entry["fields"]
    assert all(field in FIELD_META for field in entry["fields"])


def test_registry_flow_provider(tmp_path):
    registry = ProviderRegistry(
        {"providers": [{
            "id": "flow1",
            "template_key": "flow_tools",
            "base_url": "https://flow.example.com",
            "api_keys": ["sk-test"],
            "timeout": 33,
        }]},
        data_dir=tmp_path,
    )
    assert registry.validate() == []
    settings = registry.get_settings("flow1")
    assert settings is not None and settings.timeout == 33 and settings.supports_edit is False
    backend = registry.get_flow_backend("flow1")
    assert isinstance(backend, FlowToolsBackend)
    assert registry.get_backend("flow1") is backend
    assert registry.list_flow_providers() == [{
        "id": "flow1",
        "template_key": "flow_tools",
        "base_url": "https://flow.example.com",
        "has_keys": True,
    }]
    assert registry.list_providers()[0]["capabilities"] == ["flow_tool"]
    asyncio.run(registry.close())


def test_segment_and_decompose_flows():
    async def scenario():
        state: dict = {}
        origin, runner = await _start(_make_app(state))
        state["origin"] = origin
        backend = _backend(origin)
        try:
            result = await backend.segment(image=PNG_BYTES)
            assert state["segments_auth"] == "Bearer sk-test"
            assert state["segments_json"]["image"].startswith("data:image/png;base64,")
            assert result.media_id == "m-seg"
            assert [item["label"] for item in result.segments] == ["cat", "dog"]
            assert result.segments[1]["box"] == [320, 40, 500, 460]
            assert len(result.images) == 1
            assert result.images[0].data[:8] == b"\x89PNG\r\n\x1a\n"
            assert result.images[0].ext in ("png", "jpeg")

            by_media = await backend.segment(media_id="m-1")
            assert state["segments_json"] == {"mediaId": "m-1"}
            assert by_media.images == [] and len(by_media.segments) == 2

            with pytest.raises(ValueError):
                await backend.segment()

            dec = await backend.decompose(image=PNG_BYTES)
            assert dec.media_id == "m-dec"
            assert [layer["name"] for layer in dec.layers] == ["bg", "fg"]
            assert len(dec.images) == 2
            assert all(item.data[:8] == b"\x89PNG\r\n\x1a\n" for item in dec.images)
            assert dec.unresolved == []
        finally:
            await backend.close()
            await runner.cleanup()

    asyncio.run(scenario())


def test_upsample_and_svg_flows():
    async def scenario():
        state: dict = {}
        origin, runner = await _start(_make_app(state))
        state["origin"] = origin
        backend = _backend(origin)
        try:
            up4k = await backend.upsample(image=PNG_BYTES, resolution="4k")
            assert len(up4k.images) == 1 and up4k.resolution.endswith("_4K")
            assert state["upsample_json"]["resolution"] == "4k"

            up8k = await backend.upsample(media_id="m-9", resolution="8k")
            assert len(up8k.images) == 1 and up8k.images[0].data == PNG_BYTES

            up2k = await backend.upsample(media_id="m-9", resolution="2k")
            assert up2k.images == [] and up2k.unresolved == ["not-a-media-value"]

            gen = await backend.svg_generate(prompt="a fox")
            assert gen.svg_text == SVG_TEXT
            assert gen.media_id == "m-svg-gen"
            assert len(gen.layers) == 1
            assert state["svg_json"] == {"prompt": "a fox"}

            fetched = await backend.svg_fetch("m-svg-9")
            assert fetched.media_id == "m-svg-9" and fetched.svg_text == SVG_TEXT

            with pytest.raises(ValueError):
                await backend.svg_fetch("")
            with pytest.raises(ValueError):
                await backend.svg_generate()
            with pytest.raises(FormatMismatchError):
                await backend.generate("a cat")
            with pytest.raises(FormatMismatchError):
                await backend.edit("a cat")
        finally:
            await backend.close()
            await runner.cleanup()

    asyncio.run(scenario())


def test_flow_tool_exposure_gate():
    assert wants_tool("flow_image_tool", "画一只橘猫") is False
    assert wants_tool("flow_image_tool", "在吗") is False
    assert wants_tool("flow_image_tool", "把这张图分割一下") is True
    assert wants_tool("flow_image_tool", "把这张图拆层") is True
    assert wants_tool("flow_image_tool", "生成一个 SVG 矢量图") is True
    assert wants_tool("flow_image_tool", "调用 flow_image_tool 处理一下") is True


def test_wrong_key_raises_http_error():
    async def scenario():
        state: dict = {}
        origin, runner = await _start(_make_app(state))
        state["origin"] = origin
        backend = _backend(origin, api_keys=["wrong-key"])
        try:
            with pytest.raises(RuntimeError, match="401"):
                await backend.segment(media_id="m-1")
        finally:
            await backend.close()
            await runner.cleanup()

    asyncio.run(scenario())
