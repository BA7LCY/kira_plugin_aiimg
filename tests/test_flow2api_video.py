"""flow2api_video：文案、注册、请求映射与 SSE/非流式解析的离线测试。"""

import asyncio
import base64
import json
from pathlib import Path

import aiohttp
import aiohttp.web
import pytest

from core import model_presets as models_mod
from core import settings as S
from core.provider_registry import ProviderRegistry
from core.providers.base import FormatMismatchError, ProviderSettings
from core.providers.flow2api_video import (
    Flow2APIVideoBackend,
    Flow2APIVideoError,
    chat_completions_url,
    extract_video_url,
    parse_response_text,
)

PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
EXPECTED_HINT = "这是本连接的默认画幅。它只在其他来源都没有指定画幅时生效；Gemini 官方格式请填具体像素尺寸，例如 1024x1024（方图、1K 档）、1152x2048（竖版、2K 档）、756x1344（竖版、1K 档）；系统会把它换算成比例和分辨率档位，实际像素由服务商决定。只写 9:16 或 4K，或写 9:16 2K、3:4 4K 这种“比例 + 档位”组合，在这一栏当前不会按预期生效；要按比例和档位设置，请写在功能链路的画幅里，例如 9:16 2K。"


def _settings(base_url: str, **kw) -> ProviderSettings:
    values = dict(
        id="flowvid",
        template_key="flow2api_video",
        base_url=base_url,
        api_keys=["ak-test"],
        model="omni-1.2-flash",
        generate_request_mode="stream",
        timeout=30,
        max_retries=0,
    )
    values.update(kw)
    return ProviderSettings(**values)


def _png(tmp_path: Path) -> Path:
    path = tmp_path / "reference.png"
    path.write_bytes(PNG_1PX)
    return path


class MockFlow2API:
    """Small local stand-in for /v1/chat/completions and the result file."""

    def __init__(self, mode: str = "non_stream"):
        self.mode = mode
        self.status = 200
        self.error_message = "bad request for secret-key-123"
        self.requests: list[dict] = []
        self.video_requests = 0
        self.video_bytes = b"mock-video-bytes"
        self.origin = ""
        self.base_url = ""

    @property
    def video_url(self) -> str:
        return f"{self.origin}/videos/result.mp4"

    async def __aenter__(self):
        app = aiohttp.web.Application()
        app.router.add_post("/v1/chat/completions", self._handle_chat)
        app.router.add_get("/videos/result.mp4", self._handle_video)
        self._runner = aiohttp.web.AppRunner(app)
        await self._runner.setup()
        self._site = aiohttp.web.TCPSite(self._runner, "127.0.0.1", 0)
        await self._site.start()
        port = self._site._server.sockets[0].getsockname()[1]
        self.origin = f"http://127.0.0.1:{port}"
        self.base_url = f"{self.origin}/v1"
        return self

    async def __aexit__(self, *exc):
        await self._runner.cleanup()

    async def _handle_chat(self, request: aiohttp.web.Request):
        payload = await request.json()
        self.requests.append(
            {
                "path": request.path,
                "headers": {key.lower(): value for key, value in request.headers.items()},
                "payload": payload,
            }
        )
        if self.status != 200:
            return aiohttp.web.json_response(
                {"error": {"message": self.error_message}}, status=self.status
            )
        if self.mode == "stream":
            response = aiohttp.web.StreamResponse(
                status=200, headers={"Content-Type": "text/event-stream"}
            )
            await response.prepare(request)
            split = len(self.video_url) // 2
            chunks = [
                {"choices": [{"index": 0, "delta": {"reasoning_content": "生成中"}}]},
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": "```html\n<video src='" + self.video_url[:split]
                            },
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": self.video_url[split:]
                                + "' controls></video>\n```"
                            },
                            "finish_reason": "stop",
                        }
                    ]
                },
            ]
            for chunk in chunks:
                await response.write(
                    ("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode()
                )
            await response.write(b"data: [DONE]\n\n")
            await response.write_eof()
            return response
        if self.mode == "urls":
            return aiohttp.web.json_response(
                {
                    "choices": [{"message": {"content": "done"}}],
                    "urls": [self.video_url],
                }
            )
        content = (
            "```html\n"
            f"<video src='{self.video_url}' data-media-id='v1' controls></video>\n"
            "```"
        )
        return aiohttp.web.json_response(
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ]
            }
        )

    async def _handle_video(self, request: aiohttp.web.Request):
        self.video_requests += 1
        return aiohttp.web.Response(body=self.video_bytes, content_type="video/mp4")


async def _wait(coro):
    return await asyncio.wait_for(coro, timeout=15)


def _run(coro):
    return asyncio.run(_wait(coro))


def test_gemini_hint_override_and_flow2api_video_registration():
    templates = {item["key"]: item for item in S.template_catalog()}
    assert templates["gemini_native"]["field_overrides"]["default_size"]["hint"] == EXPECTED_HINT
    assert S.field_meta()["default_size"]["hint"] == "可写 1024x1024、4K 或 3:4 4K。留空用设置里的默认输出。"
    assert "default_size" not in (templates["openai_chat"].get("field_overrides") or {})

    flow = templates["flow2api_video"]
    assert flow["kind"] == "video"
    assert set(flow["fields"]) == {
        "base_url",
        "api_keys",
        "generate_request_mode",
        "timeout_seconds",
        "max_concurrent",
    }
    assert flow["field_overrides"]["generate_request_mode"]["options"] == [
        "stream",
        "non_stream",
    ]
    defaults = S.provider_defaults("flow2api_video")
    assert defaults["generate_request_mode"] == "stream"
    assert defaults["timeout_seconds"] == 1800
    assert defaults["max_concurrent"] == 0
    assert models_mod.template_features()["flow2api_video"] == ["generate_video"]

    rows = models_mod.normalize_models(
        {
            "id": "flowvid",
            "template_key": "flow2api_video",
            "models": [{"model": "omni-1.2-flash"}],
        }
    )
    assert len(rows) == 1
    assert rows[0]["features"] == ["generate_video"]
    assert rows[0]["video_modes"] == ["text", "image", "reference"]


def test_provider_registry_builds_flow2api_video_backend(tmp_path):
    registry = ProviderRegistry(
        {
            "providers": [
                {
                    "id": "flowvid",
                    "template_key": "flow2api_video",
                    "base_url": "https://flow2api.example.test/v1",
                    "api_keys": ["ak-test"],
                    "generate_request_mode": "non_stream",
                }
            ]
        },
        data_dir=tmp_path,
    )
    assert "flowvid" in registry.video_provider_ids()
    backend = registry.get_video_backend("flowvid")
    assert isinstance(backend, Flow2APIVideoBackend)
    assert backend.use_stream is False


def test_chat_completions_url_normalization_and_guards():
    assert chat_completions_url("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000/v1/chat/completions"
    assert chat_completions_url("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000/v1/chat/completions"
    assert chat_completions_url("http://127.0.0.1:8000/v1/chat/completions") == "http://127.0.0.1:8000/v1/chat/completions"
    assert chat_completions_url("http://127.0.0.1:8000") == "http://127.0.0.1:8000/v1/chat/completions"
    with pytest.raises(ValueError):
        chat_completions_url("http://127.0.0.1:8000/v1beta")
    with pytest.raises(ValueError):
        chat_completions_url("ftp://example.test/v1")


def test_build_payload_maps_reference_image_seconds_aspect_and_model(tmp_path):
    backend = Flow2APIVideoBackend(_settings("http://127.0.0.1:9/v1"))
    payload = backend.build_payload(
        "一只橘猫",
        seconds="8",
        mode="reference",
        images=[_png(tmp_path)],
        extra={"aspect_ratio": "9:16"},
        model_options={"model": "omni-1.2-flash"},
    )
    assert payload["model"] == "omni-1.2-flash"
    assert payload["stream"] is True
    assert payload["durationSeconds"] == 8
    assert payload["aspectRatio"] == "9:16"
    content = payload["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "一只橘猫"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(PNG_1PX).decode()

    text_payload = backend.build_payload(
        "一只橘猫", mode="text", model_options={"model": "omni-1.2-flash"}
    )
    assert text_payload["messages"][0]["content"] == [{"type": "text", "text": "一只橘猫"}]
    assert "durationSeconds" not in text_payload
    assert "aspectRatio" not in text_payload

    legacy_payload = backend.build_payload("一只橘猫", mode="text")
    assert legacy_payload["model"] == "omni-1.2-flash"


def test_build_payload_rejects_unsupported_inputs(tmp_path):
    backend = Flow2APIVideoBackend(_settings("http://127.0.0.1:9/v1"))
    image = _png(tmp_path)
    model_options = {"model": "omni-1.2-flash"}

    with pytest.raises(ValueError, match="只支持 16:9 或 9:16"):
        backend.build_payload(
            "x", mode="reference", images=[image], extra={"aspect_ratio": "1:1"},
            model_options=model_options,
        )
    with pytest.raises(FormatMismatchError):
        backend.build_payload("x", mode="text", images=[image], model_options=model_options)
    with pytest.raises(FormatMismatchError):
        backend.build_payload("x", mode="image", model_options=model_options)
    with pytest.raises(FormatMismatchError):
        backend.build_payload("x", mode="keyframe", images=[image], model_options=model_options)
    with pytest.raises(ValueError, match="seconds"):
        backend.build_payload("x", mode="text", seconds="8s", model_options=model_options)
    with pytest.raises(FormatMismatchError):
        backend.build_payload("x", mode="text", audio=tmp_path / "voice.mp3", model_options=model_options)


def test_non_stream_request_and_downloadable_result(tmp_path):
    async def scenario():
        async with MockFlow2API("non_stream") as mock:
            backend = Flow2APIVideoBackend(
                _settings(mock.base_url, generate_request_mode="non_stream"), tmp_path
            )
            result = await backend.generate_video(
                "一只橘猫",
                seconds="8",
                mode="reference",
                images=[_png(tmp_path)],
                extra={"aspect_ratio": "9:16"},
                model_options={"model": "omni-1.2-flash"},
            )
            assert result.url == mock.video_url
            assert result.model == "omni-1.2-flash"
            assert result.size == "9:16"
            assert result.duration == "8"
            request = mock.requests[0]
            assert request["path"] == "/v1/chat/completions"
            assert request["headers"]["authorization"] == "Bearer ak-test"
            assert request["payload"]["stream"] is False
            assert request["payload"]["model"] == "omni-1.2-flash"
            assert request["payload"]["durationSeconds"] == 8
            assert request["payload"]["aspectRatio"] == "9:16"
            image_part = request["payload"]["messages"][0]["content"][1]
            assert image_part["image_url"]["url"].startswith("data:image/png;base64,")

            async with aiohttp.ClientSession() as session:
                async with session.get(result.url) as response:
                    assert response.status == 200
                    assert await response.read() == mock.video_bytes
            assert mock.video_requests == 1

    _run(scenario())


def test_stream_request_parses_split_sse_content(tmp_path):
    async def scenario():
        async with MockFlow2API("stream") as mock:
            backend = Flow2APIVideoBackend(
                _settings(mock.base_url, generate_request_mode="stream"), tmp_path
            )
            result = await backend.generate_video(
                "一阵风", mode="text", model_options={"model": "omni-1.2-flash"}
            )
            assert result.url == mock.video_url
            request = mock.requests[0]
            assert request["headers"]["accept"] == "text/event-stream"
            assert request["payload"]["stream"] is True
            assert request["payload"]["messages"][0]["content"] == [
                {"type": "text", "text": "一阵风"}
            ]
            assert "durationSeconds" not in request["payload"]

    _run(scenario())


def test_json_urls_fallback_and_error_excerpt():
    content, urls, errors = parse_response_text(
        json.dumps({"urls": ["https://cdn.example.test/video.mp4"], "choices": []}),
        "application/json",
    )
    assert errors == []
    assert extract_video_url(content, urls) == "https://cdn.example.test/video.mp4"


def test_http_error_is_raised_and_key_is_redacted(tmp_path):
    async def scenario():
        async with MockFlow2API("non_stream") as mock:
            mock.status = 400
            backend = Flow2APIVideoBackend(
                _settings(
                    mock.base_url,
                    generate_request_mode="non_stream",
                    api_keys=["secret-key-123"],
                ),
                tmp_path,
            )
            with pytest.raises(Flow2APIVideoError) as exc_info:
                await backend.generate_video(
                    "x", mode="text", model_options={"model": "omni-1.2-flash"}
                )
            message = str(exc_info.value)
            assert "HTTP 400" in message
            assert "secret-key-123" not in message
            assert mock.requests[0]["headers"]["authorization"] == "Bearer secret-key-123"

    _run(scenario())
