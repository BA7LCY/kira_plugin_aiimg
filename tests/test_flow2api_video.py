"""flow2api_video：双协议、注册、请求映射与流式/非流式解析的离线测试。"""

import asyncio
import base64
import json
import struct
from pathlib import Path

import aiohttp
import aiohttp.web
import pytest
from PIL import Image

from core import model_presets as models_mod
from core import settings as S
from core.provider_registry import ProviderRegistry
from core.providers.base import FormatMismatchError, ProviderSettings
from core.providers.flow2api_video import (
    Flow2APIVideoBackend,
    Flow2APIVideoError,
    chat_completions_url,
    extract_video_url,
    gemini_video_url,
    parse_response_text,
)
from test_plugin_lifecycle import (  # noqa: F401
    _FakeManager,
    _HTTPException,
    _config,
    _fastapi_stub,
    _message_event,
    _ready_plugin,
    _tool_event,
    plugin_module,
)

PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
def _box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def _valid_mp4() -> bytes:
    hdlr = _box(b"hdlr", b"\x00" * 8 + b"vide" + b"\x00" * 12)
    moov = _box(b"moov", _box(b"trak", _box(b"mdia", hdlr)))
    ftyp = _box(b"ftyp", b"isom\x00\x00\x02\x00isomiso2avc1mp41")
    return ftyp + moov + _box(b"mdat", b"\x00" * 32)


EXPECTED_HINT = "这是本连接的默认画幅。它只在其他来源都没有指定画幅时生效；Gemini 官方格式请填具体像素尺寸，例如 1024x1024（方图、1K 档）、1152x2048（竖版、2K 档）、756x1344（竖版、1K 档）；系统会把它换算成比例和分辨率档位，实际像素由服务商决定。只写 9:16 或 4K，或写 9:16 2K、3:4 4K 这种“比例 + 档位”组合，在这一栏当前不会按预期生效；要按比例和档位设置，请写在功能链路的画幅里，例如 9:16 2K。"


def _settings(base_url: str, **kw) -> ProviderSettings:
    values = dict(
        id="flowvid",
        template_key="flow2api_video",
        api_protocol="openai",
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


def _second_png(tmp_path: Path) -> Path:
    path = tmp_path / "last-frame.png"
    Image.new("RGB", (2, 2), (255, 0, 0)).save(path, format="PNG")
    return path


def _third_png(tmp_path: Path) -> Path:
    path = tmp_path / "reference-2.png"
    Image.new("RGB", (3, 3), (0, 0, 255)).save(path, format="PNG")
    return path


def _provider(**kw) -> dict:
    values = S.provider_defaults("flow2api_video")
    values.update(
        id="flowvid",
        base_url="https://flow2api.example.test/v1",
        api_keys=["ak-test"],
        models=[{"model": "omni-1.2-flash"}],
    )
    values.update(kw)
    return values


class MockFlow2API:
    """Small local stand-in for the OpenAI and Gemini video endpoints plus the result file."""

    def __init__(self, mode: str = "non_stream", protocol: str = "openai"):
        self.mode = mode
        self.protocol = protocol
        self.status = 200
        self.error_message = "bad request for secret-key-123"
        self.requests: list[dict] = []
        self.video_requests = 0
        self.video_bytes = _valid_mp4()
        self.origin = ""
        self.base_url = ""

    @property
    def video_url(self) -> str:
        return f"{self.origin}/videos/result.mp4"

    async def __aenter__(self):
        app = aiohttp.web.Application()
        if self.protocol == "gemini":
            app.router.add_post("/v1beta/models/{tail:.+}", self._handle_gemini)
            app.router.add_post("/models/{tail:.+}", self._handle_gemini)
        else:
            app.router.add_post("/v1/chat/completions", self._handle_chat)
        app.router.add_get("/videos/result.mp4", self._handle_video)
        self._runner = aiohttp.web.AppRunner(app)
        await self._runner.setup()
        self._site = aiohttp.web.TCPSite(self._runner, "127.0.0.1", 0)
        await self._site.start()
        port = self._site._server.sockets[0].getsockname()[1]
        self.origin = f"http://127.0.0.1:{port}"
        suffix = "/v1beta" if self.protocol == "gemini" else "/v1"
        self.base_url = self.origin + suffix
        return self

    async def __aexit__(self, *exc):
        await self._runner.cleanup()

    def _record(self, request: aiohttp.web.Request, payload: dict) -> None:
        self.requests.append(
            {
                "path": request.path,
                "query": request.query_string,
                "headers": {key.lower(): value for key, value in request.headers.items()},
                "payload": payload,
            }
        )

    async def _send_stream(
        self, request, chunks: list[dict], *, done: bool = False
    ) -> aiohttp.web.StreamResponse:
        response = aiohttp.web.StreamResponse(
            status=200, headers={"Content-Type": "text/event-stream"}
        )
        await response.prepare(request)
        for chunk in chunks:
            await response.write(
                ("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode()
            )
        if done:
            await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    def _error_response(self, request: aiohttp.web.Request):
        if self.protocol == "gemini":
            return aiohttp.web.json_response(
                {
                    "error": {
                        "code": self.status,
                        "message": self.error_message,
                        "status": "INVALID_ARGUMENT",
                    }
                },
                status=self.status,
            )
        return aiohttp.web.json_response(
            {"error": {"message": self.error_message}}, status=self.status
        )

    async def _handle_chat(self, request: aiohttp.web.Request):
        payload = await request.json()
        self._record(request, payload)
        if self.status != 200:
            return self._error_response(request)
        if self.mode == "stream_error":
            return await self._send_stream(
                request, [{"error": {"message": self.error_message}}]
            )
        if self.mode == "stream":
            split = len(self.video_url) // 2
            chunks = [
                {"choices": [{"index": 0, "delta": {"reasoning_content": "生成中"}}]},
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": "<video src='" + self.video_url[:split]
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
                                + "' controls></video>"
                            },
                            "finish_reason": "stop",
                        }
                    ]
                },
            ]
            return await self._send_stream(request, chunks, done=True)
        if self.mode == "urls":
            return aiohttp.web.json_response(
                {
                    "choices": [{"message": {"content": "done"}}],
                    "urls": [self.video_url],
                }
            )
        content = (
            "<video src='" + self.video_url + "' data-media-id='v1' controls></video>"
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

    async def _handle_gemini(self, request: aiohttp.web.Request):
        payload = await request.json()
        self._record(request, payload)
        if self.status != 200:
            return self._error_response(request)
        if self.mode == "stream_error":
            return await self._send_stream(
                request,
                [
                    {
                        "error": {
                            "code": 502,
                            "message": self.error_message,
                            "status": "UNAVAILABLE",
                        }
                    }
                ],
            )
        parts = [
            {"text": "视频已生成"},
            {
                "fileData": {
                    "mimeType": "video/mp4",
                    "fileUri": self.video_url,
                }
            },
        ]
        if request.path.endswith(":streamGenerateContent"):
            return await self._send_stream(
                request,
                [
                    {
                        "candidates": [
                            {
                                "content": {
                                    "role": "model",
                                    "parts": [{"text": "生成中"}],
                                }
                            }
                        ]
                    },
                    {
                        "candidates": [
                            {
                                "content": {"role": "model", "parts": parts},
                                "finishReason": "STOP",
                                "index": 0,
                            }
                        ],
                        "modelVersion": "mock-video-model",
                    },
                ],
            )
        return aiohttp.web.json_response(
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": parts},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "mock-video-model",
            }
        )

    async def _handle_video(self, request: aiohttp.web.Request):
        self.video_requests += 1
        return aiohttp.web.Response(body=self.video_bytes, content_type="video/mp4")


async def _wait(coro):
    return await asyncio.wait_for(coro, timeout=15)


def _run(coro):
    return asyncio.run(_wait(coro))


async def _download(url: str) -> bytes:
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            assert response.status == 200
            return await response.read()


def test_gemini_hint_override_and_flow2api_video_registration():
    templates = {item["key"]: item for item in S.template_catalog()}
    assert templates["gemini_native"]["field_overrides"]["default_size"]["hint"] == EXPECTED_HINT
    assert S.field_meta()["default_size"]["hint"] == "可写 1024x1024、4K 或 3:4 4K。留空用设置里的默认输出。"
    assert "default_size" not in (templates["openai_chat"].get("field_overrides") or {})

    flow = templates["flow2api_video"]
    assert flow["kind"] == "video"
    assert set(flow["fields"]) == {
        "base_url",
        "api_protocol",
        "api_keys",
        "default_seconds",
        "default_aspect_ratio",
        "generate_request_mode",
        "timeout_seconds",
        "max_concurrent",
    }
    assert flow["field_overrides"]["api_protocol"]["options"] == ["openai", "gemini"]
    assert S.field_meta()["api_protocol"]["options"] == ["openai", "gemini"]
    assert flow["field_overrides"]["generate_request_mode"]["options"] == [
        "stream",
        "non_stream",
    ]
    defaults = S.provider_defaults("flow2api_video")
    assert defaults["api_protocol"] == "openai"
    assert defaults["generate_request_mode"] == "stream"
    assert defaults["timeout_seconds"] == 1800
    assert defaults["max_concurrent"] == 0
    assert defaults["default_seconds"] == ""
    assert defaults["default_aspect_ratio"] == ""
    assert defaults["seconds"] == "12"
    assert defaults["aspect_ratio"] == "16:9"
    assert flow["field_overrides"]["default_seconds"]["label"] == "视频时长(秒)"
    assert flow["field_overrides"]["default_aspect_ratio"]["label"] == "画幅"
    assert flow["field_overrides"]["default_seconds"]["example"] == "6"
    assert flow["field_overrides"]["default_aspect_ratio"]["example"] == "9:16"
    assert S.field_meta()["default_seconds"]["label"] == "视频时长(秒)"
    assert S.field_meta()["default_aspect_ratio"]["label"] == "画幅"
    assert models_mod.template_features()["flow2api_video"] == ["generate_video"]

    agnes = S.provider_defaults("agnes_video")
    assert agnes["seconds"] == "12"
    assert agnes["aspect_ratio"] == "16:9"
    assert "default_seconds" not in agnes
    assert "default_aspect_ratio" not in agnes

    rows = models_mod.normalize_models(
        {
            "id": "flowvid",
            "template_key": "flow2api_video",
            "models": [{"model": "omni-1.2-flash"}],
        }
    )
    assert len(rows) == 1
    assert rows[0]["features"] == ["generate_video"]
    assert rows[0]["video_modes"] == ["text", "image", "keyframe", "reference"]


def test_flow2api_video_protocol_defaults_and_validation():
    provider = _provider()
    assert provider["api_protocol"] == "openai"
    assert S.normalize_provider(provider, 0)["api_protocol"] == "openai"

    legacy = dict(provider)
    legacy.pop("api_protocol")
    normalized = S.normalize_provider(legacy, 0)
    assert normalized["api_protocol"] == "openai"
    assert normalized["base_url"] == provider["base_url"]
    assert normalized["generate_request_mode"] == "stream"
    assert normalized["timeout_seconds"] == 1800

    gemini = dict(provider, api_protocol="gemini")
    assert S.normalize_provider(gemini, 0)["api_protocol"] == "gemini"

    with pytest.raises(ValueError, match="只能是 openai 或 gemini"):
        S.normalize_provider(dict(provider, api_protocol="bogus"), 0)
    with pytest.raises(ValueError, match="需要填文字"):
        S.normalize_provider(dict(provider, api_protocol=1), 0)


def test_flow2api_video_connection_defaults_are_optional_and_validated():
    provider = _provider()
    assert provider["default_seconds"] == ""
    assert provider["default_aspect_ratio"] == ""

    legacy = dict(provider)
    legacy.pop("default_seconds")
    legacy.pop("default_aspect_ratio")
    normalized = S.normalize_provider(legacy, 0)
    assert normalized["default_seconds"] == ""
    assert normalized["default_aspect_ratio"] == ""

    normalized = S.normalize_provider(
        dict(provider, default_seconds=None, default_aspect_ratio=None), 0
    )
    assert normalized["default_seconds"] == ""
    assert normalized["default_aspect_ratio"] == ""

    normalized = S.normalize_provider(
        dict(provider, default_seconds=" 6 ", default_aspect_ratio=" 9:16 "), 0
    )
    assert normalized["default_seconds"] == "6"
    assert normalized["default_aspect_ratio"] == "9:16"

    normalized = S.normalize_provider(
        dict(provider, default_seconds="  ", default_aspect_ratio="\t"), 0
    )
    assert normalized["default_seconds"] == ""
    assert normalized["default_aspect_ratio"] == ""

    for field, value, message in (
        ("default_seconds", "2", "要在 3 到 15 秒之间"),
        ("default_seconds", "16", "要在 3 到 15 秒之间"),
        ("default_seconds", "abc", "请填 3 到 15 的整数"),
        ("default_seconds", "6.5", "请填 3 到 15 的整数"),
        ("default_aspect_ratio", "1:1", "只能是 16:9 或 9:16"),
        ("default_aspect_ratio", "landscape", "只能是 16:9 或 9:16"),
    ):
        with pytest.raises(ValueError, match=message):
            S.normalize_provider(dict(provider, **{field: value}), 0)

    with pytest.raises(ValueError, match="需要填文字"):
        S.normalize_provider(dict(provider, default_seconds=6), 0)
    with pytest.raises(ValueError, match="需要填文字"):
        S.normalize_provider(dict(provider, default_aspect_ratio=16), 0)


def test_image_templates_do_not_gain_video(tmp_path):
    features = models_mod.template_features()
    for key in ("gemini_native", "openai_chat"):
        assert features[key] == list(models_mod.IMAGE_FEATURES)
        assert "generate_video" not in features[key]
    registry = ProviderRegistry(
        {
            "providers": [
                {
                    "id": "gemini-image",
                    "template_key": "gemini_native",
                    "base_url": "https://gemini.example.test/v1beta",
                    "api_keys": ["ak-test"],
                    "models": [{"model": "gemini-image-model"}],
                },
                {
                    "id": "chat-image",
                    "template_key": "openai_chat",
                    "base_url": "https://chat.example.test/v1",
                    "api_keys": ["ak-test"],
                    "models": [{"model": "chat-image-model"}],
                },
            ]
        },
        data_dir=tmp_path,
    )
    video_ids = set(registry.video_provider_ids())
    assert "gemini-image" not in video_ids
    assert "chat-image" not in video_ids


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
                    "default_seconds": "6",
                    "default_aspect_ratio": "9:16",
                }
            ]
        },
        data_dir=tmp_path,
    )
    assert "flowvid" in registry.video_provider_ids()
    backend = registry.get_video_backend("flowvid")
    assert isinstance(backend, Flow2APIVideoBackend)
    assert backend.protocol == "openai"
    assert backend.use_stream is False
    assert backend.settings.default_seconds == "6"
    assert backend.settings.default_aspect_ratio == "9:16"

    gemini_registry = ProviderRegistry(
        {
            "providers": [
                {
                    "id": "flowgemini",
                    "template_key": "flow2api_video",
                    "api_protocol": "gemini",
                    "base_url": "https://flow2api.example.test",
                    "api_keys": ["ak-test"],
                    "generate_request_mode": "stream",
                }
            ]
        },
        data_dir=tmp_path,
    )
    gemini_backend = gemini_registry.get_video_backend("flowgemini")
    assert isinstance(gemini_backend, Flow2APIVideoBackend)
    assert gemini_backend.protocol == "gemini"
    assert gemini_backend.use_stream is True

    agnes_registry = ProviderRegistry(
        {
            "providers": [
                {
                    "id": "agnesvid",
                    "template_key": "agnes_video",
                    "base_url": "https://agnes.example.test/v1",
                    "api_keys": ["ak-test"],
                    "default_seconds": "7",
                    "default_aspect_ratio": "9:16",
                    "models": [{"model": "agnes-video-model"}],
                }
            ]
        },
        data_dir=tmp_path,
    )
    agnes_backend = agnes_registry.get_video_backend("agnesvid")
    assert agnes_backend.settings.default_seconds == ""
    assert agnes_backend.settings.default_aspect_ratio == ""


def test_chat_completions_url_normalization_and_guards():
    assert chat_completions_url("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000/v1/chat/completions"
    assert chat_completions_url("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000/v1/chat/completions"
    assert chat_completions_url("http://127.0.0.1:8000/v1/chat/completions") == "http://127.0.0.1:8000/v1/chat/completions"
    assert chat_completions_url("http://127.0.0.1:8000") == "http://127.0.0.1:8000/v1/chat/completions"
    for base_url in (
        "http://127.0.0.1:8000/v1beta",
        "http://127.0.0.1:8000/v1beta/",
        "http://127.0.0.1:8000/v1beta/models",
        "http://127.0.0.1:8000/v1beta/models/chat/completions",
    ):
        with pytest.raises(ValueError, match="OpenAI 兼容地址"):
            chat_completions_url(base_url)
    with pytest.raises(ValueError):
        chat_completions_url("ftp://example.test/v1")


def test_gemini_video_url_normalization_and_guards():
    assert gemini_video_url("http://127.0.0.1:8000", "omni-1.2-flash") == (
        "http://127.0.0.1:8000/v1beta/models/omni-1.2-flash:generateContent"
    )
    assert gemini_video_url("http://127.0.0.1:8000/v1beta/", "omni-1.2-flash", stream=True) == (
        "http://127.0.0.1:8000/v1beta/models/omni-1.2-flash:streamGenerateContent?alt=sse"
    )
    assert gemini_video_url("http://127.0.0.1:8000/v1beta/models", "omni-1.2-flash") == (
        "http://127.0.0.1:8000/v1beta/models/omni-1.2-flash:generateContent"
    )
    assert gemini_video_url("http://127.0.0.1:8000/v1", "models/omni-1.2-flash") == (
        "http://127.0.0.1:8000/v1beta/models/omni-1.2-flash:generateContent"
    )
    assert gemini_video_url("http://127.0.0.1:8000/v1/models", "omni-1.2-flash") == (
        "http://127.0.0.1:8000/v1beta/models/omni-1.2-flash:generateContent"
    )
    assert gemini_video_url("http://127.0.0.1:8000/models", "omni-1.2-flash") == (
        "http://127.0.0.1:8000/models/omni-1.2-flash:generateContent"
    )
    with pytest.raises(ValueError):
        gemini_video_url("http://127.0.0.1:8000/v1beta", "bad/model")
    with pytest.raises(ValueError):
        gemini_video_url("ftp://example.test", "omni-1.2-flash")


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

    inferred_payload = backend.build_payload(
        "一只橘猫",
        images=[_png(tmp_path)],
        model_options={"model": "omni-1.2-flash"},
    )
    assert len(inferred_payload["messages"][0]["content"]) == 2

    text_payload = backend.build_payload(
        "一只橘猫", mode="text", model_options={"model": "omni-1.2-flash"}
    )
    assert text_payload["messages"][0]["content"] == [{"type": "text", "text": "一只橘猫"}]
    assert "durationSeconds" not in text_payload
    assert "aspectRatio" not in text_payload

    legacy_payload = backend.build_payload("一只橘猫", mode="text")
    assert legacy_payload["model"] == "omni-1.2-flash"


@pytest.mark.parametrize("protocol", ["openai", "gemini"])
@pytest.mark.parametrize(
    ("connection_defaults", "tool_args", "expected"),
    [
        pytest.param({}, {}, None, id="both-empty"),
        pytest.param(
            {"default_seconds": "7", "default_aspect_ratio": "9:16"},
            {},
            {"seconds": 7, "aspect_ratio": "9:16"},
            id="connection-defaults",
        ),
        pytest.param(
            {"default_seconds": "7", "default_aspect_ratio": "9:16"},
            {"seconds": "5", "aspect_ratio": "16:9"},
            {"seconds": 5, "aspect_ratio": "16:9"},
            id="tool-overrides-connection",
        ),
        pytest.param(
            {"default_seconds": "7"},
            {"aspect_ratio": "16:9"},
            {"seconds": 7, "aspect_ratio": "16:9"},
            id="per-field-precedence",
        ),
    ],
)
def test_build_payload_connection_defaults_precedence(
    protocol, connection_defaults, tool_args, expected
):
    backend = Flow2APIVideoBackend(
        _settings(
            "https://flow2api.example.test/v1",
            api_protocol=protocol,
            generate_request_mode="non_stream",
            **connection_defaults,
        )
    )
    payload = backend.build_payload(
        "连接默认与工具参数",
        mode="text",
        seconds=tool_args.get("seconds", ""),
        extra={"aspect_ratio": tool_args.get("aspect_ratio", "")},
        model_options={"model": "omni-1.2-flash"},
    )
    if protocol == "gemini":
        generation = payload.get("generationConfig") or {}
        actual_seconds = (generation.get("videoConfig") or {}).get("durationSeconds")
        actual_aspect = (generation.get("imageConfig") or {}).get("aspectRatio")
        if expected is None:
            assert "generationConfig" not in payload
        else:
            assert generation == {
                "imageConfig": {"aspectRatio": expected["aspect_ratio"]},
                "videoConfig": {"durationSeconds": expected["seconds"]},
            }
    else:
        actual_seconds = payload.get("durationSeconds")
        actual_aspect = payload.get("aspectRatio")
        if expected is None:
            assert "durationSeconds" not in payload
            assert "aspectRatio" not in payload
    if expected is None:
        assert actual_seconds is None
        assert actual_aspect is None
    else:
        assert actual_seconds == expected["seconds"]
        assert actual_aspect == expected["aspect_ratio"]


def test_build_payload_keyframe_maps_two_images_and_checks_model_capability(tmp_path):
    backend = Flow2APIVideoBackend(_settings("http://127.0.0.1:9/v1"))
    first = _png(tmp_path)
    last = _second_png(tmp_path)
    model_options = {"model": "veo-3.1-lite"}

    payload = backend.build_payload(
        "首尾帧过渡",
        seconds="6",
        mode="keyframe",
        images=[first],
        last_frame=last,
        extra={"aspect_ratio": "16:9"},
        model_options=model_options,
    )
    content = payload["messages"][0]["content"]
    assert [part["type"] for part in content] == ["text", "image_url", "image_url"]
    assert content[1]["image_url"]["url"] == (
        "data:image/png;base64," + base64.b64encode(first.read_bytes()).decode()
    )
    assert content[2]["image_url"]["url"] == (
        "data:image/png;base64," + base64.b64encode(last.read_bytes()).decode()
    )
    assert payload["durationSeconds"] == 6
    assert payload["aspectRatio"] == "16:9"

    inferred = backend.build_payload(
        "首尾帧过渡",
        images=[first],
        last_frame=last,
        model_options=model_options,
    )
    assert len(inferred["messages"][0]["content"]) == 3

    with pytest.raises(FormatMismatchError, match="Omni 模型不支持首尾帧"):
        backend.build_payload(
            "首尾帧过渡",
            mode="keyframe",
            images=[first],
            last_frame=last,
            model_options={"model": "omni-1.2-flash"},
        )
    with pytest.raises(FormatMismatchError, match="需要一张首帧图和一张尾帧图"):
        backend.build_payload(
            "首尾帧过渡",
            mode="keyframe",
            images=[first],
            model_options=model_options,
        )

    with pytest.raises(FormatMismatchError, match="需要 3 张参考图"):
        backend.build_payload(
            "参考图",
            mode="reference",
            images=[first],
            model_options=model_options,
        )
    three_refs = backend.build_payload(
        "参考图",
        mode="reference",
        images=[first, last, first],
        model_options=model_options,
    )
    assert len(three_refs["messages"][0]["content"]) == 4
    with pytest.raises(FormatMismatchError, match="最多支持 3 张参考图"):
        backend.build_payload(
            "参考图",
            mode="reference",
            images=[first, last, first, last],
            model_options=model_options,
        )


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
    with pytest.raises(FormatMismatchError, match="不支持音频输入"):
        backend.build_payload(
            "x", mode="text", audio=tmp_path / "voice.mp3", model_options=model_options
        )
    with pytest.raises(FormatMismatchError, match="TAMS 视频参考资源"):
        backend.build_payload(
            "x", mode="text", extra={"reference_video": "tams://video"},
            model_options=model_options,
        )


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
            assert await _download(result.url) == mock.video_bytes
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


def test_gemini_non_stream_request_and_downloadable_result(tmp_path):
    async def scenario():
        async with MockFlow2API("non_stream", protocol="gemini") as mock:
            backend = Flow2APIVideoBackend(
                _settings(
                    mock.base_url,
                    api_protocol="gemini",
                    generate_request_mode="non_stream",
                ),
                tmp_path,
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
            assert request["path"] == "/v1beta/models/omni-1.2-flash:generateContent"
            assert request["query"] == ""
            assert request["headers"]["authorization"] == "Bearer ak-test"
            assert request["headers"]["x-goog-api-key"] == "ak-test"
            payload = request["payload"]
            assert "messages" not in payload
            parts = payload["contents"][0]["parts"]
            assert payload["contents"][0]["role"] == "user"
            assert parts[0] == {"text": "一只橘猫"}
            assert parts[1]["inlineData"]["mimeType"] == "image/png"
            assert parts[1]["inlineData"]["data"] == base64.b64encode(PNG_1PX).decode()
            assert payload["generationConfig"] == {
                "imageConfig": {"aspectRatio": "9:16"},
                "videoConfig": {"durationSeconds": 8},
            }
            assert await _download(result.url) == mock.video_bytes
            assert mock.video_requests == 1

    _run(scenario())


def test_gemini_stream_request_parses_filedata_and_keyframes(tmp_path):
    async def scenario():
        async with MockFlow2API("stream", protocol="gemini") as mock:
            backend = Flow2APIVideoBackend(
                _settings(
                    mock.origin,
                    api_protocol="gemini",
                    generate_request_mode="stream",
                ),
                tmp_path,
            )
            first = _png(tmp_path)
            last = _second_png(tmp_path)
            result = await backend.generate_video(
                "首尾帧过渡",
                seconds="6",
                mode="keyframe",
                images=[first],
                last_frame=last,
                extra={"aspect_ratio": "16:9"},
                model_options={"model": "veo-3.1-lite"},
            )
            assert result.url == mock.video_url
            assert result.model == "veo-3.1-lite"
            assert result.size == "16:9"
            assert result.duration == "6"
            request = mock.requests[0]
            assert request["path"] == "/v1beta/models/veo-3.1-lite:streamGenerateContent"
            assert request["query"] == "alt=sse"
            assert request["headers"]["accept"] == "text/event-stream"
            assert request["headers"]["x-goog-api-key"] == "ak-test"
            payload = request["payload"]
            parts = payload["contents"][0]["parts"]
            assert len(parts) == 3
            assert parts[0] == {"text": "首尾帧过渡"}
            assert [part["inlineData"]["data"] for part in parts[1:]] == [
                base64.b64encode(first.read_bytes()).decode(),
                base64.b64encode(last.read_bytes()).decode(),
            ]
            assert payload["generationConfig"] == {
                "imageConfig": {"aspectRatio": "16:9"},
                "videoConfig": {"durationSeconds": 6},
            }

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


def test_gemini_http_error_and_sse_error_are_redacted(tmp_path):
    async def scenario():
        async with MockFlow2API("non_stream", protocol="gemini") as mock:
            mock.status = 400
            backend = Flow2APIVideoBackend(
                _settings(
                    mock.base_url,
                    api_protocol="gemini",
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
            assert "bad request" in message
            assert "secret-key-123" not in message

        async with MockFlow2API("stream_error", protocol="gemini") as mock:
            backend = Flow2APIVideoBackend(
                _settings(
                    mock.base_url,
                    api_protocol="gemini",
                    generate_request_mode="stream",
                    api_keys=["secret-key-123"],
                ),
                tmp_path,
            )
            with pytest.raises(Flow2APIVideoError) as exc_info:
                await backend.generate_video(
                    "x", mode="text", model_options={"model": "omni-1.2-flash"}
                )
            message = str(exc_info.value)
            assert "未返回视频地址" in message
            assert "bad request" in message
            assert "secret-key-123" not in message

    _run(scenario())


async def _wait_task(plugin, task_id: str, timeout: float = 10.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        record = plugin._store.get(task_id)
        if record is not None and record.status not in ("queued", "running"):
            return record
        await asyncio.sleep(0.01)
    raise AssertionError(f"任务 {task_id} 未在 {timeout} 秒内结束")


async def _wait_task_images_cleaned(plugin, record, timeout: float = 5.0):
    """任务结束后等待插件清理临时输入副本，避免依赖平台调度时序。"""
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        registry = plugin._temporary_registry()
        if registry is None:
            raise AssertionError("插件数据目录未就绪，无法检查临时输入副本")
        if registry.files(record.task_id) == []:
            break
        await asyncio.sleep(0.01)
    else:
        raise AssertionError(f"任务 {record.task_id} 的临时输入副本未在 {timeout} 秒内清理")
    assert not any(
        Path(path).exists() for path in record.extra.get("temporary_images") or []
    )


def _video_config(
    mock: MockFlow2API,
    protocol: str,
    mode: str,
    model: str = "omni-1.2-flash",
    **provider_overrides,
) -> dict:
    config = _config()
    config["section_access"]["whitelist"] = ""
    config["section_features"]["video_enabled"] = True
    config["providers"] = [
        _provider(
            id="flowvid",
            base_url=mock.base_url,
            api_protocol=protocol,
            generate_request_mode="stream" if mode == "stream" else "non_stream",
            timeout_seconds=30,
            models=[{"model": model}],
            **provider_overrides,
        )
    ]
    config["chains"] = {
        "generate_image": [],
        "edit_image": [],
        "generate_selfie": [],
        "generate_video": [{"provider": "flowvid", "model": model}],
    }
    return config


@pytest.mark.parametrize("protocol", ["openai", "gemini"])
@pytest.mark.parametrize("mode", ["stream", "non_stream"])
def test_video_tool_generates_downloads_and_registers(plugin_module, tmp_path, protocol, mode):  # noqa: F811
    async def scenario():
        async with MockFlow2API(mode=mode, protocol=protocol) as mock:
            plugin, _ = await _ready_plugin(
                plugin_module,
                tmp_path,
                config=_video_config(mock, protocol, mode),
            )
            try:
                answer = json.loads(
                    await plugin.generate_video(
                        _tool_event(), "一只猫在跑步", seconds="6", aspect_ratio="9:16", mode="text"
                    )
                )
                assert answer["status"] == "accepted", answer
                record = await _wait_task(plugin, answer["task_id"])
                assert record.status == "succeeded", record.error
                payload = json.loads(record.result)
                media = [Path(item) for item in payload["media"]]
                assert len(media) == 1
                assert media[0].is_file()
                assert media[0].read_bytes() == mock.video_bytes
                assert payload["provider"] == "flowvid"
                assert payload["requested_model"] == "omni-1.2-flash"
                assert record.extra["model_target_used"]["requested_model"] == "omni-1.2-flash"
                assert payload["size"] == "9:16"
                assert payload["duration"] == "6"
                # 插件的下载器先探测结果文件，再实际下载一次。
                assert mock.video_requests == 2
                assert len(mock.requests) == 1
                request = mock.requests[0]
                assert request["headers"]["authorization"] == "Bearer ak-test"
                if protocol == "gemini":
                    if mode == "stream":
                        assert request["path"] == "/v1beta/models/omni-1.2-flash:streamGenerateContent"
                        assert request["query"] == "alt=sse"
                    else:
                        assert request["path"] == "/v1beta/models/omni-1.2-flash:generateContent"
                        assert request["query"] == ""
                    assert request["headers"]["x-goog-api-key"] == "ak-test"
                    assert request["payload"]["contents"][0]["parts"] == [
                        {"text": "一只猫在跑步"}
                    ]
                    assert request["payload"]["generationConfig"] == {
                        "imageConfig": {"aspectRatio": "9:16"},
                        "videoConfig": {"durationSeconds": 6},
                    }
                else:
                    assert request["path"] == "/v1/chat/completions"
                    assert request["payload"]["stream"] is (mode == "stream")
                    assert request["payload"]["durationSeconds"] == 6
                    assert request["payload"]["aspectRatio"] == "9:16"
                    assert request["payload"]["messages"][0]["content"][0] == {
                        "type": "text",
                        "text": "一只猫在跑步",
                    }
                    assert "x-goog-api-key" not in request["headers"]
            finally:
                await plugin.terminate()

    _run(scenario())


@pytest.mark.parametrize("protocol", ["openai", "gemini"])
@pytest.mark.parametrize("mode", ["stream", "non_stream"])
@pytest.mark.parametrize(
    ("connection_defaults", "tool_args", "expected"),
    [
        pytest.param({}, {}, None, id="both-empty"),
        pytest.param(
            {"default_seconds": "7", "default_aspect_ratio": "9:16"},
            {},
            {"seconds": 7, "aspect_ratio": "9:16"},
            id="connection-defaults",
        ),
        pytest.param(
            {"default_seconds": "7", "default_aspect_ratio": "9:16"},
            {"seconds": "5", "aspect_ratio": "16:9"},
            {"seconds": 5, "aspect_ratio": "16:9"},
            id="tool-overrides-connection",
        ),
    ],
)
def test_video_tool_uses_connection_defaults_with_precedence(
    plugin_module, tmp_path, protocol, mode, connection_defaults, tool_args, expected  # noqa: F811
):
    async def scenario():
        async with MockFlow2API(mode=mode, protocol=protocol) as mock:
            plugin, _ = await _ready_plugin(
                plugin_module,
                tmp_path,
                config=_video_config(mock, protocol, mode, **connection_defaults),
            )
            try:
                answer = json.loads(
                    await plugin.generate_video(
                        _tool_event(), "一只猫在跑步", mode="text", **tool_args
                    )
                )
                assert answer["status"] == "accepted", answer
                record = await _wait_task(plugin, answer["task_id"])
                assert record.status == "succeeded", record.error
                result = json.loads(record.result)
                media = [Path(item) for item in result["media"]]
                assert len(media) == 1
                assert media[0].is_file()
                assert result["size"] == (expected["aspect_ratio"] if expected else "")
                assert result["duration"] == (str(expected["seconds"]) if expected else "")
                assert mock.video_requests == 2
                assert len(mock.requests) == 1
                request = mock.requests[0]
                if protocol == "gemini":
                    if mode == "stream":
                        assert request["path"] == "/v1beta/models/omni-1.2-flash:streamGenerateContent"
                        assert request["query"] == "alt=sse"
                    else:
                        assert request["path"] == "/v1beta/models/omni-1.2-flash:generateContent"
                        assert request["query"] == ""
                    generation = request["payload"].get("generationConfig")
                    if expected is None:
                        assert generation is None
                    else:
                        assert generation == {
                            "imageConfig": {"aspectRatio": expected["aspect_ratio"]},
                            "videoConfig": {"durationSeconds": expected["seconds"]},
                        }
                else:
                    assert request["path"] == "/v1/chat/completions"
                    assert request["payload"]["stream"] is (mode == "stream")
                    if expected is None:
                        assert "durationSeconds" not in request["payload"]
                        assert "aspectRatio" not in request["payload"]
                    else:
                        assert request["payload"]["durationSeconds"] == expected["seconds"]
                        assert request["payload"]["aspectRatio"] == expected["aspect_ratio"]
            finally:
                await plugin.terminate()

    _run(scenario())


def test_video_tool_keyframe_sends_first_and_last_frames(plugin_module, tmp_path, monkeypatch):  # noqa: F811
    async def scenario():
        async with MockFlow2API("stream", protocol="gemini") as mock:
            plugin, _ = await _ready_plugin(
                plugin_module,
                tmp_path,
                config=_video_config(mock, "gemini", "stream", model="veo-3.1-lite"),
            )
            first = _png(tmp_path)
            last = _second_png(tmp_path)

            async def keep_first_frame(record, path, execution=None):
                return Path(path)

            monkeypatch.setattr(plugin, "_render_video_frame", keep_first_frame)
            event = _message_event(plugin_module, first, last, text="首尾帧过渡")
            try:
                answer = json.loads(
                    await plugin.generate_video(
                        event,
                        "首尾帧过渡",
                        image=str(first),
                        last_frame=str(last),
                        mode="keyframe",
                        seconds="6",
                        aspect_ratio="16:9",
                    )
                )
                assert answer["status"] == "accepted", answer
                record = await _wait_task(plugin, answer["task_id"])
                assert record.status == "succeeded", record.error
                assert len(mock.requests) == 1
                parts = mock.requests[0]["payload"]["contents"][0]["parts"]
                assert len(parts) == 3
                assert parts[0] == {"text": "首尾帧过渡"}
                assert [part["inlineData"]["data"] for part in parts[1:]] == [
                    base64.b64encode(first.read_bytes()).decode(),
                    base64.b64encode(last.read_bytes()).decode(),
                ]
            finally:
                await plugin.terminate()

    _run(scenario())


@pytest.mark.parametrize("seconds", ["3", "5", "15"])
def test_build_payload_accepts_flow2api_duration_range(seconds):
    backend = Flow2APIVideoBackend(_settings("https://flow2api.example.test/v1"))
    payload = backend.build_payload(
        "时长边界",
        mode="text",
        seconds=seconds,
        model_options={"model": "omni-1.2-flash"},
    )
    assert payload["durationSeconds"] == int(seconds)


@pytest.mark.parametrize("seconds", ["2", "16"])
def test_build_payload_rejects_duration_outside_flow2api_range(seconds):
    backend = Flow2APIVideoBackend(_settings("https://flow2api.example.test/v1"))
    with pytest.raises(ValueError, match="3 到 15 秒"):
        backend.build_payload(
            "时长超限",
            mode="text",
            seconds=seconds,
            model_options={"model": "omni-1.2-flash"},
        )


def _agnes_video_provider() -> dict:
    provider = S.provider_defaults("agnes_video")
    provider.update(
        id="agnesvid",
        base_url="https://agnes.example.test/v1",
        api_keys=["ak-agnes"],
        models=[{"model": "v1"}],
    )
    return provider


@pytest.mark.parametrize("seconds", ["3", "15"])
def test_video_tool_duration_edges_use_only_flow2api_target(plugin_module, tmp_path, seconds):  # noqa: F811
    async def scenario():
        async with MockFlow2API("stream", protocol="gemini") as mock:
            config = _video_config(mock, "gemini", "stream")
            config["providers"].append(_agnes_video_provider())
            config["chains"]["generate_video"].insert(0, {"provider": "agnesvid", "model": "v1"})
            plugin, _ = await _ready_plugin(plugin_module, tmp_path, config=config)
            try:
                answer = json.loads(
                    await plugin.generate_video(
                        _tool_event(), "时长边界", seconds=seconds, aspect_ratio="16:9", mode="text"
                    )
                )
                assert answer["status"] == "accepted", answer
                record = await _wait_task(plugin, answer["task_id"])
                assert record.status == "succeeded", record.error
                payload = json.loads(record.result)
                assert payload["provider"] == "flowvid"
                assert payload["duration"] == seconds
                assert [item["provider"] for item in record.extra["chain_items"]] == ["flowvid"]
                assert len(mock.requests) == 1
                assert mock.requests[0]["payload"]["generationConfig"]["videoConfig"] == {
                    "durationSeconds": int(seconds)
                }
            finally:
                await plugin.terminate()

    _run(scenario())


def test_video_tool_short_duration_denied_without_flow2api(plugin_module, tmp_path):  # noqa: F811
    async def scenario():
        async with MockFlow2API("stream", protocol="openai") as mock:
            config = _video_config(mock, "openai", "stream")
            config["providers"] = [_agnes_video_provider()]
            config["chains"]["generate_video"] = [{"provider": "agnesvid", "model": "v1"}]
            plugin, _ = await _ready_plugin(plugin_module, tmp_path, config=config)
            try:
                answer = json.loads(
                    await plugin.generate_video(_tool_event(), "没有 flow2api", seconds="3", mode="text")
                )
                assert answer["status"] == "denied", answer
                assert answer["task_created"] is False
                assert "3 秒时长仅支持 flow2api 视频连接" in answer["reason"]
                assert mock.requests == []
            finally:
                await plugin.terminate()

    _run(scenario())


@pytest.mark.parametrize("protocol", ["openai", "gemini"])
def test_video_tool_reference_images_are_sent_unmodified(plugin_module, tmp_path, monkeypatch, protocol):  # noqa: F811
    async def scenario():
        async with MockFlow2API("stream", protocol=protocol) as mock:
            plugin, _ = await _ready_plugin(
                plugin_module,
                tmp_path,
                config=_video_config(mock, protocol, "stream"),
            )
            first = _png(tmp_path)
            second = _second_png(tmp_path)
            third = _third_png(tmp_path)
            payloads = [path.read_bytes() for path in (first, second, third)]

            async def fail_render(*args, **kwargs):
                raise AssertionError("显式参考图不应被生成开场帧")

            monkeypatch.setattr(plugin, "_render_video_frame", fail_render)
            event = _message_event(plugin_module, first, second, third, text="三张参考图")
            try:
                answer = json.loads(
                    await plugin.generate_video(
                        event,
                        "三张参考图",
                        images=[str(first), str(second), str(third)],
                        mode="reference",
                        seconds="6",
                        aspect_ratio="16:9",
                    )
                )
                assert answer["status"] == "accepted", answer
                record = await _wait_task(plugin, answer["task_id"])
                assert record.status == "succeeded", record.error
                assert record.extra["video_reference_input"] is True
                extra_images = [
                    Path(record.extra["input_image"]),
                    *(Path(item) for item in record.extra["reference_images"]),
                ]
                assert len(extra_images) == 3
                temp_root = (plugin._data_dir / "temporary-images").resolve()
                assert all(path.parent.parent == temp_root for path in extra_images)
                assert [path.name.split("-", 1)[1] for path in extra_images] == [
                    path.name for path in (first, second, third)
                ]
                assert set(map(str, extra_images)) <= set(record.extra["temporary_images"])
                await _wait_task_images_cleaned(plugin, record)
                assert all(not path.exists() for path in extra_images)
                assert len(mock.requests) == 1
                request = mock.requests[0]["payload"]
                if protocol == "gemini":
                    parts = request["contents"][0]["parts"]
                    assert parts[0] == {"text": "三张参考图"}
                    assert [part["inlineData"]["data"] for part in parts[1:]] == [
                        base64.b64encode(data).decode() for data in payloads
                    ]
                    assert [part["inlineData"]["mimeType"] for part in parts[1:]] == [
                        "image/png",
                        "image/png",
                        "image/png",
                    ]
                else:
                    content = request["messages"][0]["content"]
                    assert content[0] == {"type": "text", "text": "三张参考图"}
                    urls = [item["image_url"]["url"] for item in content[1:]]
                    assert [base64.b64decode(url.split(",", 1)[1]) for url in urls] == payloads
                    assert all(url.startswith("data:image/png;base64,") for url in urls)
            finally:
                await plugin.terminate()

    _run(scenario())


def test_saved_provider_id_survives_config_reload(monkeypatch, plugin_module, tmp_path):  # noqa: F811
    async def scenario():
        _fastapi_stub(monkeypatch)
        config = _config()
        config["section_features"]["video_enabled"] = True
        config["providers"] = []
        config["chains"] = {
            "generate_image": [],
            "edit_image": [],
            "generate_selfie": [],
            "generate_video": [],
        }
        manager = _FakeManager(config)
        plugin, _ = await _ready_plugin(plugin_module, tmp_path, config=config)
        plugin.ctx.plugin_mgr = manager
        try:
            current = await plugin.api_config(lite=True)
            provider = _provider(id="video-one", api_protocol="gemini")
            saved = await plugin.api_save_config({
                "revision": current["revision"],
                "config": {
                    "providers": [provider],
                    "chains": {"generate_video": [{"provider": "video-one", "model": "omni-1.2-flash"}]},
                },
            })
            assert [item["id"] for item in saved["config"]["providers"]] == ["video-one"]
            assert [item["id"] for item in manager.config["providers"]] == ["video-one"]
            # 模拟刷新页面：重新从宿主配置读取，ID、协议与链路引用都应保持。
            reloaded = await plugin.api_config(lite=True)
            assert [item["id"] for item in reloaded["config"]["providers"]] == ["video-one"]
            assert reloaded["config"]["providers"][0]["template_key"] == "flow2api_video"
            assert reloaded["config"]["providers"][0]["api_protocol"] == "gemini"
            chain = reloaded["config"]["chains"]["generate_video"]
            assert [(item["provider"], item["model"]) for item in chain] == [
                ("video-one", "omni-1.2-flash")
            ]
            assert len(manager.saved) == 1
        finally:
            await plugin.terminate()

    _run(scenario())


def test_api_save_rejects_invalid_connection_defaults(monkeypatch, plugin_module, tmp_path):  # noqa: F811
    async def scenario():
        _fastapi_stub(monkeypatch)
        config = _config()
        config["section_features"]["video_enabled"] = True
        config["providers"] = []
        config["chains"] = {
            "generate_image": [],
            "edit_image": [],
            "generate_selfie": [],
            "generate_video": [],
        }
        manager = _FakeManager(config)
        plugin, _ = await _ready_plugin(plugin_module, tmp_path, config=config)
        plugin.ctx.plugin_mgr = manager
        try:
            for field, value, expected in (
                ("default_seconds", "16", "3 到 15"),
                ("default_seconds", "abc", "请填 3 到 15 的整数"),
                ("default_aspect_ratio", "1:1", "只能是 16:9 或 9:16"),
            ):
                current = await plugin.api_config(lite=True)
                provider = _provider(id="video-one", api_protocol="gemini", **{field: value})
                with pytest.raises(_HTTPException) as exc:
                    await plugin.api_save_config({
                        "revision": current["revision"],
                        "config": {"providers": [provider]},
                    })
                assert exc.value.status_code == 422
                assert expected in exc.value.detail
                assert manager.saved == []

            current = await plugin.api_config(lite=True)
            provider = _provider(
                id="video-one",
                api_protocol="gemini",
                default_seconds="6",
                default_aspect_ratio="9:16",
            )
            saved = await plugin.api_save_config({
                "revision": current["revision"],
                "config": {"providers": [provider]},
            })
            row = saved["config"]["providers"][0]
            assert (row["default_seconds"], row["default_aspect_ratio"]) == ("6", "9:16")
            reloaded = await plugin.api_config(lite=True)
            row = reloaded["config"]["providers"][0]
            assert (row["default_seconds"], row["default_aspect_ratio"]) == ("6", "9:16")
            assert S.provider_defaults("flow2api_video")["default_seconds"] == ""
            assert S.provider_defaults("flow2api_video")["default_aspect_ratio"] == ""
            assert len(manager.saved) == 1
        finally:
            await plugin.terminate()

    _run(scenario())


def test_video_tool_rejects_bad_duration_and_reference_inputs(plugin_module, tmp_path):  # noqa: F811
    async def scenario():
        async with MockFlow2API("stream", protocol="openai") as mock:
            plugin, _ = await _ready_plugin(
                plugin_module,
                tmp_path,
                config=_video_config(mock, "openai", "stream"),
            )
            first = _png(tmp_path)
            second = _second_png(tmp_path)
            cases = [
                ({"seconds": "2", "mode": "text"}, "3 到 15"),
                ({"seconds": "16", "mode": "text"}, "3 到 15"),
                ({"images": [str(first)] * 4}, "最多 3 张参考图"),
                ({"images": [str(first)], "last_frame": str(second)}, "不能和 last_frame 尾帧同时使用"),
                ({"images": [str(first)], "mode": "image"}, "只能用于 reference 模式或留空"),
                ({"images": [str(first)], "mode": "text"}, "只能用于 reference 模式或留空"),
            ]
            try:
                for kwargs, expected in cases:
                    answer = json.loads(await plugin.generate_video(_tool_event(), "参数校验", **kwargs))
                    assert answer["status"] == "denied", answer
                    assert answer["task_created"] is False
                    assert expected in answer["reason"], answer
                assert mock.requests == []
            finally:
                await plugin.terminate()

    _run(scenario())
