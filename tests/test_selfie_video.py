"""generate_video selfie 视频：默认直传人设图、关闭后旧开场帧、能力约束与失败不降级。"""

import base64
import json
from pathlib import Path

import pytest
from PIL import Image

from core import settings as S
from test_flow2api_video import (
    MockFlow2API,
    _agnes_video_provider,
    _video_config,
    _wait_task,
    _wait_task_images_cleaned,
)
from test_plugin_lifecycle import (
    _PersonaMgr,
    _config,
    _message_event,
    _ready_plugin,
    _tool_event,
    plugin_module,  # noqa: F401
)


def _make_png(path: Path, size=(2, 3), color=(0, 255, 0)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def _selfie_config(mock: MockFlow2API, protocol: str, mode: str) -> dict:
    config = _video_config(mock, protocol, mode)
    image = S.provider_defaults("gemini_native")
    image.update(
        id="selfie-img",
        base_url="https://gemini.example.test/v1beta",
        api_keys=["ak-selfie"],
        models=[{"model": "gemini-2.5-flash-image"}],
    )
    config["providers"].append(image)
    config["chains"]["generate_selfie"] = [
        {"provider": "selfie-img", "model": "gemini-2.5-flash-image"}
    ]
    return config


def _with_agnes_video_only(config: dict) -> dict:
    selfie_provider = next(provider for provider in config["providers"] if provider["id"] == "selfie-img")
    config["providers"] = [_agnes_video_provider(), selfie_provider]
    config["chains"]["generate_video"] = [{"provider": "agnesvid", "model": "v1"}]
    return config


def _parsed_answer(answer: str, *, denied: bool) -> dict:
    payload = json.loads(answer)
    assert payload["status"] == ("denied" if denied else "accepted"), payload
    return payload


def _assert_video_request(request: dict, protocol: str, mode: str, *, image_bytes: bytes) -> None:
    assert request["headers"]["authorization"] == "Bearer ak-test"
    if protocol == "openai":
        assert request["path"] == "/v1/chat/completions"
        assert request["payload"]["stream"] is (mode == "stream")
        assert request["payload"]["durationSeconds"] == 6
        assert request["payload"]["aspectRatio"] == "9:16"
        parts = request["payload"]["messages"][0]["content"]
        assert "一位白发女性在办公室里跳舞" in parts[0]["text"]
        image_url = parts[1]["image_url"]["url"]
        assert image_url.startswith("data:image/png;base64,")
        assert base64.b64decode(image_url.split(",", 1)[1]) == image_bytes
        assert "x-goog-api-key" not in request["headers"]
        return
    if mode == "stream":
        assert request["path"] == "/v1beta/models/omni-1.2-flash:streamGenerateContent"
        assert request["query"] == "alt=sse"
    else:
        assert request["path"] == "/v1beta/models/omni-1.2-flash:generateContent"
        assert request["query"] == ""
    assert request["headers"]["x-goog-api-key"] == "ak-test"
    parts = request["payload"]["contents"][0]["parts"]
    assert "一位白发女性在办公室里跳舞" in parts[0]["text"]
    inline = parts[1]["inlineData"]
    assert inline["mimeType"] == "image/png"
    assert base64.b64decode(inline["data"]) == image_bytes
    assert request["payload"]["generationConfig"] == {
        "imageConfig": {"aspectRatio": "9:16"},
        "videoConfig": {"durationSeconds": 6},
    }


def _assert_video_result(record, mock: MockFlow2API) -> None:
    result = json.loads(record.result)
    assert result["size"] == "9:16" and result["duration"] == "6"
    assert len(result["media"]) == 1
    assert Path(result["media"][0]).read_bytes() == mock.video_bytes


def test_generate_video_tool_schema_exposes_selfie(plugin_module):  # noqa: F811
    spec = plugin_module.AIImagePlugin.generate_video._test_tool_spec
    assert "selfie=true" in spec["description"]
    schema = spec["params"]
    assert schema["required"] == ["prompt"]
    assert "selfie_video_direct" not in schema["properties"]
    assert "selfie_opening" not in schema["properties"]
    selfie = schema["properties"]["selfie"]
    assert selfie["type"] == "boolean"
    assert "直接" in selfie["description"]
    assert "当前人设参考图" in selfie["description"]
    assert "自拍视频直接用人设图" in selfie["description"]
    assert "text/keyframe/reference" in selfie["description"]


def test_selfie_video_direct_setting_defaults_on_for_old_config(plugin_module):  # noqa: F811
    schema = S.schema()["section_features"]["fields"]["selfie_video_direct"]
    assert schema["type"] == "switch"
    assert schema["default"] is True
    assert schema["name"] == "自拍视频直接用人设图"
    assert "默认开" in schema["note"]
    assert "普通视频不受影响" in schema["note"]
    legacy = _config()
    legacy["section_features"].pop("selfie_video_direct", None)
    normalized = S.normalize(legacy)
    assert normalized["section_features"]["selfie_video_direct"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["openai", "gemini"])
@pytest.mark.parametrize("mode", ["stream", "non_stream"])
async def test_selfie_video_uses_persona_directly_by_default(plugin_module, tmp_path, monkeypatch, protocol, mode):  # noqa: F811
    persona = _make_png(tmp_path / "persona.png", size=(2, 3), color=(255, 0, 0))
    async with MockFlow2API(mode=mode, protocol=protocol) as mock:
        config = _video_config(mock, protocol, mode)
        assert "selfie_video_direct" not in config["section_features"]
        plugin, _ = await _ready_plugin(plugin_module, tmp_path, config=config)
        try:
            plugin.ctx.persona_mgr = _PersonaMgr(path=str(persona))
            assert not plugin._selfie_chain()

            async def forbidden(*args, **kwargs):
                raise AssertionError("默认自拍视频不应生成开场帧或走旧开场图/改图路径")

            monkeypatch.setattr(plugin, "_run_selfie", forbidden)
            monkeypatch.setattr(plugin, "_selfie_video_opening_frame", forbidden)
            monkeypatch.setattr(plugin, "_render_video_frame", forbidden)
            monkeypatch.setattr(plugin, "_video_opening_frame", forbidden)
            monkeypatch.setattr(plugin._gallery, "latest_image_paths", forbidden)

            answer = _parsed_answer(
                await plugin.generate_video(
                    _tool_event(), "一位白发女性在办公室里跳舞", selfie=True,
                    seconds="6", aspect_ratio="9:16",
                ),
                denied=False,
            )
            record = await _wait_task(plugin, answer["task_id"])
            assert record.status == "succeeded", record.error
            assert record.extra["selfie"] is True
            assert record.extra["selfie_direct"] is True
            staged = Path(record.extra["input_image"])
            temp_root = (plugin._data_dir / "temporary-images").resolve()
            assert staged.parent.parent == temp_root
            assert staged.name.endswith("-persona.png")
            assert str(staged) in record.extra["temporary_images"]
            await _wait_task_images_cleaned(plugin, record)
            assert not staged.exists()
            assert len(mock.requests) == 1
            assert mock.video_requests == 2
            _assert_video_request(
                mock.requests[0], protocol, mode, image_bytes=persona.read_bytes()
            )
            _assert_video_result(record, mock)
        finally:
            await plugin.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["openai", "gemini"])
@pytest.mark.parametrize("mode", ["stream", "non_stream"])
async def test_selfie_video_uses_opening_frame_when_direct_switch_off(plugin_module, tmp_path, monkeypatch, protocol, mode):  # noqa: F811
    persona = _make_png(tmp_path / "persona.png", size=(2, 3), color=(255, 0, 0))
    frame = _make_png(tmp_path / "generated-frame.png", size=(2, 3), color=(0, 255, 0))
    async with MockFlow2API(mode=mode, protocol=protocol) as mock:
        config = _selfie_config(mock, protocol, mode)
        config["section_features"]["selfie_video_direct"] = False
        plugin, _ = await _ready_plugin(plugin_module, tmp_path, config=config)
        try:
            plugin.ctx.persona_mgr = _PersonaMgr(path=str(persona))
            seen = []

            async def fake_run_selfie(record, *, execution=None):
                seen.append(record)
                return {"media": [str(frame)]}

            async def forbidden(*args, **kwargs):
                raise AssertionError("selfie 视频不应调用旧开场图/最近图/改图路径")

            monkeypatch.setattr(plugin, "_run_selfie", fake_run_selfie)
            monkeypatch.setattr(plugin, "_render_video_frame", forbidden)
            monkeypatch.setattr(plugin, "_video_opening_frame", forbidden)
            monkeypatch.setattr(plugin._gallery, "latest_image_paths", forbidden)

            answer = _parsed_answer(
                await plugin.generate_video(
                    _tool_event(), "一位白发女性在办公室里跳舞", selfie=True,
                    seconds="6", aspect_ratio="9:16",
                ),
                denied=False,
            )
            record = await _wait_task(plugin, answer["task_id"])
            assert record.status == "succeeded", record.error
            assert record.extra["selfie"] is True
            assert record.extra["selfie_direct"] is False
            assert record.extra["input_image"] == str(frame)
            assert len(seen) == 1
            sub = seen[0]
            assert sub.kind == "generate_selfie"
            assert sub.prompt.endswith("自拍开场画面")
            assert [Path(path).resolve() for path in sub.extra["reference_images"]] == [persona.resolve()]
            assert sub.extra["reference_roles"] == ["persona"]

            assert len(mock.requests) == 1
            assert mock.video_requests == 2
            _assert_video_request(
                mock.requests[0], protocol, mode, image_bytes=frame.read_bytes()
            )
            _assert_video_result(record, mock)
        finally:
            await plugin.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize("direct", [True, False])
async def test_selfie_denied_before_task_without_persona(plugin_module, tmp_path, direct):  # noqa: F811
    async with MockFlow2API("stream", protocol="openai") as mock:
        config = _selfie_config(mock, "openai", "stream")
        config["section_features"]["selfie_video_direct"] = direct
        plugin, _ = await _ready_plugin(plugin_module, tmp_path, config=config)
        try:
            plugin.ctx.persona_mgr = _PersonaMgr(path=None)
            answer = _parsed_answer(
                await plugin.generate_video(_tool_event(), "本人出镜跳舞", selfie=True),
                denied=True,
            )
            assert "当前人设没有可用参考图" in answer["reason"]
            assert answer["task_created"] is False
            assert mock.requests == []
        finally:
            await plugin.terminate()


@pytest.mark.asyncio
async def test_selfie_denied_when_direct_switch_off_without_selfie_chain(plugin_module, tmp_path):  # noqa: F811
    persona = _make_png(tmp_path / "persona.png")
    async with MockFlow2API("stream", protocol="openai") as mock:
        config = _video_config(mock, "openai", "stream")
        config["section_features"]["selfie_video_direct"] = False
        plugin, _ = await _ready_plugin(plugin_module, tmp_path, config=config)
        try:
            plugin.ctx.persona_mgr = _PersonaMgr(path=str(persona))
            answer = _parsed_answer(
                await plugin.generate_video(_tool_event(), "本人出镜跳舞", selfie=True),
                denied=True,
            )
            assert "当前没有可用的自拍图片链路" in answer["reason"]
            assert "自拍视频直接用人设图" in answer["reason"]
            assert answer["task_created"] is False
            assert mock.requests == []
        finally:
            await plugin.terminate()


@pytest.mark.asyncio
async def test_selfie_denied_when_video_chain_only_supports_text(plugin_module, tmp_path):  # noqa: F811
    persona = _make_png(tmp_path / "persona.png")
    async with MockFlow2API("stream", protocol="openai") as mock:
        config = _with_agnes_video_only(_selfie_config(mock, "openai", "stream"))
        plugin, _ = await _ready_plugin(plugin_module, tmp_path, config=config)
        try:
            plugin.ctx.persona_mgr = _PersonaMgr(path=str(persona))
            answer = _parsed_answer(
                await plugin.generate_video(_tool_event(), "本人出镜跳舞", selfie=True),
                denied=True,
            )
            assert "selfie 视频需要支持图片输入的视频模型" in answer["reason"]
            assert answer["task_created"] is False
            assert mock.requests == []
        finally:
            await plugin.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("image", "ref.png", "selfie=true 只使用当前人设参考图"),
        ("images", ["ref.png"], "selfie=true 只使用当前人设参考图"),
        ("last_frame", "ref.png", "selfie=true 只使用当前人设参考图"),
        ("audio", "audio.mp3", "selfie=true 只使用当前人设参考图"),
        ("reference_video", "video-ref", "selfie=true 只使用当前人设参考图"),
        ("mode", "text", "mode 请留空、填 auto 或 image"),
        ("mode", "keyframe", "mode 请留空、填 auto 或 image"),
        ("mode", "reference", "mode 请留空、填 auto 或 image"),
    ],
)
async def test_selfie_rejects_conflicting_inputs_and_modes(plugin_module, tmp_path, field, value, expected):  # noqa: F811
    async with MockFlow2API("stream", protocol="openai") as mock:
        plugin, _ = await _ready_plugin(
            plugin_module, tmp_path, config=_selfie_config(mock, "openai", "stream")
        )
        try:
            answer = _parsed_answer(
                await plugin.generate_video(_tool_event(), "本人出镜跳舞", selfie=True, **{field: value}),
                denied=True,
            )
            assert expected in answer["reason"]
            assert answer["task_created"] is False
            assert mock.requests == []
        finally:
            await plugin.terminate()


@pytest.mark.asyncio
async def test_selfie_opening_frame_failure_does_not_fall_back_to_text_or_old_opening(plugin_module, tmp_path, monkeypatch):  # noqa: F811
    persona = _make_png(tmp_path / "persona.png")
    async with MockFlow2API("stream", protocol="openai") as mock:
        config = _selfie_config(mock, "openai", "stream")
        config["section_features"]["selfie_video_direct"] = False
        plugin, _ = await _ready_plugin(plugin_module, tmp_path, config=config)
        try:
            plugin.ctx.persona_mgr = _PersonaMgr(path=str(persona))
            calls = []

            async def fake_run_selfie(record, *, execution=None):
                calls.append(record)
                return {"media": []}

            async def forbidden(*args, **kwargs):
                raise AssertionError("自拍开场帧失败后不应走旧开场图或纯文字路径")

            monkeypatch.setattr(plugin, "_run_selfie", fake_run_selfie)
            monkeypatch.setattr(plugin, "_video_opening_frame", forbidden)
            monkeypatch.setattr(plugin, "_render_video_frame", forbidden)
            answer = _parsed_answer(
                await plugin.generate_video(_tool_event(), "本人出镜跳舞", selfie=True),
                denied=False,
            )
            record = await _wait_task(plugin, answer["task_id"])
            assert record.status == "failed"
            assert record.extra["selfie_direct"] is False
            assert "不会退回纯文字视频" in str(record.error)
            assert len(calls) == 1
            assert mock.requests == []
            assert mock.video_requests == 0
        finally:
            await plugin.terminate()


@pytest.mark.asyncio
async def test_selfie_false_keeps_existing_image_video_path(plugin_module, tmp_path, monkeypatch):  # noqa: F811
    image = _make_png(tmp_path / "existing-image.png", size=(2, 3), color=(0, 255, 0))
    async with MockFlow2API("non_stream", protocol="openai") as mock:
        plugin, _ = await _ready_plugin(
            plugin_module, tmp_path, config=_video_config(mock, "openai", "non_stream")
        )
        try:
            async def keep_first_frame(record, path, execution=None):
                return Path(path)

            async def forbidden(*args, **kwargs):
                raise AssertionError("selfie=False 不应走自拍开场帧")

            monkeypatch.setattr(plugin, "_render_video_frame", keep_first_frame)
            monkeypatch.setattr(plugin, "_selfie_video_opening_frame", forbidden)
            event = _message_event(plugin_module, image, text="让这张图动起来")
            answer = _parsed_answer(
                await plugin.generate_video(
                    event,
                    "让这张图动起来",
                    image=str(image),
                    selfie=False,
                    mode="image",
                    seconds="6",
                    aspect_ratio="16:9",
                ),
                denied=False,
            )
            record = await _wait_task(plugin, answer["task_id"])
            assert record.status == "succeeded", record.error
            assert not record.extra.get("selfie")
            assert "selfie_direct" not in record.extra
            staged = Path(record.extra["input_image"])
            temp_root = (plugin._data_dir / "temporary-images").resolve()
            assert staged.parent.parent == temp_root
            assert staged.name.endswith("-existing-image.png")
            assert str(staged) in record.extra["temporary_images"]
            await _wait_task_images_cleaned(plugin, record)
            assert not staged.exists()
            assert len(mock.requests) == 1
            assert mock.video_requests == 2
            request = mock.requests[0]
            assert request["path"] == "/v1/chat/completions"
            assert request["headers"]["authorization"] == "Bearer ak-test"
            parts = request["payload"]["messages"][0]["content"]
            image_url = parts[1]["image_url"]["url"]
            assert image_url.startswith("data:image/png;base64,")
            assert base64.b64decode(image_url.split(",", 1)[1]) == image.read_bytes()
            result = json.loads(record.result)
            assert Path(result["media"][0]).read_bytes() == mock.video_bytes
        finally:
            await plugin.terminate()


@pytest.mark.asyncio
async def test_selfie_non_boolean_is_denied(plugin_module, tmp_path):  # noqa: F811
    async with MockFlow2API("stream", protocol="openai") as mock:
        plugin, _ = await _ready_plugin(
            plugin_module, tmp_path, config=_selfie_config(mock, "openai", "stream")
        )
        try:
            answer = _parsed_answer(
                await plugin.generate_video(_tool_event(), "本人出镜跳舞", selfie="yes"),
                denied=True,
            )
            assert "selfie 只能填 true 或 false" in answer["reason"]
            assert answer["task_created"] is False
            assert mock.requests == []
        finally:
            await plugin.terminate()
