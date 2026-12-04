"""离线模型快照契约测试：不使用套接字、运行时数据或真实密钥。

这些检查只验证本地请求体、准入与生命周期行为，
不表示服务商模型或文档中的协议变体已经过真实服务验证。
"""

import asyncio
import base64
import copy
import io
import json
import time
from dataclasses import asdict
from unittest.mock import AsyncMock

import aiohttp
import pytest
import pytest_asyncio
from PIL import Image

from core.output_spec import OutputIntent
from core.provider_registry import ProviderRegistry
from core.providers import agnes_video, openai_chat, openai_compat, openai_full_url, tensorart_tams
from core.providers.agnes_video import AgnesVideoError, AgnesVideoService
from core.providers.base import FormatMismatchError, ImageResult, ProviderSettings, StopProviderChain, model_settings_view
from core.providers.openai_chat import OpenAIChatImageBackend
from core.providers.openai_compat import OpenAICompatBackend
from core.providers.openai_full_url import OpenAIFullURLBackend
from core.providers.tensorart_tams import TensorArtTAMSBackend


IMAGE_TEMPLATES = ("openai_images", "openai_chat", "openai_full_url_images")
FAKE_KEYS = ["owner-key-a", "owner-key-b"]
VIDEO_URL = "https://artifacts.invalid/result.mp4?signature=fake"
IMAGE_URL = "https://artifacts.invalid/result.png?signature=fake"


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    async def forbidden(*args, **kwargs):
        raise AssertionError("model snapshot tests must not request network access")

    for module in (agnes_video, openai_chat, openai_compat, openai_full_url, tensorart_tams):
        for name in ("current_session", "ensure_url_allowed", "ensure_peer_allowed"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, forbidden)

    def forbidden_session(*args, **kwargs):
        raise AssertionError("model snapshot tests must not create an HTTP session")

    monkeypatch.setattr(aiohttp.ClientSession, "__init__", forbidden_session)


@pytest.fixture
def png():
    stream = io.BytesIO()
    Image.new("RGB", (64, 64), (12, 34, 56)).save(stream, format="PNG")
    return stream.getvalue()


@pytest.fixture
def image_path(tmp_path, png):
    path = tmp_path / "input.png"
    path.write_bytes(png)
    return path


def owner(template="openai_images", **overrides):
    values = dict(
        id="connection", template_key=template, base_url="https://gateway.invalid/v1",
        api_keys=list(FAKE_KEYS), model="root-image", default_size="512x512",
        extra_body={"model": "root-body", "size": "512x512", "legacy_only": {"value": 1}},
        full_generate_url="https://gateway.invalid/custom/generate",
        full_edit_url="https://gateway.invalid/custom/edit", edit_model="root-edit",
        proxy_url="https://proxy.invalid", timeout=73, max_retries=0,
        max_concurrent=3, key_cooldown_seconds=60,
        prompt_template="root({{prompt}})", generate_request_mode="non_stream",
        edit_request_mode="non_stream",
    )
    if template == "tensorart_tams":
        values.update(model="100", extra_body={}, tams={
            "seed": 1234, "image": {"width": 1024, "height": 1024, "steps": 50},
            "video_model": "200", "video_dialect": "workspace", "video_frame_step": 4,
            "video": {"width": 480, "height": 832, "fps": 16, "totalFrames": 65},
        })
    if template == "agnes_video":
        values.update(model="agnes-video-2.5-flash", seconds="10", aspect_ratio="1:1",
                      mode="text", extra_body={"seed": 12, "seconds": "11"})
    values.update(overrides)
    return ProviderSettings(**values)


def options(template="openai_images", model="named-image", *, parameters=None,
            features=None, default_size="1024x1024", name="Selected"):
    if features is None:
        features = (["generate_video"] if template == "agnes_video" else
                    ["generate_image", "edit_image", "generate_selfie"])
    return dict(preset_id="selected", name=name, template_key=template, model=model,
                default_size=default_size, features=list(features),
                video_modes=["text", "image", "keyframe"] if "generate_video" in features else [],
                parameters=copy.deepcopy(parameters or {}))


def image_backend(template, settings=None):
    cls = {"openai_images": OpenAICompatBackend, "openai_chat": OpenAIChatImageBackend,
           "openai_full_url_images": OpenAIFullURLBackend}[template]
    return cls(settings or owner(template))


def image_spy(backend, monkeypatch, png, *, gate=None, entered=None):
    calls = []
    encoded = base64.b64encode(png).decode("ascii")
    data_url = "data:image/png;base64," + encoded

    async def record(payload):
        calls.append(copy.deepcopy(payload))
        if entered is not None:
            entered.set()
        if gate is not None:
            await gate.wait()

    if isinstance(backend, OpenAICompatBackend):
        async def fake_json(url, key, payload, **kwargs):
            await record(payload)
            return {"data": [{"b64_json": encoded}]}

        async def fake_form(url, key, fields, files, **kwargs):
            await record(fields)
            return {"data": [{"b64_json": encoded}]}

        monkeypatch.setattr(backend, "_post_json", fake_json)
        monkeypatch.setattr(backend, "_post_form", fake_form)
    elif isinstance(backend, OpenAIChatImageBackend):
        async def fake_chat(**kwargs):
            payload = {"model": kwargs["model"], "messages": kwargs["messages"],
                       **copy.deepcopy(kwargs["extra_body"]), "stream": kwargs["stream"]}
            await record(payload)
            return [data_url]

        monkeypatch.setattr(backend, "_post_chat", fake_chat)
    else:
        async def fake_full(url, payload):
            await record(payload)
            return png

        monkeypatch.setattr(backend, "_post_json", fake_full)
    return calls


def native_video_options(model="201", **parameter_overrides):
    parameters = {"tams": {"video_dialect": "workspace", "video_frame_step": 4,
                            "video": {"width": 480, "height": 832, "fps": 16, "totalFrames": 65}}}
    parameters.update(copy.deepcopy(parameter_overrides))
    return options("tensorart_tams", model, parameters=parameters, features=["generate_video"])


def workflow_options(kind="image", *, bind_model=False, **parameter_overrides):
    bindings = [{"nodeId": "1", "fieldName": "prompt", "source": "prompt"}]
    if bind_model:
        bindings.append({"nodeId": "1", "fieldName": "model", "source": "model"})
    workflow = {"params": {"1": {"classType": "OfflineNode", "inputs": {
        "prompt": "fixed", "model": "999", "seconds": 7, "width": 640, "height": 480,
    }}}, "bindings": bindings}
    parameters = {"tams": {kind + "_workflow": workflow}}
    parameters.update(copy.deepcopy(parameter_overrides))
    return options("tensorart_tams", "201", parameters=parameters,
                   features=["generate_video"] if kind == "video" else ["generate_image"])


def tams_spy(backend, monkeypatch, png, *, waiting=None):
    calls = []

    async def fake_api(method, path, key, deadline, body=None):
        calls.append((method, path, key, copy.deepcopy(body)))
        if method == "DELETE":
            return {}
        kind = "video" if "video" in str(body) else "image"
        return {"job": {"id": str(len(calls)), "status": "RUNNING" if waiting else "SUCCESS",
                        "successInfo": {"videos" if kind == "video" else "images": [
                            {"url": VIDEO_URL if kind == "video" else IMAGE_URL}]}}}

    async def fake_transfer(*args, **kwargs):
        return png

    monkeypatch.setattr(backend, "_api_json", fake_api)
    monkeypatch.setattr(backend, "_transfer", fake_transfer)
    monkeypatch.setattr(backend, "_usage_completed", lambda job: None)
    monkeypatch.setattr(backend._balance, "close", AsyncMock())
    return calls


def test_none_view_is_exact_owner_identity():
    settings = owner()
    assert model_settings_view(settings, None) is settings


@pytest.mark.parametrize("template", IMAGE_TEMPLATES + ("tensorart_tams", "agnes_video"))
def test_view_owns_only_private_model_defaults(template):
    settings = owner(template, supports_edit=False)
    before = copy.deepcopy(asdict(settings))
    selected_model = "201" if template == "tensorart_tams" else "named-image"
    view = model_settings_view(settings, options(template, selected_model))
    assert view.model == selected_model
    assert view.default_size == "1024x1024"
    assert view.extra_body == {}
    assert view.api_keys == settings.api_keys
    for name in ("proxy_url", "timeout", "max_retries", "max_concurrent", "key_cooldown_seconds",
                 "full_generate_url", "full_edit_url", "balance_app_id", "balance_login_token"):
        assert getattr(view, name) == getattr(settings, name)
    assert asdict(settings) == before
    assert view.supports_edit == (template != "agnes_video")


def test_view_copies_nested_model_json_and_does_not_inherit_root_edit_model():
    settings = owner("openai_chat")
    selected = options("openai_chat", parameters={"extra_body": {
        "generationConfig": {"imageConfig": {"aspectRatio": "1:1"}}}})
    before = copy.deepcopy(selected)
    view = model_settings_view(settings, selected)
    view.extra_body["generationConfig"]["imageConfig"]["aspectRatio"] = "9:16"
    assert selected == before
    assert view.edit_model == ""
    assert "generationConfig" not in settings.extra_body


@pytest.mark.parametrize("parameters", [
    {"base_url": "https://other.invalid"},
    {"max_concurrent": 99},
    {"extra_body": {"api_key": "other-fake-key"}},
    {"async_task": {"poll_url": "/other"}},
    {"extra_body": {"nested": {"timeout": 999}}},
])
def test_view_rejects_account_and_poll_overrides(parameters):
    settings = owner()
    with pytest.raises(ValueError):
        model_settings_view(settings, options(parameters=parameters))


@pytest.mark.parametrize("case", ["value", "object_key", "embedded"])
def test_view_rejects_owner_credentials_without_echo(case):
    key = FAKE_KEYS[0]
    payload = {"quality": key} if case == "value" else ({key: 1} if case == "object_key" else {"note": "prefix " + key})
    with pytest.raises(ValueError) as error:
        model_settings_view(owner(), options(parameters={"extra_body": payload}))
    assert key not in str(error.value)


def test_tams_video_model_is_a_default_without_mutating_image_owner():
    settings = owner("tensorart_tams")
    view = model_settings_view(settings, native_video_options("201"), feature="generate_video")
    assert view.tams["video_model"] == "201"
    assert settings.model == "100"
    assert settings.tams["video_model"] == "200"


@pytest.mark.asyncio
async def test_chat_compat_delegate_shares_cursor_and_cooldown_state():
    backend = image_backend("openai_chat")
    delegate = await backend._fallback_backend()
    assert (await backend._fallback_backend()) is delegate
    assert delegate._key_pool_state is backend._key_pool_state
    backend._key_index = 1
    assert delegate._key_index == 1
    delegate._key_cooldown_until[FAKE_KEYS[1]] = time.monotonic() + 600
    assert backend._key_cooldown_until is delegate._key_cooldown_until
    assert backend._pick_key() == FAKE_KEYS[0]
    assert backend._key_index == delegate._key_index


@pytest.mark.parametrize("template", ("openai_images", "openai_chat"))
def test_registry_accepts_valid_enabled_preset_without_root_model(template, tmp_path):
    config = {"providers": [{"id": "p", "template_key": template, "base_url": "https://gateway.invalid/v1",
                             "api_keys": list(FAKE_KEYS), "model_presets": [{
                                 "id": "named", "name": "Shared", "model": "named-image", "features": ["generate_image"]}]}]}
    before = copy.deepcopy(config)
    registry = ProviderRegistry(config, data_dir=tmp_path)
    assert registry.has("p")
    assert registry.validate() == []
    assert registry.get_settings("p").model == ""
    assert registry.get_backend("p") is registry.get_backend("p")
    assert config == before
    assert "default_image_preset" not in config["providers"][0]


def test_registry_keeps_transport_required_for_preset_only_connection(tmp_path):
    registry = ProviderRegistry({"providers": [{"id": "p", "template_key": "openai_images",
        "model_presets": [{"name": "Shared", "model": "named-image"}]}]}, data_dir=tmp_path)
    assert not registry.has("p")
    assert any("base_url" in error for error in registry.validate())


def test_registry_preserves_original_mixed_provider_order(tmp_path):
    config = {"providers": [
        {"id": "video-first", "template_key": "agnes_video", "base_url": "https://agnes.invalid/v1", "api_keys": list(FAKE_KEYS)},
        {"id": "chat", "template_key": "openai_chat", "base_url": "https://chat.invalid/v1", "model": "root-image"},
        {"id": "both", "template_key": "tensorart_tams", "base_url": "https://tams.invalid", "api_keys": list(FAKE_KEYS)},
        {"id": "images-last", "template_key": "openai_images", "base_url": "https://images.invalid/v1", "model": "root-image"},
    ]}
    before = copy.deepcopy(config)
    registry = ProviderRegistry(config, data_dir=tmp_path)
    expected = [row["id"] for row in config["providers"]]
    assert [row["id"] for row in registry.list_providers()] == expected
    assert [row["id"] for row in registry.list_settings()] == expected
    assert config == before


@pytest.mark.asyncio
async def test_registry_has_one_tams_owner_and_retries_interrupted_close(tmp_path, monkeypatch):
    registry = ProviderRegistry({"providers": [{"id": "p", "template_key": "tensorart_tams",
        "base_url": "https://tams.invalid", "api_keys": list(FAKE_KEYS)}]}, data_dir=tmp_path)
    backend = registry.get_video_backend("p")
    assert registry.get_backend("p") is backend
    balance = backend._balance
    pool = backend._key_pool_state
    model_settings_view(backend.settings, native_video_options(), feature="video")
    assert backend._balance is balance and backend._key_pool_state is pool
    close = AsyncMock(side_effect=[asyncio.CancelledError(), None])
    monkeypatch.setattr(backend, "close", close)
    with pytest.raises(asyncio.CancelledError):
        await registry.close()
    assert registry.get_video_backend("p") is backend
    assert registry.get_backend("p") is backend
    await registry.close()
    assert close.await_count == 2
    assert registry._image_backends == registry._video_backends == {}


@pytest.mark.parametrize("template", IMAGE_TEMPLATES)
@pytest.mark.asyncio
async def test_named_generate_uses_private_defaults_and_actual_selected_model(template, monkeypatch, png):
    backend = image_backend(template)
    before = copy.deepcopy(asdict(backend.settings))
    calls = image_spy(backend, monkeypatch, png)
    selected = options(template, parameters={"extra_body": {"model": "named-image", "preset_only": {"value": 2}}})
    result = (await backend.generate("user prompt", model_options=selected))[0]
    assert result.model == "named-image"
    assert result.size == "1024x1024"
    assert calls[0]["model"] == "named-image"
    assert "legacy_only" not in calls[0]
    assert calls[0]["preset_only"] in ({"value": 2}, '{"value": 2}')
    assert asdict(backend.settings) == before
    assert backend.default_model == "root-image"
    assert backend.extra_body["legacy_only"] == {"value": 1}


@pytest.mark.parametrize("template", IMAGE_TEMPLATES)
@pytest.mark.asyncio
async def test_named_image_operation_captures_options_before_await(template, monkeypatch, png):
    backend = image_backend(template)
    gate, entered = asyncio.Event(), asyncio.Event()
    calls = image_spy(backend, monkeypatch, png, gate=gate, entered=entered)
    selected = options(template, parameters={"extra_body": {"preset_only": {"value": 2}}})
    task = asyncio.create_task(backend.generate("prompt", model_options=selected))
    await asyncio.wait_for(entered.wait(), timeout=2)
    selected["model"] = "changed-later"
    selected["parameters"]["extra_body"]["preset_only"]["value"] = 99
    gate.set()
    result = (await task)[0]
    assert result.model == "named-image"
    assert calls[0]["preset_only"] == {"value": 2}
    assert backend.settings.model == "root-image"


@pytest.mark.parametrize("template", IMAGE_TEMPLATES)
@pytest.mark.asyncio
async def test_named_edit_capability_is_not_denied_by_root_default(template, monkeypatch, png, image_path):
    backend = image_backend(template, owner(template, supports_edit=False))
    # 独立模拟旧版根级能力缓存，不依赖传输层。
    monkeypatch.setattr(backend, "supports_edit", False)
    calls = image_spy(backend, monkeypatch, png)
    selected = options(template, features=["edit_image"], parameters={"extra_body": {"preset_only": {"value": 2}}})
    result = (await backend.edit("edit prompt", [image_path], model_options=selected))[0]
    assert result.model == "named-image"
    assert calls[0]["model"] == "named-image"
    assert backend.supports_edit is False
    with pytest.raises(RuntimeError, match="support"):
        await backend.edit("root edit", [image_path])
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_full_url_named_edit_requires_the_connection_edit_url(monkeypatch, png, image_path):
    backend = image_backend("openai_full_url_images", owner("openai_full_url_images", full_edit_url=""))
    calls = image_spy(backend, monkeypatch, png)
    with pytest.raises(RuntimeError, match="full_edit_url"):
        await backend.edit("edit", [image_path], model_options=options("openai_full_url_images", features=["edit_image"]))
    assert calls == []


@pytest.mark.parametrize("operation", ("generate", "edit"))
@pytest.mark.asyncio
async def test_named_compat_does_not_read_or_clear_legacy_404_flags(operation, monkeypatch, png, image_path):
    backend = image_backend("openai_images")
    calls = image_spy(backend, monkeypatch, png)
    attribute = "_generate_disabled_until" if operation == "generate" else "_edit_disabled_until"
    future = time.time() + 600
    setattr(backend, attribute, future)
    args = ("prompt",) if operation == "generate" else ("prompt", [image_path])
    await getattr(backend, operation)(*args, model_options=options())
    assert getattr(backend, attribute) == future
    with pytest.raises(RuntimeError, match="temporarily disabled"):
        await getattr(backend, operation)(*args)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_named_compat_404_does_not_poison_another_model(monkeypatch, png):
    backend = image_backend("openai_images")
    calls = []

    async def fake_post(url, key, payload, **kwargs):
        calls.append(payload["model"])
        if payload["model"] == "missing-model":
            raise RuntimeError("HTTP 404: model not found")
        return {"data": [{"b64_json": base64.b64encode(png).decode()}]}

    monkeypatch.setattr(backend, "_post_json", fake_post)
    with pytest.raises(RuntimeError, match="404"):
        await backend.generate("prompt", model_options=options(model="missing-model"))
    result = (await backend.generate("prompt", model_options=options(model="available-model")))[0]
    assert result.model == "available-model"
    assert calls == ["missing-model", "available-model"]
    assert backend._generate_disabled_until == 0


@pytest.mark.asyncio
async def test_compat_named_async_dialects_are_local_and_network_budget_is_owner_owned(monkeypatch, png):
    settings = owner(async_task={"id_paths": ["legacy.id"], "poll_url": "/owner-poll/{task_id}",
                                "interval": 13, "timeout": 600, "max_poll_errors": 7})
    backend = image_backend("openai_images", settings)
    root_spec = backend._task_spec()
    selected = options(parameters={"async_mode": "on", "async_task": {
        "id_paths": ["selected.ticket"], "id_prefixes": ["render_"],
        "state_paths": ["selected.status"], "result_paths": ["selected.output"],
        "success_states": ["done"], "failure_states": ["bad"]}})
    spec = backend._task_spec(model_options=selected)
    assert spec.id_paths == ("selected.ticket",)
    assert spec.poll_url == root_spec.poll_url
    assert (spec.interval, spec.timeout, spec.max_poll_errors) == (13, 600, 7)
    assert backend._task_spec() is root_spec
    response = {"selected": {"ticket": "render_1", "status": "pending"}}
    post = AsyncMock(return_value=response)
    await_task = AsyncMock(return_value=ImageResult(data=png, mime="image/png", ext="png",
                                                  size="1024x1024", model="named-image"))
    monkeypatch.setattr(backend, "_post_json", post)
    monkeypatch.setattr(backend, "_await_task", await_task)
    result = await backend.generate("prompt", model_options=selected)
    assert result[0].model == "named-image"
    assert await_task.await_args.kwargs["spec"].id_paths == ("selected.ticket",)
    assert post.await_args.args[2]["async"] is True
    assert settings.async_task["id_paths"] == ["legacy.id"]


@pytest.mark.asyncio
async def test_chat_named_fallback_forwards_snapshot_to_one_shared_pool(monkeypatch, png):
    backend = image_backend("openai_chat")
    delegate = await backend._fallback_backend()
    calls = image_spy(delegate, monkeypatch, png)
    monkeypatch.setattr(backend, "_post_chat", AsyncMock(side_effect=RuntimeError("HTTP 400: does not support chat completions")))
    selected = options("openai_chat", parameters={"generate_request_mode": "non_stream", "extra_body": {"preset_only": 2}})
    result = (await backend.generate("prompt", model_options=selected))[0]
    assert result.model == "named-image"
    assert calls[0]["preset_only"] == 2
    assert (await backend._fallback_backend()) is delegate
    assert delegate._key_pool_state is backend._key_pool_state


@pytest.mark.asyncio
async def test_chat_root_fallback_does_not_forward_new_none_keyword(monkeypatch, png):
    backend = image_backend("openai_chat")
    monkeypatch.setattr(backend, "_post_chat", AsyncMock(side_effect=RuntimeError("HTTP 400: does not support chat completions")))
    calls = []

    async def old_signature(prompt, *, intent=None, size_hint="", model="", extra=None):
        calls.append(prompt)
        return [ImageResult(data=png, mime="image/png", ext="png", size="512x512", model="root-image")]

    monkeypatch.setattr(backend, "_fallback_generate", old_signature)
    await backend.generate("root prompt")
    assert calls == ["root prompt"]


def test_chat_nested_size_mapping_does_not_mutate_input_or_owner():
    backend = image_backend("openai_chat")
    body = {"generationConfig": {"imageConfig": {}}}
    before = copy.deepcopy(body)
    result = backend._apply_size_extras(body, model="gemini-3-pro-image", size="", resolution="2K", aspect_ratio="9:16")
    assert result["generationConfig"]["imageConfig"]["aspectRatio"] == "9:16"
    assert body == before
    assert backend.settings.model == "root-image"


@pytest.mark.parametrize("model", ("gemini-3-pro-image", "custom-nano-alias"))
@pytest.mark.parametrize("operation", ("generate", "edit"))
@pytest.mark.parametrize("scenario,expected", [("named-explicit", "4K"), ("named-default", "1K"),
                                               ("legacy-none", "1K"), ("named-call-extra", "2K")])
@pytest.mark.asyncio
async def test_chat_resolution_changes_named_defaults_only(model, operation, scenario, expected, monkeypatch, png, image_path):
    def size_json(level):
        return {"imageSize": level, "image_size": level,
                "image_config": {"imageSize": level, "image_size": level},
                "generationConfig": {"imageConfig": {"imageSize": level, "image_size": level}}}

    settings = owner("openai_chat", model=model, supports_edit=True, extra_body=size_json("1K"))
    backend = image_backend("openai_chat", settings)
    before = copy.deepcopy(asdict(settings))
    calls = image_spy(backend, monkeypatch, png)
    selected = options("openai_chat", model, parameters={
        "generate_request_mode": "non_stream", "edit_request_mode": "non_stream",
        "extra_body": size_json("1K")})
    selected_before = copy.deepcopy(selected)
    kwargs = {} if scenario == "legacy-none" else {"model_options": selected}
    if scenario != "named-default":
        kwargs["intent"] = OutputIntent(resolution="4K")
    if scenario == "named-call-extra":
        kwargs["extra"] = size_json("2K")
    args = ("prompt",) if operation == "generate" else ("prompt", [image_path])
    await getattr(backend, operation)(*args, **kwargs)
    assert len(calls) == 1
    body = calls[0]
    for config in (body, body["image_config"], body["generationConfig"]["imageConfig"]):
        assert config["imageSize"] == config["image_size"] == expected
    assert asdict(settings) == before
    assert selected == selected_before


def test_tams_native_named_keyframe_keeps_native_inp_and_model_specific_defaults():
    backend = TensorArtTAMSBackend(owner("tensorart_tams"))
    before = copy.deepcopy(backend.tams)
    named = backend.build_video_payload("prompt", mode="keyframe", image_ids=["first"], last_frame_id="last", model_options=native_video_options())
    video = named["stages"][-1]["video_diffusion"]
    assert video["sdModel"] == "201"
    assert video["totalFrames"] == 65
    assert (video["width"], video["height"]) == (480, 832)
    assert video["inp"] == {"args": [{"startImageResourceId": "first", "endImageResourceId": "last"}]}
    assert "imageResourceId" not in named["stages"][0]["inputInitialize"]
    assert named["stages"][0]["inputInitialize"]["seed"] == "-1"
    legacy = backend.build_video_payload("prompt", mode="keyframe", image_ids=["first"], last_frame_id="last")
    assert legacy["stages"][-1]["video_diffusion"]["sdModel"] == "200"
    assert legacy["stages"][-1]["video_diffusion"]["inp"] == video["inp"]
    assert backend.tams == before


@pytest.mark.asyncio
async def test_tams_named_image_and_video_share_owner_without_parameter_leak(monkeypatch, png):
    backend = TensorArtTAMSBackend(owner("tensorart_tams"))
    before = copy.deepcopy(asdict(backend.settings))
    balance, pool = backend._balance, backend._key_pool_state
    calls = tams_spy(backend, monkeypatch, png)
    image_options = options("tensorart_tams", "101", parameters={"tams": {"image": {"width": 1024, "height": 1024}}})
    image_result, video_result = await asyncio.gather(backend.generate("image", model_options=image_options),
                                                     backend.generate_video("video", model_options=native_video_options()))
    assert image_result[0].model == "101"
    assert video_result.model == "201"
    image_body = next(body for method, path, key, body in calls if body["stages"][-1]["type"] == "DIFFUSION")
    assert image_body["stages"][-1]["diffusion"]["steps"] == 20
    assert image_body["stages"][0]["inputInitialize"]["seed"] == 0
    assert backend._balance is balance and backend._key_pool_state is pool
    assert asdict(backend.settings) == before
    assert backend._operations == set()
    await backend.close()
    backend._balance.close.assert_awaited_once()


@pytest.mark.parametrize("kind", ("image", "video"))
@pytest.mark.parametrize("bind_model", (False, True))
@pytest.mark.asyncio
async def test_tams_workflow_defaults_do_not_require_explicit_bindings(kind, bind_model, monkeypatch, png):
    backend = TensorArtTAMSBackend(owner("tensorart_tams"))
    calls = tams_spy(backend, monkeypatch, png)
    selected = workflow_options(kind, bind_model=bind_model, **({"seconds": "4", "aspect_ratio": "9:16"} if kind == "video" else {}))
    if kind == "video":
        # 工作流响应类型由这个模拟对象决定，而不是由本地模型文本决定。
        async def fake_api(method, path, key, deadline, body=None):
            calls.append((method, path, key, copy.deepcopy(body)))
            return {"job": {"id": "1", "status": "SUCCESS", "successInfo": {"videos": [{"url": VIDEO_URL}]}}}
        monkeypatch.setattr(backend, "_api_json", fake_api)
        result = await backend.generate_video("prompt", model_options=selected)
        assert result.size == result.duration == ""
    else:
        result = (await backend.generate("prompt", model_options=selected))[0]
    assert result.model == ("201" if bind_model else "")
    body = calls[0][3]
    assert body["params"]["1"]["inputs"]["prompt"] == "prompt"
    assert body["params"]["1"]["inputs"]["seconds"] == 7
    assert body["params"]["1"]["inputs"]["model"] == ("201" if bind_model else "999")
    assert len(calls) == 1
    await backend.close()


@pytest.mark.parametrize("kind,kwargs", [("image", {"model": "300"}), ("image", {"size_hint": "1024x1024"}),
                                          ("video", {"seconds": "4"}), ("video", {"extra": {"aspect_ratio": "9:16"}})])
@pytest.mark.asyncio
async def test_tams_explicit_workflow_arguments_still_need_bindings(kind, kwargs, monkeypatch, png):
    backend = TensorArtTAMSBackend(owner("tensorart_tams"))
    calls = tams_spy(backend, monkeypatch, png)
    with pytest.raises(FormatMismatchError, match="绑定"):
        if kind == "image":
            await backend.generate("prompt", model_options=workflow_options(kind), **kwargs)
        else:
            await backend.generate_video("prompt", model_options=workflow_options(kind), **kwargs)
    assert calls == []
    await backend.close()


@pytest.mark.asyncio
async def test_tams_named_edit_can_override_root_model_edit_capability(monkeypatch, png, image_path):
    backend = TensorArtTAMSBackend(owner("tensorart_tams", supports_edit=False))
    calls = tams_spy(backend, monkeypatch, png)
    monkeypatch.setattr(backend, "_upload_image", AsyncMock(return_value="uploaded"))
    selected = options("tensorart_tams", "101", features=["edit_image"], parameters={"tams": {"image": {"width": 1024, "height": 1024}}})
    result = (await backend.edit("prompt", [image_path], model_options=selected))[0]
    assert result.model == "101"
    assert calls[0][3]["stages"][0]["inputInitialize"]["imageResourceId"] == "uploaded"
    with pytest.raises(FormatMismatchError, match="关闭"):
        await backend.edit("root", [image_path])
    assert len(calls) == 1
    await backend.close()


@pytest.mark.asyncio
async def test_tams_named_close_cancels_known_job_with_original_key_once(monkeypatch, png):
    backend = TensorArtTAMSBackend(owner("tensorart_tams"))
    calls = tams_spy(backend, monkeypatch, png, waiting=True)
    entered = asyncio.Event()

    async def running(job, key, deadline):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(backend, "_wait_job", running)
    task = asyncio.create_task(backend.generate_video("video", model_options=native_video_options()))
    await asyncio.wait_for(entered.wait(), timeout=2)
    await backend.close()
    with pytest.raises(asyncio.CancelledError):
        await task
    posts = [row for row in calls if row[0] == "POST"]
    deletes = [row for row in calls if row[0] == "DELETE"]
    assert len(posts) == len(deletes) == 1
    assert deletes[0][1] == "/jobs/1"
    assert deletes[0][2] == posts[0][2] == FAKE_KEYS[0]
    assert backend._operations == set()
    backend._balance.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_tams_unknown_named_creation_is_not_recreated_or_cancelled(monkeypatch, png):
    backend = TensorArtTAMSBackend(owner("tensorart_tams"))
    calls = tams_spy(backend, monkeypatch, png)

    async def unknown(method, path, key, deadline, body=None):
        calls.append((method, path, key, copy.deepcopy(body)))
        raise TimeoutError("fake unknown creation")

    monkeypatch.setattr(backend, "_api_json", unknown)
    with pytest.raises(StopProviderChain, match="不会自动重新创建"):
        await backend.generate_video("video", model_options=native_video_options())
    assert len(calls) == 1 and calls[0][0] == "POST"
    await backend.close()


@pytest.mark.asyncio
async def test_tams_recovery_is_still_existing_job_only_and_does_not_infer_current_model(monkeypatch, png):
    backend = TensorArtTAMSBackend(owner("tensorart_tams"))
    calls = tams_spy(backend, monkeypatch, png)

    async def recovered(method, path, key, deadline, body=None):
        calls.append((method, path, key, copy.deepcopy(body)))
        return {"job": {"id": "123", "status": "SUCCESS", "successInfo": {"videos": [{"url": VIDEO_URL}]}}}

    monkeypatch.setattr(backend, "_api_json", recovered)
    result = await backend.recover_video("123")
    assert result.url == VIDEO_URL and result.model == result.size == ""
    assert [(row[0], row[1]) for row in calls] == [("GET", "/jobs/123")]
    await backend.close()


@pytest.mark.asyncio
async def test_agnes_named_defaults_keep_one_rate_owner_and_root_none_semantics(tmp_path, monkeypatch):
    backend = AgnesVideoService(owner("agnes_video"), tmp_path)
    before = copy.deepcopy(asdict(backend.settings))
    rate, identity = backend._rate, backend.rate_identity
    selected = options("agnes_video", "agnes-video-2.5-flash", parameters={"seconds": "6", "aspect_ratio": "9:16", "mode": "text"})
    calls = []

    async def fake_request(method, url, *, deadline, payload=None):
        calls.append(copy.deepcopy(payload))
        return 200, {"video_id": "fake-task"}, {}

    monkeypatch.setattr(backend, "_request", fake_request)
    monkeypatch.setattr(backend, "_poll", AsyncMock(return_value=VIDEO_URL))
    result = await backend.generate_video("named prompt", model_options=selected)
    assert result.duration == "6" and result.size == "720P"
    assert calls[0]["aspect_ratio"] == "9:16" and "seed" not in calls[0]
    root = backend.build_payload("root prompt", seconds="8")
    assert root["seconds"] == "11" and root["seed"] == 12
    assert backend._rate is rate and backend.rate_identity == identity
    assert asdict(backend.settings) == before
    await backend.close()


def test_agnes_named_explicit_seconds_override_model_json_defaults(tmp_path):
    backend = AgnesVideoService(owner("agnes_video"), tmp_path)
    selected = options("agnes_video", "agnes-video-2.5-flash", parameters={"extra_body": {"seconds": "9"}, "seconds": "6"})
    assert backend.build_payload("prompt", seconds="8", model_options=selected)["seconds"] == "8"
    assert backend.build_payload("prompt", seconds="8", extra={"seconds": "7"}, model_options=selected)["seconds"] == "7"


@pytest.mark.asyncio
async def test_agnes_unknown_named_creation_does_not_rebuild_or_poll(tmp_path, monkeypatch):
    backend = AgnesVideoService(owner("agnes_video"), tmp_path)
    request = AsyncMock(side_effect=TimeoutError("fake unknown creation"))
    poll = AsyncMock()
    monkeypatch.setattr(backend, "_request", request)
    monkeypatch.setattr(backend, "_poll", poll)
    with pytest.raises(AgnesVideoError, match="不会自动重建") as error:
        await backend.generate_video("prompt", model_options=options("agnes_video", "agnes-video-2.5-flash"))
    assert error.value.stop_provider_chain is True
    assert request.await_count == 1 and poll.await_count == 0
    await backend.close()


@pytest_asyncio.fixture(params=("tensorart_tams", "agnes_video"))
async def video_case(request, tmp_path, monkeypatch, png):
    template = request.param
    if template == "tensorart_tams":
        backend = TensorArtTAMSBackend(owner(template))
        calls = tams_spy(backend, monkeypatch, png)
        uploads = AsyncMock(side_effect=["first-resource", "last-resource"])
        monkeypatch.setattr(backend, "_upload_image", uploads)
    else:
        backend = AgnesVideoService(owner(template), tmp_path)
        calls, uploads = [], None

        async def fake_request(method, url, *, deadline, payload=None):
            calls.append((method, url, None, copy.deepcopy(payload)))
            return 200, {"video_id": "fake-task"}, {}

        monkeypatch.setattr(backend, "_request", fake_request)
        monkeypatch.setattr(backend, "_poll", AsyncMock(return_value=VIDEO_URL))
    yield {"template": template, "backend": backend, "calls": calls, "uploads": uploads}
    await backend.close()


def selected_video(case, modes):
    selected = (native_video_options() if case["template"] == "tensorart_tams" else
                options("agnes_video", "agnes-video-2.5-flash"))
    selected["video_modes"] = list(modes)
    return selected


def video_inputs(case, image_path, *, mode="auto", first=False, last=False, reference=False):
    kwargs = {"mode": mode}
    if first:
        kwargs["images"] = [image_path]
    if last:
        last_path = image_path.with_name("last.png")
        last_path.write_bytes(image_path.read_bytes())
        kwargs["last_frame"] = last_path
    if reference:
        kwargs["extra"] = ({"reference_video": "reference-resource"} if case["template"] == "tensorart_tams" else
                           {"images": ["https://media.invalid/reference.png"]})
    return kwargs


@pytest.mark.parametrize("canonical,mode,first,last,reference", [
    ("text", "auto", False, False, False),
    ("image", "auto", True, False, False),
    ("image", "image", True, False, False),
    ("image", "keyframe", True, False, False),
    ("keyframe", "auto", True, True, False),
    ("keyframe", "keyframe", True, True, False),
    ("reference", "reference", True, False, False),
    ("reference", "auto", False, False, True),
    ("reference", "image", False, False, True),
    ("reference", "keyframe", False, False, True),
    ("reference", "keyframe", True, False, True),
])
@pytest.mark.asyncio
async def test_named_video_actual_modes_create_once_without_dropping_inputs(
        video_case, image_path, canonical, mode, first, last, reference):
    backend = video_case["backend"]
    before = copy.deepcopy(asdict(backend.settings))
    selected = selected_video(video_case, [canonical])
    before_selected = copy.deepcopy(selected)
    result = await backend.generate_video(
        "video", model_options=selected,
        **video_inputs(video_case, image_path, mode=mode, first=first, last=last, reference=reference))
    posts = [row for row in video_case["calls"] if row[0] == "POST"]
    assert len(posts) == 1 and result.url == VIDEO_URL
    payload = posts[0][3]
    if video_case["template"] == "agnes_video":
        assert payload["mode"] == ("keyframe" if canonical == "image" else canonical)
        assert bool(payload.get("last_frame")) == last
        if canonical in {"image", "keyframe"}:
            assert bool(payload.get("first_frame")) == first
        elif canonical == "reference":
            assert payload.get("images")
    else:
        stage = payload["stages"][-1]
        diffusion = stage.get("video_diffusion") or stage.get("videoDiffusion")
        initialize = payload["stages"][0]["inputInitialize"]
        if last:
            assert diffusion["inp"]["args"] == [{
                "startImageResourceId": "first-resource", "endImageResourceId": "last-resource"}]
            assert "imageResourceId" not in initialize
        else:
            assert bool(initialize.get("imageResourceId")) == first
        if reference:
            assert diffusion["controlnet"]["args"][0]["inputVideoResourceId"] == "reference-resource"
        assert video_case["uploads"].await_count == int(first) + int(last)
    assert asdict(backend.settings) == before and selected == before_selected


@pytest.mark.parametrize("allowed,mode,first,last,reference,actual", [
    ("keyframe", "auto", True, False, False, "image"),
    ("keyframe", "keyframe", True, False, False, "image"),
    ("image", "auto", True, True, False, "keyframe"),
    ("text", "auto", False, False, True, "reference"),
    ("reference", "auto", False, False, False, "text"),
])
@pytest.mark.asyncio
async def test_named_video_capabilities_use_actual_inputs_before_any_upload_or_create(
        video_case, image_path, allowed, mode, first, last, reference, actual):
    with pytest.raises(FormatMismatchError, match=actual):
        await video_case["backend"].generate_video(
            "video", model_options=selected_video(video_case, [allowed]),
            **video_inputs(video_case, image_path, mode=mode, first=first, last=last, reference=reference))
    assert video_case["calls"] == []
    if video_case["uploads"] is not None:
        video_case["uploads"].assert_not_awaited()


@pytest.mark.parametrize("mode,first,last,reference", [
    ("auto", False, True, False),
    ("auto", True, True, True),
    ("text", True, False, False),
    ("image", True, True, False),
    ("reference", False, False, False),
    ("keyframe", False, False, False),
    ("unsupported", False, False, False),
])
@pytest.mark.asyncio
async def test_named_video_inconsistent_inputs_reject_before_side_effects(
        video_case, image_path, mode, first, last, reference):
    with pytest.raises(FormatMismatchError):
        await video_case["backend"].generate_video(
            "video", model_options=selected_video(video_case, ["text", "image", "keyframe", "reference"]),
            **video_inputs(video_case, image_path, mode=mode, first=first, last=last, reference=reference))
    assert video_case["calls"] == []
    if video_case["uploads"] is not None:
        video_case["uploads"].assert_not_awaited()


@pytest.mark.parametrize("first,last,reference,allowed,actual", [
    (True, False, False, "keyframe", "image"),
    (True, True, False, "image", "keyframe"),
    (False, False, True, "text", "reference"),
])
@pytest.mark.asyncio
async def test_tams_workflow_mode_caps_fail_before_upload_template_or_create(
        monkeypatch, png, image_path, first, last, reference, allowed, actual):
    backend = TensorArtTAMSBackend(owner("tensorart_tams"))
    calls = tams_spy(backend, monkeypatch, png)
    uploads = AsyncMock(return_value="uploaded")
    monkeypatch.setattr(backend, "_upload_image", uploads)
    selected = workflow_options("video")
    workflow = selected["parameters"]["tams"]["video_workflow"]
    for present, field, source in ((first, "first", "image:0"), (last, "last", "last_frame"),
                                   (reference, "reference", "reference_video")):
        if present:
            workflow["params"]["1"]["inputs"][field] = ""
            workflow["bindings"].append({"nodeId": "1", "fieldName": field, "source": source})
    selected["video_modes"] = [allowed]
    case = {"template": "tensorart_tams"}
    try:
        with pytest.raises(FormatMismatchError, match=actual):
            await backend.generate_video("video", model_options=selected,
                                         **video_inputs(case, image_path, mode="keyframe" if first and not last else "auto",
                                                        first=first, last=last, reference=reference))
        uploads.assert_not_awaited()
        assert calls == []
    finally:
        await backend.close()


@pytest.mark.asyncio
async def test_agnes_named_video_references_cannot_be_silently_ignored(tmp_path, monkeypatch):
    backend = AgnesVideoService(owner("agnes_video"), tmp_path)
    request = AsyncMock()
    monkeypatch.setattr(backend, "_request", request)
    selected = options("agnes_video", "agnes-video-2.5-flash")
    selected["video_modes"] = ["reference"]
    try:
        with pytest.raises(FormatMismatchError, match="video reference"):
            await backend.generate_video("video", extra={"reference_video": "reference-resource"}, model_options=selected)
        request.assert_not_awaited()
    finally:
        await backend.close()


@pytest.mark.parametrize("template", IMAGE_TEMPLATES + ("tensorart_tams", "agnes_video"))
@pytest.mark.asyncio
async def test_backend_entry_validates_the_whole_envelope_before_network(template, tmp_path):
    if template == "tensorart_tams":
        backend = TensorArtTAMSBackend(owner(template))
        selected = options(template, "201", features=["generate_image"])
    elif template == "agnes_video":
        backend = AgnesVideoService(owner(template), tmp_path)
        selected = options(template, "agnes-video-2.5-flash")
    else:
        backend = image_backend(template)
        selected = options(template)
    selected["enabled"] = True
    try:
        with pytest.raises((ValueError, AgnesVideoError), match="快照") as error:
            if template == "agnes_video":
                await backend.generate_video("video", model_options=selected)
            else:
                await backend.generate("image", model_options=selected)
        if template == "agnes_video":
            assert error.value.stop_provider_chain is True
            assert isinstance(error.value.__cause__, ValueError)
    finally:
        await backend.close()


@pytest.mark.parametrize("last", (False, True))
@pytest.mark.asyncio
async def test_root_none_native_keyframe_flow_stays_unchanged(video_case, image_path, last):
    result = await video_case["backend"].generate_video(
        "video", **video_inputs(video_case, image_path, mode="keyframe", first=True, last=last))
    posts = [row for row in video_case["calls"] if row[0] == "POST"]
    assert result.url == VIDEO_URL and len(posts) == 1
    if video_case["template"] == "agnes_video":
        assert posts[0][3]["mode"] == "keyframe"
        assert bool(posts[0][3].get("last_frame")) == last
    elif last:
        assert posts[0][3]["stages"][-1]["video_diffusion"]["inp"]["args"] == [{
            "startImageResourceId": "first-resource", "endImageResourceId": "last-resource"}]


@pytest.mark.asyncio
async def test_root_none_does_not_accept_a_new_canonical_image_alias(video_case, image_path):
    error_type = AgnesVideoError if video_case["template"] == "agnes_video" else ValueError
    with pytest.raises(error_type):
        await video_case["backend"].generate_video("video", mode="image", images=[image_path])
    assert video_case["calls"] == []
    if video_case["uploads"] is not None:
        video_case["uploads"].assert_not_awaited()


@pytest.mark.asyncio
async def test_tams_video_uses_its_private_mode_snapshot_after_upload_await(monkeypatch, png, image_path):
    backend = TensorArtTAMSBackend(owner("tensorart_tams"))
    calls = tams_spy(backend, monkeypatch, png)
    entered, release = asyncio.Event(), asyncio.Event()

    async def upload(*args):
        entered.set()
        await release.wait()
        return "first-resource"

    monkeypatch.setattr(backend, "_upload_image", upload)
    selected = native_video_options()
    selected["video_modes"] = ["image"]
    task = asyncio.create_task(backend.generate_video("video", mode="image", images=[image_path], model_options=selected))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        selected["video_modes"] = ["text"]
        selected["parameters"]["tams"]["video"]["width"] = 960
        selected["model"] = "999"
        release.set()
        result = await asyncio.wait_for(task, timeout=2)
        assert result.model == "201" and result.size == "480x832"
        assert len([row for row in calls if row[0] == "POST"]) == 1
    finally:
        release.set()
        await backend.close()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
