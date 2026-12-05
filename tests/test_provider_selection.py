"""服务商输入别名保留规范 ID，不擅自猜测付费请求目标。"""

from copy import deepcopy
import json
from unittest.mock import AsyncMock

import pytest

from test_plugin_lifecycle import (  # noqa: F401
    _Ctx,
    _PersonaMgr,
    _Registry,
    _config,
    _configured_provider_config,
    _message_event,
    _ready_plugin,
    _ref_file,
    _tool_event,
    plugin_module,
)


@pytest.mark.parametrize("requested, expected", [
    ("TAMS", "TAMS"),
    ("tams", "TAMS"),
    ("TaMs", "TAMS"),
    (" TAMS ", "TAMS"),
    ("", ""),
    ("  ", ""),
    (None, ""),
    ("Missing", "Missing"),
])
def test_provider_input_resolves_without_changing_config(plugin_module, tmp_path, requested, expected):
    config = _config()
    config["providers"] = [{
        "id": "TAMS", "model": "MiXeD-Model",
        "base_url": "https://example.test/CaseSensitive/Api", "api_keys": ["MiXeD-Test-Key"],
    }]
    config["chains"] = {"generate_image": "TAMS|1024x1024"}
    before = deepcopy(config)
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), config)

    assert plugin._resolve_provider_id(requested) == expected
    assert config == before


@pytest.mark.parametrize("requested", ["TAMS", "tams"])
def test_provider_input_exact_match_wins_over_case_collision(plugin_module, tmp_path, requested):
    config = _config()
    config["providers"] = [{"id": "TAMS"}, {"id": "tams"}]
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), config)

    assert plugin._resolve_provider_id(requested) == requested


def test_provider_input_rejects_ambiguous_case_alias(plugin_module, tmp_path):
    config = _config()
    config["providers"] = [{"id": "TAMS"}, {"id": "tams"}]
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), config)

    with pytest.raises(ValueError, match="匹配不唯一"):
        plugin._resolve_provider_id("TaMs")


def _fixture_chain_items(module, config, provider_ids):
    """把 fixture 连接按给定顺序变成链路项。

    1.0.0 的链路项是 {provider, model}：只写 provider 的目标没有模型，会被当成不可用。
    """
    models = {}
    for provider in config.get("providers") or []:
        rows = provider.get("models") or []
        models[provider.get("id")] = str(rows[0].get("model") or "") if rows else ""
    return [module.ChainItem(pid, "", models.get(pid, "")) for pid in provider_ids]


async def _selection_plugin(module, tmp_path, *, images=("other", "TAMS"), videos=("other-video", "TAMS")):
    config = _configured_provider_config(images=images, videos=videos)
    plugin, data_dir = await _ready_plugin(module, tmp_path, config=config)
    plugin.ctx.persona_mgr = _PersonaMgr(str(_ref_file(data_dir / "persona.png")))
    plugin.plugin_cfg["section_features"]["video_enabled"] = True
    image_items = _fixture_chain_items(module, config, images)
    video_items = _fixture_chain_items(module, config, videos)
    plugin._image_chain = lambda feature="generate_image": list(image_items)
    plugin._edit_chain = lambda: list(image_items)
    plugin._selfie_chain = lambda: list(image_items)
    plugin._video_chain = lambda: list(video_items)
    plugin._submit = AsyncMock()
    return plugin, data_dir


async def _call_entry(plugin, module, data_dir, entry, provider, **extra):
    # 一轮聊天里工具调用和用户原话是同一轮：原话点名连接，插件才肯保留工具传的 provider。
    name = str(provider or "").strip()
    text = f"用 {name} 画一只橘猫"
    kwargs = {"prompt": "测试服务商选择", "provider": provider, **extra}
    if entry == "image":
        return await plugin.generate_image(_message_event(module, text=text), **kwargs)
    if entry == "batch":
        return await plugin.generate_image(_message_event(module, text=text), prompts=["第一张", "第二张"], **kwargs)
    if entry == "edit":
        photo = _ref_file(data_dir / "input.png")
        return await plugin.edit_image(_message_event(module, photo, text=text), image=str(photo), **kwargs)
    if entry == "selfie":
        return await plugin.edit_image(_message_event(module, text=text), selfie=True, **kwargs)
    if entry == "legacy-selfie":
        return await plugin.generate_selfie(_message_event(module, text=text), **kwargs)
    return await plugin.generate_video(_message_event(module, text=text), mode="text", **kwargs)


ENTRIES = ("image", "batch", "edit", "selfie", "legacy-selfie", "video")


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("provider", ["tams", "TaMs", " TAMS "])
@pytest.mark.parametrize("strict", [None, False, True])
async def test_provider_input_alias_pins_every_entry_to_canonical_id(plugin_module, tmp_path, entry, provider, strict):
    plugin, data_dir = await _selection_plugin(plugin_module, tmp_path)
    try:
        kwargs = {} if strict is None else {"strict": strict}
        result = json.loads(await _call_entry(plugin, plugin_module, data_dir, entry, provider, **kwargs))
        assert result["status"] == "accepted", result
        record = plugin._submit.await_args.args[0]
        fallback = "other-video" if entry == "video" else "other"
        expected = ["TAMS"] if strict is True else ["TAMS", fallback]
        # 省略与False先点名入口，再原安全链；True才锁指定入口。
        assert record.provider == "TAMS"
        assert record.chain == expected
        assert [item["provider"] for item in record.extra["chain_items"]] == expected
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("entry", ENTRIES)
async def test_provider_input_ambiguity_is_denied_before_submission(plugin_module, tmp_path, entry):
    plugin, data_dir = await _selection_plugin(plugin_module, tmp_path, images=("TAMS", "tams"), videos=("TAMS", "tams"))
    try:
        result = json.loads(await _call_entry(plugin, plugin_module, data_dir, entry, "TaMs"))
        assert result["status"] == "denied", result
        assert "匹配不唯一" in result["reason"]
        assert "TAMS" in result["reason"] and "tams" in result["reason"]
        assert plugin._store.list_recent() == []
        plugin._submit.assert_not_awaited()
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("entry", ENTRIES)
async def test_provider_input_unknown_id_does_not_fall_back_to_other_provider(plugin_module, tmp_path, entry):
    plugin, data_dir = await _selection_plugin(plugin_module, tmp_path)
    try:
        result = json.loads(await _call_entry(plugin, plugin_module, data_dir, entry, "Unknown"))
        assert result["status"] == "denied", result
        assert plugin._store.list_recent() == []
        plugin._submit.assert_not_awaited()
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("provider, ambiguous", [("tams", False), ("TaMs", True)])
async def test_provider_input_does_not_resolve_only_inside_available_capability(plugin_module, tmp_path, provider, ambiguous):
    plugin, data_dir = await _selection_plugin(plugin_module, tmp_path, images=("TAMS",), videos=("tams",))
    try:
        result = json.loads(await _call_entry(plugin, plugin_module, data_dir, "image", provider))
        assert result["status"] == "denied", result
        assert ("匹配不唯一" in result["reason"]) is ambiguous
        plugin._submit.assert_not_awaited()
    finally:
        await plugin.terminate()


async def test_provider_input_keeps_unavailable_configured_id_in_namespace(plugin_module, tmp_path):
    plugin, data_dir = await _selection_plugin(plugin_module, tmp_path, images=("TAMS",), videos=())
    plugin.plugin_cfg["providers"] = [{"id": "tams", "template_key": "unknown"}]
    try:
        result = json.loads(await _call_entry(plugin, plugin_module, data_dir, "image", "tams"))
        assert result["status"] == "denied", result
        assert "匹配不唯一" not in result["reason"]
        plugin._submit.assert_not_awaited()
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("entry", ["image", "selfie", "video"])
@pytest.mark.parametrize("strict", [None, False, True])
async def test_provider_input_retry_override_uses_canonical_id(plugin_module, tmp_path, entry, strict):
    plugin, data_dir = await _selection_plugin(plugin_module, tmp_path)
    kind = {"image": "generate_image", "selfie": "generate_selfie", "video": "generate_video"}[entry]
    source = plugin_module.TaskRecord(task_id="previous", kind=kind, prompt="旧提示词", provider="other")
    plugin._retry_source = lambda event, video=False: source
    try:
        kwargs = {} if strict is None else {"strict": strict}
        result = json.loads(await _call_entry(plugin, plugin_module, data_dir, entry, "tams", retry_last=True, **kwargs))
        assert result["status"] == "accepted", result
        record = plugin._submit.await_args.args[0]
        fallback = "other-video" if entry == "video" else "other"
        expected = ["TAMS"] if strict is True else ["TAMS", fallback]
        assert record.provider == "TAMS" and record.chain == expected
        assert record.extra["retry_of"] == "previous"
    finally:
        await plugin.terminate()
