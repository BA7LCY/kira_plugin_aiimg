"""视频资源 ID 的目标选择回归；只登记合成任务，不执行任何生成。

1.0.0 起模型写在连接内的 models 行（模型 ID + 别名），功能链写成 {provider, model}；
视频模式的可用范围由模型行的 video_modes 决定：TAMS 行支持 text/image/keyframe/reference，
其它视频接口只有 text。点名用别名（model=），同名别名会自动在多个连接之间成组。
"""
from copy import deepcopy
import hashlib
import json
from unittest.mock import AsyncMock

import pytest

from test_plugin_lifecycle import (  # noqa: F401
    _config,
    _message_event,
    _ready_plugin,
    _ref_file,
    plugin_module,
)


GROUP_NAME = "合成动作组"
RESOURCE_ID = "resource-1"
TAMS_MODEL = "9001"
AGNES_MODEL = "fixture-agnes-video-model"
# TAMS 行参数就是连接 tams 段的内容，写在模型行的 params 里；连接上不放已保存 Key。
TAMS_PARAMS = {"seed": 23, "video": {"frames": 65}}
SNAPSHOT_KEYS = {
    "preset_id", "name", "template_key", "model",
    "default_size", "features", "video_modes", "parameters",
}
TAMS_VIDEO_MODES = ["text", "image", "keyframe", "reference"]
TEXT_ONLY_VIDEO_MODES = ["text"]
# features 由模板派生：TAMS 是五件套全集，其它视频接口只有 generate_video。
TAMS_FEATURES = [
    "generate_image", "edit_image", "generate_selfie", "generate_image_batch", "generate_video",
]
AGNES_FEATURES = ["generate_video"]


def _row_id(provider_id, model):
    """1.0 的 preset_id 就是模型行 ID：连接 ID + NUL + 模型 ID 的短摘要。"""
    digest = hashlib.sha256((provider_id + "\0" + model).encode("utf-8")).hexdigest()
    return "model_" + digest[:16]


def _provider(provider_id, template_key, model, name=""):
    row = {"model": model, "name": name}
    if template_key == "tensorart_tams":
        row["params"] = deepcopy(TAMS_PARAMS)
    return {
        "id": provider_id,
        "template_key": template_key,
        "base_url": "https://entry-fixture.invalid/v1",
        "api_keys": [f"fixture-{provider_id}-714293"],
        "models": [row],
        "supports_edit": True,
        "max_retries": 0,
    }


def _resource_config(*, tams=("tams1", "tams2"), legacy=("legacy",), names=None, chain=()):
    """合成视频连接；names 指明哪些连接把别名写成 GROUP_NAME（其它连接不写别名）。"""
    aliases = names or {}
    config = _config()
    config["section_features"]["video_enabled"] = True
    model_ids = {}
    providers = []
    for provider_id in (*legacy, *tams):
        template = "tensorart_tams" if provider_id in tams else "agnes_video"
        model_ids[provider_id] = TAMS_MODEL if template == "tensorart_tams" else AGNES_MODEL
        providers.append(
            _provider(provider_id, template, model_ids[provider_id], aliases.get(provider_id, ""))
        )
    config["providers"] = providers
    config["chains"] = {
        "generate_video": [
            {"provider": provider_id, "model": model_ids[provider_id]} for provider_id in chain
        ],
        "generate_image": [],
        "edit_image": [],
        "generate_selfie": [],
    }
    return config, model_ids


async def _resource_plugin(module, tmp_path, config):
    plugin, data_dir = await _ready_plugin(module, tmp_path, config=config)
    # 保留真实 registry、准入与任务存储；仅截住后台生成提交。
    plugin._submit = AsyncMock()
    return plugin, data_dir


def _named_event(module, text):
    """点名的原话走真实解析入口；工具事件没有用户原文，模型名会被当成模型自己挑的。"""
    return _message_event(module, text=text)


def _assert_denied(plugin, answer, *, task_count=0):
    assert answer["status"] == "denied", answer
    assert len(plugin._store.list_recent()) == task_count
    plugin._submit.assert_not_awaited()


def _assert_accepted(plugin, answer, providers, *, resource=True):
    assert answer["status"] == "accepted", answer
    plugin._submit.assert_awaited_once()
    record = plugin._submit.await_args.args[0]
    assert record.task_id == answer["task_id"]
    assert record.provider == providers[0]
    assert record.chain == list(providers)
    rows = record.extra["chain_items"]
    assert [row["provider"] for row in rows] == list(providers)
    for row in rows:
        snapshot = row["model_options"]
        settings = plugin._registry.get_settings(row["provider"])
        modes = TAMS_VIDEO_MODES if settings.template_key == "tensorart_tams" else TEXT_ONLY_VIDEO_MODES
        expected_keys = SNAPSHOT_KEYS
        if settings.template_key == "tensorart_tams":
            expected_keys = SNAPSHOT_KEYS | {"lora_trigger_word"}
            assert snapshot["lora_trigger_word"] == ""
        assert set(snapshot) == expected_keys, snapshot
        # preset_id 是行 ID，model 是行的模型 ID；两者绑在一起，重放时才不会被换目标。
        assert snapshot["preset_id"] == _row_id(row["provider"], row["model"])
        assert snapshot["name"] == GROUP_NAME
        assert snapshot["model"] == row["model"]
        assert snapshot["template_key"] == settings.template_key
        expected_features = (
            TAMS_FEATURES if settings.template_key == "tensorart_tams" else AGNES_FEATURES
        )
        assert snapshot["features"] == expected_features
        assert snapshot["video_modes"] == modes
    if resource:
        assert record.extra["reference_video"] == RESOURCE_ID
    else:
        assert "reference_video" not in record.extra
    return record


async def test_named_non_tams_provider_cannot_borrow_a_tams_resource_fallback(
    plugin_module, tmp_path,
):
    """点名了非 TAMS 连接，就不能因为资源 ID 而悄悄改用链里的 TAMS。"""
    config, _ = _resource_config(tams=("tams1",), chain=("legacy", "tams1"))
    plugin, _ = await _resource_plugin(plugin_module, tmp_path, config)
    try:
        answer = json.loads(await plugin.generate_video(
            _named_event(plugin_module, "用 legacy 生成视频"), "合成资源根入口",
            provider="legacy", reference_video=RESOURCE_ID,
        ))
        _assert_denied(plugin, answer)
        assert "legacy" in answer["reason"]
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("strict", [False, True], ids=["safe-fallback", "group-only"])
async def test_resource_same_name_group_filters_members_without_reordering(
    plugin_module, tmp_path, strict,
):
    """同名别名只保留能接视频参考的成员，顺序跟随功能链。"""
    names = {provider: GROUP_NAME for provider in ("legacy", "tams1", "tams2")}
    config, _ = _resource_config(
        names=names, chain=("legacy", "tams2", "tams1"),
    )
    plugin, _ = await _resource_plugin(plugin_module, tmp_path, config)
    try:
        answer = json.loads(await plugin.generate_video(
            _named_event(plugin_module, f"用 {GROUP_NAME} 生成视频"), "合成同名顺序",
            model=GROUP_NAME, strict=strict, reference_video=RESOURCE_ID,
        ))
        _assert_accepted(plugin, answer, ("tams2", "tams1"))
        assert len(plugin._store.list_recent()) == 1
    finally:
        await plugin.terminate()


async def test_non_tams_named_group_cannot_be_replaced_by_original_tams_fallback(
    plugin_module, tmp_path,
):
    """点名的组里没有能接资源 ID 的成员时，不能退回链里没被点名的 TAMS。"""
    names = {"legacy": GROUP_NAME, "legacy2": GROUP_NAME, "tams1": "合成其他组"}
    config, _ = _resource_config(
        tams=("tams1",), legacy=("legacy", "legacy2"), names=names, chain=("tams1",),
    )
    plugin, _ = await _resource_plugin(plugin_module, tmp_path, config)
    try:
        answer = json.loads(await plugin.generate_video(
            _named_event(plugin_module, f"用 {GROUP_NAME} 生成视频"), "合成不兼容点名",
            model=GROUP_NAME, strict=False, reference_video=RESOURCE_ID,
        ))
        _assert_denied(plugin, answer)
        assert GROUP_NAME in answer["reason"]
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("strict", [False, True], ids=["cross-provider", "provider-locked"])
async def test_named_provider_and_group_only_cross_connections_when_not_strict(
    plugin_module, tmp_path, strict,
):
    """连接 + 别名同时点名：非只用可以跨到同名成员，只用就只能落在该连接。"""
    names = {"legacy": GROUP_NAME, "tams1": GROUP_NAME}
    config, _ = _resource_config(
        tams=("tams1",), names=names, chain=("legacy", "tams1"),
    )
    plugin, _ = await _resource_plugin(plugin_module, tmp_path, config)
    try:
        answer = json.loads(await plugin.generate_video(
            _named_event(plugin_module, f"用 legacy 的 {GROUP_NAME} 生成视频"), "合成连接加模型",
            provider="legacy", model=GROUP_NAME, strict=strict, reference_video=RESOURCE_ID,
        ))
        if strict:
            _assert_denied(plugin, answer)
        else:
            _assert_accepted(plugin, answer, ("tams1",))
            assert len(plugin._store.list_recent()) == 1
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("tams1_available", [True, False], ids=["keep-frozen-member", "no-frozen-member"])
async def test_resource_retry_never_adds_current_same_name_member(
    plugin_module, tmp_path, tams1_available,
):
    """补参考视频的 retry 只能沿用上次冻结的成员，不许补进当前链里的同名新成员。"""
    names = {"legacy": GROUP_NAME, "tams1": GROUP_NAME}
    config, model_ids = _resource_config(
        names=names, chain=("legacy", "tams1"),
    )
    plugin, _ = await _resource_plugin(plugin_module, tmp_path, config)
    try:
        # 无资源 ID 的原任务合法包含 Agnes 与 TAMS；冻结计划由真实入口生成。
        first = json.loads(await plugin.generate_video(
            _named_event(plugin_module, f"用 {GROUP_NAME} 生成视频"), "合成冻结原任务",
            model=GROUP_NAME, strict=True,
        ))
        assert first["status"] == "accepted", first
        plugin._submit.assert_awaited_once()
        source = plugin._submit.await_args.args[0]
        assert source.chain == ["legacy", "tams1"]
        frozen = deepcopy(source.extra["chain_items"])
        assert all(row.get("model_options") for row in frozen)
        plugin._store.set_status(source.task_id, "failed")
        plugin._submit.reset_mock()

        owner = next(row for row in plugin.plugin_cfg["providers"] if row["id"] == "tams2")
        owner["models"] = [{"model": TAMS_MODEL, "name": GROUP_NAME, "params": deepcopy(TAMS_PARAMS)}]
        plugin.plugin_cfg["chains"]["generate_video"] = [
            {"provider": provider_id, "model": model_ids[provider_id]}
            for provider_id in ("tams2", "legacy", "tams1")
        ]
        if not tams1_available:
            # 修改真实 registry 的内存 Key 列表，模拟原连接当前已不可用。
            plugin._registry.get_settings("tams1").api_keys.clear()
        answer = json.loads(await plugin.generate_video(
            _named_event(plugin_module, f"用 {GROUP_NAME} 生成视频"), "",
            retry_last=True, feedback="合成新增视频参考", reference_video=RESOURCE_ID,
        ))
        assert source.extra["chain_items"] == frozen
        if not tams1_available:
            _assert_denied(plugin, answer, task_count=1)
        else:
            record = _assert_accepted(plugin, answer, ("tams1",))
            assert record.extra["retry_of"] == source.task_id
            assert record.extra["chain_items"] == [frozen[1]]
            assert len(plugin._store.list_recent()) == 2
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("inputs", ["image", "audio", "image-and-audio"])
async def test_non_tams_video_targets_refuse_reference_inputs_instead_of_dropping_them(
    plugin_module, tmp_path, inputs,
):
    """非 TAMS 视频行只有 text 模式：带图片/音频参考会被明确拒绝，不会静默丢掉输入。"""
    config, _ = _resource_config(tams=(), names={"legacy": GROUP_NAME}, chain=("legacy",))
    plugin, data_dir = await _resource_plugin(plugin_module, tmp_path, config)
    try:
        controls = {}
        event = _named_event(plugin_module, f"用 legacy 的 {GROUP_NAME} 生成视频")
        if "image" in inputs:
            image = _ref_file(data_dir / "synthetic-reference.png")
            event = _message_event(plugin_module, image, text=f"用 legacy 的 {GROUP_NAME} 生成视频")
            controls["image"] = str(image)
        if "audio" in inputs:
            audio = _ref_file(data_dir / "synthetic-reference.wav", data=b"fixture-audio-only")
            controls["audio"] = str(audio)
        answer = json.loads(await plugin.generate_video(
            event, "合成普通引用", provider="legacy", model=GROUP_NAME,
            strict=True, mode="reference", **controls,
        ))
        _assert_denied(plugin, answer)
        assert "视频模式" in answer["reason"], answer
    finally:
        await plugin.terminate()


async def test_named_non_tams_video_target_is_accepted_without_a_resource_id(
    plugin_module, tmp_path,
):
    """没有资源 ID 时不加 TAMS 限制；点名的非 TAMS 目标按 text 模式照常接单。"""
    config, _ = _resource_config(tams=(), names={"legacy": GROUP_NAME}, chain=("legacy",))
    plugin, _ = await _resource_plugin(plugin_module, tmp_path, config)
    try:
        answer = json.loads(await plugin.generate_video(
            _named_event(plugin_module, f"用 legacy 的 {GROUP_NAME} 生成视频"), "合成普通视频",
            provider="legacy", model=GROUP_NAME, strict=True,
        ))
        record = _assert_accepted(plugin, answer, ("legacy",), resource=False)
        assert record.extra["mode"] == ""
        assert not record.extra["input_image"]
        assert not record.extra["audio"]
        assert len(plugin._store.list_recent()) == 1
    finally:
        await plugin.terminate()
