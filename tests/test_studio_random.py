"""Offline checks for per-call studio category permissions."""

import json

import pytest

from core.dice import allowed_categories
from core.studio import CATEGORIES
from test_flow2api_video import MockFlow2API, _video_config
from test_plugin_lifecycle import (
    _Ctx, _PersonaMgr, _message_event, _plan_config, _ref_file,
    plugin_module,  # noqa: F401
)
from test_tool_exposure import _plugin, _properties, _registered_tools, _request


@pytest.mark.parametrize("value", ["hair", False, {}, [1], [[]], [""], ["bad"], ["all", "scene"]])
def test_invalid_permissions_cannot_enable_random(value):
    with pytest.raises(ValueError, match="studio_random"):
        allowed_categories(value)


def test_allowlist_is_not_a_forced_pick():
    assert allowed_categories(None) is allowed_categories(["all"]) is None
    assert allowed_categories([]) == set()
    assert allowed_categories(["hair", "hair"]) == {"hair"}
    assert allowed_categories(list(CATEGORIES)) == set(CATEGORIES)


async def test_projected_tools_keep_stable_permissions(plugin_module, tmp_path):  # noqa: F811
    plugin = _plugin(plugin_module, tmp_path)
    tools = _registered_tools(plugin, plugin_module)
    for text in ["cos一下这个", "来段自拍视频"]:
        req = _request(tools)
        await plugin._prepare_chat_tools(_message_event(plugin_module, text=text), req)
        for tool in req.tool_set.tools:
            props = _properties(req, tool.name)
            param = props["studio_random"]
            assert param["items"]["enum"] == [*CATEGORIES, "all"]
            assert "[]" in param["description"]
            assert "studio_random" not in tool.parameters.get("required", [])
        assert not req.user_prompt


def _settings(enabled=True):
    return {
        "random_enabled": enabled,
        **{f"random_chance_{key}": 100 if key in ("hair", "scene", "clothing", "camera") else 0
           for key in CATEGORIES},
    }


async def _prepare(module, tmp_path, config, enabled=True):
    config["section_studio"] = _settings(enabled)
    data = tmp_path / "data"
    persona = _ref_file(data / "persona.png")
    plugin = module.AIImagePlugin(_Ctx(data, _PersonaMgr(path=str(persona))), config)
    await plugin.initialize()
    records = []

    async def submit(record, runner, **kwargs):
        records.append(record)
        return record.task_id

    plugin._submit = submit
    for category, name in [("hair", "脏辫"), ("scene", "小镇"), ("scene", "古堡"),
                           ("clothing", "蓝衣"), ("camera", "高位"), ("action", "举杯")]:
        saved = await plugin.api_studio_save({"category": category, "name": name, "prompt": name + "造型"})
        assert saved["ok"], saved
    return plugin, records


def _rolled(extra):
    return {row["category"] for row in extra.get("studio", []) if row["rolled"]}


async def test_permit_only_changes_automatic_picks(plugin_module, tmp_path):  # noqa: F811
    plugin, _ = await _prepare(plugin_module, tmp_path, _plan_config(True))
    try:
        def roll(text, value, look=None, **kwargs):
            return plugin._studio_block(text, ["self"], look, categories=allowed_categories(value),
                                        user_text=text, **kwargs)[1]

        legacy = {"scene", "clothing", "camera", "hair"}
        for value in [None, ["all"]]:
            assert _rolled({"studio": roll("来张自拍", value)}) == legacy
        before = (await plugin.api_studio())["random"]
        assert not roll("来张自拍", [])
        assert (await plugin.api_studio())["random"] == before
        named = roll("穿蓝衣", [], ["脏辫"])
        assert {row["name"] for row in named} == {"蓝衣", "脏辫"}
        assert not any(row["rolled"] for row in named)
        assert not roll("金黄色长发", ["hair", "action"])
        assert not roll("原图", ["scene"], edit_original=True)
        assert _rolled({"studio": roll("cos一下这个", ["scene", "action"])}) == {"scene"}
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("method", ["generate_image", "edit_image", "generate_selfie"])
async def test_single_selfie_routes_share_permissions(plugin_module, tmp_path, method):  # noqa: F811
    plugin, records = await _prepare(plugin_module, tmp_path, _plan_config(True))
    try:
        kwargs = {} if method == "generate_selfie" else {"selfie": True}
        ack = await getattr(plugin, method)(
            _message_event(plugin_module, text="cos一下这个"), prompt="金黄色长发",
            studio_random=["scene"], **kwargs,
        )
        assert json.loads(ack)["status"] == "accepted", ack
        assert len(records) == 1
        assert _rolled(records[0].extra) == {"scene"}
        assert "金黄色长发" in records[0].prompt and "脏辫" not in records[0].prompt
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("selfie", [True, False])
@pytest.mark.parametrize("permit", [[], ["scene"]])
async def test_batch_shares_permissions_not_picks(plugin_module, tmp_path, selfie, permit):  # noqa: F811
    plugin, records = await _prepare(plugin_module, tmp_path, _plan_config(True))
    try:
        ack = await plugin.generate_image(
            _message_event(plugin_module, text="拍两张"), selfie=selfie,
            prompts=["随机抽个素材", "第二张"], studio_random=permit,
        )
        assert json.loads(ack)["status"] == "accepted", ack
        assert len(records) == 1
        entries = records[0].extra["batch_items"]
        assert len(entries) == 2
        assert [_rolled(e) for e in entries] == [set(permit), set(permit)]
        if permit:
            assert entries[0]["studio_prompt"] != entries[1]["studio_prompt"]
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("text,expected", [("普通自拍", set()), ("从衣柜随机抽一套", {"hair", "clothing", "scene", "camera"})])
async def test_user_request_wins_when_off(plugin_module, tmp_path, text, expected):  # noqa: F811
    plugin, records = await _prepare(plugin_module, tmp_path, _plan_config(True), enabled=False)
    try:
        ack = await plugin.edit_image(_message_event(plugin_module, text=text), selfie=True,
                                      prompt="拍一张", studio_random=[] if expected else ["hair"])
        assert json.loads(ack)["status"] == "accepted", ack
        assert _rolled(records[0].extra) == expected
    finally:
        await plugin.terminate()


async def test_batch_user_roll_wins_but_stays_picture_only(plugin_module, tmp_path):  # noqa: F811
    plugin, records = await _prepare(plugin_module, tmp_path, _plan_config(False), enabled=False)
    try:
        ack = await plugin.generate_image(
            _message_event(plugin_module, text="从摄影棚抽两个场景"),
            prompts=["画一只猫", "画一只狗"], studio_random=[],
        )
        assert json.loads(ack)["status"] == "accepted", ack
        entries = records[0].extra["batch_items"]
        assert len(entries) == 2
        assert all(_rolled(e) == {"scene", "camera"} for e in entries)
        assert entries[0]["studio_prompt"] != entries[1]["studio_prompt"]
    finally:
        await plugin.terminate()


async def test_video_and_invalid_tool_calls(plugin_module, tmp_path):  # noqa: F811
    async with MockFlow2API(mode="stream", protocol="openai") as mock:
        config = _video_config(mock, "openai", "stream")
        plugin, records = await _prepare(plugin_module, tmp_path, config)
        try:
            event = _message_event(plugin_module, text="来段自拍视频")
            for method in [plugin.generate_image, plugin.edit_image, plugin.generate_video]:
                denied = await method(event, prompt="转身", studio_random=["oops"])
                assert json.loads(denied)["status"] == "denied" and "studio_random" in denied
            assert not records
            ack = await plugin.generate_video(event, prompt="转身", selfie=True, studio_random=["scene"])
            assert json.loads(ack)["status"] == "accepted", ack
            assert len(records) == 1 and _rolled(records[0].extra) == {"scene"}
        finally:
            await plugin.terminate()
