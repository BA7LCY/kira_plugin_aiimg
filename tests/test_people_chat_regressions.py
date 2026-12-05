"""复现真实聊天的入口分支，所有人物和图片均为合成数据。"""

import json

from PIL import Image

from test_plugin_lifecycle import _Ctx, _PersonaMgr, _message_event, plugin_module  # noqa: F401
from test_studio_api import _edit_source, _shelf


def _png(root, file, color):
    path = root / file
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.new("RGB", (4, 3), color) as image:
        image.save(path)
    return path


async def _plugin(plugin_module, tmp_path, *, owner="qq:u1", allowed=None, separate_me=False):
    data_dir = tmp_path / "data"
    persona = _png(data_dir, "persona.png", "purple")
    _png(data_dir, "refs/name.png", "red")
    plugin_module.refs_mod.append_entry(
        data_dir, "refs/name.png", role="subject", name="小红", user_id=owner,
        allowed_senders=allowed,
    )
    if separate_me:
        _png(data_dir, "refs/me.png", "green")
        plugin_module.refs_mod.append_entry(
            data_dir, "refs/me.png", role="subject", name="合成用户", user_id="qq:u1",
        )
    config = _edit_source()
    for connection in config["providers"]:
        connection["models"] = [{"model": "fixture-image-model", "name": "测试模型"}]
    config["section_features"].update(draw_enabled=True, edit_enabled=True, selfie_enabled=True)
    plugin = plugin_module.AIImagePlugin(_Ctx(data_dir, _PersonaMgr(path=str(persona))), config)
    await plugin.initialize()
    records = []

    async def submit(record, runner, **kwargs):
        records.append(record)
        return record.task_id

    plugin._submit = submit
    return plugin, records, data_dir


async def test_real_cast_cannot_drop_to_plain_text_but_two_distinct_people_can_edit(plugin_module, tmp_path):
    plugin, records, _ = await _plugin(plugin_module, tmp_path, owner="qq:other", allowed=["qq:u1"], separate_me=True)
    text = "用人物库里的“小红”和我同框合影，红色背景，正方形。"
    event = _message_event(plugin_module, text=text)
    try:
        denied = json.loads(await plugin.generate_image(event, prompt="红色背景，两个年轻人", count=3))
        assert denied["status"] == "denied" and denied["task_created"] is False
        assert "edit_image" in denied["next_step"] and "不要查系统" in denied["next_step"]
        assert not records and not plugin._store.list_recent()
        ack = json.loads(await plugin.edit_image(event, prompt="红色背景，合影", people=["小红", "me"]))
        assert ack["status"] == "accepted", ack
        assert len(records) == 1
        assert records[0].extra["people"] == ["小红", "me"]
        assert len(records[0].extra["reference_images"]) == 2
        assert records[0].extra["identity_slots"] == [1, 2]
        pure = _message_event(plugin_module, text="画两只猫的合影")
        ack = json.loads(await plugin.generate_image(pure, prompt="两只猫的合影"))
        assert ack["status"] == "accepted", ack
        assert records[-1].kind == "generate_image"
    finally:
        await plugin.terminate()


async def test_same_account_is_one_person_and_own_portrait_does_not_add_robot(plugin_module, tmp_path):
    plugin, records, _ = await _plugin(plugin_module, tmp_path)
    try:
        group = _message_event(plugin_module, text="用人物库里的“小红”和我同框合影，红色背景")
        for flags in ({"people": ["小红"]}, {"people": ["小红"], "selfie": True}, {"people": ["self", "me"]}):
            deny = json.loads(await plugin.edit_image(group, prompt="红背景合影", **flags))
            assert deny["task_created"] is False and "本人就是「小红」" in deny["reason"]
            assert "另一位" in deny["reason"] and "不要重复" in deny["next_step"]
        solo = _message_event(plugin_module, text="我在海边拍一张")
        wrong_tool = json.loads(await plugin.edit_image(solo, selfie=True))
        assert wrong_tool["task_created"] is False and "本人独照" in wrong_tool["reason"]
        assert not records and not plugin._store.list_recent()
        ack = json.loads(await plugin.edit_image(solo, prompt="海边"))
        assert ack["status"] == "accepted", ack
        assert records[0].extra["people"] == ["me"]
        assert records[0].extra["reference_roles"] == ["subject"]
        assert "selfie" not in records[0].extra
    finally:
        await plugin.terminate()


async def test_person_access_is_checked_before_creating_a_task(plugin_module, tmp_path):
    plugin, records, _ = await _plugin(plugin_module, tmp_path, owner="qq:other")
    try:
        event = _message_event(plugin_module, text="你和人物库里的“小红”同框合影")
        deny = json.loads(await plugin.edit_image(event, prompt="两人同框", people=["self", "小红"]))
        assert deny["status"] == "denied" and deny["task_created"] is False
        assert "没有使用人物「小红」的权限" in deny["reason"]
        assert not records and not plugin._store.list_recent()
    finally:
        await plugin.terminate()


async def test_edit_background_only_does_not_inject_shelf_but_explicit_look_is_a_separate_layer(plugin_module, tmp_path):
    plugin, records, data_dir = await _plugin(plugin_module, tmp_path)
    base = _png(data_dir, "input.png", "orange")
    try:
        await _shelf(plugin, name="简洁摄影棚", aliases=["蓝色纯色背景"], category="scene", prompt="浅灰无缝背景墙和一张矮凳")
        await _shelf(plugin, name="蓝色纯色背景", category="scene", prompt="蓝色立体布景和装饰")
        edit = _message_event(plugin_module, base, text="把这张图改成「蓝色纯色背景」，正方形，一张。")
        speech = "背景改成纯蓝色，保持猫的样子不变"
        ack = json.loads(await plugin.edit_image(edit, prompt=speech))
        assert ack["status"] == "accepted", ack
        assert records[0].prompt == speech and "studio" not in records[0].extra
        assert not records[0].extra.get("reference_images")
        explicit = _message_event(plugin_module, base, text="场景用摄影棚素材：简洁摄影棚")
        ack = json.loads(await plugin.edit_image(explicit, prompt="只替换背景", look=["简洁摄影棚"]))
        assert ack["status"] == "accepted", ack
        assert len(records) == 2 and len(records[1].extra["studio"]) == 1
        assert records[1].extra["caller_prompt"] == "只替换背景"
        assert records[1].extra["studio_prompt"].startswith("画面设定：")

        async def fake_chain(record, **kwargs):
            return {"ok": True}

        plugin._run_image_chain = fake_chain
        await plugin._run_edit_image(records[1])
        layers = records[1].extra["prompt_layers"]
        assert layers[0] == {"name": "user_prompt", "source": "caller", "text": "只替换背景"}
        assert layers[1] == {"name": "studio_prompt", "source": "plugin", "text": records[1].extra["studio_prompt"]}
        assert "浅灰无缝背景墙和一张矮凳" in records[1].extra["final_prompt"]
    finally:
        await plugin.terminate()


async def test_reference_roles_still_count_only_additional_photos(plugin_module, tmp_path):
    plugin, records, data_dir = await _plugin(plugin_module, tmp_path)
    base = _png(data_dir, "input.png", "orange")
    pose = _png(data_dir, "pose.png", "white")
    try:
        event = _message_event(plugin_module, base, text="把第一张猫改成白色")
        deny = json.loads(await plugin.edit_image(event, prompt="把猫改白", reference_roles=["pose"]))
        assert deny["task_created"] is False and "不计原图" in deny["reason"]
        assert not records and not plugin._store.list_recent()
        event = _message_event(plugin_module, base, pose, text="按第二张的姿势改第一张")
        result = json.loads(await plugin.edit_image(event, prompt="把猫改白", reference_roles=["pose"]))
        assert result["status"] == "accepted", result
        assert records[0].extra["base_index"] == 0
        assert records[0].extra["reference_roles"] == ["pose"]
        assert records[0].extra["reference_images"] == [str(pose.resolve())]
    finally:
        await plugin.terminate()
