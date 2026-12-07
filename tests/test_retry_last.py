"""带反馈重试：复用上一次任务的连接与尺寸，把 feedback 接进提示词。

「再来一张」「刚才那张重画」这类请求沿用 retry_last=true，
反馈由插件拼到原提示词后面，连接与参数从上一条任务里取。
"""

import json
from unittest.mock import AsyncMock

import pytest

from test_plugin_lifecycle import (  # noqa: F401
    _Ctx,
    _config,
    _configured_provider_config,
    _message_event,
    _people_entries,
    _people_plugin,
    _ref_file,
    _tool_event,
    plugin_module,
)


def _seed(
    plugin,
    *,
    kind="generate_image",
    prompt="橘猫戴帽子",
    provider="p9",
    sid="s1",
    user_id=None,
    extra=None,
    status="succeeded",
    finished_at=None,
):
    # 工具里的用户 id 带适配器前缀（qq:u1），种子必须用同一个口径。
    if user_id is None:
        user_id = plugin._user_id(_tool_event())
    record = plugin._store.create(
        kind=kind,
        sid=sid,
        user_id=user_id,
        prompt=prompt,
        provider=provider,
        extra=dict(extra or {}),
    )
    if status:
        plugin._store.set_status(record.task_id, status)
    record = plugin._store.get(record.task_id)
    if finished_at is not None:
        record.finished_at = finished_at
        plugin._store.upsert(record)
    return record


def _stub(plugin, module, provider="p9"):
    """只捕获提交，并为图片和视频入口提供同一连接的测试链。"""
    captured = []

    async def fake_submit(record, runner, **kwargs):
        captured.append(record)
        return record.task_id

    plugin._submit = fake_submit
    plugin._image_chain = lambda feature="generate_image": [
        module.ChainItem(provider_id=provider)
    ]
    plugin._edit_chain = lambda: [module.ChainItem(provider_id=provider)]
    plugin._selfie_chain = lambda: [module.ChainItem(provider_id=provider)]
    plugin._video_chain = lambda: [module.ChainItem(provider_id=provider)]
    return captured


async def test_last_finished_stays_inside_the_session_user_and_kind(plugin_module, tmp_path):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), _config())
    await plugin.initialize()
    try:
        # 这里查的是数据库本身的口径，所以四个种子都显式给同一个用户 id。
        mine = _seed(plugin, prompt="我的图", user_id="u1")
        other_user = _seed(plugin, prompt="别人的图", user_id="u2")
        other_session = _seed(plugin, prompt="别人的会话", sid="s2", user_id="u1")
        video = _seed(plugin, kind="generate_video", prompt="一段视频", user_id="u1")
        _seed(plugin, prompt="还没跑完的", user_id="u1", status="")

        found = plugin._store.last_finished(
            sid="s1", user_id="u1", kinds=plugin_module.IMAGE_KINDS
        )
        assert found is not None and found.task_id == mine.task_id

        as_video = plugin._store.last_finished(
            sid="s1", user_id="u1", kinds=("generate_video",)
        )
        assert as_video is not None and as_video.task_id == video.task_id

        assert other_user.task_id != found.task_id
        assert other_session.task_id != found.task_id
    finally:
        await plugin.terminate()


async def test_retry_last_without_a_previous_task_is_refused(plugin_module, tmp_path):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), _config())
    await plugin.initialize()
    captured = _stub(plugin, plugin_module)
    try:
        ack = await plugin.generate_image(_tool_event(), retry_last=True, feedback="换个颜色")
    finally:
        await plugin.terminate()

    payload = json.loads(ack)
    assert payload["status"] == "denied"
    assert "没有能重试的任务" in payload["reason"]
    assert captured == []


async def test_retry_last_reuses_the_previous_task_and_appends_the_feedback(
    plugin_module, tmp_path
):
    config = _configured_provider_config(images=("p9",))
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), config)
    await plugin.initialize()
    seeded = _seed(
        plugin,
        prompt="橘猫戴帽子",
        provider="p9",
        extra={"explicit": {"size": "768x768"}, "image_params": {"quality": "high"}},
    )
    captured = _stub(plugin, plugin_module)
    try:
        ack = await plugin.generate_image(
            _tool_event(), retry_last=True, feedback="换成雨夜"
        )
    finally:
        await plugin.terminate()

    assert json.loads(ack)["status"] == "accepted", ack
    task = captured[0]
    assert task.provider == "p9"
    assert task.prompt == "橘猫戴帽子\n这次要改的地方：换成雨夜"
    assert task.extra["retry_of"] == seeded.task_id
    assert task.extra["explicit"] == {"size": "768x768"}
    assert task.extra["image_params"] == {"quality": "high"}


async def test_retry_last_keeps_a_size_asked_for_now(plugin_module, tmp_path):
    config = _configured_provider_config(images=("p9",))
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), config)
    await plugin.initialize()
    _seed(plugin, prompt="橘猫戴帽子", extra={"explicit": {"size": "768x768"}})
    captured = _stub(plugin, plugin_module)
    try:
        await plugin.generate_image(_tool_event(), retry_last=True, size="512x512")
    finally:
        await plugin.terminate()

    task = captured[0]
    assert task.extra["explicit"] == {"size": "512x512"}
    # 没有反馈就等于原样重来，提示词不该多出尾巴。
    assert task.prompt == "橘猫戴帽子"


async def test_edit_image_retry_reuses_the_stored_output_params(plugin_module, tmp_path):
    data_dir = tmp_path / "data"
    base = _ref_file(data_dir / "input.png")
    config = _configured_provider_config(images=("p9",))
    plugin = plugin_module.AIImagePlugin(_Ctx(data_dir), config)
    await plugin.initialize()
    seeded = _seed(
        plugin,
        kind="edit_image",
        prompt="把背景换成海边",
        extra={"image_params": {"quality": "high", "n": 2}},
    )
    captured = _stub(plugin, plugin_module)

    try:
        ack = await plugin.edit_image(
            _message_event(plugin_module, base),
            prompt="把背景换成海边",
            image=str(base),
            retry_last=True,
            feedback="人物再靠左一点",
        )
    finally:
        await plugin.terminate()

    assert json.loads(ack)["status"] == "accepted", ack
    task = captured[0]
    assert task.extra["retry_of"] == seeded.task_id
    # 1.1 起 n 不再向上游传：旧任务里存的 n 会被丢掉，其余参数照旧沿用。
    assert task.extra["image_params"] == {"quality": "high"}
    assert task.prompt.endswith("这次要改的地方：人物再靠左一点")


async def test_video_retry_reuses_seconds_ratio_and_mode(plugin_module, tmp_path):
    config = _configured_provider_config(images=(), videos=("p9",))
    config["section_features"]["video_enabled"] = True
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), config)
    await plugin.initialize()
    seeded = _seed(
        plugin,
        kind="generate_video",
        prompt="海边日落",
        extra={"seconds": "8", "aspect_ratio": "9:16", "mode": "text"},
    )
    captured = _stub(plugin, plugin_module)
    try:
        ack = await plugin.generate_video(
            _tool_event(), prompt="", retry_last=True, feedback="慢了半拍"
        )
    finally:
        await plugin.terminate()

    assert json.loads(ack)["status"] == "accepted", ack
    task = captured[0]
    assert task.extra["retry_of"] == seeded.task_id
    assert task.extra["seconds"] == "8"
    assert task.extra["aspect_ratio"] == "9:16"
    assert task.extra["mode"] == "text"
    assert "慢了半拍" in task.prompt


@pytest.mark.parametrize("kind", [
    "generate_image", "edit_image", "generate_selfie", "generate_image_batch",
])
@pytest.mark.parametrize("status", ["succeeded", "partial", "failed", "cancelled"])
async def test_retry_source_uses_the_latest_terminal_image_task_not_the_last_success(
    plugin_module, tmp_path, kind, status,
):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), _config())
    await plugin.initialize()
    try:
        _seed(plugin, prompt="较早成功的图", finished_at=10)
        latest = _seed(plugin, kind=kind, status=status, prompt="最后结束的图", finished_at=20)
        _seed(plugin, status="running", prompt="尚未完成的图")
        _seed(plugin, user_id="qq:other", finished_at=100)
        _seed(plugin, sid="s2", finished_at=100)
        _seed(plugin, kind="generate_video", finished_at=100)
        assert plugin._retry_source(_tool_event()).task_id == latest.task_id
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("missing", ["sid", "sender"])
async def test_retry_source_without_a_session_or_sender_is_not_global(
    plugin_module, tmp_path, missing,
):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), _config())
    await plugin.initialize()
    _seed(plugin)
    captured = _stub(plugin, plugin_module)
    try:
        event = _tool_event()
        if missing == "sid":
            event.sid = ""
        else:
            event.messages[-1].sender.user_id = ""
        ack = await plugin.generate_image(event, retry_last=True, feedback="再来一张")
    finally:
        await plugin.terminate()
    payload = json.loads(ack)
    assert payload["status"] == "denied", ack
    assert "没有能重试的任务" in payload["reason"]
    assert captured == []


@pytest.mark.parametrize("entry", ["generate", "edit"])
async def test_retry_merges_each_image_parameter_and_accepts_explicit_one_and_zero(
    plugin_module, tmp_path, entry,
):
    data_dir = tmp_path / "data"
    base = _ref_file(data_dir / "input.png")
    config = _configured_provider_config(images=("p9",))
    plugin = plugin_module.AIImagePlugin(_Ctx(data_dir), config)
    await plugin.initialize()
    seeded = _seed(
        plugin, kind="edit_image" if entry == "edit" else "generate_image",
        prompt="保持海边构图",
        extra={"image_params": {
            "n": 3, "quality": "high", "complexity": "high",
            "background": "transparent", "output_format": "webp",
            "output_compression": 80, "moderation": "low",
        }},
    )
    captured = _stub(plugin, plugin_module)
    try:
        if entry == "edit":
            ack = await plugin.edit_image(
                _message_event(plugin_module, base), prompt="", retry_last=True,
                quality="medium", output_compression=0,
            )
        else:
            ack = await plugin.generate_image(
                _tool_event(), retry_last=True, quality="medium", output_compression=0,
            )
    finally:
        await plugin.terminate()
    assert json.loads(ack)["status"] == "accepted", ack
    assert captured[0].extra["retry_of"] == seeded.task_id
    assert captured[0].extra["image_params"] == {
        "quality": "medium", "complexity": "high", "background": "transparent",
        "output_format": "webp", "output_compression": 0, "moderation": "low",
    }


@pytest.mark.parametrize("overrides,expected", [
    ({}, {"quality": "high", "output_format": "gif", "frame_count": 24, "frame_duration_ms": 125}),
    ({"frame_duration_ms": 400}, {"quality": "high", "output_format": "gif", "frame_count": 24, "frame_duration_ms": 400}),
    ({"output_format": "webp"}, {"quality": "high", "output_format": "webp"}),
])
async def test_gif_retry_keeps_omitted_frame_options_and_normalizes_a_format_change(
    plugin_module, tmp_path, overrides, expected,
):
    config = _configured_provider_config(images=("p9",))
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), config)
    await plugin.initialize()
    _seed(plugin, extra={"image_params": {
        "n": 2, "quality": "high", "output_format": "gif",
        "frame_count": 24, "frame_duration_ms": 125,
    }})
    captured = _stub(plugin, plugin_module)
    try:
        ack = await plugin.generate_image(_tool_event(), retry_last=True, **overrides)
    finally:
        await plugin.terminate()
    assert json.loads(ack)["status"] == "accepted", ack
    assert captured[0].extra["image_params"] == expected


async def test_edit_retry_revalidates_inherited_formats_before_queueing(plugin_module, tmp_path):
    data_dir = tmp_path / "data"
    base = _ref_file(data_dir / "input.png")
    plugin = plugin_module.AIImagePlugin(_Ctx(data_dir), _config())
    await plugin.initialize()
    _seed(plugin, extra={"image_params": {"output_format": "gif", "frame_count": 9, "frame_duration_ms": 200}})
    captured = _stub(plugin, plugin_module)
    try:
        ack = await plugin.edit_image(_message_event(plugin_module, base), prompt="", retry_last=True)
        records = plugin._store.list_recent()
    finally:
        await plugin.terminate()
    payload = json.loads(ack)
    assert payload["status"] == "denied", ack
    assert "只支持 png、jpeg 或 webp" in payload["reason"]
    assert captured == []
    assert len(records) == 1


@pytest.mark.parametrize("selfie", [False, True])
async def test_retry_rechecks_every_inherited_person_after_permission_is_revoked(
    plugin_module, tmp_path, selfie,
):
    data_dir = tmp_path / "data"
    base = _ref_file(data_dir / "input.png")
    persona = _ref_file(data_dir / "persona.png")
    _people_entries(data_dir, ("小红", "refs/hong.png", "", ["qq:u1"]))
    plugin = _people_plugin(plugin_module, data_dir, persona=persona)
    await plugin.initialize()
    _seed(
        plugin, kind="generate_selfie" if selfie else "edit_image",
        prompt="和小红合影一张", extra={"people": ["self", "小红"]},
    )
    captured = _stub(plugin, plugin_module)
    _people_entries(data_dir, ("小红", "refs/hong.png", "", ["qq:other"]))
    try:
        event = _message_event(plugin_module, text="和小红合影一张") if selfie else _message_event(plugin_module, base, text="和小红合影一张")
        ack = await plugin.edit_image(event, prompt="", selfie=selfie, retry_last=True)
        records = plugin._store.list_recent()
    finally:
        await plugin.terminate()
    payload = json.loads(ack)
    assert payload["status"] == "denied", ack
    assert "没有使用人物「小红」的权限" in payload["reason"]
    assert captured == []
    assert len(records) == 1


async def test_retry_does_not_bypass_the_current_plugin_user_allowlist(plugin_module, tmp_path):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), _config())
    await plugin.initialize()
    _seed(plugin)
    captured = _stub(plugin, plugin_module)
    plugin.plugin_cfg["section_access"]["whitelist"] = ["u2"]
    try:
        ack = await plugin.generate_image(_tool_event(), retry_last=True)
        records = plugin._store.list_recent()
    finally:
        await plugin.terminate()
    payload = json.loads(ack)
    assert payload["status"] == "denied", ack
    assert "白名单" in payload["reason"]
    assert captured == []
    assert len(records) == 1


@pytest.mark.parametrize("entry", ["generate", "edit", "video"])
@pytest.mark.parametrize("override", ["", "p2"])
async def test_retry_refuses_a_removed_provider_unless_an_available_one_is_explicitly_selected(
    plugin_module, tmp_path, entry, override,
):
    """1.0 的重试沿用任务里冻结的模型快照：连接被删就拒，除非本轮显式点名可用连接。"""
    data_dir = tmp_path / "data"
    base = _ref_file(data_dir / "input.png")
    config = _configured_provider_config(
        **({"images": ("p9", "p2")} if entry != "video" else {"videos": ("p9", "p2")}),
    )
    config["section_features"]["video_enabled"] = True
    plugin = plugin_module.AIImagePlugin(_Ctx(data_dir), config)
    await plugin.initialize()
    plugin._submit = AsyncMock()
    try:
        # 先用真实入口建任务，让快照与真实运行同形（model_selection + 8 键 model_options）。
        if entry == "edit":
            await plugin.edit_image(_message_event(plugin_module, base), prompt="把背景改成海边")
        elif entry == "video":
            await plugin.generate_video(_tool_event(), "海边日落")
        else:
            await plugin.generate_image(_tool_event(), "海边日落")
        plugin._submit.assert_awaited_once()
        seeded = plugin._submit.await_args.args[0]
        assert seeded.provider == "p9"
        assert seeded.extra["chain_items"][0]["model_options"]
        plugin._store.set_status(seeded.task_id, "failed")
        plugin._submit.reset_mock()
        # 像页面删除连接那样，把链路里指向它的项一起摘掉。
        plugin.plugin_cfg["providers"] = [
            row for row in plugin.plugin_cfg["providers"] if row["id"] != "p9"
        ]
        for feature, items in plugin.plugin_cfg["chains"].items():
            plugin.plugin_cfg["chains"][feature] = [
                item for item in items if item["provider"] != "p9"
            ]
        if entry == "edit":
            ack = await plugin.edit_image(_message_event(plugin_module, base), prompt="", provider=override, retry_last=True)
        elif entry == "video":
            ack = await plugin.generate_video(_tool_event(), prompt="", provider=override, retry_last=True)
        else:
            ack = await plugin.generate_image(_tool_event(), provider=override, retry_last=True)
        records = plugin._store.list_recent()
    finally:
        await plugin.terminate()
    payload = json.loads(ack)
    if override:
        assert payload["status"] == "accepted", ack
        record = plugin._submit.await_args.args[0]
        assert record.provider == override
        assert record.extra["retry_of"] == seeded.task_id
        assert len(records) == 2
    else:
        assert payload["status"] == "denied", ack
        assert payload["reason"] == "上次模型任务的连接已移除"
        plugin._submit.assert_not_awaited()
        assert len(records) == 1


async def test_retry_uses_the_current_prompt_before_appending_feedback(plugin_module, tmp_path):
    config = _configured_provider_config(images=("p9",))
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), config)
    await plugin.initialize()
    _seed(plugin, prompt="旧的橘猫构图")
    captured = _stub(plugin, plugin_module)
    try:
        ack = await plugin.generate_image(
            _tool_event(), prompt="黑猫站在窗边", retry_last=True, feedback="眼睛改成绿色",
        )
    finally:
        await plugin.terminate()
    assert json.loads(ack)["status"] == "accepted", ack
    assert captured[0].prompt == "黑猫站在窗边\n这次要改的地方：眼睛改成绿色"
