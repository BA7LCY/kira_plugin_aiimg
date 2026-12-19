"""第1轮主入口修复：先证明缺陷，再验证最小补丁。

只用合成配置、图片和受控协程；不访问实际服务商，不代替宿主鉴权验收。
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest
from PIL import Image as PillowImage

from test_plugin_lifecycle import (  # noqa: F401
    PNG_1PX,
    _Ctx,
    _config,
    _configured_provider_config,
    _tool_event,
    plugin_module,
)
from test_studio_api import _start


@pytest.fixture(autouse=True)
def no_real_http(monkeypatch):
    async def refused(*args, **kwargs):
        raise AssertionError("主入口专项不得访问真实HTTP")

    monkeypatch.setattr(aiohttp.ClientSession, "_request", refused)


def _png(color):
    stream = io.BytesIO()
    PillowImage.new("RGB", (16, 16), color).save(stream, "PNG")
    return stream.getvalue()


async def test_batch_store_error_cancels_and_joins_every_child(plugin_module, tmp_path):
    """首项写库错误不能让父批次结束后其余子项继续生成。"""
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    release = asyncio.Event()
    started = []
    finished = []

    class Store:
        def seed_items(self, task_id, plans):
            self.items = [{"index": index, "state": "queued"} for index, _ in plans]

        def set_item(self, task_id, index, state, **kwargs):
            if index == 0:
                raise OSError("合成批条目写库故障")
            self.items[index]["state"] = state

        def list_items(self, task_id):
            return list(self.items)

    plugin._store = Store()
    plugin.plugin_cfg["section_queue"]["batch_concurrency"] = 1

    async def generate(record, **kwargs):
        started.append(record.task_id)
        try:
            await release.wait()
            return {"media": [record.task_id + ".png"]}
        finally:
            finished.append(record.task_id)

    plugin._run_image_chain = generate
    record = plugin_module.TaskRecord(
        task_id="batch", kind="generate_image_batch", sid="synthetic-session",
        prompt="合成批次", extra={"prompts": ["第一张", "第二张", "第三张"]},
    )
    parent = asyncio.create_task(plugin._run_batch(record))
    try:
        with pytest.raises(OSError, match="合成批条目"):
            await parent
        assert started == ["batch-1"]
        assert finished == ["batch-1"], "父执行权释放前必须等待已开跑子项退出"
        children = [
            task for task in asyncio.all_tasks()
            if not task.done()
            and getattr(task.get_coro(), "__qualname__", "").endswith("_run_batch.<locals>.one")
        ]
        assert children == [], "包括等待semaphore的子项都必须结束"
        release.set()
        await asyncio.sleep(0)
        assert started == ["batch-1"], "不能在父批次失败后新开第三项生成"
    finally:
        release.set()
        pending = [
            task for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
            and getattr(task.get_coro(), "__qualname__", "").endswith("_run_batch.<locals>.one")
        ]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


@pytest.mark.parametrize("route", ["image", "batch"])
async def test_cancelled_submission_releases_only_its_dedup_slot(
    route, plugin_module, tmp_path, monkeypatch,
):
    plugin = await _start(plugin_module, tmp_path, source=_configured_provider_config())
    calls = []

    async def submit(record, runner, **kwargs):
        calls.append(record.task_id)
        if len(calls) == 1:
            plugin._store.cancel(record.task_id)
            raise asyncio.CancelledError()
        return record.task_id

    monkeypatch.setattr(plugin, "_submit", submit)
    event = _tool_event()

    async def invoke():
        if route == "image":
            return await plugin._queue_image_task(event, "generate_image", prompt="同输入取消后重试")
        return await plugin._queue_batch_task(event, prompts=["同输入取消后重试"])

    try:
        assert plugin._debounce.enabled
        with pytest.raises(asyncio.CancelledError):
            await invoke()
        result = await invoke()
        assert len(calls) == 2, "取消的预占不能让后续请求假装复用成功"
        assert calls[0] != calls[1]
        assert calls[1] in result
        assert plugin._store.get(calls[0]).status == "cancelled"
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("state", ["cancelled"])
def test_duplicate_lookup_does_not_reuse_unusable_terminal_tasks(
    state, plugin_module, tmp_path, monkeypatch,
):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    plugin._debounce = SimpleNamespace(enabled=True, duplicate_of=lambda key: "old", forget=Mock())
    record = plugin_module.TaskRecord(task_id="old", kind="generate_image", sid="s1", status=state)
    plugin._store = SimpleNamespace(get=lambda task_id: record)
    monkeypatch.setattr(plugin, "_dedup_key", lambda *args, **kwargs: "same-key")
    assert plugin._duplicate_task(_tool_event(), "generate_image", "猫", {}) == ""
    plugin._debounce.forget.assert_called_once_with("same-key", expected_task_id="old")


@pytest.mark.parametrize("state", ["failed", "interrupted", "cancelled"])
def test_known_failed_or_started_cancelled_duplicate_is_declined_without_regeneration(
    state, plugin_module, tmp_path, monkeypatch,
):
    """安全正向：不能为修复假接单，反过来抹掉已执行/未知任务的短窗保护。"""
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    record = plugin_module.TaskRecord(task_id="old", kind="generate_image", sid="s1", prompt="猫", status=state, started_at=1)
    plugin._debounce = SimpleNamespace(enabled=True, duplicate_of=lambda key: "old", forget=Mock())
    plugin._store = SimpleNamespace(get=lambda task_id: record)
    monkeypatch.setattr(plugin, "_dedup_key", lambda *args, **kwargs: "same-key")
    assert plugin._duplicate_task(_tool_event(), "generate_image", "猫", {}) == "old"
    reply = json.loads(plugin._duplicate_ack("old", "已加入生图队列", _tool_event()))
    assert reply["status"] == "declined"
    assert reply["state"] == state
    assert reply["task_id"] == "old"
    plugin._debounce.forget.assert_not_called()


@pytest.mark.parametrize("state", ["queued", "succeeded"])
def test_duplicate_lookup_keeps_valid_or_successful_tasks(
    state, plugin_module, tmp_path, monkeypatch,
):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    plugin._debounce = SimpleNamespace(enabled=True, duplicate_of=lambda key: "old", forget=Mock())
    record = plugin_module.TaskRecord(task_id="old", kind="generate_image", sid="s1", status=state)
    plugin._store = SimpleNamespace(get=lambda task_id: record)
    monkeypatch.setattr(plugin, "_dedup_key", lambda *args, **kwargs: "same-key")
    assert plugin._duplicate_task(_tool_event(), "generate_image", "猫", {}) == "old"
    plugin._debounce.forget.assert_not_called()


@pytest.mark.parametrize("current", ["old", "new"])
def test_late_submission_rollback_does_not_forget_a_newer_slot(
    current, plugin_module, tmp_path, monkeypatch,
):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    plugin._debounce = plugin_module.Debouncer(3)
    plugin._debounce.remember("same-key", current)
    monkeypatch.setattr(plugin, "_dedup_key", lambda *args, **kwargs: "same-key")
    plugin._forget_task(_tool_event(), "generate_image", "猫", {}, expected_task_id="old")
    assert plugin._debounce.duplicate_of("same-key") == ("" if current == "old" else "new")


@pytest.mark.parametrize("use_image", [None, False, True])
async def test_studio_text_save_keeps_picture_and_explicit_switch(
    use_image, plugin_module, tmp_path,
):
    plugin = await _start(plugin_module, tmp_path)
    try:
        saved = await plugin.api_studio_save({"name": "合成场景", "category": "scene", "prompt": "原文"})
        item_id = saved["item"]["id"]
        stored = await plugin.api_studio_image({
            "id": item_id, "data_url": "data:image/png;base64," + base64.b64encode(PNG_1PX).decode("ascii"),
        })
        original = stored["item"]["image"]
        original_path = plugin._data_dir / original
        assert original_path.exists()
        item = {"id": item_id, "name": "合成场景", "category": "scene", "prompt": "只改文字"}
        if use_image is not None:
            item["use_image"] = use_image
        changed = await plugin.api_studio_save({"item": item})
        assert changed["ok"] is True
        assert changed["item"]["image"] == original, "省略image只能保留，不能当作清除"
        assert changed["item"]["use_image"] is (True if use_image is None else use_image)
        assert original_path.exists(), "只改文字或开关不能删除已存配图"
    finally:
        await plugin.terminate()


async def test_studio_explicit_empty_image_still_clears_the_picture(plugin_module, tmp_path):
    plugin = await _start(plugin_module, tmp_path)
    try:
        saved = await plugin.api_studio_save({"name": "明确摘图", "prompt": "原文"})
        item_id = saved["item"]["id"]
        await plugin.api_studio_image({
            "id": item_id, "data_url": "data:image/png;base64," + base64.b64encode(PNG_1PX).decode("ascii"),
        })
        changed = await plugin.api_studio_save({
            "item": {"id": item_id, "name": "明确摘图", "prompt": "原文", "image": "", "use_image": False},
        })
        assert changed["ok"] is True
        assert changed["item"]["image"] == ""
        assert changed["item"]["use_image"] is False
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("names", [("face.png", "face.png"), ("a" * 24 + "-one.png", "a" * 24 + "-two.png")])
async def test_reference_upload_same_second_never_overwrites_bound_identity(
    names, plugin_module, tmp_path, monkeypatch,
):
    plugin = await _start(plugin_module, tmp_path)
    monkeypatch.setattr(plugin_module.time, "time", lambda: 1_700_000_000.0)
    first_data, second_data = _png((1, 2, 3)), _png((4, 5, 6))
    try:
        first = await plugin.api_files_upload({
            "name": names[0], "data_url": "data:image/png;base64," + base64.b64encode(first_data).decode("ascii"),
        })
        assert first["ok"] is True
        old_file = plugin_module.refs_mod.list_entries(plugin._data_dir)[0]["file"]
        entries = plugin_module.refs_mod.list_entries(plugin._data_dir)
        bound = next(entry for entry in entries if entry["file"] == old_file)
        bound.update(name="合成人物甲", user_id="qq:fixture-user-a", allowed_senders=["qq:fixture-user-b"])
        plugin_module.refs_mod.save_entries(plugin._data_dir, entries)
        old_identity = next(entry for entry in plugin_module.refs_mod.list_entries(plugin._data_dir) if entry["file"] == old_file)
        assert old_identity["user_id"] and old_identity["allowed_senders"]
        second = await plugin.api_files_upload({
            "name": names[1], "data_url": "data:image/png;base64," + base64.b64encode(second_data).decode("ascii"),
        })
        assert second["ok"] is True
        assert len(second["files"]) == 2
        assert (plugin._data_dir / old_file).read_bytes() == first_data
        current = next(entry for entry in plugin_module.refs_mod.list_entries(plugin._data_dir) if entry["file"] == old_file)
        assert current == old_identity, "后一次上传不能偷偷给已绑定人物换脸或许可名单"
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("style_exists", [True, False])
async def test_multi_person_selfie_forwards_remapped_identity_and_people_slots(
    style_exists, plugin_module, tmp_path, monkeypatch,
):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    paths = [tmp_path / name for name in ("style.png", "self.png", "red-one.png", "red-two.png")]
    for index, path in enumerate(paths):
        if index or style_exists:
            path.write_bytes(PNG_1PX)
    people = [["self", "机器人", [2]], ["me", "小红", [3, 4]]]
    record = plugin_module.TaskRecord(
        task_id="selfie", kind="generate_selfie", sid="synthetic-session", prompt="我和你合影，我穿红衣",
        extra={"reference_images": [str(path) for path in paths], "reference_roles": ["style", "persona", "subject", "subject"],
               "people": ["self", "me"], "identity_slots": [2, 3, 4], "people_slots": people},
    )
    plugin._store = SimpleNamespace(patch=lambda *args, **kwargs: None)
    captured = {}
    original = plugin._reference_prompt

    def reference_prompt(prompt, roles, **kwargs):
        captured.update(kwargs)
        return original(prompt, roles, **kwargs)

    monkeypatch.setattr(plugin, "_reference_prompt", reference_prompt)
    monkeypatch.setattr(plugin, "_run_image_chain", AsyncMock(return_value={"media": []}))
    await plugin._run_selfie(record)
    shift = 0 if style_exists else 1
    assert captured.get("identity_slots") == [2 - shift, 3 - shift, 4 - shift]
    assert captured.get("people_slots") == [["self", "机器人", [2 - shift]], ["me", "小红", [3 - shift, 4 - shift]]]
    assert "小红" in record.extra["final_prompt"], "me必须沿人物槽位解析出实际标签"


@pytest.mark.parametrize("invalid", [{"size": "obviously-invalid"}, {"aspect_ratio": "not-a-ratio"}, {"resolution": "not-a-resolution"}])
async def test_batch_bad_local_spec_does_not_call_the_planning_llm(
    invalid, plugin_module, tmp_path, monkeypatch,
):
    plugin = await _start(plugin_module, tmp_path, source=_configured_provider_config())
    plan = AsyncMock(return_value=([{"prompt": "一"}, {"prompt": "二"}], ""))
    monkeypatch.setattr(plugin, "_plan_batch", plan)
    try:
        await plugin._queue_batch_task(_tool_event(), brief="需要规划的合成故事", count=2, **invalid)
        plan.assert_not_awaited()
        assert plugin._store.list_active() == []
    finally:
        await plugin.terminate()


def test_missing_task_evidence_keeps_the_dedup_guard_and_declines(
    plugin_module, tmp_path, monkeypatch,
):
    """没有持久证据不能证明未计费；保留短窗，既不新生成也不假接单。"""
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    plugin._debounce = SimpleNamespace(enabled=True, duplicate_of=lambda key: "lost", forget=Mock())
    plugin._store = SimpleNamespace(get=lambda task_id: None)
    monkeypatch.setattr(plugin, "_dedup_key", lambda *args, **kwargs: "same-key")
    assert plugin._duplicate_task(_tool_event(), "generate_image", "猫", {}) == "lost"
    reply = json.loads(plugin._duplicate_ack("lost", "已加入队列", _tool_event()))
    assert reply["status"] == "declined"
    assert reply["state"] == "missing"
    plugin._debounce.forget.assert_not_called()


@pytest.mark.parametrize("missing", [True, False])
def test_rollback_preserves_missing_or_started_task_guard(
    missing, plugin_module, tmp_path, monkeypatch,
):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    plugin._debounce = plugin_module.Debouncer(3)
    plugin._debounce.remember("same-key", "old")
    record = None if missing else plugin_module.TaskRecord(
        task_id="old", kind="generate_image", sid="s1", status="cancelled", started_at=1,
    )
    plugin._store = SimpleNamespace(get=lambda task_id: record)
    monkeypatch.setattr(plugin, "_dedup_key", lambda *args, **kwargs: "same-key")
    plugin._forget_task(_tool_event(), "generate_image", "猫", {}, expected_task_id="old")
    assert plugin._debounce.duplicate_of("same-key") == "old"


def test_unfinished_duplicate_is_reused_beyond_the_short_window(plugin_module, tmp_path, monkeypatch):
    """短窗口过了、但上一次同一句还在排队或正在画：沿用那个任务，不建第二个。"""
    now = [0.0]
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    plugin._debounce = plugin_module.Debouncer(3, clock=lambda: now[0])
    plugin._debounce.remember("same-key", "old")
    record = plugin_module.TaskRecord(
        task_id="old", kind="generate_selfie", sid="s1", status="running", started_at=1,
    )
    plugin._store = SimpleNamespace(get=lambda task_id: record)
    monkeypatch.setattr(plugin, "_dedup_key", lambda *args, **kwargs: "same-key")
    now[0] = 120.0
    assert plugin._duplicate_task(_tool_event(), "generate_selfie", "自拍一张", {}) == "old"
    reply = json.loads(plugin._duplicate_ack("old", "已加入队列", _tool_event()))
    assert reply["status"] == "accepted"
    assert reply["state"] == "reused"
    assert "没有新建任务" in reply["next_step"]


def test_finished_duplicate_allows_a_new_task(plugin_module, tmp_path, monkeypatch):
    """上一次同一句已经结束：允许再画一次，不当成重复。"""
    now = [0.0]
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    plugin._debounce = plugin_module.Debouncer(3, clock=lambda: now[0])
    plugin._debounce.remember("same-key", "old")
    record = plugin_module.TaskRecord(
        task_id="old", kind="generate_image", sid="s1", status="succeeded", started_at=1,
    )
    plugin._store = SimpleNamespace(get=lambda task_id: record)
    monkeypatch.setattr(plugin, "_dedup_key", lambda *args, **kwargs: "same-key")
    now[0] = 120.0
    assert plugin._duplicate_task(_tool_event(), "generate_image", "猫", {}) == ""


def test_ack_tells_the_model_to_wait_instead_of_resubmitting(plugin_module, tmp_path):
    """The accepted ack stops resubmission and asks for one in-persona reply."""
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    record = plugin_module.TaskRecord(task_id="t1", kind="generate_image", sid="s1", status="queued")
    payload = json.loads(plugin._ack_text(record, "已加入生图队列"))
    assert payload["status"] == "accepted"
    assert payload["task_id"] == "t1"
    assert "任务已受理" in payload["next_step"]
    assert "无需重复提交" in payload["next_step"]
    assert "只输出一个 <msg>" in payload["next_step"]


def _model_tool_boundary_plugin(plugin_module, tmp_path, monkeypatch, *, secret="SYNTHETIC_OTHER_CREDENTIAL"):
    config = _config()
    config["providers"] = [
        {"id": "p1", "template_key": "openai_images", "model": "safe-image-model",
         "api_keys": ["SYNTHETIC_OWNER_CREDENTIAL"], "base_url": "https://fixture.invalid/v1"},
        {"id": "p2", "template_key": "openai_images", "model": "other-safe-model",
         "api_keys": [secret], "base_url": "https://other-fixture.invalid/v1"},
    ]
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), config)
    settings = SimpleNamespace(
        template_key="openai_images", model="safe-image-model", edit_model="", default_size="1024x1024",
        api_keys=["SYNTHETIC_OWNER_CREDENTIAL"], extra_body={}, tams={},
    )
    plugin._ready = True
    plugin._registry = SimpleNamespace(get_settings=lambda provider_id: settings if provider_id == "p1" else None)
    monkeypatch.setattr(plugin, "_provider_config", lambda: config)
    monkeypatch.setattr(plugin, "_current_credential_config", lambda: config)
    monkeypatch.setattr(plugin, "_target_usable", lambda *args, **kwargs: False)
    # 只替换目录依赖，Root追加和最终响应仍走真实主入口。
    inventory = {"groups": {}, "targets": [], "defaults": {}}
    monkeypatch.setattr(plugin, "_model_metadata", lambda source: {"model_catalog": inventory})
    return plugin, config, settings, inventory


@pytest.mark.parametrize("surface", ["model", "video_model", "numeric_video_model"])
async def test_model_tool_blocks_runtime_root_credentials_even_when_unavailable(
    surface, plugin_module, tmp_path, monkeypatch,
):
    secret = "7" if surface == "numeric_video_model" else "SYNTHETIC_OTHER_CREDENTIAL"
    plugin, config, settings, _ = _model_tool_boundary_plugin(
        plugin_module, tmp_path, monkeypatch, secret=secret,
    )
    feature = "generate_image"
    if surface == "model":
        settings.model = "  " + secret + "  "
    else:
        settings.template_key = config["providers"][0]["template_key"] = "tensorart_tams"
        settings.model = config["providers"][0]["model"] = "11"
        feature = "generate_video"
        if surface == "video_model":
            settings.tams = {"video_model": secret}
        else:
            settings.tams = {"video": {"sdModel": "0" * 40 + secret}}
    payload = await plugin.list_image_models(_tool_event(), feature=feature)
    reply = json.loads(payload)
    assert secret not in payload, "包括不可用Root和整数投影在内，都不能回传其它连接凭据"
    assert not any(row["provider"] == "p1" and row["id"] == plugin_module.models_mod.ROOT_MODEL_REF
                   for row in reply.get("items", []))


async def test_model_tool_rechecks_the_final_payload_in_the_full_credential_scope(
    plugin_module, tmp_path, monkeypatch,
):
    secret = "SYNTHETIC_OTHER_CREDENTIAL"
    plugin, _, _, inventory = _model_tool_boundary_plugin(plugin_module, tmp_path, monkeypatch)
    inventory["targets"].append({"provider": "p1", "id": "named", "name": "安全显示名",
                                 "model": secret, "features": ["generate_image"], "available": False})
    payload = await plugin.list_image_models(_tool_event())
    reply = json.loads(payload)
    assert reply["ok"] is False
    assert secret not in payload


async def test_model_tool_fails_closed_when_the_current_credential_scope_is_unreadable(
    plugin_module, tmp_path, monkeypatch,
):
    plugin, _, _, _ = _model_tool_boundary_plugin(plugin_module, tmp_path, monkeypatch)

    def unreadable():
        raise ValueError("SYNTHETIC_PRIVATE_DIAGNOSTIC")

    monkeypatch.setattr(plugin, "_current_credential_config", unreadable)
    payload = await plugin.list_image_models(_tool_event())
    assert json.loads(payload)["ok"] is False
    assert "SYNTHETIC_PRIVATE_DIAGNOSTIC" not in payload


def _import_media(plugin_module, data, reader=None):
    return plugin_module.studio_mod.LazyMedia({"images/incoming.png": len(data)}, reader or (lambda name: data))


async def test_studio_import_compare_and_swap_preserves_a_concurrent_api_edit(
    plugin_module, tmp_path, monkeypatch,
):
    plugin = await _start(plugin_module, tmp_path)
    entered, release = threading.Event(), threading.Event()
    pending = None
    try:
        saved = await plugin.api_studio_save({"name": "并发场景", "category": "scene", "prompt": "原文"})
        item_id = saved["item"]["id"]
        stored = await plugin.api_studio_image({"id": item_id, "data_url": "data:image/png;base64," + base64.b64encode(PNG_1PX).decode("ascii")})
        old_rel = stored["item"]["image"]
        old_path = plugin._data_dir / old_rel
        library = plugin._studio
        neighbor = library.image_dir / "not-owned-by-this-import.png"
        neighbor.write_bytes(_png((8, 9, 10)))
        before_files = set(library.image_dir.iterdir())
        data = _png((12, 13, 14))

        def read(name):
            entered.set()
            if not release.wait(5):
                raise AssertionError("合成导入门控未释放")
            return data

        images = _import_media(plugin_module, data, read)
        document = {"fragments": [{"name": "并发场景", "category": "scene", "prompt": "旧导入A",
                                    "image": "images/incoming.png", "use_image": True}]}
        monkeypatch.setattr(plugin, "_read_studio_archive", lambda blob: (document, images))
        pending = asyncio.create_task(plugin.api_studio_import({"archive": "合成包", "apply": True, "overwrite": True}))
        assert await asyncio.to_thread(entered.wait, 3)
        changed = await plugin.api_studio_save({"item": {"id": item_id, "name": "并发场景", "category": "scene", "prompt": "用户成功编辑B"}})
        assert changed["ok"] is True
        release.set()
        outcome = await asyncio.wait_for(pending, 5)
        assert outcome["ok"] is False
        assert "重新预览" in outcome["error"]
        current = next(row for row in (await plugin.api_studio())["items"] if row["id"] == item_id)
        assert current["prompt"] == "用户成功编辑B"
        assert current["image"] == old_rel
        assert old_path.read_bytes() == PNG_1PX
        assert neighbor.is_file(), "冲突回收不能prune其它批次或尚未绑定的文件"
        assert set(library.image_dir.iterdir()) == before_files, "只回收本批新写的唯一图片"
    finally:
        release.set()
        if pending is not None and not pending.done():
            await asyncio.gather(pending, return_exceptions=True)
        await plugin.terminate()


async def test_studio_import_failed_commit_only_cleans_its_own_images(
    plugin_module, tmp_path, monkeypatch,
):
    plugin = await _start(plugin_module, tmp_path)
    try:
        await plugin.api_studio_save({"name": "已有场景", "prompt": "已有文本"})
        library = plugin._studio
        library.image_dir.mkdir(parents=True, exist_ok=True)
        neighbor = library.image_dir / "other-batch.png"
        neighbor.write_bytes(PNG_1PX)
        before_files = set(library.image_dir.iterdir())
        images = _import_media(plugin_module, _png((4, 5, 6)))
        document = {"fragments": [{"name": "新场景", "prompt": "新文本", "image": "images/incoming.png", "use_image": True}]}
        monkeypatch.setattr(plugin, "_read_studio_archive", lambda blob: (document, images))

        def refused(items, **kwargs):
            raise OSError("合成库提交故障")

        monkeypatch.setattr(library, "replace_all", refused)
        outcome = await plugin.api_studio_import({"archive": "合成包", "apply": True})
        assert outcome["ok"] is False
        assert neighbor.is_file()
        assert set(library.image_dir.iterdir()) == before_files
        assert [row["name"] for row in (await plugin.api_studio())["items"]] == ["已有场景"]
    finally:
        await plugin.terminate()


async def test_studio_import_same_revision_still_commits_and_keeps_the_old_picture(
    plugin_module, tmp_path,
):
    plugin = await _start(plugin_module, tmp_path)
    try:
        saved = await plugin.api_studio_save({"name": "同版本覆盖", "prompt": "旧文本"})
        item_id = saved["item"]["id"]
        stored = await plugin.api_studio_image({"id": item_id, "data_url": "data:image/png;base64," + base64.b64encode(PNG_1PX).decode("ascii")})
        old_rel = stored["item"]["image"]
        outcome = await plugin.api_studio_import({"text": json.dumps({"fragments": [{"name": "同版本覆盖", "prompt": "新文本"}]}), "apply": True, "overwrite": True})
        assert outcome["ok"] is True
        assert outcome["imported"] == 1
        current = next(row for row in outcome["items"] if row["id"] == item_id)
        assert current["prompt"] == "新文本"
        assert current["image"] == old_rel
        assert (plugin._data_dir / old_rel).is_file()
    finally:
        await plugin.terminate()
