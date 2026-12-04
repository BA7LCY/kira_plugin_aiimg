"""第1轮主入口执行权接线：旧快照不能提交另一个持权代次。

用真实TaskStore构造B持权，不声称允许自动接管未知running任务。
所有生成和媒体端口均为合成替身；不会访问外部服务。
"""
from __future__ import annotations

import asyncio
import copy
import sqlite3
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest

from test_plugin_lifecycle import PNG_1PX, plugin_module  # noqa: F401
from test_studio_api import _start


@pytest.fixture(autouse=True)
def no_business_http(monkeypatch):
    attempts = []

    async def refused(*args, **kwargs):
        attempts.append("business-http")
        raise AssertionError("执行权专项不得访问业务HTTP")

    monkeypatch.setattr(aiohttp.ClientSession, "_request", refused)
    yield
    assert attempts == [], "不能捕获网络护栏异常来造绿"


async def owned_record(plugin, route):
    kind = {
        "edit": "edit_image", "selfie": "generate_selfie", "image": "generate_image",
        "video": "generate_video", "batch": "generate_image_batch",
    }[route]
    ref = plugin._data_dir / "reference.png"
    ref.write_bytes(PNG_1PX)
    record = plugin._store.create(kind=kind, sid="s1", prompt="合成任务", chain=["synthetic"], size="1024x1024")
    extra = {"prompts": ["合成子项"], "mode": "text"}
    if route in ("edit", "selfie"):
        extra.update(reference_images=[str(ref)], reference_roles=["subject"], people=["小蓝"], identity_slots=[1])
    plugin._store.patch(record.task_id, extra=extra)
    record = await plugin._store.claim_record(record.task_id, "holder-a", 60)
    assert record is not None
    return record


def take_over(plugin, record, mode):
    current = plugin._store.get(record.task_id)
    current.owner = "holder-b" if mode == "owner" else record.owner
    current.attempts = record.attempts + 1
    current.extra = {"written_by": "B", "video_recovery": {"state": "B"}}
    plugin._store.upsert(current)
    return copy.deepcopy(current.extra)


def fake_ports(plugin, monkeypatch, image_effect=None, video_effect=None):
    image = SimpleNamespace(data=PNG_1PX, model="synthetic", size="1024x1024")
    video = SimpleNamespace(url="https://offline.invalid/synthetic.mp4", model="synthetic", size="1x1", duration=1)
    backend = SimpleNamespace(
        generate=AsyncMock(side_effect=image_effect, return_value=[image]),
        edit=AsyncMock(side_effect=image_effect, return_value=[image]),
        generate_video=AsyncMock(side_effect=video_effect, return_value=video),
        settings=SimpleNamespace(template_key="synthetic"),
    )
    monkeypatch.setattr(plugin._registry, "get_backend", lambda _id: backend)
    monkeypatch.setattr(plugin._registry, "get_video_backend", lambda _id: backend)
    monkeypatch.setattr(plugin._registry, "get_settings", lambda _id: SimpleNamespace(default_size="1024x1024", max_concurrent=0))
    path = plugin._data_dir / "synthetic-output.png"
    path.write_bytes(PNG_1PX)
    save = AsyncMock(return_value=path)
    registered = AsyncMock()

    async def register(path, **kwargs):
        kwargs["on_registered"]()
        await registered(path)
        return path

    monkeypatch.setattr(plugin._gallery, "save_image", save)
    monkeypatch.setattr(plugin._gallery, "register_video", register)
    download = AsyncMock(return_value=path)
    monkeypatch.setattr(plugin, "_download_video", download)
    memory = Mock(return_value=["img:synthetic"])
    monkeypatch.setattr(plugin, "_remember_media", memory)
    return backend, save, registered, download, memory


async def run_route(plugin, route, record):
    method = {
        "edit": plugin._run_edit_image, "selfie": plugin._run_selfie,
        "image": plugin._run_generate, "video": plugin._run_video,
        "batch": plugin._run_batch,
    }[route]
    return await method(record)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["edit", "selfie", "image", "video", "batch"])
@pytest.mark.parametrize("mode", ["owner", "attempts"])
async def test_stale_runner_is_stopped_before_entry_side_effects(plugin_module, tmp_path, monkeypatch, route, mode):
    plugin = await _start(plugin_module, tmp_path)
    try:
        record = await owned_record(plugin, route)
        before = take_over(plugin, record, mode)
        backend, save, registered, download, memory = fake_ports(plugin, monkeypatch)
        items = plugin._store.list_items(record.task_id)
        with pytest.raises(__import__("asyncio").CancelledError):
            await run_route(plugin, route, record)
        assert plugin._store.get(record.task_id).extra == before
        assert plugin._store.list_items(record.task_id) == items
        backend.generate.assert_not_awaited()
        backend.edit.assert_not_awaited()
        backend.generate_video.assert_not_awaited()
        save.assert_not_awaited()
        registered.assert_not_awaited()
        download.assert_not_awaited()
        memory.assert_not_called()
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["image", "video", "batch"])
@pytest.mark.parametrize("mode", ["owner", "attempts"])
async def test_side_effects_stop_when_result_arrives_after_handoff(plugin_module, tmp_path, monkeypatch, route, mode):
    plugin = await _start(plugin_module, tmp_path)
    try:
        record = await owned_record(plugin, route)
        observed = {}

        async def image_effect(*args, **kwargs):
            observed["extra"] = take_over(plugin, record, mode)
            return [SimpleNamespace(data=PNG_1PX, model="synthetic", size="1024x1024")]

        async def video_effect(*args, **kwargs):
            observed["extra"] = take_over(plugin, record, mode)
            return SimpleNamespace(url="https://offline.invalid/synthetic.mp4", model="synthetic", size="1x1", duration=1)

        backend, save, registered, download, memory = fake_ports(plugin, monkeypatch, image_effect, video_effect)
        with pytest.raises(__import__("asyncio").CancelledError):
            await run_route(plugin, route, record)
        assert plugin._store.get(record.task_id).extra == observed["extra"]
        assert backend.generate.await_count + backend.generate_video.await_count == 1
        save.assert_not_awaited()
        registered.assert_not_awaited()
        download.assert_not_awaited()
        memory.assert_not_called()
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["image", "video"])
async def test_captured_fence_is_not_replaced_by_mutated_record(plugin_module, tmp_path, monkeypatch, route):
    plugin = await _start(plugin_module, tmp_path)
    try:
        record = await owned_record(plugin, route)
        observed = {}

        async def image_effect(*args, **kwargs):
            observed["extra"] = take_over(plugin, record, "owner")
            record.owner = "holder-b"
            record.attempts += 1
            return [SimpleNamespace(data=PNG_1PX, model="synthetic", size="1024x1024")]

        async def video_effect(*args, **kwargs):
            observed["extra"] = take_over(plugin, record, "owner")
            record.owner = "holder-b"
            record.attempts += 1
            return SimpleNamespace(url="https://offline.invalid/synthetic.mp4", model="synthetic", size="1x1", duration=1)

        backend, save, registered, download, memory = fake_ports(plugin, monkeypatch, image_effect, video_effect)
        with pytest.raises(__import__("asyncio").CancelledError):
            await run_route(plugin, route, record)
        assert plugin._store.get(record.task_id).extra == observed["extra"]
        save.assert_not_awaited()
        download.assert_not_awaited()
        memory.assert_not_called()
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["edit", "selfie", "image", "video"])
async def test_successful_owner_writes_with_its_actual_fence(plugin_module, tmp_path, monkeypatch, route):
    plugin = await _start(plugin_module, tmp_path)
    try:
        record = await owned_record(plugin, route)
        backend, save, registered, download, memory = fake_ports(plugin, monkeypatch)
        patch = Mock(wraps=plugin._store.patch)
        audit = Mock(wraps=plugin._store.set_audit)
        monkeypatch.setattr(plugin._store, "patch", patch)
        monkeypatch.setattr(plugin._store, "set_audit", audit)
        result = await run_route(plugin, route, record)
        assert result["media"]
        calls = audit.call_args_list if route == "image" else patch.call_args_list
        assert calls, "必须实际写回，不能用完全跳过写库过测试"
        for call in calls:
            assert call.kwargs.get("expected_owner") == "holder-a"
            assert call.kwargs.get("expected_attempts") == record.attempts
    finally:
        await plugin.terminate()

@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["expired", "db-error"])
async def test_batch_slot_loss_does_not_write_late_cancel_items(plugin_module, tmp_path, monkeypatch, failure):
    """真正等待连接名额后失权，不允许取消收尾再写条目。"""
    plugin = await _start(plugin_module, tmp_path)
    original_get = plugin._store.get
    task = None
    try:
        record = await owned_record(plugin, "batch")
        backend, save, registered, download, memory = fake_ports(plugin, monkeypatch)
        monkeypatch.setattr(plugin._registry, "get_settings", lambda _id: SimpleNamespace(default_size="1024x1024", max_concurrent=1))
        original_slot = plugin._provider_slot
        entered = asyncio.Event()

        @asynccontextmanager
        async def observed_slot(provider_id):
            entered.set()
            async with original_slot(provider_id):
                yield

        monkeypatch.setattr(plugin, "_provider_slot", observed_slot)
        async with original_slot("synthetic"):
            task = asyncio.create_task(plugin._run_batch(record))
            await asyncio.wait_for(entered.wait(), timeout=5)
            before = copy.deepcopy(plugin._store.list_items(record.task_id))
            assert before and before[0]["state"] == "running"
            if failure == "expired":
                current = original_get(record.task_id)
                current.lease_until = int(time.time()) - 1
                plugin._store.upsert(current)
            else:
                def broken_get(_task_id):
                    raise sqlite3.OperationalError("synthetic execution read failure")
                monkeypatch.setattr(plugin._store, "get", broken_get)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        monkeypatch.setattr(plugin._store, "get", original_get)
        assert plugin._store.list_items(record.task_id) == before
        backend.generate.assert_not_awaited()
        backend.edit.assert_not_awaited()
        backend.generate_video.assert_not_awaited()
        save.assert_not_awaited()
        registered.assert_not_awaited()
        download.assert_not_awaited()
        memory.assert_not_called()
    finally:
        monkeypatch.setattr(plugin._store, "get", original_get)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await plugin.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["expired", "db-error"])
async def test_batch_upstream_failure_after_loss_leaves_items_unchanged(plugin_module, tmp_path, monkeypatch, failure):
    """上游普通异常也不能绕过失权后的条目写回保护。"""
    plugin = await _start(plugin_module, tmp_path)
    original_get = plugin._store.get
    observed = {}
    try:
        record = await owned_record(plugin, "batch")
        async def upstream_failure(*args, **kwargs):
            observed["before"] = copy.deepcopy(plugin._store.list_items(record.task_id))
            if failure == "expired":
                current = original_get(record.task_id)
                current.lease_until = int(time.time()) - 1
                plugin._store.upsert(current)
            else:
                def broken_get(_task_id):
                    raise sqlite3.OperationalError("synthetic execution read failure")
                monkeypatch.setattr(plugin._store, "get", broken_get)
            raise RuntimeError("synthetic-after-loss")
        backend, save, registered, download, memory = fake_ports(plugin, monkeypatch, upstream_failure)
        with pytest.raises(asyncio.CancelledError):
            await plugin._run_batch(record)
        monkeypatch.setattr(plugin._store, "get", original_get)
        assert observed["before"] and observed["before"][0]["state"] == "running"
        assert plugin._store.list_items(record.task_id) == observed["before"]
        assert backend.generate.await_count == 1
        backend.edit.assert_not_awaited()
        backend.generate_video.assert_not_awaited()
        save.assert_not_awaited()
        registered.assert_not_awaited()
        download.assert_not_awaited()
        memory.assert_not_called()
    finally:
        monkeypatch.setattr(plugin._store, "get", original_get)
        await plugin.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize("fenced", [True, False])
async def test_batch_current_owner_failure_can_still_update_items(plugin_module, tmp_path, monkeypatch, fenced):
    """正常持权与旧无token接口仍能记录明确子项失败。"""
    plugin = await _start(plugin_module, tmp_path)
    try:
        record = await owned_record(plugin, "batch")
        if not fenced:
            record.owner = ""
            record.lease_until = 0
            plugin._store.upsert(record)
        backend, save, registered, download, memory = fake_ports(plugin, monkeypatch, lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("synthetic-normal-failure")))
        with pytest.raises(RuntimeError, match="synthetic-normal-failure"):
            await plugin._run_batch(record)
        items = plugin._store.list_items(record.task_id)
        assert len(items) == 1 and items[0]["state"] == "failed"
        assert "synthetic-normal-failure" in items[0]["error"]
        assert backend.generate.await_count == 1
        save.assert_not_awaited()
        memory.assert_not_called()
    finally:
        await plugin.terminate()
