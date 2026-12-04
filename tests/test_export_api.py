"""导出筛选、各响应的资源归属与失败恢复测试。"""

import asyncio
import json
import sys
import threading
import types
import zipfile
from pathlib import Path

import pytest

from core.task_store import TaskRecord, TaskStore
from test_plugin_lifecycle import _Ctx, _config, plugin_module  # noqa: F401


class _BackgroundTask:
    def __init__(self, func, *args, **kwargs):
        self.func = func
        self.args = args
        self.kwargs = kwargs

    async def __call__(self):
        self.func(*self.args, **self.kwargs)


class _FileResponse:
    def __init__(self, path, *, media_type, filename, background):
        self.path = Path(path)
        self.media_type = media_type
        self.filename = filename
        self.background = background

    async def __call__(self, scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({
            "type": "http.response.body", "body": self.path.read_bytes(),
            "more_body": False,
        })
        await self.background()


@pytest.fixture()
def response_modules(monkeypatch):
    responses = types.ModuleType("fastapi.responses")
    responses.FileResponse = _FileResponse
    fastapi = types.ModuleType("fastapi")
    fastapi.responses = responses
    background = types.ModuleType("starlette.background")
    background.BackgroundTask = _BackgroundTask
    starlette = types.ModuleType("starlette")
    starlette.background = background
    for name, module in (
        ("fastapi", fastapi),
        ("fastapi.responses", responses),
        ("starlette", starlette),
        ("starlette.background", background),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return responses


@pytest.fixture()
def api_plugin(plugin_module, tmp_path, response_modules):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    plugin._data_dir = tmp_path
    plugin._store = plugin_module.TaskStore(tmp_path)
    try:
        yield plugin
    finally:
        if plugin._store is not None:
            plugin._store.close()


def _seed(store, task_id, *, status="succeeded", created_at=1000,
          kind="generate_image", result=None):
    record = TaskRecord(
        task_id=task_id,
        kind=kind,
        prompt="requested prompt",
        status=status,
        created_at=created_at,
        finished_at=created_at + 1,
        result=json.dumps(result or {}),
    )
    store.upsert(record)
    return record


def _payloads(path):
    with zipfile.ZipFile(path) as archive:
        return {
            name: json.loads(archive.read(name))
            for name in ("tasks.json", "metadata.json")
        }


def test_exportable_query_filters_before_limit_and_counts_the_same_rows(tmp_path):
    store = TaskStore(tmp_path)
    try:
        _seed(store, "old", created_at=999)
        _seed(store, "success", created_at=1000)
        _seed(store, "partial", status="partial", created_at=1001)
        _seed(store, "failed", status="failed", created_at=1002)
        _seed(store, "queued", status="queued", created_at=1003)
        _seed(store, "video", kind="generate_video", created_at=1004)
        rows, total = store.search_tasks(
            state="exportable", kind="generate_image", created_since=1000,
            limit=1,
        )
        assert [row.task_id for row in rows] == ["partial"]
        assert total == 2
        page, page_total = store.search_tasks(
            state="exportable", kind="generate_image", created_since=1000,
            limit=1, offset=1,
        )
        assert [row.task_id for row in page] == ["success"]
        assert page_total == total
        done, _ = store.search_tasks(state="done", kind="generate_image")
        assert {row.task_id for row in done} == {"old", "success"}
    finally:
        store.close()


async def test_export_api_keeps_partial_audit_and_warns_when_truncated(
    api_plugin, plugin_module, monkeypatch,
):
    now = 1_000_000
    monkeypatch.setattr(plugin_module.time, "time", lambda: now)
    store = api_plugin._store
    _seed(store, "old", created_at=now - 86401)
    _seed(store, "success", created_at=now - 20)
    _seed(store, "failed", status="failed", created_at=now)
    _seed(
        store, "batch", status="partial", created_at=now - 10,
        kind="generate_image_batch",
        result={"items": [{
            "index": 0, "provider": "actual", "model": "m2",
            "final_prompt": "actual prompt", "effective_image_params": {"n": 1},
            "output": "4:3",
        }]},
    )
    store.seed_items("batch", [(0, "requested child")])
    store.set_item("batch", 0, "done", image_ref="img-child")
    response = await api_plugin.api_export(days=1, limit=1, images=0)
    assert isinstance(response, _FileResponse)
    assert response.media_type == "application/zip"
    payloads = _payloads(response.path)
    assert payloads["metadata.json"]["task_count"] == 1
    assert payloads["metadata.json"]["include_images"] is False
    assert payloads["metadata.json"]["image_count"] == 0
    assert any("共 2 条" in notice for notice in payloads["metadata.json"]["warnings"])
    task = payloads["tasks.json"][0]
    assert task["task_id"] == "batch"
    assert task["status"] == "partial"
    item = task["items"][0]
    assert item["state"] == "done"
    assert item["image_ref"] == "img-child"
    assert item["prompt"] == "requested child"
    assert item["provider"] == "actual"
    assert item["final_prompt"] == "actual prompt"
    assert item["effective_image_params"] == {"n": 1}
    await response.background()
    assert not response.path.exists()


async def test_concurrent_exports_clean_only_their_own_archives(api_plugin):
    _seed(api_plugin._store, "one")
    unrelated = api_plugin._export_dir() / "earlier-download.zip"
    unrelated.write_bytes(b"another response owns this file")
    first, second = await asyncio.gather(
        api_plugin.api_export(days=0, images=0),
        api_plugin.api_export(days=0, images=0),
    )
    assert first.path != second.path
    assert first.path.exists() and second.path.exists()
    await first.background()
    assert not first.path.exists()
    assert second.path.exists()
    assert unrelated.read_bytes() == b"another response owns this file"
    await second.background()
    await second.background()
    assert not second.path.exists()
    assert unrelated.exists()


async def test_response_construction_failure_removes_only_the_new_archive(
    api_plugin, response_modules, monkeypatch,
):
    _seed(api_plugin._store, "one")
    unrelated = api_plugin._export_dir() / "earlier-download.zip"
    unrelated.write_bytes(b"existing")

    class FailResponse(_FileResponse):
        def __init__(self, *args, **kwargs):
            raise RuntimeError("response constructor failed")

    monkeypatch.setattr(response_modules, "FileResponse", FailResponse)
    result = await api_plugin.api_export(days=0, images=0)
    assert result["ok"] is False
    assert "response constructor failed" in result["error"]
    assert list(api_plugin._export_dir().glob("*.zip")) == [unrelated]
    assert unrelated.read_bytes() == b"existing"


async def test_filename_collision_never_removes_an_existing_export(
    api_plugin, plugin_module, monkeypatch,
):
    _seed(api_plugin._store, "one")
    monkeypatch.setattr(plugin_module.time, "strftime", lambda *args: "fixed")
    monkeypatch.setattr(plugin_module, "uuid4", lambda: types.SimpleNamespace(hex="collision"))
    target = api_plugin._export_dir() / "aiimg-records-fixed-collision.zip"
    target.write_bytes(b"existing export")
    result = await api_plugin.api_export(days=0, images=0)
    assert result["ok"] is False
    assert target.read_bytes() == b"existing export"


@pytest.mark.parametrize(("requested", "expected"), [(10000, 2000), (-9, 1)])
async def test_export_limit_is_clamped_before_querying(
    api_plugin, monkeypatch, requested, expected,
):
    _seed(api_plugin._store, "one")
    search = api_plugin._store.search_tasks
    calls = []

    def capture(**kwargs):
        calls.append(kwargs)
        return search(**kwargs)

    monkeypatch.setattr(api_plugin._store, "search_tasks", capture)
    response = await api_plugin.api_export(days=0, limit=requested, images=0)
    assert calls == [{
        "state": "exportable", "created_since": 0,
        "limit": expected, "offset": 0,
    }]
    await response.background()


async def test_export_api_reports_no_matching_records(api_plugin):
    _seed(api_plugin._store, "failed", status="failed")
    result = await api_plugin.api_export(days=0)
    assert result == {"ok": False, "error": "这段时间没有可导出的记录"}
    assert not (api_plugin._data_dir / "exports").exists()


@pytest.mark.parametrize("outcome", ["success", "failure", "collision"])
async def test_cancelled_export_drains_its_worker_without_deleting_other_archives(
    api_plugin, plugin_module, monkeypatch, outcome,
):
    _seed(api_plugin._store, "one")
    unrelated = api_plugin._export_dir() / "earlier-download.zip"
    unrelated.write_bytes(b"another response owns this archive")
    monkeypatch.setattr(plugin_module.time, "strftime", lambda *args: "fixed")
    monkeypatch.setattr(plugin_module, "uuid4", lambda: types.SimpleNamespace(hex="owned"))
    target = api_plugin._export_dir() / "aiimg-records-fixed-owned.zip"
    if outcome == "collision":
        target.write_bytes(b"existing colliding archive")
    started = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    loop = asyncio.get_running_loop()
    export_records = plugin_module.export_mod.export_records

    def delayed_export(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        try:
            if not release.wait(timeout=5):
                raise AssertionError("export worker was not released")
            if outcome == "failure":
                raise RuntimeError("export worker failed")
            return export_records(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(plugin_module.export_mod, "export_records", delayed_export)
    operation = asyncio.create_task(api_plugin.api_export(days=0, images=0))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        operation.cancel()
        await asyncio.sleep(0)
        assert not operation.done()
        operation.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(operation, timeout=5)
        assert finished.is_set()
        if outcome == "collision":
            assert target.read_bytes() == b"existing colliding archive"
        else:
            assert not target.exists()
        assert unrelated.read_bytes() == b"another response owns this archive"
    finally:
        release.set()
        if not operation.done():
            operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
async def test_interrupted_export_response_cleans_only_its_own_archive(
    api_plugin, failure,
):
    _seed(api_plugin._store, "one")
    unrelated = api_plugin._export_dir() / "earlier-download.zip"
    unrelated.write_bytes(b"another response owns this archive")
    response = await api_plugin.api_export(days=0, images=0)
    assert response.path.exists()

    async def receive():
        return {"type": "http.disconnect"}

    async def interrupted_send(message):
        if message["type"] == "http.response.body":
            raise failure("download interrupted")

    with pytest.raises(failure):
        await response({}, receive, interrupted_send)
    assert not response.path.exists()
    assert unrelated.read_bytes() == b"another response owns this archive"

async def test_cancelled_export_waits_for_the_task_collector(api_plugin):
    _seed(api_plugin._store, "one")
    started = threading.Event()
    release = threading.Event()
    finished = []
    original = api_plugin._store.search_tasks

    def slow_search(*args, **kwargs):
        started.set()
        release.wait(5.0)
        try:
            return original(*args, **kwargs)
        finally:
            finished.append(True)

    api_plugin._store.search_tasks = slow_search
    task = asyncio.create_task(api_plugin.api_export(days=0, images=0))
    assert await asyncio.to_thread(started.wait, 5.0)
    task.cancel()
    await asyncio.sleep(0.05)
    # 收集器还在读取存储时，调用方不能提前退出。
    assert finished == []
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished == [True]
    assert api_plugin._export_tasks == set()


async def test_export_is_refused_while_the_plugin_stops(api_plugin):
    api_plugin._terminating = True
    payload = await api_plugin.api_export(days=0, images=0)
    assert payload == {"ok": False, "error": "插件正在停止，暂时不能导出"}
