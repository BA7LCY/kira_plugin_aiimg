"""只用合成目录验证主入口优化的响应、线程及停机边界。"""

import asyncio
import base64
import json
import sys
import threading
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import pytest

from test_plugin_lifecycle import PNG_1PX, _Ctx, _Registry, _config, _ready_plugin, plugin_module

pytestmark = pytest.mark.asyncio


async def _read_export_bytes(response):
    """读取导出响应并确认归档在传输后回收。

    starlette 1.10 起，ASGI 2.0 的 FileResponse 会并发等 http.disconnect；
    假作用域若一上来就回 disconnect，会在发出正文前取消传输。这里按 ASGI
    2.4 声明作用域，让 FileResponse 依次发完正文，再检查归档已删除。
    本用例只关心导出占用与删除互斥，不验证宿主传输层语义。
    """
    target = Path(response.path)
    assert target.is_file() and not hasattr(response, "body")
    chunks = []

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            chunks.append(message["body"])

    scope = {"type": "http", "method": "GET", "headers": [], "asgi": {"spec_version": "2.4"}}
    await response(scope, receive, send)
    assert not target.exists()
    return b"".join(chunks)


async def test_task_list_reads_one_batch_on_worker_and_only_for_requested_page(plugin_module, tmp_path):
    plugin, _ = await _ready_plugin(plugin_module, tmp_path)
    try:
        await plugin._housekeeping
        store = plugin._store
        old = store.create(kind="generate_image_batch", sid="outside", prompt="old")
        a = store.create(kind="generate_image_batch", sid="user-a", prompt="a")
        b = store.create(kind="generate_image_batch", sid="user-b", prompt="b")
        store.seed_items(old.task_id, [(0, "不在本页")])
        store.seed_items(a.task_id, [(1, "a-2"), (0, "a-1")])
        store.seed_items(b.task_id, [(0, "b-1")])
        error = "synthetic private detail"
        store.set_item(a.task_id, 0, "done", image_ref="img-a")
        store.set_item(a.task_id, 1, "failed", error=error)
        queries = []
        event_loop_thread = threading.get_ident()
        store._db.set_trace_callback(lambda sql: queries.append((threading.get_ident(), sql)))
        try:
            page = await plugin.api_tasks(state="running", limit=2)
        finally:
            store._db.set_trace_callback(None)

        assert page["total"] == 3
        rows = page["tasks"]
        assert [row["task_id"] for row in rows] == [b.task_id, a.task_id]
        assert rows[0]["progress"] == "0/1" and rows[1]["progress"] == "1/2"
        assert rows[1]["items"] == [
            {"index": 1, "prompt": "a-1", "state": "done", "image_ref": "img-a"},
            {
                "index": 2,
                "prompt": "a-2",
                "state": "failed",
                "error_kind": plugin._error_kind(error),
                "error": error,
            },
        ]
        assert queries and all(thread != event_loop_thread for thread, _ in queries)
        child_queries = [sql for _, sql in queries if "FROM task_items" in sql]
        assert len(child_queries) == 1
        assert a.task_id in child_queries[0] and b.task_id in child_queries[0]
        assert old.task_id not in child_queries[0]
    finally:
        await plugin.terminate()


async def test_cancelled_task_page_waits_for_sqlite_worker_before_unload(plugin_module, tmp_path):
    plugin, _ = await _ready_plugin(plugin_module, tmp_path)
    store = plugin._store
    original_search, original_close = store.search_tasks, store.close
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release, finished = threading.Event(), threading.Event()
    closed = []

    def blocked_search(**kwargs):
        loop.call_soon_threadsafe(started.set)
        if not release.wait(5):
            raise AssertionError("测试没有释放查询线程")
        try:
            return original_search(**kwargs)
        finally:
            finished.set()

    def checked_close():
        closed.append(finished.is_set())
        original_close()

    with patch.object(store, "search_tasks", blocked_search), patch.object(store, "close", checked_close):
        reader = asyncio.create_task(plugin.api_tasks())
        stopping = None
        try:
            await asyncio.wait_for(started.wait(), timeout=3)
            reader.cancel()
            await asyncio.sleep(0)
            reader.cancel()
            stopping = asyncio.create_task(plugin.terminate())
            await asyncio.sleep(0)
            assert not reader.done() and not stopping.done() and not closed
            assert await plugin.api_tasks() == {"tasks": [], "total": 0}
        finally:
            release.set()
            if stopping is None:
                stopping = asyncio.create_task(plugin.terminate())
            result, stop_result = await asyncio.wait_for(
                asyncio.gather(reader, stopping, return_exceptions=True), timeout=5
            )
        assert isinstance(result, asyncio.CancelledError)
        assert stop_result is None and closed == [True]
        assert not plugin._api_io_tasks

async def test_startup_prune_is_deferred_and_double_cancellation_waits_for_thread(plugin_module, tmp_path):
    loop = asyncio.get_running_loop()
    main_thread = threading.get_ident()
    started = asyncio.Event()
    release, finished = threading.Event(), threading.Event()
    calls, closed = [], []

    def blocked_prune(library, *, startup=False):
        calls.append((threading.get_ident(), startup))
        loop.call_soon_threadsafe(started.set)
        if not release.wait(5):
            raise AssertionError("测试没有释放清理线程")
        finished.set()
        return 0

    with patch.object(plugin_module.studio_mod.StudioLibrary, "prune_orphan_images", blocked_prune):
        plugin, _ = await _ready_plugin(plugin_module, tmp_path)
        store = plugin._store
        original_close = store.close

        def checked_close():
            closed.append(finished.is_set())
            original_close()

        with patch.object(store, "close", checked_close):
            stopping = None
            sweep = plugin._housekeeping
            try:
                assert plugin._ready and not calls
                await asyncio.wait_for(started.wait(), timeout=3)
                assert len(calls) == 1 and calls[0][0] != main_thread and calls[0][1] is True
                assert await plugin.api_tasks() == {"tasks": [], "total": 0}
                sweep.cancel()
                await asyncio.sleep(0)
                sweep.cancel()
                stopping = asyncio.create_task(plugin.terminate())
                await asyncio.sleep(0)
                assert not sweep.done() and not stopping.done() and not closed
            finally:
                release.set()
                if stopping is None:
                    stopping = asyncio.create_task(plugin.terminate())
                await asyncio.wait_for(stopping, timeout=5)
        assert sweep.cancelled() and closed == [True]


async def test_config_panel_cache_keeps_live_values_and_protects_its_copy(plugin_module, tmp_path):
    config = _config()
    fake_key = "synthetic-fixture-not-a-key"
    config["providers"] = [{
        "id": "p1", "template_key": "openai_images", "base_url": "https://fixture.invalid/v1",
        "api_keys": [fake_key], "models": [{"model": "gpt-image-2", "name": "原别名"}],
    }]
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), config)
    settings = plugin_module.settings_mod
    models = plugin_module.models_mod
    with (
        patch.object(settings, "with_defaults", wraps=settings.with_defaults) as defaults,
        patch.object(models, "model_catalog", wraps=models.model_catalog) as catalog,
        patch.object(settings, "warnings", side_effect=[["第一次"], ["第二次"]]) as notes,
        patch.object(plugin, "_status_payload", side_effect=[{"queue": 1}, {"queue": 2}]) as status,
    ):
        lite = await plugin.api_config(lite=True)
        assert lite["notes"] == [] and lite["status"] == {}
        assert notes.call_count == status.call_count == 0
        assert lite["model_catalog"]["targets"][0]["available"] is True
        assert fake_key not in repr(lite)
        lite["config"]["providers"][0]["models"][0]["name"] = "不应污染缓存"
        lite["model_catalog"]["targets"].clear()
        first = await plugin.api_config()
        second = await plugin.api_config()
        assert first["config"]["providers"][0]["models"][0]["name"] == "原别名"
        assert first["model_catalog"]["targets"][0]["name"] == "原别名"
        assert (first["notes"], second["notes"]) == (["第一次"], ["第二次"])
        assert (first["status"], second["status"]) == ({"queue": 1}, {"queue": 2})
        assert defaults.call_count == catalog.call_count == 1

        plugin._registry = _Registry(images=())
        unavailable = await plugin.api_config(lite=True)
        assert unavailable["revision"] == first["revision"]
        assert unavailable["model_catalog"]["targets"][0]["available"] is False
        plugin._registry = _Registry(images=("p1",))
        available = await plugin.api_config(lite=True)
        assert available["model_catalog"]["targets"][0]["available"] is True
        config["providers"][0]["models"][0]["name"] = "新别名"
        saved = await plugin.api_config(lite=True)
        assert saved["revision"] != available["revision"]
        assert saved["model_catalog"]["targets"][0]["name"] == "新别名"
        assert defaults.call_count == catalog.call_count == 4


async def test_config_panel_does_not_cache_fallback_and_refreshes_when_schema_changes(plugin_module, tmp_path):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    settings = plugin_module.settings_mod
    original_defaults = settings.with_defaults
    schema_copy = tmp_path / "schema.json"
    raw = settings.SCHEMA_PATH.read_bytes()
    schema_copy.write_bytes(raw)
    failed = False

    def recoverable_defaults(config):
        nonlocal failed
        if not failed:
            failed = True
            raise ValueError("合成的暂时读取失败")
        return original_defaults(config)

    with (
        patch.object(settings, "SCHEMA_PATH", schema_copy),
        patch.object(settings, "with_defaults", side_effect=recoverable_defaults) as defaults,
        patch.object(plugin_module.logger, "exception", create=True) as report,
    ):
        fallback = await plugin.api_config(lite=True)
        assert fallback["status"] == {} and plugin._config_panel_cache is None
        report.assert_called_once()
        baseline = await plugin.api_config(lite=True)
        assert await plugin.api_config(lite=True) == baseline and defaults.call_count == 2
        schema_copy.write_bytes(raw + b"\n")
        assert await plugin.api_config(lite=True) == baseline and defaults.call_count == 3


_PNG_URL = "data:image/png;base64," + base64.b64encode(PNG_1PX).decode("ascii")


def _pause_worker(operation):
    loop = asyncio.get_running_loop()
    main_thread = threading.get_ident()
    entered, release = asyncio.Event(), threading.Event()

    def blocked(*args, **kwargs):
        assert threading.get_ident() != main_thread
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5), "测试没有释放接口线程"
        return operation(*args, **kwargs)

    return blocked, entered, release


async def test_gallery_image_reads_in_worker_and_keeps_original_bytes(plugin_module, tmp_path):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    path = tmp_path / "original.png"
    path.write_bytes(PNG_1PX)
    main_thread = threading.get_ident()

    def get(key):
        assert threading.get_ident() != main_thread
        return {"path": str(path), "prompt": "原提示词"} if key == "hit" else None

    plugin._gallery = SimpleNamespace(get=get)
    assert await plugin.api_gallery_image("hit") == {
        "ok": True, "filename": "original.png", "data_url": _PNG_URL, "prompt": "原提示词",
    }
    assert await plugin.api_gallery_image("miss") == {"ok": False, "error": "图片不存在"}
    path.unlink()
    assert await plugin.api_gallery_image("hit") == {"ok": False, "error": "文件缺失"}
    assert not plugin._api_io_tasks


async def test_cancelled_studio_upload_serializes_following_save(plugin_module, tmp_path):
    plugin, _ = await _ready_plugin(plugin_module, tmp_path)
    writer = saved = None
    try:
        row = (await plugin.api_studio_save({"name": "合成素材", "prompt": "原文"}))["item"]
        item_id = row["id"]
        block, entered, release = _pause_worker(plugin._studio.write_image)
        with patch.object(plugin._studio, "write_image", block):
            writer = asyncio.create_task(plugin.api_studio_image({"id": item_id, "data_url": _PNG_URL}))
            try:
                await asyncio.wait_for(entered.wait(), 3)
                assert (await plugin.api_studio())["items"][0]["prompt"] == "原文"
                writer.cancel()
                await asyncio.sleep(0)
                writer.cancel()
                saved = asyncio.create_task(plugin.api_studio_save({
                    "id": item_id, "name": "合成素材", "prompt": "新的文字",
                }))
                await asyncio.sleep(0)
                assert not writer.done() and not saved.done()
            finally:
                release.set()
                pending = [task for task in (writer, saved) if task is not None]
                results = await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), 5)
        assert isinstance(results[0], asyncio.CancelledError)
        row = results[1]["item"]
        assert row["prompt"] == "新的文字" and row["use_image"] is True
        assert (plugin._data_dir / row["image"]).read_bytes() == PNG_1PX
    finally:
        await plugin.terminate()


async def test_studio_export_blocks_deletion_without_blocking_the_event_loop(plugin_module, tmp_path):
    pytest.importorskip("fastapi")
    plugin, _ = await _ready_plugin(plugin_module, tmp_path)
    try:
        row = (await plugin.api_studio_save({"name": "导出素材", "prompt": "原文"}))["item"]
        item_id = row["id"]
        result = await plugin.api_studio_image({"id": item_id, "data_url": _PNG_URL})
        path = plugin._data_dir / result["item"]["image"]

        pack = plugin._studio_export_zip

        def verify_snapshot(library, rows, output):
            assert [row.id for row in rows] == [item_id]
            assert library.resolve_image(rows[0].image) == path.resolve()
            pack(library, rows, output)

        block, entered, release = _pause_worker(verify_snapshot)
        deleted = None
        with patch.object(plugin, "_studio_export_zip", block):
            exporting = asyncio.create_task(plugin.api_studio_export_selected({"ids": [item_id]}))
            try:
                await asyncio.wait_for(entered.wait(), 3)
                deleted = asyncio.create_task(plugin.api_studio_delete({"id": item_id}))
                await asyncio.sleep(0)
                assert not deleted.done() and path.is_file()
            finally:
                release.set()
                result = await asyncio.wait_for(
                    asyncio.gather(*[task for task in (exporting, deleted) if task is not None]), 5
                )
        assert result[1]["items"] == [] and not path.exists()
        with ZipFile(BytesIO(await _read_export_bytes(result[0]))) as archive:
            assert archive.read(f"images/{path.name}") == PNG_1PX
    finally:
        await plugin.terminate()


async def test_cancelled_studio_export_waits_for_pack_before_cleaning_target(plugin_module, tmp_path):
    plugin, _ = await _ready_plugin(plugin_module, tmp_path)
    try:
        pack = plugin._studio_export_zip
        block, entered, release = _pause_worker(pack)
        with patch.object(plugin, "_studio_export_zip", block):
            exporting = asyncio.create_task(plugin.api_studio_export())
            try:
                await asyncio.wait_for(entered.wait(), 3)
                target, = plugin._export_dir().iterdir()
                exporting.cancel()
                await asyncio.sleep(0)
                exporting.cancel()
                await asyncio.sleep(0)
                assert not exporting.done() and target.is_file()
            finally:
                release.set()
                result, = await asyncio.wait_for(asyncio.gather(exporting, return_exceptions=True), 5)
            assert isinstance(result, asyncio.CancelledError)
        assert not target.exists() and not plugin._api_io_tasks
    finally:
        await plugin.terminate()


async def test_reference_index_updates_wait_for_upload_worker(plugin_module, tmp_path):
    # 上传入口走宿主 FastAPI；CI 只装运行时依赖，没有 fastapi 时跳过而不是报错。
    pytest.importorskip("fastapi")
    plugin, _ = await _ready_plugin(plugin_module, tmp_path)
    try:
        payload = {"name": "reference.png", "data_url": _PNG_URL}
        first = await plugin.api_files_upload(payload)
        name = first["files"][0]["name"]
        refs = plugin_module.refs_mod
        block, entered, release = _pause_worker(refs.append_entry)
        role = None
        with patch.object(refs, "append_entry", block):
            uploading = asyncio.create_task(plugin.api_files_upload(payload))
            try:
                await asyncio.wait_for(entered.wait(), 3)
                role = asyncio.create_task(plugin.api_files_role({"name": name, "role": "style"}))
                await asyncio.sleep(0)
                assert not uploading.done() and not role.done()
            finally:
                release.set()
                result = await asyncio.wait_for(
                    asyncio.gather(*[task for task in (uploading, role) if task is not None]), 5
                )
        rows = {row["name"]: row for row in result[1]["files"]}
        assert result[0]["ok"] and len(rows) == 2 and rows[name]["role"] == "style"
        assert all((plugin._data_dir / path).read_bytes() == PNG_1PX for path in rows)
        assert not list((plugin._data_dir / "refs").glob(".*.upload"))
    finally:
        await plugin.terminate()


class _WebResponse:
    def __init__(self, content=b"", *, status_code=200, headers=None):
        self.body = content
        self.status_code = status_code
        self.headers = dict(headers or {})


class _WebJSONResponse(_WebResponse):
    def __init__(self, payload):
        super().__init__(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode())


def _conditional_request(*tags):
    return SimpleNamespace(headers=SimpleNamespace(
        getlist=lambda name: list(tags) if name == "if-none-match" else [],
    ))


async def test_studio_etag_keeps_full_body_and_only_validates_current_state(plugin_module, tmp_path):
    plugin, _ = await _ready_plugin(plugin_module, tmp_path)
    try:
        with patch.dict(sys.modules, {"fastapi.responses": SimpleNamespace(
            JSONResponse=_WebJSONResponse, Response=_WebResponse,
        )}):
            direct = await plugin.api_studio()
            initial = await plugin.api_studio_http(_conditional_request())
            etag = initial.headers["ETag"]
            assert initial.status_code == 200 and json.loads(initial.body) == direct
            assert initial.headers["Cache-Control"] == "private, no-cache"
            assert etag.startswith('W/"') and etag.endswith('"')
            for request in (
                _conditional_request(etag),
                _conditional_request(etag.removeprefix("W/")),
                _conditional_request('"with,comma"', '"other", ' + etag),
                _conditional_request("*"),
            ):
                response = await plugin.api_studio_http(request)
                assert response.status_code == 304 and response.body == b""
                assert response.headers == initial.headers
            for tag in ('"missing"', etag.strip('W/"'), '*,' + '"missing"'):
                response = await plugin.api_studio_http(_conditional_request(tag))
                assert response.status_code == 200 and response.body == initial.body
            await plugin.api_studio_save({"name": "合成新素材", "prompt": "测试新增"})
            edited = await plugin.api_studio_http(_conditional_request(etag))
            assert edited.status_code == 200 and edited.headers["ETag"] != etag
            assert json.loads(edited.body)["items"][0]["name"] == "合成新素材"
            with patch.object(plugin, "_studio_random_state", return_value={"enabled": True, "updated_at": 2}):
                rolled = await plugin.api_studio_http(_conditional_request(edited.headers["ETag"]))
            assert rolled.status_code == 200 and rolled.headers["ETag"] != edited.headers["ETag"]
            assert json.loads(rolled.body)["random"]["updated_at"] == 2
    finally:
        await plugin.terminate()
    assert await plugin.api_studio_http(_conditional_request("*")) == {"ok": False, "error": "插件未就绪"}


@pytest.mark.parametrize("outcome", ["failed", "cancel-before", "cancel-after", "duplicate"])
async def test_submission_finishes_only_the_owned_attempt(plugin_module, tmp_path, outcome):
    plugin, _ = await _ready_plugin(plugin_module, tmp_path)
    await plugin._housekeeping
    store, real_queue = plugin._store, plugin._queue
    record = store.create(kind="generate_image", sid="synthetic", prompt="synthetic")
    calls = []
    failures = {
        "failed": OSError("synthetic submit failure"),
        "cancel-before": asyncio.CancelledError(),
        "cancel-after": asyncio.CancelledError(),
        "duplicate": plugin_module.QueueDuplicateError(),
    }
    expected = failures[outcome]
    entered_submit = False

    async def fake_copy(item):
        assert item is record and item.task_id in plugin._submitting

    async def fake_submit(item, runner, **kwargs):
        nonlocal entered_submit
        assert item is record
        entered_submit = True
        raise expected

    async def queue_cancel(task_id):
        calls.append(("queue", store.get(task_id).status))
        store.cancel(task_id)

    async def cleanup(task_id):
        calls.append(("cleanup", store.get(task_id).status))

    plugin._queue = SimpleNamespace(
        submit=fake_submit, cancel=queue_cancel,
        is_scheduled=lambda task_id: entered_submit and outcome == "cancel-after",
    )
    plugin._copy_task_images = fake_copy
    plugin._cleanup_task_images = cleanup
    try:
        with pytest.raises(type(expected)) as raised:
            await plugin._submit(record, lambda task: None)
        assert raised.value is expected
        assert not plugin._submitting and not plugin._submission_done
        if outcome == "duplicate":
            assert calls == [] and store.get(record.task_id).status == "queued"
        elif outcome == "cancel-after":
            assert calls == [("queue", "queued")] and store.get(record.task_id).status == "cancelled"
        elif outcome == "cancel-before":
            assert calls == [("cleanup", "cancelled")]
        else:
            assert calls == [("cleanup", "failed")]
    finally:
        plugin._queue = real_queue
        await plugin.terminate()
