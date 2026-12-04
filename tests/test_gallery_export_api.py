"""Q16 原文件 ZIP API 与资源归属永久测试；本轮仅准备，不执行产品。"""

import asyncio
import hashlib
import io
import json
import math
import threading
import zipfile
from pathlib import Path, PurePosixPath

import pytest

from test_export_api import _FileResponse, response_modules  # noqa: F401
from test_gallery_filters_api import (
    INVALID_DATES, _add_image, _add_video, _json_error, _local_midnight,
    _running_gallery, _seed_noise, gallery_response_modules,
)  # noqa: F401
from test_gallery_api import _id
from test_plugin_lifecycle import plugin_module  # noqa: F401


CHAT_CANARY = "Q16-private-task-chat-canary-not-gallery-metadata"
COLLISION_BYTES = b"another response owns the colliding ZIP"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _source_hashes(paths):
    return {str(path): _sha(path) for path in paths}


GALLERY_KEYS = {
    "id", "kind", "created_at", "favorite", "archived", "provider", "model",
    "size", "sid", "task_id", "prompt", "bytes", "digest", "filename",
    "batch_ids", "archive_path", "status",
}


def _records(value):
    """Core47 已锁定两份清单为数组，不能接受其它容器掩盖格式回归。"""
    assert isinstance(value, list)
    assert all(isinstance(row, dict) for row in value)
    return value


def _metadata(payloads, *, filters, matched, media, missing):
    metadata = payloads["metadata.json"]
    assert set(metadata) == {
        "format", "format_version", "created_at", "filters",
        "matched_count", "media_count", "missing_count",
    }
    assert metadata["format"] == "aiimg-gallery" and metadata["format_version"] == 1
    assert isinstance(metadata["created_at"], (int, float)) and math.isfinite(metadata["created_at"])
    assert metadata["filters"] == filters
    for name in ("matched_count", "media_count", "missing_count"):
        assert type(metadata[name]) is int
    assert metadata["matched_count"] == matched == media + missing
    assert metadata["media_count"] == media and metadata["missing_count"] == missing
    assert len(_records(payloads["gallery.json"])) == matched
    assert len(_records(payloads["missing.json"])) == missing


def _archive_data(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        assert {"gallery.json", "missing.json", "metadata.json"} <= set(names)
        payloads = {name: json.loads(archive.read(name)) for name in ("gallery.json", "missing.json", "metadata.json")}
        files = {name: archive.read(name) for name in names if name.startswith("media/")}
    return names, payloads, files


def _failure_payload(response):
    value = response if isinstance(response, dict) else json.loads(response.body)
    assert value["ok"] is False
    assert isinstance(value["error"], str) and value["error"]
    return value


async def _turn_checkpoint():
    """只让已排队的取消处理获得一次事件循环机会，不睡眠或轮询。"""
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    loop.call_soon(future.set_result, None)
    await future


class _WorkerGate:
    """线程入口、释放和完成均有证据，所有等待有界。"""

    def __init__(self, plugin):
        self.plugin = plugin
        self.loop = asyncio.get_running_loop()
        self.started = asyncio.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.registry_sizes = []

    def enter(self):
        self.registry_sizes.append(len(self.plugin._export_tasks))
        self.loop.call_soon_threadsafe(self.started.set)
        if not self.release.wait(timeout=5):
            raise AssertionError("测试必须在有界时间内释放导出工作器")


def _inject_stage(monkeypatch, plugin_module, plugin, stage, gate, *, outcome="success"):
    """模块属性是父代理锁定的未来注入口，不能改为旧记录导出。"""
    original_pack = plugin_module.gallery_export_mod.export_gallery
    original_iter = plugin._gallery.iter_gallery
    targets = []
    collisions = []

    def tracked_pack(store, out_path, **filters):
        target = Path(out_path)
        targets.append(target)
        if stage != "pack":
            return original_pack(store, out_path, **filters)
        try:
            if outcome == "collision":
                target.write_bytes(COLLISION_BYTES)
                collisions.append(target)
            gate.enter()
            if outcome == "failure":
                raise RuntimeError("fixture pack failure")
            return original_pack(store, out_path, **filters)
        finally:
            gate.finished.set()

    def tracked_iter(*args, **filters):
        try:
            gate.enter()
            if outcome == "failure":
                raise RuntimeError("fixture collect failure")
            yield from original_iter(*args, **filters)
        finally:
            gate.finished.set()

    monkeypatch.setattr(plugin_module.gallery_export_mod, "export_gallery", tracked_pack)
    if stage == "collect":
        monkeypatch.setattr(plugin._gallery, "iter_gallery", tracked_iter)
    return targets, collisions


async def test_gallery_export_matches_all_filters_beyond_page_and_keeps_original_sources(
    plugin_module, tmp_path, gallery_response_modules, monkeypatch,
):
    start = _local_midnight("2024-02-29")
    end = _local_midnight("2024-03-01")
    needle = "full-library ZIP needle"
    model = "  retired/native-model  "
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        gallery = plugin._gallery
        common = dict(prompt=needle, model=model, batch_id="export-batch", favorite=1)
        images = [await _add_image(gallery, f"original-{index}", created_at=start + index, **common)
                  for index in range(70)]
        registered = []
        video, video_id = await _add_video(
            gallery, "registered-native-video", created_at=start + 100,
            on_registered=lambda: registered.append(True), **common,
        )
        assert registered == [True], "F3 登记过的源文件不是导出响应的所有物"
        missing_source = await _add_image(gallery, "missing", created_at=start + 101, **common)
        missing_id = _id(missing_source)
        # 保留生成过的测试原图，只把本条记录指向自有的不存在路径制造缺失。
        gallery._execute(
            "UPDATE images SET path = ? WHERE id = ?",
            (str(gallery.gallery_dir / "missing-original.png"), missing_id),
        )
        archived = await _add_image(gallery, "archived", created_at=start, archived=1, **common)
        template = await _add_image(gallery, "export-noise")
        _seed_noise(gallery, _id(template), created_at=_local_midnight("2025-01-01"))
        private_record = plugin_module.TaskRecord(
            task_id="original-0", kind="generate_image", sid="fixture-sid",
            prompt=CHAT_CANARY, final_prompt=CHAT_CANARY, status="succeeded",
            result=json.dumps({"caption": CHAT_CANARY}), extra={"chat": CHAT_CANARY},
        )
        plugin._store.upsert(private_record)

        def forbidden_old_export(*args, **kwargs):
            raise AssertionError("画廊 ZIP 不能调用旧 export_records")

        monkeypatch.setattr(plugin_module.export_mod, "export_records", forbidden_old_export)
        filters = dict(
            q=needle, favorite=1, sort="old", date_from="2024-02-29",
            date_to="2024-02-29", batch="export-batch", model=model,
        )
        page = await plugin.api_gallery(offset=0, limit=60, **filters)
        assert page["total"] == 72 and len(page["items"]) == 60
        expected_ids = {_id(path) for path in images} | {video_id, missing_id}
        before_rows, before_total = gallery.search_gallery(
            query=needle, favorite=True, sort="old", since=start, before=end,
            batch_id="export-batch", model=model, limit=0,
        )
        assert before_total == len(before_rows) == 72
        before = {row["id"]: dict(row) for row in before_rows}
        sources = [*images, video, missing_source, archived, template]
        hashes = _source_hashes(sources)
        response = await plugin.api_gallery_export(**filters)
        assert isinstance(response, _FileResponse)
        assert response.media_type == "application/zip"
        names, payloads, members = _archive_data(response.path)
        rows = _records(payloads["gallery.json"])
        missing_rows = _records(payloads["missing.json"])
        assert len(rows) == 72 and {row["id"] for row in rows} == expected_ids
        assert len(members) == 71
        assert [row["id"] for row in missing_rows] == [missing_id]
        assert "tasks.json" not in names
        assert _id(archived) not in {row["id"] for row in rows}
        by_id = {row["id"]: row for row in rows}
        source_by_id = {_id(path): path for path in images}
        source_by_id[video_id] = video
        copied_statuses = set()
        ordinals = {row["id"]: index for index, row in enumerate(rows, start=1)}
        for image_id, source in source_by_id.items():
            row = by_id[image_id]
            archive_path = row["archive_path"]
            posix = PurePosixPath(archive_path)
            assert not posix.is_absolute() and ".." not in posix.parts
            assert posix.parts[0] == "media" and posix.suffix == source.suffix
            assert archive_path == f"media/{ordinals[image_id]:08d}{source.suffix}"
            assert members[archive_path] == source.read_bytes()
            assert isinstance(row["status"], str) and row["status"]
            copied_statuses.add(row["status"])
        assert copied_statuses == {"exported"}
        assert by_id[missing_id]["archive_path"] is None
        assert by_id[missing_id]["status"] == "missing"
        assert set(missing_rows[0]) == GALLERY_KEYS | {"reason"}
        assert {key: missing_rows[0][key] for key in GALLERY_KEYS} == by_id[missing_id]
        reason = missing_rows[0]["reason"]
        assert isinstance(reason, str) and any(0x4E00 <= ord(char) <= 0x9FFF for char in reason)
        for row in rows:
            assert set(row) == GALLERY_KEYS
            assert row["filename"] == Path(before[row["id"]]["path"]).name
            for key in ("sid", "task_id", "digest", "model", "prompt", "favorite", "archived"):
                assert row[key] == before[row["id"]][key]
            # all_tasks 已获准：保留旧批次，并明确验证有准确证据的单次号。
            expected_batches = {"export-batch"}
            if row["task_id"] == private_record.task_id and row["sid"] == private_record.sid:
                expected_batches.add(private_record.task_id)
            assert set(row["batch_ids"]) == expected_batches
        encoded = json.dumps(payloads, ensure_ascii=False)
        assert CHAT_CANARY not in encoded and str(tmp_path) not in encoded
        _metadata(payloads, filters=dict(
            query=needle, kind="", favorite=True, sort="old", since=start, before=end,
            batch_id="export-batch", model=model,
        ), matched=72, media=71, missing=1)
        after_rows, after_total = gallery.search_gallery(
            query=needle, favorite=True, sort="old", since=start, before=end,
            batch_id="export-batch", model=model, limit=0,
        )
        assert after_total == before_total
        assert {row["id"]: dict(row) for row in after_rows} == before
        assert _source_hashes(sources) == hashes
        await response.background()
        assert not response.path.exists()
        assert _source_hashes(sources) == hashes and gallery.get(video_id) is not None


async def test_gallery_export_empty_match_is_a_valid_empty_zip(
    plugin_module, tmp_path, gallery_response_modules,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        source = await _add_image(plugin._gallery, "not-matching", prompt="something else")
        digest = _sha(source)
        response = await plugin.api_gallery_export(q="empty-fixture-no-hit")
        assert isinstance(response, _FileResponse)
        _, payloads, members = _archive_data(response.path)
        assert _records(payloads["gallery.json"]) == []
        assert _records(payloads["missing.json"]) == [] and members == {}
        _metadata(payloads, filters=dict(
            query="empty-fixture-no-hit", kind="", favorite=None, sort="new",
            since=None, before=None, batch_id="", model="",
        ), matched=0, media=0, missing=0)
        await response.background()
        assert not response.path.exists() and _sha(source) == digest


@pytest.mark.parametrize(("favorite", "expected"), [(-1, None), (0, False), (1, True), (7, None), ("bad", None)])
async def test_gallery_export_forwards_the_same_literal_and_calendar_filters(
    plugin_module, tmp_path, gallery_response_modules, monkeypatch, favorite, expected,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        original = plugin_module.gallery_export_mod.export_gallery
        calls = []

        def capture(store, out_path, **filters):
            calls.append((store, dict(filters)))
            return original(store, out_path, **filters)

        monkeypatch.setattr(plugin_module.gallery_export_mod, "export_gallery", capture)
        q = "  literal %_" + chr(92) + "filter  "
        response = await plugin.api_gallery_export(
            q=q, kind=" ViDeO ", favorite=favorite, sort="OLD",
            date_from="2024-02-29", date_to="2024-02-29", batch="batch-id", model="  raw/model  ",
        )
        assert isinstance(response, _FileResponse) and len(calls) == 1
        store, filters = calls[0]
        assert store is plugin._gallery
        assert filters == dict(
            query=q, kind="video", favorite=expected, sort="old",
            since=_local_midnight("2024-02-29"), before=_local_midnight("2024-03-01"),
            batch_id="batch-id", model="  raw/model  ",
        )
        await response.background()


@pytest.mark.parametrize("filters", INVALID_DATES)
async def test_gallery_export_invalid_dates_create_no_worker_or_archive(
    plugin_module, tmp_path, gallery_response_modules, monkeypatch, filters,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        def forbidden(*args, **kwargs):
            raise AssertionError("非法日期不能开始收集或打包")

        monkeypatch.setattr(plugin_module.gallery_export_mod, "export_gallery", forbidden)
        monkeypatch.setattr(plugin._gallery, "iter_gallery", forbidden)
        _json_error(await plugin.api_gallery_export(**filters))
        assert plugin._export_tasks == set()
        assert not (plugin._data_dir / "exports").exists()


async def test_gallery_concurrent_responses_release_only_their_own_zip(
    plugin_module, tmp_path, gallery_response_modules,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        source = await _add_image(plugin._gallery, "concurrent", prompt="two downloads")
        digest = _sha(source)
        unrelated = plugin._export_dir() / "unrelated-download.zip"
        unrelated.write_bytes(b"another response owns this file")
        first, second = await asyncio.gather(
            plugin.api_gallery_export(q="two downloads"), plugin.api_gallery_export(q="two downloads"),
        )
        assert isinstance(first, _FileResponse) and isinstance(second, _FileResponse)
        assert first.path != second.path and first.path.exists() and second.path.exists()
        await first.background()
        await first.background()
        assert not first.path.exists() and second.path.exists()
        sent = []

        async def receive():
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        # 合成 ASGI 响应读取的是本测试自己生成的包，不是生产内存/流式证明。
        await second({}, receive, send)
        body = b"".join(message.get("body", b"") for message in sent)
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            assert "gallery.json" in archive.namelist()
        assert not second.path.exists()
        assert unrelated.read_bytes() == b"another response owns this file"
        assert _sha(source) == digest


async def test_gallery_response_constructor_failure_cleans_owned_zip_not_registered_video(
    plugin_module, tmp_path, gallery_response_modules, monkeypatch,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        registered = []
        source, video_id = await _add_video(plugin._gallery, "constructor-video", on_registered=lambda: registered.append(True))
        assert registered == [True]
        digest = _sha(source)
        unrelated = plugin._export_dir() / "earlier-download.zip"
        unrelated.write_bytes(COLLISION_BYTES)
        targets = []
        original = plugin_module.gallery_export_mod.export_gallery

        def capture(store, out_path, **filters):
            targets.append(Path(out_path))
            return original(store, out_path, **filters)

        class FailResponse(_FileResponse):
            def __init__(self, *args, **kwargs):
                raise RuntimeError("fixture response constructor failure")

        monkeypatch.setattr(plugin_module.gallery_export_mod, "export_gallery", capture)
        monkeypatch.setattr(gallery_response_modules, "FileResponse", FailResponse)
        _failure_payload(await plugin.api_gallery_export())
        assert len(targets) == 1 and not targets[0].exists()
        assert unrelated.read_bytes() == COLLISION_BYTES
        assert _sha(source) == digest and plugin._gallery.get(video_id) is not None
        assert plugin._export_tasks == set()


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
async def test_gallery_asgi_interruption_releases_zip_without_touching_sources(
    plugin_module, tmp_path, gallery_response_modules, failure,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        source = await _add_image(plugin._gallery, "asgi-source")
        digest = _sha(source)
        unrelated = plugin._export_dir() / "other-owner.zip"
        unrelated.write_bytes(COLLISION_BYTES)
        response = await plugin.api_gallery_export()

        async def receive():
            return {"type": "http.disconnect"}

        async def interrupted_send(message):
            if message["type"] == "http.response.body":
                raise failure("fixture interrupted download")

        with pytest.raises(failure):
            await response({}, receive, interrupted_send)
        assert not response.path.exists()
        await response.background()
        assert unrelated.read_bytes() == COLLISION_BYTES and _sha(source) == digest


async def test_gallery_filename_collision_never_claims_or_deletes_other_archive(
    plugin_module, tmp_path, gallery_response_modules, monkeypatch,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        source = await _add_image(plugin._gallery, "collision-source")
        digest = _sha(source)
        original = plugin_module.gallery_export_mod.export_gallery
        targets = []

        def collide(store, out_path, **filters):
            target = Path(out_path)
            target.write_bytes(COLLISION_BYTES)
            targets.append(target)
            return original(store, out_path, **filters)

        monkeypatch.setattr(plugin_module.gallery_export_mod, "export_gallery", collide)
        _failure_payload(await plugin.api_gallery_export())
        assert len(targets) == 1 and targets[0].read_bytes() == COLLISION_BYTES
        assert _sha(source) == digest and plugin._export_tasks == set()


@pytest.mark.parametrize(("stage", "outcome"), [
    ("collect", "success"), ("collect", "failure"),
    ("pack", "success"), ("pack", "failure"), ("pack", "collision"),
])
async def test_gallery_repeated_cancel_joins_started_worker_and_keeps_other_files(
    plugin_module, tmp_path, gallery_response_modules, monkeypatch, stage, outcome,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        source, video_id = await _add_video(plugin._gallery, "cancel-video")
        digest = _sha(source)
        unrelated = plugin._export_dir() / "unrelated-cancel.zip"
        unrelated.write_bytes(COLLISION_BYTES)
        gate = _WorkerGate(plugin)
        targets, collisions = _inject_stage(monkeypatch, plugin_module, plugin, stage, gate, outcome=outcome)
        operation = asyncio.create_task(plugin.api_gallery_export())
        try:
            await asyncio.wait_for(gate.started.wait(), timeout=5)
            assert gate.registry_sizes and all(size > 0 for size in gate.registry_sizes)
            operation.cancel()
            await _turn_checkpoint()
            assert not operation.done() and not gate.finished.is_set()
            operation.cancel()
            await _turn_checkpoint()
            assert not operation.done() and not gate.finished.is_set()
            gate.release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(operation), timeout=5)
            assert gate.finished.is_set() and plugin._export_tasks == set()
            for target in targets:
                if target in collisions:
                    assert target.read_bytes() == COLLISION_BYTES
                else:
                    assert not target.exists()
            assert unrelated.read_bytes() == COLLISION_BYTES
            assert _sha(source) == digest and plugin._gallery.get(video_id) is not None
        finally:
            gate.release.set()
            if not operation.done():
                operation.cancel()
            await asyncio.wait_for(asyncio.gather(operation, return_exceptions=True), timeout=5)


@pytest.mark.parametrize("stage", ["collect", "pack"])
@pytest.mark.parametrize("cancel_terminate", [False, True])
async def test_gallery_terminate_drains_collect_and_pack_before_closing_stores(
    plugin_module, tmp_path, gallery_response_modules, monkeypatch, stage, cancel_terminate,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        source, video_id = await _add_video(plugin._gallery, "terminate-video")
        digest = _sha(source)
        gate = _WorkerGate(plugin)
        _inject_stage(monkeypatch, plugin_module, plugin, stage, gate)
        closed = []
        gallery = plugin._gallery
        store = plugin._store
        original_gallery_close = gallery.close
        original_store_close = store.close

        async def close_gallery():
            assert gate.finished.is_set(), "图库不能抢在已启动线程前关闭"
            closed.append("gallery")
            await original_gallery_close()

        def close_store():
            assert gate.finished.is_set(), "任务库不能抢在已启动线程前关闭"
            closed.append("tasks")
            original_store_close()

        monkeypatch.setattr(gallery, "close", close_gallery)
        monkeypatch.setattr(store, "close", close_store)
        operation = asyncio.create_task(plugin.api_gallery_export())
        terminating = None
        try:
            await asyncio.wait_for(gate.started.wait(), timeout=5)
            assert gate.registry_sizes and all(size > 0 for size in gate.registry_sizes)
            terminating = asyncio.create_task(plugin.terminate())
            await _turn_checkpoint()
            assert closed == [] and not terminating.done()
            if cancel_terminate:
                terminating.cancel()
                await _turn_checkpoint()
                assert closed == [] and not terminating.done()
                terminating.cancel()
            gate.release.set()
            response = await asyncio.wait_for(asyncio.shield(operation), timeout=5)
            if cancel_terminate:
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(terminating), timeout=5)
            else:
                await asyncio.wait_for(asyncio.shield(terminating), timeout=5)
            assert gate.finished.is_set() and closed == ["gallery", "tasks"]
            assert plugin._export_tasks == set()
            assert isinstance(response, _FileResponse)
            await response.background()
            assert not response.path.exists() and _sha(source) == digest
            # 已关闭图库不再查询；保留源文件本身是 F3 资源归属的最低直接证据。
            assert video_id
        finally:
            gate.release.set()
            pending = [operation] + ([terminating] if terminating is not None else [])
            await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=5)


async def test_gallery_export_is_refused_while_stopping(
    plugin_module, tmp_path, gallery_response_modules, monkeypatch,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        def forbidden(*args, **kwargs):
            raise AssertionError("关停后不能再启动新的导出工作器")

        monkeypatch.setattr(plugin_module.gallery_export_mod, "export_gallery", forbidden)
        plugin._terminating = True
        _failure_payload(await plugin.api_gallery_export())
        assert plugin._export_tasks == set()
