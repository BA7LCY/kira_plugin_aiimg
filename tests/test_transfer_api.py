"""传输层 API：分块上传续传、可续传导出、Range 与 24 小时清理。"""

from __future__ import annotations

import asyncio
import io
import json
import time
import zipfile
from pathlib import Path

import pytest

from core import transfers as transfers_mod
from test_plugin_lifecycle import PNG_1PX, _Ctx, _config, plugin_module  # noqa: F401


async def _start(plugin_module, tmp_path):  # noqa: F811
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), _config())
    await plugin.initialize()
    return plugin


def _json(response):
    if isinstance(response, dict):
        return response
    return json.loads(response.body.decode("utf-8"))


class _ChunkRequest:
    def __init__(self, data: bytes, offset: int, *, include_length: bool = True, disconnect: bool = False):
        self.headers = {"x-upload-offset": str(offset)}
        if include_length:
            self.headers["content-length"] = str(len(data))
        self._data = data
        self._disconnect = disconnect

    async def stream(self):
        if self._disconnect:
            from starlette.requests import ClientDisconnect

            raise ClientDisconnect()
        yield self._data


async def _put(plugin, upload_id, offset, data, **kwargs):
    return await plugin.api_transfer_upload_chunk(_ChunkRequest(data, offset, **kwargs), upload_id)


def _studio_package() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr(
            "studio.json",
            json.dumps(
                {
                    "fragments": [
                        {
                            "id": "st_chunk",
                            "name": "海边",
                            "category_ours": "scene",
                            "prompt": "海边沙滩",
                            "image": "images/a.png",
                            "use_image": True,
                        }
                    ]
                },
                ensure_ascii=False,
            ),
        )
        bundle.writestr("images/a.png", PNG_1PX)
    return buffer.getvalue()


async def _call_asgi(response, headers: dict[str, str] | None = None):
    sent = []

    async def receive():
        return {"type": "http.disconnect"}

    scope = {
        "type": "http",
        "method": "GET",
        "headers": [
            (key.lower().encode("latin-1"), str(value).encode("latin-1"))
            for key, value in (headers or {}).items()
        ],
        "asgi": {"spec_version": "2.4"},
    }

    async def send(message):
        sent.append(message)

    await response(scope, receive, send)
    start = next(message for message in sent if message["type"] == "http.response.start")
    body = b"".join(message.get("body", b"") for message in sent if message["type"] == "http.response.body")
    return (
        int(start["status"]),
        {key.decode("latin-1").lower(): value.decode("latin-1") for key, value in start["headers"]},
        body,
    )


async def _finish_export(plugin, export_id: str):
    for _ in range(600):
        response = await plugin.api_transfer_export_status(export_id)
        if getattr(response, "status_code", 200) != 200:
            return _json(response)
        info = _json(response)
        if info.get("status") != "running":
            return info
        await asyncio.sleep(0.01)
    raise AssertionError("导出任务没有在测试时限内结束")


async def _wait_until(predicate, *, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("等待条件超时")


def _set_meta_updated(folder: Path, value: float) -> None:
    meta_path = folder / "meta.json"
    meta = json.loads(meta_path.read_text("utf-8"))
    meta["updated_at"] = value
    meta_path.write_text(json.dumps(meta), "utf-8")


async def _seed_gallery(plugin, task_id="t1", *, prompt="a red fox", favorite=1):
    path = await plugin._gallery.save_image(
        PNG_1PX,
        provider_id="fixture-provider",
        model="fixture-model",
        size="1x1",
        sid="fixture-sid",
        task_id=task_id,
        prompt=prompt,
    )
    image_id = path.stem.split("_", 1)[1]
    if favorite:
        result = await plugin.api_gallery_bulk({"action": "favorite", "ids": [image_id]})
        assert result["ok"] is True
    return image_id


async def test_upload_resumes_across_plugin_restart_and_imports_studio_archive(plugin_module, tmp_path):  # noqa: F811
    package = _studio_package()
    split = len(package) // 2
    plugin = await _start(plugin_module, tmp_path)
    try:
        created = await plugin.api_transfer_upload_create({"filename": "摄影棚.zip", "size": len(package)})
        assert created.status_code == 201
        upload = _json(created)
        upload_id = upload["upload_id"]
        assert len(upload_id) == 32 and upload["offset"] == 0
        assert created.headers["X-Upload-Offset"] == "0"

        first = await _put(plugin, upload_id, 0, package[:split])
        assert first.status_code == 200 and _json(first)["offset"] == split
        assert first.headers["X-Upload-Offset"] == str(split)
    finally:
        await plugin.terminate()

    plugin = await _start(plugin_module, tmp_path)
    try:
        status = await plugin.api_transfer_upload_status(upload_id)
        assert status.status_code == 200 and _json(status)["offset"] == split
        assert _json(status)["completed"] is False

        second = await _put(plugin, upload_id, split, package[split:])
        assert second.status_code == 200
        finished = _json(second)
        assert finished["offset"] == len(package) and finished["completed"] is True

        preview = _json(await plugin.api_studio_import({"upload_id": upload_id}))
        assert preview["ok"] is True and preview["will_import"] == 1 and preview["with_images"] == 1
        assert (await plugin.api_transfer_upload_status(upload_id)).status_code == 200

        applied = _json(await plugin.api_studio_import({"upload_id": upload_id, "apply": True}))
        assert applied["ok"] is True and applied["imported"] == 1 and applied["images"] == 1
        assert applied["items"][0]["name"] == "海边"

        deleted = _json(await plugin.api_transfer_upload_delete(upload_id))
        assert deleted == {"ok": True, "upload_id": upload_id, "deleted": True}
        assert (await plugin.api_transfer_upload_status(upload_id)).status_code == 404
    finally:
        await plugin.terminate()


async def test_upload_chunk_retry_is_idempotent_and_rejects_conflicts(plugin_module, tmp_path):  # noqa: F811
    plugin = await _start(plugin_module, tmp_path)
    try:
        upload_id = _json(await plugin.api_transfer_upload_create({"filename": "lib.zip", "size": 6}))["upload_id"]
        assert _json(await _put(plugin, upload_id, 0, b"abc"))["offset"] == 3
        duplicate = await _put(plugin, upload_id, 0, b"abc")
        assert duplicate.status_code == 200 and _json(duplicate)["offset"] == 3

        conflict = await _put(plugin, upload_id, 0, b"abX")
        assert conflict.status_code == 409
        assert _json(conflict)["offset"] == 3 and conflict.headers["X-Upload-Offset"] == "3"

        ahead = await _put(plugin, upload_id, 5, b"x")
        assert ahead.status_code == 409 and _json(ahead)["offset"] == 3

        assert _json(await _put(plugin, upload_id, 3, b"def"))["completed"] is True
        whole = await _put(plugin, upload_id, 0, b"abcdef")
        assert whole.status_code == 200 and _json(whole)["offset"] == 6
        changed = await _put(plugin, upload_id, 0, b"abcdeX")
        assert changed.status_code == 409 and _json(changed)["offset"] == 6

        too_big = _json(await plugin.api_transfer_upload_create({"filename": "small.zip", "size": 3}))
        small_id = too_big["upload_id"]
        overflow = await _put(plugin, small_id, 0, b"abcd")
        assert overflow.status_code == 413 and _json(overflow)["offset"] == 0

        chunk_id = _json(await plugin.api_transfer_upload_create({"filename": "chunk.zip", "size": 10}))["upload_id"]
        huge = await _put(plugin, chunk_id, 0, b"x" * (transfers_mod.MAX_UPLOAD_CHUNK_BYTES + 1), include_length=False)
        assert huge.status_code == 413
        precheck = await _put(plugin, chunk_id, 0, b"", include_length=False)
        precheck.headers["content-length"] = str(transfers_mod.MAX_UPLOAD_CHUNK_BYTES + 1)
        assert precheck.status_code == 200  # 空块且未声明长度时按空块处理，下面单独验证超长声明

        # 真实超长 Content-Length 在读取正文前就被拒绝。
        class _DeclaredTooBig:
            headers = {
                "x-upload-offset": "0",
                "content-length": str(transfers_mod.MAX_UPLOAD_CHUNK_BYTES + 1),
            }

            async def stream(self):
                yield b""

        rejected = await plugin.api_transfer_upload_chunk(_DeclaredTooBig(), chunk_id)
        assert rejected.status_code == 413

        disconnected = await _put(plugin, upload_id, 6, b"x", disconnect=True)
        assert disconnected.status_code == 499 and "上传中断" in _json(disconnected)["error"]

        missing = await _put(plugin, "f" * 32, 0, b"x")
        assert missing.status_code == 404
        invalid = await plugin.api_transfer_upload_status("not-an-id")
        assert invalid.status_code == 404
    finally:
        await plugin.terminate()


async def test_transfer_store_limits_expiry_and_cleanup(tmp_path):
    clock = [1000.0]
    store = transfers_mod.TransferStore(
        tmp_path / "data",
        clock=lambda: clock[0],
        free_bytes=lambda _path: 10**12,
    )
    with pytest.raises(transfers_mod.TransferError):
        store.create_upload("", 1)
    with pytest.raises(transfers_mod.TransferError):
        store.create_upload("a.zip", 0)
    with pytest.raises(transfers_mod.TransferError):
        store.create_upload("a.zip", True)
    with pytest.raises(transfers_mod.TransferTooLarge):
        store.create_upload("a.zip", transfers_mod.MAX_UPLOAD_BYTES + 1)
    with pytest.raises(transfers_mod.TransferUnsupported):
        store.create_upload("a.txt", 1)
    with pytest.raises(transfers_mod.TransferError):
        store.create_upload("a.zip", "4")

    upload = store.create_upload("../safe.zip", 4)
    assert upload["filename"] == "safe.zip"
    store.append_upload(upload["upload_id"], 0, b"abcd")
    export = store.create_export("studio", "export.zip")
    store.finish_export(export["export_id"], status="ready", size=4)
    clock[0] += transfers_mod.TTL_SECONDS + 1
    with pytest.raises(transfers_mod.TransferExpired):
        store.get_upload(upload["upload_id"])
    with pytest.raises(transfers_mod.TransferExpired):
        store.get_export(export["export_id"])
    assert store.cleanup_expired() == {"uploads": 1, "exports": 1, "errors": 0}
    assert not any(store.uploads_dir.iterdir()) and not any(store.exports_dir.iterdir())

    free = [transfers_mod.MIN_FREE_BYTES + 10]
    tight = transfers_mod.TransferStore(
        tmp_path / "tight",
        clock=lambda: 1000.0,
        free_bytes=lambda _path: free[0],
    )
    with pytest.raises(transfers_mod.TransferStorageFull):
        tight.create_upload("a.zip", 11)
    allowed = tight.create_upload("a.zip", 10)
    assert allowed["offset"] == 0
    free[0] = transfers_mod.MIN_FREE_BYTES + 5
    with pytest.raises(transfers_mod.TransferStorageFull):
        tight.append_upload(allowed["upload_id"], 0, b"0123456789")


async def test_transfer_store_cleanup_skips_active_downloads_and_uploads(tmp_path):
    clock = [1000.0]
    store = transfers_mod.TransferStore(
        tmp_path / "data",
        clock=lambda: clock[0],
        free_bytes=lambda _path: 10**12,
    )

    def ready_export(name):
        job = store.create_export("studio", name)
        store.export_archive(job["export_id"]).write_bytes(b"zip")
        store.finish_export(job["export_id"], status="ready", size=3)
        return job["export_id"]

    old_upload = store.create_upload("old.zip", 1)["upload_id"]
    busy_upload = store.create_upload("busy.zip", 1)["upload_id"]
    old_export = ready_export("old.zip")
    working_export = ready_export("working.zip")
    downloading_export = ready_export("downloading.zip")
    store.begin_export_work(working_export)
    store.prepare_download(downloading_export)
    lock = store.upload_lock(busy_upload)
    later = clock[0] + transfers_mod.TTL_SECONDS + 1
    async with lock:
        removed = store.cleanup_expired(now=later)
        assert removed == {"uploads": 1, "exports": 1, "errors": 0}
        assert not (store.uploads_dir / old_upload).exists()
        assert (store.uploads_dir / busy_upload).exists()
        assert not (store.exports_dir / old_export).exists()
        assert (store.exports_dir / working_export).exists()
        assert (store.exports_dir / downloading_export).exists()
    store.end_download(downloading_export)
    store.end_export_work(working_export)
    removed = store.cleanup_expired(now=later)
    assert removed == {"uploads": 1, "exports": 2, "errors": 0}
    assert not any(store.uploads_dir.iterdir()) and not any(store.exports_dir.iterdir())


async def test_plugin_housekeeping_removes_expired_transfers_and_schedules_timer(plugin_module, tmp_path):  # noqa: F811
    plugin = await _start(plugin_module, tmp_path)
    try:
        upload_id = plugin._transfers.create_upload("old.zip", 1)["upload_id"]
        export_id = plugin._transfers.create_export("studio", "old.zip")["export_id"]
    finally:
        await plugin.terminate()

    _set_meta_updated(tmp_path / "data" / "transfers" / "uploads" / upload_id, 0)
    _set_meta_updated(tmp_path / "data" / "transfers" / "exports" / export_id, 0)
    plugin = await _start(plugin_module, tmp_path)
    try:
        fresh = plugin._transfers.create_upload("fresh.zip", 1)["upload_id"]
        await plugin._housekeeping
        assert not (plugin._transfers.uploads_dir / upload_id).exists()
        assert not (plugin._transfers.exports_dir / export_id).exists()
        assert (plugin._transfers.uploads_dir / fresh).exists()
        assert plugin._transfer_timer is not None
    finally:
        timer = plugin._transfer_timer
        await plugin.terminate()
    assert timer is None or timer.cancelled()


async def test_studio_export_job_supports_range_and_keeps_archive(plugin_module, tmp_path):  # noqa: F811
    plugin = await _start(plugin_module, tmp_path)
    try:
        saved = await plugin.api_studio_save({"name": "海边", "category": "scene", "prompt": "海边沙滩"})
        item_id = saved["item"]["id"]
        stored = await plugin.api_studio_image(
            {"id": item_id, "data_url": "data:image/png;base64," + __import__("base64").b64encode(PNG_1PX).decode()}
        )
        assert stored["ok"] is True
        created = await plugin.api_transfer_export_create({"kind": "studio", "ids": None})
        assert created.status_code == 202
        job = _json(created)
        export_id = job["export_id"]
        assert job["status"] == "running" and job["download_url"] == ""
        finished = await _finish_export(plugin, export_id)
        assert finished["status"] == "ready" and finished["size"] > 0
        assert finished["download_url"] == f"/transfers/exports/{export_id}/file"

        archive = plugin._transfers.export_archive(export_id)
        data = archive.read_bytes()
        with zipfile.ZipFile(io.BytesIO(data)) as bundle:
            document = json.loads(bundle.read("studio.json"))
            packed = [name for name in bundle.namelist() if name.startswith("images/")]
        assert [row["name"] for row in document["fragments"]] == ["海边"]
        assert len(packed) == 1

        response = await plugin.api_transfer_export_file(export_id)
        status, headers, body = await _call_asgi(response)
        assert status == 200 and body == data
        assert headers["accept-ranges"] == "bytes"
        assert "studio-" in headers["content-disposition"]
        assert headers.get("etag")
        assert archive.is_file()

        matched = await plugin.api_transfer_export_file(export_id)
        status, headers, body = await _call_asgi(
            matched, {"Range": "bytes=0-3", "If-Range": headers["etag"]}
        )
        assert status == 206 and body == data[:4]

        stale = await plugin.api_transfer_export_file(export_id)
        status, headers, body = await _call_asgi(
            stale, {"Range": "bytes=0-3", "If-Range": '"stale-export"'}
        )
        assert status == 200 and body == data

        ranged = await plugin.api_transfer_export_file(export_id)
        status, headers, body = await _call_asgi(ranged, {"Range": "bytes=0-3"})
        assert status == 206 and body == data[:4]
        assert headers["content-range"] == f"bytes 0-3/{len(data)}"
        assert archive.is_file()

        suffix = await plugin.api_transfer_export_file(export_id)
        status, headers, body = await _call_asgi(suffix, {"Range": "bytes=-4"})
        assert status == 206 and body == data[-4:]

        invalid = await plugin.api_transfer_export_file(export_id)
        status, headers, body = await _call_asgi(invalid, {"Range": f"bytes={len(data) + 5}-"})
        assert status == 416 and headers["content-range"] == f"bytes */{len(data)}"
        assert archive.is_file()

        deleted = _json(await plugin.api_transfer_export_delete(export_id))
        assert deleted["status"] == "deleted"
        assert not archive.exists() and not archive.parent.exists()
        assert (await plugin.api_transfer_export_status(export_id)).status_code == 404
    finally:
        await plugin.terminate()


async def test_studio_export_selected_and_gallery_jobs(plugin_module, tmp_path):  # noqa: F811
    plugin = await _start(plugin_module, tmp_path)
    try:
        sea = (await plugin.api_studio_save({"name": "海边", "category": "scene", "prompt": "海边沙滩"}))["item"]
        await plugin.api_studio_save({"name": "白裙", "category": "clothing", "prompt": "白色连衣裙"})
        selected = await plugin.api_transfer_export_create({"kind": "studio", "ids": [sea["id"], sea["id"], "st_gone"]})
        assert selected.status_code == 202
        selected_id = _json(selected)["export_id"]
        assert (await _finish_export(plugin, selected_id))["status"] == "ready"
        archive = plugin._transfers.export_archive(selected_id)
        with zipfile.ZipFile(archive) as bundle:
            document = json.loads(bundle.read("studio.json"))
        assert [row["name"] for row in document["fragments"]] == ["海边"]
        assert _json(await plugin.api_transfer_export_delete(selected_id))["status"] == "deleted"

        for body in (
            {"kind": "studio", "ids": []},
            {"kind": "studio", "ids": "st_gone"},
            {"kind": "unknown"},
        ):
            response = await plugin.api_transfer_export_create(body)
            assert response.status_code == 400 and _json(response)["ok"] is False

        await _seed_gallery(plugin, prompt="a red fox", favorite=1)
        await _seed_gallery(plugin, task_id="t2", prompt="a blue fox", favorite=0)
        created = await plugin.api_transfer_export_create(
            {"kind": "gallery", "filters": {"q": "red fox", "favorite": 1, "sort": "new"}}
        )
        assert created.status_code == 202
        export_id = _json(created)["export_id"]
        assert (await _finish_export(plugin, export_id))["status"] == "ready"
        archive = plugin._transfers.export_archive(export_id)
        with zipfile.ZipFile(archive) as bundle:
            gallery_rows = json.loads(bundle.read("gallery.json"))
            metadata = json.loads(bundle.read("metadata.json"))
            media = [name for name in bundle.namelist() if name.startswith("media/")]
        assert [row["prompt"] for row in gallery_rows] == ["a red fox"]
        assert metadata["matched_count"] == 1 and len(media) == 1
        assert _json(await plugin.api_transfer_export_delete(export_id))["status"] == "deleted"

        bad = await plugin.api_transfer_export_create(
            {"kind": "gallery", "filters": {"date_from": "not-a-date"}}
        )
        assert bad.status_code == 422 and _json(bad)["ok"] is False
    finally:
        await plugin.terminate()


async def test_studio_export_job_cancel_and_failure_cleanup(plugin_module, tmp_path, monkeypatch):  # noqa: F811
    plugin = await _start(plugin_module, tmp_path)
    try:
        await plugin.api_studio_save({"name": "海边", "category": "scene", "prompt": "海边沙滩"})
        started = [False]

        def blocking(library, items, output, cancel_check=None):
            output.write(b"partial")
            started[0] = True
            while not cancel_check():
                time.sleep(0.01)
            raise transfers_mod.ExportCancelled("导出已取消")

        monkeypatch.setattr(plugin, "_studio_export_zip", blocking)
        created = await plugin.api_transfer_export_create({"kind": "studio"})
        export_id = _json(created)["export_id"]
        await _wait_until(lambda: started[0])
        assert _json(await plugin.api_transfer_export_delete(export_id))["status"] == "cancelled"
        await asyncio.gather(*list(plugin._export_tasks), return_exceptions=True)
        assert (await plugin.api_transfer_export_status(export_id)).status_code == 404
        assert not plugin._transfers.export_archive(export_id).exists()

        started[0] = False

        def failing(library, items, output, cancel_check=None):
            output.write(b"partial")
            raise OSError("synthetic export failure")

        monkeypatch.setattr(plugin, "_studio_export_zip", failing)
        created = await plugin.api_transfer_export_create({"kind": "studio"})
        failed_id = _json(created)["export_id"]
        await asyncio.gather(*list(plugin._export_tasks), return_exceptions=True)
        info = await _finish_export(plugin, failed_id)
        assert info["status"] == "failed" and info["error"] == "导出失败，请稍后重试"
        assert not plugin._transfers.export_archive(failed_id).exists()
        assert _json(await plugin.api_transfer_export_delete(failed_id))["status"] == "deleted"
        assert (await plugin.api_transfer_export_status(failed_id)).status_code == 404
    finally:
        await plugin.terminate()


async def test_gallery_export_job_cancel_stops_worker_and_cleans_up(plugin_module, tmp_path, monkeypatch):  # noqa: F811
    plugin = await _start(plugin_module, tmp_path)
    try:
        await _seed_gallery(plugin)
        started = [False]

        def blocking(store, out_path, cancel_check=None, **filters):
            Path(out_path).write_bytes(b"partial")
            started[0] = True
            while not cancel_check():
                time.sleep(0.01)
            raise transfers_mod.ExportCancelled("导出已取消")

        monkeypatch.setattr(plugin_module.gallery_export_mod, "export_gallery", blocking)
        created = await plugin.api_transfer_export_create({"kind": "gallery", "filters": {}})
        export_id = _json(created)["export_id"]
        await _wait_until(lambda: started[0])
        assert _json(await plugin.api_transfer_export_delete(export_id))["status"] == "cancelled"
        await asyncio.gather(*list(plugin._export_tasks), return_exceptions=True)
        assert (await plugin.api_transfer_export_status(export_id)).status_code == 404
        assert not plugin._transfers.export_archive(export_id).exists()
    finally:
        await plugin.terminate()


async def test_export_download_protects_archive_until_response_ends(plugin_module, tmp_path):  # noqa: F811
    plugin = await _start(plugin_module, tmp_path)
    try:
        await plugin.api_studio_save({"name": "海边", "category": "scene", "prompt": "海边沙滩"})
        created = await plugin.api_transfer_export_create({"kind": "studio"})
        export_id = _json(created)["export_id"]
        assert (await _finish_export(plugin, export_id))["status"] == "ready"

        response = await plugin.api_transfer_export_file(export_id)
        busy = await plugin.api_transfer_export_delete(export_id)
        assert busy.status_code == 409 and "正在下载" in _json(busy)["error"]
        assert plugin._transfers.export_archive(export_id).is_file()

        status, _headers, _body = await _call_asgi(response)
        assert status == 200
        deleted = _json(await plugin.api_transfer_export_delete(export_id))
        assert deleted["status"] == "deleted"
        assert not plugin._transfers.export_archive(export_id).exists()
    finally:
        await plugin.terminate()


async def test_studio_import_upload_id_json_and_incomplete_errors(plugin_module, tmp_path):  # noqa: F811
    plugin = await _start(plugin_module, tmp_path)
    try:
        document = {"fragments": [{"id": "st_json", "name": "白裙", "category_ours": "clothing", "prompt": "白色连衣裙"}]}
        raw = json.dumps(document, ensure_ascii=False).encode("utf-8")
        upload_id = _json(await plugin.api_transfer_upload_create({"filename": "presets.json", "size": len(raw)}))["upload_id"]
        half = len(raw) // 2
        await _put(plugin, upload_id, 0, raw[:half])

        incomplete = await plugin.api_studio_import({"upload_id": upload_id})
        assert incomplete.status_code == 409
        assert "还没传完" in _json(incomplete)["error"]
        assert incomplete.headers["X-Upload-Offset"] == str(half)

        await _put(plugin, upload_id, half, raw[half:])
        applied = _json(await plugin.api_studio_import({"upload_id": upload_id, "apply": True}))
        assert applied["ok"] is True and applied["imported"] == 1
        assert applied["items"][0]["name"] == "白裙"
        assert (await plugin.api_transfer_upload_status(upload_id)).status_code == 200
        assert _json(await plugin.api_transfer_upload_delete(upload_id))["deleted"] is True

        broken_raw = b"not a zip"
        broken_id = _json(await plugin.api_transfer_upload_create({"filename": "broken.zip", "size": len(broken_raw)}))["upload_id"]
        await _put(plugin, broken_id, 0, broken_raw)
        broken = _json(await plugin.api_studio_import({"upload_id": broken_id}))
        assert broken["ok"] is False and "压缩包" in broken["error"]
        assert _json(await plugin.api_transfer_upload_delete(broken_id))["deleted"] is True
    finally:
        await plugin.terminate()
