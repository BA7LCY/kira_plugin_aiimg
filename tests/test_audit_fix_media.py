"""M01/M02/M03/M05/M06 最小修复回归；网络行为全部使用离线合成响应。"""
from __future__ import annotations

import asyncio
import base64
from dataclasses import replace
import re
import struct
import threading

import aiohttp
import pytest

from core import studio, video_file
from core.image_store import ImageStore
from core.memory import ImageMemory
from core.net import URLFetchPolicy

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def draft(name, **extra):
    return studio.build_fragment({"name": name, "category": "scene", "prompt": name, **extra})


def test_m01_media_reference_after_20000_is_available_and_lazy():
    index = {f"images/unrelated-{i}.png": 1 for i in range(20000)}
    index["images/referenced.png"] = 25 * 1024 * 1024
    reads = []
    media = studio.LazyMedia(index, lambda name: reads.append(name) or b"image")
    assert "images/referenced.png" in media
    assert len(media) == 20001
    assert reads == []
    assert media.size("images/referenced.png") == 25 * 1024 * 1024
    assert media.get("images/referenced.png") == b"image"
    assert reads == ["images/referenced.png"]


def test_m01_preview_alias_after_20000_keeps_close_once():
    index = {f"images/{i}.png": 1 for i in range(20000)}
    index["previews/source.png"] = 3
    closed = []
    media = studio.LazyMedia(index, lambda name: b"png" if name == "previews/source.png" else b"", close=lambda: closed.append(True))
    preview = media.preview_index()
    assert preview.get("source") == b"png"
    preview.close()
    media.close()
    assert closed == [True]


@pytest.mark.parametrize("category", ["style", "scene"])
def test_m03_export_import_keeps_aliases_and_matching(category):
    item = draft("主名", category=category, aliases=["别名", "另一个名字"])
    document = studio.export_document([item])
    exported = (document["presets"] or document["fragments"])[0]
    assert exported["aliases"] == list(item.aliases)
    restored = studio.plan_import(document, []).items[0]
    assert restored.names() == item.names()
    assert studio.find_mentions("使用别名画风和别名场景", [restored])


async def test_m02_stale_snapshot_cannot_overwrite_intervening_edit(tmp_path):
    library = studio.StudioLibrary(tmp_path)
    original = library.add(draft("原素材"))
    old, revision = library.snapshot()
    resumed = asyncio.Event()
    async def importing():
        await resumed.wait()
        with pytest.raises(studio.StudioConflictError):
            library.replace_all([*old, draft("导入素材")], expected_revision=revision)
    task = asyncio.create_task(importing())
    fresh = library.add(draft("并发新增"))
    before = library.path.read_bytes()
    resumed.set()
    await task
    assert library.path.read_bytes() == before
    assert library.items() == [original, fresh]


def test_m02_current_snapshot_commits_and_reload_invalidates(tmp_path):
    library = studio.StudioLibrary(tmp_path)
    items, revision = library.snapshot()
    library.replace_all([*items, draft("新素材")], expected_revision=revision)
    _, old_revision = library.snapshot()
    library.reload()
    with pytest.raises(studio.StudioConflictError):
        library.replace_all([], expected_revision=old_revision)
    assert len(library.items()) == 1


def test_m02_owned_cleanup_never_removes_a_concurrent_reference(tmp_path):
    library = studio.StudioLibrary(tmp_path)
    path = library.write_image("own", PNG, "png")
    owned = draft("待导入", image=path)
    _, revision = library.snapshot()
    library.add(draft("别人新增", image=path))
    with pytest.raises(studio.StudioConflictError):
        library.replace_all([owned], expected_revision=revision)
    library.delete_image(owned)
    assert library.resolve_image(path).is_file()
    another = library.write_image("own", PNG, "png")
    assert another != path
    library.delete_image(replace(owned, image=another))
    assert library.resolve_image(path).is_file()
    assert not library.resolve_image(another).exists()


async def test_m06_save_and_remember_same_content_preserves_both_sessions(tmp_path):
    store = ImageStore(tmp_path, {})
    memory = ImageMemory(tmp_path / "memory.sqlite3")
    async def save(sid, task):
        return await store.save_image(PNG, provider_id=sid, model="m", size="1x1", sid=sid, task_id=task, prompt=task, dedupe=True)
    try:
        a = await save("A", "task-A")
        ref_a = memory.remember([a], sid="A", task_id="task-A", prompt="原提示词")[0]
        row_a = store.find_by_path(a, sid="A")
        store.set_favorite(row_a["id"], True)
        b = await save("B", "task-B")
        ref_b = memory.remember([b], sid="B", task_id="task-B")[0]
        assert memory.resolve(ref_a, sid="A") == str(a)
        assert ref_a != ref_b
        assert a != b
        assert store.find_by_path(b, sid="B")["task_id"] == "task-B"
        assert store.find_by_path(a, sid="A")["favorite"] == 1
        assert memory.latest(sid="A")[0]["task_id"] == "task-A"
        assert await save("B", "second-B") == b
        assert len(store.list_gallery()) == 2
    finally:
        memory.close()
        await store.close()


@pytest.mark.parametrize("first_sid, second_sid", [("A", "B"), ("", "B"), ("A", "")])
def test_m06_same_path_deduplication_is_scoped(tmp_path, first_sid, second_sid):
    path = tmp_path / "same.png"
    path.write_bytes(PNG)
    with ImageMemory(tmp_path / "memory.sqlite3") as memory:
        old = memory.remember([path], sid=first_sid, task_id="old", prompt="原描述")[0]
        new = memory.remember([path], sid=second_sid, task_id="new")[0]
        assert old != new
        assert memory.resolve(old, sid=first_sid) == str(path)
        assert memory.find_by_path(path, sid=first_sid, scoped=bool(first_sid)) is not None
        assert memory.remember([path], sid=second_sid) == [new]
        rows = memory.latest(scoped=False, limit=10)
        assert next(row for row in rows if row["ref"] == old)["task_id"] == "old"


def box(kind, payload):
    return struct.pack(">I4s", len(payload) + 8, kind) + payload


def video(payload=b"abcdefghijklmnop"):
    handler = box(b"hdlr", b"\0" * 8 + b"vide" + b"\0" * 12)
    return box(b"ftyp", b"isom") + box(b"moov", box(b"trak", box(b"mdia", handler))) + box(b"mdat", payload)


class Response:
    def __init__(self, status, headers, body, fail=False):
        self.status, self.headers, self.body, self.fail = status, headers, body, fail
        self.content = self
    async def __aenter__(self):
        return self
    async def __aexit__(self, *args):
        return False
    async def iter_chunked(self, size):
        yield self.body
        if self.fail:
            raise aiohttp.ClientPayloadError("合成断线")


class Session:
    def __init__(self, responder):
        self.responder, self.requests = responder, []
    def get(self, url, *, headers=None, **kwargs):
        request = dict(headers or {})
        self.requests.append(request)
        return self.responder(request)


@pytest.fixture
def offline(monkeypatch):
    async def allow(*args, **kwargs):
        return None
    monkeypatch.setattr(video_file, "ensure_url_allowed", allow)
    monkeypatch.setattr(video_file, "ensure_peer_allowed", allow)
    monkeypatch.setattr(video_file, "_RANGE_CHUNK", 24)
    monkeypatch.setattr(video_file, "_RANGE_THRESHOLD", 24)
    monkeypatch.setattr(video_file.asyncio, "sleep", allow)


@pytest.mark.parametrize("next_tag", ['"v-b"', "", 'W/"v-a"'])
async def test_m05_changed_entity_is_rejected_not_mixed(tmp_path, offline, next_tag):
    payload = video()
    def responder(headers):
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", headers["Range"])
        start, end = map(int, match.groups())
        tag = '"v-a"' if start == 0 else next_tag
        return Response(206, {"Content-Range": f"bytes {start}-{end}/{len(payload)}", "ETag": tag}, payload[start:end+1])
    session = Session(responder)
    target = tmp_path / "mixed.part"
    with pytest.raises(ValueError, match="版本"):
        await video_file._download_ranges(session, "https://media.invalid/a.mp4", target, len(payload), {}, 1000, URLFetchPolicy())
    assert not target.exists()
    assert not list(tmp_path.glob("*.part.*"))


async def test_m05_stable_entity_uses_conditional_ranges(tmp_path, offline):
    payload = video()
    def responder(headers):
        start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", headers["Range"]).groups())
        return Response(206, {"Content-Range": f"bytes {start}-{end}/{len(payload)}", "ETag": '"stable"'}, payload[start:end+1])
    session = Session(responder)
    target = tmp_path / "valid.part"
    await video_file._download_ranges(session, "https://media.invalid/a.mp4", target, len(payload), {}, 1000, URLFetchPolicy())
    assert target.read_bytes() == payload
    assert len(session.requests) >= 2
    assert all(req.get("If-Range") == '"stable"' for req in session.requests[1:])
    video_file.validate_video_file(target)


@pytest.mark.parametrize("tag", ["", 'W/"weak"'])
async def test_m05_unreliable_entity_downloads_one_complete_stream(tmp_path, offline, tag):
    payload = video()
    def responder(headers):
        if headers.get("Range"):
            start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", headers["Range"]).groups())
            return Response(206, {"Content-Range": f"bytes {start}-{end}/{len(payload)}", "ETag": tag, "Last-Modified": "Sun, 22 Nov 2026 10:00:00 GMT"}, payload[start:end+1])
        return Response(200, {"Content-Length": str(len(payload))}, payload)
    session = Session(responder)
    target = tmp_path / "valid.part"
    await video_file._download_ranges(session, "https://media.invalid/a.mp4", target, len(payload), {}, 1000, URLFetchPolicy())
    assert target.read_bytes() == payload
    assert sum(bool(req.get("Range")) for req in session.requests) == 1
    assert not session.requests[-1].get("Range")


async def test_m05_unknown_entity_retry_restarts_instead_of_resuming(tmp_path, offline):
    payload = video()
    calls = []
    def responder(headers):
        calls.append(headers)
        if len(calls) == 1:
            return Response(200, {}, payload[:24], fail=True)
        if headers.get("Range"):
            start = int(headers["Range"][6:-1])
            return Response(206, {"Content-Range": f"bytes {start}-{len(payload)-1}/{len(payload)}"}, payload[start:])
        return Response(200, {"Content-Length": str(len(payload))}, payload)
    target = tmp_path / "valid.part"
    await video_file._download_stream(Session(responder), "https://media.invalid/a.mp4", target, URLFetchPolicy(), {}, 1000)
    assert not calls[1].get("Range")
    assert target.read_bytes() == payload


def test_m01_actual_large_media_is_not_capped(tmp_path):
    payload = PNG + b"\0" * (25 * 1024 * 1024)
    library = studio.StudioLibrary(tmp_path)
    media = studio.LazyMedia({"images/large.png": len(payload)}, lambda name: payload)
    path = library.write_image("large", media.get("images/large.png"), "png")
    assert library.resolve_image(path).read_bytes() == payload


@pytest.mark.parametrize("first_sid, second_sid", [("", "B"), ("A", "")])
async def test_m06_save_exact_empty_session_isolation(tmp_path, first_sid, second_sid):
    store = ImageStore(tmp_path, {})
    async def save(sid):
        return await store.save_image(PNG, provider_id="p", model="m", size="1x1", sid=sid, task_id="t", dedupe=True)
    try:
        first = await save(first_sid)
        second = await save(second_sid)
        assert first != second
        assert await save(second_sid) == second
        assert len(store.list_gallery()) == 2
    finally:
        await store.close()


@pytest.mark.parametrize("next_tag", ['"same"', '"changed"', ""])
async def test_m05_stream_retry_requires_same_strong_entity(tmp_path, offline, next_tag):
    payload = video()
    calls = []
    def responder(headers):
        calls.append(headers)
        if len(calls) == 1:
            return Response(200, {"ETag": '"same"'}, payload[:24], fail=True)
        assert headers["Range"] == "bytes=24-"
        assert headers["If-Range"] == '"same"'
        return Response(206, {"ETag": next_tag, "Content-Range": f"bytes 24-{len(payload)-1}/{len(payload)}"}, payload[24:])
    target = tmp_path / "resumed.part"
    downloading = video_file._download_stream(Session(responder), "https://media.invalid/v.mp4", target, URLFetchPolicy(), {}, 1000)
    if next_tag == '"same"':
        await downloading
        assert target.read_bytes() == payload
    else:
        with pytest.raises(ValueError, match="版本"):
            await downloading
        assert target.read_bytes() == payload[:24]


async def test_f3_registration_hands_off_ownership_before_cleanup_cancellation(tmp_path, monkeypatch):
    store = ImageStore(tmp_path, {})
    path = store.gallery_dir / "owned.mp4"
    path.write_bytes(video())
    owned = []
    def registered():
        row = store.list_gallery()[0]
        assert row["path"] == str(path.resolve())
        assert row["kind"] == "video"
        assert row["sid"] == "s"
        owned.append(True)
    async def cancelled_cleanup():
        assert owned == [True]
        raise asyncio.CancelledError()
    monkeypatch.setattr(store, "cleanup", cancelled_cleanup)
    try:
        with pytest.raises(asyncio.CancelledError):
            await store.register_video(path, provider_id="p", model="m", size="s", sid="s", task_id="t", on_registered=registered)
        assert path.read_bytes() == video()
        assert store.list_gallery()[0]["task_id"] == "t"
    finally:
        await store.close()


async def test_m05_cancelled_anchor_waits_for_write_then_cleans_parts(tmp_path, offline, monkeypatch):
    payload = video()
    started, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    from pathlib import Path
    write_bytes = Path.write_bytes
    def blocked_write(path, data):
        if path.name.endswith(".part.00000"):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(timeout=5)
        return write_bytes(path, data)
    monkeypatch.setattr(Path, "write_bytes", blocked_write)
    def responder(headers):
        start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", headers["Range"]).groups())
        return Response(206, {"ETag": '"stable"', "Content-Range": f"bytes {start}-{end}/{len(payload)}"}, payload[start:end+1])
    downloading = asyncio.create_task(video_file._download_ranges(Session(responder), "https://media.invalid/a.mp4", tmp_path / "cancel.part", len(payload), {}, 1000, URLFetchPolicy()))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        downloading.cancel()
        await loop.run_in_executor(None, lambda: None)
        assert not downloading.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await downloading
        assert list(tmp_path.iterdir()) == []
    finally:
        release.set()
        if not downloading.done():
            downloading.cancel()
            await asyncio.gather(downloading, return_exceptions=True)


@pytest.mark.parametrize("tag", ["", '"stable"'])
@pytest.mark.parametrize("kind", ["incomplete_total", "longer_than_interval", "shorter_than_interval", "longer_than_full_entity", "content_length_mismatch"])
async def test_serial_206_rejects_incomplete_entity_or_inconsistent_lengths(tmp_path, offline, monkeypatch, tag, kind):
    payload = video()
    body = payload
    total = len(payload)
    end = total - 1
    declared = total
    if kind == "incomplete_total":
        total += 32
    elif kind == "longer_than_interval":
        end -= 1
    elif kind == "shorter_than_interval":
        total += 32
        end = total - 1
    elif kind == "longer_than_full_entity":
        body += box(b"free", b"")
        declared = len(body)
    else:
        declared -= 1
    # 响应本身是可通过容器检查的字节，不能依赖容器校验替代 HTTP 完整性。
    proof = tmp_path / "valid-container.mp4"
    proof.write_bytes(body)
    video_file.validate_video_file(proof)
    directory = tmp_path / "download"
    directory.mkdir()
    session = Session(lambda headers: Response(206, {"Content-Range": f"bytes 0-{end}/{total}", "Content-Length": str(declared), "ETag": tag}, body))
    async def current():
        return session
    monkeypatch.setattr(video_file, "current_session", current)
    with pytest.raises((ValueError, RuntimeError)):
        await video_file.download_video("https://media.invalid/serial.mp4", directory, URLFetchPolicy(), parallel=False)
    assert list(directory.iterdir()) == []


@pytest.mark.parametrize("tag", ["", '"stable"'])
async def test_serial_206_accepts_one_complete_response_without_requiring_etag(tmp_path, offline, monkeypatch, tag):
    payload = video()
    session = Session(lambda headers: Response(206, {"Content-Range": f"bytes 0-{len(payload)-1}/{len(payload)}", "Content-Length": str(len(payload)), "ETag": tag}, payload))
    async def current():
        return session
    monkeypatch.setattr(video_file, "current_session", current)
    path = await video_file.download_video("https://media.invalid/serial.mp4", tmp_path, URLFetchPolicy(), parallel=False)
    assert path.read_bytes() == payload
    assert len(session.requests) == 1
    assert not list(tmp_path.glob("*.part*"))


@pytest.mark.parametrize("tag", ["", '"stable"'])
async def test_serial_206_replaces_disconnected_prefix_without_known_identity(tmp_path, offline, monkeypatch, tag):
    payload = video()
    def respond(headers):
        if len(session.requests) == 1:
            return Response(200, {}, payload[:24], fail=True)
        return Response(206, {"Content-Range": f"bytes 0-{len(payload)-1}/{len(payload)}", "Content-Length": str(len(payload)), "ETag": tag}, payload)
    session = Session(respond)
    async def current():
        return session
    monkeypatch.setattr(video_file, "current_session", current)
    path = await video_file.download_video("https://media.invalid/serial.mp4", tmp_path, URLFetchPolicy(), parallel=False)
    assert path.read_bytes() == payload
    assert len(session.requests) == 2
    assert not session.requests[1].get("Range")
    assert not session.requests[1].get("If-Range")
    assert not list(tmp_path.glob("*.part*"))
