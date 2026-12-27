"""全库图库原文件 ZIP：流式输出、安全路径和资源所有权。"""

# 测试参数会重新绑定同名 fixture；保留导入供 pytest 查找。
# ruff: noqa: F811

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from test_gallery_filters import PNG, _seed, store  # noqa: F401


def _export(store, out_path, **filters):
    return importlib.import_module("core.gallery_export").export_gallery(store, out_path, **filters)


def _manifest(archive, name):
    return json.loads(archive.read(name).decode("utf-8"))


def test_archive_contains_original_images_and_video_without_read_bytes(store, monkeypatch):
    image = _seed(store, "image", sid="历史会话", task_id="历史任务")
    video_bytes = b"\x00\x00\x00\x18ftypmp42" + b"original-video" * 10
    video = _seed(store, "video", kind="video", path=store.gallery_dir / "paid.mp4", data=video_bytes)
    missing = _seed(store, "missing")
    Path(missing["path"]).unlink()
    _seed(store, "archived", archived=True)
    out = store.data_dir / "exports" / "gallery.zip"

    def forbid_read_bytes(self):
        raise AssertionError("禁止整图 read_bytes")

    monkeypatch.setattr(Path, "read_bytes", forbid_read_bytes)
    assert _export(store, out) == out
    with ZipFile(out) as archive:
        records = _manifest(archive, "gallery.json")
        by_id = {record["id"]: record for record in records}
        assert set(by_id) == {"image", "video", "missing"}
        assert archive.read(by_id[image["id"]]["archive_path"]) == PNG
        assert archive.read(by_id[video["id"]]["archive_path"]) == video_bytes
        assert by_id["missing"]["archive_path"] is None
        assert by_id["missing"]["status"] == "missing"
        assert [record["id"] for record in _manifest(archive, "missing.json")] == ["missing"]
        metadata = _manifest(archive, "metadata.json")
        assert (metadata["matched_count"], metadata["media_count"], metadata["missing_count"]) == (3, 2, 1)
        assert "tasks.json" not in archive.namelist()
        encoded = json.dumps([records, metadata], ensure_ascii=False)
        assert str(store.data_dir) not in encoded
        assert all("path" not in record for record in records)
        assert by_id["image"]["sid"] == image["sid"]
        assert by_id["image"]["task_id"] == image["task_id"]
        for key, value in image.items():
            if key != "path":
                assert by_id["image"][key] == value
        assert by_id["image"]["filename"] == Path(image["path"]).name
    assert Path(image["path"]).is_file() and Path(video["path"]).is_file()


def test_archive_uses_all_matching_rows_and_the_same_literal_filters(store):
    for number in range(5):
        _seed(store, f"match-{number}", created_at=110 + number, model="历史%_", prompt="100%_ fox", task_id=f"provided-{number}")
    _seed(store, "wrong", created_at=115, model="different", prompt="100%_ fox", task_id="wrong")
    _seed(store, "archived", created_at=115, model="历史%_", prompt="100%_ fox", task_id="archived", archived=True)
    store.link_gallery_batch("selected", sid="s", task_ids=[*[f"provided-{n}" for n in range(5)], "wrong", "archived"])
    out = store.data_dir / "exports" / "filtered.zip"
    _export(store, out, query="100%_", model="历史%_", batch_id="selected", since=100, before=200, favorite=False, kind="image", sort="old")
    with ZipFile(out) as archive:
        records = _manifest(archive, "gallery.json")
        assert [record["id"] for record in records] == [f"match-{n}" for n in range(5)]
        assert all(record["batch_ids"] == ["selected"] for record in records)
        assert _manifest(archive, "metadata.json")["matched_count"] == 5


def test_archive_is_not_capped_by_the_old_five_hundred_record_page(store, monkeypatch):
    source = store.gallery_dir / "shared.png"
    source.write_bytes(PNG)
    for number in range(620):
        _seed(store, f"row-{number}", created_at=number, path=source)

    def forbidden_page(**kwargs):
        raise AssertionError("导出不能翻分页列表")

    monkeypatch.setattr(store, "search_gallery", forbidden_page)
    monkeypatch.setattr(store, "list_gallery", forbidden_page)
    out = store.data_dir / "exports" / "all.zip"
    _export(store, out)
    with ZipFile(out) as archive:
        assert _manifest(archive, "metadata.json")["media_count"] == 620
        assert len(_manifest(archive, "gallery.json")) == 620
        assert len([name for name in archive.namelist() if name.startswith("media/")]) == 620


def _stream_digest(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(65536), b""):
        digest.update(chunk)
    return digest.hexdigest()


def test_large_source_is_streamed_without_a_small_per_file_cap(store, monkeypatch):
    source = store.gallery_dir / "large.mp4"
    chunk = bytes(range(256)) * 256
    with source.open("wb") as stream:
        for _ in range(272):
            stream.write(chunk)
        stream.write(b"x")
    size = 17 * 1024 * 1024 + 1
    assert source.stat().st_size == size
    _seed(store, "large", kind="video", path=source, data=b"")
    with source.open("rb") as stream:
        expected_digest = _stream_digest(stream)
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("整文件读取不可用"))
    out = store.data_dir / "exports" / "large.zip"
    _export(store, out)
    with ZipFile(out) as archive:
        record = _manifest(archive, "gallery.json")[0]
        assert archive.getinfo(record["archive_path"]).file_size == size
        with archive.open(record["archive_path"]) as stream:
            assert _stream_digest(stream) == expected_digest
    assert source.stat().st_size == size


def test_only_gallery_and_recovered_roots_are_exportable(store):
    _seed(store, "allowed")
    _seed(store, "recovered", path=store.data_dir / "recovered" / "old.png")
    settings = _seed(store, "settings", path=store.data_dir / "settings.json", data=b"private-settings")
    _seed(store, "index", path=store.data_dir / "index.json", data=b"private-index")
    out = store.data_dir / "exports" / "safe.zip"
    _export(store, out)
    with ZipFile(out) as archive:
        records = _manifest(archive, "gallery.json")
        assert {r["id"] for r in records if r["status"] == "exported"} == {"allowed", "recovered"}
        assert {r["id"] for r in _manifest(archive, "missing.json")} == {"settings", "index"}
        assert all(b"private-settings" not in archive.read(name) for name in archive.namelist())
    assert Path(settings["path"]).read_bytes() == b"private-settings"


def test_resolved_path_escape_is_rejected_without_touching_os_timezone_or_acl(store, monkeypatch):
    escaped = _seed(store, "escape")
    source = Path(escaped["path"])
    outside = store.data_dir / "settings.json"
    outside.write_bytes(b"outside-private")
    original_resolve = Path.resolve

    def redirected(path, *args, **kwargs):
        return outside if path == source else original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", redirected)
    out = store.data_dir / "exports" / "escape.zip"
    _export(store, out)
    with ZipFile(out) as archive:
        assert _manifest(archive, "metadata.json")["media_count"] == 0
        assert _manifest(archive, "missing.json")[0]["id"] == "escape"
        assert not any(name.startswith("media/") for name in archive.namelist())
    assert outside.read_bytes() == b"outside-private"


def test_member_names_do_not_use_dangerous_ids_or_source_paths(store):
    _seed(store, "../../unsafe", task_id="../parent/escape", path=store.gallery_dir / "original.PNG")
    out = store.data_dir / "exports" / "names.zip"
    _export(store, out)
    with ZipFile(out) as archive:
        media = [name for name in archive.namelist() if name.startswith("media/")]
        assert len(media) == 1 and media[0].endswith(".PNG")
        assert ".." not in media[0] and "\\" not in media[0]


def test_exclusive_collision_preserves_existing_package_and_all_sources(store):
    source = _seed(store, "source")
    out = store.data_dir / "exports" / "collision.zip"
    out.parent.mkdir()
    out.write_bytes(b"existing-package")
    with pytest.raises(FileExistsError):
        _export(store, out)
    assert out.read_bytes() == b"existing-package"
    assert Path(source["path"]).read_bytes() == PNG
    assert sorted(path.name for path in out.parent.iterdir()) == ["collision.zip"]


def test_disappearance_before_member_start_is_a_missing_row_not_a_failed_package(store, monkeypatch):
    missing = _seed(store, "gone", created_at=100)
    kept = _seed(store, "kept", created_at=101)
    module = importlib.import_module("core.gallery_export")
    write_member = module._write_member

    def disappeared(archive, source, member, cancel_check):
        if Path(source) == Path(missing["path"]):
            raise FileNotFoundError("controlled disappearance before member start")
        return write_member(archive, source, member, cancel_check)

    monkeypatch.setattr(module, "_write_member", disappeared)
    out = store.data_dir / "exports" / "missing-before.zip"
    _export(store, out)
    with ZipFile(out) as archive:
        records = {item["id"]: item for item in _manifest(archive, "gallery.json")}
        metadata = _manifest(archive, "metadata.json")
        assert (metadata["matched_count"], metadata["media_count"], metadata["missing_count"]) == (2, 1, 1)
        assert records["gone"]["status"] == "missing" and records["gone"]["archive_path"] is None
        assert records["kept"]["status"] == "exported"
        assert _manifest(archive, "missing.json")[0]["reason"] == "原文件在开始写入前已缺失"
        assert archive.read(records["kept"]["archive_path"]) == PNG
    # 模拟消失只注入读失败，不删除测试源，明确导出本身不会删源。
    assert Path(missing["path"]).read_bytes() == PNG and Path(kept["path"]).read_bytes() == PNG


def test_disappearance_after_member_start_fails_the_whole_owned_package(store, monkeypatch):
    source = _seed(store, "source")
    out = store.data_dir / "exports" / "missing-after.zip"
    out.parent.mkdir()
    existing = out.parent / "existing.zip"
    existing.write_bytes(b"old-package")
    module = importlib.import_module("core.gallery_export")
    write_member = module._write_member

    def disappeared(archive, source, member, cancel_check):
        write_member(archive, source, member, cancel_check)
        raise FileNotFoundError("controlled disappearance after member start")

    monkeypatch.setattr(module, "_write_member", disappeared)
    with pytest.raises(FileNotFoundError, match="controlled disappearance after member start"):
        _export(store, out)
    assert not out.exists() and existing.read_bytes() == b"old-package"
    assert Path(source["path"]).read_bytes() == PNG
    assert sorted(path.name for path in out.parent.iterdir()) == ["existing.zip"]


@pytest.mark.parametrize("target", ["media", "gallery.json", "missing.json"])
def test_write_failure_after_start_removes_only_this_owned_output(store, monkeypatch, target):
    source = _seed(store, "source")
    out = store.data_dir / "exports" / "failed.zip"
    out.parent.mkdir()
    existing = out.parent / "existing.zip"
    existing.write_bytes(b"old")
    module = importlib.import_module("core.gallery_export")
    write_member = module._write_member

    def broken_member(archive, source, member, cancel_check):
        result = write_member(archive, source, member, cancel_check)
        if target == "media":
            raise OSError("controlled write failure after member start")
        return result

    monkeypatch.setattr(module, "_write_member", broken_member)
    if target != "media":
        write = ZipFile.write

        def broken(self, filename, arcname=None, *args, **kwargs):
            result = write(self, filename, arcname, *args, **kwargs)
            if arcname == target:
                raise OSError("controlled write failure after member start")
            return result

        monkeypatch.setattr(ZipFile, "write", broken)
    with pytest.raises(OSError, match="controlled write failure"):
        _export(store, out)
    assert not out.exists() and existing.read_bytes() == b"old"
    assert Path(source["path"]).read_bytes() == PNG
    assert sorted(path.name for path in out.parent.iterdir()) == ["existing.zip"]


def test_export_closes_its_snapshot_iterator_when_a_member_write_fails(store, monkeypatch):
    _seed(store, "source")
    original_iterator = store.iter_gallery
    closed = []

    def tracked(**kwargs):
        iterator = original_iterator(**kwargs)
        try:
            yield from iterator
        finally:
            iterator.close()
            closed.append(True)

    monkeypatch.setattr(store, "iter_gallery", tracked)
    monkeypatch.setattr(ZipFile, "write", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("member I/O failed")))
    with pytest.raises(OSError, match="member I/O failed"):
        _export(store, store.data_dir / "exports" / "failed.zip")
    assert closed == [True]


def test_empty_filtered_result_has_empty_manifests_and_no_task_records(store):
    _seed(store, "other", model="other")
    out = store.data_dir / "exports" / "empty.zip"
    _export(store, out, model="not-found")
    with ZipFile(out) as archive:
        assert set(archive.namelist()) == {"gallery.json", "missing.json", "metadata.json"}
        assert _manifest(archive, "gallery.json") == []
        assert _manifest(archive, "missing.json") == []
        assert _manifest(archive, "metadata.json")["matched_count"] == 0


def _owned_output_case(store, name):
    """每场使用独立新包、旧包和真实源，失败不得碰旧包或源。"""
    source = _seed(store, "owner-source")
    output = store.data_dir / "exports" / f"{name}.zip"
    output.parent.mkdir()
    old = output.parent / "old.zip"
    old.write_bytes(b"unchanged-old-package")
    return Path(source["path"]), output, old


def _track_owned_output(monkeypatch, output, *, fault="", error_type=RuntimeError):
    """包装真正排他创建的句柄；不提供文件上下文管理特殊方法。"""
    original_path_open = Path.open
    original_unlink = Path.unlink
    handles, modes, events = [], [], []

    class TrackedOutput:
        def __init__(self, raw):
            self.raw = raw

        def __getattr__(self, name):
            return getattr(self.raw, name)

        def tell(self):
            if fault == "tell":
                raise error_type("永久注入：ZIP 构造期 tell 在排他创建后失败")
            return self.raw.tell()

        def close(self):
            self.raw.close()
            events.append("close")
            if fault == "file-close":
                raise OSError("永久注入：文件 close 在实际关闭后失败")

    # 3.10 的 pathlib 在导入时就把 io.open 绑进 _NormalAccessor，改 io.open 抓不到
    # Path.open；直接包 Path.open 才能在每个版本都看到这次排他创建。
    def tracked_open(self, mode="r", *args, **kwargs):
        if self == output and mode in {"xb", "x+b", "wb", "w+b"}:
            modes.append(mode)
            if fault == "before-open":
                raise OSError("永久注入：排他创建前失败")
            raw = original_path_open(self, mode, *args, **kwargs)
            handles.append(raw)
            return TrackedOutput(raw)
        return original_path_open(self, mode, *args, **kwargs)

    def closed_before_unlink(path, *args, **kwargs):
        if path == output:
            assert handles and all(handle.closed for handle in handles), "清包前必须关闭本次句柄"
            events.append("unlink")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked_open)
    monkeypatch.setattr(Path, "unlink", closed_before_unlink)
    return handles, modes, events


def _assert_owned_failure(source, output, old, handles, modes, events):
    try:
        assert len(handles) == 1 and modes == ["x+b"]
        assert source.read_bytes() == PNG
        assert old.read_bytes() == b"unchanged-old-package"
        assert all(handle.closed for handle in handles)
        assert not output.exists(), "排他创建后失败必须回收本次新包"
        assert events.index("close") < events.index("unlink")
        assert sorted(path.name for path in output.parent.iterdir()) == ["old.zip"]
    finally:
        # 红阶段也释放测试自己的句柄；不删除或覆盖任何红阶段物证。
        for handle in handles:
            handle.close()


def test_exclusive_creation_failure_does_not_claim_or_remove_an_output(store, monkeypatch):
    source, output, old = _owned_output_case(store, "before-open")
    handles, modes, events = _track_owned_output(monkeypatch, output, fault="before-open")
    with pytest.raises(OSError, match="排他创建前失败"):
        _export(store, output)
    assert handles == [] and events == []
    assert modes and modes[0] == "x+b" and set(modes) <= {"x+b", "xb"}
    assert not output.exists()
    assert source.read_bytes() == PNG and old.read_bytes() == b"unchanged-old-package"
    assert sorted(path.name for path in output.parent.iterdir()) == ["old.zip"]


def test_success_uses_one_exclusive_handle_without_file_context_dunders(store, monkeypatch):
    source, output, old = _owned_output_case(store, "one-handle")
    handles, modes, events = _track_owned_output(monkeypatch, output)
    assert _export(store, output) == output
    assert len(handles) == 1 and modes == ["x+b"]
    assert all(handle.closed for handle in handles) and "unlink" not in events
    with ZipFile(output) as archive:
        record = _manifest(archive, "gallery.json")[0]
        assert archive.read(record["archive_path"]) == PNG
        assert _manifest(archive, "metadata.json")["media_count"] == 1
    assert source.read_bytes() == PNG and old.read_bytes() == b"unchanged-old-package"


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_real_constructor_tell_failure_reclaims_owned_package_after_close(store, monkeypatch, error_type):
    source, output, old = _owned_output_case(store, "constructor-tell")
    handles, modes, events = _track_owned_output(monkeypatch, output, fault="tell", error_type=error_type)
    with pytest.raises(error_type, match="ZIP 构造期 tell 在排他创建后失败"):
        _export(store, output)
    _assert_owned_failure(source, output, old, handles, modes, events)


def test_archive_enter_failure_closes_owned_file_and_reclaims_package(store, monkeypatch):
    source, output, old = _owned_output_case(store, "enter")
    handles, modes, events = _track_owned_output(monkeypatch, output)
    module = importlib.import_module("core.gallery_export")

    def broken_enter(self):
        raise RuntimeError("永久注入：ZIP enter 失败")

    monkeypatch.setattr(module._GalleryZipFile, "__enter__", broken_enter)
    with pytest.raises(RuntimeError, match="ZIP enter 失败"):
        _export(store, output)
    _assert_owned_failure(source, output, old, handles, modes, events)


@pytest.mark.parametrize("target", ["zip-close", "file-close"])
def test_close_failure_reclaims_owned_package_only_after_real_file_close(store, monkeypatch, target):
    source, output, old = _owned_output_case(store, target)
    handles, modes, events = _track_owned_output(monkeypatch, output, fault=target)
    module = importlib.import_module("core.gallery_export")
    if target == "zip-close":
        original_close = module._GalleryZipFile.close

        def broken_close(self):
            was_open = self.fp is not None
            original_close(self)
            if was_open:
                raise OSError("永久注入：ZIP close 在实际收尾后失败")

        monkeypatch.setattr(module._GalleryZipFile, "close", broken_close)
    with pytest.raises(OSError, match="close 在实际"):
        _export(store, output)
    _assert_owned_failure(source, output, old, handles, modes, events)


def test_exclusive_collision_does_not_acquire_or_unlink_existing_output(store, monkeypatch):
    source, output, old = _owned_output_case(store, "owned-collision")
    output.write_bytes(b"existing-output")
    handles, modes, events = _track_owned_output(monkeypatch, output)
    with pytest.raises(FileExistsError):
        _export(store, output)
    assert handles == [] and events == []
    assert modes and modes[0] == "x+b" and set(modes) <= {"x+b", "xb"}
    assert output.read_bytes() == b"existing-output"
    assert source.read_bytes() == PNG and old.read_bytes() == b"unchanged-old-package"
    assert sorted(path.name for path in output.parent.iterdir()) == ["old.zip", "owned-collision.zip"]
