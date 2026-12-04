"""导出边界、关联关系、审计细节与失败处理测试。"""

import json
import zipfile

import pytest

from core import export as export_mod


def _image(path, payload=b"png-bytes"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _record(task_id="t1", *, status="succeeded", media=None, refs=None, created_at=1000):
    return {
        "task_id": task_id,
        "kind": "generate_image",
        "status": status,
        "prompt": "橘猫戴帽子",
        "final_prompt": "旧提示词",
        "provider": "requested",
        "chain": ["requested", "fallback"],
        "size": "1024x1024",
        "created_at": created_at,
        "started_at": created_at,
        "finished_at": created_at + 5,
        "extra": {"reference_images": [str(path) for path in (refs or [])], "image_params": {"quality": "high"}},
        "result": json.dumps({"media": [str(path) for path in (media or [])], "final_prompt": "一只戴蓝色帽子的橘猫"}),
    }


def _read_zip(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        payloads = {name: json.loads(archive.read(name)) for name in names if name.endswith(".json")}
    return names, payloads


def test_only_persistent_result_images_are_exported(tmp_path):
    media = _image(tmp_path / "gallery" / "a.png")
    reference = _image(tmp_path / "refs" / "person.png", b"private-reference")
    out = export_mod.export_records(tmp_path, tmp_path / "out.zip", task_records=[_record(media=[media], refs=[reference])], version="9.9.9")
    names, payloads = _read_zip(out)
    assert len([name for name in names if name.startswith("images/")]) == 1
    assert payloads["metadata.json"]["plugin_version"] == "9.9.9"
    task = payloads["tasks.json"][0]
    assert task["final_prompt"] == "一只戴蓝色帽子的橘猫"
    assert task["reference_count"] == 1
    assert "reference_images" not in task
    assert str(tmp_path) not in json.dumps(payloads)


def test_missing_images_and_write_warnings_are_in_final_metadata(tmp_path, monkeypatch):
    media = _image(tmp_path / "gallery" / "a.png")
    missing = tmp_path / "gallery" / "gone.png"
    original = zipfile.ZipFile.writestr

    def fail_image(self, name, payload, *args, **kwargs):
        # 条目可能以 ZipInfo 形式传入，两种形式都要能取出归档名称。
        target = getattr(name, "filename", name)
        if str(target).startswith("images/"):
            raise OSError("disk full")
        return original(self, name, payload, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "writestr", fail_image)
    out = export_mod.export_records(tmp_path, tmp_path / "out.zip", task_records=[_record(media=[media, missing])])
    names, payloads = _read_zip(out)
    assert names[-1] == "metadata.json"
    assert payloads["metadata.json"]["image_count"] == 0
    warnings = payloads["metadata.json"]["warnings"]
    assert any("写入图片失败" in notice for notice in warnings)
    assert any("gone.png" in notice for notice in warnings)
    assert payloads["tasks.json"][0]["media"] == []


def test_content_deduplication_preserves_all_task_and_item_associations(tmp_path):
    first = _image(tmp_path / "gallery" / "a.png")
    second = _image(tmp_path / "recovered" / "b.png")
    rows = [_record("one", media=[first]), _record("two", media=[second])]
    result = json.loads(rows[0]["result"])
    result["items"] = [{"index": 0, "state": "done", "media": [str(first)], "provider": "actual", "model": "image-model", "size": "800x600", "final_prompt": "实际子图提示词", "effective_image_params": {"n": 1}, "output": "4:3", "started_at": 1001, "finished_at": 1004}]
    rows[0]["result"] = result
    rows[0]["items"] = [{"index": 0, "prompt": "子图", "image_ref": "img-1"}]
    out = export_mod.export_records(tmp_path, tmp_path / "out.zip", task_records=rows)
    names, payloads = _read_zip(out)
    assert len([name for name in names if name.startswith("images/")]) == 1
    asset = payloads["metadata.json"]["images"][0]
    assert asset["associations"] == [{"task_id": "one", "item_index": None, "media_index": 0}, {"task_id": "one", "item_index": 0, "media_index": 0}, {"task_id": "two", "item_index": None, "media_index": 0}]
    detail = payloads["tasks.json"][0]["items"][0]
    assert detail["provider"] == "actual"
    assert detail["final_prompt"] == "实际子图提示词"
    assert detail["effective_image_params"] == {"n": 1}
    assert detail["image_ref"] == "img-1"
    assert detail["media"] == [asset["name"]]
    assert detail["started_at"] == 1001


def test_export_preserves_requested_and_effective_parameters(tmp_path):
    row = _record()
    row["result"] = {"provider": "fallback", "model": "m2", "size": "800x600", "final_prompt": "实际提示词", "effective_image_params": {"n": 2}, "output": "4:3"}
    out = export_mod.export_records(tmp_path, tmp_path / "out.zip", task_records=[row])
    _, payloads = _read_zip(out)
    task = payloads["tasks.json"][0]
    assert task["provider"] == "requested"
    assert task["result_provider"] == "fallback"
    assert task["image_params"] == {"quality": "high"}
    assert task["effective_image_params"] == {"n": 2}
    assert task["final_prompt"] == "实际提示词"
    assert task["result_size"] == "800x600"


@pytest.mark.parametrize("source", ["outside.png", "refs/person.png", "gallery/../../outside.png", "gallery/video.mp4", "gallery/audio.wav"])
def test_results_outside_image_roots_are_never_read(tmp_path, source):
    path = _image(tmp_path / source, b"secret")
    out = export_mod.export_records(tmp_path, tmp_path / "out.zip", task_records=[_record(media=[path])])
    names, payloads = _read_zip(out)
    assert not any(name.startswith("images/") for name in names)
    assert payloads["metadata.json"]["warnings"]
    assert str(path) not in json.dumps(payloads)


def test_resolved_link_target_cannot_escape_gallery(tmp_path, monkeypatch):
    outside = _image(tmp_path / "outside.png")
    link = tmp_path / "gallery" / "link.png"
    original = type(link).resolve

    def resolve(path, *args, **kwargs):
        return outside if path == link else original(path, *args, **kwargs)

    monkeypatch.setattr(type(link), "resolve", resolve)
    out = export_mod.export_records(tmp_path, tmp_path / "out.zip", task_records=[_record(media=[link])])
    _, payloads = _read_zip(out)
    assert payloads["metadata.json"]["image_count"] == 0


def test_without_images_does_not_read_any_source(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("source was read")

    monkeypatch.setattr(type(tmp_path), "read_bytes", forbidden)
    out = export_mod.export_records(tmp_path, tmp_path / "out.zip", task_records=[_record(media=[tmp_path / "gallery" / "missing.png"])], include_images=False, warnings=["数量上限截断"])
    names, payloads = _read_zip(out)
    assert names == ["tasks.json", "metadata.json"]
    assert payloads["metadata.json"]["image_count"] == 0
    assert payloads["metadata.json"]["warnings"] == ["数量上限截断"]


def test_dangerous_task_id_cannot_affect_archive_names(tmp_path):
    media = _image(tmp_path / "gallery" / "a.png")
    out = export_mod.export_records(tmp_path, tmp_path / "out.zip", task_records=[_record("../../etc/passwd", media=[media])])
    names, _ = _read_zip(out)
    assert all(".." not in name for name in names)
    assert all("/" not in name.removeprefix("images/") for name in names)


def test_existing_destination_is_never_overwritten_or_removed(tmp_path):
    target = tmp_path / "existing.zip"
    target.write_bytes(b"existing export")
    with pytest.raises(FileExistsError):
        export_mod.export_records(tmp_path, target, task_records=[_record()])
    assert target.read_bytes() == b"existing export"


def test_failed_archive_is_removed(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("cannot write archive")

    target = tmp_path / "out.zip"
    monkeypatch.setattr(zipfile.ZipFile, "writestr", fail)
    with pytest.raises(OSError, match="cannot write"):
        export_mod.export_records(tmp_path, target, task_records=[_record()])
    assert not target.exists()


def test_list_exportable_tasks_keeps_finished_records_in_time_order():
    rows = [_record("t3", status="failed", created_at=30), _record("t2", status="partial", created_at=20), _record("t1", created_at=10), _record("t4", status="queued", created_at=40)]
    assert [row["task_id"] for row in export_mod.list_exportable_tasks(rows)] == ["t1", "t2"]


def test_malformed_result_keeps_record_and_reports_warning(tmp_path):
    row = _record()
    row["result"] = "bad json"
    out = export_mod.export_records(tmp_path, tmp_path / "nested" / "deep" / "out.zip", task_records=[row])
    _, payloads = _read_zip(out)
    assert payloads["metadata.json"]["task_count"] == 1
    assert any("无法解析" in warning for warning in payloads["metadata.json"]["warnings"])
