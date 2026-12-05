"""图库多批次关联、准确证据和媒体登记所有权的回归。"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest

from core.image_store import ImageStore
from test_gallery_filters import PNG, _seed, store


def _save(store, *, sid="s", task_id="original", model="原模型", prompt="原提示词", batch_id="", dedupe=False):
    return asyncio.run(store.save_image(
        PNG, provider_id="原连接", model=model, size="1x1", sid=sid,
        task_id=task_id, prompt=prompt, batch_id=batch_id, dedupe=dedupe,
    ))


def _links(store):
    return [tuple(row) for row in store._execute(
        "SELECT image_id,batch_id FROM image_batch_links ORDER BY image_id,batch_id"
    ).fetchall()]


def test_dedupe_registers_multiple_batches_without_rewriting_metadata(store):
    path = _save(store, batch_id="batch-a", dedupe=True)
    before = store.list_gallery()[0]
    store.set_favorite(before["id"], True)
    before = store.get(before["id"])
    assert _save(store, batch_id="batch-b", task_id="new-task", model="新模型", prompt="新提示词", dedupe=True) == path
    assert _save(store, batch_id="batch-b", dedupe=True) == path
    assert store.get(before["id"]) == before
    assert _links(store) == [(before["id"], "batch-a"), (before["id"], "batch-b")]
    assert store.search_gallery(batch_id="batch-b")[1] == 1
    assert path.read_bytes() == PNG


def test_dedupe_scopes_each_sid_including_the_empty_sid(store):
    paths = {sid: _save(store, sid=sid, batch_id=f"batch-{sid}", dedupe=True) for sid in ("a", "b", "")}
    assert len(set(paths.values())) == 3
    assert _save(store, sid="", batch_id="empty-second", dedupe=True) == paths[""]
    rows, total = store.search_gallery(batch_id="empty-second")
    assert total == 1 and rows[0]["sid"] == ""
    assert store.search_gallery(batch_id="batch-a")[1] == 1
    assert store.search_gallery(batch_id="batch-b")[1] == 1


def test_batch_links_survive_reopening_and_exist_without_recent_memory(store):
    _save(store, batch_id="persistent", dedupe=True)
    asyncio.run(store.close())
    reopened = ImageStore(store.data_dir, {})
    try:
        assert reopened.recent_images("s") == []
        assert reopened.search_gallery(batch_id="persistent")[1] == 1
        assert reopened.gallery_filter_options()["batches"] == ["persistent"]
    finally:
        asyncio.run(reopened.close())


def test_batch_exists_condition_does_not_duplicate_rows_or_counts(store):
    row = _seed(store, "shared", task_id="parent-0")
    assert store.link_gallery_batch("first", sid="s", task_ids=["parent-0"]) == 1
    assert store.link_gallery_batch("second", sid="s", paths=[row["path"]]) == 1
    assert store.link_gallery_batch("second", sid="s", task_ids=["parent-0"], paths=[row["path"]]) == 0
    rows, total = store.search_gallery(batch_id="second", offset=0, limit=1)
    assert [item["id"] for item in rows] == ["shared"]
    assert total == 1
    assert list(store.iter_gallery(batch_id="second"))[0]["batch_ids"] == ["first", "second"]


def test_old_evidence_is_exact_sid_and_provided_ids_not_a_guessed_prefix(store):
    _seed(store, "parent", task_id="parent")
    _seed(store, "child", task_id="parent-0")
    frame = _seed(store, "frame-name", task_id="parent-frame", kind="image")
    _seed(store, "frame-kind", task_id="parent-frame-0", kind="frame")
    _seed(store, "not-numeric", task_id="parent-extra")
    _seed(store, "lookalike", task_id="parent-0-more")
    _seed(store, "wrong-sid", task_id="parent-0", sid="other")
    assert store.link_gallery_batch(
        "parent", sid="s", task_ids=["parent", "parent-0", "parent-frame", "parent-frame-0"],
        paths=[frame["path"]],
    ) == 2
    assert {row["id"] for row in store.search_gallery(batch_id="parent")[0]} == {"parent", "child"}


def test_path_evidence_handles_videos_and_empty_sid_without_global_fallback(store):
    empty = _seed(store, "empty", sid="")
    _seed(store, "other", sid="other", path=empty["path"])
    source = store.gallery_dir / "old.mp4"
    source.write_bytes("原视频".encode("utf-8"))
    asyncio.run(store.register_video(source, provider_id="p", model="v", size="", sid="", task_id="old-video"))
    video = next(row for row in store.list_gallery() if row["kind"] == "video")
    before = [store.get("empty"), store.get(video["id"])]
    assert store.link_gallery_batch("evidence", sid="", paths=[Path(empty["path"]).parent / "." / Path(empty["path"]).name, source]) == 2
    assert {row["id"] for row in store.search_gallery(batch_id="evidence")[0]} == {"empty", video["id"]}
    assert [store.get("empty"), store.get(video["id"])] == before


def test_large_evidence_sets_and_long_ids_are_not_truncated(store):
    source = store.gallery_dir / "shared.png"
    source.write_bytes(PNG)
    long_parent = "证据父" + "x" * 800
    task_ids = [f"{long_parent}:{number}" for number in range(650)]
    for number, task_id in enumerate(task_ids):
        _seed(store, f"row-{number}", task_id=task_id, path=source)
    assert store.link_gallery_batch(long_parent, sid="s", task_ids=task_ids) == 650
    assert store.link_gallery_batch(long_parent, sid="s", task_ids=task_ids) == 0
    assert store.search_gallery(batch_id=long_parent)[1] == 650


def _reject_links(store):
    store._execute(
        "CREATE TRIGGER reject_gallery_link BEFORE INSERT ON image_batch_links "
        "WHEN NEW.batch_id = 'blocked' BEGIN SELECT RAISE(ABORT, 'offline link failure'); END"
    )


def test_new_image_and_first_link_roll_back_together_and_clean_only_new_files(store):
    _reject_links(store)
    with pytest.raises(sqlite3.IntegrityError, match="offline link failure"):
        _save(store, batch_id="blocked")
    assert store.list_gallery() == []
    assert _links(store) == []
    assert list(store.gallery_dir.iterdir()) == []
    assert list(store.thumb_dir.iterdir()) == []
    assert list(store.preview_dir.iterdir()) == []
    _save(store, batch_id="good")
    assert store.search_gallery(batch_id="good")[1] == 1


def test_failed_dedupe_link_preserves_registered_source_and_metadata(store):
    path = _save(store, batch_id="good", dedupe=True)
    before = store.list_gallery()[0]
    _reject_links(store)
    with pytest.raises(sqlite3.IntegrityError, match="offline link failure"):
        _save(store, batch_id="blocked", task_id="new", model="new", dedupe=True)
    assert store.get(before["id"]) == before
    assert path.read_bytes() == PNG
    assert _links(store) == [(before["id"], "good")]


def test_video_commit_and_first_link_precede_callback_and_cleanup_cancellation(store, monkeypatch):
    source = store.gallery_dir / "registered.mp4"
    source.write_bytes("原视频".encode("utf-8"))
    seen = []

    def registered():
        rows, total = store.search_gallery(batch_id="video-batch")
        assert total == 1 and rows[0]["kind"] == "video"
        assert source.is_file()
        seen.append("registered")

    async def interrupted_cleanup():
        assert seen == ["registered"]
        raise asyncio.CancelledError

    monkeypatch.setattr(store, "cleanup", interrupted_cleanup)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(store.register_video(
            source, provider_id="p", model="v", size="", sid="s", task_id="v-task",
            batch_id="video-batch", on_registered=registered,
        ))
    assert seen == ["registered"]
    assert store.search_gallery(batch_id="video-batch")[1] == 1
    assert source.read_bytes() == "原视频".encode("utf-8")


def test_failed_video_link_keeps_caller_source_and_does_not_transfer_ownership(store):
    _reject_links(store)
    source = store.gallery_dir / "unregistered.mp4"
    source.write_bytes("调用方暂存视频".encode("utf-8"))
    seen = []
    with pytest.raises(sqlite3.IntegrityError, match="offline link failure"):
        asyncio.run(store.register_video(
            source, provider_id="p", model="v", size="", sid="s", task_id="v-task",
            batch_id="blocked", on_registered=lambda: seen.append(True),
        ))
    assert seen == [] and store.list_gallery() == [] and _links(store) == []
    assert source.read_bytes() == "调用方暂存视频".encode("utf-8")


def test_legacy_execute_two_argument_fault_injection_remains_effective(store, monkeypatch):
    original = store._execute

    def fail_insert(sql, params=()):
        if sql.lstrip().startswith("INSERT INTO images"):
            raise RuntimeError("legacy insert failure")
        return original(sql, params)

    monkeypatch.setattr(store, "_execute", fail_insert)
    with pytest.raises(RuntimeError, match="legacy insert failure"):
        asyncio.run(store.save_image(PNG, provider_id="p", model="m", size="", sid="", task_id="t"))
    assert store.list_gallery() == [] and list(store.gallery_dir.iterdir()) == []
    source = store.gallery_dir / "caller.mp4"
    source.write_bytes(b"caller")
    with pytest.raises(RuntimeError, match="legacy insert failure"):
        asyncio.run(store.register_video(source, provider_id="p", model="m", size="", sid="", task_id="t"))
    assert source.read_bytes() == b"caller"


def test_foreign_key_cascade_tracks_real_deletion_and_preserves_favorites(store):
    keep = _seed(store, "keep", favorite=True, task_id="keep")
    drop = _seed(store, "drop", task_id="drop")
    _seed(store, "later", task_id="later")
    assert store.link_gallery_batch("group", sid="s", task_ids=["keep", "drop", "later"]) == 3
    assert store.delete_many(["keep", "drop"]) == {"deleted": 1, "skipped": 1}
    assert _links(store) == [("keep", "group"), ("later", "group")]
    assert Path(keep["path"]).exists() and not Path(drop["path"]).exists()
    assert not store.delete("keep")
    assert store.delete("later")
    assert _links(store) == [("keep", "group")]
    assert store._execute("PRAGMA foreign_keys").fetchone()[0] == 1
    with pytest.raises(sqlite3.IntegrityError):
        store._execute("INSERT INTO image_batch_links VALUES (?,?,?)", ("missing", "bad", 1.0))
    assert store.get("keep") is not None


def test_cleanup_rechecks_favorite_and_cascades_only_deleted_rows(store):
    first = _seed(store, "first", created_at=1, task_id="first")
    _seed(store, "second", created_at=2, task_id="second")
    _seed(store, "third", created_at=3, task_id="third")
    store.link_gallery_batch("cleanup", sid="s", task_ids=["first", "second", "third"])
    selected = [("first", first["path"])]
    store.set_favorite("first", True)
    store._delete_many(selected)
    assert Path(first["path"]).is_file()
    store.update_config({"gallery": {"max_count": 1}})
    store.cleanup_sync()
    assert _links(store) == [("first", "cleanup"), ("third", "cleanup")]


def test_filter_options_drop_archive_only_batches_but_keep_persistent_links(store):
    _seed(store, "active", task_id="a")
    _seed(store, "archived", task_id="b", archived=True)
    store.link_gallery_batch("visible", sid="s", task_ids=["a"])
    store.link_gallery_batch("hidden", sid="s", task_ids=["b"])
    assert store.gallery_filter_options()["batches"] == ["visible"]
    assert _links(store) == [("active", "visible"), ("archived", "hidden")]
