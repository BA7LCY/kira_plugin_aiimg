"""持久任务号绑定的边界：精确 SID、全部输出、父子证据和读取器收尾。"""

from __future__ import annotations

import asyncio
import json
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.gallery_history import gallery_batch_id, restore_gallery_batch_links
from core.image_store import ImageStore
from test_gallery_filters import PNG, _seed, store


KINDS = ("generate_image", "edit_image", "generate_selfie", "generate_image_batch", "generate_video")


def _record(task_id, kind, sid, result=None, extra=None):
    return SimpleNamespace(
        task_id=task_id, kind=kind, sid=sid, result=result,
        extra={} if extra is None else extra, status="interrupted",
    )


def _all(store):
    with closing(store.iter_gallery(include_archived=True)) as reader:
        return {row["id"]: row for row in reader}


@pytest.mark.parametrize("sid", ["exact-sid", ""], ids=["scoped", "empty"])
@pytest.mark.parametrize("kind", KINDS)
def test_all_media_task_kinds_restore_exact_own_number_without_metadata_changes(store, kind, sid):
    task_id = "known-" + kind
    row = _seed(store, "own-output", task_id=task_id, sid=sid, favorite=True, model="  old-model  ")
    record = _record(task_id, kind, sid, json.dumps({"caption": "private-task-only"}))
    before_record = vars(record).copy()
    assert restore_gallery_batch_links(store, iter((record,))) == 1
    assert store.get(row["id"]) == row
    assert vars(record) == before_record
    assert _all(store)[row["id"]]["batch_ids"] == [task_id]
    selected, count = store.search_gallery(batch_id=task_id)
    assert count == len(selected) == 1 and selected[0]["id"] == row["id"]
    assert row["path"] and PNG == Path(row["path"]).read_bytes()


@pytest.mark.parametrize("sid", ["exact-sid", ""], ids=["scoped", "empty"])
@pytest.mark.parametrize("kind", KINDS)
def test_result_media_keeps_all_outputs_and_prior_aliases_but_not_frame_or_other_sid(store, kind, sid):
    task_id = "new-" + kind
    first = _seed(store, "prior-image", task_id="old-task", sid=sid, favorite=True)
    second = _seed(store, "prior-video", task_id="old-video", sid=sid, kind="video")
    frame = _seed(store, "input-frame", task_id=task_id + "-frame", sid=sid, kind="frame")
    other = _seed(store, "other-session", task_id="old-cross", sid="other-sid")
    assert store.link_gallery_batch("prior-batch", sid=sid, paths=(first["path"],)) == 1
    rows = (first, second, frame, other)
    before = {row["id"]: store.get(row["id"]) for row in rows}
    record = _record(task_id, kind, sid, {"media": [row["path"] for row in rows]})
    before_record = vars(record).copy()
    assert restore_gallery_batch_links(store, (record,)) == 2
    result = _all(store)
    assert set(result[first["id"]]["batch_ids"]) == {"prior-batch", task_id}
    assert result[second["id"]]["batch_ids"] == [task_id]
    assert result[frame["id"]]["batch_ids"] == result[other["id"]]["batch_ids"] == []
    assert {row["id"]: store.get(row["id"]) for row in rows} == before
    assert vars(record) == before_record
    assert store.search_gallery(batch_id=task_id)[1] == 2


@pytest.mark.parametrize("sid", ["exact-sid", ""], ids=["scoped", "empty"])
def test_only_real_batch_parent_and_ascii_numeric_children_in_the_same_sid_are_linked(store, sid):
    parent = "known-parent"
    own = _seed(store, "own", task_id=parent, sid=sid)
    zero = _seed(store, "zero", task_id=parent + "-0", sid=sid)
    numbered = _seed(store, "numbered", task_id=parent + "-12", sid=sid)
    archived = _seed(store, "archived-child", task_id=parent + "-3", sid=sid, archived=True)
    _seed(store, "similar", task_id=parent + "-0suffix", sid=sid)
    _seed(store, "unicode-index", task_id=parent + "-١", sid=sid)
    _seed(store, "nested-prefix", task_id=parent + "-1-0", sid=sid)
    _seed(store, "frame", task_id=parent + "-frame", sid=sid)
    _seed(store, "wrong-parent", task_id="other-parent-0", sid=sid)
    _seed(store, "wrong-sid", task_id=parent + "-1", sid="other-sid")
    before = {row["id"]: store.get(row["id"]) for row in _all(store).values()}
    record = _record(parent, "generate_image_batch", sid)
    assert restore_gallery_batch_links(store, (record,)) == 4
    wanted = {row["id"] for row in (own, zero, numbered, archived)}
    selected, count = store.search_gallery(batch_id=parent, include_archived=True)
    assert count == 4 and {row["id"] for row in selected} == wanted
    assert store.search_gallery(batch_id=parent)[1] == 3
    assert store.gallery_filter_options()["batches"] == [parent]
    assert {key: store.get(key) for key in before} == before


@pytest.mark.parametrize("kind", ["generate_image", "edit_image", "generate_selfie", "generate_video"])
def test_ordinary_number_never_claims_numbered_children_without_a_batch_parent(store, kind):
    own = _seed(store, "own", task_id="single", sid="s")
    _seed(store, "looks-like-child", task_id="single-0", sid="s")
    assert restore_gallery_batch_links(store, (_record("single", kind, "s"),)) == 1
    selected, count = store.search_gallery(batch_id="single")
    assert count == 1 and selected[0]["id"] == own["id"]


@pytest.mark.parametrize("kind,task_id", [("find_image", "ordinary"), ("frame", "ordinary"), ("generate_selfie", "video-frame")])
def test_non_media_or_intermediate_frame_has_no_directory_number_or_unnecessary_gallery_scan(store, monkeypatch, kind, task_id):
    _seed(store, "own", task_id=task_id, sid="s")
    def forbidden_scan(**kwargs):
        raise AssertionError("no batch parent: do not start a gallery snapshot")
    monkeypatch.setattr(store, "iter_gallery", forbidden_scan)
    assert restore_gallery_batch_links(store, (_record(task_id, kind, "s"),)) == 0
    assert store._execute("SELECT COUNT(*) FROM image_batch_links").fetchone()[0] == 0


def test_restoration_is_idempotent_and_persistent_without_recent_reference_memory(store):
    row = _seed(store, "old", task_id="old-task", sid="")
    before = store.get(row["id"])
    record = _record("new-edit", "edit_image", "", {"media": [row["path"]]})
    assert restore_gallery_batch_links(store, (record,)) == 1
    assert restore_gallery_batch_links(store, (record,)) == 0
    assert store.get(row["id"]) == before
    asyncio.run(store.close())
    reopened = ImageStore(store.data_dir, {})
    try:
        selected, count = reopened.search_gallery(batch_id="new-edit")
        assert count == 1 and selected[0]["id"] == row["id"]
        assert reopened.recent_images("") == []
    finally:
        asyncio.run(reopened.close())


@pytest.mark.parametrize("sid", ["exact-sid", ""], ids=["scoped", "empty"])
@pytest.mark.parametrize("kind", ["generate_image", "generate_image_batch"])
def test_long_proven_task_numbers_are_not_truncated(store, kind, sid):
    task_id = "e" * 901
    row = _seed(store, "output", task_id=task_id + ("-0" if kind == "generate_image_batch" else ""), sid=sid)
    assert restore_gallery_batch_links(store, (_record(task_id, kind, sid),)) == 1
    assert _all(store)[row["id"]]["batch_ids"] == [task_id]
    assert store.search_gallery(batch_id=task_id)[1] == 1


class _ClosingRecords:
    def __init__(self, values):
        self.reader = iter(values)
        self.closed = False
    def __iter__(self):
        return self
    def __next__(self):
        return next(self.reader)
    def close(self):
        self.closed = True


def test_task_reader_is_closed_when_exact_link_write_fails(store, monkeypatch):
    reader = _ClosingRecords((_record("task", "edit_image", "s"),))
    def fail_link(*args, **kwargs):
        raise OSError("fixture link failure")
    monkeypatch.setattr(store, "link_gallery_batch", fail_link)
    with pytest.raises(OSError, match="fixture link failure"):
        restore_gallery_batch_links(store, reader)
    assert reader.closed is True


def test_both_readers_are_closed_when_numeric_child_link_fails(store, monkeypatch):
    _seed(store, "child", task_id="parent-0", sid="s")
    records = _ClosingRecords((_record("parent", "generate_image_batch", "s"),))
    original_iter = store.iter_gallery
    original_link = store.link_gallery_batch
    closed = []
    def tracked_iter(**kwargs):
        reader = original_iter(**kwargs)
        try:
            yield from reader
        finally:
            reader.close()
            closed.append(True)
    def fail_child(*args, **kwargs):
        if kwargs.get("task_ids") == ("parent-0",):
            raise OSError("fixture child link failure")
        return original_link(*args, **kwargs)
    monkeypatch.setattr(store, "iter_gallery", tracked_iter)
    monkeypatch.setattr(store, "link_gallery_batch", fail_child)
    with pytest.raises(OSError, match="fixture child link failure"):
        restore_gallery_batch_links(store, records)
    assert records.closed is True and closed == [True]


@pytest.mark.parametrize("result", [None, "not-json", "[]", {"caption": "private"}, {"media": "not-a-list"}, {"media": {"path": "not-a-list"}}, {"media": [1, None, {"path": "not-a-path"}]}, {"media": []}])
def test_bad_optional_media_never_guesses_a_second_output_but_keeps_exact_own_evidence(store, result):
    own = _seed(store, "own", task_id="task", sid="s")
    _seed(store, "unrelated", task_id="other-task", sid="s")
    assert restore_gallery_batch_links(store, (_record("task", "generate_image", "s", result),)) == 1
    selected, count = store.search_gallery(batch_id="task")
    assert count == 1 and selected[0]["id"] == own["id"]


@pytest.mark.parametrize("kind,task_id,extra,parent,expected", [
    ("generate_image", "own", {}, "", "own"),
    ("edit_image", "own", {}, "", "own"),
    ("generate_selfie", "own", {}, "", "own"),
    ("generate_video", "own", {}, "different", "own"),
    ("generate_image_batch", "own", {}, "", "own"),
    ("generate_image_batch", "parent-0", {"_gallery_parent_task_id": "parent"}, "", "parent"),
    ("generate_image_batch", "parent-0", {"_gallery_parent_task_id": "other"}, "parent", "parent"),
    ("generate_image_batch", "own", [], "", "own"),
    ("generate_selfie", "video-frame", {}, "video", ""),
    ("frame", "video", {}, "video", ""),
    ("find_image", "own", {}, "", ""),
    ("generate_image", "", {}, "", ""),
])
def test_new_generation_number_uses_trusted_parent_and_never_an_intermediate_frame(kind, task_id, extra, parent, expected):
    assert gallery_batch_id(_record(task_id, kind, "s", extra=extra), parent_task_id=parent) == expected
