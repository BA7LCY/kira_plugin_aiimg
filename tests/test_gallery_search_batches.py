"""搜索返回的持久批次投影、分页预算和同锁读取专项。"""
from __future__ import annotations

import asyncio
import math
import sqlite3
import threading

import pytest

from core.image_store import ImageStore

LEGACY_FIELDS = (
    "id", "path", "kind", "created_at", "favorite", "archived", "provider",
    "model", "size", "sid", "task_id", "prompt", "bytes", "digest",
)
INSERT_IMAGE = (
    "INSERT INTO images (" + ",".join(LEGACY_FIELDS) + ") "
    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
)


@pytest.fixture
def store(tmp_path):
    """每例独占离线 SQLite，不读取真实图库或调用生成服务。"""
    value = ImageStore(tmp_path / "data", {})
    yield value
    asyncio.run(value.close())


def _record(store, image_id, **changes):
    row = dict(zip(LEGACY_FIELDS, (
        image_id, str(store.gallery_dir / f"{image_id}.png"), "image", 100.0,
        0, 0, "历史连接", "  原模型%_'  ", "512x512", "s", "task-no-guess-0",
        "字面 100%_ 提示词", 123, f"digest-{image_id}",
    )))
    row.update(changes)
    return row


def _seed(store, image_id, **changes):
    row = _record(store, image_id, **changes)
    store._execute(INSERT_IMAGE, tuple(row[name] for name in LEGACY_FIELDS))
    return row


def _link(store, image_id, *batches):
    for batch in batches:
        store._execute(
            "INSERT OR IGNORE INTO image_batch_links VALUES (?,?,?)",
            (image_id, batch, 1.0),
        )


def _assert_projection(row, original, batches):
    assert {name: row[name] for name in LEGACY_FIELDS} == original
    assert row["batch_ids"] == batches
    assert set(row) == {*LEGACY_FIELDS, "batch_ids"}


def _search(store, **filters):
    """旧副本安全回退原搜索，增强入口存在时验证同一份投影断言。"""
    return getattr(store, "search_gallery_with_batches", store.search_gallery)(**filters)


class _ProbeLock:
    """为真实不可重入锁记录持有线程与每次临界区编号。"""
    def __init__(self, lock):
        self.lock = lock
        self.serial = 0
        self.depth = 0
        self.active_epoch = None
        self.owner = None

    def __enter__(self):
        self.lock.acquire()
        if self.depth == 0:
            self.serial += 1
            self.active_epoch = self.serial
            self.owner = threading.get_ident()
        self.depth += 1
        return self

    def __exit__(self, *_):
        self.depth -= 1
        if self.depth == 0:
            self.active_epoch = None
            self.owner = None
        self.lock.release()

    def locked(self):
        return self.lock.locked()


class _ProbeCursor:
    def __init__(self, cursor, probe, sql, params):
        self.cursor = cursor
        self.probe = probe
        self.sql = sql
        self.params = params

    def fetchall(self):
        self.probe.mark("fetchall", self.sql, self.params)
        return self.cursor.fetchall()

    def fetchone(self):
        self.probe.mark("fetchone", self.sql, self.params)
        return self.cursor.fetchone()

    def fetchmany(self, size=None):
        self.probe.mark("fetchmany", self.sql, self.params, size=size)
        return self.cursor.fetchmany() if size is None else self.cursor.fetchmany(size)

    def close(self):
        self.probe.mark("close", self.sql, self.params)
        return self.cursor.close()

    def __getattr__(self, name):
        return getattr(self.cursor, name)


class _ProbeConnection:
    """只审计真实 SQL，不替换查询结果；超出旧变量预算立即报错。"""
    def __init__(self, connection, lock, *, reject_links=False):
        self.connection = connection
        self.lock = lock
        self.reject_links = reject_links
        self.events = []

    def mark(self, action, sql, params, **extra):
        owner = threading.get_ident() == self.lock.owner
        self.events.append({
            "action": action, "sql": sql, "params": tuple(params),
            "epoch": self.lock.active_epoch if owner else None, **extra,
        })

    def execute(self, sql, params=()):
        self.mark("execute", sql, params)
        if "FROM image_batch_links" in sql:
            assert len(params) <= 500, "关联查询超过旧 SQLite 变量安全预算"
            if self.reject_links:
                raise sqlite3.OperationalError("受控关联读取失败")
        return _ProbeCursor(self.connection.execute(sql, params), self, sql, params)

    def __getattr__(self, name):
        return getattr(self.connection, name)


def _probe(store, monkeypatch, **options):
    lock = _ProbeLock(store._lock)
    probe = _ProbeConnection(store._db, lock, **options)
    monkeypatch.setattr(store, "_lock", lock)
    monkeypatch.setattr(store, "_db", probe)
    return probe


def test_original_search_contract_remains_exactly_fourteen_fields(store):
    original = _seed(store, "legacy", prompt="100%_ 旧提示词")
    _link(store, "legacy", "persistent")
    rows, total = store.search_gallery(query="100%_")
    assert total == 1
    assert rows == [original]
    assert len(rows[0]) == 14
    assert "batch_ids" not in rows[0]


def test_enhanced_filter_keywords_preserve_unknown_keyword_rejection(store):
    with pytest.raises(TypeError):
        _search(store, unsupported_filter=True)


@pytest.mark.parametrize("kind", ["image", "video", "frame"])
@pytest.mark.parametrize("sid", ["s", "", "other"])
def test_search_projects_sorted_persistent_batches_without_changing_legacy_fields(store, kind, sid):
    linked = _seed(store, "linked", kind=kind, sid=sid, created_at=100.0)
    empty = _seed(store, "empty", kind=kind, sid=sid, created_at=101.0)
    batches = ["批次-z", "批次-a", "  原批次%_'  ", "批次-a"]
    _link(store, "linked", *batches)
    rows, total = _search(store, sort="old")
    assert total == 2
    assert [row["id"] for row in rows] == ["linked", "empty"]
    _assert_projection(rows[0], linked, sorted(set(batches)))
    _assert_projection(rows[1], empty, [])
    assert store.get("linked") == linked
    assert store.get("empty") == empty


def test_batch_filter_projects_all_links_and_preserves_full_filter_count(store):
    selected = "批次%_'"
    originals = {}
    for number in range(5):
        image_id = f"match-{number}"
        originals[image_id] = _seed(store, image_id, created_at=110.0 + number)
        _link(store, image_id, "更早批次", selected, "更晚批次")
    exclusions = {
        "wrong-model": {"model": "原模型Xa'"},
        "wildcard": {"prompt": "字面 100Xa 提示词"},
        "too-old": {"created_at": 99.0},
        "too-new": {"created_at": 200.0},
        "archived": {"archived": 1},
        "video": {"kind": "video"},
        "favorite": {"favorite": 1},
    }
    for image_id, changes in exclusions.items():
        _seed(store, image_id, created_at=115.0, **{
            name: value for name, value in changes.items() if name != "created_at"
        }) if "created_at" not in changes else _seed(store, image_id, **changes)
        _link(store, image_id, selected)
    _seed(store, "not-associated", created_at=115.0, task_id=selected)
    rows, total = _search(store,
        batch_id=selected, offset=2, limit=2, query="100%_", kind="image",
        favorite=False, since=100.0, before=200.0,
        model="  原模型%_'  ", sort="old",
    )
    assert total == 5
    assert [row["id"] for row in rows] == ["match-2", "match-3"]
    for row in rows:
        _assert_projection(row, originals[row["id"]], sorted(["更早批次", selected, "更晚批次"]))


@pytest.mark.parametrize("sort,offset,limit,expected", [
    ("old", 1, 2, ["b", "c"]),
    ("new", 1, 2, ["c", "b"]),
    ("OLD", -2, 1, ["a"]),
    ("unknown", 0, 1, ["d"]),
    ("old", 99, 0, ["a", "b", "c", "d"]),
    ("old", 2, -1, ["a", "b", "c", "d"]),
    ("new", 99, 2, []),
    (None, 1.9, 2.7, ["c", "b"]),
    (17, -2.9, 1.9, ["d"]),
])
def test_projection_preserves_rowid_ties_sort_and_limit_offset(store, sort, offset, limit, expected):
    originals = {name: _seed(store, name, created_at=200.0) for name in "abcd"}
    _link(store, "b", "b-2", "b-1")
    rows, total = _search(store, sort=sort, offset=offset, limit=limit)
    assert total == 4
    assert [row["id"] for row in rows] == expected
    for row in rows:
        _assert_projection(row, originals[row["id"]], ["b-1", "b-2"] if row["id"] == "b" else [])


@pytest.mark.parametrize("returned", [0, 1, 500, 501, 1005])
def test_association_sql_is_bounded_and_only_reads_returned_page_ids(store, monkeypatch, returned):
    originals = [_record(store, f"row-{number:04d}", prompt="page-target") for number in range(1005)]
    with store._lock:
        store._db.executemany(INSERT_IMAGE, [
            tuple(row[name] for name in LEGACY_FIELDS) for row in originals
        ])
        store._db.executemany("INSERT INTO image_batch_links VALUES (?,?,?)", [
            (row["id"], "persisted", 1.0) for row in originals
        ])
        store._db.commit()
    _seed(store, "unrelated", prompt="not-target")
    _link(store, "unrelated", "must-not-scan")
    probe = _probe(store, monkeypatch)
    offset = 2000 if returned == 0 else 3
    limit = 10 if returned == 0 else (0 if returned == 1005 else returned)
    rows, total = _search(store, query="page-target", sort="old", offset=offset, limit=limit)
    assert total == 1005
    assert len(rows) == returned
    expected_rows = originals if limit == 0 else originals[offset:offset + limit]
    assert [row["id"] for row in rows] == [row["id"] for row in expected_rows]
    for row, original in zip(rows, expected_rows):
        _assert_projection(row, original, ["persisted"])
    queries = [event for event in probe.events if event["action"] == "execute"]
    assert len(queries) == 2 + math.ceil(returned / 500)
    links = [event for event in queries if "FROM image_batch_links" in event["sql"]]
    assert len(links) == math.ceil(returned / 500)
    assert [value for event in links for value in event["params"]] == [row["id"] for row in rows]
    for event in links:
        assert "WHERE image_id IN (" in event["sql"]
        assert "ORDER BY image_id, batch_id" in event["sql"]
        assert 1 <= len(event["params"]) <= 500
        assert "must-not-scan" not in event["params"]


def test_rows_count_and_every_link_chunk_are_read_in_one_lock_epoch(store, monkeypatch):
    original = _seed(store, "many-links")
    batches = [f"batch-{number:04d}" for number in range(1201)]
    with store._lock:
        store._db.executemany("INSERT INTO image_batch_links VALUES (?,?,?)", [
            ("many-links", batch, 1.0) for batch in reversed(batches)
        ])
        store._db.commit()
    probe = _probe(store, monkeypatch)
    rows, total = _search(store)
    assert total == 1
    _assert_projection(rows[0], original, batches)
    assert probe.events
    assert all(event["epoch"] is not None for event in probe.events)
    assert len({event["epoch"] for event in probe.events}) == 1
    fetches = [event for event in probe.events if event["action"] == "fetchmany"]
    assert len(fetches) >= 4
    assert all(1 <= event["size"] <= 500 for event in fetches)
    assert any(event["action"] == "close" and "FROM image_batch_links" in event["sql"]
               for event in probe.events)
    assert not store._lock.locked()


def test_search_uses_exact_persistent_sid_evidence_and_keeps_foreign_key_behavior(store):
    empty = _seed(store, "empty-sid", sid="", task_id="same-task")
    other = _seed(store, "other-sid", sid="other", task_id="same-task")
    assert store.link_gallery_batch("evidence", sid="", task_ids=["same-task"]) == 1
    rows, total = _search(store, sort="old")
    assert total == 2
    _assert_projection(rows[0], empty, ["evidence"])
    _assert_projection(rows[1], other, [])
    assert store._execute("PRAGMA foreign_keys").fetchone()[0] == 1
    with pytest.raises(sqlite3.IntegrityError):
        store._execute("INSERT INTO image_batch_links VALUES (?,?,?)", ("missing", "bad", 1.0))
    assert store.get("empty-sid") == empty
    assert store.get("other-sid") == other


def test_projection_is_read_only_and_persistent_after_reopening(store):
    original = _seed(store, "persistent", sid="", archived=1)
    _link(store, "persistent", "z", "a")
    assert _search(store) == ([], 0)
    asyncio.run(store.close())
    reopened = ImageStore(store.data_dir, {})
    try:
        assert reopened.recent_images("") == []
        rows, total = _search(reopened, include_archived=True)
        assert total == 1
        _assert_projection(rows[0], original, ["a", "z"])
        assert reopened.get("persistent") == original
        assert [tuple(row) for row in reopened._execute(
            "SELECT image_id,batch_id,linked_at FROM image_batch_links ORDER BY batch_id"
        ).fetchall()] == [("persistent", "a", 1.0), ("persistent", "z", 1.0)]
    finally:
        asyncio.run(reopened.close())


def test_failed_link_read_releases_the_lock_without_modifying_registered_rows(store, monkeypatch):
    original = _seed(store, "safe")
    _link(store, "safe", "persisted")
    with monkeypatch.context() as patch:
        _probe(store, patch, reject_links=True)
        with pytest.raises(sqlite3.OperationalError, match="受控关联读取失败"):
            _search(store)
        assert not store._lock.locked()
    assert store.get("safe") == original
    rows, total = _search(store)
    assert total == 1
    _assert_projection(rows[0], original, ["persisted"])


@pytest.mark.parametrize("sort,offset,limit", [(None, 1.9, 2.7), (17, -2.9, 1.9)])
def test_enhanced_projection_matches_original_search_for_coerced_filters(store, sort, offset, limit):
    """直接以真实旧入口对照增强入口，不猜分页或强制转换后的期望。"""
    for name in "abcd":
        _seed(store, f"parity-{name}", created_at=200.0, prompt="parity-control")
    _link(store, "parity-c", "z", "a")
    filters = {"sort": sort, "offset": offset, "limit": limit, "query": "parity-control"}
    original_rows, original_total = store.search_gallery(**filters)
    projected_rows, projected_total = _search(store, **filters)
    assert projected_total == original_total == 4
    assert [row["id"] for row in projected_rows] == [row["id"] for row in original_rows]
    assert all(len(row) == 14 and "batch_ids" not in row for row in original_rows)
    assert [{name: value for name, value in row.items() if name != "batch_ids"}
            for row in projected_rows] == original_rows
