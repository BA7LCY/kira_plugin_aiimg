"""画廊批次历史：仅直接 Core，使用真实 SQLite 读连接核对快照与回收。"""
from __future__ import annotations

import inspect
import json
import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from urllib.parse import parse_qs, urlsplit

import pytest

import core.task_store as task_store_module
from core.task_store import TaskRecord, TaskStore


_MEDIA_KINDS = (
    "generate_image", "edit_image", "generate_selfie",
    "generate_image_batch", "generate_video",
)
_STATES = (
    "queued", "running", "succeeded", "partial", "failed",
    "cancelled", "interrupted", "legacy_state",
)
_READER_ERROR = "注入真实 reader 边界错误"


@pytest.fixture
def store(tmp_path):
    instance = TaskStore(tmp_path)
    try:
        yield instance
    finally:
        instance.close()


def _records(count: int) -> list[TaskRecord]:
    return [
        TaskRecord(
            task_id=f"history-{index:05d}",
            kind=_MEDIA_KINDS[index % len(_MEDIA_KINDS)],
            sid=f"原始会话-{index % 3}", session_type="synthetic",
            user_id=f"测试用户-{index % 4}", prompt=f"历史提示词-{index}",
            provider=f"测试模型-{index % 2}",
            status=_STATES[(index // len(_MEDIA_KINDS)) % len(_STATES)],
            result=json.dumps({"media": [f"图库/{index}.png"]}, ensure_ascii=False),
            error=f"原始错误-{index}", created_at=index,
            started_at=index + 1, finished_at=index + 2,
            chain=["测试连接", "测试预设"],
            prompt_layers=[{"source": "测试", "text": f"原始分层-{index}"}],
            final_prompt=f"最终提示词-{index}", size="640x480",
            extra={"batch_task_id": "原始父号", "frame_role": "未解析", "number": index},
            owner="原始持有者", lease_until=index + 0.25,
            delivery_state="unknown", delivery_attempts=3, attempts=7,
        )
        for index in range(count)
    ]


def _save_records(store: TaskStore, records: list[TaskRecord]) -> None:
    """合成完整历史行；单事务批量写入，避免大样本逐行提交拖慢测试。"""
    payloads = [record.to_dict() for record in records]
    if not payloads:
        return
    columns = tuple(payloads[0])
    values = [
        tuple(
            json.dumps(payload[key], ensure_ascii=False)
            if key in {"chain", "prompt_layers", "extra"} else payload[key]
            for key in columns
        )
        for payload in payloads
    ]
    store._db.execute("BEGIN")
    try:
        store._db.executemany(
            f"INSERT INTO tasks ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
            values,
        )
        store._db.commit()
    except BaseException:
        store._db.rollback()
        raise


@dataclass
class _ReaderProbe:
    connections: list[sqlite3.Connection] = field(default_factory=list)
    connect_calls: list[dict] = field(default_factory=list)
    statements: list[str] = field(default_factory=list)
    requested_sizes: list[int] = field(default_factory=list)
    actual_sizes: list[int] = field(default_factory=list)
    closed_ids: list[int] = field(default_factory=list)
    fetchall_calls: int = 0


def _probe_reader(monkeypatch, *, fail_at: str = "", fail_fetch_call: int = 1) -> _ReaderProbe:
    """只在真实 sqlite3 reader 边界记录或注入错误；不替换实际行数据。"""
    probe = _ReaderProbe()
    real_connect = sqlite3.connect

    class ReaderCursor(sqlite3.Cursor):
        def fetchmany(self, size=1):
            probe.requested_sizes.append(size)
            rows = super().fetchmany(size)
            probe.actual_sizes.append(len(rows))
            if fail_at == "fetchmany" and len(probe.requested_sizes) == fail_fetch_call:
                raise sqlite3.OperationalError(_READER_ERROR)
            return rows

        def fetchall(self):
            probe.fetchall_calls += 1
            raise AssertionError("历史迭代器不得使用 fetchall")

    class ReaderConnection(sqlite3.Connection):
        def __setattr__(self, name, value):
            if name == "row_factory" and fail_at == "row_factory":
                raise sqlite3.OperationalError(_READER_ERROR)
            super().__setattr__(name, value)

        def execute(self, sql, parameters=()):
            probe.statements.append(sql)
            cursor = super().cursor(factory=ReaderCursor)
            result = cursor.execute(sql, parameters)
            normalized = " ".join(sql.upper().split())
            phase = (
                "query_only" if normalized.startswith("PRAGMA QUERY_ONLY=")
                else "begin" if normalized == "BEGIN"
                else "select" if normalized.startswith("SELECT * FROM TASKS")
                else ""
            )
            if phase and phase == fail_at:
                raise sqlite3.OperationalError(_READER_ERROR)
            return result

        def close(self):
            probe.closed_ids.append(id(self))
            return super().close()

    def connect(database, *args, **kwargs):
        probe.connect_calls.append({"database": database, **kwargs})
        kwargs["factory"] = ReaderConnection
        connection = real_connect(database, *args, **kwargs)
        probe.connections.append(connection)
        return connection

    monkeypatch.setattr(task_store_module.sqlite3, "connect", connect)
    return probe


def _assert_reader_closed(probe: _ReaderProbe) -> None:
    assert len(probe.connections) == 1
    reader = probe.connections[0]
    assert probe.closed_ids == [id(reader)]
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        reader.execute("SELECT 1")


def test_history_interface_is_keyword_only_and_lazy(store, monkeypatch):
    signature = inspect.signature(TaskStore.iter_batch_history)
    assert tuple(signature.parameters) == ("self", "batch_size")
    assert signature.parameters["batch_size"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["batch_size"].default == 256
    probe = _probe_reader(monkeypatch)
    iterator = store.iter_batch_history()
    assert isinstance(iterator, Iterator)
    assert probe.connections == []
    iterator.close()
    assert probe.connections == []
    with pytest.raises(TypeError):
        store.iter_batch_history(1)


@pytest.mark.parametrize("batch_size", [0, -1, True, False, 1.0, "256", None, [], {}])
def test_history_rejects_non_positive_integer_without_opening_reader(store, monkeypatch, batch_size):
    probe = _probe_reader(monkeypatch)
    with pytest.raises(ValueError, match="batch_size"):
        list(store.iter_batch_history(batch_size=batch_size))
    assert probe.connections == []
    assert store.count_active() == 0


@pytest.mark.parametrize("kind", _MEDIA_KINDS)
@pytest.mark.parametrize("status", _STATES)
def test_history_keeps_each_media_kind_and_every_existing_or_legacy_state(store, kind, status):
    record = _records(1)[0]
    record.kind, record.status = kind, status
    _save_records(store, [record])
    result = list(store.iter_batch_history())
    assert len(result) == 1 and isinstance(result[0], TaskRecord)
    assert result[0].to_dict() == record.to_dict()


def test_history_has_no_2000_or_date_limit_and_excludes_non_media_tasks(store):
    records = _records(2606)
    others = []
    for index, kind in enumerate(("chat", "archive", "describe_image", "", "generate_image_typo")):
        record = _records(1)[0]
        record.task_id, record.kind = f"non-media-{index}", kind
        others.append(record)
    _save_records(store, records + others)
    result = list(store.iter_batch_history(batch_size=97))
    assert len(result) == 2606
    assert [record.to_dict() for record in result] == [record.to_dict() for record in records]
    assert {(record.kind, record.status) for record in result} == {
        (kind, status) for kind in _MEDIA_KINDS for status in _STATES
    }
    assert result[0].created_at == 0
    assert all(isinstance(record, TaskRecord) for record in result)


@pytest.mark.parametrize("batch_size,bound", [(None, 256), (1, 1), (7, 7), (256, 256), (500, 500), (501, 500), (10**9, 500)])
def test_history_fetchmany_chunks_are_bounded_and_do_not_fetchall(store, monkeypatch, batch_size, bound):
    records = _records(1003)
    _save_records(store, records)
    probe = _probe_reader(monkeypatch)
    iterator = store.iter_batch_history() if batch_size is None else store.iter_batch_history(batch_size=batch_size)
    assert [item.task_id for item in iterator] == [item.task_id for item in records]
    assert probe.requested_sizes and set(probe.requested_sizes) == {bound}
    assert max(probe.actual_sizes) <= bound
    assert sum(probe.actual_sizes) == 1003 and probe.actual_sizes[-1] == 0
    assert len(probe.requested_sizes) == (1003 + bound - 1) // bound + 1
    assert probe.fetchall_calls == 0
    _assert_reader_closed(probe)


def test_history_snapshot_survives_main_connection_insert_delete_and_update(store, monkeypatch):
    records = _records(8)
    _save_records(store, records)
    assert store._db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    probe = _probe_reader(monkeypatch)
    iterator = store.iter_batch_history(batch_size=1)
    first = next(iterator)
    reader = probe.connections[0]
    assert reader is not store._db and reader.in_transaction
    assert probe.statements[:2] == ["PRAGMA query_only=ON", "BEGIN"]
    store._db.execute("DELETE FROM tasks WHERE task_id=?", (records[3].task_id,))
    store._db.execute(
        "UPDATE tasks SET status='cancelled', sid='新会话', extra='{}' WHERE task_id=?",
        (records[5].task_id,),
    )
    added = _records(1)[0]
    added.task_id, added.created_at = "inserted-after-snapshot", 100
    _save_records(store, [added])
    result = [first, *iterator]
    assert [record.to_dict() for record in result] == [record.to_dict() for record in records]
    _assert_reader_closed(probe)
    later = list(store.iter_batch_history(batch_size=2))
    assert len(probe.connections) == 2 and probe.connections[1] is not reader
    assert records[3].task_id not in {record.task_id for record in later}
    assert added.task_id in {record.task_id for record in later}
    assert next(record for record in later if record.task_id == records[5].task_id).sid == "新会话"
    assert store.get(added.task_id).task_id == added.task_id


def test_history_reader_uses_mode_ro_and_query_only_and_really_rejects_writes(store, monkeypatch):
    records = _records(3)
    _save_records(store, records)
    probe = _probe_reader(monkeypatch)
    iterator = store.iter_batch_history(batch_size=1)
    next(iterator)
    reader = probe.connections[0]
    call = probe.connect_calls[0]
    assert call["uri"] is True
    assert parse_qs(urlsplit(call["database"]).query) == {"mode": ["ro"]}
    assert reader.execute("PRAGMA query_only").fetchone()[0] == 1
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        reader.execute("DELETE FROM tasks")
    # 再关掉 query_only，仍由真实 URI mode=ro 阻止修改，且主连接可继续使用。
    reader.execute("PRAGMA query_only=OFF")
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        reader.execute("UPDATE tasks SET status='failed'")
    iterator.close()
    _assert_reader_closed(probe)
    assert store.get(records[0].task_id).to_dict() == records[0].to_dict()
    assert store.count_active() == 3


def test_history_early_close_releases_reader_but_leaves_main_connection_usable(store, monkeypatch):
    records = _records(3)
    _save_records(store, records)
    probe = _probe_reader(monkeypatch)
    iterator = store.iter_batch_history(batch_size=1)
    assert next(iterator).task_id == records[0].task_id
    iterator.close()
    iterator.close()
    _assert_reader_closed(probe)
    assert store.get(records[2].task_id).to_dict() == records[2].to_dict()


def test_history_reader_can_be_closed_by_another_thread(store, monkeypatch):
    _save_records(store, _records(3))
    probe = _probe_reader(monkeypatch)
    iterator = store.iter_batch_history(batch_size=1)
    next(iterator)
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(iterator.close).result(timeout=5)
    _assert_reader_closed(probe)
    assert store.count_active() == 3


@pytest.mark.parametrize("phase", ["row_factory", "query_only", "begin", "select", "fetchmany"])
def test_history_closes_real_reader_on_setup_query_or_fetch_error(store, monkeypatch, phase):
    records = _records(3)
    _save_records(store, records)
    probe = _probe_reader(monkeypatch, fail_at=phase)
    with pytest.raises(sqlite3.OperationalError, match=_READER_ERROR):
        list(store.iter_batch_history(batch_size=1))
    _assert_reader_closed(probe)
    assert store.get(records[0].task_id).to_dict() == records[0].to_dict()


def test_history_closes_reader_on_a_later_fetch_error_after_yield(store, monkeypatch):
    records = _records(3)
    _save_records(store, records)
    probe = _probe_reader(monkeypatch, fail_at="fetchmany", fail_fetch_call=2)
    iterator = store.iter_batch_history(batch_size=1)
    assert next(iterator).task_id == records[0].task_id
    with pytest.raises(sqlite3.OperationalError, match=_READER_ERROR):
        next(iterator)
    _assert_reader_closed(probe)
    assert store.get(records[2].task_id).task_id == records[2].task_id


@pytest.mark.parametrize("column", ["chain", "prompt_layers", "extra"])
def test_history_row_conversion_error_is_not_hidden_and_closes_reader(store, monkeypatch, column):
    records = _records(3)
    _save_records(store, records)
    store._db.execute(f"UPDATE tasks SET {column}='not-json' WHERE task_id=?", (records[1].task_id,))
    probe = _probe_reader(monkeypatch)
    iterator = store.iter_batch_history(batch_size=1)
    assert next(iterator).task_id == records[0].task_id
    with pytest.raises(json.JSONDecodeError):
        next(iterator)
    _assert_reader_closed(probe)
    assert store.get(records[2].task_id).task_id == records[2].task_id


def test_history_throw_closes_reader_and_preserves_original_exception(store, monkeypatch):
    _save_records(store, _records(3))
    probe = _probe_reader(monkeypatch)
    iterator = store.iter_batch_history(batch_size=1)
    next(iterator)
    with pytest.raises(RuntimeError, match="调用方终止"):
        iterator.throw(RuntimeError("调用方终止"))
    _assert_reader_closed(probe)
    assert store.count_active() == 3


def test_history_empty_database_closes_real_reader(store, monkeypatch):
    probe = _probe_reader(monkeypatch)
    assert list(store.iter_batch_history()) == []
    assert probe.requested_sizes == [256] and probe.actual_sizes == [0]
    _assert_reader_closed(probe)


def test_history_missing_read_database_is_not_created_and_main_connection_survives(store, monkeypatch, tmp_path):
    missing = tmp_path / "不存在.sqlite3"
    monkeypatch.setattr(store, "_path", missing)
    with pytest.raises(sqlite3.OperationalError, match="unable to open database file"):
        list(store.iter_batch_history())
    assert not missing.exists()
    assert store.count_active() == 0


def test_history_path_uri_handles_unicode_spaces_hash_and_percent(tmp_path):
    data_dir = tmp_path / "历史 空格 # 百分号 %"
    data_dir.mkdir()
    store = TaskStore(data_dir)
    try:
        records = _records(3)
        _save_records(store, records)
        assert [item.to_dict() for item in store.iter_batch_history()] == [item.to_dict() for item in records]
    finally:
        store.close()


def test_history_in_progress_reader_is_independent_of_main_connection_close(store, monkeypatch):
    records = _records(3)
    _save_records(store, records)
    probe = _probe_reader(monkeypatch)
    iterator = store.iter_batch_history(batch_size=1)
    first = next(iterator)
    store.close()
    assert [item.to_dict() for item in [first, *iterator]] == [item.to_dict() for item in records]
    _assert_reader_closed(probe)


def test_history_keeps_task_ids_sid_parent_and_frame_metadata_without_guessing(store):
    records = _records(4)
    records[0].task_id, records[0].kind = "明确父号", "generate_image_batch"
    records[1].task_id, records[1].extra = "明确子号", {"parent_task_id": "明确父号", "index": 2}
    records[2].task_id, records[2].extra = "原始首帧号", {"frame_role": "first", "parent_task_id": "视频号"}
    records[3].task_id, records[3].kind, records[3].extra = "视频号", "generate_video", {"frame_task_id": "原始首帧号"}
    _save_records(store, records)
    assert [item.to_dict() for item in store.iter_batch_history(batch_size=2)] == [item.to_dict() for item in records]


def test_history_orders_same_timestamp_by_insertion_without_rewriting_records(store):
    records = _records(3)
    for record in records:
        record.created_at = 42
    order = [records[2], records[0], records[1]]
    _save_records(store, order)
    assert [item.task_id for item in store.iter_batch_history(batch_size=1)] == [item.task_id for item in order]
