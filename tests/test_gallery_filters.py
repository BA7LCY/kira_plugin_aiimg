"""图库全库筛选和服务器本地日历的独立回归。"""

from __future__ import annotations

import asyncio
import base64
import importlib
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pytest

from core.image_store import ImageStore

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
    "AAAADUlEQVQIHWP4z8DwHwAFgAI/ScLbtAAAAABJRU5ErkJggg=="
)


@pytest.fixture
def store(tmp_path):
    """每个用例独占临时图库，既不接触真实数据也不启用保留清理。"""
    value = ImageStore(tmp_path / "data", {})
    yield value
    asyncio.run(value.close())


def _seed(
    store, image_id, *, created_at=100.0, kind="image", favorite=False,
    archived=False, model="历史模型", sid="s", task_id="", prompt="",
    path=None, data=PNG,
):
    """写真实 SQLite 行与本用例原文件，避免把全库查询替换成列表 mock。"""
    source = Path(path) if path is not None else store.gallery_dir / f"{image_id}.png"
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        source.write_bytes(data)
    store._execute(
        "INSERT INTO images "
        "(id,path,kind,created_at,favorite,archived,provider,model,size,sid,"
        "task_id,prompt,bytes,digest) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (image_id, str(source), kind, created_at, int(favorite), int(archived),
         "历史连接", model, "1x1", sid, task_id, prompt, len(data), image_id),
    )
    return store.get(image_id)


def _query_module():
    return importlib.import_module("core.gallery_query")


def test_legacy_literal_query_is_a_positive_control(store):
    _seed(store, "literal", prompt=r"100%_\ fox")
    _seed(store, "wildcard", prompt=r"100Xa\ fox")
    _seed(store, "underscore", prompt="100%ax fox")
    rows, total = store.search_gallery(query="100%_" + chr(92), favorite=False)
    assert [row["id"] for row in rows] == ["literal"]
    assert total == 1
    assert len(rows[0]) == 14


def test_filters_and_count_cover_the_full_database_not_the_visible_page(store):
    for number in range(5):
        _seed(store, f"match-{number}", created_at=110 + number,
              model="旧模型%_", prompt="字面 100%_ fox", sid=f"sid-{number}")
    _seed(store, "wrong-model", created_at=115, model="旧模型XA", prompt="字面 100%_ fox")
    _seed(store, "too-new", created_at=200, model="旧模型%_", prompt="字面 100%_ fox")
    _seed(store, "too-old", created_at=99, model="旧模型%_", prompt="字面 100%_ fox")
    _seed(store, "favorite", created_at=115, model="旧模型%_", prompt="字面 100%_ fox", favorite=True)
    _seed(store, "video", created_at=115, model="旧模型%_", prompt="字面 100%_ fox", kind="video")
    _seed(store, "archived", created_at=115, model="旧模型%_", prompt="字面 100%_ fox", archived=True)
    rows, total = store.search_gallery(
        offset=2, limit=2, query="100%_", kind="image", favorite=False,
        since=100, before=200, model="旧模型%_", sort="old",
    )
    assert [row["id"] for row in rows] == ["match-2", "match-3"]
    assert total == 5
    rows, total = store.search_gallery(offset=99, limit=2, model="旧模型%_")
    assert rows == []
    assert total == 9


def test_model_is_exact_and_the_empty_string_disables_the_condition(store):
    _seed(store, "exact", model="模型%_'")
    _seed(store, "different", model="模型Xa'")
    _seed(store, "empty", model="")
    _seed(store, "archive", model="模型%_'", archived=True)
    rows, total = store.search_gallery(model="模型%_'")
    assert [row["id"] for row in rows] == ["exact"]
    assert total == 1
    assert store.search_gallery(model="")[1] == 3
    assert store.search_gallery(model="模型%_'", include_archived=True)[1] == 2


def test_model_whitespace_is_not_trimmed_in_filters_or_options(store):
    raw_model = "  原模型%_  "
    _seed(store, "raw", model=raw_model)
    _seed(store, "trimmed", model=raw_model.strip())
    rows, total = store.search_gallery(model=raw_model)
    assert [row["id"] for row in rows] == ["raw"]
    assert total == 1
    assert store.gallery_filter_options()["models"] == sorted([raw_model, raw_model.strip()])


def test_options_use_nonarchived_history_not_configuration_or_first_page(store):
    store._config["providers"] = [{"model": "不能编造的当前模型"}]
    _seed(store, "retired", created_at=1, model="已下线模型")
    _seed(store, "newest", created_at=3, model="正在使用模型")
    _seed(store, "empty", created_at=2, model="")
    _seed(store, "hidden", model="仅归档模型", archived=True)
    assert store.search_gallery(limit=1)[0][0]["id"] == "newest"
    options = store.gallery_filter_options()
    assert options == {"models": sorted(["已下线模型", "正在使用模型"]), "batches": []}
    assert "不能编造的当前模型" not in options["models"]


def test_rowid_breaks_timestamp_ties_and_page_count_is_not_truncated(store):
    for image_id in ("a", "b", "c"):
        _seed(store, image_id, created_at=200)
    assert [r["id"] for r in store.search_gallery(since=200, before=201)[0]] == ["c", "b", "a"]
    assert [r["id"] for r in store.search_gallery(since=200, before=201, sort="old")[0]] == ["a", "b", "c"]
    rows, total = store.search_gallery(since=200, before=201, offset=1, limit=1)
    assert [row["id"] for row in rows] == ["b"]
    assert total == 3


def test_date_bounds_match_server_local_midnights_without_browser_utc():
    query = _query_module()
    since, before = query.local_date_bounds("2026-02-03", "2026-02-03")
    assert since == datetime.combine(date(2026, 2, 3), time.min).timestamp()
    assert before == datetime.combine(date(2026, 2, 4), time.min).timestamp()


@pytest.mark.parametrize(
    "start,end,hours", [("2026-03-08", "2026-03-08", 23), ("2026-11-01", "2026-11-01", 25)],
)
def test_date_bounds_advance_calendar_dates_across_injected_dst(monkeypatch, start, end, hours):
    query = _query_module()
    first = date.fromisoformat(start)
    boundary = {first: 100000.0, first + timedelta(days=1): 100000.0 + hours * 3600}
    seen = []

    def local_midnight(day):
        seen.append(day)
        return boundary[day]

    monkeypatch.setattr(query, "_local_midnight_timestamp", local_midnight)
    since, before = query.local_date_bounds(start, end)
    assert before - since == hours * 3600
    assert seen == [first, first + timedelta(days=1)]


def test_date_bounds_allow_each_open_end_and_empty_filters(monkeypatch):
    query = _query_module()
    monkeypatch.setattr(query, "_local_midnight_timestamp", lambda day: float(day.toordinal()))
    day = date(2026, 2, 3)
    assert query.local_date_bounds() == (None, None)
    assert query.local_date_bounds("2026-02-03", "") == (float(day.toordinal()), None)
    assert query.local_date_bounds("", "2026-02-03") == (None, float((day + timedelta(days=1)).toordinal()))


@pytest.mark.parametrize("bad", ["2026-02-30", "20260203", "2026-W01-1", "2026-2-3", " 2026-02-03", "no-date", None, 42])
def test_date_bounds_reject_invalid_noncanonical_dates(bad):
    query = _query_module()
    with pytest.raises(ValueError):
        query.local_date_bounds(bad, "")
    with pytest.raises(ValueError):
        query.local_date_bounds("", bad)


def test_date_bounds_reject_reverse_and_end_of_calendar_overflow():
    query = _query_module()
    with pytest.raises(ValueError):
        query.local_date_bounds("2026-02-04", "2026-02-03")
    with pytest.raises(ValueError):
        query.local_date_bounds("", "9999-12-31")


@pytest.mark.parametrize("exception", [OverflowError, OSError, ValueError])
def test_date_bounds_translate_unrepresentable_local_midnight(monkeypatch, exception):
    query = _query_module()

    def unavailable(day):
        raise exception("受控本地时钟范围错误")

    monkeypatch.setattr(query, "_local_midnight_timestamp", unavailable)
    with pytest.raises(ValueError):
        query.local_date_bounds("2026-02-03", "")


def test_iterator_has_a_stable_read_snapshot_and_no_page_offset(store):
    for image_id in ("a", "b", "c"):
        _seed(store, image_id, created_at=200)
    rows = store.iter_gallery(sort="old", since=200, before=201, batch_size=1)
    first = next(rows)
    _seed(store, "late", created_at=200)
    remaining = list(rows)
    assert [first["id"], *[row["id"] for row in remaining]] == ["a", "b", "c"]
    assert first["batch_ids"] == []
    assert store.search_gallery(since=200, before=201)[1] == 4
