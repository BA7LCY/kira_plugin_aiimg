"""Q16 全库筛选 API 的永久测试；由父代理在生产源封存后校准执行。"""

import ast
import json
import time
import zipfile
from contextlib import asynccontextmanager
from datetime import date, datetime, time as calendar_time
from pathlib import Path

import pytest

from test_export_api import response_modules  # noqa: F401
from test_gallery_api import PNG_1PX, _id, _start
from test_plugin_lifecycle import plugin_module  # noqa: F401


class _JSONResponse:
    """仅补合成响应，不需要安装 FastAPI，也不模拟宿主鉴权。"""

    def __init__(self, content=None, status_code=200, headers=None, **kwargs):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}
        self.body = json.dumps(
            content, ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")

    async def __call__(self, scope, receive, send):
        await send({"type": "http.response.start", "status": self.status_code, "headers": []})
        await send({"type": "http.response.body", "body": self.body, "more_body": False})


@pytest.fixture()
def gallery_response_modules(response_modules, monkeypatch):
    """沿用旧 FileResponse／BackgroundTask，只在新测试补 JSONResponse。"""
    monkeypatch.setattr(response_modules, "JSONResponse", _JSONResponse, raising=False)
    monkeypatch.setattr(response_modules, "Response", _JSONResponse, raising=False)
    return response_modules


@asynccontextmanager
async def _running_gallery(plugin_module, tmp_path):
    plugin = await _start(plugin_module, tmp_path)
    try:
        assert plugin._ready is True, plugin._startup_error
        yield plugin
    finally:
        await plugin.terminate()


def _local_midnight(value):
    """独立的本地日历期望值，不从被测日期转换函数取答案。"""
    return datetime.combine(date.fromisoformat(value), calendar_time.min).timestamp()


def _set_record(gallery, image_id, **changes):
    """只改 pytest 自有图库；这些列已有稳定存储夹具或 Q16 契约证据。"""
    allowed = {"created_at", "favorite", "archived", "prompt"}
    assert changes and set(changes) <= allowed
    names = list(changes)
    assignments = ", ".join(name + " = ?" for name in names)
    gallery._execute(
        "UPDATE images SET " + assignments + " WHERE id = ?",
        tuple(changes[name] for name in names) + (image_id,),
    )


async def _add_image(gallery, task_id, *, prompt="", model="fixture-model",
                     sid="fixture-sid", kind="image", batch_id="", created_at=None,
                     favorite=0, archived=0):
    kwargs = dict(
        provider_id="fixture-provider", model=model, size="1x1", sid=sid,
        task_id=task_id, prompt=prompt, kind=kind,
    )
    if batch_id:
        kwargs["batch_id"] = batch_id
    path = await gallery.save_image(PNG_1PX, **kwargs)
    changes = {"favorite": favorite, "archived": archived}
    if created_at is not None:
        changes["created_at"] = created_at
    _set_record(gallery, _id(path), **changes)
    return path


async def _add_video(gallery, task_id, *, prompt="", model="fixture-model",
                     sid="fixture-sid", batch_id="", created_at=None, favorite=0,
                     on_registered=None):
    """登记自己合成的原生后缀字节，不解码、不访问真实视频或服务商。"""
    path = gallery.gallery_dir / (task_id + ".mp4")
    path.write_bytes(bytes([0, 0, 0, 24]) + b"ftypmp42Q16-fixture-original-video")
    kwargs = dict(
        provider_id="fixture-provider", model=model, size="fixture-size",
        sid=sid, task_id=task_id,
    )
    if batch_id:
        kwargs["batch_id"] = batch_id
    if on_registered is not None:
        kwargs["on_registered"] = on_registered
    await gallery.register_video(path, **kwargs)
    rows, _ = gallery.search_gallery(kind="video", limit=0)
    row = next(row for row in rows if row["task_id"] == task_id and row["sid"] == sid)
    changes = {"prompt": prompt, "favorite": favorite}
    if created_at is not None:
        changes["created_at"] = created_at
    _set_record(gallery, row["id"], **changes)
    return path, row["id"]


def _seed_noise(gallery, template_id, *, count=3601, created_at):
    """一次写临时元数据，遮住前 60×60 条；不创建数千份图片或读取产品源码。"""
    cursor = gallery._db.execute("SELECT * FROM images WHERE id = ?", (template_id,))
    columns = [item[0] for item in cursor.description]
    original = dict(zip(columns, cursor.fetchone()))
    quoted = ",".join(chr(34) + name.replace(chr(34), chr(34) * 2) + chr(34) for name in columns)
    sql = "INSERT INTO images (" + quoted + ") VALUES (" + ",".join("?" for _ in columns) + ")"
    rows = []
    for index in range(count):
        values = dict(original)
        values.update(
            id=f"f{index:031x}", task_id=f"noise-{index}", prompt=f"irrelevant-{index}",
            model="current-noise-model", created_at=created_at + index, favorite=0, archived=0,
            path=str(gallery.gallery_dir / f"noise-{index}.png"),
        )
        rows.append(tuple(values[name] for name in columns))
    gallery._db.executemany(sql, rows)
    gallery._db.commit()


def _json_error(response):
    assert getattr(response, "status_code", None) == 422
    payload = json.loads(response.body)
    assert payload["ok"] is False
    assert isinstance(payload["error"], str) and payload["error"]
    assert "items" not in payload and "total" not in payload
    assert "Traceback" not in payload["error"]
    assert len(payload["error"]) < 1000
    return payload


@pytest.mark.parametrize("filters", [
    {"q": "deep historical needle"},
    {"date_from": "2024-02-29", "date_to": "2024-02-29"},
    {"batch": "deep-batch"},
    {"model": "  retired/history-model  "},
    {"favorite": 1},
], ids=["literal-q", "local-date", "batch", "historical-model", "favorite"])
async def test_gallery_single_filters_reach_beyond_sixty_pages(
    plugin_module, tmp_path, gallery_response_modules, filters,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        gallery = plugin._gallery
        hidden = await _add_image(
            gallery, "deep-hit", prompt="deep historical needle",
            model="  retired/history-model  ", batch_id="deep-batch",
            created_at=_local_midnight("2024-02-29"), favorite=1,
        )
        template = await _add_image(gallery, "noise-template")
        _seed_noise(gallery, _id(template), created_at=_local_midnight("2025-01-01"))
        first = await plugin.api_gallery(offset=0, limit=60)
        sixtieth = await plugin.api_gallery(offset=59 * 60, limit=60)
        assert len(first["items"]) == len(sixtieth["items"]) == 60
        assert _id(hidden) not in {item["id"] for item in first["items"] + sixtieth["items"]}
        result = await plugin.api_gallery(offset=0, limit=1, **filters)
        assert result["total"] == 1
        assert [item["id"] for item in result["items"]] == [_id(hidden)]
        empty_page = await plugin.api_gallery(offset=1, limit=1, **filters)
        assert empty_page == {"items": [], "total": 1}


async def test_gallery_combined_filters_share_total_and_do_not_duplicate_batch_links(
    plugin_module, tmp_path, gallery_response_modules,
):
    start = _local_midnight("2024-02-29")
    end = _local_midnight("2024-03-01")
    needle = "needle %_" + chr(92) + "literal"
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        gallery = plugin._gallery
        common = dict(prompt=needle, model="  historical-model  ", batch_id="batch-a", favorite=1)
        first = await _add_image(gallery, "first", created_at=start, **common)
        last = await _add_image(gallery, "last", created_at=end - 1, **common)
        before = await _add_image(gallery, "before", created_at=start - 1, **common)
        after = await _add_image(gallery, "after", created_at=end, **common)
        _ = (before, after)
        await _add_image(gallery, "wrong-q", created_at=start, **{**common, "prompt": "not a match"})
        await _add_image(gallery, "wrong-batch", created_at=start, **{**common, "batch_id": "batch-b"})
        trimmed = await _add_image(
            gallery, "trimmed-model", created_at=start, **{**common, "model": "historical-model"},
        )
        unfavorite = await _add_image(
            gallery, "unfavorite", created_at=start, **{**common, "favorite": 0},
        )
        await _add_image(gallery, "selfie", created_at=start, kind="selfie", **common)
        await _add_image(gallery, "archived", created_at=start, archived=1, **common)
        video, video_id = await _add_video(gallery, "native-video", created_at=start, **common)
        assert video.suffix == ".mp4"
        linked = gallery.link_gallery_batch("batch-second", sid="fixture-sid", paths=(first, last))
        assert linked == 2
        filters = dict(
            q=needle, kind="image", favorite=1, date_from="2024-02-29",
            date_to="2024-02-29", batch="batch-a", model="  historical-model  ", sort="old",
        )
        page = await plugin.api_gallery(offset=0, limit=1, **filters)
        next_page = await plugin.api_gallery(offset=1, limit=1, **filters)
        assert page["total"] == next_page["total"] == 2
        assert [item["id"] for item in page["items"]] == [_id(first)]
        assert [item["id"] for item in next_page["items"]] == [_id(last)]
        assert page["items"][0]["model"] == "  historical-model  "
        assert set(page["items"][0]["batch_ids"]) == {"batch-a", "batch-second"}
        assert all("path" not in item for item in page["items"] + next_page["items"])
        for overrides, expected in [
            ({"favorite": 0}, [_id(unfavorite)]),
            ({"model": "historical-model"}, [_id(trimmed)]),
            ({"kind": "video"}, [video_id]),
            ({"batch": "batch-second"}, [_id(first), _id(last)]),
        ]:
            result = await plugin.api_gallery(limit=0, **{**filters, **overrides})
            assert result["total"] == len(expected)
            assert [item["id"] for item in result["items"]] == expected


@pytest.mark.parametrize("q", ["%", "_", "\\", "  fox  "])
async def test_gallery_q_keeps_literal_wildcards_backslash_and_spaces(
    plugin_module, tmp_path, gallery_response_modules, q,
):
    prompts = ["plain text", "literal % sign", "literal _ sign", "literal " + chr(92) + " sign", "a  fox  tail", "fox"]
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        paths = [await _add_image(plugin._gallery, f"literal-{index}", prompt=value)
                 for index, value in enumerate(prompts)]
        result = await plugin.api_gallery(q=q, sort="old")
        # 旧图库只修剪关键词首尾空白；通配符和反斜杠仍按字面匹配。
        keyword = q.strip()
        expected = [_id(path) for path, prompt in zip(paths, prompts) if keyword in prompt]
        expected_count = 2 if q == "  fox  " else 1
        assert result["total"] == len(expected) == expected_count
        assert [item["id"] for item in result["items"]] == expected


async def test_gallery_old_rowid_order_and_favorite_zero_remain_compatible(
    plugin_module, tmp_path, gallery_response_modules,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        gallery = plugin._gallery
        paths = [await _add_image(gallery, f"tie-{index}", created_at=1000, favorite=index == 1)
                 for index in range(3)]
        old = await plugin.api_gallery(sort="old", favorite=0)
        new = await plugin.api_gallery(sort="new", favorite=0)
        assert old["total"] == new["total"] == 2
        assert [item["id"] for item in old["items"]] == [_id(paths[0]), _id(paths[2])]
        assert [item["id"] for item in new["items"]] == [_id(paths[2]), _id(paths[0])]


@pytest.mark.parametrize(("kind", "favorite", "sort", "expected_kind", "expected_fav", "expected_sort"), [
    (" audio ", -1, "bogus", "", None, "new"),
    (" ViDeO ", "0", "OLD", "video", False, "old"),
    ("IMAGE", 1, " old ", "image", True, "new"),
    ("SELFIE", 7, None, "selfie", None, "new"),
    (None, "bad", "new", "", None, "new"),
])
async def test_gallery_empty_new_filters_preserve_the_old_store_port(
    plugin_module, tmp_path, gallery_response_modules, kind, favorite, sort,
    expected_kind, expected_fav, expected_sort,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        original = plugin._gallery
        calls = []

        class LegacyGallery:
            def search_gallery(self, *, offset, limit, query, kind, favorite, sort):
                calls.append(dict(offset=offset, limit=limit, query=query, kind=kind, favorite=favorite, sort=sort))
                return [{"id": "legacy", "path": str(tmp_path / "legacy.png")}], 1

        plugin._gallery = LegacyGallery()
        try:
            q = "  literal %_" + chr(92) + "query  "
            result = await plugin.api_gallery(
                offset=-3, limit=-8, q=q, kind=kind, favorite=favorite, sort=sort,
                date_from="", date_to="", batch="", model="",
            )
            assert calls == [dict(
                offset=0, limit=0, query=q, kind=expected_kind,
                favorite=expected_fav, sort=expected_sort,
            )]
            assert result == {"items": [{"id": "legacy", "filename": "legacy.png", "format": "png"}], "total": 1}
        finally:
            plugin._gallery = original


async def test_gallery_filter_options_are_history_wide_exact_and_not_provider_discovery(
    plugin_module, tmp_path, gallery_response_modules,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        gallery = plugin._gallery
        historical = await _add_image(gallery, "history", model="  retired/model  ", batch_id="old-batch")
        await _add_image(gallery, "spaces", model="   ")
        archived = await _add_image(gallery, "archive-only", model="archived-only", batch_id="archived-batch")
        _set_record(gallery, _id(archived), archived=1)
        template = await _add_image(gallery, "options-noise", model="current-noise-model")
        _seed_noise(gallery, _id(template), created_at=_local_midnight("2025-01-01"))
        assert gallery.link_gallery_batch("second-batch", sid="fixture-sid", paths=(historical,)) == 1
        assert gallery.link_gallery_batch("orphan-batch", sid="fixture-sid", paths=()) == 0
        original = plugin._registry

        class ForbiddenDiscovery:
            def __getattr__(self, name):
                raise AssertionError("筛选选项不能调用当前 provider 或模型发现：" + name)

        plugin._registry = ForbiddenDiscovery()
        try:
            first = await plugin.api_gallery_filters()
            await plugin.api_gallery(offset=120, limit=60)
            second = await plugin.api_gallery_filters()
        finally:
            plugin._registry = original
        assert first == second
        assert first["ok"] is True
        assert set(first["models"]) == {"  retired/model  ", "   ", "current-noise-model"}
        assert set(first["batches"]) == {"old-batch", "second-batch"}


INVALID_DATES = [
    {"date_from": "2024-2-29"},
    {"date_to": "2024-02-30"},
    {"date_from": "2023-02-29"},
    {"date_from": "0000-01-01"},
    {"date_to": "2024-13-01"},
    {"date_from": "2024-02-29T00:00:00"},
    {"date_from": " 2024-02-29"},
    {"date_from": "2024-03-01", "date_to": "2024-02-29"},
    {"date_to": "9999-12-31"},
    {"date_from": "<script>bad-date</script>"},
]


@pytest.mark.parametrize("filters", INVALID_DATES)
async def test_gallery_invalid_dates_return_safe_422_before_any_full_library_query(
    plugin_module, tmp_path, gallery_response_modules, monkeypatch, filters,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        await _add_image(plugin._gallery, "must-not-leak", prompt="private-fixture-prompt")

        def forbidden_query(*args, **kwargs):
            raise AssertionError("非法日期不能偷偷执行全库查询")

        monkeypatch.setattr(plugin._gallery, "search_gallery", forbidden_query)
        payload = _json_error(await plugin.api_gallery(**filters))
        assert "private-fixture-prompt" not in json.dumps(payload)
        assert str(tmp_path) not in json.dumps(payload)


def test_gallery_routes_and_export_signature_have_source_level_auth_contract():
    """只检查装饰器源码（证据 B），不能据此声称真实宿主鉴权通过。"""
    source = Path(__file__).resolve().parents[1] / "main.py"
    module = ast.parse(source.read_text(encoding="utf-8"))
    plugin = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "AIImagePlugin")
    methods = {node.name: node for node in plugin.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    expected = {
        "api_gallery": "/aiimg/gallery",
        "api_gallery_filters": "/aiimg/gallery/filters",
        "api_gallery_export": "/aiimg/gallery/export",
        "api_gallery_item": "/aiimg/gallery/item/{image_id}",
        "api_gallery_file": "/aiimg/gallery/file",
    }
    for name, path in expected.items():
        calls = [node for node in methods[name].decorator_list if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "api"]
        assert len(calls) == 1
        keywords = {item.arg: ast.literal_eval(item.value) for item in calls[0].keywords}
        assert keywords["method"] == "GET" and keywords["path"] == path
        assert keywords["auth"] is True
    args = methods["api_gallery_export"].args
    names = [arg.arg for arg in args.posonlyargs + args.args + args.kwonlyargs]
    assert names == ["self", "q", "kind", "favorite", "sort", "date_from", "date_to", "batch", "model"]
    assert args.vararg is None and args.kwarg is None
    assert not {"days", "offset", "limit", "images", "ids"}.intersection(names)
    assert [ast.literal_eval(node) for node in args.defaults] == ["", "", -1, "new", "", "", "", ""]


@pytest.mark.parametrize("sid", ["exact-sid", ""], ids=["scoped-sid", "empty-sid"])
@pytest.mark.parametrize("status", ["partial", "failed"])
@pytest.mark.parametrize("trigger", ["filters", "query", "export"])
async def test_gallery_legacy_batch_preparation_uses_only_exact_evidence_and_preserves_rows(
    plugin_module, tmp_path, gallery_response_modules, monkeypatch, sid, status, trigger,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        gallery = plugin._gallery
        store = plugin._store
        batch_id = "legacy-" + status + ("-empty" if not sid else "-scoped")
        original = await _add_image(
            gallery, "deduplicated-original", sid=sid, prompt="原图的旧提示词",
            model="  original-model  ", favorite=1,
        )
        assert gallery.link_gallery_batch("first-batch", sid=sid, paths=(original,)) == 1
        numbered = await _add_image(gallery, batch_id + "-0", sid=sid, prompt="数字孩子证据")
        multiple = await _add_image(gallery, "provider-second-output", sid=sid, prompt="父媒体明确的多输出")
        video, video_id = await _add_video(gallery, "legacy-native-video", sid=sid)
        frame = await _add_image(gallery, batch_id + "-frame", sid=sid)
        similar = await _add_image(gallery, batch_id + "-0suffix", sid=sid)
        cross_sid = await _add_image(gallery, batch_id + "-1", sid="other-sid")
        unrelated = await _add_image(gallery, "no-parent-evidence", sid=sid)
        paths = [original, numbered, multiple, frame, similar, cross_sid, unrelated]
        image_ids = [_id(path) for path in paths] + [video_id]
        before = {image_id: dict(gallery.get(image_id)) for image_id in image_ids}
        record = plugin_module.TaskRecord(
            task_id=batch_id, kind="generate_image_batch", sid=sid, status=status,
            created_at=int(time.time()), prompt="私有父任务内容，不覆盖图库",
            result=json.dumps({
                "media": [str(original), str(multiple), str(video), str(cross_sid)],
                "caption": "私有父任务说明", "partial_errors": ["fixture-only"],
            }),
        )
        store.upsert(record)
        parent_before = store.get(batch_id).to_dict()
        scans = []
        original_history = store.iter_batch_history

        def count_history(*args, **kwargs):
            scans.append(True)
            return original_history(*args, **kwargs)

        monkeypatch.setattr(store, "iter_batch_history", count_history)
        expected = {_id(original), _id(numbered), _id(multiple), video_id}
        if trigger == "filters":
            assert (await plugin.api_gallery_filters())["ok"] is True
        elif trigger == "query":
            first = await plugin.api_gallery(batch=batch_id)
            assert first["total"] == 4
        else:
            response = await plugin.api_gallery_export(batch=batch_id)
            try:
                with zipfile.ZipFile(response.path) as archive:
                    rows = json.loads(archive.read("gallery.json"))
                    assert isinstance(rows, list) and {row["id"] for row in rows} == expected
                    assert len(rows) == 4
            finally:
                await response.background()
        result = await plugin.api_gallery(batch=batch_id, limit=0)
        options = await plugin.api_gallery_filters()
        assert result["total"] == len(result["items"]) == 4
        assert {item["id"] for item in result["items"]} == expected
        assert set(options["batches"]) == {"first-batch", batch_id}
        assert scans == [True], "相关 API 共用一次懒准备，不能每次扫描所有父任务"
        for image_id in image_ids:
            row = gallery.get(image_id)
            assert {key: value for key, value in row.items() if key != "batch_ids"} == {
                key: value for key, value in before[image_id].items() if key != "batch_ids"
            }
        original_row = next(item for item in result["items"] if item["id"] == _id(original))
        assert set(original_row["batch_ids"]) == {"first-batch", batch_id}
        assert original_row["task_id"] == "deduplicated-original" and original_row["sid"] == sid
        assert store.get(batch_id).to_dict() == parent_before


async def test_gallery_batch_history_snapshot_has_no_two_thousand_parent_cutoff(
    plugin_module, tmp_path, gallery_response_modules,
):
    async with _running_gallery(plugin_module, tmp_path) as plugin:
        gallery = plugin._gallery
        store = plugin._store
        original = await _add_image(gallery, "deep-history-original", sid="history-sid")
        now = int(time.time())
        oldest = plugin_module.TaskRecord(
            task_id="oldest-evidence-parent", kind="generate_image_batch", sid="history-sid",
            status="failed", created_at=now - 1, result=json.dumps({"media": [str(original)]}),
        )
        store.upsert(oldest)
        parents = {oldest.task_id}
        for index in range(2005):
            task_id = f"newer-empty-parent-{index}"
            parents.add(task_id)
            store.upsert(plugin_module.TaskRecord(
                task_id=task_id, kind="generate_image_batch", sid="history-sid",
                status="failed", created_at=now + index, result=json.dumps({"media": []}),
            ))
        before = store.get(oldest.task_id).to_dict()
        snapshot = store.iter_batch_history(batch_size=7)
        first = next(snapshot)
        store.upsert(plugin_module.TaskRecord(
            task_id="after-snapshot-parent", kind="generate_image_batch", sid="history-sid",
            status="failed", created_at=now + 3000, result=json.dumps({"media": []}),
        ))
        records = [first, *snapshot]
        assert len(records) == 2006 and {record.task_id for record in records} == parents
        assert all(isinstance(record, plugin_module.TaskRecord) for record in records)
        assert store.get(oldest.task_id).to_dict() == before
        result = await plugin.api_gallery(batch=oldest.task_id)
        assert result["total"] == 1 and [item["id"] for item in result["items"]] == [_id(original)]
        assert set((await plugin.api_gallery_filters())["batches"]) == {oldest.task_id}
        assert store.get(oldest.task_id).to_dict() == before
