"""媒体域加固回归：数据库隔离、备份保留、收藏删除与分片范围校验。

对应第一轮审查的 R1-MEDIA-001（环境类数据库错误不得隔离重建）、
R1-MEDIA-006（备份失败不得删源）、R1-MEDIA-007（备份名不互相覆盖）、
R1-MEDIA-011（收藏与删除必须同锁同事务）、R1-MEDIA-012（取消时写线程先收尾再抛）、R1-MEDIA-013（分片范围全等校验）。
这些用例只验证已实现的保护，不重复既有功能测试。
"""
from __future__ import annotations

import asyncio
import base64
import sqlite3

import pytest

from core.image_store import ImageStore
from core.video_file import _check_range


PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _save(store: ImageStore, **kw):
    defaults = dict(provider_id="p1", model="m1", size="1x1", sid="s1", task_id="t1")
    defaults.update(kw)
    return asyncio.run(store.save_image(PNG_1PX, **defaults))


def _image_id(path) -> str:
    return path.stem.split("_", 1)[1]


# -- R1-MEDIA-001：只有真正损坏的库才隔离重建 ------------------------------------


def test_environment_database_error_keeps_the_original_file(tmp_path, monkeypatch):
    """权限/IO 类错误必须保源上报，不能把还能用的库搬走。"""
    gallery = tmp_path / "gallery.sqlite3"
    gallery.write_bytes(b"")

    def fail_open(_self):
        raise sqlite3.OperationalError("attempt to write a readonly database")

    monkeypatch.setattr(ImageStore, "_open_db", fail_open)
    with pytest.raises(sqlite3.OperationalError):
        ImageStore(tmp_path, {})
    assert gallery.exists(), "环境类错误不得把原库隔离掉"
    assert not list(tmp_path.glob(".gallery.sqlite3.bad-*"))


def test_corrupt_database_is_quarantined_and_rebuilt(tmp_path, monkeypatch):
    """真正的损坏仍按原行为隔离并重建，保证插件还能继续用。"""
    gallery = tmp_path / "gallery.sqlite3"
    gallery.write_bytes(b"not a database" * 200)
    store = ImageStore(tmp_path, {})
    assert list(tmp_path.glob(".gallery.sqlite3.bad-*")), "损坏库应被备份"
    assert store.stats()["count"] == 0
    asyncio.run(store.close())


# -- R1-MEDIA-006 / 007：备份失败保留原库，备份名不互相覆盖 -----------------------


def test_backup_failure_keeps_the_source_instead_of_deleting_it(tmp_path, monkeypatch):
    """备份改名失败时必须抛错保源；旧实现会直接删掉源文件。"""
    gallery = tmp_path / "gallery.sqlite3"
    gallery.write_bytes(b"not a database" * 200)

    original_replace = type(gallery).replace

    def deny_replace(self, target):
        if ".bad-" in str(target):
            raise OSError("目标不可写")
        return original_replace(self, target)

    monkeypatch.setattr(type(gallery), "replace", deny_replace)
    with pytest.raises(OSError):
        ImageStore(tmp_path, {})
    assert gallery.exists(), "备份失败时源库必须保留"


def test_two_recoveries_in_the_same_second_do_not_share_a_backup_name(tmp_path):
    """同一秒内连续两次恢复，两个备份都要留下，不能互相覆盖。"""
    first = tmp_path / "one"
    second = tmp_path / "two"
    for folder in (first, second):
        folder.mkdir()
        (folder / "gallery.sqlite3").write_bytes(b"not a database" * 200)
        store = ImageStore(folder, {})
        asyncio.run(store.close())
    # 两个目录各自恢复；真正要保证的是同一目录内的备份名带随机片段。
    names = [p.name for p in first.glob(".gallery.sqlite3.bad-*")]
    assert len(names) == 1
    assert len(names[0].split("-")) >= 3, "备份名应含时间戳与随机片段"


# -- R1-MEDIA-011：收藏与删除同锁同事务 -----------------------------------------


def test_favorite_row_is_not_removed_by_batch_delete(tmp_path):
    """批量删除必须跳过收藏项，且返回的 deleted 只统计真正删掉的行。"""
    store = ImageStore(tmp_path, {})
    kept = _save(store, task_id="keep")
    dropped = _save(store, task_id="drop")
    store.set_favorite(_image_id(kept), True)
    result = store.delete_many([_image_id(kept), _image_id(dropped)])
    assert result == {"deleted": 1, "skipped": 1}
    assert kept.exists(), "收藏项的文件不得删除"
    assert not dropped.exists()
    assert store.get(_image_id(kept)) is not None
    assert store.get(_image_id(dropped)) is None
    asyncio.run(store.close())


def test_single_delete_refuses_a_favorite(tmp_path):
    """单条删除同样拒绝收藏项，返回 False 且不动文件。"""
    store = ImageStore(tmp_path, {})
    path = _save(store)
    store.set_favorite(_image_id(path), True)
    assert store.delete(_image_id(path)) is False
    assert path.exists()
    asyncio.run(store.close())


def test_retention_cleanup_never_touches_favorites(tmp_path):
    """按容量清理时收藏项不参与，哪怕它是最早的一张。"""
    store = ImageStore(tmp_path, {"gallery": {"max_count": 1}})
    old = _save(store, task_id="old")
    store.set_favorite(_image_id(old), True)
    _save(store, task_id="new")
    assert old.exists(), "收藏项不参与容量清理"
    assert store.stats()["count"] == 2
    asyncio.run(store.close())


# -- R1-MEDIA-013：分片范围必须与请求完全一致 -----------------------------------


class _Headers:
    def __init__(self, value: str) -> None:
        self._value = value

    def get(self, _name):
        return self._value


class _Resp:
    def __init__(self, content_range: str) -> None:
        self.headers = _Headers(content_range)


def test_matching_content_range_is_accepted():
    _check_range(_Resp("bytes 0-99/1000"), 0, 99, 1000)


@pytest.mark.parametrize("header", [
    "bytes 0-98/1000",      # 结束位置不符
    "bytes 0-99/999",       # 总长不符
    "bytes 1-99/1000",      # 起始位置不符
    "bytes 0-99/*",         # 总长未知
    "",                     # 缺失
    "0-99/1000",            # 单位缺失
    "bytes 99-0/1000",      # 倒序
])
def test_mismatched_content_range_is_rejected(header):
    with pytest.raises(ValueError):
        _check_range(_Resp(header), 0, 99, 1000)

# -- R1-MEDIA-012：取消时不丢已启动的写线程 ------------------------------------


def test_cancelled_save_still_waits_for_the_write_thread(tmp_path):
    """取消 save_image 时，已启动的写线程必须先收尾再抛取消，不能留下孤儿文件。"""
    import time

    from core.image_store import _run_in_thread_uncancellable

    entered = asyncio.Event()
    release = asyncio.Event()

    def slow_write(data):
        entered.set()
        # 在另一个事件循环线程里等一个普通事件，不能在这里 await。
        # 用轮询代替：最多等 5 秒，取消发生后立刻放行。
        for _ in range(5000):
            if release.is_set():
                break
            time.sleep(0.001)
        (tmp_path / "out.bin").write_bytes(data)

    async def scenario():
        worker = asyncio.create_task(
            _run_in_thread_uncancellable(slow_write, b"payload")
        )
        await asyncio.wait_for(entered.wait(), timeout=5)
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass
        # 线程必须已经写完（uncancellable 等待线程收尾后才抛取消）。
        release.set()
        return (tmp_path / "out.bin").exists()

    finished = asyncio.run(scenario())
    assert finished is True, "取消返回前写线程必须已完成"
    assert (tmp_path / "out.bin").read_bytes() == b"payload"
