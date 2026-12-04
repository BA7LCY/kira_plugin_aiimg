# -*- coding: utf-8 -*-
"""状态域加固测试：state-001 / 002 / 003 / 004 / 007 / 009 / 010。

001：启动检查失败时队列拒绝启动，不再把「检查失败」当成「没有在途任务」。
002：执行器已开跑的意外取消不再自动重排（无法确认上游是否已计费），保守标为中断。
003：续租异常与失去租约同等处理，停止本机工作协程，不继续产生副作用。
004：set_status / set_result / set_error 改为字段化 UPDATE + 前置条件，
     已结束的任务不会被旧快照覆盖，并发改动不会被整行回写冲掉。
007：通知许可无法确认（记录不存在或写库失败）时 fail-closed，不执行发送副作用。
009：服务商统计写盘失败只记 warning，不中断生成流程。
010：结果与失败状态都写不进数据库时不宣告成功收尾，保持运行中交给重启检查。
"""

import asyncio
import json
import logging

import pytest

from core import provider_stats
from core.queue import TaskQueue
from core.task_store import INTERRUPTED_REASON, TaskRecord, TaskStore


def _store(tmp_path) -> TaskStore:
    return TaskStore(tmp_path)


def _queue(tmp_path, **kwargs):
    store = TaskStore(tmp_path)
    return store, TaskQueue(store, **kwargs)


async def _wait_status(store, task_id, statuses, timeout=15.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if store.get(task_id).status in statuses:
            return
        await asyncio.sleep(0.05)
    raise AssertionError(
        "task %s stuck at %r" % (task_id, store.get(task_id).status)
    )


# ---------- state-001：启动检查失败时拒绝启动 ----------


def test_startup_guard_failure_blocks_start(tmp_path, caplog):
    """启动检查抛异常时不能把「检查失败」当成「没有在途任务」。"""
    store, q = _queue(tmp_path, max_running=1, max_queued=8)

    def boom(*args, **kwargs):
        raise RuntimeError("数据库读不出来")

    store.mark_interrupted = boom  # type: ignore[assignment]

    async def scenario():
        with caplog.at_level(logging.ERROR):
            marked = q.startup_guard()
        assert q._guard_failed is True
        assert marked == []
        # 拒绝启动：不排入任何任务，也不起工作协程
        with caplog.at_level(logging.ERROR):
            await q.start()
        assert q._workers == []
        assert q._supervisor is None
        await q.stop()

    asyncio.run(scenario())
    text = "\n".join(item.getMessage() for item in caplog.records)
    assert "启动检查失败" in text
    store.close()


def test_startup_guard_success_leaves_start_usable(tmp_path):
    """检查成功（没有在途任务）时队列照常启动。"""
    store, q = _queue(tmp_path, max_running=1, max_queued=8)

    async def scenario():
        marked = q.startup_guard()
        assert marked == []
        assert q._guard_failed is False
        await q.start()
        assert len(q._workers) == 1
        await q.stop()

    asyncio.run(scenario())
    store.close()


# ---------- state-002：执行器已开跑的任务不自动重排 ----------


def test_worker_cancel_marks_a_started_run_interrupted(tmp_path):
    """执行器已开跑时无法确认上游是否已计费，只能保守标中断。"""
    store, q = _queue(tmp_path, max_running=1, max_queued=8)

    async def scenario():
        await q.start()
        started = asyncio.Event()
        calls = []
        task_id = store.create(kind="generate_image", user_id="u1").task_id

        async def runner(rec):
            calls.append(rec.task_id)
            if len(calls) == 1:
                started.set()
                await asyncio.sleep(30)
            return {"ok": True, "media": ["/x.png"]}

        await q.submit(store.get(task_id), runner)
        await asyncio.wait_for(started.wait(), 5)
        worker = q._workers[0]
        worker.cancel()
        results = await asyncio.wait_for(
            asyncio.gather(worker, return_exceptions=True), 5
        )
        assert isinstance(results[0], asyncio.CancelledError)
        assert store.get(task_id).status == "interrupted"
        await q.stop()
        return task_id, calls

    task_id, calls = asyncio.run(scenario())
    assert calls == [task_id]
    store.close()


def test_interrupted_task_is_not_requeued_by_restart(tmp_path):
    """中断是终态：重启时的启动检查不会把它重新排进队列。"""
    store, q = _queue(tmp_path, max_running=1, max_queued=8)

    async def scenario():
        record = store.create(kind="generate_image", user_id="u1")
        store.set_status(record.task_id, "running")
        store.mark_interrupted(INTERRUPTED_REASON)
        q.startup_guard()
        await q.start()
        await asyncio.sleep(0.1)
        assert store.get(record.task_id).status == "interrupted"
        await q.stop()

    asyncio.run(scenario())
    store.close()


# ---------- state-003：续租异常等同于失去租约 ----------


def test_heartbeat_failure_abandons_and_cancels_the_run(tmp_path):
    """续租抛异常时不能只记日志继续跑：本机已无法确认执行权。"""
    store, q = _queue(tmp_path, max_running=1, max_queued=8, owner="inst-a", lease_seconds=1.0)
    finished = []

    async def on_done(record):
        finished.append(record.task_id)

    q.on_finished(on_done)

    async def scenario():
        await q.start()
        started = asyncio.Event()
        cancelled = asyncio.Event()
        task_id = store.create(kind="generate_image", user_id="u1").task_id

        async def broken_heartbeat(*args, **kwargs):
            raise RuntimeError("续租写库失败")

        store.heartbeat = broken_heartbeat  # type: ignore[assignment]

        async def runner(rec):
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return {"ok": True, "media": ["/x.png"]}

        await q.submit(store.get(task_id), runner)
        await asyncio.wait_for(started.wait(), 5)
        await asyncio.wait_for(cancelled.wait(), 15)
        await asyncio.wait_for(q._queue.join(), 5)
        # 只隔离本代次且不通知，租约过期或释放都不能证明可以再次生成。
        saved = store.get(task_id)
        assert saved.status == "interrupted" and saved.error == INTERRUPTED_REASON
        assert saved.owner == "" and saved.lease_until == 0 and saved.attempts == 1
        assert finished == []
        await q.stop()

    asyncio.run(scenario())
    store.close()


# ---------- state-004：set_* 字段化 CAS ----------


def test_set_result_does_not_overwrite_a_cancelled_task(tmp_path):
    """已取消的任务不能被迟到的成功结果覆盖。"""
    store = _store(tmp_path)
    try:
        record = store.create(kind="generate_image", user_id="u1")
        store.set_status(record.task_id, "running")
        store.set_status(record.task_id, "cancelled")
        store.set_result(record.task_id, json.dumps({"media": ["/x.png"]}))
        fresh = store.get(record.task_id)
        assert fresh.status == "cancelled"
        assert fresh.result == ""
    finally:
        store.close()


def test_set_error_does_not_overwrite_a_finished_task(tmp_path):
    """已成功结束的任务不会被迟到的失败覆盖。"""
    store = _store(tmp_path)
    try:
        record = store.create(kind="generate_image", user_id="u1")
        store.set_status(record.task_id, "running")
        store.set_result(record.task_id, json.dumps({"media": ["/x.png"]}))
        store.set_error(record.task_id, "迟到的失败")
        fresh = store.get(record.task_id)
        assert fresh.status == "succeeded"
        assert fresh.error == ""
    finally:
        store.close()


def test_set_status_keeps_concurrent_owner_and_attempts(tmp_path):
    """字段化更新不会用旧快照把 owner / 租约 / 尝试次数冲回去。"""
    store = _store(tmp_path)
    try:
        record = store.create(kind="generate_image", user_id="u1")
        store.upsert(
            TaskRecord(
                task_id=record.task_id, kind=record.kind, sid=record.sid,
                user_id=record.user_id, status="running", owner="inst-a",
                lease_until=9999999999, attempts=2,
            )
        )
        # 另一次并发改动把 owner 换成了 inst-b
        store.upsert(
            TaskRecord(
                task_id=record.task_id, kind=record.kind, sid=record.sid,
                user_id=record.user_id, status="running", owner="inst-b",
                lease_until=9999999999, attempts=3,
            )
        )
        store.set_status(record.task_id, "succeeded")
        fresh = store.get(record.task_id)
        assert fresh.status == "succeeded"
        assert fresh.owner == "inst-b"
        assert fresh.attempts == 3
    finally:
        store.close()


def test_batch_partial_result_is_still_partial(tmp_path):
    """批量任务带 partial_errors 时 set_result 仍落到 partial（合法 succeeded→partial）。"""
    store = _store(tmp_path)
    try:
        record = store.create(kind="generate_image_batch", user_id="u1")
        store.set_status(record.task_id, "running")
        payload = {"media": ["/a.png"], "partial_errors": ["2: 超时"]}
        store.set_result(record.task_id, json.dumps(payload))
        assert store.get(record.task_id).status == "partial"
    finally:
        store.close()


# ---------- state-007：通知许可 fail-closed ----------


def test_claim_notification_refuses_unknown_records(tmp_path):
    """没有对应持久任务时不能放行通知：否则会产生幽灵投递。"""
    store = _store(tmp_path)
    try:
        assert store.claim_notification("no-such-task") is False
    finally:
        store.close()


def test_claim_notification_hands_the_announcement_to_one_caller(tmp_path):
    """同一条任务只允许一个调用方拿到通知许可。"""
    store = _store(tmp_path)
    try:
        record = store.create(kind="generate_image", user_id="u1")
        store.set_status(record.task_id, "running")
        store.set_result(record.task_id, json.dumps({"media": ["/x.png"]}))
        assert store.claim_notification(record.task_id) is True
        assert store.claim_notification(record.task_id) is False
        assert store.release_notification(record.task_id) is True
        assert store.claim_notification(record.task_id) is True
    finally:
        store.close()


# ---------- state-009：统计写失败不中断生成 ----------


def test_provider_stats_write_failure_only_warns(tmp_path, caplog, monkeypatch):
    """统计只是参考数据：写盘失败记 warning，不向上抛。"""
    stats = provider_stats.ProviderStats(tmp_path)

    def boom(*args, **kwargs):
        raise OSError("磁盘满")

    # 替换 os.replace 而不是 _write 本身：_write 内的 try/except 才是产品容错路径，
    # 直接换掉 _write 会把容错一起丢掉。
    monkeypatch.setattr(provider_stats.os, "replace", boom)
    with caplog.at_level(logging.WARNING):
        asyncio.run(stats.record_success("tams", 12.3))
    text = "\n".join(item.getMessage() for item in caplog.records)
    assert "统计写盘失败" in text


# ---------- state-010：终态写失败不宣告成功 ----------


def test_result_write_failure_keeps_the_row_running(tmp_path, caplog):
    """结果与失败状态都写不进数据库时不宣告成功，保持运行中待重启中断。"""
    store, q = _queue(tmp_path, max_running=1, max_queued=8)
    writes = []

    async def scenario():
        task_id = store.create(kind="generate_image", user_id="u1").task_id
        finished = []

        async def on_done(rec):
            finished.append(rec.task_id)

        q.on_finished(on_done)

        def broken_set_result(
            task_id, result, *, provider="", expected_owner=None, expected_attempts=None
        ):
            writes.append(("result", expected_owner, expected_attempts))
            raise RuntimeError("结果写库失败")

        def broken_set_error(
            task_id, error, *, provider="", expected_owner=None, expected_attempts=None
        ):
            writes.append(("error", expected_owner, expected_attempts))
            raise RuntimeError("失败状态也写不进")

        store.set_result = broken_set_result  # type: ignore[assignment]
        store.set_error = broken_set_error  # type: ignore[assignment]

        async def runner(rec):
            return {"ok": True, "media": ["/x.png"]}

        # 先入队再启动：start() 会把仍在排队中的任务自行排入，重复 submit 会报重复。
        await q.submit(store.get(task_id), runner)
        await q.start()
        await asyncio.wait_for(q._queue.join(), 5)
        assert [item[0] for item in writes] == ["result", "error"]
        assert writes[0][1] and writes[0][1:] == writes[1][1:]
        assert writes[0][2] == 1
        saved = store.get(task_id)
        assert saved.status == "running" and saved.attempts == 1
        assert saved.owner == "" and saved.lease_until == 0
        # 实际发生两次写库失败后仍无完成通知，不能由窄替身参数错误冒充磁盘失败。
        assert finished == []
        await q.stop()
        assert store.get(task_id).status == "running"

    with caplog.at_level(logging.ERROR):
        asyncio.run(scenario())
    assert "结果写库失败" in caplog.text and "失败状态也写不进" in caplog.text
    assert "unexpected keyword argument" not in caplog.text
    store.close()

