"""TaskQueue 的并发、限制与完成回调测试。"""

import asyncio
import json
import logging

import pytest

from core.queue import (
    NoRunnerError,
    QueueCancelled,
    QueueDuplicateError,
    QueueFullError,
    TaskQueue,
    UserLimitError,
)
from core.task_store import INTERRUPTED_REASON, TaskStore


def _queue(tmp_path, **kwargs):
    store = TaskStore(tmp_path)
    q = TaskQueue(store, **kwargs)
    return store, q


async def _idle(seconds=0.15):
    await asyncio.sleep(seconds)


async def _wait_status(store, task_id, statuses, timeout=15.0):
    """Poll instead of sleeping a fixed amount: sqlite commits can be slow."""
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if store.get(task_id).status in statuses:
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"task {task_id} stuck at {store.get(task_id).status!r}")


def test_success_and_finish_callback(tmp_path):
    store, q = _queue(tmp_path, max_running=1, max_queued=8)
    finished = []

    async def cb(record):
        finished.append(record.task_id)

    q.on_finished(cb)

    async def scenario():
        await q.start()
        task_id = store.create(kind="generate_image", user_id="u1", prompt="猫").task_id

        async def runner(rec):
            await asyncio.sleep(0.01)
            return {"ok": True, "media": ["/x.png"]}

        await q.submit(store.get(task_id), runner)
        await _wait_status(store, task_id, {"succeeded"})
        await q.stop()
        return task_id

    task_id = asyncio.run(scenario())
    got = store.get(task_id)
    assert got.status == "succeeded"
    assert '"ok": true' in got.result
    assert finished == [task_id]
    store.close()


def test_stats_split_running_from_waiting(tmp_path):
    """The running counter must count workers, never go negative."""
    store, q = _queue(tmp_path, max_running=1, max_queued=8)
    gate = asyncio.Event()

    async def scenario():
        await q.start()
        first = store.create(kind="generate_image", user_id="u1", prompt="猫")
        second = store.create(kind="generate_image", user_id="u2", prompt="狗")

        async def blocker(rec):
            await gate.wait()
            return {"ok": True}

        await q.submit(first, blocker)
        await asyncio.sleep(0.05)
        await q.submit(second, blocker)
        stats = q.stats()
        gate.set()
        await _wait_status(store, second.task_id, {"succeeded"})
        await q.stop()
        return stats

    stats = asyncio.run(scenario())
    assert stats.running == 1
    assert stats.waiting == 1
    assert stats.total_capacity == 8
    store.close()


def test_runner_cancelled_maps_to_cancelled_status(tmp_path):
    store, q = _queue(tmp_path, max_running=1)
    finished = []

    async def cb(record):
        finished.append(record.task_id)

    q.on_finished(cb)

    async def scenario():
        await q.start()
        task_id = store.create(kind="generate_image", user_id="u1").task_id

        async def runner(rec):
            raise QueueCancelled("stop")

        await q.submit(store.get(task_id), runner)
        await _wait_status(store, task_id, {"cancelled"})
        await q.stop()
        return task_id

    task_id = asyncio.run(scenario())
    assert store.get(task_id).status == "cancelled"
    assert finished == [task_id]
    store.close()


def test_cancel_interrupts_running_runner_and_keeps_worker(tmp_path):
    store, q = _queue(tmp_path, max_running=1, max_queued=8)

    async def scenario():
        await q.start()
        started = asyncio.Event()
        interrupted = asyncio.Event()
        task_id = store.create(kind="generate_image", user_id="u1").task_id

        async def runner(rec):
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                interrupted.set()
                raise
            return {"ok": True, "media": ["/x.png"]}

        await q.submit(store.get(task_id), runner)
        await asyncio.wait_for(started.wait(), 5)
        assert await q.cancel(task_id) is True
        await _wait_status(store, task_id, {"cancelled"})
        assert interrupted.is_set()

        second_id = store.create(kind="generate_image", user_id="u2").task_id

        async def second(rec):
            return {"ok": True, "media": ["/y.png"]}

        await q.submit(store.get(second_id), second)
        await _wait_status(store, second_id, {"succeeded"})
        await q.stop()
        return task_id, second_id

    task_id, second_id = asyncio.run(scenario())
    assert store.get(task_id).status == "cancelled"
    assert store.get(second_id).status == "succeeded"
    store.close()


def test_worker_cancel_from_outside_marks_a_started_run_interrupted(tmp_path):
    """A shutdown-style cancel must end the worker without resending a charged task.

    The worker used to swallow every CancelledError and loop again; the loop
    teardown in asyncio.run() then waited on it forever. It now dies, and once
    the runner is already executing we cannot tell whether the upstream request
    was submitted and charged, so the row is conservatively marked interrupted
    instead of being requeued -- the restart guard keeps it terminal.
    """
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
        # 执行器已开跑：不知道上游是否已计费，保守标为中断而不是重新排队。
        assert store.get(task_id).status == "interrupted"
        await q.stop()
        return task_id, calls

    task_id, calls = asyncio.run(scenario())
    assert calls == [task_id]
    store.close()

def test_the_supervisor_replaces_a_worker_that_died_idle(tmp_path):
    store, q = _queue(tmp_path, max_running=1, max_queued=8)

    async def scenario():
        await q.start()
        worker = q._workers[0]
        worker.cancel()
        await asyncio.wait_for(asyncio.gather(worker, return_exceptions=True), 5)
        task_id = store.create(kind="generate_image", user_id="u1").task_id

        async def runner(rec):
            return {"ok": True, "media": ["/x.png"]}

        await q.submit(store.get(task_id), runner)
        await _wait_status(store, task_id, {"succeeded"}, timeout=20)
        await q.stop()
        return task_id

    task_id = asyncio.run(scenario())
    assert store.get(task_id).status == "succeeded"
    store.close()



def test_runner_failure_sets_error(tmp_path):
    store, q = _queue(tmp_path, max_running=1)

    async def scenario():
        await q.start()
        task_id = store.create(kind="generate_image", user_id="u1").task_id

        async def runner(rec):
            raise RuntimeError("boom")

        await q.submit(store.get(task_id), runner)
        await _wait_status(store, task_id, {"failed"})
        await q.stop()
        return task_id

    task_id = asyncio.run(scenario())
    got = store.get(task_id)
    assert got.status == "failed"
    assert got.error == "boom"
    store.close()


def test_user_image_limit(tmp_path):
    store, q = _queue(tmp_path, max_running=1, max_user_image_tasks=1)

    async def runner(rec):
        await _idle(0.05)
        return {}

    async def scenario():
        await q.start()
        first = store.create(kind="generate_image", user_id="u1").task_id
        await q.submit(store.get(first), runner)
        second = store.create(kind="generate_image", user_id="u1").task_id
        with pytest.raises(UserLimitError) as info:
            await q.submit(store.get(second), runner)
        # 给用户看的那句话只有事实，不含任何数字。
        assert info.value.code == "too_many_running"
        assert str(info.value) == "同时进行的任务太多"
        assert not any(ch.isdigit() for ch in str(info.value))
        await _idle()
        await q.stop()

    asyncio.run(scenario())
    store.close()


def test_image_and_video_limits_independent(tmp_path):
    store, q = _queue(tmp_path, max_running=1, max_user_image_tasks=1, max_user_video_tasks=1)

    async def runner(rec):
        await _idle(0.05)
        return {}

    async def scenario():
        await q.start()
        img = store.create(kind="generate_image", user_id="u1").task_id
        await q.submit(store.get(img), runner)
        vid = store.create(kind="generate_video", user_id="u1").task_id
        await q.submit(store.get(vid), runner)
        img2 = store.create(kind="generate_image", user_id="u1").task_id
        with pytest.raises(UserLimitError) as info:
            await q.submit(store.get(img2), runner)
        assert info.value.code == "too_many_running"
        await _idle()
        await q.stop()

    asyncio.run(scenario())
    store.close()


def test_queue_full(tmp_path):
    store, q = _queue(tmp_path, max_running=1, max_queued=2)

    async def runner(rec):
        await _idle(0.05)
        return {}

    async def scenario():
        await q.start()
        a = store.create(kind="generate_image", user_id="u1").task_id
        await q.submit(store.get(a), runner)
        b = store.create(kind="generate_image", user_id="u2").task_id
        await q.submit(store.get(b), runner)
        c = store.create(kind="generate_image", user_id="u3").task_id
        with pytest.raises(QueueFullError) as info:
            await q.submit(store.get(c), runner)
        assert info.value.code == "queue_full"
        assert str(info.value) == "队列已满"
        assert not any(ch.isdigit() for ch in str(info.value))
        await _idle()
        await q.stop()

    asyncio.run(scenario())
    store.close()


def test_snapshot_shape(tmp_path):
    store, q = _queue(tmp_path, max_running=2)

    async def scenario():
        await q.start()
        task_id = store.create(kind="generate_image", user_id="u1").task_id

        async def runner(rec):
            await _idle(0.05)
            return {}

        await q.submit(store.get(task_id), runner)
        snap = q.snapshot()
        assert snap["max_running"] == 2
        assert "waiting" in snap and "running" in snap
        assert len(snap["recent"]) == 1
        await _idle()
        await q.stop()

    asyncio.run(scenario())
    store.close()


def test_exception_codes_are_stable():
    assert QueueFullError.code == "queue_full"
    assert UserLimitError.code == "too_many_running"
    assert QueueCancelled.code == "cancelled"
    assert NoRunnerError.code == "no_runner"

    # 不传话时也说一句普通中文，且不带任何数字。
    for exc_type, expected in (
        (QueueFullError, "队列已满"),
        (UserLimitError, "同时进行的任务太多"),
        (QueueCancelled, "任务已取消"),
        (NoRunnerError, "没有可用的执行器"),
    ):
        text = str(exc_type())
        assert text == expected
        assert not any(ch.isdigit() for ch in text)


def test_steps_are_logged_in_chinese(tmp_path, caplog):
    store, q = _queue(tmp_path, max_running=1)

    async def runner(rec):
        await asyncio.sleep(0.01)
        return {"ok": True}

    async def scenario():
        await q.start()
        task_id = store.create(kind="generate_image", user_id="u1", prompt="猫").task_id
        await q.submit(store.get(task_id), runner)
        await _wait_status(store, task_id, {"succeeded"})
        await q.stop()

    with caplog.at_level(logging.INFO):
        asyncio.run(scenario())

    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "队列启动" in text
    assert "入队任务" in text
    assert "开始执行任务" in text
    assert "结束：状态 succeeded" in text
    assert "队列已停止" in text
    store.close()


def test_restart_isolates_unknown_running_and_reports_missing_runner_for_queued(tmp_path, caplog):
    store, q = _queue(tmp_path, max_running=1)
    task_id = store.create(kind="generate_image", user_id="u1").task_id
    store.set_status(task_id, "running", provider="p1")
    queued_id = store.create(kind="generate_image", user_id="u2").task_id

    async def scenario():
        await q.start()
        await _wait_status(store, task_id, {"interrupted"})
        await _wait_status(store, queued_id, {"failed"})
        await q.stop()

    with caplog.at_level(logging.INFO):
        asyncio.run(scenario())
    unknown = store.get(task_id)
    # 无法确认是否已提交的running只隔离；明确排队任务仍保留缺执行器正向检查。
    assert unknown.status == "interrupted" and unknown.error == INTERRUPTED_REASON
    assert unknown.attempts == 0 and unknown.provider == "p1"
    got = store.get(queued_id)
    assert got.status == "failed"
    assert got.error == "没有可用的执行器"
    assert NoRunnerError.code == "no_runner"
    assert any(
        "没有可用的执行器" in record.getMessage() for record in caplog.records
    )
    store.close()


def test_lease_keeps_two_instances_from_running_the_same_task(tmp_path):
    store, first = _queue(tmp_path, max_running=1, owner="instance-a", lease_seconds=60)
    second = TaskQueue(store, max_running=1, owner="instance-b", lease_seconds=60)
    runs = []
    finished = []

    async def runner(rec):
        runs.append(rec.task_id)
        await asyncio.sleep(0.4)
        return {"media": ["a.png"]}

    async def cb(record):
        finished.append(record.task_id)

    first.on_finished(cb)

    async def scenario():
        await first.start()
        task_id = store.create(kind="generate_image", user_id="u1", prompt="猫").task_id
        await first.submit(store.get(task_id), runner)
        await asyncio.sleep(0.1)
        await second.start()
        await asyncio.sleep(0.5)
        await second.stop()
        await first.stop()
        return task_id

    task_id = asyncio.run(scenario())

    assert runs == [task_id]
    assert finished == [task_id]
    assert store.get(task_id).status == "succeeded"
    store.close()


def test_abandoned_task_with_a_live_lease_is_isolated_after_expiry_without_resubmitting(tmp_path):
    """观察有效租约后即使到期，也不能把未知running当作未提交任务重发。"""
    store, q = _queue(tmp_path, max_running=1, owner="new-instance", lease_seconds=1)
    task_id = store.create(kind="generate_image", user_id="u1", prompt="猫").task_id
    assert asyncio.run(store.claim(task_id, "dead-instance", 1.0)) is True

    ran = []
    finished = []

    async def resume(rec):
        ran.append(rec.task_id)
        return {"media": ["c.png"]}

    async def notify(rec):
        finished.append(rec.task_id)

    q.on_resume(resume)
    q.on_finished(notify)

    async def scenario():
        await q.start()
        assert store.get(task_id).status == "running"
        await _wait_status(store, task_id, {"interrupted"}, timeout=20.0)
        await q.stop()

    asyncio.run(scenario())

    saved = store.get(task_id)
    assert ran == [] and finished == []
    assert saved.status == "interrupted" and saved.error == INTERRUPTED_REASON
    assert saved.attempts == 1 and saved.owner == "" and saved.lease_until == 0
    store.close()


def test_resume_runner_does_not_submit_an_ownerless_unknown_running_task(tmp_path):
    store, q = _queue(tmp_path, max_running=1, owner="instance-a", lease_seconds=60)
    task_id = store.create(kind="generate_image", user_id="u1", prompt="猫").task_id
    store.set_status(task_id, "running", provider="p1")

    resumed = []

    async def resume(rec):
        resumed.append((rec.task_id, rec.attempts))
        return {"media": ["b.png"]}

    q.on_resume(resume)

    async def scenario():
        await q.start()
        await _wait_status(store, task_id, {"interrupted"})
        await q.stop()

    asyncio.run(scenario())

    saved = store.get(task_id)
    assert resumed == []
    assert saved.status == "interrupted" and saved.error == INTERRUPTED_REASON
    assert saved.attempts == 0 and saved.provider == "p1"
    assert saved.owner == "" and saved.lease_until == 0
    store.close()


@pytest.mark.parametrize("kind", ["generate_image", "generate_image_batch"])
def test_success_records_the_provider_that_actually_answered(tmp_path, kind):
    """A chain may fall through; the row must name the provider that answered.

    The runner only edits the in-memory record, so the queue has to take the
    provider from the result it returns -- otherwise the stale name the task
    was queued with gets written back (and logged) after a successful run.
    """
    store, q = _queue(tmp_path, max_running=1)
    finished = []

    async def cb(record):
        finished.append((record.status, record.provider))

    q.on_finished(cb)

    async def runner(rec):
        await asyncio.sleep(0.01)
        return {"media": ["/x.png"], "provider": "lh"}

    async def scenario():
        await q.start()
        task_id = store.create(
            kind=kind,
            user_id="u1",
            prompt="猫",
            provider="fair",
            chain=["fair", "lh"],
        ).task_id
        await q.submit(store.get(task_id), runner)
        await _wait_status(store, task_id, {"succeeded"})
        await q.stop()
        return task_id

    task_id = asyncio.run(scenario())

    got = store.get(task_id)
    assert got.provider == "lh"
    assert json.loads(got.result)["provider"] == "lh"
    # "结束" 日志与通知读取的内容来自完成回调。
    assert finished == [("succeeded", "lh")]
    store.close()


def test_success_without_result_provider_keeps_the_queued_provider(tmp_path):
    """Runners that do not report a provider keep the one the task had."""
    store, q = _queue(tmp_path, max_running=1)
    finished = []

    async def cb(record):
        finished.append(record.provider)

    q.on_finished(cb)

    async def runner(rec):
        await asyncio.sleep(0.01)
        return {"media": ["/x.png"]}

    async def scenario():
        await q.start()
        task_id = store.create(
            kind="generate_image", user_id="u1", provider="fair"
        ).task_id
        await q.submit(store.get(task_id), runner)
        await _wait_status(store, task_id, {"succeeded"})
        await q.stop()
        return task_id

    task_id = asyncio.run(scenario())

    assert store.get(task_id).provider == "fair"
    assert finished == ["fair"]
    store.close()


def test_duplicate_submission_is_rejected_before_and_during_execution(tmp_path):
    store, queue = _queue(tmp_path, max_running=1)
    finished = []
    calls = []

    async def callback(record):
        finished.append((record.task_id, record.status))

    queue.on_finished(callback)

    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()

        async def runner(record):
            calls.append(record.task_id)
            started.set()
            await release.wait()
            return {"ok": True}

        await queue.start()
        record = store.create(kind="generate_image", user_id="u1")
        try:
            await queue.submit(record, runner)
            with pytest.raises(QueueDuplicateError):
                await queue.submit(store.get(record.task_id), runner)
            await asyncio.wait_for(started.wait(), timeout=3)
            with pytest.raises(QueueDuplicateError):
                await queue.submit(store.get(record.task_id), runner)
            assert queue.is_scheduled(record.task_id)
            release.set()
            await asyncio.wait_for(queue._queue.join(), timeout=3)
            assert calls == [record.task_id]
            assert finished == [(record.task_id, "succeeded")]
            assert not queue.is_scheduled(record.task_id)
            assert queue._finished == set() and queue._finishing == set()
            with pytest.raises(QueueDuplicateError):
                await queue.submit(store.get(record.task_id), runner)
        finally:
            release.set()
            await queue.stop()

    try:
        asyncio.run(scenario())
    finally:
        store.close()


def test_cancelled_queued_task_is_not_run_or_notified_twice(tmp_path):
    store, queue = _queue(tmp_path, max_running=1)
    finished = []
    queued_calls = []

    async def callback(record):
        finished.append((record.task_id, record.status))

    queue.on_finished(callback)

    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()

        async def first_runner(record):
            started.set()
            await release.wait()
            return {"ok": True}

        async def queued_runner(record):
            queued_calls.append(record.task_id)
            return {"ok": True}

        await queue.start()
        first = store.create(kind="generate_image", user_id="u1")
        try:
            await queue.submit(first, first_runner)
            await asyncio.wait_for(started.wait(), timeout=3)
            queued = store.create(kind="generate_image", user_id="u2")
            await queue.submit(queued, queued_runner)
            assert await queue.cancel(queued.task_id) is True
            assert await queue.cancel(queued.task_id) is False
            assert finished == [(queued.task_id, "cancelled")]
            release.set()
            await asyncio.wait_for(queue._queue.join(), timeout=3)
            assert finished.count((queued.task_id, "cancelled")) == 1
            assert finished.count((first.task_id, "succeeded")) == 1
            assert queued_calls == []
            assert store.get(queued.task_id).status == "cancelled"
            assert not queue._scheduled and not queue._finished and not queue._finishing
        finally:
            release.set()
            await queue.stop()

    try:
        asyncio.run(scenario())
    finally:
        store.close()


@pytest.mark.parametrize("error_during_cancel", [False, True])
def test_running_cancel_finishes_once_and_preserves_the_worker(tmp_path, error_during_cancel):
    store, queue = _queue(tmp_path, max_running=1)
    finished = []

    async def scenario():
        started = asyncio.Event()
        cancelled_finished = asyncio.Event()
        blocker = asyncio.Event()

        async def callback(record):
            finished.append((record.task_id, record.status))
            if record.status == "cancelled":
                cancelled_finished.set()

        async def runner(record):
            started.set()
            try:
                await blocker.wait()
            except asyncio.CancelledError:
                if error_during_cancel:
                    raise RuntimeError("runner cleanup failed after cancellation") from None
                raise
            return {"ok": True}

        async def next_runner(record):
            return {"ok": True}

        queue.on_finished(callback)
        await queue.start()
        record = store.create(kind="generate_image", user_id="u1")
        try:
            await queue.submit(record, runner)
            await asyncio.wait_for(started.wait(), timeout=3)
            assert await queue.cancel(record.task_id) is True
            await asyncio.wait_for(cancelled_finished.wait(), timeout=3)
            await asyncio.wait_for(queue._queue.join(), timeout=3)
            assert await queue.cancel(record.task_id) is False
            saved = store.get(record.task_id)
            assert saved.status == "cancelled" and saved.result == "" and saved.error == ""
            assert finished == [(record.task_id, "cancelled")]
            next_record = store.create(kind="generate_image", user_id="u1")
            await queue.submit(next_record, next_runner)
            await asyncio.wait_for(queue._queue.join(), timeout=3)
            assert store.get(next_record.task_id).status == "succeeded"
            assert not queue._scheduled and not queue._finished and not queue._finishing
        finally:
            blocker.set()
            await queue.stop()

    try:
        asyncio.run(scenario())
    finally:
        store.close()


def test_shutdown_isolates_started_generation_and_restart_does_not_resubmit(tmp_path):
    store, queue = _queue(tmp_path, max_running=1, owner="old-instance", lease_seconds=30)
    finished = []
    calls = []

    async def callback(record):
        finished.append((record.task_id, record.status))

    queue.on_finished(callback)

    async def scenario():
        started = asyncio.Event()
        blocker = asyncio.Event()

        async def interrupted_runner(record):
            calls.append("original")
            started.set()
            await blocker.wait()
            return {"ok": True}

        async def resumed_runner(record):
            calls.append("resubmitted")
            return {"ok": True, "provider": "resumed-provider"}

        await queue.start()
        record = store.create(kind="generate_image", user_id="u1")
        try:
            await queue.submit(record, interrupted_runner)
            await asyncio.wait_for(started.wait(), timeout=3)
            assert store.get(record.task_id).attempts == 1
            await queue.stop()
            saved = store.get(record.task_id)
            assert saved.status == "interrupted" and saved.owner == "" and saved.lease_until == 0
            assert saved.error == INTERRUPTED_REASON and saved.attempts == 1
            assert finished == [] and calls == ["original"]
            resumed = TaskQueue(store, max_running=1, owner="new-instance", lease_seconds=30)
            resumed.on_resume(resumed_runner)
            resumed.on_finished(callback)
            try:
                await resumed.start()
                await asyncio.wait_for(resumed._queue.join(), timeout=3)
                assert store.get(record.task_id).to_dict() == saved.to_dict()
                assert finished == [] and calls == ["original"]
            finally:
                await resumed.stop()
        finally:
            blocker.set()
            await queue.stop()

    try:
        asyncio.run(scenario())
    finally:
        store.close()

async def test_finish_callback_observes_the_persisted_partial_batch_state(tmp_path):
    store, queue = _queue(tmp_path, max_running=1, max_queued=8)
    finished = asyncio.Event()
    seen = []
    async def callback(record):
        seen.append((record.status, store.get(record.task_id).status, record.provider))
        finished.set()
    async def runner(record):
        return {
            "media": ["gallery/success.png"], "partial_errors": ["2: timeout"],
            "provider": "actual-provider",
        }
    queue.on_finished(callback)
    try:
        await queue.start()
        record = store.create(kind="generate_image_batch", user_id="u1")
        await queue.submit(record, runner)
        await asyncio.wait_for(finished.wait(), timeout=3)
        assert seen == [("partial", "partial", "actual-provider")]
        assert store.get(record.task_id).finished_at > 0
    finally:
        await queue.stop()
        store.close()


def test_cancel_does_not_wait_for_the_notification_to_finish(tmp_path):
    store, queue = _queue(tmp_path, max_running=1, max_queued=8)
    delivered = []

    async def slow_callback(record):
        await asyncio.sleep(0.4)
        delivered.append((record.task_id, record.status))

    async def scenario():
        gate = asyncio.Event()

        async def blocker_runner(record):
            await gate.wait()
            return {"ok": True}

        queue.on_finished(slow_callback)
        await queue.start()
        first = store.create(kind="generate_image", user_id="u1")
        await queue.submit(first, blocker_runner)
        await _idle()
        queued = store.create(kind="generate_image", user_id="u2")
        await queue.submit(queued, blocker_runner)
        try:
            started = asyncio.get_running_loop().time()
            assert await queue.cancel(queued.task_id) is True
            elapsed = asyncio.get_running_loop().time() - started
            # 带重试的聊天投递不能阻塞取消请求。
            assert elapsed < 0.3, elapsed
            assert delivered == []
            deadline = asyncio.get_running_loop().time() + 5
            while not delivered and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.05)
            assert delivered == [(queued.task_id, "cancelled")]
        finally:
            gate.set()
            try:
                # 第一张图的完成通知会在这之后出现；被取消那条如果又被通知
                # 一次，这里就能抓到。
                await asyncio.sleep(0.5)
                mine = [item for item in delivered if item[0] == queued.task_id]
                assert mine == [(queued.task_id, "cancelled")], mine
            finally:
                await queue.stop()

    try:
        asyncio.run(scenario())
    finally:
        store.close()


def test_a_slow_completion_callback_does_not_hold_the_worker_slot(tmp_path):
    store, queue = _queue(tmp_path, max_running=1, max_queued=8)
    started = []

    async def scenario():
        release = asyncio.Event()

        async def slow_callback(record):
            # 完成通知要发图、带重试和超时：它不该占着唯一的 worker 槽位。
            await release.wait()
            started.append(record.task_id)

        async def runner(record):
            return {"ok": True}

        queue.on_finished(slow_callback)
        await queue.start()
        first = store.create(kind="generate_image", user_id="u1")
        second = store.create(kind="generate_image", user_id="u2")
        await queue.submit(first, runner)
        await queue.submit(second, runner)
        try:
            await _wait_status(store, second.task_id, {"succeeded"}, timeout=10)
            assert started == []
        finally:
            release.set()
            try:
                # 放行之后两条完成通知都得真的跑到，否则上面的断言可能只是
                # 在说回调压根没启动。
                deadline = asyncio.get_running_loop().time() + 5
                while len(started) < 2 and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(0.05)
                assert sorted(started) == sorted([first.task_id, second.task_id]), started
            finally:
                await queue.stop()

    try:
        asyncio.run(scenario())
    finally:
        store.close()

def test_a_task_whose_lease_was_taken_over_stops_without_announcing(tmp_path):
    """另一个实例抢走租约后，本机停手：不写终态、不发完成通知、也不释放别人的租约。"""
    store, q = _queue(tmp_path, max_running=1, max_queued=8, owner="instance-a", lease_seconds=1.0)
    finished = []
    stopped = []

    async def scenario():
        await q.start()
        record = store.create(kind="generate_image", user_id="u1", prompt="猫")
        running = asyncio.Event()

        async def runner(rec):
            running.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                stopped.append(rec.task_id)
                raise
            return {"ok": True}

        async def cb(rec):
            finished.append(rec.task_id)

        q.on_finished(cb)
        await q.submit(store.get(record.task_id), runner)
        await asyncio.wait_for(running.wait(), 5)
        # 仅合成旧版本/外部已交接的新代次，不把到期当作可以重新提交的证明。
        held = store.get(record.task_id)
        assert store.requeue(
            record.task_id, expected_owner=held.owner, expected_attempts=held.attempts
        ) is True
        assert await store.claim(record.task_id, "instance-b", 120.0) is True
        assert store.get(record.task_id).attempts == 2
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 25
        while loop.time() < deadline and not stopped:
            await asyncio.sleep(0.1)
        await q.stop()
        return record.task_id

    task_id = asyncio.run(scenario())
    got = store.get(task_id)
    assert stopped == [task_id]
    assert got.status == "running"
    assert got.owner == "instance-b" and got.attempts == 2
    assert got.lease_until > 0
    assert finished == []
    store.close()

def test_a_crashing_completion_callback_gets_another_chance(tmp_path):
    """A callback that raised used to consume the task's only notice."""
    store, q = _queue(
        tmp_path,
        max_running=1,
        max_queued=8,
        notify_attempts=3,
        notify_retry_delay=0.01,
    )
    calls = []

    async def cb(record):
        calls.append(record.task_id)
        if len(calls) < 3:
            raise RuntimeError("发送时崩了")

    q.on_finished(cb)

    async def scenario():
        await q.start()
        record = store.create(kind="generate_image", user_id="u1", prompt="猫")

        async def runner(rec):
            return {"ok": True, "media": ["/x.png"]}

        await q.submit(record, runner)
        await _wait_status(store, record.task_id, {"succeeded"})
        deadline = asyncio.get_running_loop().time() + 10
        while asyncio.get_running_loop().time() < deadline and len(calls) < 3:
            await asyncio.sleep(0.05)
        await _idle(0.2)
        await q.stop()
        return record.task_id

    task_id = asyncio.run(scenario())
    assert calls == [task_id, task_id, task_id]
    row = store._db.execute(
        "SELECT notified, notify_attempts FROM tasks WHERE task_id=?", (task_id,)
    ).fetchone()
    assert row["notified"] == 1
    assert row["notify_attempts"] == 3
    store.close()


def test_a_callback_that_always_fails_stops_after_its_budget(tmp_path):
    """The retry loop has to end: a broken callback must not spam the chat."""
    store, q = _queue(
        tmp_path,
        max_running=1,
        max_queued=8,
        notify_attempts=2,
        notify_retry_delay=0.01,
    )
    calls = []

    async def cb(record):
        calls.append(record.task_id)
        raise RuntimeError("每次都崩")

    q.on_finished(cb)

    async def scenario():
        await q.start()
        record = store.create(kind="generate_image", user_id="u1", prompt="猫")

        async def runner(rec):
            return {"ok": True}

        await q.submit(record, runner)
        await _wait_status(store, record.task_id, {"succeeded"})
        deadline = asyncio.get_running_loop().time() + 10
        while asyncio.get_running_loop().time() < deadline and len(calls) < 2:
            await asyncio.sleep(0.05)
        await _idle(0.3)
        await q.stop()
        return record.task_id

    task_id = asyncio.run(scenario())
    assert calls == [task_id, task_id]
    row = store._db.execute(
        "SELECT notified, notify_attempts FROM tasks WHERE task_id=?", (task_id,)
    ).fetchone()
    # 预算用尽后标记留在「已通知」：不会在很久以后突然补一张没头没尾的图。
    assert row["notified"] == 1
    assert row["notify_attempts"] == 2
    store.close()


def test_a_shutdown_marks_the_picture_it_could_not_deliver(tmp_path):
    """停机打断投递时要留下原因：页面显示「插件停止，未发出」，重启不补发。"""
    store, q = _queue(tmp_path, max_running=1, max_queued=8)
    started = []

    async def cb(record):
        started.append(record.task_id)
        # 卡在发送里，停机时被取消：图既没送到，也不该留空状态。
        await asyncio.Event().wait()

    q.on_finished(cb)

    async def scenario():
        await q.start()
        record = store.create(kind="generate_image", user_id="u1", prompt="猫")

        async def runner(rec):
            return {"ok": True, "media": ["/x.png"]}

        await q.submit(record, runner)
        await _wait_status(store, record.task_id, {"succeeded"})
        deadline = asyncio.get_running_loop().time() + 10
        while asyncio.get_running_loop().time() < deadline and not started:
            await asyncio.sleep(0.05)
        assert started, "完成回调没有开始，用例前提不成立"
        await q.stop()
        return record.task_id

    task_id = asyncio.run(scenario())
    row = store.get(task_id)
    assert row.delivery_state == "interrupted"
    assert row.delivery_attempts == 0
    store.close()


def test_a_shutdown_keeps_a_delivery_that_already_happened(tmp_path):
    """已经发出去的图，不能被停机改写成「未发出」。"""
    store, q = _queue(tmp_path, max_running=1, max_queued=8)
    started = []

    async def cb(record):
        store.set_delivery(record.task_id, "sent", 1)
        started.append(record.task_id)
        await asyncio.Event().wait()

    q.on_finished(cb)

    async def scenario():
        await q.start()
        record = store.create(kind="generate_image", user_id="u1", prompt="猫")

        async def runner(rec):
            return {"ok": True, "media": ["/x.png"]}

        await q.submit(record, runner)
        await _wait_status(store, record.task_id, {"succeeded"})
        deadline = asyncio.get_running_loop().time() + 10
        while asyncio.get_running_loop().time() < deadline and not started:
            await asyncio.sleep(0.05)
        assert started, "完成回调没有开始，用例前提不成立"
        await q.stop()
        return record.task_id

    task_id = asyncio.run(scenario())
    row = store.get(task_id)
    assert row.delivery_state == "sent"
    assert row.delivery_attempts == 1
    store.close()


def test_startup_guard_stops_the_restart_from_resending_in_flight_tasks(tmp_path):
    """重启时把在途行标成中断，start() 就不会再跑一遍（上游可能已经计费）。"""
    store, q = _queue(tmp_path, max_running=1, owner="instance-a", lease_seconds=60)
    queued = store.create(kind="generate_image", user_id="u1", prompt="猫")
    running = store.create(kind="generate_image", user_id="u1", prompt="狗")
    store.set_status(running.task_id, "running", provider="p1")

    ran = []

    async def resume(rec):
        ran.append(rec.task_id)
        return {"media": ["b.png"]}

    q.on_resume(resume)

    async def scenario():
        marked = q.startup_guard()
        await q.start()
        await _idle(0.4)
        await q.stop()
        return marked

    marked = asyncio.run(scenario())

    assert marked == [queued.task_id, running.task_id]
    assert ran == []
    for task_id in marked:
        row = store.get(task_id)
        assert row.status == "interrupted"
        assert row.error == INTERRUPTED_REASON
        assert row.owner == ""
        assert row.lease_until == 0.0
    assert store.list_active() == []
    # 第二次没有可标的行，是空操作。
    assert q.startup_guard() == []
    store.close()


def test_a_queued_task_marked_interrupted_is_skipped_by_its_worker(tmp_path, caplog):
    """排队途中被标成中断的行，worker 拿到它也只能跳过，绝不执行。"""
    store, q = _queue(tmp_path, max_running=1, owner="instance-a", lease_seconds=60)
    gate = asyncio.Event()
    ran = []

    async def blocker(rec):
        await gate.wait()
        return {"ok": True}

    async def runner(rec):
        ran.append(rec.task_id)
        return {"ok": True}

    async def scenario():
        await q.start()
        first = store.create(kind="generate_image", user_id="u1", prompt="猫")
        second = store.create(kind="generate_image", user_id="u2", prompt="狗")
        await q.submit(first, blocker)
        await asyncio.sleep(0.1)
        await q.submit(second, runner)
        await asyncio.sleep(0.1)
        # 另一个实例做了重启检查：只碰没人持有的行，占着 worker 的那条不动。
        marked = store.mark_interrupted("插件重启", owner="instance-other")
        assert marked == [second.task_id]
        gate.set()
        await _wait_status(store, first.task_id, {"succeeded"})
        await _idle(0.3)
        await q.stop()
        return second.task_id

    with caplog.at_level(logging.INFO):
        second_id = asyncio.run(scenario())

    assert ran == []
    assert store.get(second_id).status == "interrupted"
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "已标为中断" in text
    store.close()


def test_start_skips_a_row_that_is_already_interrupted(tmp_path, monkeypatch, caplog):
    """就算 list_active() 把中断行交回来，start() 也必须跳过它。"""
    store, q = _queue(tmp_path, max_running=1, owner="instance-a", lease_seconds=60)
    record = store.create(kind="generate_image", user_id="u1", prompt="猫")
    task_id = record.task_id
    store.set_status(task_id, "running")
    assert store.mark_interrupted("插件重启", owner="instance-a") == [task_id]

    # 让重启扫描仍然把这行交回来，直击 start() 里的跳过分支。
    monkeypatch.setattr(store, "list_active", lambda: [store.get(task_id)])

    ran = []

    async def resume(rec):
        ran.append(rec.task_id)
        return {"media": ["b.png"]}

    q.on_resume(resume)

    async def scenario():
        await q.start()
        await _idle(0.3)
        await q.stop()

    with caplog.at_level(logging.INFO):
        asyncio.run(scenario())

    assert ran == []
    assert store.get(task_id).status == "interrupted"
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "已中断" in text
    store.close()


@pytest.mark.parametrize("error_kind", ["stop", "runtime"])
def test_video_runner_failure_is_terminal_without_automatic_regeneration(tmp_path, monkeypatch, error_kind):
    """生成异常只记失败；停止异常与普通失败都不能自动重排生成。"""
    from core.providers.base import StopProviderChain

    store, queue = _queue(
        tmp_path, max_running=1, max_queued=8, owner="fixture-video-owner", lease_seconds=30,
    )
    failure = StopProviderChain("fixture uncertain video create") if error_kind == "stop" else RuntimeError("fixture video failure")
    calls = []
    notified = []
    retry_calls = []
    original_retry = queue._schedule_retry

    def track_retry(*args, **kwargs):
        retry_calls.append((args, kwargs))
        return original_retry(*args, **kwargs)

    monkeypatch.setattr(queue, "_schedule_retry", track_retry)

    async def scenario():
        finished = asyncio.Event()

        async def callback(record):
            notified.append((record.task_id, record.status))
            finished.set()

        async def runner(record):
            calls.append(record.task_id)
            raise failure

        queue.on_finished(callback)
        await queue.start()
        record = store.create(kind="generate_video", user_id="fixture-user", provider="fixture-video-provider")
        try:
            await queue.submit(record, runner)
            await asyncio.wait_for(queue._queue.join(), timeout=5)
            await asyncio.wait_for(finished.wait(), timeout=5)
            saved = store.get(record.task_id)
            assert saved.status == "failed"
            assert saved.error == str(failure)
            assert saved.attempts == 1
            assert saved.result == ""
            assert saved.owner == "" and saved.lease_until == 0
            assert calls == [record.task_id]
            assert notified == [(record.task_id, "failed")]
            assert retry_calls == []
            assert queue.stats().running == 0 and queue.stats().waiting == 0
            assert len(store.list_recent()) == 1
        finally:
            await queue.stop()

    try:
        asyncio.run(scenario())
    finally:
        store.close()


