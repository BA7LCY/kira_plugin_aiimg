"""S01/S02/S03/S06 的离线状态回归；不调用生成、网络或真实投递。"""

import asyncio
import json
import time

import pytest

from core.debounce import Debouncer
from core.queue import QueueCancelled, TaskQueue
from core.task_store import TaskStore

# 复用主入口离线夹具，不初始化插件或访问真实服务商。
from test_plugin_lifecycle import _Ctx, _config, plugin_module  # noqa: F401


@pytest.fixture
def store(tmp_path):
    instance = TaskStore(tmp_path)
    yield instance
    instance.close()


async def _wait_until(check, timeout=3.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not check():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("离线状态未在限定时间内到达")
        await asyncio.sleep(0.005)


def _expire(store, task_id):
    store._db.execute(
        "UPDATE tasks SET lease_until=? WHERE task_id=?", (time.time() - 1, task_id)
    )
    store._db.commit()


async def _synthetic_handoff(store, task_id, owner):
    # 仅合成旧版本或外部写入已产生的新代次；不能把此步骤当作业务恢复依据。
    assert store.requeue(task_id) is True
    assert await store.claim(task_id, owner, 60.0) is True
    return store.get(task_id)


async def test_s01_external_cancel_isolates_only_its_running_generation(store):
    queue = TaskQueue(store, max_running=2, max_queued=8, owner="same-instance", lease_seconds=60)
    first_started = asyncio.Event()
    second_started = asyncio.Event()
    release_second = asyncio.Event()
    calls = []
    await queue.start()
    first = store.create(kind="generate_image", user_id="a")
    second = store.create(kind="generate_image", user_id="b")
    queued = store.create(kind="generate_image", user_id="c")

    async def first_runner(record):
        calls.append(record.task_id)
        first_started.set()
        await asyncio.Event().wait()

    async def second_runner(record):
        calls.append(record.task_id)
        second_started.set()
        await release_second.wait()
        return {"media": ["synthetic-b.png"]}

    async def queued_runner(record):
        calls.append(record.task_id)
        return {"media": ["synthetic-c.png"]}

    try:
        await queue.submit(first, first_runner)
        await queue.submit(second, second_runner)
        await queue.submit(queued, queued_runner)
        await asyncio.wait_for(first_started.wait(), 3)
        await asyncio.wait_for(second_started.wait(), 3)
        cancelled_worker = queue._running[first.task_id]
        cancelled_worker.cancel()
        result = await asyncio.wait_for(asyncio.gather(cancelled_worker, return_exceptions=True), 3)
        assert isinstance(result[0], asyncio.CancelledError)
        assert store.get(first.task_id).status == "interrupted"
        assert store.get(second.task_id).status == "running"
        assert store.get(queued.task_id).status == "queued"
        release_second.set()
        await _wait_until(lambda: store.get(queued.task_id).status == "succeeded")
        assert store.get(second.task_id).status == "succeeded"
        assert calls.count(first.task_id) == 1
        assert calls.count(second.task_id) == 1
        assert calls.count(queued.task_id) == 1
    finally:
        release_second.set()
        await queue.stop()


@pytest.mark.parametrize("late_mode", ["result", "error", "cancel"])
@pytest.mark.parametrize("new_owner", ["other-instance", "same-instance"])
async def test_s02_old_generation_cannot_commit_or_notify(store, late_mode, new_owner):
    queue = TaskQueue(store, owner="same-instance", lease_seconds=60)
    record = store.create(kind="generate_image", provider="old-provider")
    entered = asyncio.Event()
    release = asyncio.Event()
    notifications = []

    async def notify(finished):
        notifications.append((finished.task_id, finished.provider))

    async def runner(fresh):
        entered.set()
        await release.wait()
        if late_mode == "error":
            raise RuntimeError("旧代次迟到失败")
        if late_mode == "cancel":
            raise QueueCancelled("旧代次迟到取消")
        return {"media": ["old-result.png"], "provider": "old-provider"}

    queue.on_finished(notify)
    task = asyncio.create_task(queue._run_one(record, runner))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        current = await _synthetic_handoff(store, record.task_id, new_owner)
        assert current.attempts == 2
        before = current.to_dict()
        release.set()
        await asyncio.wait_for(task, 3)
        await asyncio.sleep(0)
        assert store.get(record.task_id).to_dict() == before
        assert notifications == []
        # 新代次仍可正常保存并通知；不能靠禁止所有写回来让防护测试通过。
        store.set_result(record.task_id, json.dumps({"media": ["new-result.png"]}), provider="new-provider")
        finished = store.get(record.task_id)
        assert finished.status == "succeeded"
        await queue._finish(finished)
        assert notifications == [(record.task_id, "new-provider")]
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await queue.stop()


async def test_s02_same_owner_late_cleanup_cannot_release_a_new_attempt(store):
    queue = TaskQueue(store, owner="same-instance", lease_seconds=60)
    record = store.create(kind="generate_image")
    entered = asyncio.Event()
    release = asyncio.Event()

    async def runner(fresh):
        entered.set()
        await release.wait()
        raise asyncio.CancelledError

    task = asyncio.create_task(queue._run_one(record, runner))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        current = await _synthetic_handoff(store, record.task_id, "same-instance")
        before = current.to_dict()
        release.set()
        result = await asyncio.gather(task, return_exceptions=True)
        assert isinstance(result[0], asyncio.CancelledError)
        assert store.get(record.task_id).to_dict() == before
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await queue.stop()


async def test_s02_execute_does_not_upsert_a_stale_execution_snapshot(store):
    record = store.create(kind="generate_image", provider="old-provider")
    assert await store.claim(record.task_id, "old-instance", 60)
    stale = store.get(record.task_id)
    current = await _synthetic_handoff(store, record.task_id, "new-instance")
    before = current.to_dict()
    queue = TaskQueue(store, owner="old-instance", lease_seconds=60)
    calls = []

    async def runner(fresh):
        calls.append(fresh.task_id)
        return {"media": ["old-result.png"]}

    try:
        await queue._execute(stale, runner)
        assert calls == []
        assert store.get(record.task_id).to_dict() == before
    finally:
        await queue.stop()


@pytest.mark.parametrize("owner", ["", "old-instance"])
async def test_s03_unknown_running_is_not_claimable_even_without_a_live_lease(store, owner):
    record = store.create(kind="generate_image")
    if owner:
        assert await store.claim(record.task_id, owner, 60)
        _expire(store, record.task_id)
    else:
        store.set_status(record.task_id, "running")
    before = store.get(record.task_id).to_dict()
    assert await store.claim(record.task_id, "new-instance", 60) is False
    assert store.get(record.task_id).to_dict() == before


async def test_s03_live_lease_observation_never_resubmits_after_expiry(store):
    record = store.create(kind="generate_image")
    assert await store.claim(record.task_id, "old-instance", 60)
    queue = TaskQueue(store, owner="new-instance", lease_seconds=60)
    queue._lease_wait = lambda holder: 0.01
    calls = []

    async def resume(fresh):
        calls.append(fresh.task_id)
        return {"media": ["duplicate-paid-result.png"]}

    queue.on_resume(resume)
    try:
        await queue.start()
        await _wait_until(lambda: record.task_id in queue._retries)
        assert store.get(record.task_id).status == "running"
        _expire(store, record.task_id)
        await _wait_until(lambda: store.get(record.task_id).status != "running")
        assert calls == []
        current = store.get(record.task_id)
        assert current.status == "interrupted"
        assert current.attempts == 1
        assert current.owner == ""
        assert "不会自动重发" in current.error
    finally:
        await queue.stop()


async def test_s03_explicit_unsubmitted_requeue_still_executes_once(store):
    record = store.create(kind="generate_image")
    assert await store.claim(record.task_id, "old-instance", 60)
    # 此正向控制明确确认尚未提交，主动调用安全重排接口，不以过期作证明。
    assert store.requeue(record.task_id) is True
    queue = TaskQueue(store, owner="new-instance", lease_seconds=60)
    calls = []

    async def resume(fresh):
        calls.append((fresh.task_id, fresh.attempts))
        return {"media": ["only-result.png"]}

    queue.on_resume(resume)
    try:
        await queue.start()
        await _wait_until(lambda: store.get(record.task_id).status == "succeeded")
        assert calls == [(record.task_id, 2)]
        assert store.get(record.task_id).owner == ""
    finally:
        await queue.stop()


@pytest.mark.parametrize("method", ["set_result", "set_error", "set_status", "set_audit", "cancel", "requeue"])
async def test_s02_store_writes_compare_owner_and_attempts(store, method):
    record = store.create(kind="generate_image")
    assert await store.claim(record.task_id, "same-instance", 60)
    stale = store.get(record.task_id)
    current = await _synthetic_handoff(store, record.task_id, "same-instance")
    before = current.to_dict()
    kwargs = {"expected_owner": stale.owner, "expected_attempts": stale.attempts}
    if method == "set_result":
        result = store.set_result(record.task_id, '{"old": true}', **kwargs)
    elif method == "set_error":
        result = store.set_error(record.task_id, "旧失败", **kwargs)
    elif method == "set_status":
        result = store.set_status(record.task_id, "failed", **kwargs)
    elif method == "set_audit":
        result = store.set_audit(record.task_id, final_prompt="旧提示词", **kwargs)
    else:
        result = getattr(store, method)(record.task_id, **kwargs)
    assert result is False
    assert store.get(record.task_id).to_dict() == before


async def test_s02_lease_renewal_and_release_are_attempt_fenced(store):
    record = store.create(kind="generate_image")
    assert await store.claim(record.task_id, "same-instance", 60)
    current = await _synthetic_handoff(store, record.task_id, "same-instance")
    before = current.to_dict()
    assert await store.heartbeat(record.task_id, "same-instance", 120, expected_attempts=1) is False
    assert store.release_now(record.task_id, "same-instance", expected_attempts=1) is False
    await store.release(record.task_id, "same-instance", expected_attempts=1)
    assert store.get(record.task_id).to_dict() == before
    assert await store.heartbeat(record.task_id, "same-instance", 120, expected_attempts=2) is True
    assert store.get(record.task_id).lease_until > before["lease_until"]
    assert store.release_now(record.task_id, "same-instance", expected_attempts=2) is True
    assert store.get(record.task_id).owner == ""
    assert store.get(record.task_id).attempts == 2


@pytest.mark.parametrize("partial", [{"expected_owner": "a"}, {"expected_attempts": 1}])
def test_s02_execution_fence_requires_both_components(store, partial):
    record = store.create(kind="generate_image")
    with pytest.raises(ValueError, match="一起"):
        store.set_result(record.task_id, "{}", **partial)
    assert store.get(record.task_id).status == "queued"


async def test_s01_interrupt_task_is_single_record_and_generation_fenced(store):
    first = store.create(kind="generate_image", user_id="a")
    second = store.create(kind="generate_image", user_id="b")
    queued = store.create(kind="generate_image", user_id="c")
    assert await store.claim(first.task_id, "same-instance", 60)
    assert await store.claim(second.task_id, "same-instance", 60)
    assert store.interrupt_task(first.task_id, "单任务中断", expected_owner="same-instance", expected_attempts=99) is False
    assert store.interrupt_task(first.task_id, "单任务中断", expected_owner="same-instance", expected_attempts=1) is True
    assert store.get(first.task_id).status == "interrupted"
    assert store.get(second.task_id).status == "running"
    assert store.get(queued.task_id).status == "queued"
    assert store.interrupt_task(first.task_id, "不能二次修改", expected_owner="same-instance", expected_attempts=1) is False
    assert store.get(first.task_id).error == "单任务中断"


def test_s06_late_forget_does_not_remove_a_new_reservation(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("core.debounce.time.monotonic", lambda: clock[0])
    debounce = Debouncer(seconds=3)
    debounce.remember("same-input", "task-a")
    clock[0] = 4.0
    assert debounce.duplicate_of("same-input") == ""
    debounce.remember("same-input", "task-b")
    assert debounce.forget("same-input", expected_task_id="task-a") is False
    # 后续 C 仍复用 B，而不是再生成一份。
    assert debounce.duplicate_of("same-input") == "task-b"
    assert debounce.forget("same-input", expected_task_id="task-b") is True
    assert debounce.duplicate_of("same-input") == ""
    assert debounce.forget("", expected_task_id="task-b") is False


async def test_s02_ownerless_queue_keeps_an_execution_generation(store):
    # 旧单实例队列不启用共享租约，但仍须取得执行代次，不能退回无条件写入。
    queue = TaskQueue(store)
    record = store.create(kind="generate_image")
    seen = []

    async def runner(fresh):
        seen.append((fresh.owner, fresh.attempts))
        claimed = store.get(fresh.task_id)
        assert claimed.owner == fresh.owner and fresh.owner
        assert claimed.attempts == fresh.attempts == 1
        assert claimed.lease_until <= time.time()
        return {"media": ["single-instance-result.png"]}

    try:
        await queue._run_one(record, runner)
        assert len(seen) == 1 and seen[0][0] and seen[0][1] == 1
        current = store.get(record.task_id)
        assert current.status == "succeeded"
        assert current.attempts == 1
        assert current.owner == ""
        assert current.lease_until == 0
    finally:
        await queue.stop()


async def test_s03_expiry_quarantine_rechecks_lease_atomically(store):
    record = store.create(kind="generate_image")
    assert await store.claim(record.task_id, "live-instance", 60)
    current = store.get(record.task_id)
    before = current.to_dict()
    fence = {"expected_owner": current.owner, "expected_attempts": current.attempts}
    assert store.interrupt_task(record.task_id, expired_before=time.time(), **fence) is False
    assert store.get(record.task_id).to_dict() == before
    _expire(store, record.task_id)
    assert store.interrupt_task(record.task_id, expired_before=time.time(), **fence) is True
    assert store.get(record.task_id).status == "interrupted"
    assert store.get(record.task_id).attempts == current.attempts


@pytest.mark.parametrize("method", ["claim_notification", "release_notification"])
async def test_s02_notification_is_fenced_to_its_generation(store, method):
    record = store.create(kind="generate_image")
    assert await store.claim(record.task_id, "same-instance", 60)
    stale = store.get(record.task_id)
    current = await _synthetic_handoff(store, record.task_id, "same-instance")
    assert store.set_result(current.task_id, json.dumps({"media": ["new-result.png"]})) is True
    assert store.release_now(current.task_id, current.owner, expected_attempts=current.attempts) is True
    if method == "release_notification":
        assert store.claim_notification(current.task_id, expected_attempts=current.attempts) is True
    before = store.get(current.task_id).to_dict()
    before_notification = tuple(store._db.execute(
        "SELECT notified, notify_attempts FROM tasks WHERE task_id=?", (current.task_id,)
    ).fetchone())
    assert getattr(store, method)(current.task_id, expected_attempts=stale.attempts) is False
    assert store.get(current.task_id).to_dict() == before
    assert tuple(store._db.execute(
        "SELECT notified, notify_attempts FROM tasks WHERE task_id=?", (current.task_id,)
    ).fetchone()) == before_notification
    assert getattr(store, method)(current.task_id, expected_attempts=current.attempts) is True
    assert tuple(store._db.execute(
        "SELECT notified, notify_attempts FROM tasks WHERE task_id=?", (current.task_id,)
    ).fetchone()) == (int(method == "claim_notification"), 1)


async def test_s02_claim_record_snapshot_blocks_interleaving_writes(store, tmp_path):
    import sqlite3

    record = store.create(kind="generate_image")
    other = TaskStore(tmp_path)
    other._db.execute("PRAGMA busy_timeout=1")
    original = store._db
    observed = []

    class ObserveSnapshotRead:
        def execute(self, sql, parameters=()):
            if sql == "SELECT * FROM tasks WHERE task_id=?":
                # 在 UPDATE 与 SELECT 之间合成另一连接的写入；同一短事务须阻止它插入。
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    other._db.execute(
                        "UPDATE tasks SET owner=?, attempts=attempts+1 WHERE task_id=?",
                        ("interleaving-instance", record.task_id),
                    )
                observed.append(True)
            return original.execute(sql, parameters)

        def __getattr__(self, name):
            return getattr(original, name)

    store._db = ObserveSnapshotRead()
    try:
        claimed = await store.claim_record(record.task_id, "claiming-instance", 60)
        assert observed == [True]
        assert (claimed.owner, claimed.attempts) == ("claiming-instance", 1)
        assert (other.get(record.task_id).owner, other.get(record.task_id).attempts) == ("claiming-instance", 1)
    finally:
        store._db = original
        other.close()


async def test_s02_claim_record_rolls_back_when_snapshot_read_fails(store):
    record = store.create(kind="generate_image")
    before = store.get(record.task_id).to_dict()
    original = store._db

    class FailSnapshotRead:
        def execute(self, sql, parameters=()):
            if sql == "SELECT * FROM tasks WHERE task_id=?":
                raise OSError("离线快照读取失败")
            return original.execute(sql, parameters)

        def __getattr__(self, name):
            return getattr(original, name)

    store._db = FailSnapshotRead()
    try:
        with pytest.raises(OSError, match="离线快照读取失败"):
            await store.claim_record(record.task_id, "claiming-instance", 60)
    finally:
        store._db = original
    assert not store._db.in_transaction
    assert store.get(record.task_id).to_dict() == before
    claimed = await store.claim_record(record.task_id, "claiming-instance", 60)
    assert claimed.attempts == 1


async def test_s02_finish_rejects_stale_committed_generation(store):
    queue = TaskQueue(store)
    notices = []

    async def callback(record):
        notices.append((record.attempts, record.result))

    queue.on_finished(callback)
    record = store.create(kind="generate_image")
    assert await store.claim(record.task_id, "old-instance", 60)
    stale = store.get(record.task_id)
    # 仅合成旧版本或外部已调度的旧完成快照；不把到期当作未提交证明。
    stale.status = "succeeded"
    stale.result = json.dumps({"media": ["old-result.png"]})
    current = await _synthetic_handoff(store, record.task_id, "new-instance")
    payload = json.dumps({"media": ["new-result.png"]})
    assert store.set_result(
        current.task_id, payload, expected_owner=current.owner, expected_attempts=current.attempts
    ) is True
    assert store.release_now(current.task_id, current.owner, expected_attempts=current.attempts) is True
    current = store.get(record.task_id)
    before = current.to_dict()
    try:
        await queue._finish(stale)
        assert notices == []
        assert store.get(record.task_id).to_dict() == before
        assert tuple(store._db.execute(
            "SELECT notified, notify_attempts FROM tasks WHERE task_id=?", (record.task_id,)
        ).fetchone()) == (0, 0)
        await queue._finish(current)
        assert notices == [(current.attempts, payload)]
        assert tuple(store._db.execute(
            "SELECT notified, notify_attempts FROM tasks WHERE task_id=?", (record.task_id,)
        ).fetchone()) == (1, 1)
    finally:
        await queue.stop()


@pytest.mark.parametrize("current_owner", ["old-instance", "new-instance"])
async def test_s02_patch_rejects_a_superseded_generation(store, current_owner):
    record = store.create(kind="generate_image", extra={"keep": "原字段"})
    assert await store.claim(record.task_id, "old-instance", 60)
    stale = store.get(record.task_id)
    current = await _synthetic_handoff(store, record.task_id, current_owner)
    before = current.to_dict()
    assert store.patch(
        record.task_id, extra={"final_prompt": "旧提示词"},
        result={"media": ["old-result.png"]}, provider="old-provider",
        expected_owner=stale.owner, expected_attempts=stale.attempts,
    ) is False
    assert store.get(record.task_id).to_dict() == before
    assert store.patch(
        record.task_id, extra={"final_prompt": "新提示词"}, provider="new-provider",
        expected_owner=current.owner, expected_attempts=current.attempts,
    ) is True
    saved = store.get(record.task_id)
    assert saved.extra == {"keep": "原字段", "final_prompt": "新提示词"}
    assert saved.provider == "new-provider"
    assert saved.owner == current.owner and saved.attempts == current.attempts
    assert saved.status == "running"


async def test_s02_patch_rechecks_its_fence_after_reading_extra(store):
    record = store.create(kind="generate_image", extra={"keep": "旧读取"})
    assert await store.claim(record.task_id, "old-instance", 60)
    stale = store.get(record.task_id)
    original = store._db
    handed_off = []

    class HandoffAfterExtraRead:
        def execute(self, sql, parameters=()):
            cursor = original.execute(sql, parameters)
            if "SELECT extra FROM tasks" in sql and not handed_off:
                # 仅合成跨进程在读取与UPDATE之间交接，不以到期证明可安全生成。
                original.execute(
                    "UPDATE tasks SET owner=?, attempts=attempts+1, extra=? WHERE task_id=?",
                    ("new-instance", json.dumps({"keep": "新代次"}), record.task_id),
                )
                handed_off.append(True)
            return cursor

        def __getattr__(self, name):
            return getattr(original, name)

    store._db = HandoffAfterExtraRead()
    try:
        assert store.patch(
            record.task_id, extra={"final_prompt": "迟到旧提示词"}, provider="old-provider",
            expected_owner=stale.owner, expected_attempts=stale.attempts,
        ) is False
    finally:
        store._db = original
    saved = store.get(record.task_id)
    assert handed_off == [True]
    assert saved.extra == {"keep": "新代次"}
    assert saved.provider == record.provider
    assert saved.owner == "new-instance" and saved.attempts == 2
    assert saved.status == "running"


async def test_s02_fenced_patch_cannot_modify_a_terminal_task_but_plain_recovery_can(store):
    record = store.create(kind="generate_video", extra={"generated": "已有原单"})
    assert await store.claim(record.task_id, "same-instance", 60)
    held = store.get(record.task_id)
    assert store.set_error(record.task_id, "保留生成失败") is True
    before = store.get(record.task_id).to_dict()
    assert store.patch(
        record.task_id, extra={"late": True},
        expected_owner=held.owner, expected_attempts=held.attempts,
    ) is False
    assert store.get(record.task_id).to_dict() == before
    assert store.patch(record.task_id, extra={"video_recovery": {"state": "registered"}}) is True
    saved = store.get(record.task_id)
    assert saved.extra == {"generated": "已有原单", "video_recovery": {"state": "registered"}}
    assert saved.status == "failed" and saved.error == "保留生成失败"
    assert store.patch(
        "memory-frame-not-in-db", extra={"first_frame": "synthetic-frame.png"},
        expected_owner=held.owner, expected_attempts=held.attempts,
    ) is False
    assert store.get("memory-frame-not-in-db") is None


@pytest.mark.parametrize("partial", [{"expected_owner": "a"}, {"expected_attempts": 1}])
def test_s02_patch_fence_requires_both_components(store, partial):
    record = store.create(kind="generate_image")
    before = store.get(record.task_id).to_dict()
    with pytest.raises(ValueError, match="一起"):
        store.patch(record.task_id, extra={"unsafe": True}, **partial)
    assert store.get(record.task_id).to_dict() == before


# 批量条目仍属于父任务；每次执行必须沿用父记录的不可变执行代次。
def _audit_item_rows(store, task_id):
    return [
        dict(row) for row in store._db.execute(
            "SELECT * FROM task_items WHERE task_id=? ORDER BY idx", (task_id,)
        ).fetchall()
    ]


def _audit_item_parent(store, task_id):
    row = store._db.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
    return dict(row) if row is not None else None


def _audit_item_write(store, task_id, method, **fence):
    if method == "seed_items":
        return store.seed_items(task_id, [(0, "accepted-new-0"), (1, "accepted-new-1")], **fence)
    return store.set_item(task_id, 0, "succeeded", image_ref="accepted-new.png", **fence)


@pytest.mark.parametrize("method", ["seed_items", "set_item"])
@pytest.mark.parametrize("next_owner", ["owner-A", "owner-B"])
async def test_s02_item_writes_reject_a_superseded_parent_generation(store, method, next_owner):
    record = store.create(kind="generate_image", extra={"batch": True})
    assert await store.claim(record.task_id, "owner-A", 60)
    held = store.get(record.task_id)
    store.seed_items(record.task_id, [(0, "original-0"), (1, "original-1")])
    current = await _synthetic_handoff(store, record.task_id, next_owner)
    assert current.attempts == held.attempts + 1
    before_items = _audit_item_rows(store, record.task_id)
    before_parent = _audit_item_parent(store, record.task_id)
    assert _audit_item_write(
        store, record.task_id, method,
        expected_owner=held.owner, expected_attempts=held.attempts,
    ) is False
    assert _audit_item_rows(store, record.task_id) == before_items
    assert _audit_item_parent(store, record.task_id) == before_parent
    assert _audit_item_write(
        store, record.task_id, method,
        expected_owner=current.owner, expected_attempts=current.attempts,
    ) is True
    assert _audit_item_rows(store, record.task_id) != before_items
    assert _audit_item_parent(store, record.task_id) == before_parent


@pytest.mark.parametrize("method", ["seed_items", "set_item"])
@pytest.mark.parametrize("parent_state", ["cancelled", "missing"])
async def test_s02_item_writes_preserve_cancelled_or_missing_parents(store, method, parent_state):
    if parent_state == "cancelled":
        record = store.create(kind="generate_image")
        assert await store.claim(record.task_id, "owner-A", 60)
        held = store.get(record.task_id)
        task_id = record.task_id
        assert store.cancel(task_id) is True
    else:
        # 普通条目接口历史上允许孤立行，不能借此新建一个内存帧父任务。
        task_id = "memory-item-parent-not-in-db"
        held = None
    store.seed_items(task_id, [(0, "original-0"), (1, "original-1")])
    before_items = _audit_item_rows(store, task_id)
    before_parent = _audit_item_parent(store, task_id)
    assert _audit_item_write(
        store, task_id, method,
        expected_owner=held.owner if held else "owner-A",
        expected_attempts=held.attempts if held else 1,
    ) is False
    assert _audit_item_rows(store, task_id) == before_items
    assert _audit_item_parent(store, task_id) == before_parent
    # 不提供执行代次仍保留普通补取/孤立条目语义，也不会新增父任务行。
    assert _audit_item_write(store, task_id, method) is True
    assert _audit_item_rows(store, task_id) != before_items
    assert _audit_item_parent(store, task_id) == before_parent


@pytest.mark.parametrize("method", ["seed_items", "set_item"])
@pytest.mark.parametrize("partial", [{"expected_owner": "owner-A"}, {"expected_attempts": 1}])
def test_s02_item_fence_requires_both_components(store, method, partial):
    record = store.create(kind="generate_image")
    store.seed_items(record.task_id, [(0, "original-0")])
    before_items = _audit_item_rows(store, record.task_id)
    before_parent = _audit_item_parent(store, record.task_id)
    with pytest.raises(ValueError, match="一起"):
        _audit_item_write(store, record.task_id, method, **partial)
    assert _audit_item_rows(store, record.task_id) == before_items
    assert _audit_item_parent(store, record.task_id) == before_parent


@pytest.mark.parametrize("method", ["seed_items", "set_item"])
async def test_s02_item_transaction_blocks_a_competing_parent_handoff(store, method):
    import sqlite3

    record = store.create(kind="generate_image")
    assert await store.claim(record.task_id, "owner-A", 60)
    held = store.get(record.task_id)
    store.seed_items(record.task_id, [(0, "original-0"), (1, "original-1")])
    before_parent = _audit_item_parent(store, record.task_id)
    connection = store._db
    database_path = connection.execute("PRAGMA database_list").fetchone()["file"]
    peer = sqlite3.connect(database_path, timeout=0.0)
    blocked = []
    attempted = []

    class Proxy:
        def execute(self, sql, args=()):
            if sql.startswith("DELETE FROM task_items") or sql.startswith("UPDATE task_items SET"):
                attempted.append(sql)
                try:
                    peer.execute(
                        "UPDATE tasks SET owner='owner-B', attempts=2 WHERE task_id=?",
                        (record.task_id,),
                    )
                    peer.commit()
                except sqlite3.OperationalError as exc:
                    blocked.append(str(exc))
                    peer.rollback()
            return connection.execute(sql, args)

        def __getattr__(self, name):
            return getattr(connection, name)

    store._db = Proxy()
    try:
        assert _audit_item_write(
            store, record.task_id, method,
            expected_owner=held.owner, expected_attempts=held.attempts,
        ) is True
        assert len(attempted) == 1
        assert blocked == ["database is locked"]
        assert _audit_item_parent(store, record.task_id) == before_parent
        after_items = _audit_item_rows(store, record.task_id)
        # 当前写事务结束后外部代次能推进；旧代次不能在下一次调用回写。
        peer.execute(
            "UPDATE tasks SET owner='owner-B', attempts=2 WHERE task_id=?", (record.task_id,)
        )
        peer.commit()
        assert _audit_item_write(
            store, record.task_id, method,
            expected_owner=held.owner, expected_attempts=held.attempts,
        ) is False
        assert _audit_item_rows(store, record.task_id) == after_items
    finally:
        store._db = connection
        peer.close()


@pytest.mark.parametrize("method", ["seed_items", "set_item"])
def test_s02_item_writes_accept_a_valid_queued_parent(store, method):
    record = store.create(kind="generate_image")
    store.seed_items(record.task_id, [(0, "original-0")])
    before_parent = _audit_item_parent(store, record.task_id)
    assert record.status == "queued" and record.owner == "" and record.attempts == 0
    assert _audit_item_write(
        store, record.task_id, method,
        expected_owner=record.owner, expected_attempts=record.attempts,
    ) is True
    assert _audit_item_parent(store, record.task_id) == before_parent
    if method == "seed_items":
        assert store.seed_items(
            record.task_id, [], expected_owner=record.owner, expected_attempts=record.attempts,
        ) is True
        assert _audit_item_rows(store, record.task_id) == []
    else:
        assert store.list_items(record.task_id)[0]["image_ref"] == "accepted-new.png"


def test_s02_set_item_rejects_a_missing_index_without_creating_rows(store):
    record = store.create(kind="generate_image")
    store.seed_items(record.task_id, [(0, "original-0")])
    before_items = _audit_item_rows(store, record.task_id)
    before_parent = _audit_item_parent(store, record.task_id)
    assert store.set_item(
        record.task_id, 42, "succeeded",
        expected_owner=record.owner, expected_attempts=record.attempts,
    ) is False
    assert store.set_item("missing-item-and-parent", 42, "succeeded") is False
    assert _audit_item_rows(store, record.task_id) == before_items
    assert _audit_item_parent(store, record.task_id) == before_parent
    assert _audit_item_rows(store, "missing-item-and-parent") == []
    assert store.get("missing-item-and-parent") is None


async def test_s02_fenced_seed_items_rolls_back_an_insert_failure(store):
    import sqlite3

    record = store.create(kind="generate_image")
    assert await store.claim(record.task_id, "owner-A", 60)
    held = store.get(record.task_id)
    store.seed_items(record.task_id, [(0, "original-0"), (1, "original-1")])
    before_items = _audit_item_rows(store, record.task_id)
    before_parent = _audit_item_parent(store, record.task_id)
    with pytest.raises(sqlite3.IntegrityError):
        store.seed_items(
            record.task_id, [(0, "duplicate-0"), (0, "duplicate-1")],
            expected_owner=held.owner, expected_attempts=held.attempts,
        )
    assert _audit_item_rows(store, record.task_id) == before_items
    assert _audit_item_parent(store, record.task_id) == before_parent
    assert store.seed_items(
        record.task_id, [(0, "accepted-new-0")],
        expected_owner=held.owner, expected_attempts=held.attempts,
    ) is True


async def test_s02_real_batch_queue_cancel_finishes_only_its_active_items(
    store, plugin_module, tmp_path, monkeypatch,
):
    """走真实主入口批处理与队列取消，只替换网络生成动作。"""
    import aiohttp

    async def forbidden_http(*args, **kwargs):
        raise AssertionError("取消状态回归不得访问真实HTTP")

    monkeypatch.setattr(aiohttp.ClientSession, "_request", forbidden_http)
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    plugin._store = store
    plugin.plugin_cfg["section_queue"]["batch_concurrency"] = 1
    started = asyncio.Event()
    called = []
    stopped = []

    async def generate(sub, **kwargs):
        called.append(sub.task_id)
        if sub.prompt == "already-done":
            return {"media": ["synthetic-done.png"], "refs": ["already-done-ref"]}
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.append(sub.task_id)

    plugin._run_image_chain = generate
    queue = TaskQueue(store, max_running=1, max_queued=8, owner="owner-A", lease_seconds=60)
    await queue.start()
    record = store.create(
        kind="generate_image_batch", user_id="cancel-a", prompt="synthetic-batch",
        extra={"prompts": ["already-done", "running", "queued"]},
    )
    other = store.create(kind="generate_image_batch", user_id="keep-b")
    assert await store.claim(other.task_id, "owner-B", 60)
    store.seed_items(other.task_id, [(0, "other-running"), (1, "other-queued")])
    store.set_item(other.task_id, 0, "running")
    other_parent = _audit_item_parent(store, other.task_id)
    other_items = _audit_item_rows(store, other.task_id)
    try:
        await queue.submit(record, plugin._run_batch)
        await asyncio.wait_for(started.wait(), 3)
        held = store.get(record.task_id)
        before_items = _audit_item_rows(store, record.task_id)
        assert [item["state"] for item in before_items] == ["done", "running", "queued"]
        assert await queue.cancel(record.task_id) is True
        await asyncio.wait_for(queue._queue.join(), 3)
        assert store.get(record.task_id).status == "cancelled"
        after_items = _audit_item_rows(store, record.task_id)
        assert [item["state"] for item in after_items] == ["done", "failed", "failed"]
        assert after_items[0] == before_items[0], "已完成条目及图库引用不能被取消覆盖"
        assert [item["error"] for item in after_items[1:]] == ["任务被取消", "任务被取消"]
        assert called == [record.task_id + "-0", record.task_id + "-1"]
        assert stopped == [record.task_id + "-1"], "取消须收齐实际开跑的子协程"
        assert _audit_item_parent(store, other.task_id) == other_parent
        assert _audit_item_rows(store, other.task_id) == other_items
        assert store.set_item(
            record.task_id, 1, "running", expected_owner=held.owner,
            expected_attempts=held.attempts,
        ) is False
        assert _audit_item_rows(store, record.task_id) == after_items
    finally:
        await queue.stop()


@pytest.mark.parametrize("same_owner", [False, True])
async def test_s02_cancel_items_cannot_be_cleaned_by_a_superseded_generation(store, same_owner):
    record = store.create(kind="generate_image_batch")
    assert await store.claim(record.task_id, "owner-A", 60)
    old = store.get(record.task_id)
    fresh = await _synthetic_handoff(store, record.task_id, "owner-A" if same_owner else "owner-B")
    store.seed_items(record.task_id, [(0, "new-running"), (1, "new-queued"), (2, "new-done")])
    store.set_item(record.task_id, 0, "running")
    store.set_item(record.task_id, 2, "done", image_ref="keep-new-done")
    before_parent = _audit_item_parent(store, record.task_id)
    before_items = _audit_item_rows(store, record.task_id)
    assert store.cancel(
        record.task_id, expected_owner=old.owner, expected_attempts=old.attempts,
    ) is False
    assert _audit_item_parent(store, record.task_id) == before_parent
    assert _audit_item_rows(store, record.task_id) == before_items
    assert store.cancel(
        record.task_id, expected_owner=fresh.owner, expected_attempts=fresh.attempts,
    ) is True
    after_items = _audit_item_rows(store, record.task_id)
    assert [item["state"] for item in after_items] == ["failed", "failed", "done"]
    assert after_items[2] == before_items[2]


@pytest.mark.parametrize("fenced", [False, True])
async def test_s02_cancel_item_transaction_blocks_a_competing_parent_handoff(store, fenced):
    import sqlite3

    record = store.create(kind="generate_image_batch")
    assert await store.claim(record.task_id, "owner-A", 60)
    held = store.get(record.task_id)
    store.seed_items(record.task_id, [(0, "running"), (1, "queued"), (2, "done")])
    store.set_item(record.task_id, 0, "running")
    store.set_item(record.task_id, 2, "done", image_ref="keep-done")
    done = _audit_item_rows(store, record.task_id)[2]
    connection = store._db
    database_path = connection.execute("PRAGMA database_list").fetchone()["file"]
    peer = sqlite3.connect(database_path, timeout=0.0)
    blocked = []
    attempted = []

    class Proxy:
        def execute(self, sql, args=()):
            if sql.startswith("UPDATE task_items SET"):
                attempted.append(sql)
                try:
                    peer.execute(
                        "UPDATE tasks SET status='running', owner='owner-B', attempts=2 WHERE task_id=?",
                        (record.task_id,),
                    )
                    peer.commit()
                except sqlite3.OperationalError as exc:
                    blocked.append(str(exc))
                    peer.rollback()
            return connection.execute(sql, args)

        def __getattr__(self, name):
            return getattr(connection, name)

    store._db = Proxy()
    try:
        fence = {"expected_owner": held.owner, "expected_attempts": held.attempts} if fenced else {}
        assert store.cancel(record.task_id, **fence) is True
        assert len(attempted) == 1
        assert blocked == ["database is locked"]
        assert store.get(record.task_id).status == "cancelled"
        assert store.get(record.task_id).owner == held.owner
        assert store.get(record.task_id).attempts == held.attempts
        after_items = _audit_item_rows(store, record.task_id)
        assert [item["state"] for item in after_items] == ["failed", "failed", "done"]
        assert after_items[2] == done
    finally:
        store._db = connection
        peer.close()


@pytest.mark.parametrize("fenced", [False, True])
async def test_s02_cancel_items_rolls_back_parent_and_children_on_write_failure(store, fenced):
    record = store.create(kind="generate_image_batch")
    assert await store.claim(record.task_id, "owner-A", 60)
    held = store.get(record.task_id)
    store.seed_items(record.task_id, [(0, "running"), (1, "queued")])
    store.set_item(record.task_id, 0, "running")
    before_parent = _audit_item_parent(store, record.task_id)
    before_items = _audit_item_rows(store, record.task_id)
    connection = store._db

    class Proxy:
        def execute(self, sql, args=()):
            if sql.startswith("UPDATE task_items SET"):
                raise OSError("离线取消子项写入失败")
            return connection.execute(sql, args)

        def __getattr__(self, name):
            return getattr(connection, name)

    fence = {"expected_owner": held.owner, "expected_attempts": held.attempts} if fenced else {}
    store._db = Proxy()
    try:
        with pytest.raises(OSError, match="离线取消子项写入失败"):
            store.cancel(record.task_id, **fence)
        assert _audit_item_parent(store, record.task_id) == before_parent
        assert _audit_item_rows(store, record.task_id) == before_items
    finally:
        store._db = connection
    assert store.cancel(record.task_id, **fence) is True
    assert [item["state"] for item in _audit_item_rows(store, record.task_id)] == ["failed", "failed"]


# 原非作者S02残余：终态同代次不再拥有执行器字段写权；普通补取仍兼容。
@pytest.mark.parametrize("terminal", ["succeeded", "partial", "failed", "cancelled", "interrupted"])
async def test_s02_status_v2_terminal_same_generation_cannot_change_producer(store, terminal):
    record = store.create(kind="generate_image")
    held = await store.claim_record(record.task_id, "owner-A", 60)
    assert held is not None
    assert store.set_status(record.task_id, terminal, provider="terminal-owner") is True
    before = _audit_item_parent(store, record.task_id)
    assert (before["owner"], before["attempts"]) == (held.owner, held.attempts)
    applied = store.set_status(
        record.task_id, terminal, provider="late-producer",
        expected_owner=held.owner, expected_attempts=held.attempts,
    )
    assert applied is False
    assert _audit_item_parent(store, record.task_id) == before


@pytest.mark.parametrize("active", ["queued", "running"])
async def test_s02_status_v2_active_generation_keeps_owned_status_writes(store, active):
    record = store.create(kind="generate_image")
    held = await store.claim_record(record.task_id, "owner-A", 60) if active == "running" else store.get(record.task_id)
    assert held is not None and held.status == active
    before = _audit_item_parent(store, record.task_id)
    assert store.set_status(
        record.task_id, active, provider="owned-active",
        expected_owner=held.owner, expected_attempts=held.attempts,
    ) is True
    after = _audit_item_parent(store, record.task_id)
    assert after["provider"] == "owned-active"
    assert after["status"] == active
    assert {key: value for key, value in after.items() if key != "provider"} == {
        key: value for key, value in before.items() if key != "provider"
    }


@pytest.mark.parametrize("terminal", ["succeeded", "partial", "failed", "cancelled", "interrupted"])
async def test_s02_status_v2_plain_terminal_updates_keep_legacy_semantics(store, terminal):
    record = store.create(kind="generate_image")
    held = await store.claim_record(record.task_id, "owner-A", 60)
    assert held is not None
    assert store.set_status(record.task_id, terminal, provider="terminal-owner") is True
    before = _audit_item_parent(store, record.task_id)
    assert store.set_status(
        record.task_id, terminal, provider="ordinary-correction",
        finished_at=before["finished_at"] + 7,
    ) is True
    after = _audit_item_parent(store, record.task_id)
    assert after["provider"] == "ordinary-correction"
    assert after["finished_at"] == before["finished_at"] + 7
    changed = {"provider", "finished_at"}
    assert {key: value for key, value in after.items() if key not in changed} == {
        key: value for key, value in before.items() if key not in changed
    }


async def test_s02_status_v2_ordinary_delivery_partial_and_recovery_patch_remain_available(store):
    failed = store.create(kind="generate_video")
    assert await store.claim_record(failed.task_id, "owner-A", 60) is not None
    assert store.set_error(failed.task_id, "原生成失败") is True
    failed_before = _audit_item_parent(store, failed.task_id)
    assert store.patch(
        failed.task_id, extra={"video_recovery": {"state": "offline-check"}},
        provider="recovery-owner",
    ) is True
    recovered = store.get(failed.task_id)
    assert recovered.status == "failed"
    assert recovered.error == "原生成失败"
    assert recovered.extra["video_recovery"] == {"state": "offline-check"}
    assert (recovered.owner, recovered.attempts) == (failed_before["owner"], failed_before["attempts"])
    successful = store.create(kind="generate_image")
    assert await store.claim_record(successful.task_id, "owner-A", 60) is not None
    assert store.set_result(successful.task_id, json.dumps({"media": ["successful-offline.png"]})) is True
    successful_before = _audit_item_parent(store, successful.task_id)
    assert store.set_status(successful.task_id, "partial", provider="ordinary-delivery") is True
    successful_after = _audit_item_parent(store, successful.task_id)
    assert successful_after["status"] == "partial"
    assert successful_after["provider"] == "ordinary-delivery"
    assert successful_after["result"] == successful_before["result"]
    assert successful_after["error"] == successful_before["error"]
    assert (successful_after["owner"], successful_after["attempts"]) == (
        successful_before["owner"], successful_before["attempts"],
    )


async def test_s02_status_v2_terminal_fence_is_checked_before_transition_validation(store):
    record = store.create(kind="generate_image")
    held = await store.claim_record(record.task_id, "owner-A", 60)
    assert held is not None
    assert store.set_status(record.task_id, "succeeded", provider="terminal-owner") is True
    before = _audit_item_parent(store, record.task_id)
    assert store.set_status(
        record.task_id, "running", provider="late-producer", started_at=17, finished_at=29,
        expected_owner=held.owner, expected_attempts=held.attempts,
    ) is False
    assert _audit_item_parent(store, record.task_id) == before
    with pytest.raises(ValueError):
        store.set_status(record.task_id, "running", provider="ordinary-invalid-transition")
    assert _audit_item_parent(store, record.task_id) == before


async def test_s02_status_v2_status_cas_rechecks_completion_after_snapshot_read(store, tmp_path, monkeypatch):
    record = store.create(kind="generate_image")
    held = await store.claim_record(record.task_id, "owner-A", 60)
    assert held is not None
    peer = TaskStore(tmp_path)
    original_get = store.get
    completions = []

    def get_then_complete(task_id):
        snapshot = original_get(task_id)
        if task_id == record.task_id and not completions:
            # 第二真实连接在字段写入前完成任务；不伪造所有者或重发请求。
            assert peer.set_status(task_id, "succeeded", provider="current-terminal", finished_at=1800) is True
            completions.append(_audit_item_parent(peer, task_id))
        return snapshot

    monkeypatch.setattr(store, "get", get_then_complete)
    try:
        assert store.set_status(
            record.task_id, "running", provider="late-producer",
            expected_owner=held.owner, expected_attempts=held.attempts,
        ) is False
        assert len(completions) == 1
        assert _audit_item_parent(store, record.task_id) == completions[0]
    finally:
        peer.close()
