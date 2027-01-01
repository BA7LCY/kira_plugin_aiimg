"""TaskStore 的持久化测试（SQLite）。"""

import json
import logging
import time
import zipfile

import pytest

from core.export import export_records
from core.task_store import INTERRUPTED_REASON, TaskRecord, TaskStore


def _store(tmp_path) -> TaskStore:
    return TaskStore(tmp_path)


def test_create_and_get(tmp_path):
    store = _store(tmp_path)
    record = store.create(kind="generate_image", sid="s1", user_id="u1", prompt="猫")
    assert record.task_id
    assert record.status == "queued"
    fetched = store.get(record.task_id)
    assert fetched is not None
    assert fetched.kind == "generate_image"
    assert fetched.user_id == "u1"
    assert fetched.prompt == "猫"
    store.close()


def test_long_prompts_survive_create_audit_reopen_and_export(tmp_path):
    original = "山" * 9100 + "独特的尾标"
    final = original + "\n最终提示词🌙"
    store = _store(tmp_path)
    try:
        record = store.create(kind="generate_image", prompt=original, sid="s" * 8100)
        assert record.prompt == original
        assert record.sid == "s" * 8000
        record.final_prompt = original + "第一版"
        store.upsert(record)
        assert store.get(record.task_id).final_prompt == record.final_prompt
        assert store.set_audit(record.task_id, final_prompt=final)
        store.set_result(record.task_id, "{}")
    finally:
        store.close()

    store = _store(tmp_path)
    try:
        saved = store.get(record.task_id)
        assert saved.prompt == original and saved.final_prompt == final
        archive = export_records(
            tmp_path, tmp_path / "tasks.zip", task_records=[saved.to_dict()], include_images=False,
        )
        with zipfile.ZipFile(archive) as zf:
            row, = json.loads(zf.read("tasks.json"))
        assert row["prompt"] == original and row["final_prompt"] == final
    finally:
        store.close()


def test_lifecycle_steps_are_logged_without_prompt_text(tmp_path, caplog):
    store = _store(tmp_path)
    secret = "这是一段很长的提示词，日志里不该出现"
    with caplog.at_level(logging.INFO):
        record = store.create(kind="generate_image", user_id="u1", prompt=secret)
        store.set_error(record.task_id, "服务商返回 500")
    text = "\n".join(item.getMessage() for item in caplog.records)
    assert "新建任务" in text
    assert record.task_id in text
    assert "已失败" in text
    assert "服务商返回 500" in text
    assert secret not in text
    store.close()


def test_prune_old_logs_only_when_it_removed_rows(tmp_path, caplog):
    store = _store(tmp_path)
    keep = store.create(kind="generate_image", user_id="u1")
    store.set_result(keep.task_id, "{}")
    with caplog.at_level(logging.INFO):
        assert store.prune_old(retention_hours=24) == 0
    assert not any(
        "清理过期任务记录" in record.getMessage() for record in caplog.records
    )
    store.close()


def test_upsert_and_roundtrip(tmp_path):
    store = _store(tmp_path)
    record = store.create(kind="generate_video", user_id="u2")
    record.provider = "agnes"
    record.chain = ["a", "b"]
    record.prompt_layers = [{"name": "user_prompt", "text": "x"}]
    record.extra = {"aspect_ratio": "16:9"}
    store.upsert(record)
    fetched = store.get(record.task_id)
    assert isinstance(fetched, TaskRecord)
    assert fetched.provider == "agnes"
    assert fetched.chain == ["a", "b"]
    assert fetched.extra == {"aspect_ratio": "16:9"}
    store.close()


def test_status_transitions(tmp_path):
    store = _store(tmp_path)
    record = store.create(kind="generate_image", user_id="u1")
    store.set_status(record.task_id, "running", provider="p1")
    running = store.get(record.task_id)
    assert running.status == "running"
    assert running.provider == "p1"
    assert running.started_at > 0
    store.set_result(record.task_id, '{"ok": true}')
    done = store.get(record.task_id)
    assert done.status == "succeeded"
    assert done.result == '{"ok": true}'
    assert done.finished_at > 0
    store.close()


def test_error_transition(tmp_path):
    store = _store(tmp_path)
    record = store.create(kind="generate_image", user_id="u1")
    store.set_error(record.task_id, "boom")
    got = store.get(record.task_id)
    assert got.status == "failed"
    assert got.error == "boom"
    store.close()


def test_cancel(tmp_path):
    store = _store(tmp_path)
    record = store.create(kind="generate_image", user_id="u1")
    assert store.cancel(record.task_id) is True
    assert store.get(record.task_id).status == "cancelled"
    assert store.cancel(record.task_id) is False
    store.close()


def test_counts(tmp_path):
    store = _store(tmp_path)
    for i in range(3):
        store.create(kind="generate_image", user_id=f"u{i}")
    store.create(kind="generate_video", user_id="u0")
    assert store.count_active() == 4
    assert store.count_active_by_kind("generate_video") == 1
    assert store.count_active_by_user("u0") == 2
    assert store.count_active_by_user("u0", "generate_video") == 1
    store.close()


def test_list_recent_order_and_filter(tmp_path):
    store = _store(tmp_path)
    first = store.create(kind="generate_image", user_id="u1")
    second = store.create(kind="generate_video", user_id="u2")
    recent = store.list_recent(limit=10)
    assert [r.task_id for r in recent] == [second.task_id, first.task_id]
    videos = store.list_recent(kind="generate_video")
    assert [r.task_id for r in videos] == [second.task_id]
    store.close()


def test_prune_old(tmp_path):
    store = _store(tmp_path)
    old = store.create(kind="generate_image", user_id="u1")
    store.set_error(old.task_id, "old failure")
    store._db.execute(
        "UPDATE tasks SET finished_at = ? WHERE task_id = ?",
        (int(time.time()) - 100000, old.task_id),
    )
    store._db.commit()
    fresh = store.create(kind="generate_image", user_id="u2")
    store.set_result(fresh.task_id, "{}")
    removed = store.prune_old(retention_hours=24)
    assert removed == 1
    assert store.get(old.task_id) is None
    assert store.get(fresh.task_id) is not None
    store.close()


def test_input_snapshot_changes_only_the_matching_unclaimed_queued_row(tmp_path):
    store = _store(tmp_path)
    try:
        record = store.create(kind="edit_image", sid="s1", user_id="u1", provider="p1",
                              extra={"input_image": "original.png", "quality": "high"})
        record.attempts = 3
        record.lease_until = 12.5
        record.delivery_state = "pending"
        store.upsert(record)
        before = store.get(record.task_id).to_dict()
        original = dict(record.extra)
        snapshot = {**original, "input_image": "temporary/copy.png", "temporary_images": ["temporary/copy.png"]}

        assert store.set_input_snapshot(record.task_id, original, snapshot) is True
        after = store.get(record.task_id).to_dict()
        assert after["extra"] == snapshot
        assert {key: value for key, value in after.items() if key != "extra"} == {
            key: value for key, value in before.items() if key != "extra"
        }
        assert store.set_input_snapshot(record.task_id, original, {"input_image": "loser.png"}) is False
        assert store.get(record.task_id).to_dict() == after
    finally:
        store.close()


@pytest.mark.parametrize("status,owner", [
    ("running", ""), ("queued", "other-instance"), ("cancelled", ""),
    ("succeeded", ""), ("partial", ""), ("failed", ""),
])
def test_input_snapshot_cannot_rewrite_a_claimed_or_finished_task(tmp_path, status, owner):
    store = _store(tmp_path)
    try:
        record = store.create(kind="edit_image", user_id="u1", extra={"input_image": "original.png"})
        original = dict(record.extra)
        record.status = status
        record.owner = owner
        record.attempts = 4
        store.upsert(record)
        before = store.get(record.task_id).to_dict()

        assert store.set_input_snapshot(record.task_id, original, {"input_image": "copy.png"}) is False
        assert store.get(record.task_id).to_dict() == before
    finally:
        store.close()


@pytest.mark.parametrize("status", ["succeeded", "partial", "failed", "cancelled"])
def test_late_results_and_errors_cannot_overwrite_terminal_state(tmp_path, status):
    store = _store(tmp_path)
    try:
        record = store.create(kind="generate_image", provider="original-provider")
        record.status = status
        record.result = '{"original": true}'
        record.error = "original error"
        record.finished_at = 12345
        store.upsert(record)
        before = store.get(record.task_id).to_dict()

        store.set_error(record.task_id, "late error", provider="late-provider")
        store.set_result(record.task_id, '{"late": true}', provider="late-provider")
        assert store.get(record.task_id).to_dict() == before
    finally:
        store.close()

@pytest.mark.parametrize("initial_status", ["queued", "running"])
def test_batch_partial_result_is_persisted_without_a_notification(tmp_path, initial_status):
    store = _store(tmp_path)
    try:
        record = store.create(kind="generate_image_batch", provider="requested-provider")
        if initial_status == "running":
            store.set_status(record.task_id, "running")
        result = '{"media": ["gallery/success.png"], "partial_errors": ["2: timeout"], "count": 1}'
        store.set_result(record.task_id, result, provider="actual-provider")
        saved = store.get(record.task_id)
        assert saved.status == "partial"
        assert saved.result == result
        assert saved.provider == "actual-provider"
        assert saved.finished_at > 0
        store.close()
        store = _store(tmp_path)
        restored = store.get(record.task_id)
        assert restored.to_dict() == saved.to_dict()
    finally:
        store.close()


@pytest.mark.parametrize("kind,result", [
    ("generate_image_batch", '{"media": ["gallery/success.png"], "partial_errors": []}'),
    ("generate_image_batch", '{"media": [], "partial_errors": ["1: timeout"]}'),
    ("generate_image_batch", "not-json"),
    ("generate_image_batch", "[]"),
    ("generate_image", '{"media": ["gallery/success.png"], "partial_errors": ["timeout"]}'),
])
def test_only_batch_results_with_outputs_and_failures_become_partial(tmp_path, kind, result):
    store = _store(tmp_path)
    try:
        record = store.create(kind=kind)
        store.set_result(record.task_id, result)
        assert store.get(record.task_id).status == "succeeded"
    finally:
        store.close()


@pytest.mark.parametrize("initial_status", ["queued", "running"])
def test_partial_is_a_direct_terminal_transition(tmp_path, initial_status):
    store = _store(tmp_path)
    try:
        record = store.create(kind="generate_image_batch")
        if initial_status == "running":
            store.set_status(record.task_id, "running")
        store.set_status(record.task_id, "partial")
        assert store.get(record.task_id).status == "partial"
        assert store.get(record.task_id).finished_at > 0
        with pytest.raises(ValueError, match="任务已结束"):
            store.set_status(record.task_id, "running")
    finally:
        store.close()


@pytest.mark.parametrize("kind", ["generate_image", "edit_image", "generate_selfie", "generate_image_batch"])
@pytest.mark.parametrize("status", ["succeeded", "partial", "failed", "cancelled", "queued", "running"])
def test_media_path_authorization_only_accepts_completed_image_outputs(tmp_path, kind, status):
    store = _store(tmp_path)
    path = tmp_path / "output.png"
    try:
        record = store.create(kind=kind, sid="s1", user_id="u1")
        record.status = status
        record.result = json.dumps({"media": [str(path.resolve())]})
        store.upsert(record)
        assert store.has_media_path(path, sid="s1") is (status in {"succeeded", "partial"})
        assert store.has_media_path(path, sid="s2") is False
        assert store.has_media_path(tmp_path / "different.png", sid="s1") is False
    finally:
        store.close()


@pytest.mark.parametrize("result", [
    "not-json", "[]", '"text"', "123", "null", '{}',
    '{"media": "output.png"}', '{"media": [123, null, {"path": "output.png"}]}',
])
def test_media_path_authorization_ignores_malformed_or_non_array_outputs(tmp_path, result):
    store = _store(tmp_path)
    try:
        record = store.create(kind="generate_image", sid="s1")
        store.set_result(record.task_id, result)
        assert store.has_media_path(tmp_path / "output.png", sid="s1") is False
    finally:
        store.close()


def test_media_path_authorization_survives_restart_and_ignores_video_and_inputs(tmp_path):
    path = tmp_path / "output.png"
    input_path = tmp_path / "input.png"
    video_path = tmp_path / "video.mp4"
    store = _store(tmp_path)
    try:
        image = store.create(kind="generate_image", sid="s1", extra={"input_image": str(input_path)})
        store.set_result(image.task_id, json.dumps({"media": [str(path.resolve())]}))
        video = store.create(kind="generate_video", sid="s1")
        store.set_result(video.task_id, json.dumps({"media": [str(video_path.resolve())]}))
        malformed = store.create(kind="generate_image", sid="s1")
        store.set_result(malformed.task_id, "not-json")
    finally:
        store.close()
    restored = _store(tmp_path)
    try:
        assert restored.has_media_path(path, sid="s1") is True
        assert restored.has_media_path(path, sid="s2") is False
        assert restored.has_media_path(path) is True
        assert restored.has_media_path(input_path, sid="s1") is False
        assert restored.has_media_path(video_path, sid="s1") is False
        assert restored.has_media_path("") is False
    finally:
        restored.close()


def test_last_finished_orders_by_completion_before_creation_and_uses_rowid_for_ties(tmp_path):
    store = _store(tmp_path)
    try:
        finished_later = TaskRecord(
            task_id="finished-later", kind="generate_image", sid="s1", user_id="u1",
            status="failed", created_at=100, finished_at=300,
        )
        store.upsert(finished_later)
        created_later = TaskRecord(
            task_id="created-later", kind="generate_image", sid="s1", user_id="u1",
            status="succeeded", created_at=200, finished_at=250,
        )
        store.upsert(created_later)
        statuses = ("succeeded", "partial", "failed", "cancelled")
        found = store.last_finished(sid="s1", user_id="u1", kinds=("generate_image",), statuses=statuses)
        assert found.task_id == finished_later.task_id
        later_creation = TaskRecord(
            task_id="later-creation", kind="generate_image", sid="s1", user_id="u1",
            status="partial", created_at=200, finished_at=300,
        )
        store.upsert(later_creation)
        assert store.last_finished(sid="s1", user_id="u1", statuses=statuses).task_id == later_creation.task_id
        tied = TaskRecord(
            task_id="tied", kind="generate_image", sid="s1", user_id="u1",
            status="cancelled", created_at=200, finished_at=300,
        )
        store.upsert(tied)
        assert store.last_finished(sid="s1", user_id="u1", statuses=statuses).task_id == tied.task_id
        assert store.last_finished(sid="s1", user_id="u1").task_id == created_later.task_id
    finally:
        store.close()


def test_patch_updates_derived_fields_without_touching_the_status(tmp_path):
    store = _store(tmp_path)
    record = store.create(kind="generate_image", user_id="u1")
    store.set_status(record.task_id, "running")

    assert store.patch(record.task_id, extra={"final_prompt": "新提示词"}, provider="p2")

    saved = store.get(record.task_id)
    assert saved.status == "running"
    assert saved.extra == {"final_prompt": "新提示词"}
    assert saved.provider == "p2"
    # 从未入库的记录（视频首帧）仍不入库。
    assert store.patch("missing-task", extra={"a": 1}) is False
    assert store.get("missing-task") is None
    store.close()


def test_stale_upsert_cannot_revive_a_cancelled_task(tmp_path):
    store = _store(tmp_path)
    record = store.create(kind="generate_image", user_id="u1")
    store.set_status(record.task_id, "running")
    stale = store.get(record.task_id)  # 执行器当前持有的快照
    assert store.cancel(record.task_id) is True

    stale.status = "running"
    stale.extra["input_image"] = "/tmp/frame.png"
    store.upsert(stale)

    saved = store.get(record.task_id)
    assert saved.status == "cancelled"
    assert "input_image" not in saved.extra
    store.close()

def test_claim_notification_hands_the_announcement_to_one_caller_only(tmp_path):
    store = _store(tmp_path)
    record = store.create(kind="generate_image", user_id="u1")
    store.set_status(record.task_id, "succeeded")

    assert store.claim_notification(record.task_id) is True
    assert store.claim_notification(record.task_id) is False
    # 记录不存在时同样不放行：没有对应的持久任务就不执行发送副作用。
    assert store.claim_notification("no-such-task") is False
    store.close()


def test_requeue_returns_an_interrupted_row_to_the_queue(tmp_path):
    import asyncio

    store = _store(tmp_path)
    record = store.create(kind="generate_image", user_id="u1")

    async def take():
        return await store.claim(record.task_id, "instance-a", 60.0)

    assert asyncio.run(take()) is True
    assert store.get(record.task_id).status == "running"

    assert store.requeue(record.task_id) is True
    back = store.get(record.task_id)
    assert (back.status, back.owner, back.lease_until, back.started_at) == (
        "queued", "", 0, 0,
    )
    # 已经不是 running 的行不能被抢回队列。
    assert store.requeue(record.task_id) is False
    store.close()


def test_cancel_cannot_overwrite_a_finished_task(tmp_path):
    store = _store(tmp_path)
    record = store.create(kind="generate_image", user_id="u1")
    store.set_status(record.task_id, "succeeded")
    assert store.cancel(record.task_id) is False
    assert store.get(record.task_id).status == "succeeded"
    store.close()


def test_patch_merges_the_extra_it_is_given(tmp_path):
    store = _store(tmp_path)
    record = store.create(kind="generate_image", user_id="u1")
    assert store.patch(record.task_id, extra={"identity_slots": [1, 2]}) is True
    assert store.patch(record.task_id, extra={"final_prompt": "锁定"}) is True
    extra = store.get(record.task_id).extra
    assert extra["identity_slots"] == [1, 2]
    assert extra["final_prompt"] == "锁定"
    assert store.patch("no-such-task", extra={"a": 1}) is False
    store.close()


def test_a_failed_notice_can_be_released_and_retried_within_its_budget(tmp_path):
    store = _store(tmp_path)
    record = store.create(kind="generate_image", user_id="u1", prompt="猫")
    store.set_result(record.task_id, json.dumps({"ok": True}))

    assert store.claim_notification(record.task_id, 2) is True
    # 已认领：第二个实例不能重复通知。
    assert store.claim_notification(record.task_id, 2) is False
    # 回调崩了：退回标记，下一次还能再试。
    assert store.release_notification(record.task_id) is True
    assert store.claim_notification(record.task_id, 2) is True
    assert store.release_notification(record.task_id) is True
    # 次数用尽：不再放行，避免坏掉的回调无限重发。
    assert store.claim_notification(record.task_id, 2) is False
    row = store._db.execute(
        "SELECT notified, notify_attempts FROM tasks WHERE task_id=?",
        (record.task_id,),
    ).fetchone()
    assert row["notified"] == 0
    assert row["notify_attempts"] == 2
    store.close()


def test_mark_interrupted_closes_queued_and_running_rows(tmp_path):
    """重启时在途的行直接标成终态：宁可报中断，也不再重发一次。"""
    store = _store(tmp_path)
    queued = store.create(kind="generate_image", user_id="u1", prompt="猫")
    running = store.create(kind="generate_image", user_id="u1", prompt="狗")
    store.set_status(running.task_id, "running", provider="p1")
    done = store.create(kind="generate_image", user_id="u1", prompt="鸡")
    store.set_result(done.task_id, json.dumps({"ok": True}))

    marked = store.mark_interrupted("插件重启，上游可能已经计费")

    assert marked == [queued.task_id, running.task_id]
    for task_id in marked:
        row = store.get(task_id)
        assert row.status == "interrupted"
        assert row.error == "插件重启，上游可能已经计费"
        assert row.finished_at > 0
        assert row.owner == ""
        assert row.lease_until == 0.0
    # 已经跑完的行不受影响。
    assert store.get(done.task_id).status == "succeeded"
    # 中断行不是活跃任务，重启扫描再也捞不回队列。
    assert store.list_active() == []
    # 没有剩下的在途行时是空操作。
    assert store.mark_interrupted("再来一次") == []
    store.close()


def test_interrupted_rows_cannot_be_requeued_or_resumed(tmp_path):
    """interrupted 是终态：requeue、set_status、claim 都不能让它复活。"""
    import asyncio

    store = _store(tmp_path)
    record = store.create(kind="generate_image", user_id="u1", prompt="猫")
    record.status = "running"
    store.upsert(record)
    assert store.mark_interrupted("插件重启") == [record.task_id]

    assert store.requeue(record.task_id) is False
    with pytest.raises(ValueError) as excinfo:
        store.set_status(record.task_id, "running")
    assert "任务已结束" in str(excinfo.value)
    with pytest.raises(ValueError):
        store.set_status(record.task_id, "queued")

    # 迟到的结果和错误同样写不进去。
    store.set_result(record.task_id, json.dumps({"late": True}))
    store.set_error(record.task_id, "迟到的错误")
    row = store.get(record.task_id)
    assert (row.status, row.error, row.result) == ("interrupted", "插件重启", "")

    # 别的实例也抢不走它。
    assert asyncio.run(store.claim(record.task_id, "instance-a", 60.0)) is False
    assert store.get(record.task_id).status == "interrupted"
    store.close()


def test_interrupted_is_labelled_and_uses_the_default_reason(tmp_path):
    from core.task_store import _STATUS_LABELS

    assert _STATUS_LABELS["interrupted"] == "已中断"
    assert INTERRUPTED_REASON.startswith("插件重启")
    assert "计费" in INTERRUPTED_REASON

    store = _store(tmp_path)
    record = store.create(kind="generate_image", user_id="u1", prompt="猫")
    assert store.mark_interrupted() == [record.task_id]
    assert store.get(record.task_id).error == INTERRUPTED_REASON
    store.close()


def test_session_scoped_queries_only_see_this_session(tmp_path):
    """进度问句只看本会话：在途任务按 sid 过滤，最近一条也按 sid 取。"""
    store = _store(tmp_path)
    mine = store.create(kind="generate_image", sid="s1", user_id="u1")
    other = store.create(kind="generate_image", sid="s2", user_id="u2")
    assert [record.task_id for record in store.list_active_for_session("s1")] == [mine.task_id]
    assert store.last_for_session("s2").task_id == other.task_id
    store.set_result(mine.task_id, '{"media": ["a.png"]}')
    assert store.list_active_for_session("s1") == []
    assert store.last_for_session("s1").task_id == mine.task_id
    assert store.last_for_session("nobody") is None
    store.close()


