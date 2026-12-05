"""任务持有的输入快照、取消与重启清理的回归测试。"""

import asyncio
import threading
from pathlib import Path

import pytest

from test_plugin_lifecycle import _Ctx, _config, plugin_module  # noqa: F401


class _Queue:
    def __init__(self, store, *, error=None):
        self.store = store
        self.error = error
        self.scheduled = set()
        self.submitted = []
        self.stopped = False

    def is_scheduled(self, task_id):
        return task_id in self.scheduled

    async def submit(self, record, runner, *, is_batch=False):
        if self.error is not None:
            raise self.error
        self.scheduled.add(record.task_id)
        self.submitted.append((record.task_id, is_batch))
        return record.task_id

    async def cancel(self, task_id):
        return self.store.cancel(task_id)

    async def stop(self):
        self.stopped = True


def _plugin(module, tmp_path):
    data = tmp_path / "data"
    # TaskStore 直接打开 SQLite 文件，因此数据目录必须已存在。
    data.mkdir(parents=True, exist_ok=True)
    plugin = module.AIImagePlugin(_Ctx(data), _config())
    plugin._data_dir = data
    plugin._store = module.TaskStore(data)
    plugin._temp_images = module.people_mod.TempImageRegistry(data / "temporary-images")
    plugin._queue = _Queue(plugin._store)
    return plugin


def _source(tmp_path, name="message.png", data=b"source-image"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def _record(plugin, source, *, extra=None):
    return plugin._store.create(
        kind="edit_image", sid="s1", user_id="qq:u1", prompt="修改背景", provider="p1",
        extra={"input_image": str(source), **(extra or {})},
    )


async def _runner(record):
    return {"media": [], "provider": "p1"}


def test_snapshot_reuses_one_copy_per_distinct_source_and_keeps_record_identity(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    source = _source(tmp_path)
    reference = _source(tmp_path, "person.png", b"person-reference")
    record = _record(plugin, source, extra={
        "last_frame": str(source), "reference_images": [str(reference), str(source), str(reference)],
        "reference_roles": ["subject", "style", "subject"], "people": ["小红"],
    })
    before = record.to_dict()
    try:
        asyncio.run(plugin._copy_task_images(record))
        copies = plugin._temp_images.files(record.task_id)
        saved = plugin._store.get(record.task_id).to_dict()
        assert len(copies) == 2
        assert {key: value for key, value in saved.items() if key != "extra"} == {
            key: value for key, value in before.items() if key != "extra"
        }
        assert record.extra == saved["extra"]
        assert record.extra["input_image"] == record.extra["last_frame"]
        assert record.extra["reference_images"][1] == record.extra["input_image"]
        assert record.extra["reference_images"][0] == record.extra["reference_images"][2]
        assert record.extra["reference_roles"] == ["subject", "style", "subject"]
        assert record.extra["people"] == ["小红"]
        assert all(path.is_file() and path.parent.name == record.task_id for path in copies)
        assert source.read_bytes() == b"source-image" and reference.read_bytes() == b"person-reference"

        asyncio.run(plugin._cleanup_task_images(record.task_id))
        assert plugin._temp_images.files(record.task_id) == copies
        assert plugin._store.cancel(record.task_id)
        asyncio.run(plugin._cleanup_task_images(record.task_id))
        assert plugin._temp_images.files(record.task_id) == []
        assert source.exists() and reference.exists()
    finally:
        plugin._store.close()


def test_losing_snapshot_removes_only_its_batch_and_preserves_the_winner(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    source = _source(tmp_path)
    record = _record(plugin, source)
    winner = plugin._temp_images.register([source], record.task_id)
    winner_extra = {**record.extra, "input_image": str(winner[0]), "temporary_images": [str(winner[0])]}
    assert plugin._store.set_input_snapshot(record.task_id, record.extra, winner_extra)
    before = plugin._store.get(record.task_id).to_dict()
    try:
        with pytest.raises(plugin_module.QueueDuplicateError):
            asyncio.run(plugin._copy_task_images(record))
        assert plugin._store.get(record.task_id).to_dict() == before
        assert plugin._temp_images.files(record.task_id) == winner
        assert winner[0].exists() and source.exists()
    finally:
        plugin._store.close()


def test_concurrent_and_scheduled_resubmission_do_not_cancel_or_remove_the_first_inputs(plugin_module, tmp_path, monkeypatch):
    plugin = _plugin(plugin_module, tmp_path)
    source = _source(tmp_path)
    record = _record(plugin, source)
    copying = []
    original_copy = plugin._copy_task_images

    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()

        async def delayed_copy(current):
            copying.append(current.task_id)
            started.set()
            await release.wait()
            await original_copy(current)

        monkeypatch.setattr(plugin, "_copy_task_images", delayed_copy)
        first = asyncio.create_task(plugin._submit(record, _runner))
        try:
            await asyncio.wait_for(started.wait(), timeout=3)
            with pytest.raises(plugin_module.QueueDuplicateError):
                await plugin._submit(plugin._store.get(record.task_id), _runner)
            assert plugin._store.get(record.task_id).status == "queued"
            release.set()
            assert await asyncio.wait_for(first, timeout=3) == record.task_id
            copies = plugin._temp_images.files(record.task_id)
            with pytest.raises(plugin_module.QueueDuplicateError):
                await plugin._submit(plugin._store.get(record.task_id), _runner)
            assert plugin._temp_images.files(record.task_id) == copies
            assert plugin._queue.submitted == [(record.task_id, False)]
            assert plugin._store.get(record.task_id).status == "queued"
            assert not plugin._submitting and not plugin._submission_done
        finally:
            release.set()
            if not first.done():
                first.cancel()
            await asyncio.gather(first, return_exceptions=True)

    try:
        asyncio.run(scenario())
        assert copying == [record.task_id] and source.exists()
    finally:
        plugin._store.close()


@pytest.mark.parametrize("copy_fails", [False, True])
def test_repeated_cancel_waits_for_copy_thread_and_preserves_cancellation(plugin_module, tmp_path, monkeypatch, copy_fails):
    plugin = _plugin(plugin_module, tmp_path)
    source = _source(tmp_path)
    record = _record(plugin, source)
    started = threading.Event()
    release = threading.Event()
    original_register = plugin._temp_images.register

    def delayed_register(files, owner):
        copies = original_register(files, owner)
        started.set()
        if not release.wait(timeout=5):
            raise AssertionError("test did not release the input-copy thread")
        if copy_fails:
            raise OSError("copy thread failed after cancellation")
        return copies

    monkeypatch.setattr(plugin._temp_images, "register", delayed_register)

    async def scenario():
        submission = asyncio.create_task(plugin._submit(record, _runner))
        try:
            assert await asyncio.wait_for(asyncio.to_thread(started.wait, 3), timeout=4)
            submission.cancel()
            await asyncio.sleep(0)
            submission.cancel()
            await asyncio.sleep(0)
            assert not submission.done()
            assert plugin._store.get(record.task_id).status == "queued"
            assert plugin._temp_images.files(record.task_id)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(submission, timeout=3)
            assert plugin._store.get(record.task_id).status == "cancelled"
            assert plugin._temp_images.files(record.task_id) == []
            assert plugin._queue.submitted == []
            assert not plugin._submitting and not plugin._submission_done
        finally:
            release.set()
            if not submission.done():
                submission.cancel()
            await asyncio.gather(submission, return_exceptions=True)

    try:
        asyncio.run(scenario())
        assert source.exists()
    finally:
        release.set()
        plugin._store.close()


def test_queue_rejection_records_failure_and_removes_only_owned_copies(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    source = _source(tmp_path)
    record = _record(plugin, source)
    plugin._queue.error = RuntimeError("queue capacity exceeded")
    try:
        with pytest.raises(RuntimeError, match="queue capacity exceeded"):
            asyncio.run(plugin._submit(record, _runner))
        assert plugin._store.get(record.task_id).status == "failed"
        assert plugin._temp_images.files(record.task_id) == []
        assert source.exists()
        assert not plugin._submitting and not plugin._submission_done
    finally:
        plugin._store.close()


def test_failed_status_write_retains_snapshot_for_recovery(plugin_module, tmp_path, monkeypatch):
    plugin = _plugin(plugin_module, tmp_path)
    source = _source(tmp_path)
    record = _record(plugin, source)
    plugin._queue.error = RuntimeError("queue capacity exceeded")

    def broken_status(*args, **kwargs):
        raise OSError("task database unavailable")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(plugin._store, "set_error", broken_status)
            with pytest.raises(RuntimeError, match="queue capacity exceeded"):
                asyncio.run(plugin._submit(record, _runner))
        saved = plugin._store.get(record.task_id)
        copies = plugin._temp_images.files(record.task_id)
        assert saved.status == "queued" and copies
        assert saved.extra["temporary_images"] == [str(path) for path in copies]
        assert Path(saved.extra["input_image"]).is_file() and source.exists()
        assert not plugin._submitting and not plugin._submission_done
    finally:
        plugin._store.close()


@pytest.mark.parametrize("status", ["succeeded", "partial", "failed", "cancelled"])
def test_terminal_callback_cleans_copies_even_when_notifications_are_disabled(plugin_module, tmp_path, status):
    plugin = _plugin(plugin_module, tmp_path)
    source = _source(tmp_path)
    record = _record(plugin, source)
    try:
        asyncio.run(plugin._copy_task_images(record))
        saved = plugin._store.get(record.task_id)
        saved.status = status
        plugin._store.upsert(saved)
        plugin._ready = False
        asyncio.run(plugin._on_task_finished(saved))
        assert plugin._temp_images.files(record.task_id) == []
        assert source.exists()
    finally:
        plugin._store.close()


def test_notification_failure_still_cleans_terminal_copies(plugin_module, tmp_path, monkeypatch):
    plugin = _plugin(plugin_module, tmp_path)
    source = _source(tmp_path)
    record = _record(plugin, source)

    async def broken_notification(current):
        raise RuntimeError("notification failed")

    try:
        asyncio.run(plugin._copy_task_images(record))
        plugin._store.set_result(record.task_id, "{}")
        monkeypatch.setattr(plugin, "_notify_task_finished", broken_notification)
        with pytest.raises(RuntimeError, match="notification failed"):
            asyncio.run(plugin._on_task_finished(plugin._store.get(record.task_id)))
        assert plugin._temp_images.files(record.task_id) == [] and source.exists()
    finally:
        plugin._store.close()


def test_restart_cleanup_removes_terminal_and_missing_owners_but_keeps_active_tasks(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    source = _source(tmp_path)
    snapshots = {}
    try:
        for status in ("queued", "running", "succeeded", "partial", "failed", "cancelled"):
            record = _record(plugin, source)
            copies = plugin._temp_images.register([source], record.task_id)
            record.extra["temporary_images"] = [str(path) for path in copies]
            record.status = status
            if status == "running":
                record.owner = "running-instance"
                record.attempts = 2
            plugin._store.upsert(record)
            snapshots[status] = (record.task_id, copies, record.to_dict())
        orphan = plugin._temp_images.register([source], "missing-task")
        kept_folder = plugin._data_dir / "temporary-images" / snapshots["succeeded"][0]
        unowned = kept_folder / "keep.txt"
        unowned.write_text("not task-owned", encoding="utf-8")
        plugin._temp_images = plugin_module.people_mod.TempImageRegistry(
            plugin._data_dir / "temporary-images"
        )

        asyncio.run(plugin._retry_terminal_image_cleanup())
        for status, (task_id, copies, before) in snapshots.items():
            assert plugin._store.get(task_id).to_dict() == before
            if status in ("queued", "running"):
                assert plugin._temp_images.files(task_id) == copies
            else:
                assert plugin._temp_images.files(task_id) == []
                assert all(not path.exists() for path in copies)
        assert not orphan[0].exists() and unowned.exists() and source.exists()
    finally:
        plugin._store.close()


def test_restart_cleanup_preserves_copies_when_task_state_cannot_be_read(plugin_module, tmp_path, monkeypatch):
    plugin = _plugin(plugin_module, tmp_path)
    source = _source(tmp_path)
    record = _record(plugin, source)
    copies = plugin._temp_images.register([source], record.task_id)

    def broken_get(task_id):
        raise OSError("task database unavailable")

    try:
        monkeypatch.setattr(plugin._store, "get", broken_get)
        asyncio.run(plugin._retry_terminal_image_cleanup())
        assert plugin._temp_images.files(record.task_id) == copies
        assert source.exists()
    finally:
        plugin._store.close()


def test_retained_cleanup_failure_is_retried_after_registry_reload(plugin_module, tmp_path, monkeypatch):
    plugin = _plugin(plugin_module, tmp_path)
    source = _source(tmp_path)
    record = _record(plugin, source)

    def busy_copy(*args, **kwargs):
        raise PermissionError("temporary copy is busy")

    try:
        asyncio.run(plugin._copy_task_images(record))
        plugin._store.set_result(record.task_id, "{}")
        plugin._ready = False
        with monkeypatch.context() as patch:
            patch.setattr(plugin._temp_images, "cleanup", busy_copy)
            asyncio.run(plugin._on_task_finished(plugin._store.get(record.task_id)))
        assert plugin._temp_images.files(record.task_id)
        plugin._temp_images = plugin_module.people_mod.TempImageRegistry(
            plugin._data_dir / "temporary-images"
        )
        asyncio.run(plugin._retry_terminal_image_cleanup())
        assert plugin._temp_images.files(record.task_id) == [] and source.exists()
    finally:
        plugin._store.close()



def test_shutdown_drains_housekeeping_before_closing_resources_once(plugin_module, tmp_path, monkeypatch):
    plugin = _plugin(plugin_module, tmp_path)
    started = threading.Event()
    release = threading.Event()
    events = []
    original_close = plugin._store.close

    class AsyncResource:
        def __init__(self, name):
            self.name = name

        async def close(self):
            events.append(self.name)

    class Memory:
        def close(self):
            events.append("memory")

    def close_store():
        events.append("store")
        original_close()

    async def close_http():
        events.append("http")

    async def no_cleanup():
        return None

    def prune():
        started.set()
        if not release.wait(timeout=5):
            raise AssertionError("test did not release the housekeeping thread")
        assert plugin._store.count_active() == 0
        events.append("pruned")

    plugin._gallery = AsyncResource("gallery")
    plugin._memory = Memory()
    plugin._registry = AsyncResource("registry")
    monkeypatch.setattr(plugin._store, "close", close_store)
    monkeypatch.setattr(plugin_module, "close_http", close_http)
    monkeypatch.setattr(plugin, "_retry_terminal_image_cleanup", no_cleanup)
    monkeypatch.setattr(plugin, "_prune_old_tasks", prune)

    async def scenario():
        stopped = asyncio.Event()

        async def stop_queue():
            events.append("queue")
            stopped.set()

        monkeypatch.setattr(plugin._queue, "stop", stop_queue)
        housekeeping = plugin._housekeeping = asyncio.create_task(plugin._deferred_housekeeping())
        callers = []
        try:
            assert await asyncio.wait_for(asyncio.to_thread(started.wait, 3), timeout=4)
            callers = [asyncio.create_task(plugin.terminate()) for _ in range(2)]
            await asyncio.wait_for(stopped.wait(), timeout=3)
            await asyncio.sleep(0)
            assert not housekeeping.done()
            assert not any(caller.done() for caller in callers)
            assert events == ["queue"]
            release.set()
            await asyncio.wait_for(asyncio.gather(*callers), timeout=3)
            assert events == ["queue", "pruned", "gallery", "memory", "registry", "store", "http"]
            assert plugin._housekeeping is None
            assert plugin._termination_task.done() and not plugin._termination_task.cancelled()
            await plugin.terminate()
            assert events == ["queue", "pruned", "gallery", "memory", "registry", "store", "http"]
        finally:
            release.set()
            if callers:
                await asyncio.gather(*callers, return_exceptions=True)
            await asyncio.gather(housekeeping, return_exceptions=True)

    try:
        asyncio.run(scenario())
    finally:
        release.set()
        original_close()


def test_cancelled_shutdown_caller_waits_for_snapshot_and_preserves_queued_input(plugin_module, tmp_path, monkeypatch):
    plugin = _plugin(plugin_module, tmp_path)
    source = _source(tmp_path)
    record = _record(plugin, source)
    original_copy = plugin._copy_task_images
    closed = []

    async def close_http():
        closed.append("http")

    monkeypatch.setattr(plugin_module, "close_http", close_http)

    async def scenario():
        copying = asyncio.Event()
        release = asyncio.Event()
        stopped = asyncio.Event()

        async def delayed_copy(current):
            copying.set()
            await release.wait()
            await original_copy(current)

        async def stop_queue():
            plugin._queue.stopped = True
            stopped.set()

        monkeypatch.setattr(plugin, "_copy_task_images", delayed_copy)
        monkeypatch.setattr(plugin._queue, "stop", stop_queue)
        submission = asyncio.create_task(plugin._submit(record, _runner))
        shutdown = None
        try:
            await asyncio.wait_for(copying.wait(), timeout=3)
            shutdown = asyncio.create_task(plugin.terminate())
            await asyncio.wait_for(stopped.wait(), timeout=3)
            shutdown.cancel()
            await asyncio.sleep(0)
            shutdown.cancel()
            await asyncio.sleep(0)
            assert not shutdown.done() and not plugin._termination_task.done()
            assert plugin._store.get(record.task_id).status == "queued"
            release.set()
            assert await asyncio.wait_for(submission, timeout=3) == record.task_id
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(shutdown, timeout=3)
            assert plugin._queue.submitted == []
            assert not plugin._submitting and not plugin._submission_done
            assert closed == ["http"]
            await plugin.terminate()
            assert closed == ["http"]
        finally:
            release.set()
            await asyncio.gather(submission, return_exceptions=True)
            if shutdown is not None:
                await asyncio.gather(shutdown, return_exceptions=True)

    try:
        asyncio.run(scenario())
        restored = plugin_module.TaskStore(plugin._data_dir)
        try:
            saved = restored.get(record.task_id)
            assert saved.status == "queued" and saved.owner == ""
            assert saved.extra["temporary_images"]
            assert Path(saved.extra["input_image"]).is_file()
            assert source.exists()
        finally:
            restored.close()
    finally:
        plugin._store.close()


def test_terminate_before_initialize_is_reentrant_across_event_loops(plugin_module, tmp_path, monkeypatch):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), _config())
    closed = []

    async def close_http():
        closed.append(True)

    monkeypatch.setattr(plugin_module, "close_http", close_http)
    asyncio.run(plugin.terminate())
    asyncio.run(plugin.terminate())

    assert closed == [True]
    assert plugin._terminating and not plugin._ready

async def test_partial_batch_state_does_not_depend_on_notifications(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    source = _source(tmp_path)
    record = plugin._store.create(
        kind="generate_image_batch", sid="s1", user_id="qq:u1",
        extra={"input_image": str(source)},
    )
    try:
        await plugin._copy_task_images(record)
        copies = plugin._temp_images.files(record.task_id)
        assert copies and all(path.exists() for path in copies)
        plugin._store.set_result(
            record.task_id,
            '{"media": ["gallery/success.png"], "partial_errors": ["2: timeout"]}',
            provider="actual-provider",
        )
        saved = plugin._store.get(record.task_id)
        assert saved.status == "partial"
        before = saved.to_dict()
        plugin._ready = False
        await plugin._on_task_finished(saved)
        assert plugin._store.get(record.task_id).to_dict() == before
        assert plugin._temp_images.files(record.task_id) == []
        assert all(not path.exists() for path in copies)
        assert source.exists()
    finally:
        plugin._store.close()

