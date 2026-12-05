"""离线补取契约：不重新生成，最多投递一次。"""
import asyncio
import ast
import json
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from core.delivery import DeliveryResult
from core.providers.base import ProviderSettings, VideoResult
from core.task_store import TaskStore
from test_plugin_lifecycle import PLUGIN_ROOT, _ready_plugin, plugin_module


async def _prepared(plugin_module, tmp_path, monkeypatch):
    plugin, data_dir = await _ready_plugin(plugin_module, tmp_path)
    settings = ProviderSettings(id="tams", template_key="tensorart_tams", api_keys=["offline-key"])
    backend = SimpleNamespace(
        recover_video=AsyncMock(return_value=VideoResult(
            url="https://cdn.example.test/original.mp4?signature=private", model="", size="",
        )),
        generate_video=AsyncMock(side_effect=AssertionError("Recovery must never generate")),
    )
    monkeypatch.setattr(plugin._registry, "get_settings", lambda provider: settings)
    monkeypatch.setattr(plugin._registry, "get_backend", lambda provider: backend)
    path = data_dir / "gallery" / "recovered.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"offline-video" * 20)
    plugin._download_video = AsyncMock(return_value=path)
    plugin._remember_media = Mock(return_value=["img:offline"])
    plugin._send_media = AsyncMock(return_value=DeliveryResult(True, 1, sent=1, total=1))
    record = plugin._store.create(
        kind="generate_video", sid="webchat:dm:admin", user_id="webchat:admin",
        provider="tams", chain=["tams"], size="9:16", prompt="original prompt",
        extra={"seconds": "4", "mode": "text"},
    )
    record.status = "failed"
    record.error = "historical parser error"
    record.finished_at = int(time.time())
    record.attempts = 1
    plugin._store.upsert(record)
    payload = {"task_id": record.task_id, "job_id": "123456789", "request_id": "recover-original-once"}
    return plugin, backend, record, payload, path


async def _finish(plugin):
    tasks = list(plugin._recovery_tasks.values())
    if tasks:
        await asyncio.gather(*tasks)
    await asyncio.sleep(0)


def _history(record):
    return record.status, record.error, record.created_at, record.finished_at, record.attempts


@pytest.mark.asyncio
@pytest.mark.parametrize("old_result", ["", json.dumps({"legacy": "preserved"})])
async def test_recovery_downloads_and_sends_once_without_changing_generation(plugin_module, tmp_path, monkeypatch, old_result):
    plugin, backend, original, payload, path = await _prepared(plugin_module, tmp_path, monkeypatch)
    try:
        original.result = old_result
        plugin._store.upsert(original)
        plugin.plugin_cfg["chains"] = {}
        first = await plugin.api_recover_video(payload)
        duplicate = await plugin.api_recover_video(payload)
        assert first["ok"] and duplicate["ok"]
        await _finish(plugin)
        record = plugin._store.get(original.task_id)
        assert _history(record) == _history(original)
        assert record.delivery_state == "sent"
        recovered_result = json.loads(record.result)
        assert recovered_result["media"] == [str(path)]
        if old_result:
            assert recovered_result["legacy"] == "preserved"
        assert record.extra["video_recovery"]["state"] == "sent"
        assert "signature" not in json.dumps(record.to_dict())
        backend.recover_video.assert_awaited_once_with(payload["job_id"])
        backend.generate_video.assert_not_awaited()
        plugin._download_video.assert_awaited_once()
        plugin._send_media.assert_awaited_once()
        sent = plugin._send_media.await_args
        assert sent.args[0] == original.sid
        assert sent.args[1][0].file == str(path)
        assert sent.kwargs == {"video_url": "https://cdn.example.test/original.mp4?signature=private", "task_id": original.task_id}
        assert (await plugin.api_recover_video(payload))["recovery"]["state"] == "sent"
        refused = await plugin.api_recover_video({**payload, "request_id": "another-request"})
        assert not refused["ok"]
        assert plugin._send_media.await_count == 1
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "file", "url"])
async def test_recovery_uses_real_send_pipeline_for_each_video_mode(plugin_module, tmp_path, monkeypatch, mode):
    plugin, backend, original, payload, path = await _prepared(plugin_module, tmp_path, monkeypatch)
    plugin.plugin_cfg["section_advanced"]["video_send_mode"] = mode
    plugin._send_media = type(plugin)._send_media.__get__(plugin)
    plugin._safe_send = AsyncMock(return_value=True)
    try:
        assert (await plugin.api_recover_video(payload))["ok"]
        await _finish(plugin)
        record = plugin._store.get(original.task_id)
        assert record.delivery_state == "sent"
        assert record.extra["video_recovery"]["delivery_attempts"] == 1
        plugin._safe_send.assert_awaited_once()
        backend.generate_video.assert_not_awaited()
        assert "signature" not in json.dumps(record.to_dict())
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_recovery_uses_synchronous_memory_without_false_error(plugin_module, tmp_path, monkeypatch):
    plugin, backend, original, payload, path = await _prepared(plugin_module, tmp_path, monkeypatch)
    real_remember = type(plugin)._remember_media.__get__(plugin)
    returned = []

    def remember(paths, **kwargs):
        refs = real_remember(paths, **kwargs)
        returned.append(refs)
        return refs

    plugin._remember_media = Mock(side_effect=remember)
    warning = Mock()
    monkeypatch.setattr(plugin_module.logger, "warning", warning)
    try:
        assert (await plugin.api_recover_video(payload))["ok"]
        await _finish(plugin)
        plugin._remember_media.assert_called_once()
        assert [str(item) for item in plugin._remember_media.call_args.args[0]] == [str(path)]
        assert len(returned) == 1 and isinstance(returned[0], list)
        if plugin._memory is not None:
            assert returned[0]
        assert not any("补取视频记忆登记失败" in str(call.args[0]) for call in warning.call_args_list)
        record = plugin._store.get(original.task_id)
        assert _history(record) == _history(original)
        assert record.delivery_state == "sent"
        backend.recover_video.assert_awaited_once()
        backend.generate_video.assert_not_awaited()
        plugin._send_media.assert_awaited_once()
        assert "signature" not in json.dumps(record.to_dict())
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize("unknown", [False, True])
async def test_failed_or_unknown_delivery_is_never_automatically_repeated(plugin_module, tmp_path, monkeypatch, unknown):
    plugin, backend, original, payload, path = await _prepared(plugin_module, tmp_path, monkeypatch)
    plugin._send_media.return_value = DeliveryResult(False, 1, unknown=unknown, total=1)
    try:
        await plugin.api_recover_video(payload)
        await _finish(plugin)
        response = await plugin.api_recover_video(payload)
        state = "unknown" if unknown else "failed"
        assert response["recovery"]["state"] == state
        assert response["generation_status"] == "failed"
        assert response["delivery_state"] == state
        assert path.exists()
        assert not (await plugin.api_recover_video({**payload, "job_id": "987654321"}))["ok"]
        assert plugin._send_media.await_count == 1
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["lookup", "download", "send"])
async def test_recovery_errors_do_not_expose_urls_or_generate_again(plugin_module, tmp_path, monkeypatch, phase):
    plugin, backend, original, payload, path = await _prepared(plugin_module, tmp_path, monkeypatch)
    target = {"lookup": backend.recover_video, "download": plugin._download_video, "send": plugin._send_media}[phase]
    target.side_effect = TimeoutError("private-key https://cdn.example.test/a.mp4?signature=private")
    try:
        await plugin.api_recover_video(payload)
        await _finish(plugin)
        result = await plugin.api_video_recovery(original.task_id)
        assert result["recovery"]["state"] == ("unknown" if phase == "send" else "failed")
        assert "private-key" not in json.dumps(result)
        assert "signature" not in json.dumps(result)
        backend.generate_video.assert_not_awaited()
        if phase != "send":
            plugin._send_media.assert_not_awaited()
        assert not plugin._recovery_tasks
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["bad-id", "bad-request", "not-video", "active", "sent", "unknown", "denied", "wrong-provider"])
async def test_recovery_refuses_ineligible_requests_before_network(plugin_module, tmp_path, monkeypatch, change):
    plugin, backend, original, payload, path = await _prepared(plugin_module, tmp_path, monkeypatch)
    if change == "bad-id":
        payload["job_id"] = "../job"
    elif change == "bad-request":
        payload["request_id"] = ""
    elif change == "not-video":
        original.kind = "generate_image"
        plugin._store.upsert(original)
    elif change == "active":
        plugin._store._db.execute("UPDATE tasks SET status='running' WHERE task_id=?", (original.task_id,))
        plugin._store._db.commit()
    elif change in ("sent", "unknown"):
        plugin._store.set_delivery(original.task_id, change)
    elif change == "denied":
        plugin.plugin_cfg["section_access"]["whitelist"] = "someone-else"
    elif change == "wrong-provider":
        monkeypatch.setattr(plugin._registry, "get_settings", lambda provider: ProviderSettings(id="tams"))
    try:
        assert not (await plugin.api_recover_video(payload))["ok"]
        backend.recover_video.assert_not_awaited()
        plugin._send_media.assert_not_awaited()
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_shutdown_keeps_video_owned_before_gallery_cleanup_returns(plugin_module, tmp_path, monkeypatch):
    plugin, backend, original, payload, path = await _prepared(plugin_module, tmp_path, monkeypatch)
    entered = asyncio.Event()
    observed = {}

    async def block_cleanup():
        entered.set()
        await asyncio.Event().wait()

    close_gallery = plugin._gallery.close

    async def observe_then_close():
        observed['rows'] = plugin._gallery._execute('SELECT COUNT(*) FROM images WHERE task_id = ?', (original.task_id,)).fetchone()[0]
        observed['file_exists'] = path.exists()
        observed['record'] = plugin._store.get(original.task_id)
        await close_gallery()

    monkeypatch.setattr(plugin._gallery, 'cleanup', block_cleanup)
    monkeypatch.setattr(plugin._gallery, 'close', observe_then_close)
    await plugin.api_recover_video(payload)
    await entered.wait()
    await plugin.terminate()
    assert observed['rows'] == 1
    assert observed['file_exists']
    assert _history(observed['record']) == _history(original)
    assert observed['record'].extra['video_recovery']['state'] == 'interrupted'
    backend.generate_video.assert_not_awaited()
    plugin._send_media.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['insert', 'cleanup'])
async def test_recovery_registration_failure_keeps_gallery_and_file_consistent(plugin_module, tmp_path, monkeypatch, failure):
    plugin, backend, original, payload, path = await _prepared(plugin_module, tmp_path, monkeypatch)
    if failure == 'cleanup':
        monkeypatch.setattr(plugin._gallery, 'cleanup', AsyncMock(side_effect=RuntimeError('offline retention failure')))
    else:
        execute = plugin._gallery._execute

        def reject_insert(sql, *args, **kwargs):
            if sql.startswith('INSERT INTO images'):
                raise RuntimeError('offline registration failure')
            return execute(sql, *args, **kwargs)

        monkeypatch.setattr(plugin._gallery, '_execute', reject_insert)
    try:
        await plugin.api_recover_video(payload)
        await _finish(plugin)
        rows = plugin._gallery._execute('SELECT COUNT(*) FROM images WHERE task_id = ?', (original.task_id,)).fetchone()[0]
        assert rows == (1 if failure == 'cleanup' else 0)
        assert path.exists() == (failure == 'cleanup')
        backend.generate_video.assert_not_awaited()
        plugin._send_media.assert_not_awaited()
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["lookup", "send"])
async def test_shutdown_finishes_recovery_before_closing_task_store(plugin_module, tmp_path, monkeypatch, phase):
    plugin, backend, original, payload, path = await _prepared(plugin_module, tmp_path, monkeypatch)
    entered = asyncio.Event()
    snapshot = {}

    async def block(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    if phase == "lookup":
        backend.recover_video.side_effect = block
    else:
        plugin._send_media.side_effect = block
    close = plugin._store.close

    def record_then_close():
        snapshot["record"] = plugin._store.get(original.task_id)
        close()

    monkeypatch.setattr(plugin._store, "close", record_then_close)
    await plugin.api_recover_video(payload)
    await entered.wait()
    await plugin.terminate()
    record = snapshot["record"]
    assert _history(record) == _history(original)
    assert record.extra["video_recovery"]["state"] == ("unknown" if phase == "send" else "interrupted")
    assert not plugin._recovery_tasks
    backend.generate_video.assert_not_awaited()


def test_recovery_claim_is_atomic_across_task_store_connections(tmp_path):
    stores = [TaskStore(tmp_path), TaskStore(tmp_path)]
    try:
        record = stores[0].create(kind="generate_video", sid="s1", user_id="u1")
        record.status = "failed"
        record.error = "original error"
        stores[0].upsert(record)
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(
                lambda index: stores[index].claim_video_recovery(record.task_id, {"request_id": str(index), "state": "queued"}),
                range(2),
            ))
        assert sorted(results) == [False, True]
        assert stores[0].get(record.task_id).error == "original error"
        assert stores[1].get(record.task_id).status == "failed"
    finally:
        for store in stores:
            store.close()


def test_recovery_management_routes_require_authentication():
    tree = ast.parse((PLUGIN_ROOT / "main.py").read_text(encoding="utf-8"))
    for name in ("api_recover_video", "api_video_recovery"):
        node = next(item for item in ast.walk(tree) if isinstance(item, ast.AsyncFunctionDef) and item.name == name)
        decorator = next(item for item in node.decorator_list if isinstance(item, ast.Call))
        assert any(keyword.arg == "auth" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True for keyword in decorator.keywords)
