"""Offline AIIMG delivery checks: real queue, no generation or platform traffic."""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from core import settings
from core.export import _assemble_task
from core.upload_queue import MASK
from test_plugin_lifecycle import (
    PNG_1PX, _config, _Ctx, _HostAwareManager, _message_event,
    plugin_module,  # noqa: F401
)

URL = "https://images.example.test/ok.png"


async def start(module, tmp_path, mode="link"):
    config = _config()
    config["upload"] = dict(settings.with_defaults({})["upload"], enabled=bool(mode),
                            delivery=mode or "image", url="https://upload.example.test/new",
                            auth_value="offline-only", retries=0)
    config.setdefault("section_queue", {})["max_running"] = 1
    plugin = module.AIImagePlugin(_Ctx(tmp_path), config)
    await plugin.initialize()
    assert plugin._ready, plugin._startup_error
    plugin._uploads.queue.transport = AsyncMock(return_value=URL)
    plugin._send_media = AsyncMock(return_value=module.DeliveryResult(True, 1, sent=1, total=1))
    plugin._safe_send = AsyncMock(return_value=module.DeliveryResult(True, 1, sent=1, total=1))
    plugin._publish_notification = AsyncMock(return_value=True)
    return plugin


def create(plugin, module, name="a", *, mode=True, kind="generate_image"):
    event = _message_event(module, text="把刚才那张再发一次")
    extra = plugin._task_extra(event) if mode else {}
    record = plugin._store.create(kind=kind, sid=event.sid, user_id=plugin._user_id(event), extra=extra)
    path = plugin._data_dir / "gallery" / (name + ".png")
    path.write_bytes(PNG_1PX + name.encode())
    return record, str(path), event


def finish(plugin, record, paths, **kwargs):
    plugin._store.set_result(record.task_id, json.dumps(dict(media=paths, **kwargs)))
    return plugin._store.get(record.task_id)


async def drain(plugin):
    await asyncio.wait_for(asyncio.gather(*tuple(plugin._uploads.tasks)), 5)


@pytest.mark.parametrize("mode", ["", "image", "link"])
async def test_slow_upload_never_holds_single_generation_slot(plugin_module, tmp_path, mode):  # noqa: F811
    p = await start(plugin_module, tmp_path, mode)
    entered, release, second, notified = (asyncio.Event() for _ in range(4))
    calls = []

    async def slow(*args):
        entered.set()
        await release.wait()
        return URL

    async def publish(*args, **kwargs):
        notified.set()
        return True

    p._publish_notification.side_effect = publish
    p._uploads.queue.transport.side_effect = slow
    first, path, _ = create(p, plugin_module)

    async def runner(record):
        calls.append(record.task_id)
        if record.task_id != first.task_id:
            second.set()
        return {"media": [path]}

    try:
        await p._queue.submit(first, runner)
        await asyncio.wait_for((entered if mode else notified).wait(), 5)
        if mode != "link":
            await asyncio.wait_for(notified.wait(), 5)
            p._send_media.assert_awaited_once()
        else:
            assert not notified.is_set()
            p._send_media.assert_not_awaited()
        other, _, _ = create(p, plugin_module, "b")
        await p._queue.submit(other, runner)
        await asyncio.wait_for(second.wait(), 5)
        assert calls == [first.task_id, other.task_id]
        release.set()
        await asyncio.wait_for(notified.wait(), 5)
        if mode == "link":
            assert p._safe_send.await_args.args[1][0].text == URL
            p._send_media.assert_not_awaited()
        else:
            p._safe_send.assert_not_called()
        if not mode:
            p._uploads.queue.transport.assert_not_called()
    finally:
        release.set()
        await p.terminate()


@pytest.mark.parametrize("mode", ["link", "image"])
async def test_queue_full_does_not_regenerate_or_fallback(plugin_module, tmp_path, mode):  # noqa: F811
    p = await start(plugin_module, tmp_path, mode)
    try:
        p._uploads.queue.capacity = 0
        record, path, _ = create(p, plugin_module)
        record = finish(p, record, [path])
        await p._notify_task_finished(record)
        facts = p._publish_notification.await_args.args[3]
        assert facts["status"] == "succeeded"
        if mode == "link":
            assert facts["upload_failed"] == "1" and facts["delivery"] == "failed"
            assert "上传失败" in plugin_module._delivery_hint(facts)
            p._send_media.assert_not_called()
        else:
            p._send_media.assert_awaited_once()
            assert "upload_failed" not in facts
        p._safe_send.assert_not_called()
        assert len(p._store.list_recent()) == 1
    finally:
        await p.terminate()


async def test_partial_batch_and_unknown_not_retried(plugin_module, tmp_path):  # noqa: F811
    p = await start(plugin_module, tmp_path)
    try:
        record, path, _ = create(p, plugin_module, kind="generate_image_batch")
        other = tmp_path / "gallery" / "b.png"
        other.write_bytes(PNG_1PX + b"b")
        record = finish(p, record, [path, str(other)], partial_errors=["generation failed"])

        async def transport(cfg, key, data, mime):
            if data.endswith(b"b"):
                raise plugin_module.upload_delivery.UnknownUpload("uncertain")
            return URL

        p._uploads.queue.transport.side_effect = transport
        await p._notify_task_finished(record)
        facts = p._publish_notification.await_args.args[3]
        assert facts["failed_count"] == "1" and facts["status"] == "partial"
        assert facts["upload_unknown"] == facts["uploaded_count"] == facts["sent_count"] == "1"
        assert facts["delivery"] == "partial" and URL not in str(facts)
        assert p._safe_send.await_args.args[1][0].text == URL
        assert p._store.get(record.task_id).delivery_state == "partial"
        await p._notify_task_finished(record)
        assert p._uploads.queue.transport.await_count == 2
        p._send_media.assert_not_called()
    finally:
        await p.terminate()


async def test_history_permission_merge_and_restart(plugin_module, tmp_path):  # noqa: F811
    p = await start(plugin_module, tmp_path)
    release = asyncio.Event()
    try:
        record, path, event = create(p, plugin_module, mode=False)
        record = finish(p, record, [path])
        ref = p._remember_media([path], record=record, kind="image", prompt="黄猫")[0]
        other = _message_event(plugin_module, text="取回这张图")
        other.messages[-1].sender.user_id = "other"
        denied = await p.find_image(other, image_ref=ref, resend=True)
        assert json.loads(denied)["status"] != "accepted"
        await p.find_image(event, query="黄猫")
        p._uploads.queue.transport.assert_not_called()

        async def delayed(*args):
            await release.wait()
            return URL

        p._uploads.queue.transport.side_effect = delayed
        for kwargs in ({"image_ref": ref}, {"query": "黄猫"}, {"task_id": record.task_id}):
            ack = await asyncio.wait_for(p.find_image(event, resend=True, **kwargs), 2)
            assert json.loads(ack)["status"] == "accepted", ack
        release.set()
        await drain(p)
        p._uploads.queue.transport.assert_awaited_once()
        p._safe_send.assert_awaited_once()
    finally:
        release.set()
        await p.terminate()
    p = await start(plugin_module, tmp_path)
    try:
        await p.find_image(event, image_ref=ref, resend=True)
        await drain(p)
        p._uploads.queue.transport.assert_not_called()
        assert p._safe_send.await_args.args[1][0].text == URL
        p.plugin_cfg["upload"]["url"] = "https://new.example.test/put"
        await p.find_image(event, image_ref=ref, resend=True)
        await drain(p)
        p._uploads.queue.transport.assert_awaited_once()
        p.plugin_cfg["upload"]["enabled"] = False
        assert json.loads(await p.find_image(event, task_id=record.task_id, resend=True))["status"] == "resent"
        p._send_media.assert_awaited_once()
    finally:
        await p.terminate()


async def test_no_input_or_preview_upload_and_no_service_switch(plugin_module, tmp_path):  # noqa: F811
    p = await start(plugin_module, tmp_path)
    try:
        record, path, _ = create(p, plugin_module)
        paths = []
        for folder in ("refs", "previews", "thumbs", "studio", "temporary-images"):
            image = tmp_path / folder / "sample.png"
            image.parent.mkdir(exist_ok=True)
            image.write_bytes(PNG_1PX)
            paths.append(str(image))
        report, facts = await p._uploads.process(paths, record.extra["upload_route"], p._safe_send)
        assert not report and facts["upload_failed"] == str(len(paths))
        p.plugin_cfg["upload"]["url"] = "https://changed.example.test/upload"
        await p._notify_task_finished(finish(p, record, [path]))
        p._uploads.queue.transport.assert_not_called()
        p._send_media.assert_not_called()
        p._safe_send.assert_not_called()
    finally:
        await p.terminate()


async def test_saved_masked_reloaded_and_not_exported(plugin_module, tmp_path, monkeypatch):  # noqa: F811
    config = _config()
    manager = _HostAwareManager(config, plugin_module.PLUGIN_ID)
    p = plugin_module.AIImagePlugin(_Ctx(tmp_path), config)
    p.ctx.plugin_mgr = manager
    p._data_dir = tmp_path
    manager.get_plugin_config = lambda ident: manager.plugin_configs[ident]
    monkeypatch.setattr(plugin_module.kira_runtime, "_host_plugin_config_dir", lambda: tmp_path)
    panel = await p.api_config(lite=True)
    cfg = panel["config"]["upload"]
    assert not cfg["enabled"] and cfg["delivery"] == "image" and cfg["prefix"] == "aiimg/"
    cfg.update(enabled=True, url="https://image.example.test/file", auth_value="offline-only",
               access_key="mockid", secret_key="mock-password", headers='{"X-Key":"demo"}',
               params='{"id":"demo"}')
    try:
        for patch in [{"upload": cfg}, {"upload": {"timeout": 75}}, {"section_features": {}}]:
            panel = await p.api_save_config({"revision": panel["revision"], "config": patch})
            for response in (panel, await p.api_config(lite=True), await p.api_config()):
                upload = response["config"]["upload"]
                assert all(upload[k] == cfg[k] for k in ("auth_value", "headers", "params"))
                assert upload["access_key"] == upload["secret_key"] == MASK
                assert "mock-password" not in str(response)
            assert "offline-only" not in str(p._config_panel_cache)
        disk = json.loads((tmp_path / (plugin_module.PLUGIN_ID + ".json")).read_text(encoding="utf-8"))
        assert disk["upload"]["timeout"] == 75 and disk["upload"]["auth_value"] == "offline-only"
        assert settings.mask_providers(settings.normalize(disk))["upload"]["auth_value"] == MASK
        extra = p._task_extra(_message_event(plugin_module))
        assert "offline-only" not in str(extra) and "upload_route" in extra
        assert "upload" not in str(_assemble_task({"extra": extra}, {}, []))
        with pytest.raises(ValueError):
            settings.restore_keys({"upload": {"url": "https://different.example.test/"}}, disk)
        changed = dict(panel["config"]["upload"], url="https://different.example.test/")
        for field in ("auth_value", "headers", "params"):
            with pytest.raises(ValueError, match="重新填写"):
                settings.restore_keys({"upload": {**changed, "headers": "", "params": "",
                                                 "auth_value": "", field: cfg[field]}}, disk)
        changed.update(auth_value="", headers="", params="")
        assert settings.restore_keys({"upload": changed}, disk)["upload"]["auth_value"] == ""
    finally:
        await p.terminate()


async def test_unexpected_worker_failure_never_claims_delivery(plugin_module, tmp_path):  # noqa: F811
    p = await start(plugin_module, tmp_path)
    try:
        record, path, _ = create(p, plugin_module)
        p._uploads.process = AsyncMock(side_effect=RuntimeError("offline failure"))
        await p._notify_task_finished(finish(p, record, [path]))
        p._send_media.assert_not_called()
        p._safe_send.assert_not_called()
        facts = p._publish_notification.await_args.args[3]
        assert facts["delivery"] == "unknown" and facts["upload_unknown"] == "1"
        assert "结果未确认" in plugin_module._delivery_hint(facts)
        assert "结果已经由插件直接发到" not in plugin_module._delivery_hint(facts)
    finally:
        await p.terminate()


async def test_session_replaced_while_uploading(plugin_module, tmp_path):  # noqa: F811
    p = await start(plugin_module, tmp_path)
    try:
        record, path, _ = create(p, plugin_module)
        record = finish(p, record, [path])
        record.extra["upload_session"] = "old-session"
        p.ctx.session_mgr = AsyncMock()
        p.ctx.session_mgr.get_session.return_value.internal_id = "new-session"
        await p._notify_task_finished(record)
        p._safe_send.assert_not_called()
        p._publish_notification.assert_not_called()
        p._send_media.assert_not_called()
    finally:
        await p.terminate()


async def test_history_owner_outlives_generation_record(plugin_module, tmp_path, monkeypatch):  # noqa: F811
    p = await start(plugin_module, tmp_path)
    try:
        record, path, event = create(p, plugin_module, mode=False)
        record = finish(p, record, [path])
        ref = p._remember_media([path], record=record, kind="image")[0]
        monkeypatch.setattr(p._store, "get", lambda task: None)
        response = await p.find_image(event, image_ref=ref, resend=True)
        assert json.loads(response)["status"] == "accepted"
        await drain(p)
        p._safe_send.assert_awaited_once()
        event.messages[-1].sender.user_id = "other"
        assert json.loads(await p.find_image(event, image_ref=ref, resend=True))["status"] != "accepted"
        p._memory.prune(keep=0)
        assert not p._memory.upload_owner(ref)
    finally:
        await p.terminate()


async def test_failed_link_send_and_reuse(plugin_module, tmp_path):  # noqa: F811
    p = await start(plugin_module, tmp_path)
    try:
        record, path, event = create(p, plugin_module)
        record = finish(p, record, [path])
        p._safe_send.return_value = plugin_module.DeliveryResult(False, 1, total=1)
        await p._notify_task_finished(record)
        facts = p._publish_notification.await_args.args[3]
        assert facts["uploaded_count"] == "1" and facts["delivery"] == "failed"
        assert not facts.get("sent_count")
        p._safe_send.return_value = plugin_module.DeliveryResult(True, 1, sent=1, total=1)
        await p.find_image(event, resend=True, task_id=record.task_id)
        await drain(p)
        p._uploads.queue.transport.assert_awaited_once()
        assert p._safe_send.await_count == 2 and p._store.get(record.task_id).delivery_state == "sent"
        p._send_media.assert_not_called()
    finally:
        await p.terminate()


@pytest.mark.parametrize("mode", ["link", "image"])
async def test_gallery_prompt_scoped_and_not_in_notifications(plugin_module, tmp_path, mode):  # noqa: F811
    p = await start(plugin_module, tmp_path, mode)
    try:
        template = '{"prompt":"{{prompt}}","album":"art"}'
        p.plugin_cfg["upload"]["params"] = template
        record, _, event = create(p, plugin_module, kind="generate_selfie_batch")
        expected = {}
        paths = []
        for number, text in [(2, '夜景 "蓝色"\n{{prompt}} 🌙' + '山' * 2100), (0, '日光\n第二行')]:
            data = PNG_1PX + str(number).encode()
            path = await p._gallery.save_image(
                data, provider_id="demo", model="m", size="1x1", sid=event.sid,
                task_id=f"{record.task_id}-{number}", kind="selfie", prompt=text,
            )
            paths.append(str(path))
            expected[data] = text
        record = finish(p, record, paths, partial_errors=["failed"])
        await p._notify_task_finished(record)
        await drain(p)
        calls = p._uploads.queue.transport.await_args_list
        assert len(calls) == 2
        assert {c.args[2]: json.loads(c.args[0]["params"])["prompt"] for c in calls} == expected
        assert p.plugin_cfg["upload"]["params"] == template
        assert "夜景" not in str(p._publish_notification.await_args.args[3])
        assert "夜景".encode() not in p._uploads.queue.path.read_bytes()
        assert p._uploads._gallery_prompt(paths[0], "other", record.task_id) == ""
        assert p._uploads._gallery_prompt(paths[0], event.sid, "other") == ""
        if mode == "link":
            ack = await p.find_image(event, task_id=record.task_id, resend=True)
            assert json.loads(ack)["status"] == "accepted"
            await drain(p)
            assert len(calls) == 2 and p._safe_send.await_count == 4
    finally:
        await p.terminate()


async def test_prompt_cache_and_config_isolation(plugin_module, tmp_path):  # noqa: F811
    from core.upload_queue import destination

    p = await start(plugin_module, tmp_path)
    try:
        cfg = p.plugin_cfg["upload"]
        q = p._uploads.queue
        old = destination(cfg)
        cfg["params"] = '{"prompt":"{{prompt}}"}'
        target = destination(cfg)
        assert target != old
        with pytest.raises(ValueError, match="配置已改变"):
            q.schedule("id", old, lambda: PNG_1PX, prompt="不发送")
        first = q.schedule("id", target, lambda: PNG_1PX, prompt="甲")
        assert first is q.schedule("id", target, lambda: PNG_1PX, prompt="甲")
        other = q.schedule("id", target, lambda: PNG_1PX, prompt="乙")
        assert other is not first
        await asyncio.gather(first, other)
        await q.schedule("id", target, lambda: PNG_1PX, prompt="甲")
        assert q.transport.await_count == 2
        assert {json.loads(c.args[0]["params"])["prompt"] for c in q.transport.await_args_list} == {"甲", "乙"}
        cfg["params"] = '{"album":"art"}'
        assert destination(cfg) == old
        for text in ["甲", "乙"]:
            await q.schedule("id", old, lambda: PNG_1PX, prompt=text)
        assert q.transport.await_count == 3
        assert q.transport.await_args.args[0]["params"] == cfg["params"]
    finally:
        await p.terminate()


async def test_queue_concurrency_backpressure_and_retry(tmp_path):
    import logging
    from core.upload_queue import UploadQueue, destination
    from core.upload_transport import Retryable, UploadError

    cfg = dict(settings.with_defaults({})["upload"], enabled=True,
               url="https://upload.example.test", retries=1, concurrency=1)
    entered, release = asyncio.Event(), asyncio.Event()
    keys = []

    async def send(config, key, data, mime):
        keys.append(key)
        entered.set()
        await release.wait()
        if len(keys) == 1:
            raise Retryable("offline")
        return URL

    queue = UploadQueue(tmp_path, lambda: cfg, logging.getLogger(__name__), capacity=2, transport=send)
    target = destination(cfg)
    try:
        with pytest.raises(UploadError):
            queue.schedule("large", target, lambda: PNG_1PX, size=129 * 1024 * 1024)
        first = queue.schedule("one", target, lambda: PNG_1PX)
        assert queue.schedule("one", target, lambda: PNG_1PX) is first
        second = queue.schedule("two", target, lambda: PNG_1PX)
        await asyncio.wait_for(entered.wait(), 5)
        with pytest.raises(UploadError):
            queue.schedule("three", target, lambda: PNG_1PX)
        assert len(keys) == 1
        release.set()
        assert await asyncio.gather(first, second) == [URL, URL]
        assert len(keys) == 3 and keys[0] == keys[1] != keys[2]
    finally:
        release.set()
        await queue.close()


async def test_echoed_token_unknown_after_restart(plugin_module, tmp_path, caplog):  # noqa: F811
    for index in range(2):
        p = await start(plugin_module, tmp_path)
        try:
            if not index:
                record, path, event = create(p, plugin_module)
                record = finish(p, record, [path])
                p._uploads.queue.transport.return_value = URL + "?echo=offline%2Donly"
                await p._notify_task_finished(record)
                assert p._publish_notification.await_args.args[3]["upload_unknown"] == "1"
                p._safe_send.assert_not_called()
            else:
                await p.find_image(event, task_id=record.task_id, resend=True)
                await drain(p)
                p._uploads.queue.transport.assert_not_called()
                assert "未确认" in p._safe_send.await_args.args[1][0].text
            assert "offline-only" not in caplog.text
        finally:
            await p.terminate()


async def test_disable_mid_generation_preserves_link_only_for_existing_work(plugin_module, tmp_path):  # noqa: F811
    p = await start(plugin_module, tmp_path)
    try:
        previous, path, _ = create(p, plugin_module)
        p.plugin_cfg["upload"]["enabled"] = False
        await p._notify_task_finished(finish(p, previous, [path]))
        p._send_media.assert_not_called()
        p._uploads.queue.transport.assert_not_called()
        assert p._publish_notification.await_args.args[3]["upload_failed"] == "1"
        current, next_path, _ = create(p, plugin_module, "next")
        await p._notify_task_finished(finish(p, current, [next_path]))
        p._send_media.assert_awaited_once()
        p._uploads.queue.transport.assert_not_called()
    finally:
        await p.terminate()


def test_backend_switch_and_masked_credentials():
    base = settings.normalize({"upload": {
        "enabled": True, "url": "https://upload.example.test/image", "auth_value": "demo-test-auth",
        "endpoint": "https://s3.example.test", "bucket": "test-bucket", "access_key": "demoid",
        "secret_key": "demo-test-secret", "public_url": "https://cdn.example.test",
    }})
    panel = settings.mask_providers(base)
    panel["upload"]["backend"] = "s3"
    edited = settings.normalize(settings.restore_keys(panel, base))
    assert edited["upload"]["secret_key"] == "demo-test-secret"
    assert edited["upload"]["auth_value"] == "demo-test-auth"
    panel["upload"]["endpoint"] = "https://other.example.test"
    with pytest.raises(ValueError, match="重新填写"):
        settings.restore_keys(panel, base)
    panel["upload"]["access_key"] = panel["upload"]["secret_key"] = ""
    panel["upload"]["enabled"] = False
    assert not settings.normalize(settings.restore_keys(panel, base))["upload"]["secret_key"]


@pytest.mark.parametrize("bad", [{"backend": "bad"}, {"delivery": "file"}, {"format": "base64"},
                                  {"timeout": 0}, {"concurrency": 9}, {"retries": -1}])
def test_invalid_config_rejected_before_save(bad):
    with pytest.raises(ValueError):
        settings.normalize({"upload": bad})
