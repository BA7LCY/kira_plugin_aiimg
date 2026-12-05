"""第1轮补取及重发出口：不确定状态必须优先于报告真值。

仅注入同包真实DeliveryResult；不认为默认宿主必然产生矛盾报告。
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest

from test_plugin_lifecycle import PNG_1PX, _tool_event, plugin_module  # noqa: F401
from test_studio_api import _start
from test_video_recovery import _finish, _history, _prepared


REPORTS = [
    pytest.param(True, False, 1, id="confirmed-success"),
    pytest.param(False, False, 0, id="confirmed-rejection"),
    pytest.param(False, True, 1, id="unknown-with-confirmed-sent"),
    pytest.param(False, True, 0, id="unknown-without-confirmed-sent"),
    pytest.param(True, True, 1, id="truthy-unknown-with-confirmed-sent"),
    pytest.param(True, True, 0, id="truthy-unknown-without-confirmed-sent"),
]


@pytest.fixture(autouse=True)
def no_business_http(monkeypatch):
    attempts = []

    async def refused(*args, **kwargs):
        attempts.append("business-http")
        raise AssertionError("补取重发状态专项不得访问业务HTTP")

    monkeypatch.setattr(aiohttp.ClientSession, "_request", refused)
    yield attempts
    assert attempts == [], "不能靠捕获网络护栏异常把用例跑绿"


@pytest.mark.asyncio
@pytest.mark.parametrize("ok,unknown,sent", REPORTS)
async def test_recovery_report_truth_never_overrides_unknown(
    plugin_module, tmp_path, monkeypatch, ok, unknown, sent,
):
    plugin, backend, original, payload, path = await _prepared(
        plugin_module, tmp_path, monkeypatch,
    )
    plugin._send_media.return_value = plugin_module.DeliveryResult(
        ok, 2, sent=sent, total=1, unknown=unknown,
    )
    try:
        assert (await plugin.api_recover_video(payload))["ok"]
        await _finish(plugin)
        record = plugin._store.get(original.task_id)
        state = "unknown" if unknown else "sent" if ok else "failed"
        assert record.delivery_state == state
        assert record.extra["video_recovery"]["state"] == state
        assert record.extra["video_recovery"]["delivery_attempts"] == 2
        assert _history(record) == _history(original)
        assert path.is_file()
        assert "signature" not in json.dumps(record.to_dict())
        backend.recover_video.assert_awaited_once_with(payload["job_id"])
        backend.generate_video.assert_not_awaited()
        plugin._send_media.assert_awaited_once()
        assert not (await plugin.api_recover_video({
            **payload, "request_id": "different-request",
        }))["ok"]
        assert plugin._send_media.await_count == 1
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["task", "ref", "query"])
@pytest.mark.parametrize("ok,unknown,sent", REPORTS)
async def test_resend_report_truth_never_overrides_unknown(
    plugin_module, tmp_path, monkeypatch, route, ok, unknown, sent,
):
    plugin = await _start(plugin_module, tmp_path)
    path = plugin._data_dir / "existing.png"
    path.write_bytes(PNG_1PX)
    event = _tool_event()
    record = plugin._store.create(
        kind="generate_image", sid=event.sid, prompt="合成已生成结果",
    )
    plugin._store.set_result(record.task_id, json.dumps({"media": [str(path)]}))
    record = plugin._store.get(record.task_id)
    report = plugin_module.DeliveryResult(ok, 2, sent=sent, total=1, unknown=unknown)
    sender = AsyncMock(return_value=report)
    ack = Mock()
    monkeypatch.setattr(plugin, "_mark_ack_delivered", ack)
    try:
        if route == "task":
            monkeypatch.setattr(plugin, "_can_use", lambda *args: True)
            monkeypatch.setattr(plugin, "_latest_media_task", lambda *args: record)
            monkeypatch.setattr(plugin, "_media_elements", lambda _record: [plugin_module.Image(image=str(path))])
            monkeypatch.setattr(plugin, "_send_media", sender)
            answer = json.loads(await plugin.resend_image(event, task_id=record.task_id))
            assert plugin._store.get(record.task_id).delivery_state == (
                "unknown" if unknown else "sent" if ok else "failed"
            )
            if ok and not unknown:
                ack.assert_called_once_with(record.task_id)
            else:
                ack.assert_not_called()
        elif route == "ref":
            plugin._memory = SimpleNamespace(resolve=lambda *args, **kwargs: str(path), close=lambda: None)
            monkeypatch.setattr(plugin, "_safe_send", sender)
            answer = json.loads(await plugin._resend_by_ref(event, "img:synthetic"))
        else:
            plugin._memory = SimpleNamespace(find=lambda **kwargs: [{"path": str(path)}], close=lambda: None)
            monkeypatch.setattr(plugin, "_safe_send", sender)
            answer = json.loads(await plugin._resend_by_query(event, query="合成图"))
        if ok and not unknown:
            assert answer["status"] == "resent"
            assert "reason" not in answer
        else:
            assert answer["status"] == "failed"
            assert answer["reason"] == ("发送结果未知，可能已经送到" if unknown else "发送失败")
        sender.assert_awaited_once()
        assert path.is_file()
    finally:
        await plugin.terminate()
