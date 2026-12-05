"""主入口安全契约：明确排队可恢复，未知受理或投递不能自动重发。"""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from test_plugin_lifecycle import (
    _Ctx, _config, _memory_event, _png, _ready_plugin, _wait_task,
    plugin_module,  # noqa: F401
)
from test_resilience import _Backend, _EmptyBackend, _GarbageBackend, _prepare, _record


@pytest.mark.parametrize("attempts", [0, 3])
async def test_restart_unknown_running_is_interrupted_without_generation(plugin_module, tmp_path, attempts):
    """未知 running 不因无主或次数限制而被当成未提交任务。"""
    data = tmp_path / "data"
    data.mkdir()
    seed = plugin_module.TaskStore(data)
    record = seed.create(kind="generate_image", user_id="u1", prompt="猫")
    seed.set_status(record.task_id, "running", provider="p1")
    for _ in range(attempts):
        await seed.bump_attempts(record.task_id)
    seed.close()
    plugin = plugin_module.AIImagePlugin(_Ctx(data), _config())
    plugin._store = plugin_module.TaskStore(data)
    calls = []

    async def runner(rec):
        calls.append(rec.task_id)
        return {"media": []}

    plugin._run_generate = runner
    plugin._build_queue()
    await plugin._queue.start()
    try:
        got = await _wait_task(plugin._store, record.task_id, {"interrupted"})
        assert got.status == "interrupted"
        assert got.error == "插件重启，这条任务已中断；上游可能已经生成并计费，请到服务商后台核对，不会自动重发。"
        assert got.attempts == attempts
        assert got.provider == "p1"
        assert got.prompt == "猫"
        assert got.owner == ""
        assert calls == []
    finally:
        await plugin._queue.stop()
        plugin._store.close()


@pytest.mark.parametrize("entry", ["ref", "find", "day"])
async def test_truthy_unknown_send_is_not_resent_or_regenerated(plugin_module, tmp_path, entry):
    """即使报告为真值，unknown 仍优先，单次请求不能再发送或生成。"""
    plugin, data = await _ready_plugin(plugin_module, tmp_path)
    photo = _png(data / "out" / "cat.png")
    sent = []
    report = plugin_module.DeliveryResult(True, 1, sent=1, total=1, unknown=True)
    assert bool(report) and report.unknown

    async def sender(sid, chain):
        sent.append((sid, chain))
        return report

    generate = AsyncMock(side_effect=AssertionError("重发不能再次生成"))
    plugin._safe_send = sender
    plugin._run_generate = generate
    try:
        ref = plugin._memory.remember([str(photo)], sid="s1", kind="image", prompt="今天的猫")[0]
        event = _memory_event("s1")
        if entry == "ref":
            raw = await plugin.resend_image(event, image_ref=ref)
        elif entry == "find":
            raw = await plugin.find_image(event, query="猫", resend=True)
        else:
            raw = await plugin.resend_image(event, query="猫", days_ago=0)
        result = json.loads(raw)
        assert result["status"] == "failed"
        assert result["reason"] == "发送结果未知，可能已经送到"
        assert len(sent) == 1
        assert sent[0][0] == "s1"
        assert sent[0][1][0].kw["image"] == str(photo)
        generate.assert_not_awaited()
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("backend_type", [_EmptyBackend, _GarbageBackend])
def test_post_result_failure_falls_back_to_second_backend(plugin_module, tmp_path, backend_type):
    """空结果或坏图片按“没拿到图”处理，换下一家，坏图不登记。"""
    first = backend_type()
    second = _Backend()
    plugin = _prepare(plugin_module, tmp_path, {"p1": first, "p2": second})
    save = AsyncMock(return_value="media/ok.png")
    plugin._gallery.save_image = save
    result = asyncio.run(plugin._run_image_chain(_record(["p1", "p2"]), kind="generate"))
    assert result["provider"] == "p2"
    assert first.calls == 1
    assert second.calls == 1
    assert save.await_count == 1
    rows = {row["id"]: row for row in plugin._stats.snapshot()}
    assert rows["p1"]["failures"] == 1
    assert rows["p1"]["successes"] == 0
    assert rows["p2"]["successes"] == 1


def test_accepted_failure_falls_back_to_next_provider(plugin_module, tmp_path):
    """受理后异常同样按“没拿到图”处理，换下一家继续出图。"""
    cause = ValueError("合成受理后解析失败")

    class AcceptedBackend(_Backend):
        async def generate(self, prompt, *, intent=None, size_hint=""):
            self.calls += 1
            raise plugin_module.AcceptedThenFailedError("合成受理后失败") from cause

    first = AcceptedBackend()
    second = _Backend()
    plugin = _prepare(plugin_module, tmp_path, {"p1": first, "p2": second})
    save = AsyncMock(return_value="media/ok.png")
    plugin._gallery.save_image = save
    result = asyncio.run(plugin._run_image_chain(_record(["p1", "p2"]), kind="generate"))
    assert result["provider"] == "p2"
    assert first.calls == 1
    assert second.calls == 1
    assert save.await_count == 1


def test_gateway_style_failure_falls_back_to_next_provider(plugin_module, tmp_path):
    """502 不再按响应码熔断：没图就换下一家。"""

    class GatewayBackend(_Backend):
        async def generate(self, prompt, *, intent=None, size_hint=""):
            self.calls += 1
            raise RuntimeError("HTTP 502: <html>bad gateway</html>")

    first = GatewayBackend()
    second = _Backend()
    plugin = _prepare(plugin_module, tmp_path, {"p1": first, "p2": second})
    result = asyncio.run(plugin._run_image_chain(_record(["p1", "p2"]), kind="generate"))
    assert result["provider"] == "p2"
    assert first.calls == 1
    assert second.calls == 1


def test_accepted_failure_when_all_providers_fail_keeps_last_cause(plugin_module, tmp_path):
    """整条链都没图时，最终异常保留最后一次具体原因。"""
    cause = ValueError("合成受理后解析失败")

    class AcceptedBackend(_Backend):
        async def generate(self, prompt, *, intent=None, size_hint=""):
            self.calls += 1
            raise plugin_module.AcceptedThenFailedError("合成受理后失败") from cause

    plugin = _prepare(plugin_module, tmp_path, {"p1": AcceptedBackend(), "p2": AcceptedBackend()})
    with pytest.raises(plugin_module.AcceptedThenFailedError, match="合成受理后失败") as caught:
        asyncio.run(plugin._run_image_chain(_record(["p1", "p2"]), kind="generate"))
    assert isinstance(caught.value.__cause__, plugin_module.AcceptedThenFailedError)
    assert caught.value.__cause__.__cause__ is cause


def test_preflight_format_rejection_keeps_safe_fallback(plugin_module, tmp_path):
    """明确未提交的本地格式拒绝，仍允许原有安全 fallback。"""

    class PreflightBackend(_Backend):
        async def generate(self, prompt, *, intent=None, size_hint=""):
            self.calls += 1
            raise plugin_module.FormatMismatchError("合成本地格式不匹配")

    first = PreflightBackend()
    second = _Backend()
    plugin = _prepare(plugin_module, tmp_path, {"p1": first, "p2": second})
    result = asyncio.run(plugin._run_image_chain(_record(["p1", "p2"]), kind="generate"))
    assert result["provider"] == "p2"
    assert first.calls == 1
    assert second.calls == 1
