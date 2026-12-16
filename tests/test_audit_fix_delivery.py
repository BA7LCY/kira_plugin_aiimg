"""D01/D02/D03 离线回归：真实投递链与主入口方法，不加载真实框架。"""
from __future__ import annotations

import ast
import asyncio
import importlib
import json
import logging
import os
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import pytest

from test_compat_ports import SDK_EXPORTS, _constructor


@dataclass
class Image:
    file: str


@dataclass
class Video:
    file: str


@pytest.fixture
def delivery_modules(monkeypatch):
    """可显式选择冻结源码；当前树和旧树执行完全相同的断言。"""
    root = Path(os.environ.get("AIIMG_DELIVERY_SOURCE_ROOT") or Path(__file__).resolve().parents[1])
    monkeypatch.setitem(sys.modules, "core", types.ModuleType("core"))
    for module_name, names in SDK_EXPORTS.items():
        module = types.ModuleType(module_name)
        for name in names:
            setattr(module, name, type(name, (), {"__init__": _constructor}))
        monkeypatch.setitem(sys.modules, module_name, module)
    capability_module = types.ModuleType("core.adapter")
    capability_module.IMCapability = type("IMCapability", (), {})
    monkeypatch.setitem(sys.modules, "core.adapter", capability_module)
    name = "_aiimg_delivery_audit_" + uuid4().hex
    package = types.ModuleType(name)
    package.__path__ = [str(root)]
    monkeypatch.setitem(sys.modules, name, package)
    try:
        yield types.SimpleNamespace(
            root=root,
            delivery=importlib.import_module(name + ".core.delivery"),
            media=importlib.import_module(name + ".core.media_delivery"),
            runtime=importlib.import_module(name + ".compat.kira_runtime"),
        )
    finally:
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + "."):
                sys.modules.pop(key, None)


def _forbidden_fallback(chain):
    raise AssertionError("已送或未知的媒体不得整条补发")


async def _media(modules, sender, elements, **options):
    ports = dict(send_chain=sender, make_chain=list, make_video=Video, file_elements=_forbidden_fallback)
    ports.update(options)
    return await modules.media.deliver_media("s1", elements, **ports)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [Image, Video])
async def test_post_send_aborted_real_compat_core_chain_never_resends(delivery_modules, kind):
    modules = delivery_modules
    effects = []

    async def platform_sender(sid, chain):
        effects.append((sid, list(chain)))
        raise ConnectionAbortedError(10053, "模拟投递已产生副作用后连接中止")

    compat_sender = modules.runtime.KiraMessageSender(lambda: platform_sender)

    async def safe_send(sid, chain):
        return await modules.delivery.deliver_chain(
            compat_sender, sid, chain, make_chain=list, logger=logging.getLogger(__name__),
            attempts=3, base_delay=0.0,
        )

    report = await _media(modules, safe_send, [kind("local")], video_url="https://cdn.example.test/paid?signature=offline")

    assert effects == [("s1", [kind("local")])]
    assert not report.ok and report.unknown and not report.partial
    assert (report.sent, report.total, report.attempts) == (0, 1, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(("stage", "uncertain", "expected_attempts"), [
    ("make_chain", False, 1), ("file_elements", False, 2),
    ("send", True, 2), ("tally", True, 2),
])
async def test_fifth_image_fault_preserves_first_four(delivery_modules, stage, uncertain, expected_attempts, caplog):
    modules = delivery_modules
    elements = [Image(str(index)) for index in range(5)]
    calls = []
    secret = "https://cdn.example.test/paid?signature=offline-secret"

    def make_chain(items):
        if stage == "make_chain" and len(items) == 1:
            raise ValueError(secret)
        return list(items)

    async def sender(sid, chain):
        calls.append(list(chain))
        if len(calls) == 2 and stage == "send":
            raise RuntimeError(secret)
        return modules.delivery.DeliveryResult(
            not (len(calls) == 2 and stage == "file_elements"), 1, sent=4 if len(calls) == 1 else 0, total=len(chain),
        )

    def tally(result, expected):
        if stage == "tally" and expected == 1:
            raise TypeError(secret)
        return modules.media.delivery_tally(result, expected)

    def file_elements(items):
        if stage == "file_elements":
            raise ValueError(secret)
        return _forbidden_fallback(items)

    with caplog.at_level(logging.WARNING):
        report = await _media(modules, sender, elements, make_chain=make_chain, tally=tally, file_elements=file_elements)

    assert calls[0] == elements[:4]
    assert len(calls) == (1 if stage == "make_chain" else 2)
    assert not report.ok and report.partial and report.unknown is uncertain
    assert (report.sent, report.total, report.attempts) == (4, 5, expected_attempts)
    assert report.error
    assert secret not in json.dumps(vars(report)) and secret not in caplog.text


@pytest.mark.asyncio
async def test_later_construction_fault_preserves_prior_unknown(delivery_modules):
    modules = delivery_modules
    calls = []

    async def sender(sid, chain):
        calls.append(list(chain))
        return modules.delivery.DeliveryResult(False, 1, sent=2, total=4, unknown=True)

    def make_chain(items):
        if len(items) == 1:
            raise ValueError("第五张构造失败")
        return list(items)

    report = await _media(modules, sender, [Image(str(i)) for i in range(5)], make_chain=make_chain)

    assert len(calls) == 1
    assert not report.ok and report.partial and report.unknown
    assert (report.sent, report.total, report.attempts) == (2, 5, 1)


@pytest.mark.asyncio
async def test_pre_send_fault_is_clear_failure_not_unknown(delivery_modules):
    calls = []

    async def sender(sid, chain):
        calls.append(chain)
        return True

    def make_chain(items):
        raise ValueError("构造之前未调用外部发送")

    report = await _media(delivery_modules, sender, [Image("local")], make_chain=make_chain)

    assert calls == []
    assert not report.ok and not report.unknown and not report.partial
    assert (report.sent, report.total, report.attempts) == (0, 1, 0)


@pytest.mark.asyncio
async def test_cancellation_still_propagates_without_an_alternate(delivery_modules):
    calls = []

    async def sender(sid, chain):
        calls.append(chain)
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await _media(delivery_modules, sender, [Video("local")], video_url="https://cdn.example.test/paid")
    assert len(calls) == 1


def _notification_plugin(modules):
    """抽取真实入口方法，依赖名只替换为无网络 SDK 构造替身。"""
    source = ast.parse((modules.root / "main.py").read_text(encoding="utf-8"))
    plugin = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "AIImagePlugin")
    names = {"_publish_notification", "_publish_outcome", "_notify_failure", "_notify_task_finished", "_record_delivery"}
    methods = [
        node for node in plugin.body
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)) and node.name in names
    ]
    assert {node.name for node in methods} == names
    namespace = {
        "kira_runtime": modules.runtime, "logger": logging.getLogger(__name__), "time": time, "json": json,
        "DeliveryResult": modules.delivery.DeliveryResult,
        "_NOTIFY_MARKER": "offline_notify", "_ERROR_MARKER": "offline_error",
        "_NOTIFICATION_TRIGGER": "[AIIMG_TASK_NOTIFICATION]",
        "_facts_text": lambda facts: json.dumps(facts, ensure_ascii=False),
    }
    for name in ("Text", "Image", "Video", "Group", "User", "Session", "KiraMessageEvent", "KiraIMMessage", "MessageChain"):
        namespace[name] = getattr(modules.runtime, name)
    unit = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *methods], type_ignores=[])
    exec(compile(ast.fix_missing_locations(unit), str(modules.root / "main.py"), "exec"), namespace)
    instance = types.SimpleNamespace(_ready=True, _prompts=lambda *args: "", _error_kind=lambda error: "内部错误")
    for name in names:
        setattr(instance, name, types.MethodType(namespace[name], instance))
    return instance


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["failed", "cancelled"])
async def test_metadata_failure_reaches_real_main_text_fallback_once(delivery_modules, status):
    modules = delivery_modules
    metadata_calls, events, messages = [], [], []

    async def metadata():
        metadata_calls.append(1)
        raise RuntimeError("离线能力元信息故障")

    adapter = types.SimpleNamespace(
        info=types.SimpleNamespace(name="offline"), config={},
        get_capability=lambda capability: types.SimpleNamespace(get_message_metadata=metadata),
    )
    plugin = _notification_plugin(modules)

    async def publish(event):
        events.append(event)

    async def safe_send(sid, chain):
        messages.append((sid, chain))
        return True

    plugin.ctx = types.SimpleNamespace(
        adapter_mgr=types.SimpleNamespace(get_adapter=lambda name: adapter),
        event_bus=types.SimpleNamespace(publish=publish),
    )
    plugin._safe_send = safe_send
    record = types.SimpleNamespace(
        task_id="offline-task", sid="s1", kind="generate_image", status=status, provider="", size="", error="",
        extra={"adapter": "offline", "session_type": "dm", "session_id": "session"},
    )

    await plugin._notify_task_finished(record)

    assert metadata_calls == [1] and events == []
    assert len(messages) == 1 and messages[0][0] == "s1"
    text = messages[0][1].args[0][0]
    assert type(text).__name__ == "Text"
    facts = json.loads(text.args[0])
    expected = {"status": status, "task_id": "offline-task"}
    if status == "cancelled":
        # 原取消兜底保留任务类型；失败兜底只带状态和任务号。
        expected["kind"] = "generate_image"
    assert facts == expected


@pytest.mark.asyncio
async def test_explicit_empty_capability_is_not_replaced_with_media_defaults(delivery_modules):
    calls = []

    async def metadata():
        calls.append(1)
        return types.SimpleNamespace(supported_elements=[])

    adapter = types.SimpleNamespace(get_capability=lambda capability: types.SimpleNamespace(get_message_metadata=metadata))
    assert await delivery_modules.runtime.supported_message_elements(adapter) == []
    assert calls == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["raise", "truthy_unknown"])
async def test_main_media_unknown_preserves_total_and_never_confirms_ack(delivery_modules, mode, caplog):
    """真实完成回调和登记方法必须尊重未知，即使报告本身为真值。"""
    modules = delivery_modules
    plugin = _notification_plugin(modules)
    sends, reports, states, notifications, acknowledgements = [], [], [], [], []
    secret = "https://cdn.example.test/paid?signature=offline-main-secret"
    record = types.SimpleNamespace(
        task_id="offline-task", sid="s1", kind="generate_image", status="succeeded",
        provider="", size="", error="", prompt="", final_prompt="", extra={},
        result=json.dumps({"media": ["offline-" + str(i) + ".png" for i in range(5)]}),
    )
    plugin._store = types.SimpleNamespace(set_delivery=lambda *args: states.append(args))
    real_record_delivery = plugin._record_delivery

    def record_delivery(item, report):
        reports.append(report)
        real_record_delivery(item, report)

    async def send_media(sid, elements, **kwargs):
        sends.append((sid, len(elements), kwargs))
        if mode == "raise":
            raise RuntimeError(secret)
        return modules.delivery.DeliveryResult(True, 1, sent=5, total=5, unknown=True)

    async def publish_notification(item, elements, template, facts, **kwargs):
        notifications.append(dict(facts))
        return True

    plugin._record_delivery = record_delivery
    plugin._send_media = send_media
    plugin._publish_notification = publish_notification
    plugin._mark_ack_delivered = lambda task_id: acknowledgements.append(task_id)

    with caplog.at_level(logging.WARNING):
        await plugin._notify_task_finished(record)

    assert len(sends) == 1 and sends[0][:2] == ("s1", 5)
    assert sends[0][2] == {"video_url": "", "task_id": "offline-task"}
    assert len(reports) == 1
    report = reports[0]
    assert report.unknown is True and report.total == 5
    assert report.sent == (0 if mode == "raise" else 5)
    assert report.error == ("RuntimeError" if mode == "raise" else "")
    assert states == [("offline-task", "unknown", 0 if mode == "raise" else 1)]
    assert acknowledgements == []
    assert len(notifications) == 1 and notifications[0]["delivery"] == "unknown"
    assert secret not in json.dumps(vars(report)) and secret not in caplog.text
