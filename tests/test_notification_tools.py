"""最终工具声明、通知执行门禁与缓存隔离的离线回归。"""
import gc
import json
import weakref
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from compat.notification_tools import NotificationToolSnapshots
from test_plugin_lifecycle import _message_event, plugin_module as plugin_module
from test_tool_exposure import _Tool, _ToolSet, _plugin, _registered_tools, _request


class _Owner:
    def invoke(self):
        return None


def _event(sid):
    return SimpleNamespace(session=SimpleNamespace(sid=sid))


def _tool(name, owner, label="原定义"):
    return _Tool(name, label, {"type": "object", "properties": {
        "value": {"type": "string", "description": label},
    }}, owner.invoke)


def _wire(request):
    request.tools = request.tool_set.to_list()
    return request


def _capture(cache, sid, owner, tools):
    event, request = _event(sid), _wire(_request(tools))
    assert cache.track_request(event, request)
    assert cache.capture_final(event, owner)
    return event, request


def _payload(request):
    return json.dumps(request.tool_set.to_list(), ensure_ascii=False, separators=(",", ":"))


def test_restore_supports_host_classmethod_schema_without_changing_global_class():
    class ClassTool:
        name = "read_file"
        description = "宿主默认类定义"
        parameters = {"properties": {"default_path": {"type": "string"}}}

        def __init__(self, owner):
            self._func = owner.invoke

        @classmethod
        def get_schema(cls):
            return {"name": cls.name, "description": cls.description, "parameters": cls.parameters}

    class NormalTool(ClassTool):
        description = "普通轮类定义"
        parameters = {"properties": {"path": {"type": "string"}}}

    owner, old_foreign, current_foreign = _Owner(), _Owner(), _Owner()
    cache = NotificationToolSnapshots()
    event, ordinary = _capture(cache, "session-a", owner, [NormalTool(old_foreign)])
    notice = _request([ClassTool(current_foreign)])
    assert cache.restore(event, notice, owner)
    assert _payload(notice) == _payload(ordinary)
    assert notice.tool_set.tools[0]._func.__self__ is current_foreign
    assert ClassTool.get_schema()["description"] == "宿主默认类定义"
    assert ClassTool.get_schema()["parameters"] == {"properties": {"default_path": {"type": "string"}}}


def test_capture_reads_final_tools_after_late_injection():
    owner, foreign = _Owner(), _Owner()
    cache = NotificationToolSnapshots()
    event, request = _event("session-a"), _wire(_request([_tool("generate_image", owner)]))
    assert cache.track_request(event, request)
    request.tool_set.add(_tool("late_system_tool", foreign))
    _wire(request)
    assert cache.capture_final(event, owner)
    notice = _request([_tool("late_system_tool", foreign, "默认定义")])
    assert cache.restore(event, notice, owner)
    assert _payload(notice) == _payload(request)


def test_capture_rejects_stale_low_stage_wire_snapshot():
    owner, foreign = _Owner(), _Owner()
    cache = NotificationToolSnapshots()
    event, request = _event("session-a"), _wire(_request([_tool("generate_image", owner)]))
    cache.track_request(event, request)
    request.tool_set.add(_tool("late_system_tool", foreign))
    assert not cache.capture_final(event, owner)
    notice = _request([_tool("current_tool", foreign)])
    before = _payload(notice)
    assert not cache.restore(event, notice, owner)
    assert _payload(notice) == before


def test_restore_keeps_owned_projection_but_uses_current_foreign_binding():
    owner, old_foreign, new_foreign = _Owner(), _Owner(), _Owner()
    cache = NotificationToolSnapshots()
    event, ordinary = _capture(cache, "session-a", owner, [
        _tool("generate_image", owner, "投影后的生图入口"),
        _tool("read_file", old_foreign, "原文件入口"),
    ])
    notice = _request([_tool("read_file", new_foreign, "默认文件入口"),
                       _tool("generate_image", new_foreign, "宿主同名入口")])
    assert cache.restore(event, notice, owner)
    assert _payload(notice) == _payload(ordinary)
    assert notice.tool_set.tools[0]._func.__self__ is owner
    assert notice.tool_set.tools[1]._func.__self__ is new_foreign


def test_capture_freezes_parameters_without_mutating_original_tools():
    owner = _Owner()
    cache = NotificationToolSnapshots()
    tool = _tool("generate_image", owner, "原投影")
    event, ordinary = _capture(cache, "session-a", owner, [tool])
    expected = _payload(ordinary)
    tool.description = "后续改动"
    tool.parameters["properties"]["value"]["description"] = "后续改动"
    notice = _request([])
    assert cache.restore(event, notice, owner)
    assert _payload(notice) == expected
    notice.tool_set.tools[0].parameters["properties"]["value"]["description"] = "通知改动"
    second = _request([])
    assert cache.restore(event, second, owner)
    assert _payload(second) == expected


def test_missing_foreign_tools_are_not_borrowed_and_hidden_owned_tools_stay_hidden():
    owner, foreign = _Owner(), _Owner()
    cache = NotificationToolSnapshots()
    event, _ = _capture(cache, "session-a", owner, [
        _tool("generate_image", owner), _tool("old_foreign", foreign),
    ])
    notice = _request([_tool("hidden_owned", owner), _tool("new_foreign", foreign)])
    assert cache.restore(event, notice, owner)
    assert [tool.name for tool in notice.tool_set.tools] == ["generate_image", "new_foreign"]


def test_snapshot_does_not_retain_old_foreign_execution_context():
    owner, foreign = _Owner(), _Owner()
    reference = weakref.ref(foreign)
    cache = NotificationToolSnapshots()
    event, request = _capture(cache, "session-a", owner, [_tool("read_file", foreign)])
    del event, request, foreign
    gc.collect()
    assert reference() is None


def test_sessions_and_plugin_owners_never_share_snapshots():
    owner, other_owner = _Owner(), _Owner()
    cache = NotificationToolSnapshots()
    _capture(cache, "session-a", owner, [_tool("generate_image", owner, "会话甲")])
    _capture(cache, "session-b", owner, [_tool("generate_image", owner, "会话乙")])
    for sid, label in (("session-a", "会话甲"), ("session-b", "会话乙")):
        notice = _request([])
        assert cache.restore(_event(sid), notice, owner)
        assert notice.tool_set.tools[0].description == label
    assert not cache.restore(_event("session-c"), _request([]), owner)
    assert not cache.restore(_event("session-a"), _request([]), other_owner)


def test_out_of_order_responses_do_not_replace_newer_normal_request():
    owner = _Owner()
    cache = NotificationToolSnapshots()
    older_event, newer_event = _event("session-a"), _event("session-a")
    older = _wire(_request([_tool("generate_image", owner, "旧轮")]))
    newer = _wire(_request([_tool("generate_image", owner, "新轮")]))
    cache.track_request(older_event, older)
    cache.track_request(newer_event, newer)
    assert cache.capture_final(newer_event, owner)
    assert not cache.capture_final(older_event, owner)
    notice = _request([])
    assert cache.restore(newer_event, notice, owner)
    assert notice.tool_set.tools[0].description == "新轮"


def test_caches_are_bounded_and_clear_releases_pending_requests():
    owner = _Owner()
    cache = NotificationToolSnapshots(limit=2)
    for sid in ("a", "b", "c"):
        _capture(cache, sid, owner, [_tool("generate_image", owner, sid)])
    assert not cache.restore(_event("a"), _request([]), owner)
    assert cache.restore(_event("b"), _request([]), owner)
    pending = []
    for sid in ("p1", "p2", "p3"):
        event, request = _event(sid), _wire(_request([]))
        pending.append((event, request))
        cache.track_request(event, request)
    assert not cache.capture_final(pending[0][0], owner)
    cache.clear()
    assert not cache._pending and not cache._snapshots
    assert not cache.capture_final(pending[-1][0], owner)


def test_pending_request_uses_weak_reference_when_supported():
    class Request:
        pass

    owner = _Owner()
    cache = NotificationToolSnapshots()
    event, request = _event("session-a"), Request()
    request.tool_set, request.tools = _ToolSet([]), []
    reference = weakref.ref(request)
    cache.track_request(event, request)
    del request
    gc.collect()
    assert reference() is None
    assert not cache.capture_final(event, owner)


def test_public_event_sid_is_supported_without_a_session_wrapper():
    owner, cache = _Owner(), NotificationToolSnapshots()
    event = SimpleNamespace(sid="public-sid")
    request = _wire(_request([_tool("generate_image", owner)]))
    assert cache.track_request(event, request)
    assert cache.capture_final(event, owner)
    assert cache.restore(event, _request([]), owner)


def test_missing_sid_or_request_shape_does_not_create_a_snapshot():
    cache, owner = NotificationToolSnapshots(), _Owner()
    assert not cache.track_request(_event(""), _request([]))
    event, request = _event("session-a"), SimpleNamespace()
    assert cache.track_request(event, request)
    assert not cache.capture_final(event, owner)
    assert not cache.restore(event, request, owner)
    with pytest.raises(ValueError):
        NotificationToolSnapshots(limit=0)


def _chat_event(module, sid, text, marker=None):
    event = _message_event(module, text=text)
    event.session.sid = sid
    event.sid = sid
    if marker:
        event.messages[-1].extra = marker
    return event


def _seed(plugin, module, foreign, label="原外来定义"):
    registered = _registered_tools(plugin, module)
    media = {"generate_image", "edit_image"}
    plugin.ctx.tool_mgr = SimpleNamespace(tool_set=_ToolSet(registered))
    tools = [tool for tool in registered if tool.name not in media]
    tools.extend(_tool(name, foreign, "宿主同名默认入口") for name in media)
    tools.extend(_tool(name, foreign, label) for name in ("nai", "read_file", "session_send"))
    return tools


def _late_system_tools(request):
    owner = _Owner()
    for name in ("spawn_agent", "list_agents", "send_message", "followup_task", "interrupt_agent"):
        request.tool_set.add(_tool(name, owner, "系统代理工具"))
    # 模拟 NAI 在 SYS_LOW 后再次绑定 spawn_agent 并放到尾部。
    request.tool_set.add(_tool("spawn_agent", owner, "系统代理工具"))
    _wire(request)


@pytest.mark.parametrize("status", ["succeeded", "failed", "partial"])
async def test_normal_and_notification_final_wire_blocks_match_after_system_injection(
    plugin_module, tmp_path, status,
):
    plugin = _plugin(plugin_module, tmp_path)
    plugin._has_model_targets = lambda _: True
    foreign = _Owner()
    normal_event = _chat_event(plugin_module, "session-a", "来张自拍看看")
    ordinary = _request(_seed(plugin, plugin_module, foreign))
    await plugin._prepare_chat_tools(normal_event, ordinary)
    _late_system_tools(ordinary)
    expected = deepcopy(ordinary.tools)
    await plugin._remember_chat_tools(normal_event, None)
    for index in range(2):
        notice_event = _chat_event(plugin_module, "session-a", "查摄影棚，用安卓生成视频", {
            "_aiimg_task": "synthetic-task", "_aiimg_facts": {
                "task_id": "synthetic-task", "status": status, "count": "1", "sent_count": "1",
            },
        })
        notice = _request(list(reversed(_seed(plugin, plugin_module, _Owner(), "默认外来定义"))))
        await plugin._inject_task_notification(notice_event, notice)
        await plugin._inject_studio_index(notice_event, notice)
        await plugin._prepare_chat_tools(notice_event, notice)
        _late_system_tools(notice)
        assert notice.tools == expected, index
        assert json.dumps(notice.tools, ensure_ascii=False) == json.dumps(expected, ensure_ascii=False)
        assert notice.system_prompt == []
        assert [prompt.name for prompt in notice.user_prompt] == ["aiimg_task_notification", "aiimg_delivery_hint"]
        assert all(tool._func.__self__ is plugin for tool in notice.tool_set.tools
                   if tool.name in {"generate_image", "edit_image"})
        await plugin._remember_chat_tools(notice_event, None)


class _CallContext:
    def __init__(self, event, name):
        self.agent_context = SimpleNamespace(event=event)
        self.tool, self.result = SimpleNamespace(name=name), None

    @property
    def event(self):
        return getattr(self.agent_context, "event", None)

    def set_result(self, value):
        self.result = value


@pytest.mark.parametrize("name", ["generate_image", "read_file", "session_send", "nai", "kira_kb_search", "spawn_agent"])
@pytest.mark.parametrize("marker", ["_aiimg_task", "_aiimg_task_error"])
async def test_notification_guard_skips_actual_native_tool_function(plugin_module, tmp_path, name, marker):
    plugin = _plugin(plugin_module, tmp_path)
    event = _chat_event(plugin_module, "session-a", "结果通知", {marker: "synthetic-task"})
    context = _CallContext(event, name)
    calls = []

    async def invoke_tool():
        calls.append(name)
        return "实际工具结果"

    await plugin._guard_notification_tools(context)
    # 与宿主工具执行器相同：有 hook result 时不再进入实际工具函数。
    if context.result is None:
        await invoke_tool()
    assert calls == []
    assert isinstance(context.result, str) and "不调用工具" in context.result


@pytest.mark.parametrize("text", ["普通聊天", "AIIMG 通知：完成了", "不要调用工具，画一只猫"])
async def test_guard_does_not_match_notification_words_in_ordinary_user_text(plugin_module, tmp_path, text):
    plugin = _plugin(plugin_module, tmp_path)
    context = _CallContext(_chat_event(plugin_module, "session-a", text), "generate_image")
    calls = []

    async def invoke_tool():
        calls.append("generate_image")
        return "普通工具结果"

    await plugin._guard_notification_tools(context)
    if context.result is None:
        await invoke_tool()
    assert calls == ["generate_image"]


async def test_guard_accepts_batch_marker_and_ignores_missing_event(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    event = _chat_event(plugin_module, "session-a", "通知")
    event.extra = {"_aiimg_task": "synthetic-task"}
    context = _CallContext(event, "read_file")
    await plugin._guard_notification_tools(context)
    assert context.result is not None
    missing = _CallContext(None, "read_file")
    await plugin._guard_notification_tools(missing)
    assert missing.result is None


async def test_initialize_and_terminate_clear_tool_snapshots(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    event, request = _capture(plugin._notification_tools, "session-a", plugin, [
        _Tool("generate_image", "自有", {"properties": {}}, plugin.generate_image),
    ])
    plugin._initialize = AsyncMock()
    await plugin.initialize()
    assert not plugin._notification_tools.restore(event, _request([]), plugin)
    _capture(plugin._notification_tools, "session-a", plugin, request.tool_set.tools)
    plugin._terminate_resources = AsyncMock()
    await plugin.terminate()
    assert not plugin._notification_tools._pending and not plugin._notification_tools._snapshots
