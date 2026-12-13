"""通知轮的工具快照：只处理请求边界，不保存会话正文或外来执行上下文。"""
from __future__ import annotations

import weakref
from collections import OrderedDict
from collections.abc import Callable
from copy import copy, deepcopy
from dataclasses import dataclass
from typing import Any


def _session_id(event: Any) -> str:
    value = getattr(event, "sid", None)
    if value is None:
        value = getattr(getattr(event, "session", None), "sid", None)
    return str(value) if value is not None else ""


def _reference(value: Any) -> Callable[[], Any]:
    try:
        return weakref.ref(value)
    except TypeError:
        # 少量旧包装器不能弱引用；仍受待响应缓存的数量上限约束。
        return lambda: value


def _schema(definition: dict[str, Any]) -> dict[str, Any]:
    value = definition.get("function", definition)
    return value if isinstance(value, dict) else {}


def _with_schema(tool: Any, definition: dict[str, Any]) -> Any:
    result = copy(tool)
    schema = deepcopy(_schema(definition))
    for field in ("description", "parameters", "strict"):
        if field in schema:
            setattr(result, field, deepcopy(schema[field]))
    # BaseTool 的类方法不读取实例字段；只在副本固定输出，不改全局类。
    result.get_schema = lambda: deepcopy(schema)
    return result


@dataclass(frozen=True)
class _Pending:
    event: Callable[[], Any]
    request: Callable[[], Any]
    sid: str
    sequence: int


@dataclass(frozen=True)
class _Entry:
    name: str
    definition: dict[str, Any]
    owned_tool: Any | None


@dataclass(frozen=True)
class _Snapshot:
    owner_id: int
    sequence: int
    entries: tuple[_Entry, ...]


class NotificationToolSnapshots:
    """普通轮记录最终声明，通知轮复用；实例之间和会话之间互不借用。"""

    def __init__(
        self, limit: int = 32, get_sid: Callable[[Any], str] = _session_id,
    ) -> None:
        if limit < 1:
            raise ValueError("工具快照缓存上限必须大于零")
        self._limit = limit
        self._get_sid = get_sid
        self._sequence = 0
        self._pending: OrderedDict[int, _Pending] = OrderedDict()
        self._snapshots: OrderedDict[str, _Snapshot] = OrderedDict()

    def track_request(self, event: Any, request: Any) -> bool:
        sid = self._get_sid(event)
        if not sid:
            return False
        self._sequence += 1
        key = id(event)
        self._pending[key] = _Pending(
            _reference(event), _reference(request), sid, self._sequence,
        )
        self._pending.move_to_end(key)
        while len(self._pending) > self._limit:
            self._pending.popitem(last=False)
        return True

    def discard_request(self, event: Any) -> None:
        self._pending.pop(id(event), None)

    def capture_final(self, event: Any, owner: Any) -> bool:
        pending = self._pending.pop(id(event), None)
        if pending is None or pending.event() is not event:
            return False
        request = pending.request()
        tools = getattr(getattr(request, "tool_set", None), "tools", None)
        definitions = getattr(request, "tools", None)
        if not isinstance(tools, list) or not isinstance(definitions, list):
            return False
        names = [getattr(tool, "name", "") for tool in tools]
        declared = [
            _schema(item).get("name", "") if isinstance(item, dict) else ""
            for item in definitions
        ]
        # 不能把 LOW 阶段的旧声明和后续工具对象拼成一个伪快照。
        if names != declared or any(not name for name in names) or len(set(names)) != len(names):
            return False
        previous = self._snapshots.get(pending.sid)
        if previous is not None and previous.sequence > pending.sequence:
            return False
        entries = []
        try:
            for tool, definition in zip(tools, definitions, strict=True):
                frozen = deepcopy(definition)
                owned = owner is not None and getattr(getattr(tool, "_func", None), "__self__", None) is owner
                entries.append(_Entry(
                    tool.name, frozen, _with_schema(tool, frozen) if owned else None,
                ))
        except (AttributeError, TypeError, ValueError):
            return False
        self._snapshots[pending.sid] = _Snapshot(id(owner), pending.sequence, tuple(entries))
        self._snapshots.move_to_end(pending.sid)
        while len(self._snapshots) > self._limit:
            self._snapshots.popitem(last=False)
        return True

    def restore(self, event: Any, request: Any, owner: Any) -> bool:
        sid = self._get_sid(event)
        snapshot = self._snapshots.get(sid) if sid else None
        tools = getattr(getattr(request, "tool_set", None), "tools", None)
        if snapshot is None or snapshot.owner_id != id(owner) or not isinstance(tools, list):
            return False
        current = {getattr(tool, "name", ""): tool for tool in tools}
        recorded_names = {entry.name for entry in snapshot.entries}
        restored = []
        try:
            for entry in snapshot.entries:
                # 自有工具保留已投影实现；外来工具只借声明，不借旧执行上下文。
                tool = entry.owned_tool if entry.owned_tool is not None else current.get(entry.name)
                if tool is not None:
                    restored.append(_with_schema(tool, entry.definition))
        except (AttributeError, TypeError, ValueError):
            return False
        # 宿主本轮尚未注入的工具不硬塞；后续钩子仍按正常流程注入。
        restored.extend(
            tool for tool in tools
            if getattr(tool, "name", "") not in recorded_names
            and getattr(getattr(tool, "_func", None), "__self__", None) is not owner
        )
        request.tool_set.tools = restored
        self._snapshots.move_to_end(sid)
        return True

    def clear(self) -> None:
        self._pending.clear()
        self._snapshots.clear()
        self._sequence = 0
