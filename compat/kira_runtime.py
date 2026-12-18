"""Kira SDK 的薄兼容边界；只做一次调用和必要的数据形状转换。

入口负责注册、生命周期、数据目录、安全校验以及业务重试策略。
这里仅接收窄 getter 和构造函数，不保存完整插件或 PluginContext。
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from collections.abc import Callable, Mapping
from copy import copy, deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.plugin import BasePlugin, PageMenu, PluginPage, Priority, logger, on, register
from core.chat import (
    Group,
    KiraIMMessage,
    KiraMessageBatchEvent,
    KiraMessageEvent,
    MessageChain,
    Session,
    User,
)
from core.chat.message_elements import File, Image, Sticker, Text, Video
from core.prompt_manager import Prompt
from core.provider import LLMRequest

from ..core.ports import Constructor, Getter, HistoryRecordPort

try:
    # Kira 的 Web 路由按实际类型注入请求；没有 Web 依赖时插件仍能离线加载。
    from starlette.requests import Request as WebRequest
except ModuleNotFoundError as exc:
    if exc.name != "starlette":
        raise
    WebRequest = Any


def conditional_json_response(payload: dict, request: WebRequest):
    """用实际 JSON 字节校验请求缓存，不保存额外的内容副本。"""
    from fastapi.responses import JSONResponse, Response

    response = JSONResponse(payload)
    tag = f'"{hashlib.sha256(response.body).hexdigest()}"'
    # 中间层可能压缩响应；同一 JSON 内容使用弱 ETag，不宣称不同编码的字节相等。
    headers = {"ETag": "W/" + tag, "Cache-Control": "private, no-cache"}
    conditions = ",".join(request.headers.getlist("if-none-match")).strip()
    if conditions == "*" or any(part.strip().removeprefix("W/") == tag for part in conditions.split(",")):
        return Response(status_code=304, headers=headers)
    response.headers.update(headers)
    return response


def project_owned_tools(
    tool_set: Any, owner: Any, hidden: set[str],
    project: Callable[[str, dict], tuple[str, dict] | None],
) -> set[str]:
    """Kira 的工具列表按轮复制，但旧式工具包装器仍与注册表共享。"""
    tools = getattr(tool_set, "tools", None)
    if not isinstance(tools, list):
        return set()
    selected = []
    names = set()
    for tool in tools:
        name = getattr(tool, "name", "")
        if getattr(getattr(tool, "_func", None), "__self__", None) is owner:
            if name in hidden:
                continue
            names.add(name)
            parameters = getattr(tool, "_aiimg_full_parameters", getattr(tool, "parameters", None))
            if isinstance(parameters, dict):
                schema = project(name, parameters)
                if schema is not None:
                    tool = copy(tool)
                    tool._aiimg_full_parameters = parameters
                    tool.description, tool.parameters = schema
        selected.append(tool)
    tool_set.tools = selected
    return names


def drop_foreign_tools(tool_set: Any, owner: Any, names: set[str]) -> set[str]:
    """摘掉别的插件注册的同名工具，免得模型把请求交给它们的同名实现。"""
    tools = getattr(tool_set, "tools", None)
    if not isinstance(tools, list):
        return set()
    removed = set()
    kept = []
    for tool in tools:
        name = getattr(tool, "name", "")
        if name in names and getattr(getattr(tool, "_func", None), "__self__", None) is not owner:
            removed.add(name)
            continue
        kept.append(tool)
    if removed:
        tool_set.tools = kept
    return removed


def registered_tools(ctx: Any, owner: Any, names: set[str]) -> dict[str, Any]:
    """从宿主注册表里取本插件注册的工具；请求副本可能已被同名工具覆盖。"""
    manager = getattr(ctx, "tool_mgr", None)
    tools = getattr(getattr(manager, "tool_set", None), "tools", None)
    if not isinstance(tools, list):
        return {}
    found: dict[str, Any] = {}
    for tool in tools:
        name = getattr(tool, "name", "")
        if name in names and getattr(getattr(tool, "_func", None), "__self__", None) is owner:
            found[name] = tool
    return found


def restore_owned_tools(tool_set: Any, ctx: Any, owner: Any, names: set[str]) -> set[str]:
    """把被别的插件同名工具顶掉的本插件入口换回来。

    宿主内置插件在 SYS_HIGH 阶段用同名工具覆盖插件实现；此时只摘掉别人的同名
    工具会让模型连本插件的入口一起看不到，所以要再用注册表里的实现补齐。
    """
    tools = getattr(tool_set, "tools", None)
    if not isinstance(tools, list) or not names:
        return set()
    present = {
        getattr(tool, "name", "") for tool in tools
        if getattr(getattr(tool, "_func", None), "__self__", None) is owner
    }
    missing = {name for name in names if name not in present}
    if not missing:
        return set()
    available = registered_tools(ctx, owner, missing)
    add = getattr(tool_set, "add", None)
    restored = set()
    for name, tool in available.items():
        if callable(add):
            add(tool)
        elif isinstance(getattr(tool_set, "tools", None), list):
            tool_set.tools = [
                item for item in tool_set.tools if getattr(item, "name", "") != name
            ] + [tool]
        restored.add(name)
    return restored


def sync_request_tools(req: LLMRequest) -> None:
    """把本轮实际下发的工具列表写回请求。

    宿主只在构造 LLMRequest 时按 tool_set 拍一次快照，之后改 tool_set 不影响
    真正发给上游的 request.tools，所以要显式同步一次。
    """
    tool_set = getattr(req, "tool_set", None)
    to_list = getattr(tool_set, "to_list", None)
    if not callable(to_list):
        return
    try:
        tools = to_list() or []
    except Exception as exc:
        logger.warning("[aiimg] 同步工具列表失败（%s），沿用宿主快照", type(exc).__name__)
        return
    req.tools = list(tools)
    if not req.tools:
        req.tool_choice = "none"
    elif not getattr(req, "tool_choice", None):
        req.tool_choice = "auto"


def _method(getter: Getter, name: str) -> Callable[..., Any] | None:
    """每次重新取得当前对象和方法，允许热重建与运行中替换。"""
    method = getattr(getter(), name, None)
    return method if callable(method) else None


@dataclass(frozen=True)
class KiraMessageSender:
    get_sender: Callable[[], Callable[..., Any] | None]

    async def __call__(
        self, session: object, chain: object, *args: Any, **kwargs: Any
    ) -> Any:
        sender = self.get_sender()
        if not callable(sender):
            raise RuntimeError("消息发送接口不可用")
        return await sender(session, chain, *args, **kwargs)


@dataclass(frozen=True)
class KiraHistory:
    get_history: Getter

    async def get_message(
        self,
        internal_message_id: str | None = None,
        *,
        session_id: str | None = None,
        platform_message_id: str | int | None = None,
        self_id: str | None = None,
        direction: str | None = None,
    ) -> HistoryRecordPort | None:
        lookup = _method(self.get_history, "get_message")
        if lookup is None:
            return None
        filters = {
            name: value
            for name, value in (
                ("session_id", session_id),
                ("platform_message_id", platform_message_id),
                ("self_id", self_id),
                ("direction", direction),
            )
            if value is not None
        }
        if internal_message_id is None:
            return await lookup(**filters)
        return await lookup(internal_message_id, **filters)

    async def get_linked_memory(self, record: HistoryRecordPort) -> dict[str, Any] | None:
        lookup = _method(self.get_history, "get_linked_memory")
        return await lookup(record) if lookup is not None else None


@dataclass(frozen=True)
class KiraPersona:
    get_persona_manager: Getter

    async def reference_image(self) -> Path | None:
        lookup = _method(self.get_persona_manager, "get_reference_image")
        if lookup is None:
            return None
        value = await lookup()
        return Path(str(value)) if value else None


@dataclass(frozen=True)
class KiraMedia:
    get_description_cache: Getter
    make_image: Constructor

    async def to_path(self, element: object) -> Path | None:
        to_path = getattr(element, "to_path", None)
        if not callable(to_path):
            return None
        value = await to_path()
        return Path(str(value)) if value else None

    async def cached_description(self, path: Path) -> str | None:
        lookup = _method(self.get_description_cache, "get")
        if lookup is None:
            return None
        image = self.make_image(image=str(path))
        hash_image = getattr(image, "hash_image", None)
        if not callable(hash_image):
            return None
        digest = await hash_image()
        return await lookup(digest)


@dataclass(frozen=True)
class KiraTextLLM:
    get_client: Getter
    make_request: Constructor

    async def complete(self, messages: list[dict[str, Any]]) -> str | None:
        client = self.get_client()
        if client is None:
            return None
        chat = getattr(client, "chat", None)
        if not callable(chat):
            raise RuntimeError("当前语言模型没有聊天接口")
        request = self.make_request(messages=messages)
        response = await chat(request)
        return str(getattr(response, "text_response", "") or "")


@dataclass(frozen=True)
class KiraSessions:
    get_session_manager: Getter
    get_capabilities_reader: Callable[[], Callable[..., Any] | None]

    async def flatten_content(self, sid: str) -> list[dict[str, Any]]:
        lookup = _method(self.get_session_manager, "get_session")
        if lookup is None:
            return []
        session = await lookup(sid)
        flatten = getattr(session, "flatten_content", None)
        if not callable(flatten):
            return []
        content = flatten()
        if inspect.isawaitable(content):
            # 不把同步约定误改为异步；关闭误造的协程，避免资源告警。
            close = getattr(content, "close", None)
            if callable(close):
                close()
            raise TypeError("会话 flatten_content 必须是同步方法")
        return content

    async def get_capabilities(self, sid: str) -> dict[str, Any]:
        reader = self.get_capabilities_reader()
        return await reader(sid) if callable(reader) else {}

    async def update_capabilities(
        self, sid: str, capabilities: dict[str, Any] | None
    ) -> None:
        update = _method(self.get_session_manager, "update_session_capabilities")
        if update is None:
            raise RuntimeError("会话能力写入接口不可用")
        await update(sid, capabilities)


def _host_plugin_config_dir() -> Path | None:
    """宿主插件配置目录；插件以独立包运行时拿不到，返回 None 让调用方回退。"""
    try:
        from core.plugin import manager as host_manager
    except Exception:
        return None
    folder = getattr(host_manager, "PLUGIN_CONFIG_DIR", None)
    if folder is None:
        return None
    try:
        return Path(folder)
    except TypeError:
        return None


@dataclass(frozen=True)
class KiraPluginConfig:
    get_plugin_manager: Getter
    plugin_id: str

    def get_config(self) -> dict[str, Any] | None:
        lookup = _method(self.get_plugin_manager, "get_plugin_config")
        return lookup(self.plugin_id) if lookup is not None else None

    def save_without_reload(self, config: dict[str, Any]) -> bool:
        """原地保存插件配置，避免宿主 init_plugin 热重建打断在跑的任务。

        宿主 update_plugin_config 保存后必定重建实例，旧实例 terminate 会停掉队列；
        这里按宿主相同的目录、文件名与缩进写盘，再同步宿主内存里的配置字典。
        宿主结构不可识别或写盘失败时返回 False，调用方回退到原来的保存路径。
        """
        if not isinstance(config, dict):
            return False
        manager = self.get_plugin_manager()
        if manager is None:
            return False
        configs = getattr(manager, "plugin_configs", None)
        if not isinstance(configs, dict):
            return False
        folder = _host_plugin_config_dir()
        if folder is None:
            return False
        payload = deepcopy(config)
        path = folder / f"{self.plugin_id}.json"
        temp = path.with_name(path.name + ".tmp")
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with temp.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=4, ensure_ascii=False)
            os.replace(temp, path)
        except (OSError, TypeError, ValueError) as exc:
            logger.warning("[aiimg] 原地保存配置失败，改走宿主保存：%s", exc)
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
            return False
        configs[str(self.plugin_id)] = payload
        return True

    async def update_config(self, config: dict[str, Any]) -> Any:
        update = _method(self.get_plugin_manager, "update_plugin_config")
        if update is None:
            raise RuntimeError("插件配置写入接口不可用")
        return await update(self.plugin_id, config)

    def current_plugin(self) -> object | None:
        """仅供入口处理热重建；保存完成后才重新取得当前实例 getter。"""
        lookup = _method(self.get_plugin_manager, "get_plugin_inst")
        return lookup(self.plugin_id) if lookup is not None else None


async def supported_message_elements(adapter: object) -> list[str]:
    """只读现行消息能力；接口缺失明确失败，空能力不补默认或触发投递。"""
    get_capability = getattr(adapter, "get_capability", None)
    if not callable(get_capability):
        raise RuntimeError("适配器消息能力接口不可用")
    # 延迟取得能力类型；纯端口导入不要求加载适配器服务。
    from core.adapter import IMCapability

    try:
        capability = get_capability(IMCapability)
    except ValueError:
        return []
    reader = getattr(capability, "get_message_metadata", None)
    if not callable(reader):
        return []
    metadata = await reader()
    return list(getattr(metadata, "supported_elements", []))


_MISSING = object()


def session_peer_id(session: Any) -> str:
    """Read a Session identity without triggering the deprecated alias."""
    value = getattr(session, "peer_id", _MISSING)
    if value is _MISSING:
        value = getattr(session, "session_id", "")
    return str(value or "")


def build_session(*, adapter_name: str, session_type: str, peer_id: str) -> Any:
    """Construct a Session with the identity keyword supported by the host."""
    parameters = inspect.signature(Session).parameters
    identity_field = "peer_id" if "peer_id" in parameters else "session_id"
    return Session(
        adapter_name=adapter_name,
        session_type=session_type,
        **{identity_field: peer_id},
    )


def current_user_text(event: Any, *, ignored_extra_keys: tuple[str, ...] = ()) -> str:
    """仅读当前最后一条原始 Text；不读引用、通知、历史或工具提示词。"""
    messages = list(getattr(event, "messages", None) or [])
    if not messages:
        return ""
    message = messages[-1]
    if getattr(message, "is_notice", False):
        return ""
    for value in (getattr(message, "extra", None), getattr(event, "extra", None)):
        if isinstance(value, Mapping) and any(key in value for key in ignored_extra_keys):
            return ""
    return chr(10).join(
        str(element.text) for element in getattr(message, "chain", None) or []
        if isinstance(element, Text) and str(getattr(element, "text", "") or "").strip()
    ).strip()


def file_elements(chain: list[Any]) -> list[Any]:
    """用现行 File 构造本地附件；构造失败时不伪造发送结果。"""
    out: list[Any] = []
    for element in chain:
        path = str(getattr(element, "file", "") or "")
        if not path:
            continue
        try:
            out.append(File(file=path))
        except Exception:
            return []
    return out


__all__ = [
    "BasePlugin",
    "PageMenu",
    "PluginPage",
    "Priority",
    "logger",
    "on",
    "register",
    "Group",
    "KiraIMMessage",
    "KiraMessageBatchEvent",
    "KiraMessageEvent",
    "MessageChain",
    "Session",
    "User",
    "File",
    "Image",
    "Sticker",
    "Text",
    "Video",
    "Prompt",
    "LLMRequest",
    "KiraMessageSender",
    "KiraHistory",
    "KiraPersona",
    "KiraMedia",
    "KiraTextLLM",
    "KiraSessions",
    "KiraPluginConfig",
    "supported_message_elements",
    "session_peer_id",
    "build_session",
    "file_elements",
    "current_user_text",
]
