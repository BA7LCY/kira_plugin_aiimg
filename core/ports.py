"""核心业务使用的窄端口，不依赖任何机器人框架或运行时实例。

兼容层负责把外部对象适配为这些接口；服务只接收实际需要的端口。
历史记录保留结构化字段，消息链与发送结果作为不透明值透传。
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Protocol


Getter = Callable[[], Any]
Constructor = Callable[..., Any]


class SendMessagePort(Protocol):
    """发送一次消息链；重试和未知投递保护由投递业务负责。"""

    async def __call__(
        self, session: object, chain: object, *args: Any, **kwargs: Any
    ) -> Any: ...


class HistoryRecordPort(Protocol):
    """引用恢复所需的历史记录字段，不要求具体框架类型。"""

    session_id: str
    platform_message_id: str | int | None
    self_id: str | None
    direction: str
    chain: Iterable[Any]
    llm_message_id: str | None


class HistoryPort(Protocol):
    """只读本地历史，不自行补查平台或其他会话。"""

    async def get_message(
        self,
        internal_message_id: str | None = None,
        *,
        session_id: str | None = None,
        platform_message_id: str | int | None = None,
        self_id: str | None = None,
        direction: str | None = None,
    ) -> HistoryRecordPort | None: ...

    async def get_linked_memory(self, record: HistoryRecordPort) -> dict[str, Any] | None: ...


class PersonaPort(Protocol):
    """读取当前人设的参考图路径，不管理人设或创建图片。"""

    async def reference_image(self) -> Path | None: ...


class MediaPort(Protocol):
    """通过媒体自身接口取路径，并读取已有图片描述缓存。"""

    async def to_path(self, element: object) -> Path | None: ...

    async def cached_description(self, path: Path) -> str | None: ...


class TextLLMPort(Protocol):
    """一次文本请求；没有可用模型时返回 None。"""

    async def complete(self, messages: list[dict[str, Any]]) -> str | None: ...


class SessionPort(Protocol):
    """返回会话内容和能力数据，不把完整会话实例交给业务。"""

    async def flatten_content(self, sid: str) -> list[dict[str, Any]]: ...

    async def get_capabilities(self, sid: str) -> dict[str, Any]: ...

    async def update_capabilities(
        self, sid: str, capabilities: dict[str, Any] | None
    ) -> None: ...


class PluginConfigPort(Protocol):
    """透明读写配置；凭据恢复、版本校验和热重建留在入口层。"""

    def get_config(self) -> dict[str, Any] | None: ...

    async def update_config(self, config: dict[str, Any]) -> Any: ...


__all__ = [
    "Getter",
    "Constructor",
    "SendMessagePort",
    "HistoryRecordPort",
    "HistoryPort",
    "PersonaPort",
    "MediaPort",
    "TextLLMPort",
    "SessionPort",
    "PluginConfigPort",
]
