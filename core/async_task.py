"""为排队生成图片的供应商提供通用的提交后轮询支持。

有些网关收到 ``POST /images/generations`` 后先返回任务 ID，图片要从另一接口
查询。不同服务的 ID 路径、轮询地址、状态名称和图片结果位置可能不同。

``TaskSpec`` 用候选字段路径、状态集合和轮询参数描述这些差异，默认值覆盖
常见的 OpenAI 兼容网关格式。供应商可通过 ``async_task`` 配置覆盖这些字段，
不必为每种响应结构单独写一套轮询流程。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .http import safe_error_detail
from .sizes import normalize_size_text  # noqa: F401  （为保持导入接口对称而保留）

DEFAULT_ID_PATHS: tuple[str, ...] = (
    "task_id",
    "taskId",
    "id",
    "data.task_id",
    "data.id",
    "data.0.task_id",
    "data.0.id",
    "result.task_id",
    "result.id",
)

DEFAULT_STATE_PATHS: tuple[str, ...] = (
    "status",
    "state",
    "task_status",
    "items.0.status",
    "items.0.state",
    "tasks.0.status",
    "tasks.0.state",
    "data.status",
    "data.state",
    "data.0.status",
    "data.0.state",
    "result.status",
    "result.state",
)

DEFAULT_RESULT_PATHS: tuple[str, ...] = (
    "items.0.results.0.url",
    "items.0.results.0.b64_json",
    "items.0.url",
    "items.0.b64_json",
    "tasks.0.results.0.url",
    "tasks.0.results.0.b64_json",
    "data.0.url",
    "data.0.b64_json",
    "data.url",
    "data.b64_json",
    "results.0.url",
    "results.0.b64_json",
    "images.0.url",
    "images.0.b64_json",
    "outputs.0.url",
    "output.url",
    "output.0.url",
    "url",
    "b64_json",
    "image_url",
)

SUCCESS_STATES = frozenset({"success", "succeeded", "completed", "complete", "done", "finished"})
FAILURE_STATES = frozenset({"failed", "failure", "error", "cancelled", "canceled", "rejected"})
PENDING_STATES = frozenset({"pending", "queued", "running", "processing", "in_progress", "submitted", "created"})


@dataclass(frozen=True)
class TaskSpec:
    """描述供应商排队图片任务的字段路径、状态集合和轮询参数。"""

    id_paths: tuple[str, ...] = DEFAULT_ID_PATHS
    id_prefixes: tuple[str, ...] = ()
    poll_url: str = ""
    state_paths: tuple[str, ...] = DEFAULT_STATE_PATHS
    result_paths: tuple[str, ...] = DEFAULT_RESULT_PATHS
    success_states: frozenset[str] = SUCCESS_STATES
    failure_states: frozenset[str] = FAILURE_STATES
    interval: float = 5.0
    timeout: float = 600.0
    max_poll_errors: int = 3
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def configured(self) -> bool:
        """是否保留了非空的手工任务配置。"""
        return bool(self.extra)


def _split_path(path: str) -> list[str]:
    """拆分点分隔路径，并忽略空路径段。"""
    return [part for part in str(path).split(".") if part]


def dig(payload: Any, path: str) -> Any:
    """沿点分隔路径读取字典键或列表下标；路径不存在时返回 None。"""
    current = payload
    for part in _split_path(path):
        if isinstance(current, dict):
            if part not in current:
                return None
            current = current[part]
        elif isinstance(current, list):
            try:
                index = int(part)
            except ValueError:
                return None
            if index < 0 or index >= len(current):
                return None
            current = current[index]
        else:
            return None
    return current


def first_value(payload: Any, paths: tuple[str, ...]) -> Any:
    """按路径顺序取首个不是 None、空字符串、空列表或空字典的值。"""
    for path in paths:
        value = dig(payload, path)
        if value not in (None, "", [], {}):
            return value
    return None


def as_text(value: Any) -> str:
    """转为去首尾空白的文本；None、字典和列表返回空字符串。"""
    if value is None or isinstance(value, (dict, list)):
        return ""
    return str(value).strip()


def detect_task_id(payload: Any, spec: TaskSpec) -> str:
    """按候选路径和可选前缀提取任务 ID；没有匹配时返回空字符串。"""
    value = first_value(payload, spec.id_paths)
    task_id = as_text(value)
    if not task_id:
        return ""
    if spec.id_prefixes and not task_id.startswith(tuple(spec.id_prefixes)):
        return ""
    return task_id


def build_poll_url(spec: TaskSpec, base_url: str, task_id: str) -> str:
    """填充轮询地址模板；未提供模板时使用默认的图片任务查询地址。"""
    template = str(spec.poll_url or "").strip()
    root = str(base_url or "").rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    if not template:
        return f"{root}/api/image-tasks?ids={task_id}"
    return (
        template.replace("{task_id}", task_id)
        .replace("{base_url}", str(base_url or "").rstrip("/"))
        .replace("{root}", root)
    )


def task_state(payload: Any, spec: TaskSpec) -> str:
    """先按配置路径读取小写状态，未找到时再递归搜索同名状态字段。"""
    value = first_value(payload, spec.state_paths)
    text = as_text(value).lower()
    if text:
        return text
    # 网关可能把任务包在 items、tasks、data 等容器里，因此再递归寻找
    # 首个与配置末级字段名匹配且非空的状态值。
    return _find_state(payload, spec.state_paths)


def _find_state(node: Any, state_paths: tuple[str, ...], depth: int = 0) -> str:
    """按路径的末级字段名递归找状态；递归深度超过 8 时停止。"""
    if depth > 8:
        return ""
    keys = {path.rsplit(".", 1)[-1].lower() for path in state_paths}
    if isinstance(node, dict):
        for key, value in node.items():
            if str(key).lower() in keys:
                text = as_text(value).lower()
                if text:
                    return text
        for value in node.values():
            found = _find_state(value, state_paths, depth + 1)
            if found:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _find_state(item, state_paths, depth + 1)
            if found:
                return found
    return ""


def task_result(payload: Any, spec: TaskSpec) -> dict:
    """提取完成任务的图片结果，保留供应商图片字段的内容。

    先尝试候选路径中的含图字典或 URL、data:image 字符串，再递归寻找
    首个含图字典。找不到图片时抛出错误，不把空结果当成成功。
    """
    for path in spec.result_paths:
        value = dig(payload, path)
        if isinstance(value, dict) and (
            value.get("url") or value.get("b64_json") or value.get("image_url")
        ):
            return value
        if isinstance(value, str) and value.startswith(("http://", "https://", "data:image/")):
            key = "b64_json" if value.startswith("data:image/") else "url"
            return {key: value}
    found = _find_image_holder(payload)
    if found is not None:
        return found
    raise RuntimeError("image task finished without an image")


def has_inline_image(payload: Any) -> bool:
    """响应中是否已存在带图片字段的字典，可用于判断是否需要轮询。"""
    return _find_image_holder(payload) is not None


def _find_image_holder(node: Any, depth: int = 0) -> dict | None:
    """递归找首个带非空图片字段的字典；递归深度超过 8 时停止。"""
    if depth > 8:
        return None
    if isinstance(node, dict):
        if node.get("url") or node.get("b64_json") or node.get("image_url"):
            return node
        for value in node.values():
            found = _find_image_holder(value, depth + 1)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _find_image_holder(item, depth + 1)
            if found is not None:
                return found
    return None


def spec_from_config(raw: Any, *, base_interval: float = 5.0, base_timeout: float = 600.0) -> TaskSpec:
    """从 ``async_task`` 配置构造任务描述，并保留原配置到 extra。

    未识别字段不参与解释。字段路径和状态集合可填单个非空字符串或列表；
    任务 ID 前缀仍须填列表。无效值按各字段的默认值和下限处理。
    """
    if not isinstance(raw, dict):
        return TaskSpec(interval=base_interval, timeout=base_timeout)

    def paths(key: str, fallback: tuple[str, ...]) -> tuple[str, ...]:
        """读取路径列表；单个非空字符串转成单元素元组。"""
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            return (value.strip(),)
        if isinstance(value, list):
            items = tuple(str(item).strip() for item in value if str(item).strip())
            return items or fallback
        return fallback

    def states(key: str, fallback: frozenset[str]) -> frozenset[str]:
        """读取小写状态集合；空值或类型不符时使用默认集合。"""
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            return frozenset({value.strip().lower()})
        if isinstance(value, list):
            items = frozenset(str(item).strip().lower() for item in value if str(item).strip())
            return items or fallback
        return fallback

    def number(key: str, fallback: float, minimum: float) -> float:
        """读取数值并施加下限；转换失败时使用默认值。"""
        try:
            return max(minimum, float(raw.get(key)))
        except (TypeError, ValueError):
            return fallback

    return TaskSpec(
        id_paths=paths("id_paths", DEFAULT_ID_PATHS),
        id_prefixes=tuple(
            str(item).strip()
            for item in (raw.get("id_prefixes") or [])
            if str(item).strip()
        )
        if isinstance(raw.get("id_prefixes"), list)
        else (),
        poll_url=str(raw.get("poll_url") or "").strip(),
        state_paths=paths("state_paths", DEFAULT_STATE_PATHS),
        result_paths=paths("result_paths", DEFAULT_RESULT_PATHS),
        success_states=states("success_states", SUCCESS_STATES),
        failure_states=states("failure_states", FAILURE_STATES),
        interval=number("interval", base_interval, 1.0),
        timeout=number("timeout", base_timeout, 60.0),
        max_poll_errors=max(1, int(number("max_poll_errors", 3, 1))),
        extra=dict(raw),
    )


async def await_task(
    *,
    fetch: Callable[[str], Awaitable[tuple[int, bytes]]],
    spec: TaskSpec,
    task_id: str,
    poll_url: str,
    sleep: Callable[[float], Awaitable[None]],
    clock: Callable[[], float],
    on_status: Callable[[str, int], None] | None = None,
    logger: Any = None,
    fetch_with_timeout: Callable[[str, float], Awaitable[tuple[int, bytes]]] | None = None,
    error_detail: Callable[[object], str] | None = None,
) -> dict:
    """轮询完成结果；兼容旧fetch，并向可选预算回调传入剩余秒数。"""
    sanitize = error_detail or safe_error_detail
    safe_task_id = sanitize(task_id)
    deadline = clock() + spec.timeout
    failures = 0
    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            raise RuntimeError(f"image task {safe_task_id} timed out")
        await sleep(min(max(1.0, spec.interval), remaining))
        # sleep、排队和预检都会消耗预算，到期后不能再发出一次GET。
        remaining = deadline - clock()
        if remaining <= 0:
            raise RuntimeError(f"image task {safe_task_id} timed out")
        try:
            if fetch_with_timeout is None:
                status, body = await fetch(poll_url)
            else:
                status, body = await fetch_with_timeout(poll_url, remaining)
            if status != 200:
                if on_status is not None:
                    on_status(task_id, status)
                raise RuntimeError(f"HTTP {status}: {sanitize(body)}")
            payload = json.loads(body)
        except Exception as exc:
            failures += 1
            detail = sanitize(exc)
            if failures > spec.max_poll_errors:
                raise RuntimeError(f"polling task {safe_task_id} failed: {detail}") from exc
            if logger is not None:
                logger.warning("查询任务 %s 失败，重试中：%s", safe_task_id, detail)
            continue
        failures = 0
        state = task_state(payload, spec)
        if state in spec.failure_states:
            raise RuntimeError(f"image task {safe_task_id} {sanitize(state)}")
        if state in spec.success_states:
            return task_result(payload, spec)
        if state and state not in PENDING_STATES and logger is not None:
            logger.debug("任务 %s 返回了未知状态 %s，继续等待", safe_task_id, sanitize(state))
