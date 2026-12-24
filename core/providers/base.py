"""供应器共用的结果类型、连接状态与图片／视频接口。"""

from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any


# 三套图片接口保持相同的提示文字。
IMAGE_PLACEHOLDER_MESSAGE = "服务商返回了占位图，无法使用"
IMAGE_MODEL_REQUIRED_MESSAGE = "provider has no model configured"
IMAGE_EDIT_UNSUPPORTED_MESSAGE = "provider does not support edit / image-to-image"
IMAGE_EDIT_INPUT_REQUIRED_MESSAGE = "edit requires at least one image"


@dataclass(frozen=True)
class ImageResult:
    """一张生成或编辑后的图片，保存原始字节与实际格式信息。"""

    data: bytes
    mime: str
    ext: str
    size: str
    model: str


@dataclass(frozen=True)
class VideoResult:
    """生成后的视频结果，保存远程地址与任务的模型、尺寸和时长。"""

    url: str
    model: str
    size: str
    duration: str = ""


class StopProviderChain(Exception):
    """供应器要求停止对这一家的后续尝试，例如结果未知或已经受理。

    链处理方不要向这一家重发同一请求；按用户要求仍换下一家服务商继续试，
    提示里说明这一家可能已经计费。
    """


class AcceptedThenFailedError(StopProviderChain):
    """服务商已经接收请求并产出了结果，但本地解析或保存失败。

    继承 StopProviderChain 只表示不要向这一家重发：链处理方换下一家继续试，
    并在提示里写明这一家可能已计费。
    """


# 明确受理前拒绝与安全重发是两个判断：参数错误必须先改参数，不能原样重POST。
# 408/429仅凭状态码不能证明尚未创建；没有协议级证明时与5xx一样停止创建链。
UNCREATED_STATUSES = frozenset({400, 401, 403, 404, 415, 422})
# 只有明确鉴权拒绝且确实换到另一把未试过的密钥，才允许再提交创建请求。
KEY_RETRY_STATUSES = frozenset({401, 403})


def created_state_unknown(status: int) -> bool:
    """创建错误是否不能证明尚未受理；此类错误不重POST、不轮Key，仍换下一家。"""
    return status not in UNCREATED_STATUSES


class FormatMismatchError(RuntimeError):
    """当前入口的能力或返回格式与本次请求不匹配。

    这不表示供应器发生故障；链处理方跳过当前入口，不增加故障冷却。
    """


@dataclass
class _KeyPoolState:
    """由连接持有、供协议委托共享的密钥游标与冷却状态。"""

    cooldown_seconds: int
    cooldown_until: dict[str, float] = field(default_factory=dict)
    index: int = 0


class KeyPoolMixin:
    """图片供应器及其协议委托共用的逐密钥冷却管理。

    收到 401/403/429 后，密钥冷却 key_cooldown_seconds 秒；0 表示不冷却。
    _pick_key 优先跳过冷却中的密钥；全池都在冷却时仍交回一把密钥，
    让调用方得到实际的供应器错误，而不是误报没有配置密钥。
    """

    # 这些 HTTP 状态会触发当前密钥的暂时冷却。
    _KEY_BAD_STATUSES = frozenset({401, 403, 429})

    def _init_key_pool(
        self, settings: ProviderSettings, *, owner: KeyPoolMixin | None = None,
    ) -> None:
        # 协议委托复用 owner 的状态，不为同一连接的模型预设重置游标或冷却。
        self._key_pool_state = (
            owner._key_pool_state if owner is not None
            else _KeyPoolState(max(0, int(settings.key_cooldown_seconds or 0)))
        )

    @property
    def _key_cooldown_seconds(self) -> int:
        return self._key_pool_state.cooldown_seconds

    @_key_cooldown_seconds.setter
    def _key_cooldown_seconds(self, value: int) -> None:
        self._key_pool_state.cooldown_seconds = value

    @property
    def _key_cooldown_until(self) -> dict[str, float]:
        return self._key_pool_state.cooldown_until

    @_key_cooldown_until.setter
    def _key_cooldown_until(self, value: dict[str, float]) -> None:
        self._key_pool_state.cooldown_until = value

    @property
    def _key_index(self) -> int:
        return self._key_pool_state.index

    @_key_index.setter
    def _key_index(self, value: int) -> None:
        self._key_pool_state.index = value

    def _mark_key_bad(self, key: str) -> None:
        if self._key_cooldown_seconds <= 0 or not key:
            return
        self._key_cooldown_until[key] = time.monotonic() + self._key_cooldown_seconds
        logger = self._key_logger()
        if logger is not None:
            logger.warning(
                "密钥被服务商拒绝，暂时停用 %d 秒（剩余可用 %d 个）",
                self._key_cooldown_seconds,
                len(self._key_pool()),
            )

    def _key_pool(self) -> list[str]:
        raise NotImplementedError

    def _key_logger(self):
        return None

    def _pick_key(self) -> str:
        keys = self._key_pool()
        if not keys:
            raise RuntimeError("provider has no API key configured")
        now = time.monotonic()
        for _ in range(len(keys)):
            key = keys[self._key_index % len(keys)]
            self._key_index = (self._key_index + 1) % len(keys)
            until = self._key_cooldown_until.get(key, 0.0)
            if until > now:
                continue
            return key
        # 全池都在冷却时仍交回一把密钥，让调用方显示实际供应器错误，
        # 不把暂时不可用误报成没有配置密钥。
        return keys[(self._key_index - 1) % len(keys)]

    def _handle_key_status(self, key: str, status: int) -> None:
        if status in self._KEY_BAD_STATUSES:
            self._mark_key_bad(key)

    def _rotate_key(self, current: str) -> str:
        """尝试换到另一把密钥，让调用方继续当前供应器的重试。

        密钥池不足两把，或遍历后没有其他候选时，保留当前值。
        """
        keys = self._key_pool()
        if len(keys) < 2:
            return current
        # 轮换要真的换一把：_pick_key 可能先转回当前这把，转满一圈才算换不动。
        for _ in range(len(keys)):
            try:
                candidate = self._pick_key()
            except RuntimeError:
                return current
            if candidate and candidate != current:
                return candidate
        return current


@dataclass
class ProviderSettings:
    """连接配置的标准化视图，也用于派生单次模型预设的私有视图。"""

    id: str
    template_key: str = ""
    # flow2api 视频连接的接口协议：openai（1.3.0 默认）或 gemini。
    api_protocol: str = "openai"
    base_url: str = ""
    api_keys: list[str] = field(default_factory=list)
    model: str = ""
    default_size: str = "1024x1024"
    supports_edit: bool = True
    extra_body: dict[str, Any] = field(default_factory=dict)
    proxy_url: str = ""
    output_format: str = "jpeg"
    timeout: int = 600
    max_retries: int = 2
    max_concurrent: int = 0
    full_generate_url: str = ""
    full_edit_url: str = ""
    edit_model: str = ""
    generate_request_mode: str = ""
    edit_request_mode: str = ""
    enable_stream_generate: bool = False
    enable_stream_edit: bool = False
    prompt_template: str = ""
    server_url: str = ""
    interval: int = 61
    label: str = ""
    mode: str = "auto"
    seconds: str = "12"
    size: str = "720P"
    aspect_ratio: str = "16:9"
    request_timeout: int = 120
    poll_interval: int = 61
    poll_retries: int = 3
    allowed_sizes: list[str] = field(default_factory=list)
    ratio_default_sizes: dict[str, str] = field(default_factory=dict)
    async_mode: str = "auto"
    # 生成响应返回任务 ID 时采用的异步解析约定；
    # 留空表示采用常见的 OpenAI 兼容格式。
    async_task: dict[str, Any] = field(default_factory=dict)
    # 密钥收到 401/403/429 后的冷却秒数；0 表示关闭冷却。
    key_cooldown_seconds: int = 300
    # TAMS 专用参数，由对应供应器校验内容。
    tams: dict[str, Any] = field(default_factory=dict)
    # 可选的官方账户查询凭据，与生成密钥分开保存。
    balance_app_id: str = ""
    balance_login_token: str = ""
    # Gemini 官方接口的思考强度（low/medium/high），空表示不发送。
    thinking_level: str = ""
    # Gitee AI 异步接口的扩散步数，0 表示不发送（接口默认 4）。
    num_inference_steps: int = 0
    # flow2api 视频连接级默认时长与画幅；留空表示不发送，交由工具参数或模型决定。
    default_seconds: str = ""
    default_aspect_ratio: str = ""


_MODEL_SETTING_FIELDS = (
    "model", "default_size", "supports_edit", "extra_body", "output_format",
    "edit_model", "generate_request_mode", "edit_request_mode",
    "enable_stream_generate", "enable_stream_edit", "prompt_template",
    "mode", "seconds", "size", "aspect_ratio", "allowed_sizes",
    "ratio_default_sizes", "async_mode", "async_task", "tams",
)
_ASYNC_NETWORK_FIELDS = frozenset({"poll_url", "interval", "timeout", "max_poll_errors"})


def model_settings_view(
    connection: ProviderSettings, model_options: dict | None, *, feature: str = "image",
) -> ProviderSettings:
    """派生本次请求的模型默认值，不改变连接持有的状态。

    model_options 为 None 时返回连接原对象，保留旧配置路径。
    使用预设时只复制、替换模型字段；凭据、传输和限流仍属于连接。
    异步响应解析可由预设定义，轮询地址、间隔和预算由连接提供。
    """
    if model_options is None:
        return connection
    # 预设校验也可能引用供应器接口，延迟导入以避免循环依赖。
    from ..model_presets import validate_model_options

    options = validate_model_options(model_options, connection, template_key=connection.template_key)
    parameters = options["parameters"]
    defaults = ProviderSettings(id=connection.id, template_key=connection.template_key)
    updates = {name: deepcopy(getattr(defaults, name)) for name in _MODEL_SETTING_FIELDS}
    updates.update(deepcopy(parameters))
    selected_model = options["model"]
    updates["model"] = selected_model.strip()
    updates["default_size"] = str(options.get("default_size") or defaults.default_size).strip()
    updates["supports_edit"] = any(
        feature in (options.get("features") or [])
        for feature in ("edit_image", "generate_selfie")
    )

    # 预设可更换响应解析方式；轮询地址、间隔与预算仍取自连接 owner。
    owner_async = connection.async_task or connection.extra_body.get("async_task") or {}
    owner_network = {
        name: deepcopy(value) for name, value in owner_async.items()
        if name in _ASYNC_NETWORK_FIELDS
    } if isinstance(owner_async, dict) else {}
    preset_async = parameters.get("async_task") or parameters.get("extra_body", {}).get("async_task") or {}
    updates["async_task"] = {**owner_network, **deepcopy(preset_async)}
    if connection.template_key == "tensorart_tams" and feature in {"video", "generate_video"} and selected_model:
        updates["tams"]["video_model"] = selected_model.strip()

    # 只替换模型字段，密钥、传输、限流和并发限制仍由原连接持有。
    return replace(connection, **updates)


def resolve_preset_video_mode(
    model_options: dict | None, *, mode: str = "", has_first_frame: bool = False,
    has_last_frame: bool = False, has_reference: bool = False,
) -> str | None:
    """按实际媒体输入校验预设的视频能力，再返回通用模式名。

    None 表示旧配置路径，不做预设能力校验；厂商原生别名不代替能力声明。
    """
    if model_options is None:
        return None
    requested = str(mode or "auto").strip().lower()
    if requested not in {"auto", "text", "image", "keyframe", "reference"}:
        raise FormatMismatchError("The selected preset received an invalid video mode")
    if has_last_frame and not has_first_frame:
        raise FormatMismatchError("A last frame requires an opening frame")
    if has_last_frame and (has_reference or requested == "reference"):
        raise FormatMismatchError("Last frames cannot be combined with reference video inputs")
    if requested == "text" and (has_first_frame or has_last_frame or has_reference):
        raise FormatMismatchError("Text video mode cannot contain media inputs")
    if requested == "image" and (has_last_frame or not (has_first_frame or has_reference)):
        raise FormatMismatchError("Image video mode requires an opening frame without a last frame")
    if requested == "keyframe" and not (has_first_frame or has_reference):
        raise FormatMismatchError("Keyframe video mode requires an opening frame")
    if requested == "reference" and not (has_first_frame or has_reference):
        raise FormatMismatchError("Reference video mode requires reference media")
    canonical = ("reference" if has_reference or requested == "reference" else
                 "keyframe" if has_last_frame else "image" if has_first_frame else "text")
    if ("generate_video" not in (model_options.get("features") or [])
            or canonical not in (model_options.get("video_modes") or [])):
        raise FormatMismatchError(f"The selected model preset does not support {canonical} video mode")
    return canonical


class ImageBackend:
    """图片供应器接口：生成图片，以及可选的图片编辑。"""

    provider_id: str = ""
    supports_edit: bool = True

    async def generate(
        self,
        prompt: str,
        *,
        intent: Any = None,
        size_hint: str = "",
        model: str = "",
        extra: dict[str, Any] | None = None,
        model_options: dict | None = None,
    ) -> list[ImageResult]:
        raise NotImplementedError

    async def edit(
        self,
        prompt: str,
        images: list[Path],
        *,
        intent: Any = None,
        size_hint: str = "",
        model: str = "",
        extra: dict[str, Any] | None = None,
        model_options: dict | None = None,
    ) -> list[ImageResult]:
        raise NotImplementedError

    async def close(self) -> None:
        pass


class VideoBackend:
    """视频供应器接口。"""

    provider_id: str = ""

    async def generate_video(
        self,
        prompt: str,
        *,
        seconds: str = "",
        mode: str = "",
        images: list[Path] | None = None,
        audios: list[Path] | None = None,
        last_frame: Path | None = None,
        audio: Path | None = None,
        extra: dict[str, Any] | None = None,
        model_options: dict | None = None,
    ) -> VideoResult:
        raise NotImplementedError

    async def close(self) -> None:
        pass
