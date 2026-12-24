"""按连接配置登记供应器，并按需创建和缓存后端。

providers 每条配置代表一条连接，包含模板、传输参数及连接默认模型。
配置错误逐条记录；后端按连接 ID 缓存，TAMS 图片和视频入口复用同一实例。
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from .logbook import get_logger
from .net import URLFetchPolicy
from .providers.agnes_video import AgnesVideoService
from .providers.base import ImageBackend, ProviderSettings, VideoBackend
from .providers.flow2api_video import Flow2APIVideoBackend
from .providers.flow_tools import FlowToolsBackend
from .providers.gemini_native import GeminiNativeBackend
from .providers.gitee_ai import GiteeAIBackend
from .providers.openai_chat import OpenAIChatImageBackend
from .providers.openai_compat import OpenAICompatBackend
from .providers.openai_full_url import OpenAIFullURLBackend
from .sizes import SUPPORTED_SIZES, normalize_ratio_default_sizes, normalize_size_text

logger = get_logger("provider.registry")

DEFAULT_PROVIDER_TIMEOUT_SECONDS = 600

_IMAGE_TEMPLATES = {
    "openai_images", "openai_chat", "openai_full_url_images", "tensorart_tams",
    "gemini_native", "gitee_ai", "flow_tools",
}
_VIDEO_TEMPLATES = {"agnes_video", "flow2api_video", "tensorart_tams"}

# 各模板需要的基础字段；模型都在连接的「模型目录」行里，这里不再要求连接级 model。
REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "openai_images": ("base_url",),
    "openai_chat": ("base_url",),
    "openai_full_url_images": ("full_generate_url",),
    "gemini_native": ("base_url",),
    "gitee_ai": (),
    "flow_tools": ("base_url",),
    "agnes_video": ("base_url", "api_keys"),
    "flow2api_video": ("base_url", "api_keys"),
    "tensorart_tams": ("base_url", "api_keys"),
}


class ProviderRegistry:
    """加载连接级配置，按连接 ID 分类登记并缓存按需创建的后端。"""

    def __init__(
        self,
        config: dict,
        *,
        data_dir: Path,
        policy: URLFetchPolicy | None = None,
        image_max_bytes: int | None = None,
    ):
        self._config = config or {}
        self._data_dir = Path(data_dir)
        self._policy = policy or URLFetchPolicy()
        self._image_max_bytes = image_max_bytes
        self._image: dict[str, ProviderSettings] = {}
        self._video: dict[str, ProviderSettings] = {}
        self._provider_order: list[str] = []
        self._image_backends: dict[str, ImageBackend] = {}
        self._video_backends: dict[str, VideoBackend] = {}
        self._errors: list[str] = []
        self._load()

    # -- 读取连接配置 --------------------------------------------------------

    def _load(self) -> None:
        """逐条读取连接设置并收集错误，保留已登记连接的配置顺序。"""
        entries = self._config.get("providers", []) or []
        if not isinstance(entries, list):
            self._errors.append("providers 配置不是数组")
            return
        for entry in entries:
            if not isinstance(entry, dict):
                self._errors.append("providers 配置项不是对象")
                continue
            provider_id = str(entry.get("id") or "").strip()
            if not provider_id:
                self._errors.append("providers 配置项缺少 id")
                continue
            try:
                settings = self._settings_for(entry)
            except Exception as exc:
                self._errors.append(f"provider {provider_id}: {exc}")
                continue
            if settings.template_key in _IMAGE_TEMPLATES:
                self._image[provider_id] = settings
            if settings.template_key in _VIDEO_TEMPLATES:
                self._video[provider_id] = settings
            if settings.template_key not in _IMAGE_TEMPLATES | _VIDEO_TEMPLATES:
                self._errors.append(f"provider {provider_id}: 未知模板 {settings.template_key!r}")
            elif provider_id not in self._provider_order:
                self._provider_order.append(provider_id)

    def _settings_for(self, entry: dict) -> ProviderSettings:
        """读取连接级字段与旧默认值；不按每个模型预设创建账户或后端。"""
        template_key = str(entry.get("template_key") or "").strip()
        tams = entry.get("tams", {})
        if not isinstance(tams, dict):
            raise ValueError("tams 配置不是对象")
        max_retries = int(entry.get("max_retries") or 2)
        if template_key == "tensorart_tams" and entry.get("max_retries") is not None:
            max_retries = int(entry["max_retries"])
        # OpenAI 系模板的超时字段名为 timeout，视频/TAMS 模板为 timeout_seconds；
        # 配置页保存的是前者，只读后者会让超时设置永远回落到默认值。
        timeout_value = entry.get("timeout")
        if timeout_value is None:
            timeout_value = entry.get("timeout_seconds")
        # OpenAI 系模板的轮询间隔字段名为 poll_interval，视频/TAMS 为 poll_interval_seconds。
        poll_interval_value = entry.get("poll_interval_seconds")
        if poll_interval_value is None:
            poll_interval_value = entry.get("poll_interval")
        poll_interval_default = 61 if template_key == "agnes_video" else 5
        settings = ProviderSettings(
            id=str(entry.get("id") or "").strip(),
            template_key=template_key,
            api_protocol=(
                str(entry.get("api_protocol") or "openai").strip().lower() or "openai"
            ),
            base_url=str(entry.get("base_url") or "").strip(),
            api_keys=[
                str(k).strip()
                for k in (entry.get("api_keys") or [])
                if str(k).strip()
            ],
            model=str(entry.get("model") or "").strip(),
            # 留空表示不设连接默认尺寸，由上层回落全局默认输出，不在此填 1024x1024。
            default_size=normalize_size_text(str(entry.get("default_size") or "")),
            supports_edit=(
                False
                if template_key == "flow_tools"
                else bool(str(entry.get("full_edit_url") or "").strip())
                if template_key == "openai_full_url_images"
                else bool(entry.get("supports_edit", True))
            ),
            extra_body=dict(entry.get("extra_body") or {}),
            tams=deepcopy(tams),
            balance_app_id=str(entry.get("balance_app_id") or "").strip() if template_key == "tensorart_tams" else "",
            balance_login_token=str(entry.get("balance_login_token") or "").strip() if template_key == "tensorart_tams" else "",
            thinking_level=str(entry.get("thinking_level") or "").strip(),
            num_inference_steps=int(entry.get("num_inference_steps") or 0),
            proxy_url=str(entry.get("proxy_url") or "").strip(),
            output_format=str(entry.get("output_format") or "jpeg").strip().lower(),
            timeout=int(timeout_value or DEFAULT_PROVIDER_TIMEOUT_SECONDS),
            max_retries=max_retries,
            max_concurrent=max(0, min(32, int(entry.get("max_concurrent") or 0))),
            full_generate_url=str(entry.get("full_generate_url") or "").strip(),
            full_edit_url=str(entry.get("full_edit_url") or "").strip(),
            edit_model=str(entry.get("edit_model") or "").strip(),
            generate_request_mode=str(entry.get("generate_request_mode") or "").strip(),
            edit_request_mode=str(entry.get("edit_request_mode") or "").strip(),
            enable_stream_generate=bool(entry.get("enable_stream_generate", False)),
            enable_stream_edit=bool(entry.get("enable_stream_edit", False)),
            prompt_template=str(entry.get("prompt_template") or "{{prompt}}").strip(),
            server_url=str(entry.get("server_url") or "").strip(),
            interval=int(entry.get("request_interval_seconds") or entry.get("interval") or 61),
            label=str(entry.get("label") or "").strip(),
            mode=str(entry.get("mode") or "auto").strip().lower(),
            seconds=str(entry.get("seconds") or "12").strip(),
            size=str(entry.get("size") or "720P").strip(),
            aspect_ratio=str(entry.get("aspect_ratio") or "16:9").strip(),
            # 只有 flow2api 视频读取连接级默认时长与画幅；其它模板忽略同名字段。
            default_seconds=(
                str(entry.get("default_seconds") or "").strip()
                if template_key == "flow2api_video"
                else ""
            ),
            default_aspect_ratio=(
                str(entry.get("default_aspect_ratio") or "").strip()
                if template_key == "flow2api_video"
                else ""
            ),
            request_timeout=int(entry.get("request_timeout_seconds") or 120),
            poll_interval=int(poll_interval_value or poll_interval_default),
            poll_retries=(
                max(0, max_retries) if template_key == "tensorart_tams"
                else min(5, max(0, int(entry.get("max_retries") or 3)))
            ),
            allowed_sizes=[
                normalize_size_text(s)
                for s in (entry.get("allowed_sizes") or [])
                if normalize_size_text(s)
            ],
            ratio_default_sizes=normalize_ratio_default_sizes(
                entry.get("ratio_default_sizes") or {}
            ),
            async_mode=str(entry.get("async_mode") or "auto").strip().lower(),
            async_task=dict(entry.get("async_task") or {}),
            key_cooldown_seconds=max(
                0,
                int(
                    entry.get("key_cooldown_seconds")
                    if entry.get("key_cooldown_seconds") is not None
                    else 300
                ),
            ),
        )

        if template_key == "openai_images" and not settings.allowed_sizes:
            settings.allowed_sizes = list(SUPPORTED_SIZES)

        missing = [
            field
            for field in REQUIRED_FIELDS.get(template_key, ())
            if not getattr(settings, field)
        ]
        if missing:
            raise ValueError(f"缺少必填配置: {', '.join(missing)}")
        return settings

    # -- 查询连接设置 --------------------------------------------------------

    def has(self, provider_id: str) -> bool:
        return provider_id in self._image or provider_id in self._video

    def image_provider_ids(self) -> list[str]:
        return list(self._image)

    def video_provider_ids(self) -> list[str]:
        return list(self._video)

    def get_settings(self, provider_id: str) -> ProviderSettings | None:
        """返回已登记的连接设置，不在这里生成模型预设的私有视图。"""
        return self._image.get(provider_id) or self._video.get(provider_id)

    def _ordered_settings(self) -> list[ProviderSettings]:
        """按保存的连接顺序合并两类设置，双能力连接只列出一次。"""
        settings = {**self._image, **self._video}
        return [settings[provider_id] for provider_id in self._provider_order]

    def list_settings(self) -> list[dict]:
        """返回设置编辑器回填所需的完整连接字段，不是脱敏概要。"""
        from dataclasses import asdict

        return [
            asdict(settings)
            for settings in self._ordered_settings()
        ]

    def validate(self) -> list[str]:
        return list(self._errors)

    def list_providers(self) -> list[dict]:
        """返回连接级模板能力概要；只标是否有 Key，不展开 Key 列表。"""
        out: list[dict] = []
        for settings in self._ordered_settings():
            provider_id = settings.id
            capabilities = []
            if provider_id in self._image:
                if settings.template_key == "flow_tools":
                    capabilities.append("flow_tool")
                else:
                    capabilities.append("generate")
                    if settings.supports_edit:
                        capabilities.append("edit")
            if provider_id in self._video:
                capabilities.append("video")
            out.append(
                {
                    "id": provider_id,
                    "template_key": settings.template_key,
                    "base_url": settings.base_url,
                    "model": settings.model,
                    "supports_edit": settings.supports_edit,
                    "has_keys": bool(settings.api_keys),
                    "capabilities": capabilities,
                }
            )
        return out

    # -- 按连接创建后端 ------------------------------------------------------

    def get_backend(self, provider_id: str) -> ImageBackend:
        """按连接 ID 取图片后端；首次构建 TAMS 时也登记同一实例的视频入口。"""
        settings = self._image.get(provider_id)
        if settings is None:
            raise KeyError(f"图片服务商不存在: {provider_id}")
        backend = self._image_backends.get(provider_id)
        if backend is None:
            if settings.template_key == "tensorart_tams":
                from .providers.tensorart_tams import TensorArtTAMSBackend

                backend = TensorArtTAMSBackend(
                    settings, data_dir=self._data_dir, policy=self._policy,
                    image_max_bytes=self._image_max_bytes,
                )
                # 图片与视频缓存引用同一 TAMS 实例，共用该连接的账户和任务状态。
                self._video_backends[provider_id] = backend
            elif settings.template_key == "openai_chat":
                backend = OpenAIChatImageBackend(
                    settings, policy=self._policy, image_max_bytes=self._image_max_bytes
                )
            elif settings.template_key == "openai_full_url_images":
                backend = OpenAIFullURLBackend(
                    settings, policy=self._policy, image_max_bytes=self._image_max_bytes
                )
            elif settings.template_key == "gemini_native":
                backend = GeminiNativeBackend(
                    settings, policy=self._policy, image_max_bytes=self._image_max_bytes
                )
            elif settings.template_key == "gitee_ai":
                backend = GiteeAIBackend(
                    settings, policy=self._policy, image_max_bytes=self._image_max_bytes
                )
            elif settings.template_key == "flow_tools":
                backend = FlowToolsBackend(
                    settings, policy=self._policy, image_max_bytes=self._image_max_bytes
                )
            else:
                backend = OpenAICompatBackend(
                    settings, policy=self._policy, image_max_bytes=self._image_max_bytes
                )
            self._image_backends[provider_id] = backend
        return backend

    def list_flow_providers(self) -> list[dict]:
        """返回可用于 Flow 图像工具的连接概要（按配置顺序，只标是否有 Key）。"""
        out: list[dict] = []
        for settings in self._ordered_settings():
            if settings.template_key != "flow_tools":
                continue
            out.append(
                {
                    "id": settings.id,
                    "template_key": settings.template_key,
                    "base_url": settings.base_url,
                    "has_keys": bool(settings.api_keys),
                }
            )
        return out

    def get_flow_backend(self, provider_id: str) -> FlowToolsBackend:
        """取 Flow 图像工具连接的后端；不是该模板就报错，不降级成普通生图后端。"""
        settings = self._image.get(provider_id)
        if settings is None or settings.template_key != "flow_tools":
            raise KeyError(f"Flow 服务商不存在: {provider_id}")
        return self.get_backend(provider_id)  # type: ignore[return-value]

    def get_video_backend(self, provider_id: str) -> VideoBackend:
        """按连接 ID 取视频后端；TAMS 通过图片入口复用同一缓存实例。"""
        settings = self._video.get(provider_id)
        if settings is None:
            raise KeyError(f"视频服务商不存在: {provider_id}")
        backend = self._video_backends.get(provider_id)
        if backend is None:
            if settings.template_key == "tensorart_tams":
                backend = self.get_backend(provider_id)
            elif settings.template_key == "flow2api_video":
                backend = Flow2APIVideoBackend(settings, data_dir=self._data_dir)
            else:
                backend = AgnesVideoService(settings, data_dir=self._data_dir)
            self._video_backends[provider_id] = backend
        return backend

    async def close(self) -> None:
        """本次按对象身份去重关闭，再从两类缓存移除已处理实例。

        共享对象在本次扫描中只调用一次 close；若取消向上抛出，
        尚未移除的缓存引用保留，供后续关闭继续尝试。
        """
        backends = [*self._image_backends.values(), *self._video_backends.values()]
        closed: set[int] = set()
        for backend in backends:
            identity = id(backend)
            if identity in closed:
                continue
            closed.add(identity)
            try:
                await backend.close()
            except Exception as exc:
                # 不记录异常原文，避免错误中的连接信息进入日志。
                logger.debug("[aiimg] 关闭服务商后端失败：%s", type(exc).__name__)
            # 中断时尚未清掉的缓存会保留；完成本次处理后清掉两类缓存里的同一引用。
            for cache in (self._image_backends, self._video_backends):
                for provider_id, cached in list(cache.items()):
                    if cached is backend:
                        del cache[provider_id]
