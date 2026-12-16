"""通过 Gitee AI 接口生成或编辑图片。

文生图走 OpenAI 兼容同步 POST /images/generations；改图走异步
multipart POST /async/images/edits，建任务后轮询 GET /task/{task_id}，
成功时从 output.file_url 下载图片。
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from pathlib import Path

import aiohttp

from ..gitee_sizes import (
    GITEE_SUPPORTED_SIZES,
    normalize_size_text,
    resolve_ratio_size,
    size_to_ratio,
)
from ..http import current_session, read_capped, safe_error_detail
from ..image_format import (
    guess_image_mime_and_ext,
    is_placeholder_image,
    log_size_mismatch,
    validate_image_bytes,
)
from ..logbook import get_logger
from ..net import URLFetchPolicy, ensure_peer_allowed, ensure_url_allowed
from ..output_spec import OutputIntent
from .base import (
    IMAGE_EDIT_INPUT_REQUIRED_MESSAGE,
    IMAGE_EDIT_UNSUPPORTED_MESSAGE,
    IMAGE_MODEL_REQUIRED_MESSAGE,
    IMAGE_PLACEHOLDER_MESSAGE,
    KEY_RETRY_STATUSES,
    AcceptedThenFailedError,
    ImageBackend,
    ImageResult,
    KeyPoolMixin,
    ProviderSettings,
)

logger = get_logger("provider.gitee_ai")

EDIT_TASK_TYPES = {"id", "style", "subject", "background", "element"}
DEFAULT_GENERATE_MODEL = "z-image-turbo"
DEFAULT_EDIT_MODEL = "Qwen-Image-Edit-2511"
_FAILED_STATUSES = {"failed", "cancelled", "canceled", "error"}


def normalize_gitee_base_url(raw: str) -> str:
    """把连接地址归一到 .../v1；空地址回落 Gitee AI 官方地址。"""
    url = str(raw or "").strip().rstrip("/")
    if not url:
        return "https://ai.gitee.com/v1"
    for suffix in ("/async/images/edits", "/async/images/generations", "/images/generations", "/images/edits", "/async/images"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
            break
    url = url.removesuffix("/task")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


class GiteeAIBackend(KeyPoolMixin, ImageBackend):
    """异步建任务 + 轮询取结果的生图后端。"""

    def __init__(
        self,
        settings: ProviderSettings,
        *,
        policy: URLFetchPolicy | None = None,
        image_max_bytes: int | None = None,
    ):
        self.settings = settings
        self.provider_id = settings.id
        self.supports_edit = settings.supports_edit
        self._image_max_bytes = image_max_bytes
        self.base_url = normalize_gitee_base_url(settings.base_url)
        self.api_keys = [
            str(k).strip() for k in (settings.api_keys or []) if str(k).strip()
        ]
        self.timeout = int(settings.timeout or 600)
        self.poll_interval = int(settings.poll_interval or 5)
        self.max_retries = settings.max_retries
        self.default_model = str(settings.model or "").strip()
        self.num_inference_steps = int(getattr(settings, "num_inference_steps", 0) or 0)
        self.extra_body = dict(settings.extra_body or {})
        self.proxy_url = str(settings.proxy_url or "").strip() or None
        self.default_size = normalize_size_text(str(settings.default_size or ""))
        self._policy = policy or URLFetchPolicy()
        self._init_key_pool(settings)

    # -- 共享会话与密钥 ------------------------------------------------------

    def _request_timeout(self) -> aiohttp.ClientTimeout:
        """单次请求超时：沿用插件配置的超时秒数，不依赖共享会话默认值。"""
        return aiohttp.ClientTimeout(total=max(1, int(self.timeout)))

    async def _session_get(self) -> aiohttp.ClientSession:
        """复用进程内共享会话，不再为每个服务商单独建连接池。"""
        logger.debug("Gitee AI 接口复用共享会话")
        return await current_session()

    async def close(self) -> None:
        """共享会话由插件统一关闭，服务商这里只保留空实现。"""
        logger.debug("Gitee AI 接口关闭：共享会话由插件统一管理，此处不关闭")

    def _next_key(self) -> str:
        if not self.api_keys:
            raise RuntimeError("provider has no API key configured")
        return self._pick_key()

    def _key_pool(self) -> list[str]:
        return self.api_keys

    def _key_logger(self):
        return logger

    def _extra_fields(self) -> dict:
        """连接级 extra_body 里能直接透传的键（控制键除外）。"""
        return {
            k: v
            for k, v in self.extra_body.items()
            if k not in ("model", "size", "messages", "task_types")
        }

    # -- 参数解析 ------------------------------------------------------------

    def _resolve_model(self, model: str, fallback: str = "") -> str:
        final_model = str(model or self.default_model or fallback or "").strip()
        if not final_model:
            raise RuntimeError(IMAGE_MODEL_REQUIRED_MESSAGE)
        return final_model

    def _resolve_size(self, *, intent, size_hint, extra) -> str:
        """在官方尺寸表里落位：精确命中用原值，否则按比例取首个官方尺寸。"""
        intent = intent or OutputIntent()
        size = str(intent.exact_size or "").strip()
        if extra and "size" in extra:
            size = str(extra.get("size") or "").strip()
        if not size and size_hint and not (intent.exact_size or intent.aspect_ratio or intent.resolution):
            size = str(size_hint).strip()
        if not size:
            size = self.default_size
        size = normalize_size_text(size)
        if size in GITEE_SUPPORTED_SIZES:
            return size
        ratio = intent.aspect_ratio or size_to_ratio(size)
        if ratio:
            resolved, _note = resolve_ratio_size(ratio)
            return resolved or size
        return size

    # -- 任务创建 ------------------------------------------------------------

    async def _create_task(self, url: str, *, json_payload=None, form_factory=None) -> str:
        """向建任务端点发一次请求并取出 task_id；401/403 时换 Key 重试。"""
        session = await self._session_get()
        key = self._next_key()
        tried_keys = {key}
        attempt = 0
        while True:
            headers = {"Authorization": f"Bearer {key}"}
            try:
                if form_factory is not None:
                    ctx = session.post(
                        url, data=form_factory(), headers=headers,
                        proxy=self.proxy_url or None, timeout=self._request_timeout(),
                        allow_redirects=False,
                    )
                else:
                    ctx = session.post(
                        url, json=json_payload, headers=headers,
                        proxy=self.proxy_url or None, timeout=self._request_timeout(),
                        allow_redirects=False,
                    )
                async with ctx as resp:
                    body, _oversized = await read_capped(resp, 1024 * 1024)
                    if 200 <= resp.status < 300:
                        try:
                            parsed = json.loads(body) if body else {}
                        except Exception as exc:
                            detail = safe_error_detail(exc, secrets=self._key_pool())
                            raise RuntimeError(f"创建响应不是合法 JSON：{detail}") from exc
                        task_id = str(parsed.get("task_id") or "").strip() if isinstance(parsed, dict) else ""
                        if not task_id:
                            raise RuntimeError("服务商创建响应缺少 task_id")
                        return task_id
                    self._handle_key_status(key, resp.status)
                    detail = safe_error_detail(body, secrets=self._key_pool())
                    if resp.status in KEY_RETRY_STATUSES and attempt < self.max_retries:
                        candidate = self._rotate_key(key)
                        if candidate != key and candidate not in tried_keys:
                            key = candidate
                            tried_keys.add(key)
                            attempt += 1
                            continue
                    raise RuntimeError(f"HTTP {resp.status}: {detail}")
            except (aiohttp.ClientError, TimeoutError) as exc:
                detail = safe_error_detail(exc, secrets=self._key_pool())
                logger.warning(
                    "Gitee AI 创建请求网络错误 %s，无法确认是否已受理，不重发", type(exc).__name__,
                )
                raise AcceptedThenFailedError(
                    f"创建请求因 {type(exc).__name__} 中断：{detail}；无法确认服务商是否已经受理并开始计费；"
                    "为避免同一任务被创建两次，不会自动重发，请到服务商后台核对"
                ) from exc

    async def _post_json(self, url: str, payload: dict) -> dict:
        """向 OpenAI 兼容端点发同步 JSON 请求并返回 dict；401/403 时换 Key 重试。"""
        session = await self._session_get()
        key = self._next_key()
        tried_keys = {key}
        attempt = 0
        while True:
            try:
                ctx = session.post(
                    url, json=payload,
                    headers={"Authorization": f"Bearer {key}"},
                    proxy=self.proxy_url or None, timeout=self._request_timeout(),
                    allow_redirects=False,
                )
                async with ctx as resp:
                    body, _oversized = await read_capped(resp, 1024 * 1024)
                    if 200 <= resp.status < 300:
                        try:
                            parsed = json.loads(body) if body else {}
                        except ValueError as exc:
                            detail = safe_error_detail(exc, secrets=self._key_pool())
                            raise RuntimeError(f"响应不是合法 JSON：{detail}") from exc
                        if not isinstance(parsed, dict):
                            raise RuntimeError("服务商响应不是 JSON 对象")
                        return parsed
                    self._handle_key_status(key, resp.status)
                    detail = safe_error_detail(body, secrets=self._key_pool())
                    if resp.status in KEY_RETRY_STATUSES and attempt < self.max_retries:
                        candidate = self._rotate_key(key)
                        if candidate != key and candidate not in tried_keys:
                            key = candidate
                            tried_keys.add(key)
                            attempt += 1
                            continue
                    raise RuntimeError(f"HTTP {resp.status}: {detail}")
            except (aiohttp.ClientError, TimeoutError) as exc:
                detail = safe_error_detail(exc, secrets=self._key_pool())
                logger.warning(
                    "Gitee AI 请求网络错误 %s，无法确认是否已受理，不重发", type(exc).__name__,
                )
                raise AcceptedThenFailedError(
                    f"创建请求因 {type(exc).__name__} 中断：{detail}；无法确认服务商是否已经受理并开始计费；"
                    "为避免同一任务被创建两次，不会自动重发，请到服务商后台核对"
                ) from exc

    # -- 任务轮询 ------------------------------------------------------------

    async def _poll(self, task_id: str) -> str:
        """轮询到终态：成功返回 output.file_url，失败或超时抛错。"""
        session = await self._session_get()
        key = self._next_key()
        headers = {"Authorization": f"Bearer {key}"}
        deadline = time.monotonic() + max(1, self.timeout)
        interval = max(0.05, float(self.poll_interval or 5))
        failures = 0
        last_status = ""
        while True:
            try:
                async with session.get(
                    f"{self.base_url}/task/{task_id}", headers=headers,
                    proxy=self.proxy_url or None, timeout=self._request_timeout(),
                    allow_redirects=False,
                ) as resp:
                    body, _oversized = await read_capped(resp, 1024 * 1024)
                    if resp.status != 200:
                        detail = safe_error_detail(body, secrets=self._key_pool())
                        raise RuntimeError(f"HTTP {resp.status}: {detail}")
                    parsed = json.loads(body) if body else {}
                if not isinstance(parsed, dict):
                    raise RuntimeError("轮询响应不是 JSON 对象")
                failures = 0
            except (aiohttp.ClientError, TimeoutError, RuntimeError) as exc:
                failures += 1
                if failures > 5:
                    detail = safe_error_detail(exc, secrets=self._key_pool())
                    raise RuntimeError(f"轮询任务 {task_id} 连续失败：{detail}") from exc
                logger.warning("Gitee 任务 %s 轮询失败（第 %d 次）：%s", task_id, failures, exc)
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Gitee 任务 {task_id} 在 {self.timeout} 秒内未完成（最后状态：{last_status or '未知'}）"
                    ) from exc
                await asyncio.sleep(interval)
                continue
            status = str(parsed.get("status") or "").strip().lower()
            if status and status != last_status:
                logger.info("Gitee 任务 %s 状态：%s", task_id, status)
                last_status = status
            if status == "success":
                output = parsed.get("output")
                url = str(output.get("file_url") or "").strip() if isinstance(output, dict) else ""
                if not url:
                    raise RuntimeError("Gitee 任务成功但缺少 output.file_url")
                return url
            if status in _FAILED_STATUSES:
                raise RuntimeError(str(parsed.get("message") or f"Gitee 任务状态为 {status}"))
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Gitee 任务 {task_id} 在 {self.timeout} 秒内未完成（最后状态：{status or '未知'}）"
                )
            await asyncio.sleep(interval)

    # -- 图片下载与保存 ------------------------------------------------------

    def _image_cap(self) -> int:
        """单张图片的读取上限：优先连接配置，缺省 24MB。"""
        return int(getattr(self, "_image_max_bytes", 0) or 0) or (24 * 1024 * 1024)

    async def _download(self, url: str) -> bytes:
        await ensure_url_allowed(url, self._policy)
        session = await self._session_get()
        async with session.get(
            url,
            proxy=self.proxy_url or None,
            allow_redirects=False,
            timeout=self._request_timeout(),
        ) as resp:
            await ensure_peer_allowed(resp, url, self._policy)
            if resp.status != 200:
                raise RuntimeError(f"image download failed: HTTP {resp.status}")
            data, oversized = await read_capped(resp, self._image_cap())
        cap = self._image_cap()
        if oversized:
            raise ValueError(f"图片超过 {cap // (1024 * 1024)} MB")
        validate_image_bytes(data, cap)
        return data

    def _save_bytes(self, raw: bytes, *, model: str, size: str) -> ImageResult:
        validate_image_bytes(raw, self._image_max_bytes)
        if is_placeholder_image(raw):
            logger.warning("[GiteeAI] 服务商返回了占位图（%dB），丢弃", len(raw))
            raise RuntimeError(IMAGE_PLACEHOLDER_MESSAGE)
        log_size_mismatch(logger, raw, requested_size=size, source="GiteeAI")
        mime, ext = guess_image_mime_and_ext(raw)
        return ImageResult(data=raw, mime=mime, ext=ext, size=size, model=model)

    def _finish_bytes(self, raw: bytes, *, model: str, size: str) -> list[ImageResult]:
        try:
            return [self._save_bytes(raw, model=model, size=size)]
        except Exception as exc:
            detail = safe_error_detail(exc, secrets=self._key_pool())
            raise AcceptedThenFailedError(
                f"Gitee 图片保存失败：{detail}；服务商已经生成图片，"
                "但本地保存失败，会继续换下一家（这家可能已计费）"
            ) from exc

    async def _finish_url(self, url: str, *, model: str, size: str) -> list[ImageResult]:
        try:
            raw = await self._download(url)
        except Exception as exc:
            detail = safe_error_detail(exc, secrets=self._key_pool())
            raise AcceptedThenFailedError(
                f"Gitee 图片下载失败：{detail}；服务商已经生成图片，"
                "但本地下载失败，会继续换下一家（这家可能已计费）"
            ) from exc
        return self._finish_bytes(raw, model=model, size=size)

    async def _finish(self, task_id: str, *, model: str, size: str) -> list[ImageResult]:
        url = await self._poll(task_id)
        return await self._finish_url(url, model=model, size=size)

    # -- 图片生成与编辑 ------------------------------------------------------

    async def generate(
        self,
        prompt: str,
        *,
        intent: OutputIntent | None = None,
        size_hint: str = "",
        model: str = "",
        extra: dict | None = None,
        model_options: dict | None = None,
    ) -> list[ImageResult]:
        final_model = self._resolve_model(model, DEFAULT_GENERATE_MODEL)
        size = self._resolve_size(intent=intent, size_hint=size_hint, extra=extra)
        payload: dict = {"prompt": prompt, "model": final_model}
        if size:
            payload["size"] = size
        if self.num_inference_steps > 0:
            payload["num_inference_steps"] = self.num_inference_steps
        for key, value in self._extra_fields().items():
            payload[key] = value
        for key, value in dict(extra or {}).items():
            if key in ("model", "size", "messages", "task_types"):
                continue
            payload[key] = value
        parsed = await self._post_json(f"{self.base_url}/images/generations", payload)
        data_items = parsed.get("data") if isinstance(parsed.get("data"), list) else []
        first = data_items[0] if data_items and isinstance(data_items[0], dict) else {}
        b64 = str(first.get("b64_json") or "").strip()
        if b64:
            try:
                raw = base64.b64decode(b64)
            except ValueError as exc:
                detail = safe_error_detail(exc, secrets=self._key_pool())
                raise RuntimeError(f"Gitee 文生图 b64_json 解码失败：{detail}") from exc
            return self._finish_bytes(raw, model=final_model, size=size)
        url = str(first.get("url") or "").strip()
        if url:
            return await self._finish_url(url, model=final_model, size=size)
        task_id = str(parsed.get("task_id") or "").strip()
        if task_id:
            return await self._finish(task_id, model=final_model, size=size)
        raise RuntimeError("Gitee 文生图响应缺少 data[].url/b64_json 与 task_id")

    async def edit(
        self,
        prompt: str,
        images: list[Path],
        *,
        intent: OutputIntent | None = None,
        size_hint: str = "",
        model: str = "",
        extra: dict | None = None,
        model_options: dict | None = None,
    ) -> list[ImageResult]:
        if not self.supports_edit:
            raise RuntimeError(IMAGE_EDIT_UNSUPPORTED_MESSAGE)
        if not images:
            raise ValueError(IMAGE_EDIT_INPUT_REQUIRED_MESSAGE)
        final_model = self._resolve_model(model, DEFAULT_EDIT_MODEL)
        extra = extra or {}
        size = self._resolve_size(intent=intent, size_hint=size_hint, extra=extra)
        fields: dict = {"prompt": prompt, "model": final_model}
        if self.num_inference_steps > 0:
            fields["num_inference_steps"] = self.num_inference_steps
        for key, value in self._extra_fields().items():
            if not isinstance(value, (dict, list)):
                fields[key] = value
        for key, value in dict(extra).items():
            if key in ("model", "size", "messages", "task_types"):
                continue
            if not isinstance(value, (dict, list)):
                fields[key] = value
        task_types = [
            str(item).strip().lower()
            for item in (extra.get("task_types") or [])
            if str(item).strip().lower() in EDIT_TASK_TYPES
        ] if isinstance(extra.get("task_types"), (list, tuple)) else []
        image_payloads = [(Path(p).read_bytes(), Path(p).name) for p in images]

        def make_form() -> aiohttp.FormData:
            form = aiohttp.FormData()
            for key, value in fields.items():
                form.add_field(key, str(value))
            for task_type in task_types:
                form.add_field("task_types", task_type)
            for data, name in image_payloads:
                mime, ext = guess_image_mime_and_ext(data)
                form.add_field(
                    "image", io.BytesIO(data),
                    filename=name or f"image{ext}", content_type=mime,
                )
            return form

        task_id = await self._create_task(
            f"{self.base_url}/async/images/edits", form_factory=make_form,
        )
        return await self._finish(task_id, model=final_model, size=size)
