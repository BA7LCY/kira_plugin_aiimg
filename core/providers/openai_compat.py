"""通过 HTTP 实现 OpenAI 兼容的图片生成与编辑接口。

使用 aiohttp 调用 /images/generations 与 /images/edits，处理尺寸选择、
旧连接路径的 404 冷却和 4096x4096 尺寸降级，不额外拼接隐藏提示词。
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import time
from contextlib import ExitStack, closing
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import aiohttp

from ..async_task import (
    TaskSpec,
    await_task,
    build_poll_url,
    detect_task_id,
    has_inline_image,
    spec_from_config,
    task_state,
)
from ..http import (
    backoff_delay, current_session, image_json_response_cap, read_capped,
    retry_after_seconds, safe_error_detail, safe_url,
)
from ..logbook import get_logger
from ..image_format import (
    guess_image_mime_and_ext,
    is_placeholder_image,
    log_size_mismatch,
    looks_like_svg,
    validate_image_bytes,
    validate_svg_bytes,
)
from ..net import URLFetchPolicy, ensure_peer_allowed, ensure_url_allowed, origin
from ..output_spec import (
    OutputIntent,
    is_gpt_image_2_model,
    resolve_gpt_image_2_size,
    select_allowed_size,
    size_from_ratio_and_resolution,
    to_request_size_args,
)
from ..sizes import (
    normalize_size_text,
    ratio_defaults_from_sizes,
    size_to_ratio,
)
from .base import (
    IMAGE_PLACEHOLDER_MESSAGE,
    IMAGE_MODEL_REQUIRED_MESSAGE,
    IMAGE_EDIT_UNSUPPORTED_MESSAGE,
    IMAGE_EDIT_INPUT_REQUIRED_MESSAGE,
    AcceptedThenFailedError,
    KEY_RETRY_STATUSES,
    StopProviderChain,
    created_state_unknown,
    FormatMismatchError,
    ImageBackend,
    ImageResult,
    KeyPoolMixin,
    ProviderSettings,
    model_settings_view,
)

logger = get_logger("provider.compat")


def root_url(raw: str) -> str:
    """移除已知的 API 版本尾段，供服务级端点组装使用。"""
    parts = urlsplit(str(raw or "").strip())
    if not parts.scheme or not parts.netloc:
        return str(raw or "").strip().rstrip("/")
    path = parts.path.rstrip("/")
    for tail in ("/v1", "/openai/v1", "/api/v1"):
        if path.endswith(tail):
            path = path[: -len(tail)]
            break
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def normalize_openai_compat_base_url(raw: str) -> str:
    """整理 OpenAI 兼容接口的 base_url。

    接收带或不带 /v1 的服务地址，移除误粘贴的已知 chat/images 端点后缀；
    按现有规则保留版本路径，缺少时补上 /v1。
    """
    s = str(raw or "").strip()
    if not s:
        return ""
    s = s.rstrip("/")

    lower = s.lower()
    for suffix in (
        "/v1/chat/completions",
        "/chat/completions",
        "/v1/images/generations",
        "/images/generations",
        "/v1/images/edits",
        "/images/edits",
        "/v1/images/edit",
        "/images/edit",
        "/v1/images",
        "/images",
    ):
        if lower.endswith(suffix):
            s = s[: -len(suffix)].rstrip("/")
            break

    if re.search(r"/v1($|/)", s):
        return s

    try:
        parts = urlsplit(s)
        if parts.scheme and parts.netloc:
            path = (parts.path or "").rstrip("/") + "/v1"
            return urlunsplit((parts.scheme, parts.netloc, path, "", "")).rstrip("/")
    except Exception:
        pass

    return f"{s}/v1"


def _looks_like_size(s: str) -> bool:
    return bool(re.fullmatch(r"\d{2,5}x\d{2,5}", (s or "").strip()))


def resolution_to_size(resolution: str) -> str | None:
    r = (resolution or "").strip().upper()
    if not r or r == "AUTO":
        return None
    if r in {"1K", "1024"}:
        return "1024x1024"
    if r in {"2K", "2048"}:
        return "2048x2048"
    if r in {"4K", "4096"}:
        return "4096x4096"
    if _looks_like_size(r.lower()):
        return r.lower()
    return None


_COLLAGE_FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
)


def _collage_font(size: int):
    """优先找能写中文的字体；都找不到就退回内置位图字体，序号仍能画。"""
    try:
        from PIL import ImageFont
    except Exception:
        return None
    for path in _COLLAGE_FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default()
    except Exception:
        return None


def _draw_collage_labels(canvas, spans: list[tuple[int, int]], labels: list[str]) -> None:
    """在每格左上角写序号（可选名字），让上游能把格子和说明对上；画不出就跳过。"""
    if not spans or not labels:
        return
    try:
        from PIL import Image as PILImage, ImageDraw
    except Exception:
        return
    height = canvas.size[1]
    font = _collage_font(max(16, height // 24))
    if font is None:
        return
    try:
        overlay = PILImage.new("RGBA", canvas.size, (0, 0, 0, 0))
    except Exception:
        return
    with closing(overlay) as layer:
        draw = ImageDraw.Draw(layer)
        pad = max(6, height // 64)
        for (x, width), text in zip(spans, labels, strict=False):
            text = str(text or "").strip()
            if not text:
                continue
            try:
                text_w = draw.textlength(text, font=font)
            except Exception:
                text_w = len(text) * max(8, height // 32) * 0.6
            text_w = min(float(text_w or 0), float(max(1, width - 2 * pad)))
            box = [x + pad - 4, pad - 2, x + pad + text_w + 4, pad + max(16, height // 24) + 4]
            draw.rectangle(box, fill=(0, 0, 0, 168))
            draw.text((x + pad, pad), text, font=font, fill=(255, 255, 255, 255))
        canvas.paste(layer, (0, 0), layer)


def _build_collage(images: list[bytes], labels: list[str] | None = None) -> bytes:
    """为单图输入接口横向拼合参考图片；无法拼图时保留第一张。

    拼好后在每格左上角标序号，与提示词里「参考图 1、参考图 2」的说法对应。
    """
    if not images:
        return b""
    if len(images) == 1:
        return images[0]
    try:
        from PIL import Image as PILImage
    except Exception:
        return images[0]

    target_h = 768
    with ExitStack() as parts:
        resized: list[PILImage.Image] = []
        for data in images:
            try:
                with io.BytesIO(data) as source, closing(PILImage.open(source)) as original:
                    rgb = original.convert("RGB")
            except Exception:
                continue
            # 每次仅解码、缩放一张；下一张开始前释放全尺寸像素。
            with closing(rgb) as im:
                w, h = im.size
                if h <= 0:
                    continue
                new_w = max(1, int(w * (target_h / h)))
                resized.append(parts.enter_context(closing(im.resize((new_w, target_h)))))
        if not resized:
            return images[0]

        total_w = sum(im.size[0] for im in resized)
        with closing(PILImage.new("RGB", (total_w, target_h), color=(0, 0, 0))) as canvas, io.BytesIO() as out:
            spans: list[tuple[int, int]] = []
            texts: list[str] = []
            x = 0
            for index, im in enumerate(resized, start=1):
                canvas.paste(im, (x, 0))
                spans.append((x, im.size[0]))
                name = ""
                if labels and index - 1 < len(labels):
                    name = str(labels[index - 1] or "").strip()
                texts.append(f"{index} {name}".strip() if name else str(index))
                x += im.size[0]
            parts.close()
            _draw_collage_labels(canvas, spans, texts)
            canvas.save(out, format="JPEG", quality=90)
            return out.getvalue()


def _read_files(paths: list[Path]) -> list[bytes]:
    """同步读取参考图字节，由编辑入口放到工作线程，避免阻塞事件循环。"""
    return [Path(path).read_bytes() for path in paths]


def _rejects_multiple_images(exc: Exception) -> bool:
    """识别错误文案中“缺少 image 字段”的既有多图不兼容标记。"""
    message = str(exc).lower()
    if "image" not in message:
        return False
    return any(
        key in message
        for key in ("image file is required", "image is required", "no image")
    )


# 自身 HTTP 错误以状态码开头；锚定开头，避免把 500 正文中的 404
# 误认为端点不存在，从而误触发旧路径的十分钟冷却。
_NOT_FOUND_RE = re.compile(r"^HTTP\s+404\b", re.IGNORECASE)

def _is_not_found(exc: Exception) -> bool:
    """判断端点实际返回的 404，不匹配响应正文里偶然出现的数字。

    先读取 response 的 status/status_code，否则只匹配自身 HTTP 错误
    开头的状态码，避免将请求 ID 或地址里的 404 当成端点错误。
    """
    response = getattr(exc, "response", None)
    status = getattr(response, "status", None)
    if status is None:
        status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status == 404
    return bool(_NOT_FOUND_RE.search(str(exc)))


class OpenAICompatBackend(KeyPoolMixin, ImageBackend):
    """OpenAI 兼容图片 HTTP 接口，密钥轮换可与连接 owner 共用。"""

    _COOLDOWN_SECONDS = 600

    def __init__(
        self,
        settings: ProviderSettings,
        *,
        policy: URLFetchPolicy | None = None,
        image_max_bytes: int | None = None,
        _key_pool_owner: KeyPoolMixin | None = None,
    ):
        self.settings = settings
        self.provider_id = settings.id
        self.supports_edit = settings.supports_edit
        self._image_max_bytes = image_max_bytes
        self.base_url = normalize_openai_compat_base_url(settings.base_url)
        self.api_keys = [
            str(k).strip() for k in (settings.api_keys or []) if str(k).strip()
        ]
        self.timeout = int(settings.timeout or 600)
        self.max_retries = settings.max_retries
        self.default_model = str(settings.model or "").strip()
        self.default_size = normalize_size_text(str(settings.default_size or "1024x1024"))
        self.extra_body = dict(settings.extra_body or {})
        self.output_format = str(settings.output_format or "jpeg").strip().lower()
        self.proxy_url = str(settings.proxy_url or "").strip() or None
        self.allowed_sizes = [
            normalize_size_text(s)
            for s in (settings.allowed_sizes or [])
            if normalize_size_text(s)
        ]
        self._ratio_defaults = (
            ratio_defaults_from_sizes(self.allowed_sizes) if self.allowed_sizes else {}
        )
        if settings.ratio_default_sizes and self.allowed_sizes:
            for ratio, size in settings.ratio_default_sizes.items():
                r = str(ratio or "").strip()
                s = normalize_size_text(size)
                if r and s and s in self.allowed_sizes:
                    self._ratio_defaults[r] = s

        self._policy = policy or URLFetchPolicy()
        self._init_key_pool(settings, owner=_key_pool_owner)
        self._generate_disabled_until = 0.0
        self._edit_disabled_until = 0.0
        self.async_mode = str(settings.async_mode or "auto").strip().lower()

    # -- 共享会话 ------------------------------------------------------------

    def _request_timeout(self) -> aiohttp.ClientTimeout:
        """单次请求超时：沿用插件配置的总超时，不依赖共享会话的默认值。"""
        return aiohttp.ClientTimeout(total=max(1, int(self.timeout)))

    async def _session_get(self) -> aiohttp.ClientSession:
        """复用进程内共享会话，不再为每个服务商单独建连接池。"""
        logger.debug("图片接口复用共享会话")
        return await current_session()

    async def close(self) -> None:
        """共享会话由插件统一关闭，服务商这里只保留空实现。"""
        logger.debug("图片接口关闭：共享会话由插件统一管理，此处不关闭")

    # -- 尺寸、密钥与请求辅助方法 ----------------------------------------------

    def _key_pool(self) -> list[str]:
        return self.api_keys

    def _key_logger(self):
        return logger

    def _next_key(self) -> str:
        return self._pick_key()

    @staticmethod
    def _supports_multiple_images(model: str) -> bool:
        return model.startswith("gpt-image-") or model == "chatgpt-image-latest"

    @staticmethod
    def _edit_files(
        image_bytes: list[bytes], *, multiple: bool
    ) -> list[tuple[str, str, bytes, str]]:
        """构造图片文件字段：多图模式用 image[]，单图模式用 image。

        单图模式按既有拼图逻辑合并参考图；字段名不使用文件名，
        文件名仅作为上传文件的 filename 元数据。
        """
        if multiple and len(image_bytes) > 1:
            files: list[tuple[str, str, bytes, str]] = []
            for index, data in enumerate(image_bytes, start=1):
                _, ext = guess_image_mime_and_ext(data)
                files.append(
                    ("image[]", f"reference_{index}.{ext}", data, _mime_of(data))
                )
            return files
        packed = _build_collage(image_bytes) if len(image_bytes) > 1 else image_bytes[0]
        _, ext = guess_image_mime_and_ext(packed)
        return [("image", f"input.{ext}", packed, _mime_of(packed))]

    def _is_generate_disabled(self) -> bool:
        return time.time() < self._generate_disabled_until

    def _is_edit_disabled(self) -> bool:
        return time.time() < self._edit_disabled_until

    @staticmethod
    def _is_invalid_size_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        if "size" not in msg:
            return False
        return any(
            key in msg
            for key in (
                "invalid",
                "unsupported",
                "not supported",
                "allowed",
                "must be",
                "not one of",
            )
        )

    def _size_config(
        self, settings: ProviderSettings | None,
    ) -> tuple[str, list[str], dict[str, str]]:
        if settings is None:
            return self.default_size, self.allowed_sizes, self._ratio_defaults
        default_size = normalize_size_text(str(settings.default_size or "1024x1024"))
        allowed_sizes = [
            normalize_size_text(size) for size in settings.allowed_sizes
            if normalize_size_text(size)
        ]
        ratio_defaults = ratio_defaults_from_sizes(allowed_sizes) if allowed_sizes else {}
        for ratio, size in settings.ratio_default_sizes.items():
            normalized = normalize_size_text(size)
            if str(ratio).strip() and normalized in allowed_sizes:
                ratio_defaults[str(ratio).strip()] = normalized
        return default_size, allowed_sizes, ratio_defaults

    def _resolve_size(
        self,
        size: str | None,
        resolution: str | None,
        size_hint: str = "",
        *,
        model_options: dict | None = None,
        _settings: ProviderSettings | None = None,
    ) -> tuple[str, str, bool]:
        if _settings is None and model_options is not None:
            _settings = model_settings_view(self.settings, model_options)
        default_size, allowed_sizes, ratio_defaults = self._size_config(_settings)
        raw = normalize_size_text(size) or normalize_size_text(size_hint)
        if raw and not _looks_like_size(raw):
            raw = normalize_size_text(resolution_to_size(raw))
        if not raw:
            raw = normalize_size_text(resolution_to_size(resolution or ""))
        if not raw:
            raw = default_size

        if not allowed_sizes:
            return raw, raw, False

        if raw in allowed_sizes:
            return raw, raw, False

        requested_ratio = size_to_ratio(raw)
        fallback = ""
        if requested_ratio:
            default_ratio = size_to_ratio(default_size)
            if (
                default_size in allowed_sizes
                and default_ratio == requested_ratio
            ):
                fallback = default_size
            else:
                fallback = ratio_defaults.get(requested_ratio, "")

        if not fallback and default_size in allowed_sizes:
            fallback = default_size
        if not fallback and allowed_sizes:
            fallback = allowed_sizes[0]

        return fallback or raw, raw, True

    def resolve_output_intent(
        self, intent: OutputIntent, *, model: str = "",
        model_options: dict | None = None, _settings: ProviderSettings | None = None,
    ) -> dict[str, str]:
        if _settings is None and model_options is not None:
            _settings = model_settings_view(self.settings, model_options)
        default_size, allowed_sizes, _ = self._size_config(_settings)
        default_model = self.default_model if _settings is None else _settings.model
        if is_gpt_image_2_model(model or default_model):
            selected = resolve_gpt_image_2_size(intent, default_size=default_size)
            if selected:
                return {"size": selected}
        if intent.exact_size:
            return {"size": intent.exact_size}
        if allowed_sizes:
            selected = select_allowed_size(
                intent,
                allowed_sizes,
                default_size=default_size,
            )
            if selected:
                return {"size": selected}
        if intent.aspect_ratio:
            selected = size_from_ratio_and_resolution(
                intent.aspect_ratio,
                intent.resolution,
                default_size=default_size,
            )
            if selected:
                return {"size": selected}
        return to_request_size_args(intent)

    def _retry_plan(
        self,
        key: str,
        attempt: int,
        *,
        retry_after: float | None = None,
        next_key: str | None = None,
    ) -> tuple[str, float]:
        """给出下一次重试的密钥与等待秒数。

        先按密钥池规则尝试轮换；有 Retry-After 时优先采用，
        否则使用已有的退避等待规则。是否继续由调用方的重试预算决定。
        """
        rotated = self._rotate_key(key) if next_key is None else next_key
        if rotated != key:
            logger.info("图片接口换用下一把密钥重试（第 %d 次）", attempt)
        if retry_after is not None:
            return rotated, max(0.0, float(retry_after))
        return rotated, backoff_delay(max(0, attempt - 1))

    async def _post_json(
        self,
        url: str,
        key: str,
        payload: dict,
        *,
        retries: int = 0,
    ) -> dict:
        session = await self._session_get()
        attempt = 0
        tried_keys = {key}
        cap = image_json_response_cap(self._image_cap(), payload.get("n", 1))
        while True:
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            try:
                async with session.post(
                    url,
                    headers=headers,
                    json=payload,
                    proxy=self.proxy_url or None,
                    timeout=self._request_timeout(),
                    allow_redirects=False,
                ) as resp:
                    try:
                        body, oversized = await read_capped(resp, cap)
                    except Exception as exc:
                        # 只收到响应头不等于完整拒绝证据；正文失败不能再创建一次。
                        self._handle_key_status(key, resp.status)
                        detail = safe_error_detail(exc, secrets=self._key_pool())
                        raise AcceptedThenFailedError(
                            f"HTTP {resp.status} 响应正文读取失败：{detail}；"
                            "无法确认创建结果，不会重发，会继续换下一家（这家可能已计费）；请到服务商后台核对"
                        ) from exc
                    if 200 <= resp.status < 300:
                        try:
                            if oversized:
                                raise ValueError(f"图片接口响应超过 {cap // (1024 * 1024)} MB，已中止读取")
                            return json.loads(body) if body else {}
                        except Exception as exc:
                            detail = safe_error_detail(exc, secrets=self._key_pool())
                            raise AcceptedThenFailedError(
                                f"服务商已受理，但图片JSON解析失败：{detail}；不会重发，会继续换下一家（这家可能已计费）"
                            ) from exc
                    self._handle_key_status(key, resp.status)
                    detail = safe_error_detail(body, secrets=self._key_pool())
                    if oversized:
                        cause = ValueError(f"HTTP {resp.status}: 错误响应超过 {cap // (1024 * 1024)} MB，已中止读取")
                        raise AcceptedThenFailedError(
                            f"{cause}；{detail}；缺少完整未创建拒绝证据，不会重发，会继续换下一家（这家可能已计费）"
                        ) from cause
                    error = RuntimeError(f"HTTP {resp.status}: {detail}")
                    if resp.status in KEY_RETRY_STATUSES and attempt < retries:
                        candidate = self._rotate_key(key)
                        if candidate != key and candidate not in tried_keys:
                            attempt += 1
                            key, delay = self._retry_plan(
                                key, attempt,
                                retry_after=retry_after_seconds(resp.headers.get("Retry-After")),
                                next_key=candidate,
                            )
                            tried_keys.add(key)
                            logger.warning(
                                "图片接口 HTTP %s，第 %d/%d 次重试，等 %.1f 秒，响应 %dB",
                                resp.status, attempt, retries, delay, len(body),
                            )
                            await asyncio_sleep(delay)
                            continue
                    if created_state_unknown(resp.status):
                        logger.warning(
                            "图片接口 HTTP %s 无法确认是否已受理，不重发，继续换下一家，响应 %dB",
                            resp.status, len(body),
                        )
                        raise AcceptedThenFailedError(
                            f"{error}；无法确认这次请求是否已经受理并开始计费；"
                            "不会重发，会继续换下一家（这家可能已计费）；请到服务商后台核对"
                        ) from error
                    logger.warning("图片接口 HTTP %s 最终失败，响应 %dB", resp.status, len(body))
                    raise error
            except (aiohttp.ClientError, TimeoutError, asyncio.TimeoutError) as exc:
                logger.warning("图片接口网络错误 %s，创建结果未知，不重发", type(exc).__name__)
                detail = safe_error_detail(exc, secrets=self._key_pool())
                raise AcceptedThenFailedError(
                    f"创建请求因 {type(exc).__name__} 中断：{detail}；无法确认是否已经受理并计费；"
                    "不会重发，会继续换下一家（这家可能已计费）；请到服务商后台核对"
                ) from exc

    async def _post_form(
        self,
        url: str,
        key: str,
        fields: dict,
        files: list[tuple[str, str, bytes, str]],
        *,
        retries: int = 0,
    ) -> dict:
        session = await self._session_get()
        attempt = 0
        tried_keys = {key}
        cap = image_json_response_cap(self._image_cap(), fields.get("n", 1))
        while True:
            headers = {"Authorization": f"Bearer {key}"}
            # FormData只能发送一次；明确鉴权拒绝后换Key时重建，输入字节不变。
            form = aiohttp.FormData()
            for name, value in fields.items():
                form.add_field(name, str(value))
            for name, filename, data, mime in files:
                form.add_field(name, data, filename=filename, content_type=mime or "application/octet-stream")
            try:
                async with session.post(
                    url,
                    headers=headers,
                    data=form,
                    proxy=self.proxy_url or None,
                    timeout=self._request_timeout(),
                    allow_redirects=False,
                ) as resp:
                    try:
                        body, oversized = await read_capped(resp, cap)
                    except Exception as exc:
                        # 只收到响应头不等于完整拒绝证据；正文失败不能再创建一次。
                        self._handle_key_status(key, resp.status)
                        detail = safe_error_detail(exc, secrets=self._key_pool())
                        raise AcceptedThenFailedError(
                            f"HTTP {resp.status} 响应正文读取失败：{detail}；"
                            "无法确认创建结果，不会重发，会继续换下一家（这家可能已计费）；请到服务商后台核对"
                        ) from exc
                    if 200 <= resp.status < 300:
                        try:
                            if oversized:
                                raise ValueError(f"图片接口响应超过 {cap // (1024 * 1024)} MB，已中止读取")
                            return json.loads(body) if body else {}
                        except Exception as exc:
                            detail = safe_error_detail(exc, secrets=self._key_pool())
                            raise AcceptedThenFailedError(
                                f"服务商已受理，但图片JSON解析失败：{detail}；不会重发，会继续换下一家（这家可能已计费）"
                            ) from exc
                    self._handle_key_status(key, resp.status)
                    detail = safe_error_detail(body, secrets=self._key_pool())
                    if oversized:
                        cause = ValueError(f"HTTP {resp.status}: 错误响应超过 {cap // (1024 * 1024)} MB，已中止读取")
                        raise AcceptedThenFailedError(
                            f"{cause}；{detail}；缺少完整未创建拒绝证据，不会重发，会继续换下一家（这家可能已计费）"
                        ) from cause
                    error = RuntimeError(f"HTTP {resp.status}: {detail}")
                    if resp.status in KEY_RETRY_STATUSES and attempt < retries:
                        candidate = self._rotate_key(key)
                        if candidate != key and candidate not in tried_keys:
                            attempt += 1
                            key, delay = self._retry_plan(
                                key, attempt,
                                retry_after=retry_after_seconds(resp.headers.get("Retry-After")),
                                next_key=candidate,
                            )
                            tried_keys.add(key)
                            logger.warning(
                                "图片接口 HTTP %s，第 %d/%d 次重试，等 %.1f 秒，响应 %dB",
                                resp.status, attempt, retries, delay, len(body),
                            )
                            await asyncio_sleep(delay)
                            continue
                    if created_state_unknown(resp.status):
                        logger.warning(
                            "图片接口 HTTP %s 无法确认是否已受理，不重发，继续换下一家，响应 %dB",
                            resp.status, len(body),
                        )
                        raise AcceptedThenFailedError(
                            f"{error}；无法确认这次请求是否已经受理并开始计费；"
                            "不会重发，会继续换下一家（这家可能已计费）；请到服务商后台核对"
                        ) from error
                    logger.warning("图片接口 HTTP %s 最终失败，响应 %dB", resp.status, len(body))
                    raise error
            except (aiohttp.ClientError, TimeoutError, asyncio.TimeoutError) as exc:
                logger.warning("图片接口网络错误 %s，创建结果未知，不重发", type(exc).__name__)
                detail = safe_error_detail(exc, secrets=self._key_pool())
                raise AcceptedThenFailedError(
                    f"创建请求因 {type(exc).__name__} 中断：{detail}；无法确认是否已经受理并计费；"
                    "不会重发，会继续换下一家（这家可能已计费）；请到服务商后台核对"
                ) from exc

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
            # 图片按配置上限增量读取：累计到上限立即停止，不再整包缓存后再判长度。
            data, oversized = await read_capped(resp, self._image_cap())
        if oversized:
            raise ValueError(f"图片超过 {self._image_cap() // (1024 * 1024)} MB")
        return data

    async def _extract_images(
        self, resp: dict, model: str, size: str, expected_format: str = ""
    ) -> list[ImageResult]:
        """按服务商响应中的顺序逐张解析并校验图片。"""
        items = self._pick_items(resp)
        if not items:
            raise RuntimeError("provider response contains no image")
        results: list[ImageResult] = []
        for item in items:
            results.append(await self._extract_item(item, model, size, expected_format))
        return results

    async def _extract_image(self, resp: dict, model: str, size: str) -> ImageResult:
        results = await self._extract_images(resp, model, size)
        return results[0]

    async def _extract_item(
        self, item: dict, model: str, size: str, expected_format: str = ""
    ) -> ImageResult:
        url = item.get("url") or item.get("image_url")
        b64 = item.get("b64_json")
        raw: bytes | None = None
        # 优先使用内嵌字节；无法解码时才按下载策略读取 URL，
        # 不为返回的签名地址放宽内网访问限制。
        if b64:
            # b64_json 也可能装完整 data: URL 或 base64:// 引用；
            # 先去掉封装前缀，再解码实际的 base64 内容。
            text = str(b64).strip()
            if text.startswith("data:"):
                _, separator, body = text.partition(",")
                text = body if separator else ""
            if text.startswith("base64://"):
                text = text[len("base64://") :]
            try:
                raw = base64.b64decode(text) if text else None
            except Exception:
                raw = None
        if raw is None and url:
            raw = await self._download(str(url))
        if raw is None:
            raise RuntimeError("provider response contains no image")

        expected = str(expected_format or "").strip().lower().replace("jpg", "jpeg")
        cap = int(getattr(self, "_image_max_bytes", 0) or 0) or (24 * 1024 * 1024)
        is_svg = looks_like_svg(raw)
        if expected == "svg":
            if not is_svg:
                raise FormatMismatchError("服务商没有返回 SVG")
            validate_svg_bytes(raw, cap)
        elif is_svg:
            validate_svg_bytes(raw, cap)
            if expected:
                raise FormatMismatchError("服务商没有返回请求的位图格式")
        else:
            validate_image_bytes(raw, cap)
            # GIF 是明确要动的图，静态图不能冒充；PNG/JPEG/WebP
            # 之间不转码，服务商给哪个就存哪个、发哪个。
            if expected == "gif":
                mime, _ext = guess_image_mime_and_ext(raw)
                if mime != "image/gif":
                    raise FormatMismatchError(
                        f"服务商没有返回 GIF（实际是 {mime}）"
                    )

        if not is_svg and is_placeholder_image(raw):
            logger.warning("[OpenAICompat] 服务商返回了占位图（%dB），丢弃", len(raw))
            raise RuntimeError(IMAGE_PLACEHOLDER_MESSAGE)
        if not is_svg:
            log_size_mismatch(logger, raw, requested_size=size, source="OpenAICompat")
        mime, ext = guess_image_mime_and_ext(raw)
        return ImageResult(data=raw, mime=mime, ext=ext, size=size, model=model)

    # -- 异步任务解析与轮询 ----------------------------------------------------

    @staticmethod
    def _pick_items(resp: dict) -> list[dict]:
        data = resp.get("data")
        if isinstance(data, dict):
            return [data]
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        return []

    @staticmethod
    def _pick_item(resp: dict) -> dict:
        items = OpenAICompatBackend._pick_items(resp)
        return items[0] if items else {}

    def _task_spec(
        self, *, model_options: dict | None = None, _settings: ProviderSettings | None = None,
    ) -> TaskSpec:
        """按本次任务解析响应，但保留连接的轮询控制。

        私有模型视图可决定任务 ID、状态与结果字段的解析方式；
        poll_url、interval、timeout（总预算）及 max_poll_errors 仍取连接实例。
        未传私有视图与模型选项时，继续使用连接缓存的旧解析路径。
        """
        if _settings is None and model_options is not None:
            _settings = model_settings_view(self.settings, model_options)
        if _settings is not None:
            owner = self._task_spec()
            spec = spec_from_config(
                deepcopy(_settings.async_task),
                base_interval=owner.interval, base_timeout=owner.timeout,
            )
            return replace(
                spec, poll_url=owner.poll_url, interval=owner.interval,
                timeout=owner.timeout, max_poll_errors=owner.max_poll_errors,
            )
        cached = getattr(self, "_cached_task_spec", None)
        if cached is not None:
            return cached
        raw = getattr(self.settings, "async_task", None) or self.extra_body.get("async_task")
        spec = spec_from_config(
            raw,
            base_interval=float(
                self.extra_body.get("poll_interval")
                or getattr(self.settings, "poll_interval", None)
                or 5
            ),
            base_timeout=max(60, int(self.settings.timeout or 600)),
        )
        self._cached_task_spec = spec
        return spec

    def _task_id(
        self, resp: dict, *, spec: TaskSpec | None = None, model_options: dict | None = None,
    ) -> str:
        spec = spec if spec is not None else self._task_spec(model_options=model_options)
        # 响应已经带图片时按完成处理，不因额外的请求 ID 再进入轮询。
        if has_inline_image(resp):
            return ""
        task_id = detect_task_id(resp, spec)
        if not task_id:
            return ""
        # 单独的 id 不能证明任务已排队，错误响应也可能带它；
        # 还需满足现有解析配置、状态、轮询地址或任务字段/前缀判断之一。
        if spec.configured or task_state(resp, spec) or self._response_poll_url(resp):
            return task_id
        if _has_task_field(resp):
            return task_id
        if task_id.startswith(_TASK_ID_PREFIXES):
            return task_id
        return ""

    @staticmethod
    def _response_poll_url(resp: dict) -> str:
        item = OpenAICompatBackend._pick_item(resp)
        for holder in (resp, item):
            value = str(holder.get("poll_url") or "").strip()
            if value:
                return value
        return ""

    def _poll_url(
        self, resp: dict, task_id: str, *, spec: TaskSpec | None = None,
        model_options: dict | None = None,
    ) -> str:
        explicit = self._response_poll_url(resp)
        if explicit:
            return explicit
        effective = spec if spec is not None else self._task_spec(model_options=model_options)
        return build_poll_url(effective, self.base_url, task_id)

    async def _await_task(
        self, resp: dict, key: str, model: str, size: str, expected_format: str = "",
        *, spec: TaskSpec | None = None, model_options: dict | None = None,
        image_count: object = 1,
    ) -> ImageResult:
        spec = spec if spec is not None else self._task_spec(model_options=model_options)
        task_id = self._task_id(resp, spec=spec)
        if not task_id:
            raise RuntimeError("provider queued the image but returned no task id")
        url = self._poll_url(resp, task_id, spec=spec)
        session = await self._session_get()
        headers = {"Authorization": f"Bearer {key}"}
        base_origin = origin(self.base_url)
        cap = image_json_response_cap(self._image_cap(), image_count)
        unscoped_warned = False

        async def fetch(target: str, remaining: float | None = None) -> tuple[int, bytes]:
            # 旧fetch(url)仍可用；生产轮询传入剩余预算，预检耗时也必须计入。
            deadline = time.monotonic() + (spec.timeout if remaining is None else remaining)
            await ensure_url_allowed(target, self._policy)
            nonlocal unscoped_warned
            same_origin = origin(target) == base_origin
            if not same_origin and not unscoped_warned:
                unscoped_warned = True
                logger.warning("轮询地址 %s 与服务商不同源，本次不附带密钥", safe_url(target))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("轮询预检后剩余预算已耗尽")
            configured = self._request_timeout().total
            timeout_kwargs = {"total": min(remaining, configured) if configured and configured > 0 else remaining}
            if hasattr(aiohttp.ClientTimeout, "ceil_threshold"):
                # 新版aiohttp默认把长总超时向上取整，轮询不能因此越过任务期限。
                timeout_kwargs["ceil_threshold"] = float("inf")
            timeout = aiohttp.ClientTimeout(**timeout_kwargs)
            async with session.get(
                target, headers=headers if same_origin else {},
                proxy=self.proxy_url or None, allow_redirects=False, timeout=timeout,
            ) as poll:
                await ensure_peer_allowed(poll, target, self._policy)
                if poll.status in (301, 302, 303, 307, 308):
                    raise RuntimeError(f"轮询被重定向，已拒绝：HTTP {poll.status}")
                # StreamReader.read(n)可能只有第一片；必须累计到EOF或预算耗尽。
                body, oversized = await read_capped(poll, cap)
                if oversized:
                    raise ValueError("服务商轮询响应过大")
                return poll.status, body

        def on_status(_task_id: str, status: int) -> None:
            self._handle_key_status(key, status)

        item = await await_task(
            fetch=fetch, fetch_with_timeout=fetch,
            spec=spec, task_id=task_id, poll_url=url,
            sleep=asyncio_sleep, clock=time.monotonic,
            on_status=on_status, logger=logger,
            error_detail=lambda value: safe_error_detail(value, secrets=self._key_pool()),
        )
        results = await self._extract_images({"data": [item]}, model, size, expected_format)
        return results[0]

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
        # 首次 await 前快照预设与单次 JSON，使用操作私有的模型默认值；
        # 密钥状态保持 owner 共用，网络参数与轮询缓存留在连接实例，None 走旧路径。
        model_options = deepcopy(model_options) if model_options is not None else None
        settings = model_settings_view(self.settings, model_options) if model_options is not None else None
        call_extra = deepcopy(extra or {})
        default_extra = deepcopy(self.extra_body if settings is None else settings.extra_body)
        if settings is not None and "output_format" in (model_options.get("parameters") or {}):
            default_extra.setdefault("output_format", settings.output_format)
        default_model = self.default_model if settings is None else settings.model
        final_model = str(model or default_model or "").strip()
        if settings is not None and "model" in call_extra:
            final_model = str(call_extra.get("model") or "").strip()
        if not final_model:
            raise RuntimeError(IMAGE_MODEL_REQUIRED_MESSAGE)

        intent = intent or OutputIntent()
        intent_kwargs = {"_settings": settings, "model": final_model} if settings is not None else {}
        resolved = self.resolve_output_intent(intent, **intent_kwargs)
        if settings is not None and size_hint and not (intent.exact_size or intent.aspect_ratio or intent.resolution):
            resolved = {"size": size_hint}
        size_kwargs = {"_settings": settings} if settings is not None else {}
        final_size, raw_size, fallback_used = self._resolve_size(
            resolved.get("size"),
            resolved.get("resolution"),
            size_hint=size_hint, **size_kwargs,
        )

        url = f"{self.base_url}/images/generations"
        payload = {"model": final_model, "prompt": prompt, "size": final_size}
        async_mode = self.async_mode if settings is None else settings.async_mode
        mode = str(async_mode or "auto").strip().lower()
        if mode == "on" or (mode == "auto" and default_extra.get("async")):
            payload["async"] = True
        payload.update(default_extra)
        if settings is not None:
            payload["prompt"] = prompt
            payload["model"] = final_model
            if size_hint or intent.exact_size or intent.aspect_ratio or intent.resolution:
                payload["size"] = final_size
        payload.update(call_extra)
        if settings is not None:
            final_model = str(payload.get("model") or "").strip()
            if not final_model:
                raise RuntimeError(IMAGE_MODEL_REQUIRED_MESSAGE)
            payload["model"] = final_model
            final_size = str(payload.get("size") or final_size).strip()

        key = self._next_key()
        if settings is None and self._is_generate_disabled():
            raise RuntimeError(
                "provider images.generate temporarily disabled after a 404 cooldown"
            )
        try:
            resp = await self._post_json(url, key, payload, retries=self.max_retries)
        except StopProviderChain:
            raise
        except Exception as exc:
            message = str(exc)
            if _is_not_found(exc):
                if settings is None:
                    self._generate_disabled_until = time.time() + self._COOLDOWN_SECONDS
                raise RuntimeError(
                    "404: base_url may be wrong or the service does not expose "
                    "an OpenAI-compatible /v1/images endpoint"
                ) from exc
            if "response_format" not in payload and re.match(r"^HTTP (?:400|422)(?::|\s|$)", message):
                # 未指定 response_format 且遇到既有 400/422 标记时，补 b64_json 再试。
                payload["response_format"] = "b64_json"
                resp = await self._post_json(url, key, payload, retries=self.max_retries)
            elif (
                final_size == "4096x4096"
                and not self._supports_multiple_images(final_model)
                and self._is_invalid_size_error(exc)
            ):
                payload["size"] = "2048x2048"
                resp = await self._post_json(url, key, payload, retries=self.max_retries)
                final_size = "2048x2048"
            else:
                raise
        if settings is None:
            self._generate_disabled_until = 0.0
        expected_format = str(
            (payload if settings is not None else call_extra).get("output_format") or ""
        ).strip().lower()
        task_kwargs = {"spec": self._task_spec(_settings=settings)} if settings is not None else {}
        # 2xx/任务/产出后的解析、限额及实际格式错误也换下一家，但不会对同一家重发。
        try:
            if self._task_id(resp, **task_kwargs):
                result = await self._await_task(
                    resp, key, final_model, final_size, expected_format,
                    image_count=payload.get("n", 1), **task_kwargs
                )
                return [result]
            return await self._extract_images(
                resp, final_model, final_size, expected_format
            )
        except StopProviderChain:
            raise
        except Exception as exc:
            detail = safe_error_detail(exc, secrets=self._key_pool())
            logger.warning("[OpenAICompat] 服务商已返回结果，但取图失败：%s", detail)
            raise AcceptedThenFailedError(
                f"服务商已经返回结果，但本地解析或下载图片失败：{detail}；"
                "会继续换下一家（这家可能已计费），请查看任务和平台记录"
            ) from exc

    # -- 图片编辑 ------------------------------------------------------------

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
        # 首次 await 前快照预设与单次 JSON，使用操作私有的模型默认值；
        # 密钥状态保持 owner 共用，网络参数与轮询缓存留在连接实例，None 走旧路径。
        model_options = deepcopy(model_options) if model_options is not None else None
        settings = model_settings_view(self.settings, model_options) if model_options is not None else None
        call_extra = deepcopy(extra or {})
        default_extra = deepcopy(self.extra_body if settings is None else settings.extra_body)
        if settings is not None and "output_format" in (model_options.get("parameters") or {}):
            default_extra.setdefault("output_format", settings.output_format)
        supports_edit = self.supports_edit if settings is None else settings.supports_edit
        if not supports_edit:
            raise RuntimeError(IMAGE_EDIT_UNSUPPORTED_MESSAGE)
        if not images:
            raise ValueError(IMAGE_EDIT_INPUT_REQUIRED_MESSAGE)

        default_model = self.default_model if settings is None else settings.model
        final_model = str(model or default_model or "").strip()
        if settings is not None and "model" in call_extra:
            final_model = str(call_extra.get("model") or "").strip()
        if not final_model:
            raise RuntimeError(IMAGE_MODEL_REQUIRED_MESSAGE)

        intent = intent or OutputIntent()
        intent_kwargs = {"_settings": settings, "model": final_model} if settings is not None else {}
        resolved = self.resolve_output_intent(intent, **intent_kwargs)
        if settings is not None and size_hint and not (intent.exact_size or intent.aspect_ratio or intent.resolution):
            resolved = {"size": size_hint}
        size_kwargs = {"_settings": settings} if settings is not None else {}
        final_size, raw_size, fallback_used = self._resolve_size(
            resolved.get("size"),
            resolved.get("resolution"),
            size_hint=size_hint, **size_kwargs,
        )

        image_bytes = await asyncio.to_thread(_read_files, images)

        # images/edits 的图片走文件字段，提示词走独立的 prompt 文本字段。
        # 此入口按字段名传参，不采用聊天接口的内容块排列规则。
        files = self._edit_files(
            image_bytes, multiple=self._supports_multiple_images(final_model)
        )

        url = f"{self.base_url}/images/edits"
        fields = {"model": final_model, "prompt": prompt, "size": final_size}
        async_mode = self.async_mode if settings is None else settings.async_mode
        mode = str(async_mode or "auto").strip().lower()
        if mode == "on" or (mode == "auto" and default_extra.get("async")):
            fields["async"] = "true"
        def form_value(value):
            if settings is not None and isinstance(value, (dict, list)):
                return json.dumps(value, ensure_ascii=False)
            return str(value)

        fields.update({str(k): form_value(v) for k, v in default_extra.items()})
        if settings is not None:
            fields["model"] = final_model
            if size_hint or intent.exact_size or intent.aspect_ratio or intent.resolution:
                fields["size"] = final_size
        fields.update({str(k): form_value(v) for k, v in call_extra.items()})
        if settings is not None:
            final_model = str(fields.get("model") or "").strip()
            if not final_model:
                raise RuntimeError(IMAGE_MODEL_REQUIRED_MESSAGE)
            fields["model"] = final_model
            final_size = str(fields.get("size") or final_size).strip()
            files = self._edit_files(
                image_bytes, multiple=self._supports_multiple_images(final_model)
            )
        # 附加参数可能带上同名字段，最后再确认一次文字指令在场，避免被挤掉。
        fields["prompt"] = prompt

        key = self._next_key()
        if settings is None and self._is_edit_disabled():
            raise RuntimeError(
                "provider images.edit temporarily disabled after a 404 cooldown"
            )
        try:
            resp = await self._post_form(url, key, fields, files, retries=self.max_retries)
        except StopProviderChain:
            raise
        except Exception as exc:
            message = str(exc)
            if _is_not_found(exc):
                if settings is None:
                    self._edit_disabled_until = time.time() + self._COOLDOWN_SECONDS
                raise RuntimeError(
                    "404: the service does not expose an images.edit endpoint"
                ) from exc
            if len(files) > 1 and _rejects_multiple_images(exc):
                # 已发多图且命中缺图错误标记时，按既有兼容路径拼成单图再试。
                logger.warning("图片编辑接口不收多图字段（%s），改用单图重试", message[:80])
                files = self._edit_files(image_bytes, multiple=False)
                resp = await self._post_form(url, key, fields, files, retries=self.max_retries)
            elif "response_format" not in fields and re.match(r"^HTTP (?:400|422)(?::|\s|$)", message):
                fields["response_format"] = "b64_json"
                resp = await self._post_form(url, key, fields, files, retries=self.max_retries)
            elif (
                final_size == "4096x4096"
                and not self._supports_multiple_images(final_model)
                and self._is_invalid_size_error(exc)
            ):
                fields["size"] = "2048x2048"
                resp = await self._post_form(url, key, fields, files, retries=self.max_retries)
                final_size = "2048x2048"
            else:
                raise
        if settings is None:
            self._edit_disabled_until = 0.0
        expected_format = str(
            (fields if settings is not None else call_extra).get("output_format") or ""
        ).strip().lower()
        task_kwargs = {"spec": self._task_spec(_settings=settings)} if settings is not None else {}
        # 2xx/任务/产出后的解析、限额及实际格式错误也换下一家，但不会对同一家重发。
        try:
            if self._task_id(resp, **task_kwargs):
                result = await self._await_task(
                    resp, key, final_model, final_size, expected_format,
                    image_count=fields.get("n", 1), **task_kwargs
                )
                return [result]
            return await self._extract_images(
                resp, final_model, final_size, expected_format
            )
        except StopProviderChain:
            raise
        except Exception as exc:
            detail = safe_error_detail(exc, secrets=self._key_pool())
            logger.warning("[OpenAICompat] 服务商已返回结果，但取图失败：%s", detail)
            raise AcceptedThenFailedError(
                f"服务商已经返回结果，但本地解析或下载图片失败：{detail}；"
                "会继续换下一家（这家可能已计费），请查看任务和平台记录"
            ) from exc


def _mime_of(data: bytes) -> str:
    mime, _ = guess_image_mime_and_ext(data)
    return mime


_TASK_ID_PREFIXES = ("api_", "task", "img", "gen")


def _has_task_field(payload: dict) -> bool:
    """检查响应是否显式包含任务字段，而不只是通用 id。"""
    item = OpenAICompatBackend._pick_item(payload)
    for holder in (payload, item):
        for key in ("task_id", "taskId", "task"):
            if str(holder.get(key) or "").strip():
                return True
    return False


async def asyncio_sleep(seconds: float) -> None:
    import asyncio

    await asyncio.sleep(seconds)
