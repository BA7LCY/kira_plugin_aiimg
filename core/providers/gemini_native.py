"""通过 Gemini 官方 generateContent 接口生成或编辑图片。

同时兼容 flow2api 暴露的同一组 /v1beta 端点：请求体、鉴权头与响应解析
都按官方格式。尺寸用 imageConfig 的 aspectRatio 与 imageSize 档位近似，
精确像素尺寸只能尽量靠近，不能保证直通。流式接口（streamGenerateContent）
不在本后端范围内，同步请求即可取图。
"""

from __future__ import annotations

import base64
import json
import math
import re
from copy import deepcopy
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import aiohttp

from ..http import (
    current_session,
    image_json_response_cap,
    read_capped,
    safe_error_detail,
)
from ..image_format import (
    decode_base64_image,
    guess_image_mime_and_ext,
    is_placeholder_image,
    log_size_mismatch,
    validate_image_bytes,
)
from ..logbook import get_logger
from ..net import URLFetchPolicy, ensure_peer_allowed, ensure_url_allowed
from ..output_spec import OutputIntent
from ..sizes import normalize_size_text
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
    model_settings_view,
)

logger = get_logger("provider.gemini_native")

_DATA_URI_RE = re.compile(r"data:image/[^\s)]+")
_MARKDOWN_IMAGE_RE = re.compile(r"!\[.*?\]\((.*?)\)")
_URL_RE = re.compile(r"https?://[^\s)'\"<>]+")


def normalize_gemini_base_url(raw: str) -> str:
    """把连接地址归一到 .../v1beta/models。

    官方地址、网关的 /v1 结尾、误填的 /chat/completions 结尾都能识别。
    """
    url = str(raw or "").strip().rstrip("/")
    if not url:
        return url
    url = url.removesuffix("/chat/completions")
    if url.endswith("/v1beta/models"):
        return url
    if url.endswith("/v1beta"):
        return f"{url}/models"
    if url.endswith("/v1"):
        return f"{url[:-3]}/v1beta/models"
    return f"{url}/v1beta/models"


def _aspect_from_size(size: str | None) -> str | None:
    """像素尺寸按最大公约数约成最简比例，如 1080x1920 -> 9:16。"""
    text = str(size or "").strip().lower().replace("×", "x")
    match = re.fullmatch(r"(\d{2,5})x(\d{2,5})", text)
    if not match:
        return None
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0:
        return None
    divisor = math.gcd(width, height)
    return f"{width // divisor}:{height // divisor}"


def _gemini_image_size(size: str | None, resolution: str | None) -> str | None:
    """把分辨率档位或像素尺寸换算成 imageConfig 的 imageSize 档位（512/1K/2K/4K）。"""
    tier = str(resolution or "").strip().upper()
    if tier in {"512", "1K", "2K", "4K"}:
        return tier
    text = str(size or "").strip().lower().replace("×", "x")
    match = re.fullmatch(r"(\d{2,5})x(\d{2,5})", text)
    if not match:
        return None
    longest = max(int(match.group(1)), int(match.group(2)))
    if longest >= 3000:
        return "4K"
    if longest >= 1500:
        return "2K"
    if longest >= 700:
        return "1K"
    return "512"


def build_gemini_payload(
    prompt: str,
    ref_images: list[tuple[bytes, str]],
    *,
    aspect_ratio: str | None,
    image_size: str | None,
    thinking_level: str = "",
    extra_body: dict | None = None,
) -> dict:
    """组装 generateContent 请求体。

    文字在前、参考图 inlineData 在后；extra_body 与已有键做浅合并
    （generationConfig 这类字典字段合并内部键），和对话接口的合并习惯一致。
    """
    parts: list[dict] = [{"text": prompt}]
    for data, mime in ref_images:
        parts.append({
            "inlineData": {
                "mimeType": mime or "image/png",
                "data": base64.b64encode(data).decode(),
            },
        })
    generation_config: dict = {"responseModalities": ["TEXT", "IMAGE"]}
    image_config: dict = {}
    if aspect_ratio:
        image_config["aspectRatio"] = aspect_ratio
    if image_size:
        image_config["imageSize"] = image_size
    if image_config:
        generation_config["imageConfig"] = image_config
    level = str(thinking_level or "").strip().lower()
    if level in {"low", "medium", "high"}:
        generation_config["thinkingConfig"] = {"thinkingLevel": level}
    payload: dict = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": generation_config,
    }
    for key, value in dict(extra_body or {}).items():
        existing = payload.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            payload[key] = {**existing, **deepcopy(value)}
        elif key not in payload:
            payload[key] = deepcopy(value)
    return payload


def parse_gemini_response(payload: object) -> tuple[list[bytes], list[str]]:
    """从 generateContent 响应里取出图片字节，实在没有时再从文字里兜底找引用。

    思考片段（thought=True）不是图片，跳过；兜底引用最多取 3 个。
    """
    images: list[bytes] = []
    refs: list[str] = []
    texts: list[str] = []
    candidates = payload.get("candidates") if isinstance(payload, dict) else None
    if isinstance(candidates, list):
        for candidate in candidates:
            content = candidate.get("content") if isinstance(candidate, dict) else None
            parts = content.get("parts") if isinstance(content, dict) else None
            if not isinstance(parts, list):
                continue
            for part in parts:
                if not isinstance(part, dict) or part.get("thought"):
                    continue
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict):
                    data_b64 = str(inline.get("data") or "").strip()
                    if data_b64:
                        try:
                            images.append(base64.b64decode(data_b64, validate=False))
                        except Exception:
                            logger.warning("Gemini 响应里的 inlineData 不是合法 base64")
                    continue
                text = part.get("text")
                if isinstance(text, str) and text:
                    texts.append(text)
    if images:
        return images, []
    for text in texts:
        for match in _DATA_URI_RE.finditer(text):
            refs.append(match.group(0))
        for match in _MARKDOWN_IMAGE_RE.finditer(text):
            target = match.group(1).strip().strip("<>")
            if target.startswith(("http://", "https://", "data:image/")):
                refs.append(target)
        for match in _URL_RE.finditer(text):
            refs.append(match.group(0))
        if len(refs) >= 3:
            break
    return [], refs[:3]


def _gemini_error_detail(body: bytes, *, secrets) -> str:
    """提取 Gemini 错误正文里的 message；取不到时回落通用摘要。"""
    try:
        parsed = json.loads(body)
    except Exception:
        return safe_error_detail(body, secrets=secrets)
    if isinstance(parsed, dict):
        error = parsed.get("error")
        if isinstance(error, dict):
            message = str(error.get("message") or "").strip()
            status_name = str(error.get("status") or "").strip()
            if message:
                return f"{status_name}: {message}" if status_name else message
    return safe_error_detail(body, secrets=secrets)


class GeminiNativeBackend(KeyPoolMixin, ImageBackend):
    """向 generateContent 端点发同步请求，并解析 inlineData 图片。"""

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
        self.base_url = normalize_gemini_base_url(settings.base_url)
        self.api_keys = [
            str(k).strip() for k in (settings.api_keys or []) if str(k).strip()
        ]
        self.timeout = int(settings.timeout or 600)
        self.max_retries = settings.max_retries
        self.default_model = str(settings.model or "").strip()
        self.extra_body = dict(settings.extra_body or {})
        self.proxy_url = str(settings.proxy_url or "").strip() or None
        self.output_format = str(settings.output_format or "jpeg").strip().lower()
        self.default_size = normalize_size_text(str(settings.default_size or ""))
        self.thinking_level = str(getattr(settings, "thinking_level", "") or "").strip()
        self._policy = policy or URLFetchPolicy()
        self._init_key_pool(settings)

    # -- 共享会话 ------------------------------------------------------------

    def _request_timeout(self) -> aiohttp.ClientTimeout:
        """单次请求超时：沿用插件配置的超时秒数，不依赖共享会话默认值。"""
        return aiohttp.ClientTimeout(total=max(1, int(self.timeout)))

    async def _session_get(self) -> aiohttp.ClientSession:
        """复用进程内共享会话，不再为每个服务商单独建连接池。"""
        logger.debug("Gemini 原生接口复用共享会话")
        return await current_session()

    async def close(self) -> None:
        """共享会话由插件统一关闭，服务商这里只保留空实现。"""
        logger.debug("Gemini 原生接口关闭：共享会话由插件统一管理，此处不关闭")

    def _next_key(self) -> str:
        if not self.api_keys:
            raise RuntimeError("provider has no API key configured")
        return self._pick_key()

    def _key_pool(self) -> list[str]:
        return self.api_keys

    def _key_logger(self):
        return logger

    def _endpoint(self, model: str) -> str:
        return f"{self.base_url.rstrip('/')}/{model}:generateContent"

    # -- 请求参数解析 --------------------------------------------------------

    def _resolve(self, *, model, extra, model_options, intent, size_hint):
        """快照本次调用的模型、尺寸与额外参数；不修改连接默认值。"""
        settings = model_settings_view(self.settings, model_options) if model_options is not None else None
        call_extra = deepcopy(extra or {})
        default_size = self.default_size if settings is None else normalize_size_text(str(settings.default_size or ""))
        final_model = str(model or (settings.model if settings is not None else self.default_model) or "").strip()
        if settings is not None:
            final_model = str(call_extra.get("model", final_model or settings.extra_body.get("model")) or "").strip()
        if not final_model:
            raise RuntimeError(IMAGE_MODEL_REQUIRED_MESSAGE)
        intent = intent or OutputIntent()
        size = str(intent.exact_size or "").strip()
        if "size" in call_extra:
            size = str(call_extra.get("size") or "").strip()
        if not size and size_hint and not (intent.exact_size or intent.aspect_ratio or intent.resolution):
            size = str(size_hint).strip()
        if not size:
            size = default_size
        aspect_ratio = intent.aspect_ratio or _aspect_from_size(size)
        resolution = intent.resolution or ""
        extra_body = deepcopy(self.extra_body if settings is None else settings.extra_body)
        if settings is not None:
            extra_body.pop("messages", None)
        extra_body.update(call_extra)
        for control_key in ("model", "size", "messages"):
            extra_body.pop(control_key, None)
        thinking_level = str(
            extra_body.pop("thinking_level", None)
            or (settings.thinking_level if settings is not None else self.thinking_level)
            or ""
        )
        image_size = _gemini_image_size(size, resolution)
        return final_model, size, aspect_ratio, image_size, thinking_level, extra_body

    # -- HTTP 请求 -----------------------------------------------------------

    async def _post(self, *, model: str, payload: dict) -> tuple[list[bytes], list[str]]:
        try:
            return await self._post_once(model=model, payload=payload)
        except (aiohttp.ClientError, TimeoutError) as exc:
            # 创建请求发出后连接中断或超时：无法确认服务商是否已经受理并计费，
            # 不换 Key 重发，直接停链。
            logger.warning(
                "Gemini 原生接口网络错误 %s 发生在创建请求上，无法确认是否已受理，不重发",
                type(exc).__name__,
            )
            detail = safe_error_detail(exc, secrets=self._key_pool())
            raise AcceptedThenFailedError(
                f"创建请求因 {type(exc).__name__} 中断：{detail}；无法确认服务商是否已经受理并开始计费；"
                "为避免同一请求被创建两次，不会自动重发，请到服务商后台核对"
            ) from exc

    async def _post_once(self, *, model: str, payload: dict) -> tuple[list[bytes], list[str]]:
        session = await self._session_get()
        cap = image_json_response_cap(self._image_max_bytes, 1)
        key = self._next_key()
        tried_keys = {key}
        attempt = 0
        while True:
            headers = {
                "x-goog-api-key": key,
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            }
            async with session.post(
                self._endpoint(model), headers=headers, json=payload,
                proxy=self.proxy_url or None, timeout=self._request_timeout(),
                allow_redirects=False,
            ) as resp:
                try:
                    body, oversized = await read_capped(resp, cap)
                except Exception as exc:
                    self._handle_key_status(key, resp.status)
                    detail = safe_error_detail(exc, secrets=self._key_pool())
                    raise AcceptedThenFailedError(
                        f"HTTP {resp.status} 响应正文读取失败：{detail}；"
                        "无法确认创建结果，不会重发，会继续换下一家（这家可能已计费）；请到服务商后台核对"
                    ) from exc
                if not 200 <= resp.status < 300:
                    self._handle_key_status(key, resp.status)
                    detail = _gemini_error_detail(body, secrets=self._key_pool())
                    if oversized:
                        cause = ValueError(f"HTTP {resp.status}: 错误响应超过 {cap // (1024 * 1024)} MB，已中止读取")
                        raise AcceptedThenFailedError(
                            f"{cause}；{detail}；缺少完整未创建拒绝证据，不会重发，会继续换下一家（这家可能已计费）"
                        ) from cause
                    error = RuntimeError(f"HTTP {resp.status}: {detail}")
                    if resp.status in KEY_RETRY_STATUSES and attempt < self.max_retries:
                        candidate = self._rotate_key(key)
                        if candidate != key and candidate not in tried_keys:
                            key = candidate
                            tried_keys.add(key)
                            attempt += 1
                            continue
                    raise error
                if oversized:
                    raise AcceptedThenFailedError(
                        f"Gemini 响应超过 {cap // (1024 * 1024)} MB，已中止读取；"
                        "服务商已经受理，会继续换下一家（这家可能已计费）"
                    )
                try:
                    parsed = json.loads(body) if body else {}
                except Exception as exc:
                    detail = safe_error_detail(exc, secrets=self._key_pool())
                    raise AcceptedThenFailedError(
                        f"服务商已受理，但 Gemini 响应解析失败：{detail}；不会重发，会继续换下一家（这家可能已计费）"
                    ) from exc
                return parse_gemini_response(parsed)

    # -- 图片保存 ------------------------------------------------------------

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

    def _absolutize_ref(self, ref: str) -> str:
        text = str(ref or "").strip()
        if not text or text.startswith(("data:image/", "http://", "https://")):
            return text
        split = urlsplit(self.base_url)
        origin = f"{split.scheme}://{split.netloc}" if split.scheme and split.netloc else ""
        if text.startswith("//"):
            return f"{split.scheme}:{text}" if split.scheme else f"https:{text}"
        if origin:
            return urljoin(origin + "/", text.lstrip("/"))
        return urljoin(self.base_url.rstrip("/") + "/", text.lstrip("/"))

    def _save_bytes(self, raw: bytes, *, model: str, size: str) -> ImageResult:
        validate_image_bytes(raw, self._image_max_bytes)
        if is_placeholder_image(raw):
            logger.warning("[GeminiNative] 服务商返回了占位图（%dB），丢弃", len(raw))
            raise RuntimeError(IMAGE_PLACEHOLDER_MESSAGE)
        log_size_mismatch(logger, raw, requested_size=size, source="GeminiNative")
        mime, ext = guess_image_mime_and_ext(raw)
        return ImageResult(data=raw, mime=mime, ext=ext, size=size, model=model)

    async def _save_all(
        self, images: list[bytes], refs: list[str], *, model: str, size: str,
    ) -> ImageResult:
        last_error: Exception | None = None
        for raw in images:
            try:
                return self._save_bytes(raw, model=model, size=size)
            except Exception as exc:
                last_error = exc
        for ref in refs:
            abs_ref = self._absolutize_ref(ref)
            try:
                if abs_ref.startswith("data:image/"):
                    raw = decode_base64_image(abs_ref, validate=False, max_bytes=self._image_max_bytes)
                elif abs_ref.startswith(("http://", "https://")):
                    raw = await self._download(abs_ref)
                else:
                    raise RuntimeError(f"unsupported image reference: {abs_ref[:80]!r}")
                return self._save_bytes(raw, model=model, size=size)
            except Exception as exc:
                last_error = exc
        detail = safe_error_detail(last_error, secrets=self._key_pool()) if last_error else "响应里没有解析到图片"
        raise AcceptedThenFailedError(
            f"Gemini 图片保存失败：{detail}；服务商已经返回结果，"
            "但本地保存图片失败，会继续换下一家（这家可能已计费）"
        ) from last_error

    async def _run(
        self, prompt: str, ref_images: list[tuple[bytes, str]], *,
        intent, size_hint, model, extra, model_options,
    ) -> list[ImageResult]:
        final_model, size, aspect_ratio, image_size, thinking_level, extra_body = self._resolve(
            model=model, extra=extra, model_options=model_options, intent=intent, size_hint=size_hint,
        )
        payload = build_gemini_payload(
            prompt, ref_images,
            aspect_ratio=aspect_ratio, image_size=image_size,
            thinking_level=thinking_level, extra_body=extra_body,
        )
        images, refs = await self._post(model=final_model, payload=payload)
        if not images and not refs:
            raise AcceptedThenFailedError(
                "Gemini 响应里没有图片（可能被安全策略拦截，或模型只返回了文字）；"
                "请求已经发出、可能已经计费，会继续换下一家（这家可能已计费）"
            )
        result = await self._save_all(images, refs, model=final_model, size=size)
        return [result]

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
        return await self._run(
            prompt, [],
            intent=intent, size_hint=size_hint, model=model, extra=extra, model_options=model_options,
        )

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
        ref_images: list[tuple[bytes, str]] = []
        for path in images:
            data = Path(path).read_bytes()
            mime, _ext = guess_image_mime_and_ext(data)
            ref_images.append((data, mime))
        return await self._run(
            prompt, ref_images,
            intent=intent, size_hint=size_hint, model=model, extra=extra, model_options=model_options,
        )
