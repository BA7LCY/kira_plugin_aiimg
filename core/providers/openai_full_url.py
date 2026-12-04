"""使用配置的完整 REST 地址调用图片生成与编辑接口。"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from copy import deepcopy
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import aiohttp

from ..http import (
    backoff_delay, current_session, image_json_response_cap, read_capped,
    retry_after_seconds, safe_error_detail,
)
from ..logbook import get_logger
from ..image_format import (
    guess_image_mime_and_ext,
    is_placeholder_image,
    log_size_mismatch,
    validate_image_bytes,
)
from ..net import URLFetchPolicy, ensure_peer_allowed, ensure_url_allowed
from ..output_spec import OutputIntent, size_from_ratio_and_resolution
from ..sizes import normalize_size_text
from .base import (
    IMAGE_PLACEHOLDER_MESSAGE,
    IMAGE_EDIT_UNSUPPORTED_MESSAGE,
    IMAGE_EDIT_INPUT_REQUIRED_MESSAGE,
    AcceptedThenFailedError,
    ImageBackend,
    ImageResult,
    KeyPoolMixin,
    ProviderSettings,
    KEY_RETRY_STATUSES,
    StopProviderChain,
    created_state_unknown,
    model_settings_view,
)

logger = get_logger("provider.full_url")


def _looks_like_pixels(value: str | None) -> bool:
    return bool(re.fullmatch(r"\d{2,5}x\d{2,5}", str(value or "").strip()))


def _is_valid_data_image_ref(raw: str) -> bool:
    if not raw or not raw.startswith("data:image/"):
        return False
    head, _, _ = raw.partition(",")
    if ";" not in head:
        return False
    if "base64" not in head:
        return False
    return len(raw) >= 64


def _extract_image_ref(obj, depth: int = 0) -> str | None:
    """在服务商 JSON 响应的已知字段中递归查找图片 URL 或 base64 引用。"""
    if depth > 8:
        return None
    if isinstance(obj, str):
        if obj.startswith(("http://", "https://", "data:image/", "base64://")):
            return obj
        return None
    if isinstance(obj, dict):
        for key in (
            "data",
            "url",
            "output",
            "b64_json",
            "image_url",
            "image",
            "src",
            "uri",
            "link",
            "final_image_url",
            "fifeUrl",
            "finalUrl",
            "fife",
            "images",
            "image_urls",
            "attachments",
            "media",
            "result",
            "response",
        ):
            value = obj.get(key)
            if value is None:
                continue
            if isinstance(value, str):
                if value.startswith(("http://", "https://", "data:image/", "base64://")):
                    return value
                continue
            found = _extract_image_ref(value, depth + 1)
            if found:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _extract_image_ref(item, depth + 1)
            if found:
                return found
    return None


def build_edit_multipart_fields(
    payload: dict,
    images: list[Path],
    *, model_options: dict | None = None,
) -> list[tuple[str, object, dict]]:
    """按“先图片、后文字”的顺序排列编辑请求的表单字段。

    返回 (字段名, 值, add_field 参数) 三元组列表，图片文件字段在前。
    传入模型选项时，字典/列表字段按 JSON 编码；None 保留旧的字符串化路径。
    """
    fields: list[tuple[str, object, dict]] = []
    for index, path in enumerate(images, start=1):
        data = Path(path).read_bytes()
        mime, ext = guess_image_mime_and_ext(data)
        fields.append(
            (
                "image",
                data,
                {"filename": f"image_{index}.{ext}", "content_type": mime},
            )
        )
    for key, value in payload.items():
        if model_options is not None and isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        fields.append((str(key), str(value), {}))
    return fields


def build_edit_multipart(
    payload: dict, images: list[Path], *, model_options: dict | None = None,
) -> aiohttp.FormData:
    """用排好序的字段构造 multipart 表单（图片在前、文字在后）。"""
    form = aiohttp.FormData()
    options_kwargs = {"model_options": model_options} if model_options is not None else {}
    for name, value, options in build_edit_multipart_fields(payload, images, **options_kwargs):
        form.add_field(name, value, **options)
    return form


class OpenAIFullURLBackend(KeyPoolMixin, ImageBackend):
    """向配置端点发送 JSON，必要时用表单兼容编辑，并解析返回图片。"""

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
        self.timeout = int(settings.timeout or 600)
        self.max_retries = settings.max_retries
        self.default_model = str(settings.model or "").strip()
        self.default_size = normalize_size_text(str(settings.default_size or "1024x1024"))
        self.extra_body = dict(settings.extra_body or {})
        self.proxy_url = str(settings.proxy_url or "").strip() or None
        self.full_generate_url = str(settings.full_generate_url or "").strip()
        self.full_edit_url = str(settings.full_edit_url or "").strip()
        self.edit_model = str(settings.edit_model or "").strip()
        self._policy = policy or URLFetchPolicy()
        self._init_key_pool(settings)

    # -- 共享会话 ------------------------------------------------------------

    def _request_timeout(self) -> aiohttp.ClientTimeout:
        """单次请求超时：沿用插件配置的总超时，不依赖共享会话的默认值。"""
        return aiohttp.ClientTimeout(total=max(1, int(self.timeout)))

    async def _session_get(self) -> aiohttp.ClientSession:
        """复用进程内共享会话，不再为每个服务商单独建连接池。"""
        logger.debug("完整地址接口复用共享会话")
        return await current_session()

    async def close(self) -> None:
        """共享会话由插件统一关闭，服务商这里只保留空实现。"""
        logger.debug("完整地址接口关闭：共享会话由插件统一管理，此处不关闭")

    def _headers(self, key: str) -> dict:
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _form_headers(self, key: str) -> dict:
        """表单请求只带认证头，multipart 的 Content-Type 交给 aiohttp 生成。

        原先复用 _headers 会把正文是 multipart 的请求声明成 application/json，
        严格校验 Content-Type 的服务会直接拒收，编辑功能因此不可用。
        """
        headers: dict[str, str] = {}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _key_pool(self) -> list[str]:
        return [k for k in (self.settings.api_keys or []) if str(k).strip()]

    def _key_logger(self):
        return logger

    def _next_key(self) -> str:
        return self._pick_key()

    async def _post_json(self, url: str, payload: dict) -> dict | str:
        try:
            return await self._post_json_once(url, payload)
        except (aiohttp.ClientError, TimeoutError, asyncio.TimeoutError) as exc:
            # 创建请求发出后连接中断、超时或读响应失败：无法确认服务商是否已经
            # 受理并开始计费，因此不换 Key 重发，直接停链（PRV-R1-003）。
            logger.warning(
                "完整地址接口网络错误 %s 发生在创建请求上，无法确认是否已受理，不重发",
                type(exc).__name__,
            )
            detail = safe_error_detail(exc, secrets=self._key_pool())
            raise AcceptedThenFailedError(
                f"创建请求因 {type(exc).__name__} 中断：{detail}；无法确认服务商是否已经受理并开始计费；"
                "为避免同一请求被创建两次，不会自动重发，请到服务商后台核对"
            ) from exc

    async def _post_json_once(self, url: str, payload: dict) -> dict | str:
        session = await self._session_get()
        key = self._next_key()
        tried_keys = {key}
        attempt = 0
        while True:
            async with session.post(
                url, headers=self._headers(key), json=payload,
                proxy=self.proxy_url or None, timeout=self._request_timeout(),
                allow_redirects=False,
            ) as resp:
                ctype = resp.headers.get("Content-Type", "").lower()
                body_cap = (
                    self._image_cap() if ctype.startswith("image/")
                    else image_json_response_cap(self._image_cap(), payload.get("n", 1))
                )
                try:
                    body, oversized = await read_capped(resp, body_cap)
                except Exception as exc:
                    self._handle_key_status(key, resp.status)
                    detail = safe_error_detail(exc, secrets=self._key_pool())
                    raise AcceptedThenFailedError(
                        f"HTTP {resp.status} 响应正文读取失败：{detail}；"
                        "无法确认创建结果，不会重发，会继续换下一家（这家可能已计费）；请到服务商后台核对"
                    ) from exc
                if not 200 <= resp.status < 300:
                    self._handle_key_status(key, resp.status)
                    detail = safe_error_detail(body, secrets=self._key_pool())
                    if oversized:
                        cause = ValueError(f"HTTP {resp.status}: 错误响应超过 {body_cap // (1024 * 1024)} MB，已中止读取")
                        raise AcceptedThenFailedError(
                            f"{cause}；{detail}；缺少完整未创建拒绝证据，不会重发，会继续换下一家（这家可能已计费）"
                        ) from cause
                    error = RuntimeError(f"HTTP {resp.status}: {detail}")
                    if (
                        resp.status in {400, 422} and payload.get("size")
                        and payload.get("size") != "auto" and "size" in detail.lower()
                    ):
                        # 明确尺寸拒绝才修改参数；保持当前Key，不重复原请求。
                        logger.warning("完整地址接口不接受尺寸，改用 auto 重试")
                        payload["size"] = "auto"
                        continue
                    if resp.status in KEY_RETRY_STATUSES and attempt < self.max_retries:
                        candidate = self._rotate_key(key)
                        if candidate != key and candidate not in tried_keys:
                            retry_after = retry_after_seconds(resp.headers.get("Retry-After"))
                            delay = retry_after if retry_after is not None else backoff_delay(attempt)
                            attempt += 1
                            key = candidate
                            tried_keys.add(key)
                            logger.warning(
                                "完整地址接口 HTTP %s，第 %d/%d 次重试，等 %.1f 秒，响应 %dB",
                                resp.status, attempt, self.max_retries, delay, len(body),
                            )
                            await asyncio.sleep(delay)
                            continue
                    if created_state_unknown(resp.status):
                        logger.warning(
                            "完整地址接口 HTTP %s 无法确认是否已受理，不重发，继续换下一家，响应 %dB",
                            resp.status, len(body),
                        )
                        raise AcceptedThenFailedError(
                            f"{error}；无法确认这次请求是否已经受理并开始计费；"
                            "不会重发，会继续换下一家（这家可能已计费）；请到服务商后台核对"
                        ) from error
                    logger.warning("完整地址接口 HTTP %s 最终失败，响应 %dB", resp.status, len(body))
                    raise error
                try:
                    if oversized:
                        raise ValueError(f"完整地址接口响应超过 {body_cap // (1024 * 1024)} MB，已中止读取")
                    if ctype.startswith("image/"):
                        validate_image_bytes(body, self._image_cap())
                        return body
                    return json.loads(body) if body else {}
                except Exception as exc:
                    detail = safe_error_detail(exc, secrets=self._key_pool())
                    raise AcceptedThenFailedError(
                        f"服务商已受理，但完整地址图片响应解析失败：{detail}；不会重发，会继续换下一家（这家可能已计费）"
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
        cap = self._image_cap()
        if oversized:
            raise ValueError(f"图片超过 {cap // (1024 * 1024)} MB")
        validate_image_bytes(data, cap)
        return data

    def _rewrite_loopback_ref(self, raw: str, endpoint: str) -> str:
        """将 127.0.0.1、localhost、0.0.0.0 引用改写到配置端点的协议、主机与端口。"""
        try:
            target = urlsplit(raw)
            if target.hostname not in ("127.0.0.1", "localhost", "0.0.0.0"):
                return raw
            base = urlsplit(endpoint)
            host = base.hostname or ""
            port = base.port
            netloc = host if not port else f"{host}:{port}"
            return urlunsplit((base.scheme or "http", netloc, target.path or "/", target.query, ""))
        except Exception:
            return raw

    async def _save_ref(self, raw: str, endpoint: str, model: str, size: str) -> ImageResult:
        if raw.startswith("data:image/") or raw.startswith("base64://"):
            if raw.startswith("base64://"):
                raw = raw[len("base64://") :]
            else:
                _, _, b64 = raw.partition(",")
                raw = b64
            try:
                data = base64.b64decode(raw)
            except Exception as exc:
                raise RuntimeError("provider returned invalid base64 image") from exc
            validate_image_bytes(data, self._image_cap())
        elif raw.startswith("http://") or raw.startswith("https://"):
            data = await self._download(raw)
        elif raw.startswith("/"):
            data = await self._download(self._rewrite_loopback_ref(raw, endpoint))
        else:
            raise RuntimeError("provider response contains no readable image reference")
        if is_placeholder_image(data):
            logger.warning("[FullURL] 服务商返回了占位图（%dB），丢弃", len(data))
            raise RuntimeError(IMAGE_PLACEHOLDER_MESSAGE)
        log_size_mismatch(logger, data, requested_size=size, source="FullURL")
        mime, ext = guess_image_mime_and_ext(data)
        return ImageResult(data=data, mime=mime, ext=ext, size=size, model=model)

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
        # 首次 await 前快照预设和单次 JSON，连接默认值不变；
        # model_options 为 None 时保留旧路径，端点、网络和密钥仍由同一连接持有。
        model_options = deepcopy(model_options) if model_options is not None else None
        settings = model_settings_view(self.settings, model_options) if model_options is not None else None
        call_extra = deepcopy(extra or {})
        default_model = self.default_model if settings is None else settings.model
        default_size = self.default_size if settings is None else normalize_size_text(str(settings.default_size or "1024x1024"))
        if not self.full_generate_url:
            raise RuntimeError("provider has no full_generate_url configured")
        final_model = str(model or default_model or "").strip()
        final_size = normalize_size_text(size_hint) or default_size
        if not _looks_like_pixels(final_size):
            final_size = default_size
        if intent and intent.exact_size:
            final_size = intent.exact_size
        elif intent and intent.aspect_ratio:
            selected = size_from_ratio_and_resolution(
                intent.aspect_ratio,
                intent.resolution,
                default_size=default_size,
            )
            if selected:
                final_size = selected

        payload = {
            "model": final_model,
            "prompt": prompt,
            "size": final_size,
        }
        payload.update(deepcopy(self.extra_body if settings is None else settings.extra_body))
        if settings is not None:
            payload["prompt"] = prompt
            if model or final_model:
                payload["model"] = final_model
            if size_hint or intent and (intent.exact_size or intent.aspect_ratio or intent.resolution):
                payload["size"] = final_size
        payload.update(call_extra)
        if settings is not None:
            final_model = str(payload.get("model") or "").strip()
            payload["model"] = final_model
            final_size = str(payload.get("size") or final_size).strip()

        resp = await self._post_json(self.full_generate_url, payload)
        if settings is not None:
            final_size = str(payload.get("size") or final_size).strip()
        if isinstance(resp, bytes):
            mime, ext = guess_image_mime_and_ext(resp)
            return [ImageResult(data=resp, mime=mime, ext=ext, size=final_size, model=final_model)]

        # 服务商已经返回 2xx 结果：从这一步起图片已经生成并可能计费，
        # 解析或下载失败也不再对同一家重发，换下一家继续（这一家可能已计费）。
        try:
            raw = _extract_image_ref(resp)
            if raw is None:
                raise RuntimeError("provider response does not contain an image reference")
            result = await self._save_ref(raw, self.full_generate_url, final_model, final_size)
        except StopProviderChain:
            raise
        except Exception as exc:
            detail = safe_error_detail(exc, secrets=self._key_pool())
            logger.warning("完整地址接口已返回结果，但取图失败：%s", detail)
            raise AcceptedThenFailedError(
                f"服务商已经返回结果，但本地解析或下载图片失败：{detail}；"
                "会继续换下一家（这家可能已计费），请查看任务和平台记录"
            ) from exc
        return [result]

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
        # 首次 await 前快照预设和单次 JSON，连接默认值不变；
        # model_options 为 None 时保留旧路径，端点、网络和密钥仍由同一连接持有。
        model_options = deepcopy(model_options) if model_options is not None else None
        settings = model_settings_view(self.settings, model_options) if model_options is not None else None
        call_extra = deepcopy(extra or {})
        default_model = self.default_model if settings is None else settings.model
        default_size = self.default_size if settings is None else normalize_size_text(str(settings.default_size or "1024x1024"))
        supports_edit = self.supports_edit if settings is None else settings.supports_edit
        if not supports_edit:
            raise RuntimeError(IMAGE_EDIT_UNSUPPORTED_MESSAGE)
        if not images:
            raise ValueError(IMAGE_EDIT_INPUT_REQUIRED_MESSAGE)
        if settings is not None and not self.full_edit_url:
            raise RuntimeError("provider has no full_edit_url configured")
        endpoint = self.full_edit_url or self.full_generate_url
        if not endpoint:
            raise RuntimeError("provider has no full_edit_url / full_generate_url configured")

        edit_model = self.edit_model if settings is None else settings.model or settings.edit_model
        final_model = str(model or edit_model or default_model or "").strip()
        final_size = normalize_size_text(size_hint) or default_size
        if not _looks_like_pixels(final_size):
            final_size = default_size
        if intent and intent.exact_size:
            final_size = intent.exact_size
        elif intent and intent.aspect_ratio:
            selected = size_from_ratio_and_resolution(
                intent.aspect_ratio,
                intent.resolution,
                default_size=default_size,
            )
            if selected:
                final_size = selected

        image_data_urls = await asyncio.to_thread(
            lambda: [_data_url_of(Path(path).read_bytes()) for path in images]
        )

        payload = {
            "model": final_model,
            "prompt": prompt,
            "size": final_size,
        }
        payload.update(deepcopy(self.extra_body if settings is None else settings.extra_body))
        if settings is not None:
            payload["prompt"] = prompt
            if model or final_model:
                payload["model"] = final_model
            if size_hint or intent and (intent.exact_size or intent.aspect_ratio or intent.resolution):
                payload["size"] = final_size
        payload.update(call_extra)
        if settings is not None:
            final_model = str(payload.get("model") or "").strip()
            payload["model"] = final_model
            final_size = str(payload.get("size") or final_size).strip()

        # 优先尝试既有 JSON 图片字段，遇 400/415/422 标记再换形状或回退 multipart。
        # 多图编辑时只保留能携带全部参考图的形状：单 image/image_url 只装第一张，
        # 被服务接受就会静默丢掉其余输入，编辑语义与人物约束随之丢失（PRV-R1-007）。
        json_shapes = [
            {"image": image_data_urls[0]},
            {"images": image_data_urls},
            {"image_url": image_data_urls[0]},
            {"object_refs": [{"url": u, "type": "image_url"} for u in image_data_urls]},
        ]
        if len(image_data_urls) > 1:
            json_shapes = [
                shape for shape in json_shapes
                if "image" not in shape and "image_url" not in shape
            ]
        resp = None
        last_error: Exception | None = None
        for shape in json_shapes:
            # 字典插入顺序保持图片字段在前，setdefault 只补未出现的字段；
            # 即使 payload 含同名项，也不覆盖当前 shape 的既有图片字段。
            trial = deepcopy(shape)
            for key, value in payload.items():
                trial.setdefault(key, deepcopy(value))
            try:
                resp = await self._post_json(endpoint, trial)
                if settings is not None:
                    final_size = str(trial.get("size") or final_size).strip()
                last_error = None
                break
            except RuntimeError as exc:
                last_error = exc
                message = str(exc)
                if re.match(r"^HTTP (?:400|415|422)(?::|\s|$)", message) is None:
                    break
        if resp is None:
            if last_error is not None and re.match(
                r"^HTTP (?:400|415|422)(?::|\s|$)", str(last_error)
            ) is None:
                raise last_error
            options_kwargs = {"model_options": model_options} if model_options is not None else {}
            return await self._edit_multipart(
                endpoint, payload, images, final_model, final_size, **options_kwargs
            )

        if isinstance(resp, bytes):
            mime, ext = guess_image_mime_and_ext(resp)
            return [ImageResult(data=resp, mime=mime, ext=ext, size=final_size, model=final_model)]
        # 与 generate 同理：已经拿到 2xx 结果，取图失败也不再对同一家重发，换下一家继续。
        try:
            raw = _extract_image_ref(resp)
            if raw is None:
                raise RuntimeError("provider response does not contain an image reference")
            result = await self._save_ref(raw, endpoint, final_model, final_size)
        except StopProviderChain:
            raise
        except Exception as exc:
            detail = safe_error_detail(exc, secrets=self._key_pool())
            logger.warning("完整地址接口已返回编辑结果，但取图失败：%s", detail)
            raise AcceptedThenFailedError(
                f"服务商已经返回结果，但本地解析或下载图片失败：{detail}；"
                "会继续换下一家（这家可能已计费），请查看任务和平台记录"
            ) from exc
        return [result]

    async def _edit_multipart(
        self,
        endpoint: str,
        payload: dict,
        images: list[Path],
        model: str,
        size: str,
        *, model_options: dict | None = None,
    ) -> list[ImageResult]:
        session = await self._session_get()
        # 表单里图片文件字段排在提示词等文字字段之前，见 build_edit_multipart_fields。
        options_kwargs = {"model_options": model_options} if model_options is not None else {}
        form = build_edit_multipart(payload, images, **options_kwargs)
        key = self._next_key()
        try:
            async with session.post(
                endpoint, headers=self._form_headers(key), data=form,
                proxy=self.proxy_url or None, timeout=self._request_timeout(),
                allow_redirects=False,
            ) as resp:
                ctype = resp.headers.get("Content-Type", "").lower()
                body_cap = (
                    self._image_cap() if ctype.startswith("image/")
                    else image_json_response_cap(self._image_cap(), payload.get("n", 1))
                )
                try:
                    body, oversized = await read_capped(resp, body_cap)
                except Exception as exc:
                    self._handle_key_status(key, resp.status)
                    detail = safe_error_detail(exc, secrets=self._key_pool())
                    raise AcceptedThenFailedError(
                        f"HTTP {resp.status} 响应正文读取失败：{detail}；"
                        "无法确认创建结果，不会重发，会继续换下一家（这家可能已计费）；请到服务商后台核对"
                    ) from exc
                if not 200 <= resp.status < 300:
                    self._handle_key_status(key, resp.status)
                    detail = safe_error_detail(body, secrets=self._key_pool())
                    if oversized:
                        cause = ValueError(f"HTTP {resp.status}: 错误响应超过 {body_cap // (1024 * 1024)} MB，已中止读取")
                        raise AcceptedThenFailedError(
                            f"{cause}；{detail}；缺少完整未创建拒绝证据，不会重发，会继续换下一家（这家可能已计费）"
                        ) from cause
                    error = RuntimeError(f"HTTP {resp.status}: {detail}")
                    if created_state_unknown(resp.status):
                        raise AcceptedThenFailedError(
                            f"{error}；无法确认表单请求是否已经受理并开始计费；"
                            "不会重发，会继续换下一家（这家可能已计费）；请到服务商后台核对"
                        ) from error
                    raise error
                try:
                    if oversized:
                        raise ValueError(f"完整地址接口响应超过 {body_cap // (1024 * 1024)} MB，已中止读取")
                    if ctype.startswith("image/"):
                        validate_image_bytes(body, self._image_cap())
                        mime, ext = guess_image_mime_and_ext(body)
                        return [ImageResult(data=body, mime=mime, ext=ext, size=size, model=model)]
                    parsed = json.loads(body) if body else {}
                except Exception as exc:
                    detail = safe_error_detail(exc, secrets=self._key_pool())
                    raise AcceptedThenFailedError(
                        f"服务商已受理，但完整地址表单响应解析失败：{detail}；不会重发，会继续换下一家（这家可能已计费）"
                    ) from exc
        except (aiohttp.ClientError, TimeoutError, asyncio.TimeoutError) as exc:
            detail = safe_error_detail(exc, secrets=self._key_pool())
            raise AcceptedThenFailedError(
                f"表单创建请求因 {type(exc).__name__} 中断：{detail}；"
                "无法确认是否已经受理并开始计费，不会重发，会继续换下一家（这家可能已计费）；请到服务商后台核对"
            ) from exc
        # 表单回退已经拿到 2xx 结果，取图失败同样不对同一家重发，换下一家继续。
        try:
            raw = _extract_image_ref(parsed)
            if raw is None:
                raise RuntimeError("provider response does not contain an image reference")
            result = await self._save_ref(raw, endpoint, model, size)
        except StopProviderChain:
            raise
        except Exception as exc:
            detail = safe_error_detail(exc, secrets=self._key_pool())
            logger.warning("完整地址接口表单回退已返回结果，但取图失败：%s", detail)
            raise AcceptedThenFailedError(
                f"服务商已经返回结果，但本地解析或下载图片失败：{detail}；"
                "会继续换下一家（这家可能已计费），请查看任务和平台记录"
            ) from exc
        return [result]


def _data_url_of(data: bytes) -> str:
    from ..image_format import image_data_url

    return image_data_url(data)
