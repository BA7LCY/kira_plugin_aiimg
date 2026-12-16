"""通过 OpenAI chat-completions HTTP 接口生成或编辑图片。

面向在对话内容中返回图片的网关，解析 Markdown ![](...)、data:image/...
及工具调用等图片引用，由 aiohttp 处理 JSON 与 SSE。用户消息只通过
可见的 prompt_template（默认 {{prompt}}）组装，不额外追加隐藏提示词。
"""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import math
import re
from copy import deepcopy
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

import aiohttp

from ..http import (
    backoff_delay, current_session, image_json_response_cap, read_capped,
    retry_after_seconds, safe_error_detail,
)
from ..logbook import get_logger
from ..image_format import (
    decode_base64_image,
    guess_image_mime_and_ext,
    image_data_url,
    is_placeholder_image,
    log_size_mismatch,
    validate_image_bytes,
)
from ..net import URLFetchPolicy, ensure_peer_allowed, ensure_url_allowed
from ..output_spec import OutputIntent, is_gpt_image_2_model
from ..prompt import render_template
from ..sizes import normalize_size_text
from .base import (
    IMAGE_PLACEHOLDER_MESSAGE,
    IMAGE_MODEL_REQUIRED_MESSAGE,
    IMAGE_EDIT_UNSUPPORTED_MESSAGE,
    IMAGE_EDIT_INPUT_REQUIRED_MESSAGE,
    AcceptedThenFailedError,
    ImageBackend,
    ImageResult,
    KeyPoolMixin,
    ProviderSettings,
    UNCREATED_STATUSES,
    KEY_RETRY_STATUSES,
    StopProviderChain,
    created_state_unknown,
    model_settings_view,
)
from .openai_compat import OpenAICompatBackend, normalize_openai_compat_base_url

_MARKDOWN_IMAGE_RE = re.compile(r"!\[.*?\]\((.*?)\)")
_DATA_IMAGE_RE = re.compile(r"(data:image/[^\s)]+)")
_HTML_IMG_RE = re.compile(r'<img[^>]*src=["\']([^"\'>]+)["\']', re.IGNORECASE)
_IMAGE_URL_RE = re.compile(
    r"(https?://[^\s<>\"')\]]+?\.(?:png|jpg|jpeg|webp|gif)(?:\?[^\s<>\"')\]]*)?)",
    re.IGNORECASE,
)
_JSON_URL_FIELD_RE = re.compile(
    r'"(?:image_url|imageUrl|url|image|src|uri|link|href|fifeUrl|fife_url|final_image_url|origin_image_url)"\s*:\s*"([^"]+)"'
)
_BASE64_PREFIX_RE = re.compile(r"^(?:b64|base64)\s*:\s*", re.IGNORECASE)
_LOCAL_MEDIA_HOSTS = {"0.0.0.0", "127.0.0.1", "localhost", "host.docker.internal"}

# 这些错误标记触发同一连接内的协议回退，改用 Images API；
# 它们只是已有的判断规则，不代表对模型能力的完整检测。
_FALLBACK_MARKERS = (
    "unsupported protocol scheme",
    "unsupported url scheme",
    "get file base64 from url",
    "image_url is required",
    "does not support chat completions",
    "chat completions not supported",
    "not a chat model",
    "image generation model",
    "does not support chat",
    "use images api",
    "images/generations",
)
_REQUEST_MODE_ALIASES = {
    "auto": "auto",
    "stream": "stream",
    "non_stream": "non_stream",
    "non-stream": "non_stream",
    "nonstream": "non_stream",
    "non stream": "non_stream",
}


def _normalize_request_mode(value: object) -> str:
    if isinstance(value, bool):
        return "stream" if value else "non_stream"
    text = str(value or "").strip().lower()
    if not text:
        return ""
    return _REQUEST_MODE_ALIASES.get(text, "")


def _looks_like_video_url(url: str) -> bool:
    u = (url or "").strip().lower()
    if not u.startswith(("http://", "https://")):
        return False
    if any(ext in u for ext in (".mp4", ".webm", ".mov")):
        return True
    return "generated_video" in u


def _looks_like_relative_media_ref(ref: str) -> bool:
    s = str(ref or "").strip()
    if not s or s.startswith(("data:image/", "http://", "https://", "file://")):
        return False
    if "://" in s:
        return False
    lowered = s.lower()
    return any(ext in lowered for ext in (".png", ".jpg", ".jpeg", ".webp", ".gif"))


def _is_local_media_host(host: str) -> bool:
    h = str(host or "").strip().lower()
    if not h:
        return False
    if h in _LOCAL_MEDIA_HOSTS or h.endswith(".localhost") or h.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return False
    return bool(ip.is_loopback or ip.is_private or ip.is_link_local)


def _rewrite_local_media_url(ref: str, *, base_url: str) -> str:
    s = str(ref or "").strip()
    if not s:
        return ""
    try:
        parts = urlsplit(s)
    except Exception:
        return s
    if not parts.scheme or not parts.netloc or not _is_local_media_host(parts.hostname or ""):
        return s
    base_parts = urlsplit(str(base_url or "").strip())
    if not base_parts.hostname:
        return s
    host = base_parts.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return urlunsplit(
        (
            parts.scheme or base_parts.scheme or "http",
            netloc,
            parts.path or "/",
            parts.query,
            parts.fragment,
        )
    )


def _decode_base64_bytes(text: str) -> bytes:
    s = re.sub(r"\s+", "", str(text or "").strip())
    if not s:
        return b""
    candidates = [s, s.replace("-", "+").replace("_", "/")]
    for cand in candidates:
        pad = "=" * ((4 - len(cand) % 4) % 4)
        try:
            raw = base64.b64decode(cand + pad, validate=False)
            if raw:
                return raw
        except Exception:
            continue
    try:
        raw = base64.urlsafe_b64decode(s + ("=" * ((4 - len(s) % 4) % 4)))
        if raw:
            return raw
    except Exception:
        pass
    return b""


def _guess_mime_from_magic(image_bytes: bytes) -> str | None:
    if len(image_bytes) >= 3 and image_bytes[0:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if len(image_bytes) >= 8 and image_bytes[0:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if len(image_bytes) >= 6 and (image_bytes[0:6] == b"GIF87a" or image_bytes[0:6] == b"GIF89a"):
        return "image/gif"
    if (
        len(image_bytes) >= 12
        and image_bytes[0:4] == b"RIFF"
        and image_bytes[8:12] == b"WEBP"
    ):
        return "image/webp"
    return None


def _is_valid_data_image_ref(ref: str) -> bool:
    s = str(ref or "").strip()
    if not s.startswith("data:image/"):
        return False
    if "," not in s:
        return False
    _header, b64 = s.split(",", 1)
    b64 = re.sub(r"\s+", "", (b64 or "").strip())
    if not b64 or b64 == "...":
        return False
    if len(b64) < 16:
        return False
    if not re.fullmatch(r"[A-Za-z0-9+/=_-]+", b64[:2048]):
        return False
    if len(b64) < 128:
        raw = _decode_base64_bytes(b64)
        if not raw or not _guess_mime_from_magic(raw):
            return False
    return True


def _base64_to_data_image_ref(text: str) -> str | None:
    s = (text or "").strip().strip('"').strip("'")
    s = _BASE64_PREFIX_RE.sub("", s).strip()
    s = re.sub(r"\s+", "", s)
    if len(s) < 128:
        return None
    raw = _decode_base64_bytes(s)
    if not raw:
        return None
    mime = _guess_mime_from_magic(raw)
    if not mime:
        return None
    return f"data:{mime};base64,{base64.b64encode(raw).decode()}"


def _strip_markdown_target(target: str) -> str | None:
    s = (target or "").strip()
    if not s:
        return None
    if s.startswith("<") and ">" in s:
        right = s.find(">")
        if right > 1:
            s = s[1:right].strip()
    m = re.match(r"^(?P<url>\S+)(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*$", s)
    if m:
        s = m.group("url")
    s = s.strip().strip('"').strip("'")
    return s or None


def _iter_strings(obj: object) -> list[str]:
    out: list[str] = []
    seen: set[int] = set()

    def walk(x: object) -> None:
        if x is None:
            return
        oid = id(x)
        if oid in seen:
            return
        seen.add(oid)
        if isinstance(x, str):
            out.append(x)
            return
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
            return
        if isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
            return

    walk(obj)
    return out


def _extract_first_image_ref(text: str) -> str | None:
    s = (text or "").strip()
    if not s:
        return None
    if s.startswith("data:image/"):
        compact = re.sub(r"\s+", "", s)
        if _is_valid_data_image_ref(compact):
            return compact
    m = _MARKDOWN_IMAGE_RE.search(s)
    if m:
        cand = _strip_markdown_target(m.group(1))
        if cand:
            if cand.startswith("data:image/"):
                cand = re.sub(r"\s+", "", cand)
                if _is_valid_data_image_ref(cand):
                    return cand
            elif not _looks_like_video_url(cand):
                return cand
    for m in _DATA_IMAGE_RE.finditer(s):
        cand = re.sub(r"\s+", "", m.group(1).strip())
        if _is_valid_data_image_ref(cand):
            return cand
    m = _HTML_IMG_RE.search(s)
    if m:
        url = m.group(1).strip()
        if url and not _looks_like_video_url(url):
            return url
    m = _IMAGE_URL_RE.search(s)
    if m:
        url = m.group(1).strip()
        if url and not _looks_like_video_url(url):
            return url
    if s.startswith("http://") or s.startswith("https://"):
        return None if _looks_like_video_url(s) else s
    if s.startswith("//"):
        return s
    if s.startswith("/") and _looks_like_relative_media_ref(s):
        return s
    if _looks_like_relative_media_ref(s):
        return s
    for m in _JSON_URL_FIELD_RE.finditer(s):
        cand = m.group(1).strip().replace("\\/", "/")
        cand = _strip_markdown_target(cand) or cand
        if cand.startswith("data:image/"):
            cand = re.sub(r"\s+", "", cand)
            if _is_valid_data_image_ref(cand):
                return cand
        if cand.startswith(("http://", "https://")) and not _looks_like_video_url(cand):
            return cand
        if cand.startswith("//"):
            return cand
        if cand.startswith("/") and _looks_like_relative_media_ref(cand):
            return cand
        if _looks_like_relative_media_ref(cand):
            return cand
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            parsed = json.loads(s)
        except Exception:
            parsed = None
        if parsed is not None:
            for v in _iter_strings(parsed):
                ref = _extract_first_image_ref(v)
                if ref:
                    return ref
    ref = _base64_to_data_image_ref(s)
    return ref or None


def _extract_image_ref_from_content(content: object) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        return _extract_first_image_ref(content)
    if isinstance(content, list):
        for part in content:
            ref = _extract_image_ref_from_content(part)
            if ref:
                return ref
        return None
    if isinstance(content, dict):
        if str(content.get("type") or "").lower() == "image_url":
            image_url = content.get("image_url")
            if isinstance(image_url, dict):
                url = image_url.get("url")
                if isinstance(url, str) and url.strip():
                    return url.strip()
            if isinstance(image_url, str) and image_url.strip():
                return image_url.strip()
        if str(content.get("type") or "").lower() == "text":
            text = content.get("text")
            if isinstance(text, str):
                ref = _extract_first_image_ref(text)
                if ref:
                    return ref
        for k in ("b64_json", "b64", "base64", "image_b64", "image_base64", "imageB64"):
            v = content.get(k)
            if isinstance(v, str):
                ref = _base64_to_data_image_ref(v)
                if ref:
                    return ref
        inline = content.get("inlineData")
        if isinstance(inline, dict):
            b64 = inline.get("data")
            if isinstance(b64, str):
                ref = _base64_to_data_image_ref(b64)
                if ref:
                    return ref
        for k in (
            "url",
            "image",
            "image_url",
            "data",
            "src",
            "uri",
            "link",
            "href",
            "final_image_url",
            "origin_image_url",
            "fifeUrl",
            "fife_url",
            "thumbnail",
        ):
            v = content.get(k)
            if isinstance(v, str):
                ref = _extract_first_image_ref(v)
                if ref:
                    return ref
            ref = _extract_image_ref_from_content(v)
            if ref:
                return ref
        for k in ("images", "image_urls", "attachments", "media", "result", "response"):
            ref = _extract_image_ref_from_content(content.get(k))
            if ref:
                return ref
        for s in _iter_strings(content):
            ref = _extract_first_image_ref(s)
            if ref:
                return ref
        return None
    for s in _iter_strings(content):
        ref = _extract_first_image_ref(s)
        if ref:
            return ref
    return None


def _media_refs_from_sse_text(text: str) -> list[str]:
    image_refs: list[str] = []
    full_text = ""
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```") or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if not data_str or data_str == "[DONE]":
            continue
        try:
            obj = json.loads(data_str)
        except Exception:
            continue
        ref = _extract_image_ref_from_content(obj)
        if ref and ref not in image_refs:
            image_refs.append(ref)
        choice0 = (obj.get("choices") or [{}])[0] if isinstance(obj, dict) else {}
        if not isinstance(choice0, dict):
            choice0 = {}
        delta = choice0.get("delta") or {}
        message = choice0.get("message") or {}
        delta_content = delta.get("content") if "content" in delta else message.get("content")
        if delta_content is None and "reasoning_content" in delta:
            delta_content = delta.get("reasoning_content")
        if delta_content is None and "reasoning_content" in message:
            delta_content = message.get("reasoning_content")
        if isinstance(delta_content, str):
            full_text += delta_content
        elif isinstance(delta_content, list):
            for part in delta_content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    full_text += part["text"]
    final = _extract_first_image_ref(full_text)
    if final and final not in image_refs:
        image_refs.append(final)
    return image_refs


def _collect_refs_from_response(resp: object) -> list[str]:
    refs: list[str] = []
    seen: set[str] = set()

    def add_ref(value: object) -> None:
        if not isinstance(value, str):
            return
        s = value.strip().strip('"').strip("'")
        if not s or s in seen:
            return
        if s.startswith(("http://", "https://")) and _looks_like_video_url(s):
            return
        seen.add(s)
        refs.append(s)

    def collect(content: object) -> None:
        if content is None:
            return
        if isinstance(content, str):
            direct = _extract_first_image_ref(content)
            if direct:
                add_ref(direct)
            add_ref(content)
            return
        for s in _iter_strings(content):
            direct = _extract_first_image_ref(s)
            if direct:
                add_ref(direct)
            add_ref(s)

    if isinstance(resp, dict):
        choices = resp.get("choices") or []
        if isinstance(choices, list):
            for choice in choices[:4]:
                if not isinstance(choice, dict):
                    continue
                message = choice.get("message") or {}
                if not isinstance(message, dict):
                    continue
                for field in ("images", "content", "tool_calls"):
                    if message.get(field) is not None:
                        collect(message[field])
    collect(resp)
    return refs


def _normalize_image_size_hint(*, model: str | None, size: str | None, resolution: str | None) -> str | None:
    raw = str(size or "").strip()
    if not raw:
        raw = str(resolution or "").strip()
    if not raw:
        model_name = str(model or "").lower()
        if "4k" in model_name:
            raw = "4K"
        elif "2k" in model_name:
            raw = "2K"
        elif "1k" in model_name:
            raw = "1K"
        elif "512px" in model_name:
            raw = "512px"
    if not raw:
        return None
    normalized = raw.strip().upper().replace("×", "X")
    size_map = {"1024X1024": "1K", "2048X2048": "2K", "4096X4096": "4K"}
    return size_map.get(normalized, raw.strip())


def _aspect_from_size(size: str | None) -> str | None:
    s = str(size or "").strip().lower().replace("×", "x")
    if "x" not in s:
        return None
    try:
        w, h = s.split("x", 1)
        w_i, h_i = int(w), int(h)
    except Exception:
        return None
    if w_i <= 0 or h_i <= 0:
        return None
    gcd = math.gcd(w_i, h_i)
    return f"{w_i // gcd}:{h_i // gcd}"


_FLOW_RATIO_WORDS = {
    "1:1": "square",
    "9:16": "portrait",
    "16:9": "landscape",
    "3:4": "three-four",
    "4:3": "four-three",
    "2:3": "two-three",
    "3:2": "three-two",
    "4:5": "four-five",
    "5:4": "five-four",
    "21:9": "ultrawide",
    "1:4": "one-four",
    "4:1": "four-one",
    "1:8": "one-eight",
    "8:1": "eight-one",
}


def _flow_ratio_word(aspect_ratio: str | None, size: str | None) -> str:
    """flow2api 风格的模型名宽高比后缀词；识别不了的比例返回空串。"""
    ratio = str(aspect_ratio or "").strip()
    if ":" not in ratio:
        ratio = _aspect_from_size(size) or ""
    return _FLOW_RATIO_WORDS.get(ratio, "")


def _flow_resolution_word(size: str | None, resolution: str | None) -> str:
    """按目标分辨率档位换算模型名分辨率后缀；只有 2K 以上才拼。"""
    tier = str(resolution or "").strip().upper()
    if tier == "2K":
        return "2k"
    if tier == "4K":
        return "4k"
    text = str(size or "").strip().lower().replace("×", "x")
    match = re.fullmatch(r"(\d{2,5})x(\d{2,5})", text)
    if not match:
        return ""
    longest = max(int(match.group(1)), int(match.group(2)))
    if longest >= 6000:
        return "8k"
    if longest >= 2600:
        return "4k"
    if longest >= 1400:
        return "2k"
    return ""


def build_media_parts(text: str, image_bytes: list[bytes]) -> list[dict]:
    """组装对话消息的内容数组：图片在前，文字在后。

    逐个追加 image_url 内容块，最后追加 text 内容块。
    这里只约定请求中的排列顺序，不推断模型内部如何理解内容。
    """
    parts: list[dict] = []
    for data in image_bytes:
        mime, _ext = guess_image_mime_and_ext(data)
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": image_data_url(data, mime=mime)},
            }
        )
    parts.append({"type": "text", "text": text})
    return parts



logger = get_logger("provider.chat")

class OpenAIChatImageBackend(KeyPoolMixin, ImageBackend):
    """基于 aiohttp 的对话图片接口，连接状态与协议回退缓存保留在本实例。"""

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
        self.base_url = normalize_openai_compat_base_url(settings.base_url)
        self.api_keys = [
            str(k).strip() for k in (settings.api_keys or []) if str(k).strip()
        ]
        self.timeout = int(settings.timeout or 600)
        self.max_retries = settings.max_retries
        self.default_model = str(settings.model or "").strip()
        self.extra_body = dict(settings.extra_body or {})
        self.proxy_url = str(settings.proxy_url or "").strip() or None
        self.output_format = str(settings.output_format or "jpeg").strip().lower()
        self.prompt_template = str(settings.prompt_template or "{{prompt}}")
        self.default_size = normalize_size_text(str(settings.default_size or "1024x1024"))
        self.generate_request_mode = _normalize_request_mode(settings.generate_request_mode)
        self.edit_request_mode = _normalize_request_mode(settings.edit_request_mode)
        if not self.generate_request_mode:
            self.generate_request_mode = "stream" if settings.enable_stream_generate else "auto"
        if not self.edit_request_mode:
            self.edit_request_mode = "stream" if settings.enable_stream_edit else "auto"
        self._policy = policy or URLFetchPolicy()
        self._init_key_pool(settings)
        self._cached_fallback: OpenAICompatBackend | None = None

    # -- 共享会话 ------------------------------------------------------------

    def _request_timeout(self) -> aiohttp.ClientTimeout:
        """单次请求超时：沿用插件配置的总超时，不依赖共享会话的默认值。"""
        return aiohttp.ClientTimeout(total=max(1, int(self.timeout)))

    async def _session_get(self) -> aiohttp.ClientSession:
        """复用进程内共享会话，不再为每个服务商单独建连接池。"""
        logger.debug("对话接口复用共享会话")
        return await current_session()

    async def close(self) -> None:
        """共享会话由插件统一关闭，服务商这里只保留空实现。"""
        logger.debug("对话接口关闭：共享会话由插件统一管理，此处不关闭")

    def _next_key(self) -> str:
        if not self.api_keys:
            raise RuntimeError("provider has no API key configured")
        return self._pick_key()

    def _key_pool(self) -> list[str]:
        return self.api_keys

    def _key_logger(self):
        return logger

    def _should_try_stream(
        self, operation: str, *, model_options: dict | None = None,
        _settings: ProviderSettings | None = None,
    ) -> bool:
        if _settings is None and model_options is not None:
            _settings = model_settings_view(self.settings, model_options)
        if _settings is None:
            mode = self.generate_request_mode if operation == "generate" else self.edit_request_mode
        else:
            raw = _settings.generate_request_mode if operation == "generate" else _settings.edit_request_mode
            mode = _normalize_request_mode(raw)
            if not mode:
                enabled = _settings.enable_stream_generate if operation == "generate" else _settings.enable_stream_edit
                mode = "stream" if enabled else "auto"
        if mode == "stream":
            return True
        if mode == "non_stream":
            return False
        return operation == "generate"

    def _chat_completions_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    def _compose_user_message(
        self, prompt: str, *, size: str, resolution: str,
        model_options: dict | None = None, _settings: ProviderSettings | None = None,
    ) -> str:
        if _settings is None and model_options is not None:
            _settings = model_settings_view(self.settings, model_options)
        template = self.prompt_template if _settings is None else str(_settings.prompt_template or "{{prompt}}")
        return render_template(
            template,
            prompt=prompt,
            size=size or "",
            resolution=resolution or "",
        )

    def _apply_size_extras(
        self,
        extra_body: dict,
        *,
        model: str,
        size: str,
        resolution: str,
        aspect_ratio: str | None = None,
        prefer_explicit_resolution: bool = False,
    ) -> dict:
        merged = deepcopy(extra_body)
        if prefer_explicit_resolution:
            # 此分支先处理预设默认值，入口随后再合并单次调用的 JSON。
            image_size = _normalize_image_size_hint(model=model, size="", resolution=resolution)
            generation_config = merged.get("generationConfig")
            configs = (merged, merged.get("image_config"),
                       generation_config.get("imageConfig") if isinstance(generation_config, dict) else None)
            if image_size:
                for config in configs:
                    if isinstance(config, dict):
                        for field in ("imageSize", "image_size"):
                            if field in config:
                                config[field] = image_size
        model_name = str(model or "").lower()
        if "gemini" in model_name:
            image_size = _normalize_image_size_hint(model=model, size=size, resolution=resolution)
            if image_size:
                merged.setdefault("imageSize", image_size)
            ratio = aspect_ratio or _aspect_from_size(size or resolution)
            if ratio:
                merged.setdefault("aspect_ratio", ratio)
                merged.setdefault("aspectRatio", ratio)
                raw_ic = merged.get("image_config")
                ic = dict(raw_ic) if isinstance(raw_ic, dict) else {}
                ic.setdefault("aspect_ratio", ratio)
                ic.setdefault("aspectRatio", ratio)
                merged["image_config"] = ic
                raw_cc = merged.get("generationConfig")
                if isinstance(raw_cc, dict):
                    raw_ic_camel = raw_cc.get("imageConfig")
                    if isinstance(raw_ic_camel, dict):
                        raw_ic_camel.setdefault("aspectRatio", ratio)
        if is_gpt_image_2_model(model) and str(size or "").strip():
            merged["size"] = str(size).strip()
        return merged

    # -- HTTP 请求 -----------------------------------------------------------

    async def _post_chat(
        self,
        *,
        key: str,
        model: str,
        messages: list[dict],
        extra_body: dict,
        stream: bool,
    ) -> list[str]:
        try:
            return await self._post_chat_once(
                key=key,
                model=model,
                messages=messages,
                extra_body=extra_body,
                stream=stream,
            )
        except (aiohttp.ClientError, TimeoutError, asyncio.TimeoutError) as exc:
            # 创建请求发出后连接中断或超时：无法确认服务商是否已经受理并计费，
            # 不换 Key 重发，直接停链（PRV-R1-003）。
            logger.warning(
                "对话接口网络错误 %s 发生在创建请求上，无法确认是否已受理，不重发",
                type(exc).__name__,
            )
            detail = safe_error_detail(exc, secrets=self._key_pool())
            raise AcceptedThenFailedError(
                f"创建请求因 {type(exc).__name__} 中断：{detail}；无法确认服务商是否已经受理并开始计费；"
                "为避免同一请求被创建两次，不会自动重发，请到服务商后台核对"
            ) from exc

    def _request_model_name(
        self,
        model: str,
        *,
        size: str,
        resolution: str,
        aspect_ratio: str | None,
        extra_body: dict,
    ) -> str:
        """按 extra_body 开关给实际上线模型名拼 flow2api 风格后缀；缺省不拼。

        开关 append_ratio_to_model / append_resolution_to_model 写在连接级
        或调用级 extra_body 里。已经带后缀的名字不重复拼；结果里记录的
        模型名仍是原始名字，不受影响。
        """
        name = str(model or "").strip()
        if not name:
            return name
        if extra_body.get("append_ratio_to_model"):
            word = _flow_ratio_word(aspect_ratio, size)
            if word and not name.endswith(word) and f"-{word}-" not in name:
                name = f"{name}-{word}"
        if extra_body.get("append_resolution_to_model"):
            word = _flow_resolution_word(size, resolution)
            if word and not name.endswith(word):
                name = f"{name}-{word}"
        return name

    async def _post_chat_once(
        self,
        *,
        key: str,
        model: str,
        messages: list[dict],
        extra_body: dict,
        stream: bool,
    ) -> list[str]:
        session = await self._session_get()
        payload: dict = {"model": model, "messages": deepcopy(messages), "stream": stream}
        if extra_body:
            payload.update(deepcopy(extra_body))
            payload["stream"] = stream
        cap = image_json_response_cap(self._image_max_bytes, payload.get("n", 1))
        attempt = 0
        tried_keys = {key}
        while True:
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            async with session.post(
                self._chat_completions_url(), headers=headers, json=payload,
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
                    detail = safe_error_detail(body, secrets=self._key_pool())
                    if oversized:
                        cause = ValueError(f"HTTP {resp.status}: 错误响应超过 {cap // (1024 * 1024)} MB，已中止读取")
                        raise AcceptedThenFailedError(
                            f"{cause}；{detail}；缺少完整未创建拒绝证据，不会重发，会继续换下一家（这家可能已计费）"
                        ) from cause
                    error = RuntimeError(f"HTTP {resp.status}: {detail}")
                    if resp.status in KEY_RETRY_STATUSES and attempt < self.max_retries:
                        candidate = self._rotate_key(key)
                        if candidate != key and candidate not in tried_keys:
                            retry_after = retry_after_seconds(resp.headers.get("Retry-After"))
                            delay = retry_after if retry_after is not None else backoff_delay(attempt)
                            attempt += 1
                            key = candidate
                            tried_keys.add(key)
                            logger.warning(
                                "对话接口 HTTP %s，第 %d/%d 次重试，等 %.1f 秒，响应 %dB",
                                resp.status, attempt, self.max_retries, delay, len(body),
                            )
                            await asyncio.sleep(delay)
                            continue
                    if created_state_unknown(resp.status):
                        logger.warning(
                            "对话接口 HTTP %s 无法确认是否已受理，不重发，继续换下一家，响应 %dB",
                            resp.status, len(body),
                        )
                        raise AcceptedThenFailedError(
                            f"{error}；无法确认这次请求是否已经受理并开始计费；"
                            "不会重发，会继续换下一家（这家可能已计费）；请到服务商后台核对"
                        ) from error
                    logger.warning("对话接口 HTTP %s 最终失败，响应 %dB", resp.status, len(body))
                    raise error
                try:
                    if oversized:
                        raise ValueError(f"对话接口响应超过 {cap // (1024 * 1024)} MB，已中止读取")
                    ctype = resp.headers.get("Content-Type", "").lower()
                    if stream and "text/event-stream" in ctype:
                        refs = _media_refs_from_sse_text(body.decode("utf-8", errors="ignore"))
                        logger.info("对话接口流式返回 %dB，解析出 %d 个媒体引用", len(body), len(refs))
                        return refs
                    return _collect_refs_from_response(json.loads(body)) if body else []
                except Exception as exc:
                    detail = safe_error_detail(exc, secrets=self._key_pool())
                    raise AcceptedThenFailedError(
                        f"服务商已受理，但对话图片响应解析失败：{detail}；不会重发，会继续换下一家（这家可能已计费）"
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

    def _absolutize_media_ref(self, ref: str) -> str:
        s = str(ref or "").strip()
        if not s:
            return ""
        if s.startswith(("data:image/", "http://", "https://")):
            return _rewrite_local_media_url(s, base_url=self.base_url)
        split = urlsplit(self.base_url)
        origin = f"{split.scheme}://{split.netloc}" if split.scheme and split.netloc else ""
        if s.startswith("//"):
            return f"{split.scheme}:{s}" if split.scheme else f"https:{s}"
        if s.startswith("/"):
            return urljoin(origin + "/", s.lstrip("/")) if origin else s
        if _looks_like_relative_media_ref(s):
            if origin:
                return urljoin(origin + "/", s.lstrip("/"))
            return urljoin(self.base_url.rstrip("/") + "/", s)
        return s

    async def _save_ref(self, ref: str, *, model: str, size: str) -> ImageResult:
        ref = self._absolutize_media_ref(ref)
        if ref.startswith("data:image/"):
            # 叶级保留格式/限额异常；已受理的调用方统一加停链标记，不改成普通失败。
            raw = decode_base64_image(ref, validate=False, max_bytes=self._image_max_bytes)
            validate_image_bytes(raw, self._image_max_bytes)
        elif ref.startswith(("http://", "https://")):
            raw = await self._download(ref)
        else:
            raise RuntimeError(f"unsupported image reference: {ref[:80]!r}")
        if is_placeholder_image(raw):
            logger.warning("[OpenAIChat] 服务商返回了占位图（%dB），丢弃", len(raw))
            raise RuntimeError(IMAGE_PLACEHOLDER_MESSAGE)
        log_size_mismatch(logger, raw, requested_size=size, source="OpenAIChat")
        mime, ext = guess_image_mime_and_ext(raw)
        return ImageResult(data=raw, mime=mime, ext=ext, size=size, model=model)

    async def _save_from_refs(self, refs: list[str], *, model: str, size: str) -> ImageResult:
        last_error: Exception | None = None
        for ref in refs:
            try:
                return await self._save_ref(ref, model=model, size=size)
            except Exception as exc:
                last_error = exc
                continue
        # 走到这里说明服务商已经返回了图片引用、请求已受理：按用户要求换下一家
        # 继续试，日志和提示里写清这一家可能已经计费。
        detail = safe_error_detail(last_error, secrets=self._key_pool())
        raise AcceptedThenFailedError(
            f"chat image save failed: {detail}：服务商已经返回结果，"
            "但本地保存图片失败，会继续换下一家（这家可能已计费）"
        ) from last_error

    def resolve_output_intent(
        self, intent: OutputIntent, *, model: str = "",
        model_options: dict | None = None, _settings: ProviderSettings | None = None,
    ) -> dict[str, str]:
        if _settings is None and model_options is not None:
            _settings = model_settings_view(self.settings, model_options)
        default_model = self.default_model if _settings is None else _settings.model
        if is_gpt_image_2_model(model or default_model):
            from ..output_spec import resolve_gpt_image_2_size

            size_kwargs = {"default_size": _settings.default_size} if _settings is not None else {}
            selected = resolve_gpt_image_2_size(intent, **size_kwargs)
            if selected:
                return {"size": selected}
        if intent.exact_size:
            return {"size": intent.exact_size, "resolution": intent.exact_size}
        result: dict[str, str] = {}
        if intent.resolution:
            result["resolution"] = intent.resolution
        if intent.aspect_ratio:
            result["aspect_ratio"] = intent.aspect_ratio
        if _settings is not None and not result:
            result["size"] = normalize_size_text(str(_settings.default_size or "1024x1024"))
        return result

    # -- 图片生成 ------------------------------------------------------------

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
        # 首次 await 前快照模型选项与附加 JSON，不修改连接默认值；
        # model_options 为 None 时保留旧路径，密钥和协议委托缓存仍属于连接 owner。
        model_options = deepcopy(model_options) if model_options is not None else None
        settings = model_settings_view(self.settings, model_options) if model_options is not None else None
        call_extra = deepcopy(extra or {})
        default_size = self.default_size if settings is None else normalize_size_text(str(settings.default_size or "1024x1024"))
        default_model = self.default_model if settings is None else settings.model
        final_model = str(model or default_model or "").strip()
        if settings is not None:
            final_model = str(call_extra.get("model", model or final_model or settings.extra_body.get("model")) or "").strip()
        if not final_model:
            raise RuntimeError(IMAGE_MODEL_REQUIRED_MESSAGE)

        intent = intent or OutputIntent()
        intent_kwargs = {"model": final_model, "_settings": settings} if settings is not None else {}
        resolved = self.resolve_output_intent(intent, **intent_kwargs)
        if settings is not None and size_hint and not (intent.exact_size or intent.aspect_ratio or intent.resolution):
            resolved = {"size": size_hint}
        size = str(resolved.get("size") or size_hint or "").strip()
        if settings is not None and "size" in call_extra:
            size = str(call_extra.get("size") or "").strip()
        resolution = str(resolved.get("resolution") or "").strip()
        aspect_ratio = resolved.get("aspect_ratio") or ""

        extra_body = deepcopy(self.extra_body if settings is None else settings.extra_body)
        if settings is not None:
            # 预设 JSON 仅提供默认参数，不能替换本次消息；单次 JSON 仍按后续合并处理。
            extra_body.pop("messages", None)
            if "output_format" in (model_options.get("parameters") or {}):
                extra_body.setdefault("output_format", settings.output_format)
            if model:
                extra_body["model"] = model
            if intent.resolution:
                extra_body = self._apply_size_extras(
                    extra_body, model=final_model, size=size, resolution=resolution,
                    aspect_ratio=aspect_ratio or None, prefer_explicit_resolution=True,
                )
        extra_body.update(call_extra)
        if settings is not None:
            extra_body["model"] = final_model
        extra_body = self._apply_size_extras(
            extra_body,
            model=final_model,
            size=size,
            resolution=resolution,
            aspect_ratio=aspect_ratio or None,
        )

        model_kwargs = {"_settings": settings} if settings is not None else {}
        user_text = self._compose_user_message(
            prompt, size=size, resolution=resolution, **model_kwargs
        )
        extra_body["model"] = self._request_model_name(
            str(extra_body.get("model") or final_model),
            size=size,
            resolution=resolution,
            aspect_ratio=aspect_ratio or None,
            extra_body=extra_body,
        )
        key = self._next_key()

        refs: list[str] = []
        if self._should_try_stream("generate", **model_kwargs):
            try:
                refs = await self._post_chat(
                    key=key,
                    model=final_model,
                    messages=[{"role": "user", "content": user_text}],
                    extra_body=extra_body,
                    stream=True,
                )
            except StopProviderChain:
                raise
            except Exception as exc:
                # 流式请求已经发出去，服务商可能已经生成并计费。只有受理前就被
                # 拒绝的能力错（本模型不支持对话接口）才允许改走 Images API；
                # 其余一律停链，不再补发一次非流式请求（PRV-R1-003）。
                if self._should_fallback(str(exc)) and self._uncreated_error(exc):
                    return await self._fallback_generate(
                        prompt, intent=intent, size_hint=size_hint,
                        model=model, extra=call_extra, **({"model_options": model_options} if model_options is not None else {}),
                    )
                if self._rejected_status(exc) is not None:
                    raise
                detail = safe_error_detail(exc, secrets=self._key_pool())
                raise AcceptedThenFailedError(
                    "对话接口流式请求已经发出，但没能确认服务商是否已经生成并计费；"
                    "为避免同一请求被创建两次，不会改用非流式重发，请到服务商后台核对："
                    f"{detail}"
                ) from exc
            if not refs:
                raise AcceptedThenFailedError(
                    "对话接口流式响应里没有解析到图片，请求已经发出、可能已经生成并计费；"
                    "为避免同一请求被创建两次，不会改用非流式重发，请到服务商后台核对"
                )
        else:
            try:
                refs = await self._post_chat(
                    key=key,
                    model=final_model,
                    messages=[{"role": "user", "content": user_text}],
                    extra_body=extra_body,
                    stream=False,
                )
            except StopProviderChain:
                raise
            except Exception as exc:
                if self._should_fallback(str(exc)) and self._uncreated_error(exc):
                    return await self._fallback_generate(
                        prompt, intent=intent, size_hint=size_hint,
                        model=model, extra=call_extra, **({"model_options": model_options} if model_options is not None else {}),
                    )
                raise
            if not refs:
                # 服务商已经返回 2xx：请求已被受理，换家可能再收一次费；
                # 按用户要求仍换下一家继续试，提示里写明这一家可能已计费。
                raise AcceptedThenFailedError(
                    "chat response contained no image (need markdown image, "
                    "data:image, or an image URL)：服务商已经返回成功，请求已受理，"
                    "会继续换下一家（这家可能已计费）"
                )
        result_size = str(extra_body.get("size") or size or default_size) if settings is not None else size or self.default_size
        result = await self._save_from_refs(refs, model=final_model, size=result_size)
        return [result]

    # 这些状态码表示服务商在受理前就拒绝了请求：没有任何生成任务被创建，
    # 此时改换接口不会重复计费。5xx、408、429 都不在此列，它们无法证明
    # 请求没有被受理（PRV-R1-003）。
    _PREFLIGHT_REJECTS = frozenset({400, 404, 415, 422})

    @staticmethod
    def _rejected_status(exc: BaseException) -> int | None:
        """只认明确HTTP错误的开头；正文中的状态码不能证明未创建。"""
        if isinstance(exc, StopProviderChain):
            return None
        match = re.match(r"^HTTP\s+(\d{3})(?::|\s|$)", str(exc))
        status = int(match.group(1)) if match is not None else None
        return status if status in UNCREATED_STATUSES else None

    @classmethod
    def _uncreated_error(cls, exc: BaseException) -> bool:
        """只有受理前能力拒绝才允许切到同连接Images API。"""
        return cls._rejected_status(exc) in cls._PREFLIGHT_REJECTS

    def _should_fallback(self, error_text: str) -> bool:
        """按已有错误标记判断是否改走同一连接的 Images API。"""
        lower = error_text.lower()
        return any(marker in lower for marker in _FALLBACK_MARKERS)

    async def _fallback_backend(self) -> OpenAICompatBackend:
        """按需创建并缓存同连接的 Images API 委托，共用 owner 的密钥游标与冷却。"""
        if self._cached_fallback is None:
            self._cached_fallback = OpenAICompatBackend(
                self.settings,
                policy=self._policy,
                image_max_bytes=getattr(self, "_image_max_bytes", None),
                _key_pool_owner=self,
            )
        return self._cached_fallback

    async def _fallback_generate(
        self, prompt: str, *, intent, size_hint, model, extra,
        model_options: dict | None = None,
    ) -> list[ImageResult]:
        backend = await self._fallback_backend()
        # None 不向委托传预设选项，继续使用同一连接的旧默认值路径。
        options_kwargs = {"model_options": model_options} if model_options is not None else {}
        return await backend.generate(
            prompt, intent=intent, size_hint=size_hint,
            model=model, extra=extra, **options_kwargs,
        )

    async def _fallback_edit(
        self, prompt: str, images: list[Path], *, intent, size_hint, model, extra,
        model_options: dict | None = None,
    ) -> list[ImageResult]:
        backend = await self._fallback_backend()
        # None 不向委托传预设选项，继续使用同一连接的旧默认值路径。
        options_kwargs = {"model_options": model_options} if model_options is not None else {}
        return await backend.edit(
            prompt, images, intent=intent, size_hint=size_hint,
            model=model, extra=extra, **options_kwargs,
        )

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
        # 首次 await 前快照模型选项与附加 JSON，不修改连接默认值；
        # model_options 为 None 时保留旧路径，密钥和协议委托缓存仍属于连接 owner。
        model_options = deepcopy(model_options) if model_options is not None else None
        settings = model_settings_view(self.settings, model_options) if model_options is not None else None
        call_extra = deepcopy(extra or {})
        default_size = self.default_size if settings is None else normalize_size_text(str(settings.default_size or "1024x1024"))
        supports_edit = self.supports_edit if settings is None else settings.supports_edit
        if not supports_edit:
            raise RuntimeError(IMAGE_EDIT_UNSUPPORTED_MESSAGE)
        if not images:
            raise ValueError(IMAGE_EDIT_INPUT_REQUIRED_MESSAGE)

        default_model = self.default_model if settings is None else settings.model
        final_model = str(model or default_model or "").strip()
        if settings is not None:
            final_model = str(call_extra.get("model", model or final_model or settings.extra_body.get("model")) or "").strip()
        if not final_model:
            raise RuntimeError(IMAGE_MODEL_REQUIRED_MESSAGE)

        intent = intent or OutputIntent()
        intent_kwargs = {"model": final_model, "_settings": settings} if settings is not None else {}
        resolved = self.resolve_output_intent(intent, **intent_kwargs)
        if settings is not None and size_hint and not (intent.exact_size or intent.aspect_ratio or intent.resolution):
            resolved = {"size": size_hint}
        size = str(resolved.get("size") or size_hint or "").strip()
        if settings is not None and "size" in call_extra:
            size = str(call_extra.get("size") or "").strip()
        resolution = str(resolved.get("resolution") or "").strip()
        aspect_ratio = resolved.get("aspect_ratio") or ""

        extra_body = deepcopy(self.extra_body if settings is None else settings.extra_body)
        if settings is not None:
            # 预设 JSON 仅提供默认参数，不能替换本次消息；单次 JSON 仍按后续合并处理。
            extra_body.pop("messages", None)
            if "output_format" in (model_options.get("parameters") or {}):
                extra_body.setdefault("output_format", settings.output_format)
            if model:
                extra_body["model"] = model
            if intent.resolution:
                extra_body = self._apply_size_extras(
                    extra_body, model=final_model, size=size, resolution=resolution,
                    aspect_ratio=aspect_ratio or None, prefer_explicit_resolution=True,
                )
        extra_body.update(call_extra)
        if settings is not None:
            extra_body["model"] = final_model
        extra_body = self._apply_size_extras(
            extra_body,
            model=final_model,
            size=size,
            resolution=resolution,
            aspect_ratio=aspect_ratio or None,
        )

        image_bytes: list[bytes] = []
        for path in images:
            image_bytes.append(path.read_bytes())

        model_kwargs = {"_settings": settings} if settings is not None else {}
        user_text = self._compose_user_message(
            prompt, size=size, resolution=resolution, **model_kwargs
        )
        extra_body["model"] = self._request_model_name(
            str(extra_body.get("model") or final_model),
            size=size,
            resolution=resolution,
            aspect_ratio=aspect_ratio or None,
            extra_body=extra_body,
        )
        key = self._next_key()

        refs: list[str] = []
        if self._should_try_stream("edit", **model_kwargs):
            try:
                refs = await self._post_chat(
                    key=key,
                    model=final_model,
                    messages=[
                        {
                            "role": "user",
                            "content": build_media_parts(user_text, image_bytes),
                        }
                    ],
                    extra_body=extra_body,
                    stream=True,
                )
            except StopProviderChain:
                raise
            except Exception as exc:
                # 与 generate 同理：流式编辑请求已经发出，只有受理前的拒绝才换接口。
                if self._should_fallback(str(exc)) and self._uncreated_error(exc):
                    return await self._fallback_edit(
                        prompt, images, intent=intent,
                        size_hint=size_hint, model=model, extra=call_extra,
                        **({"model_options": model_options} if model_options is not None else {}),
                    )
                if self._rejected_status(exc) is not None:
                    raise
                detail = safe_error_detail(exc, secrets=self._key_pool())
                raise AcceptedThenFailedError(
                    "对话接口流式编辑请求已经发出，但没能确认服务商是否已经生成并计费；"
                    "为避免同一请求被创建两次，不会改用非流式重发，请到服务商后台核对："
                    f"{detail}"
                ) from exc
            if not refs:
                raise AcceptedThenFailedError(
                    "对话接口流式编辑响应里没有解析到图片，请求已经发出、可能已经生成并计费；"
                    "为避免同一请求被创建两次，不会改用非流式重发，请到服务商后台核对"
                )
        else:
            try:
                refs = await self._post_chat(
                    key=key,
                    model=final_model,
                    messages=[
                        {
                            "role": "user",
                            "content": build_media_parts(user_text, image_bytes),
                        }
                    ],
                    extra_body=extra_body,
                    stream=False,
                )
            except StopProviderChain:
                raise
            except Exception as exc:
                if self._should_fallback(str(exc)) and self._uncreated_error(exc):
                    return await self._fallback_edit(
                        prompt, images, intent=intent,
                        size_hint=size_hint, model=model, extra=call_extra,
                        **({"model_options": model_options} if model_options is not None else {}),
                    )
                raise
            if not refs:
                raise AcceptedThenFailedError(
                    "chat edit response contained no image (need markdown image, "
                    "data:image, or an image URL)：服务商已经返回成功，请求已受理，"
                    "会继续换下一家（这家可能已计费）"
                )
        result_size = str(extra_body.get("size") or size or default_size) if settings is not None else size or self.default_size
        result = await self._save_from_refs(refs, model=final_model, size=result_size)
        return [result]
