"""flow2api 视频后端：通过 OpenAI 兼容的 /v1/chat/completions 生成视频。

flow2api 在服务端完成生成与轮询，最后用普通 JSON 或 SSE 流返回带视频地址的
HTML。本后端负责把 AIIMG 的输入映射成 OpenAI Chat 消息和视频参数，并解析出
最终地址；实际下载与入库仍沿用 AIIMG 的视频运行器。
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
from html import unescape
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit

import aiohttp

from ..http import (
    backoff_delay,
    current_session,
    read_capped,
    retry_after_seconds,
    safe_error_detail,
)
from ..image_format import image_data_url, validate_image_bytes
from ..logbook import get_logger
from .base import (
    KEY_RETRY_STATUSES,
    AcceptedThenFailedError,
    FormatMismatchError,
    KeyPoolMixin,
    ProviderSettings,
    VideoBackend,
    VideoResult,
    created_state_unknown,
)

logger = get_logger("provider.flow2api_video")

_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_MAX_RETRIES = 10
_SUPPORTED_ASPECTS = {
    "16:9": "16:9",
    "9:16": "9:16",
    "landscape": "16:9",
    "portrait": "9:16",
}
_VIDEO_TAG_RE = re.compile(r"<video\b[^>]*>", re.IGNORECASE | re.DOTALL)
_SRC_ATTR_RE = re.compile(r"""(?<![-\w])src\s*=\s*(["'])(.*?)\1""", re.IGNORECASE | re.DOTALL)


class Flow2APIVideoError(RuntimeError):
    """flow2api 视频接口返回错误或没有给出可下载的视频地址。"""


def normalize_request_mode(value: object) -> bool:
    """Return whether the request should use streaming; empty/auto defaults to stream."""
    mode = str(value or "").strip().lower().replace("-", "_")
    return mode not in {"non_stream", "json"}


def normalize_aspect_ratio(value: object) -> str:
    """Normalize a user aspect ratio to flow2api's supported video ratios."""
    raw = str(value or "").strip().replace("：", ":")
    if not raw:
        return ""
    return _SUPPORTED_ASPECTS.get(raw) or _SUPPORTED_ASPECTS.get(raw.lower()) or ""


def chat_completions_url(base_url: str) -> str:
    """Build the OpenAI-compatible chat endpoint from a provider base URL."""
    raw = str(base_url or "").strip()
    if not raw:
        raise ValueError("flow2api 接口地址不能为空")
    try:
        parts = urlsplit(raw)
    except ValueError as exc:
        raise ValueError("flow2api 接口地址无效") from exc
    if (
        parts.scheme not in {"http", "https"}
        or not parts.netloc
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
    ):
        raise ValueError("flow2api 接口地址无效")
    path = parts.path.rstrip("/")
    if path.endswith("/chat/completions"):
        target = path
    elif path.endswith("/v1beta"):
        raise ValueError("flow2api_video 使用 OpenAI 兼容地址，请填到 /v1 这一层")
    elif path.endswith("/v1"):
        target = path + "/chat/completions"
    elif path:
        target = path + "/chat/completions"
    else:
        target = "/v1/chat/completions"
    return urlunsplit((parts.scheme, parts.netloc, target, "", ""))


def _payload_error(payload: dict[str, Any]) -> str:
    error = payload.get("error")
    if isinstance(error, dict):
        for key in ("message", "detail", "type"):
            value = error.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""
    if isinstance(error, str):
        return error.strip()
    detail = payload.get("detail")
    if isinstance(detail, str):
        return detail.strip()
    if isinstance(detail, list):
        messages = [
            str(item.get("msg") or item.get("message") or "").strip()
            for item in detail
            if isinstance(item, dict)
        ]
        return "；".join(message for message in messages if message)
    return ""


def _content_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for part in value:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


def _collect_payload(
    payload: object,
    contents: list[str],
    urls: list[str],
    errors: list[str],
) -> None:
    if not isinstance(payload, dict):
        return
    error = _payload_error(payload)
    if error:
        errors.append(error)
    raw_urls = payload.get("urls")
    if isinstance(raw_urls, list):
        urls.extend(str(item).strip() for item in raw_urls if str(item or "").strip())
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        found_content = False
        for key in ("delta", "message"):
            part = choice.get(key)
            if isinstance(part, dict) and part.get("content") is not None:
                text = _content_text(part.get("content"))
                if text:
                    contents.append(text)
                    found_content = True
                    break
        if not found_content:
            text = _content_text(choice.get("text"))
            if text:
                contents.append(text)


def looks_like_sse(text: str) -> bool:
    """Detect SSE bodies even when a proxy omits the event-stream content type."""
    for line in str(text or "").lstrip().splitlines()[:5]:
        stripped = line.strip()
        if stripped.startswith(("data:", "event:")):
            return True
    return False


def parse_sse_text(text: str) -> tuple[str, list[str], list[str]]:
    """Parse flow2api SSE chunks and return final content, URL fields and errors."""
    contents: list[str] = []
    urls: list[str] = []
    errors: list[str] = []
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            data = line[5:].strip()
            if not data:
                continue
            if data == "[DONE]":
                break
        elif line.startswith("{"):
            data = line
        else:
            continue
        try:
            payload = json.loads(data)
        except (json.JSONDecodeError, TypeError):
            continue
        _collect_payload(payload, contents, urls, errors)
    return "".join(contents), urls, errors


def parse_response_text(text: str, content_type: str) -> tuple[str, list[str], list[str]]:
    """Parse either an SSE stream or a plain OpenAI JSON response."""
    stripped = str(text or "").lstrip()
    if not stripped:
        raise Flow2APIVideoError("flow2api 返回了空响应")
    if "text/event-stream" in str(content_type or "").lower() or looks_like_sse(stripped):
        return parse_sse_text(text)
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise AcceptedThenFailedError(
            "flow2api 已返回内容，但既不是 SSE 也不是有效 JSON；不会自动重发"
        ) from exc
    contents: list[str] = []
    urls: list[str] = []
    errors: list[str] = []
    if isinstance(payload, list):
        for item in payload:
            _collect_payload(item, contents, urls, errors)
    else:
        _collect_payload(payload, contents, urls, errors)
    return "".join(contents), urls, errors


def extract_video_url(content: str, urls: list[str] | None = None) -> str:
    """Extract the first <video src> URL, then fall back to a top-level urls field."""
    for tag in _VIDEO_TAG_RE.finditer(str(content or "")):
        match = _SRC_ATTR_RE.search(tag.group(0))
        if not match:
            continue
        candidate = unescape(match.group(2)).strip()
        if candidate:
            return candidate
    for item in urls or []:
        candidate = str(item or "").strip()
        if candidate:
            return candidate
    stripped = str(content or "").strip()
    if re.fullmatch(r"https?://\S+", stripped):
        return stripped
    return ""


def absolute_video_url(raw_url: str, base_url: str) -> str:
    """Resolve relative result URLs and reject non-HTTP schemes."""
    text = str(raw_url or "").strip()
    if not text:
        raise Flow2APIVideoError("flow2api 没有返回视频地址")
    if not urlsplit(text).scheme:
        base = urlsplit(str(base_url or "").strip())
        if base.scheme in {"http", "https"} and base.netloc:
            text = urljoin(f"{base.scheme}://{base.netloc}/", text)
    parts = urlsplit(text)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise Flow2APIVideoError("flow2api 返回的视频地址无效")
    return text


class Flow2APIVideoBackend(KeyPoolMixin, VideoBackend):
    """在 AIIMG 视频运行器里调用 flow2api 的 OpenAI 兼容视频入口。"""

    def __init__(self, settings: ProviderSettings, data_dir: Path | None = None):
        self.settings = copy.deepcopy(settings)
        self.provider_id = settings.id
        self._init_key_pool(self.settings)
        self.use_stream = normalize_request_mode(self.settings.generate_request_mode)
        self.timeout = max(1, int(self.settings.timeout or 600))
        self.max_retries = max(0, min(_MAX_RETRIES, int(self.settings.max_retries or 0)))
        self.proxy_url = str(self.settings.proxy_url or "").strip() or None

    def _key_pool(self) -> list[str]:
        raw = self.settings.api_keys or []
        if isinstance(raw, str):
            raw = raw.splitlines()
        return [str(item).strip() for item in raw if str(item).strip()]

    def _key_logger(self):
        return logger

    async def _session_get(self):
        return await current_session()

    def build_payload(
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
    ) -> dict[str, Any]:
        """Build the flow2api OpenAI-compatible payload and validate inputs."""
        call_extra = dict(extra or {})
        if str(call_extra.get("reference_video") or "").strip():
            raise FormatMismatchError("flow2api 视频不支持 TAMS 视频参考资源")
        if last_frame is not None or audio is not None or audios:
            raise FormatMismatchError("flow2api 视频暂不支持尾帧或音频输入")
        requested_mode = str(mode or "").strip().lower()
        if requested_mode not in {"", "auto", "text", "image", "reference"}:
            raise FormatMismatchError("flow2api 视频只支持文生、图生或参考图模式")
        image_paths = [Path(item) for item in (images or []) if item]
        if requested_mode == "text" and image_paths:
            raise FormatMismatchError("文生视频模式不能带参考图")
        if requested_mode in {"image", "reference"} and not image_paths:
            raise FormatMismatchError("图生或参考图视频模式需要输入图片")

        effective_model = str((model_options or {}).get("model") or self.settings.model or "").strip()
        if not effective_model:
            raise ValueError("flow2api 视频需要选择模型")

        seconds_text = str(seconds or "").strip()
        seconds_value = 0
        if seconds_text:
            if not seconds_text.isdigit():
                raise ValueError("seconds 要填整数秒数")
            seconds_value = int(seconds_text)
            if seconds_value <= 0:
                raise ValueError("seconds 必须大于 0")

        aspect_raw = str(call_extra.get("aspect_ratio") or "").strip()
        aspect_ratio = normalize_aspect_ratio(aspect_raw)
        if aspect_raw and not aspect_ratio:
            raise ValueError("flow2api 视频只支持 16:9 或 9:16 画幅；请改用受支持的画幅后重试")

        content: list[dict[str, Any]] = [{"type": "text", "text": str(prompt or "")}]
        for image_path in image_paths:
            if not image_path.is_file():
                raise ValueError("参考图文件不存在或不可用")
            try:
                data = image_path.read_bytes()
            except OSError as exc:
                raise ValueError("参考图读取失败") from exc
            validate_image_bytes(data)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": image_data_url(data)},
                }
            )

        payload: dict[str, Any] = {
            "model": effective_model,
            "messages": [{"role": "user", "content": content}],
            "stream": self.use_stream,
        }
        if seconds_value:
            payload["durationSeconds"] = seconds_value
        if aspect_ratio:
            payload["aspectRatio"] = aspect_ratio
        return payload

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
        payload = self.build_payload(
            prompt,
            seconds=seconds,
            mode=mode,
            images=images,
            audios=audios,
            last_frame=last_frame,
            audio=audio,
            extra=extra,
            model_options=model_options,
        )
        url = chat_completions_url(self.settings.base_url)
        if not self._key_pool():
            raise Flow2APIVideoError("flow2api 没有配置 API Key")
        timeout = aiohttp.ClientTimeout(total=float(self.timeout))
        session = await self._session_get()
        key = self._pick_key()
        tried_keys = {key}
        attempt = 0
        logger.info(
            "[aiimg] flow2api 视频请求：model=%s stream=%s images=%d",
            payload["model"],
            payload["stream"],
            sum(1 for part in payload["messages"][0]["content"] if part.get("type") == "image_url"),
        )
        while True:
            headers = {
                "Authorization": f"Bearer {key}",
                "Accept": "text/event-stream" if payload["stream"] else "application/json",
            }
            try:
                async with session.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=timeout,
                    proxy=self.proxy_url or None,
                    allow_redirects=False,
                ) as response:
                    try:
                        raw, oversized = await read_capped(response, _MAX_RESPONSE_BYTES)
                    except Exception as exc:
                        self._handle_key_status(key, response.status)
                        detail = safe_error_detail(exc, secrets=self._key_pool())
                        raise AcceptedThenFailedError(
                            f"flow2api 响应读取中断：{detail}；无法确认视频是否已经开始生成，"
                            "不会自动重发，会继续换下一家，请到 flow2api 后台核对"
                        ) from exc
                    if not 200 <= response.status < 300:
                        self._handle_key_status(key, response.status)
                        detail = safe_error_detail(raw, secrets=self._key_pool(), limit=300)
                        error = Flow2APIVideoError(
                            f"flow2api 视频接口返回 HTTP {response.status}"
                            + (f"：{detail}" if detail else "")
                        )
                        if response.status in KEY_RETRY_STATUSES and attempt < self.max_retries:
                            candidate = self._rotate_key(key)
                            if candidate != key and candidate not in tried_keys:
                                retry_after = retry_after_seconds(
                                    response.headers.get("Retry-After")
                                )
                                delay = retry_after if retry_after is not None else backoff_delay(attempt)
                                attempt += 1
                                key = candidate
                                tried_keys.add(key)
                                logger.warning(
                                    "[aiimg] flow2api 视频接口 HTTP %s，换用另一把密钥重试（%d/%d）",
                                    response.status,
                                    attempt,
                                    self.max_retries,
                                )
                                await asyncio.sleep(delay)
                                continue
                        if created_state_unknown(response.status):
                            raise AcceptedThenFailedError(
                                f"{error}；无法确认这次视频请求是否已经受理，"
                                "不会自动重发，会继续换下一家，请到 flow2api 后台核对"
                            ) from error
                        raise error
                    if oversized:
                        raise AcceptedThenFailedError(
                            "flow2api 视频响应超过 8 MB，无法完整解析；不会自动重发，"
                            "会继续换下一家，请到 flow2api 后台核对"
                        )
                    content_type = response.headers.get("Content-Type", "")
                break
            except (Flow2APIVideoError, AcceptedThenFailedError):
                raise
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                detail = safe_error_detail(exc, secrets=self._key_pool())
                raise AcceptedThenFailedError(
                    f"flow2api 请求因 {type(exc).__name__} 中断：{detail}；"
                    "无法确认视频是否已经开始生成，不会自动重发，会继续换下一家，"
                    "请到 flow2api 后台核对"
                ) from exc

        try:
            content, urls, errors = parse_response_text(
                raw.decode("utf-8", "replace"), content_type
            )
        except AcceptedThenFailedError:
            raise
        except Exception as exc:
            detail = safe_error_detail(exc, secrets=self._key_pool())
            raise AcceptedThenFailedError(
                f"flow2api 已返回视频响应，但解析失败：{detail}；不会自动重发，"
                "会继续换下一家，请到 flow2api 后台核对"
            ) from exc

        raw_url = extract_video_url(content, urls)
        if not raw_url:
            detail = safe_error_detail("；".join(errors), secrets=self._key_pool(), limit=300)
            if not detail:
                detail = safe_error_detail(content, secrets=self._key_pool(), limit=200)
            raise Flow2APIVideoError(
                "flow2api 视频生成失败：未返回视频地址" + (f"（{detail}）" if detail else "")
            )
        video_url = absolute_video_url(raw_url, self.settings.base_url)
        return VideoResult(
            url=video_url,
            model=str(payload.get("model") or ""),
            size=str(payload.get("aspectRatio") or ""),
            duration=str(payload.get("durationSeconds") or ""),
        )
