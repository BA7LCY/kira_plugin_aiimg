"""flow2api 视频后端：支持 Gemini 官方与 OpenAI 兼容两种视频入口。

flow2api 在服务端完成生成与轮询，最后用普通 JSON 或 SSE 流返回带视频地址的
HTML 或 Gemini fileData。本后端负责把 AIIMG 的输入映射成对应协议的请求和
视频参数，并解析出最终地址；实际下载与入库仍沿用 AIIMG 的视频运行器。
"""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import re
from html import unescape
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

import aiohttp

from ..http import (
    backoff_delay,
    current_session,
    read_capped,
    retry_after_seconds,
    safe_error_detail,
)
from ..image_format import guess_image_mime_and_ext, image_data_url, validate_image_bytes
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
_BASE_VEO_MODELS = {"veo-3.1-fast", "veo-3.1-quality", "veo-3.1-lite"}
_VIDEO_TAG_RE = re.compile(r"<video\b[^>]*>", re.IGNORECASE | re.DOTALL)
_SRC_ATTR_RE = re.compile(r"""(?<![-\w])src\s*=\s*(["'])(.*?)\1""", re.IGNORECASE | re.DOTALL)


class Flow2APIVideoError(RuntimeError):
    """flow2api 视频接口返回错误或没有给出可下载的视频地址。"""


def normalize_protocol(value: object) -> str:
    """Normalize the connection protocol; empty keeps the 1.3.0 OpenAI behavior."""
    protocol = str(value or "").strip().lower().replace("-", "_")
    if not protocol:
        return "openai"
    if protocol in {"openai", "openai_compatible", "openai_chat", "chat_completions"}:
        return "openai"
    if protocol in {"gemini", "gemini_native", "google_gemini"}:
        return "gemini"
    raise ValueError("flow2api 视频接口协议只能是 openai 或 gemini")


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


def _base_url_parts(base_url: str):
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
    return parts


def chat_completions_url(base_url: str) -> str:
    """Build the OpenAI-compatible chat endpoint from a provider base URL."""
    parts = _base_url_parts(base_url)
    path = parts.path.rstrip("/")
    if "v1beta" in path.split("/"):
        raise ValueError("flow2api_video 使用 OpenAI 兼容地址，请填到 /v1 这一层；Gemini 官方协议可填 /v1beta 或 /v1beta/models")
    if path.endswith("/chat/completions"):
        target = path
    elif path.endswith("/v1"):
        target = path + "/chat/completions"
    elif path:
        target = path + "/chat/completions"
    else:
        target = "/v1/chat/completions"
    return urlunsplit((parts.scheme, parts.netloc, target, "", ""))


def gemini_video_url(base_url: str, model: str, *, stream: bool = False) -> str:
    """Build the Gemini generateContent endpoint from a provider base URL."""
    parts = _base_url_parts(base_url)
    model_name = str(model or "").strip()
    if model_name.startswith("models/"):
        model_name = model_name[len("models/"):]
    if (
        not model_name
        or any(ch in model_name for ch in "/:?#")
        or any(ch.isspace() for ch in model_name)
    ):
        raise ValueError("flow2api 视频模型名无效")
    path = parts.path.rstrip("/")
    path = path.removesuffix("/chat/completions")
    if path.endswith("/v1beta/models"):
        base_path = path
    elif path.endswith("/v1/models"):
        base_path = path[: -len("/v1/models")] + "/v1beta/models"
    elif path.endswith("/models"):
        # flow2api 也提供不带 /v1beta 前缀的 /models/{model}:... 路由。
        base_path = path
    elif path.endswith("/v1beta"):
        base_path = path + "/models"
    elif path.endswith("/v1"):
        base_path = path[:-3] + "/v1beta/models"
    else:
        base_path = path + "/v1beta/models"
    action = "streamGenerateContent" if stream else "generateContent"
    target = f"{base_path}/{quote(model_name, safe='.-_~')}:{action}"
    query = "alt=sse" if stream else ""
    return urlunsplit((parts.scheme, parts.netloc, target, query, ""))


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


def _collect_gemini_payload(
    payload: dict[str, Any],
    contents: list[str],
    urls: list[str],
) -> None:
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        return
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        content_obj = candidate.get("content")
        parts = content_obj.get("parts") if isinstance(content_obj, dict) else None
        if not isinstance(parts, list):
            continue
        for part in parts:
            if not isinstance(part, dict):
                continue
            text = part.get("text")
            if isinstance(text, str) and text:
                contents.append(text)
            file_data = part.get("fileData") or part.get("file_data")
            if not isinstance(file_data, dict):
                continue
            mime_type = str(
                file_data.get("mimeType") or file_data.get("mime_type") or ""
            ).strip().lower()
            file_uri = file_data.get("fileUri") or file_data.get("file_uri")
            if (
                isinstance(file_uri, str)
                and file_uri.strip()
                and (not mime_type or mime_type.startswith("video/"))
            ):
                urls.append(file_uri.strip())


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
    if isinstance(choices, list):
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
    _collect_gemini_payload(payload, contents, urls)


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
    """Parse either an SSE stream or a plain JSON response from either protocol."""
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
    """Extract the first <video src> URL, then fall back to structured URLs."""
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
    """在 AIIMG 视频运行器里调用 flow2api 的 Gemini 或 OpenAI 视频入口。"""

    def __init__(self, settings: ProviderSettings, data_dir: Path | None = None):
        self.settings = copy.deepcopy(settings)
        self.provider_id = settings.id
        self._init_key_pool(self.settings)
        self.protocol = normalize_protocol(self.settings.api_protocol)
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

    def _prepare_request(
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
        call_extra = dict(extra or {})
        if str(call_extra.get("reference_video") or "").strip():
            raise FormatMismatchError("flow2api 视频不支持 TAMS 视频参考资源")
        if audio is not None or audios:
            raise FormatMismatchError(
                "flow2api 视频不支持音频输入；flow2api 只生成原生音轨，不接受音频文件"
            )
        requested_mode = str(mode or "").strip().lower()
        if requested_mode not in {"", "auto", "text", "image", "keyframe", "reference"}:
            raise FormatMismatchError("flow2api 视频只支持文生、图生、首尾帧或参考图模式")
        image_paths = [Path(item) for item in (images or []) if item]
        end_path = Path(last_frame) if last_frame is not None else None
        if requested_mode in {"", "auto"}:
            if end_path is not None:
                requested_mode = "keyframe"
            elif image_paths:
                requested_mode = "image"
            else:
                requested_mode = "text"
        if requested_mode == "text":
            if image_paths or end_path is not None:
                raise FormatMismatchError("文生视频模式不能带参考图或首尾帧")
        elif requested_mode == "image":
            if end_path is not None:
                raise FormatMismatchError("首尾帧模式需要同时设置首帧和尾帧")
            if not image_paths:
                raise FormatMismatchError("图生视频模式需要输入图片")
            if len(image_paths) > 1:
                raise FormatMismatchError(
                    "图生视频模式只支持一张首帧图；多张参考图请用参考图模式，首尾帧请用 keyframe 模式"
                )
        elif requested_mode == "keyframe":
            if end_path is not None:
                if len(image_paths) != 1:
                    raise FormatMismatchError("首尾帧模式需要一张首帧图和一张尾帧图")
                image_paths = [image_paths[0], end_path]
            elif len(image_paths) != 2:
                raise FormatMismatchError("首尾帧模式需要一张首帧图和一张尾帧图")
        elif requested_mode == "reference":
            if end_path is not None:
                raise FormatMismatchError("参考图模式不能同时使用尾帧")
            if not image_paths:
                raise FormatMismatchError("参考图视频模式需要输入参考图")
            if len(image_paths) > 3:
                raise FormatMismatchError("flow2api 视频最多支持 3 张参考图")

        effective_model = str(
            (model_options or {}).get("model") or self.settings.model or ""
        ).strip()
        if not effective_model:
            raise ValueError("flow2api 视频需要选择模型")
        model_lower = effective_model.lower()
        if requested_mode == "keyframe" and model_lower.startswith("omni-"):
            raise FormatMismatchError(
                "Omni 模型不支持首尾帧；请改用 Veo 3.1 模型，或改用参考图模式"
            )
        if (
            requested_mode == "reference"
            and model_lower in _BASE_VEO_MODELS
            and len(image_paths) < 3
        ):
            raise FormatMismatchError(
                "Veo 3.1 基础别名在参考图模式下需要 3 张参考图；"
                "当前只有 "
                f"{len(image_paths)} 张，请补齐参考图、改用完整 r2v 模型 ID，或改用 Omni 模型"
            )

        # 工具传入优先于连接默认；两者都为空时不发送时长或画幅字段。
        seconds_text = str(seconds or "").strip()
        if not seconds_text:
            seconds_text = str(self.settings.default_seconds or "").strip()
        seconds_value = 0
        if seconds_text:
            if not (seconds_text.isascii() and seconds_text.isdigit()):
                raise ValueError("seconds 要填整数秒数")
            seconds_value = int(seconds_text)
            if seconds_value <= 0:
                raise ValueError("seconds 必须大于 0")
            if not 3 <= seconds_value <= 15:
                raise ValueError(
                    "flow2api 视频只支持 3 到 15 秒时长；请改用该范围内的秒数后重试"
                )

        aspect_raw = str(call_extra.get("aspect_ratio") or "").strip()
        if not aspect_raw:
            aspect_raw = str(self.settings.default_aspect_ratio or "").strip()
        aspect_ratio = normalize_aspect_ratio(aspect_raw)
        if aspect_raw and not aspect_ratio:
            raise ValueError("flow2api 视频只支持 16:9 或 9:16 画幅；请改用受支持的画幅后重试")
        return {
            "mode": requested_mode,
            "model": effective_model,
            "image_paths": image_paths,
            "seconds": seconds_value,
            "aspect_ratio": aspect_ratio,
        }

    def _read_images(self, image_paths: list[Path]) -> list[tuple[bytes, str]]:
        images: list[tuple[bytes, str]] = []
        for image_path in image_paths:
            if not image_path.is_file():
                raise ValueError("参考图文件不存在或不可用")
            try:
                data = image_path.read_bytes()
            except OSError as exc:
                raise ValueError("参考图读取失败") from exc
            validate_image_bytes(data)
            mime_type, _ = guess_image_mime_and_ext(data)
            images.append((data, mime_type))
        return images

    def _build_request(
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
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        context = self._prepare_request(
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
        image_data = self._read_images(context["image_paths"])
        context["image_count"] = len(image_data)
        if self.protocol == "gemini":
            parts: list[dict[str, Any]] = [{"text": str(prompt or "")}]
            for data, mime_type in image_data:
                parts.append(
                    {
                        "inlineData": {
                            "mimeType": mime_type,
                            "data": base64.b64encode(data).decode("ascii"),
                        }
                    }
                )
            payload: dict[str, Any] = {
                "contents": [{"role": "user", "parts": parts}],
            }
            generation_config: dict[str, Any] = {}
            if context["aspect_ratio"]:
                generation_config["imageConfig"] = {
                    "aspectRatio": context["aspect_ratio"]
                }
            if context["seconds"]:
                generation_config["videoConfig"] = {
                    "durationSeconds": context["seconds"]
                }
            if generation_config:
                payload["generationConfig"] = generation_config
            return payload, context

        content: list[dict[str, Any]] = [{"type": "text", "text": str(prompt or "")}]
        for data, _ in image_data:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": image_data_url(data)},
                }
            )
        payload = {
            "model": context["model"],
            "messages": [{"role": "user", "content": content}],
            "stream": self.use_stream,
        }
        if context["seconds"]:
            payload["durationSeconds"] = context["seconds"]
        if context["aspect_ratio"]:
            payload["aspectRatio"] = context["aspect_ratio"]
        return payload, context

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
        """Build the protocol payload and validate all video inputs."""
        payload, _ = self._build_request(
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
        payload, context = self._build_request(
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
        if self.protocol == "gemini":
            url = gemini_video_url(
                self.settings.base_url, context["model"], stream=self.use_stream
            )
        else:
            url = chat_completions_url(self.settings.base_url)
        if not self._key_pool():
            raise Flow2APIVideoError("flow2api 没有配置 API Key")
        timeout = aiohttp.ClientTimeout(total=float(self.timeout))
        session = await self._session_get()
        key = self._pick_key()
        tried_keys = {key}
        attempt = 0
        logger.info(
            "[aiimg] flow2api 视频请求：protocol=%s model=%s stream=%s images=%d",
            self.protocol,
            context["model"],
            self.use_stream,
            context["image_count"],
        )
        while True:
            headers = {
                "Authorization": f"Bearer {key}",
                "Accept": "text/event-stream" if self.use_stream else "application/json",
            }
            if self.protocol == "gemini":
                headers["x-goog-api-key"] = key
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
            model=context["model"],
            size=str(context["aspect_ratio"] or ""),
            duration=str(context["seconds"] or ""),
        )
