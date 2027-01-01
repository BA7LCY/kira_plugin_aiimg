"""TensorArt TAMS：任务请求、明确的工作流绑定与有上限的媒体传输。"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import re
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

import aiohttp

from ..http import current_session
from ..image_format import guess_image_mime_and_ext, image_dimensions, validate_image_bytes
from ..logbook import get_logger
from ..net import URLFetchPolicy, ensure_peer_allowed, ensure_url_allowed, origin
from .base import (
    FormatMismatchError, ImageBackend, ImageResult, KeyPoolMixin, ProviderSettings,
    StopProviderChain, VideoBackend, VideoResult, model_settings_view, resolve_preset_video_mode,
)

logger = get_logger("provider.tams")
_MAX_JSON_BYTES = 2 * 1024 * 1024
_ACTIVE_STATES = frozenset({"DEFAULT", "CREATED", "PENDING", "RUNNING", "WAITING"})
_RESOURCE_ID = re.compile(r"[A-Za-z0-9_-]{1,200}\Z")


def _object(value: Any, name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"TAMS {name} 必须是 JSON 对象")
    return copy.deepcopy(value)


def _integer(value: Any, name: str, *, minimum: int = 1, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not re.fullmatch(r"-?\d+", str(value)):
        raise ValueError(f"TAMS {name} 必须是整数")
    number = int(value)
    if number < minimum or (maximum is not None and number > maximum):
        raise ValueError(f"TAMS {name} 超出支持范围")
    return number


def _model_id(value: Any, name: str = "模型 ID") -> str:
    return str(_integer(value, name, maximum=2**64 - 1))


def _http_url(value: Any) -> str:
    text = str(value or "").strip()
    parts = urlsplit(text)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password or parts.fragment:
        raise ValueError("TAMS 返回的媒体地址无效")
    return text


def _base_url(value: str) -> str:
    base = _http_url(value).rstrip("/")
    if urlsplit(base).query:
        raise ValueError("TAMS Endpoint 不能带查询参数")
    return base if base.endswith("/v1") else base + "/v1"


def _loras(value: Any, *, workspace: bool = False) -> dict:
    lora = _object(value, "lora")
    items = lora.get("items", [])
    if not isinstance(items, list):
        raise ValueError("TAMS lora.items 必须是列表")
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("TAMS 每条 LoRA 必须是对象")
        model = item.pop("lora_model", None) if workspace else None
        item["loraModel"] = _model_id(item.get("loraModel") or model, "LoRA 模型 ID")
        weight = item.get("weight")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight):
            raise ValueError("TAMS LoRA weight 必须是有限数字")
        if workspace:
            item["lora_model"] = item.pop("loraModel")
    return lora


def _prompt_with_lora_trigger(prompt: str, trigger_word: Any, tams: Any) -> str:
    """仅在有效图片参数包含 LoRA 时追加该模型行的完整触发词。"""
    if not isinstance(trigger_word, str):
        return prompt
    trigger = trigger_word.strip()
    if not trigger or trigger in prompt:
        return prompt
    image = tams.get("image") if isinstance(tams, dict) else None
    lora = image.get("lora") if isinstance(image, dict) else None
    items = lora.get("items") if isinstance(lora, dict) else None
    if not isinstance(items, list) or not items:
        return prompt
    return prompt.rstrip() + " " + trigger


def _validate_video_inputs(mode: str, image_count: int, has_last_frame: bool, has_reference: bool) -> None:
    """校验 TAMS 原生模式与首尾帧、参考视频的输入组合。"""
    if mode not in {"", "auto", "text", "keyframe", "reference"}:
        raise ValueError("TAMS 视频模式无效")
    if mode == "keyframe" and not image_count:
        raise ValueError("TAMS keyframe 模式需要首帧")
    if mode == "reference" and not (image_count or has_reference):
        raise ValueError("TAMS reference 模式需要图片或已有视频资源 ID")
    if mode == "text" and (image_count or has_last_frame or has_reference):
        raise ValueError("TAMS text 模式不能带首帧、尾帧或视频参考")
    if has_last_frame and not image_count:
        raise ValueError("TAMS 首尾帧场景需要同时提供首帧")


class TensorArtTAMSBackend(KeyPoolMixin, ImageBackend, VideoBackend):
    """同一连接实例承接图片和视频任务，并持有共享的限流、密钥及余额状态。"""

    def __init__(self, settings: ProviderSettings, *, data_dir: Path | None = None,
                 policy: URLFetchPolicy | None = None, image_max_bytes: int = 24 * 1024 * 1024):
        self.settings = copy.deepcopy(settings)
        self.provider_id = settings.id
        self.supports_edit = settings.supports_edit
        self.base_url = _base_url(settings.base_url)
        self.tams = _object(settings.tams, "配置")
        self.data_dir = data_dir
        self.image_max_bytes = int(image_max_bytes or 24 * 1024 * 1024)
        self.policy = policy or URLFetchPolicy(trusted_origins=frozenset({origin(self.base_url)}))
        self.proxy_url = settings.proxy_url or None
        self.timeout = max(1, int(settings.timeout))
        self.request_timeout = max(1, int(settings.request_timeout))
        self.poll_interval = max(0.1, float(settings.poll_interval))
        self.max_retries = max(0, int(settings.max_retries))
        self.request_interval = 0.2
        self._next_request = 0.0
        self._request_lock = asyncio.Lock()
        self._operations: set[asyncio.Task] = set()
        self._cleanup: set[asyncio.Task] = set()
        self._closed = False
        self._init_key_pool(settings)
        from ..tams_balance import TamsBalanceClient
        self._balance = TamsBalanceClient(
            settings.balance_app_id, settings.balance_login_token,
            proxy_url=settings.proxy_url, policy=self.policy, request_timeout=settings.request_timeout,
        )
        self._usage_jobs: dict[str, None] = {}
        self._finance_task: asyncio.Task | None = None
        self._finance_dirty = False

    def _key_pool(self) -> list[str]:
        return [key for key in self.settings.api_keys if str(key).strip()]

    def _key_logger(self):
        return logger

    def _redact(self, value: Any) -> str:
        text = str(value)
        secrets = [*self.settings.api_keys, self.settings.balance_login_token]
        def visit(item, secret=False):
            if isinstance(item, dict):
                field_name = str(item.get("fieldName", "")).replace("_", "").lower()
                field_secret = field_name == "apikeys" or field_name.endswith(("key", "token", "password"))
                for key, child in item.items():
                    name = str(key).replace("_", "").lower()
                    named_secret = name == "apikeys" or name.endswith(("key", "token", "password"))
                    visit(child, secret or named_secret or (key == "fieldValue" and field_secret))
            elif isinstance(item, list):
                for child in item:
                    visit(child, secret)
            elif secret and isinstance(item, str):
                secrets.append(item)
        visit(self.tams)
        for secret in sorted((s for s in secrets if s), key=len, reverse=True):
            text = text.replace(secret, "[redacted]")
        return re.sub(r"(https?://[^\s\"<>?]+)\?[^\s\"<>]+", r"\1?…", text)[:300]

    def _address_error(self, exc: ValueError, url: str, stage: str, check: str) -> ValueError:
        # 只回显固定的安全校验文案，外部异常文本可能夹带凭据。
        reason = str(exc)
        if reason not in {
            "图片地址无效", "图片地址不允许指向本机或内网名称", "图片域名解析失败",
            "图片域名解析结果无效", "图片地址不允许指向内网",
            "无法确认图片地址连到哪里，已拒绝", "图片地址实际连接到内网",
        }:
            reason = "图片地址校验失败"
        safe_origin = "[unknown]"
        try:
            value = origin(url)
            parts = urlsplit(value)
            if value and parts.username is None and parts.password is None:
                safe_origin = self._redact(value)
        except Exception:
            # 诊断信息生成失败时，仍保留原有地址拒绝。
            pass
        return ValueError(f"{reason}（TAMS 阶段={stage}；检查={check}；origin={safe_origin}）")

    async def account_balance(self, *, force: bool = False) -> dict:
        return await self._balance.refresh(force=force)

    def _usage_completed(self, job: dict) -> None:
        job_id = str(job.get("id") or "")
        if job_id in self._usage_jobs:
            return
        self._usage_jobs[job_id] = None
        if len(self._usage_jobs) > 1024:
            self._usage_jobs.pop(next(iter(self._usage_jobs)))
        self._balance.note_usage(job_id, job.get("credits"))
        snapshot = self._balance.snapshot()
        cost = (snapshot.get("last_usage") or {}).get("credits")
        balance = snapshot.get("balance")
        balance_text = f"{balance} 点（上次查询）" if balance is not None else "未知"
        logger.info(
            "[aiimg] TAMS 使用：任务 %s；上游消耗 %s；官方余额 %s",
            self._redact(job_id), f"{cost} 点" if cost is not None else "未知", balance_text,
        )
        if snapshot.get("configured") and not self._closed:
            self._finance_dirty = True
            if self._finance_task is None or self._finance_task.done():
                self._finance_task = asyncio.create_task(self._refresh_usage_balance())

    async def _refresh_usage_balance(self) -> None:
        try:
            # 后台合并并发完成后的余额刷新，不让图片下载等待它。
            while self._finance_dirty and not self._closed:
                self._finance_dirty = False
                try:
                    snapshot = await self._balance.refresh(force=True)
                except Exception:
                    snapshot = {"balance": None, "error": "余额查询未完成"}
                balance = snapshot.get("balance")
                balance_text = f"{balance} 点" if balance is not None else "未知"
                if snapshot.get("error") or snapshot.get("stale"):
                    balance_text += "（余额未更新）"
                logger.info("[aiimg] TAMS 使用后刷新：官方余额 %s", balance_text)
        finally:
            self._finance_task = None

    async def _wait_request(self, deadline: float) -> None:
        async with self._request_lock:
            wait = max(0.0, self._next_request - time.monotonic())
            if time.monotonic() + wait >= deadline:
                raise TimeoutError("TAMS 请求等待超时")
            if wait:
                await asyncio.sleep(wait)
            self._next_request = time.monotonic() + self.request_interval

    async def _api_json(self, method: str, route: str, key: str, deadline: float,
                        body: dict | None = None) -> dict:
        """按连接限流读取 API JSON；GET 有重试预算，其他方法只发送一次。"""
        url = self.base_url + route
        stage = "API资源" if route == "/resource/image" else "其它API"
        if body is not None:
            encoded = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if len(encoded) > _MAX_JSON_BYTES:
                raise ValueError("TAMS 请求 JSON 超过 2 MB")
        attempts = self.max_retries + 1 if method == "GET" else 1
        for attempt in range(attempts):
            await self._wait_request(deadline)
            try:
                await ensure_url_allowed(url, self.policy)
            except ValueError as exc:
                raise self._address_error(exc, url, stage, "DNS") from None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("TAMS 请求超时")
            session = await current_session()
            try:
                async with session.request(
                    method, url, json=body, headers={"Authorization": f"Bearer {key}"},
                    proxy=self.proxy_url, allow_redirects=False,
                    timeout=aiohttp.ClientTimeout(total=min(self.request_timeout, remaining)),
                ) as response:
                    try:
                        await ensure_peer_allowed(response, url, self.policy)
                    except ValueError as exc:
                        raise self._address_error(exc, url, stage, "peer") from None
                    chunks, total = [], 0
                    async for chunk in response.content.iter_chunked(64 * 1024):
                        total += len(chunk)
                        if total > _MAX_JSON_BYTES:
                            raise StopProviderChain("TAMS 响应 JSON 超过 2 MB")
                        chunks.append(chunk)
                    raw = b"".join(chunks)
                    self._handle_key_status(key, response.status)
                    if response.status >= 500 or response.status == 429:
                        if attempt + 1 < attempts:
                            continue
                    if not 200 <= response.status < 300:
                        detail = self._redact(raw.decode("utf-8", "replace"))
                        raise StopProviderChain(f"TAMS HTTP {response.status}: {detail}")
                    try:
                        result = json.loads(raw) if raw else {}
                    except ValueError as exc:
                        raise StopProviderChain("TAMS 返回的内容不是 JSON") from exc
                    if not isinstance(result, dict):
                        raise StopProviderChain("TAMS 返回的 JSON 不是对象")
                    if result.get("code") not in (None, 0, "0"):
                        raise StopProviderChain("TAMS 接口拒绝：" + self._redact(result.get("message") or result["code"]))
                    return result
            except (aiohttp.ClientError, TimeoutError, asyncio.TimeoutError) as exc:
                if attempt + 1 < attempts:
                    continue
                # 创建请求可能已到上游；沿用停链保护，不自动重复创建。
                suffix = "；创建结果不确定，不会自动重新创建" if method == "POST" and route.startswith("/jobs") else ""
                raise StopProviderChain("TAMS 网络请求失败：" + self._redact(exc) + suffix) from exc
        raise StopProviderChain("TAMS 请求失败")

    async def _transfer(self, method: str, url: str, deadline: float, *,
                        data: bytes | None = None, headers: dict | None = None) -> bytes:
        """在地址、时间和大小边界内传输媒体，不主动附加 TAMS API 密钥。"""
        current = _http_url(url)
        stage = "参考图上传PUT" if method == "PUT" else "结果GET"
        cap = self.image_max_bytes if method == "GET" else _MAX_JSON_BYTES
        if any(secret and secret in str(value) for secret in self.settings.api_keys for value in (headers or {}).values()):
            raise StopProviderChain("TAMS 上传 headers 不能夹带 API 密钥")
        session = await current_session()
        for _ in range(6):
            try:
                await ensure_url_allowed(current, self.policy)
            except ValueError as exc:
                raise self._address_error(exc, current, stage, "DNS") from None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("TAMS 图片传输超时")
            # 传输调用不主动附加 TAMS Bearer 令牌，避免发给预签名地址或 CDN。
            async with session.request(
                method, current, data=data, headers=headers,
                proxy=self.proxy_url, allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=min(self.request_timeout, remaining)),
            ) as response:
                try:
                    await ensure_peer_allowed(response, current, self.policy)
                except ValueError as exc:
                    raise self._address_error(exc, current, stage, "peer") from None
                if method == "GET" and response.status in {301, 302, 303, 307, 308}:
                    location = response.headers.get("Location")
                    if not location:
                        raise StopProviderChain("TAMS 图片重定向缺少地址")
                    current = _http_url(urljoin(current, location))
                    continue
                if not 200 <= response.status < 300:
                    raise StopProviderChain(f"TAMS 图片传输 HTTP {response.status}")
                chunks, total = [], 0
                async for chunk in response.content.iter_chunked(64 * 1024):
                    total += len(chunk)
                    if total > cap:
                        raise StopProviderChain("TAMS 图片传输内容超过插件大小限制")
                    chunks.append(chunk)
                return b"".join(chunks)
        raise StopProviderChain("TAMS 图片重定向次数过多")

    async def _upload_image(self, path: Path, key: str, deadline: float) -> str:
        def read_image():
            if Path(path).stat().st_size > self.image_max_bytes:
                raise ValueError("TAMS 输入图片超过插件大小限制")
            with Path(path).open("rb") as stream:
                value = stream.read(self.image_max_bytes + 1)
            validate_image_bytes(value, self.image_max_bytes)
            return value
        data = await asyncio.to_thread(read_image)
        resource = await self._api_json("POST", "/resource/image", key, deadline, {"expireSec": 3600})
        resource_id = str(resource.get("resourceId") or "")
        if not _RESOURCE_ID.fullmatch(resource_id):
            raise StopProviderChain("TAMS 图片上传缺少有效 resourceId")
        headers = _object(resource.get("headers"), "上传 headers")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in headers.items()):
            raise StopProviderChain("TAMS 上传 headers 格式错误")
        # 上传只使用上游下发的 headers，不额外附加 API Key。
        await self._transfer("PUT", resource.get("putUrl"), deadline, data=data, headers=headers)
        return resource_id

    def _image_size(self, config: dict, intent: Any, size_hint: str, *, ordinary: bool = True,
                    model_options: dict | None = None, _settings: ProviderSettings | None = None) -> tuple[int, int]:
        if _settings is None and model_options is not None:
            _settings = model_settings_view(self.settings, model_options)
        settings = self.settings if _settings is None else _settings
        from ..output_spec import OutputIntent, merge_output_intents, parse_output_intent
        chosen = merge_output_intents(intent, parse_output_intent(size_hint)) if size_hint else (intent or OutputIntent())
        default = parse_output_intent(settings.default_size) if settings.default_size else OutputIntent()
        if not (chosen.exact_size or chosen.aspect_ratio or chosen.resolution) and not any(k in config for k in ("width", "height")):
            chosen = default
        default_width, default_height = map(int, default.exact_size.split("x")) if default.exact_size else (1024, 1024)
        if chosen.exact_size:
            width, height = map(int, chosen.exact_size.split("x"))
        else:
            width = _integer(config.get("width", default_width), "图片 width")
            height = _integer(config.get("height", default_height), "图片 height")
            if chosen.resolution in {"2K", "4K"} and ordinary:
                raise FormatMismatchError("TAMS 普通生图尺寸最大 1536，不能满足 2K/4K")
            if not ordinary and chosen.resolution:
                edge = {"1K": 1024, "2K": 2048, "4K": 4096}.get(chosen.resolution)
                if edge:
                    width = height = edge
            if chosen.aspect_ratio and not ordinary:
                a, b = map(int, chosen.aspect_ratio.split(":"))
                edge = max(width, height)
                width, height = (edge, max(1, round(edge * b / a))) if a >= b else (max(1, round(edge * a / b)), edge)
            elif chosen.aspect_ratio:
                a, b = map(int, chosen.aspect_ratio.split(":"))
                target_area = width * height
                sizes = [(w, h) for w in range(512, 1537, 64) for h in range(512, 1537, 64)]
                width, height = min(sizes, key=lambda p: abs(math.log((p[0] / p[1]) / (a / b))) * 10 + abs(math.log(p[0] * p[1] / target_area)))
        if ordinary and any(v < 512 or v > 1536 or v % 64 for v in (width, height)):
            raise FormatMismatchError("TAMS 普通图片宽高需为 512–1536 的 64 倍数")
        if min(width, height) < 1:
            raise FormatMismatchError("TAMS 图片宽高必须是正整数")
        return width, height

    def build_image_payload(self, prompt: str, *, intent: Any = None, size_hint: str = "",
                            model: str = "", image_ids: list[str] | None = None,
                            extra: dict | None = None, model_options: dict | None = None,
                            _settings: ProviderSettings | None = None) -> dict:
        """组装普通图片任务；多图必须走明确逐图绑定的工作流，不在这里静默丢图。"""
        if _settings is None and model_options is not None:
            _settings = model_settings_view(self.settings, model_options)
        settings = self.settings if _settings is None else _settings
        tams = self.tams if _settings is None else _settings.tams
        options = copy.deepcopy(dict(extra or {}))
        unsupported = [name for name in ("quality", "complexity", "background", "moderation", "output_compression") if name in options and options[name] not in ("", None, -1)]
        if unsupported:
            raise FormatMismatchError("TAMS 不支持这些 OpenAI 图片参数：" + "/".join(unsupported))
        count = _integer(options.get("n", 1), "count", maximum=4)
        if len(image_ids or []) > 1:
            raise FormatMismatchError("TAMS 普通图生图只支持一张输入图；多人物请配置明确逐图绑定的工作流")
        diffusion = _object(tams.get("image", {}), "image")
        width, height = self._image_size(diffusion, intent, size_hint, **({"_settings": _settings} if _settings is not None else {}))
        diffusion.update(sdModel=_model_id(model or settings.model or diffusion.get("sdModel")), width=width, height=height,
                         prompts=[{"text": str(prompt)}])
        diffusion.setdefault("sdVae", "Automatic")
        diffusion.setdefault("sampler", "DPM++ 2M Karras")
        diffusion.setdefault("steps", 20)
        diffusion.setdefault("cfgScale", 7)
        diffusion.setdefault("negativePrompts", [])
        if "lora" in diffusion:
            diffusion["lora"] = _loras(diffusion["lora"])
        if "steps" in diffusion:
            diffusion["steps"] = _integer(diffusion["steps"], "steps", maximum=60)
        if "clipSkip" in diffusion:
            diffusion["clipSkip"] = _integer(diffusion["clipSkip"], "clipSkip", minimum=-(2**31), maximum=2**31 - 1)
        if "cfgScale" in diffusion:
            scale = diffusion["cfgScale"]
            if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale > 30:
                raise ValueError("TAMS cfgScale 必须是有限数字且不超过 30")
        initialize = {"seed": _integer(tams.get("seed", 0), "seed", minimum=0), "count": count}
        if image_ids:
            initialize["imageResourceId"] = image_ids[0]
            diffusion.setdefault("denoisingStrength", 0.75)
        return {"requestId": uuid.uuid4().hex, "stages": [
            {"type": "INPUT_INITIALIZE", "inputInitialize": initialize},
            {"type": "DIFFUSION", "diffusion": diffusion},
        ]}

    def build_video_payload(self, prompt: str, *, seconds: str = "", mode: str = "",
                            image_ids: list[str] | None = None, last_frame_id: str = "",
                            extra: dict | None = None, model_options: dict | None = None,
                            _settings: ProviderSettings | None = None) -> dict:
        """组装原生视频任务，不套用预设未声明的通用默认。

        只在 parameters 明确声明且调用方未给值时补入 mode、seconds、aspect_ratio。
        有预设时把固定 inp/controlnet 算入实际输入校验，再映射原生模式；
        model_options 为 None 时沿用旧原生路径；workflow 另有逐图绑定入口。
        """
        if _settings is None and model_options is not None:
            model_options = copy.deepcopy(model_options)
            _settings = model_settings_view(self.settings, model_options, feature="video")
        tams = self.tams if _settings is None else _settings.tams
        parameters = (model_options or {}).get("parameters") or {}
        if _settings is not None:
            # 仅补入预设 parameters 明确声明、调用方未给值的 seconds/mode；
            # 未声明的通用默认不覆盖 TAMS 原生配置。
            if not seconds and "seconds" in parameters:
                seconds = _settings.seconds
            if not mode and "mode" in parameters:
                mode = _settings.mode
        video = _object(tams.get("video", {}), "video")
        options = copy.deepcopy(dict(extra or {}))
        # 只有预设明确声明 aspect_ratio，才补入调用方未给的比例。
        if _settings is not None and "aspect_ratio" in parameters and not options.get("aspect_ratio"):
            options["aspect_ratio"] = _settings.aspect_ratio
        dialect = tams.get("video_dialect", "workspace")
        if dialect not in {"camel", "workspace"}:
            raise ValueError("TAMS video_dialect 只能是 camel/workspace")
        workspace = dialect == "workspace"
        images = image_ids or []
        reference = str(options.get("reference_video") or "").strip()
        if reference and not _RESOURCE_ID.fullmatch(reference):
            raise ValueError("TAMS 视频参考需为已有资源 ID，不是 URL 或本地路径")
        if len(images) > 1:
            raise ValueError("TAMS 普通图生视频只收一张首帧；多图请使用工作流")
        if model_options is not None:
            # 固定 inp/controlnet 也属于实际输入：先校验预设能力，
            # 再把通用 image 映射为原生 keyframe。
            inp = video.get("inp")
            inp_args = inp.get("args", []) if isinstance(inp, dict) else []
            inp_args = inp_args if isinstance(inp_args, list) else []
            control = video.get("controlnet")
            control_args = control.get("args", []) if isinstance(control, dict) else []
            control_args = control_args if isinstance(control_args, list) else []
            has_first = bool(images) or any(isinstance(arg, dict) and arg.get("startImageResourceId") for arg in inp_args)
            has_last = bool(last_frame_id) or any(isinstance(arg, dict) and arg.get("endImageResourceId") for arg in inp_args)
            has_reference = bool(reference) or any(isinstance(arg, dict) and arg.get("inputVideoResourceId") for arg in control_args)
            canonical = resolve_preset_video_mode(
                model_options, mode=mode, has_first_frame=has_first,
                has_last_frame=has_last, has_reference=has_reference,
            )
            mode = "keyframe" if canonical == "image" else canonical
            _validate_video_inputs(mode, max(len(images), int(has_first)), has_last, has_reference)
        else:
            _validate_video_inputs(mode, len(images), bool(last_frame_id), bool(reference))
        video["sdModel"] = _model_id(tams.get("video_model") or video.get("sdModel"), "视频模型 ID")
        for name in ("width", "height", "fps"):
            if name not in video:
                raise ValueError(f"请在 TAMS video 中配置模型要求的 {name}")
            video[name] = _integer(video[name], name)
        ratio = str(options.get("aspect_ratio") or "")
        if ratio:
            sizes = tams.get("video_sizes", {})
            if ratio in sizes:
                size = sizes[ratio]
                if not isinstance(size, list) or len(size) != 2:
                    raise ValueError("TAMS video_sizes 的每个比例需对应 [宽,高]")
                video["width"], video["height"] = (_integer(size[0], "width"), _integer(size[1], "height"))
            else:
                a, b = map(int, ratio.split(":"))
                if abs(video["width"] / video["height"] - a / b) > 0.03:
                    raise FormatMismatchError("TAMS video_sizes 未配置此比例的模型兼容分辨率")
        if seconds:
            frames = _integer(seconds, "seconds") * video["fps"] + 1
            step = _integer(tams.get("video_frame_step", 1), "video_frame_step")
            video["totalFrames"] = math.ceil((frames - 1) / step) * step + 1
        if "totalFrames" not in video:
            raise ValueError("请在 TAMS video 中配置 totalFrames 或指定时长")
        video["totalFrames"] = _integer(video["totalFrames"], "totalFrames", maximum=255)
        if "video_frame_step" in tams and (video["totalFrames"] - 1) % _integer(tams["video_frame_step"], "video_frame_step"):
            raise ValueError("TAMS totalFrames 不符合配置的 video_frame_step*n+1")
        video["prompts"] = [{"text": str(prompt)}]
        video.setdefault("negativePrompts", [])
        video.setdefault("generationMode", "STABLE" if workspace else ("IMAGE_TO_VIDEO" if images else "TEXT_TO_VIDEO"))
        if video["generationMode"] not in ({"STABLE"} if workspace else {"DEFAULT", "TEXT_TO_VIDEO", "IMAGE_TO_VIDEO"}):
            raise ValueError("TAMS generationMode 与所选视频文档格式不匹配")
        if "lora" in video:
            video["lora"] = _loras(video["lora"], workspace=workspace)
        initialize = {"seed": str(tams.get("seed", -1)) if workspace else _integer(tams.get("seed", 0), "seed", minimum=0), "count": 1}
        if last_frame_id:
            if video.get("inp"):
                raise ValueError("TAMS 已配置固定 inp，不能再叠加本次首尾帧")
            video["inp"] = {"args": [{"startImageResourceId": images[0], "endImageResourceId": last_frame_id}]}
        elif images:
            initialize["imageResourceId"] = images[0]
        if reference:
            control = _object(video.get("controlnet", {}), "controlnet")
            args = control.get("args", [])
            if not isinstance(args, list):
                raise ValueError("TAMS controlnet.args 必须是列表")
            preprocessor = str(tams.get("video_preprocessor") or "depth").strip()
            if not preprocessor:
                raise ValueError("TAMS 视频参考需配置 preprocessor")
            args.append({"inputVideoResourceId": reference, "preprocessor": preprocessor})
            control["args"] = args
            video["controlnet"] = control
        return {"requestId": uuid.uuid4().hex, "stages": [
            {"type": "INPUT_INITIALIZE", "inputInitialize": initialize},
            {"type": "VIDEO_DIFFUSION", "video_diffusion" if workspace else "videoDiffusion": video},
        ]}

    def _workflow_config(self, kind: str, sources: set[str], *, model_options: dict | None = None,
                         _settings: ProviderSettings | None = None) -> dict | None:
        """校验工作流的 templateId/params 和逐字段绑定。

        必须明确绑定 prompt 及本次每个媒体来源；未配置时返回 None。
        这条绑定边界与原生视频 inp/controlnet 的固定资源检查分开。
        """
        if _settings is None and model_options is not None:
            _settings = model_settings_view(self.settings, model_options, feature=kind)
        tams = self.tams if _settings is None else _settings.tams
        value = tams.get(kind + "_workflow")
        if value is None:
            return None
        config = _object(value, kind + "_workflow")
        if bool(config.get("templateId")) == bool(config.get("params")):
            raise ValueError("TAMS 工作流需且仅需配置 templateId 或 params")
        bindings = config.get("bindings", [])
        if not isinstance(bindings, list):
            raise ValueError("TAMS 工作流 bindings 必须是列表")
        available = sources | {"prompt", "width", "height", "model", "seed", "n", "seconds"}
        mapped, targets = set(), set()
        for binding in bindings:
            if not isinstance(binding, dict):
                raise ValueError("TAMS 工作流每条绑定需为对象")
            source = binding.get("source")
            target = (str(binding.get("nodeId") or ""), str(binding.get("fieldName") or ""))
            if source not in available or not all(target) or target in targets:
                raise ValueError("TAMS 工作流绑定来源/目标无效或目标重复")
            mapped.add(source)
            targets.add(target)
        if "prompt" not in mapped or sources - mapped:
            raise ValueError("TAMS 工作流必须明确绑定 prompt 和本次每张参考图/视频，不能静默遗漏")
        if config.get("templateId"):
            config["templateId"] = _model_id(config["templateId"], "模板 ID")
        else:
            config["params"] = _object(config["params"], "工作流 params")
            for node in config["params"].values():
                if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
                    raise ValueError("TAMS 每个工作流节点需有 inputs 对象")
                if "class_type" in node and "classType" not in node:
                    node["classType"] = node.pop("class_type")
                if not isinstance(node.get("classType"), str) or not node["classType"]:
                    raise ValueError("TAMS 每个工作流节点需有 classType")
            for node_id, field in targets:
                if node_id not in config["params"] or field not in config["params"][node_id]["inputs"]:
                    raise ValueError("TAMS 工作流绑定指向不存在的节点字段")
        return config

    async def _workflow_payload(self, config: dict, context: dict, key: str, deadline: float) -> tuple[str, dict]:
        """按逐字段绑定组装工作流请求，启用预检时必须先通过检查。"""
        body = {"requestId": uuid.uuid4().hex}
        if config.get("templateId"):
            template = await self._api_json("GET", "/workflows/" + config["templateId"], key, deadline)
            fields = _object(template.get("fields"), "模板 fields")
            attrs = fields.get("fieldAttrs")
            if not isinstance(attrs, list) or any(not isinstance(a, dict) for a in attrs):
                raise ValueError("TAMS 模板未返回 fieldAttrs 列表")
            indexed = {(str(a.get("nodeId")), str(a.get("fieldName"))): a for a in attrs}
            overrides = _object(config.get("fields", {"fieldAttrs": []}), "模板配置 fields").get("fieldAttrs")
            if not isinstance(overrides, list):
                raise ValueError("TAMS 模板配置 fieldAttrs 必须是列表")
            for attr in overrides:
                if not isinstance(attr, dict):
                    raise ValueError("TAMS 模板每条 fieldAttrs 必须为对象")
                target = (str(attr.get("nodeId")), str(attr.get("fieldName")))
                if target not in indexed or "fieldValue" not in attr:
                    raise ValueError("TAMS 模板配置引用了未知字段或缺少 fieldValue")
                indexed[target]["fieldValue"] = copy.deepcopy(attr["fieldValue"])
            for binding in config["bindings"]:
                target = (str(binding["nodeId"]), str(binding["fieldName"]))
                if target not in indexed:
                    raise ValueError("TAMS 模板绑定指向未知字段")
                indexed[target]["fieldValue"] = copy.deepcopy(context[binding["source"]])
            if any(a.get("fieldValue") is None for a in attrs):
                raise ValueError("TAMS 模板仍有空字段，请补齐 fields 或 bindings")
            body.update(templateId=config["templateId"], fields=fields)
            route, check_route = "/jobs/workflow/template", "/workflows/template/check"
            check = {"templateId": config["templateId"], "fields": fields}
        else:
            params = copy.deepcopy(config["params"])
            for binding in config["bindings"]:
                params[str(binding["nodeId"])]["inputs"][str(binding["fieldName"])] = copy.deepcopy(context[binding["source"]])
            body["params"] = params
            route, check_route, check = "/jobs/workflow", "/jobs/workflow/params/check", {"params": params}
        if config.get("check", False):
            checked = await self._api_json("POST", check_route, key, deadline, check)
            if checked.get("valid") is not True:
                raise ValueError("TAMS 工作流预检未通过，不会创建任务")
        return route, body

    @staticmethod
    def _job(data: dict, expected_id: str = "") -> dict:
        job = data.get("job")
        if not isinstance(job, dict) or not job.get("id"):
            raise StopProviderChain("TAMS 响应缺少 job.id；不会自动重新创建")
        if expected_id and str(job["id"]) != expected_id:
            raise StopProviderChain("TAMS 轮询返回了不同任务 ID")
        return job

    async def _wait_job(self, job: dict, key: str, deadline: float) -> dict:
        job_id = str(job["id"])
        while True:
            state = str(job.get("status") or "").upper()
            if state == "SUCCESS":
                return job
            if state in {"FAILED", "CANCELED"}:
                failed = job.get("failedInfo") or {}
                reason = failed.get("reason") if isinstance(failed, dict) else failed
                raise StopProviderChain("TAMS 任务 " + state + "：" + self._redact(reason or "未提供原因"))
            if state not in _ACTIVE_STATES:
                raise StopProviderChain("TAMS 返回未知任务状态：" + self._redact(state))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("TAMS 等待任务完成超时")
            await asyncio.sleep(min(self.poll_interval, remaining))
            job = self._job(await self._api_json("GET", "/jobs/" + quote(job_id, safe=""), key, deadline), job_id)

    async def _cancel_remote(self, job_id: str, key: str) -> None:
        try:
            await asyncio.wait_for(
                self._api_json("DELETE", "/jobs/" + quote(job_id, safe=""), key, time.monotonic() + 5),
                timeout=5,
            )
        except Exception as exc:
            logger.warning("[aiimg] TAMS 取消请求未确认：%s", self._redact(exc))

    async def _cleanup_remote(self, job_id: str, key: str) -> None:
        cleanup = asyncio.create_task(self._cancel_remote(job_id, key))
        self._cleanup.add(cleanup)
        cleanup.add_done_callback(self._cleanup.discard)
        await asyncio.shield(cleanup)

    @staticmethod
    def _result_urls(job: dict, kind: str) -> list[str]:
        success = job.get("successInfo") or {}
        if not isinstance(success, dict):
            raise StopProviderChain("TAMS SUCCESS 缺少 successInfo")
        urls = []
        # 原生视频的 MP4 也可能放在 successInfo.images，按字段和扩展名识别。
        fields = ("videos", "images") if kind == "video" else ("images",)
        for field in fields:
            values = success.get(field, [])
            for item in values if isinstance(values, list) else []:
                if not isinstance(item, dict):
                    continue
                url = item.get("url")
                video = field == "videos" or urlsplit(str(url or "")).path.lower().endswith((".mp4", ".mov", ".webm", ".m4v"))
                if (kind == "video") == video:
                    urls.append(url)
        workflow = success.get("workflowFinishItem") or {}
        nodes = workflow.get("nodes", {}) if isinstance(workflow, dict) else {}
        if isinstance(nodes, dict):
            for node in nodes.values():
                ui = node.get("outputUi") if isinstance(node, dict) else None
                images = ui.get("images", []) if isinstance(ui, dict) else []
                for item in images if isinstance(images, list) else []:
                    if not isinstance(item, dict):
                        continue
                    url = item.get("filename")
                    video = urlsplit(str(url or "")).path.lower().endswith((".mp4", ".mov", ".webm", ".m4v"))
                    if (kind == "video") == video:
                        urls.append(url)
        return list(dict.fromkeys(_http_url(u) for u in urls if u))

    async def recover_video(self, job_id: str) -> VideoResult:
        """查询一个已有成功任务的视频地址，不创建任务，也不取消原任务。"""
        if self._closed:
            raise StopProviderChain("TAMS 服务商正在关闭")
        if not isinstance(job_id, str) or not re.fullmatch(r"[0-9]{1,32}", job_id):
            raise ValueError("请填写有效的 TAMS 原任务 ID")
        operation = asyncio.current_task()
        self._operations.add(operation)
        try:
            response = await asyncio.wait_for(
                self._api_json("GET", "/jobs/" + job_id, self._pick_key(), time.monotonic() + self.timeout),
                timeout=self.timeout,
            )
            job = response.get("job") if isinstance(response, dict) else None
            if not isinstance(job, dict) or str(job.get("id")) != job_id:
                raise StopProviderChain("TAMS 未返回指定的原任务；不会创建任务")
            if job.get("status") != "SUCCESS":
                raise StopProviderChain("TAMS 原任务尚未成功；不会创建任务")
            urls = self._result_urls(job, "video")
            if len(urls) != 1:
                raise StopProviderChain("TAMS 原任务未返回唯一的视频产物；不会创建任务")
            # 不用当前配置推断历史模型和尺寸，留空以免写入错误元数据。
            return VideoResult(url=urls[0], model="", size="")
        except asyncio.CancelledError:
            raise
        except (ValueError, StopProviderChain):
            raise
        except Exception as exc:
            raise StopProviderChain("TAMS 原视频查询失败；不会创建任务") from exc
        finally:
            self._operations.discard(operation)

    async def _run(self, kind: str, prompt: str, **kwargs):
        try:
            return await asyncio.wait_for(self._run_operation(kind, prompt, **kwargs), timeout=self.timeout)
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise StopProviderChain("TAMS 任务超时；不会自动重新创建，已知任务将尝试取消") from exc

    async def _run_operation(self, kind: str, prompt: str, *, images: list[Path] | None = None,
                   last_frame: Path | None = None, intent: Any = None, size_hint: str = "",
                   model: str = "", seconds: str = "", mode: str = "", extra: dict | None = None,
                   model_options: dict | None = None, _settings: ProviderSettings | None = None):
        """在同一连接实例上运行任务，预设仅提供本次私有设置视图。

        model_options 为 None 时沿用旧路径；限流、密钥、用量和余额状态仍由本实例持有。
        """
        if self._closed:
            raise StopProviderChain("TAMS 服务商正在关闭")
        if not str(prompt or "").strip():
            raise ValueError("请填写 TAMS 提示词")
        model_options = copy.deepcopy(model_options) if model_options is not None else None
        if _settings is None and model_options is not None:
            _settings = model_settings_view(self.settings, model_options, feature=kind)
        settings = self.settings if _settings is None else _settings
        tams = self.tams if _settings is None else _settings.tams
        if kind == "image" and model_options is not None:
            prompt = _prompt_with_lora_trigger(
                prompt, model_options.get("lora_trigger_word", ""), tams
            )
        model_kwargs = {"model_options": model_options, "_settings": _settings} if _settings is not None else {}
        parameters = (model_options or {}).get("parameters") or {}
        effective_seconds = seconds or (settings.seconds if _settings is not None and "seconds" in parameters else "")
        effective_mode = mode or (settings.mode if _settings is not None and "mode" in parameters else "")
        if settings.extra_body:
            raise ValueError("TAMS 高级选项请放在 tams 对象，不使用 OpenAI extra_body")
        key = self._pick_key()
        task = asyncio.current_task()
        job_id, completed, creation_attempted = "", False, False
        deadline = time.monotonic() + self.timeout
        paths = list(images or [])
        sources = {f"image:{i}" for i in range(len(paths))}
        if last_frame is not None:
            sources.add("last_frame")
        explicit_options = copy.deepcopy(dict(extra or {}))
        options = copy.deepcopy(explicit_options)
        if kind == "video" and _settings is not None and "aspect_ratio" in parameters and not options.get("aspect_ratio"):
            options["aspect_ratio"] = settings.aspect_ratio
        if options.get("reference_video"):
            if not _RESOURCE_ID.fullmatch(str(options["reference_video"])):
                raise ValueError("TAMS 视频参考需为已有资源 ID，不是 URL 或本地路径")
            sources.add("reference_video")
        if kind == "video" and model_options is None:
            _validate_video_inputs(effective_mode, len(paths), last_frame is not None, bool(options.get("reference_video")))
        self._operations.add(task)
        try:
            workflow = self._workflow_config(kind, sources, **model_kwargs)
            if kind == "video" and workflow is not None and model_options is not None:
                # 上传前为 workflow 单独校验本次调用的预设能力；
                # 逐图绑定不套用原生 inp/controlnet 的固定资源扫描。
                canonical = resolve_preset_video_mode(
                    model_options, mode=effective_mode, has_first_frame=bool(paths),
                    has_last_frame=last_frame is not None, has_reference=bool(options.get("reference_video")),
                )
                native_mode = "keyframe" if canonical == "image" else canonical
                _validate_video_inputs(native_mode, len(paths), last_frame is not None, bool(options.get("reference_video")))
            if kind == "image":
                output_format = str(options.get("output_format") or "").lower()
                if output_format and output_format not in {"png", "jpeg", "webp"}:
                    raise FormatMismatchError("TAMS 图片入口仅支持 png/jpeg/webp 产物")
            if workflow is not None:
                mapped = {b["source"] for b in workflow["bindings"]}
                required = set()
                if _integer(options.get("n", 1), "n", maximum=10) != 1:
                    required.add("n")
                if seconds:
                    required.add("seconds")
                if model:
                    required.add("model")
                if size_hint or (intent and (intent.exact_size or intent.aspect_ratio or intent.resolution)):
                    required.update({"width", "height"})
                if required - mapped:
                    raise FormatMismatchError("TAMS 工作流未绑定本次显式参数：" + "/".join(sorted(required - mapped)))
                if kind == "image" and any(options.get(k) not in (None, "", -1) for k in ("quality", "complexity", "background", "moderation", "output_compression")):
                    raise FormatMismatchError("TAMS 工作流不透传 OpenAI 图片参数")
                if kind == "video" and explicit_options.get("aspect_ratio") and not {"width", "height"} <= mapped:
                    raise FormatMismatchError("TAMS 视频工作流使用本次比例需绑定 width/height")
            # 普通任务先校验 payload，再上传本次媒体；workflow 走独立绑定校验。
            dummy_ids = [f"image-{i}" for i in range(len(paths))]
            if workflow is None:
                payload = self.build_image_payload(prompt, intent=intent, size_hint=size_hint, model=model, image_ids=dummy_ids, extra=options, **model_kwargs) if kind == "image" else self.build_video_payload(prompt, seconds=effective_seconds, mode=effective_mode, image_ids=dummy_ids, last_frame_id="last" if last_frame else "", extra=options, **model_kwargs)
            image_ids = [await self._upload_image(path, key, deadline) for path in paths]
            last_id = await self._upload_image(last_frame, key, deadline) if last_frame else ""
            if workflow is not None:
                config = _object(tams.get(kind, {}), kind)
                context = {"prompt": str(prompt), "model": model or (settings.model if kind == "image" else tams.get("video_model", "")),
                           "seed": tams.get("seed", 0), "n": _integer(options.get("n", 1), "n", maximum=10), "seconds": _integer(effective_seconds, "seconds") if effective_seconds else 0,
                           "width": config.get("width", 1024), "height": config.get("height", 1024),
                           "last_frame": last_id, "reference_video": options.get("reference_video", "")}
                if kind == "image":
                    context["width"], context["height"] = self._image_size(config, intent, size_hint, ordinary=False, **({"_settings": _settings} if _settings is not None else {}))
                elif options.get("aspect_ratio") and (_settings is None or explicit_options.get("aspect_ratio") or {"width", "height"} <= mapped):
                    sizes = _object(tams.get("video_sizes", {}), "video_sizes")
                    size = sizes.get(str(options["aspect_ratio"]))
                    if not isinstance(size, list) or len(size) != 2:
                        raise FormatMismatchError("TAMS 视频工作流需在 video_sizes 配置所选比例")
                    context["width"], context["height"] = (_integer(size[0], "width"), _integer(size[1], "height"))
                context.update({f"image:{i}": value for i, value in enumerate(image_ids)})
                route, payload = await self._workflow_payload(workflow, context, key, deadline)
            else:
                route = "/jobs"
                payload = self.build_image_payload(prompt, intent=intent, size_hint=size_hint, model=model, image_ids=image_ids, extra=options, **model_kwargs) if kind == "image" else self.build_video_payload(prompt, seconds=effective_seconds, mode=effective_mode, image_ids=image_ids, last_frame_id=last_id, extra=options, **model_kwargs)
            creation_attempted = True
            created = await self._api_json("POST", route, key, deadline, payload)
            job = self._job(created)
            job_id = str(job["id"])
            logger.info("[aiimg] TAMS 使用：任务 %s，类型 %s，输入图片 %d", self._redact(job_id), kind, len(image_ids) + bool(last_id))
            job = await self._wait_job(job, key, deadline)
            completed = True
            self._usage_completed(job)
            urls = self._result_urls(job, kind)
            if not urls:
                raise StopProviderChain("TAMS 任务完成但未返回所需类型的产物；不会重新创建")
            if kind == "video":
                if len(urls) != 1:
                    raise StopProviderChain("TAMS 返回多段视频，当前视频入口仅支持单段；不会静默丢弃")
                video = payload.get("stages", [{}])[-1]
                config = video.get("videoDiffusion") or video.get("video_diffusion") or {}
                duration = str((config["totalFrames"] - 1) / config["fps"]) if config.get("fps") else ""
                size = f"{config['width']}x{config['height']}" if config.get("width") and config.get("height") else ""
                result_model = str(config.get("sdModel") or tams.get("video_model") or "")
                if _settings is not None and workflow is not None:
                    # 固定工作流未必使用预设模型，只有明确绑定 model 时才填写该元数据。
                    result_model = str(context["model"]) if "model" in mapped else ""
                return VideoResult(url=urls[0], model=result_model, size=size, duration=duration)
            result_model = str(model or settings.model or tams.get("image", {}).get("sdModel") or "")
            if _settings is not None:
                result_model = (str(context["model"]) if "model" in mapped else "") if workflow is not None else str(payload["stages"][-1]["diffusion"]["sdModel"])
            results = []
            requested_format = str(options.get("output_format") or "").lower()
            for url in urls:
                data = await self._transfer("GET", url, deadline)
                validate_image_bytes(data, self.image_max_bytes)
                mime, ext = guess_image_mime_and_ext(data)
                if mime not in {"image/png", "image/jpeg", "image/webp"}:
                    raise StopProviderChain("TAMS 图片入口只接受 png/jpeg/webp 产物；不会重新创建")
                if requested_format and requested_format not in {"png", "jpeg", "webp"}:
                    raise StopProviderChain("TAMS 图片入口仅支持 png/jpeg/webp 产物")
                dimensions = image_dimensions(data)
                size = f"{dimensions[0]}x{dimensions[1]}" if dimensions else ""
                results.append(ImageResult(data=data, mime=mime, ext=ext, size=size, model=result_model))
            return results
        except (asyncio.CancelledError, TimeoutError, asyncio.TimeoutError):
            if job_id and not completed:
                await self._cleanup_remote(job_id, key)
            raise
        except Exception as exc:
            if job_id and not completed:
                await self._cleanup_remote(job_id, key)
            if isinstance(exc, StopProviderChain):
                raise
            if not creation_attempted and isinstance(exc, (ValueError, FormatMismatchError)):
                raise
            prefix = "TAMS 任务创建后处理失败，不会自动重新创建：" if creation_attempted else "TAMS 请求失败："
            raise StopProviderChain(prefix + self._redact(exc)) from exc
        finally:
            self._operations.discard(task)

    async def generate(self, prompt: str, *, intent: Any = None, size_hint: str = "",
                       model: str = "", extra: dict | None = None,
                       model_options: dict | None = None) -> list[ImageResult]:
        # 有预设时提前快照模型选项；None 走旧路径，不替换本连接实例。
        model_kwargs = {}
        if model_options is not None:
            model_kwargs["model_options"] = copy.deepcopy(model_options)
            extra = copy.deepcopy(extra)
        return await self._run("image", prompt, intent=intent, size_hint=size_hint, model=model, extra=extra, **model_kwargs)

    async def edit(self, prompt: str, images: list[Path], *, intent: Any = None,
                   size_hint: str = "", model: str = "", extra: dict | None = None,
                   model_options: dict | None = None) -> list[ImageResult]:
        # 有预设时提前快照模型选项；None 走旧路径，不替换本连接实例。
        model_kwargs = {}
        supports_edit = self.supports_edit
        if model_options is not None:
            model_options = copy.deepcopy(model_options)
            settings = model_settings_view(self.settings, model_options)
            model_kwargs = {"model_options": model_options, "_settings": settings}
            supports_edit = settings.supports_edit
            extra = copy.deepcopy(extra)
            images = list(images or [])
        if not supports_edit:
            raise FormatMismatchError("TAMS 图生图功能已关闭")
        if not images:
            raise ValueError("TAMS 图生图需要输入图片")
        return await self._run("image", prompt, images=images, intent=intent, size_hint=size_hint, model=model, extra=extra, **model_kwargs)

    async def generate_video(self, prompt: str, *, seconds: str = "", mode: str = "",
                             images: list[Path] | None = None, audios: list[Path] | None = None,
                             last_frame: Path | None = None, audio: Path | None = None,
                             extra: dict | None = None, model_options: dict | None = None) -> VideoResult:
        if audio is not None or audios:
            raise FormatMismatchError("TAMS 当前公开视频接口没有音频输入契约")
        # 有预设时提前快照模型选项；None 走旧路径，不替换本连接实例。
        model_kwargs = {}
        if model_options is not None:
            model_kwargs["model_options"] = copy.deepcopy(model_options)
            extra = copy.deepcopy(extra)
            images = list(images or [])
        return await self._run("video", prompt, images=images, last_frame=last_frame, seconds=seconds, mode=mode, extra=extra, **model_kwargs)

    async def close(self) -> None:
        self._closed = True
        current = asyncio.current_task()
        operations = [task for task in self._operations if task is not current]
        for task in operations:
            task.cancel()
        if operations:
            await asyncio.gather(*operations, return_exceptions=True)
        if self._cleanup:
            await asyncio.gather(*list(self._cleanup), return_exceptions=True)
        if self._finance_task is not None:
            self._finance_task.cancel()
            await asyncio.gather(self._finance_task, return_exceptions=True)
        self._finance_dirty = False
        await self._balance.close()
        # 共享 HTTP 会话归插件管理，本供应器不负责关闭。
