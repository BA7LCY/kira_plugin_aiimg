"""供应器共用的 HTTP 辅助函数，按进程共享连接会话。

1. 保存共享 aiohttp.ClientSession 与所属循环，首次使用时懒创建；
2. 循环变化时先清掉旧引用并尝试关闭旧会话，再创建本循环会话；
3. 连接池上限为全局 32 条、单主机 8 条，DNS 缓存 300 秒；
4. close_http() 与 close_http_sync() 先清掉共享引用，再按各自路径尝试关闭。
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import sys
import time
from typing import Any, Iterable
from urllib.parse import urljoin, urlsplit

import aiohttp

from .image_format import validate_image_bytes
from .logbook import clip, get_logger, mask
from .net import URLFetchPolicy, ensure_peer_allowed, ensure_url_allowed

logger = get_logger("http")

# 连接池上限：全局 32 条、单个主机 8 条，既复用连接又不把对端打爆。
_CONNECTION_LIMIT = 32
_CONNECTION_LIMIT_PER_HOST = 8
# DNS 缓存 300 秒：出图服务通常是同一个域名反复请求。
_DNS_CACHE_SECONDS = 300
# 单个请求最多跟随的重定向跳数，防止重定向环。
_MAX_REDIRECTS = 5
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
# 关闭旧会话最多等这么久，跨事件循环时不会把调用方卡死。
_CLOSE_TIMEOUT_SECONDS = 5.0
# 30x 里只有这几种会把请求方法降级成 GET。
_GET_REDIRECT_STATUSES = frozenset({301, 302, 303})
# JSON 接口正文的读取上限：超限就停止读取，不再把整包缓存进内存。
_MAX_JSON_BYTES = 8 * 1024 * 1024

# 进程内共享会话及其所属事件循环，两者必须同时更新。
_shared_session: aiohttp.ClientSession | None = None
_shared_loop: asyncio.AbstractEventLoop | None = None
# 懒创建会话用的锁，随事件循环切换而重建。
_create_lock: asyncio.Lock | None = None
_create_lock_loop: asyncio.AbstractEventLoop | None = None


def _safe_url(url: str) -> str:
    """日志里只保留协议、主机和路径。

    查询串经常带签名密钥，userinfo 可能带账号口令，fragment 也可能被塞进凭据；
    因此重建地址时统一丢弃这三段，解析失败时退回固定占位，避免把原文写进日志。
    """
    text = str(url or "").strip()
    if not text:
        return ""
    try:
        parts = urlsplit(text)
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        return "<地址无法解析>"
    if not parts.scheme or not host:
        # 不是绝对地址：只保留路径部分，丢掉可能存在的查询串与片段
        path = parts.path or ""
        return path or "<地址无法解析>"
    if ":" in host:
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port else host
    head = f"{parts.scheme}://{netloc}{parts.path or ''}"
    return f"{head}?…" if parts.query else head


async def _read_capped(response: Any, cap: int) -> tuple[bytes, bool]:
    """按上限增量读取响应正文，返回 (正文, 是否超限)。

    逐块累计到 cap 就立刻停止，不再继续读后续数据块：整包 read 后再比较长度
    等于先把超大正文全部缓存进内存，正是要避免的做法。
    部分测试替身没有 content 流，此时退回一次性 read 再截断，保持行为一致。
    """
    limit = max(1, int(cap))
    content = getattr(response, "content", None)
    chunked = getattr(content, "iter_chunked", None)
    if chunked is None:
        data = await response.read()
        return (data[:limit], True) if len(data) > limit else (data, False)
    parts: list[bytes] = []
    total = 0
    async for chunk in chunked(64 * 1024):
        if not chunk:
            continue
        total += len(chunk)
        if total > limit:
            # 只保留上限以内的前缀，剩下的数据块直接丢弃
            keep = limit - (total - len(chunk))
            if keep > 0:
                parts.append(chunk[:keep])
            return b"".join(parts), True
        parts.append(chunk)
    return b"".join(parts), False


# 服务商模块复用同一套增量读取：长度头只做预检，真正的上限靠累计字节数保证。
read_capped = _read_capped

# 服务商模块复用同一套安全地址清洗：丢弃 query、userinfo 与 fragment。
safe_url = _safe_url

def image_json_response_cap(image_max_bytes: int, image_count: object = 1) -> int:
    """图片JSON预算包含base64膨胀和有限元数据，最多按10张所选图片计算。"""
    cap = max(1, int(image_max_bytes or 24 * 1024 * 1024))
    try:
        count = min(10, max(1, int(image_count or 1)))
    except (TypeError, ValueError, OverflowError):
        count = 1
    # 四字符表示三个原字节；普通JSON仍保留旧8MiB预算，元数据另留1MiB。
    return max(_MAX_JSON_BYTES, ((cap + 2) // 3) * 4 * count + 1024 * 1024)


def safe_error_detail(value: object, *, secrets: Iterable[str] = (), limit: int = 500) -> str:
    """清洗服务商正文或异常摘要；只影响诊断，不修改传输凭据或原异常。"""
    text = value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value or "")
    text = re.sub(r"https?://[^\s<>\"']+", lambda match: _safe_url(match.group()), text, flags=re.I)
    text = re.sub(r"\b(Bearer|Basic)\s+[^\s\"',;<>]+", r"\1 [已隐藏]", text, flags=re.I)
    # 先清洗完整引号凭据，避免值内的Cookie:吞掉后续安全诊断。
    # 引号值中的反斜杠转义（如JSON的\"）不是结束符，先清洗再截断。
    fields = r"(?:authorization|proxy-authorization|cookie|set-cookie|api[_-]?key|access[_-]?token|refresh[_-]?token|token|secret|password|密钥|令牌|口令|密码)"
    text = re.sub(
        r"([\"']?" + fields + r"[\"']?\s*[:=]\s*)(?:\"(?:[^\"\\]*\\.)*[^\"\\]*\"|'(?:[^'\\]*\\.)*[^'\\]*'|[^\s,;]+)",
        r"\1[已隐藏]", text, flags=re.I,
    )
    # Cookie可以包含多个分号/逗号分隔值；无引号头摘要必须隐藏整行值。
    # 完整引号凭据已在前一步处理，剩余无引号头值隐藏到换行。
    text = re.sub(
        r"(\b(?:cookie|set-cookie)[ \t]*[:=][ \t]*)[^\r\n]*",
        r"\1[已隐藏]", text, flags=re.I,
    )
    # 先识别并清洗结构，再替换字面Key，避免短Key打坏URL/鉴权/字段标记。
    for secret in secrets:
        if secret:
            text = text.replace(str(secret), "[已隐藏]")
    cap = max(1, min(2000, int(limit)))
    text = text.strip()
    return text[:cap] + ("…" if len(text) > cap else "")


# 跟随重定向时可能需要剥掉的凭据头，比较时统一转小写。
_CREDENTIAL_HEADERS = frozenset({"authorization", "proxy-authorization", "cookie"})


def _origin_key(url: str) -> tuple[str, str, int]:
    """把 URL 归一化为 (协议, 主机, 端口)，用于比较 origin。

    默认端口按协议补全（https 443、http 80）；解析失败或缺协议/主机时
    返回固定空值三元组，重定向凭据头规则不将它当作有效 origin。
    """
    try:
        parsed = urlsplit(str(url or "").strip())
        scheme = (parsed.scheme or "").lower()
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        # 端口写成非数字时 urlsplit 会在这里抛错
        return ("", "", 0)
    if not scheme or not host:
        return ("", "", 0)
    if port is None:
        if scheme == "https":
            port = 443
        elif scheme == "http":
            port = 80
        else:
            port = 0
    return (scheme, host, port)


def _redirect_headers(
    original_url: str, target_url: str, headers: dict[str, str] | None
) -> dict[str, str] | None:
    """跟随重定向时重算请求头。

    只有目标地址与最初请求的绝对地址协议、主机、端口完全一致时才原样保留，
    否则一律剥掉 Authorization / Proxy-Authorization / Cookie，避免把凭据
    带到第三方主机上。原始地址本身不可解析时同样按跨域处理。
    """
    if not headers:
        return headers
    original_key = _origin_key(original_url)
    if original_key != ("", "", 0) and original_key == _origin_key(target_url):
        return headers
    stripped = {
        key: value
        for key, value in headers.items()
        if key.lower() not in _CREDENTIAL_HEADERS
    }
    removed = len(headers) - len(stripped)
    if removed:
        logger.info(
            "地址校验：重定向跨域，已剥掉 %d 个凭据头（%s -> %s）",
            removed,
            _safe_url(original_url),
            _safe_url(target_url),
        )
    return stripped


def backoff_delay(attempt: int, *, base: float = 0.5, cap: float = 8.0) -> float:
    """带抖动的指数退避，attempt 从 0 开始。"""
    delay = min(cap, base * (2 ** max(0, int(attempt))))
    delay += delay * 0.15 * (2 * random.random() - 1)
    return max(0.05, min(cap, round(delay, 3)))


def retry_after_seconds(value: str | None) -> float | None:
    """解析 Retry-After 头；HTTP 日期格式按设计忽略。"""
    text = str(value or "").strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        return None
    return max(0.0, min(300.0, seconds))


def _connector_kwargs() -> dict[str, Any]:
    """按现有版本分支设置连接池参数；仅 Python < 3.14 启用关闭连接清理选项。"""
    kwargs: dict[str, Any] = {
        "limit": _CONNECTION_LIMIT,
        "limit_per_host": _CONNECTION_LIMIT_PER_HOST,
        "ttl_dns_cache": _DNS_CACHE_SECONDS,
    }
    if sys.version_info < (3, 14):
        kwargs["enable_cleanup_closed"] = True
    return kwargs


class _PeerCapturedResponse(aiohttp.ClientResponse):
    """在 EOF 释放连接前记录响应的实际 socket peer，供现有对端校验读取。"""

    async def start(self, connection: Any) -> aiohttp.ClientResponse:
        """调用父类读取响应前先捕获连接给出的 peer，不用域名解析结果代替它。"""
        self._aiimg_peer_address = ""
        captured = ""
        try:
            transport = getattr(connection, "transport", None)
            peer = transport.get_extra_info("peername") if transport is not None else None
            if peer:
                captured = str(peer[0] if isinstance(peer, (tuple, list)) else peer)
        except Exception:
            # 传输信息读取失败时保留空值，不伪造 peer 地址。
            captured = ""
        response = await super().start(connection)
        self._aiimg_peer_address = captured
        return response


def _new_session() -> aiohttp.ClientSession:
    """新建共享会话；单次请求的超时由调用方逐次传入，会话本身不设总上限。"""
    return aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(**_connector_kwargs()),
        timeout=aiohttp.ClientTimeout(total=None),
        response_class=_PeerCapturedResponse,
    )


async def _close_quietly(session: aiohttp.ClientSession) -> None:
    """限制会话关闭耗时，按既有清理约定记录关闭异常和取消。"""
    try:
        await asyncio.wait_for(session.close(), timeout=_CLOSE_TIMEOUT_SECONDS)
    except (Exception, asyncio.CancelledError) as exc:  # 清理阶段不向调用方抛异常
        logger.warning("共享会话：关闭时出现异常，已忽略（%s: %s）", type(exc).__name__, exc)


async def _ensure_lock() -> asyncio.Lock:
    """取创建锁；锁绑定事件循环，循环变了就重建，避免跨循环加锁报错。"""
    global _create_lock, _create_lock_loop
    loop = asyncio.get_running_loop()
    if _create_lock is None or _create_lock_loop is not loop:
        _create_lock = asyncio.Lock()
        _create_lock_loop = loop
    return _create_lock


def peek_session() -> aiohttp.ClientSession | None:
    """只读查看当前共享会话，不会触发创建，可能返回已关闭的会话。"""
    return _shared_session


async def current_session() -> aiohttp.ClientSession:
    """返回进程内共享会话；首次调用时创建，事件循环变化时重建。"""
    global _shared_session, _shared_loop
    loop = asyncio.get_running_loop()
    lock = await _ensure_lock()
    async with lock:
        session = _shared_session
        if session is not None and session.closed:
            logger.info("共享会话：发现旧会话已被关闭，准备重新创建")
            _shared_session = None
            _shared_loop = None
            session = None
        if session is not None and _shared_loop is not loop:
            logger.info("共享会话：检测到事件循环已变化，先关闭旧会话再重建")
            _shared_session = None
            _shared_loop = None
            await _close_quietly(session)
            session = None
        if session is None:
            session = _new_session()
            _shared_session = session
            _shared_loop = loop
            logger.info(
                "共享会话：已创建（连接上限 %d，单主机 %d，DNS 缓存 %d 秒）",
                _CONNECTION_LIMIT,
                _CONNECTION_LIMIT_PER_HOST,
                _DNS_CACHE_SECONDS,
            )
        return session


async def close_http() -> None:
    """先清掉共享引用；无会话或已关闭时跳过，其余情况尝试关闭。"""
    global _shared_session, _shared_loop
    session = _shared_session
    _shared_session = None
    _shared_loop = None
    if session is None:
        logger.info("共享会话：当前没有会话，无需关闭")
        return
    if session.closed:
        logger.info("共享会话：会话已经是关闭状态，跳过")
        return
    logger.info("共享会话：开始关闭")
    await _close_quietly(session)
    logger.info("共享会话：关闭完成")


def close_http_sync() -> None:
    """同步兜底关闭；按循环状态安排任务或等待，关闭路径失败按既有日志处理。"""
    global _shared_session, _shared_loop
    session = _shared_session
    loop = _shared_loop
    _shared_session = None
    _shared_loop = None
    if session is None:
        logger.info("共享会话：当前没有会话，无需同步关闭")
        return
    if session.closed:
        logger.info("共享会话：会话已经是关闭状态，跳过同步关闭")
        return
    logger.info("共享会话：开始同步关闭")
    try:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not None:
            # 当前线程已有事件循环在跑：不能阻塞等待，交给它异步关闭
            running.create_task(_close_quietly(session))
            logger.info("共享会话：当前事件循环正在运行，已安排异步关闭")
            return
        if loop is not None and not loop.is_closed():
            if loop.is_running():
                # 会话所属循环跑在别的线程：投递关闭任务并等待结果
                future = asyncio.run_coroutine_threadsafe(_close_quietly(session), loop)
                try:
                    future.result(timeout=_CLOSE_TIMEOUT_SECONDS)
                except (Exception, asyncio.CancelledError) as exc:  # 等待超时或取消都只记日志
                    logger.warning(
                        "共享会话：跨线程同步关闭未正常完成，已忽略（%s: %s）",
                        type(exc).__name__,
                        exc,
                    )
                else:
                    logger.info("共享会话：同步关闭完成")
                return
            loop.run_until_complete(_close_quietly(session))
            logger.info("共享会话：同步关闭完成")
            return
        # 旧循环已经销毁：在临时循环里尽力关闭
        temp_loop = asyncio.new_event_loop()
        try:
            temp_loop.run_until_complete(_close_quietly(session))
        finally:
            temp_loop.close()
        logger.info("共享会话：在临时事件循环里同步关闭完成")
    except (Exception, asyncio.CancelledError) as exc:  # 兜底路径，任何异常都不外抛
        logger.warning(
            "共享会话：同步关闭失败，已忽略（%s: %s）", type(exc).__name__, exc
        )


class ProviderHTTP:
    """Aiohttp 封装：所有请求复用进程内共享会话，策略仍可注入以便测试。"""

    def __init__(
        self,
        timeout: int = 600,
        policy: URLFetchPolicy | None = None,
        *,
        max_bytes: int | None = None,
        dns_timeout: float | None = None,
    ):
        self.timeout = timeout
        self.policy = policy or URLFetchPolicy()
        self.max_bytes = max_bytes
        self.dns_timeout = dns_timeout

    def _request_timeout(self) -> aiohttp.ClientTimeout:
        """单次总超时至少 1 秒；dns_timeout 沿用为 sock_connect 预算，不改现有映射。"""
        return aiohttp.ClientTimeout(
            total=max(1, int(self.timeout)),
            sock_connect=(self.dns_timeout if self.dns_timeout is not None else None),
        )

    async def request_json(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        data: Any | None = None,
        enforce_policy: bool = True,
    ) -> dict[str, Any]:
        """请求并解析 JSON；开启 enforce_policy 时校验首跳和跳转目标地址。

        手动跳转沿用 origin 凭据头规则；此入口不代替图片下载的 peer 校验。
        """
        timeout = self._request_timeout()
        started = time.monotonic()
        verb = method.upper()
        logger.info(
            "请求 %s %s json=%s 认证=%s",
            verb,
            _safe_url(url),
            bool(json_body),
            mask(((headers or {}).get("Authorization") or "").replace("Bearer ", "")) or "-",
        )
        if enforce_policy:
            logger.info("地址校验：请求前先过 net 策略（%s）", _safe_url(url))
            await ensure_url_allowed(url, self.policy)
        session = await current_session()
        # 记住最初请求的绝对地址：凭据头是否保留始终以它为基准判断
        original_url = str(url or "")
        current_url = original_url
        current_method = method
        current_json = json_body
        current_data = data
        for hop in range(_MAX_REDIRECTS + 1):
            # 每一跳都重算请求头：跨域跳转时凭据头必须剥掉
            hop_headers = _redirect_headers(original_url, current_url, headers)
            async with session.request(
                current_method,
                current_url,
                headers=hop_headers,
                json=current_json,
                data=current_data,
                timeout=timeout,
                # 始终手动跟跳：自动跟随时既无法逐跳校验地址，
                # 也无法按 origin 决定哪些凭据头可以继续携带
                allow_redirects=False,
            ) as response:
                if response.status in _REDIRECT_STATUSES:
                    location = (response.headers.get("Location") or "").strip()
                    if location:
                        current_url = urljoin(current_url, location)
                        logger.info(
                            "地址校验：第 %d 跳重定向目标 %s",
                            hop + 1,
                            _safe_url(current_url),
                        )
                        # 关键：重定向后的地址必须重新校验，不能绕过内网限制
                        if enforce_policy:
                            await ensure_url_allowed(current_url, self.policy)
                        if (
                            response.status in _GET_REDIRECT_STATUSES
                            and current_method.upper() != "HEAD"
                        ):
                            current_method = "GET"
                            current_json = None
                            current_data = None
                        continue
                body, oversized = await _read_capped(response, _MAX_JSON_BYTES)
                cost = int((time.monotonic() - started) * 1000)
                if response.status < 200 or response.status >= 300:
                    detail = body[:500].decode("utf-8", errors="replace")
                    logger.warning(
                        "响应 %s %s HTTP %s，耗时 %d 毫秒：%s",
                        verb,
                        _safe_url(current_url),
                        response.status,
                        cost,
                        clip(detail, 240),
                    )
                    raise RuntimeError(f"接口返回 HTTP {response.status}: {detail}")
                if oversized:
                    # 超限正文不再解析：先截断读取，避免把整包响应缓存进内存
                    logger.warning(
                        "响应 %s %s HTTP %s 正文超过 %d MiB，已停止读取",
                        verb,
                        _safe_url(current_url),
                        response.status,
                        _MAX_JSON_BYTES // (1024 * 1024),
                    )
                    raise RuntimeError(
                        f"接口响应超过 {_MAX_JSON_BYTES // (1024 * 1024)} MB，已停止读取"
                    )
                logger.info(
                    "响应 %s %s HTTP %s，耗时 %d 毫秒，正文 %d 字节",
                    verb,
                    _safe_url(current_url),
                    response.status,
                    cost,
                    len(body),
                )
                if not body:
                    return {}
                try:
                    result = json.loads(body)
                except Exception as exc:
                    raise RuntimeError("接口返回的内容不是有效 JSON") from exc
                if not isinstance(result, dict):
                    raise RuntimeError("接口返回的 JSON 格式不正确")
                return result
        raise RuntimeError(f"接口重定向次数过多（超过 {_MAX_REDIRECTS} 次）")

    async def download_image(
        self,
        url: str,
        *,
        follow_redirects: bool = False,
        headers: dict[str, str] | None = None,
    ) -> bytes:
        """下载图片；每次请求前校验 URL，连上后再校验实际 peer。

        follow_redirects 为真时手动跟跳；指定的三类凭据头按最初 origin 决定保留。
        分块累计大小通过上限检查后才追加，读完再校验图片内容。
        """
        timeout = self._request_timeout()
        started = time.monotonic()
        logger.info("下载图片：%s", _safe_url(url))
        current_url = str(url or "").strip()
        # 与 request_json 一致：凭据头是否保留以最初请求的地址为基准
        original_url = current_url
        # 首跳先校验：非法地址不建会话、不发请求
        logger.info("地址校验：第 1 跳 %s", _safe_url(current_url))
        await ensure_url_allowed(current_url, self.policy)
        session = await current_session()
        data = b""
        # 逐块读取并检查累计大小，避免先一次 read() 分配完整响应后才验上限。
        # 超过 cap 的分块不会追加到待合并的 chunks。
        cap = int(self.max_bytes) if self.max_bytes else 24 * 1024 * 1024
        for hop in range(_MAX_REDIRECTS + 1):
            if hop:
                # 后续每一跳都单独校验，重定向不能把请求带到内网
                logger.info("地址校验：第 %d 跳 %s", hop + 1, _safe_url(current_url))
                await ensure_url_allowed(current_url, self.policy)
            # 每一跳都重算请求头：跨域跳转时凭据头必须剥掉
            hop_headers = _redirect_headers(original_url, current_url, headers)
            async with session.get(
                current_url,
                allow_redirects=False,
                timeout=timeout,
                headers=hop_headers,
            ) as response:
                # 连上之后再核对一次对端地址，挡住解析结果被换掉的情况
                await ensure_peer_allowed(response, current_url, self.policy)
                if follow_redirects and response.status in _REDIRECT_STATUSES:
                    location = (response.headers.get("Location") or "").strip()
                    if not location:
                        logger.warning(
                            "下载失败：重定向缺少地址（HTTP %s）", response.status
                        )
                        raise RuntimeError(f"图片下载失败: HTTP {response.status}")
                    current_url = urljoin(current_url, location)
                    logger.info(
                        "下载重定向：第 %d 跳 -> %s", hop + 1, _safe_url(current_url)
                    )
                    continue
                if response.status != 200:
                    logger.warning(
                        "下载失败：HTTP %s，地址 %s",
                        response.status,
                        _safe_url(current_url),
                    )
                    raise RuntimeError(f"图片下载失败: HTTP {response.status}")
                chunks: list[bytes] = []
                total = 0
                async for chunk in response.content.iter_chunked(64 * 1024):
                    total += len(chunk)
                    if total > cap:
                        logger.warning(
                            "下载中止：内容超过 %d MB，地址 %s",
                            cap // (1024 * 1024),
                            _safe_url(current_url),
                        )
                        raise ValueError(f"图片超过 {cap // (1024 * 1024)} MB")
                    chunks.append(chunk)
                data = b"".join(chunks)
                break
        else:
            raise RuntimeError(f"图片重定向次数过多（超过 {_MAX_REDIRECTS} 次）")
        logger.info(
            "下载完成：%d 字节，耗时 %d 毫秒",
            len(data),
            int((time.monotonic() - started) * 1000),
        )
        validate_image_bytes(data, cap)
        return data
