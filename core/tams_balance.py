"""查询 TAMS 官方账户余额；保留短时查询缓存和最后一次用量回执，不建本地扣费账本。"""
from __future__ import annotations

import asyncio
import json
import re
import time
from decimal import Decimal, InvalidOperation
from typing import Any

import aiohttp

from .http import current_session
from .net import URLFetchPolicy, ensure_peer_allowed, ensure_url_allowed

BALANCE_URL = "https://tams-bff.tensor.art/tams-platform-web/v1/credits"
_MAX_RESPONSE_BYTES = 256 * 1024
_CACHE_SECONDS = 15


class TamsBalanceError(ValueError):
    """用于设置页展示的固定查询错误，不携带网页登录凭据或外部异常原文。"""


def credit_text(value: Any, *, allow_negative: bool = False) -> str | None:
    """将精确类型为 int/float/str/Decimal 的有限数值格式化为普通十进制额度。

    排除布尔值、过长文本、指数越界和绝对值超过 1e15 的数值；默认也拒绝负数。
    零统一为 "0"，小数去掉末尾零；不支持的输入返回 None。
    """
    if type(value) not in (int, float, str, Decimal):
        return None
    try:
        text = str(value)
        if len(text) > 100:
            return None
        number = Decimal(text)
    except (InvalidOperation, ValueError):
        return None
    if not number.is_finite() or (number < 0 and not allow_negative):
        return None
    if not -100 <= number.as_tuple().exponent <= 100 or abs(number) > Decimal("1e15"):
        return None
    if not number:
        return "0"
    formatted = format(number, "f")
    return formatted.rstrip("0").rstrip(".") if "." in formatted else formatted


class TamsBalanceClient:
    """在同一客户端实例内复用查询锁、15 秒尝试间隔、余额与最后一次用量回执。

    调用方须复用实例才能保留这些状态；本客户端不按回执推算或扣减官方余额。
    """

    def __init__(self, app_id: str, login_token: str, *, proxy_url: str = "",
                 policy: URLFetchPolicy | None = None, request_timeout: float = 15):
        """保存查询配置并初始化实例状态，将请求超时限制在 1–15 秒；不发请求。"""
        self.app_id = str(app_id or "").strip()
        self._token = str(login_token or "").strip()
        self._proxy = str(proxy_url or "").strip() or None
        self._policy = policy or URLFetchPolicy()
        self._timeout = max(1, min(15, float(request_timeout)))
        self._lock = asyncio.Lock()
        self._operations: set[asyncio.Task] = set()
        self._closed = False
        self._balance: str | None = None
        self._queried_at: int | None = None
        self._last_success = 0.0
        self._last_attempt = 0.0
        self._error = ""
        self._last_usage: dict | None = None

    def _configuration_error(self) -> str:
        """只检查应用 ID 与 Token 的本地格式，返回固定提示；不验证实际账号权限。"""
        if not self.app_id or not self._token:
            return "请先填写并保存余额查询应用 ID 和网页登录 Token"
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", self.app_id):
            return "余额查询应用 ID 请填应用详情网址中的 ID，使用英文字母、数字、下划线或连字符"
        if len(self._token) > 20000 or any(ch.isspace() or ord(ch) < 32 for ch in self._token) or "…" in self._token:
            return "余额查询 Token 无效，请填写完整网页登录 Token，不带 Bearer 或 Cookie"
        return ""

    def snapshot(self) -> dict:
        """返回无凭据的内存快照；已有余额在查询报错或成功结果满 15 秒时标为过期。"""
        configuration_error = self._configuration_error()
        return {
            "source": "official_api",
            "configured": not bool(configuration_error),
            "balance": self._balance,
            "queried_at": self._queried_at,
            "stale": bool(self._balance is not None and (self._error or time.monotonic() - self._last_success >= _CACHE_SECONDS)),
            "error": self._error or configuration_error,
            "last_usage": dict(self._last_usage) if self._last_usage else None,
        }

    def note_usage(self, job_id: str, credits: Any) -> None:
        """覆盖最后一次成功任务的用量回执，不累计、不扣余额，也不持久化。"""
        # 这里只记录最后一张回执，不是累计用量、余额扣减或持久账本。
        self._last_usage = {
            "job_id": str(job_id), "status": "SUCCESS", "credits": credit_text(credits),
            "observed_at": int(time.time()),
        }

    async def _fetch(self) -> str:
        """通过共享 HTTP 会话查询官方余额，校验地址、实际连接、状态和响应结构。

        禁止重定向，响应最多 256 KiB；只接受有效余额，允许官方返回负数。
        对外错误使用固定提示，不透出凭据、请求头或外部异常原文。
        """
        try:
            await ensure_url_allowed(BALANCE_URL, self._policy)
        except ValueError as exc:
            # 地址校验异常只映射为固定提示，不能直接展示未知的外部异常原文。
            message = {
                "图片域名解析失败": "无法解析余额域名 tams-bff.tensor.art，请检查 Kira 所在环境的 DNS",
                "图片地址不允许指向内网": "余额域名 tams-bff.tensor.art 解析到非公网地址，已拒绝查询；如使用 Clash Fake-IP，请将该域名加入 fake-ip-filter 并清理 DNS 缓存",
                "图片域名解析结果无效": "余额域名 tams-bff.tensor.art 的 DNS 解析结果无效，余额未更新",
            }.get(str(exc), "官方余额域名 tams-bff.tensor.art 未通过地址校验，请检查 DNS 与代理配置")
            raise TamsBalanceError(message) from None
        session = await current_session()
        try:
            async with session.request(
                "GET", BALANCE_URL, params={"appId": self.app_id},
                headers={"Authorization": f"Bearer {self._token}", "X-Request-Package-Id": "3000"},
                proxy=self._proxy, allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=self._timeout),
            ) as response:
                try:
                    await ensure_peer_allowed(response, BALANCE_URL, self._policy)
                except ValueError:
                    raise TamsBalanceError("官方余额连接未通过地址校验，请检查 DNS 与代理配置") from None
                if response.status in (401, 403):
                    raise TamsBalanceError("余额登录 Token 无效、已过期或无此应用权限，请重新填写")
                if not 200 <= response.status < 300:
                    raise TamsBalanceError(f"官方余额接口 HTTP {int(response.status)}，余额未更新")
                chunks, total = [], 0
                async for chunk in response.content.iter_chunked(64 * 1024):
                    total += len(chunk)
                    if total > _MAX_RESPONSE_BYTES:
                        raise TamsBalanceError("官方余额响应过大，余额未更新")
                    chunks.append(chunk)
                try:
                    result = json.loads(b"".join(chunks))
                except (ValueError, UnicodeError):
                    raise TamsBalanceError("官方余额接口返回的内容不是有效 JSON") from None
                if not isinstance(result, dict):
                    raise TamsBalanceError("官方余额响应格式不符，余额未更新")
                code = result.get("code")
                if type(code) is bool or code not in (None, 0, "0"):
                    if code in (1300100, "1300100"):
                        raise TamsBalanceError("官方后台要求人工验证，请在官网完成；插件不会绕过验证")
                    raise TamsBalanceError("官方余额接口拒绝查询，请检查应用 ID 与网页登录 Token")
                data = result.get("data")
                account = data.get("creditsAccount") if isinstance(data, dict) else None
                value = credit_text(account.get("balance"), allow_negative=True) if isinstance(account, dict) else None
                if value is None:
                    raise TamsBalanceError("官方余额响应缺少有效 data.creditsAccount.balance")
                return value
        except (aiohttp.ClientError, TimeoutError):
            # 外部异常原文可能含请求头、Cookie 或凭据，只返回固定错误提示。
            raise TamsBalanceError("官方余额查询网络失败或超时，余额未更新") from None

    async def refresh(self, *, force: bool = False) -> dict:
        """串行刷新余额并返回快照，默认复用最近 15 秒内的尝试结果，包括失败结果。

        force 只跳过尝试间隔，不绕过关闭检查或实例锁；失败保留旧余额并更新错误。
        活动任务纳入本实例的关闭取消集合，结束时移出。
        """
        if self._closed:
            raise TamsBalanceError("余额查询连接已关闭，请刷新插件页面")
        configuration_error = self._configuration_error()
        if configuration_error:
            return self.snapshot()
        task = asyncio.current_task()
        self._operations.add(task)
        try:
            # 同一实例串行查询，避免旧响应覆盖较新的余额。
            async with self._lock:
                if self._closed:
                    raise TamsBalanceError("余额查询连接已关闭，请刷新插件页面")
                if not force and self._last_attempt and time.monotonic() - self._last_attempt < _CACHE_SECONDS:
                    return self.snapshot()
                self._last_attempt = time.monotonic()
                try:
                    value = await self._fetch()
                except TamsBalanceError as exc:
                    self._error = str(exc)
                except Exception:
                    self._error = "官方余额查询未完成，余额未更新"
                else:
                    self._balance = value
                    self._queried_at = int(time.time())
                    self._last_success = time.monotonic()
                    self._error = ""
                return self.snapshot()
        finally:
            self._operations.discard(task)

    async def close(self) -> None:
        """关闭客户端，取消并收集其他刷新任务后清空 Token；不关闭共享 HTTP 会话。"""
        self._closed = True
        current = asyncio.current_task()
        operations = [task for task in self._operations if task is not current]
        for task in operations:
            task.cancel()
        if operations:
            await asyncio.gather(*operations, return_exceptions=True)
        self._token = ""
