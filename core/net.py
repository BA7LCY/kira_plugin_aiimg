"""下载供应商媒体结果时使用的 URL、DNS 与实际对端地址检查。"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True)
class URLFetchPolicy:
    """描述可直接信任的源、额外可信结果源、私网许可与 DNS 超时。"""

    trusted_origins: frozenset[str] = frozenset()
    dns_timeout_seconds: float = 2.0
    # 这些结果源可配合下方开关允许私网或回环 IP，例如同一私网中的 CDN。
    # trusted_origins 中的供应商源另走直接信任分支。
    trusted_result_origins: frozenset[str] = frozenset()
    # 未开启时，额外结果源不能访问私网；开启后仍须属于上方可信结果源。
    allow_private_result_origins: bool = False


def origin(url: str) -> str:
    """提取 scheme://netloc 来源标识；缺少任一部分时返回空字符串。"""
    parts = urlsplit(str(url or ""))
    if not parts.scheme or not parts.netloc:
        return ""
    return f"{parts.scheme}://{parts.netloc}".rstrip("/")


def trusted_origins_from_config(config: dict) -> frozenset[str]:
    """收集供应商配置中各服务地址的来源标识，供直接信任策略使用。"""
    values: set[str] = set()
    for provider in config.get("providers", []) or []:
        if not isinstance(provider, dict):
            continue
        for key in (
            "base_url",
            "api_url",
            "full_generate_url",
            "full_edit_url",
            "server_url",
        ):
            value = origin(str(provider.get(key) or ""))
            if value:
                values.add(value)
    return frozenset(values)


async def ensure_url_allowed(url: str, policy: URLFetchPolicy) -> None:
    """检查 HTTP(S) URL 与 DNS 地址，拒绝策略未允许的本机名称或非公网 IP。

    trusted_origins 中的源直接通过；其他源解析后须满足公网要求，或在开启
    私网许可时属于 trusted_result_origins。本机名称拒绝检查先于此私网许可。
    """
    parts = urlsplit(str(url or ""))
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError("图片地址无效")
    current_origin = origin(str(url))
    if current_origin and current_origin in policy.trusted_origins:
        return
    host = (parts.hostname or "").lower()
    if host in {"localhost"} or host.endswith((".localhost", ".local")):
        raise ValueError("图片地址不允许指向本机或内网名称")

    def resolve() -> list[str]:
        """解析主机的流式连接地址，并按出现顺序去重。"""
        result: list[str] = []
        for item in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM):
            address = item[4][0]
            if address not in result:
                result.append(address)
        return result

    try:
        addresses = await asyncio.wait_for(
            asyncio.to_thread(resolve), timeout=policy.dns_timeout_seconds
        )
    except Exception as exc:
        raise ValueError("图片域名解析失败") from exc
    if not addresses:
        raise ValueError("图片域名解析失败")
    for address in addresses:
        try:
            ip = ipaddress.ip_address(address)
        except ValueError as exc:
            raise ValueError("图片域名解析结果无效") from exc
        if ip.is_global:
            continue
        # 非直接信任的源只有同时开启私网许可且属于可信结果源，
        # 才能使用私网或回环地址。
        if (
            current_origin
            and policy.allow_private_result_origins
            and current_origin in policy.trusted_result_origins
        ):
            continue
        raise ValueError("图片地址不允许指向内网")


def peer_address(response: object) -> str:
    """优先读取连接对端 IP，连接已释放时再取受信响应类型的已捕获快照。"""
    connection = getattr(response, "connection", None)
    transport = getattr(connection, "transport", None) if connection is not None else None
    peer = transport.get_extra_info("peername") if transport is not None else None
    if peer is None:
        captured = getattr(response, "_aiimg_peer_address", "")
        if not isinstance(captured, str) or not captured:
            return ""
        # 仅插件自己的 HTTP 响应类型可提供已捕获的套接字对端地址。
        from .http import _PeerCapturedResponse

        return captured if isinstance(response, _PeerCapturedResponse) else ""
    if not peer:
        return ""
    return str(peer[0] if isinstance(peer, (tuple, list)) else peer)


async def ensure_peer_allowed(
    response: object, url: str, policy: URLFetchPolicy
) -> None:
    """除策略显式信任的源外，再检查实际连接的对端 IP 是否为公网。

    URL 检查时的 DNS 结果可能在建立连接前改变，因此需要复核实际对端。
    非可信源拿不到对端地址或地址解析失败时同样拒绝，不静默放行。
    """
    current_origin = origin(str(url))
    if current_origin and current_origin in policy.trusted_origins:
        return
    if (
        current_origin
        and policy.allow_private_result_origins
        and current_origin in policy.trusted_result_origins
    ):
        return
    address = peer_address(response)
    if not address:
        # 拿不到对端地址时不放行：否则只要让连接对象没有 peername，
        # 就能绕过下面的内网校验，等于复核形同虚设。
        raise ValueError("无法确认图片地址连到哪里，已拒绝")
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError as exc:
        # 地址存在但解析不了，同样无法确认对端，按拒绝处理。
        raise ValueError("无法确认图片地址连到哪里，已拒绝") from exc
    if not ip.is_global:
        raise ValueError("图片地址实际连接到内网")
