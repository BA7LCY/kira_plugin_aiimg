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


# 模板自带的精确来源：只要配置了对应模板的连接，就直接信任这些来源，
# 不需要填写结果地址白名单，也不受“允许内网结果地址”开关限制。
TEMPLATE_TRUSTED_ORIGINS: dict[str, frozenset[str]] = {
    "flow2api_video": frozenset({
        "https://flow-content.google",
    }),
    "tensorart_tams": frozenset({
        "https://tams-resource.oss-cn-hongkong.aliyuncs.com",
        "https://tams-resource-sf-signature.7022ae40757f8d53295a57619de9b364.r2.cloudflarestorage.com",
        "https://tams-bff.tensor.art",
    }),
}


def trusted_origins_from_config(config: dict) -> frozenset[str]:
    """收集服务地址与已配置模板自带的精确来源，供直接信任策略使用。"""
    values: set[str] = set()
    for provider in config.get("providers", []) or []:
        if not isinstance(provider, dict):
            continue
        template_key = str(provider.get("template_key") or "").strip()
        values.update(TEMPLATE_TRUSTED_ORIGINS.get(template_key, ()))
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


def _normalized_ip(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    ip = ipaddress.ip_address(str(value).split("%", 1)[0])
    mapped = getattr(ip, "ipv4_mapped", None)
    return mapped or ip


def _is_public_address(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """公网单播才可直连；组播等虽在部分 Python 版本标记 is_global，也不放行。"""
    return bool(ip.is_global and not ip.is_multicast)


async def ensure_url_allowed(url: str, policy: URLFetchPolicy) -> None:
    """检查 HTTP(S) URL 与 DNS 地址，拒绝策略未允许的本机名称或非公网 IP。

    trusted_origins 中的源直接通过；其他源解析后须全部为公网单播地址，或在开启
    私网许可时属于 trusted_result_origins。本插件不通过 DoH 或 fakeIP 自动放行。
    """
    parts = urlsplit(str(url or ""))
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError("图片地址无效")
    current_origin = origin(str(url))
    if current_origin and current_origin in policy.trusted_origins:
        return
    host = (parts.hostname or "").lower()
    private_result_allowed = bool(
        policy.allow_private_result_origins
        and current_origin
        and current_origin in policy.trusted_result_origins
    )
    if host == "localhost" or host.endswith((".localhost", ".local")) or (
        host.endswith(".internal") and not private_result_allowed
    ):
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
    parsed: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for address in addresses:
        try:
            parsed.append(_normalized_ip(address))
        except ValueError as exc:
            raise ValueError("图片域名解析结果无效") from exc
    if all(_is_public_address(ip) for ip in parsed):
        return
    # 非直接信任的源只有同时开启私网许可且属于可信结果源，
    # 才能使用私网、回环、fakeIP 等非公网地址。
    if (
        current_origin
        and policy.allow_private_result_origins
        and current_origin in policy.trusted_result_origins
    ):
        return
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
        ip = _normalized_ip(address)
    except ValueError as exc:
        # 地址存在但解析不了，同样无法确认对端，按拒绝处理。
        raise ValueError("无法确认图片地址连到哪里，已拒绝") from exc
    if _is_public_address(ip):
        return
    raise ValueError("图片地址实际连接到内网")
