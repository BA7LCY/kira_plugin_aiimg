"""结果下载策略：允许公网主机，私网主机需显式授权。"""

from __future__ import annotations

import socket

import pytest

from core.http import _PeerCapturedResponse
from core.net import (
    URLFetchPolicy,
    ensure_peer_allowed,
    ensure_url_allowed,
    origin,
)

PUBLIC = "93.184.216.34"
PRIVATE = "10.1.2.3"
LOOPBACK = "127.0.0.1"
FAKE_IP = "198.18.0.42"


@pytest.fixture()
def fake_dns(monkeypatch):
    """Resolve every hostname to whatever the test asks for."""

    def use(address: str):
        def resolve(host, *args, **kwargs):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 0))]

        monkeypatch.setattr(socket, "getaddrinfo", resolve)

    return use


@pytest.mark.asyncio
async def test_public_result_url_is_allowed(fake_dns):
    fake_dns(PUBLIC)
    await ensure_url_allowed("https://cdn.example.com/a.png", URLFetchPolicy())


@pytest.mark.asyncio
async def test_private_result_url_is_rejected_by_default(fake_dns):
    fake_dns(PRIVATE)
    with pytest.raises(ValueError, match="内网"):
        await ensure_url_allowed("https://files.internal/a.png", URLFetchPolicy())


def test_url_fetch_policy_has_no_fake_ip_options():
    names = set(URLFetchPolicy.__dataclass_fields__)
    assert not {"fake_ip_compat", "fake_ip_cidrs", "fake_ip_doh_urls"} & names
    with pytest.raises(TypeError):
        URLFetchPolicy(fake_ip_compat=True)  # type: ignore[call-arg]


@pytest.mark.asyncio
@pytest.mark.parametrize("address", [FAKE_IP, "198.19.255.254", "::ffff:198.18.0.42"])
async def test_fake_ip_result_url_is_rejected_by_default(fake_dns, address):
    fake_dns(address)
    with pytest.raises(ValueError, match="内网"):
        await ensure_url_allowed(
            "https://flow-content.google/video/result.mp4", URLFetchPolicy()
        )


@pytest.mark.asyncio
async def test_literal_fake_ip_result_url_is_rejected():
    with pytest.raises(ValueError, match="内网"):
        await ensure_url_allowed("http://198.18.0.42/video/result.mp4", URLFetchPolicy())


@pytest.mark.asyncio
async def test_trusted_result_origin_still_needs_the_switch(fake_dns):
    fake_dns(PRIVATE)
    policy = URLFetchPolicy(
        trusted_result_origins=frozenset({"https://files.internal"}),
    )
    with pytest.raises(ValueError, match="内网"):
        await ensure_url_allowed("https://files.internal/a.png", policy)


@pytest.mark.asyncio
async def test_trusted_result_origin_with_switch_allows_private(fake_dns):
    fake_dns(PRIVATE)
    policy = URLFetchPolicy(
        trusted_result_origins=frozenset({"https://files.internal"}),
        allow_private_result_origins=True,
    )
    await ensure_url_allowed("https://files.internal/a.png", policy)


@pytest.mark.asyncio
async def test_trusted_result_origin_with_switch_allows_fake_ip(fake_dns):
    fake_dns(FAKE_IP)
    policy = URLFetchPolicy(
        trusted_result_origins=frozenset({"https://flow-content.google"}),
        allow_private_result_origins=True,
    )
    await ensure_url_allowed("https://flow-content.google/video/result.mp4", policy)


@pytest.mark.asyncio
async def test_trusted_result_origin_without_switch_rejects_fake_ip(fake_dns):
    fake_dns(FAKE_IP)
    policy = URLFetchPolicy(
        trusted_result_origins=frozenset({"https://flow-content.google"}),
    )
    with pytest.raises(ValueError, match="内网"):
        await ensure_url_allowed("https://flow-content.google/video/result.mp4", policy)


@pytest.mark.asyncio
async def test_switch_alone_does_not_open_untracked_hosts(fake_dns):
    fake_dns(LOOPBACK)
    policy = URLFetchPolicy(allow_private_result_origins=True)
    with pytest.raises(ValueError, match="内网"):
        await ensure_url_allowed("https://other.internal/a.png", policy)


@pytest.mark.asyncio
async def test_switch_alone_does_not_open_unlisted_fake_ip(fake_dns):
    fake_dns(FAKE_IP)
    policy = URLFetchPolicy(allow_private_result_origins=True)
    with pytest.raises(ValueError, match="内网"):
        await ensure_url_allowed("https://flow-content.google/video/result.mp4", policy)


@pytest.mark.asyncio
async def test_provider_origin_is_always_allowed(fake_dns):
    fake_dns(LOOPBACK)
    policy = URLFetchPolicy(trusted_origins=frozenset({"http://127.0.0.1:8188"}))
    await ensure_url_allowed("http://127.0.0.1:8188/view/1.png", policy)


@pytest.mark.asyncio
async def test_loopback_hostname_is_rejected_without_dns(fake_dns):
    fake_dns(PUBLIC)
    with pytest.raises(ValueError, match="本机"):
        await ensure_url_allowed("http://localhost:8080/a.png", URLFetchPolicy())


@pytest.mark.asyncio
async def test_non_http_scheme_is_rejected():
    with pytest.raises(ValueError, match="无效"):
        await ensure_url_allowed("file:///etc/passwd", URLFetchPolicy())


def test_origin_normalises_trailing_slash_and_path():
    assert origin("https://files.internal/a/b.png?x=1") == "https://files.internal"
    assert origin("") == ""


class _Conn:
    def __init__(self, peer):
        self.transport = _Transport(peer)


class _Transport:
    def __init__(self, peer):
        self._peer = peer

    def get_extra_info(self, name):
        return self._peer if name == "peername" else None


class _Response:
    def __init__(self, peer):
        self.connection = _Conn(peer) if peer else None


@pytest.mark.asyncio
async def test_peer_check_passes_for_a_public_address():
    await ensure_peer_allowed(
        _Response((PUBLIC, 443)), "https://cdn.example.com/a.png", URLFetchPolicy()
    )


@pytest.mark.asyncio
async def test_peer_check_blocks_a_rebound_host():
    """The name resolved public, but the socket landed on a private address."""
    with pytest.raises(ValueError, match="内网"):
        await ensure_peer_allowed(
            _Response((PRIVATE, 443)),
            "https://cdn.example.com/a.png",
            URLFetchPolicy(),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("peer", [FAKE_IP, "198.19.1.1", "::ffff:198.18.0.42"])
async def test_peer_check_blocks_fake_ip_peer(peer):
    with pytest.raises(ValueError, match="实际连接到内网"):
        await ensure_peer_allowed(
            _Response((peer, 443)),
            "https://flow-content.google/video/result.mp4",
            URLFetchPolicy(),
        )


@pytest.mark.asyncio
async def test_peer_check_whitelisted_fake_ip_needs_the_switch():
    url = "https://flow-content.google/video/result.mp4"
    without_switch = URLFetchPolicy(
        trusted_result_origins=frozenset({"https://flow-content.google"}),
    )
    with pytest.raises(ValueError, match="实际连接到内网"):
        await ensure_peer_allowed(_Response((FAKE_IP, 443)), url, without_switch)
    with_switch = URLFetchPolicy(
        trusted_result_origins=frozenset({"https://flow-content.google"}),
        allow_private_result_origins=True,
    )
    await ensure_peer_allowed(_Response((FAKE_IP, 443)), url, with_switch)


@pytest.mark.asyncio
async def test_peer_check_respects_the_private_result_switch():
    policy = URLFetchPolicy(
        trusted_result_origins=frozenset({"https://files.internal"}),
        allow_private_result_origins=True,
    )
    await ensure_peer_allowed(
        _Response((PRIVATE, 443)), "https://files.internal/a.png", policy
    )


@pytest.mark.asyncio
async def test_peer_check_rejects_unknown_peers():
    """拿不到对端地址时不再放行：放行就等于复核形同虚设。"""
    with pytest.raises(ValueError, match="无法确认"):
        await ensure_peer_allowed(
            _Response(None), "https://cdn.example.com/a.png", URLFetchPolicy()
        )


@pytest.mark.asyncio
async def test_peer_check_rejects_unparsable_peer():
    """有对端地址但解析不出 IP，同样属于无法确认，按拒绝处理。"""
    with pytest.raises(ValueError, match="无法确认"):
        await ensure_peer_allowed(
            _Response(("not-an-ip", 443)),
            "https://cdn.example.com/a.png",
            URLFetchPolicy(),
        )


@pytest.mark.asyncio
async def test_peer_check_still_trusts_allowlisted_origin():
    """白名单里的 origin 不看对端地址，照旧直接放行。"""
    policy = URLFetchPolicy(trusted_origins=frozenset({"https://cdn.example.com"}))
    await ensure_peer_allowed(
        _Response(None), "https://cdn.example.com/a.png", policy
    )


_MISSING_CAPTURED_PEER = object()


def _captured_response(captured=_MISSING_CAPTURED_PEER):
    """Build only offline response state, with no aiohttp session or socket."""
    response = object.__new__(_PeerCapturedResponse)
    response._closed = True
    response._connection = None
    if captured is not _MISSING_CAPTURED_PEER:
        response._aiimg_peer_address = captured
    return response


@pytest.fixture()
def forbid_peer_dns(monkeypatch):
    """Peer checks must never resolve a hostname to replace socket evidence."""
    calls = []

    def resolve(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("Peer checks must not perform DNS lookups")

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    yield
    assert not calls, "A peer check attempted a DNS lookup"


@pytest.mark.asyncio
@pytest.mark.parametrize("captured", [PUBLIC, "2001:4860:4860::8888"])
@pytest.mark.parametrize("missing_live", ["connection", "transport", "peername"])
async def test_missing_live_peer_uses_captured_public_address(captured, missing_live, forbid_peer_dns):
    response = _captured_response(captured)
    if missing_live == "transport":
        response._connection = _Conn(None)
        response.connection.transport = None
    elif missing_live == "peername":
        response._connection = _Conn(None)
    await ensure_peer_allowed(response, "https://cdn.example.com/a.png", URLFetchPolicy())


@pytest.mark.asyncio
@pytest.mark.parametrize("captured", [
    PRIVATE, LOOPBACK, "169.254.1.2", "fd00::1", "::1",
    "::ffff:10.1.2.3", "::ffff:127.0.0.1",
])
async def test_captured_private_peer_is_rejected_after_connection_release(captured, forbid_peer_dns):
    response = _captured_response(captured)
    with pytest.raises(ValueError, match="实际连接到内网"):
        await ensure_peer_allowed(response, "https://cdn.example.com/a.png", URLFetchPolicy())


@pytest.mark.asyncio
@pytest.mark.parametrize("captured", [
    pytest.param(_MISSING_CAPTURED_PEER, id="missing"),
    pytest.param(None, id="none"),
    pytest.param("", id="empty"),
    pytest.param("not-an-ip", id="unparsable"),
    pytest.param("cdn.example.com", id="hostname"),
    pytest.param((PUBLIC, 443), id="tuple-not-string"),
    pytest.param(123, id="number-not-string"),
    pytest.param({"peer": PUBLIC}, id="mapping-not-string"),
])
async def test_missing_or_invalid_captured_peer_is_rejected(captured, forbid_peer_dns):
    response = _captured_response(captured)
    with pytest.raises(ValueError, match="无法确认"):
        await ensure_peer_allowed(response, "https://cdn.example.com/a.png", URLFetchPolicy())


@pytest.mark.asyncio
@pytest.mark.parametrize("captured", [PUBLIC, "2001:4860:4860::8888", PRIVATE])
async def test_foreign_response_cache_field_is_not_socket_evidence(captured, forbid_peer_dns):
    response = _Response(None)
    response._aiimg_peer_address = captured
    with pytest.raises(ValueError, match="无法确认"):
        await ensure_peer_allowed(response, "https://cdn.example.com/a.png", URLFetchPolicy())


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [PRIVATE, "::ffff:10.1.2.3"])
async def test_live_private_peer_overrides_captured_public_address(live, forbid_peer_dns):
    response = _captured_response(PUBLIC)
    response._connection = _Conn((live, 443))
    with pytest.raises(ValueError, match="实际连接到内网"):
        await ensure_peer_allowed(response, "https://cdn.example.com/a.png", URLFetchPolicy())


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [
    pytest.param(("not-an-ip", 443), id="unparsable-tuple"),
    pytest.param(("", 443), id="empty-ip"),
    pytest.param((), id="empty-tuple"),
    pytest.param([], id="empty-list"),
    pytest.param("", id="empty-string"),
    pytest.param("not-an-ip", id="unparsable-string"),
    pytest.param({"peer": PUBLIC}, id="invalid-mapping"),
])
async def test_live_invalid_peer_does_not_fall_back_to_public_capture(live, forbid_peer_dns):
    response = _captured_response(PUBLIC)
    # 即便对端值为假值，也要保留当前来源。
    response._connection = _Conn(live)
    with pytest.raises(ValueError, match="无法确认"):
        await ensure_peer_allowed(response, "https://cdn.example.com/a.png", URLFetchPolicy())


@pytest.mark.asyncio
@pytest.mark.parametrize("captured", [PRIVATE, "not-an-ip", None])
async def test_live_public_peer_takes_precedence_over_invalid_capture(captured, forbid_peer_dns):
    response = _captured_response(captured)
    response._connection = _Conn((PUBLIC, 443))
    await ensure_peer_allowed(response, "https://cdn.example.com/a.png", URLFetchPolicy())


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["https://cdn.example.com/a.png", f"https://{PUBLIC}/a.png"])
@pytest.mark.parametrize("captured", [
    pytest.param(_MISSING_CAPTURED_PEER, id="missing"),
    pytest.param("", id="empty"),
    pytest.param("not-an-ip", id="unparsable"),
])
async def test_unknown_peer_is_not_filled_from_protocol_url_or_dns(url, captured, forbid_peer_dns):
    response = _captured_response(captured)
    # 连接池中的协议对象不能证明本次响应实际使用了哪个套接字。
    response._protocol = _Conn((PUBLIC, 443))
    with pytest.raises(ValueError, match="无法确认"):
        await ensure_peer_allowed(response, url, URLFetchPolicy())


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider_origin", "result_origin", "allow_private", "allowed"), [
    pytest.param("https://cdn.example.com", "", False, True, id="trusted-provider"),
    pytest.param("", "https://cdn.example.com", False, False, id="result-needs-switch"),
    pytest.param("", "", True, False, id="switch-needs-origin"),
    pytest.param("", "https://cdn.example.com", True, True, id="trusted-result-and-switch"),
    pytest.param("", "https://other.example.com", True, False, id="different-result-origin"),
])
async def test_captured_private_peer_preserves_existing_origin_switches(
    provider_origin, result_origin, allow_private, allowed, forbid_peer_dns,
):
    response = _captured_response(PRIVATE)
    policy = URLFetchPolicy(
        trusted_origins=frozenset({provider_origin}) if provider_origin else frozenset(),
        trusted_result_origins=frozenset({result_origin}) if result_origin else frozenset(),
        allow_private_result_origins=allow_private,
    )
    if allowed:
        await ensure_peer_allowed(response, "https://cdn.example.com/a.png", policy)
    else:
        with pytest.raises(ValueError, match="实际连接到内网"):
            await ensure_peer_allowed(response, "https://cdn.example.com/a.png", policy)


@pytest.mark.asyncio
async def test_live_peer_lookup_failure_does_not_use_public_capture(monkeypatch, forbid_peer_dns):
    response = _captured_response(PUBLIC)
    response._connection = _Conn((PUBLIC, 443))

    def fail_peername(_name):
        raise RuntimeError("Live peername lookup failed")

    monkeypatch.setattr(response.connection.transport, "get_extra_info", fail_peername)
    with pytest.raises((RuntimeError, ValueError), match="Live peername lookup failed|无法确认"):
        await ensure_peer_allowed(response, "https://cdn.example.com/a.png", URLFetchPolicy())
