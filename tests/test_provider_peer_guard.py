"""验证三个图片后端的媒体下载都会复核实际对端地址（PRV-R1-001）。

审查发现：openai_compat / openai_chat / openai_full_url 的 _download 只做 DNS
预检，连接建立后不再核对真实 socket peer，因此 DNS 结果被换成内网地址时仍会
把内容读进来。这里把 DNS 预检替换成空操作，只留对端复核，验证三处都在读取
响应体之前拒绝了内网或无法确认的对端。
"""
from __future__ import annotations

import pytest

from core.http import _PeerCapturedResponse
from core.net import URLFetchPolicy
from core.providers import openai_chat, openai_compat, openai_full_url
from core.providers.base import ProviderSettings


PNG_1PX = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05"
    b"\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _captured(peer: str, body: bytes = PNG_1PX, status: int = 200) -> _PeerCapturedResponse:
    """离线构造带捕获对端的响应对象，不触发真实 aiohttp 会话。"""
    response = object.__new__(_PeerCapturedResponse)
    response.status = status
    response._aiimg_peer_address = peer
    response._body = body
    response._read_called = False
    return response


class _FakeGet:
    """替代 session.get 的异步上下文管理器。"""

    def __init__(self, response: _PeerCapturedResponse) -> None:
        self._response = response

    async def __aenter__(self) -> _PeerCapturedResponse:
        return self._response

    async def __aexit__(self, *exc) -> bool:
        return False


class _FakeSession:
    def __init__(self, response: _PeerCapturedResponse) -> None:
        self._response = response

    def get(self, *args, **kwargs) -> _FakeGet:
        return _FakeGet(self._response)


def _settings() -> ProviderSettings:
    return ProviderSettings(
        id="mock",
        template_key="openai_images",
        base_url="https://api.example.com/v1",
        api_keys=["sk-test"],
        model="z-image-turbo",
    )


# 三个后端各自独立实现 _download，必须逐个验证，不能只看其中一个。
BACKENDS = [
    pytest.param(openai_compat, "OpenAICompatBackend", id="openai_compat"),
    pytest.param(openai_chat, "OpenAIChatImageBackend", id="openai_chat"),
    pytest.param(openai_full_url, "OpenAIFullURLBackend", id="openai_full_url"),
]


def _backend(module, class_name: str, response: _PeerCapturedResponse):
    """构造后端，并把会话换成返回指定响应的假会话。"""
    backend = getattr(module, class_name)(_settings())

    async def session_get():
        return _FakeSession(response)

    backend._session_get = session_get
    return backend


@pytest.fixture(autouse=True)
def _skip_dns_precheck(monkeypatch):
    """DNS 预检已被 test_net_policy 覆盖；这里只验证连上之后的复核。"""

    async def allowed(*args, **kwargs) -> None:
        return None

    for module in (openai_compat, openai_chat, openai_full_url):
        monkeypatch.setattr(module, "ensure_url_allowed", allowed)


@pytest.mark.asyncio
@pytest.mark.parametrize("module,class_name", BACKENDS)
async def test_download_rejects_private_peer_before_reading(module, class_name):
    """DNS 预检通过、实际连到内网时，必须在读响应体之前拒绝。"""
    response = _captured("10.1.2.3")
    backend = _backend(module, class_name, response)
    with pytest.raises(ValueError, match="实际连接到内网"):
        await backend._download("https://cdn.example.com/a.png")


@pytest.mark.asyncio
@pytest.mark.parametrize("module,class_name", BACKENDS)
async def test_download_rejects_unverifiable_peer(module, class_name):
    """拿不到对端地址同样拒绝：否则清空连接信息就能绕过复核。"""
    response = _captured("")
    backend = _backend(module, class_name, response)
    with pytest.raises(ValueError, match="无法确认"):
        await backend._download("https://cdn.example.com/a.png")


@pytest.mark.asyncio
@pytest.mark.parametrize("module,class_name", BACKENDS)
async def test_download_accepts_public_peer(module, class_name):
    """公网对端正常读完，证明校验不是无条件拒绝。"""
    response = _captured("93.184.216.34")
    backend = _backend(module, class_name, response)
    data = await backend._download("https://cdn.example.com/a.png")
    assert data == PNG_1PX


@pytest.mark.asyncio
@pytest.mark.parametrize("module,class_name", BACKENDS)
async def test_download_skips_peer_check_for_trusted_origin(module, class_name):
    """显式信任的源不因内网地址被拒：配置里写了就该能用。"""
    response = _captured("10.1.2.3")
    backend = _backend(module, class_name, response)
    backend._policy = URLFetchPolicy(
        trusted_origins=frozenset({"https://cdn.example.com"})
    )
    data = await backend._download("https://cdn.example.com/a.png")
    assert data == PNG_1PX
