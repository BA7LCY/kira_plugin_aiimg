"""实际响应的对端快照在 EOF 后仍保留，且不放宽地址校验。"""

import asyncio
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from core.http import _new_session, _PeerCapturedResponse
from core.net import URLFetchPolicy, ensure_peer_allowed, peer_address


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "PUT"])
@pytest.mark.parametrize("force_close", [False, True])
async def test_real_empty_response_keeps_its_actual_peer_after_eof(method, force_close):
    async def empty(request):
        await request.read()
        response = web.Response(status=200)
        if force_close:
            response.force_close()
        return response

    app = web.Application()
    app.router.add_route("*", "/empty", empty)
    server = TestServer(app)
    await server.start_server()
    try:
        async with _new_session() as session:
            async with session.request(
                method, server.make_url("/empty"), data=b"reference" if method == "PUT" else None
            ) as response:
                assert isinstance(response, _PeerCapturedResponse)
                assert response.status == 200
                assert response.connection is None
                assert peer_address(response) == "127.0.0.1"
                with pytest.raises(ValueError, match="实际连接到内网"):
                    await ensure_peer_allowed(response, str(response.url), URLFetchPolicy())
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_capture_precedes_start_and_is_isolated_per_response(monkeypatch):
    async def release(self, connection):
        assert self._aiimg_peer_address == ""
        connection.transport = None
        return self

    monkeypatch.setattr(aiohttp.ClientResponse, "start", release)
    public = object.__new__(_PeerCapturedResponse)
    private = object.__new__(_PeerCapturedResponse)
    for response, address in ((public, "8.8.8.8"), (private, "127.0.0.1")):
        connection = SimpleNamespace(
            transport=SimpleNamespace(get_extra_info=lambda name, address=address: (address, 443))
        )
        assert await response.start(connection) is response
        assert connection.transport is None
        assert peer_address(response) == address
    assert peer_address(public) == "8.8.8.8"
    await ensure_peer_allowed(public, "https://cdn.example/asset", URLFetchPolicy())
    with pytest.raises(ValueError, match="内网"):
        await ensure_peer_allowed(private, "https://cdn.example/asset", URLFetchPolicy())


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_type", [RuntimeError, asyncio.CancelledError])
async def test_failed_or_cancelled_start_does_not_publish_a_peer(monkeypatch, failure_type):
    failure = failure_type("start failed")

    async def fail(self, connection):
        raise failure

    monkeypatch.setattr(aiohttp.ClientResponse, "start", fail)
    response = object.__new__(_PeerCapturedResponse)
    response._aiimg_peer_address = "8.8.8.8"
    connection = SimpleNamespace(
        transport=SimpleNamespace(get_extra_info=lambda name: ("8.8.8.8", 443))
    )
    with pytest.raises(failure_type) as raised:
        await response.start(connection)
    assert raised.value is failure
    assert response._aiimg_peer_address == ""
    with pytest.raises(ValueError, match="无法确认"):
        await ensure_peer_allowed(response, "https://cdn.example/asset", URLFetchPolicy())


@pytest.mark.asyncio
async def test_unavailable_capture_preserves_start_and_fails_closed(monkeypatch):
    async def start(self, connection):
        connection.transport = None
        return self

    def unavailable(name):
        raise RuntimeError("transport unavailable")

    monkeypatch.setattr(aiohttp.ClientResponse, "start", start)
    response = object.__new__(_PeerCapturedResponse)
    connection = SimpleNamespace(transport=SimpleNamespace(get_extra_info=unavailable))
    assert await response.start(connection) is response
    with pytest.raises(ValueError, match="无法确认"):
        await ensure_peer_allowed(response, "https://cdn.example/asset", URLFetchPolicy())
