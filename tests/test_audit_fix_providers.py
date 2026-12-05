"""P01–P09/E02 最小修复的离线正向回归，不把复现旧错误当作通过。"""

from __future__ import annotations

import asyncio
import base64
import importlib
import io
import json
import logging
import struct
import zlib
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp.base_protocol import BaseProtocol
from aiohttp.helpers import TimerNoop
from multidict import CIMultiDict, CIMultiDictProxy
from PIL import Image
from yarl import URL

from core import async_task
from core.providers import openai_chat, openai_compat, openai_full_url
from core.providers.base import ProviderSettings, StopProviderChain, created_state_unknown
from test_provider_retry_logging import request_case  # noqa: F401

pytestmark = pytest.mark.asyncio
MB = 1024 * 1024
KEY = "SYNTHETIC_PROVIDER_KEY"


def _forbidden(*args, **kwargs):
    raise AssertionError("本回归禁止真实网络和HTTP会话")


async def _allowed(*args, **kwargs):
    return None


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    monkeypatch.setattr(aiohttp.ClientSession, "__init__", _forbidden)
    monkeypatch.setattr(openai_compat, "asyncio_sleep", _allowed)
    for module in (openai_chat, openai_full_url):
        monkeypatch.setattr(module, "asyncio", SimpleNamespace(**{**vars(asyncio), "sleep": _allowed}))
    for module in (openai_chat, openai_compat, openai_full_url):
        monkeypatch.setattr(module, "current_session", _forbidden)
        monkeypatch.setattr(module, "ensure_url_allowed", _allowed)
        monkeypatch.setattr(module, "ensure_peer_allowed", _allowed)


class Body:
    def __init__(self, data):
        self.data = data
        self.pos = 0
        self.served = 0

    async def iter_chunked(self, size):
        if isinstance(self.data, Exception):
            raise self.data
        while self.pos < len(self.data):
            part = self.data[self.pos:self.pos + size]
            self.pos += len(part)
            self.served += len(part)
            yield part

    async def read(self, size=-1):
        if isinstance(self.data, Exception):
            raise self.data
        end = len(self.data) if size < 0 else min(len(self.data), self.pos + size)
        part = self.data[self.pos:end]
        self.pos = end
        self.served += len(part)
        return part


class Response:
    def __init__(self, data=b"{}", status=200, ctype="application/json", headers=None):
        self.status = status
        self.headers = {"Content-Type": ctype, **(headers or {})}
        self.content = Body(data)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class Session:
    def __init__(self, factory):
        self.factory = factory
        self.calls = []
        self.responses = []

    def _request(self, method, url, kwargs):
        from copy import deepcopy

        # 冻结发出时的JSON与请求头，不让后续降级修改污染第一次POST的证据。
        recorded = dict(kwargs)
        if "headers" in recorded:
            recorded["headers"] = dict(recorded["headers"])
        if "json" in recorded:
            recorded["json"] = deepcopy(recorded["json"])
        self.calls.append((method, url, recorded))
        response = self.factory(method, kwargs)
        self.responses.append(response)
        return response

    def post(self, url, **kwargs):
        return self._request("POST", url, kwargs)

    def get(self, url, **kwargs):
        return self._request("GET", url, kwargs)


class Clock:
    def __init__(self):
        self.now = 0.0
        self.delays = []

    def __call__(self):
        return self.now

    async def sleep(self, delay):
        self.delays.append(delay)
        self.now += delay


def _backend(kind, *, cap=None, retries=0, host=None, mode="non_stream", keys=None):
    package = host.StopProviderChain.__module__.rsplit(".", 1)[0] if host else "core.providers"
    base = importlib.import_module(package + ".base")
    module_name, class_name = {
        "compat": ("openai_compat", "OpenAICompatBackend"),
        "chat": ("openai_chat", "OpenAIChatImageBackend"),
        "full_url": ("openai_full_url", "OpenAIFullURLBackend"),
    }[kind]
    module = importlib.import_module(package + "." + module_name)
    settings = base.ProviderSettings(
        id="first", base_url="https://synthetic.example.invalid/v1",
        api_keys=list(keys or [KEY]), model="fixture-model", max_retries=retries,
        output_format="png", full_generate_url="https://synthetic.example.invalid/generate",
        full_edit_url="https://synthetic.example.invalid/edit",
        generate_request_mode=mode, edit_request_mode=mode,
    )
    return getattr(module, class_name)(settings, image_max_bytes=cap), settings


def _wire(monkeypatch, backend, session):
    async def session_get():
        return session

    module = importlib.import_module(type(backend).__module__)
    monkeypatch.setattr(backend, "_session_get", session_get)
    monkeypatch.setattr(module, "current_session", _forbidden)
    monkeypatch.setattr(module, "ensure_url_allowed", _allowed)
    monkeypatch.setattr(module, "ensure_peer_allowed", _allowed)
    return module


def _png(extra_size=1024):
    output = io.BytesIO()
    Image.new("RGB", (32, 32), (23, 47, 89)).save(output, "PNG")
    data = output.getvalue()
    assert data[-8:-4] == b"IEND"
    kind, payload = b"npAD", b"x" * extra_size
    chunk = struct.pack(">I", len(payload)) + kind + payload
    chunk += struct.pack(">I", zlib.crc32(kind + payload) & 0xffffffff)
    return data[:-12] + chunk + data[-12:]


def _image_json(kind, data):
    b64 = base64.b64encode(data).decode()
    ref = "data:image/png;base64," + b64
    if kind == "compat":
        value = {"data": [{"b64_json": b64}]}
    elif kind == "chat":
        value = {"choices": [{"message": {"content": ref}}]}
    else:
        value = {"image": ref}
    return json.dumps(value).encode()


async def _invoke_request(kind, backend, tmp_path=None):
    if kind == "chat":
        return await backend._post_chat(
            key=backend.settings.api_keys[0], model="fixture-model", messages=[],
            extra_body={}, stream=False,
        )
    if kind == "full_url":
        return await backend._post_json(backend.full_generate_url, {})
    if kind == "full_form":
        assert tmp_path is not None
        path = tmp_path / "multipart-reference.png"
        path.write_bytes(_png())
        return await backend._edit_multipart(
            backend.settings.full_edit_url, {"prompt": "fixture"}, [path],
            "fixture-model", "32x32",
        )
    if kind == "compat_form":
        return await backend._post_form(
            backend.base_url + "/images/edits", backend.settings.api_keys[0],
            {"prompt": "fixture"}, [("image", "input.png", _png(), "image/png")],
            retries=backend.max_retries,
        )
    return await backend._post_json(
        backend.base_url + "/images/generations", backend.settings.api_keys[0], {},
        retries=backend.max_retries,
    )


async def _operation(backend, operation, tmp_path, **kwargs):
    if operation == "edit":
        path = tmp_path / "reference.png"
        path.write_bytes(_png())
        return await backend.edit("合成编辑", [path], **kwargs)
    return await backend.generate("合成生成", **kwargs)


@pytest.mark.parametrize("status", [408, 429])
async def test_creation_state_unknown_is_not_a_preflight_rejection(status):
    assert created_state_unknown(status) is True


@pytest.mark.parametrize("kind", ["compat", "compat_form", "chat", "full_url"])
@pytest.mark.parametrize("status", [408, 429, 500, 503])
async def test_unknown_creation_never_reposts_or_changes_key(kind, status, monkeypatch):
    backend, _ = _backend("compat" if kind == "compat_form" else kind, retries=2,
                          keys=[KEY, "SYNTHETIC_SECOND_KEY"])
    session = Session(lambda *_: Response(b"synthetic unknown creation", status))
    module = _wire(monkeypatch, backend, session)
    delays = []

    async def sleep(delay):
        delays.append(delay)

    if module is openai_compat:
        monkeypatch.setattr(module, "asyncio_sleep", sleep)
    else:
        monkeypatch.setattr(module, "asyncio", SimpleNamespace(**{**vars(asyncio), "sleep": sleep}))
    with pytest.raises(StopProviderChain) as caught:
        await _invoke_request(kind, backend)
    assert len(session.calls) == 1
    assert delays == []
    assert session.calls[0][2]["headers"]["Authorization"] == "Bearer " + KEY
    assert caught.value.__cause__ is not None
    if status == 429:
        assert KEY in backend._key_cooldown_until


@pytest.mark.parametrize("kind", ["compat", "compat_form", "chat", "full_url"])
@pytest.mark.parametrize("status", [400, 422])
async def test_preflight_parameter_rejection_does_not_repeat_identical_payload(kind, status, monkeypatch):
    backend, _ = _backend("compat" if kind == "compat_form" else kind, retries=2)
    session = Session(lambda *_: Response(b"unsupported parameter", status))
    _wire(monkeypatch, backend, session)
    with pytest.raises(RuntimeError, match="HTTP " + str(status)) as caught:
        await _invoke_request(kind, backend)
    assert not isinstance(caught.value, StopProviderChain)
    assert len(session.calls) == 1


@pytest.mark.parametrize("kind", ["compat", "compat_form", "chat", "full_url"])
async def test_definite_auth_rejection_can_retry_only_with_another_key(kind, monkeypatch):
    backend, _ = _backend("compat" if kind == "compat_form" else kind, retries=2,
                          keys=[KEY, "SYNTHETIC_SECOND_KEY"])
    count = 0

    def response(*_):
        nonlocal count
        count += 1
        return Response(b"bad credential", 401) if count == 1 else Response()

    session = Session(response)
    module = _wire(monkeypatch, backend, session)
    if module is openai_compat:
        monkeypatch.setattr(module, "asyncio_sleep", _allowed)
    else:
        monkeypatch.setattr(module, "asyncio", SimpleNamespace(**{**vars(asyncio), "sleep": _allowed}))
    await _invoke_request(kind, backend)
    assert len(session.calls) == 2
    assert [call[2]["headers"]["Authorization"] for call in session.calls] == [
        "Bearer " + KEY, "Bearer SYNTHETIC_SECOND_KEY",
    ]
    assert KEY in backend._key_cooldown_until


@pytest.mark.parametrize("kind", ["compat", "compat_form", "chat", "full_url"])
async def test_single_bad_key_is_not_reposted(kind, monkeypatch):
    backend, _ = _backend("compat" if kind == "compat_form" else kind, retries=2)
    session = Session(lambda *_: Response(b"bad credential", 401))
    _wire(monkeypatch, backend, session)
    with pytest.raises(RuntimeError, match="HTTP 401"):
        await _invoke_request(kind, backend)
    assert len(session.calls) == 1


async def test_compat_response_format_fallback_changes_payload_immediately(monkeypatch):
    backend, _ = _backend("compat", retries=2)
    image = _png()

    def response(_method, kwargs):
        if kwargs["json"].get("response_format") == "b64_json":
            return Response(_image_json("compat", image))
        return Response(b"response_format is required", 400)

    session = Session(response)
    _wire(monkeypatch, backend, session)
    result = await backend.generate("合成生成")
    assert result[0].data == image
    assert len(session.calls) == 2
    assert "response_format" not in session.calls[0][2]["json"]
    assert session.calls[1][2]["json"]["response_format"] == "b64_json"


@pytest.mark.parametrize("operation", ["generate", "edit"])
async def test_chat_stream_401_stays_a_definite_rejection(operation, monkeypatch, tmp_path):
    backend, _ = _backend("chat", mode="stream")
    session = Session(lambda *_: Response(b"invalid API credential", 401))
    _wire(monkeypatch, backend, session)
    with pytest.raises(RuntimeError, match="HTTP 401") as caught:
        await _operation(backend, operation, tmp_path)
    assert not isinstance(caught.value, StopProviderChain)
    assert len(session.calls) == 1
    assert session.calls[0][2]["json"]["stream"] is True


@pytest.mark.parametrize("kind", ["compat", "chat", "full_url"])
@pytest.mark.parametrize("operation", ["generate", "edit"])
async def test_legal_7mib_inline_image_fits_bounded_json_budget(kind, operation, monkeypatch, tmp_path):
    image = _png(7 * MB)
    assert 7 * MB < len(image) < 8 * MB
    payload = _image_json(kind, image)
    assert len(payload) > 8 * MB
    backend, _ = _backend(kind, cap=8 * MB)
    session = Session(lambda *_: Response(payload))
    _wire(monkeypatch, backend, session)
    result = await _operation(backend, operation, tmp_path)
    assert result[0].data == image
    assert len(session.calls) == 1
    assert session.responses[0].content.served == len(payload)


@pytest.mark.parametrize("kind", ["chat", "full_url"])
@pytest.mark.parametrize("cap,extra_size,allowed", [(MB, 2 * MB, False), (32 * MB, 25 * MB, True)])
async def test_inline_image_uses_the_same_configured_cap_as_download(kind, cap, extra_size, allowed, monkeypatch):
    image = _png(extra_size)
    backend, _ = _backend(kind, cap=cap)
    session = Session(lambda *_: Response(image, ctype="image/png"))
    _wire(monkeypatch, backend, session)
    ref = "data:image/png;base64," + base64.b64encode(image).decode()

    async def inline():
        if kind == "chat":
            return await backend._save_ref(ref, model="fixture-model", size="32x32")
        return await backend._save_ref(ref, backend.full_generate_url, "fixture-model", "32x32")

    if allowed:
        assert (await inline()).data == image
        assert await backend._download("https://synthetic.example.invalid/image.png") == image
    else:
        with pytest.raises(ValueError):
            await inline()
        with pytest.raises(ValueError):
            await backend._download("https://synthetic.example.invalid/image.png")


async def test_full_url_direct_25mib_image_respects_32mib_configuration(monkeypatch):
    image = _png(25 * MB)
    backend, _ = _backend("full_url", cap=32 * MB)
    session = Session(lambda *_: Response(image, ctype="image/png"))
    _wire(monkeypatch, backend, session)
    assert (await backend.generate("合成生成"))[0].data == image
    assert len(session.calls) == 1


def _real_response(body):
    loop = asyncio.get_running_loop()
    url = URL("https://synthetic.example.invalid/poll")
    headers = CIMultiDictProxy(CIMultiDict({"Content-Type": "application/json"}))
    info = aiohttp.RequestInfo(url, "GET", headers, url)
    response = aiohttp.ClientResponse(
        "GET", url, writer=None, continue100=None, timer=TimerNoop(), request_info=info,
        traces=[], loop=loop, session=None, stream_writer=SimpleNamespace(output_size=0),
    )
    response.status = 200
    response._headers = headers
    protocol = BaseProtocol(loop)
    # 真正的StreamReader会等待连接后片；合成transport只提供开放连接/流控标记，不建socket。
    protocol.transport = SimpleNamespace(
        pause_reading=lambda: None, resume_reading=lambda: None, is_closing=lambda: False,
    )
    response.content = aiohttp.StreamReader(protocol, 64 * 1024, loop=loop)
    response._closed = False
    response.content.feed_data(body)
    return response


async def test_polling_accumulates_real_streamreader_fragments_until_eof(monkeypatch):
    image = _png()
    body = json.dumps({"status": "completed", "data": [{"b64_json": base64.b64encode(image).decode()}]}).encode()
    response = _real_response(body[:23])
    assert response.content._protocol.connected
    assert not response.content.is_eof()

    async def remainder():
        await asyncio.sleep(0)
        response.content.feed_data(body[23:])
        response.content.feed_eof()

    producer = asyncio.create_task(remainder())
    backend, _ = _backend("compat")
    session = Session(lambda *_: response)
    module = _wire(monkeypatch, backend, session)
    clock = Clock()
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=clock, time=clock))
    monkeypatch.setattr(module, "asyncio_sleep", clock.sleep)
    try:
        result = await backend._await_task(
            {"task_id": "task-fixture", "status": "queued"}, KEY, "fixture-model", "32x32",
            spec=async_task.TaskSpec(interval=1, timeout=30, max_poll_errors=0),
        )
        assert result.data == image
        assert len(session.calls) == 1
    finally:
        await producer
        response.close()


async def test_polling_json_budget_contains_legal_base64_image(monkeypatch):
    image = _png(7 * MB)
    body = json.dumps({"status": "completed", "data": [{"b64_json": base64.b64encode(image).decode()}]}).encode()
    backend, _ = _backend("compat", cap=8 * MB)
    session = Session(lambda *_: Response(body))
    module = _wire(monkeypatch, backend, session)
    clock = Clock()
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=clock, time=clock))
    monkeypatch.setattr(module, "asyncio_sleep", clock.sleep)
    result = await backend._await_task(
        {"task_id": "task-fixture", "status": "queued"}, KEY, "fixture-model", "32x32",
        spec=async_task.TaskSpec(interval=1, timeout=30, max_poll_errors=0),
    )
    assert result.data == image
    assert len(session.calls) == 1


async def test_poll_deadline_is_rechecked_after_sleep_without_a_get():
    clock, calls = Clock(), []

    async def fetch(url):
        calls.append(url)
        return 200, b'{"status":"completed","data":[{"b64_json":"AAAA"}]}'

    with pytest.raises(RuntimeError, match="timed out"):
        await async_task.await_task(
            fetch=fetch, spec=async_task.TaskSpec(interval=60, timeout=60),
            task_id="fixture", poll_url="https://synthetic.example.invalid/poll",
            sleep=clock.sleep, clock=clock,
        )
    assert calls == []
    assert clock.delays == [60]


async def test_poll_get_timeout_is_clipped_after_preflight_time(monkeypatch):
    image = _png()
    backend, _ = _backend("compat")
    session = Session(lambda *_: Response(json.dumps({"status": "completed", "data": [{"b64_json": base64.b64encode(image).decode()}]}).encode()))
    module = _wire(monkeypatch, backend, session)
    clock = Clock()

    async def preflight(*_):
        clock.now += 2

    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=clock, time=clock))
    monkeypatch.setattr(module, "asyncio_sleep", clock.sleep)
    monkeypatch.setattr(module, "ensure_url_allowed", preflight)
    result = await backend._await_task(
        {"task_id": "task-fixture", "status": "queued"}, KEY, "fixture-model", "32x32",
        spec=async_task.TaskSpec(interval=20, timeout=30, max_poll_errors=0),
    )
    assert result.data == image
    assert len(session.calls) == 1
    timeout = session.calls[0][2]["timeout"]
    assert 0 < timeout.total <= 8
    if hasattr(timeout, "ceil_threshold"):
        # 不能让aiohttp把剩余8秒的总期限再向上取整。
        assert timeout.ceil_threshold == float("inf")


@pytest.mark.parametrize("transport_error", [False, True])
async def test_poll_error_message_and_warning_are_sanitized(transport_error, caplog):
    clock = Clock()
    raw = 'Authorization: Bearer SYNTHETIC_POLL_SECRET https://user:password@cdn.example.invalid/image.png?sig=SYNTHETIC_SIGNATURE#fragment'
    failure = ConnectionError(raw)

    async def fetch(_url):
        if transport_error:
            raise failure
        return 401, raw.encode()

    logger = logging.getLogger("provider.poll-regression")
    with caplog.at_level(logging.WARNING, logger=logger.name):
        with pytest.raises(RuntimeError) as caught:
            await async_task.await_task(
                fetch=fetch, spec=async_task.TaskSpec(interval=1, timeout=30, max_poll_errors=0),
                task_id="fixture", poll_url="https://synthetic.example.invalid/poll",
                sleep=clock.sleep, clock=clock, logger=logger,
            )
    visible = str(caught.value) + " " + " ".join(item.getMessage() for item in caplog.records)
    assert "SYNTHETIC_POLL_SECRET" not in visible
    assert "SYNTHETIC_SIGNATURE" not in visible
    assert "password" not in visible
    assert caught.value.__cause__ is not None
    if transport_error:
        assert caught.value.__cause__ is failure


@pytest.mark.parametrize("operation", ["generate", "edit"])
async def test_accepted_policy_failure_preserves_safe_reason_and_original_cause(operation, monkeypatch, tmp_path, caplog):
    backend, _ = _backend("compat")
    response = {"data": [{"url": "https://cdn.example.invalid/image.png?sig=SYNTHETIC_SIGNATURE"}]}
    failure = ValueError("图片下载安全策略禁止访问 https://cdn.example.invalid/image.png?sig=SYNTHETIC_SIGNATURE 密钥=" + KEY)

    async def post(*args, **kwargs):
        return response

    async def download(*args, **kwargs):
        raise failure

    monkeypatch.setattr(backend, "_post_json", post)
    monkeypatch.setattr(backend, "_post_form", post)
    monkeypatch.setattr(backend, "_download", download)
    with caplog.at_level(logging.WARNING, logger=openai_compat.logger.name):
        with pytest.raises(StopProviderChain) as caught:
            await _operation(backend, operation, tmp_path)
    assert "图片下载安全策略禁止访问" in str(caught.value)
    assert caught.value.__cause__ is failure
    visible = str(caught.value) + " " + " ".join(item.getMessage() for item in caplog.records)
    assert KEY not in visible
    assert "SYNTHETIC_SIGNATURE" not in visible


@pytest.mark.parametrize("kind", ["compat", "compat_form", "chat", "full_url"])
async def test_api_rejection_keeps_safe_diagnostic_without_credentials(kind, monkeypatch):
    backend, _ = _backend("compat" if kind == "compat_form" else kind)
    detail = ("unsupported size; Authorization: Bearer " + KEY +
              " https://user:password@cdn.example.invalid/image.png?signature=SYNTHETIC_SIGNATURE#fragment")
    session = Session(lambda *_: Response(detail.encode(), 400))
    _wire(monkeypatch, backend, session)
    with pytest.raises(RuntimeError, match="unsupported size") as caught:
        await _invoke_request(kind, backend)
    assert KEY not in str(caught.value)
    assert "SYNTHETIC_SIGNATURE" not in str(caught.value)
    assert "password" not in str(caught.value)
    assert len(session.calls) == 1
    assert session.calls[0][2]["headers"]["Authorization"] == "Bearer " + KEY


async def test_retry_fixture_does_not_mask_http_error_with_missing_asyncio_timeout(request_case):
    case = request_case
    from test_provider_retry_logging import Response as RetryResponse
    case.session.responses = [RetryResponse(400, b"unsupported size")]
    with pytest.raises(RuntimeError, match="HTTP 400: unsupported size"):
        await case.invoke(retries=0)
    assert len(case.session.requests) == 1


@pytest.mark.parametrize("kind", ["compat", "compat_form", "chat", "full_url", "full_form"])
async def test_body_reader_error_after_2xx_stops_and_keeps_safe_cause(kind, monkeypatch, tmp_path):
    backend_kind = "compat" if kind == "compat_form" else "full_url" if kind == "full_form" else kind
    backend, _ = _backend(backend_kind, retries=2)
    cause = ValueError("正文读取失败 " + KEY + " https://signed.example.invalid/image?signature=SYNTHETIC_SIGNATURE")
    session = Session(lambda *_: Response(cause, 200))
    _wire(monkeypatch, backend, session)
    with pytest.raises(StopProviderChain) as caught:
        await _invoke_request(kind, backend, tmp_path)
    assert len(session.calls) == 1
    assert caught.value.__cause__ is cause
    assert "正文" in str(caught.value) or "响应" in str(caught.value)
    assert KEY not in str(caught.value)
    assert "SYNTHETIC_SIGNATURE" not in str(caught.value)


@pytest.mark.parametrize("kind", ["compat", "compat_form", "chat", "full_url", "full_form"])
async def test_body_reader_error_with_only_401_header_stops_without_creation_evidence(kind, monkeypatch, tmp_path):
    backend_kind = "compat" if kind == "compat_form" else "full_url" if kind == "full_form" else kind
    backend, _ = _backend(backend_kind, retries=2)
    cause = ValueError("错误正文损坏 " + KEY)
    session = Session(lambda *_: Response(cause, 401))
    _wire(monkeypatch, backend, session)
    # 只有状态头、没有完整API拒绝证据，不能按鉴权拒绝重发或换家。
    with pytest.raises(StopProviderChain, match="HTTP 401") as caught:
        await _invoke_request(kind, backend, tmp_path)
    assert caught.value.__cause__ is cause
    assert KEY not in str(caught.value)
    assert len(session.calls) == 1
    assert KEY in backend._key_cooldown_until


@pytest.mark.parametrize("kind", ["compat", "compat_form", "chat", "full_url", "full_form"])
@pytest.mark.parametrize("status", [302, 307, 308])
async def test_creation_posts_never_follow_redirects(kind, status, monkeypatch, tmp_path):
    backend_kind = "compat" if kind == "compat_form" else "full_url" if kind == "full_form" else kind
    backend, _ = _backend(backend_kind, retries=2)
    session = Session(lambda *_: Response(b"{}", status))
    _wire(monkeypatch, backend, session)
    with pytest.raises(StopProviderChain) as caught:
        await _invoke_request(kind, backend, tmp_path)
    assert len(session.calls) == 1
    assert session.calls[0][2].get("allow_redirects") is False
    assert session.calls[0][2]["headers"]["Authorization"] == "Bearer " + KEY
    assert caught.value.__cause__ is not None


@pytest.mark.parametrize("kind", ["compat", "compat_form", "chat", "full_url", "full_form"])
async def test_oversized_401_body_without_complete_rejection_evidence_stops(kind, monkeypatch, tmp_path):
    backend_kind = "compat" if kind == "compat_form" else "full_url" if kind == "full_form" else kind
    backend, _ = _backend(backend_kind, cap=MB, retries=2, keys=[KEY, "SYNTHETIC_SECOND_KEY"])
    session = Session(lambda *_: Response(b"x" * (9 * MB), 401))
    _wire(monkeypatch, backend, session)
    with pytest.raises(StopProviderChain, match="HTTP 401") as caught:
        await _invoke_request(kind, backend, tmp_path)
    assert len(session.calls) == 1
    assert caught.value.__cause__ is not None
    assert KEY in backend._key_cooldown_until
    assert session.responses[0].content.served <= 8 * MB + 64 * 1024


@pytest.mark.parametrize("image_count", [1, 10, 10 ** 100, float("inf"), float("-inf"), float("nan"), "bad", None, 0])
async def test_dynamic_image_json_budget_is_finite_and_bounded(image_count):
    from core.http import image_json_response_cap

    budget = image_json_response_cap(24 * MB, image_count)
    assert isinstance(budget, int)
    assert 8 * MB <= budget <= 33 * MB + 32 * MB * 9
    if image_count in (1, None, 0, "bad") or isinstance(image_count, float):
        assert budget == 33 * MB


@pytest.mark.parametrize("header", [
    "Cookie: sid=P04_COOKIE_SID; auth_session=P04_COOKIE_AUTH_CANARY",
    "cookie:\t sid=P04_COOKIE_SID; auth_session=P04_COOKIE_AUTH_CANARY",
    "SET-COOKIE: sid=P04_COOKIE_SID; Expires=Wed, 21 Oct 2030 07:28:00 GMT; auth_session=P04_COOKIE_AUTH_CANARY",
    'Cookie: "sid=P04_COOKIE_SID"; auth_session=P04_COOKIE_AUTH_CANARY',
    "upstream Cookie: sid=P04_COOKIE_SID; auth_session=P04_COOKIE_AUTH_CANARY",
    "Cookie=sid=P04_COOKIE_SID; auth_session=P04_COOKIE_AUTH_CANARY",
])
async def test_p04_sanitizer_removes_whole_cookie_value_without_losing_other_lines(header):
    from core.http import safe_error_detail

    body = "HTTP 503 upstream failure\r\n" + header + "\r\ncapacity temporarily exhausted"
    cleaned = safe_error_detail(body)
    assert "P04_COOKIE_SID" not in cleaned
    assert "P04_COOKIE_AUTH_CANARY" not in cleaned
    assert "HTTP 503 upstream failure" in cleaned
    assert "capacity temporarily exhausted" in cleaned
    assert "[已隐藏]" in cleaned


@pytest.mark.parametrize("password", [
    'P04_PASSWORD_START"P04_PASSWORD_TAIL_CANARY',
    'P04_PASSWORD_START\\"P04_PASSWORD_TAIL_CANARY',
    'P04_PASSWORD_START\\\\"P04_PASSWORD_TAIL_CANARY',
    'P04_PASSWORD_START\n"P04_PASSWORD_TAIL_CANARY',
    'P04_PASSWORD_START", reason=P04_PASSWORD_TAIL_CANARY',
    'P04_PASSWORD_START" , escaped \\"P04_PASSWORD_TAIL_CANARY',
])
@pytest.mark.parametrize("as_bytes", [False, True])
async def test_p04_sanitizer_handles_json_escaped_quote_and_preserves_adjacent_reason(password, as_bytes):
    from core.http import safe_error_detail

    body = json.dumps({"error": "password rejected", "password": password, "reason": "capacity temporarily exhausted"})
    # 先证明这是合法JSON和值的真实转义，不用畸形字符串替代协议反例。
    assert json.loads(body)["password"] == password
    cleaned = safe_error_detail(body.encode() if as_bytes else body)
    assert "P04_PASSWORD_START" not in cleaned
    assert "P04_PASSWORD_TAIL_CANARY" not in cleaned
    assert "password rejected" in cleaned
    assert "capacity temporarily exhausted" in cleaned
    assert "[已隐藏]" in cleaned


async def test_p04_sanitizer_quoted_fields_and_signed_url_still_preserve_safe_diagnosis():
    from core.http import safe_error_detail

    body = json.dumps({
        "error": "capacity temporarily exhausted",
        "password": "P04_QUOTED_PASSWORD",
        "cookie": "sid=P04_QUOTED_SID; auth_session=P04_QUOTED_AUTH",
        "endpoint": "https://fake-user:P04_URL_PASSWORD@review.example.invalid/job?key=P04_QUERY_CANARY#P04_FRAGMENT_CANARY",
    })
    cleaned = safe_error_detail(body)
    for secret in ("P04_QUOTED_PASSWORD", "P04_QUOTED_SID", "P04_QUOTED_AUTH", "P04_URL_PASSWORD", "P04_QUERY_CANARY", "P04_FRAGMENT_CANARY"):
        assert secret not in cleaned
    assert "capacity temporarily exhausted" in cleaned
    assert "review.example.invalid/job" in cleaned


async def test_p04_sanitizer_single_quoted_escaped_value_does_not_leave_tail():
    from core.http import safe_error_detail

    body = r"HTTP 401 password='P04_PASSWORD_START\'P04_PASSWORD_TAIL_CANARY'; reason=capacity temporarily exhausted"
    cleaned = safe_error_detail(body)
    assert "P04_PASSWORD_START" not in cleaned
    assert "P04_PASSWORD_TAIL_CANARY" not in cleaned
    assert "HTTP 401" in cleaned
    assert "capacity temporarily exhausted" in cleaned


@pytest.mark.parametrize("payload_kind", ["cookie", "json_password"])
@pytest.mark.parametrize("transport_error", [False, True])
async def test_p04_sanitizer_poll_body_and_exception_logs_keep_reason_without_tail(payload_kind, transport_error, caplog):
    clock, calls = Clock(), []
    if payload_kind == "cookie":
        body = "Cookie: sid=P04_COOKIE_SID; auth_session=P04_COOKIE_AUTH_CANARY\ncapacity temporarily exhausted"
        secrets = ("P04_COOKIE_SID", "P04_COOKIE_AUTH_CANARY")
    else:
        body = json.dumps({"error": "capacity temporarily exhausted", "password": 'P04_PASSWORD_START"P04_PASSWORD_TAIL_CANARY'})
        secrets = ("P04_PASSWORD_START", "P04_PASSWORD_TAIL_CANARY")
    failure = ConnectionError(body)

    async def fetch(url):
        calls.append(url)
        if transport_error:
            raise failure
        return 503, body.encode()

    # 允许首次失败进入warning；第二次终止，才能同时核验日志和最终错误。
    logger = logging.getLogger("provider.p04-sanitizer-regression")
    with caplog.at_level(logging.WARNING, logger=logger.name):
        with pytest.raises(RuntimeError) as caught:
            await async_task.await_task(
                fetch=fetch, spec=async_task.TaskSpec(interval=1, timeout=30, max_poll_errors=1),
                task_id="fixture", poll_url="https://synthetic.example.invalid/poll",
                sleep=clock.sleep, clock=clock, logger=logger,
            )
    visible = str(caught.value) + " " + " ".join(item.getMessage() for item in caplog.records)
    assert len(calls) == 2
    for secret in secrets:
        assert secret not in visible
    assert "capacity temporarily exhausted" in visible
    assert caplog.records
    assert caught.value.__cause__ is not None
    if transport_error:
        # 安全诊断不能通过改写原异常造绿，传输错误仍保留原cause身份。
        assert caught.value.__cause__ is failure
    else:
        assert "HTTP 503" in str(caught.value)


@pytest.mark.parametrize("as_bytes", [False, True])
async def test_p04_sanitizer_cookie_text_in_quoted_password_preserves_later_reason(as_bytes):
    from core.http import safe_error_detail

    password = "Cookie: sid=P04_COMBO_SID; auth_session=P04_COMBO_AUTH"
    body = json.dumps({"password": password, "reason": "capacity temporarily exhausted"})
    # Cookie文本在合法JSON凭据值内，不是独立头，后续诊断不能被整行吞掉。
    assert json.loads(body)["password"] == password
    cleaned = safe_error_detail(body.encode() if as_bytes else body)
    assert "P04_COMBO_SID" not in cleaned
    assert "P04_COMBO_AUTH" not in cleaned
    assert "capacity temporarily exhausted" in cleaned
    assert "[已隐藏]" in cleaned


@pytest.mark.parametrize("as_bytes", [False, True], ids=["str", "bytes"])
@pytest.mark.parametrize("key,body,forbidden", [
    pytest.param(
        "http",
        "HTTP 503 upstream error\nendpoint=https://P04_ORDER_URL_USER:P04_ORDER_URL_PASSWORD@guard.example.invalid/poll?sig=P04_ORDER_QUERY#P04_ORDER_FRAGMENT\ncapacity temporarily exhausted",
        ("P04_ORDER_URL_USER", "P04_ORDER_URL_PASSWORD", "P04_ORDER_QUERY", "P04_ORDER_FRAGMENT"),
        id="url-http",
    ),
    pytest.param(
        "https",
        "HTTP 503 upstream error\nendpoint=https://P04_ORDER_URL_USER:P04_ORDER_URL_PASSWORD@guard.example.invalid/poll?sig=P04_ORDER_QUERY#P04_ORDER_FRAGMENT\ncapacity temporarily exhausted",
        ("P04_ORDER_URL_USER", "P04_ORDER_URL_PASSWORD", "P04_ORDER_QUERY", "P04_ORDER_FRAGMENT"),
        id="url-https",
    ),
    pytest.param(
        "Bearer", "HTTP 503\nBearer P04_ORDER_BEARER_TOKEN\ncapacity temporarily exhausted",
        ("P04_ORDER_BEARER_TOKEN",), id="auth-bearer",
    ),
    pytest.param(
        "Basic", "HTTP 503\nBasic P04_ORDER_BASIC_TOKEN\ncapacity temporarily exhausted",
        ("P04_ORDER_BASIC_TOKEN",), id="auth-basic",
    ),
    pytest.param(
        "Cookie", "HTTP 503\nCookie: sid=P04_ORDER_SID; auth_session=P04_ORDER_AUTH_SESSION\ncapacity temporarily exhausted",
        ("P04_ORDER_SID", "P04_ORDER_AUTH_SESSION"), id="cookie-field",
    ),
    pytest.param(
        "password", "HTTP 503\n" + json.dumps({
            "password": 'P04_ORDER_PASSWORD_START"P04_ORDER_PASSWORD_TAIL',
            "reason": "capacity temporarily exhausted",
        }),
        ("P04_ORDER_PASSWORD_START", "P04_ORDER_PASSWORD_TAIL"), id="password-field",
    ),
])
async def test_p04_known_secrets_do_not_disable_structural_redaction_after_repeat(key, body, forbidden, as_bytes):
    from core.http import safe_error_detail

    raw = body + "\nconfigured key=" + key
    # 这些是合法短Key；显式Key清洗不能破坏尚未识别的URL/鉴权/字段结构。
    cleaned = safe_error_detail(raw.encode() if as_bytes else raw, secrets=(key,), limit=2000)
    repeated = safe_error_detail(cleaned.encode() if as_bytes else cleaned, secrets=(key,), limit=2000)
    for visible in (cleaned, repeated):
        assert key not in visible
        for secret in forbidden:
            assert secret not in visible
        assert "HTTP 503" in visible
        assert "capacity temporarily exhausted" in visible
        assert "[已隐藏]" in visible
    assert repeated == cleaned


@pytest.mark.parametrize("as_bytes", [False, True], ids=["str", "bytes"])
async def test_p04_known_secrets_long_key_all_structures_and_repeat_keep_safe_reason(as_bytes):
    from core.http import safe_error_detail

    key = "P04_ORDER_LONG_CONFIGURED_KEY"
    body = (
        "HTTP 503 upstream error\n"
        "endpoint=https://P04_ORDER_URL_USER:P04_ORDER_URL_PASSWORD@guard.example.invalid/poll?sig=P04_ORDER_QUERY#P04_ORDER_FRAGMENT\n"
        "Bearer P04_ORDER_BEARER_TOKEN\nBasic P04_ORDER_BASIC_TOKEN\n"
        "Cookie: sid=P04_ORDER_SID; auth_session=P04_ORDER_AUTH_SESSION\n"
        + json.dumps({"password": 'P04_ORDER_PASSWORD_START"P04_ORDER_PASSWORD_TAIL'})
        + "\nconfigured key=" + key + "\ncapacity temporarily exhausted"
    )
    cleaned = safe_error_detail(body.encode() if as_bytes else body, secrets=(key,), limit=2000)
    repeated = safe_error_detail(cleaned.encode() if as_bytes else cleaned, secrets=(key,), limit=2000)
    forbidden = (
        key, "P04_ORDER_URL_USER", "P04_ORDER_URL_PASSWORD", "P04_ORDER_QUERY", "P04_ORDER_FRAGMENT",
        "P04_ORDER_BEARER_TOKEN", "P04_ORDER_BASIC_TOKEN", "P04_ORDER_SID", "P04_ORDER_AUTH_SESSION",
        "P04_ORDER_PASSWORD_START", "P04_ORDER_PASSWORD_TAIL",
    )
    for visible in (cleaned, repeated):
        assert "HTTP 503 upstream error" in visible
        assert "https://guard.example.invalid/poll" in visible
        assert "capacity temporarily exhausted" in visible
        for secret in forbidden:
            assert secret not in visible
    # 一次/二次均须无秘密且保安全原因；诊断摘要不承诺标点字节不变。

