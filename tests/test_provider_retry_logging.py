"""服务商重试编号与安全诊断日志的回归测试。"""

import logging
from types import SimpleNamespace

import aiohttp
import pytest

from core import http
from core.providers import openai_chat, openai_compat, openai_full_url
from core.providers.base import ProviderSettings, StopProviderChain


class Response:
    def __init__(self, status=200, body=b"{}", headers=None):
        self.status = status
        self.body = body
        self.headers = headers or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def read(self):
        return self.body


class Session:
    def __init__(self):
        self.responses = []
        self.requests = []

    def post(self, url, **kwargs):
        self.requests.append((url, kwargs))
        item = self.responses.pop(0)
        # 排队里放异常就等于传输层直接炸了（连接被重置、握手失败等）。
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture(params=["chat", "compat_json", "compat_form", "full_url"])
def request_case(request, monkeypatch):
    settings = ProviderSettings(
        id="regression", base_url="https://example.test/v1", api_keys=["key-secret"],
        model="image-model", max_retries=3,
    )
    kind = request.param
    if kind == "chat":
        module = openai_chat
        backend = module.OpenAIChatImageBackend(settings)
    elif kind == "full_url":
        module = openai_full_url
        backend = module.OpenAIFullURLBackend(settings)
    else:
        module = openai_compat
        backend = module.OpenAICompatBackend(settings)
    session = Session()
    delays = []
    attempts = []

    async def session_get():
        return session

    async def sleep(delay):
        delays.append(delay)

    def backoff(attempt):
        attempts.append(attempt)
        return http.backoff_delay(attempt)

    monkeypatch.setattr(backend, "_session_get", session_get)
    monkeypatch.setattr(module, "backoff_delay", backoff)
    monkeypatch.setattr(http.random, "random", lambda: 0.5)
    if module is openai_compat:
        monkeypatch.setattr(module, "asyncio_sleep", sleep)
    else:
        # 只替换模块内的sleep，保留真实异常类型与其他asyncio API。
        monkeypatch.setattr(module, "asyncio", SimpleNamespace(**{**vars(module.asyncio), "sleep": sleep}))

    def set_keys(keys):
        # 仅变更本用例的合成密钥；cached字段与settings视图必须同步。
        backend.settings.api_keys = list(keys)
        if kind != "full_url":
            backend.api_keys = list(keys)
        backend._key_index = 0
        backend._key_cooldown_until.clear()

    async def invoke(retries=3, url="https://example.test/v1/images"):
        backend.max_retries = retries
        if kind == "chat":
            monkeypatch.setattr(backend, "_chat_completions_url", lambda: url)
            return await backend._post_chat(
                key="key-secret", model="image-model", messages=[],
                extra_body={}, stream=False,
            )
        if kind == "full_url":
            return await backend._post_json(url, {})
        if kind == "compat_form":
            return await backend._post_form(
                url, "key-secret", {"prompt": "test"},
                [("image", "input.png", b"image-bytes", "image/png")], retries=retries,
            )
        return await backend._post_json(url, "key-secret", {}, retries=retries)

    return SimpleNamespace(
        session=session, delays=delays, attempts=attempts, invoke=invoke,
        logger=module.logger, backend=backend, set_keys=set_keys,
    )


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
async def test_unknown_creation_status_stops_without_backoff(request_case, status):
    case = request_case
    case.session.responses = [Response(status) for _ in range(3)] + [Response()]

    with pytest.raises(StopProviderChain, match=f"HTTP {status}") as caught:
        await case.invoke()

    assert case.attempts == []
    assert case.delays == []
    assert len(case.session.requests) == 1
    assert caught.value.__cause__ is not None
    if status == 429:
        assert "key-secret" in case.backend._key_cooldown_until


@pytest.mark.parametrize("status", [401, 403])
async def test_distinct_key_retries_keep_zero_based_backoff_index(request_case, status):
    case = request_case
    keys = ["key-secret", "key-two", "key-three", "key-four"]
    case.set_keys(keys)
    case.session.responses = [Response(status) for _ in range(3)] + [Response()]

    await case.invoke()

    assert case.attempts == [0, 1, 2]
    assert case.delays == [0.5, 1.0, 2.0]
    assert len(case.session.requests) == 4
    assert [item[1]["headers"]["Authorization"] for item in case.session.requests] == ["Bearer " + key for key in keys]
    assert set(keys[:-1]) <= case.backend._key_cooldown_until.keys()


@pytest.mark.parametrize("retry_after, expected", [("0", 0.0), ("7.5", 7.5)])
async def test_retry_after_overrides_backoff_without_resetting_index(request_case, retry_after, expected):
    case = request_case
    case.set_keys(["key-secret", "key-two", "key-three"])
    case.session.responses = [
        Response(401, headers={"Retry-After": retry_after}),
        Response(401), Response(),
    ]

    await case.invoke()

    assert case.attempts == [1]
    assert case.delays == [expected, 1.0]
    assert len(case.session.requests) == 3
    assert len({item[1]["headers"]["Authorization"] for item in case.session.requests}) == 3


async def test_invalid_retry_after_falls_back_to_exponential_delay(request_case):
    case = request_case
    case.set_keys(["key-secret", "key-two"])
    case.session.responses = [
        Response(401, headers={"Retry-After": "not-a-number"}), Response(),
    ]

    await case.invoke()

    assert case.attempts == [0]
    assert case.delays == [0.5]
    assert len(case.session.requests) == 2
    assert case.session.requests[0][1]["headers"]["Authorization"] != case.session.requests[1][1]["headers"]["Authorization"]


@pytest.mark.parametrize("retries", [0, 2])
async def test_exhausted_budget_does_not_add_a_sleep(request_case, retries):
    case = request_case
    case.set_keys(["key-secret", "key-two", "key-three", "key-four"])
    case.session.responses = [Response(401, b"invalid credential") for _ in range(retries + 1)]

    with pytest.raises(RuntimeError, match="HTTP 401: invalid credential") as caught:
        await case.invoke(retries=retries)

    assert not isinstance(caught.value, StopProviderChain)
    assert case.attempts == list(range(retries))
    assert len(case.delays) == retries
    assert len(case.session.requests) == retries + 1
    assert len({item[1]["headers"]["Authorization"] for item in case.session.requests}) == retries + 1


async def test_nonretryable_errors_keep_original_detail_without_sleep(request_case):
    case = request_case
    case.session.responses = [Response(400, b"unsupported size")]

    with pytest.raises(RuntimeError, match="HTTP 400: unsupported size"):
        await case.invoke()

    assert case.attempts == []
    assert case.delays == []
    assert len(case.session.requests) == 1


async def test_retry_and_final_logs_do_not_expose_endpoint_or_response_secrets(request_case, caplog):
    case = request_case
    url = "https://user-secret:password-secret@example.test/path-secret?sig=query-secret#fragment-secret"
    detail = b"Authorization: Bearer key-secret https://cdn.test/image.png?sig=body-secret"
    case.session.responses = [Response(503, detail), Response(503, detail)]

    with caplog.at_level(logging.WARNING, logger=case.logger.name):
        with pytest.raises(StopProviderChain, match="HTTP 503") as caught:
            await case.invoke(retries=1, url=url)

    messages = [logging.Formatter().format(record) for record in caplog.records if record.name == case.logger.name]
    assert len(messages) == 1
    assert "secret" not in str(caught.value)
    assert caught.value.__cause__ is not None
    for message in messages:
        assert "503" in message
        assert "secret" not in message
        assert "example.test" not in message
        assert "cdn.test" not in message
    assert "1/1" not in messages[0]
    assert case.delays == []
    assert len(case.session.requests) == 1
    # 脱敏只影响日志：传输层仍收到原始接口地址与密钥。
    assert case.session.requests[0][0] == url
    assert case.session.requests[0][1]["headers"]["Authorization"] == "Bearer key-secret"

URL = "https://example.test/v1/images"


def _rotate_backend(monkeypatch, keys, *, retries=2):
    """两把及以上密钥的 compat 后端，传输层由本地 Session 假扮。"""
    settings = ProviderSettings(
        id="rotate",
        base_url="https://example.test/v1",
        api_keys=list(keys),
        model="image-model",
        max_retries=retries,
        key_cooldown_seconds=300,
    )
    backend = openai_compat.OpenAICompatBackend(settings)
    session = Session()
    delays = []

    async def session_get():
        return session

    async def sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(backend, "_session_get", session_get)
    monkeypatch.setattr(openai_compat, "asyncio_sleep", sleep)
    monkeypatch.setattr(openai_compat, "backoff_delay", lambda attempt: 0.5)
    return backend, session, delays


def _auth(session, index):
    return session.requests[index][1]["headers"]["Authorization"]


async def test_network_error_stops_without_rotating_to_next_key(monkeypatch):
    """传输中断没有未创建证据，不能轮Key或重POST。"""
    backend, session, delays = _rotate_backend(monkeypatch, ["key-one", "key-two"])
    cause = aiohttp.ClientConnectionError("boom")
    session.responses = [cause, Response()]

    with pytest.raises(StopProviderChain) as caught:
        await backend._post_json(URL, "key-one", {}, retries=2)

    assert caught.value.__cause__ is cause
    assert _auth(session, 0) == "Bearer key-one"
    assert len(session.requests) == 1
    assert delays == []
    assert backend._key_index == 0


async def test_rate_limited_key_is_parked_without_a_creation_retry(monkeypatch):
    backend, session, delays = _rotate_backend(monkeypatch, ["key-one", "key-two"])
    session.responses = [
        Response(429, b"slow down", headers={"Retry-After": "3"}),
        Response(),
    ]

    with pytest.raises(StopProviderChain, match="HTTP 429") as caught:
        await backend._post_json(URL, "key-one", {}, retries=2)

    assert caught.value.__cause__ is not None
    assert delays == []
    assert len(session.requests) == 1
    assert _auth(session, 0) == "Bearer key-one"
    assert "key-one" in backend._key_cooldown_until
    assert backend._key_index == 0


async def test_single_key_pool_does_not_repeat_an_unknown_request(monkeypatch):
    backend, session, delays = _rotate_backend(monkeypatch, ["only-key"])
    cause = aiohttp.ClientConnectionError("boom")
    session.responses = [cause, Response()]

    with pytest.raises(StopProviderChain) as caught:
        await backend._post_json(URL, "only-key", {}, retries=1)

    assert caught.value.__cause__ is cause
    assert [_auth(session, 0)] == ["Bearer only-key"]
    assert len(session.requests) == 1
    assert delays == []


async def test_network_error_without_retry_budget_preserves_original_cause(monkeypatch):
    backend, session, delays = _rotate_backend(monkeypatch, ["key-one", "key-two"])
    cause = aiohttp.ClientConnectionError("boom")
    session.responses = [cause]

    with pytest.raises(StopProviderChain) as caught:
        await backend._post_json(URL, "key-one", {}, retries=0)

    assert caught.value.__cause__ is cause
    assert delays == []
    assert len(session.requests) == 1


async def test_form_upload_network_error_stops_without_key_rotation(monkeypatch):
    backend, session, delays = _rotate_backend(monkeypatch, ["key-one", "key-two"])
    cause = aiohttp.ClientConnectionError("boom")
    session.responses = [cause, Response()]

    with pytest.raises(StopProviderChain) as caught:
        await backend._post_form(
            URL,
            "key-one",
            {"prompt": "test"},
            [("image", "input.png", b"image-bytes", "image/png")],
            retries=2,
        )

    assert caught.value.__cause__ is cause
    assert _auth(session, 0) == "Bearer key-one"
    assert len(session.requests) == 1
    assert delays == []
    assert backend._key_index == 0
