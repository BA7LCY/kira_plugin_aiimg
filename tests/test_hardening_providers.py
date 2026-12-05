'''服务商域加固回归：PRV-R1-005/006/007/008/009。

每条用例验证的是修复后的行为，而不是把当前实现抄一遍：

- 005 响应按预算增量读取，累计到上限立即停止，不先整包缓存再拒绝；
- 006 multipart 请求不再声明 application/json，Content-Type 交给 aiohttp；
- 007 多图编辑只发送能携带全部参考图的 JSON 形状，不静默丢图；
- 008 Retry-After 拒绝非有限值，超大值不再睡穿总截止时间；
- 009 诊断信息里的地址经过清洗，不落签名查询串与账号口令。

全部用例离线执行：不发真实请求，不读运行时凭据。
后端类名按后缀在模块里查找，不在此处硬写。
'''

from __future__ import annotations

import asyncio
import base64
import json
import time

import aiohttp
import pytest

from core.http import _read_capped, _safe_url, image_json_response_cap
from core.providers import agnes_video, openai_compat, openai_full_url
from core.providers.agnes_video import AgnesVideoError, AgnesVideoService
from core.providers.base import ProviderSettings, StopProviderChain


PNG_1PX = base64.b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='
)


def _cls(module, suffix: str):
    '''按后缀取后端类：避免手抄被遮蔽的标识符。'''
    for name in dir(module):
        candidate = getattr(module, name)
        if name.endswith(suffix) and isinstance(candidate, type):
            return candidate
    raise AssertionError(f'模块 {module.__name__} 里找不到以 {suffix} 结尾的类')


# -- 通用替身 ---------------------------------------------------------------


class _Body:
    '''响应正文替身：既能按块吐，也能一次性读，并记录真正吐出的字节数。'''

    def __init__(self, chunk: bytes, chunks: int = 1) -> None:
        self._chunk = chunk
        self._left = chunks
        self.served = 0

    async def iter_chunked(self, _size: int):
        while self._left > 0:
            self._left -= 1
            self.served += len(self._chunk)
            yield self._chunk

    async def read(self, _size: int = -1) -> bytes:
        if self._left <= 0:
            return b''
        self._left -= 1
        self.served += len(self._chunk)
        return self._chunk


class _Response:
    '''够 _read_capped 与后端读取用的响应替身。'''

    def __init__(self, status: int = 200, headers: dict | None = None, body: _Body | None = None):
        self.status = status
        self.headers = dict(headers or {})
        self.content = body if body is not None else _Body(b'')


class _CM:
    def __init__(self, value):
        self._value = value

    async def __aenter__(self):
        return self._value

    async def __aexit__(self, *exc) -> bool:
        return False


class _Session:
    '''记录请求参数的会话替身。'''

    def __init__(self, response: _Response) -> None:
        self._response = response
        self.calls: list[dict] = []

    def post(self, url, **kwargs):
        self.calls.append({'method': 'POST', 'url': url, **kwargs})
        return _CM(self._response)

    def request(self, method, url, **kwargs):
        self.calls.append({'method': method, 'url': url, **kwargs})
        return _CM(self._response)

    def get(self, url, **kwargs):
        self.calls.append({'method': 'GET', 'url': url, **kwargs})
        return _CM(self._response)


def _settings(template: str, base_url: str, **overrides) -> ProviderSettings:
    values = dict(
        id='mock',
        template_key=template,
        base_url=base_url,
        api_keys=['sk-test'],
        model='z-image-turbo',
        timeout=120,
    )
    values.update(overrides)
    return ProviderSettings(**values)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    '''DNS 预检与对端复核另有 test_net_policy / test_provider_peer_guard 覆盖。'''

    async def allowed(*args, **kwargs) -> None:
        return None

    for module in (agnes_video, openai_compat, openai_full_url):
        for name in ('ensure_url_allowed', 'ensure_peer_allowed'):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, allowed)


# -- PRV-R1-005：响应按预算增量读取 ------------------------------------------


def test_read_capped_stops_at_the_budget():
    '''累计到上限立即停止，读到的字节不超过上限加一个数据块。'''
    chunk = b'x' * (1024 * 1024)
    body = _Body(chunk, 64)

    async def scenario():
        return await _read_capped(_Response(body=body), 4 * 1024 * 1024)

    data, oversized = asyncio.run(scenario())
    assert oversized is True
    assert len(data) == 4 * 1024 * 1024
    assert body.served <= 4 * 1024 * 1024 + len(chunk)
    assert body.served < 64 * 1024 * 1024


def test_compat_json_response_aborts_instead_of_buffering():
    '''图片接口 JSON 响应超预算时立即中止，不整包缓存。'''
    body = _Body(b'y' * (1024 * 1024), 64)
    backend = _cls(openai_compat, 'CompatBackend')(
        _settings('openai_images', 'https://api.example.com/v1')
    )
    session = _Session(_Response(body=body))

    async def session_get():
        return session

    backend._session_get = session_get

    async def scenario():
        return await backend._post_json('https://api.example.com/v1/images', 'sk-test', {'prompt': 'x'})

    budget = image_json_response_cap(backend._image_cap())
    with pytest.raises(StopProviderChain, match='已中止读取'):
        asyncio.run(scenario())
    assert body.served <= budget + 1024 * 1024
    assert body.served < 64 * 1024 * 1024


def test_full_url_image_response_uses_the_image_budget():
    '''完整地址接口按响应类别选预算：图片走图片上限，不硬套 JSON 预算。'''
    body = _Body(b'z' * (1024 * 1024), 8)
    response = _Response(headers={'Content-Type': 'image/png'}, body=body)
    backend = _cls(openai_full_url, 'FullURLBackend')(
        _settings(
            'openai_full_url_images',
            'https://gateway.example.test/v1',
            full_generate_url='https://gateway.example.test/gen',
        ),
        image_max_bytes=2 * 1024 * 1024,
    )
    session = _Session(response)

    async def session_get():
        return session

    backend._session_get = session_get

    async def scenario():
        return await backend._post_json('https://gateway.example.test/gen', {'prompt': 'x'})

    with pytest.raises(StopProviderChain, match='2 MB'):
        asyncio.run(scenario())
    assert body.served <= 3 * 1024 * 1024


def test_agnes_response_aborts_instead_of_buffering(tmp_path):
    '''Agnes 响应超预算时立即中止读取，不再整包读完后才判长度。'''
    body = _Body(b'a' * (1024 * 1024), 8)
    service = AgnesVideoService(
        _settings('agnes_video', 'https://agnes.example.test/v1'), tmp_path
    )
    service.interval = 0
    session = _Session(_Response(body=body))

    async def session_get():
        return session

    service._session_get = session_get

    async def scenario():
        return await service._request(
            'POST',
            'https://agnes.example.test/v1/videos',
            deadline=time.monotonic() + 30,
            payload={'prompt': 'x'},
        )

    with pytest.raises(AgnesVideoError, match='响应过大'):
        asyncio.run(scenario())
    assert body.served <= 3 * 1024 * 1024


# -- PRV-R1-006：multipart 不再声明 application/json -------------------------


def test_form_headers_leave_content_type_to_aiohttp():
    '''表单请求只带认证头；JSON 请求头保持不变。'''
    backend = _cls(openai_full_url, 'FullURLBackend')(
        _settings('openai_full_url_images', 'https://gateway.example.test/v1')
    )
    assert backend._headers('sk-test')['Content-Type'] == 'application/json'
    form_headers = backend._form_headers('sk-test')
    assert 'Content-Type' not in form_headers
    assert form_headers['Authorization'] == 'Bearer sk-test'


def test_edit_multipart_sends_no_json_content_type(tmp_path):
    '''编辑回退到 multipart 时，请求头不得声明 application/json。'''
    image = tmp_path / 'in.png'
    image.write_bytes(PNG_1PX)
    response = _Response(
        headers={'Content-Type': 'image/png'},
        body=_Body(PNG_1PX, 1),
    )
    backend = _cls(openai_full_url, 'FullURLBackend')(
        _settings(
            'openai_full_url_images',
            'https://gateway.example.test/v1',
            full_edit_url='https://gateway.example.test/edit',
        )
    )
    session = _Session(response)

    async def session_get():
        return session

    backend._session_get = session_get

    async def scenario():
        return await backend._edit_multipart(
            'https://gateway.example.test/edit',
            {'prompt': '改一下'},
            [image],
            'z-image-turbo',
            '512x512',
        )

    results = asyncio.run(scenario())
    assert len(results) == 1
    assert len(session.calls) == 1
    headers = session.calls[0]['headers']
    assert 'Content-Type' not in headers
    assert isinstance(session.calls[0]['data'], aiohttp.FormData)


# -- PRV-R1-007：多图编辑不静默丢图 -----------------------------------------


def _edit_backend():
    return _cls(openai_full_url, 'FullURLBackend')(
        _settings(
            'openai_full_url_images',
            'https://gateway.example.test/v1',
            full_edit_url='https://gateway.example.test/edit',
        )
    )


def test_multi_image_edit_only_tries_shapes_that_carry_every_image(tmp_path):
    '''两张参考图时，只尝试能装下两张的 JSON 形状。'''
    first = tmp_path / 'a.png'
    second = tmp_path / 'b.png'
    first.write_bytes(PNG_1PX)
    second.write_bytes(PNG_1PX)
    backend = _edit_backend()
    trials: list[dict] = []

    async def accept(_url, payload):
        trials.append(payload)
        return PNG_1PX

    backend._post_json = accept

    async def scenario():
        return await backend.edit('合成一张', [first, second], size_hint='512x512')

    results = asyncio.run(scenario())
    assert len(results) == 1
    assert len(trials) == 1
    payload = trials[0]
    assert 'image' not in payload
    assert 'image_url' not in payload
    assert len(payload['images']) == 2


def test_single_image_edit_still_uses_the_simple_shape(tmp_path):
    '''单图编辑保持原协议：仍先尝试单图字段。'''
    only = tmp_path / 'a.png'
    only.write_bytes(PNG_1PX)
    backend = _edit_backend()
    trials: list[dict] = []

    async def accept(_url, payload):
        trials.append(payload)
        return PNG_1PX

    backend._post_json = accept

    async def scenario():
        return await backend.edit('改一下', [only], size_hint='512x512')

    asyncio.run(scenario())
    assert len(trials) == 1
    assert isinstance(trials[0]['image'], str)


# -- PRV-R1-008：Retry-After 不得睡穿截止时间 --------------------------------


@pytest.mark.parametrize('raw', ['inf', '-inf', 'nan', '1e309', '0', '-5', ''])
def test_retry_after_rejects_unusable_values(raw):
    '''非有限值与非正值一律当作没有 Retry-After。'''
    assert agnes_video._retry_after_seconds(raw) is None


def test_retry_after_keeps_a_normal_value():
    assert agnes_video._retry_after_seconds('3') == 3.0
    assert agnes_video._retry_after_seconds(' 7.5 ') == 7.5


def test_huge_retry_after_does_not_sleep_past_the_deadline(tmp_path, monkeypatch):
    '''Retry-After 远大于剩余预算时立即报错，不进入睡眠等待。'''
    # Agnes 只接受自己的视频模型名；用通用图片模型名会在更早的校验阶段就失败，
    # 那样这条用例根本走不到重试分支，等于没测。
    service = AgnesVideoService(
        _settings(
            'agnes_video',
            'https://agnes.example.test/v1',
            model='agnes-video-2.5-flash',
        ),
        tmp_path,
    )
    service.interval = 0
    service.timeout = 120
    calls: list[str] = []
    sleeps: list[float] = []

    async def fake_request(method, url, *, deadline, payload=None):
        calls.append(method)
        return 429, {'error': 'slow down'}, {'Retry-After': '86400'}

    async def fake_sleep(delay):
        # 一旦真的睡下去，旧行为会睡 86400 秒；这里直接判定为失败。
        sleeps.append(float(delay))
        if float(delay) > 60:
            raise AssertionError(f'不该睡这么久：{delay} 秒')

    service._request = fake_request
    monkeypatch.setattr(agnes_video.asyncio, 'sleep', fake_sleep)

    async def scenario():
        return await service.generate_video('一只猫')

    with pytest.raises(AgnesVideoError) as exc:
        asyncio.run(scenario())
    assert exc.value.stop_provider_chain is True
    # 一次都不该睡，也不该重发创建请求。
    assert sleeps == []
    assert calls == ['POST']

# -- PRV-R1-009：诊断信息清洗地址 -------------------------------------------


def test_safe_url_drops_query_userinfo_and_fragment():
    '''签名查询串、账号口令与片段都不进日志。'''
    sanitized = _safe_url(
        'https://user:pass@poll.example.test/job?signature=SYNTHETIC_Q#frag'
    )
    assert sanitized == 'https://poll.example.test/job?…'
    assert 'SYNTHETIC_Q' not in sanitized
    assert 'user' not in sanitized and 'pass' not in sanitized
    assert 'frag' not in sanitized


def test_safe_url_keeps_a_plain_url():
    assert _safe_url('https://poll.example.test/job') == 'https://poll.example.test/job'


def test_compat_poll_warning_uses_the_sanitized_url(monkeypatch, caplog):
    '''跨源轮询的告警里不出现签名查询串。'''
    backend = _cls(openai_compat, 'CompatBackend')(
        _settings('openai_images', 'https://api.example.com/v1')
    )
    poll_url = 'https://poll.example.test/job?signature=SYNTHETIC_Q'
    payload = json.dumps({'data': [{'b64_json': base64.b64encode(PNG_1PX).decode('ascii')}]})
    session = _Session(_Response(body=_Body(payload.encode('utf-8'), 1)))

    async def session_get():
        return session

    async def fake_await_task(fetch, **kwargs):
        _status, body = await fetch(kwargs['poll_url'])
        return json.loads(body)['data'][0]

    async def fake_extract(*_args, **_kwargs):
        # 这条用例只验证告警里的地址被清洗，图片解析另有用例覆盖。
        return [object()]

    backend._session_get = session_get
    backend._task_id = lambda *_args, **_kwargs: 'task-1'
    backend._poll_url = lambda *_args, **_kwargs: poll_url
    backend._extract_images = fake_extract
    monkeypatch.setattr(openai_compat, 'await_task', fake_await_task)

    async def scenario():
        return await backend._await_task({'data': {'task_id': 'task-1'}}, 'sk-test', 'm', '512x512')

    with caplog.at_level('WARNING'):
        asyncio.run(scenario())
    messages = '\n'.join(record.getMessage() for record in caplog.records)
    assert '?…' in messages
    assert 'SYNTHETIC_Q' not in messages


def test_agnes_timeout_message_uses_the_sanitized_endpoint(tmp_path):
    '''Agnes 等待超时的提示里，轮询地址不带查询串。'''
    service = AgnesVideoService(
        _settings('agnes_video', 'https://agnes.example.test/v1'), tmp_path
    )
    service.interval = 0
    service.poll_interval = 0.001

    async def fake_request(_method, _url, *, deadline, payload=None):
        # 远端把本连接的密钥回显在错误里，诊断信息必须抹掉它。
        return 500, {'error': 'key sk-test rejected'}, {}

    service._request = fake_request
    signed = 'https://agnes.example.test/v1/status?video_id=v1&model_name=m&signature=SYNTHETIC_Q'
    service._build_poll_endpoints = lambda *_args, **_kwargs: [signed]

    async def scenario():
        return await service._poll('v1', '', 'm', time.monotonic() + 0.02)

    with pytest.raises(AgnesVideoError) as exc:
        asyncio.run(scenario())
    message = str(exc.value)
    assert '最后轮询接口=' in message
    # 签名查询串整段被替换成省略号，模型名与视频 ID 不随诊断外泄。
    assert '?…' in message
    assert 'SYNTHETIC_Q' not in message
    assert 'model_name=' not in message
    assert 'sk-test' not in message
