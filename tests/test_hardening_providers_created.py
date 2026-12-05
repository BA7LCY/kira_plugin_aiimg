"""以main源码真实链验证受理停链边界，独立统计首家POST和下一家调用。"""

from __future__ import annotations

import importlib

import pytest

from test_audit_fix_providers import (
    MB, Response, Session, _backend, _forbidden, _image_json, _png, _wire,
    no_real_network,  # noqa: F401
)
from test_plugin_lifecycle import plugin_module  # noqa: F401
from test_resilience import _prepare, _record

pytestmark = pytest.mark.asyncio


class NextProvider:
    supports_edit = True

    def __init__(self, host, *, succeed=False):
        self.calls = 0
        self.host = host
        self.succeed = succeed

    async def generate(self, *args, **kwargs):
        self.calls += 1
        if not self.succeed:
            raise self.host.StopProviderChain("NEXT-PROVIDER-SHOULD-NOT-BE-CALLED")
        package = self.host.StopProviderChain.__module__.rsplit(".", 1)[0]
        result_type = importlib.import_module(package + ".base").ImageResult
        return [result_type(data=_png(), mime="image/png", ext="png", size="32x32", model="second-model")]

    async def edit(self, *args, **kwargs):
        return await self.generate(*args, **kwargs)


def _chain(host, tmp_path, backend, settings, *, succeed=False):
    second = NextProvider(host, succeed=succeed)
    plugin = _prepare(
        host, tmp_path, {"first": backend, "second": second}, threshold=99,
        settings={"first": settings, "second": type(settings)(id="second")},
    )
    return plugin, second


async def _run(plugin, operation, tmp_path, *, params=None):
    record = _record(["first", "second"])
    record.extra["image_params"] = dict(params or {})
    if operation == "edit":
        path = tmp_path / "source-reference.png"
        path.write_bytes(_png())
        return await plugin._run_image_chain(record, kind="edit", images=[path])
    return await plugin._run_image_chain(record, kind="generate")


@pytest.mark.parametrize("case", [
    "compat-malformed-json", "compat-oversized-json", "chat-malformed-json",
    "chat-oversized-json", "full_url-invalid-image", "full_url-oversized-image",
    "compat-body-reader", "chat-body-reader", "full_url-body-reader",
])
@pytest.mark.parametrize("operation", ["generate", "edit"])
async def test_accepted_response_error_falls_back_to_next_provider(case, operation, plugin_module, tmp_path, monkeypatch):
    kind = "compat" if case.startswith("compat") else "chat" if case.startswith("chat") else "full_url"
    backend, settings = _backend(kind, cap=MB, host=plugin_module)
    ctype = "image/png" if case.startswith("full_url") else "application/json"
    body = b"not-a-json" if "malformed" in case else b"x" * (9 * MB)
    if case == "full_url-invalid-image":
        body = b"not-a-valid-png"
    elif case == "full_url-oversized-image":
        body = _png(2 * MB)
    if case.endswith("body-reader"):
        body = ValueError("服务商2xx正文读取失败")
    session = Session(lambda *_: Response(body, ctype=ctype))
    _wire(monkeypatch, backend, session)
    plugin, second = _chain(plugin_module, tmp_path, backend, settings, succeed=True)
    # 受理后解析失败也换下一家；对同一家不重发。
    result = await _run(plugin, operation, tmp_path)
    assert second.calls == 1
    assert result["media"]
    assert len(session.calls) == 1
    assert session.calls[0][0] == "POST"


@pytest.mark.parametrize("kind", ["compat", "chat", "full_url"])
@pytest.mark.parametrize("operation", ["generate", "edit"])
async def test_only_401_header_body_error_still_falls_back(kind, operation, plugin_module, tmp_path, monkeypatch):
    backend, settings = _backend(kind, retries=2, host=plugin_module)
    cause = ValueError("服务商401正文读取失败")
    session = Session(lambda *_: Response(cause, 401))
    _wire(monkeypatch, backend, session)
    plugin, second = _chain(plugin_module, tmp_path, backend, settings, succeed=True)
    # 401 属明确未创建：换下一家继续，仍能出图。
    result = await _run(plugin, operation, tmp_path)
    assert second.calls == 1
    assert result["media"]
    assert len(session.calls) == 1
    assert settings.api_keys[0] in backend._key_cooldown_until


@pytest.mark.parametrize("kind", ["compat", "chat", "full_url"])
@pytest.mark.parametrize("status", [408, 429])
async def test_unknown_http_acceptance_falls_back_to_next_provider(kind, status, plugin_module, tmp_path, monkeypatch):
    backend, settings = _backend(kind, retries=2, host=plugin_module)
    session = Session(lambda *_: Response(b"synthetic unknown acceptance", status))
    _wire(monkeypatch, backend, session)
    plugin, second = _chain(plugin_module, tmp_path, backend, settings, succeed=True)
    # 结果不明也换下一家；对同一家不重发。
    result = await _run(plugin, "generate", tmp_path)
    assert second.calls == 1
    assert result["media"]
    assert len(session.calls) == 1


async def test_unknown_acceptance_body_cannot_trigger_parameter_repost(plugin_module, tmp_path, monkeypatch):
    backend, settings = _backend("compat", retries=2, host=plugin_module)
    session = Session(lambda *_: Response(b"HTTP 400: unsupported quality; size rejected", 408))
    _wire(monkeypatch, backend, session)
    plugin, second = _chain(plugin_module, tmp_path, backend, settings, succeed=True)
    # 结果不明换下一家；这一家只发一次，不会照正文改参数重发。
    result = await _run(plugin, "generate", tmp_path, params={"quality": "high"})
    assert second.calls == 1
    assert result["media"]
    assert len(session.calls) == 1
    assert session.calls[0][2]["json"]["quality"] == "high"


@pytest.mark.parametrize("operation", ["generate", "edit"])
async def test_actual_output_format_mismatch_falls_back_to_next_provider(operation, plugin_module, tmp_path, monkeypatch):
    backend, settings = _backend("compat", host=plugin_module)
    session = Session(lambda *_: Response(_image_json("compat", _png())))
    _wire(monkeypatch, backend, session)
    plugin, second = _chain(plugin_module, tmp_path, backend, settings, succeed=True)
    # 拿到的格式不对也换下一家；这一家不重发。
    result = await _run(plugin, operation, tmp_path, params={"output_format": "gif"})
    assert second.calls == 1
    assert result["media"]
    assert len(session.calls) == 1
    sent = session.calls[0][2]
    if operation == "generate":
        assert sent["json"]["output_format"] == "gif"
    else:
        fields = {str(options["name"]): str(value) for options, _headers, value in sent["data"]._fields}
        assert fields["output_format"] == "gif"


@pytest.mark.parametrize("kind", ["compat", "chat", "full_url"])
async def test_definite_401_still_allows_safe_real_chain_fallback(kind, plugin_module, tmp_path, monkeypatch):
    backend, settings = _backend(kind, retries=2, host=plugin_module,
                                  mode="stream" if kind == "chat" else "non_stream")
    session = Session(lambda *_: Response(b"invalid API credential", 401))
    _wire(monkeypatch, backend, session)
    plugin, second = _chain(plugin_module, tmp_path, backend, settings, succeed=True)
    result = await _run(plugin, "generate", tmp_path)
    assert result is not None
    assert second.calls == 1
    assert len(session.calls) == 1


async def test_true_preflight_capability_skip_remains_safe(plugin_module, tmp_path):
    class Unsupported:
        supports_edit = True

        async def generate(self, *args, **kwargs):
            raise plugin_module.FormatMismatchError("当前入口预提交不支持GIF")

    package = plugin_module.StopProviderChain.__module__.rsplit(".", 1)[0]
    settings = importlib.import_module(package + ".base").ProviderSettings(id="first")
    plugin, second = _chain(plugin_module, tmp_path, Unsupported(), settings, succeed=True)
    result = await _run(plugin, "generate", tmp_path)
    assert result is not None
    assert second.calls == 1
    assert plugin._stats.snapshot()[0]["failures"] == 0
