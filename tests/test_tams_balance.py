"""官方余额接口的离线契约测试：不用登录 Cookie，不访问真实账户。"""
import asyncio
import copy
import json
from decimal import Decimal
from unittest.mock import AsyncMock

import aiohttp
import pytest

from core import settings as S
from core import tams_balance as B
from core.provider_registry import ProviderRegistry
from test_tensorart_tams import _Response, _Session

TOKEN = "website-login-token-not-a-generation-key-0001"
KEY = "generation-secret-key-0002"


@pytest.fixture(autouse=True)
def no_live_requests(monkeypatch):
    for name in ("current_session", "ensure_url_allowed", "ensure_peer_allowed"):
        monkeypatch.setattr(B, name, AsyncMock(side_effect=AssertionError("Live balance access is forbidden")))


def install(monkeypatch, *responses):
    session = _Session(*responses)
    monkeypatch.setattr(B, "current_session", AsyncMock(return_value=session))
    monkeypatch.setattr(B, "ensure_url_allowed", AsyncMock())
    monkeypatch.setattr(B, "ensure_peer_allowed", AsyncMock())
    return session


def response(balance="98.7"):
    return _Response.json({"code": 0, "data": {"creditsAccount": {"balance": balance}}})


def provider(**updates):
    entry = S.provider_defaults("tensorart_tams")
    entry.update(id="tams", base_url="https://ap-east-1.tensorart.cloud", api_keys=[KEY],
                 model="1053643690163058601", balance_app_id="12345", balance_login_token=TOKEN)
    entry.update(updates)
    return entry


@pytest.mark.parametrize("value,expected", [(0, "0"), ("0.00", "0"), ("-0", "0"), ("1.20", "1.2"),
                                           (0.4, "0.4"), (Decimal("59.400"), "59.4"), ("1e-3", "0.001")])
def test_credit_values_are_exact_not_falsey(value, expected):
    assert B.credit_text(value) == expected


@pytest.mark.parametrize("value", [None, False, True, [], {}, "NaN", "Infinity", float("inf"),
                                  -1, "-0.4", "1e-1000000", "1e1000000", "9" * 101])
def test_unknown_or_invalid_cost_is_not_zero(value):
    assert B.credit_text(value) is None


def test_negative_official_balance_is_not_clamped():
    assert B.credit_text("-1.5", allow_negative=True) == "-1.5"


@pytest.mark.asyncio
@pytest.mark.parametrize("app_id", ["12345", "AppExample01"])
async def test_fixed_official_host_headers_guards_and_no_generation_key(monkeypatch, app_id):
    session = install(monkeypatch, response("98.70"))
    client = B.TamsBalanceClient(app_id, TOKEN, proxy_url="http://proxy.test:7890", request_timeout=120)
    snapshot = await client.refresh(force=True)
    assert snapshot["source"] == "official_api" and snapshot["balance"] == "98.7"
    assert snapshot["queried_at"] and not snapshot["stale"]
    method, url, kwargs = session.requests[0]
    assert method == "GET" and url == B.BALANCE_URL
    assert kwargs["params"] == {"appId": app_id}
    assert kwargs["headers"] == {"Authorization": f"Bearer {TOKEN}", "X-Request-Package-Id": "3000"}
    assert kwargs["allow_redirects"] is False and kwargs["timeout"].total == 15
    assert kwargs["proxy"] == "http://proxy.test:7890"
    assert KEY not in repr(session.requests) and TOKEN not in json.dumps(snapshot)
    B.ensure_url_allowed.assert_awaited_once()
    B.ensure_peer_allowed.assert_awaited_once()
    await client.close()


@pytest.mark.asyncio
async def test_query_cache_and_explicit_read_no_local_subtraction(monkeypatch):
    session = install(monkeypatch, response("100"), response("99.6"))
    client = B.TamsBalanceClient("1", TOKEN)
    first = await client.refresh()
    client.note_usage("job1", 0.4)
    cached = await client.refresh()
    assert cached["balance"] == first["balance"] == "100"
    assert cached["last_usage"]["credits"] == "0.4"
    assert len(session.requests) == 1
    fresh = await client.refresh(force=True)
    assert fresh["balance"] == "99.6" and len(session.requests) == 2
    await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [_Response.json({"message": TOKEN}, 401),
                                 _Response.json({"message": TOKEN}, 403),
                                 _Response.json({"code": 1300100, "message": TOKEN}),
                                 _Response.json({"code": 2, "message": TOKEN}),
                                 _Response(302, TOKEN.encode()), _Response(500, TOKEN.encode()),
                                 _Response(200, b"<html>not json</html>"),
                                 _Response.json({"code": 0, "data": {}}),
                                 _Response.json({"data": {"creditsAccount": {"balance": False}}}),
                                 _Response(200, b"x" * (256 * 1024 + 1)),
                                 aiohttp.ClientConnectionError(TOKEN), RuntimeError(TOKEN)])
async def test_failed_refresh_keeps_old_balance_and_never_exposes_foreign_error(monkeypatch, bad):
    session = install(monkeypatch, response("100"), bad)
    client = B.TamsBalanceClient("1", TOKEN)
    await client.refresh(force=True)
    failed = await client.refresh(force=True)
    assert failed["balance"] == "100" and failed["stale"] and failed["error"]
    assert TOKEN not in json.dumps(failed) and len(session.requests) == 2
    await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["dns", "peer"])
async def test_address_guard_failure_is_preserved(monkeypatch, stage):
    session = install(monkeypatch, response())
    guard = B.ensure_url_allowed if stage == "dns" else B.ensure_peer_allowed
    guard.side_effect = ValueError(TOKEN)
    client = B.TamsBalanceClient("1", TOKEN)
    failed = await client.refresh(force=True)
    assert failed["balance"] is None and failed["error"] and TOKEN not in repr(failed)
    assert len(session.requests) == (0 if stage == "dns" else 1)
    await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason,expected", [
    ("图片域名解析失败", "无法解析余额域名"),
    ("图片地址不允许指向内网", "解析到非公网地址"),
    ("图片域名解析结果无效", "DNS 解析结果无效"),
    (TOKEN + " https://user:secret@private.test/path?token=secret", "未通过地址校验"),
])
async def test_dns_diagnostic_identifies_fixed_host_without_extra_requests_or_secret(monkeypatch, reason, expected):
    session = install(monkeypatch, response())
    B.ensure_url_allowed.side_effect = ValueError(reason)
    client = B.TamsBalanceClient("AppExample01", TOKEN)
    result = await client.refresh(force=True)
    assert expected in result["error"] and "tams-bff.tensor.art" in result["error"]
    assert result["balance"] is None and result["configured"]
    assert not session.requests
    B.current_session.assert_not_awaited()
    B.ensure_url_allowed.assert_awaited_once()
    B.ensure_peer_allowed.assert_not_awaited()
    assert TOKEN not in repr(result) and "secret" not in repr(result)
    await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("app_id,token", [("", ""), ("1", ""), ("", TOKEN), ("https://evil.test", TOKEN),
                                        ("1", "Bearer abc"), ("1", "abc…def"), ("1", "abc\ndef"),
                                        ("a" * 129, TOKEN), ("AppExample01/info", TOKEN), ("AppExample01?appId=other", TOKEN)])
async def test_missing_or_invalid_configuration_does_not_send_requests(monkeypatch, app_id, token):
    client = B.TamsBalanceClient(app_id, token)
    snapshot = await client.refresh(force=True)
    assert not snapshot["configured"] and snapshot["balance"] is None and snapshot["error"]
    B.current_session.assert_not_awaited()
    B.ensure_url_allowed.assert_not_awaited()
    await client.close()


@pytest.mark.asyncio
async def test_serialized_reads_and_close_cancel_current_and_waiting(monkeypatch):
    client = B.TamsBalanceClient("1", TOKEN)
    entered, release = asyncio.Event(), asyncio.Event()
    calls = 0
    async def fetch():
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        return str(calls)
    monkeypatch.setattr(client, "_fetch", fetch)
    one = asyncio.create_task(client.refresh(force=True))
    await entered.wait()
    two = asyncio.create_task(client.refresh(force=True))
    await asyncio.sleep(0)
    assert calls == 1
    release.set()
    assert (await one)["balance"] == "1"
    assert (await two)["balance"] == "2"
    release.clear()
    three = asyncio.create_task(client.refresh(force=True))
    await asyncio.sleep(0)
    four = asyncio.create_task(client.refresh(force=True))
    await asyncio.sleep(0)
    await client.close()
    assert three.cancelled() and four.cancelled() and not client._operations
    assert client._token == ""
    with pytest.raises(B.TamsBalanceError, match="关闭"):
        await client.refresh()


def test_balance_credentials_mask_restore_and_registry_are_separate(tmp_path):
    entry = provider()
    current = {"providers": [entry]}
    masked = S.mask_providers(current)
    assert TOKEN not in json.dumps(masked) and KEY not in json.dumps(masked)
    assert masked["providers"][0]["balance_login_token"] == S.mask_key(TOKEN)
    assert S.restore_keys(masked, current) == current
    assert current["providers"][0]["balance_login_token"] == TOKEN
    normalized = S.normalize_provider(entry, 0)
    registry = ProviderRegistry({"providers": [normalized]}, data_dir=tmp_path)
    settings = registry.get_settings("tams")
    assert settings.balance_app_id == "12345" and settings.balance_login_token == TOKEN
    assert settings.api_keys == [KEY] and "balance_login_token" not in settings.tams
    assert "balance_login_token" in S.field_meta()
    assert S.field_meta()["balance_login_token"]["type"] == "password"


@pytest.mark.parametrize("app_id", ["AppExample01", "12345", "18446744073709551616"])
def test_opaque_app_id_round_trip_preserves_case_and_separate_credentials(tmp_path, app_id):
    current = {"providers": [provider(balance_app_id=app_id)]}
    restored = S.restore_keys(S.mask_providers(current), current)
    normalized = S.normalize_provider(restored["providers"][0], 0)
    settings = ProviderRegistry({"providers": [normalized]}, data_dir=tmp_path).get_settings("tams")
    assert normalized["balance_app_id"] == settings.balance_app_id == app_id
    assert settings.balance_login_token == TOKEN and settings.api_keys == [KEY]


def test_unchanged_token_restore_does_not_reuse_unknown_mask_or_rename():
    current = {"providers": [provider()]}
    masked = S.mask_providers(current)
    masked["providers"][0]["balance_login_token"] = "unknown…mask"
    with pytest.raises(ValueError, match="掩码无法恢复"):
        S.restore_keys(masked, current)
    masked = S.mask_providers(current)
    masked["providers"][0]["id"] = "new-provider"
    with pytest.raises(ValueError, match="掩码无法恢复"):
        S.restore_keys(masked, current)
    cleared = S.mask_providers(current)
    cleared["providers"][0]["balance_login_token"] = ""
    assert S.restore_keys(cleared, current)["providers"][0]["balance_login_token"] == ""


@pytest.mark.parametrize("changes", [{"balance_app_id": "bad/id"}, {"balance_app_id": "１２"},
                                    {"balance_app_id": "a" * 129}, {"balance_app_id": "Pm CYllPNJ"},
                                    {"balance_login_token": "Bearer value"},
                                    {"balance_login_token": "xx…xx"}])
def test_bad_optional_credentials_reject_save_without_echoing(changes):
    with pytest.raises(ValueError) as error:
        S.normalize_provider(provider(**changes), 0)
    assert TOKEN not in str(error.value)


def test_no_credentials_required_for_generation_and_no_fields_for_other_templates(tmp_path):
    entry = S.normalize_provider(provider(balance_app_id="", balance_login_token=""), 0)
    assert ProviderRegistry({"providers": [entry]}, data_dir=tmp_path).validate() == []
    ordinary = S.provider_defaults("openai_images")
    assert "balance_login_token" not in ordinary
    assert all("balance_login_token" not in item["fields"] for item in S.template_catalog() if item["key"] != "tensorart_tams")
