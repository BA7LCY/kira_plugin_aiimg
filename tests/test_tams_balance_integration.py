"""读取账户不改变生成密钥、预算或下载语义。"""
import ast
import asyncio
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from core.providers import tensorart_tams as T
from core.providers.base import ProviderSettings, StopProviderChain

TOKEN = "website-account-token-private-000001"
KEY = "generation-key-private-000002"


def backend():
    return T.TensorArtTAMSBackend(ProviderSettings(
        id="tams", template_key="tensorart_tams", base_url="https://api.test",
        api_keys=[KEY], model="123456", timeout=10, max_retries=0,
        balance_app_id="12345", balance_login_token=TOKEN,
        tams={"video_model": "987654", "video": {"width": 480, "height": 832, "fps": 16, "totalFrames": 65}},
    ))


def png():
    stream = io.BytesIO()
    Image.new("RGB", (2, 3)).save(stream, format="PNG")
    return stream.getvalue()


def install_job(monkeypatch, instance, *, kind="image", status="SUCCESS", credits=0.4, fail_download=False):
    field = "videos" if kind == "video" else "images"
    job = {"id": "123456789", "status": status, "credits": credits,
           "successInfo": {field: [{"url": "https://cdn.test/result." + ("mp4" if kind == "video" else "png")}]}}
    instance._api_json = AsyncMock(return_value={"job": job})
    instance._transfer = AsyncMock(side_effect=ValueError("download rejected") if fail_download else None,
                                   return_value=png())
    monkeypatch.setattr(T, "current_session", AsyncMock(side_effect=AssertionError("No live TAMS access")))
    monkeypatch.setattr(T, "ensure_url_allowed", AsyncMock(side_effect=AssertionError("No live DNS")))
    monkeypatch.setattr(T, "ensure_peer_allowed", AsyncMock(side_effect=AssertionError("No live peer")))
    return job


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,fail_download", [("image", False), ("image", True), ("video", False)])
async def test_success_records_cost_before_download_without_waiting_for_balance(monkeypatch, kind, fail_download):
    instance = backend()
    install_job(monkeypatch, instance, kind=kind, fail_download=fail_download)
    entered, gate = asyncio.Event(), asyncio.Event()
    async def slow_balance():
        entered.set()
        await gate.wait()
        return "888.6"
    monkeypatch.setattr(instance._balance, "_fetch", slow_balance)
    logs = Mock()
    monkeypatch.setattr(T.logger, "info", logs)
    try:
        operation = instance.generate("cat", size_hint="512x512") if kind == "image" else instance.generate_video("cat", seconds="4")
        if fail_download:
            with pytest.raises(StopProviderChain, match="不会自动重新创建"):
                await asyncio.wait_for(operation, 0.5)
        else:
            result = await asyncio.wait_for(operation, 0.5)
            assert result
        await asyncio.wait_for(entered.wait(), 0.5)
        assert instance._balance.snapshot()["last_usage"]["credits"] == "0.4"
        assert instance._balance.snapshot()["balance"] is None
        assert instance._api_json.await_count == 1
        assert instance._api_json.await_args.args[:3] == ("POST", "/jobs", KEY)
        assert TOKEN not in repr(instance._api_json.await_args)
        assert "balance_app_id" not in repr(instance._api_json.await_args)
        expense_logs = [call for call in logs.call_args_list if "上游消耗" in call.args[0]]
        assert len(expense_logs) == 1 and "0.4 点" in repr(expense_logs[0])
        assert TOKEN not in repr(logs.call_args) and KEY not in repr(logs.call_args)
        gate.set()
        task = instance._finance_task
        await asyncio.wait_for(task, 0.5)
        assert instance._balance.snapshot()["balance"] == "888.6"
        refreshed = [call for call in logs.call_args_list if "使用后刷新" in call.args[0]]
        assert len(refreshed) == 1 and "888.6 点" in repr(refreshed[0])
    finally:
        await instance.close()


@pytest.mark.asyncio
async def test_failed_upstream_does_not_log_consumption_or_read_balance(monkeypatch):
    instance = backend()
    install_job(monkeypatch, instance, status="FAILED")
    fetch = AsyncMock(side_effect=AssertionError("Failed generation must not query balance"))
    monkeypatch.setattr(instance._balance, "_fetch", fetch)
    logs = Mock()
    monkeypatch.setattr(T.logger, "info", logs)
    with pytest.raises(StopProviderChain):
        await instance.generate("cat", size_hint="512x512")
    assert instance._balance.snapshot()["last_usage"] is None and not instance._usage_jobs
    fetch.assert_not_awaited()
    assert not any("上游消耗" in call.args[0] or "使用后刷新" in call.args[0] for call in logs.call_args_list)
    await instance.close()


@pytest.mark.asyncio
async def test_unknown_cost_and_duplicate_success_do_not_invent_or_double_log(monkeypatch):
    instance = backend()
    logs = Mock()
    monkeypatch.setattr(T.logger, "info", logs)
    monkeypatch.setattr(instance._balance, "_fetch", AsyncMock(return_value="100"))
    instance._usage_completed({"id": "1234", "credits": None})
    instance._usage_completed({"id": "1234", "credits": 0.4})
    assert instance._balance.snapshot()["last_usage"]["credits"] is None
    assert logs.call_count == 1 and "未知" in repr(logs.call_args)
    await instance._finance_task
    assert instance._balance.snapshot()["balance"] == "100"
    await instance.close()


@pytest.mark.asyncio
async def test_concurrent_completions_coalesce_and_close_cancels_refresh(monkeypatch):
    instance = backend()
    entered, gate = asyncio.Event(), asyncio.Event()
    calls = 0
    async def blocked_balance():
        nonlocal calls
        calls += 1
        entered.set()
        await gate.wait()
        return "99"
    monkeypatch.setattr(instance._balance, "_fetch", blocked_balance)
    instance._usage_completed({"id": "1", "credits": 0.2})
    await entered.wait()
    task = instance._finance_task
    instance._usage_completed({"id": "2", "credits": 0.4})
    instance._usage_completed({"id": "3", "credits": 0.6})
    assert task is instance._finance_task and calls == 1
    gate.set()
    await task
    assert calls == 2 and instance._balance.snapshot()["last_usage"]["job_id"] == "3"
    gate.clear()
    entered.clear()
    instance._usage_completed({"id": "4", "credits": 0.8})
    await entered.wait()
    task = instance._finance_task
    await instance.close()
    assert task.cancelled() and instance._finance_task is None and not instance._balance._operations
    assert instance._balance._token == ""


@pytest.mark.asyncio
async def test_no_account_credentials_do_not_disable_generation(monkeypatch):
    instance = T.TensorArtTAMSBackend(ProviderSettings("tams", template_key="tensorart_tams", base_url="https://api.test", api_keys=[KEY], model="123456"))
    install_job(monkeypatch, instance)
    fetch = AsyncMock(side_effect=AssertionError("Unconfigured account cannot query"))
    monkeypatch.setattr(instance._balance, "_fetch", fetch)
    result = await instance.generate("cat", size_hint="512x512")
    assert result and instance._finance_task is None
    fetch.assert_not_awaited()
    await instance.close()


def api_function():
    tree = ast.parse((Path(__file__).parents[1] / "main.py").read_text(encoding="utf-8"))
    method = next(item for item in ast.walk(tree) if isinstance(item, ast.AsyncFunctionDef) and item.name == "api_tams_balance")
    assert any(isinstance(arg, ast.keyword) and arg.arg == "auth" and isinstance(arg.value, ast.Constant) and arg.value.value is True
               for decorator in method.decorator_list for arg in getattr(decorator, "keywords", []))
    method.decorator_list = []
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "<production balance API>", "exec"), namespace)
    return namespace[method.name]


@pytest.mark.asyncio
async def test_authenticated_api_only_queries_saved_tams_and_sanitizes_errors():
    function = api_function()
    read = AsyncMock(return_value={"source": "official_api", "balance": "99.6", "error": ""})
    registry = SimpleNamespace(get_settings=lambda provider: SimpleNamespace(template_key="tensorart_tams") if provider == "tams" else None,
                               get_backend=lambda provider: SimpleNamespace(account_balance=read))
    instance = SimpleNamespace(_registry=registry)
    result = await function(instance, provider="tams", refresh=True)
    assert result["ok"] and result["balance"] == "99.6"
    read.assert_awaited_once_with(force=True)
    assert not (await function(instance, provider="other"))["ok"]
    assert read.await_count == 1
    read.side_effect = RuntimeError(TOKEN)
    failed = await function(instance, provider="tams")
    assert not failed["ok"] and TOKEN not in repr(failed)
    assert not (await function(SimpleNamespace(_registry=None), provider="tams"))["ok"]
