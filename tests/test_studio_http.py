"""验证摄影棚请求注入，包括实际宿主绑定器与 FastAPI 路由注册。"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.util
import inspect
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import get_type_hints

import pytest

from test_plugin_lifecycle import PNG_1PX, _ready_plugin, plugin_module  # noqa: F401


pytestmark = pytest.mark.asyncio
_BINDINGS = Path(__file__).resolve().parents[2] / "KiraAI" / "webui" / "plugin_bindings.py"
_PLUGIN_ID = "kira_plugin_aiimg"
_STUDIO_PATH = f"/api/plugin/{_PLUGIN_ID}/aiimg/studio"


def _routes(plugin):
    return [func._test_api_spec for _, func in inspect.getmembers(type(plugin), inspect.isfunction)
            if hasattr(func, "_test_api_spec")]


async def test_studio_http_request_does_not_get_optional_default(plugin_module, tmp_path):  # noqa: F811
    plugin, _ = await _ready_plugin(plugin_module, tmp_path)
    try:
        routes = [r for r in _routes(plugin) if (r["method"], r["path"]) == ("GET", "/aiimg/studio")]
        route, = routes
        assert route["auth"] is True
        func = route["func"]
        assert inspect.signature(func).parameters["request"].default is inspect.Parameter.empty
        assert get_type_hints(func)["request"] is plugin_module.kira_runtime.WebRequest
        assert (await plugin.api_studio())["items"] == []
    finally:
        await plugin.terminate()


def _host_bindings(monkeypatch, require_auth):
    if not _BINDINGS.is_file():
        pytest.skip("需要同工作区的 KiraAI 宿主源码")
    # 只代替未参加本测试的日志、静态页及认证存储，绑定器和 ASGI 路由使用真实实现。
    def resolve_component_callback(instance, func):
        name = getattr(func, "__name__", "")
        return getattr(instance, name, func) if instance is not None and name else func

    stubs = {
        "core.logging_manager": {"get_logger": lambda *_: SimpleNamespace(info=lambda *_: None)},
        "core.plugin.pages": {"PluginPage": object, "PluginPageSource": object},
        "core.plugin.components": {"resolve_component_callback": resolve_component_callback},
        "core.utils.path_utils": {"is_within_directory": lambda *_: False},
        "webui.routes.auth": {"require_auth": require_auth},
    }
    for name, attrs in stubs.items():
        stub = ModuleType(name)
        stub.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, stub)
    spec = importlib.util.spec_from_file_location("_aiimg_test_host_bindings", _BINDINGS)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    return source.PluginWebBindings


def _app(plugin, monkeypatch):
    fastapi = pytest.importorskip("fastapi")
    from starlette.requests import Request

    async def require_auth(request):
        if request.headers.get("Authorization") != "Bearer synthetic-fixture":
            raise fastapi.HTTPException(status_code=401, detail="需要登录")

    require_auth.__annotations__["request"] = Request
    binding = _host_bindings(monkeypatch, require_auth)
    comp = SimpleNamespace(api_routes=_routes(plugin))
    manager = SimpleNamespace(
        get_plugin_components=lambda: {_PLUGIN_ID: comp},
        get_plugin_inst=lambda _: plugin,
        is_plugin_enabled=lambda _: True,
    )
    app = fastapi.FastAPI()
    binding(manager, app).register_apis(_PLUGIN_ID)
    return app


async def test_kira_registers_all_routes_and_studio_returns_empty_304(plugin_module, tmp_path, monkeypatch):  # noqa: F811
    httpx = pytest.importorskip("httpx")
    plugin, _ = await _ready_plugin(plugin_module, tmp_path)
    try:
        routes = _routes(plugin)
        assert len(routes) > 1
        app = _app(plugin, monkeypatch)
        methods = {(method, r.path) for r in app.routes for method in getattr(r, "methods", set())
                   if r.path.startswith(f"/api/plugin/{_PLUGIN_ID}/")}
        assert methods == {(r["method"], f"/api/plugin/{_PLUGIN_ID}/{r['path'].lstrip('/')}") for r in routes}
        assert not app.openapi()["paths"][_STUDIO_PATH]["get"].get("parameters")

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.get(_STUDIO_PATH)).status_code == 401
            client.headers["Authorization"] = "Bearer synthetic-fixture"
            first = await client.get(_STUDIO_PATH)
            assert first.status_code == 200 and first.json() == await plugin.api_studio()
            assert first.headers["cache-control"] == "private, no-cache"
            tag = first.headers["etag"]
            assert tag.startswith('W/"') and tag.endswith('"')
            cached = await client.get(_STUDIO_PATH, headers={"If-None-Match": tag})
            assert cached.status_code == 304 and cached.content == b""
            assert cached.headers["etag"] == tag and cached.headers["cache-control"] == "private, no-cache"
            saved = await client.post(_STUDIO_PATH + "/save", json={"name": "测试场景", "prompt": "合成数据"})
            assert saved.status_code == 200 and saved.json()["ok"] is True
            updated = await client.get(_STUDIO_PATH, headers={"If-None-Match": tag})
            assert updated.status_code == 200 and updated.headers["etag"] != tag
            assert updated.json()["items"][0]["name"] == "测试场景"
    finally:
        await plugin.terminate()


async def test_raw_studio_upload_uses_real_route_and_preserves_large_bytes(plugin_module, tmp_path, monkeypatch):  # noqa: F811
    httpx = pytest.importorskip("httpx")
    plugin, _ = await _ready_plugin(plugin_module, tmp_path)
    try:
        app = _app(plugin, monkeypatch)
        upload = _STUDIO_PATH + "/image/upload"
        spec = app.openapi()["paths"][upload]["post"]
        assert "requestBody" not in spec
        assert {p["name"] for p in spec["parameters"]} == {"id", "use_image"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.post(upload, content=PNG_1PX)).status_code == 401
            client.headers["Authorization"] = "Bearer synthetic-fixture"
            item = (await plugin.api_studio_save({"name": "合成大图", "prompt": "场景"}))["item"]
            digest = hashlib.sha256()
            # 首部刻意跨块，后面送超过普通生成校验上限的原始字节。
            async def body():
                for chunk in (PNG_1PX[:5], PNG_1PX[5:]):
                    digest.update(chunk)
                    yield chunk
                chunk = b"x" * 65536
                for _ in range(400):
                    digest.update(chunk)
                    yield chunk

            response = await client.post(upload, params={"id": item["id"], "use_image": "false"}, content=body(),
                                         headers={"Content-Type": "application/octet-stream"})
            assert response.status_code == 200
            state = response.json()
            saved = state["item"]
            assert state["ok"] and state["items"] == [saved] and saved["use_image"] is False
            target = plugin._studio.resolve_image(saved["image"])
            assert target.suffix == ".png" and target.stat().st_size == 400 * 65536 + len(PNG_1PX)
            stored = hashlib.sha256()
            with target.open("rb") as stream:
                for block in iter(lambda: stream.read(65536), b""):
                    stored.update(block)
            assert stored.digest() == digest.digest()
            assert list(target.parent.iterdir()) == [target]

            for invalid, phrase in [(b"", "没有读到图片"), (b"invalid-image!", "只支持")]:
                bad = await client.post(upload, params={"id": item["id"]}, content=invalid)
                assert bad.status_code == 200 and bad.json()["ok"] is False and phrase in bad.json()["error"]
                assert list(target.parent.iterdir()) == [target]
                assert (await plugin.api_studio())["items"] == [saved]

            # 旧 JSON 上传和删除地址仍可用，默认参考开关也保持不变。
            legacy = (await client.post(_STUDIO_PATH + "/image", json={
                "id": item["id"], "data_url": "data:image/png;base64," + base64.b64encode(PNG_1PX).decode(),
            })).json()
            assert legacy["ok"] and legacy["item"]["use_image"] is True and not target.exists()
            removed = (await client.post(_STUDIO_PATH + "/image", json={"id": item["id"], "data_url": ""})).json()
            assert removed["ok"] and not removed["item"]["image"] and not list(target.parent.iterdir())
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("finish", ["disconnect", "cancel", "delete", "save-error", "collision"])
async def test_raw_studio_upload_publishes_only_after_receiving_all_bytes(plugin_module, tmp_path, monkeypatch, finish):  # noqa: F811
    pytest.importorskip("fastapi")
    from starlette.requests import Request

    plugin, _ = await _ready_plugin(plugin_module, tmp_path)
    waiting, resume = asyncio.Event(), asyncio.Event()
    calls = 0

    async def receive():
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"type": "http.request", "body": PNG_1PX, "more_body": True}
        waiting.set()
        await resume.wait()
        if finish == "disconnect":
            return {"type": "http.disconnect"}
        return {"type": "http.request", "body": b"test tail", "more_body": False}

    task = None
    try:
        item_id = (await plugin.api_studio_save({"name": "旧图素材", "prompt": "场景"}))["item"]["id"]
        old = await plugin.api_studio_image({"id": item_id, "data_url": base64.b64encode(PNG_1PX).decode()})
        original = plugin._studio.resolve_image(old["item"]["image"])
        task = asyncio.create_task(plugin.api_studio_image_upload(Request({"type": "http"}, receive), item_id, False))
        await asyncio.wait_for(waiting.wait(), 2)
        assert original.read_bytes() == PNG_1PX
        assert len(list(original.parent.glob(".upload-*"))) == 1
        if finish == "delete":
            # 网络还未收齐时，删除不等上传，旧请求也不能复活被删的条目。
            result = await asyncio.wait_for(plugin.api_studio_delete({"id": item_id}), 2)
            assert result["ok"] and result["items"] == []
        elif finish == "collision":
            monkeypatch.setattr(plugin._studio, "_image_write_target", lambda *_: (original, old["item"]["image"]))
        elif finish == "save-error":
            def reject(*_):
                raise OSError("合成索引写入失败")
            monkeypatch.setattr(plugin._studio, "update", reject)
        if finish == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            resume.set()
            assert (await task)["ok"] is False
        assert list(original.parent.iterdir()) == ([] if finish == "delete" else [original])
        if finish != "delete":
            assert original.read_bytes() == PNG_1PX
            assert (await plugin.api_studio())["items"] == [old["item"]]
    finally:
        resume.set()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        await plugin.terminate()


async def test_transfer_upload_route_accepts_chunks_through_real_host(plugin_module, tmp_path, monkeypatch):  # noqa: F811
    httpx = pytest.importorskip("httpx")
    plugin, _ = await _ready_plugin(plugin_module, tmp_path)
    try:
        app = _app(plugin, monkeypatch)
        base = f"/api/plugin/{_PLUGIN_ID}/aiimg/transfers/uploads"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.post(base, json={"filename": "a.zip", "size": 3})).status_code == 401
            client.headers["Authorization"] = "Bearer synthetic-fixture"
            created = await client.post(base, json={"filename": "a.zip", "size": 3})
            assert created.status_code == 201
            upload_id = created.json()["upload_id"]
            first = await client.put(
                f"{base}/{upload_id}", content=b"ab",
                headers={"X-Upload-Offset": "0", "Content-Type": "application/octet-stream"},
            )
            assert first.status_code == 200 and first.headers["x-upload-offset"] == "2"
            second = await client.put(
                f"{base}/{upload_id}", content=b"c",
                headers={"X-Upload-Offset": "2", "Content-Type": "application/octet-stream"},
            )
            assert second.status_code == 200 and second.headers["x-upload-offset"] == "3"
            status = await client.get(f"{base}/{upload_id}")
            assert status.status_code == 200
            assert status.json()["offset"] == 3 and status.json()["completed"] is True
    finally:
        await plugin.terminate()
