"""使用真实 FastAPI 检查已安装 Kira 的路由绑定。

在边界注入 JWT 校验器；令牌提取与路由使用已安装的宿主源码，
不把这两套实现复制进插件。
"""

import ast
import importlib.util
import io
import json
import sys
import time
import types
import zipfile
from pathlib import Path
from typing import Optional

import pytest

from test_export_api import _seed
from test_plugin_lifecycle import PLUGIN_ROOT, _Ctx, _config, plugin_module  # noqa: F401

HOST_ROOT = PLUGIN_ROOT.parent / "KiraAI"
EXPORT_PATH = "/api/plugin/kira_plugin_aiimg/aiimg/export"


def _export_declaration(plugin):
    tree = ast.parse((PLUGIN_ROOT / "main.py").read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "AIImagePlugin")
    endpoint = next(node for node in cls.body if isinstance(node, ast.AsyncFunctionDef)
                    and node.name == "api_export")
    declaration = next(node for node in endpoint.decorator_list
                       if isinstance(node, ast.Call)
                       and ast.unparse(node.func) == "register.api")
    values = {item.arg: ast.literal_eval(item.value) for item in declaration.keywords}
    return {
        "func": type(plugin).api_export,
        "method": values.pop("method"),
        "path": values.pop("path"),
        "auth": values.pop("auth", True),
        "kwargs": values,
    }


@pytest.fixture()
def bound_export(plugin_module, tmp_path, monkeypatch):  # noqa: F811
    binding_path = HOST_ROOT / "webui" / "plugin_bindings.py"
    auth_path = HOST_ROOT / "webui" / "routes" / "auth.py"
    if not binding_path.is_file() or not auth_path.is_file():
        pytest.skip("installed KiraAI sources are not available")
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), _config())
    plugin._data_dir = tmp_path
    plugin._store = plugin_module.TaskStore(tmp_path)
    verified = []

    def verify_session_token(token, state):
        verified.append((token, state))
        if token != "valid-session":
            raise fastapi.HTTPException(status_code=401, detail="Invalid token")
        return {"sub": "admin"}

    # 只编译已安装的鉴权入口，不包含无关的 UI 初始化。
    auth_tree = ast.parse(auth_path.read_text(encoding="utf-8"))
    auth_entry = next(node for node in auth_tree.body
                      if isinstance(node, ast.AsyncFunctionDef)
                      and node.name == "require_auth")
    auth_module = types.ModuleType("webui.routes.auth")
    auth_module.__dict__.update({
        "Optional": Optional,
        "Request": fastapi.Request,
        "Header": fastapi.Header,
        "HTTPException": fastapi.HTTPException,
        "status": fastapi.status,
        "verify_session_token": verify_session_token,
    })
    exec(compile(ast.Module(body=[auth_entry], type_ignores=[]), str(auth_path), "exec"),
         auth_module.__dict__)

    logging_module = types.ModuleType("core.logging_manager")
    logging_module.get_logger = lambda *args, **kwargs: plugin_module.logger
    pages_module = types.ModuleType("core.plugin.pages")
    pages_module.PluginPage = object
    pages_module.PluginPageSource = object
    components_module = types.ModuleType("core.plugin.components")

    def resolve_component_callback(instance, func):
        name = getattr(func, "__name__", "")
        return getattr(instance, name, func) if instance is not None and name else func

    components_module.resolve_component_callback = resolve_component_callback
    paths_module = types.ModuleType("core.utils.path_utils")
    paths_module.is_within_directory = lambda path, root: Path(path).resolve().is_relative_to(
        Path(root).resolve()
    )
    for name in ("core.utils", "webui", "webui.routes"):
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    for name, module in (
        ("core.logging_manager", logging_module),
        ("core.plugin.pages", pages_module),
        ("core.plugin.components", components_module),
        ("core.utils.path_utils", paths_module),
        ("webui.routes.auth", auth_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location("_aiimg_installed_web_bindings", binding_path)
    bindings_module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, bindings_module)
    spec.loader.exec_module(bindings_module)
    route = _export_declaration(plugin)
    manager = types.SimpleNamespace(enabled=True, instance=plugin)
    manager.get_plugin_components = lambda: {
        plugin_module.PLUGIN_ID: types.SimpleNamespace(api_routes=[route])
    }
    manager.is_plugin_enabled = lambda plugin_id: manager.enabled
    manager.get_plugin_inst = lambda plugin_id: manager.instance
    app = fastapi.FastAPI()
    bindings = bindings_module.PluginWebBindings(manager, app)
    bindings.register_apis(plugin_module.PLUGIN_ID)
    try:
        with TestClient(app) as client:
            yield types.SimpleNamespace(
                app=app, client=client, plugin=plugin, manager=manager,
                verified=verified, declaration=route,
            )
    finally:
        plugin._store.close()


def _archive_payloads(content):
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        return {name: json.loads(archive.read(name))
                for name in ("tasks.json", "metadata.json")}


def test_export_binding_exposes_integer_query_defaults_without_internal_parameters(bound_export):
    assert bound_export.declaration["method"] == "GET"
    assert bound_export.declaration["path"] == "/aiimg/export"
    assert bound_export.declaration["auth"] is True
    operation = bound_export.app.openapi()["paths"][EXPORT_PATH]["get"]
    queries = {row["name"]: row for row in operation["parameters"] if row["in"] == "query"}
    assert set(queries) == {"days", "limit", "images"}
    for name, default in (("days", 7), ("limit", 500), ("images", 1)):
        assert queries[name]["schema"]["type"] == "integer"
        assert queries[name]["schema"]["default"] == default


def test_bound_export_parses_query_values_filters_records_and_releases_zip(bound_export):
    runtime = bound_export
    now = int(time.time())
    _seed(runtime.plugin._store, "old", created_at=now - 86410)
    _seed(runtime.plugin._store, "first", created_at=now - 20)
    _seed(runtime.plugin._store, "newest", created_at=now - 10)
    runtime.client.cookies.set("kira_token", "valid-session")
    response = runtime.client.get(EXPORT_PATH, params={"days": "1", "limit": "1", "images": "0"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert "attachment" in response.headers["content-disposition"]
    payloads = _archive_payloads(response.content)
    assert payloads["metadata.json"]["include_images"] is False
    assert payloads["metadata.json"]["task_count"] == 1
    assert any("共 2 条" in value for value in payloads["metadata.json"]["warnings"])
    assert [row["task_id"] for row in payloads["tasks.json"]] == ["newest"]
    assert runtime.verified == [("valid-session", runtime.app.state)]
    assert not list(runtime.plugin._export_dir().glob("*.zip"))


@pytest.mark.parametrize("source", ["cookie", "bearer"])
def test_bound_export_accepts_host_cookie_or_bearer_auth(bound_export, source):
    runtime = bound_export
    _seed(runtime.plugin._store, "one", created_at=int(time.time()))
    headers = {}
    if source == "cookie":
        runtime.client.cookies.set("kira_token", "valid-session")
    else:
        headers["Authorization"] = "Bearer valid-session"
    response = runtime.client.get(EXPORT_PATH, headers=headers)
    assert response.status_code == 200
    payloads = _archive_payloads(response.content)
    assert payloads["metadata.json"]["include_images"] is True
    assert runtime.verified == [("valid-session", runtime.app.state)]
    assert not list(runtime.plugin._export_dir().glob("*.zip"))


@pytest.mark.parametrize("token", [None, "invalid-session"])
def test_bound_export_rejects_missing_or_invalid_auth_before_creating_zip(bound_export, token):
    runtime = bound_export
    _seed(runtime.plugin._store, "one", created_at=int(time.time()))
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    response = runtime.client.get(EXPORT_PATH, headers=headers)
    assert response.status_code == 401
    assert not (runtime.plugin._data_dir / "exports").exists()


@pytest.mark.parametrize("parameter", ["days", "limit", "images"])
def test_bound_export_rejects_invalid_integer_queries(bound_export, parameter):
    runtime = bound_export
    _seed(runtime.plugin._store, "one", created_at=int(time.time()))
    response = runtime.client.get(
        EXPORT_PATH, params={parameter: "not-an-integer"},
        headers={"Authorization": "Bearer valid-session"},
    )
    assert response.status_code == 422
    assert not (runtime.plugin._data_dir / "exports").exists()


@pytest.mark.parametrize(("available", "expected"), [("disabled", 404), ("missing", 503)])
def test_bound_export_obeys_current_host_plugin_state(bound_export, available, expected):
    runtime = bound_export
    if available == "disabled":
        runtime.manager.enabled = False
    else:
        runtime.manager.instance = None
    response = runtime.client.get(
        EXPORT_PATH, headers={"Authorization": "Bearer valid-session"},
    )
    assert response.status_code == expected
    assert not (runtime.plugin._data_dir / "exports").exists()
