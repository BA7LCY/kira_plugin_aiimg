"""连接模型行与功能链路配置的离线鉴权边界测试。

配置形状是「providers[].models 里的模型行 + chains 里按 provider/model 引用」，
不再有模型预设、@root 或默认预设指针。
探针不创建真实 HTTP 会话，也不生成或上传资源。
连接改名通过临时 provider_bindings 保持已保存凭据的归属。
"""

import ast
import asyncio
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest

from core import model_presets as M
from core import settings as S
from core.chains import parse_chain_item
from test_plugin_lifecycle import (
    _HTTPException,
    _video_test_api_fixture,
    plugin_module,
)


_ROOT = "https://model-owner.invalid/v1"
_KEY_A = "owner-A-fixture-key-00000000-1111"
_KEY_B = "owner-B-fixture-key-99999999-2222"
_KEY_B_SECOND = "owner-B-fixture-second-key-77777777-3333"
_DRAFT_KEY = "draft-fixture-explicit-key-55555555-6666"
_COLLISION_A = "same-owner-A-fixture-key-00000000-4444"
_COLLISION_B = "same-owner-B-fixture-key-99999999-4444"


@pytest.fixture(autouse=True)
def _reject_real_http(monkeypatch):
    async def deny_request(*args, **kwargs):
        raise AssertionError("Real HTTP is forbidden in model preset API tests")

    monkeypatch.setattr(aiohttp.ClientSession, "_request", deny_request)


def _row(model, name="", params=""):
    """模型行的公开形状：模型 ID、别名与可选的行内参数文本。"""
    row = {"model": model, "name": name}
    if params:
        row["params"] = params
    return row


def _provider(provider_id="owner", template="openai_images", models=None, **overrides):
    values = S.provider_defaults(template)
    values.update({
        "id": provider_id,
        "base_url": _ROOT,
        "api_keys": [f"fixture-{provider_id}-account-key-0123456789"],
    })
    values["models"] = [dict(item) for item in (models or [])]
    values.update(overrides)
    return values


def _config(*providers, chains=None):
    return S.with_defaults({
        "providers": [dict(item) for item in providers],
        "chains": {} if chains is None else deepcopy(chains),
    })


def _legacy_tams_owner():
    """带旧版嵌套 TAMS 凭据的连接。

    现行格式会把连接上的 tams 并入模型行参数，因此只要连接还带嵌套凭据就挂不上模型行；
    嵌套凭据只留在没有模型行的连接上，视频链点名的连接用独立凭据。
    """
    owner = S.provider_defaults("tensorart_tams")
    owner.update({
        "id": "legacy_tams",
        "base_url": "https://tams.invalid/v1",
        "api_keys": ["fixture-legacy-tams-generation-0123456789", "fixture-legacy-tams-second-api-key-9876543210"],
        "balance_app_id": "fixture_app",
        "balance_login_token": "fixture-legacy-tams-balance-0123456789",
        "max_retries": 2,
        "tams": {
            "apiKeys": ["fixture-legacy-tams-nested-api-key-0123456789"],
            "video_model": "123",
            "video": {"sdModel": "123", "width": 640, "height": 640, "fps": 24,
                      "modelAccessKey": "fixture-legacy-video-model-access-0123456789"},
            "video_workflow": {"templateId": "fixture_workflow", "fields": [
                {"nodeId": "1", "fieldName": "apiKey", "fieldValue": "fixture-legacy-workflow-key-0123456789"},
                {"nodeId": "2", "fieldName": "loginToken", "fieldValue": "fixture-legacy-workflow-token-0123456789"},
            ]},
            "image": {"sdModel": "123", "modelAccessKey": "fixture-legacy-image-access-0123456789"},
            "video_sizes": {"1:1": [512, 512]},
        },
    })
    return owner


_VIDEO_MODEL = "9000000000001"


def _video_row_id():
    return M._row_id("tams", _VIDEO_MODEL)


def _named_video_config(*, legacy_json=False, row_params=""):
    """视频验收链点名的 TAMS 连接带一行模型；嵌套旧凭据由单独的连接承载。"""
    lane = S.provider_defaults("tensorart_tams")
    lane.update({
        "id": "tams",
        "base_url": "https://tams.invalid/v1",
        "api_keys": ["fixture-lane-tams-generation-0123456789", "fixture-lane-tams-second-api-key-9876543210"],
        "balance_app_id": "fixture_app",
        "balance_login_token": "fixture-lane-tams-balance-0123456789",
        "max_retries": 2,
        "models": [_row(_VIDEO_MODEL, "Named video", row_params)],
        "tams": {
            "video_model": "123",
            "seed": 5,
            "video": {"sdModel": "123", "width": 640, "height": 640, "fps": 24},
            "video_sizes": {"9:16": [512, 512], "1:1": [512, 512]},
        },
    })
    config = _config(_legacy_tams_owner(), lane, chains={
        "generate_image": [],
        "generate_video": [{"provider": "tams", "model": _VIDEO_MODEL, "output": "9:16"}],
    })
    config["section_studio"] = {"selfie_video_frame_template": "中文模板…🙂", "selfie_prompt_prefix": "保留"}
    config = S.normalize(config)
    if legacy_json:
        for owner in config["providers"]:
            if owner["template_key"] == "tensorart_tams":
                owner["tams"] = json.dumps(owner["tams"], ensure_ascii=False)
    return config


def _video_test_round_trip_parameters(config):
    parameters = deepcopy(S.video_test_parameters(config, "tams"))
    parameters["provider"]["max_retries"] = 0
    parameters["provider"]["tams"]["video"].update({"width": 480, "height": 832, "fps": 16})
    parameters["provider"]["tams"]["video_sizes"]["9:16"] = [480, 832]
    parameters["chains"]["generate_video"] = [{"provider": "tams", "output": "9:16", "model": _VIDEO_MODEL}]
    parameters["section_studio"]["selfie_video_frame_template"] = ""
    return parameters


def _saved_credentials(config):
    """公开应用 ID 用于选择账户，不属于此处要收集的凭据。"""
    secrets = set()
    for owner in config["providers"]:
        source = {key: value for key, value in owner.items() if key != "balance_app_id"}
        secrets.update(M.credential_values(source))
    return secrets


def _models_config():
    owners = [
        _provider("first", models=[_row("fixture-preset-model", "Shared")], api_keys=[_KEY_A]),
        _provider("second", models=[_row("fixture-preset-model", "Shared")], api_keys=[_KEY_B, _KEY_B_SECOND]),
    ]
    config = _config(*owners, chains={"generate_image": [
        {"provider": "second", "model": "fixture-preset-model"},
        {"provider": "first", "model": "fixture-preset-model"},
    ], "generate_video": []})
    return S.normalize(config)


def _assert_no_credentials(value, config, *extra):
    text = json.dumps(value, ensure_ascii=False, default=str)
    for secret in _saved_credentials(config) | set(extra):
        assert secret not in text


def _assert_public_model_metadata(payload, config):
    public = {key: payload[key] for key in ("model_row_meta", "model_catalog")}
    assert public["model_row_meta"] == S.model_row_meta()
    assert public["model_row_meta"]["row_keys"] == ["model", "name", "params"]
    assert public["model_row_meta"]["row_keys_by_template"]["tensorart_tams"] == ["model", "name", "params", "lora_trigger_word"]
    assert public["model_row_meta"]["row_keys_by_template"]["openai_images"] == ["model", "name", "params"]
    assert "root_ref" not in public["model_row_meta"]
    catalog = public["model_catalog"]
    assert set(catalog) == {"targets", "groups", "errors"}
    assert catalog["errors"] == {}
    _assert_no_credentials(public, config)
    expected = {
        (owner["id"], row["id"])
        for owner in config["providers"]
        for row in (owner.get("models") or [])
    }
    assert {(target["provider"], target["id"]) for target in catalog["targets"]} == expected
    forbidden = {"parameters", "model_options_json", "api_keys", "base_url", "balance_login_token"}
    for target in catalog["targets"]:
        assert not forbidden.intersection(target)
    return public


class _ChunkStream:
    def __init__(self, probe):
        self.probe = probe

    async def iter_chunked(self, size):
        for chunk in self.probe.stream_chunks:
            self.probe.chunks_read += 1
            yield chunk


class _Reply:
    def __init__(self, probe):
        self.probe = probe
        self.status = probe.status
        if probe.stream_chunks is not None:
            self.content = _ChunkStream(probe)
            self.charset = "utf-8"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def text(self):
        if self.probe.fail_at == "text":
            raise RuntimeError(self.probe.error)
        return self.probe.raw if self.probe.raw is not None else json.dumps(self.probe.body)


class _NetworkProbe:
    def __init__(self):
        self.calls = []
        self.url_checks = []
        self.session_calls = 0
        self.status = 200
        self.body = {"data": [{"id": "fixture-alpha"}, {"name": "fixture-beta"}, "fixture-alpha"]}
        self.raw = None
        self.stream_chunks = None
        self.chunks_read = 0
        self.fail_at = ""
        self.error = "fixture transport failure"

    async def allow_url(self, url, policy):
        self.url_checks.append(url)
        if self.fail_at == "guard":
            raise ValueError(self.error)

    async def session(self):
        self.session_calls += 1
        if self.fail_at == "session":
            raise RuntimeError(self.error)
        return self

    def get(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        if self.fail_at == "get":
            raise RuntimeError(self.error)
        return _Reply(self)


@pytest.fixture
def models_env(monkeypatch, plugin_module, tmp_path):
    config = _models_config()
    plugin, manager = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    probe = _NetworkProbe()
    monkeypatch.setattr(plugin_module, "ensure_url_allowed", probe.allow_url)
    monkeypatch.setattr(plugin_module, "current_session", probe.session)
    return SimpleNamespace(plugin=plugin, manager=manager, config=config, probe=probe)


def _fetch_models(env, payload):
    before = deepcopy(env.manager.config)
    result = asyncio.run(env.plugin.api_fetch_models(payload))
    assert result["models"] == ["fixture-alpha", "fixture-beta"]
    _assert_no_credentials(result, before, _DRAFT_KEY)
    assert env.manager.saved == []
    assert env.manager.config == before
    return result


def _reject_models(env, payload):
    before = deepcopy(env.manager.config)
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(env.plugin.api_fetch_models(payload))
    assert exc.value.status_code in {400, 422}
    _assert_no_credentials(str(exc.value.detail), before, _DRAFT_KEY)
    assert env.probe.calls == []
    assert env.probe.session_calls == 0
    assert env.manager.saved == []
    assert env.manager.config == before


@pytest.mark.parametrize(("template", "feature", "video_mode"), [
    ("openai_images", "generate_image", ""),
    ("openai_chat", "generate_image", ""),
    ("tensorart_tams", "generate_image", ""),
    ("tensorart_tams", "generate_video", "keyframe"),
])
def test_rootless_connection_hosts_named_targets_without_connection_level_model(monkeypatch, plugin_module, tmp_path, template, feature, video_mode):
    config = S.normalize(_config(
        _provider("rootless", template, models=[_row("9000000000001", "Only named")],
                  model="", extra_body={}, tams={}),
        chains={feature: [{"provider": "rootless", "model": "9000000000001"}]},
    ))
    owner = config["providers"][0]
    # 连接不再自带默认模型，模型只存在于连接下的模型行里；
    # 旧连接级 model 字段既不读也不清（这里是调用方写入的空串），保留原样。
    assert owner["model"] == ""
    assert owner["models"][0]["model"] == "9000000000001"
    assert config["chains"][feature][0]["model"] == "9000000000001"
    plugin, _ = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    plugin._registry = SimpleNamespace(get_settings=lambda provider_id: SimpleNamespace(**owner))
    monkeypatch.setattr(plugin, "_model_available", lambda current_feature: {"rootless"})
    snapshot = M.snapshot_for_preset(owner, owner["models"][0], feature)
    _assert_no_credentials(snapshot.as_dict(), config)
    named = plugin_module.ChainItem("rootless", model="9000000000001", model_options_json=snapshot.payload_json)
    assert plugin._target_usable(feature, named, video_mode=video_mode)
    # 缺 model 的链项在解析层就被拒；@root 与 model_preset 不再是特殊写法。
    with pytest.raises(ValueError):
        parse_chain_item({"provider": "rootless"})
    assert parse_chain_item({"provider": "rootless", "model": "@root"}).model == "@root"
    assert parse_chain_item(
        {"provider": "rootless", "model": "9000000000001", "model_preset": "only_named"}
    ).model == "9000000000001"


@pytest.mark.parametrize(("handler", "method", "route"), [
    ("api_config", "GET", "/aiimg/config"),
    ("api_save_config", "PUT", "/aiimg/config"),
    ("api_video_test_config", "GET", "/aiimg/config/video_test"),
    ("api_save_video_test_config", "PUT", "/aiimg/config/video_test"),
    ("api_fetch_models", "POST", "/aiimg/models"),
])
def test_sensitive_api_routes_keep_explicit_authentication(handler, method, route):
    source = Path(__file__).resolve().parents[1] / "main.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    declarations = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.AsyncFunctionDef) or node.name != handler:
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call) or not isinstance(decorator.func, ast.Attribute):
                continue
            if decorator.func.attr == "api":
                declarations.append({kw.arg: kw.value for kw in decorator.keywords})
    assert len(declarations) == 1
    declaration = declarations[0]
    assert ast.literal_eval(declaration["method"]) == method
    assert ast.literal_eval(declaration["path"]) == route
    assert isinstance(declaration["auth"], ast.Constant) and declaration["auth"].value is True


@pytest.mark.parametrize("lite", [False, True])
def test_config_get_exposes_credential_free_model_metadata(monkeypatch, plugin_module, tmp_path, lite):
    config = _named_video_config()
    plugin, manager = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    result = asyncio.run(plugin.api_config(lite=lite))
    public = _assert_public_model_metadata(result, config)
    _assert_no_credentials(result["config"], config)
    target = next(row for row in public["model_catalog"]["targets"] if row["provider"] == "tams")
    assert (target["id"], target["name"], target["model"]) == (_video_row_id(), "Named video", _VIDEO_MODEL)
    assert "model_legacy_issues" not in result
    lane = result["config"]["providers"][-1]
    # 页面只看得到公开的模型行，不再有默认预设指针。
    assert lane["models"] == [{"model": _VIDEO_MODEL, "name": "Named video", "lora_trigger_word": ""}]
    assert "default_video_preset" not in lane
    assert "model_presets" not in lane
    assert manager.saved == []


def test_successful_config_put_renames_preset_without_rebinding_pointer_or_credentials(monkeypatch, plugin_module, tmp_path):
    config = _named_video_config()
    before = deepcopy(config)
    plugin, manager = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    current = asyncio.run(plugin.api_config(lite=True))
    owners = deepcopy(current["config"]["providers"])
    owners[-1]["models"][0]["name"] = "Renamed video"
    owners[-1]["models"][0]["lora_trigger_word"] = "<qwen-style>"
    result = asyncio.run(plugin.api_save_config({"revision": current["revision"], "config": {"providers": owners}}))
    public = _assert_public_model_metadata(result, before)
    _assert_no_credentials(result["config"], before)
    target = next(row for row in public["model_catalog"]["targets"] if row["provider"] == "tams")
    assert (target["id"], target["name"]) == (_video_row_id(), "Renamed video")
    expected = deepcopy(before)
    expected["providers"][-1]["models"][0]["name"] = "Renamed video"
    expected["providers"][-1]["models"][0]["lora_trigger_word"] = "<qwen-style>"
    assert result["config"]["providers"][-1]["models"][0]["lora_trigger_word"] == "<qwen-style>"
    assert manager.config["providers"] == expected["providers"]
    assert manager.config["chains"] == before["chains"]
    assert result["revision"] == S.revision(manager.config)
    assert config == before
    assert len(manager.saved) == 1


def test_config_put_allows_same_names_cross_connection_and_canonicalizes_new_references(models_env):
    env = models_env
    before = deepcopy(env.config)
    current = asyncio.run(env.plugin.api_config(lite=True))
    owners = deepcopy(current["config"]["providers"])
    # 同名别名只要求单条连接内唯一，跨连接同名是允许的；链引用按别名写，保存时规范化成模型 ID。
    chains = {"generate_image": [
        {"provider": "second", "model": "Shared"},
        {"provider": "first", "model": "shared"},
    ], "generate_video": []}
    result = asyncio.run(env.plugin.api_save_config({
        "revision": current["revision"], "config": {"providers": owners, "chains": chains},
    }))
    public = _assert_public_model_metadata(result, before)
    assert {(row["provider"], row["id"]) for row in public["model_catalog"]["targets"]} == {
        ("first", M._row_id("first", "fixture-preset-model")),
        ("second", M._row_id("second", "fixture-preset-model")),
    }
    assert [item["model"] for item in env.manager.config["chains"]["generate_image"]] == [
        "fixture-preset-model", "fixture-preset-model",
    ]
    assert [owner["models"] for owner in env.manager.config["providers"]] == [owner["models"] for owner in before["providers"]]
    assert [owner["api_keys"] for owner in env.manager.config["providers"]] == [owner["api_keys"] for owner in before["providers"]]
    assert env.probe.calls == []
    assert len(env.manager.saved) == 1


@pytest.mark.parametrize("invalid", ["local_duplicate", "foreign_connection_row", "unknown_named_ref"])
def test_config_put_rejects_invalid_new_model_bindings_without_a_write(models_env, invalid):
    env = models_env
    before = deepcopy(env.config)
    current = asyncio.run(env.plugin.api_config(lite=True))
    owners = deepcopy(current["config"]["providers"])
    changes = {"providers": owners}
    if invalid == "local_duplicate":
        # 同一条连接里别名（大小写不敏感）重复。
        owners[0]["models"].append(_row("fixture-other-model", "shared"))
    elif invalid == "foreign_connection_row":
        # 链选了另一条连接才有的模型行。
        owners[1]["models"].append(_row("fixture-second-only", "Second only"))
        changes["chains"] = {"generate_image": [{"provider": "first", "model": "Second only"}]}
    else:
        changes["chains"] = {"generate_image": [{"provider": "second", "model": "missing"}]}
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(env.plugin.api_save_config({"revision": current["revision"], "config": changes}))
    assert exc.value.status_code == 422
    _assert_no_credentials(str(exc.value.detail), before)
    assert env.manager.saved == []
    assert env.manager.config == before
    assert env.probe.calls == []


@pytest.mark.parametrize("key_kind", ["omitted", "primary_mask", "secondary_mask"])
@pytest.mark.parametrize("root", [_ROOT, "https://model-owner.invalid/draft-path"])
@pytest.mark.parametrize("address_field", ["base_url", "server_url"])
def test_models_discovery_recovers_only_requested_owner_key_at_same_origin(models_env, key_kind, root, address_field):
    env = models_env
    payload = {"provider": "second", address_field: root}
    expected = _KEY_B
    if key_kind == "primary_mask":
        payload["api_key"] = S.mask_key(_KEY_B)
    elif key_kind == "secondary_mask":
        payload["api_key"] = S.mask_key(_KEY_B_SECOND)
        expected = _KEY_B_SECOND
    _fetch_models(env, payload)
    assert len(env.probe.calls) == 1
    call = env.probe.calls[0]
    assert call["headers"] == {"Authorization": f"Bearer {expected}"}
    assert call["url"] == root.rstrip("/") + "/models"
    assert call["allow_redirects"] is False
    assert env.probe.url_checks == [call["url"]]
    assert env.probe.session_calls == 1


@pytest.mark.parametrize("owner_id", ["first", "second"])
def test_models_discovery_colliding_masks_never_cross_owner(models_env, owner_id):
    env = models_env
    env.config["providers"][0]["api_keys"] = [_COLLISION_A]
    env.config["providers"][1]["api_keys"] = [_COLLISION_B]
    mask = S.mask_key(_COLLISION_A)
    assert mask == S.mask_key(_COLLISION_B)
    _fetch_models(env, {"provider": owner_id, "base_url": _ROOT, "api_key": mask})
    expected = _COLLISION_A if owner_id == "first" else _COLLISION_B
    assert env.probe.calls[0]["headers"] == {"Authorization": f"Bearer {expected}"}


@pytest.mark.parametrize("api_key", [None, S.mask_key(_KEY_A), S.mask_key(_KEY_B)])
def test_models_discovery_without_owner_does_not_pick_first_same_origin_account(models_env, api_key):
    payload = {"base_url": _ROOT}
    if api_key is not None:
        payload["api_key"] = api_key
    _reject_models(models_env, payload)


@pytest.mark.parametrize("owner_id", ["unknown", ""])
@pytest.mark.parametrize("api_key", [None, S.mask_key(_KEY_B)])
def test_models_discovery_unknown_owner_cannot_recover_saved_credentials(models_env, owner_id, api_key):
    payload = {"provider": owner_id, "base_url": _ROOT}
    if api_key is not None:
        payload["api_key"] = api_key
    _reject_models(models_env, payload)


@pytest.mark.parametrize("api_key", [S.mask_key(_KEY_A), S.mask_key(_DRAFT_KEY)])
def test_models_discovery_foreign_or_unknown_mask_never_becomes_a_request_key(models_env, api_key):
    _reject_models(models_env, {"provider": "second", "base_url": _ROOT, "api_key": api_key})


@pytest.mark.parametrize("root", [
    "https://changed-owner.invalid/v1",
    "http://model-owner.invalid/v1",
    "https://model-owner.invalid:9443/v1",
])
@pytest.mark.parametrize("api_key", [None, S.mask_key(_KEY_B)])
def test_models_discovery_changed_origin_requires_explicit_unmasked_key(models_env, root, api_key):
    payload = {"provider": "second", "base_url": root}
    if api_key is not None:
        payload["api_key"] = api_key
    _reject_models(models_env, payload)


@pytest.mark.parametrize("owner_id", [None, "second"])
def test_models_discovery_explicit_draft_key_is_nonpersistent_and_does_not_unmask_owner(models_env, owner_id):
    payload = {"base_url": "https://changed-owner.invalid/draft", "api_key": _DRAFT_KEY}
    if owner_id is not None:
        payload["provider"] = owner_id
    _fetch_models(models_env, payload)
    assert models_env.probe.calls[0]["headers"] == {"Authorization": f"Bearer {_DRAFT_KEY}"}
    assert models_env.probe.calls[0]["allow_redirects"] is False


@pytest.mark.parametrize("stage", ["guard", "session", "get", "text"])
@pytest.mark.parametrize("key_kind", ["saved", "draft"])
def test_models_discovery_external_exceptions_never_echo_credentials(models_env, stage, key_kind, caplog):
    caplog.set_level("DEBUG")
    env = models_env
    key = _KEY_B if key_kind == "saved" else _DRAFT_KEY
    payload = {"provider": "second", "base_url": _ROOT}
    if key_kind == "draft":
        payload["api_key"] = key
    before = deepcopy(env.manager.config)
    env.probe.fail_at = stage
    env.probe.error = f"untrusted transport failure with Authorization: Bearer {key}"
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(env.plugin.api_fetch_models(payload))
    assert exc.value.status_code == (400 if stage == "guard" else 502)
    _assert_no_credentials(str(exc.value.detail), before, key)
    _assert_no_credentials(caplog.text, before, key)
    assert env.manager.saved == []
    assert env.manager.config == before


def test_models_discovery_http_failure_body_does_not_echo_key(models_env):
    env = models_env
    env.probe.status = 503
    env.probe.raw = f"upstream failure with Bearer {_KEY_B}"
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(env.plugin.api_fetch_models({"provider": "second", "base_url": _ROOT}))
    assert exc.value.status_code == 502
    _assert_no_credentials(str(exc.value.detail), env.config)
    assert env.manager.saved == []


@pytest.mark.parametrize("legacy_json", [False, True])
def test_video_test_get_is_only_revision_owner_and_whitelisted_projection(monkeypatch, plugin_module, tmp_path, legacy_json):
    config = _named_video_config(legacy_json=legacy_json)
    plugin, manager = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    result = asyncio.run(plugin.api_video_test_config("tams"))
    assert set(result) == {"revision", "provider", "parameters"}
    assert result == {"revision": S.revision(config), "provider": "tams", "parameters": S.video_test_parameters(config, "tams")}
    assert set(result["parameters"]) == {"provider", "chains", "section_studio"}
    _assert_no_credentials(result, config)
    assert manager.saved == []


@pytest.mark.parametrize("with_row_params", [False, True])
def test_video_test_lane_only_edits_shared_provider_parameters(monkeypatch, plugin_module, tmp_path, with_row_params):
    # 视频验收只改连接上的共用参数；视频链点名的模型行若自己写了参数，验收接口改不动它。
    config = _named_video_config(row_params='{"seed": 7}' if with_row_params else "")
    before = deepcopy(config)
    plugin, manager = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    request = asyncio.run(plugin.api_video_test_config("tams"))
    request["parameters"]["provider"]["max_retries"] = 0
    if with_row_params:
        with pytest.raises(_HTTPException) as exc:
            asyncio.run(plugin.api_save_video_test_config(request))
        assert exc.value.status_code == 422
        assert "模型行" in str(exc.value.detail)
        _assert_no_credentials(str(exc.value.detail), before)
        assert manager.saved == []
        assert manager.config == before
        return
    result = asyncio.run(plugin.api_save_video_test_config(request))
    assert result["revision"] != S.revision(before)
    assert manager.config["providers"][-1]["max_retries"] == 0
    assert manager.config["providers"][:-1] == before["providers"][:-1]
    assert manager.config["providers"][-1]["models"] == before["providers"][-1]["models"]
    _assert_no_credentials(result, before)
    assert len(manager.saved) == 1


@pytest.mark.parametrize("legacy_json", [False, True])
def test_video_test_round_trip_restores_entire_revision_and_all_credentials(monkeypatch, plugin_module, tmp_path, legacy_json):
    config = _named_video_config(legacy_json=legacy_json)
    before = deepcopy(config)
    plugin, manager = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    original = asyncio.run(plugin.api_video_test_config("tams"))
    entered = asyncio.run(plugin.api_save_video_test_config({
        "revision": original["revision"], "provider": "tams",
        "parameters": _video_test_round_trip_parameters(config),
    }))
    assert set(entered) == {"revision", "provider", "parameters"}
    assert entered["revision"] != original["revision"]
    assert manager.config["chains"]["generate_video"] == [
        {"provider": "tams", "output": "9:16", "model": _VIDEO_MODEL},
    ]
    assert manager.config["providers"][:-1] == before["providers"][:-1]
    for name in ("api_keys", "balance_app_id", "balance_login_token", "models"):
        assert manager.config["providers"][-1][name] == before["providers"][-1][name]
    original_tams = before["providers"][0]["tams"]
    entered_tams = manager.config["providers"][0]["tams"]
    if legacy_json:
        original_tams, entered_tams = json.loads(original_tams), json.loads(entered_tams)
    assert entered_tams["apiKeys"] == original_tams["apiKeys"]
    assert entered_tams["image"]["modelAccessKey"] == original_tams["image"]["modelAccessKey"]
    assert entered_tams["video"]["modelAccessKey"] == original_tams["video"]["modelAccessKey"]
    assert entered_tams["video_workflow"] == original_tams["video_workflow"]
    assert _saved_credentials(manager.config) == _saved_credentials(before)
    noop = asyncio.run(plugin.api_save_video_test_config(deepcopy(entered)))
    assert noop == entered
    assert len(manager.saved) == 1
    restored = asyncio.run(plugin.api_save_video_test_config({
        "revision": entered["revision"], "provider": "tams", "parameters": original["parameters"],
    }))
    assert restored == original
    assert manager.config == before
    assert restored["revision"] == S.revision(before)
    assert config == before
    assert len(manager.saved) == 2
    _assert_no_credentials(entered, before)
    _assert_no_credentials(restored, before)


@pytest.mark.parametrize("field", ["snapshot", "params", "api_key", "api_keys", "models", "alias_order", "config", "provider_bindings"])
def test_video_test_put_rejects_additional_top_level_fields(monkeypatch, plugin_module, tmp_path, field):
    config = _named_video_config()
    before = deepcopy(config)
    plugin, manager = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    request = asyncio.run(plugin.api_video_test_config("tams"))
    request[field] = {"tams": "tams"} if field == "provider_bindings" else {"api_key": _DRAFT_KEY}
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(plugin.api_save_video_test_config(request))
    assert exc.value.status_code == 422
    _assert_no_credentials(str(exc.value.detail), before, _DRAFT_KEY)
    assert manager.saved == []
    assert manager.config == before


@pytest.mark.parametrize("field", ["revision", "provider", "parameters"])
def test_video_test_put_requires_all_three_declared_fields(monkeypatch, plugin_module, tmp_path, field):
    config = _named_video_config()
    plugin, manager = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    request = asyncio.run(plugin.api_video_test_config("tams"))
    del request[field]
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(plugin.api_save_video_test_config(request))
    assert exc.value.status_code == 422
    assert manager.saved == []


@pytest.mark.parametrize(("path", "value"), [
    (("provider", "api_keys"), [_DRAFT_KEY]),
    (("provider", "balance_login_token"), _DRAFT_KEY),
    (("provider", "models"), [{"api_key": _DRAFT_KEY}]),
    (("provider", "alias_order"), {"9000000000001": 1}),
    (("provider", "parameters"), {"api_key": _DRAFT_KEY}),
    (("provider", "snapshot"), {"api_key": _DRAFT_KEY}),
    (("provider", "tams", "image"), {"modelAccessKey": _DRAFT_KEY}),
    (("provider", "tams", "video"), {"modelAccessKey": _DRAFT_KEY}),
    (("provider", "tams", "video_workflow"), {"apiKey": _DRAFT_KEY}),
    (("chains", "generate_video"), [{"provider": "tams", "model": _VIDEO_MODEL, "model_options_json": _DRAFT_KEY}]),
])
def test_video_test_put_rejects_nested_key_snapshot_or_parameter_injection(monkeypatch, plugin_module, tmp_path, path, value):
    config = _named_video_config()
    before = deepcopy(config)
    plugin, manager = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    request = {"revision": S.revision(config), "provider": "tams", "parameters": _video_test_round_trip_parameters(config)}
    target = request["parameters"]
    for field in path[:-1]:
        target = target.setdefault(field, {})
    target[path[-1]] = value
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(plugin.api_save_video_test_config(request))
    assert exc.value.status_code == 422
    _assert_no_credentials(str(exc.value.detail), before, _DRAFT_KEY)
    assert manager.saved == []
    assert manager.config == before


@pytest.mark.parametrize("blocker", ["stale_revision", "active_generation", "active_recovery"])
def test_video_test_put_keeps_revision_and_busy_guards_for_named_config(monkeypatch, plugin_module, tmp_path, blocker):
    config = _named_video_config()
    before = deepcopy(config)
    plugin, manager = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    request = {"revision": S.revision(config), "provider": "tams", "parameters": _video_test_round_trip_parameters(config)}
    if blocker == "stale_revision":
        request["revision"] = "stale"
    elif blocker == "active_generation":
        plugin._store = SimpleNamespace(count_active=lambda: 1)
    else:
        plugin._recovery_tasks = {"fixture-paid-video": object()}
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(plugin.api_save_video_test_config(request))
    assert exc.value.status_code == 409
    assert manager.saved == []
    assert manager.config == before


def test_ordinary_config_put_keeps_explicit_full_key_token_and_nested_replacement(monkeypatch, plugin_module, tmp_path):
    config = _named_video_config()
    before = deepcopy(config)
    plugin, manager = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    current = asyncio.run(plugin.api_config(lite=True))
    owners = deepcopy(current["config"]["providers"])
    # 带嵌套 TAMS 凭据的连接（providers[0]）手工换 Key，模型行本身走 providers[-1]。
    owner = owners[0]
    owner["api_keys"] = [_DRAFT_KEY]
    owner["balance_login_token"] = "fixture-new-explicit-login-token-00000000"
    owner["tams"]["video"]["modelAccessKey"] = "fixture-new-explicit-video-key-00000000"
    result = asyncio.run(plugin.api_save_config({"revision": current["revision"], "config": {"providers": owners}}))
    saved = manager.config["providers"][0]
    assert saved["api_keys"] == [_DRAFT_KEY]
    assert saved["balance_login_token"] == owner["balance_login_token"]
    assert saved["tams"]["video"]["modelAccessKey"] == owner["tams"]["video"]["modelAccessKey"]
    assert manager.config["providers"][1:] == before["providers"][1:]
    saved_lane = manager.config["providers"][-1]
    assert saved_lane["models"] == before["providers"][-1]["models"]
    assert "default_video_preset" not in saved_lane
    _assert_no_credentials(result["config"], manager.config)
    _assert_public_model_metadata(result, manager.config)
    assert len(manager.saved) == 1



def _collision_video_config(*, legacy_json=False):
    config = _named_video_config(legacy_json=legacy_json)
    # 复制带嵌套 TAMS 凭据的那条连接（providers[0]），造一个尾部掩码相同的另一账号。
    source = config["providers"][0]
    other = deepcopy(source)
    other["id"] = "other_tams"
    other["api_keys"] = [key.replace("fixture-", "fixture-other-", 1) for key in other["api_keys"]]
    other["balance_login_token"] = other["balance_login_token"].replace("fixture-", "fixture-other-", 1)
    tams = json.loads(other["tams"]) if legacy_json else other["tams"]
    tams["apiKeys"] = [key.replace("fixture-", "fixture-other-", 1) for key in tams["apiKeys"]]
    for kind in ("image", "video"):
        tams[kind]["modelAccessKey"] = tams[kind]["modelAccessKey"].replace("fixture-", "fixture-other-", 1)
    for field in tams["video_workflow"]["fields"]:
        field["fieldValue"] = field["fieldValue"].replace("fixture-", "fixture-other-", 1)
    other["tams"] = json.dumps(tams, ensure_ascii=False) if legacy_json else tams
    config["providers"].insert(0, other)
    source_secrets = _saved_credentials({"providers": [source]})
    other_secrets = _saved_credentials({"providers": [other]})
    assert source_secrets != other_secrets
    assert {S.mask_key(key) for key in source_secrets} == {S.mask_key(key) for key in other_secrets}
    return config


def _rename_owner_references(config, source_id, destination_id):
    for owner in config["providers"]:
        if owner["id"] == source_id:
            owner["id"] = destination_id
    for entries in config.get("chains", {}).values():
        if not isinstance(entries, list):
            continue
        for index, entry in enumerate(entries):
            if isinstance(entry, dict) and entry.get("provider") == source_id:
                entry["provider"] = destination_id
            elif entry == source_id:
                entries[index] = destination_id


def _binding_payload(plugin, source_id, destination_id, *, base_url=None):
    current = asyncio.run(plugin.api_config(lite=True))
    incoming = {key: deepcopy(current["config"][key]) for key in ("providers", "chains")}
    _rename_owner_references(incoming, source_id, destination_id)
    if base_url is not None:
        next(owner for owner in incoming["providers"] if owner["id"] == destination_id)["base_url"] = base_url
    return {"revision": current["revision"], "config": incoming,
            "provider_bindings": {destination_id: source_id}}


def _assert_bindings_are_transient(manager, result):
    for saved in [manager.config, *manager.saved, result["config"]]:
        assert "provider_bindings" not in saved


@pytest.mark.parametrize("legacy_json", [False, True])
@pytest.mark.parametrize("change_path", [False, True])
def test_provider_bindings_rename_restores_exact_owner_and_nested_tams_credentials(monkeypatch, plugin_module, tmp_path, legacy_json, change_path):
    config = _collision_video_config(legacy_json=legacy_json)
    before = deepcopy(config)
    plugin, manager = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    new_root = "https://example.invalid/renamed-path" if change_path else None
    payload = _binding_payload(plugin, "tams", "renamed_tams", base_url=new_root)
    if change_path:
        # 改名同时换地址时，页面还在回传原账号的凭据掩码；产品要求明确填写新凭据，拒绝静默搬运。
        with pytest.raises(_HTTPException) as exc:
            asyncio.run(plugin.api_save_config(payload))
        assert exc.value.status_code == 422
        assert "请明确填写新凭据" in str(exc.value.detail)
        _assert_no_credentials(str(exc.value.detail), before)
        assert manager.saved == []
        assert manager.config == before
        return
    result = asyncio.run(plugin.api_save_config(payload))
    expected = deepcopy(before)
    _rename_owner_references(expected, "tams", "renamed_tams")
    expected = S.normalize(expected)
    assert manager.config == expected
    assert config == before
    assert all(owner["id"] != "tams" for owner in manager.config["providers"])
    renamed = manager.config["providers"][-1]
    assert renamed["models"][0]["model"] == _VIDEO_MODEL
    assert renamed["models"][0]["name"] == "Named video"
    assert "default_video_preset" not in renamed
    assert manager.config["chains"]["generate_video"][0]["provider"] == "renamed_tams"
    assert manager.config["chains"]["generate_video"][0]["model"] == _VIDEO_MODEL
    _assert_no_credentials(result["config"], before)
    _assert_public_model_metadata(result, manager.config)
    _assert_bindings_are_transient(manager, result)
    assert result["revision"] == S.revision(manager.config)
    assert len(manager.saved) == 1


@pytest.mark.parametrize("bindings", [{}, {"first": "first", "second": "second"}])
def test_provider_bindings_empty_or_identity_maps_preserve_owner_credentials(models_env, bindings):
    env = models_env
    before = deepcopy(env.config)
    current = asyncio.run(env.plugin.api_config(lite=True))
    result = asyncio.run(env.plugin.api_save_config({
        "revision": current["revision"], "provider_bindings": bindings,
        "config": {"providers": current["config"]["providers"]},
    }))
    assert env.manager.config == before
    _assert_public_model_metadata(result, before)
    _assert_bindings_are_transient(env.manager, result)
    assert env.probe.calls == []
    assert len(env.manager.saved) == 1


def test_provider_bindings_identity_map_keeps_colliding_nested_tams_owners_distinct(monkeypatch, plugin_module, tmp_path):
    config = _collision_video_config()
    before = deepcopy(config)
    plugin, manager = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    current = asyncio.run(plugin.api_config(lite=True))
    bindings = {owner["id"]: owner["id"] for owner in config["providers"]}
    result = asyncio.run(plugin.api_save_config({
        "revision": current["revision"], "provider_bindings": bindings,
        "config": {"providers": current["config"]["providers"]},
    }))
    assert manager.config == S.normalize(before)
    _assert_no_credentials(result["config"], before)
    _assert_bindings_are_transient(manager, result)
    assert len(manager.saved) == 1


def test_provider_rename_without_binding_cannot_globally_unmask_saved_tams_credentials(monkeypatch, plugin_module, tmp_path):
    config = _collision_video_config()
    before = deepcopy(config)
    plugin, manager = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    payload = _binding_payload(plugin, "tams", "renamed_tams")
    del payload["provider_bindings"]
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(plugin.api_save_config(payload))
    assert exc.value.status_code == 422
    _assert_no_credentials(str(exc.value.detail), before)
    assert manager.saved == []
    assert manager.config == before


@pytest.mark.parametrize("invalid", [
    "unknown_source", "missing_destination", "duplicate_source", "destination_other_account", "old_source_retained",
])
def test_provider_bindings_invalid_account_topology_is_rejected_before_any_write(models_env, invalid):
    env = models_env
    before = deepcopy(env.config)
    payload = _binding_payload(env.plugin, "second", "renamed_second")
    incoming = payload["config"]
    if invalid == "unknown_source":
        payload["provider_bindings"] = {"renamed_second": "absent"}
    elif invalid == "missing_destination":
        incoming["providers"] = [deepcopy(before["providers"][1])]
        incoming["chains"] = deepcopy(before["chains"])
        payload["provider_bindings"] = {"ghost": "first"}
    elif invalid == "duplicate_source":
        _rename_owner_references(incoming, "first", "renamed_first")
        payload["provider_bindings"] = {"renamed_first": "first", "renamed_second": "first"}
    elif invalid == "destination_other_account":
        replacement = deepcopy(before["providers"][0])
        replacement["id"] = "second"
        incoming["providers"] = [replacement]
        incoming["chains"] = deepcopy(before["chains"])
        payload["provider_bindings"] = {"second": "first"}
    else:
        incoming["providers"].append(deepcopy(before["providers"][1]))
    for owner in incoming["providers"]:
        owner["api_keys"] = [_DRAFT_KEY + "-" + owner["id"]]
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(env.plugin.api_save_config(payload))
    assert exc.value.status_code == 422
    _assert_no_credentials(str(exc.value.detail), before, _DRAFT_KEY)
    assert env.manager.saved == []
    assert env.manager.config == before
    assert env.probe.calls == []


def test_provider_bindings_direct_swap_tells_user_to_use_a_temporary_name(models_env):
    env = models_env
    before = deepcopy(env.config)
    current = asyncio.run(env.plugin.api_config(lite=True))
    incoming = {key: deepcopy(current["config"][key]) for key in ("providers", "chains")}
    swapped = {"first": "second", "second": "first"}
    # 两条连接直接互换 ID：A 顶 B 的名字，B 顶 A 的名字。
    for owner in incoming["providers"]:
        if owner["id"] in swapped:
            owner["id"] = swapped[owner["id"]]
    for entries in incoming["chains"].values():
        for entry in entries:
            if isinstance(entry, dict) and entry.get("provider") in swapped:
                entry["provider"] = swapped[entry["provider"]]
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(env.plugin.api_save_config({
            "revision": current["revision"], "config": incoming,
            "provider_bindings": {"second": "first", "first": "second"},
        }))
    assert exc.value.status_code == 422
    detail = str(exc.value.detail)
    # 互换要给出分两步改的办法，不能只说「ID 已被占用」，否则用户不知道从哪下手。
    assert "互换了名字" in detail and "临时名" in detail
    assert "已被另一个已保存账户占用" not in detail
    assert env.manager.saved == []
    assert env.manager.config == before


def test_broken_chain_still_blocks_generation_with_actionable_message(monkeypatch, plugin_module, tmp_path):
    config = _models_config()
    config["chains"]["generate_image"] = [{"provider": "ghost", "model": "fixture-preset-model"}]
    config = S.normalize(config)
    plugin, _ = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    with pytest.raises(plugin_module.models_mod.ModelSelectionError) as exc:
        plugin._select_model_chain("generate_image", [])
    text = str(exc.value)
    # 保存可以先把失效链项留着，但出图时必须停下来说清楚去哪儿修。
    assert "功能链需要先修好" in text
    assert "不在这个连接里" in text


@pytest.mark.parametrize("bindings", ["first", ["first"], {"second": []}, {"second": None}])
def test_provider_bindings_require_a_mapping_of_existing_source_ids(models_env, bindings):
    env = models_env
    before = deepcopy(env.config)
    current = asyncio.run(env.plugin.api_config(lite=True))
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(env.plugin.api_save_config({
            "revision": current["revision"], "provider_bindings": bindings,
            "config": {"providers": current["config"]["providers"]},
        }))
    assert exc.value.status_code == 422
    assert env.manager.saved == []
    assert env.manager.config == before


@pytest.mark.parametrize("key_kind", ["omitted", "masked"])
def test_provider_bindings_changed_origin_cannot_recover_masked_or_omitted_key(models_env, key_kind):
    env = models_env
    before = deepcopy(env.config)
    payload = _binding_payload(env.plugin, "second", "renamed_second", base_url="https://changed-owner.invalid/v1")
    renamed = next(owner for owner in payload["config"]["providers"] if owner["id"] == "renamed_second")
    if key_kind == "omitted":
        renamed.pop("api_keys", None)
        result = asyncio.run(env.plugin.api_save_config(payload))
        saved = next(owner for owner in env.manager.config["providers"] if owner["id"] == "renamed_second")
        assert saved["api_keys"] == []
        assert not M.credential_values(saved).intersection(M.credential_values(before["providers"][1]))
        assert saved["base_url"] == "https://changed-owner.invalid/v1"
        assert len(env.manager.saved) == 1
        assert env.manager.config["providers"][0] == before["providers"][0]
        assert env.config == before
        assert result["revision"] == S.revision(env.manager.config)
        _assert_bindings_are_transient(env.manager, result)
    else:
        with pytest.raises(_HTTPException) as exc:
            asyncio.run(env.plugin.api_save_config(payload))
        assert exc.value.status_code == 422
        _assert_no_credentials(str(exc.value.detail), before)
        assert env.manager.saved == []
        assert env.manager.config == before
    assert env.probe.calls == []


def test_provider_bindings_changed_origin_accepts_explicit_full_replacement_key(models_env):
    env = models_env
    before = deepcopy(env.config)
    payload = _binding_payload(env.plugin, "second", "renamed_second", base_url="https://changed-owner.invalid/v1")
    renamed = next(owner for owner in payload["config"]["providers"] if owner["id"] == "renamed_second")
    renamed["api_keys"] = [_DRAFT_KEY]
    result = asyncio.run(env.plugin.api_save_config(payload))
    saved = next(owner for owner in env.manager.config["providers"] if owner["id"] == "renamed_second")
    assert saved["api_keys"] == [_DRAFT_KEY]
    assert saved["base_url"] == "https://changed-owner.invalid/v1"
    assert [(row["model"], row["name"]) for row in saved["models"]] == [
        (row["model"], row["name"]) for row in before["providers"][1]["models"]
    ]
    assert "default_image_preset" not in saved
    assert "model_presets" not in saved
    _assert_no_credentials(result["config"], before, _DRAFT_KEY)
    _assert_public_model_metadata(result, env.manager.config)
    _assert_bindings_are_transient(env.manager, result)
    assert env.probe.calls == []
    assert len(env.manager.saved) == 1


def test_provider_bindings_are_rejected_for_chain_only_scope(models_env):
    env = models_env
    before = deepcopy(env.config)
    current = asyncio.run(env.plugin.api_config(lite=True))
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(env.plugin.api_save_config({
            "revision": current["revision"], "provider_bindings": {"first": "first"},
            "config": {"chains": {"generate_image": [{"provider": "first", "model": "fixture-preset-model"}]}},
        }))
    assert exc.value.status_code == 422
    assert env.manager.saved == []
    assert env.manager.config == before


def test_chain_only_scope_still_saves_without_provider_bindings(models_env):
    env = models_env
    before = deepcopy(env.config)
    current = asyncio.run(env.plugin.api_config(lite=True))
    result = asyncio.run(env.plugin.api_save_config({
        "revision": current["revision"],
        "config": {"chains": {"generate_image": [{"provider": "first", "model": "shared"}]}},
    }))
    assert env.manager.config["providers"] == before["providers"]
    assert env.manager.config["chains"]["generate_image"][0]["model"] == "fixture-preset-model"
    _assert_public_model_metadata(result, before)
    _assert_bindings_are_transient(env.manager, result)
    assert env.probe.calls == []
    assert len(env.manager.saved) == 1


def test_provider_bindings_save_all_is_atomic_when_new_named_chain_is_invalid(models_env):
    env = models_env
    before = deepcopy(env.config)
    payload = _binding_payload(env.plugin, "second", "renamed_second")
    payload["config"]["chains"]["generate_image"] = [{"provider": "renamed_second", "model": "missing"}]
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(env.plugin.api_save_config(payload))
    assert exc.value.status_code == 422
    assert env.manager.saved == []
    assert env.manager.config == before
    assert env.probe.calls == []


def test_provider_bindings_stale_revision_does_not_restore_or_move_an_account(models_env):
    env = models_env
    before = deepcopy(env.config)
    payload = _binding_payload(env.plugin, "second", "renamed_second")
    payload["revision"] = "stale"
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(env.plugin.api_save_config(payload))
    assert exc.value.status_code == 409
    assert env.manager.saved == []
    assert env.manager.config == before


def test_provider_bindings_concurrent_cas_allows_only_one_saved_rename(models_env):
    env = models_env
    before = deepcopy(env.config)
    first_payload = _binding_payload(env.plugin, "second", "renamed_a")
    second_payload = _binding_payload(env.plugin, "second", "renamed_b")

    async def exercise():
        entered = asyncio.Event()
        release = asyncio.Event()
        update = env.manager.update_plugin_config

        async def delayed_update(*args, **kwargs):
            entered.set()
            await release.wait()
            return await update(*args, **kwargs)

        env.manager.update_plugin_config = delayed_update
        first = asyncio.create_task(env.plugin.api_save_config(first_payload))
        observer = asyncio.create_task(entered.wait())
        second = None
        finished = False
        try:
            done, _ = await asyncio.wait({first, observer}, timeout=3, return_when=asyncio.FIRST_COMPLETED)
            if first in done and not entered.is_set():
                first.result()
                pytest.fail("A valid provider rename did not reach the fake config save")
            assert entered.is_set(), "A valid config save stalled before the fake manager"
            second = asyncio.create_task(env.plugin.api_save_config(second_payload))
            loop = asyncio.get_running_loop()
            scheduled = loop.create_future()
            loop.call_soon(scheduled.set_result, None)
            await scheduled
            release.set()
            outcomes = await asyncio.gather(first, second, return_exceptions=True)
            finished = True
            return outcomes
        finally:
            release.set()
            tasks = [first, observer, *([second] if second is not None else [])]
            for task in tasks:
                if not task.done() and (task is observer or not finished):
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    outcomes = asyncio.run(exercise())
    successes = [result for result in outcomes if isinstance(result, dict)]
    conflicts = [result for result in outcomes if isinstance(result, _HTTPException)]
    assert len(successes) == len(conflicts) == 1
    assert conflicts[0].status_code == 409
    assert len(env.manager.saved) == 1
    saved = next(owner for owner in env.manager.config["providers"] if owner["id"].startswith("renamed_"))
    assert saved["api_keys"] == before["providers"][1]["api_keys"]
    assert env.manager.config["chains"]["generate_image"][0]["provider"] == saved["id"]
    _assert_bindings_are_transient(env.manager, successes[0])
    assert env.probe.calls == []


def test_models_discovery_unsaved_owner_id_accepts_explicit_draft_key(models_env):
    # 页面上的「获取模型名」用的是浏览器自己拼的连接 id，此时连接还没保存；
    # 只要带了完整 Key 就该能拉列表，不能要求先保存连接。
    _fetch_models(models_env, {"provider": "new-draft-provider", "base_url": _ROOT, "api_key": _DRAFT_KEY})
    assert models_env.probe.calls[0]["headers"] == {"Authorization": f"Bearer {_DRAFT_KEY}"}


def test_models_discovery_unsaved_owner_id_without_key_asks_for_key(models_env):
    env = models_env
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(env.plugin.api_fetch_models({"provider": "new-draft-provider", "base_url": _ROOT}))
    assert exc.value.status_code == 400
    assert "API Key" in str(exc.value.detail)
    assert "已保存连接" not in str(exc.value.detail)
    assert env.probe.calls == []
    assert env.manager.saved == []


def test_models_discovery_unsaved_owner_id_with_mask_only_is_rejected(models_env):
    _reject_models(models_env, {"provider": "new-draft-provider", "base_url": _ROOT,
                                "api_key": S.mask_key(_KEY_B)})


@pytest.mark.parametrize("corrupted_mask", ["test\ufffdXYZ", "test\u00e2\u20ac\u00a6XYZ"])
def test_models_discovery_corrupted_masks_are_rejected_before_http(models_env, corrupted_mask):
    _reject_models(models_env, {"provider": "second", "base_url": _ROOT, "api_key": corrupted_mask})


def test_models_discovery_unique_casefold_owner_alias_recovers_that_owner_only(models_env):
    _fetch_models(models_env, {"provider": "SeCoNd", "base_url": _ROOT})
    assert models_env.probe.calls[0]["headers"] == {"Authorization": f"Bearer {_KEY_B}"}


def test_models_discovery_same_owner_colliding_masks_are_not_arbitrarily_unmasked(models_env):
    env = models_env
    env.config["providers"][1]["api_keys"] = [_COLLISION_A, _COLLISION_B]
    assert S.mask_key(_COLLISION_A) == S.mask_key(_COLLISION_B)
    _reject_models(env, {"provider": "second", "base_url": _ROOT, "api_key": S.mask_key(_COLLISION_A)})


@pytest.mark.parametrize("key_kind", ["omitted", "masked_secondary"])
def test_models_discovery_legacy_owner_omission_is_allowed_only_for_single_same_origin_owner(models_env, key_kind):
    env = models_env
    env.config["providers"][:] = [env.config["providers"][1]]
    payload = {"base_url": _ROOT}
    expected = _KEY_B
    if key_kind == "masked_secondary":
        payload["api_key"] = S.mask_key(_KEY_B_SECOND)
        expected = _KEY_B_SECOND
    _fetch_models(env, payload)
    assert env.probe.calls[0]["headers"] == {"Authorization": f"Bearer {expected}"}


def test_models_discovery_utf8_text_only_response_is_bounded_by_bytes_not_characters(models_env):
    env = models_env
    env.probe.raw = json.dumps({"data": ["é" * (1024 * 1024 // 2)]}, ensure_ascii=False)
    assert len(env.probe.raw) < 1024 * 1024 < len(env.probe.raw.encode("utf-8"))
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(env.plugin.api_fetch_models({"provider": "second", "base_url": _ROOT}))
    assert exc.value.status_code == 502
    _assert_no_credentials(str(exc.value.detail), env.config)
    assert env.manager.saved == []


def test_models_discovery_real_stream_adapter_parses_bounded_content_chunks(models_env):
    env = models_env
    body = json.dumps(env.probe.body).encode("utf-8")
    env.probe.stream_chunks = [body[:11], body[11:-2], body[-2:]]
    _fetch_models(env, {"provider": "second", "base_url": _ROOT})
    assert env.probe.chunks_read == 3


def test_models_discovery_stream_limit_stops_before_consuming_unbounded_tail(models_env):
    env = models_env
    env.probe.stream_chunks = [b" " * (64 * 1024)] * 18
    with pytest.raises(_HTTPException) as exc:
        asyncio.run(env.plugin.api_fetch_models({"provider": "second", "base_url": _ROOT}))
    assert exc.value.status_code == 502
    assert env.probe.chunks_read == 17
    _assert_no_credentials(str(exc.value.detail), env.config)
    assert env.manager.saved == []


def test_models_discovery_filters_known_owner_and_current_draft_keys_if_echoed(models_env):
    env = models_env
    env.probe.body = {"data": [{"id": "fixture-safe"}, {"id": _KEY_B}, {"name": _KEY_B_SECOND},
                               {"id": _DRAFT_KEY}, {"id": "debug-" + _DRAFT_KEY}]}
    result = asyncio.run(env.plugin.api_fetch_models({"provider": "second", "base_url": _ROOT, "api_key": _DRAFT_KEY}))
    assert result["models"] == ["fixture-safe"]
    _assert_no_credentials(result, env.config, _DRAFT_KEY)
    assert env.manager.saved == []


@pytest.mark.parametrize("invalid_id", ["bad\nid", "bad\x7fid", "x" * 257])
def test_models_discovery_filters_control_characters_and_overlong_model_ids(models_env, invalid_id):
    env = models_env
    env.probe.body = {"data": [{"id": "fixture-safe"}, {"id": invalid_id}]}
    result = asyncio.run(env.plugin.api_fetch_models({"provider": "second", "base_url": _ROOT}))
    assert result["models"] == ["fixture-safe"]
    assert env.manager.saved == []


def test_models_discovery_bounds_unique_model_count_and_preserves_order(models_env):
    env = models_env
    env.probe.body = {"models": [f"fixture-{index:04d}" for index in range(1005)]}
    result = asyncio.run(env.plugin.api_fetch_models({"provider": "second", "base_url": _ROOT}))
    assert result["models"] == [f"fixture-{index:04d}" for index in range(1000)]
    assert env.manager.saved == []


def test_models_uses_current_saved_configuration_before_request(models_env):
    """旧实例仍在时，当前账户坏JSON须在发出请求前失败关闭。"""
    env = models_env
    initial = deepcopy(env.plugin.plugin_cfg)
    current = deepcopy(env.manager.config)
    current["providers"][1]["extra_body"] = "{broken"
    env.manager.config = current
    assert env.plugin.plugin_cfg == initial
    with pytest.raises(_HTTPException) as caught:
        asyncio.run(env.plugin.api_fetch_models({"provider": "first", "base_url": _ROOT}))
    assert caught.value.status_code == 400
    assert env.probe.calls == [] and env.probe.session_calls == 0
    assert env.manager.saved == [] and env.manager.config == current
    assert env.plugin.plugin_cfg == initial


def test_models_uses_current_saved_configuration_after_hot_rebuild(models_env, monkeypatch):
    """请求期间新增凭据要过滤，已经移除的旧凭据也仍在前置冻结范围。"""
    env = models_env
    initial = deepcopy(env.plugin.plugin_cfg)
    current = deepcopy(env.manager.config)
    newly_saved = "fixture-inflight-current-other-key-27456493"
    current["providers"][1]["api_keys"] = [newly_saved]
    body = {"data": [{"id": "fixture-public-current"}, {"id": newly_saved}, {"id": _KEY_B}]}

    async def text_after_config_save(reply):
        env.manager.config = current
        return json.dumps(body)

    monkeypatch.setattr(_Reply, "text", text_after_config_save)
    result = asyncio.run(env.plugin.api_fetch_models({"provider": "first", "base_url": _ROOT}))
    assert result == {"models": ["fixture-public-current"]}
    assert len(env.probe.calls) == 1 and env.probe.session_calls == 1
    assert env.manager.saved == [] and env.manager.config == current
    assert env.plugin.plugin_cfg == initial


def test_connection_form_no_longer_exposes_model_or_supports_edit_fields():
    """服务商页只留连接与网络设置：模型写在模型目录行里，改图能力由接口类型决定。"""
    for template in S.template_catalog():
        assert "model" not in template["fields"], template["key"]
        assert "supports_edit" not in template["fields"], template["key"]
        assert "model" not in (template.get("field_overrides") or {}), template["key"]
    fields = S.field_meta()
    assert "model" not in fields
    assert "supports_edit" not in fields
    for key in ("openai_images", "openai_chat", "openai_full_url_images", "agnes_video", "tensorart_tams"):
        assert "model" not in S.provider_defaults(key)


def test_legacy_connection_model_value_survives_a_save_without_the_field():
    """旧配置里残留的连接级 model 原样保留，页面看不到这个字段也不会把它清掉。"""
    provider = S.provider_defaults("openai_images")
    provider.update(
        id="legacy",
        base_url=_ROOT,
        api_keys=[_KEY_A],
        model="legacy-model",
        models=[{"model": "row-model", "name": ""}],
    )
    normalized = S.normalize_provider(provider, 0)
    assert normalized["model"] == "legacy-model"
    assert [row["model"] for row in normalized["models"]] == ["row-model"]

