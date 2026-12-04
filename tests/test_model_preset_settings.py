"""模型行设置往返与视频验收凭据保护测试。"""
from copy import deepcopy
import json

import pytest

from core import model_presets as M
from core import settings as S
from test_plugin_lifecycle import _video_config_fixture


def _rows(*pairs):
    return [{"model": model, "name": name} for model, name in pairs]


def _provider(provider_id="owner", template="openai_images", **overrides):
    values = S.provider_defaults(template)
    values.update({
        "id": provider_id,
        "base_url": "https://models.example.invalid/v1",
        "api_keys": [f"fixture-{provider_id}-account-key-0123456789"],
        "models": _rows(("fixture-image-model", "Shared")),
    })
    values.update(overrides)
    return values


def _config(*providers, chains=None):
    return S.with_defaults({"providers": list(providers), "chains": {} if chains is None else chains})


def _video_connection():
    """按插件的真实存法造一个 TAMS 连接：Key 放 api_keys，tams 里只放非凭据参数。

    行内参数会并入连接的 tams 再查一遍凭据，所以「tams 里存着已保存的 Key」和
    「这条连接有模型行」不能同时出现在同一个夹具里。
    """
    config = _video_config_fixture()
    owner = config["providers"][-1]
    owner["api_keys"].append("fixture-tams-second-api-key-9876543210")
    owner["tams"] = {
        "image": {"sdModel": "123"},
        "video_model": "123",
        "video": {"sdModel": "123", "width": 640, "height": 640, "fps": 24},
        "video_sizes": {"1:1": [512, 512]},
        "video_workflow": {"templateId": "fixture_workflow", "fields": [
            {"nodeId": "1", "fieldName": "prompt", "fieldValue": "fixture workflow prompt"},
            {"nodeId": "2", "fieldName": "negativePrompt", "fieldValue": "fixture workflow negative"},
        ]},
    }
    owner["models"] = _rows(("9000000000001", "Named video"))
    config["chains"]["generate_video"] = [
        {"provider": "tams", "output": "9:16", "model": "9000000000001"},
    ]
    return S.normalize(config)


def _credential_config(*, legacy_json=False):
    """带嵌套凭据、没有模型行的 TAMS 连接，用来验证掩码与还原。"""
    config = _video_config_fixture()
    owner = config["providers"][-1]
    owner["api_keys"].append("fixture-tams-second-api-key-9876543210")
    owner["tams"].update({
        "apiKeys": ["fixture-tams-nested-api-key-0123456789"],
        "video_model": "123",
        "video": {"sdModel": "123", "width": 640, "height": 640, "fps": 24,
                  "modelAccessKey": "fixture-video-model-access-0123456789"},
        "video_workflow": {"templateId": "fixture_workflow", "fields": [
            {"nodeId": "1", "fieldName": "apiKey", "fieldValue": "fixture-workflow-key-0123456789"},
            {"nodeId": "2", "fieldName": "loginToken", "fieldValue": "fixture-workflow-token-0123456789"},
        ]},
    })
    if legacy_json:
        owner["tams"] = json.dumps(owner["tams"], ensure_ascii=False)
    return config


def _saved_credentials(config):
    """公开应用 ID 用于选择账户，不属于此处要收集的凭据。"""
    secrets = set()
    for owner in config["providers"]:
        source = {key: value for key, value in owner.items() if key != "balance_app_id"}
        secrets.update(M.credential_values(source))
    return secrets


@pytest.mark.parametrize("names", [("Shared", "shared"), (" Shared ", "Shared"), ("模型", "模型")])
def test_alias_must_be_unique_inside_a_connection(names):
    cfg = _config(_provider(models=_rows(("first-model", names[0]), ("second-model", names[1]))))
    with pytest.raises(ValueError, match="别名重复"):
        S.normalize(cfg)


def test_same_alias_and_same_model_id_are_allowed_on_different_connections():
    saved = S.normalize(_config(_provider("first"), _provider("second")))
    assert [[row["model"] for row in provider["models"]] for provider in saved["providers"]] == [
        ["fixture-image-model"], ["fixture-image-model"],
    ]
    groups = M.model_catalog(saved)["groups"]["generate_image"]
    assert [group["name"] for group in groups] == ["Shared"]
    members = groups[0]["members"]
    assert [(row["provider"], row["model"]) for row in members] == [
        ("first", "fixture-image-model"), ("second", "fixture-image-model"),
    ]


def test_duplicate_model_id_is_rejected_even_with_different_names():
    cfg = _config(_provider(models=_rows(("same-model", "First"), ("same-model", "Second"))))
    with pytest.raises(ValueError, match="模型 ID 重复"):
        S.normalize(cfg)


@pytest.mark.parametrize("rows", [{}, "[]", ["bad"], [_rows((f"model-{index}", f"Model {index}"))[0] for index in range(101)]],
                         ids=["object", "text", "invalid-entry", "over-limit"])
def test_model_rows_reject_wrong_shapes_and_oversized_lists(rows):
    with pytest.raises(ValueError):
        S.normalize(_config(_provider(models=rows)))


def test_empty_model_rows_are_dropped_and_saved_as_an_empty_list():
    assert S.normalize(_config(_provider(models=None)))["providers"][0]["models"] == []
    assert S.normalize(_config(_provider(models=[])))["providers"][0]["models"] == []
    assert S.normalize(_config(_provider(models=[{"model": "", "name": ""}])))["providers"][0]["models"] == []


def test_chain_to_an_image_model_is_kept_but_not_usable_for_video():
    saved = S.normalize(_config(_provider(), chains={
        "generate_video": [{"provider": "owner", "model": "fixture-image-model"}],
    }))
    assert [(item["provider"], item["model"]) for item in saved["chains"]["generate_video"]] == [
        ("owner", "fixture-image-model"),
    ]
    assert M.model_catalog(saved)["groups"]["generate_video"] == []
    assert M.resolve_model_chain(saved, "generate_video", available={"owner"}) == []


def test_video_test_parameters_round_trip_keeps_saved_credentials():
    cfg = _video_connection()
    before = deepcopy(cfg)
    initial_revision = S.revision(cfg)
    owner_before = before["providers"][-1]
    original = S.video_test_parameters(cfg, "tams")
    assert original["chains"]["generate_video"] == [{"provider": "tams", "output": "9:16", "model": "9000000000001"}]

    changed_parameters = deepcopy(original)
    changed_parameters["provider"]["tams"]["video"] = {"width": 480, "height": 832, "fps": 16}
    changed_parameters["provider"]["tams"]["video_sizes"] = {"9:16": [480, 832]}
    changed = S.apply_video_test_parameters(cfg, "tams", changed_parameters)

    assert S.revision(changed) != initial_revision
    assert changed["providers"][:-1] == before["providers"][:-1]
    owner = changed["providers"][-1]
    assert owner["api_keys"] == owner_before["api_keys"]
    assert owner["models"] == owner_before["models"]
    assert owner["tams"]["video_workflow"] == owner_before["tams"]["video_workflow"]
    assert owner["tams"]["video"] == {"sdModel": "123", "width": 480, "height": 832, "fps": 16}
    assert owner["tams"]["video_sizes"] == {"1:1": [512, 512], "9:16": [480, 832]}

    restored = S.apply_video_test_parameters(changed, "tams", original)
    assert restored == before == cfg
    assert S.revision(restored) == initial_revision


@pytest.mark.parametrize(("path", "value"), [
    (("snapshot",), {"api_keys": ["fixture-injected-secret-0123456789"]}),
    (("provider", "api_keys"), ["fixture-injected-secret-0123456789"]),
    (("provider", "models"), [{"model": "1", "name": ""}]),
    (("provider", "tams", "video", "modelAccessKey"), "fixture-injected-secret-0123456789"),
    (("chains", "generate_video"), [{"provider": "tams", "model": "1",
                                    "model_options": {"api_keys": ["fixture-injected-secret-0123456789"]}}]),
])
def test_video_test_parameters_reject_injected_fields(path, value):
    cfg = _video_connection()
    before = deepcopy(cfg)
    parameters = S.video_test_parameters(cfg, "tams")
    target = parameters
    for key in path[:-1]:
        target = target.setdefault(key, {})
    target[path[-1]] = value
    with pytest.raises(ValueError) as exc:
        S.apply_video_test_parameters(cfg, "tams", parameters)
    assert "fixture-injected-secret-0123456789" not in str(exc.value)
    assert cfg == before


@pytest.mark.parametrize("legacy_json", [False, True])
def test_masked_full_config_round_trip_preserves_all_credentials(legacy_json):
    cfg = _credential_config(legacy_json=legacy_json)
    before = deepcopy(cfg)
    masked = S.mask_providers(cfg)
    assert all(secret not in json.dumps(masked, ensure_ascii=False) for secret in _saved_credentials(cfg))
    assert S.restore_keys(masked, cfg) == before
    assert cfg == before
