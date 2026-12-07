"""整体封装格式或当前所属连接的成员关系不合法时，必须在执行前拒绝。

1.0.0 起模型写在 providers[].models 行里（模型 ID + 别名），功能链项是
{"provider", "model"}；任务快照仍是 item["model_options"] 的 8 键信封
（preset_id/name/template_key/model/default_size/features/video_modes/parameters），
preset_id 是模型行 id，name 是别名。这里用自带的合成配置验证：快照只要与目标
模型对不上、字段越界或连接已移除，都要在执行前停下，不能退回实时默认值。
"""
from copy import deepcopy
import types
from unittest.mock import AsyncMock

import aiohttp
import pytest

from test_plugin_lifecycle import _Ctx, plugin_module  # noqa: F401

MODEL = "fixture-image-model"
MODEL_ID = "model_0000000000000000"


@pytest.fixture(autouse=True)
def no_real_http(monkeypatch):
    request = AsyncMock(side_effect=AssertionError("Safety tests never request HTTP"))
    monkeypatch.setattr(aiohttp.ClientSession, "_request", request)
    yield
    request.assert_not_awaited()


class _GuardRegistry:
    """只回答能力查询；配置外的连接一律视为不存在。"""

    def __init__(self, config):
        self.settings = {
            owner["id"]: types.SimpleNamespace(
                template_key=owner["template_key"], api_keys=list(owner["api_keys"])
            )
            for owner in config["providers"]
        }

    def image_provider_ids(self):
        return list(self.settings)

    def video_provider_ids(self):
        return list(self.settings)

    def get_settings(self, provider_id):
        return self.settings[provider_id]

    def list_settings(self):
        return [
            {"id": provider_id, "template_key": row.template_key}
            for provider_id, row in self.settings.items()
        ]


def _guard_config():
    """三个连接各有一行同名模型；链路只挂 A 的真实模型。"""
    providers = [
        {
            "id": provider_id,
            "template_key": "openai_images",
            "base_url": f"https://guard-{provider_id}.invalid/v1",
            "api_keys": [f"fixture-guard-key-{provider_id}-0123456789"],
            "supports_edit": True,
            "models": [{"model": f"{MODEL}-{provider_id}", "name": "Shared model"}],
        }
        for provider_id in ("A", "B", "C")
    ]
    chains = {
        feature: [{"provider": "A", "model": f"{MODEL}-A"}]
        for feature in (
            "generate_image", "edit_image", "generate_selfie",
            "generate_image_batch", "generate_video",
        )
    }
    return {
        "section_access": {"whitelist": ""},
        "section_prompts": {},
        "section_features": {},
        "section_queue": {"max_running": 2, "max_queued": 16},
        "section_gallery": {"max_count": 0, "retention_days": 0},
        "providers": providers,
        "chains": chains,
    }


def _static_plugin(module, tmp_path, config=None):
    config = _guard_config() if config is None else config
    plugin = module.AIImagePlugin(_Ctx(tmp_path / "data"), config)
    plugin._registry = _GuardRegistry(config)
    return plugin


def frozen_item(module, tmp_path):
    plugin = _static_plugin(module, tmp_path)
    chain = plugin._select_model_chain(
        "generate_image", plugin._image_chain("generate_image"),
        model="Shared model", strict=True,
    )
    # 同名组三个连接都有，按连接顺序取第一项；快照里的 preset_id 是行 id、name 是别名。
    return plugin, plugin._chain_item_dict(chain[0])


def test_the_modern_snapshot_envelope_has_the_eight_keys(plugin_module, tmp_path):
    _plugin, item = frozen_item(plugin_module, tmp_path)

    assert set(item["model_options"]) == {
        "preset_id", "name", "template_key", "model",
        "default_size", "features", "video_modes", "parameters",
    }
    assert item["model_options"]["preset_id"].startswith("model_")
    assert len(item["model_options"]["preset_id"]) == len(MODEL_ID)
    assert item["model_options"]["name"] == "Shared model"
    assert item["model_options"]["model"] == f"{MODEL}-A"


@pytest.mark.parametrize("updates", [
    {"features": "generate_image"}, {"features": ["generate_image", None]},
    {"video_modes": "text"}, {"video_modes": [None]},
    {"model": {"oops": "wrong-type"}}, {"name": {"oops": "wrong-type"}},
    {"default_size": ["1024x1024"]}, {"model": "1" * 257},
    {"name": "N" * 81}, {"default_size": "S" * 81},
])
def test_malformed_snapshot_metadata_is_rejected(plugin_module, tmp_path, updates):
    plugin, item = frozen_item(plugin_module, tmp_path)
    item["model_options"].update(deepcopy(updates))
    with pytest.raises(plugin_module.StopProviderChain):
        plugin._model_options_from_item(item, "generate_image")
    with pytest.raises(plugin_module.models_mod.ModelSelectionError):
        plugin._choose_task_model_chain("generate_image", [], frozen_plan=[item])


@pytest.mark.parametrize("missing", [
    "preset_id", "name", "template_key", "model",
    "default_size", "features", "video_modes", "parameters",
])
def test_frozen_snapshot_requires_every_envelope_field(plugin_module, tmp_path, missing):
    plugin, item = frozen_item(plugin_module, tmp_path)
    item["model_options"].pop(missing)
    with pytest.raises(plugin_module.StopProviderChain):
        plugin._model_options_from_item(item, "generate_image")


@pytest.mark.parametrize(
    ("kind", "feature"),
    [
        ("generate_image_batch", "generate_image"),
        ("edit_image_batch", "edit_image"),
        ("generate_selfie_batch", "generate_selfie"),
    ],
)
def test_batch_kinds_validate_against_the_feature_they_came_from(
    plugin_module, tmp_path, kind, feature
):
    """批量只是多张的包装：子项快照按底层功能校验，不能按批量种类名。"""
    plugin = _static_plugin(plugin_module, tmp_path)
    chain = plugin._select_model_chain(
        feature, plugin._image_chain(feature), model="Shared model", strict=True
    )
    item = plugin._chain_item_dict(chain[0])

    assert plugin._model_options_from_item(item, kind) == item["model_options"]


def test_removed_connection_is_not_recovered_from_stale_registry(plugin_module, tmp_path):
    plugin, _ = frozen_item(plugin_module, tmp_path)
    plugin.plugin_cfg["providers"] = []
    with pytest.raises(plugin_module.models_mod.ModelSelectionError):
        plugin._select_model_chain("generate_image", [], provider="A", strict=True)


def test_valid_frozen_identity_survives_live_model_or_name_change(plugin_module, tmp_path):
    plugin, item = frozen_item(plugin_module, tmp_path)
    expected = deepcopy(item["model_options"])
    for owner in plugin.plugin_cfg["providers"]:
        for row in owner["models"]:
            row["name"] = "Renamed live"
            row["model"] = "999"
    assert plugin._model_options_from_item(item, "generate_image") == expected
    replay = plugin._choose_task_model_chain("generate_image", [], frozen_plan=[item])
    assert replay[0].model_options == expected
