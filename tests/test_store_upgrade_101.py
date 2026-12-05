"""商店 1.0.0 配置在新版隐藏旧控件后，正常编辑仍不能丢值。"""
import asyncio
from copy import deepcopy

from core import settings as S
from test_plugin_lifecycle import _video_test_api_fixture, plugin_module


def test_saving_provider_label_preserves_existing_store_install(monkeypatch, plugin_module, tmp_path):
    row_ref = {"provider": "fixture", "model": "row-model"}
    config = S.normalize({
        "providers": [{
            "id": "fixture", "template_key": "openai_images", "label": "原连接",
            "base_url": "https://provider.invalid/v1", "api_keys": ["fixture-upgrade-only-key-01234567"],
            "model": "connection-model-from-1.0.0", "supports_edit": True,
            "models": [{"model": "row-model", "name": "画图"}],
        }],
        "chains": {"edit_image": [row_ref]}, "alias_order": {"画图": [row_ref]},
        "section_studio": {"selfie_prompt_prefix": "已有前缀"},
    })
    expected = deepcopy(config)
    plugin, manager = _video_test_api_fixture(monkeypatch, plugin_module, tmp_path, config)
    page = asyncio.run(plugin.api_config(lite=True))
    owners = page["config"]["providers"]
    assert owners[0]["api_keys"] != expected["providers"][0]["api_keys"]
    owners[0]["label"] = expected["providers"][0]["label"] = "改显示名"
    asyncio.run(plugin.api_save_config({"revision": page["revision"], "config": {"providers": owners}}))
    assert len(manager.saved) == 1
    assert manager.config == expected
