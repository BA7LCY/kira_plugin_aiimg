"""Q19批量入口：仅合成参数，检查旧字段拒绝与当前参数保留。"""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from test_plugin_lifecycle import plugin_module

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("item", [
    {"prompt": "第一张", "aspect_ratio": "16:9"},
    {"prompt": "第一张", "aspect_ratio": ""},
    {"prompt": "第一张", "aspect_ratio": None},
    {"prompt": "第一张", "output": "3:4", "aspect_ratio": "16:9"},
    {"prompt": "   ", "aspect_ratio": "16:9"},
], ids=["ratio", "empty", "null", "both-fields", "empty-prompt"])
def test_old_batch_field_is_rejected_without_mutating_input(plugin_module, item):
    items = [copy.deepcopy(item)]
    before = copy.deepcopy(items)
    with pytest.raises(ValueError, match="aspect_ratio.*output"):
        plugin_module.AIImagePlugin._batch_prompts(items)
    assert items == before


def test_current_batch_output_and_empty_item_rules_are_preserved(plugin_module):
    items = ["  第一张  ", {"prompt": "第二张", "output": " 3:4 "},
             {"prompt": "第三张"}, {"prompt": "   ", "output": "1:1"},
             {"output": "1:1"}, "", None]
    before = copy.deepcopy(items)
    assert plugin_module.AIImagePlugin._batch_prompts(items) == [
        "第一张", {"prompt": "第二张", "output": "3:4"}, {"prompt": "第三张"}]
    assert items == before


@pytest.mark.parametrize("count", [1, 3])
async def test_old_batch_field_is_denied_before_planning_or_queue_write(plugin_module, count):
    plugin = plugin_module.AIImagePlugin.__new__(plugin_module.AIImagePlugin)
    # 1.0 会先冻结本轮模型选择再校验旧字段；夹具补上它读取的连接配置。
    plugin.plugin_cfg = {
        "providers": [{"id": "synthetic-provider", "models": [{"model": "synthetic-model", "name": ""}]}],
        "chains": {"generate_image": [{"provider": "synthetic-provider", "model": "synthetic-model"}]},
    }
    plugin._ready = True
    plugin._gallery = SimpleNamespace()
    plugin._store = SimpleNamespace(create=Mock())
    plugin._user_id = lambda event: "synthetic-user"
    plugin._adapter_name = lambda event: "synthetic-adapter"
    plugin._group_id = lambda event: "synthetic-group"
    plugin._can_use = lambda *args: True
    plugin._feature_on = lambda *args: True
    plugin._image_chain = lambda *args: []
    plugin._choose_task_model_chain = Mock(return_value=[SimpleNamespace(provider_id="synthetic-provider")])
    plugin._intent_problem = lambda *args: ""
    plugin._plan_batch = AsyncMock()
    plugin._submit = AsyncMock()
    raw = [{"prompt": "一只猫", "aspect_ratio": "UNTRUSTED-ALIAS-SENTINEL"}]
    before = copy.deepcopy(raw)
    result = await plugin._queue_batch_task(
        SimpleNamespace(sid="synthetic-session"), prompts=raw, brief="不会调用规划", count=count)
    denied = json.loads(result)
    assert denied["status"] == "denied"
    assert denied["action"] == "generate_image"
    assert "aspect_ratio" in denied["reason"] and "output" in denied["reason"]
    assert "UNTRUSTED-ALIAS-SENTINEL" not in result
    plugin._plan_batch.assert_not_awaited()
    plugin._submit.assert_not_awaited()
    plugin._store.create.assert_not_called()
    assert raw == before


def test_top_level_ratio_and_planner_api_are_not_removed(plugin_module):
    assert "aspect_ratio" in inspect.signature(plugin_module.AIImagePlugin.generate_image).parameters
    assert "aspect_ratio" in inspect.signature(plugin_module.AIImagePlugin._queue_batch_task).parameters
    assert inspect.iscoroutinefunction(plugin_module.AIImagePlugin._plan_batch)


def test_minimum_kira_matches_current_api_target():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["core_version"] == ">=3.2.1"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Kira 3.2.1 或更新" in readme
    assert "Kira-%E2%89%A53.2.1-" in readme
