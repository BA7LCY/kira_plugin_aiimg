"""S1 保存策略：改名后引用跟随、撞名拒绝与互换提示（纯函数层）。

覆盖 core/model_presets.py 的 rename_maps 与 migrate_config_refs：
- 连接改 ID：链路项与同名别名顺序里的 provider 跟着改；
- 模型 ID 换代但别名不变：链路项里的 model 跟着改；
- 两个连接互换名字：不猜先后，直接提示先改临时名；
- 没改名时不得凭空计数，也不能改动传进来的合并对象。
"""

from __future__ import annotations

import copy

import pytest

from core import model_presets as M


def _owner(provider_id, rows):
    return {
        "id": provider_id,
        "name": provider_id,
        "template_key": "openai_images",
        "base_url": "https://example.test/v1",
        "models": [{"model": model, "name": name} for model, name in rows],
    }


def _config(*owners, chains=None, alias_order=None):
    return {
        "providers": list(owners),
        "chains": copy.deepcopy(chains or {}),
        "alias_order": copy.deepcopy(alias_order or {}),
    }


def test_provider_rename_updates_chain_and_alias_order():
    current = _config(
        _owner("first", [("gpt-image-2.6", "安卓")]),
        _owner("second", [("gpt-image-2.6-flare", "苹果")]),
        chains={
            "generate_image": [
                {"provider": "first", "model": "gpt-image-2.6"},
                {"provider": "second", "model": "gpt-image-2.6-flare"},
            ]
        },
        alias_order={"安卓": [{"provider": "first", "model": "gpt-image-2.6"}]},
    )
    incoming = _config(
        _owner("first-renamed", [("gpt-image-2.6", "安卓")]),
        _owner("second", [("gpt-image-2.6-flare", "苹果")]),
    )
    merged = copy.deepcopy(current)

    result, moved = M.migrate_config_refs(current, incoming, merged, {"first-renamed": "first"})

    assert moved == 2
    assert [item["provider"] for item in result["chains"]["generate_image"]] == [
        "first-renamed",
        "second",
    ]
    assert result["alias_order"]["安卓"][0]["provider"] == "first-renamed"
    # 原配置不能被就地改写，页面上的旧草稿还要用。
    assert current["chains"]["generate_image"][0]["provider"] == "first"
    assert current["alias_order"]["安卓"][0]["provider"] == "first"


def test_model_id_change_with_same_alias_follows_in_chain():
    current = _config(
        _owner("first", [("gpt-image-2.6", "安卓")]),
        chains={"generate_image": [{"provider": "first", "model": "gpt-image-2.6"}]},
    )
    incoming = _config(_owner("first", [("gpt-image-2.6-2026", "安卓")]))
    merged = copy.deepcopy(current)

    result, moved = M.migrate_config_refs(current, incoming, merged, None)

    assert moved == 1
    assert result["chains"]["generate_image"][0]["model"] == "gpt-image-2.6-2026"


def test_ambiguous_alias_does_not_guess_a_new_model_id():
    current = _config(
        _owner("first", [("old-a", "同名")]),
        chains={"generate_image": [{"provider": "first", "model": "old-a"}]},
    )
    incoming = _config(_owner("first", [("new-a", "同名"), ("new-b", "同名")]))
    merged = copy.deepcopy(current)

    result, moved = M.migrate_config_refs(current, incoming, merged, None)

    assert moved == 0
    assert result["chains"]["generate_image"][0]["model"] == "old-a"


def test_swapping_two_provider_ids_asks_for_a_temporary_name():
    current = _config(_owner("first", []), _owner("second", []))
    incoming = _config(_owner("second", []), _owner("first", []))

    with pytest.raises(ValueError) as info:
        M.rename_maps(current, incoming, {"second": "first", "first": "second"})

    message = str(info.value)
    assert "互换了名字" in message
    assert "临时名" in message


def test_unchanged_config_returns_the_same_object_and_counts_nothing():
    current = _config(
        _owner("first", [("gpt-image-2.6", "安卓")]),
        chains={"generate_image": [{"provider": "first", "model": "gpt-image-2.6"}]},
    )
    incoming = copy.deepcopy(current)
    merged = copy.deepcopy(current)

    result, moved = M.migrate_config_refs(current, incoming, merged, None)

    assert moved == 0
    assert result is merged
