"""功能链路：现行「连接 + 模型」链项的解析与路由语义。

1.0 只认「连接 + 模型」：字符串写法、缺 provider/model 一律按坏项处理，
多余键（例如早已废弃的 model_preset、@root）既不识别也不特殊报错；
链留空则按服务商顺序把所有可用模型依次排上。
"""

from __future__ import annotations

import pytest

from core import settings
from core.chains import ChainItem, DEFAULT_CHAIN_KEY, FEATURES, parse_chain_item
from core.model_presets import ModelSelectionError, resolve_model_chain


def _provider(provider_id, rows):
    return {
        "id": provider_id,
        "template_key": "openai_images",
        "base_url": "https://" + provider_id + ".example.test",
        "api_keys": ["FAKE-chain-key-" + provider_id],
        "models": [dict(row) for row in rows],
    }


def _config(chains, providers=None):
    return {
        "providers": providers or [
            _provider("a", [{"model": "apple-a", "name": "苹果"}]),
            _provider("b", [{"model": "apple-b", "name": "苹果"}]),
            _provider("c", [{"model": "apple-c", "name": "苹果"}]),
        ],
        "chains": chains,
    }


def _keys(items):
    return [(item.provider_id, item.model) for item in items]


# -- 链项解析 ---------------------------------------------------------------

def test_parse_chain_item_keeps_provider_model_and_output():
    item = parse_chain_item({"provider": " p1 ", "model": " m-1 ", "output": " 1:1 "})
    assert item == ChainItem(provider_id="p1", output="1:1", model="m-1")
    assert item.model_options is None
    default = parse_chain_item({"provider": "p1", "model": "m-1"})
    assert default.output == "" and default.model_options_json == ""


def test_parse_chain_item_drops_legacy_snapshot_payload():
    """旧版链项内嵌的 model_snapshot 不再读取，解析只留连接、模型和画幅。"""
    item = parse_chain_item({
        "provider": "p1", "model": "m-1",
        "model_snapshot": {"preset_id": "old", "parameters": {"extra_body": {}}},
    })
    assert item == ChainItem(provider_id="p1", output="", model="m-1")
    assert item.model_options is None


@pytest.mark.parametrize("value,message", [
    ("p1", "链条目必须写成包含 provider 和 model 的对象"),
    ("p1:1024x1024", "链条目必须写成包含 provider 和 model 的对象"),
    ({"output": "1:1"}, "链条目缺少 provider"),
    ({"provider": "p1"}, "链条目缺少 model"),
    ({"provider": "p1", "model": "   "}, "链条目缺少 model"),
])
def test_parse_chain_item_rejects_broken_shapes(value, message):
    with pytest.raises(ValueError, match=message):
        parse_chain_item(value)


def test_parse_chain_item_ignores_dropped_legacy_keys():
    """model_preset 这类早废弃的键不再有专门检查，多余键被忽略。"""
    assert parse_chain_item(
        {"provider": "p1", "model": "m-1", "model_preset": "旧预设"}
    ) == ChainItem(provider_id="p1", output="", model="m-1")
    # @root 现在只是一个普通模型 ID，不特殊对待
    assert parse_chain_item({"provider": "p1", "model": "@root"}).model == "@root"


# -- 链顺序与默认链路 -------------------------------------------------------

def test_feature_chain_keeps_declared_order():
    result = resolve_model_chain(_config({
        "generate_image": [
            {"provider": "b", "model": "apple-b"},
            {"provider": "a", "model": "apple-a"},
        ],
    }), "generate_image")
    assert _keys(result) == [("b", "apple-b"), ("a", "apple-a")]


def test_default_key_serves_every_feature():
    config = _config({DEFAULT_CHAIN_KEY: [{"provider": "c", "model": "apple-c"}]})
    for feature in FEATURES:
        if feature == "generate_video":
            # 图片连接的模型不声明视频能力，能力过滤后没有候选。
            assert _keys(resolve_model_chain(config, feature)) == []
        else:
            assert _keys(resolve_model_chain(config, feature)) == [("c", "apple-c")]


@pytest.mark.parametrize("chains", [
    {},
    {"generate_image": []},
    {"generate_image": None},
])
def test_empty_chain_is_the_default_link_in_provider_order(chains):
    """链留空不再等于「没有目标」，而是按服务商顺序列出全部可用模型。"""
    assert _keys(resolve_model_chain(_config(chains), "generate_image")) == [
        ("a", "apple-a"), ("b", "apple-b"), ("c", "apple-c"),
    ]


def test_chain_drops_unknown_provider_and_missing_model_without_adding_defaults():
    result = resolve_model_chain(_config({
        "generate_image": [
            {"provider": "zzz", "model": "apple-z"},
            {"provider": "a", "model": "missing-model"},
            {"provider": "b", "model": "apple-b"},
        ],
    }), "generate_image")
    # 链路写坏了就不自动补默认链路，用户能看见"它没生效"。
    assert _keys(result) == [("b", "apple-b")]


def test_chain_output_override_is_kept_and_fallback_does_not_duplicate():
    result = resolve_model_chain(_config({
        "generate_image": [{"provider": "a", "model": "apple-a", "output": "1:1"}],
    }), "generate_image")
    assert _keys(result) == [("a", "apple-a")]
    assert result[0].output == "1:1"
    assert result[0].model_options["model"] == "apple-a"


def test_chain_can_reference_a_model_by_alias():
    result = resolve_model_chain(_config({
        "generate_image": [{"provider": "a", "model": "苹果"}],
    }), "generate_image")
    assert _keys(result) == [("a", "apple-a")]
    assert result[0].model == "apple-a"


def test_unlisted_connection_is_not_appended_to_a_named_chain():
    result = resolve_model_chain(_config({
        "generate_image": [{"provider": "c", "model": "apple-c"}],
    }), "generate_image")
    assert _keys(result) == [("c", "apple-c")]


def test_non_dict_chain_items_are_tolerated_at_runtime():
    """读配置时坏链项不会炸；保存入口会在写入前拒绝（见下面的 strict 用例）。"""
    assert _keys(resolve_model_chain(_config({"generate_image": ["a"]}), "generate_image")) == [
        ("a", "apple-a"), ("b", "apple-b"), ("c", "apple-c"),
    ]


# -- 点名与只用模式 ---------------------------------------------------------

def test_named_model_prefers_the_requested_provider():
    result = resolve_model_chain(_config({}), "generate_image", provider="c", model="苹果")
    assert _keys(result) == [("c", "apple-c"), ("a", "apple-a"), ("b", "apple-b")]


def test_named_model_orders_by_chain_then_provider_order():
    result = resolve_model_chain(_config({
        "generate_image": [{"provider": "b", "model": "apple-b"}],
    }), "generate_image", model="苹果")
    assert _keys(result) == [("b", "apple-b"), ("a", "apple-a"), ("c", "apple-c")]


def test_strict_locks_the_whole_same_name_group_across_connections():
    result = resolve_model_chain(_config({
        "generate_image": [{"provider": "b", "model": "apple-b"}],
    }), "generate_image", model="苹果", strict=True)
    # 「只用苹果」不会再退回链路里其它名字，也不受链路只写了 b 的限制。
    assert _keys(result) == [("b", "apple-b"), ("a", "apple-a"), ("c", "apple-c")]


def test_strict_with_provider_locks_a_single_connection():
    result = resolve_model_chain(
        _config({}), "generate_image", provider="a", model="苹果", strict=True)
    assert _keys(result) == [("a", "apple-a")]


def test_provider_only_named_target_lists_that_connection_first():
    providers = [
        _provider("a", [{"model": "m-a1"}, {"model": "m-a2"}]),
        _provider("b", [{"model": "m-b1"}]),
    ]
    config = _config({}, providers=providers)
    assert _keys(resolve_model_chain(config, "generate_image", provider="a", strict=True)) == [
        ("a", "m-a1"), ("a", "m-a2"),
    ]
    assert _keys(resolve_model_chain(config, "generate_image", provider="a")) == [
        ("a", "m-a1"), ("a", "m-a2"), ("b", "m-b1"),
    ]


def test_strict_requires_an_explicit_target():
    with pytest.raises(ModelSelectionError, match="只用模式必须明确连接或模型"):
        resolve_model_chain(_config({}), "generate_image", strict=True)


@pytest.mark.parametrize("strict", ["false", "true", 1, None])
def test_strict_must_be_a_bool(strict):
    with pytest.raises(ModelSelectionError, match="strict 必须是布尔值"):
        resolve_model_chain(_config({}), "generate_image", model="苹果", strict=strict)


def test_unknown_feature_is_rejected():
    with pytest.raises(ModelSelectionError, match="不支持的模型功能"):
        resolve_model_chain(_config({}), "generate_audio")


@pytest.mark.parametrize("kwargs,message", [
    ({"provider": "zzz"}, "点名连接不存在"),
    ({"model": "没有这个名字"}, "点名目标"),
    ({"provider": "a", "model": "没有这个名字"}, "点名目标"),
])
def test_named_target_must_be_usable(kwargs, message):
    with pytest.raises(ModelSelectionError, match=message):
        resolve_model_chain(_config({}), "generate_image", **kwargs)


def test_naming_a_provider_orders_the_match_instead_of_restricting_it():
    """非 strict 时点名连接只让该入口排在前面，模型名仍在所有连接里匹配。"""
    result = resolve_model_chain(_config({}), "generate_image", provider="a", model="apple-b")
    assert _keys(result) == [("b", "apple-b"), ("a", "apple-a"), ("c", "apple-c")]


def test_capability_filter_applies_before_fallback():
    config = _config({})
    assert _keys(resolve_model_chain(config, "generate_video")) == []
    with pytest.raises(ModelSelectionError, match="点名目标"):
        resolve_model_chain(config, "generate_video", model="苹果")


def test_available_filter_limits_candidates():
    config = _config({})
    assert _keys(resolve_model_chain(config, "generate_image", available={"a"})) == [("a", "apple-a")]
    # 被过滤掉的连接里的模型不能再被点名顶上。
    with pytest.raises(ModelSelectionError, match="点名目标"):
        resolve_model_chain(config, "generate_image", model="apple-b", available={"a"})


def test_include_fallback_false_returns_only_the_named_group():
    providers = [
        _provider("a", [{"model": "apple-a", "name": "苹果"}]),
        _provider("b", [{"model": "apple-b", "name": "苹果"}]),
        _provider("c", [{"model": "apple-c", "name": "苹果"}, {"model": "other-c"}]),
    ]
    config = _config({
        "generate_image": [
            {"provider": "b", "model": "apple-b"},
            {"provider": "c", "model": "other-c"},
        ],
    }, providers=providers)
    with_fallback = resolve_model_chain(config, "generate_image", model="苹果")
    without = resolve_model_chain(
        config, "generate_image", model="苹果", include_fallback=False)
    assert _keys(with_fallback) == [
        ("b", "apple-b"), ("a", "apple-a"), ("c", "apple-c"), ("c", "other-c"),
    ]
    assert _keys(without) == [("b", "apple-b"), ("a", "apple-a"), ("c", "apple-c")]


def test_is_usable_filters_named_group_and_fallback():
    config = _config({})
    result = resolve_model_chain(
        config, "generate_image", model="苹果", is_usable=lambda item: item.provider_id != "b")
    assert _keys(result) == [("a", "apple-a"), ("c", "apple-c")]


# -- 保存入口：链项必须带 provider + model ---------------------------------

def _saving_config(chains, models=None):
    return settings.with_defaults({
        "providers": [{
            "id": "a",
            "template_key": "openai_images",
            "base_url": "https://a.example.test",
            "api_keys": [],
            "models": models or [{"model": "apple-a", "name": "苹果"}],
        }],
        "chains": chains,
    })


@pytest.mark.parametrize("chains,message", [
    ({"generate_image": ["a"]}, "格式不对"),
    ({"generate_image": ["a:1:1"]}, "格式不对"),
    ({"generate_image": [{"provider": "a"}]}, "没有选模型"),
    ({"generate_image": [{"provider": "a", "model_preset": "旧预设"}]}, "没有选模型"),
    ({"generate_image": [{"provider": "a", "model": "@root"}]}, "选的模型不在这条连接里"),
    ({"generate_image": [{"model": "apple-a"}]}, "没有选服务商"),
    ({"generate_image": [{"provider": "zzz", "model": "apple-z"}]}, "选的连接不存在"),
    ({"generate_image": [{"provider": "a", "model": "apple-b"}]}, "选的模型不在这条连接里"),
])
def test_saving_rejects_broken_chain_items(chains, message):
    with pytest.raises(ValueError, match=message):
        settings.normalize(_saving_config(chains), strict_chains=True)


def test_saving_rewrites_a_chain_alias_to_the_model_id():
    normalized = settings.normalize(_saving_config({
        "generate_image": [{"provider": "a", "model": "苹果"}],
    }), strict_chains=True)
    assert normalized["chains"]["generate_image"] == [
        {"provider": "a", "model": "apple-a", "output": ""},
    ]


def test_loading_skips_strings_and_keeps_broken_items():
    """只读加载不拦坏项：不是对象的项直接跳过，缺模型的项原样留着等修，写回时才拒绝。"""
    normalized = settings.normalize(_saving_config({
        "generate_image": [
            "a:1:1",
            {"provider": "a", "model_preset": "旧预设"},
            {"provider": "zzz", "model": "apple-z"},
        ],
    }))
    items = normalized["chains"]["generate_image"]
    assert len(items) == 2
    assert items[0]["provider"] == "a" and items[0]["model_preset"] == "旧预设"
    assert items[1]["provider"] == "zzz"


def test_saving_keeps_unknown_provider_fields():
    config = _saving_config({})
    config["providers"][0].update({
        "model": "legacy-model",
        "edit_model": "legacy-edit",
        "supports_edit": False,
        "model_presets": [{"id": "old"}],
        "default_image_preset": "old",
    })
    normalized = settings.normalize(config, strict_chains=True)
    provider = normalized["providers"][0]
    # 1.0 不再转发也不再清理这些字段：插件只读 models 行，其余原样留着
    assert provider["model"] == "legacy-model"
    assert provider["default_image_preset"] == "old"
    assert [row["model"] for row in provider["models"]] == ["apple-a"]
    assert provider["models"][0]["name"] == "苹果"
