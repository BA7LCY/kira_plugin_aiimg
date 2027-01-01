"""连接模型行（模型 ID + 别名）、模型快照与功能链选链的纯逻辑测试。

0.15.0 起「模型预设 + @root + 默认预设指针」已删除：连接下面直接挂模型行，
功能链按 {provider, model} 引用。这里锁的是现行契约：
链项必须带 provider+model、旧写法被拒、未知/越界目标不静默兜底、空链=默认链路。
"""
from copy import deepcopy
import json

import pytest

from core.chains import ChainItem, parse_chain_item
from core.model_presets import (
    ModelSelectionError,
    chain_issues,
    find_model,
    has_model_output_defaults,
    model_catalog,
    models_for_display,
    normalize_models,
    normalize_parameters,
    normalize_provider_model_fields,
    resolve_model_chain,
    snapshot_for_preset,
    target_key,
    validate_model_options,
)

IMAGE_FEATURES = ["generate_image", "edit_image", "generate_selfie", "generate_image_batch"]
VIDEO_MODELS_ALLOWED = {"text", "image", "keyframe", "reference"}
APPLE_PARAMS = {"extra_body": {"quality": "low", "nested": {"x": [1, 2]}}}


def provider(name):
    """一个图片连接；模型行按「模型 ID + 别名」写，没有旧的 model_presets。"""
    return {
        "id": name, "template_key": "openai_images",
        "api_keys": ["FAKE-account-key-" + name],
        "models": [
            {"model": "apple-" + name, "name": "苹果"},
            {"model": "android-" + name, "name": "安卓"},
        ],
    }


def config(chain=None):
    """A/B/C 三个连接；默认链先写 B 再写 A，用来区分「链顺序」和「连接顺序」。"""
    if chain is None:
        chain = [
            {"provider": "B", "model": "apple-B"},
            {"provider": "A", "model": "apple-A"},
        ]
    return {
        "providers": [provider(p) for p in "ABC"],
        "chains": {"generate_image": chain},
    }


def ids(chain):
    return [(item.provider_id, item.model) for item in chain]


def tams_provider(**overrides):
    """TAMS 连接的模型 ID 必须是数字文本，所以行 ID 用 111/222。"""
    data = {
        "id": "tams", "template_key": "tensorart_tams",
        "api_keys": ["FAKE-tams-key"],
        "models": [{"model": "111", "name": "图片"}, {"model": "222", "name": "影片"}],
    }
    data.update(overrides)
    return data


def preset_row(name="苹果", model="apple-A", **overrides):
    """直接构造一条内部行，用来单独验证快照（不经过连接）。"""
    row = {
        "id": "apple-A", "name": name, "model": model, "default_size": "",
        "features": list(IMAGE_FEATURES), "video_modes": [],
        "parameters": deepcopy(APPLE_PARAMS),
    }
    row.update(overrides)
    return row


# ---------- 选链：同名组顺序、strict、点名 ----------


def test_same_name_order_is_chain_first_then_original_provider_order():
    cfg = config([
        {"provider": "B", "model": "apple-B"},
        {"provider": "A", "model": "apple-A"},
        {"provider": "C", "model": "android-C"},
    ])
    before = deepcopy(cfg)
    result = resolve_model_chain(cfg, "generate_image", model="苹果")
    # 同名组按链里出现的顺序 B、A，其余按连接顺序 C；链里另外那个目标最后兜底。
    assert ids(result) == [
        ("B", "apple-B"), ("A", "apple-A"), ("C", "apple-C"), ("C", "android-C"),
    ]
    assert cfg == before


@pytest.mark.parametrize("feature", IMAGE_FEATURES)
def test_empty_chain_is_the_default_chain_and_naming_keeps_only_the_named_group(feature):
    cfg = config([])
    # 链留空就是默认链路：按服务商列表顺序把所有可用模型依次排上。
    assert ids(resolve_model_chain(cfg, feature)) == [
        ("A", "apple-A"), ("A", "android-A"),
        ("B", "apple-B"), ("B", "android-B"),
        ("C", "apple-C"), ("C", "android-C"),
    ]
    # 「只用某个名字」= strict，只留同名组，不追加别的连接/名字。
    assert ids(resolve_model_chain(cfg, feature, model="苹果", strict=True)) == [
        ("A", "apple-A"), ("B", "apple-B"), ("C", "apple-C"),
    ]


def test_explicit_empty_feature_ignores_default_targets_while_missing_key_inherits_them():
    cfg = config([])
    cfg["chains"]["default"] = [{"provider": "C", "model": "apple-C"}]
    # 显式空链表示这个功能没写链，于是铺满所有模型，不会去用 default 里的目标。
    assert ids(resolve_model_chain(cfg, "generate_image")) == [
        ("A", "apple-A"), ("A", "android-A"),
        ("B", "apple-B"), ("B", "android-B"),
        ("C", "apple-C"), ("C", "android-C"),
    ]
    # 功能键完全没写时才吃 default 链的目标。
    assert ids(resolve_model_chain(cfg, "edit_image")) == [("C", "apple-C")]


def test_unqualified_strict_locks_the_name_group_not_the_first_connection():
    assert ids(resolve_model_chain(config(), "generate_image", model="苹果", strict=True)) == [
        ("B", "apple-B"), ("A", "apple-A"), ("C", "apple-C"),
    ]


def test_qualified_preference_moves_the_named_connection_first():
    result = resolve_model_chain(config(), "generate_image", provider="A", model="苹果")
    assert ids(result) == [("A", "apple-A"), ("B", "apple-B"), ("C", "apple-C")]


def test_qualified_strict_locks_one_entry():
    assert ids(resolve_model_chain(config(), "generate_image", provider="A", model="苹果", strict=True)) == [
        ("A", "apple-A"),
    ]


def test_provider_only_lists_all_rows_of_that_connection_and_keeps_chain_order_first():
    # 只点名连接：先用链里该连接的行（apple-A），再补该连接剩下的行（android-A），最后才是链上的别的连接。
    result = resolve_model_chain(config(), "generate_image", provider="A")
    assert ids(result) == [
        ("A", "apple-A"), ("A", "android-A"), ("B", "apple-B"),
    ]


def test_strict_provider_does_not_cross_connections():
    cfg = config([])
    assert ids(resolve_model_chain(cfg, "generate_image", provider="A", strict=True)) == [
        ("A", "apple-A"), ("A", "android-A"),
    ]


def test_unnamed_chain_returns_exactly_its_targets_in_chain_order():
    cfg = config([
        {"provider": "C", "model": "android-C"},
        {"provider": "A", "model": "apple-A"},
    ])
    assert ids(resolve_model_chain(cfg, "generate_image")) == [
        ("C", "android-C"), ("A", "apple-A"),
    ]


def test_string_chain_items_are_skipped_and_reported():
    cfg = config(["B", "A"])
    before = deepcopy(cfg)
    # 1.0 起只认 {provider, model}：字符串链项一律当格式错误跳过，等效于这条链没写，于是走默认链路。
    assert ids(resolve_model_chain(cfg, "generate_image")) == [
        ("A", "apple-A"), ("A", "android-A"),
        ("B", "apple-B"), ("B", "android-B"),
        ("C", "apple-C"), ("C", "android-C"),
    ]
    issues = [issue for issue in chain_issues(cfg) if issue["code"] == "chain-item-format"]
    # 字符串里读不出连接，所以 provider 是空字符串，只保留位置
    assert [(issue["provider"], issue["index"]) for issue in issues] == [("", 0), ("", 1)]
    assert cfg == before


def test_default_chain_key_applies_when_the_feature_has_no_entries_and_deduplicates_targets():
    cfg = config([])
    cfg["chains"] = {"default": [
        {"provider": "A", "model": "android-A"},
        {"provider": "A", "model": "android-A"},
        {"provider": "B", "model": "apple-B"},
    ]}
    result = resolve_model_chain(cfg, "generate_image")
    assert ids(result) == [("A", "android-A"), ("B", "apple-B")]
    assert len({target_key(item) for item in result}) == len(result)


def test_chain_entry_output_applies_only_to_its_own_target():
    cfg = config([
        {"provider": "B", "model": "android-B", "output": "9:16"},
        {"provider": "A", "model": "android-A", "output": "3:4"},
    ])
    result = resolve_model_chain(cfg, "generate_image")
    assert ids(result) == [("B", "android-B"), ("A", "android-A")]
    assert [item.output for item in result] == ["9:16", "3:4"]
    # 点名同名组时用的是组内成员，不继承某个链项的画幅覆盖。
    named = resolve_model_chain(cfg, "generate_image", model="苹果", strict=True)
    assert [item.output for item in named] == ["", "", ""]


def test_unavailable_connections_are_skipped_but_other_names_are_not_added():
    cfg = config([])
    assert ids(resolve_model_chain(
        cfg, "generate_image", model="苹果", strict=True, available={"A", "C"},
    )) == [("A", "apple-A"), ("C", "apple-C")]
    with pytest.raises(ModelSelectionError):
        resolve_model_chain(cfg, "generate_image", provider="B", model="苹果", strict=True, available={"A", "C"})


def test_capability_filter_rejects_a_named_model_that_cannot_do_the_feature():
    owner = {
        "id": "vid", "template_key": "agnes_video", "api_keys": ["FAKE-video-key"],
        "models": [{"model": "v-1", "name": "苹果"}],
    }
    cfg = {"providers": [owner], "chains": {"edit_image": []}}
    # 能力过滤先于兜底：这个模板没有改图能力，点名它也得报错，不能悄悄换别的。
    with pytest.raises(ModelSelectionError, match="不支持"):
        resolve_model_chain(cfg, "edit_image", model="苹果")
    assert ids(resolve_model_chain(cfg, "generate_video", model="苹果")) == [("vid", "v-1")]


def test_is_usable_callback_applies_to_named_and_fallback_targets():
    cfg = config([
        {"provider": "B", "model": "android-B"},
        {"provider": "A", "model": "android-A"},
    ])
    result = resolve_model_chain(
        cfg, "generate_image", model="苹果", is_usable=lambda item: item.provider_id != "B",
    )
    assert ids(result) == [("A", "apple-A"), ("C", "apple-C"), ("A", "android-A")]


@pytest.mark.parametrize("args", [
    {"provider": "missing"},
    {"model": "没有这个名字"},
    {"provider": "A", "model": "没有这个名字"},
    {"model": "@root"},
    {"strict": True},
    {"strict": "false"},
])
def test_unknown_and_ambiguous_selection_fails_closed(args):
    with pytest.raises(ModelSelectionError):
        resolve_model_chain(config(), "generate_image", **args)


def test_provider_casefold_unique_lookup():
    assert ids(resolve_model_chain(
        config(), "generate_image", provider="a", model="苹果", strict=True,
    )) == [("A", "apple-A")]


def test_batch_feature_uses_the_generate_image_chain():
    cfg = config()
    assert ids(resolve_model_chain(cfg, "generate_image_batch")) == ids(
        resolve_model_chain(cfg, "generate_image"))


def test_connection_without_model_rows_contributes_nothing():
    owner = provider("A")
    owner["models"] = []
    cfg = {"providers": [owner], "chains": {}}
    assert resolve_model_chain(cfg, "generate_image") == []
    with pytest.raises(ModelSelectionError):
        resolve_model_chain(cfg, "generate_image", provider="A", strict=True)


def test_chain_target_that_no_longer_exists_is_reported_and_not_replaced_by_the_first_model():
    cfg = config([{"provider": "A", "model": "没有这个模型"}])
    # 链里指向不存在的模型时不会悄悄退回该连接的第一个模型。
    assert resolve_model_chain(cfg, "generate_image") == []
    assert [(issue["code"], issue["provider"], issue["index"]) for issue in chain_issues(cfg)] == [
        ("missing-model", "A", 0),
    ]


def test_chain_items_never_carry_embedded_snapshots_and_envelopes_are_strict():
    item = parse_chain_item({"provider": "A", "model": "apple-A", "model_snapshot": {"model": "evil"}})
    assert (item.provider_id, item.model) == ("A", "apple-A")
    assert item.model_options is None

    owner = provider("A")
    envelope = {
        "preset_id": "apple-A", "name": "苹果", "template_key": "openai_images",
        "model": "apple-A", "default_size": "", "features": list(IMAGE_FEATURES),
        "video_modes": [], "parameters": {},
    }
    assert validate_model_options(envelope, owner)["model"] == "apple-A"
    with pytest.raises(ValueError, match="字段不完整"):
        validate_model_options({**envelope, "extra": 1}, owner)
    with pytest.raises(ValueError, match="名称无效"):
        validate_model_options({**envelope, "name": "\x01坏名字"}, owner)
    with pytest.raises(ValueError, match="缺少模型ID"):
        validate_model_options({**envelope, "model": ""}, owner)
    with pytest.raises(ValueError, match="声明了接口不支持的功能"):
        validate_model_options(
            {**envelope, "template_key": "agnes_video", "features": ["edit_image"]}, owner)


# ---------- 模型行：ID、别名、重复与遗留字段 ----------


def test_cross_connection_names_form_a_group_while_local_duplicates_are_rejected():
    # 跨连接同名可以成组
    assert ids(resolve_model_chain(config([]), "generate_image", model="苹果", strict=True)) == [
        ("A", "apple-A"), ("B", "apple-B"), ("C", "apple-C"),
    ]
    # 同一条连接里两个别名撞名要拒绝
    p = provider("A")
    p["models"][1]["name"] = "苹果"
    with pytest.raises(ValueError, match="别名重复"):
        normalize_models(p)
    # 同一连接里模型 ID 也不能重复
    p = provider("A")
    p["models"][1]["model"] = "apple-A"
    with pytest.raises(ValueError, match="模型 ID 重复"):
        normalize_models(p)


def test_invalid_model_rows_are_rejected_with_useful_messages():
    p = provider("A")
    p["models"][0]["name"] = {"not": "text"}
    with pytest.raises(ValueError, match="别名必须是文本"):
        normalize_models(p)

    p = provider("A")
    p["models"].append("apple-X")
    with pytest.raises(ValueError, match="模型 ID 和别名"):
        normalize_models(p)

    p = provider("A")
    p["models"].append({"nmae": "typo"})
    with pytest.raises(ValueError, match="找不到模型 ID"):
        normalize_models(p)

    p = provider("A")
    p["models"].append({"model": "", "name": "只剩别名"})
    with pytest.raises(ValueError, match="模型 ID 不能为空"):
        normalize_models(p)

    p = provider("A")
    p["models"][0]["name"] = "坏\x01名字"
    with pytest.raises(ValueError, match="控制字符"):
        normalize_models(p)

    p = provider("A")
    p["models"][0]["params"] = {"extra_body": {"quality": "high"}}
    with pytest.raises(ValueError, match="只有 TAMS"):
        normalize_models(p)


def test_row_id_is_derived_from_model_so_renaming_the_alias_keeps_ids_and_chain_references():
    p = provider("A")
    before = normalize_models(p)
    renamed = deepcopy(p)
    renamed["models"][0]["name"] = "梨"
    after = normalize_models(renamed)
    assert after[0]["id"] == before[0]["id"]
    assert after[0]["name"] == "梨"
    assert after[0]["model"] == "apple-A"
    assert find_model(after, "apple-A")["id"] == before[0]["id"]
    # 链项存的是模型 ID，改别名后照样命中；旧别名不再命中。
    cfg = {"providers": [renamed], "chains": {"generate_image": [{"provider": "A", "model": "apple-A"}]}}
    assert ids(resolve_model_chain(cfg, "generate_image")) == [("A", "apple-A")]
    with pytest.raises(ModelSelectionError):
        resolve_model_chain(cfg, "generate_image", model="苹果", strict=True)


def test_row_ids_are_deterministic_and_normalize_does_not_mutate_the_input():
    p = provider("A")
    before = deepcopy(p)
    first = [row["id"] for row in normalize_models(p)]
    assert [row["id"] for row in normalize_models(p)] == first
    assert p == before
    assert all(row.startswith("model_") and len(row) == len("model_") + 16 for row in first)


def test_old_connection_fields_are_left_alone_and_raise_no_chain_issues():
    """1.0 只认模型行：不再转发、也不再清理旧连接字段，更不再报旧写法。"""
    p = provider("A")
    p.update(
        model="legacy-model", edit_model="legacy-edit", supports_edit=True,
        default_image_preset="A_apple", model_presets=[{"id": "A_apple", "name": "苹果"}],
    )
    result = normalize_provider_model_fields(p)
    # 其它字段原样保留，插件既不读也不删
    assert result["model"] == "legacy-model"
    assert result["default_image_preset"] == "A_apple"
    assert [row["model"] for row in result["models"]] == ["apple-A", "android-A"]

    codes = {issue["code"] for issue in chain_issues({"providers": [p], "chains": {}})}
    assert not [code for code in codes if code.startswith("legacy-")]


def test_switching_a_connection_to_a_plain_image_interface_rejects_leftover_row_parameters():
    p = provider("A")
    p["models"][0]["params"] = {"tams": {"seed": 7}}
    with pytest.raises(ValueError, match="只有 TAMS"):
        normalize_models(p)
    p["models"][0]["params"] = ""
    assert [row["model"] for row in normalize_models(p)] == ["apple-A", "android-A"]


# ---------- 快照与参数安全 ----------


def test_snapshot_and_thawed_backend_options_are_independent():
    p = provider("A")
    row = preset_row()
    snap = snapshot_for_preset(p, row, "generate_image")
    thawed = snap.as_dict()
    thawed["parameters"]["extra_body"]["nested"]["x"].append(3)
    assert snap.as_dict()["parameters"]["extra_body"]["nested"]["x"] == [1, 2]
    row["model"] = "changed-after-queue"
    assert snap.as_dict()["model"] == "apple-A"

    item = ChainItem("A", "", "apple-A", snap.payload_json)
    item.model_options["parameters"]["extra_body"]["nested"]["x"].append(4)
    assert item.model_options["parameters"]["extra_body"]["nested"]["x"] == [1, 2]


def test_snapshot_fingerprint_changes_with_model_parameters():
    p = provider("A")
    row = preset_row()
    first = snapshot_for_preset(p, row, "generate_image")
    row["parameters"]["extra_body"]["quality"] = "high"
    assert snapshot_for_preset(p, row, "generate_image").fingerprint != first.fingerprint


@pytest.mark.parametrize("params", [
    {"api_keys": ["DO-NOT-PERSIST"]}, {"base_url": "https://bad.example"}, {"max_concurrent": 12},
    {"extra_body": {"headers": {"Authorization": "DO-NOT-PERSIST"}}},
    {"extra_body": {"nested": {"apiKey": "DO-NOT-PERSIST"}}},
    {"async_task": {"poll_url": "/other/{id}"}}, {"extra_body": {"async_task": {"timeout": 99}}},
    {"extra_body": {"poll_interval": 1}}, {"extra_body": {"__proto__": {}}},
    {"extra_body": {"seed": float("nan")}},
])
def test_parameters_never_contain_credentials_network_or_unsafe_values(params):
    with pytest.raises(ValueError) as caught:
        normalize_parameters(params, template_key="openai_images")
    assert "DO-NOT-PERSIST" not in str(caught.value)


def test_parsing_only_async_dialect_is_allowed():
    opts = {"async_task": {"id_paths": ["job.id"], "state_paths": "job.state", "success_states": ["done"]}}
    assert normalize_parameters(opts, template_key="openai_images") == opts


def test_tams_workflow_credential_binding_rejected_without_printing_value():
    params = {"tams": {"video_workflow": {"fields": [
        {"fieldAttrs": [{"fieldName": "accessKey", "fieldValue": "DO-NOT-PERSIST"}]},
    ]}}}
    with pytest.raises(ValueError) as caught:
        normalize_parameters(params, template_key="tensorart_tams")
    assert "DO-NOT-PERSIST" not in str(caught.value)


@pytest.mark.parametrize("destination", ["name", "model", "params"])
def test_a_saved_connection_key_cannot_be_written_into_a_model_row(destination):
    owner = tams_provider()
    secret = owner["api_keys"][0]
    row = owner["models"][0]
    if destination == "params":
        row["params"] = {"tams": {"image": {"sdModel": secret}}}
    else:
        row[destination] = secret
    with pytest.raises(ValueError, match="凭据") as caught:
        normalize_models(owner)
    assert secret not in str(caught.value)
    text = json.dumps(model_catalog({"providers": [owner], "chains": {}}), ensure_ascii=False)
    assert secret not in text


@pytest.mark.parametrize("length", range(1, 10))
def test_exact_short_known_connection_credentials_cannot_be_model_names(length):
    owner = tams_provider()
    owner["api_keys"] = ["z" * length]
    owner["models"][0]["name"] = "z" * length
    with pytest.raises(ValueError, match="凭据"):
        normalize_models(owner)
    text = json.dumps(model_catalog({"providers": [owner], "chains": {}}), ensure_ascii=False)
    assert "z" * length not in text


def test_public_application_identity_is_not_mistaken_for_a_saved_credential():
    owner = provider("A")
    owner["balance_app_id"] = "public-application-identity"
    owner["models"][0]["name"] = owner["balance_app_id"]
    assert normalize_models(owner)[0]["name"] == owner["balance_app_id"]


@pytest.mark.parametrize("shape", ["deep", "cycle"])
def test_parameter_prevalidation_is_bounded(shape):
    data = {}
    if shape == "cycle":
        data["n"] = data
    else:
        for _ in range(1500):
            data = {"n": data}
    with pytest.raises(ValueError, match="嵌套|循环"):
        normalize_parameters({"tams": {"video_workflow": data}}, template_key="tensorart_tams")


# ---------- TAMS 行 ----------


def test_tams_image_and_video_rows_use_their_own_model_ids():
    owner = tams_provider()
    cfg = {"providers": [owner], "chains": {
        "generate_image": [{"provider": "tams", "model": "111"}],
        "generate_video": [{"provider": "tams", "model": "222"}],
    }}
    image = resolve_model_chain(cfg, "generate_image")[0]
    video = resolve_model_chain(cfg, "generate_video")[0]
    assert (image.model, image.model_options["model"]) == ("111", "111")
    assert (video.model, video.model_options["model"]) == ("222", "222")
    # TAMS 行的视频模式由模板统一给全，行上不再单独限一种。
    assert set(video.model_options["video_modes"]) == VIDEO_MODELS_ALLOWED


def test_the_row_model_wins_over_a_leftover_video_model_parameter():
    owner = tams_provider()
    # TAMS 行内参数就是连接 tams 段那一层（会被合并进 parameters.tams）。
    owner["models"][0]["params"] = {"video_model": "999"}
    cfg = {"providers": [owner], "chains": {"generate_image": [{"provider": "tams", "model": "111"}]}}
    item = resolve_model_chain(cfg, "generate_image")[0]
    # 行模型 ID 就是本次目标；旧的 video_model 参数不再覆盖它。
    assert item.model == "111"
    assert item.model_options["model"] == "111"
    # 那个参数照旧存在，只是不再决定本次用哪个模型。
    assert item.model_options["parameters"]["tams"]["video_model"] == "999"


# ---------- 公开目录 / 展示行 ----------


def test_models_for_display_only_exposes_public_row_fields():
    cfg = config()
    display = models_for_display(cfg)
    assert display["A"] == [
        {"model": "apple-A", "name": "苹果"}, {"model": "android-A", "name": "安卓"},
    ]
    assert "FAKE-account-key-A" not in json.dumps(display, ensure_ascii=False)


def test_tams_model_row_trigger_round_trips_and_is_frozen_only_for_its_row():
    owner = tams_provider(tams={"image": {"sdModel": "900", "lora": {"items": [{"loraModel": "901", "weight": 0.8}]}}})
    owner["models"][0]["lora_trigger_word"] = "<qwen-style>"
    owner["models"][1]["lora_trigger_word"] = "<k2-style>"
    rows = normalize_models(owner)
    assert rows[0]["lora_trigger_word"] == "<qwen-style>"
    assert rows[1]["lora_trigger_word"] == "<k2-style>"
    assert rows[0]["parameters"]["tams"]["image"]["lora"]["items"] == [{"loraModel": "901", "weight": 0.8}]
    first = snapshot_for_preset(owner, rows[0], "generate_image").as_dict()
    second = snapshot_for_preset(owner, rows[1], "generate_image").as_dict()
    assert first["lora_trigger_word"] == "<qwen-style>"
    assert second["lora_trigger_word"] == "<k2-style>"
    assert "lora_trigger_word" not in first["parameters"]
    assert normalize_models({"id": "old", "template_key": "tensorart_tams", "models": [{"model": "333", "name": "Old"}]})[0]["lora_trigger_word"] == ""


def test_lora_trigger_is_not_accepted_for_non_tams_rows():
    owner = provider("plain")
    owner["models"][0]["lora_trigger_word"] = "<must-not-apply>"
    with pytest.raises(ValueError, match="只适用于 TAMS"):
        normalize_models(owner)


def test_tams_trigger_validation_rejects_non_text_or_control_chars():
    owner = tams_provider()
    owner["models"][0]["lora_trigger_word"] = 7
    with pytest.raises(ValueError, match="触发词"):
        normalize_models(owner)
    owner["models"][0]["lora_trigger_word"] = "bad\x00word"
    with pytest.raises(ValueError, match="触发词"):
        normalize_models(owner)


def test_catalog_matches_server_group_order_and_never_carries_parameters_or_keys():
    cfg = config()
    result = model_catalog(cfg)
    apples = next(group for group in result["groups"]["generate_image"] if group["name"] == "苹果")
    assert [member["provider"] for member in apples["members"]] == ["B", "A", "C"]
    assert "parameters" not in result["targets"][0]
    text = json.dumps(result, ensure_ascii=False)
    for p in cfg["providers"]:
        assert p["api_keys"][0] not in text


def test_catalog_reports_a_broken_connection_without_publishing_rows():
    owner = provider("A")
    owner["models"] = [
        {"model": "apple-A", "name": "苹果"},
        {"model": "apple-A", "name": "梨"},
    ]
    catalogue = model_catalog({"providers": [owner], "chains": {}})
    assert catalogue["targets"] == []
    assert catalogue["groups"]["generate_image"] == []
    assert set(catalogue["errors"]) == {"A"}
    assert "FAKE-account-key-A" not in json.dumps(catalogue, ensure_ascii=False)


def test_catalog_refuses_to_publish_anything_when_the_config_is_unsafe():
    catalogue = model_catalog({"providers": {"not": "a list"}, "chains": {}})
    assert catalogue["targets"] == []
    assert "configuration" in catalogue["errors"]


# ---------- 输出默认值 ----------


def test_model_json_output_defaults_skip_unrelated_global_size_injection():
    options = {"default_size": "", "parameters": {"tams": {"image": {"width": 1024, "height": 1024}}}}
    assert has_model_output_defaults(options)
    assert has_model_output_defaults({"default_size": "", "parameters": {"tams": {"image_workflow": {"params": {}}}}})
    assert not has_model_output_defaults({"default_size": "", "parameters": {}})


# ---------- 模型 ID / 别名的长度边界（按字符数算，不按字节或 UTF-16 单元） ----------


def test_model_id_limit_is_256_chars_and_the_error_names_it():
    owner = provider("A")
    owner["models"] = [{"model": "😀" * 256, "name": "苹果"}]
    assert normalize_models(owner)[0]["model"] == "😀" * 256
    owner["models"] = [{"model": "x" * 256, "name": "苹果"}]
    assert normalize_models(owner)[0]["model"] == "x" * 256
    owner["models"] = [{"model": "😀" * 257, "name": "苹果"}]
    with pytest.raises(ValueError, match="256"):
        normalize_models(owner)


def test_model_alias_limit_is_80_chars_and_the_error_names_it():
    owner = provider("A")
    owner["models"] = [{"model": "apple-A", "name": "😀" * 80}]
    assert normalize_models(owner)[0]["name"] == "😀" * 80
    owner["models"] = [{"model": "apple-A", "name": "x" * 80}]
    assert normalize_models(owner)[0]["name"] == "x" * 80
    owner["models"] = [{"model": "apple-A", "name": "😀" * 81}]
    with pytest.raises(ValueError, match="80"):
        normalize_models(owner)

