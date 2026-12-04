"""配置接口返回 API 密钥时只能给出掩码。"""

from __future__ import annotations

import copy
import json

import pytest

from core.settings import mask_key, mask_providers, restore_keys, unmask_key

KEY = "sk-09ba1234567890abcdef1234567890abcdef3eb7"


def test_mask_key_hides_the_middle():
    masked = mask_key(KEY)

    assert masked.startswith("sk-0")
    assert masked.endswith("3eb7")
    assert KEY not in masked
    assert "…" in masked


def test_mask_key_handles_short_and_empty_values():
    assert mask_key("") == ""
    assert mask_key("abcd") == "…"
    assert mask_key("abcdefgh") == "…"


def test_mask_providers_leaves_the_rest_of_the_config_alone():
    config = {
        "providers": [
            {"id": "p1", "api_keys": [KEY, ""], "model": "gpt-image-2"},
        ],
        "section_queue": {"max_size": 8},
    }

    masked = mask_providers(config)

    assert masked["providers"][0]["api_keys"] == [mask_key(KEY), ""]
    assert masked["providers"][0]["model"] == "gpt-image-2"
    assert masked["section_queue"] == {"max_size": 8}
    # 原始配置保留真实密钥
    assert config["providers"][0]["api_keys"][0] == KEY


def test_restore_keys_puts_back_an_unchanged_mask():
    current = {"providers": [{"id": "p1", "api_keys": [KEY]}]}
    incoming = {"providers": [{"id": "p1", "api_keys": [mask_key(KEY)]}]}

    restored = restore_keys(incoming, current)

    assert restored["providers"][0]["api_keys"] == [KEY]


def test_restore_keys_keeps_a_newly_typed_key():
    current = {"providers": [{"id": "p1", "api_keys": [KEY]}]}
    incoming = {"providers": [{"id": "p1", "api_keys": ["sk-new-key-value"]}]}

    restored = restore_keys(incoming, current)

    assert restored["providers"][0]["api_keys"] == ["sk-new-key-value"]


def test_restore_keys_matches_a_mask_that_moved_position():
    second = "sk-second-key-0000000000000000000000"
    current = {"providers": [{"id": "p1", "api_keys": [KEY, second]}]}
    incoming = {
        "providers": [{"id": "p1", "api_keys": [mask_key(second), mask_key(KEY)]}]
    }

    restored = restore_keys(incoming, current)

    assert restored["providers"][0]["api_keys"] == [second, KEY]


def test_restore_keys_leaves_unknown_providers_untouched():
    incoming = {"providers": [{"id": "fresh", "api_keys": [mask_key(KEY)]}]}

    restored = restore_keys(incoming, {"providers": []})

    assert restored["providers"][0]["api_keys"] == [mask_key(KEY)]


def test_restore_keys_keeps_two_short_keys_apart():
    short_a, short_b = "abc", "xyz123"
    current = {"providers": [{"id": "p1", "api_keys": [short_a, short_b]}]}
    incoming = {
        "providers": [{"id": "p1", "api_keys": [mask_key(short_a), mask_key(short_b)]}]
    }

    restored = restore_keys(incoming, current)

    # 两个掩码同为 "…"；各槽位仍须保留自己的密钥。
    assert restored["providers"][0]["api_keys"] == [short_a, short_b]


def test_restore_keys_never_stores_a_bare_placeholder():
    current = {"providers": [{"id": "p1", "api_keys": [KEY]}]}
    incoming = {"providers": [{"id": "p1", "api_keys": ["…", KEY]}]}

    restored = restore_keys(incoming, current)

    assert restored["providers"][0]["api_keys"] == ["", KEY]


def test_unmask_key_maps_one_off_requests():
    config = {"providers": [{"id": "p1", "api_keys": [KEY]}]}

    assert unmask_key(mask_key(KEY), config) == KEY
    assert unmask_key("sk-typed-by-hand", config) == "sk-typed-by-hand"
    assert unmask_key("", config) == ""


def _tams_config(tams, *, as_string=False):
    value = json.dumps(tams, ensure_ascii=False) if as_string else tams
    return {"providers": [{"id": "tams", "template_key": "tensorart_tams", "api_keys": [KEY], "tams": value}]}


def _shown_tams(config):
    value = config["providers"][0]["tams"]
    return json.loads(value) if isinstance(value, str) else value


def _put_tams(config, value):
    raw = config["providers"][0]["tams"]
    config["providers"][0]["tams"] = json.dumps(value, ensure_ascii=False) if isinstance(raw, str) else value


@pytest.mark.parametrize("as_string", [False, True])
def test_tams_nested_secrets_are_masked_and_roundtrip_without_mutation(as_string):
    secrets = ["model-private-access-00001", "lora-private-access-00002", "short"]
    tams = {
        "image": {"sdModel": "123", "modelAccessKey": secrets[0], "lora": {"items": [
            {"loraModel": "456", "weight": 1.1, "loraAccessKey": secrets[1]},
        ]}},
        "video": {"model_access_key": secrets[2], "lora": {"items": [
            {"lora_model": "789", "weight": -0.5, "lora_access_key": secrets[1]},
        ]}},
        "future_options": {"token": secrets[0], "api_keys": secrets[:2], "values": [None, False, 1, "原文"]},
        "image_workflow": {"fields": {"fieldAttrs": [
            {"nodeId": "1", "fieldName": "modelAccessKey", "fieldValue": secrets[0]},
            {"nodeId": "2", "fieldName": "text", "fieldValue": "保留提示词"},
        ]}},
    }
    current = _tams_config(json.dumps(tams, ensure_ascii=False) if as_string else tams)
    before = copy.deepcopy(current)
    masked = mask_providers(current)
    assert all(secret not in json.dumps(masked, ensure_ascii=False) for secret in secrets)
    shown = masked["providers"][0]["tams"]
    shown = json.loads(shown) if as_string else shown
    assert shown["image"]["lora"]["items"][0]["weight"] == 1.1
    assert shown["future_options"]["values"] == [None, False, 1, "原文"]
    assert shown["image_workflow"]["fields"]["fieldAttrs"][1]["fieldValue"] == "保留提示词"
    restored = restore_keys(masked, current)
    actual = restored["providers"][0]["tams"]
    assert (json.loads(actual) if as_string else actual) == tams
    assert restored["providers"][0]["api_keys"] == [KEY]
    assert current == before
    assert masked["providers"][0]["tams"] != restored["providers"][0]["tams"]


def test_tams_restore_is_not_skipped_when_api_keys_are_absent():
    current = _tams_config({"image": {"modelAccessKey": KEY}})
    incoming = mask_providers(current)
    del incoming["providers"][0]["api_keys"]
    assert restore_keys(incoming, current)["providers"][0]["tams"] == current["providers"][0]["tams"]


@pytest.mark.parametrize("typed", ["brand-new-access-key", "", None])
def test_tams_restore_keeps_replaced_or_cleared_secrets(typed):
    current = _tams_config({"image": {"modelAccessKey": KEY}})
    incoming = mask_providers(current)
    incoming["providers"][0]["tams"]["image"]["modelAccessKey"] = typed
    assert restore_keys(incoming, current)["providers"][0]["tams"]["image"]["modelAccessKey"] == typed


@pytest.mark.parametrize("field", ["loraModel", "lora_model"])
def test_tams_lora_reordering_preserves_distinct_short_keys(field):
    current = _tams_config({"image": {"lora": {"items": [
        {field: "123", "weight": 1.0, "loraAccessKey": "abc"},
        {field: "456", "weight": 1.1, "loraAccessKey": "xyz"},
    ]}}})
    incoming = mask_providers(current)
    incoming["providers"][0]["tams"]["image"]["lora"]["items"].reverse()
    items = restore_keys(incoming, current)["providers"][0]["tams"]["image"]["lora"]["items"]
    assert [item["loraAccessKey"] for item in items] == ["xyz", "abc"]


def test_tams_template_field_reordering_preserves_distinct_short_keys():
    current = _tams_config({"image_workflow": {"fields": {"fieldAttrs": [
        {"nodeId": "1", "fieldName": "modelAccessKey", "fieldValue": "abc"},
        {"nodeId": "2", "fieldName": "modelAccessKey", "fieldValue": "xyz"},
    ]}}})
    incoming = mask_providers(current)
    incoming["providers"][0]["tams"]["image_workflow"]["fields"]["fieldAttrs"].reverse()
    fields = restore_keys(incoming, current)["providers"][0]["tams"]["image_workflow"]["fields"]["fieldAttrs"]
    assert [item["fieldValue"] for item in fields] == ["xyz", "abc"]


@pytest.mark.parametrize("mask", ["…", mask_key(KEY)])
@pytest.mark.parametrize("old_provider", [False, True])
def test_tams_unknown_masks_are_rejected_without_cross_provider_recovery(mask, old_provider):
    current = _tams_config({"image": {"modelAccessKey": KEY}})
    incoming = {"providers": [{"id": "tams" if old_provider else "new", "tams": {
        "video": {"modelAccessKey": mask},
    }}]}
    with pytest.raises(ValueError, match="TAMS 访问密钥掩码无法恢复"):
        restore_keys(incoming, current)


def test_tams_empty_provider_id_does_not_restore_secrets():
    current = _tams_config({"image": {"modelAccessKey": KEY}})
    current["providers"][0]["id"] = ""
    with pytest.raises(ValueError, match="TAMS 访问密钥掩码无法恢复"):
        restore_keys(mask_providers(current), current)


def test_tams_changed_lora_identity_does_not_reuse_another_models_mask():
    current = _tams_config({"image": {"lora": {"items": [
        {"loraModel": "123", "weight": 1.0, "loraAccessKey": KEY},
    ]}}})
    incoming = mask_providers(current)
    incoming["providers"][0]["tams"]["image"]["lora"]["items"][0]["loraModel"] = "456"
    with pytest.raises(ValueError, match="TAMS 访问密钥掩码无法恢复"):
        restore_keys(incoming, current)


def test_tams_duplicate_identities_with_ambiguous_short_keys_require_reentry():
    current = _tams_config({"image": {"lora": {"items": [
        {"loraModel": "123", "weight": 1.0, "loraAccessKey": "abc"},
        {"loraModel": "123", "weight": 1.0, "loraAccessKey": "xyz"},
    ]}}})
    with pytest.raises(ValueError, match="凭据掩码对应多份不同原值，请重新填写"):
        restore_keys(mask_providers(current), current)


def test_tams_identical_duplicate_identities_roundtrip():
    item = {"loraModel": "123", "weight": 1.0, "loraAccessKey": KEY}
    current = _tams_config({"image": {"lora": {"items": [item, copy.deepcopy(item)]}}})
    restored = restore_keys(mask_providers(current), current)
    # 0.15 起页面副本总会带一份 models 展示行（没有模型行时是空列表），
    # 保存时按这份列表原样写回；这里只核对凭据本身没丢、没串。
    assert restored["providers"][0]["models"] == []
    assert restored["providers"][0]["tams"] == current["providers"][0]["tams"]
    assert restored["providers"][0]["api_keys"] == current["providers"][0]["api_keys"]


@pytest.mark.parametrize("as_string", [False, True])
def test_tams_unknown_list_reordering_keeps_each_owners_short_secret(as_string):
    current = _tams_config({"future_options": {"accounts": [
        {"id": "A", "accessKey": "abc"}, {"id": "B", "accessKey": "xyz"},
    ]}}, as_string=as_string)
    before = copy.deepcopy(current)
    incoming = mask_providers(current)
    shown = _shown_tams(incoming)
    shown["future_options"]["accounts"].reverse()
    _put_tams(incoming, shown)
    actual = _shown_tams(restore_keys(incoming, current))["future_options"]["accounts"]
    assert [(item["id"], item["accessKey"]) for item in actual] == [("B", "xyz"), ("A", "abc")]
    assert current == before


@pytest.mark.parametrize("as_string", [False, True])
def test_tams_unknown_ambiguous_list_masks_require_reentry(as_string):
    current = _tams_config({"future_options": {"accounts": [
        {"id": "A", "accessKey": "abc"}, {"id": "A", "accessKey": "xyz"},
    ]}}, as_string=as_string)
    with pytest.raises(ValueError, match="凭据掩码对应多份不同原值，请重新填写"):
        restore_keys(mask_providers(current), current)


@pytest.mark.parametrize("as_string", [False, True])
def test_tams_unknown_list_metadata_changes_do_not_guess_a_secret_owner(as_string):
    current = _tams_config({"future_options": {"accounts": [
        {"id": "A", "accessKey": "abc"},
    ]}}, as_string=as_string)
    incoming = mask_providers(current)
    shown = _shown_tams(incoming)
    shown["future_options"]["accounts"][0]["id"] = "B"
    _put_tams(incoming, shown)
    with pytest.raises(ValueError, match="TAMS 访问密钥掩码无法恢复"):
        restore_keys(incoming, current)


@pytest.mark.parametrize("as_string", [False, True])
def test_tams_secret_container_objects_are_masked_and_restore_without_mutation(as_string):
    secret = "container-private-secret-00001"
    current = _tams_config({"future_options": {"api_keys": [
        {"value": secret, "enabled": True, "revision": 2},
    ]}}, as_string=as_string)
    before = copy.deepcopy(current)
    masked = mask_providers(current)
    assert secret not in json.dumps(masked, ensure_ascii=False)
    assert _shown_tams(restore_keys(masked, current)) == _shown_tams(current)
    assert current == before


@pytest.mark.parametrize("as_string", [False, True])
def test_tams_unknown_mask_inside_secret_container_objects_is_rejected(as_string):
    incoming = _tams_config({"future_options": {"api_keys": [
        {"value": "zzzz…zzzz"},
    ]}}, as_string=as_string)
    with pytest.raises(ValueError, match="TAMS 访问密钥掩码无法恢复"):
        restore_keys(incoming, {"providers": []})


@pytest.mark.parametrize("as_string", [False, True])
@pytest.mark.parametrize("scope", ["image", "video", "provider", "video_default", "image_workflow", "video_workflow"])
@pytest.mark.parametrize("replacement", [None, "explicit-new-owner-access-key"])
def test_tams_parent_identity_changes_require_an_explicit_access_key(as_string, scope, replacement):
    if scope.endswith("workflow"):
        payload = {scope: {"templateId": "123", "fields": {"fieldAttrs": [
            {"nodeId": "1", "fieldName": "modelAccessKey", "fieldValue": "abc"},
        ]}}}
    elif scope == "provider":
        payload = {"image": {"modelAccessKey": "abc"}}
    elif scope == "video_default":
        payload = {"video_model": "123", "video": {"modelAccessKey": "abc"}}
    else:
        payload = {scope: {"sdModel": "123", "modelAccessKey": "abc"}}
    current = _tams_config(payload, as_string=as_string)
    if scope == "provider":
        current["providers"][0]["model"] = "123"
    before = copy.deepcopy(current)
    incoming = mask_providers(current)
    shown = _shown_tams(incoming)
    if scope.endswith("workflow"):
        shown[scope]["templateId"] = "456"
        owner = shown[scope]["fields"]["fieldAttrs"][0]
        access_field = "fieldValue"
    elif scope == "provider":
        incoming["providers"][0]["model"] = "456"
        owner, access_field = shown["image"], "modelAccessKey"
    elif scope == "video_default":
        shown["video_model"] = "456"
        owner, access_field = shown["video"], "modelAccessKey"
    else:
        shown[scope]["sdModel"] = "456"
        owner, access_field = shown[scope], "modelAccessKey"
    if replacement is not None:
        owner[access_field] = replacement
    _put_tams(incoming, shown)
    if replacement is None:
        with pytest.raises(ValueError, match="TAMS 访问密钥掩码无法恢复"):
            restore_keys(incoming, current)
    else:
        actual = _shown_tams(restore_keys(incoming, current))
        access = actual[scope]["fields"]["fieldAttrs"][0]["fieldValue"] if scope.endswith("workflow") else actual["video" if scope == "video_default" else "image" if scope == "provider" else scope]["modelAccessKey"]
        assert access == replacement
    assert current == before


@pytest.mark.parametrize("as_string", [False, True])
def test_tams_unchanged_model_owner_keeps_secrets_after_an_ordinary_edit(as_string):
    current = _tams_config({"image": {"sdModel": "123", "width": 1024, "modelAccessKey": "abc", "lora": {"items": [
        {"loraModel": "456", "weight": 1.0, "loraAccessKey": "xyz"},
    ]}}}, as_string=as_string)
    incoming = mask_providers(current)
    shown = _shown_tams(incoming)
    shown["image"]["width"] = 512
    _put_tams(incoming, shown)
    actual = _shown_tams(restore_keys(incoming, current))["image"]
    assert actual["width"] == 512 and actual["modelAccessKey"] == "abc"
    assert actual["lora"]["items"][0]["loraAccessKey"] == "xyz"


@pytest.mark.parametrize("as_string", [False, True])
def test_tams_deep_unknown_mask_does_not_recurse_through_candidate_retries(as_string):
    value = mask_key(KEY)
    for _ in range(48):
        value = [value]
    incoming = _tams_config({"future_options": {"api_keys": value}}, as_string=as_string)
    with pytest.raises(ValueError, match="TAMS 访问密钥掩码无法恢复"):
        restore_keys(incoming, {"providers": []})
