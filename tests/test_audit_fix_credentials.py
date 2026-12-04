"""C01/C02 正向回归：仅合成配置，禁止任何真实外部操作。

1.0.0 起连接上不再有 model/edit_model 这类字段，也不再有「连接级模型字段
复制凭据」的专门检查；模型写在 providers[].models 行里，残留的旧字段原样保留、
不读也不清理。这里只保留仍然成立的保护：掩码/还原不泄露也不丢数据，
以及模型行参数不能把连接里已保存的凭据再写一遍。
"""
from copy import deepcopy
import json

import pytest

from core import credential_guard as G
from core import model_presets as M
from core import settings as S

SECRET = "fixture-audit-private-key-9876543210"
OWNER_KEY = "fixture-owner-key-1234567890"


def _config():
    owner = S.provider_defaults("tensorart_tams")
    owner.update(
        id="owner",
        api_keys=[OWNER_KEY],
        base_url="https://fixture.example.invalid/tams",
        models=[{"model": "123", "name": ""}],
        tams={"image": {"sdModel": "123"}, "video_model": "456", "video": {"sdModel": "456"}},
    )
    foreign = S.provider_defaults("openai_images")
    foreign.update(
        id="foreign",
        api_keys=[SECRET],
        base_url="https://fixture.example.invalid/v1",
        models=[{"model": "fixture-model", "name": ""}],
    )
    return S.with_defaults({"providers": [owner, foreign], "chains": {"generate_video": [{"provider": "owner", "model": "123"}]}})


def _canonical(config):
    """把配置规范化后再比：模型行的内部字段（id/features/parameters）由规范化重建。"""
    return S.normalize(S.with_defaults(config))


@pytest.mark.parametrize("placement", ["top", "tams", "video"])
def test_model_row_parameters_cannot_copy_a_saved_connection_credential(placement):
    """模型行参数会和连接的 tams 合并后一起检查，已保存的 Key 不能重复写进去。"""
    config = _config()
    if placement == "top":
        params = {"api_key": OWNER_KEY}
    elif placement == "tams":
        params = {"image": {"modelAccessKey": OWNER_KEY}}
    else:
        params = {"video": {"apiKey": OWNER_KEY}}
    config["providers"][0]["models"][0]["params"] = json.dumps(params, ensure_ascii=False)
    before = deepcopy(config)
    with pytest.raises(G.CredentialValueError) as caught:
        S.normalize(config)
    assert OWNER_KEY not in str(caught.value)
    assert config == before


def test_model_row_parameters_stay_out_of_the_public_config():
    """公开配置只下发模型 ID、别名和参数原文，连接自己的 Key 仍然被掩码。"""
    config = _config()
    # 只有 TAMS 连接允许给单个模型写参数（其它接口的参数统一在连接上），
    # 这里用合法的 TAMS 行参数验证「公开配置保留参数原文、连接 Key 仍被遮住」。
    params_text = json.dumps({"image": {"seed": 7}}, ensure_ascii=False)
    config["providers"][0]["models"][0]["params"] = params_text
    public = S.mask_providers(config)
    text = json.dumps(public, ensure_ascii=False)
    assert OWNER_KEY not in text and SECRET not in text
    assert public["providers"][0]["models"][0]["params"] == params_text
    assert _canonical(S.restore_keys(public, config)) == _canonical(config)


@pytest.mark.parametrize("legacy", [False, True])
def test_extra_body_mask_restore_preserves_credentials_types_and_custom_parameters(legacy):
    config = _config()
    body = {"api_key": "  " + SECRET + "  ", "quality": "high", "nested": {"access_token": 9876543210123456},
            "fields": [{"nodeId": "1", "field_name": "password", "field_value": "fixture-password-0123456789"}],
            "custom": {"label": "normal-value", "template_key": "fixture-nested-key-0123456789"}}
    config["providers"][0]["extra_body"] = json.dumps(body, ensure_ascii=False, indent=2) if legacy else body
    before = deepcopy(config)
    public = S.mask_providers(config)
    text = json.dumps(public, ensure_ascii=False)
    for secret in G.credential_values(config["providers"][0]):
        assert secret not in text
    visible = json.loads(public["providers"][0]["extra_body"]) if legacy else public["providers"][0]["extra_body"]
    assert visible["quality"] == "high" and visible["custom"]["label"] == "normal-value"
    assert _canonical(S.restore_keys(public, config)) == _canonical(config)
    assert config == before
    visible["api_key"] = "fixture-manually-replaced-key-9876543210"
    public["providers"][0]["extra_body"] = json.dumps(visible) if legacy else visible
    restored = S.restore_keys(public, config)
    saved = json.loads(restored["providers"][0]["extra_body"]) if legacy else restored["providers"][0]["extra_body"]
    assert saved["api_key"] == "fixture-manually-replaced-key-9876543210"
    assert saved["nested"] == body["nested"] and saved["fields"] == body["fields"]
    assert S.normalize(restored)["providers"][0]["extra_body"]["api_key"] == saved["api_key"]


def test_extra_body_corrupted_or_unrecoverable_masks_are_rejected():
    config = _config()
    config["providers"][0]["extra_body"] = {"api_key": SECRET, "quality": "high"}
    for mask in ("not-the-saved…mask", "broken�"):
        incoming = S.mask_providers(config)
        incoming["providers"][0]["extra_body"]["api_key"] = mask
        with pytest.raises(ValueError):
            S.restore_keys(incoming, config)


def test_known_credential_copy_in_anonymous_array_roundtrips_exactly():
    config = _config()
    config["providers"][0]["extra_body"] = {"api_key": SECRET, "quality": "high", "copies": [SECRET, {"label": SECRET}]}
    public = S.mask_providers(config)
    assert SECRET not in json.dumps(public, ensure_ascii=False)
    assert _canonical(S.restore_keys(public, config)) == _canonical(config)


def test_ambiguous_anonymous_credential_masks_are_not_guessed():
    config = _config()
    first, second = "test-secret-first-value-5678", "test-secret-second-value-5678"
    assert S.mask_key(first) == S.mask_key(second)
    config["providers"][0]["extra_body"] = {"api_key": first, "access_token": second, "copies": [first, second]}
    public = S.mask_providers(config)
    with pytest.raises(ValueError):
        S.restore_keys(public, config)


def test_video_test_whitelist_preserves_every_other_configuration_value():
    config = _config()
    config["providers"][0]["extra_body"] = {"api_key": SECRET, "quality": "high"}
    config["unrelated_custom"] = {"keep": [1, 2, 3]}
    before = deepcopy(config)
    params = S.video_test_parameters(config, "owner")
    params["provider"]["tams"]["seed"] = 19
    updated = S.apply_video_test_parameters(config, "owner", params)
    expected = deepcopy(config)
    expected["providers"][0]["tams"]["seed"] = 19
    assert updated == expected and config == before


@pytest.mark.parametrize("legacy", [False, True])
def test_public_dictionary_keys_mask_and_restore_exactly(legacy):
    config = _config()
    body = {SECRET: {"api_key": "  " + SECRET + "  "}, "quality": "high", "custom": {"label": "ordinary"}}
    config["providers"][0]["extra_body"] = json.dumps(body, indent=3) if legacy else body
    before = deepcopy(config)
    public = S.mask_providers(config)
    assert SECRET not in json.dumps(public, ensure_ascii=False)
    assert _canonical(S.restore_keys(public, config)) == _canonical(config) and config == before
    visible = json.loads(public["providers"][0]["extra_body"]) if legacy else public["providers"][0]["extra_body"]
    visible["quality"] = "standard"
    public["providers"][0]["extra_body"] = json.dumps(visible) if legacy else visible
    restored = S.restore_keys(public, config)
    actual = json.loads(restored["providers"][0]["extra_body"]) if legacy else restored["providers"][0]["extra_body"]
    assert actual[SECRET] == body[SECRET] and actual["custom"] == body["custom"]
    assert actual["quality"] == "standard"


@pytest.mark.parametrize("legacy", [False, True])
def test_dictionary_key_mask_collisions_do_not_silently_drop_data(legacy):
    config = _config()
    first, second = "test-first-private-key-value-9031", "test-second-private-key-value-9031"
    assert S.mask_key(first) == S.mask_key(second)
    config["providers"][1]["api_keys"] = [first, second]
    body = {first: "first", second: "second", "quality": "high"}
    config["providers"][0]["extra_body"] = json.dumps(body) if legacy else body
    before = deepcopy(config)
    with pytest.raises(ValueError):
        S.mask_providers(config)
    assert config == before


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"])
def test_multiline_api_keys_mask_restore_and_manual_replace(ending):
    config = _config()
    raw = "  " + SECRET + "  " + ending + "fixture-second-private-key-76543210" + ending
    config["providers"][1]["api_keys"] = raw
    before = deepcopy(config)
    public = S.mask_providers(config)
    assert SECRET not in json.dumps(public, ensure_ascii=False)
    assert _canonical(S.restore_keys(public, config)) == _canonical(config) and config == before
    public["providers"][1]["api_keys"] = "fixture-manual-new-private-key-908172635"
    saved = S.restore_keys(public, config)
    assert saved["providers"][1]["api_keys"] == "fixture-manual-new-private-key-908172635"
    assert S.normalize(saved)["providers"][1]["api_keys"] == ["fixture-manual-new-private-key-908172635"]


def test_invalid_tams_json_cannot_escape_public_when_scope_fails():
    config = _config()
    config["providers"][0]["tams"] = '{"api_key":"' + SECRET
    before = deepcopy(config)
    with pytest.raises(ValueError):
        M.credential_check_for_config(config)
    public = S.mask_providers(config)
    assert SECRET not in json.dumps(public, ensure_ascii=False) and config == before


def test_custom_non_model_numeric_parameters_stay_visible():
    config = _config()
    config["providers"][1]["api_keys"] = ["7"]
    config["providers"][0]["extra_body"] = {"custom_count": "0007", "quality": "high"}
    public = S.mask_providers(config)
    assert public["providers"][0]["extra_body"] == config["providers"][0]["extra_body"]
    assert _canonical(S.restore_keys(public, config)) == _canonical(config)
