"""TAMS 数值凭据的掩码与还原：只用合成数据，不请求任何服务。

1.0 起插件不再拦截「模型字段复制了别的连接凭据」，那部分用例已随功能删除；
这里只保留 TAMS 参数里原生数值密钥的掩码与按类型还原。
"""
from copy import deepcopy
import json

import pytest

from core import settings as S


FEATURES = ["generate_image", "edit_image"]
SECRET = "fixture-foreign-private-value-872634"


def _preset(**overrides):
    """构造可用于图片和编辑的最小模型行。"""
    result = {
        "id": "named_safe", "name": "安全模型", "model": "fixture-image-model",
        "features": FEATURES.copy(), "parameters": {},
    }
    result.update(overrides)
    return result


def _provider(identifier):
    """合成账户使用保留域名和假凭据。"""
    result = S.provider_defaults("openai_images")
    result.update({
        "id": identifier, "base_url": f"https://{identifier}.example.invalid/v1",
        "api_keys": [f"fixture-{identifier}-connection-key-0123456789"],
        "model": f"fixture-legacy-{identifier}", "model_presets": [],
    })
    return result


def _config():
    """两个合成连接：一个放模型行，一个放 TAMS 参数。"""
    owner, foreign = _provider("owner"), _provider("foreign")
    owner["model_presets"] = [_preset()]
    foreign["api_keys"] = [SECRET]
    return S.with_defaults({"providers": [owner, foreign], "chains": {"generate_image": ["owner"]}})


_SCALAR_CREDENTIALS = [(456789123456789, "456789123456789"), (123456789.125, "123456789.125")]


def _tams_numeric_tree(value, location):
    """构造与真实TAMS字段形状相同的合成凭据，不包含账户数据。"""
    if location == "binding":
        return {"fields": [{"nodeId": "fixture-node", "fieldName": "parameterAuthKey", "fieldValue": value}]}
    if location == "headers":
        return {"headers": {"X-Fixture": value}}
    return {"login_token": value}


def _tams_numeric_value(tree, location):
    tree = json.loads(tree) if isinstance(tree, str) else tree
    if location == "binding":
        return tree["fields"][0]["fieldValue"]
    if location == "headers":
        return tree["headers"]["X-Fixture"]
    return tree["login_token"]


def _tams_numeric_config(number, location, legacy):
    current = S.normalize(_config())
    tree = _tams_numeric_tree(number, location)
    current["providers"][1]["tams"] = json.dumps(tree, indent=2) if legacy else tree
    return current


@pytest.mark.parametrize("number,secret", _SCALAR_CREDENTIALS)
@pytest.mark.parametrize("location", ["token", "binding", "headers"])
@pytest.mark.parametrize("legacy", [False, True])
def test_tams_numeric_credential_mask_and_restore(number, secret, location, legacy):
    """公开配置不出现数值密钥，未改掩码回存保留其值和类型。"""
    current = _tams_numeric_config(number, location, legacy)
    before = deepcopy(current)
    public = S.mask_providers(current)
    assert secret not in json.dumps(public)
    assert _tams_numeric_value(public["providers"][1]["tams"], location) == S.mask_key(secret)
    restored = S.restore_keys(public, current)
    value = _tams_numeric_value(restored["providers"][1]["tams"], location)
    assert value == number and type(value) is type(number)
    assert current == before


@pytest.mark.parametrize("number,secret", _SCALAR_CREDENTIALS)
@pytest.mark.parametrize("location", ["token", "binding", "headers"])
@pytest.mark.parametrize("legacy", [False, True])
def test_tams_numeric_credential_existing_mask_restores_original_type(number, secret, location, legacy):
    """独立验证恢复分支，不让掩码阶段的红例遮住类型恢复错误。"""
    current = _tams_numeric_config(number, location, legacy)
    incoming = S.mask_providers(current)
    masked_tree = _tams_numeric_tree(S.mask_key(secret), location)
    incoming["providers"][1]["tams"] = json.dumps(masked_tree) if legacy else masked_tree
    restored = S.restore_keys(incoming, current)
    value = _tams_numeric_value(restored["providers"][1]["tams"], location)
    assert value == number and type(value) is type(number)


@pytest.mark.parametrize("value", [False, True])
def test_tams_numeric_credential_boolean_values_are_not_numeric_keys(value):
    """布尔开关保持布尔形状，不变成数值掩码或数值回存。"""
    current = _tams_numeric_config(value, "binding", False)
    public = S.mask_providers(current)
    assert _tams_numeric_value(public["providers"][1]["tams"], "binding") is value
    assert _tams_numeric_value(S.restore_keys(public, current)["providers"][1]["tams"], "binding") is value


def test_tams_numeric_credential_unchanged_colliding_list_keeps_each_type():
    """相同短掩码的未改列表按原序恢复，整数和等值浮点各自保留。"""
    current = {"api_keys": [9, 9.0]}
    restored = S._restore_tams_secrets({"api_keys": [S.mask_key("9"), S.mask_key("9.0")]}, current)
    assert restored["api_keys"] == [9, 9.0]
    assert [type(value) for value in restored["api_keys"]] == [int, float]


def test_tams_numeric_credential_ambiguous_equal_numbers_do_not_guess_type():
    """同一字段身份的不同数值类型不能因Python相等而被误认成唯一凭据。"""
    current = {"fields": [_tams_numeric_tree(value, "binding")["fields"][0] for value in (9, 9.0)]}
    incoming = _tams_numeric_tree(S.mask_key("9"), "binding")
    with pytest.raises(ValueError):
        S._restore_tams_secrets(incoming, current)
