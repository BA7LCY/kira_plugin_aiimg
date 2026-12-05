"""纯凭据工具测试：只用合成数据，不导入框架或访问外部服务。"""
import json
from types import MappingProxyType, SimpleNamespace

import pytest

from core.credential_guard import (
    CredentialValueError, assert_no_credential_values, collect_credentials,
    contains_credential_value, credential_values, make_credential_check,
)


def test_collect_each_owner_without_treating_public_template_as_secret():
    owners = [
        {"template_key": "openai_images", "api_keys": ["FAKE-first-key"],
         "model_presets": [{"name": "not-a-credential", "parameters": {"token": "ignored-model-token"}}]},
        MappingProxyType({"template_key": "tensorart_tams", "balance_app_id": "public-app", "balance_login_token": "FAKE-login-token"}),
    ]
    values = collect_credentials(owners, extra_values=["FAKE-explicit-key"])
    assert values == frozenset({"FAKE-first-key", "FAKE-login-token", "FAKE-explicit-key"})
    make_credential_check(values)({"template_key": "openai_images", "app_id": "public-app"})


def test_legacy_json_and_workflow_bindings_are_decoded():
    owner = {"api_keys": [], "tams": json.dumps({
        "params": [{"fieldName": "modelAccessKey", "fieldValue": "FAKE-workflow-key"}],
        "nested": {"field_name": "password", "field_value": "FAKE-password"},
    })}
    assert credential_values(owner) == {"FAKE-workflow-key", "FAKE-password"}
    assert credential_values(SimpleNamespace(api_keys=["FAKE-object-key"])) == {"FAKE-object-key"}


def test_nested_template_key_is_not_public_connection_metadata():
    assert credential_values({"template_key": "openai_images", "extra_body": {"template_key": "FAKE-nested-key"}}) == {"FAKE-nested-key"}


@pytest.mark.parametrize("length", [1, 3, 7, 8, 16])
def test_short_exact_and_long_substring_policy(length):
    secret = "x" * length
    check = make_credential_check([secret])
    with pytest.raises(CredentialValueError) as caught:
        check({"label": secret})
    assert str(caught.value) == "模型预设不能保存已配置的连接凭据"
    wrapped = "prefix:" + secret + ":suffix"
    assert contains_credential_value(wrapped, [secret]) is (length >= 8)
    if length >= 8:
        with pytest.raises(CredentialValueError):
            check({wrapped: "value"})
    else:
        check({"label": wrapped})


def test_factory_freezes_input_without_retaining_owner():
    source = ["FAKE-initial-key"]
    check = make_credential_check(source)
    source[:] = ["FAKE-replaced-key"]
    with pytest.raises(CredentialValueError):
        check("FAKE-initial-key")
    check("FAKE-replaced-key")
    assert check.__closure__ is not None
    assert all(not isinstance(cell.cell_contents, (dict, list)) for cell in check.__closure__)


def test_repeated_shared_container_is_not_a_cycle():
    shared = {"style": "safe"}
    make_credential_check([])({"left": shared, "right": shared})
    assert credential_values({"left": shared, "right": shared}) == set()


@pytest.mark.parametrize("operation", ["collect", "check"])
def test_cycle_fails_closed(operation):
    value = {}
    value["again"] = value
    with pytest.raises(ValueError, match="循环引用"):
        credential_values(value) if operation == "collect" else make_credential_check([])(value)


@pytest.mark.parametrize("operation", ["collect", "check"])
def test_depth_is_bounded_even_without_secrets(operation):
    value = "safe"
    for _ in range(70):
        value = [value]
    with pytest.raises(ValueError, match="嵌套过深"):
        credential_values({"extra_body": value}) if operation == "collect" else make_credential_check([])(value)


def test_invalid_legacy_json_does_not_echo_input():
    secret = "FAKE-invalid-legacy-key"
    with pytest.raises(ValueError) as caught:
        collect_credentials([{"tams": "{" + secret}])
    assert secret not in str(caught.value)


@pytest.mark.parametrize("keys", [[" x ", " AB3 "], " x \n AB3 \n"])
def test_canonical_saved_keys_are_checked_after_whitespace_and_line_split(keys):
    values = credential_values({"template_key": "openai_images", "api_keys": keys})
    assert {"x", "AB3"} <= values
    check = make_credential_check(values)
    for value in ("x", "AB3"):
        with pytest.raises(CredentialValueError):
            check(value)
    check("prefix:x:suffix")


def test_old_single_owner_entry_still_checks_dict_keys():
    with pytest.raises(CredentialValueError):
        assert_no_credential_values({"FAKE-key-in-object": 1}, {"api_keys": ["FAKE-key-in-object"]})
