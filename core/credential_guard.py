"""与框架无关的凭据扫描和模型数据检查。

只处理调用者传入的数据，不读取运行配置、网络、磁盘或全局上下文。
多连接范围由调用者明确提供；检测器只保存不可变的凭据集合。
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any

LEGACY_JSON_FIELDS = frozenset({"extra_body", "ratio_default_sizes", "async_task", "tams"})
SECRET_FIELD_NAMES = frozenset({
    "key", "apikey", "apikeys", "accesskey", "secret", "secretkey", "privatekey", "password",
    "token", "accesstoken", "logintoken", "bearertoken", "authorization", "cookie", "cookies", "headers",
    "accesskeyid", "accesskeysecret",
})
_JSON_FIELDS = LEGACY_JSON_FIELDS
_SECRET_NAMES = SECRET_FIELD_NAMES


class CredentialValueError(ValueError):
    """拒绝凭据值时只提供固定说明，不回显任何原值。"""

    def __init__(self) -> None:
        super().__init__("模型预设不能保存已配置的连接凭据")


def _key_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _secret_name(value: str) -> bool:
    name = _key_name(value)
    return name in _SECRET_NAMES or name.endswith(("key", "token", "password"))


def _scan_container(value: Any, depth: int, active: set[int]) -> bool:
    # 给预设外壳留出层数；模型参数本体的64层限制由调用方负责。
    if depth > 68:
        raise ValueError("模型参数嵌套过深")
    if not isinstance(value, (Mapping, list, tuple)):
        return False
    identity = id(value)
    if identity in active:
        raise ValueError("模型参数不能循环引用")
    active.add(identity)
    return True


def _numeric_credential_text(value: Any) -> str | None:
    """按实际JSON数值文本检查凭据；bool不属于数值，非有限数仍由模型校验拒绝。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        return json.dumps(value, allow_nan=False)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("模型数值无法安全检查") from exc


def credential_text(value: Any) -> str | None:
    """返回凭据可公开序列化的标量文本，供扫描、掩码和保类型恢复共用。"""
    return value if isinstance(value, str) else _numeric_credential_text(value)


def credential_values(owner: Any) -> set[str]:
    """读取一个连接的已知凭据，同时支持旧JSON文本参数。"""
    raw = owner if isinstance(owner, Mapping) else vars(owner) if hasattr(owner, "__dict__") else {}
    found: set[str] = set()
    active: set[int] = set()

    def strings(value: Any, depth: int) -> None:
        entered = _scan_container(value, depth, active)
        try:
            if isinstance(value, str) and value:
                found.add(value)
                if value.strip():
                    found.add(value.strip())
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                text = _numeric_credential_text(value)
                if text is not None:
                    found.add(text)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    strings(item, depth + 1)
            elif isinstance(value, Mapping):
                for item in value.values():
                    strings(item, depth + 1)
        finally:
            if entered:
                active.remove(id(value))

    def walk(value: Any, depth: int = 0) -> None:
        entered = _scan_container(value, depth, active)
        try:
            if isinstance(value, Mapping):
                field_name = value.get("fieldName", value.get("field_name", ""))
                if isinstance(field_name, str) and _secret_name(field_name):
                    strings(value.get("fieldValue", value.get("field_value")), depth + 1)
                for key, item in value.items():
                    # 只跳过连接自身的公开模型行；JSON内同名字段仍可能存有凭据。
                    if depth == 0 and key in ("models", "model_presets"):
                        continue
                    # 只豁免当前连接最外层的接口标识，不豁免任意嵌套字段。
                    if isinstance(key, str) and not (depth == 0 and key == "template_key") and _secret_name(key):
                        strings(item, depth + 1)
                        if _key_name(key) == "apikeys" and isinstance(item, str):
                            for line in item.splitlines():
                                strings(line.strip(), depth + 1)
                    if key in _JSON_FIELDS and isinstance(item, str):
                        try:
                            decoded = json.loads(item or "{}")
                        except (ValueError, TypeError, RecursionError) as exc:
                            raise ValueError("连接旧JSON参数无效，无法检查模型参数里的凭据") from exc
                        walk(decoded, depth + 1)
                    else:
                        walk(item, depth + 1)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    walk(item, depth + 1)
        finally:
            if entered:
                active.remove(id(value))

    walk(raw)
    return found


def contains_credential_value(text: str, values: Iterable[str]) -> bool:
    """短凭据只匹配完整值；至少8字符的凭据同时匹配子串。"""
    return any(secret == text or len(secret) >= 8 and secret in text for secret in values)


def collect_credentials(
    owners: Iterable[Mapping[str, Any]], *, extra_values: Iterable[str] = (),
) -> frozenset[str]:
    """逐个扫描连接并合并额外凭据，不能把完整配置当成单个连接。"""
    values: set[str] = set()
    for owner in owners:
        values.update(credential_values(owner))
    values.update(value for value in extra_values if isinstance(value, str) and value)
    return frozenset(values)


def make_credential_check(values: Iterable[str]) -> Callable[[Any], None]:
    """构造可注入检测器，不捕获可变配置或连接对象。"""
    secrets = frozenset(value for value in values if isinstance(value, str) and value)

    def check(value: Any) -> None:
        active: set[int] = set()

        def walk(item: Any, depth: int = 0) -> None:
            entered = _scan_container(item, depth, active)
            try:
                text = item if isinstance(item, str) else _numeric_credential_text(item)
                if text is not None and contains_credential_value(text, secrets):
                    raise CredentialValueError()
                if isinstance(item, Mapping):
                    for key, child in item.items():
                        walk(key, depth + 1)
                        walk(child, depth + 1)
                elif isinstance(item, (list, tuple)):
                    for child in item:
                        walk(child, depth + 1)
            finally:
                if entered:
                    active.remove(id(item))

        walk(value)

    return check


def assert_no_credential_values(value: Any, owner: Any) -> None:
    """兼容旧单连接入口；完整配置入口应传入全范围检测器。"""
    make_credential_check(credential_values(owner))(value)
