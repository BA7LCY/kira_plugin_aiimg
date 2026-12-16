"""Gitee AI 支持的画幅表与比例换算。

normalize_size_text 直接复用本插件 sizes 模块的同一实现，不重复定义。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from math import gcd

from .sizes import normalize_size_text

GITEE_SUPPORTED_RATIOS: dict[str, list[str]] = {
    "1:1": ["256x256", "512x512", "1024x1024", "2048x2048"],
    "4:3": ["1152x896", "2048x1536"],
    "3:4": ["768x1024", "1536x2048"],
    "3:2": ["2048x1360"],
    "2:3": ["1360x2048"],
    "16:9": ["1024x576", "2048x1152"],
    "9:16": ["576x1024", "1152x2048"],
}

_CANONICAL_RATIO_VALUES = {
    ratio: (int(ratio.split(":")[0]) / int(ratio.split(":")[1]))
    for ratio in GITEE_SUPPORTED_RATIOS
}


def build_supported_sizes() -> list[str]:
    """把官方比例表摊平成去重后的尺寸清单。"""
    sizes: list[str] = []
    for size_list in GITEE_SUPPORTED_RATIOS.values():
        for size in size_list:
            s = normalize_size_text(size)
            if s and s not in sizes:
                sizes.append(s)
    return sizes


GITEE_SUPPORTED_SIZES = build_supported_sizes()


def normalize_ratio_default_sizes(
    raw: dict | None,
    *,
    supported_ratios: dict[str, list[str]] | None = None,
) -> dict[str, str]:
    """校验比例到尺寸的覆盖值，不在官方清单里的条目直接丢掉。"""
    if not isinstance(raw, dict):
        return {}
    supported = supported_ratios or GITEE_SUPPORTED_RATIOS
    out: dict[str, str] = {}
    for ratio, size in raw.items():
        r = str(ratio or "").strip()
        s = normalize_size_text(size)
        if not r or not s:
            continue
        sizes = [
            normalize_size_text(item)
            for item in supported.get(r, [])
            if item is not None
        ]
        if sizes and s in sizes:
            out[r] = s
    return out


def resolve_ratio_size(
    ratio: str | None,
    *,
    overrides: dict[str, str] | None = None,
    supported_ratios: dict[str, list[str]] | None = None,
) -> tuple[str, str | None]:
    """按比例选官方尺寸：优先覆盖值，覆盖值不受支持时回落清单第一项并给出说明。"""
    ratio_text = str(ratio or "").strip()
    supported = supported_ratios or GITEE_SUPPORTED_RATIOS
    sizes = [
        normalize_size_text(item)
        for item in supported.get(ratio_text, [])
        if normalize_size_text(item)
    ]
    if not sizes:
        return "", f"unsupported ratio '{ratio_text}'"

    override = normalize_size_text((overrides or {}).get(ratio_text, ""))
    if override:
        if override in sizes:
            return override, None
        return sizes[0], f"ratio_default_sizes[{ratio_text}]='{override}' not supported"

    return sizes[0], None


def _canonicalize_ratio_text(ratio: str | None) -> str | None:
    """先精确匹配官方比例，再容忍尺寸取整带来的近似比例（如 2048x1360 约等于 3:2）。"""
    if not ratio:
        return None
    m = re.fullmatch(r"(\d{1,4}):(\d{1,4})", str(ratio).strip())
    if not m:
        return None
    a = int(m.group(1))
    b = int(m.group(2))
    if a <= 0 or b <= 0:
        return None
    value = a / b

    exact = f"{a}:{b}"
    if exact in _CANONICAL_RATIO_VALUES:
        return exact

    best_key = None
    best_diff = 10.0
    for key, v in _CANONICAL_RATIO_VALUES.items():
        d = abs(v - value)
        if d < best_diff:
            best_key = key
            best_diff = d

    if best_key is not None and best_diff <= 0.03:
        return best_key
    return exact


def size_to_ratio(size: str | None) -> str | None:
    """像素尺寸换算比例：先约分，再尽量对齐官方比例表。"""
    s = normalize_size_text(size)
    if not s:
        return None
    m = re.fullmatch(r"(\d{2,5})x(\d{2,5})", s)
    if not m:
        return None
    w = int(m.group(1))
    h = int(m.group(2))
    if w <= 0 or h <= 0:
        return None
    g = gcd(w, h)
    raw = f"{w // g}:{h // g}"
    return _canonicalize_ratio_text(raw)


def ratio_defaults_from_sizes(sizes: Iterable[str]) -> dict[str, str]:
    """从一组尺寸里反推每个比例的第一个尺寸。"""
    out: dict[str, str] = {}
    for size in sizes:
        ratio = size_to_ratio(size)
        if ratio and ratio not in out:
            out[ratio] = size
    return out
