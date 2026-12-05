"""根据已解析的图片输出意图选择供应商尺寸，统一尺寸文本、比例与默认映射。

这里只计算候选尺寸和警告，不发请求，也不自行重试供应商调用。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from math import gcd

from .output_spec import OutputIntent, format_output_intent


def normalize_size_text(size: str | None) -> str:
    """去除尺寸文本首尾空白、转小写并统一乘号，不验证或补全尺寸。"""
    return str(size or "").strip().lower().replace("×", "x")


SUPPORTED_RATIOS: dict[str, list[str]] = {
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
    for ratio in SUPPORTED_RATIOS
}


def build_supported_sizes() -> list[str]:
    """汇总内置比例表中的尺寸，规范化后按首次出现顺序去重。"""
    sizes: list[str] = []
    for size_list in SUPPORTED_RATIOS.values():
        for size in size_list:
            s = normalize_size_text(size)
            if s and s not in sizes:
                sizes.append(s)
    return sizes


SUPPORTED_SIZES = build_supported_sizes()


def normalize_ratio_default_sizes(
    raw: dict | None,
    *,
    supported_ratios: dict[str, list[str]] | None = None,
) -> dict[str, str]:
    """只保留比例键精确命中且尺寸属于对应列表的覆盖；空比例表使用内置表。"""
    if not isinstance(raw, dict):
        return {}
    supported = supported_ratios or SUPPORTED_RATIOS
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
    """按比例表选择尺寸，返回尺寸和可选警告；比例键不做近似归一化。

    有效覆盖优先，否则取该比例的首项；无效覆盖产生警告，无尺寸则返回空串及警告。
    未提供或传入空比例表时使用内置表。
    """
    ratio_text = str(ratio or "").strip()
    supported = supported_ratios or SUPPORTED_RATIOS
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
    """接受各边 1–4 位的正整数比；距内置比例的数值差不超过 0.03 时归入该比例。

    不接近内置比例时保留整数比，不另行约分；格式不支持时返回 None。
    """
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
    """将各边 2–5 位的正整数像素尺寸约分，再交给比例归一化。

    像素格式或约分后的比例格式不支持时返回 None。
    """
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
    """每种归一化比例取输入中的首个尺寸作为默认值，并保留原尺寸文本。"""
    out: dict[str, str] = {}
    for size in sizes:
        ratio = size_to_ratio(size)
        if ratio and ratio not in out:
            out[ratio] = size
    return out


def _closest_size(target: str, allowed: list[str]) -> str:
    """按原文本的面积差取首个最接近的候选；目标面积为零或无法解析时取首项。

    调用者须提供非空候选列表；面积差相同的项保持原列表顺序。
    """
    pattern = re.compile(r"(\d+)x(\d+)")

    def area(size: str) -> int:
        """仅解析十进制宽x高形式并计算面积，格式不匹配时返回零。"""
        m = pattern.fullmatch(size)
        return (int(m.group(1)) * int(m.group(2))) if m else 0

    wanted = area(target)
    if not wanted:
        return allowed[0]
    return min(allowed, key=lambda size: abs(area(size) - wanted))


def resolve_provider_size(
    intent: OutputIntent,
    *,
    size_hint: str = "",
    default_size: str = "",
    allowed_sizes: list[str] | None = None,
    allowed_ratios: dict[str, list[str]] | None = None,
    ratio_overrides: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    """将输出意图转换为供应商候选尺寸，返回尺寸和警告列表。

    顺序为具体尺寸、可用 size_hint、比例、分辨率档位、供应商默认值、空串。
    具体尺寸不在非空允许表中时按面积回退并警告，否则保留具体尺寸原文本。
    有效提示尺寸优先于比例和分辨率；比例先查覆盖表，再取匹配候选列表的末项。
    分辨率从长边不超过 1K/2K/4K 上限的候选中取面积最大项。
    比例或分辨率未找到候选时返回空串，不回退到供应商默认尺寸。

    参数：
        intent: 已解析的具体尺寸、比例或分辨率意图。
        size_hint: 调用方提供的具体尺寸提示，可用时规范化后返回。
        default_size: 没有比例或分辨率意图时采用的默认值，不额外校验允许表。
        allowed_sizes: 非空时用于限制具体尺寸和提示尺寸，并提供比例/档位候选。
        allowed_ratios: 供应商比例到尺寸的映射，非空时优先采用。
        ratio_overrides: 各比例的默认尺寸覆盖。
    """
    warnings: list[str] = []

    if intent.exact_size:
        target = intent.exact_size
        if allowed_sizes:
            if normalize_size_text(target) in [normalize_size_text(s) for s in allowed_sizes]:
                return target, warnings
            fallback = _closest_size(target, allowed_sizes)
            warnings.append(
                f"size '{target}' not supported by provider, using '{fallback}'"
            )
            return fallback, warnings
        return target, warnings

    ratio = intent.aspect_ratio
    resolution = intent.resolution
    hint = normalize_size_text(size_hint)
    if hint and not allowed_sizes:
        return hint, warnings
    if hint and allowed_sizes:
        if hint in [normalize_size_text(s) for s in allowed_sizes]:
            return hint, warnings

    if ratio:
        if allowed_ratios:
            size, warn = resolve_ratio_size(
                ratio,
                overrides=ratio_overrides,
                supported_ratios=allowed_ratios,
            )
            if warn:
                warnings.append(warn)
            if size:
                return size, warnings
        if allowed_sizes:
            ratio_sizes = [
                s for s in allowed_sizes if size_to_ratio(s) == ratio
            ]
            if ratio_sizes:
                return ratio_sizes[-1], warnings
        return "", warnings

    if resolution:
        if allowed_sizes:
            # 先限制长边不超过档位，再从候选中选择面积最大的一项。
            tiers = {"1K": 1024, "2K": 2048, "4K": 4096}
            cap = tiers.get(resolution.upper())
            if cap:
                fits = [
                    s
                    for s in allowed_sizes
                    if _size_long_edge(s) <= cap
                ]
                if fits:
                    return max(fits, key=lambda s: _size_area(s)), warnings
        return "", warnings

    if default_size:
        return default_size, warnings
    return "", warnings


def _size_long_edge(size: str) -> int:
    """返回规范化像素尺寸的长边，语法不匹配时返回零。"""
    m = re.fullmatch(r"(\d+)x(\d+)", normalize_size_text(size))
    return max(int(m.group(1)), int(m.group(2))) if m else 0


def _size_area(size: str) -> int:
    """返回规范化像素尺寸的面积，语法不匹配时返回零。"""
    m = re.fullmatch(r"(\d+)x(\d+)", normalize_size_text(size))
    return (int(m.group(1)) * int(m.group(2))) if m else 0


def size_request_text(
    *,
    output: str = "",
    aspect_ratio: str = "",
    resolution: str = "",
) -> str:
    """按具体输出、比例、分辨率顺序拼接文本，跳过空值和自动/默认标记。

    不校验或去重各字段；全为空时返回空输出意图的格式化文本。
    """
    parts = []
    for value in (output, aspect_ratio, resolution):
        text = str(value or "").strip()
        if text and text.lower() not in {"auto", "default", "默认"}:
            parts.append(text)
    return " ".join(parts) if parts else format_output_intent(OutputIntent())
