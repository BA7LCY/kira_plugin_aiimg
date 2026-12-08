"""将一条简短需求拆成多条不同的图片提示词。

对话模型已经理解用户意图，这里只把一句话拆成取景、光线、画风不同的提示词。
画幅默认不参与规划：批量与单张走同一条默认画幅链（链路 > 服务商 > 设置），
只有用户明确要求不同画幅时才分配并铺开。

本模块只做纯计算：构造请求、解析回复、分配画幅。网络调用放在插件层。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

DEFAULT_RATIOS: tuple[str, ...] = ("1:1", "3:4", "4:3", "16:9", "9:16")

DEFAULT_PLANNER_TEMPLATE = (
    "把下面这句需求拆成 {{count}} 条互不相同的出图提示词。\n"
    "要求：\n"
    "1. 每条直接描述画面，不要编号，不要解释，不要写「提示词」「画面」这类前缀。\n"
    "2. 主体保持一致，但角度、景别、光线、构图、风格至少有三项互不相同。\n"
    "3. 不要写画幅、比例或尺寸，画幅由插件统一决定。\n"
    "只输出 JSON，不要别的文字：\n"
    '{"prompts": [{"prompt": "..."}]}\n'
    "需求：{{brief}}"
)

# 只有用户明确要「不同画幅 / 各种比例」时才用这一版，并要求真的铺开。
RATIO_PLANNER_TEMPLATE = (
    "把下面这句需求拆成 {{count}} 条互不相同的出图提示词。\n"
    "要求：\n"
    "1. 每条直接描述画面，不要编号，不要解释，不要写「提示词」「画面」这类前缀。\n"
    "2. 主体保持一致，但角度、景别、光线、构图、风格至少有三项互不相同。\n"
    "3. 每条指定一个画幅，只能从 {{ratios}} 里挑，至少用两种不同画幅。\n"
    "只输出 JSON，不要别的文字：\n"
    '{"prompts": [{"prompt": "...", "aspect_ratio": "3:4"}]}\n'
    "需求：{{brief}}"
)

_PROMPT_KEYS = ("prompt", "text", "description", "caption", "title", "content")
_RATIO_KEYS = ("aspect_ratio", "ratio", "aspect", "size", "shape")
_LIST_KEYS = ("prompts", "items", "images", "results", "data", "outputs")
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_RATIO_RE = re.compile(r"^\s*(\d{1,2})\s*[:：xX×/]\s*(\d{1,2})\s*$")


@dataclass(frozen=True)
class PlannedPrompt:
    """一条规划提示词及其画幅比例。"""

    prompt: str
    aspect_ratio: str = ""


def normalize_ratio(value: object) -> str:
    """将“3x4”“3：4”“ 3 : 4 ”统一为“3:4”；无效值返回空字符串。"""
    match = _RATIO_RE.match(str(value or ""))
    if not match:
        return ""
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0:
        return ""
    return f"{width}:{height}"


def ratio_choices(raw: object = None) -> list[str]:
    """归一化并去重可用画幅；无有效值时使用默认列表。"""
    items = raw if isinstance(raw, (list, tuple)) else str(raw or "").replace(",", " ").split()
    choices: list[str] = []
    for item in items:
        ratio = normalize_ratio(item)
        if ratio and ratio not in choices:
            choices.append(ratio)
    return choices or list(DEFAULT_RATIOS)


def build_request(
    template: str | None,
    *,
    brief: str,
    count: int,
    ratios: list[str] | None = None,
) -> str:
    """渲染规划模板；空模板按要不要画幅选内置默认值。"""
    fallback = RATIO_PLANNER_TEMPLATE if ratios else DEFAULT_PLANNER_TEMPLATE
    body = str(template or "").strip() or fallback
    text = body
    for token, value in (
        ("{{count}}", str(max(1, int(count)))),
        ("{{ratios}}", "、".join(ratios or [])),
        ("{{brief}}", str(brief or "").strip()),
    ):
        text = text.replace(token, value)
    # 模板即使漏写 {{brief}} 占位符，也必须带上用户需求。
    if "{{brief}}" not in body and str(brief or "").strip() not in text:
        text = f"{text}\n需求：{str(brief or '').strip()}"
    return text


def _balanced_json(text: str) -> str:
    """从 ``text`` 中提取第一个完整的顶层 JSON 对象或数组。"""
    start = -1
    opener = ""
    for index, char in enumerate(text):
        if char in "{[":
            start = index
            opener = char
            break
    if start < 0:
        return ""
    closer = "}" if opener == "{" else "]"
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return ""


def extract_json(text: str) -> object | None:
    """尽量从模型回复中解析 JSON，兼容代码块或外围说明文字。"""
    raw = str(text or "").strip()
    if not raw:
        return None
    for candidate in (raw, *[match.group(1).strip() for match in _FENCE_RE.finditer(raw)]):
        try:
            return json.loads(candidate)
        except (TypeError, ValueError):
            continue
        # 整段不是有效 JSON 时，继续用下方括号扫描提取。
    for candidate in (raw, *[match.group(1) for match in _FENCE_RE.finditer(raw)]):
        block = _balanced_json(candidate)
        if not block:
            continue
        try:
            return json.loads(block)
        except (TypeError, ValueError):
            continue
    return None


def _entries(payload: object) -> list:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in _LIST_KEYS:
            value = payload.get(key)
            if isinstance(value, list):
                return value
        for key in _PROMPT_KEYS:
            if payload.get(key):
                return [payload]
    return []


def _entry_prompt(entry: object) -> str:
    if isinstance(entry, str):
        return entry.strip()
    if isinstance(entry, dict):
        for key in _PROMPT_KEYS:
            value = entry.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _entry_ratio(entry: object) -> str:
    if not isinstance(entry, dict):
        return ""
    for key in _RATIO_KEYS:
        value = entry.get(key)
        if value:
            return normalize_ratio(value)
    return ""


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def parse_plan(text: str, *, count: int, ratios: list[str]) -> list[PlannedPrompt]:
    """把规划回复解析为提示词；不可用时抛出 ValueError。"""
    payload = extract_json(text)
    entries = _entries(payload)
    allowed = set(ratios)
    planned: list[PlannedPrompt] = []
    seen: set[str] = set()
    for entry in entries:
        prompt = _entry_prompt(entry)
        if not prompt:
            continue
        key = _key(prompt)
        if key in seen:
            continue
        seen.add(key)
        ratio = _entry_ratio(entry)
        planned.append(PlannedPrompt(prompt=prompt, aspect_ratio=ratio if ratio in allowed else ""))
        if len(planned) >= max(1, int(count)):
            break
    if not planned:
        raise ValueError("批量规划没有返回可用的提示词")
    return planned


def spread_ratios(items: list[PlannedPrompt], ratios: list[str]) -> list[PlannedPrompt]:
    """补齐缺失画幅，让批量结果尽量多样。

    优先保留模型首次使用的画幅；重复画幅若还有未用选项，就换成未用画幅。
    选项用尽后保留已有合法画幅，缺失画幅按列表顺序循环补齐。
    """
    choices = list(ratios) or list(DEFAULT_RATIOS)
    if not items or not choices:
        return list(items)
    result: list[PlannedPrompt] = []
    used: set[str] = set()
    cursor = 0
    for item in items:
        ratio = item.aspect_ratio if item.aspect_ratio in choices else ""
        if ratio and ratio not in used:
            used.add(ratio)
            result.append(PlannedPrompt(prompt=item.prompt, aspect_ratio=ratio))
            continue
        for offset in range(len(choices)):
            candidate = choices[(cursor + offset) % len(choices)]
            if candidate not in used:
                ratio = candidate
                cursor = (cursor + offset + 1) % len(choices)
                break
        else:
            ratio = ratio or choices[cursor % len(choices)]
            cursor = (cursor + 1) % len(choices)
        used.add(ratio)
        result.append(PlannedPrompt(prompt=item.prompt, aspect_ratio=ratio))
    return result


def plan(
    text: str,
    *,
    count: int,
    ratios: list[str] | None = None,
) -> list[PlannedPrompt]:
    """解析规划回复。只有给了画幅候选时才铺开，否则画幅一律留空。"""
    items = parse_plan(text, count=count, ratios=list(ratios or []))
    if not ratios:
        return [PlannedPrompt(prompt=item.prompt) for item in items]
    return spread_ratios(items, list(ratios))


def describe(items: list[PlannedPrompt]) -> str:
    """简短审计说明，例如“3 条（1:1、3:4、16:9）”。"""
    if not items:
        return "0 条"
    frames = "、".join(item.aspect_ratio or "默认" for item in items)
    return f"{len(items)} 条（{frames}）"
