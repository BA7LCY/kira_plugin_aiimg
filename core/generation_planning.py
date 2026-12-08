"""提示词与图片输出意图规划，不依赖机器人 SDK。

入口只传当前批量上限、输出偏好及一次文本请求端口；权限、模型选择、
任务快照和队列仍由入口负责。复用已有纯计算模块，不另造解析或重试规则。
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any

from . import planner
from .output_spec import (
    OutputIntent,
    apply_conflict_rule,
    extract_output_intent_from_prompt,
    merge_output_intents,
    parse_output_intent,
)
from .ports import TextLLMPort


def batch_prompts(items: Any) -> list[Any]:
    """归一化批量提示词：一段文字按行拆成多个画面，字典条目保留输出规格。"""
    if isinstance(items, Mapping):
        raw: list[Any] = [items]
    elif isinstance(items, str):
        raw = [line for line in items.splitlines() if line.strip()]
    elif isinstance(items, (list, tuple)):
        raw = list(items)
    else:
        raw = []
    cleaned: list[Any] = []
    for item in raw:
        if isinstance(item, Mapping):
            if "aspect_ratio" in item:
                raise ValueError(
                    'prompts 条目不再接受 aspect_ratio，请改用 output，例如 {"prompt": "一只猫", "output": "16:9"}'
                )
            text = str(item.get("prompt") or "").strip()
            if not text:
                continue
            output = str(item.get("output") or "").strip()
            cleaned.append({"prompt": text, "output": output} if output else {"prompt": text})
            continue
        text = str(item or "").strip()
        if text:
            cleaned.append(text)
    return cleaned


# 多张出图且插件会逐张抽素材时，让规划模型只安排画面差异，
# 不替用户决定穿什么、留什么发型——否则每张抽到的素材会和规划文本打架。
_AVOID_LOOKS_HINT = (
    "\n\n补充要求：不要写穿搭、发型、服装、配饰这些人物细节，也不要提任何素材名；"
    "这些由插件逐张随机搭配。场景、动作、光线、构图照常变化。"
)


async def plan_batch(
    brief: str,
    count: int,
    *,
    llm: TextLLMPort,
    batch_max_count: int = 8,
    logger: logging.Logger | None = None,
    avoid_looks: bool = False,
    vary_ratios: bool = False,
) -> tuple[list[dict[str, str]], str]:
    """用一次文本请求拆分需求；失败只返回原提示，不自动重试。

    画幅默认不进规划：批量与单张走同一条默认画幅链，只有调用方明确
    要求不同画幅时才让规划分配并铺开。
    """
    log = logger if logger is not None else logging.getLogger(__name__)
    limit = int(batch_max_count or 8)
    wanted = int(count or 0) or 4
    wanted = max(1, min(wanted, limit))
    ratios = planner.ratio_choices(planner.DEFAULT_RATIOS) if vary_ratios else []
    template = planner.RATIO_PLANNER_TEMPLATE if vary_ratios else planner.DEFAULT_PLANNER_TEMPLATE
    request_text = planner.build_request(template, brief=brief, count=wanted, ratios=ratios)
    if avoid_looks:
        request_text += _AVOID_LOOKS_HINT
    try:
        text = await llm.complete([{"role": "user", "content": request_text}])
    except Exception as exc:
        log.warning("[aiimg] 批量规划失败: %s", exc)
        return [], "拆分提示词失败，请稍后再试，或者直接给 prompts"
    if text is None:
        return [], "没有可用的模型来拆分提示词，请直接给 prompts"
    try:
        items = planner.plan(text, count=wanted, ratios=ratios)
    except ValueError as exc:
        log.warning("[aiimg] 批量规划没有可用结果: %s", exc)
        return [], str(exc)
    return [
        {"prompt": item.prompt, "output": item.aspect_ratio}
        if item.aspect_ratio
        else {"prompt": item.prompt}
        for item in items
    ], ""


_MEDIA_INTENT_WORDS: tuple[str, ...] = (
    "画", "绘", "图", "生图", "出图", "生成图", "生成一张", "图片", "图像", "照片",
    "改图", "修图", "编辑图", "重画", "重抽", "再来一张", "换一张", "做一张",
    "拍一张", "拍张", "拍照", "自拍", "合影", "合照", "同框", "出镜", "写真",
    "证件照", "头像", "壁纸", "表情包", "插画", "立绘", "漫画", "海报", "封面",
    "视频", "动画", "短片",
)


def has_media_intent(text: str) -> bool:
    """判断一句话是否可能在点图片或视频，只用于决定要不要附模型别名索引。

    比素材库的 has_use_intent 宽：用户说「画一只猫」「生成海报」时也要命中；
    不追求语义理解，宁可多附一行别名，也不再多一次「先查列表」的往返。
    """
    body = str(text or "")
    return any(word in body for word in _MEDIA_INTENT_WORDS)


def parse_intent_text(text: str) -> OutputIntent:
    """逐词合并已有输出标记；无效词仍按原规则忽略。"""
    intent = OutputIntent()
    for token in str(text or "").split():
        try:
            intent = merge_output_intents(intent, parse_output_intent(token))
        except ValueError:
            continue
    return intent


def resolve_chain_intent(
    prompt: str,
    *,
    explicit: Mapping[str, Any],
    plan_output: str = "",
    chain_output: str = "",
    prefer_resolution: bool = True,
    parse_intent: Callable[[str], OutputIntent] = parse_intent_text,
) -> OutputIntent:
    """按显式字段、提示词、子图规划、链项顺序合并输出意图。

    模型或连接默认仍由后端应用，功能默认只在入口确认没有更高优先级默认后
    兜底。允许入口传调用时解析器，保留已有方法的动态替换接线。
    """
    pieces: list[OutputIntent] = []
    for key in ("size", "aspect_ratio", "resolution"):
        value = explicit.get(key)
        if value:
            pieces.append(parse_intent(str(value)))
    pieces.append(extract_output_intent_from_prompt(prompt))
    if plan_output:
        pieces.append(parse_intent(str(plan_output)))
    if chain_output:
        pieces.append(parse_intent(chain_output))
    intent = merge_output_intents(*pieces)
    return apply_conflict_rule(intent, prefer_resolution=prefer_resolution)


__all__ = ["has_media_intent", "plan_batch", "parse_intent_text", "resolve_chain_intent"]
