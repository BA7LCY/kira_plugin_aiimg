"""媒体分条与投递编排，不导入机器人 SDK。

消息构造及安全投递均由窄端口注入；此层只安排文件/链接候选并汇总原有计数。
安全重试仍由已有 delivery 核心负责，签名链接不进入持久化结果。
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from .delivery import (
    DeliveryResult,
    log_video_attempts,
    normalize_send_mode,
    plan_video_attempts,
)
from .ports import Constructor, SendMessagePort


def media_chains(
    elements: list[Any], *, images_per_message: int = 4,
) -> list[list[Any]]:
    """视频逐条、其他元素逐条，图片最后按最多四张分组，不混发。"""
    images: list[Any] = []
    chains: list[list[Any]] = []
    for element in elements:
        name = type(element).__name__
        if name == "Video":
            chains.append([element])
        elif name == "Image":
            images.append(element)
        else:
            chains.append([element])
    for start in range(0, len(images), images_per_message):
        chains.append(images[start : start + images_per_message])
    return chains


def delivery_tally(result: Any, expected: int) -> tuple[int, bool]:
    """保持不透明返回值的真假约定和原元素级计数，不改写发送结果。"""
    delivered = bool(result)
    sent = int(getattr(result, "sent", 0) or 0)
    if delivered and sent <= 0:
        # 仅返回真值而没有计数时，仍按整条送达计算。
        sent = expected
    return sent, bool(getattr(result, "unknown", False))


async def deliver_media(
    sid: str,
    elements: list[Any],
    *,
    send_chain: SendMessagePort,
    make_chain: Constructor,
    make_video: Constructor,
    file_elements: Callable[[list[Any]], list[Any]],
    split_chains: Callable[[list[Any]], list[list[Any]]] = media_chains,
    tally: Callable[[Any, int], tuple[int, bool]] = delivery_tally,
    send_mode: str = "auto",
    video_url: str = "",
    task_id: str = "",
    logger: logging.Logger | None = None,
) -> DeliveryResult:
    """按现有候选顺序发送，部分或未知送达不整条补发。

    每次候选只调用一次安全投递端口；端口异常不触发额外 SDK 调用。
    attempts 保留外层形状尝试次数，不叠加安全投递内部的重试轮数。
    """
    log = logger if logger is not None else logging.getLogger(__name__)
    total_attempts = 0
    sent = 0
    unknown = False
    error = ""
    # 构造失败未进入发送；进入端口后若报告也失败，只能保守保留未知。
    send_started = False
    try:
        chains = split_chains(elements)
        mode = normalize_send_mode(str(send_mode or "auto"))
        for index, chain in enumerate(chains, 1):
            send_started = False
            is_video = type(chain[0]).__name__ == "Video"
            log.debug(
                "[aiimg] 发送第 %d/%d 条：%s %d 个",
                index,
                len(chains),
                "视频" if is_video else "图片",
                len(chain),
            )
            if is_video:
                file_path = str(getattr(chain[0], "file", "") or "")
                attempts = plan_video_attempts(mode, file_path, video_url)
                log_video_attempts(task_id or "-", mode, attempts)
                delivered = False
                for kind, value in attempts:
                    total_attempts += 1
                    try:
                        candidate = make_video(file=value)
                    except Exception as exc:
                        log.warning("[aiimg] 视频按 %s 构造失败：%s", kind, type(exc).__name__)
                        continue
                    outgoing = make_chain([candidate])
                    send_started = True
                    result = await send_chain(sid, outgoing)
                    uncertain = bool(getattr(result, "unknown", False))
                    if uncertain:
                        # 未知优先于真值，仅保留报告已确认的送达数，不换候选重发。
                        unknown = True
                        sent += int(getattr(result, "sent", 0) or 0)
                        send_started = False
                        break
                    if result:
                        sent += 1
                        send_started = False
                        delivered = True
                        break
                    send_started = False
                if not delivered and not unknown:
                    log.warning(
                        "[aiimg] 第 %d/%d 条视频没发出去（方式 %s）",
                        index,
                        len(chains),
                        mode,
                    )
                continue
            outgoing = make_chain(chain)
            total_attempts += 1
            send_started = True
            result = await send_chain(sid, outgoing)
            delivered_here, uncertain = tally(result, len(chain))
            sent += delivered_here
            unknown = unknown or uncertain
            delivered = bool(result)
            send_started = False
            if delivered:
                continue
            if uncertain or delivered_here:
                # 已送达一部分或无法确认送达，再发整条会重复。
                log.warning(
                    "[aiimg] 第 %d/%d 条只送到 %d/%d 个，不再整条重发",
                    index,
                    len(chains),
                    delivered_here,
                    len(chain),
                )
                continue
            fallback = file_elements(chain)
            if fallback:
                outgoing = make_chain(fallback)
                total_attempts += 1
                send_started = True
                result = await send_chain(sid, outgoing)
                fallback_sent, fallback_unknown = tally(result, len(chain))
                sent += fallback_sent
                unknown = unknown or fallback_unknown
                delivered = bool(result)
                send_started = False
                if delivered:
                    continue
            log.warning(
                "[aiimg] 第 %d/%d 条没发出去（%d 个元素）",
                index,
                len(chains),
                len(chain),
            )
    except Exception as exc:
        unknown = unknown or send_started
        # 异常文本可能含签名 URL，只记录类型与已确认计数。取消不在此捕获。
        error = f"媒体投递中断（{type(exc).__name__}）"
        log.warning("[aiimg] %s：已送 %d/%d 个，结果未知=%s", error, sent, len(elements), unknown)
    return DeliveryResult(
        bool(elements) and sent == len(elements) and not unknown and not error,
        total_attempts,
        error,
        sent=sent,
        total=len(elements),
        unknown=unknown,
    )


__all__ = ["media_chains", "delivery_tally", "deliver_media"]
