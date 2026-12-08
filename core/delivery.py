"""带重试的投递：一张画好的图不该被一次不稳定的请求弄丢。

这里刻意不依赖框架：调用方把消息链和一个小工厂函数传进来，`core/` 才能在没有
机器人运行时的环境里被导入和测试。
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable

try:  # aiohttp 是插件的既有依赖，这里只用来认「连接断了」这一类错误。
    import aiohttp
except Exception:  # pragma: no cover - 只在没有传输层的环境里发生
    aiohttp = None  # type: ignore[assignment]


logger = logging.getLogger("kira_plugin_aiimg.delivery")


class DeliveryResult:
    """一条消息链投递完的结果。

    sent / total 是元素级计数：适配器拒掉整条链之后会逐段重发，只成功一部分时
    ok 必须是 False（页面显示「部分送达」），不能算全部送达。unknown 表示超时或
    连接中断：消息可能已经发出去了，重发只会变成两条，所以只记结果未知、不自动重发。
    """

    def __init__(
        self,
        ok: bool,
        attempts: int,
        error: str = "",
        *,
        sent: int = 0,
        total: int = 0,
        unknown: bool = False,
    ) -> None:
        self.ok = ok
        self.attempts = attempts
        self.error = error
        self.sent = int(sent)
        self.total = int(total)
        self.unknown = bool(unknown)

    @property
    def partial(self) -> bool:
        """有元素送达，但整体未成功。"""
        return not self.ok and self.sent > 0

    def __bool__(self) -> bool:
        return self.ok

    def __repr__(self) -> str:
        return (
            f"DeliveryResult(ok={self.ok}, attempts={self.attempts}, sent={self.sent}, "
            f"total={self.total}, unknown={self.unknown}, error={self.error!r})"
        )


def element_kind(element: Any) -> str:
    name = type(element).__name__
    return "媒体" if name in {"Image", "Video", "File", "Record"} else "文本"


# 适配器最终拿到的是本地文件，还是一段字节，日志里分开说，出问题时少猜一步。
_PAYLOAD_ATTRS = ("file", "image", "path", "url", "src")


def _is_bytes_payload(value: Any) -> bool:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return True
    if isinstance(value, str):
        return value.startswith("base64://") or value.startswith("data:")
    return False


def payload_route(element: Any) -> str:
    """这个元素最终走文件、字节还是文本。"""
    for name in _PAYLOAD_ATTRS:
        try:
            value = getattr(element, name, None)
        except Exception:
            continue
        if value is None or value == "":
            continue
        return "字节" if _is_bytes_payload(value) else "文件"
    try:
        data = getattr(element, "data", None)
    except Exception:
        data = None
    if data is not None and data != "":
        return "字节" if _is_bytes_payload(data) else "文件"
    return element_kind(element)


def route_summary(elements: list[Any]) -> str:
    """一行说清这批元素各有几个走文件、字节和文本。"""
    counts: dict[str, int] = {}
    for element in elements:
        route = payload_route(element)
        counts[route] = counts.get(route, 0) + 1
    return "、".join(f"{name} {count} 个" for name, count in counts.items()) or "空"


# 视频发法只有三档；顺序与配置页下发的字符串一一对应。
VIDEO_SEND_MODES = ("auto", "url", "file")


def normalize_send_mode(value: str) -> str:
    """配置里的发法归一化：空值、脏值一律当 auto，大小写无所谓。"""
    text = str(value or "").strip().lower()
    return text if text in VIDEO_SEND_MODES else "auto"


def plan_video_attempts(
    mode: str,
    file_path: str,
    url: str,
) -> list[tuple[str, str]]:
    """算出这次视频要按什么顺序发：先本地文件、后链接，缺哪个跳哪个。

    纯规划，不碰网络也不碰文件系统：调用方拿着这份清单自己去建 Video 元素。
    返回 (种类, 路径或链接) 的列表，空列表表示这个模式下没有可用素材。
    """
    chosen = normalize_send_mode(mode)
    local = str(file_path or "").strip()
    remote = str(url or "").strip()
    if chosen == "file":
        return [("file", local)] if local else []
    if chosen == "url":
        return [("url", remote)] if remote else []
    attempts: list[tuple[str, str]] = []
    if local:
        attempts.append(("file", local))
    if remote:
        attempts.append(("url", remote))
    unique: list[tuple[str, str]] = []
    seen: set[str] = set()
    for kind, value in attempts:
        if value in seen:
            continue
        seen.add(value)
        unique.append((kind, value))
    return unique


def log_video_attempts(task_id: str, mode: str, attempts) -> None:
    """一行说清这次打算怎么发；只报次数和种类，链接不进日志。"""
    plan = list(attempts or [])
    kinds = "、".join(kind for kind, _value in plan) or "无"
    logger.info(
        "[aiimg] 视频投递：任务 %s 方式=%s，计划 %d 次（file/url 顺序，%s）",
        task_id,
        normalize_send_mode(mode),
        len(plan),
        kinds,
    )


class SendOutcome:
    """一次发送的结果。uncertain 表示消息可能已经到了、只是我们没等到回执。"""

    __slots__ = ("ok", "error", "raised", "uncertain")

    def __init__(
        self,
        ok: bool,
        error: str = "",
        *,
        raised: bool = False,
        uncertain: bool = False,
    ) -> None:
        self.ok = ok
        self.error = error
        self.raised = raised
        self.uncertain = uncertain

    def __repr__(self) -> str:
        return (
            f"SendOutcome(ok={self.ok}, raised={self.raised}, "
            f"uncertain={self.uncertain}, error={self.error!r})"
        )


def _looks_uncertain(exc: BaseException) -> bool:
    """这次失败说不清消息到没到吗？

    无法证明请求尚未发出的失败都按结果未知处理：超时或裸连接中止可能已经
    送达，重发会变成两条。只有连接拒绝、连接器明确报告握手失败、地址不对
    这类能证明未送的错误才允许有界重试。
    """
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return True
    # 裸 ConnectionAbortedError 也可能发生在投递之后；只有连接拒绝能证明未送。
    # aiohttp 的握手包装 ClientConnectorError 仍在下面按明确未送处理。
    if isinstance(exc, ConnectionRefusedError):
        return False
    if aiohttp is not None:
        if isinstance(exc, (aiohttp.ClientConnectorError, aiohttp.InvalidURL)):
            return False
        if isinstance(exc, (aiohttp.ServerDisconnectedError, aiohttp.ServerTimeoutError)):
            return True
    # 已确认「请求发出前就失败」的类型在上面返回 False；其余异常说不清消息
    # 是否已经送达（比如对端接受后解析失败），一律按结果未知处理，避免重发成两条。
    if isinstance(exc, (ConnectionResetError, BrokenPipeError)):
        return True
    return True


async def _send_once(
    sender: Callable[[str, Any], Any],
    sid: str,
    chain: Any,
    timeout: float = 0.0,
) -> SendOutcome:
    """发一次。

    适配器有的返回失败对象、有的直接抛错，这里统一成一种形状，调用方只管重试。
    给了超时就用它兜住整个发送，避免一次卡住的请求把任务永远挂在那里；超时之后
    不敢保证消息没发出去，所以标成结果未知，调用方不再重发。
    """
    try:
        if timeout > 0:
            result = await asyncio.wait_for(sender(sid, chain), timeout=timeout)
        else:
            result = await sender(sid, chain)
    except asyncio.TimeoutError:
        return SendOutcome(
            False,
            f"发送超时（{int(timeout)} 秒），结果未知",
            raised=True,
            uncertain=True,
        )
    except Exception as exc:
        return SendOutcome(
            False,
            f"{type(exc).__name__}: {exc}",
            raised=True,
            uncertain=_looks_uncertain(exc),
        )
    if result is False:
        # 适配器显式返回 False 是明确负面：消息没有发出去，不能算成功。
        # None 保持旧 void fake 的成功契约，由下面的 getattr 默认继续兜住。
        return SendOutcome(False, "适配器返回失败")
    if getattr(result, "ok", True):
        return SendOutcome(True)
    return SendOutcome(False, str(getattr(result, "err", "") or "适配器返回失败"))


async def deliver_chain(
    sender: Callable[[str, Any], Any],
    sid: str,
    chain: Any,
    *,
    make_chain: Callable[[list[Any]], Any],
    logger,
    attempts: int = 3,
    base_delay: float = 1.0,
    split_media: bool = True,
    timeout_seconds: float = 0.0,
) -> DeliveryResult:
    """先整条重试，实在不行再逐段发送。

    适配器遇到一个格式不对的元素会拒掉整条消息，所以最后一步是把每个元素单独
    发出去：一张坏图不该连累同一批的另外三张。
    """
    total = max(1, int(attempts))
    delay = max(0.0, float(base_delay))
    last_error = ""
    elements = list(chain)
    size = len(elements)
    route = route_summary(elements)
    started = time.monotonic()
    for attempt in range(1, total + 1):
        outcome = await _send_once(sender, sid, chain, timeout_seconds)
        if outcome.ok:
            logger.info(
                "[aiimg] 投递成功：第 %d/%d 轮，走%s，用时 %d 毫秒",
                attempt,
                total,
                route,
                int((time.monotonic() - started) * 1000),
            )
            return DeliveryResult(True, attempt, sent=size, total=size)
        last_error = outcome.error
        # 同一轮次的重复拒绝只记第一次：三轮三行是纯噪音，后面的交给 DEBUG。
        if attempt == 1:
            if outcome.raised:
                logger.warning("[aiimg] 投递失败（第 %d/%d 轮）：%s", attempt, total, outcome.error)
            else:
                logger.warning("[aiimg] 投递被拒绝（第 %d/%d 轮）：%s", attempt, total, outcome.error)
        elif outcome.raised:
            logger.debug("[aiimg] 投递失败（第 %d/%d 轮）：%s", attempt, total, outcome.error)
        else:
            logger.debug("[aiimg] 投递被拒绝（第 %d/%d 轮）：%s", attempt, total, outcome.error)
        if outcome.uncertain:
            # 超时或连接中断：消息可能已经送到，重发会变成两条。
            logger.warning(
                "[aiimg] 投递结果未知，不再重试：%s（%d 个元素）",
                outcome.error or "原因未知",
                size,
            )
            return DeliveryResult(False, attempt, last_error, total=size, unknown=True)
        if attempt < total:
            await asyncio.sleep(min(delay * (2 ** (attempt - 1)), 8.0))
    if not split_media or size <= 1:
        logger.warning(
            "[aiimg] 投递最终失败：%d 轮都没成功，%s",
            total,
            last_error or "原因未知",
        )
        return DeliveryResult(False, total, last_error, total=size)

    logger.info(
        "[aiimg] 整条投递失败，改为逐段重发（%d 个元素：%s）",
        len(elements),
        route,
    )
    sent_ok = 0
    sent_fail = 0
    unknown_any = False
    for element in elements:
        piece = make_chain([element])
        element_route = payload_route(element)
        element_error = ""
        delivered = False
        for attempt in range(1, total + 1):
            outcome = await _send_once(sender, sid, piece, timeout_seconds)
            if outcome.ok:
                delivered = True
                break
            element_error = outcome.error
            if outcome.uncertain:
                unknown_any = True
                logger.warning(
                    "[aiimg] 单个%s元素（走%s）投递结果未知，不再重试：%s",
                    element_kind(element),
                    element_route,
                    element_error or "原因未知",
                )
                break
            if attempt < total:
                await asyncio.sleep(min(delay * (2 ** (attempt - 1)), 8.0))
        if delivered:
            sent_ok += 1
        else:
            sent_fail += 1
            last_error = element_error or last_error
            if not unknown_any:
                logger.warning(
                    "[aiimg] 单个%s元素（走%s）投递失败：%s",
                    element_kind(element),
                    element_route,
                    element_error or "原因未知",
                )
    # 逐段发送的量可能不小，只汇总一行，不为每段都写日志。
    logger.info(
        "[aiimg] 逐段投递结束：成功 %d 段，失败 %d 段，用时 %d 毫秒",
        sent_ok,
        sent_fail,
        int((time.monotonic() - started) * 1000),
    )
    # 只有每一段都送达才算成功；部分送达要让调用方看得见，否则页面会谎报已送达。
    # 只要存在结果未知的段，unknown 就必须保留：已确认送达的数量照常上报，
    # 但余项不确定时不能伪装成明确的「部分失败」，否则会诱导人工整体补发。
    return DeliveryResult(
        sent_fail == 0 and sent_ok == size and not unknown_any,
        total,
        last_error,
        sent=sent_ok,
        total=size,
        unknown=unknown_any,
    )


async def deliver_text(
    sender: Callable[[str, Any], Any],
    sid: str,
    text: str,
    *,
    make_text: Callable[[str], Any],
    make_chain: Callable[[list[Any]], Any],
    logger,
) -> DeliveryResult:
    """一句短提示，只重试不拆段。"""
    logger.info("[aiimg] 投递文字提示：%d 字", len(str(text or "")))
    return await deliver_chain(
        sender, sid, make_chain([make_text(text)]), make_chain=make_chain,
        logger=logger, attempts=2, split_media=False,
    )
