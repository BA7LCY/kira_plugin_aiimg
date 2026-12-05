"""错误分类：把服务商的一次失败归成四类，调度据此决定下一步做什么。

四类各自的动作：

- 不可重试（non_retryable）：Key 无效、请求本身不合法、模型或端点不存在。
  换 Key 没有意义，直接换下一家服务商。
- 可重试（retryable）：网络抖动、超时、5xx、响应里没有可用的图。
  先换 Key，再换服务商；退避等待由传输层负责。
- 限流（rate_limited）：429、配额耗尽、并发超限。
  按 `retry_after` 等待后换 Key，不要把整个服务商长期冷却掉。
- 安全拦截（safety）：内容审核拒绝。通常得让用户改提示词；按用户要求仍
  换下一家试同一段话，但不记这家服务商的失败、也不冷却它。

分类先看文本再看状态码：同样是 400，参数写错是「不可重试」，内容被拒是
「安全拦截」，只看状态码分不出来。看不出线索时按「不可重试」处理 ——
它对链路的动作最轻（换下一家，不额外惩罚这家服务商）。
"""

from __future__ import annotations

import re
from enum import Enum

__all__ = ["ErrorClass", "classify", "advice", "status_of", "describe"]


class ErrorClass(str, Enum):
    """一类失败，对应链路上的一类动作。"""

    NON_RETRYABLE = "non_retryable"
    RETRYABLE = "retryable"
    RATE_LIMITED = "rate_limited"
    SAFETY = "safety"


# 各家的审核措辞差别很大，这里只收稳定的特征词，写到一处便于以后补。
_SAFETY_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"content[ _]?policy",
        r"content[ _]management[ _]policy",
        r"safety[ _](?:system|filter|policy)",
        r"moderation",
        r"prohibited",
        r"violat\w*[ _](?:our|the)[ _](?:policy|policies|terms|usage)",
        r"blocked[ _]by[ _](?:the[ _])?(?:safety|content)",
        r"unsafe[ _]content",
        r"审核",
        r"违规",
        r"敏感",
        r"不安全",
        r"内容被拒",
    )
)

# 只忽略明确表示参数被拒绝的那段措辞；
# 同一响应里独立出现的安全拦截线索仍按安全拦截处理，只记录、不计入失败。
_MODERATION_PARAMETER_REJECTION = re.compile(
    r"(?:unknown|unsupported|unrecognized|unexpected|invalid)\s+"
    r"(?:parameter|field|argument|keyword(?:\s+argument)?|value)"
    r"(?:\s+(?:for|of))?[\s:'\"\x60=\[\](){}]*moderation(?![a-z0-9_])"
    r"|(?<![a-z0-9_])moderation[\s:'\"\x60=\[\](){}]*"
    r"(?:is\s+|was\s+)?(?:not\s+(?:supported|available|allowed|accepted|recognized)|"
    r"unsupported|invalid|unrecognized|must\s+be|extra\s+inputs\s+are\s+not\s+permitted)"
    r"|(?:未知|不支持|不接受|无效|非法)(?:的)?(?:参数|字段)"
    r"[\s:'\"\x60=\[\](){}]*moderation(?![a-z0-9_])"
    r"|(?<![a-z0-9_])moderation[\s:'\"\x60=\[\](){}]*"
    r"(?:参数|字段)?(?:不支持|不接受|无效|有误|错误)",
    re.IGNORECASE,
)

_RATE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"rate[ _]?limit",
        r"too[ _]many[ _]requests",
        r"quota",
        r"concurren\w*[ _](?:limit|exceeded)",
        r"requests[ _]per[ _]\w+",
        r"频率",
        r"限流",
        r"配额",
        r"并发",
    )
)

_RETRY_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"time(?:d)?[ _]?out",
        r"connection[ _](?:reset|aborted|closed|refused)",
        r"temporar\w*",
        r"try[ _]again",
        r"unavailable",
        r"bad[ _]gateway",
        r"没有返回可用",
        r"不是图片",
        r"超时",
        r"网络",
        r"连接",
        r"重试",
    )
)

_STATUS_PATTERN = re.compile(r"\bHTTP\s+(\d{3})\b", re.IGNORECASE)

# 4xx 里除限流与超时以外都是「这条路走不通」，5xx 与 408/425 才值得再试。
_NON_RETRY_STATUSES = frozenset({400, 401, 402, 403, 404, 405, 409, 413, 415, 422, 501})
_RETRY_STATUSES = frozenset({408, 425, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529})


def _status_of(value: object) -> int | None:
    """从 int、字符串或异常里取出 HTTP 状态码，取不到返回 None。"""
    raw = getattr(value, "status_code", None) or getattr(value, "status", None) or value
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if 100 <= raw <= 599 else None
    text = str(raw or "")
    for candidate in (_STATUS_PATTERN.search(text), re.search(r"\b(\d{3})\b", text)):
        if candidate:
            try:
                code = int(candidate.group(1))
            except (TypeError, ValueError):
                continue
            if 100 <= code <= 599:
                return code
    return None


def _matches(patterns: tuple[re.Pattern[str], ...], text: str) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def status_of(exc: object) -> int | None:
    """异常或文本里出现过的 HTTP 状态码。"""
    return _status_of(exc)


def classify(status: object = None, message: str = "") -> ErrorClass:
    """把一次失败归成四类之一。

    `status` 可以是状态码、带状态码的异常或带「HTTP 404」字样的错误文本；
    `message` 是错误正文。两者都给时先看正文，因为审核拒绝同样会带 400。
    """
    code = _status_of(status)
    text = str(message or "")
    if not text and isinstance(status, str):
        text = status
    safety_text = _MODERATION_PARAMETER_REJECTION.sub("", text)
    if _matches(_SAFETY_PATTERNS, safety_text):
        return ErrorClass.SAFETY
    if code == 429 or _matches(_RATE_PATTERNS, text):
        return ErrorClass.RATE_LIMITED
    if code in _RETRY_STATUSES:
        return ErrorClass.RETRYABLE
    if code in _NON_RETRY_STATUSES:
        return ErrorClass.NON_RETRYABLE
    if _matches(_RETRY_PATTERNS, text):
        return ErrorClass.RETRYABLE
    return ErrorClass.NON_RETRYABLE


_ADVICE = {
    ErrorClass.NON_RETRYABLE: "服务商拒绝了这次请求",
    ErrorClass.RETRYABLE: "服务商临时出错",
    ErrorClass.RATE_LIMITED: "服务商限流",
    ErrorClass.SAFETY: "内容被服务商的安全策略拦下了，换个说法再试",
}


def advice(error_class: ErrorClass | str) -> str:
    """给用户看的一句话说明，按类别固定，不含内部细节。"""
    try:
        key = ErrorClass(error_class)
    except (TypeError, ValueError):
        key = ErrorClass.NON_RETRYABLE
    return _ADVICE[key]


def describe(exc: object, *, detail: str = "") -> str:
    """把异常整理成「类别说明：原始细节」的行，写日志与回话都用它。"""
    raw = detail or str(exc or "")
    error_class = classify(exc if status_of(exc) is not None else None, raw)
    return f"{advice(error_class)}：{raw}" if raw else advice(error_class)
