"""插件共用的日志命名、预览、脱敏和耗时辅助函数。

日志统一位于 ``kira_plugin_aiimg`` 层级下，便于用根日志级别管理整个插件；
各模块追加自己的名称，帮助定位任务生命周期、供应商尝试和 API 调用来源。
"""

from __future__ import annotations

import logging
import time

ROOT = "kira_plugin_aiimg"


def get_logger(name: str = "") -> logging.Logger:
    """获取插件根日志器，或带指定模块后缀的子日志器。"""
    return logging.getLogger(f"{ROOT}.{name}" if name else ROOT)


def clip(value: object, limit: int = 160) -> str:
    """合并空白并截短提示词或 URL 预览，不替代密钥脱敏。"""
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return f"{text[:limit]}…(+{len(text) - limit} 字)"


def mask(secret: object) -> str:
    """短密钥全遮盖，长密钥只展示头尾各三字符，便于日志中辨认。"""
    text = str(secret or "")
    if not text:
        return ""
    if len(text) <= 8:
        return "***"
    return f"{text[:3]}…{text[-3:]}"


def elapsed_ms(started: float) -> int:
    """用单调时钟计算距起点的毫秒数，并转为整数。"""
    return int((time.monotonic() - started) * 1000)
