"""数据库查询中的字面文本转义，不依赖插件框架。"""

from __future__ import annotations


def escape_like(text: str) -> str:
    """依次转义反斜杠、百分号和下划线，保留原 LIKE 子串匹配行为。"""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
