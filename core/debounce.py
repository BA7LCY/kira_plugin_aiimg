"""抑制重复生成请求。

对话模型偶尔会对同一条消息调用工具两次，例如模型循环内重试或批量条目重复。
两种重复都会被合并：短时间窗口内的相同请求；以及上一次相同请求的任务还没结束时
再次提交的相同请求。已经结束的任务不算重复，用户可以照着同一句要求再画一次。
"""

from __future__ import annotations

import time
from typing import Any


class Debouncer:
    """记住最近的请求，重复时返回原任务 ID。"""

    def __init__(self, seconds: float = 3.0, *, ttl: float = 300.0, clock: Any = None) -> None:
        self._seconds = max(0.0, float(seconds or 0))
        self._ttl = max(self._seconds, float(ttl or 300.0))
        self._records: dict[str, tuple[float, str]] = {}
        # 时钟可替换，测试里不用真的等时间过去。
        self._clock = clock or time.monotonic

    @property
    def enabled(self) -> bool:
        return self._seconds > 0

    def configure(self, seconds: float) -> None:
        self._seconds = max(0.0, float(seconds or 0))

    @staticmethod
    def make_key(*parts: Any) -> str:
        return "\x1f".join(str(part or "") for part in parts)

    def duplicate_of(self, key: str) -> str:
        """返回最近相同请求的任务 ID；没有重复则返回空字符串。"""
        if not self.enabled or not key:
            return ""
        now = self._clock()
        self._prune(now)
        entry = self._records.get(key)
        if entry is None:
            return ""
        at, task_id = entry
        if now - at <= self._seconds:
            return task_id
        return ""

    def recent(self, key: str) -> str:
        """返回最近一次相同请求的任务 ID，不看短窗口。

        调用方用它判断那条任务是不是还没结束：还没结束就沿用，已经结束就按新请求处理。
        """
        if not key:
            return ""
        now = self._clock()
        self._prune(now)
        entry = self._records.get(key)
        return entry[1] if entry else ""

    def remember(self, key: str, task_id: str) -> None:
        if not self.enabled or not key:
            return
        now = self._clock()
        self._prune(now)
        self._records[key] = (now, str(task_id or ""))

    def forget(self, key: str, *, expected_task_id: str | None = None) -> bool:
        """撤销本次预占；旧任务的迟到失败不得删除较新的任务记录。

        入队路径应传本次 task_id。省略 expected_task_id 保留普通清理接口。
        """
        if not key:
            return False
        entry = self._records.get(key)
        if entry is None:
            return False
        if expected_task_id is not None and entry[1] != expected_task_id:
            return False
        self._records.pop(key, None)
        return True

    def clear(self) -> None:
        self._records.clear()

    def _prune(self, now: float) -> None:
        if len(self._records) < 64:
            return
        expired = [key for key, (at, _task) in self._records.items() if now - at > self._ttl]
        for key in expired:
            self._records.pop(key, None)
