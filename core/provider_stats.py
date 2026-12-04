"""按供应商累计调用成败次数，并记录滚动耗时与熔断冷却状态。

计数累计保存，只有耗时列表按窗口裁剪，默认保留最近 50 次调用。
提供数据目录时将小规模统计写入 JSON，便于重启后继续显示指标和未到期冷却。
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from pathlib import Path
from typing import Any

from .logbook import get_logger

logger = get_logger("provider_stats")

WINDOW = 50
DEFAULT_THRESHOLD = 3
DEFAULT_COOLDOWN = 120.0


def percentile(values: list[float], ratio: float) -> float:
    """按最近秩方式取百分位并保留一位小数；空列表返回 0.0。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(ratio * len(ordered)) - 1))
    return round(ordered[index], 1)


class ProviderStats:
    """提供供应商累计指标、滚动耗时和功能链使用的冷却窗口。"""

    def __init__(
        self,
        data_dir: Path | None = None,
        *,
        threshold: int = DEFAULT_THRESHOLD,
        cooldown: float = DEFAULT_COOLDOWN,
        window: int = WINDOW,
    ):
        """初始化失败阈值、冷却时长和耗时窗口，并加载可选的持久化记录。"""
        self._path = Path(data_dir) / "provider_stats.json" if data_dir else None
        self._window = max(5, int(window))
        self._threshold = max(1, int(threshold))
        self._cooldown = max(1.0, float(cooldown))
        self._rows: dict[str, dict[str, Any]] = {}
        self._cool_until: dict[str, float] = {}
        self._lock = asyncio.Lock()
        self._load()

    # -- 持久化 ----------------------------------------------------------

    def _load(self) -> None:
        """加载合法统计行并恢复未到期冷却；坏文件或坏行不阻止初始化。"""
        if self._path is None or not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception as exc:
            # 统计只是参考数据，坏了照常启动，但别静悄悄按全零继续。
            logger.warning("[aiimg] 服务商统计读取失败，按空记录继续：%s", exc)
            return
        rows = raw.get("providers") if isinstance(raw, dict) else None
        if not isinstance(rows, dict):
            return
        for provider_id, row in rows.items():
            if not isinstance(provider_id, str) or not isinstance(row, dict):
                continue
            try:
                parsed = {
                    "attempts": int(row.get("attempts") or 0),
                    "successes": int(row.get("successes") or 0),
                    "failures": int(row.get("failures") or 0),
                    "consecutive_failures": int(row.get("consecutive_failures") or 0),
                    "latencies": [float(v) for v in (row.get("latencies") or [])][-self._window :],
                    "last_error": str(row.get("last_error") or ""),
                    "last_seen": float(row.get("last_seen") or 0),
                }
                cooldown_until = float(row.get("cooling_until") or 0)
                numbers = [parsed[key] for key in (
                    "attempts", "successes", "failures", "consecutive_failures", "last_seen"
                )] + parsed["latencies"] + [cooldown_until]
                if any(not math.isfinite(value) or value < 0 for value in numbers):
                    continue
            except (TypeError, ValueError, OverflowError):
                # 可选统计行损坏时跳过，不阻止插件启动。
                continue
            self._rows[provider_id] = parsed
            if cooldown_until > time.time():
                self._cool_until[provider_id] = cooldown_until

    def _write(self) -> None:
        """有存储路径时用临时文件替换保存统计和冷却截止时刻，忽略 I/O 错误。"""
        if self._path is None:
            return
        rows: dict[str, dict[str, Any]] = {}
        for provider_id, row in self._rows.items():
            rows[provider_id] = {
                **row,
                "cooling_until": self._cool_until.get(provider_id, 0),
            }
        payload = json.dumps({"providers": rows}, ensure_ascii=False, indent=2)
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, self._path)
        except OSError as exc:
            # 统计只是参考数据，写失败不能中断生成流程；但要留痕便于排查。
            # 日志只含本地文件路径与系统错误，不含任何凭据或服务商地址。
            logger.warning("[aiimg] 服务商统计写盘失败，本次记录仅保留在内存：%s", exc)

    # -- 记录与配置 ------------------------------------------------------

    def configure(self, *, threshold: int | None = None, cooldown: float | None = None) -> None:
        """更新阈值和冷却时长下限，不重置统计或已有冷却截止时刻。"""
        if threshold is not None:
            self._threshold = max(1, int(threshold))
        if cooldown is not None:
            self._cooldown = max(1.0, float(cooldown))

    def _row(self, provider_id: str) -> dict[str, Any]:
        """获取供应商统计行，尚无记录时创建零值行。"""
        row = self._rows.get(provider_id)
        if row is None:
            row = {
                "attempts": 0,
                "successes": 0,
                "failures": 0,
                "consecutive_failures": 0,
                "latencies": [],
                "last_error": "",
                "last_seen": 0.0,
            }
            self._rows[provider_id] = row
        return row

    async def record_success(self, provider_id: str, elapsed_ms: float) -> None:
        """加锁记录成功和耗时，清零连续失败并取消冷却；保留此前错误摘要。"""
        async with self._lock:
            row = self._row(provider_id)
            row["attempts"] += 1
            row["successes"] += 1
            row["consecutive_failures"] = 0
            row["latencies"] = (row["latencies"] + [round(elapsed_ms, 1)])[-self._window :]
            row["last_seen"] = time.time()
            self._cool_until.pop(provider_id, None)
            self._write()

    async def record_failure(self, provider_id: str, elapsed_ms: float, error: str = "") -> None:
        """加锁记录失败、耗时和最多 400 字符的错误；达到阈值后从现在重新冷却。"""
        async with self._lock:
            row = self._row(provider_id)
            row["attempts"] += 1
            row["failures"] += 1
            row["consecutive_failures"] += 1
            row["latencies"] = (row["latencies"] + [round(elapsed_ms, 1)])[-self._window :]
            row["last_error"] = str(error or "")[:400]
            row["last_seen"] = time.time()
            if row["consecutive_failures"] >= self._threshold:
                self._cool_until[provider_id] = time.time() + self._cooldown
            self._write()

    # -- 查询与快照 ------------------------------------------------------

    def cooling_seconds(self, provider_id: str) -> float:
        """按当前墙钟时间计算剩余冷却秒数，过期时移除冷却标记并返回零。"""
        until = self._cool_until.get(provider_id)
        if not until:
            return 0.0
        remaining = until - time.time()
        if remaining <= 0:
            self._cool_until.pop(provider_id, None)
            return 0.0
        return remaining

    def snapshot(self) -> list[dict[str, Any]]:
        """按供应商 ID 排序生成累计计数、成功率、耗时百分位和剩余冷却快照。"""
        rows: list[dict[str, Any]] = []
        for provider_id, row in sorted(self._rows.items()):
            attempts = int(row["attempts"])
            successes = int(row["successes"])
            latencies = list(row["latencies"])
            rows.append(
                {
                    "id": provider_id,
                    "attempts": attempts,
                    "successes": successes,
                    "failures": int(row["failures"]),
                    "success_rate": round(successes / attempts, 3) if attempts else None,
                    "p50_ms": percentile(latencies, 0.5) if latencies else None,
                    "p95_ms": percentile(latencies, 0.95) if latencies else None,
                    "consecutive_failures": int(row["consecutive_failures"]),
                    "cooling_seconds": round(self.cooling_seconds(provider_id), 1),
                    "last_error": row["last_error"],
                    "last_seen": row["last_seen"],
                }
            )
        return rows
