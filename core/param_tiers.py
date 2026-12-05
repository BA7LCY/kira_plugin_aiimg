"""参数档位记录：识别被拒的可选参数，并为后续请求提供过滤结果。

同一份参数在这家通过、在那家 400 是常态：`quality`、`output_compression`
这类调优参数不是每家都认。这里做两件事：

1. 从错误正文里认出被明确拒绝的是哪几个参数（`rejected_keys`）；
2. 记住「这家服务商拒过哪几个参数」，下次请求前直接过滤掉（`filter`）。

只降级调优参数。`n`、`output_format`、GIF 的帧参数是用户明确要的东西，
被拒时不能悄悄换掉，应该把错误原样报上去。这里不发送请求，是否重试由调用方决定。
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Iterable

from .logbook import get_logger

logger = get_logger("aiimg")

__all__ = ["ParamTiers", "DROPPABLE"]

# 可为请求降级而移除的调优参数；顺序供调用方选择回退次序。
DROPPABLE: tuple[str, ...] = (
    "moderation",
    "output_compression",
    "background",
    "complexity",
    "quality",
)

# 错误正文里的说法不一定与字段名一致，这里补齐常见别名。
_ALIASES: dict[str, tuple[str, ...]] = {
    "moderation": ("moderation",),
    "output_compression": ("output_compression", "compression"),
    "background": ("background",),
    "complexity": ("complexity",),
    "quality": ("quality",),
}


class ParamTiers:
    """记录各服务商拒绝的调优参数；提供存储路径时可持久化为 JSON。"""

    FILENAME = "param_tiers.json"

    def __init__(self, path: Path | str | None = None) -> None:
        """初始化可选记录路径，并加载已有的合法参数记录。"""
        self._path = Path(path) if path else None
        self._dropped: dict[str, set[str]] = {}
        self._load()

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------

    def dropped(self, provider_id: str) -> set[str]:
        """返回指定服务商已记下的移除参数集合副本。"""
        return set(self._dropped.get(str(provider_id or ""), ()))

    def filter(self, provider_id: str, params: dict[str, Any] | None) -> dict[str, Any]:
        """去掉这家服务商拒过的参数；没有可过滤的就返回一份拷贝。"""
        cleaned = dict(params or {})
        if not cleaned:
            return {}
        drop = self.dropped(provider_id)
        if not drop:
            return cleaned
        for key in drop:
            cleaned.pop(key, None)
        return cleaned

    @staticmethod
    def keys_in(message: str) -> set[str]:
        """找出正文中出现的调优参数名或别名，不判断是否确实被拒绝。"""
        text = str(message or "").lower()
        if not text:
            return set()
        found: set[str] = set()
        for key, aliases in _ALIASES.items():
            if any(alias in text for alias in aliases):
                found.add(key)
        return found

    @staticmethod
    def rejected_keys(message: str) -> set[str]:
        """只识别命中明确拒绝语句模式的调优参数名或别名。"""
        text = str(message or "").lower()
        found: set[str] = set()
        for key, aliases in _ALIASES.items():
            for alias in aliases:
                name = rf"(?<![a-z0-9_]){re.escape(alias)}(?![a-z0-9_])"
                separators = r"[\s:'\"\x60=\[\](){}]*"
                patterns = (
                    rf"(?:unknown|unsupported|unrecognized|unexpected|invalid)\s+"
                    rf"(?:parameter|field|argument|keyword(?:\s+argument)?|value)"
                    rf"(?:\s+(?:for|of))?{separators}{name}",
                    rf"{name}{separators}(?:is\s+|was\s+)?"
                    rf"(?:not\s+(?:supported|available|allowed|accepted|recognized)|"
                    rf"unsupported|invalid|unrecognized|must\s+be|extra\s+inputs\s+are\s+not\s+permitted)",
                    rf"(?:未知|不支持|不接受|无效|非法)(?:的)?(?:参数|字段){separators}{name}",
                    rf"{name}{separators}(?:参数|字段)?(?:不支持|不接受|无效|有误|错误)",
                )
                if any(re.search(pattern, text) for pattern in patterns):
                    found.add(key)
                    break
        return found

    # ------------------------------------------------------------------
    # 记录
    # ------------------------------------------------------------------

    def note_rejected(self, provider_id: str, keys: Iterable[str]) -> set[str]:
        """只记录允许移除的参数，集合变化时保存，并返回当前记录副本。"""
        wanted = {str(key) for key in keys if str(key) in DROPPABLE}
        if not wanted:
            return self.dropped(provider_id)
        bucket = self._dropped.setdefault(str(provider_id or ""), set())
        before = set(bucket)
        bucket |= wanted
        if bucket != before:
            logger.warning(
                "[aiimg] 服务商 %s 拒绝参数 %s，以后不再发送",
                provider_id or "-",
                "、".join(sorted(bucket)),
            )
            self._save()
        return set(bucket)

    def reset(self, provider_id: str = "") -> None:
        """忘掉记录：给某个服务商，或者整份清空。"""
        if provider_id:
            self._dropped.pop(str(provider_id), None)
        else:
            self._dropped.clear()
        self._save()

    # ------------------------------------------------------------------
    # 落盘
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """读取已知调优参数记录，忽略坏结构；JSON 损坏时先尝试备份。"""
        if self._path is None or not self._path.exists():
            return
        try:
            text = self._path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("[aiimg] 参数档位记录读取失败，按空记录继续：%s", exc)
            return
        try:
            raw = json.loads(text)
        except ValueError as exc:
            # 坏文件先留一份再往下走，否则下一次保存会把原来的记录直接盖掉。
            backup = self._path.with_name(f"{self._path.name}.bad-{int(time.time())}")
            try:
                backup.write_text(text, encoding="utf-8")
                logger.warning(
                    "[aiimg] 参数档位记录损坏（%s），已备份到 %s，按空记录继续",
                    exc, backup.name,
                )
            except OSError as write_exc:
                logger.warning("[aiimg] 参数档位记录损坏（%s），备份失败：%s", exc, write_exc)
            return
        providers = raw.get("providers") if isinstance(raw, dict) else None
        if not isinstance(providers, dict):
            return
        for provider_id, keys in providers.items():
            if not isinstance(keys, list):
                continue
            kept = {str(key) for key in keys if str(key) in DROPPABLE}
            if kept:
                self._dropped[str(provider_id)] = kept

    def _save(self) -> None:
        """有存储路径时用临时文件替换保存 JSON，I/O 失败只记录警告。"""
        if self._path is None:
            return
        payload = {
            "version": 1,
            "providers": {key: sorted(value) for key, value in self._dropped.items() if value},
        }
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            # 先写临时文件再替换，避免直接覆写目标时留下半份 JSON。
            temp = self._path.with_name(self._path.name + ".tmp")
            temp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            os.replace(temp, self._path)
        except OSError as exc:
            logger.warning("[aiimg] 参数档位记录写入失败：%s", exc)
