"""按仍有明确证据的任务为图库补关联，不依赖插件框架或短期引用记忆。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


GALLERY_TASK_KINDS = frozenset({
    "generate_image", "edit_image", "generate_selfie",
    "generate_image_batch", "generate_video",
})


def gallery_batch_id(record: Any, *, parent_task_id: str = "") -> str:
    """新生成即时登记任务号；批量子项使用可信父号，首帧没有目录项。"""
    task_id = str(getattr(record, "task_id", "") or "")
    kind = getattr(record, "kind", "")
    if kind not in GALLERY_TASK_KINDS or not task_id or task_id.endswith("-frame"):
        return ""
    if kind == "generate_image_batch":
        extra = getattr(record, "extra", None)
        parent = extra.get("_gallery_parent_task_id") if isinstance(extra, dict) else ""
        return str(parent_task_id or parent or task_id)
    return task_id


def _close_reader(reader: Any) -> None:
    closer = getattr(reader, "close", None)
    if callable(closer):
        closer()


def _result_media(result: Any) -> tuple[str | Path, ...]:
    """只读结果的全部文件路径，不用聊天、refs[0] 或 URL 推测归属。"""
    if isinstance(result, str):
        try:
            result = json.loads(result or "{}")
        except (ValueError, TypeError):
            return ()
    if not isinstance(result, dict):
        return ()
    media = result.get("media")
    if not isinstance(media, (list, tuple)):
        return ()
    return tuple(item for item in media if isinstance(item, (str, Path)) and item)


def restore_gallery_batch_links(gallery: Any, records: Iterable[Any]) -> int:
    """只补多对多关联，不改任务、图库旧元数据或源文件。

    普通任务按本任务号，批量数字子图按仍存在的准确父任务号；SID 包含
    空值也必须等值。逐条处理任务，只保留批量父号；图库用只读分批快照，
    不截断总条数。失去旧任务证据的历史不猜测恢复。
    """
    parents: set[tuple[str, str]] = set()
    added = 0
    reader = iter(records)
    try:
        for record in reader:
            kind = getattr(record, "kind", "")
            task_id = str(getattr(record, "task_id", "") or "")
            sid = str(getattr(record, "sid", "") or "")
            if kind not in GALLERY_TASK_KINDS or not task_id or task_id.endswith("-frame"):
                continue
            added += gallery.link_gallery_batch(
                task_id, sid=sid, task_ids=(task_id,),
                paths=_result_media(getattr(record, "result", "")),
            )
            if kind == "generate_image_batch":
                parents.add((sid, task_id))
    finally:
        _close_reader(reader)
    if not parents:
        return added
    images = gallery.iter_gallery(include_archived=True)
    try:
        for image in images:
            task_id = str(image.get("task_id") or "")
            parent_id, separator, index = task_id.rpartition("-")
            sid = str(image.get("sid") or "")
            if (
                image.get("kind") == "frame" or not separator or not index
                or any(char < "0" or char > "9" for char in index)
                or (sid, parent_id) not in parents
            ):
                continue
            added += gallery.link_gallery_batch(parent_id, sid=sid, task_ids=(task_id,))
    finally:
        _close_reader(images)
    return added
