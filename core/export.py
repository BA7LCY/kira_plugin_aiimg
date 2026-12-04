"""用标准库导出成功或部分成功的任务记录，以及持久化结果图片。"""

from __future__ import annotations

import hashlib
import json
import time
import zipfile
from pathlib import Path
from typing import Any, Iterable, Sequence

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}

# ZIP 条目只能保存 1980–2107 年的时间戳，超出范围会使 zipfile 写入失败。
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)
_ZIP_LATEST = (2107, 12, 31, 23, 59, 58)


def _zip_stamp() -> tuple[int, int, int, int, int, int]:
    """将当前本地时间限制到 ZIP 条目可记录的范围。"""
    try:
        moment = time.localtime()
    except (OSError, ValueError, OverflowError):
        return _ZIP_EPOCH
    stamp = tuple(int(part) for part in moment[:6])
    if stamp < _ZIP_EPOCH:
        return _ZIP_EPOCH
    if stamp > _ZIP_LATEST:
        return _ZIP_LATEST
    return stamp  # type: ignore[return-value]


def _mapping(value: Any) -> dict:
    """复制字典值；其他类型返回空字典。"""
    return dict(value) if isinstance(value, dict) else {}


def _number(value: Any) -> int:
    """转为整数；空值或转换失败时返回 0。"""
    try:
        return int(value or 0)
    except (TypeError, ValueError, OverflowError):
        return 0


def _result(record: dict) -> dict:
    """读取字典或 JSON 字符串结果；解析失败或不是字典时返回空字典。"""
    value = record.get("result")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return {}
    return _mapping(value)


def _sequence(value: Any) -> list:
    """把列表或元组复制为列表；其他类型返回空列表。"""
    return list(value) if isinstance(value, (list, tuple)) else []


def list_exportable_tasks(task_store_records: Iterable[dict]) -> list[dict]:
    """仅保留 succeeded、partial 任务，并按创建时间从早到晚排序。"""
    rows = [
        dict(row)
        for row in (task_store_records or [])
        if isinstance(row, dict) and row.get("status") in ("succeeded", "partial")
    ]
    return sorted(rows, key=lambda row: _number(row.get("created_at")))


def _items(record: dict, result: dict) -> list[dict]:
    """按子项下标合并任务与结果明细；结果字段覆盖任务字段，再按下标排序。"""
    # 持久化结果的完整明细补充队列中较简略的状态记录。
    merged: dict[int, dict] = {}
    for source in (_sequence(record.get("items")), _sequence(result.get("items"))):
        for position, item in enumerate(source):
            if not isinstance(item, dict):
                continue
            index = _number(item.get("index", position))
            merged[index] = {**merged.get(index, {}), **item, "index": index}
    return [merged[index] for index in sorted(merged)]


def _actual_fields(source: dict) -> dict:
    """提取实际供应商、模型、尺寸、最终提示词、有效参数和输出信息。"""
    return {
        "provider": str(source.get("provider") or ""),
        "model": str(source.get("model") or ""),
        "size": str(source.get("size") or ""),
        "final_prompt": str(source.get("final_prompt") or ""),
        "effective_image_params": _mapping(source.get("effective_image_params")),
        "output": str(source.get("output") or ""),
    }


def _assemble_task(record: dict, result: dict, items: list[dict]) -> dict:
    """组装可导出的任务与子项字段，预留关联媒体列表。"""
    extra = _mapping(record.get("extra"))
    actual = _actual_fields(result)
    row = {
        "task_id": str(record.get("task_id") or ""),
        "kind": str(record.get("kind") or ""),
        "status": str(record.get("status") or ""),
        "prompt": str(record.get("prompt") or ""),
        "final_prompt": actual["final_prompt"] or str(record.get("final_prompt") or ""),
        "provider": str(record.get("provider") or ""),
        "chain": [str(value) for value in _sequence(record.get("chain"))],
        "size": str(record.get("size") or ""),
        "created_at": _number(record.get("created_at")),
        "started_at": _number(record.get("started_at")),
        "finished_at": _number(record.get("finished_at")),
        "attempts": _number(record.get("attempts")),
        "error": str(record.get("error") or ""),
        "image_params": _mapping(extra.get("image_params")),
        "effective_image_params": actual["effective_image_params"],
        "result_provider": actual["provider"],
        "model": actual["model"],
        "result_size": actual["size"],
        "output": actual["output"],
        "people": [str(value) for value in _sequence(extra.get("people"))],
        "reference_count": len(_sequence(extra.get("reference_images"))),
        "reference_roles": [str(value) for value in _sequence(extra.get("reference_roles"))],
        "media": [],
        "items": [],
    }
    for item in items:
        detail = {
            "index": item["index"],
            "state": str(item.get("state") or ""),
            "prompt": str(item.get("prompt") or ""),
            "error": str(item.get("error") or ""),
            "image_ref": str(item.get("image_ref") or ""),
            "refs": [str(value) for value in _sequence(item.get("refs"))],
            "created_at": _number(item.get("created_at")),
            "started_at": _number(item.get("started_at")),
            "finished_at": _number(item.get("finished_at")),
            "media": [],
        }
        detail.update(_actual_fields(item))
        row["items"].append(detail)
    return row


def _result_path(data: Path, raw: Any) -> Path | None:
    """解析允许的持久图片路径；不在图库或补取目录内时返回 None。"""
    if not isinstance(raw, (str, Path)) or not str(raw).strip():
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = data / path
    path = path.resolve()
    if path.suffix.lower() not in _IMAGE_EXTENSIONS:
        return None
    # 先解析真实路径，再检查是否位于 gallery 或 recovered 内，避免目录联接
    # 或符号链接把其他位置的文件带进导出包。
    for name in ("gallery", "recovered"):
        if path.is_relative_to(data / name):
            return path
    return None


def export_records(
    data_dir: str | Path,
    out_path: str | Path,
    *,
    task_records: Sequence[dict],
    version: str = "",
    include_images: bool = True,
    warnings: Sequence[str] = (),
) -> Path:
    """排他创建 ZIP，不覆盖已有目标；图片按摘要去重，失败时清理本次新建包。"""
    data = Path(data_dir).resolve()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = list_exportable_tasks(task_records)
    tasks: list[dict] = []
    notices = [str(value) for value in warnings]
    assets: dict[str, dict] = {}
    created = False
    try:
        with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as archive:
            created = True
            stamp = _zip_stamp()

            def write(name: str, payload: Any) -> None:
                """使用统一且合法的 ZIP 时间戳写入一个条目。"""
                entry = zipfile.ZipInfo(name, date_time=stamp)
                entry.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(entry, payload)

            def pack(raw: Any, association: dict, destination: list[str]) -> None:
                """打包允许目录内的图片并记录任务关联；无法打包时加入跳过提示。"""
                try:
                    path = _result_path(data, raw)
                except (OSError, ValueError, RuntimeError):
                    path = None
                label = f"任务 {association['task_id']} 第 {association['media_index'] + 1} 张结果图"
                if path is None:
                    notices.append(f"{label}不在持久结果图库内或不是图片，已跳过")
                    return
                try:
                    payload = path.read_bytes()
                except OSError:
                    notices.append(f"{label}不存在或无法读取（{path.name}），已跳过")
                    return
                digest = hashlib.sha256(payload).hexdigest()
                asset = assets.get(digest)
                if asset is None:
                    extension = ".jpg" if path.suffix.lower() == ".jpeg" else path.suffix.lower()
                    name = f"images/{digest}{extension}"
                    try:
                        write(name, payload)
                    except OSError:
                        notices.append(f"{label}写入图片失败，已跳过")
                        return
                    asset = {"name": name, "sha256": digest, "bytes": len(payload), "associations": []}
                    assets[digest] = asset
                asset["associations"].append(association)
                destination.append(asset["name"])

            for record in rows:
                result = _result(record)
                items = _items(record, result)
                task = _assemble_task(record, result, items)
                tasks.append(task)
                if not include_images:
                    continue
                if record.get("result") and not result:
                    notices.append(f"任务 {task['task_id']} 的结果记录无法解析，已保留任务字段")
                for index, raw in enumerate(_sequence(result.get("media"))):
                    pack(raw, {"task_id": task["task_id"], "item_index": None, "media_index": index}, task["media"])
                for item, detail in zip(items, task["items"], strict=False):
                    for index, raw in enumerate(_sequence(item.get("media"))):
                        pack(raw, {"task_id": task["task_id"], "item_index": item["index"], "media_index": index}, detail["media"])

            write("tasks.json", json.dumps(tasks, ensure_ascii=False, indent=2) + "\n")
            metadata = {
                "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "plugin_version": str(version or ""),
                "task_count": len(tasks),
                "image_count": len(assets),
                "include_images": bool(include_images),
                "warnings": notices,
                "images": list(assets.values()),
            }
            write("metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    except BaseException:
        if created:
            target.unlink(missing_ok=True)
        raise
    return target
