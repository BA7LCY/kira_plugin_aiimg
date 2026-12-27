"""按固定全库筛选导出图库原媒体，不读取任务库或聊天记录。"""

from __future__ import annotations

import json
import stat
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, TextIO
from zipfile import ZIP_STORED, ZipFile

from .image_store import ImageStore
from .transfers import ExportCancelled

_MEDIA_KINDS = frozenset({"image", "frame", "selfie", "video"})
_GALLERY_FIELDS = (
    "id", "kind", "created_at", "favorite", "archived", "provider", "model",
    "size", "sid", "task_id", "prompt", "bytes", "digest",
)


class _GalleryZipFile(ZipFile):
    """只追踪成员写入是否已经开始，仍由标准库 write 流式读原文件。"""

    _member_started = False

    def open(self, name, mode="r", pwd=None, *, force_zip64=False):
        if mode == "w":
            self._member_started = True
        return super().open(name, mode, pwd, force_zip64=force_zip64)


def _basename(value: str) -> str:
    """缺失旧记录也只显示文件名，避免跨平台迁移后漏出 Windows 绝对路径。"""
    return value.replace(chr(92), "/").rsplit("/", 1)[-1]


def _media_source(record: dict, roots: tuple[Path, ...]) -> tuple[Path | None, str]:
    """先校验解析后的媒体根，再检查原文件；不读缩略图或整个文件。"""
    if str(record.get("kind") or "") not in _MEDIA_KINDS:
        return None, "记录不是图库图片或视频"
    text = str(record.get("path") or "")
    if not text:
        return None, "未记录原文件路径"
    try:
        source = Path(text).expanduser().resolve()
    except (ValueError, RuntimeError, OSError):
        return None, "原文件路径无效或无法解析"
    if not any(source.is_relative_to(root) for root in roots):
        return None, "原文件不在允许的图库媒体目录"
    try:
        info = source.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None, "原文件已缺失"
    if not stat.S_ISREG(info.st_mode):
        return None, "原文件已缺失或不是普通文件"
    return source, ""


def _gallery_record(record: dict, source: Path | None) -> dict:
    """保留图库原有字段和全部关联，只去掉服务器绝对路径。"""
    item = {field: record.get(field) for field in _GALLERY_FIELDS}
    item["filename"] = source.name if source is not None else _basename(str(record.get("path") or ""))
    item["batch_ids"] = list(record.get("batch_ids") or ())
    item["archive_path"] = None
    item["status"] = "missing"
    return item


def _member_name(number: int, source: Path) -> str:
    """成员只使用安全序号和原扩展，不把媒体 ID、任务 ID 或目录拼入路径。"""
    suffix = source.suffix.replace(chr(92), "_").replace(chr(0), "_")
    return f"media/{number:08d}{suffix}"


def _append_json(stream: TextIO, item: dict, first: bool) -> bool:
    """向磁盘清单逐条写 JSON，不累积全库记录或整份 JSON 字符串。"""
    if not first:
        stream.write(",\n")
    json.dump(item, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return False


def _write_member(
    archive: ZipFile, source: Path, member: str, cancel_check: Callable[[], bool] | None,
) -> None:
    """按小块把原媒体写进 ZIP，取消请求不必等整张大图或视频写完。"""
    with source.open("rb") as reader, archive.open(member, "w", force_zip64=True) as entry:
        while True:
            if cancel_check is not None and cancel_check():
                raise ExportCancelled("导出已取消")
            chunk = reader.read(1024 * 1024)
            if not chunk:
                break
            entry.write(chunk)


def export_gallery(
    store: ImageStore, out_path: str | Path, *, query: str = "", kind: str = "",
    favorite: bool | None = None, sort: str = "new", since: float | None = None,
    before: float | None = None, batch_id: str = "", model: str = "",
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """导出固定筛选的全库图片、视频原文件和图库／缺失清单。

    记录来自独立只读快照；原文件由 ZipFile.open 分块读取并写入成员，开启 ZIP64，
    不设总量、条数或单文件硬上限。缺失源跳过，成员开始后的 I/O 失败则整包
    失败。排他创建不会覆盖旧包，失败只删除本次新包和自有 sidecar，不删源。
    外层必须等收集与打包 worker 收尾后再关闭 Store。
    """
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    data_root = store.data_dir.resolve()
    roots = tuple(
        root for root in (
            store.gallery_dir.resolve(), (store.data_dir / "recovered").resolve(),
        ) if root != data_root and not data_root.is_relative_to(root)
    )
    filters = {
        "query": query, "kind": kind, "favorite": favorite, "sort": sort,
        "since": since, "before": before, "batch_id": batch_id, "model": model,
    }
    created = False
    matched_count = media_count = missing_count = 0
    try:
        # 原媒体已压缩，不转码；先排他创建，在 ZIP 构造前登记所有权。
        owned_file = output.open("x+b")
        created = True
        # 先收尾 ZIP，再关真实文件；文件包装器不必提供上下文特殊方法。
        with closing(owned_file), closing(_GalleryZipFile(
            owned_file, "w", compression=ZIP_STORED, allowZip64=True, strict_timestamps=False,
        )) as archive, archive:
            with TemporaryDirectory(prefix=".aiimg-gallery-", dir=output.parent) as temporary:
                work_dir = Path(temporary).resolve()
                gallery_path = work_dir / "gallery.json"
                missing_path = work_dir / "missing.json"
                with gallery_path.open("w", encoding="utf-8") as gallery_stream, missing_path.open(
                    "w", encoding="utf-8",
                ) as missing_stream:
                    gallery_stream.write("[\n")
                    missing_stream.write("[\n")
                    first_gallery = first_missing = True
                    with closing(store.iter_gallery(**filters)) as records:
                        for record in records:
                            if cancel_check is not None and cancel_check():
                                raise ExportCancelled("导出已取消")
                            matched_count += 1
                            source, reason = _media_source(record, roots)
                            if source is not None and (
                                source == output.resolve() or source.is_relative_to(work_dir)
                            ):
                                source, reason = None, "记录指向本次导出临时文件，不是原媒体"
                            item = _gallery_record(record, source)
                            if source is not None:
                                member = _member_name(matched_count, source)
                                archive._member_started = False
                                try:
                                    _write_member(archive, source, member, cancel_check)
                                except (FileNotFoundError, NotADirectoryError):
                                    if archive._member_started:
                                        # 已出现成员后不能把破损包伪装成「只少一项」。
                                        raise
                                    reason = "原文件在开始写入前已缺失"
                                else:
                                    item["archive_path"] = member
                                    item["status"] = "exported"
                                    media_count += 1
                            if item["status"] == "missing":
                                missing_count += 1
                                first_missing = _append_json(
                                    missing_stream, {**item, "reason": reason}, first_missing,
                                )
                            first_gallery = _append_json(gallery_stream, item, first_gallery)
                    gallery_stream.write("\n]\n")
                    missing_stream.write("\n]\n")
                if cancel_check is not None and cancel_check():
                    raise ExportCancelled("导出已取消")
                # 不同时打开 ZIP 写成员和媒体文件；sidecar 完成、关闭后再写入 ZIP。
                archive.write(gallery_path, "gallery.json")
                archive.write(missing_path, "missing.json")
                metadata = {
                    "format": "aiimg-gallery", "format_version": 1,
                    "created_at": time.time(), "filters": filters,
                    "matched_count": matched_count, "media_count": media_count,
                    "missing_count": missing_count,
                }
                archive.writestr(
                    "metadata.json",
                    json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
                )
        return output
    except BaseException:
        # x 成功之后本路径才属于本次执行；碰撞时永不删掉原有包。
        if created:
            output.unlink(missing_ok=True)
        raise
