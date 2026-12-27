"""AIIMG 传输会话：分块上传与可续传导出任务。

所有大文件都落在 data/transfers 下，按需读写磁盘，不把整包 ZIP 或 base64
读进内存。上传会话与导出任务默认保留 24 小时，由插件启动和周期清理负责回收。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

TTL_SECONDS = 24 * 60 * 60
MAX_UPLOAD_BYTES = 8 * 1024 * 1024 * 1024
MAX_UPLOAD_CHUNK_BYTES = 2 * 1024 * 1024
MIN_FREE_BYTES = 128 * 1024 * 1024
_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_UPLOAD_KINDS = {".zip": "archive", ".json": "json"}
_EXPORT_KINDS = ("gallery", "studio")


class TransferError(Exception):
    """传输层可读错误；接口层按 status_code 转成 JSON 响应。"""

    status_code = 400
    code = "transfer_error"

    def __init__(self, message: str, *, offset: int | None = None):
        super().__init__(message)
        self.message = message
        self.offset = offset

    def to_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {"ok": False, "error": self.message, "code": self.code}
        if self.offset is not None:
            body["offset"] = self.offset
        return body


class TransferNotFound(TransferError):
    status_code = 404
    code = "transfer_not_found"


class TransferExpired(TransferError):
    status_code = 410
    code = "transfer_expired"


class TransferConflict(TransferError):
    status_code = 409
    code = "transfer_conflict"


class TransferTooLarge(TransferError):
    status_code = 413
    code = "transfer_too_large"


class TransferStorageFull(TransferError):
    status_code = 507
    code = "transfer_storage_full"


class TransferUnsupported(TransferError):
    status_code = 415
    code = "transfer_unsupported"


class ExportCancelled(Exception):
    """导出线程检查到任务已取消时抛出；外层负责收尾。"""


def _valid_id(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not _ID_RE.fullmatch(text):
        raise TransferNotFound("传输记录不存在或已过期")
    return text


def _safe_filename(value: Any) -> str:
    text = str(value or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not text or text in (".", "..") or len(text) > 255 or "\x00" in text:
        raise TransferError("文件名无效")
    return text


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """先写同目录临时文件再替换，读者不会看到写了一半的元数据。"""
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
        # Windows 上并发替换或杀毒软件短暂占用时可能拒绝替换，有限重试。
        for attempt in range(3):
            try:
                os.replace(temp, path)
                break
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.01)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


class TransferStore:
    """磁盘上的上传会话与导出任务；所有方法都可在工作线程中调用。"""

    def __init__(
        self,
        data_dir: Path,
        *,
        ttl_seconds: int = TTL_SECONDS,
        clock: Callable[[], float] = time.time,
        free_bytes: Callable[[Path], int] | None = None,
    ):
        self.root = Path(data_dir) / "transfers"
        self.uploads_dir = self.root / "uploads"
        self.exports_dir = self.root / "exports"
        self.ttl_seconds = max(1, int(ttl_seconds))
        self._clock = clock
        self._free_bytes = free_bytes or (lambda path: shutil.disk_usage(path).free)
        self._upload_locks: dict[str, asyncio.Lock] = {}
        self._active_exports: set[str] = set()
        self._downloads: dict[str, int] = {}
        self._guard = threading.RLock()
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)

    # -- 公共辅助 ---------------------------------------------------------

    def _now(self) -> float:
        return float(self._clock())

    def _expires(self, meta: dict[str, Any]) -> int:
        return int(float(meta.get("updated_at") or 0) + self.ttl_seconds)

    def _check_expired(self, meta: dict[str, Any], now: float) -> None:
        if now >= float(meta.get("updated_at") or 0) + self.ttl_seconds:
            raise TransferExpired("传输记录已过期，请重新开始")

    def _check_space(self, extra: int = 0) -> None:
        try:
            free = int(self._free_bytes(self.root))
        except OSError:
            free = 0
        if free - max(0, int(extra)) < MIN_FREE_BYTES:
            raise TransferStorageFull("磁盘剩余空间不足，请先清理空间再试")

    @staticmethod
    def _read_meta(path: Path) -> dict[str, Any]:
        try:
            with path.open("r", encoding="utf-8") as stream:
                meta = json.load(stream)
        except FileNotFoundError as exc:
            raise TransferNotFound("传输记录不存在或已过期") from exc
        except (OSError, ValueError) as exc:
            raise TransferNotFound("传输记录不存在或已过期") from exc
        if not isinstance(meta, dict):
            raise TransferNotFound("传输记录不存在或已过期")
        return meta

    def _touch(self, meta_path: Path, meta: dict[str, Any], now: float) -> None:
        with self._guard:
            meta["updated_at"] = now
            _write_json(meta_path, meta)

    # -- 上传会话 ---------------------------------------------------------

    def _upload_dir(self, upload_id: str) -> Path:
        return self.uploads_dir / _valid_id(upload_id)

    def upload_lock(self, upload_id: str) -> asyncio.Lock:
        key = _valid_id(upload_id)
        lock = self._upload_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._upload_locks[key] = lock
        return lock

    def _load_upload(self, upload_id: str, now: float) -> tuple[Path, Path, dict[str, Any]]:
        folder = self._upload_dir(upload_id)
        meta_path = folder / "meta.json"
        meta = self._read_meta(meta_path)
        self._check_expired(meta, now)
        return folder, meta_path, meta

    def create_upload(self, filename: Any, size: Any) -> dict[str, Any]:
        name = _safe_filename(filename)
        if isinstance(size, bool) or not isinstance(size, int):
            raise TransferError("文件大小无效")
        if size <= 0:
            raise TransferError("文件是空的")
        if size > MAX_UPLOAD_BYTES:
            raise TransferTooLarge("文件太大，单次最多 8 GB")
        kind = _UPLOAD_KINDS.get(Path(name).suffix.lower())
        if kind is None:
            raise TransferUnsupported("只支持 .zip 或 .json 文件")
        self._check_space(size)
        upload_id = uuid4().hex
        folder = self.uploads_dir / upload_id
        folder.mkdir(parents=False, exist_ok=False)
        try:
            payload = folder / "payload.part"
            with payload.open("xb"):
                pass
            now = self._now()
            meta = {
                "upload_id": upload_id,
                "filename": name,
                "kind": kind,
                "declared_size": int(size),
                "created_at": now,
                "updated_at": now,
            }
            _write_json(folder / "meta.json", meta)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return self._public_upload(meta, 0)

    def _public_upload(self, meta: dict[str, Any], offset: int) -> dict[str, Any]:
        declared = int(meta.get("declared_size") or 0)
        return {
            "ok": True,
            "upload_id": str(meta.get("upload_id") or ""),
            "filename": str(meta.get("filename") or ""),
            "kind": str(meta.get("kind") or ""),
            "size": declared,
            "offset": offset,
            "completed": offset == declared,
            "expires_at": self._expires(meta),
        }

    def get_upload(self, upload_id: str, *, touch: bool = True) -> dict[str, Any]:
        with self._guard:
            now = self._now()
            folder, meta_path, meta = self._load_upload(upload_id, now)
            payload = folder / "payload.part"
            try:
                offset = payload.stat().st_size
            except FileNotFoundError as exc:
                raise TransferNotFound("上传文件不存在，请重新开始") from exc
            declared = int(meta.get("declared_size") or 0)
            if offset > declared:
                raise TransferConflict("上传文件大小和声明不一致，请重新开始", offset=offset)
            if touch:
                self._touch(meta_path, meta, now)
            return self._public_upload(meta, offset)

    def append_upload(self, upload_id: str, offset: int, data: bytes) -> dict[str, Any]:
        if isinstance(offset, bool):
            raise TransferError("上传位置无效")
        try:
            offset = int(offset)
        except (TypeError, ValueError) as exc:
            raise TransferError("上传位置无效") from exc
        if offset < 0:
            raise TransferError("上传位置无效")
        if len(data) > MAX_UPLOAD_CHUNK_BYTES:
            raise TransferTooLarge("单次上传块太大，请减少分块大小")
        now = self._now()
        folder, meta_path, meta = self._load_upload(upload_id, now)
        payload = folder / "payload.part"
        try:
            current = payload.stat().st_size
        except FileNotFoundError as exc:
            raise TransferNotFound("上传文件不存在，请重新开始") from exc
        declared = int(meta.get("declared_size") or 0)
        if current > declared:
            raise TransferConflict("上传文件大小和声明不一致，请重新开始", offset=current)
        if offset > current:
            raise TransferConflict("上传位置对不上，请从已上传的位置继续", offset=current)
        remaining = len(data)
        if offset < current:
            # 同一块在弱网下可能重发，也可能是上一块写到一半断线。
            # 只接受和服务器已有字节一致的重叠前缀，避免重复写入。
            overlap = min(current - offset, remaining)
            try:
                with payload.open("rb") as stream:
                    stream.seek(offset)
                    existing = stream.read(overlap)
            except OSError as exc:
                raise TransferError("读取已上传内容失败，请稍后重试") from exc
            if existing != data[:overlap]:
                raise TransferConflict("这段内容和服务器已收到的内容不一致，请从记录的位置继续", offset=current)
            if overlap == remaining:
                self._touch(meta_path, meta, now)
                return self._public_upload(meta, current)
            data = data[overlap:]
            offset = current
            remaining = len(data)
        if current + remaining > declared:
            raise TransferTooLarge("上传内容超过声明的文件大小", offset=current)
        if remaining:
            self._check_space(remaining)
            try:
                with payload.open("ab") as stream:
                    stream.write(data)
                    stream.flush()
            except OSError as exc:
                raise TransferError("上传内容写不进去，请稍后重试") from exc
            current += remaining
        self._touch(meta_path, meta, now)
        return self._public_upload(meta, current)

    def resolve_upload(self, upload_id: str) -> tuple[dict[str, Any], Path]:
        """导入前取到已传完的原始文件；未传完返回 409，让前端继续上传。"""
        info = self.get_upload(upload_id, touch=True)
        if not info["completed"]:
            raise TransferConflict("文件还没传完，请继续上传", offset=int(info["offset"]))
        folder = self._upload_dir(upload_id)
        path = folder / "payload.part"
        if not path.is_file():
            raise TransferNotFound("上传文件不存在，请重新开始")
        meta = self._read_meta(folder / "meta.json")
        return meta, path

    def delete_upload(self, upload_id: str) -> bool:
        key = _valid_id(upload_id)
        lock = self._upload_locks.get(key)
        if lock is not None and lock.locked():
            raise TransferConflict("文件正在上传，稍后再取消")
        folder = self.uploads_dir / key
        if not folder.is_dir():
            self._upload_locks.pop(key, None)
            raise TransferNotFound("上传记录不存在或已过期")
        shutil.rmtree(folder)
        self._upload_locks.pop(key, None)
        return True

    # -- 导出任务 ---------------------------------------------------------

    def _export_dir(self, export_id: str) -> Path:
        return self.exports_dir / _valid_id(export_id)

    def create_export(self, kind: str, filename: str) -> dict[str, Any]:
        if kind not in _EXPORT_KINDS:
            raise TransferError("不支持的导出类型")
        self._check_space(0)
        export_id = uuid4().hex
        folder = self.exports_dir / export_id
        folder.mkdir(parents=False, exist_ok=False)
        now = self._now()
        meta = {
            "export_id": export_id,
            "kind": kind,
            "status": "running",
            "filename": _safe_filename(filename),
            "size": 0,
            "error": "",
            "created_at": now,
            "updated_at": now,
        }
        try:
            _write_json(folder / "meta.json", meta)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return self._public_export(meta)

    def _public_export(self, meta: dict[str, Any]) -> dict[str, Any]:
        export_id = str(meta.get("export_id") or "")
        status = str(meta.get("status") or "failed")
        return {
            "ok": status not in ("failed", "cancelled"),
            "export_id": export_id,
            "kind": str(meta.get("kind") or ""),
            "status": status,
            "filename": str(meta.get("filename") or ""),
            "size": int(meta.get("size") or 0),
            "error": str(meta.get("error") or ""),
            "expires_at": self._expires(meta),
            "download_url": f"/transfers/exports/{export_id}/file" if status == "ready" else "",
        }

    def get_export(self, export_id: str, *, touch: bool = True) -> dict[str, Any]:
        with self._guard:
            now = self._now()
            folder = self._export_dir(export_id)
            meta_path = folder / "meta.json"
            meta = self._read_meta(meta_path)
            self._check_expired(meta, now)
            if touch:
                self._touch(meta_path, meta, now)
            return self._public_export(meta)

    def export_archive(self, export_id: str) -> Path:
        folder = self._export_dir(export_id)
        return folder / "archive.zip"

    def finish_export(
        self, export_id: str, *, status: str, size: int = 0, error: str = ""
    ) -> dict[str, Any] | None:
        """打包线程结束时收尾；期间被用户取消的任务直接删掉目录。"""
        with self._guard:
            now = self._now()
            folder = self._export_dir(export_id)
            meta_path = folder / "meta.json"
            try:
                meta = self._read_meta(meta_path)
            except TransferError:
                return None
            if meta.get("status") == "cancelled":
                shutil.rmtree(folder, ignore_errors=True)
                return None
            meta.update({
                "status": "ready" if status == "ready" else "failed",
                "size": max(0, int(size)),
                "error": str(error or ""),
                "updated_at": now,
            })
            try:
                _write_json(meta_path, meta)
            except OSError:
                # 写状态失败时保留归档和原记录，交给过期清理，不能误删导出文件。
                return None
            return self._public_export(meta)

    def is_export_cancelled(self, export_id: str) -> bool:
        try:
            folder = self._export_dir(export_id)
            meta = self._read_meta(folder / "meta.json")
        except TransferError:
            return True
        return meta.get("status") == "cancelled"

    def cancel_export(self, export_id: str) -> dict[str, Any]:
        key = _valid_id(export_id)
        folder = self.exports_dir / key
        meta_path = folder / "meta.json"
        with self._guard:
            meta = self._read_meta(meta_path)
            status = str(meta.get("status") or "")
            if status in ("running", "cancelled"):
                meta["status"] = "cancelled"
                meta["updated_at"] = self._now()
                _write_json(meta_path, meta)
                return {"ok": True, "export_id": key, "status": "cancelled"}
            if self._downloads.get(key, 0) > 0:
                raise TransferConflict("导出文件正在下载，稍后再删除")
            shutil.rmtree(folder)
            return {"ok": True, "export_id": key, "status": "deleted"}

    def begin_export_work(self, export_id: str) -> None:
        with self._guard:
            self._active_exports.add(_valid_id(export_id))

    def end_export_work(self, export_id: str) -> None:
        with self._guard:
            self._active_exports.discard(str(export_id or "").strip().lower())

    def prepare_download(self, export_id: str) -> tuple[dict[str, Any], Path]:
        """校验可下载并登记占用，防止下载开始时正好被清理。"""
        with self._guard:
            info = self.get_export(export_id, touch=True)
            if info["status"] != "ready":
                raise TransferConflict("导出还没有完成")
            path = self.export_archive(export_id)
            if not path.is_file():
                raise TransferNotFound("导出文件不存在或已过期")
            key = _valid_id(export_id)
            self._downloads[key] = self._downloads.get(key, 0) + 1
            return info, path

    def end_download(self, export_id: str) -> None:
        key = str(export_id or "").strip().lower()
        with self._guard:
            count = self._downloads.get(key, 0)
            if count <= 1:
                self._downloads.pop(key, None)
            else:
                self._downloads[key] = count - 1

    # -- 清理 -------------------------------------------------------------

    def has_entries(self) -> bool:
        try:
            return any(self.uploads_dir.iterdir()) or any(self.exports_dir.iterdir())
        except OSError:
            return False

    def cleanup_expired(self, now: float | None = None) -> dict[str, int]:
        """只删除 data/transfers 下已过期的上传会话和导出目录。"""
        current = self._now() if now is None else float(now)
        removed_uploads = removed_exports = errors = 0
        with self._guard:
            for folder in self.uploads_dir.iterdir():
                if not folder.is_dir() or not _ID_RE.fullmatch(folder.name):
                    continue
                lock = self._upload_locks.get(folder.name)
                if lock is not None and lock.locked():
                    continue
                try:
                    meta = self._read_meta(folder / "meta.json")
                    if current < float(meta.get("updated_at") or 0) + self.ttl_seconds:
                        continue
                    shutil.rmtree(folder)
                    removed_uploads += 1
                    if lock is not None and not lock.locked():
                        self._upload_locks.pop(folder.name, None)
                except TransferError:
                    # 没有元数据的目录不猜内容，按目录修改时间过期回收。
                    try:
                        if current < folder.stat().st_mtime + self.ttl_seconds:
                            continue
                        shutil.rmtree(folder)
                        removed_uploads += 1
                    except OSError:
                        errors += 1
                except OSError:
                    errors += 1
        with self._guard:
            for folder in self.exports_dir.iterdir():
                if not folder.is_dir() or not _ID_RE.fullmatch(folder.name):
                    continue
                if self._downloads.get(folder.name, 0) > 0 or folder.name in self._active_exports:
                    continue
                try:
                    meta = self._read_meta(folder / "meta.json")
                    if current < float(meta.get("updated_at") or 0) + self.ttl_seconds:
                        continue
                    shutil.rmtree(folder)
                    removed_exports += 1
                except TransferError:
                    try:
                        if current < folder.stat().st_mtime + self.ttl_seconds:
                            continue
                        shutil.rmtree(folder)
                        removed_exports += 1
                    except OSError:
                        errors += 1
                except OSError:
                    errors += 1
        return {"uploads": removed_uploads, "exports": removed_exports, "errors": errors}
