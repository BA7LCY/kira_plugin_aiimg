"""生成媒体的图库文件与元数据存储。

数据保存在插件数据目录；SQLite 只存元数据，原始媒体以文件放在 gallery 下。
收藏项不参与保留时长和容量清理。每会话最多保留 16 个最近图片路径的内存
记录，便于改图或自拍引用；需要跨重启查询时另从数据库读取最新图片。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Callable

from .async_io import run_in_thread_uncancellable as _run_in_thread_uncancellable
from .gallery_query import build_gallery_where
from .image_format import (
    content_digest,
    guess_image_mime_and_ext,
    preview_jpeg,
    thumbnail_webp,
)
from .logbook import get_logger
# 旧名字保留：外部代码与 tests/test_core_cleanup.py 都按 _escape_like 引用这个别名，别当未用导入删掉。
from .query_utils import escape_like as _escape_like  # noqa: F401

logger = get_logger("gallery")

# 预览或缩略图编码方案变化时提升此标记；它参与浏览器 URL 的缓存版本，
# 避免插件升级后持续使用旧的衍生图。
_DERIVATIVE_CACHE_SCHEME = "2"

# 只有「文件本身不是数据库」或「库结构已损坏」这两种报错才允许隔离重建。
# 正忙、被锁、权限不足、磁盘 I/O 失败、约束冲突、编程错误都可能是暂时或外部
# 原因，隔离重建会把还能用的库搬走，所以一律保留原库并向上报错。
_CORRUPT_PRIMARY_CODES = frozenset({11, 26})  # SQLITE_CORRUPT、SQLITE_NOTADB
_CORRUPT_HINTS = (
    "file is not a database",
    "file is encrypted or is not a database",
    "database disk image is malformed",
    "malformed database schema",
)


def _looks_like_corruption(error: BaseException) -> bool:
    """判断数据库报错是否属于「库本身损坏」，用于决定能否隔离重建。

    Python 3.11 起 SQLite 错误带 sqlite_errorcode，按其主错误码判定最可靠；
    更早版本没有错误码，只能匹配报错文案，匹配不上就保守地当作环境问题。
    """
    code = getattr(error, "sqlite_errorcode", None)
    if isinstance(code, int):
        primary = code & 0xFF
        if primary:
            return primary in _CORRUPT_PRIMARY_CODES
    text = str(error or "").lower()
    return any(hint in text for hint in _CORRUPT_HINTS)


class ImageStore:
    """管理图库文件、SQLite 元数据、保留规则和最近图片内存记录。"""

    def __init__(self, data_dir: Path, config: dict):
        """初始化图库目录、数据库连接、编码参数与每会话最近图片记录。"""
        self.data_dir = Path(data_dir)
        self.gallery_dir = self.data_dir / "gallery"
        self.gallery_dir.mkdir(parents=True, exist_ok=True)
        self.thumb_dir = self.data_dir / "thumbs"
        self.thumb_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir = self.data_dir / "previews"
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self._config = config or {}
        params = self._encoding_params()
        self._thumb_format = params["thumb_format"]
        self._preview_format = params["preview_format"]
        self._lock = threading.Lock()
        try:
            self._db = self._open_db()
        except sqlite3.DatabaseError as exc:
            # 只隔离真正损坏的库；正忙、被锁、权限、I/O 等环境失败保源上报。
            if not _looks_like_corruption(exc):
                raise
            self._db = self._recover_db(exc)
        self.prune_orphan_derivatives()
        self._last_images: dict[str, list[str]] = {}

    def _open_db(self) -> sqlite3.Connection:
        """打开图库数据库，并创建缺失的媒体表和索引。"""
        db = sqlite3.connect(
            self.data_dir / "gallery.sqlite3",
            check_same_thread=False,
        )
        try:
            db.row_factory = sqlite3.Row
            # WAL 下读不挡写：后台任务写库时，画廊列表照样能查。
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("PRAGMA foreign_keys=ON")
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS images (
                    id TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'image',
                    created_at REAL NOT NULL,
                    favorite INTEGER NOT NULL DEFAULT 0,
                    archived INTEGER NOT NULL DEFAULT 0,
                    provider TEXT NOT NULL DEFAULT '',
                    model TEXT NOT NULL DEFAULT '',
                    size TEXT NOT NULL DEFAULT '',
                    sid TEXT NOT NULL DEFAULT '',
                    task_id TEXT NOT NULL DEFAULT '',
                    prompt TEXT NOT NULL DEFAULT '',
                    bytes INTEGER NOT NULL DEFAULT 0,
                    digest TEXT NOT NULL DEFAULT ''
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS image_batch_links (
                    image_id TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    linked_at REAL NOT NULL,
                    PRIMARY KEY (image_id, batch_id),
                    FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE
                )
                """
            )
            for statement in (
                "CREATE INDEX IF NOT EXISTS idx_images_created_at ON images(created_at)",
                "CREATE INDEX IF NOT EXISTS idx_images_favorite ON images(favorite)",
                "CREATE INDEX IF NOT EXISTS idx_images_kind ON images(kind)",
                "CREATE INDEX IF NOT EXISTS idx_images_archived ON images(archived, created_at)",
                "CREATE INDEX IF NOT EXISTS idx_images_digest ON images(digest)",
                "CREATE INDEX IF NOT EXISTS idx_images_path ON images(path, sid)",
                "CREATE INDEX IF NOT EXISTS idx_images_model ON images(model)",
                "CREATE INDEX IF NOT EXISTS idx_image_batch_links_batch ON image_batch_links(batch_id, image_id)",
            ):
                db.execute(statement)
            db.commit()
        except sqlite3.DatabaseError:
            db.close()
            raise
        return db

    def _recover_db(self, error: sqlite3.DatabaseError) -> sqlite3.Connection:
        """按现有恢复流程尝试隔离不可读数据库及旁文件，再打开新元数据库。"""
        stamp = int(time.time())
        # 备份名带秒级时间戳和随机片段：同一秒内重复恢复也不会互相覆盖旧备份。
        tag = f"{stamp}-{uuid.uuid4().hex[:8]}"
        for suffix in ("", "-wal", "-shm"):
            source = self.data_dir / f"gallery.sqlite3{suffix}"
            if not source.exists():
                continue
            try:
                source.replace(self.data_dir / f".gallery.sqlite3{suffix}.bad-{tag}")
            except OSError:
                # 备份失败就保留原文件并向上报错，绝不偷偷删掉可能还有用的数据库。
                raise
        logger.warning(
            "[aiimg] 画廊数据库损坏（%s），已备份为 .gallery.sqlite3.bad-%s 并重建：旧图仍留在 gallery 目录，画廊记录需要重新扫描",
            error,
            tag,
        )
        return self._open_db()

    # -- 持久化与图库操作 -----------------------------------------------------

    def update_config(self, config: dict) -> bool:
        """替换配置并刷新编码格式，返回编码参数是否发生变化。"""
        before = self._encoding_params()
        self._config = config or {}
        params = self._encoding_params()
        self._thumb_format = params["thumb_format"]
        self._preview_format = params["preview_format"]
        return before != params

    def encoding_version(self) -> str:
        """返回当前衍生图方案和编码参数的稳定缓存版本标记。"""
        payload = {"scheme": _DERIVATIVE_CACHE_SCHEME, **self._encoding_params()}
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

    def clear_derivatives(self) -> int:
        """清除缩略图与预览目录内的文件并返回数量，不修改原图。"""
        removed = 0
        for folder in (self.thumb_dir, self.preview_dir):
            try:
                entries = list(folder.iterdir())
            except OSError:
                continue
            for path in entries:
                if not path.is_file():
                    continue
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    def prune_orphan_derivatives(self) -> int:
        """清理不再对应有效图库 ID 和当前格式的衍生文件，并返回数量。"""
        rows = self._execute("SELECT id FROM images").fetchall()
        valid = set()
        for row in rows:
            image_id = str(row["id"])
            valid.update(
                {
                    self.thumb_path(image_id).name,
                    self.preview_path(image_id).name,
                    self.gif_preview_path(image_id).name,
                    self.gif_webp_preview_path(image_id).name,
                }
            )
        removed = 0
        for folder in (self.thumb_dir, self.preview_dir):
            try:
                entries = list(folder.iterdir())
            except OSError:
                continue
            for path in entries:
                if path.is_file() and path.name not in valid:
                    try:
                        path.unlink()
                        removed += 1
                    except OSError:
                        pass
        return removed

    def _execute(
        self, sql: str, params: tuple = (), *,
        batch_link: tuple[str, str] | None = None,
    ) -> sqlite3.Cursor:
        """保留单 SQL 接缝，可在同一事务内附加新媒体的首次批次关联。"""
        with self._lock:
            try:
                cursor = self._db.execute(sql, params)
                if batch_link is not None:
                    image_id, batch_id = batch_link
                    self._db.execute(
                        "INSERT OR IGNORE INTO image_batch_links "
                        "(image_id, batch_id, linked_at) VALUES (?, ?, ?)",
                        (image_id, batch_id, time.time()),
                    )
                self._db.commit()
                return cursor
            except BaseException:
                # 关联失败也撤销尚未交接所有权的媒体行；关闭等环境错误保原异常。
                try:
                    self._db.rollback()
                except sqlite3.Error:
                    pass
                raise

    async def save_image(
        self,
        data: bytes,
        *,
        provider_id: str,
        model: str,
        size: str,
        sid: str,
        task_id: str,
        kind: str = "image",
        prompt: str = "",
        dedupe: bool = False,
        batch_id: str = "",
    ) -> Path:
        """原样保存图片字节、登记元数据，并返回图库路径。

        dedupe 开启时按摘要与准确会话查已有记录；命中只补幂等批次关联，
        不改旧元数据。新媒体与首次关联同事务提交，再执行保留清理。
        """
        # 原样写入：不做 EXIF 旋转、转码或重压缩，发送的就是服务商给的字节。
        batch = str(batch_id or "")
        digest = content_digest(data)
        if dedupe:
            existing = self.find_by_digest(digest, sid=sid, scoped=True)
            if existing is not None:
                if batch:
                    self._execute(
                        "INSERT OR IGNORE INTO image_batch_links "
                        "(image_id, batch_id, linked_at) VALUES (?, ?, ?)",
                        (existing["id"], batch, time.time()),
                    )
                logger.info(
                    "[aiimg] 画廊已有同一张图 %s，复用不重复入库（任务 %s）",
                    existing["id"], task_id or "-",
                )
                self._remember(sid, str(existing["path"]))
                return Path(str(existing["path"]))
        mime, ext = guess_image_mime_and_ext(data)
        image_id = uuid.uuid4().hex[:16]
        created = time.time()
        filename = f"{int(created)}_{image_id}.{ext}"
        path = self.gallery_dir / filename
        try:
            # 写文件与衍生图都必须等线程真正结束：取消时先收尾再抛，避免孤儿文件。
            await _run_in_thread_uncancellable(path.write_bytes, data)
            if kind == "image":
                await _run_in_thread_uncancellable(
                    self.write_derivatives, image_id, data
                )
            self._execute(
                """
                INSERT INTO images
                    (id, path, kind, created_at, favorite, archived,
                     provider, model, size, sid, task_id, prompt, bytes, digest)
                VALUES (?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    image_id,
                    str(path),
                    kind,
                    created,
                    provider_id,
                    model,
                    size,
                    sid,
                    task_id,
                    str(prompt or "")[:2000],
                    len(data),
                    digest,
                ),
                **({"batch_link": (image_id, batch)} if batch else {}),
            )
        except asyncio.CancelledError:
            # 取消时线程已经收尾：登记尚未发生，本次产物没有任何记录引用，
            # 清掉自己写的文件；已经登记成功则一律保留（F3 所有权语义）。
            self._discard_saved(path, image_id)
            raise
        except Exception:
            # 保存或登记发生普通异常时，清理本次未完成文件及衍生图。
            self._discard_saved(path, image_id)
            raise
        await self.cleanup()
        self._remember(sid, str(path))
        logger.info(
            "[aiimg] 画廊入库 %s：%s %s，%dB，任务 %s",
            filename, provider_id or "-", size or "-", len(data), task_id or "-",
        )
        return path

    async def register_video(
        self, path: Path, *, provider_id: str, model: str, size: str,
        sid: str, task_id: str, prompt: str = "",
        on_registered: Callable[[], None] | None = None,
        batch_id: str = "",
    ) -> Path:
        """登记图库目录内已有视频，在首次可取消等待前完成所有权交接。

        媒体与首次批次关联提交后同步调用 on_registered，然后才 await 清理。
        回调或清理发生异常时，本方法不撤销已经完成的数据库登记。
        """
        batch = str(batch_id or "")
        path = Path(path).resolve()
        if path.parent != self.gallery_dir.resolve() or not path.is_file():
            raise ValueError("视频文件不在画廊目录中")
        image_id = uuid.uuid4().hex[:16]
        self._execute(
            "INSERT INTO images "
            "(id, path, kind, created_at, provider, model, size, sid, task_id, prompt, bytes) "
            "VALUES (?, ?, 'video', ?, ?, ?, ?, ?, ?, ?, ?)",
            (image_id, str(path), time.time(), provider_id, model, size, sid,
             task_id, str(prompt or "")[:2000], path.stat().st_size),
            **({"batch_link": (image_id, batch)} if batch else {}),
        )
        if on_registered is not None:
            on_registered()
        await self.cleanup()
        return path

    def get(self, image_id: str) -> dict | None:
        """按媒体 ID 读取元数据；没有记录时返回 None。"""
        row = self._execute(
            "SELECT * FROM images WHERE id = ?", (image_id,)
        ).fetchone()
        return self._row_to_dict(row) if row else None

    def find_by_path(self, path: str | Path, *, sid: str = "") -> dict | None:
        """按解析后的完整路径查最新非视频记录，可限定会话，不读取图片字节。"""
        if not str(path or "").strip():
            return None
        where = "path = ? AND kind != 'video'"
        params: tuple = (str(Path(path).expanduser().resolve()),)
        if sid:
            where += " AND sid = ?"
            params += (str(sid),)
        row = self._execute(
            f"SELECT * FROM images WHERE {where} "
            "ORDER BY created_at DESC, rowid DESC LIMIT 1",
            params,
        ).fetchone()
        return self._row_to_dict(row) if row else None

    def find_by_digest(
        self, digest: str, *, sid: str = "", scoped: bool = False
    ) -> dict | None:
        """按摘要查非视频记录；scoped 可准确限定空会话，全局查询行为保持不变。"""
        text = str(digest or "").strip()
        if not text:
            return None
        where = "digest = ? AND kind != 'video'"
        params: tuple = (text,)
        if sid or scoped:
            where += " AND sid = ?"
            params += (str(sid),)
        order = "DESC" if sid or scoped else "ASC"
        row = self._execute(
            f"SELECT * FROM images WHERE {where} "
            f"ORDER BY created_at {order}, rowid {order} LIMIT 1",
            params,
        ).fetchone()
        return self._row_to_dict(row) if row else None

    def link_gallery_batch(
        self, batch_id: str, *, sid: str,
        task_ids: Sequence[str] = (), paths: Sequence[str | Path] = (),
    ) -> int:
        """按调用方给定的准确任务或路径证据补关联，返回新关联数。

        父与严格数字子项由调用方验证；本方法不读 TaskStore、不猜前缀。
        SID 始终等值，包括空 SID；排除 frame 和 -frame 结尾的旧输入记录。
        分块处理所有证据，只增关联，不改原图库元数据或文件。
        """
        batch = str(batch_id or "")
        if not batch:
            return 0
        added = 0
        linked_at = time.time()
        with self._lock:
            try:
                for field, evidence in (("task_id", task_ids), ("path", paths)):
                    for values in _gallery_evidence_chunks(
                        evidence, resolve_paths=field == "path",
                    ):
                        marks = ",".join("?" for _ in values)
                        cursor = self._db.execute(
                            "INSERT OR IGNORE INTO image_batch_links "
                            "(image_id, batch_id, linked_at) "
                            "SELECT id, ?, ? FROM images WHERE sid = ? "
                            "AND kind != 'frame' AND substr(task_id, -6) != '-frame' "
                            f"AND {field} IN ({marks})",
                            (batch, linked_at, str(sid), *values),
                        )
                        added += cursor.rowcount
                self._db.commit()
            except BaseException:
                try:
                    self._db.rollback()
                except sqlite3.Error:
                    pass
                raise
        return added

    def gallery_filter_options(self) -> dict[str, list[str]]:
        """返回全库非归档媒体的真实模型与批次原值，不读取当前配置。"""
        with self._lock:
            models = self._db.execute(
                "SELECT DISTINCT model FROM images "
                "WHERE archived = 0 AND model != '' ORDER BY model"
            ).fetchall()
            batches = self._db.execute(
                "SELECT DISTINCT batch_link.batch_id FROM image_batch_links AS batch_link "
                "JOIN images ON images.id = batch_link.image_id "
                "WHERE images.archived = 0 ORDER BY batch_link.batch_id"
            ).fetchall()
        return {
            "models": [str(row[0]) for row in models],
            "batches": [str(row[0]) for row in batches],
        }

    def iter_gallery(
        self, *, query: str = "", kind: str = "", favorite: bool | None = None,
        sort: str = "new", include_archived: bool = False,
        since: float | None = None, before: float | None = None,
        batch_id: str = "", model: str = "", batch_size: int = 256,
    ) -> Iterator[dict]:
        """用独立只读连接分批枚举稳定快照，保留旧字段并附 batch_ids。

        batch_size 只控制每次读取量，没有总条数或分页偏移。调用方提前停止时
        必须关闭迭代器；导出封装会负责关闭，外层仍须排空 worker 后再关闭 Store。
        """
        size = int(batch_size)
        if size <= 0:
            raise ValueError("图库读取批量必须大于零")
        # 关联查询的绑定变量量控制在旧 SQLite 默认限额内，不截断总结果。
        size = min(size, 500)
        where, args = build_gallery_where(
            include_archived=include_archived, query=query, kind=kind,
            favorite=favorite, since=since, before=before,
            batch_id=batch_id, model=model,
        )
        order = "created_at ASC, rowid ASC" if str(sort).lower() == "old" else (
            "created_at DESC, rowid DESC"
        )
        with self._lock:
            # 拒绝从已关闭的服务启动新读取；真正导出仍使用自己的连接。
            self._db.execute("SELECT 1")
        uri = (self.data_dir / "gallery.sqlite3").resolve().as_uri() + "?mode=ro"
        db = sqlite3.connect(uri, uri=True)
        cursor = None
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            cursor = db.execute(f"SELECT * FROM images{where} ORDER BY {order}", args)
            while True:
                rows = cursor.fetchmany(size)
                if not rows:
                    break
                ids = [str(row["id"]) for row in rows]
                links: dict[str, list[str]] = {image_id: [] for image_id in ids}
                marks = ",".join("?" for _ in ids)
                link_cursor = db.execute(
                    "SELECT image_id, batch_id FROM image_batch_links "
                    f"WHERE image_id IN ({marks}) ORDER BY image_id, batch_id", ids,
                )
                try:
                    while True:
                        linked_rows = link_cursor.fetchmany(size)
                        if not linked_rows:
                            break
                        for image_id, linked_batch in linked_rows:
                            links[str(image_id)].append(str(linked_batch))
                finally:
                    link_cursor.close()
                for row in rows:
                    record = dict(row)
                    record["batch_ids"] = links[str(row["id"])]
                    yield record
        finally:
            try:
                if cursor is not None:
                    cursor.close()
            finally:
                db.close()

    def list_gallery(
        self,
        *,
        include_archived: bool = False,
        offset: int = 0,
        limit: int = 0,
    ) -> list[dict]:
        """按新到旧列出媒体，默认排除归档项；limit 为正时启用分页。"""
        where = "" if include_archived else " WHERE archived = 0"
        sql = f"SELECT * FROM images{where} ORDER BY created_at DESC"
        params: tuple = ()
        if limit > 0:
            sql += " LIMIT ? OFFSET ?"
            params = (int(limit), max(0, int(offset)))
        rows = self._execute(sql, params).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def search_gallery(
        self,
        *,
        offset: int = 0,
        limit: int = 0,
        query: str = "",
        kind: str = "",
        favorite: bool | None = None,
        sort: str = "new",
        include_archived: bool = False,
        since: float | None = None,
        before: float | None = None,
        batch_id: str = "",
        model: str = "",
    ) -> tuple[list[dict], int]:
        """返回筛选后的图库分页及匹配总数。

        query 使用 LIKE 匹配提示词，但会转义通配符，让输入的 % 和 _ 按
        普通字符匹配，而不是扩大搜索范围。
        """
        extra: dict[str, Any] = {}
        if since is not None:
            extra["since"] = since
        if before is not None:
            extra["before"] = before
        if batch_id:
            extra["batch_id"] = batch_id
        if model:
            extra["model"] = model
        where, args = self._search_clauses(
            include_archived=include_archived,
            query=query,
            kind=kind,
            favorite=favorite,
            **extra,
        )
        order = "created_at ASC, rowid ASC" if str(sort).lower() == "old" else (
            "created_at DESC, rowid DESC"
        )
        sql = f"SELECT * FROM images{where} ORDER BY {order}"
        page_args = list(args)
        if limit > 0:
            sql += " LIMIT ? OFFSET ?"
            page_args += [int(limit), max(0, int(offset))]
        rows = self._execute(sql, tuple(page_args)).fetchall()
        counted = self._execute(
            f"SELECT COUNT(*) AS n FROM images{where}", tuple(args)
        ).fetchone()
        total = int(counted["n"]) if counted else 0
        return [self._row_to_dict(row) for row in rows], total

    def search_gallery_with_batches(
        self,
        *,
        offset: int = 0,
        limit: int = 0,
        query: str = "",
        kind: str = "",
        favorite: bool | None = None,
        sort: str = "new",
        include_archived: bool = False,
        since: float | None = None,
        before: float | None = None,
        batch_id: str = "",
        model: str = "",
    ) -> tuple[list[dict], int]:
        """增强只读投影；旧搜索仍保持原来的 14 字段契约。"""
        extra: dict[str, Any] = {}
        if since is not None:
            extra["since"] = since
        if before is not None:
            extra["before"] = before
        if batch_id:
            extra["batch_id"] = batch_id
        if model:
            extra["model"] = model
        # 纯条件和旧搜索的排序、分页转换原样保留。
        where, args = self._search_clauses(
            include_archived=include_archived,
            query=query,
            kind=kind,
            favorite=favorite,
            **extra,
        )
        order = "created_at ASC, rowid ASC" if str(sort).lower() == "old" else (
            "created_at DESC, rowid DESC"
        )
        sql = f"SELECT * FROM images{where} ORDER BY {order}"
        page_args = list(args)
        if limit > 0:
            sql += " LIMIT ? OFFSET ?"
            page_args += [int(limit), max(0, int(offset))]
        # 同锁直查，不调用会再次获取非重入锁的旧执行入口。
        with self._lock:
            rows = self._db.execute(sql, tuple(page_args)).fetchall()
            counted = self._db.execute(
                f"SELECT COUNT(*) AS n FROM images{where}", tuple(args)
            ).fetchone()
            links: dict[str, list[str]] = {str(row["id"]): [] for row in rows}
            # 只查本页 ID，绑定变量与关联游标读取均按 500 分批。
            for start in range(0, len(rows), 500):
                ids = [str(row["id"]) for row in rows[start:start + 500]]
                marks = ",".join("?" for _ in ids)
                link_cursor = self._db.execute(
                    "SELECT image_id, batch_id FROM image_batch_links "
                    f"WHERE image_id IN ({marks}) ORDER BY image_id, batch_id", ids,
                )
                try:
                    while True:
                        linked_rows = link_cursor.fetchmany(500)
                        if not linked_rows:
                            break
                        for image_id, linked_batch in linked_rows:
                            links[str(image_id)].append(str(linked_batch))
                finally:
                    link_cursor.close()
            records = []
            for row in rows:
                record = self._row_to_dict(row)
                record["batch_ids"] = links[str(row["id"])]
                records.append(record)
            total = int(counted["n"]) if counted else 0
        return records, total

    def _search_clauses(
        self,
        *,
        include_archived: bool,
        query: str,
        kind: str,
        favorite: bool | None,
        since: float | None = None,
        before: float | None = None,
        batch_id: str = "",
        model: str = "",
    ) -> tuple[str, list]:
        """分页和总数与全量迭代共用条件，保留旧调用参数与提示词字面语义。"""
        return build_gallery_where(
            include_archived=include_archived, query=query, kind=kind,
            favorite=favorite, since=since, before=before,
            batch_id=batch_id, model=model,
        )

    def detail(self, image_id: str) -> dict | None:
        """返回单条媒体完整元数据；可读取时以磁盘大小补充字节数和文件状态。"""
        record = self.get(image_id)
        if record is None:
            return None
        path = Path(str(record.get("path") or ""))
        try:
            size = int(path.stat().st_size)
        except OSError:
            size = int(record.get("bytes") or 0)
        record["bytes"] = size
        record["filename"] = path.name
        record["exists"] = path.is_file()
        return record

    def delete_many(self, ids: list[str]) -> dict:
        """事务删除多条非收藏记录并清理文件；跳过查到的收藏项，返回两类数量。"""
        wanted = _clean_ids(ids)
        if not wanted:
            return {"deleted": 0, "skipped": 0}
        marks = ",".join("?" for _ in wanted)
        with self._lock:
            rows = self._db.execute(
                f"SELECT id, path, favorite FROM images WHERE id IN ({marks})",
                wanted,
            ).fetchall()
            removable = [row for row in rows if not row["favorite"]]
            if removable:
                doomed = [row["id"] for row in removable]
                spots = ",".join("?" for _ in doomed)
                self._db.execute(
                    f"DELETE FROM images WHERE id IN ({spots})", doomed
                )
            self._db.commit()
        for row in removable:
            self._remove_files(row["id"], row["path"])
        return {"deleted": len(removable), "skipped": len(rows) - len(removable)}

    def favorite_many(self, ids: list[str], favorite: bool) -> int:
        """批量设置收藏标记，并返回匹配的数据库行数。"""
        wanted = _clean_ids(ids)
        if not wanted:
            return 0
        marks = ",".join("?" for _ in wanted)
        cursor = self._execute(
            f"UPDATE images SET favorite = ? WHERE id IN ({marks})",
            (1 if favorite else 0, *wanted),
        )
        return cursor.rowcount

    def _discard_saved(self, path: Path, image_id: str) -> None:
        """尽力移除未完成保存的原文件及衍生图，不操作数据库行。"""
        leftovers = [
            path,
            self.thumb_path(image_id),
            self.preview_path(image_id),
            self.gif_preview_path(image_id),
            self.gif_webp_preview_path(image_id),
        ]
        for leftover in leftovers:
            try:
                leftover.unlink()
            except OSError:
                pass

    def thumb_path(self, image_id: str) -> Path:
        """净化媒体 ID，并按当前缩略图格式生成缓存路径。"""
        safe = "".join(ch for ch in str(image_id) if ch.isalnum() or ch in "-_")
        fmt = str(self._thumb_format or "webp").lower()
        suffix = ".jpeg" if fmt == "jpeg" else ".webp"
        return self.thumb_dir / f"{safe or 'image'}{suffix}"

    def preview_path(self, image_id: str) -> Path:
        """净化媒体 ID，并按当前查看预览格式生成缓存路径。"""
        safe = "".join(ch for ch in str(image_id) if ch.isalnum() or ch in "-_")
        fmt = str(self._preview_format or "jpeg").lower()
        suffix = ".webp" if fmt == "webp" else ".jpg"
        return self.preview_dir / f"{safe or 'image'}{suffix}"

    def gif_preview_path(self, image_id: str) -> Path:
        """返回净化媒体 ID 对应的 GIF 动画预览路径。"""
        safe = "".join(ch for ch in str(image_id) if ch.isalnum() or ch in "-_")
        return self.preview_dir / f"{safe or 'image'}.gif"

    def gif_webp_preview_path(self, image_id: str) -> Path:
        """返回净化媒体 ID 对应的 GIF 转 WebP 动画预览路径。"""
        safe = "".join(ch for ch in str(image_id) if ch.isalnum() or ch in "-_")
        return self.preview_dir / f"{safe or 'image'}.gif.webp"

    def encoding_params(self) -> dict:
        """返回对外提供的图库衍生图编码参数。"""
        return self._encoding_params()

    def _encoding_params(self) -> dict:
        """从已存配置读取衍生图质量与格式，尺寸使用固定值。"""
        gallery = self._config.get("gallery", {})
        if not isinstance(gallery, dict):
            gallery = {}
        # 网格和弹窗需要可预测的预览尺寸，因此宽度固定，不作为用户配置。
        # 原始字节仍可通过原文件接口获取。
        return {
            "thumb_size": 480,
            "thumb_quality": int(gallery.get("thumb_quality") or 82),
            "thumb_format": str(gallery.get("thumb_format") or "webp"),
            "preview_size": 2048,
            "preview_quality": int(gallery.get("preview_quality") or 90),
            "preview_format": str(gallery.get("preview_format") or "jpeg"),
        }

    def write_derivatives(self, image_id: str, data: bytes) -> None:
        """尽力写入网格缩略图和查看预览；转码失败时跳过，不改原图。"""
        params = self._encoding_params()
        try:
            thumb = thumbnail_webp(
                data,
                size=params["thumb_size"],
                quality=params["thumb_quality"],
                fmt=params["thumb_format"],
            )
            if thumb is not data and thumb:
                self._atomic_write(self.thumb_path(image_id), thumb)
        except Exception as exc:
            # 缩略图失败不回滚原图，但不能一声不吭：图库里会一直缺图且查不到原因。
            logger.warning("[aiimg] 图库 %s 缩略图生成失败：%s", image_id, exc)
        try:
            preview = preview_jpeg(
                data,
                size=params["preview_size"],
                quality=params["preview_quality"],
                fmt=params["preview_format"],
            )
            if preview is not data and preview:
                self._atomic_write(self.preview_path(image_id), preview)
        except Exception as exc:
            logger.warning("[aiimg] 图库 %s 预览图生成失败：%s", image_id, exc)

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        """写同目录临时文件后替换目标，结束时清理本次临时文件。"""
        temp = path.with_name(f".{uuid.uuid4().hex}.tmp")
        try:
            temp.write_bytes(data)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    def stats(self) -> dict:
        """从元数据统计未归档媒体总数、收藏数和字节数，不扫描磁盘。"""
        row = self._execute(
            "SELECT COUNT(*) AS total, "
            "SUM(CASE WHEN favorite = 1 THEN 1 ELSE 0 END) AS favorites, "
            "COALESCE(SUM(bytes), 0) AS bytes "
            "FROM images WHERE archived = 0"
        ).fetchone()
        total = int(row["total"]) if row else 0
        favorites = int(row["favorites"]) if row and row["favorites"] is not None else 0
        total_bytes = int(row["bytes"]) if row and row["bytes"] is not None else 0
        return {"count": total, "favorites": favorites, "bytes": total_bytes}

    def set_favorite(self, image_id: str, favorite: bool) -> bool:
        """设置单条收藏标记，并返回该记录是否存在。"""
        cursor = self._execute(
            "UPDATE images SET favorite = ? WHERE id = ?",
            (1 if favorite else 0, image_id),
        )
        return cursor.rowcount > 0

    def _delete_row(self, image_id: str, path: str) -> None:
        """先删除一条元数据，再尽力移除关联文件。"""
        self._execute("DELETE FROM images WHERE id = ?", (image_id,))
        self._remove_files(image_id, path)

    def _delete_many(self, rows: list[tuple[str, str]]) -> None:
        """一次事务删除整批元数据，再清理关联文件。

        清理可能同时移除多条记录；批量提交避免逐行提交带来的重复同步开销。
        锁内复查收藏状态，只回收实际删除的非收藏行，防止并发收藏后被误清。
        """
        rows = [(str(image_id), str(path)) for image_id, path in rows]
        if not rows:
            return
        placeholders = ", ".join("?" for _ in rows)
        removable: list[tuple[str, str]] = []
        with self._lock:
            cursor = self._db.execute(
                f"SELECT id, path, favorite FROM images WHERE id IN ({placeholders})",
                tuple(image_id for image_id, _ in rows),
            )
            for image_id, path, favorite in cursor:
                if not favorite:
                    removable.append((image_id, path))
            if removable:
                del_placeholders = ", ".join("?" for _ in removable)
                self._db.execute(
                    f"DELETE FROM images WHERE id IN ({del_placeholders})",
                    tuple(image_id for image_id, _ in removable),
                )
                self._db.commit()
        for image_id, path in removable:
            self._remove_files(image_id, path)

    def _remove_files(self, image_id: str, path: str) -> None:
        """尽力移除原文件及各类衍生图，忽略 I/O 错误。"""
        for target in (
            path,
            self.thumb_path(image_id),
            self.preview_path(image_id),
            self.gif_preview_path(image_id),
            self.gif_webp_preview_path(image_id),
        ):
            try:
                os.remove(target)
            except OSError:
                pass

    def delete(self, image_id: str) -> bool:
        """删除存在的非收藏媒体；记录不存在或已收藏时返回 False。

        查询与删除放在同一把锁和同一事务里，避免两步之间收藏状态被
        并发修改而误删收藏项。
        """
        with self._lock:
            row = self._db.execute(
                "SELECT path, favorite FROM images WHERE id = ?", (image_id,)
            ).fetchone()
            if not row:
                return False
            path, favorite = row
            if favorite:
                return False
            self._db.execute("DELETE FROM images WHERE id = ?", (image_id,))
            self._db.commit()
        self._remove_files(image_id, path)
        return True

    async def cleanup(self) -> None:
        """在线程中执行保留清理，避免文件删除和数据库提交占用事件循环。"""
        await asyncio.to_thread(self.cleanup_sync)

    def cleanup_sync(self) -> None:
        """各媒体组先按保留时长清理，再按容量清理，收藏项均排除。

        图片与 frame 共用一组，自拍和视频各自独立，不互相占用预算。
        规则值不为正时不开启对应清理；容量超出时从最早的非收藏项开始移除。
        """
        gallery = self._config.get("gallery", {}) if isinstance(
            self._config.get("gallery"), dict
        ) else {}
        buckets = (
            ("图片", ("image", "frame"), "retention_days", "max_count"),
            ("自拍", ("selfie",), "selfie_retention_days", "selfie_max_count"),
            ("视频", ("video",), "video_retention_days", "video_max_count"),
        )
        for label, kinds, days_key, count_key in buckets:
            retention_days = _as_int(gallery.get(days_key), 0)
            max_count = _as_int(gallery.get(count_key), 0)
            if retention_days <= 0 and max_count <= 0:
                continue
            placeholders = ", ".join("?" for _ in kinds)
            if retention_days > 0:
                cutoff = time.time() - retention_days * 86400
                rows = self._execute(
                    f"SELECT id, path FROM images WHERE favorite = 0 "
                    f"AND kind IN ({placeholders}) AND created_at < ?",
                    (*kinds, cutoff),
                ).fetchall()
                self._delete_many(rows)
                if rows:
                    logger.info(
                        "[aiimg] 画廊清理：%d 个%s超过 %d 天，已删除",
                        len(rows), label, retention_days,
                    )
            if max_count > 0:
                rows = self._execute(
                    f"SELECT id, path FROM images WHERE favorite = 0 "
                    f"AND kind IN ({placeholders}) "
                    f"ORDER BY created_at DESC, rowid DESC",
                    kinds,
                ).fetchall()
                overflow = rows[max_count:]
                self._delete_many(overflow)
                if overflow:
                    logger.info(
                        "[aiimg] 画廊清理：%s超出 %d 个上限，删掉最早 %d 个",
                        label, max_count, len(overflow),
                    )

    # -- 最近图片内存记录 -----------------------------------------------------

    def _remember(self, sid: str, path: str) -> None:
        """将路径移到会话最近记录首位，去重后最多保留 16 条。"""
        if not sid:
            return
        ring = self._last_images.setdefault(sid, [])
        if path in ring:
            ring.remove(path)
        ring.insert(0, path)
        del ring[16:]

    def recent_images(self, sid: str) -> list[str]:
        """返回会话最近图片内存记录的副本，重启后这份记录会丢失。"""
        return list(self._last_images.get(sid, []))

    def latest_image_paths(self, sid: str = "", limit: int = 1) -> list[str]:
        """从数据库读取最新未归档的非视频路径，可限定会话。

        最近图片内存记录会在重启时丢失，因此此处直接查表；sid 为空时查询
        所有会话，不在此检查路径对应的文件是否仍存在。
        """
        limit = max(1, int(limit or 1))
        sql = "SELECT path FROM images WHERE archived = 0 AND kind != 'video'"
        args: list[Any] = []
        if sid:
            sql += " AND sid = ?"
            args.append(sid)
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        args.append(limit)
        rows = self._execute(sql, args).fetchall()
        return [str(row[0]) for row in rows]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row | tuple) -> dict:
        """将 SQLite Row 或按固定列顺序的元组转为字典。"""
        if isinstance(row, sqlite3.Row):
            return dict(row)
        names = (
            "id",
            "path",
            "kind",
            "created_at",
            "favorite",
            "archived",
            "provider",
            "model",
            "size",
            "sid",
            "task_id",
            "prompt",
            "bytes",
            "digest",
        )
        return dict(zip(names, row, strict=False))

    async def close(self) -> None:
        """加锁关闭图库数据库连接。"""
        with self._lock:
            self._db.close()


def _gallery_evidence_chunks(
    values: Sequence[str | Path], *, resolve_paths: bool = False,
) -> Iterator[list[str]]:
    """完整处理调用方给定证据，按安全绑定变量量分块，不套旧删除的 200 限额。"""
    block: list[str] = []
    for value in values:
        text = str(value or "")
        if not text:
            continue
        if resolve_paths:
            text = str(Path(text).expanduser().resolve())
        block.append(text)
        if len(block) == 400:
            yield block
            block = []
    if block:
        yield block


def _as_int(value, default: int) -> int:
    """转为整数；遇到 TypeError 或 ValueError 时返回默认值。"""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _clean_ids(ids) -> list[str]:
    """按顺序去重非空文本 ID，最多保留 200 个以限制 IN 条件规模。"""
    cleaned: list[str] = []
    for item in ids if isinstance(ids, (list, tuple)) else []:
        text = str(item).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned[:200]
