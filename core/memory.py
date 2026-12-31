"""图片短引用记忆库：登记路径，并按引用或筛选条件检索复用。

设计要点：
1. 独立的 ``image_refs`` 表可与图库元数据共用数据库，不修改图库表。
2. ``ref`` 为 ``img-`` 加 6 位小写十六进制；重复登记相同规范化路径时
   优先复用已有引用，不按图片字节做去重。
3. 批量写操作使用一次显式事务，不逐条提交。
4. resolve、latest 和 find 仅在 scoped=True 且 sid 非空时限制会话；
   find_by_path 在 scoped=True 且 sid 为空时直接拒绝，跨会话可显式关闭 scoped。
5. 解析发现路径不存在时只告警，不删记录；prune 只裁剪记忆记录，不删除原文件。
"""

from __future__ import annotations

import logging
import os
import re
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

logger = logging.getLogger(__name__)

__all__ = ["ImageMemory", "REF_PATTERN", "DEFAULT_DB_NAME"]

# 调用方只给数据目录时，落在这个文件名上
DEFAULT_DB_NAME = "image_memory.sqlite3"
# ref 形态：img- 加上 6 位小写十六进制
REF_PATTERN = re.compile(r"^img-[0-9a-f]{6}$")
# ref 撞车后的重试次数；6 位十六进制有 1600 万个组合，正常一次就够
_REF_RETRIES = 16
# 单次查询最多返回 200 条；limit 为 0 时不返回条目。
_MAX_LIMIT = 200

_SCHEMA = """
CREATE TABLE IF NOT EXISTS image_refs (
    ref TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'image',
    sid TEXT NOT NULL DEFAULT '',
    task_id TEXT NOT NULL DEFAULT '',
    prompt TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    uses INTEGER NOT NULL DEFAULT 0
)
"""

_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_image_refs_path ON image_refs(path)",
    "CREATE INDEX IF NOT EXISTS idx_image_refs_sid ON image_refs(sid, created_at)",
)


def _random_ref() -> str:
    """生成一个候选 ref：``img-`` 加 6 位小写十六进制。"""
    return f"img-{secrets.token_hex(3)}"


def _normalize_path(value: str | Path) -> str:
    """展开用户目录并生成规范绝对路径；空输入返回空串，不解析符号链接。"""
    text = os.fspath(value) if value is not None else ""
    if not text:
        return ""
    return os.path.normpath(os.path.abspath(os.path.expanduser(text)))


def _resolve_db_path(value: str | Path | None) -> Path:
    """确定数据库文件路径：没有就给默认文件名，给的是目录就补默认文件名。"""
    if value is None or str(value).strip() == "":
        value = DEFAULT_DB_NAME
    path = Path(os.path.expanduser(os.fspath(value)))
    if path.exists() and path.is_dir():
        path = path / DEFAULT_DB_NAME
    return path.absolute()


def _clamp_limit(value: int, default: int) -> int:
    """将 limit 限制在 0 到 200；类型或数值转换错误时返回默认值。"""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(0, min(number, _MAX_LIMIT))


def _like_pattern(text: str) -> str:
    """构造 LIKE 模式，转义 ``%``、``_`` 和反斜杠，让它们只按字面匹配。"""
    escaped = (
        text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    )
    return f"%{escaped}%"


class ImageMemory:
    """图片记忆库：登记图片路径、按 ref 解析、按会话检索与清理。"""

    def __init__(self, db_path: str | Path = DEFAULT_DB_NAME) -> None:
        """确定数据库路径，建立可跨线程使用且由锁保护的连接及记忆表。"""
        self.db_path = _resolve_db_path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # 插件里读写可能来自不同线程，连接开 check_same_thread=False，
        # 再用 RLock 串行化所有访问，避免同一个连接被并发使用
        self._lock = threading.RLock()
        self._db: sqlite3.Connection | None = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
            isolation_level=None,  # 关掉隐式事务，改由 _transaction 显式控制
            timeout=5.0,
        )
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA busy_timeout = 5000")
        with self._transaction() as db:
            db.execute(_SCHEMA)
            db.execute("CREATE TABLE IF NOT EXISTS image_owners "
                       "(ref TEXT PRIMARY KEY, user_id TEXT NOT NULL, session_key TEXT NOT NULL)")
            db.execute("CREATE TRIGGER IF NOT EXISTS remove_image_owner AFTER DELETE ON image_refs "
                       "BEGIN DELETE FROM image_owners WHERE ref = OLD.ref; END")
            for statement in _INDEXES:
                db.execute(statement)
        logger.info("[aiimg] 图片记忆：库已就绪，数据库 %s", self.db_path)

    # -- 基础设施 -----------------------------------------------------------

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """加写锁并开启显式事务；业务块正常结束时提交，抛出异常时回滚再透出。"""
        with self._lock:
            db = self._require_db()
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                try:
                    db.rollback()
                except sqlite3.Error:
                    logger.warning(
                        "[aiimg] 图片记忆：事务回滚失败，连接可能已不可用", exc_info=True
                    )
                raise
            else:
                db.commit()

    def _require_db(self) -> sqlite3.Connection:
        """取得活动连接；记忆库已关闭时抛出错误。"""
        if self._db is None:
            raise RuntimeError("图片记忆库已关闭，无法继续使用")
        return self._db

    def close(self) -> None:
        """关闭连接；重复调用无副作用。"""
        with self._lock:
            db, self._db = self._db, None
        if db is None:
            return
        try:
            db.rollback()  # 正常路径下没有残留事务，这里只是兜底
        except sqlite3.Error:
            pass
        try:
            db.close()
        except sqlite3.Error:
            logger.warning("[aiimg] 图片记忆：关闭连接时出错，数据库 %s", self.db_path)
        logger.debug("[aiimg] 图片记忆：连接已关闭，数据库 %s", self.db_path)

    def __enter__(self) -> "ImageMemory":
        """进入上下文时返回当前记忆库实例。"""
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """退出上下文时关闭连接，不抑制原有异常。"""
        self.close()

    # -- 登记 ---------------------------------------------------------------

    def remember(
        self,
        paths: Sequence[str | Path],
        *,
        sid: str = "",
        kind: str = "image",
        task_id: str = "",
        prompt: str = "",
        user_id: str = "",
        session_key: str = "",
    ) -> list[str]:
        """登记一批规范化后的非空路径，按有效路径顺序返回 ref 列表。

        同会话已有路径复用原 ref；task_id 和 prompt 只有非空时才覆盖旧值。
        跨会话（包括空会话）登记新 ref，不迁移或改写旧会话记录。
        kind 为空或只有空白时仍按 image 处理，因此会参与旧记录的类型更新。
        """
        if paths is None:
            return []
        if isinstance(paths, (str, Path)):
            # 容错：调用方误传单个路径时当成只有一条，不至于逐字符拆开
            paths = [paths]
        cleaned = [path for path in (_normalize_path(item) for item in paths) if path]
        if not cleaned:
            return []
        wanted_sid = str(sid or "")
        wanted_kind = str(kind or "").strip() or "image"
        wanted_task = str(task_id or "")
        wanted_prompt = str(prompt or "")

        refs: list[str] = []
        created = 0
        reused = 0
        with self._transaction() as db:
            for path in cleaned:
                row = db.execute(
                    "SELECT ref, kind, sid, task_id, prompt FROM image_refs"
                    " WHERE path = ? AND sid = ? ORDER BY rowid LIMIT 1",
                    (path, wanted_sid),
                ).fetchone()
                if row is not None:
                    # 复用旧记录：仅更新归一化后非空且有变化的字段；kind 默认值也参与。
                    updates: dict[str, str] = {}
                    for column, value in (
                        ("kind", wanted_kind),
                        ("task_id", wanted_task),
                        ("prompt", wanted_prompt),
                    ):
                        if value and value != str(row[column]):
                            updates[column] = value
                    if updates:
                        assignments = ", ".join(f"{name} = ?" for name in updates)
                        db.execute(
                            f"UPDATE image_refs SET {assignments} WHERE ref = ?",
                            (*updates.values(), row["ref"]),
                        )
                    refs.append(str(row["ref"]))
                    reused += 1
                    continue
                refs.append(
                    self._insert_new(
                        db,
                        path,
                        kind=wanted_kind,
                        sid=wanted_sid,
                        task_id=wanted_task,
                        prompt=wanted_prompt,
                    )
                )
                created += 1
            if user_id and kind != "video":
                db.executemany(
                    "INSERT OR REPLACE INTO image_owners(ref,user_id,session_key) VALUES (?,?,?)",
                    ((ref, user_id, session_key) for ref in refs),
                )
        logger.info(
            "[aiimg] 图片记忆：登记 %d 张，会话 sid=%s（新增 %d，复用 %d）",
            len(refs),
            wanted_sid or "-",
            created,
            reused,
        )
        return refs

    def _insert_new(
        self,
        db: sqlite3.Connection,
        path: str,
        *,
        kind: str,
        sid: str,
        task_id: str,
        prompt: str,
    ) -> str:
        """插入一条新记录；ref 撞车就换一个重试。"""
        created_at = time.time()
        for _ in range(_REF_RETRIES):
            ref = _random_ref()
            try:
                db.execute(
                    "INSERT INTO image_refs"
                    " (ref, path, kind, sid, task_id, prompt, created_at, uses)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, 0)",
                    (ref, path, kind, sid, task_id, prompt, created_at),
                )
            except sqlite3.IntegrityError:
                # 主键撞车（极小概率），换一个候选继续；语句级失败不影响事务
                logger.debug("[aiimg] 图片记忆：ref %s 已存在，换一个重试", ref)
                continue
            return ref
        raise RuntimeError("图片记忆：多次生成唯一 ref 失败，可能是随机源异常")

    # -- 解析 ---------------------------------------------------------------

    def resolve(self, ref: str, *, sid: str = "", scoped: bool = True) -> str | None:
        """按 ref 取回存在的路径，成功解析后把使用次数加一。

        空引用、查无记录、会话不匹配或路径不存在时返回 None。会话限制仅在
        scoped=True 且 sid 非空时生效；路径不存在时只告警，不删除记忆记录。
        """
        key = str(ref or "").strip()
        if not key:
            return None
        with self._lock:
            db = self._require_db()
            row = db.execute(
                "SELECT ref, path, sid FROM image_refs WHERE ref = ?", (key,)
            ).fetchone()
            if row is None:
                logger.debug("[aiimg] 图片记忆：没有这个引用 ref=%s", key)
                return None
            if scoped and sid and str(row["sid"]) != str(sid):
                logger.debug(
                    "[aiimg] 图片记忆：引用 %s 不属于会话 %s，拒绝解析", key, sid
                )
                return None
            path = str(row["path"])
            if not os.path.exists(path):
                logger.warning(
                    "[aiimg] 图片记忆：引用 %s 指向的文件已失效，跳过 path=%s",
                    key,
                    path,
                )
                return None
            with self._transaction() as writer:
                writer.execute(
                    "UPDATE image_refs SET uses = uses + 1 WHERE ref = ?", (key,)
                )
            logger.debug("[aiimg] 图片记忆：命中 %s → %s", key, path)
            return path

    # -- 查询 ---------------------------------------------------------------

    def upload_owner(self, ref: str) -> tuple[str, str] | None:
        with self._lock:
            row = self._require_db().execute(
                "SELECT user_id,session_key FROM image_owners WHERE ref=?", (ref,)
            ).fetchone()
        return (row[0], row[1]) if row else None

    def find_by_path(
        self, path: str | Path, *, sid: str = "", scoped: bool = True
    ) -> dict | None:
        """按规范化路径查最新非视频记录，不改变引用或使用次数。

        scoped=True 时必须提供非空 sid，否则直接返回 None。
        """
        normalized = _normalize_path(path)
        if not normalized or (scoped and not str(sid or "").strip()):
            return None
        sql = "SELECT * FROM image_refs WHERE path = ? AND kind != 'video'"
        params: list[object] = [normalized]
        if scoped:
            sql += " AND sid = ?"
            params.append(str(sid))
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT 1"
        with self._lock:
            row = self._require_db().execute(sql, params).fetchone()
        return dict(row) if row is not None else None

    def latest(
        self, *, sid: str = "", scoped: bool = True, limit: int = 1
    ) -> list[dict]:
        """按登记时间和 rowid 倒序返回最近记录的整行字段。

        仅 scoped=True 且 sid 非空时限制会话；limit 为 0 时返回空列表。
        """
        cap = _clamp_limit(limit, 1)
        if cap == 0:
            return []
        sql = "SELECT * FROM image_refs"
        clauses: list[str] = []
        params: list[object] = []
        if scoped and sid:
            clauses.append("sid = ?")
            params.append(str(sid))
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(cap)
        with self._lock:
            rows = self._require_db().execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def find(
        self,
        *,
        query: str = "",
        kind: str = "",
        sid: str = "",
        scoped: bool = True,
        limit: int = 8,
        since: float | None = None,
        before: float | None = None,
    ) -> list[dict]:
        """按提示词、类型和登记时间筛选，返回最新在前的精简字段。

        query 走 LIKE，% 和 _ 按普通字符匹配。会话限制仅在 scoped=True 且
        sid 非空时生效；since 包含起点，before 不包含终点，limit 为 0 时不返回条目。
        """
        cap = _clamp_limit(limit, 8)
        if cap == 0:
            return []
        sql = "SELECT ref, path, kind, prompt, created_at FROM image_refs"
        clauses: list[str] = []
        params: list[object] = []
        text = str(query or "").strip()
        if text:
            clauses.append("prompt LIKE ? ESCAPE '\\'")
            params.append(_like_pattern(text))
        kind_text = str(kind or "").strip()
        if kind_text:
            clauses.append("kind = ?")
            params.append(kind_text)
        if scoped and sid:
            clauses.append("sid = ?")
            params.append(str(sid))
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(float(since))
        if before is not None:
            clauses.append("created_at < ?")
            params.append(float(before))
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(cap)
        with self._lock:
            rows = self._require_db().execute(sql, params).fetchall()
        return [
            {
                "ref": row["ref"],
                "path": row["path"],
                "kind": row["kind"],
                "prompt": row["prompt"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    # -- 清理 ---------------------------------------------------------------

    def prune(self, *, keep: int = 500) -> int:
        """按登记时间和 rowid 裁剪全库最旧记录，只保留最新 keep 条。

        非法 keep 按 500 处理，负数按 0；返回删除行数，不删除原始媒体文件。
        """
        try:
            limit = int(keep)
        except (TypeError, ValueError):
            limit = 500
        limit = max(0, limit)
        removed = 0
        total = 0
        with self._transaction() as db:
            total = int(db.execute("SELECT COUNT(*) FROM image_refs").fetchone()[0])
            excess = total - limit
            if excess <= 0:
                return 0
            cursor = db.execute(
                "DELETE FROM image_refs WHERE ref IN ("
                " SELECT ref FROM image_refs"
                " ORDER BY created_at ASC, rowid ASC LIMIT ?)",
                (excess,),
            )
            removed = max(int(cursor.rowcount or 0), 0)
        logger.info(
            "[aiimg] 图片记忆：超出上限 %d，清理最旧的 %d 条，剩余 %d 条",
            limit,
            removed,
            total - removed,
        )
        return removed
