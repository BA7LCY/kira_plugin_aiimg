"""持久化任务记录存储（SQLite）。

任务记录支撑队列与 WebUI 任务列表，并保存提示词审计轨迹
（prompt_layers + final_prompt），方便查看每次生成使用的内容，落实无隐藏提示词原则。
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
import secrets
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

from .logbook import clip, get_logger

logger = get_logger("task_store")


def _now() -> int:
    return int(time.time())


# -- 任务状态机 ------------------------------------------------------------

# 常规流转：queued -> running -> succeeded | partial | failed | cancelled；
# 另允许 queued -> cancelled，以及 (queued | running) -> interrupted。
# 已结束记录属于终态，不得回到活跃状态。
_STATUS_LABELS: dict[str, str] = {
    "queued": "排队中",
    "running": "运行中",
    "succeeded": "已成功",
    "partial": "部分完成",
    "failed": "已失败",
    "cancelled": "已取消",
    "interrupted": "已中断",
}
_TERMINAL_STATES = frozenset(
    {"succeeded", "partial", "failed", "cancelled", "interrupted"}
)
_TRANSITIONS: dict[str, frozenset[str]] = {
    "queued": frozenset(
        {"running", "succeeded", "partial", "failed", "cancelled", "interrupted"}
    ),
    "running": frozenset(
        {"succeeded", "partial", "failed", "cancelled", "interrupted"}
    ),
    "succeeded": frozenset({"partial"}),
    "partial": frozenset(),
    "failed": frozenset(),
    "cancelled": frozenset(),
    # 重启已放弃这条请求，不会再自动接手。
    "interrupted": frozenset(),
}

# 重启后不能安全恢复的任务使用此状态。
INTERRUPTED = "interrupted"

# 重启中断在途任务时展示：上游可能已经生成并计费，
# 应提醒用户核对账单，而不是继续等待永远不会到达的结果。
INTERRUPTED_REASON = (
    "插件重启，这条任务已中断；上游可能已经生成并计费，请到服务商后台核对，不会自动重发。"
)


def _validate_transition(current: str, target: str) -> None:
    """状态变更不被允许时抛出 ValueError。"""
    if target not in _STATUS_LABELS:
        raise ValueError(f"未知任务状态：{target}")
    if target == current:
        return
    allowed = _TRANSITIONS.get(current)
    if allowed is None:
        # 已有记录的状态值未知时，不要让任务永久卡住。
        return
    if target in allowed:
        return
    label = _STATUS_LABELS[target]
    if current in _TERMINAL_STATES:
        raise ValueError(f"任务已结束，不能再改成{label}")
    raise ValueError(f"任务{_STATUS_LABELS.get(current, current)}，不能改成{label}")


def new_owner_id() -> str:
    """返回实例 ID，格式为 ``aiimg-<pid>-<8 位十六进制字符>``。"""
    return f"aiimg-{os.getpid()}-{secrets.token_hex(4)}"


_TRUNCATE_WARNED = False


def _prompt_text(value: Any) -> str:
    return "" if value is None else str(value)


def _clean_text(value: Any) -> str:
    global _TRUNCATE_WARNED
    if value is None:
        return ""
    text = str(value)
    if len(text) > 8000:
        if not _TRUNCATE_WARNED:
            _TRUNCATE_WARNED = True
            logger.warning(
                "[aiimg] 任务的非提示词字段过长，仅保留前 8000 字"
            )
        return text[:8000]
    return text


@dataclass
class TaskRecord:
    task_id: str
    kind: str  # generate_image | edit_image | generate_selfie | generate_image_batch | generate_video
    sid: str = ""
    session_type: str = ""
    user_id: str = ""
    prompt: str = ""
    provider: str = ""
    status: str = "queued"  # queued | running | succeeded | partial | failed | cancelled | interrupted
    result: str = ""  # JSON：媒体路径/URL 列表与说明文字（caption）。
    error: str = ""
    created_at: int = field(default_factory=_now)
    started_at: int = 0
    finished_at: int = 0
    chain: list[str] = field(default_factory=list)
    prompt_layers: list[dict] = field(default_factory=list)
    final_prompt: str = ""
    size: str = ""
    extra: dict = field(default_factory=dict)
    owner: str = ""  # 当前执行任务的实例 ID
    lease_until: float = 0.0  # 租约截止时间，Unix 时间戳秒数
    delivery_state: str = ""  # "" | sent | partial | failed | unknown | interrupted
    delivery_attempts: int = 0
    attempts: int = 0  # 任务被抢占的累计次数

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "kind": self.kind,
            "sid": self.sid,
            "session_type": self.session_type,
            "user_id": self.user_id,
            "prompt": self.prompt,
            "provider": self.provider,
            "status": self.status,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "chain": self.chain,
            "prompt_layers": self.prompt_layers,
            "final_prompt": self.final_prompt,
            "size": self.size,
            "extra": self.extra,
            "owner": self.owner,
            "lease_until": self.lease_until,
            "attempts": self.attempts,
            "delivery_state": self.delivery_state,
            "delivery_attempts": self.delivery_attempts,
        }

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "TaskRecord":
        keys = row.keys()
        return cls(
            task_id=row["task_id"],
            kind=row["kind"],
            sid=row["sid"],
            session_type=row["session_type"],
            user_id=row["user_id"],
            prompt=row["prompt"],
            provider=row["provider"],
            status=row["status"],
            result=row["result"],
            error=row["error"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            chain=json.loads(row["chain"] or "[]"),
            prompt_layers=json.loads(row["prompt_layers"] or "[]"),
            final_prompt=row["final_prompt"],
            size=row["size"],
            extra=json.loads(row["extra"] or "{}"),
            owner=row["owner"] if "owner" in keys else "",
            lease_until=float(row["lease_until"]) if "lease_until" in keys else 0.0,
            attempts=int(row["attempts"]) if "attempts" in keys else 0,
            delivery_state=row["delivery_state"] if "delivery_state" in keys else "",
            delivery_attempts=(
                int(row["delivery_attempts"]) if "delivery_attempts" in keys else 0
            ),
        )


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


# 任务页面筛选条件映射到队列保存的状态。
_STATE_ALIASES: dict[str, tuple[str, ...]] = {
    "running": ("queued", "running"),
    "active": ("queued", "running"),
    "succeeded": ("succeeded",),
    "done": ("succeeded",),
    "exportable": ("succeeded", "partial"),
    "failed": ("failed",),
    "cancelled": ("cancelled",),
    "interrupted": ("interrupted",),
}


def _serialized(method):
    """把同步的数据库读写串行化到一把线程锁上。

    后台清理走 asyncio.to_thread，会在另一个线程里用同一个连接，
    没有串行化就可能撞车；这里用可重入锁，同一线程里
    create→upsert、set_status→get+upsert 这类嵌套调用不会把自己锁死。
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._db_lock:
            return method(self, *args, **kwargs)

    return wrapper


class TaskStore:
    def __init__(self, data_dir: Path):
        self._path = Path(data_dir) / "tasks.sqlite3"
        # 线程锁要在连接之前建好：下面初始化 schema 时就会用到。
        self._db_lock = threading.RLock()
        # check_same_thread=False：后台清理由 asyncio.to_thread 在别的线程里
        # 调用 prune_old，默认的线程检查会直接抛 ProgrammingError；
        # 并发安全由上面的 _db_lock 串行化保证。
        self._db = sqlite3.connect(
            str(self._path), timeout=5.0, check_same_thread=False
        )
        self._db.row_factory = sqlite3.Row
        # 自动提交：每条语句独立提交，其他进程不会被遗留事务长时间阻塞。
        # 显式 commit() 仍可调用，此时不会额外执行提交操作。
        self._db.isolation_level = None
        self._lock: asyncio.Lock | None = None
        # 建表、建索引都算初始化：任何一步失败就关掉连接再抛出，
        # 不留下半开的句柄，也不往库里写东西。
        try:
            self._configure()
            self._create_schema()
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status)"
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_kind ON tasks(kind)"
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_sid ON tasks(sid, status)"
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_lease ON tasks(status, lease_until)"
            )
            # 逆序扫描同时保留 created_at DESC 与同时间的 rowid DESC。
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_created_at ON tasks(created_at)"
            )
            self._db.commit()
        except (sqlite3.Error, ValueError):
            self._db.close()
            raise
        logger.info("任务库已就绪：%s，未结束任务 %d 个", self._path, self.count_active())

    # -- 初始化 ------------------------------------------------------------

    def _configure(self) -> None:
        """配置同一数据库文件的多实例安全访问。"""
        # WAL 用于减少读写互相阻塞；部分特殊文件系统不支持时仍可运行，只是锁竞争更多。
        try:
            self._db.execute("PRAGMA journal_mode=WAL").fetchone()
        except sqlite3.Error:
            pass
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.execute("PRAGMA synchronous=NORMAL")

    def _create_schema(self) -> None:
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                sid TEXT NOT NULL DEFAULT '',
                session_type TEXT NOT NULL DEFAULT '',
                user_id TEXT NOT NULL DEFAULT '',
                prompt TEXT NOT NULL DEFAULT '',
                provider TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL,
                result TEXT NOT NULL DEFAULT '',
                error TEXT NOT NULL DEFAULT '',
                created_at INTEGER NOT NULL,
                started_at INTEGER NOT NULL DEFAULT 0,
                finished_at INTEGER NOT NULL DEFAULT 0,
                chain TEXT NOT NULL DEFAULT '[]',
                prompt_layers TEXT NOT NULL DEFAULT '[]',
                final_prompt TEXT NOT NULL DEFAULT '',
                size TEXT NOT NULL DEFAULT '',
                extra TEXT NOT NULL DEFAULT '{}',
                owner TEXT NOT NULL DEFAULT '',
                lease_until REAL NOT NULL DEFAULT 0,
                attempts INTEGER NOT NULL DEFAULT 0,
                delivery_state TEXT NOT NULL DEFAULT '',
                delivery_attempts INTEGER NOT NULL DEFAULT 0,
                -- 完成通知只发一次：重启或多实例接手时靠这一列抢先。
                notified INTEGER NOT NULL DEFAULT 0,
                -- 通知失败可以重试，但次数有上限，免得坏掉的回调无限重发。
                notify_attempts INTEGER NOT NULL DEFAULT 0
            );
            -- 批量任务的每一张单独记一行，重试和查进度都按这一行来。
            CREATE TABLE IF NOT EXISTS task_items (
                task_id TEXT NOT NULL,
                idx INTEGER NOT NULL,
                prompt TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL DEFAULT 'queued',
                error TEXT NOT NULL DEFAULT '',
                image_ref TEXT NOT NULL DEFAULT '',
                updated_at INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (task_id, idx)
            )
            """
        )

    def _alock(self) -> asyncio.Lock:
        """需要时创建并复用 asyncio 锁，供当前事件循环内的异步操作使用。"""
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    @_serialized
    def close(self) -> None:
        try:
            self._db.close()
        except Exception:
            logger.debug("关闭任务库连接失败", exc_info=True)
        logger.debug("任务库已关闭：%s", self._path)

    @_serialized
    def create(
        self,
        *,
        kind: str,
        sid: str = "",
        session_type: str = "",
        user_id: str = "",
        prompt: str = "",
        provider: str = "",
        chain: list[str] | None = None,
        size: str = "",
        extra: dict | None = None,
    ) -> TaskRecord:
        task_id = uuid.uuid4().hex[:16]
        record = TaskRecord(
            task_id=task_id,
            kind=kind,
            sid=_clean_text(sid),
            session_type=_clean_text(session_type),
            user_id=_clean_text(user_id),
            prompt=_prompt_text(prompt),
            provider=_clean_text(provider),
            chain=list(chain or []),
            size=_clean_text(size),
            extra=dict(extra or {}),
        )
        self.upsert(record)
        logger.info(
            "新建任务 %s：类型 %s，用户 %s，提供方 %s",
            task_id,
            record.kind,
            record.user_id or "-",
            record.provider or "-",
        )
        return record

    @_serialized
    def upsert(self, record: TaskRecord) -> None:
        stored = self._db.execute(
            "SELECT status FROM tasks WHERE task_id = ?", (record.task_id,)
        ).fetchone()
        if stored is not None:
            current = str(stored["status"] or "")
            if current in _TERMINAL_STATES and record.status in ("queued", "running"):
                # 持有旧快照的执行器不能把已结束任务写回活跃状态，
                # 否则会撤销取消，并把结果当作无人停止过一样投递。
                logger.debug(
                    "任务 %s 已结束（%s），忽略过期的状态写回 %s",
                    record.task_id,
                    current,
                    record.status,
                )
                return
        self._db.execute(
            """
            INSERT INTO tasks (
                task_id, kind, sid, session_type, user_id, prompt, provider,
                status, result, error, created_at, started_at, finished_at,
                chain, prompt_layers, final_prompt, size, extra,
                owner, lease_until, attempts,
                delivery_state, delivery_attempts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_id) DO UPDATE SET
                kind=excluded.kind, sid=excluded.sid,
                session_type=excluded.session_type, user_id=excluded.user_id,
                prompt=excluded.prompt, provider=excluded.provider,
                status=excluded.status, result=excluded.result,
                error=excluded.error, started_at=excluded.started_at,
                finished_at=excluded.finished_at, chain=excluded.chain,
                prompt_layers=excluded.prompt_layers,
                final_prompt=excluded.final_prompt, size=excluded.size,
                extra=excluded.extra, owner=excluded.owner,
                lease_until=excluded.lease_until, attempts=excluded.attempts,
                delivery_state=excluded.delivery_state,
                delivery_attempts=excluded.delivery_attempts
            """,
            (
                record.task_id,
                record.kind,
                record.sid,
                record.session_type,
                record.user_id,
                record.prompt,
                record.provider,
                record.status,
                record.result,
                record.error,
                record.created_at,
                record.started_at,
                record.finished_at,
                _json_dumps(record.chain),
                _json_dumps(record.prompt_layers),
                _prompt_text(record.final_prompt),
                record.size,
                _json_dumps(record.extra),
                _clean_text(record.owner),
                float(record.lease_until or 0.0),
                int(record.attempts or 0),
                str(record.delivery_state or ""),
                int(record.delivery_attempts or 0),
            ),
        )
        self._db.commit()
        # 每条状态都会走 upsert，这一步只留 debug，免得一行状态改出两条日志。
        logger.debug(
            "任务 %s 写库：状态 %s，尝试 %d 次，持有者 %s",
            record.task_id,
            record.status,
            int(record.attempts or 0),
            record.owner or "-",
        )

    @_serialized
    def patch(
        self,
        task_id: str,
        *,
        extra: dict | None = None,
        result: dict | None = None,
        provider: str = "",
        expected_owner: str | None = None,
        expected_attempts: int | None = None,
    ) -> bool:
        """只更新已有任务的派生信息，不碰生成状态。

        执行器提供原 owner 与 attempts，防止迟到参数覆盖新代次。
        普通补取仍可更新终态；从未入库的首帧或批子记录不会新写整行。
        """
        fence, fence_args = self._execution_fence(expected_owner, expected_attempts)
        active = " AND status IN ('queued', 'running')" if fence else ""
        where = "task_id = ?" + fence + active
        where_args = (str(task_id), *fence_args)
        sets: list[str] = []
        args: list[Any] = []
        if extra is not None:
            # 合并而不是替换；读完后UPDATE仍须重检代次，不能只在此处检查。
            row = self._db.execute(
                "SELECT extra FROM tasks WHERE " + where, where_args
            ).fetchone()
            if row is None:
                return False
            try:
                merged = json.loads(str(row["extra"] or "{}"))
            except (TypeError, ValueError):
                merged = {}
            if not isinstance(merged, dict):
                merged = {}
            merged.update(extra)
            sets.append("extra = ?")
            args.append(_json_dumps(merged))
        if result is not None:
            sets.append("result = ?")
            args.append(_json_dumps(result))
        if provider:
            sets.append("provider = ?")
            args.append(_clean_text(provider))
        if not sets:
            return False
        cursor = self._db.execute(
            f"UPDATE tasks SET {', '.join(sets)} WHERE " + where, (*args, *where_args)
        )
        self._db.commit()
        return cursor.rowcount == 1

    @_serialized
    def claim_video_recovery(self, task_id: str, recovery: dict) -> bool:
        """跨进程原子占用一次视频补取，不改变原生成状态。

        只接收失败的视频任务；已投递、部分投递或投递结果未知的任务不允许再次补取。
        """
        row = self._db.execute(
            "SELECT kind, status, delivery_state, extra FROM tasks WHERE task_id=?", (task_id,)
        ).fetchone()
        if row is None or row["kind"] != "generate_video" or row["status"] != "failed":
            return False
        if row["delivery_state"] in ("sent", "partial", "unknown"):
            return False
        extra = json.loads(row["extra"] or "{}")
        if not isinstance(extra, dict) or "video_recovery" in extra:
            return False
        extra["video_recovery"] = dict(recovery)
        try:
            cursor = self._db.execute(
                "UPDATE tasks SET extra=? WHERE task_id=? AND extra=? "
                "AND status='failed' AND delivery_state NOT IN ('sent','partial','unknown')",
                (_json_dumps(extra), task_id, row["extra"]),
            )
            self._db.commit()
        except Exception:
            self._db.rollback()
            raise
        return cursor.rowcount == 1

    @_serialized
    def get(self, task_id: str) -> TaskRecord | None:
        row = self._db.execute(
            "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
        return TaskRecord.from_row(row) if row else None

    @_serialized
    def has_media_path(self, path: str | Path, *, sid: str = "") -> bool:
        """按已完成任务输出检查路径归属，sid 非空时限定会话。"""
        if not str(path or "").strip():
            return False
        clauses = [
            "kind IN ('generate_image', 'edit_image', 'generate_selfie', 'generate_image_batch')",
            "status IN ('succeeded', 'partial')",
        ]
        args: list[Any] = []
        if sid:
            clauses.append("sid = ?")
            args.append(str(sid))
        payload = "CASE WHEN json_valid(result) THEN result ELSE '{}' END"
        clauses.extend([
            f"json_type({payload}, '$.media') = 'array'",
            f"EXISTS (SELECT 1 FROM json_each({payload}, '$.media') "
            "WHERE type = 'text' AND value = ?)",
        ])
        args.append(str(Path(path).expanduser().resolve()))
        row = self._db.execute(
            "SELECT 1 FROM tasks WHERE " + " AND ".join(clauses) + " LIMIT 1",
            tuple(args),
        ).fetchone()
        return row is not None

    @_serialized
    def list_recent(
        self,
        *,
        kind: str = "",
        status: str = "",
        limit: int = 100,
    ) -> list[TaskRecord]:
        clauses: list[str] = []
        args: list[Any] = []
        if kind:
            clauses.append("kind = ?")
            args.append(kind)
        if status:
            clauses.append("status = ?")
            args.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._db.execute(
            f"SELECT * FROM tasks {where} ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (*args, int(limit)),
        ).fetchall()
        return [TaskRecord.from_row(row) for row in rows]

    def iter_batch_history(self, *, batch_size: int = 256) -> Iterator[TaskRecord]:
        """按稳定快照分批读取全部媒体任务，保留原始状态、编号与关联资料。

        首次读取时开启独立只读连接；不限制历史总量、日期或任务状态。
        每批最多读取 500 条，遍历完毕、提前关闭或发生异常时回收连接。
        父子任务、首帧与会话的关联选择由调用方处理，本方法不推断或改写。
        """
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError("batch_size 必须是正整数")
        size = min(batch_size, 500)
        # 独占只读连接不占用主连接；取消方也可在其他线程关闭迭代器。
        reader = sqlite3.connect(
            f"{self._path.resolve().as_uri()}?mode=ro",
            uri=True,
            timeout=5.0,
            check_same_thread=False,
            isolation_level=None,
        )
        try:
            reader.row_factory = sqlite3.Row
            reader.execute("PRAGMA query_only=ON")
            # 显式事务保证分批读取期间，主连接的插入、删除和修改不可见。
            reader.execute("BEGIN")
            cursor = reader.execute(
                "SELECT * FROM tasks "
                "WHERE kind IN ('generate_image', 'edit_image', 'generate_selfie', "
                "'generate_image_batch', 'generate_video') "
                "ORDER BY created_at ASC, rowid ASC"
            )
            while True:
                rows = cursor.fetchmany(size)
                if not rows:
                    break
                for row in rows:
                    yield TaskRecord.from_row(row)
        finally:
            reader.close()

    @_serialized
    def last_finished(
        self,
        *,
        sid: str = "",
        user_id: str = "",
        kinds: "tuple[str, ...] | list[str] | None" = None,
        statuses: "tuple[str, ...] | list[str] | None" = ("succeeded",),
    ) -> TaskRecord | None:
        """最近一条已结束的任务，带反馈重试时复用它记住的服务商与尺寸。

        四个过滤条件都可空：给 sid 就只看这个会话，给 user_id 就只看这个人，
        kinds 限定任务类型（生图 / 改图 / 视频互不串），statuses 默认只看成功的。
        """
        clauses: list[str] = []
        args: list[Any] = []
        if str(sid or ""):
            clauses.append("sid = ?")
            args.append(str(sid))
        if str(user_id or ""):
            clauses.append("user_id = ?")
            args.append(str(user_id))
        wanted_kinds = [str(item) for item in (kinds or ()) if str(item or "")]
        if wanted_kinds:
            clauses.append(f"kind IN ({','.join('?' for _ in wanted_kinds)})")
            args.extend(wanted_kinds)
        wanted_states = [str(item) for item in (statuses or ()) if str(item or "")]
        if wanted_states:
            clauses.append(f"status IN ({','.join('?' for _ in wanted_states)})")
            args.extend(wanted_states)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        row = self._db.execute(
            f"SELECT * FROM tasks {where} "
            "ORDER BY finished_at DESC, created_at DESC, rowid DESC LIMIT 1",
            tuple(args),
        ).fetchone()
        return TaskRecord.from_row(row) if row else None

    @_serialized
    def search_tasks(
        self,
        *,
        state: str = "",
        kind: str = "",
        limit: int = 50,
        offset: int = 0,
        created_since: int = 0,
    ) -> tuple[list[TaskRecord], int]:
        """返回筛选后的任务列表与匹配总数。

        `state` 支持页面别名；running 包含 queued 与 running。
        """
        clauses: list[str] = []
        args: list[Any] = []
        if kind:
            clauses.append("kind = ?")
            args.append(kind)
        wanted = str(state or "").strip().lower()
        if wanted and wanted != "all":
            states = _STATE_ALIASES.get(wanted, (wanted,))
            spots = ",".join("?" for _ in states)
            clauses.append(f"status IN ({spots})")
            args.extend(states)
        cutoff = max(0, int(created_since or 0))
        if cutoff:
            clauses.append("created_at >= ?")
            args.append(cutoff)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._db.execute(
            f"SELECT * FROM tasks {where} "
            "ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
            (*args, max(1, int(limit)), max(0, int(offset))),
        ).fetchall()
        counted = self._db.execute(
            f"SELECT COUNT(*) AS n FROM tasks {where}", tuple(args)
        ).fetchone()
        return [TaskRecord.from_row(row) for row in rows], int(counted["n"])

    @_serialized
    def list_active(self) -> list[TaskRecord]:
        rows = self._db.execute(
            "SELECT * FROM tasks WHERE status IN ('queued', 'running') "
            "ORDER BY created_at ASC"
        ).fetchall()
        return [TaskRecord.from_row(row) for row in rows]

    @_serialized
    def list_active_for_session(self, sid: str) -> list[TaskRecord]:
        """只取本会话还没结束的任务：进度问句不该看到别人的单子。"""
        rows = self._db.execute(
            "SELECT * FROM tasks WHERE sid = ? AND status IN ('queued', 'running') "
            "ORDER BY created_at ASC",
            (str(sid),),
        ).fetchall()
        return [TaskRecord.from_row(row) for row in rows]

    @_serialized
    def last_for_session(self, sid: str) -> TaskRecord | None:
        """本会话最近一条任务：没有在途任务时用它回答「好了吗」。"""
        row = self._db.execute(
            "SELECT * FROM tasks WHERE sid = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (str(sid),),
        ).fetchone()
        return TaskRecord.from_row(row) if row is not None else None

    @staticmethod
    def _execution_fence(
        expected_owner: str | None, expected_attempts: int | None
    ) -> tuple[str, tuple[Any, ...]]:
        """普通接口可不带代次；执行器必须一起提供所有者与尝试次数。"""
        if (expected_owner is None) != (expected_attempts is None):
            raise ValueError("expected_owner 与 expected_attempts 必须一起提供")
        if expected_owner is None:
            return "", ()
        if not isinstance(expected_owner, str):
            raise ValueError("expected_owner 必须是字符串")
        if (
            not isinstance(expected_attempts, int)
            or isinstance(expected_attempts, bool)
            or expected_attempts < 0
        ):
            raise ValueError("expected_attempts 必须是非负整数")
        return " AND owner=? AND attempts=?", (expected_owner, expected_attempts)

    @_serialized
    def set_status(
        self,
        task_id: str,
        status: str,
        *,
        provider: str = "",
        started_at: int = 0,
        finished_at: int = 0,
        expected_owner: str | None = None,
        expected_attempts: int | None = None,
    ) -> bool:
        """保存合法状态变更；提供执行代次时只允许该代次的活跃任务回写。

        普通调用仍拒绝非法流转；已失去执行权或已结束的调用返回 False，
        不用新持有者的状态替旧执行器判断本次变更是否合法。
        """
        fence, fence_args = self._execution_fence(expected_owner, expected_attempts)
        active = " AND status IN ('queued', 'running')" if fence else ""
        record = self.get(task_id)
        if record is None:
            logger.debug("改状态跳过：任务 %s 不存在", task_id)
            return False
        if fence and (record.owner, record.attempts) != (expected_owner, expected_attempts):
            logger.debug("改状态跳过：任务 %s 的执行代次已变化", task_id)
            return False
        if fence and record.status not in ("queued", "running"):
            logger.debug("改状态跳过：任务 %s 已结束", task_id)
            return False
        previous = record.status
        _validate_transition(previous, status)
        # 只更新本次字段，并在同一条语句里核对原状态、执行代次及活跃态。
        sets: list[str] = ["status = ?"]
        args: list[Any] = [status]
        if provider:
            sets.append("provider = ?")
            args.append(_clean_text(provider))
        if started_at:
            sets.append("started_at = ?")
            args.append(int(started_at))
        elif status == "running" and not record.started_at:
            sets.append("started_at = ?")
            args.append(_now())
        if finished_at:
            sets.append("finished_at = ?")
            args.append(int(finished_at))
        elif status in _TERMINAL_STATES and not record.finished_at:
            sets.append("finished_at = ?")
            args.append(_now())
        args.extend([task_id, previous])
        cursor = self._db.execute(
            "UPDATE tasks SET " + ", ".join(sets) + " WHERE task_id=? AND status=?" + fence + active,
            tuple(args) + fence_args,
        )
        self._db.commit()
        if cursor.rowcount != 1:
            logger.warning("任务 %s 状态改动冲突：状态或执行代次已变化", task_id)
            return False
        if status != previous:
            logger.debug("任务 %s 状态改动：%s → %s", task_id, previous, status)
        return True

    @_serialized
    def set_result(
        self,
        task_id: str,
        result: str,
        *,
        provider: str = "",
        expected_owner: str | None = None,
        expected_attempts: int | None = None,
    ) -> bool:
        fence, fence_args = self._execution_fence(expected_owner, expected_attempts)
        record = self.get(task_id)
        if record is None:
            logger.debug("写结果跳过：任务 %s 不存在", task_id)
            return False
        if record.status in _TERMINAL_STATES:
            logger.debug("写结果跳过：任务 %s 已结束（%s）", task_id, record.status)
            return False
        status = "succeeded"
        if record.kind == "generate_image_batch":
            try:
                payload = json.loads(result)
            except (TypeError, ValueError):
                payload = None
            if isinstance(payload, dict) and payload.get("media") and payload.get("partial_errors"):
                status = "partial"
        sets: list[str] = ["result = ?", "status = ?", "finished_at = ?"]
        args: list[Any] = [result, status, _now()]
        if provider:
            sets.append("provider = ?")
            args.append(_clean_text(provider))
        args.append(task_id)
        cursor = self._db.execute(
            "UPDATE tasks SET " + ", ".join(sets) + " WHERE task_id=? AND status "
            "NOT IN ('succeeded', 'partial', 'failed', 'cancelled', 'interrupted')" + fence,
            tuple(args) + fence_args,
        )
        self._db.commit()
        if cursor.rowcount != 1:
            logger.warning("任务 %s 结果写库冲突：已结束、不存在或执行代次已变化", task_id)
            return False
        logger.info("任务 %s %s，结果 %d 字符", task_id, _STATUS_LABELS[status], len(result))
        return True

    @_serialized
    def set_error(
        self,
        task_id: str,
        error: str,
        *,
        provider: str = "",
        expected_owner: str | None = None,
        expected_attempts: int | None = None,
    ) -> bool:
        fence, fence_args = self._execution_fence(expected_owner, expected_attempts)
        record = self.get(task_id)
        if record is None:
            logger.debug("写错误跳过：任务 %s 不存在", task_id)
            return False
        if record.status in _TERMINAL_STATES:
            logger.debug("写错误跳过：任务 %s 已结束（%s）", task_id, record.status)
            return False
        sets: list[str] = ["error = ?", "status = ?", "finished_at = ?"]
        args: list[Any] = [_clean_text(error), "failed", _now()]
        if provider:
            sets.append("provider = ?")
            args.append(_clean_text(provider))
        args.append(task_id)
        cursor = self._db.execute(
            "UPDATE tasks SET " + ", ".join(sets) + " WHERE task_id=? AND status "
            "NOT IN ('succeeded', 'partial', 'failed', 'cancelled', 'interrupted')" + fence,
            tuple(args) + fence_args,
        )
        self._db.commit()
        if cursor.rowcount != 1:
            logger.warning("任务 %s 失败状态写库冲突：已结束、不存在或执行代次已变化", task_id)
            return False
        logger.info("任务 %s 已失败：%s", task_id, clip(_clean_text(error), 120) or "-")
        return True

    @_serialized
    def set_input_snapshot(self, task_id: str, original: dict, extra: dict) -> bool:
        """仅在尚未被接手的排队记录未变化时，写入输入路径快照。"""
        try:
            cursor = self._db.execute(
                "UPDATE tasks SET extra=? "
                "WHERE task_id=? AND status='queued' AND owner='' AND extra=?",
                (_json_dumps(extra), str(task_id), _json_dumps(original)),
            )
            self._db.commit()
        except Exception:
            self._db.rollback()
            raise
        return cursor.rowcount == 1

    @_serialized
    def set_audit(
        self,
        task_id: str,
        *,
        prompt_layers: list[dict] | None = None,
        final_prompt: str = "",
        expected_owner: str | None = None,
        expected_attempts: int | None = None,
    ) -> bool:
        fence, fence_args = self._execution_fence(expected_owner, expected_attempts)
        record = self.get(task_id)
        if record is None:
            logger.debug("写审计信息跳过：任务 %s 不存在", task_id)
            return False
        sets: list[str] = []
        args: list[Any] = []
        if prompt_layers is not None:
            sets.append("prompt_layers = ?")
            args.append(_json_dumps(list(prompt_layers)))
        if final_prompt:
            sets.append("final_prompt = ?")
            args.append(_prompt_text(final_prompt))
        if not sets:
            return False
        args.append(task_id)
        # 普通审计接口保留原行为；执行器的迟到审计不得改已结束或新代次记录。
        active = " AND status IN ('queued', 'running')" if fence else ""
        cursor = self._db.execute(
            "UPDATE tasks SET " + ", ".join(sets) + " WHERE task_id=?" + active + fence,
            tuple(args) + fence_args,
        )
        self._db.commit()
        if cursor.rowcount != 1:
            logger.debug("写审计信息跳过：任务 %s 不存在、已结束或执行代次已变化", task_id)
            return False
        logger.debug("任务 %s 已记录提示词分层 %d 层", task_id, len(prompt_layers or []))
        return True

    @_serialized
    def set_delivery(self, task_id: str, state: str, attempts: int = 0) -> None:
        """记录生成结果是否送到了会话。

        有意与 ``status`` 分开：生成成功和送到会话是两件事，任务页面分别展示。
        """
        self._db.execute(
            "UPDATE tasks SET delivery_state=?, delivery_attempts=? WHERE task_id=?",
            (str(state or ""), max(0, int(attempts or 0)), task_id),
        )
        self._db.commit()
        logger.debug(
            "任务 %s 投递结果：%s，尝试 %d 次", task_id, state or "-", int(attempts or 0)
        )

    @_serialized
    def claim_notification(
        self, task_id: str, max_attempts: int = 3, *, expected_attempts: int | None = None
    ) -> bool:
        """原子占用完成通知；队列传执行代次，防止旧副本占用新代次。

        终态正常释租后 owner 已清空，通知只绑定仍单调递增的 attempts。
        普通调用不传代次时保留兼容行为；重试上限与幽灵通知保护不变。
        """
        fence = ""
        fence_args: tuple[Any, ...] = ()
        if expected_attempts is not None:
            self._execution_fence("", expected_attempts)
            fence = " AND attempts=? AND status IN ('succeeded', 'partial', 'failed', 'cancelled')"
            fence_args = (expected_attempts,)
        cursor = self._db.execute(
            "UPDATE tasks SET notified=1, notify_attempts=notify_attempts+1"
            " WHERE task_id=? AND notified=0 AND notify_attempts < ?" + fence,
            (str(task_id), max(1, int(max_attempts))) + fence_args,
        )
        self._db.commit()
        # 记录不存在、未成功抢占或代次已改变时，不允许发送副作用。
        return cursor.rowcount == 1

    @_serialized
    def release_notification(
        self, task_id: str, *, expected_attempts: int | None = None
    ) -> bool:
        """释放本代次占用的通知；重试次数持续计数，旧清理不能退回新占用。"""
        fence = ""
        fence_args: tuple[Any, ...] = ()
        if expected_attempts is not None:
            self._execution_fence("", expected_attempts)
            fence = " AND attempts=? AND status IN ('succeeded', 'partial', 'failed', 'cancelled')"
            fence_args = (expected_attempts,)
        cursor = self._db.execute(
            "UPDATE tasks SET notified=0 WHERE task_id=? AND notified=1" + fence,
            (str(task_id),) + fence_args,
        )
        self._db.commit()
        return cursor.rowcount == 1

    # -- 批量子项 ----------------------------------------------------------

    @_serialized
    def seed_items(
        self,
        task_id: str,
        prompts: list[tuple[int, str]],
        *,
        expected_owner: str | None = None,
        expected_attempts: int | None = None,
    ) -> bool:
        """登记批量子项；执行器可限定父任务的当前所有者与代次。"""
        fence, fence_args = self._execution_fence(expected_owner, expected_attempts)
        rows = [
            (str(task_id), int(index), str(text or ""), "queued", "", "", _now())
            for index, text in prompts
            if str(text or "").strip()
        ]
        if fence:
            self._db.execute("BEGIN IMMEDIATE")
        try:
            if fence and self._db.execute(
                "SELECT 1 FROM tasks WHERE task_id=? AND status IN ('queued', 'running')" + fence,
                (str(task_id),) + fence_args,
            ).fetchone() is None:
                self._db.rollback()
                return False
            self._db.execute("DELETE FROM task_items WHERE task_id=?", (str(task_id),))
            self._db.executemany(
                "INSERT INTO task_items (task_id, idx, prompt, state, error, image_ref, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            self._db.commit()
        except BaseException:
            if fence:
                self._db.rollback()
            raise
        logger.debug("任务 %s 登记批量子项 %d 张", task_id, len(rows))
        return True

    @_serialized
    def set_item(
        self,
        task_id: str,
        index: int,
        state: str,
        *,
        error: str = "",
        image_ref: str = "",
        expected_owner: str | None = None,
        expected_attempts: int | None = None,
    ) -> bool:
        """更新已有子项；执行器的父任务代次失效时不再回写。"""
        fence, fence_args = self._execution_fence(expected_owner, expected_attempts)
        if fence:
            self._db.execute("BEGIN IMMEDIATE")
        try:
            if fence and self._db.execute(
                "SELECT 1 FROM tasks WHERE task_id=? AND status IN ('queued', 'running')" + fence,
                (str(task_id),) + fence_args,
            ).fetchone() is None:
                self._db.rollback()
                return False
            cursor = self._db.execute(
                "UPDATE task_items SET state=?, error=?, image_ref=?, updated_at=?"
                " WHERE task_id=? AND idx=?",
                (
                    str(state or ""),
                    _clean_text(error),
                    str(image_ref or ""),
                    _now(),
                    str(task_id),
                    int(index),
                ),
            )
            self._db.commit()
        except BaseException:
            if fence:
                self._db.rollback()
            raise
        logger.debug(
            "任务 %s 第 %d 张：%s%s",
            task_id,
            int(index) + 1,
            state or "-",
            f"（{clip(error, 80)}）" if error else "",
        )
        return cursor.rowcount == 1

    def list_items(self, task_id: str) -> list[dict]:
        key = str(task_id)
        return self.list_items_for_tasks((key,))[key]

    @_serialized
    def list_items_for_tasks(self, task_ids: Iterable[str]) -> dict[str, list[dict]]:
        """按调用方选定的任务批量读取子项，各组保留原先的编号顺序。"""
        groups: dict[str, list[dict]] = {str(task_id): [] for task_id in task_ids}
        ids = list(groups)
        # 页面最多 200 条；其他调用方也不超出旧版 SQLite 的变量数限制。
        for start in range(0, len(ids), 500):
            wanted = ids[start:start + 500]
            spots = ",".join("?" for _ in wanted)
            rows = self._db.execute(
                "SELECT task_id, idx, prompt, state, error, image_ref FROM task_items"
                f" WHERE task_id IN ({spots}) ORDER BY task_id, idx",
                wanted,
            ).fetchall()
            for row in rows:
                groups[row["task_id"]].append({
                    "index": int(row["idx"]),
                    "prompt": str(row["prompt"] or ""),
                    "state": str(row["state"] or ""),
                    "error": str(row["error"] or ""),
                    "image_ref": str(row["image_ref"] or ""),
                })
        return groups

    @_serialized
    def prune_items(self) -> int:
        """清理所属主任务已不存在的子项记录。"""
        cursor = self._db.execute(
            "DELETE FROM task_items WHERE task_id NOT IN (SELECT task_id FROM tasks)"
        )
        self._db.commit()
        return int(cursor.rowcount or 0)

    @_serialized
    def cancel(
        self,
        task_id: str,
        *,
        expected_owner: str | None = None,
        expected_attempts: int | None = None,
    ) -> bool:
        """原子取消当前任务并收束其未完成条目，失权代次不触及子项。"""
        fence, fence_args = self._execution_fence(expected_owner, expected_attempts)
        moment = _now()
        self._db.execute("BEGIN IMMEDIATE")
        try:
            cursor = self._db.execute(
                "UPDATE tasks SET status='cancelled', finished_at=? "
                "WHERE task_id=? AND status IN ('queued', 'running')" + fence,
                (moment, str(task_id)) + fence_args,
            )
            if cursor.rowcount != 1:
                self._db.rollback()
                logger.debug("取消未生效：任务 %s 不存在、已结束或执行代次已变化", task_id)
                return False
            # 父行已在本事务内取消，执行器终态门禁仍不能放开；
            # 只收束此父任务未完成的子项，已完成项及其他任务保持原样。
            self._db.execute(
                "UPDATE task_items SET state='failed', error=?, updated_at=? "
                "WHERE task_id=? AND state IN ('queued', 'running')",
                ("任务被取消", moment, str(task_id)),
            )
            self._db.commit()
        except BaseException:
            self._db.rollback()
            raise
        logger.info("任务 %s 已取消", task_id)
        return True

    @_serialized
    def requeue(
        self,
        task_id: str,
        *,
        expected_owner: str | None = None,
        expected_attempts: int | None = None,
    ) -> bool:
        """仅供调用方已明确确认尚未提交的运行任务安全重排。

        租约过期、释放或工作协程中断都不能证明未提交；这些未知任务不得用此接口。
        执行器清理时应提供原始代次；已结束任务和新代次均不会被旧执行器重排。
        """
        fence, fence_args = self._execution_fence(expected_owner, expected_attempts)
        cursor = self._db.execute(
            "UPDATE tasks SET status='queued', owner='', lease_until=0, started_at=0 "
            "WHERE task_id=? AND status='running'" + fence,
            (str(task_id),) + fence_args,
        )
        self._db.commit()
        return cursor.rowcount == 1

    @_serialized
    def interrupt_task(
        self,
        task_id: str,
        reason: str = INTERRUPTED_REASON,
        *,
        expected_owner: str,
        expected_attempts: int,
        expired_before: float | None = None,
    ) -> bool:
        """只隔离指定任务代次；过期观察还须在同条 SQL 中重检续租。"""
        fence, fence_args = self._execution_fence(expected_owner, expected_attempts)
        expiry = ""
        expiry_args: tuple[Any, ...] = ()
        if expired_before is not None:
            # 无持有者也只代表状态未知，隔离而不重新生成。
            expiry = " AND (owner='' OR lease_until<=?)"
            expiry_args = (float(expired_before),)
        text = _clean_text(reason) or INTERRUPTED_REASON
        cursor = self._db.execute(
            "UPDATE tasks SET status='interrupted', error=?, owner='', lease_until=0, "
            "finished_at=CASE WHEN finished_at=0 THEN ? ELSE finished_at END "
            "WHERE task_id=? AND status IN ('queued', 'running')" + fence + expiry,
            (text, _now(), str(task_id)) + fence_args + expiry_args,
        )
        self._db.commit()
        if cursor.rowcount == 1:
            logger.warning("任务 %s 的当前代次已中断，不会自动重发", task_id)
            return True
        return False

    @_serialized
    def mark_interrupted(
        self, reason: str = INTERRUPTED_REASON, *, owner: str = ""
    ) -> list[str]:
        """启动检查专用：保守隔离可处理的在途记录，并返回任务 ID。

        普通批量接口保留原行为；单条工作协程中断必须使用 interrupt_task。
        其他存活实例的任务不动；逐条隔离还核对观察到的所有者与代次，
        防止 SELECT 与 UPDATE 之间产生的新代次被旧观察覆盖。
        """
        now = time.time()
        text = _clean_text(reason) or INTERRUPTED_REASON
        mine = str(owner or "")
        takeable = (
            "status IN ('queued', 'running') "
            "AND (owner = '' OR owner = ? OR lease_until <= ?)"
        )
        rows = self._db.execute(
            f"SELECT task_id, owner, attempts FROM tasks WHERE {takeable} "
            "ORDER BY created_at ASC, rowid ASC",
            (mine, now),
        ).fetchall()
        marked: list[str] = []
        for row in rows:
            task_id = str(row["task_id"])
            fence, fence_args = self._execution_fence(str(row["owner"]), int(row["attempts"]))
            cursor = self._db.execute(
                "UPDATE tasks SET status='interrupted', error=?, owner='', lease_until=0, "
                "finished_at=CASE WHEN finished_at=0 THEN ? ELSE finished_at END "
                f"WHERE task_id=? AND {takeable}" + fence,
                (text, _now(), task_id, mine, now) + fence_args,
            )
            if cursor.rowcount == 1:
                marked.append(task_id)
        self._db.commit()
        if marked:
            logger.warning(
                "重启时把 %d 个在途任务标为已中断（不会自动重发）：%s",
                len(marked),
                clip(", ".join(marked[:20]), 200),
            )
        return marked

    # -- 所有者租约 --------------------------------------------------------
    # 租约只说明持有者是否仍活跃，不能证明上游尚未受理。
    # 未知 running 不允许重新执行；只有明确未提交且重排成 queued 的记录可接手。

    async def claim_record(
        self, task_id: str, owner: str, ttl_seconds: float
    ) -> TaskRecord | None:
        """原子接手排队任务，并返回本次执行代次的不可倒灌快照。

        UPDATE 与快照读取放在同一短事务中，避免读取到另一持有者的新代次。
        不使用较新 SQLite 的 RETURNING 扩展，保持现有 Python3.10+ 平台兼容。
        """
        if not owner:
            raise ValueError("owner 不能为空")
        claimed: TaskRecord | None = None
        async with self._alock():
            with self._db_lock:
                now = time.time()
                deadline = now + max(0.0, float(ttl_seconds))
                try:
                    self._db.execute("BEGIN IMMEDIATE")
                    cursor = self._db.execute(
                        "UPDATE tasks SET owner=?, lease_until=?, attempts=attempts+1, "
                        "status='running', "
                        "started_at=CASE WHEN started_at=0 THEN ? ELSE started_at END "
                        "WHERE task_id=? AND status='queued'",
                        (owner, deadline, int(now), task_id),
                    )
                    if cursor.rowcount == 1:
                        row = self._db.execute(
                            "SELECT * FROM tasks WHERE task_id=?", (task_id,)
                        ).fetchone()
                        claimed = TaskRecord.from_row(row)
                    self._db.commit()
                except Exception:
                    self._db.rollback()
                    raise
        if claimed is not None:
            logger.info(
                "任务 %s 租约已获取：持有者 %s，代次 %d，租约 %d 秒",
                task_id,
                owner,
                claimed.attempts,
                int(ttl_seconds),
            )
        else:
            logger.debug("任务 %s 没抢到租约：不在排队中或已结束", task_id)
        return claimed

    async def claim(self, task_id: str, owner: str, ttl_seconds: float) -> bool:
        """普通兼容接口：仅接手 queued；未知 running 不因过期或无主而重发。"""
        return await self.claim_record(task_id, owner, ttl_seconds) is not None

    async def heartbeat(
        self,
        task_id: str,
        owner: str,
        ttl_seconds: float,
        *,
        expected_attempts: int | None = None,
    ) -> bool:
        """续租当前持有者；提供代次时旧执行器不得续租较新的同名所有者。"""
        if not owner:
            return False
        fence, fence_args = self._execution_fence(
            owner if expected_attempts is not None else None, expected_attempts
        )
        async with self._alock():
            with self._db_lock:
                deadline = time.time() + max(0.0, float(ttl_seconds))
                cursor = self._db.execute(
                    "UPDATE tasks SET lease_until = ? "
                    "WHERE task_id = ? AND owner = ? "
                    "AND status IN ('queued', 'running')" + fence,
                    (deadline, task_id, owner) + fence_args,
                )
                self._db.commit()
                held = cursor.rowcount > 0
        logger.debug("任务 %s 续租%s：租约 %d 秒", task_id, "成功" if held else "未生效", int(ttl_seconds))
        return held

    def release_now(
        self, task_id: str, owner: str, *, expected_attempts: int | None = None
    ) -> bool:
        """同步释放当前租约；带代次时旧清理不能释放新代次。

        清理路径不 await，避免再次取消使释放步骤丢失。
        """
        if not owner:
            return False
        fence, fence_args = self._execution_fence(
            owner if expected_attempts is not None else None, expected_attempts
        )
        with self._db_lock:
            cursor = self._db.execute(
                "UPDATE tasks SET owner = '', lease_until = 0 "
                "WHERE task_id = ? AND owner = ?" + fence,
                (task_id, owner) + fence_args,
            )
            self._db.commit()
            dropped = cursor.rowcount > 0
        if dropped:
            logger.info("任务 %s 的租约已释放", task_id)
        else:
            logger.debug("任务 %s 的租约或代次不在 %s 手上，无需释放", task_id, owner)
        return dropped

    async def release(
        self, task_id: str, owner: str, *, expected_attempts: int | None = None
    ) -> None:
        """普通异步释放接口；可附带代次限定本次清理。"""
        if not owner:
            return
        async with self._alock():
            self.release_now(task_id, owner, expected_attempts=expected_attempts)

    async def stale_running(self, now: float | None = None) -> list[TaskRecord]:
        """按创建时间从早到晚返回租约已过期的运行中任务。"""
        moment = time.time() if now is None else float(now)
        async with self._alock():
            with self._db_lock:
                rows = self._db.execute(
                    "SELECT * FROM tasks WHERE status = 'running' "
                    "AND lease_until <= ? "
                    "ORDER BY created_at ASC, rowid ASC",
                    (moment,),
                ).fetchall()
        records = [TaskRecord.from_row(row) for row in rows]
        if records:
            logger.info("发现 %d 个租约已过期的运行中任务", len(records))
        return records

    async def bump_attempts(self, task_id: str) -> int:
        """增加 attempts 并返回新值；任务不存在时返回 0。"""
        async with self._alock():
            with self._db_lock:
                cursor = self._db.execute(
                    "UPDATE tasks SET attempts = attempts + 1 WHERE task_id = ?",
                    (task_id,),
                )
                if cursor.rowcount <= 0:
                    return 0
                row = self._db.execute(
                    "SELECT attempts FROM tasks WHERE task_id = ?", (task_id,)
                ).fetchone()
                attempts = int(row["attempts"]) if row else 0
        logger.debug("任务 %s 尝试次数 +1，现为 %d 次", task_id, attempts)
        return attempts

    @_serialized
    def count_active_by_user(
        self, user_id: str, kind: str = "", exclude_task_id: str = ""
    ) -> int:
        clauses = ["user_id = ?", "status IN ('queued', 'running')"]
        args: list[Any] = [user_id]
        if kind:
            clauses.append("kind = ?")
            args.append(kind)
        if exclude_task_id:
            clauses.append("task_id != ?")
            args.append(exclude_task_id)
        row = self._db.execute(
            f"SELECT COUNT(*) AS n FROM tasks WHERE {' AND '.join(clauses)}",
            tuple(args),
        ).fetchone()
        return int(row["n"] if row else 0)

    @_serialized
    def count_active_by_kind(self, kind: str) -> int:
        """统计某种类型的活跃任务；kind 为空时统计全部类型。"""
        if kind:
            row = self._db.execute(
                "SELECT COUNT(*) AS n FROM tasks WHERE kind = ? "
                "AND status IN ('queued', 'running')",
                (kind,),
            ).fetchone()
        else:
            row = self._db.execute(
                "SELECT COUNT(*) AS n FROM tasks WHERE status IN ('queued', 'running')"
            ).fetchone()
        return int(row["n"] if row else 0)

    @_serialized
    def count_active(self) -> int:
        row = self._db.execute(
            "SELECT COUNT(*) AS n FROM tasks WHERE status IN ('queued', 'running')"
        ).fetchone()
        return int(row["n"] if row else 0)

    @_serialized
    def prune_old(self, retention_hours: int) -> int:
        """清理超过 retention_hours 小时的已结束记录；0 表示全部保留。"""
        if not retention_hours:
            return 0
        cutoff = _now() - int(retention_hours) * 3600
        cur = self._db.execute(
            "DELETE FROM tasks WHERE status != 'queued' AND status != 'running' "
            "AND finished_at != 0 AND finished_at < ?",
            (cutoff,),
        )
        self._db.commit()
        removed = cur.rowcount
        # 清理是定时动作，只有真的删了东西才留一行。
        if removed:
            logger.info("清理过期任务记录 %d 条（保留 %d 小时）", removed, retention_hours)
        return removed
