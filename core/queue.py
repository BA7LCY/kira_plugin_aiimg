"""带并发限制的异步任务队列。

全局与单用户限制来自配置，在提交时检查；最多同时执行 `max_running` 个任务。
批量任务只占一个队列名额，调用方可另设上限并行处理子图。
任务状态通过 TaskStore 持久化；启动保护先把不能安全重发的在途任务标为 interrupted，
start() 只重新排入仍活跃的记录。

拒绝入队时抛出的异常只带一句普通话和一个稳定的 code；排队数、上限这类内部数字
只写进日志，不进模型看到的那句话。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from .logbook import clip, elapsed_ms
from .task_store import INTERRUPTED_REASON, TaskRecord, TaskStore, new_owner_id

logger = logging.getLogger("kira_plugin_aiimg.queue")

IMAGE_KINDS = ("generate_image", "edit_image", "generate_selfie", "generate_image_batch")

# 这几种状态意味着任务已经有结论，完成回调只该跑一次。
_FINISHED_STATES = ("succeeded", "partial", "failed", "cancelled")


class QueueFullError(RuntimeError):
    """队列已经满了，这次请求没排上。

    ``code`` 让调用方按稳定值决定怎么说，消息本身只说事实，不带数字。
    """

    code = "queue_full"

    def __init__(self, message: str = "队列已满") -> None:
        super().__init__(message)


class UserLimitError(RuntimeError):
    """同一账号手上的任务还没结束，先不加新的。"""

    code = "too_many_running"

    def __init__(self, message: str = "同时进行的任务太多") -> None:
        super().__init__(message)


class QueueClosedError(RuntimeError):
    """队列正在关闭，这次请求没有被接收。

    停止过程中的提交既不能假装成功，也不能留在排队里等下次启动。
    """

    code = "queue_closed"

    def __init__(self, message: str = "插件正在停止") -> None:
        super().__init__(message)


class QueueDuplicateError(RuntimeError):
    """拒绝重复提交，不修改已有任务。"""

    code = "already_submitted"

    def __init__(self, message: str = "任务已经入队或正在提交") -> None:
        super().__init__(message)


class QueueCancelled(Exception):
    """执行器发现任务已被取消，用它把自己停下来。"""

    code = "cancelled"

    def __init__(self, message: str = "任务已取消") -> None:
        super().__init__(message)


class NoRunnerError(RuntimeError):
    """任务类型没有注册执行器，只能按失败收尾。"""

    code = "no_runner"

    def __init__(self, message: str = "没有可用的执行器") -> None:
        super().__init__(message)


@dataclass
class QueueStats:
    running: int
    waiting: int
    total_capacity: int


class TaskQueue:
    def __init__(
        self,
        store: TaskStore,
        *,
        max_running: int = 2,
        max_queued: int = 16,
        max_user_image_tasks: int = 1,
        max_user_video_tasks: int = 1,
        retention_hours: int = 24,
        owner: str = "",
        lease_seconds: float = 0.0,
        notify_attempts: int = 3,
        notify_retry_delay: float = 20.0,
    ):
        self._store = store
        self._max_running = max(1, int(max_running))
        self._max_queued = max(0, int(max_queued))
        self._max_user_image = max(1, int(max_user_image_tasks))
        self._max_user_video = max(1, int(max_user_video_tasks))
        self._retention_hours = int(retention_hours)
        self._owner = str(owner or "")
        self._lease_seconds = max(0.0, float(lease_seconds or 0.0))
        # 过去完成回调抛错会耗掉唯一通知机会：记录仍标为已通知，图片却没送到会话。
        self._notify_attempts = max(1, int(notify_attempts))
        self._notify_retry_delay = max(0.0, float(notify_retry_delay or 0.0))
        self._queue: asyncio.Queue[tuple[TaskRecord, Callable[[TaskRecord], Awaitable[dict]]]] = (
            asyncio.Queue()
        )
        self._workers: list[asyncio.Task] = []
        self._running: dict[str, asyncio.Task] = {}
        self._retire = 0
        self._on_finished: Callable[[TaskRecord], Awaitable[None]] | None = None
        self._resume: Callable[[TaskRecord], Awaitable[dict]] | None = None
        self._closed = False
        # 只在队列项或回调仍存活时保留任务标识，避免长期积存。
        self._scheduled: set[str] = set()
        self._finishing: set[str] = set()
        self._finished: set[str] = set()
        # 重试仍由其他实例持有租约的任务。
        self._retries: dict[str, asyncio.Task] = {}
        # cancel() 启动的完成回调独立运行，取消请求不必等待通知送达。
        # 同时保存任务 ID，关停时可说明哪些图片未能发出。
        self._finishers: dict[asyncio.Task, str] = {}
        # 只有主动取消具体任务时才让工作协程继续运行。
        # 关停或事件循环收尾的取消必须向外传播，否则会被吞掉，循环无法关闭。
        self._cancelling: set[str] = set()
        # 其他实例已接管租约的任务：本机工作协程只退出，
        # 不写终态、不通知结果，由新持有者收尾。
        self._abandoned: set[tuple[str, str, int]] = set()
        # 主动取消任务不会回收工作协程名额；同一协程重新排入的任务保留已入队标记。
        self._rearmed: set[str] = set()
        # 执行器已真正开跑的任务：外部取消发生时无法确认上游是否已提交并计费，
        # 不能自动重排；尚未进入执行器的任务才允许放回队列。
        self._executing: set[tuple[str, str, int]] = set()
        # 监控工作协程池，及时补回意外退出的协程，避免长期运行后名额耗尽。
        self._supervisor: asyncio.Task | None = None
        # 启动检查（startup_guard）是否成功：检查失败时无法确认在途任务的上游状态，
        # 启动会拒绝接手，避免把可能已经生成并计费的任务再排一次。
        self._guard_failed = False

    # -- 生命周期 ----------------------------------------------------------

    async def start(self) -> None:
        """先排入仍在排队或运行的任务，再启动工作协程。"""
        if self._guard_failed:
            logger.error(
                "启动检查失败：无法确认在途任务的上游状态，队列拒绝启动，"
                "避免把可能已生成并计费的任务重复执行"
            )
            return
        runner = self._resume or self._missing_runner
        restored = self._store.list_active()
        if restored:
            logger.info("启动恢复：%d 个未完成任务等待接手", len(restored))
            # 只为前若干条逐条说明，任务再多也只占一行日志。
            for record in restored[:20]:
                logger.info(
                    "恢复任务 %s：类型 %s，原状态 %s，此前已尝试 %d 次",
                    record.task_id,
                    record.kind,
                    record.status,
                    record.attempts,
                )
        skipped = [
            record.task_id for record in restored if record.status == "interrupted"
        ]
        if skipped:
            logger.warning(
                "启动跳过 %d 个已中断的任务，不会自动重发：%s",
                len(skipped),
                clip(", ".join(skipped[:20]), 200),
            )
        for record in restored:
            if record.status == "interrupted":
                # 上一个进程放弃过这条任务，上游可能已经计费：保持终态。
                continue
            # 任务归属由租约决定：其他实例仍在执行时，本机抢不到租约就暂不接手。
            if record.task_id not in self._scheduled:
                self._scheduled.add(record.task_id)
                self._queue.put_nowait((record, runner))

        for _ in range(self._max_running):
            self._workers.append(asyncio.create_task(self._worker_loop()))
        self._supervisor = asyncio.create_task(self._supervise())
        logger.info(
            "队列启动：%d 个工作线程，排队上限 %d 个",
            self._max_running,
            self._max_queued,
        )

    def startup_guard(self, reason: str = INTERRUPTED_REASON) -> list[str]:
        """将上个进程遗留、不能安全重发的在途任务标为终态。

        在 start() 前、尚未开始接手任务时调用一次。重启无法判断上游是否已生成
        并计费，所以这些记录标为 interrupted，而不是再次发送。
        其他存活实例持有的任务交给原实例；只处理无人持有、本实例持有或租约过期的记录。

        返回本次标记的任务 ID，按创建时间从早到晚排列。
        """
        try:
            marked = self._store.mark_interrupted(reason, owner=self._owner)
        except Exception:
            logger.exception("启动检查失败：在途任务没能标为已中断")
            self._guard_failed = True
            return []
        if marked:
            logger.warning(
                "启动时把 %d 个在途任务标为已中断，不会自动重发：%s",
                len(marked),
                clip(", ".join(marked[:20]), 200),
            )
        return marked

    async def stop(self) -> None:
        self._closed = True
        if self._supervisor is not None:
            self._supervisor.cancel()
            await asyncio.gather(self._supervisor, return_exceptions=True)
            self._supervisor = None
        for retry in list(self._retries.values()):
            retry.cancel()
        if self._retries:
            await asyncio.gather(*self._retries.values(), return_exceptions=True)
        self._retries.clear()
        # 先停工作协程：关停中刚完成的任务不能再悄悄启动未经标记或取消的完成回调。
        workers = list(self._workers)
        for worker in workers:
            worker.cancel()
        if workers:
            await asyncio.gather(*workers, return_exceptions=True)
        self._workers.clear()
        # 先标记再取消：没发出的图片必须留下可见原因，不能让投递结果为空。
        self._mark_interrupted_deliveries()
        for finisher in list(self._finishers):
            finisher.cancel()
        if self._finishers:
            await asyncio.gather(*list(self._finishers), return_exceptions=True)
        self._finishers.clear()
        self._rearmed.clear()
        logger.info("队列已停止")

    def on_finished(self, callback: Callable[[TaskRecord], Awaitable[None]]) -> None:
        self._on_finished = callback

    def on_resume(self, callback: Callable[[TaskRecord], Awaitable[dict]]) -> None:
        """注册重启后恢复磁盘任务时使用的执行器。"""
        self._resume = callback

    def apply_limits(
        self,
        *,
        max_running: int | None = None,
        max_queued: int | None = None,
        max_user_image_tasks: int | None = None,
        max_user_video_tasks: int | None = None,
        retention_hours: int | None = None,
    ) -> None:
        """更新上限，不打断正在执行的任务。

        降低 ``max_running`` 时，多余工作协程完成手头任务再退出，不取消在途任务。
        """
        if max_queued is not None:
            self._max_queued = max(0, int(max_queued))
        if max_user_image_tasks is not None:
            self._max_user_image = max(1, int(max_user_image_tasks))
        if max_user_video_tasks is not None:
            self._max_user_video = max(1, int(max_user_video_tasks))
        if retention_hours is not None:
            self._retention_hours = int(retention_hours)
        if max_running is not None:
            target = max(1, int(max_running))
            self._workers = [worker for worker in self._workers if not worker.done()]
            live = len(self._workers)
            if target > live:
                for _ in range(target - live):
                    self._workers.append(asyncio.create_task(self._worker_loop()))
            elif target < live:
                self._retire += live - target
            self._max_running = target
        logger.info(
            "队列参数调整：工作线程 %d 个，排队上限 %d 个，"
            "单用户图片 %d 个，单用户视频 %d 个，记录保留 %d 小时",
            self._max_running,
            self._max_queued,
            self._max_user_image,
            self._max_user_video,
            self._retention_hours,
        )

    # -- 提交任务 ----------------------------------------------------------

    def is_scheduled(self, task_id: str) -> bool:
        """判断任务是否已排队或正在执行，不保留已结束任务的 ID。"""
        return task_id in self._scheduled

    async def submit(
        self,
        record: TaskRecord,
        runner: Callable[[TaskRecord], Awaitable[dict]],
        *,
        is_batch: bool = False,
    ) -> str:
        if record.task_id in self._scheduled:
            raise QueueDuplicateError()
        fresh = self._store.get(record.task_id)
        if fresh is not None and (fresh.status != "queued" or fresh.owner):
            raise QueueDuplicateError()
        if self._closed:
            raise QueueClosedError()
        active = self._store.count_active()
        if self._max_queued and active > self._max_queued:
            # 人数只留在日志里；给用户的那句话不报数字。
            logger.info(
                "拒绝入队 %s：队列已满，当前未结束 %d 个，上限 %d 个",
                record.task_id,
                active,
                self._max_queued,
            )
            raise QueueFullError("队列已满")
        if record.user_id:
            if record.kind == "generate_video":
                limit = self._max_user_video
                current = self._store.count_active_by_user(
                    record.user_id, "generate_video", exclude_task_id=record.task_id
                )
                label = "视频任务"
            else:
                limit = self._max_user_image
                current = self._store.count_active_by_user(
                    record.user_id, "", exclude_task_id=record.task_id
                ) - self._store.count_active_by_user(
                    record.user_id, "generate_video", exclude_task_id=record.task_id
                )
                label = "图片任务"
            if current >= limit:
                logger.info(
                    "拒绝入队 %s：用户 %s 已有 %d 个%s在跑，上限 %d 个",
                    record.task_id,
                    record.user_id,
                    current,
                    label,
                    limit,
                )
                raise UserLimitError("同时进行的任务太多")
        self._scheduled.add(record.task_id)
        self._queue.put_nowait((record, runner))
        logger.info(
            "入队任务 %s：类型 %s，用户 %s，提供方 %s，链路 %s，排队 %d，运行 %d",
            record.task_id,
            record.kind,
            record.user_id or "-",
            record.provider or "-",
            ",".join(record.chain or []) or "-",
            self._queue.qsize(),
            max(0, self._store.count_active() - self._queue.qsize()),
        )
        return record.task_id

    async def cancel(self, task_id: str) -> bool:
        if not self._store.cancel(task_id):
            logger.info("取消任务 %s 未生效：任务已结束或不存在", task_id)
            return False
        running = self._running.get(task_id)
        if running is not None and not running.done():
            logger.info("取消任务 %s：正在执行，通知它停下", task_id)
            self._cancelling.add(task_id)
            running.cancel()
            # 让工作协程先完成取消清理，再让调用方轮询状态。
            await asyncio.sleep(0)
        else:
            cancelled = self._store.get(task_id)
            if cancelled is not None:
                # 不等待回调：带重试的会话投递可能耗时数分钟，不能拖住 HTTP 取消请求。
                self._schedule_finish(cancelled)
                await asyncio.sleep(0)
        logger.info("取消任务 %s 已生效", task_id)
        return True

    def _schedule_finish(self, record: TaskRecord) -> None:
        """每条任务最多安排一个独立的完成回调任务。

        完成回调将生成结果送到会话，重试加配置超时可能耗时数分钟；
        取消请求和工作协程名额都不应等待它。

        在回调启动前预占任务 ID，避免排队期间取消与工作协程随后取到
        已取消记录时各启动一个回调，造成重复通知。
        """
        task_id = record.task_id
        if record.status not in _FINISHED_STATES:
            return
        if task_id in self._finishing or task_id in self._finished:
            return
        self._finishing.add(task_id)
        task = asyncio.create_task(self._finish(record))
        self._finishers[task] = task_id
        task.add_done_callback(self._forget_finisher)

    def _forget_finisher(self, task: asyncio.Task) -> None:
        self._finishers.pop(task, None)

    def _mark_interrupted_deliveries(self) -> None:
        """记录图片因插件停止而未发出。

        只标记尚无投递结果的任务；已送达或已记录失败的任务保留原状态。
        重启后有意不补发，因此这条标记是用户判断投递结果的依据。
        """
        for task_id in list(self._finishers.values()):
            try:
                record = self._store.get(task_id)
            except Exception:
                logger.exception("任务 %s 的投递状态读取失败", task_id)
                continue
            if record is None or record.delivery_state:
                continue
            try:
                self._store.set_delivery(task_id, "interrupted", 0)
            except Exception:
                logger.exception("任务 %s 的投递状态写库失败", task_id)
                continue
            logger.info("任务 %s 的完成通知随插件停止中断，已标记为未发出", task_id)

    # -- 队列统计 ----------------------------------------------------------

    def stats(self) -> QueueStats:
        # 按实际执行任务的工作协程计数；用活跃记录数减排队数，
        # 曾会在全部工作协程退出后仍误报运行名额。
        return QueueStats(
            running=len(self._running),
            waiting=self._queue.qsize(),
            total_capacity=self._max_queued,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "max_running": self._max_running,
            "max_queued": self._max_queued,
            "waiting": self._queue.qsize(),
            "running": len(self._running),
            "recent": [
                record.to_dict() for record in self._store.list_recent(limit=50)
            ],
        }

    # -- 工作协程 ----------------------------------------------------------

    async def _supervise(self) -> None:
        """保持工作协程池大小符合配置。

        适配器或重载仍可能意外取消工作任务；若不补回，协程池会持续缩小。
        只有一个名额时，所有任务可能一直排队，直到机器人重启。
        """
        while not self._closed:
            await asyncio.sleep(1.0)
            if self._closed:
                return
            live = [worker for worker in self._workers if not worker.done()]
            dead = len(self._workers) - len(live)
            self._workers = live
            missing = max(0, self._max_running - len(live))
            if dead:
                logger.warning("工作线程少了 %d 个，补回 %d 个", dead, missing)
            for _ in range(missing):
                self._workers.append(asyncio.create_task(self._worker_loop()))

    async def _worker_loop(self) -> None:
        while not self._closed:
            if self._retire > 0:
                self._retire -= 1
                break
            record, runner = await self._queue.get()
            try:
                await self._run_one(record, runner)
            except asyncio.CancelledError:
                if self._closed:
                    raise
                if record.task_id in self._cancelling:
                    # 用户取消的是这一条任务，工作线程本身还要继续接活。
                    logger.info("任务 %s 已停下，工作线程继续待命", record.task_id)
                else:
                    # 既非关停，也非用户取消：先把任务放回队列交给替补工作协程，再让当前协程退出。
                    # 吞掉取消异常会让 asyncio.run 一直无法返回。
                    self._requeue_interrupted(record, runner)
                    raise
            except Exception:
                logger.exception("工作线程处理任务 %s 时出错", record.task_id)
            finally:
                if record.task_id in self._rearmed:
                    # 重试仍持有队列名额，其工作协程结束时再清理记录。
                    self._rearmed.discard(record.task_id)
                else:
                    self._scheduled.discard(record.task_id)
                    self._finished.discard(record.task_id)
                self._cancelling.discard(record.task_id)
                self._queue.task_done()

    def _requeue_interrupted(
        self,
        record: TaskRecord,
        runner: Callable[[TaskRecord], Awaitable[dict]],
        *,
        expected_owner: str | None = None,
        expected_attempts: int | None = None,
    ) -> None:
        """仅处理本次执行；确认尚未进入执行器才可安全重排。"""
        task_id = record.task_id
        try:
            current = self._store.get(task_id)
            if current is None:
                return
            if expected_owner is not None and expected_attempts is not None:
                generation = (task_id, expected_owner, expected_attempts)
                if (current.owner, current.attempts) != (expected_owner, expected_attempts):
                    return
                if generation in self._executing:
                    self._store.interrupt_task(
                        task_id,
                        INTERRUPTED_REASON,
                        expected_owner=expected_owner,
                        expected_attempts=expected_attempts,
                    )
                    return
                if current.status != "running" or not self._store.requeue(
                    task_id,
                    expected_owner=expected_owner,
                    expected_attempts=expected_attempts,
                ):
                    return
                fresh = self._store.get(task_id)
            elif expected_owner is None and expected_attempts is None:
                # 尚未取得代次时，只能保留仍未执行的 queued，不接手未知 running。
                if current.status != "queued":
                    return
                fresh = current
            else:
                raise ValueError("expected_owner 与 expected_attempts 必须一起提供")
            if fresh is None or self._closed or task_id in self._rearmed:
                return
            self._rearmed.add(task_id)
            self._scheduled.add(task_id)
            self._queue.put_nowait((fresh, runner))
            logger.warning("任务 %s 尚未进入执行器，已安全放回队列", task_id)
        except Exception:
            logger.exception("任务 %s 的单条中断处理失败", task_id)

    async def _run_one(
        self,
        record: TaskRecord,
        runner: Callable[[TaskRecord], Awaitable[dict]],
    ) -> None:
        task_id = record.task_id
        fresh = self._store.get(task_id)
        if fresh is None:
            return
        heartbeat: asyncio.Task | None = None
        generation: tuple[str, str, int] | None = None
        current_task = asyncio.current_task()
        try:
            if fresh.status == "interrupted":
                logger.info("跳过任务 %s：已标为中断，不会自动重发", task_id)
                return
            if fresh.status in _FINISHED_STATES:
                if fresh.attempts == record.attempts:
                    self._schedule_finish(fresh)
                return
            # 更新和快照取回在同一短事务中完成，不从新的 owner/attempts 回填旧执行器。
            claimed = await self._claim(task_id)
            if claimed is None:
                holder = self._store.get(task_id)
                if holder is None or holder.status == "interrupted":
                    return
                if holder.status == "running" and self._quarantine_expired(holder):
                    return
                if holder.status in ("queued", "running"):
                    self._schedule_retry(holder, runner, self._lease_wait(holder))
                elif holder.status in _FINISHED_STATES and holder.attempts == record.attempts:
                    self._schedule_finish(holder)
                return
            fresh = claimed
            generation = (task_id, fresh.owner, fresh.attempts)
            if current_task is not None:
                self._running[task_id] = current_task
            if self._owner:
                heartbeat = asyncio.create_task(
                    self._heartbeat(task_id, fresh.owner, fresh.attempts, current_task)
                )
            await self._execute(fresh, runner)
        except asyncio.CancelledError:
            # 先用仍持有的代次处理本条记录，再释租；worker 外层不能读新代次来补写。
            if generation is not None:
                self._requeue_interrupted(
                    fresh,
                    runner,
                    expected_owner=generation[1],
                    expected_attempts=generation[2],
                )
            else:
                self._requeue_interrupted(record, runner)
            raise
        finally:
            if generation is not None and generation in self._abandoned:
                self._requeue_interrupted(
                    fresh,
                    runner,
                    expected_owner=generation[1],
                    expected_attempts=generation[2],
                )
            if self._running.get(task_id) is current_task:
                self._running.pop(task_id, None)
            if heartbeat is not None:
                heartbeat.cancel()
            if generation is not None:
                try:
                    # 同步清理在 await 前完成；即使同名 owner 已进入新代次也不会误释租。
                    self._store.release_now(
                        task_id, generation[1], expected_attempts=generation[2]
                    )
                except Exception:
                    logger.exception("任务 %s 的本代次租约释放失败", task_id)
                self._abandoned.discard(generation)
                self._executing.discard(generation)
            if heartbeat is not None:
                await asyncio.gather(heartbeat, return_exceptions=True)

    def _lease_wait(self, holder: TaskRecord | None) -> float:
        """再次观察其他实例持有的记录前，需要等待的秒数。"""
        if holder is None or not holder.lease_until:
            return 5.0
        remaining = float(holder.lease_until) - time.time() + 1.0
        return max(5.0, min(300.0, remaining))

    def _quarantine_expired(self, holder: TaskRecord) -> bool:
        """过期或无主的 running 状态未知，只按观察代次隔离，不重新生成。"""
        moment = time.time()
        if holder.owner and holder.lease_until > moment:
            return False
        return self._store.interrupt_task(
            holder.task_id,
            INTERRUPTED_REASON,
            expected_owner=holder.owner,
            expected_attempts=holder.attempts,
            expired_before=moment,
        )

    def _schedule_retry(
        self,
        record: TaskRecord,
        runner: Callable[[TaskRecord], Awaitable[dict]],
        delay: float,
    ) -> None:
        """观察仍活跃的租约；只有明确 queued 的记录可以重新排入。"""
        task_id = record.task_id
        if self._closed or task_id in self._retries:
            return

        async def retry() -> None:
            wait = delay
            try:
                while not self._closed:
                    await asyncio.sleep(wait)
                    if self._closed:
                        return
                    current = self._store.get(task_id)
                    if current is None or current.status not in ("queued", "running"):
                        return
                    if current.status == "running":
                        if self._quarantine_expired(current):
                            return
                        # 可能刚续租或换代；重新观察，而不是按旧期限重新生成。
                        wait = self._lease_wait(self._store.get(task_id))
                        continue
                    if task_id in self._scheduled:
                        return
                    self._scheduled.add(task_id)
                    self._queue.put_nowait((current, runner))
                    logger.info("任务 %s 已明确重新排队，准备接手", task_id)
                    return
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("任务 %s 的租约观察失败", task_id)
            finally:
                self._retries.pop(task_id, None)

        self._retries[task_id] = asyncio.create_task(retry())

    async def _claim(self, task_id: str) -> TaskRecord | None:
        # 旧单实例模式不启用共享租约，但仍分配内部 owner，使重排后旧 fence 立即失效。
        owner = self._owner or new_owner_id()
        ttl = self._lease_seconds if self._owner else 0.0
        return await self._store.claim_record(task_id, owner, ttl)

    async def _heartbeat(
        self,
        task_id: str,
        owner: str,
        attempts: int,
        worker: asyncio.Task | None,
    ) -> None:
        generation = (task_id, owner, attempts)
        interval = max(5.0, self._lease_seconds / 3) if self._lease_seconds else 15.0
        renewals = 0
        while True:
            await asyncio.sleep(interval)
            try:
                held = await self._store.heartbeat(
                    task_id, owner, self._lease_seconds, expected_attempts=attempts
                )
            except Exception:
                logger.exception("任务 %s 的本代次续租失败", task_id)
                self._abandoned.add(generation)
                if worker is not None and not worker.done():
                    worker.cancel()
                return
            if not held:
                logger.warning("任务 %s 的执行代次已失效，本机停止执行", task_id)
                self._abandoned.add(generation)
                if worker is not None and not worker.done():
                    worker.cancel()
                return
            renewals += 1
            if renewals == 1:
                logger.info("任务 %s 续租成功：租约延长 %d 秒", task_id, int(self._lease_seconds))
            else:
                logger.debug("任务 %s 第 %d 次续租成功", task_id, renewals)

    def _generation_record(self, task_id: str, owner: str, attempts: int) -> TaskRecord | None:
        current = self._store.get(task_id)
        if current is not None and (current.owner, current.attempts) == (owner, attempts):
            return current
        return None

    async def _execute(
        self,
        fresh: TaskRecord,
        runner: Callable[[TaskRecord], Awaitable[dict]],
    ) -> None:
        task_id, owner, attempts = fresh.task_id, fresh.owner, fresh.attempts
        generation = (task_id, owner, attempts)
        if not owner or attempts < 1:
            return
        current = self._generation_record(task_id, owner, attempts)
        if current is None:
            return
        if current.status in _FINISHED_STATES:
            self._schedule_finish(current)
            return
        if current.status != "running":
            return
        if not self._store.set_status(
            task_id,
            "running",
            started_at=current.started_at or int(time.time()),
            expected_owner=owner,
            expected_attempts=attempts,
        ):
            return
        fresh = current
        started = time.monotonic()
        logger.info(
            "开始执行任务 %s：类型 %s，提供方 %s，尺寸 %s，排队 %d",
            task_id, fresh.kind, fresh.provider or "-", fresh.size or "-", self._queue.qsize(),
        )
        self._executing.add(generation)
        try:
            result = await runner(fresh)
        except QueueCancelled:
            current = self._generation_record(task_id, owner, attempts)
            if current is None:
                return
            if current.status in _FINISHED_STATES:
                self._schedule_finish(current)
            elif self._store.cancel(task_id, expected_owner=owner, expected_attempts=attempts):
                current = self._generation_record(task_id, owner, attempts)
                if current is not None:
                    self._schedule_finish(current)
            return
        except asyncio.CancelledError:
            if generation in self._abandoned:
                logger.warning("任务 %s 的本代次已放弃，不写结果或通知", task_id)
                return
            current = self._generation_record(task_id, owner, attempts)
            if current is None:
                # 代次失效只禁止回写，不能吞掉调用方的外部取消。
                raise
            if current.status in _FINISHED_STATES:
                self._schedule_finish(current)
                return
            logger.info("任务 %s 的本代次被中断，不会自动重发", task_id)
            raise
        except Exception as exc:
            if generation in self._abandoned:
                return
            current = self._generation_record(task_id, owner, attempts)
            if current is None:
                return
            if current.status in _FINISHED_STATES:
                self._schedule_finish(current)
                return
            if not self._store.set_error(
                task_id, str(exc), provider=fresh.provider,
                expected_owner=owner, expected_attempts=attempts,
            ):
                return
            logger.warning("任务 %s 执行失败，用时 %d 毫秒：%s", task_id, elapsed_ms(started), exc)
            current = self._generation_record(task_id, owner, attempts)
            if current is not None:
                self._schedule_finish(current)
            return

        if generation in self._abandoned:
            return
        current = self._generation_record(task_id, owner, attempts)
        if current is None:
            return
        if current.status in _FINISHED_STATES:
            self._schedule_finish(current)
            return
        if current.status != "running":
            return
        succeeded_provider = ""
        if isinstance(result, dict):
            succeeded_provider = str(result.get("provider") or "").strip()
        try:
            committed = self._store.set_result(
                task_id,
                json.dumps(result, ensure_ascii=False),
                provider=succeeded_provider or current.provider,
                expected_owner=owner,
                expected_attempts=attempts,
            )
        except Exception as exc:
            logger.exception("任务 %s 的本代次结果写库失败", task_id)
            try:
                committed = self._store.set_error(
                    task_id, f"结果写入失败：{exc}", provider=current.provider,
                    expected_owner=owner, expected_attempts=attempts,
                )
            except Exception:
                logger.exception("任务 %s 的失败状态也写不进数据库，保持原状待隔离", task_id)
                return
        if not committed:
            return
        current = self._generation_record(task_id, owner, attempts)
        if current is None:
            return
        logger.info(
            "任务 %s 结束：状态 %s，用时 %d 毫秒，提供方 %s",
            task_id, current.status, elapsed_ms(started), current.provider or "-",
        )
        self._schedule_finish(current)

    async def _finish(self, record: TaskRecord) -> None:
        task_id = record.task_id
        expected_attempts = record.attempts
        validated_generation = False
        try:
            if record.status not in _FINISHED_STATES:
                return
            attempt = 0
            while True:
                current = self._store.get(task_id)
                if current is None or current.attempts != expected_attempts:
                    return
                if current.status not in _FINISHED_STATES:
                    return
                record = current
                validated_generation = True
                try:
                    first = self._store.claim_notification(
                        task_id, self._notify_attempts, expected_attempts=expected_attempts
                    )
                except Exception:
                    # 通知许可无法确认时按 fail-closed 处理：不执行发送副作用，
                    # 避免给一条库中已不存在或状态未知的任务发消息。留待人工补发。
                    logger.exception("任务 %s 的完成通知标记写库失败，跳过本次通知", task_id)
                    return
                if not first:
                    # 其他实例已完成并通知，本机队列里只剩旧副本；
                    # 或回调已经用尽允许的尝试次数。
                    logger.info("任务 %s 的完成通知已经发过，跳过", task_id)
                    return
                if self._on_finished is None:
                    return
                try:
                    await self._on_finished(record)
                    return
                except asyncio.CancelledError:
                    # 停机或循环收尾：标记留在「已通知」，重启后不会隔很久补发。
                    raise
                except Exception:
                    logger.exception("任务 %s 的完成回调出错", task_id)
                attempt += 1
                if attempt >= self._notify_attempts or self._closed:
                    logger.error(
                        "任务 %s 的通知重试已用尽（%d 次），需要人工补发",
                        task_id,
                        attempt,
                    )
                    return
                delay = self._notify_retry_delay * attempt
                logger.warning(
                    "任务 %s 的通知 %.0f 秒后重试（第 %d 次）", task_id, delay, attempt
                )
                await asyncio.sleep(delay)
                if self._closed:
                    return
                try:
                    if not self._store.release_notification(
                        task_id, expected_attempts=expected_attempts
                    ):
                        # 另一个实例已经接手这条任务，交给它去通知。
                        return
                except Exception:
                    logger.exception("任务 %s 的通知标记退回失败", task_id)
                    return
        finally:
            self._finishing.discard(task_id)
            if validated_generation:
                if record.status in _FINISHED_STATES and task_id in self._scheduled:
                    self._finished.add(task_id)
                else:
                    self._finished.discard(task_id)

    @staticmethod
    async def _missing_runner(record: TaskRecord) -> dict:
        logger.warning("任务 %s 没有可用的执行器：类型 %s", record.task_id, record.kind)
        raise NoRunnerError("没有可用的执行器")
