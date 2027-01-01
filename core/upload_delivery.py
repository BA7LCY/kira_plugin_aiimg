"""AIIMG original-file boundary and delivery accounting for the shared uploader."""
from __future__ import annotations

import asyncio
import hashlib
import os
import stat
from pathlib import Path

from .delivery import DeliveryResult
from .upload_queue import UploadQueue, policy
from .upload_transport import UnknownUpload, UploadError, valid_url


VIDEO = (".mp4", ".webm", ".mov")


def snapshot(cfg):
    if not isinstance(cfg, dict) or cfg.get("enabled") is not True:
        return {}
    try:
        return {"upload_route": policy(cfg)}
    except (KeyError, ValueError, TypeError):
        # A malformed link configuration must never result in a raw image.
        return {"upload_route": {"delivery_mode": cfg.get("delivery"), "upload_target": ""}}


def original(root, filename):
    path = Path(filename).absolute()
    relative = path.relative_to(root.absolute())
    parts = relative.parts
    if not ((len(parts) == 2 and parts[0] in {"gallery", "recovered"}) or
            (len(parts) == 3 and parts[0] == "flow-tools")):
        raise UploadError("不是可投递的生成原图")
    if path.resolve() != root.resolve() / relative or path.is_symlink():
        raise UploadError("原图路径无效")
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 128 * 1024 * 1024:
        raise UploadError("原图大小或类型无效")
    identity = hashlib.sha256(os.fsencode(relative.as_posix())).hexdigest()

    def read():
        with path.open("rb") as stream:
            now = os.fstat(stream.fileno())
            if not os.path.samestat(info, now) or now.st_mtime_ns != info.st_mtime_ns:
                raise UploadError("本地原图已变化")
            data = stream.read(info.st_size + 1)
            if len(data) != info.st_size:
                raise UploadError("原图读取不完整")
            return data

    return identity, read, info.st_size


class ImageUploads:
    def __init__(self, root, config, log, *, gallery_lookup=None):
        self.gallery_lookup = gallery_lookup
        self.root, self.config, self.log = root, config, log
        self.queue = UploadQueue(root, config, log)
        self.tasks = set()
        self.history = set()
        self.closed = False

    def refresh_limits(self):
        if not self.queue.pending:
            self.queue.slots = asyncio.Semaphore(self.config().get("concurrency", 2))
        else:
            for pending in tuple(self.queue.pending.values()):
                pending.add_done_callback(self._refresh_if_idle)

    def _refresh_if_idle(self, _task):
        if not self.queue.pending and not self.closed:
            self.refresh_limits()

    def spawn(self, work, key=None):
        if self.closed or len(self.tasks) >= self.queue.capacity or key in self.history:
            work.close()
            return False
        if key is not None:
            self.history.add(key)
        task = asyncio.create_task(work)
        self.tasks.add(task)

        def finished(done):
            self.tasks.discard(done)
            self.history.discard(key)
            if not done.cancelled() and done.exception() is not None:
                self.log.warning("后台投递未完成，类型=%s", type(done.exception()).__name__)

        task.add_done_callback(finished)
        return True

    async def close(self):
        self.closed = True
        pending = tuple(self.tasks)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await self.queue.close()

    def _gallery_prompt(self, filename, sid, task_id):
        if not self.gallery_lookup or not sid or not task_id:
            return ""
        row = self.gallery_lookup(filename, sid=sid)
        if not row:
            return ""
        source = str(row.get("task_id") or "")
        parent, _, index = source.rpartition("-")
        if source != task_id and not (parent == task_id and index.isdigit()):
            return ""
        return str(row.get("prompt") or "").strip()

    async def _one(self, filename, route, sid, task_id):
        try:
            identity, read, size = await asyncio.to_thread(original, self.root, filename)
            prompt = ""
            if route.get("gallery_prompt"):
                prompt = await asyncio.to_thread(self._gallery_prompt, filename, sid, task_id)
            future = self.queue.schedule(identity, route.get("upload_target"), read, size=size, prompt=prompt)
            link = await asyncio.shield(future)
            return valid_url(link)
        except UnknownUpload:
            return None
        except Exception as exc:
            self.log.warning("原图上传失败，类型=%s", type(exc).__name__)
            return ""

    async def process(self, paths, route, send=None, *, sid="", task_id=""):
        target = route.get("upload_target")
        links = await asyncio.gather(*(self._one(path, route, sid, task_id) for path in paths))
        if send is None:
            return
        sent = attempts = 0
        unknown = False
        for link in links:
            if not link:
                continue
            try:
                if snapshot(self.config()).get("upload_route", {}).get("upload_target") != target:
                    break
                report = await send(link)
                attempts += report.attempts
                if report.unknown:
                    unknown = True
                elif report:
                    sent += 1
            except Exception:
                unknown = True
        facts = {
            "delivery_mode": "link", "count": str(len(paths)),
            "uploaded_count": str(sum(bool(link) for link in links)),
            "upload_failed": str(links.count("")), "upload_unknown": str(links.count(None)),
        }
        return DeliveryResult(sent == len(paths), attempts, sent=sent, total=len(paths), unknown=unknown), facts


def failure_message(facts, report):
    if report.unknown:
        return "链接发送结果未确认，可能已经送达，不重复发送。"
    if int(facts["upload_unknown"]):
        return "原图已保存，部分上传结果未确认，未重复上传。"
    if int(facts["upload_failed"]):
        return "原图已保存，上传失败，请检查上传配置及服务状态。"
    return "原图已上传，但链接未能全部送达。"


def link_hint(facts):
    return (
        f"已生成 {facts['count']} 张，生成失败 {facts.get('failed_count', '0')} 张。"
        f"上传成功 {facts['uploaded_count']} 张，上传失败 {facts['upload_failed']} 张，"
        f"上传结果未确认 {facts['upload_unknown']} 张；链接确认送达 {facts.get('sent_count', '0')} 条。"
        + ("部分发送未确认，可能已送达。" if facts.get('delivery') == 'unknown' else "")
        + ("上传失败请提示检查上传配置或图床服务。" if int(facts["upload_failed"]) else "")
        + "按实际结果自然回复，上传与发送失败要区分，不要声称未确认的链接已送达。"
        "不描述画面，不写链接、不重发、不重新生成。"
    )
