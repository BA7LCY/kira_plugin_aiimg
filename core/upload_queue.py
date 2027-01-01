"""按原图标识合并并发上传，持久记录独立于业务任务和可移植备份。"""

import asyncio
import hashlib
import json
import secrets
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote_plus, urlsplit

from .upload_transport import Retryable, UnknownUpload, UploadError, options, upload, valid_url, validate

MASK = "••••••••"
HTTP_EDITABLE = ("auth_value", "headers", "params")
PRIVATE = (*HTTP_EDITABLE, "access_key", "secret_key")


def public_config(config):
    values = config.get("upload", {})
    for key in PRIVATE:
        if values.get(key):
            values[key] = MASK
    return config


def editable_config(masked, current):
    """只在已鉴权的控制台响应副本中回填 HTTP 字段，不改通用掩码或面板缓存。"""
    values = masked.get("upload")
    source = (current or {}).get("upload")
    if isinstance(values, dict) and isinstance(source, dict):
        for key in HTTP_EDITABLE:
            if isinstance(source.get(key), str):
                values[key] = source[key]
    return masked


def merge_config(incoming, current):
    previous = current.get("upload", {})
    value = incoming.get("upload", previous)
    if not isinstance(value, dict):
        raise ValueError("上传配置需为对象")
    values = dict(value)
    for key in PRIVATE:
        unchanged_http = key in HTTP_EDITABLE and values.get(key) and values[key] == previous.get(key)
        if values.get(key) == MASK or unchanged_http:
            address = "endpoint" if key in ("access_key", "secret_key") else "url"
            if (
                not isinstance(values.get(address, ""), str)
                or urlsplit(values.get(address, ""))[:2] != urlsplit(previous.get(address, ""))[:2]
            ):
                raise ValueError("更换上传服务地址时请重新填写或清空对应凭据和额外参数")
            values[key] = previous.get(key, "")
    return {**incoming, "upload": values}


def safe_link(link, cfg):
    """Never publish an echoed authorization value, even inside a URL."""
    try:
        decoded = unquote_plus(valid_url(link))
    except UploadError:
        raise UnknownUpload("未取得有效的图片链接") from None
    values = [cfg.get(k, "") for k in ("auth_value", "access_key", "secret_key")]
    if cfg.get("backend") == "http":
        for field in ("headers", "params"):
            values.extend(json.loads(cfg.get(field) or "{}").values())
    for value in values:
        if value and any(len(part) >= 6 and part in decoded for part in (value, value.split(" ")[-1])):
            raise UnknownUpload("图片链接包含受保护的配置值，未发送")
    return link


def prompt_fields(cfg):
    if cfg.get("backend") != "http" or cfg.get("format") != "multipart":
        return {}
    return {k: v for k, v in options(cfg, "params").items() if "{{prompt}}" in v}


def destination(cfg):
    keys = (
        ("endpoint", "bucket", "prefix", "public_url", "region")
        if cfg["backend"] == "s3"
        else ("url", "link_prefix")
    )
    parts = [cfg["backend"], *(cfg[k] for k in keys)]
    fields = prompt_fields(cfg)
    if fields:
        parts.append(sorted(fields.items()))
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def policy(cfg):
    if not cfg.get("enabled"):
        return {"delivery_mode": "image", "upload_target": ""}
    route = {"delivery_mode": cfg["delivery"], "upload_target": destination(cfg)}
    if prompt_fields(cfg):
        route["gallery_prompt"] = True
    return route


class UploadQueue:
    def __init__(self, root, config, log, *, transport=upload, capacity=64):
        self.path = Path(root) / "upload-results.sqlite3"
        self.config, self.log, self.transport = config, log, transport
        self.capacity = capacity
        self.pending = {}
        self.buffered = 0
        self.closed = False
        limit = config().get("concurrency", 2)
        self.slots = asyncio.Semaphore(limit if type(limit) is int and 1 <= limit <= 8 else 2)

    def _record(self, identity, target, state=None, url=""):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS uploads (id TEXT, target TEXT, state TEXT, url TEXT, "
                "updated REAL, PRIMARY KEY(id,target))"
            )
            if state is None:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute(
                    "SELECT state,url FROM uploads WHERE id=? AND target=?", (identity, target)
                ).fetchone()
                if row and row[0] != "failed":
                    return row
                state = "pending"
            db.execute(
                "INSERT OR REPLACE INTO uploads VALUES (?,?,?,?,?)",
                (identity, target, state, url, time.time()),
            )

    def schedule(self, identity, target, read, *, size=0, prompt=""):
        if self.closed or not target:
            raise UploadError("自动上传已关闭")
        cfg = dict(self.config())
        if not cfg.get("enabled") or destination(cfg) != target:
            raise UploadError("上传配置已改变，未向其他服务发送原图")
        fields = prompt_fields(cfg)
        if fields:
            params = options(cfg, "params")
            for name, template in fields.items():
                params[name] = template.replace("{{prompt}}", prompt)
            cfg["params"] = json.dumps(params, ensure_ascii=False)
            identity = hashlib.sha256(json.dumps([identity, prompt]).encode()).hexdigest()
        key = (identity, target)
        if key in self.pending:
            return self.pending[key]
        if len(self.pending) >= self.capacity or self.buffered + size > 128 * 1024 * 1024:
            raise UploadError("上传队列已满，原图已保存在本地")
        task = asyncio.create_task(self._run(identity, target, read, cfg))
        self.pending[key] = task
        self.buffered += size

        def finished(done):
            self.buffered -= size
            self.pending.pop(key, None)
            if not done.cancelled() and done.exception() is not None:
                self.log.warning("后台上传未完成，类型=%s", type(done.exception()).__name__)

        task.add_done_callback(finished)
        return task

    async def _run(self, identity, target, read, cfg):
        async with self.slots:
            try:
                validate(cfg)
                row = await asyncio.to_thread(self._record, identity, target)
                if row:
                    if row[0] == "done":
                        return safe_link(row[1], cfg)
                    raise UnknownUpload("上次上传结果不明，请核对图床；未重复上传")
                return await self._transfer(identity, target, read, cfg)
            except UploadError:
                raise
            except Exception:
                raise UnknownUpload("上传记录无法确认，未发送原图") from None

    async def _transfer(self, identity, target, read, cfg):
        try:
            data = await asyncio.to_thread(read)
            if data.startswith(b"\xff\xd8"):
                suffix, mime = ".jpg", "image/jpeg"
            elif data[8:12] == b"WEBP":
                suffix, mime = ".webp", "image/webp"
            elif data.startswith(b"\x89PNG"):
                suffix, mime = ".png", "image/png"
            elif data.startswith((b"GIF87a", b"GIF89a")):
                suffix, mime = ".gif", "image/gif"
            elif data.lstrip().startswith((b"<svg", b"<?xml")) and b"<svg" in data[:4096]:
                suffix, mime = ".svg", "image/svg+xml"
            else:
                raise UploadError("本地原图格式不支持")
            date = datetime.now(timezone.utc).strftime("%Y%m%d")
            key = "/".join(
                filter(None, (cfg["prefix"].strip("/"), date, secrets.token_hex(16) + suffix))
            )
            for attempt in range(cfg["retries"] + 1):
                current = self.config()
                if not current.get("enabled") or destination(current) != target:
                    raise UploadError("上传配置已改变，未继续上传")
                try:
                    link = await self.transport(cfg, key, data, mime)
                    break
                except Retryable:
                    if attempt == cfg["retries"]:
                        raise
                    await asyncio.sleep(2**attempt)
        except UnknownUpload:
            raise
        except UploadError:
            await asyncio.to_thread(self._record, identity, target, "failed")
            raise
        except FileNotFoundError:
            await asyncio.to_thread(self._record, identity, target, "failed")
            raise UploadError("没有可上传的本地原图") from None
        link = safe_link(link, cfg)
        await asyncio.to_thread(self._record, identity, target, "done", link)
        return link

    async def close(self):
        self.closed = True
        tasks = tuple(self.pending.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
