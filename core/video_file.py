"""限量下载生成视频，并检查 MP4/MOV 容器完整性；容器通过不代表编码可解码。"""

from __future__ import annotations

import asyncio
import json
import os
import re
import struct
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import aiohttp

from .async_io import run_in_thread_uncancellable as _run_in_thread_uncancellable
from .http import _redirect_headers, current_session
from .net import URLFetchPolicy, ensure_peer_allowed, ensure_url_allowed, origin

MAX_VIDEO_BYTES = 256 * 1024 * 1024

_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_MAX_REDIRECTS = 6
_MAX_ATTEMPTS = 3
# 只有超过分片阈值的视频才考虑并行下载；较小视频走整段流式下载。
_RANGE_THRESHOLD = 4 * 1024 * 1024
_RANGE_CHUNK = 4 * 1024 * 1024
_RANGE_CONCURRENCY = 4
_SNIFF_LIMIT = 256 * 1024
_VIDEO_SUFFIXES = (".mp4", ".webm", ".mov", ".m4v")
_VIDEO_URL_PATTERN = re.compile(
    r"https?://[^\s\"'<>]+?\.(?:mp4|webm|mov|m4v)(?:\?[^\s\"'<>]*)?",
    re.IGNORECASE,
)
_RANGE_PATTERN = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+)", re.IGNORECASE)
# 用来判断同一个下载任务里的各分片是否来自同一份文件；服务端两个都不给时无法比对。
_ENTITY_HEADERS = ("ETag", "Last-Modified")


def validate_video_file(path: Path, max_bytes: int | None = None) -> None:
    """检查非空且不超过大小上限的 ISO-BMFF 容器及连续完整的 box 边界。

    大小上限默认取模块常量 MAX_VIDEO_BYTES（256 MiB），调用方可用 max_bytes 传入
    当前配置的上限，避免配置放宽后仍被固定值拒绝。
    须有顶层 moov、非空 mdat 和视频处理器标记；不检查编码可解码或实际帧内容。
    """
    cap = MAX_VIDEO_BYTES if max_bytes is None else int(max_bytes)
    total = path.stat().st_size
    if not total or total > cap:
        raise ValueError(f"视频文件为空或超过 {cap // (1024 * 1024)} MB")
    kinds: set[bytes] = set()
    has_video = False
    has_payload = False
    with path.open("rb") as stream:
        def boxes(start: int, end: int, depth: int = 0) -> None:
            """按 box 长度推进，递归 moov/trak/mdia 并采集容器标记；深度超过 8 时拒绝。"""
            nonlocal has_video, has_payload
            if depth > 8:
                raise ValueError("视频容器嵌套过深")
            pos = start
            while pos < end:
                if end - pos < 8:
                    raise ValueError("视频文件不完整")
                stream.seek(pos)
                size, kind = struct.unpack(">I4s", stream.read(8))
                header = 8
                if size == 1:
                    if end - pos < 16:
                        raise ValueError("视频文件不完整")
                    size = struct.unpack(">Q", stream.read(8))[0]
                    header = 16
                elif size == 0:
                    size = end - pos
                if size < header or pos + size > end:
                    raise ValueError("视频文件不完整")
                if depth == 0:
                    kinds.add(kind)
                    if kind == b"mdat" and size > header:
                        has_payload = True
                if kind in {b"moov", b"trak", b"mdia"}:
                    boxes(pos + header, pos + size, depth + 1)
                elif kind == b"hdlr" and depth == 3 and size >= header + 12:
                    stream.seek(pos + header + 8)
                    has_video |= stream.read(4) == b"vide"
                pos += size
        boxes(0, total)
    if b"moov" not in kinds or not has_payload or not has_video:
        raise ValueError("返回内容不是完整的 MP4/MOV 视频")


def _video_url(value: str) -> str:
    """仅按 URL 路径后缀识别 mp4/webm/mov/m4v 候选，不验证协议或实际容器。"""
    text = str(value or "").strip()
    if not text:
        return ""
    path = urlsplit(text).path.lower()
    return text if path.endswith(_VIDEO_SUFFIXES) else ""


def _walk_video_url(payload, base: str) -> str:
    """先检查常见链接字段，再递归字典和列表取首个视频后缀链接，并补全相对地址。"""
    if isinstance(payload, dict):
        for key in ("url", "video_url", "videoUrl", "download_url", "downloadUrl", "src"):
            found = _video_url(str(payload.get(key) or ""))
            if found:
                return urljoin(base, found)
        for value in payload.values():
            found = _walk_video_url(value, base)
            if found:
                return found
    elif isinstance(payload, list):
        for item in payload:
            found = _walk_video_url(item, base)
            if found:
                return found
    return ""


async def _read_sniff_body(response) -> bytes:
    """分块读取包装页，累计达到 256 KiB 就停止；最后一块可能略超过该嗅探阈值。"""
    body = bytearray()
    async for chunk in response.content.iter_chunked(64 * 1024):
        body.extend(chunk)
        if len(body) >= _SNIFF_LIMIT:
            break
    return bytes(body)


async def _resolve_direct_url(
    session: aiohttp.ClientSession,
    url: str,
    policy: URLFetchPolicy,
    headers: dict[str, str],
    *,
    timeout: aiohttp.ClientTimeout | None = None,
) -> str:
    """最多六轮解析无视频后缀的地址：手动处理重定向及 HTML/JSON 包装页。

    已识别视频后缀时不探测；无法解包时保留当前地址交给实际下载步骤处理。
    发出的探测请求校验 URL 与实际连接，最终候选仍须经过下载阶段的地址校验。
    """
    current = str(url or "").strip()
    auth_origin = current
    for _ in range(_MAX_REDIRECTS):
        if _video_url(current):
            return current
        await ensure_url_allowed(current, policy)
        async with session.get(
            current,
            headers=_redirect_headers(auth_origin, current, headers) or None,
            allow_redirects=False,
            timeout=timeout,
        ) as resp:
            await ensure_peer_allowed(resp, current, policy)
            if resp.status in _REDIRECT_STATUSES:
                location = (resp.headers.get("Location") or "").strip()
                if not location:
                    raise ValueError("视频重定向缺少地址")
                current = urljoin(current, location)
                continue
            if resp.status >= 400:
                return current
            kind = (resp.headers.get("Content-Type") or "").lower()
            if kind.startswith("video/") or kind.startswith("application/octet-stream"):
                return current
            body = await _read_sniff_body(resp)
        text = body.decode("utf-8", errors="replace")
        if "json" in kind or text.lstrip().startswith(("{", "[")):
            try:
                found = _walk_video_url(json.loads(text), current)
            except (TypeError, ValueError):
                found = ""
            if found:
                return found
        match = _VIDEO_URL_PATTERN.search(text)
        if match:
            return match.group(0)
        return current
    raise ValueError("视频重定向次数过多")


async def _probe(
    session: aiohttp.ClientSession,
    url: str,
    policy: URLFetchPolicy,
    headers: dict[str, str],
    cap: int,
    *,
    timeout: aiohttp.ClientTimeout | None = None,
) -> tuple[int, str]:
    """以 Range: bytes=0-0 探测 206 响应，从 Content-Range 取得总长和内容类型。

    不支持该响应、格式不符或总长超限时返回 (0, "")，交由流式下载处理。
    """
    probe_headers = dict(headers or {})
    probe_headers["Range"] = "bytes=0-0"
    await ensure_url_allowed(url, policy)
    async with session.get(
        url,
        headers=probe_headers,
        allow_redirects=False,
        timeout=timeout,
    ) as resp:
        await ensure_peer_allowed(resp, url, policy)
        if resp.status != 206:
            return 0, ""
        match = _RANGE_PATTERN.fullmatch((resp.headers.get("Content-Range") or "").strip())
        if not match:
            return 0, ""
        total = int(match.group(3))
        if total <= 0 or total > cap:
            return 0, ""
        kind = (resp.headers.get("Content-Type") or "").lower()
        return total, kind


def _entity_tag(headers: Any) -> tuple[str, str]:
    """取出 ETag 与 Last-Modified 作为这份文件的实体标识；缺失的项留空。"""
    values = []
    for name in _ENTITY_HEADERS:
        try:
            values.append(str(headers.get(name) or "").strip())
        except Exception:
            values.append("")
    return values[0], values[1]


def _check_range(resp: Any, start: int, end: int, total: int) -> None:
    """核对分片响应的 Content-Range 与本次请求的区间和总长完全一致。"""
    raw = ""
    try:
        raw = str(resp.headers.get("Content-Range") or "").strip()
    except Exception:
        raw = ""
    match = _RANGE_PATTERN.fullmatch(raw)
    if not match:
        raise ValueError(f"视频分片缺少可用的 Content-Range: {raw!r}")
    got_start, got_end, got_total = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if (got_start, got_end, got_total) != (start, end, total):
        raise ValueError(
            f"视频分片范围与请求不符: 期望 {start}-{end}/{total}，收到 {got_start}-{got_end}/{got_total}"
        )


def _strong_etag(entity: tuple[str, str]) -> str:
    """只有合法的强 ETag 可证明字节实体一致；弱标识或修改时间不足以拼接。"""
    tag = entity[0]
    return tag if re.fullmatch(r'"[\x21\x23-\x7e\x80-\xff]*"', tag) else ""


def _check_entity(current: tuple[str, str], fresh: tuple[str, str], *parts: int) -> None:
    """续传或分片必须提供与锚片相同的强 ETag；标识消失也按版本变化拒绝。"""
    tag = _strong_etag(current)
    if tag and tag == _strong_etag(fresh):
        return
    raise ValueError(f"视频下载期间文件版本发生了变化: {parts}")


class _RangeIdentityUnavailable(ValueError):
    """分片没有可靠实体标识，应放弃拼接并重新下载完整响应。"""


async def _download_ranges(
    session: aiohttp.ClientSession,
    url: str,
    target: Path,
    total: int,
    headers: dict[str, str],
    cap: int,
    policy: URLFetchPolicy,
    *,
    timeout: aiohttp.ClientTimeout | None = None,
) -> None:
    """首片提供强 ETag 后才按 4 MiB、最多四协程下载其余条件分片。

    无强标识则改为完整流式下载；版本变化拒绝拼接，退出仍收集协程并清理分片。
    """
    parts = [target.with_name(f"{target.name}.{index:05d}") for index in
             range(0, total, _RANGE_CHUNK)]
    ranges = [
        (start, min(total - 1, start + _RANGE_CHUNK - 1))
        for start in range(0, total, _RANGE_CHUNK)
    ]
    next_index = 1
    lock = asyncio.Lock()
    # 整次下载共用一个锚点，不能让每个 fetch 各自接受不同版本。
    entity: list[tuple[str, str]] = []

    async def fetch(index: int, start: int, end: int) -> None:
        """请求一个固定字节区间，校验 206 与精确长度；特定下载异常才退避重试。"""
        expected = end - start + 1
        request_headers = dict(headers or {})
        request_headers["Range"] = f"bytes={start}-{end}"
        if entity:
            request_headers["If-Range"] = _strong_etag(entity[0])
        last_error: Exception | None = None
        for attempt in range(_MAX_ATTEMPTS):
            try:
                body = bytearray()
                async with session.get(
                    url,
                    headers=request_headers,
                    allow_redirects=False,
                    timeout=timeout,
                ) as resp:
                    await ensure_peer_allowed(resp, url, policy)
                    if resp.status != 206:
                        raise RuntimeError(f"视频分片下载失败: HTTP {resp.status}")
                    _check_range(resp, start, end, total)
                    fresh = _entity_tag(resp.headers)
                    if entity:
                        _check_entity(entity[0], fresh, start, end)
                    else:
                        if not _strong_etag(fresh):
                            raise _RangeIdentityUnavailable()
                        entity.append(fresh)
                        request_headers["If-Range"] = _strong_etag(fresh)
                    async for chunk in resp.content.iter_chunked(64 * 1024):
                        body.extend(chunk)
                        if len(body) > expected:
                            raise RuntimeError("视频分片长度超出预期")
                if len(body) != expected:
                    raise RuntimeError("视频分片下载不完整")
                await _run_in_thread_uncancellable(parts[index].write_bytes, bytes(body))
                return
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError, RuntimeError) as exc:
                last_error = exc
                if attempt + 1 < _MAX_ATTEMPTS:
                    await asyncio.sleep(min(2 ** attempt, 8))
        raise last_error or RuntimeError("视频分片下载失败")

    async def worker() -> None:
        """在锁内认领下一片索引，在锁外下载，直到所有区间都已被认领。"""
        nonlocal next_index
        while True:
            async with lock:
                if next_index >= len(ranges):
                    return
                index = next_index
                next_index += 1
            start, end = ranges[index]
            await fetch(index, start, end)

    workers: list[asyncio.Task] = []
    try:
        try:
            await fetch(0, *ranges[0])
        except _RangeIdentityUnavailable:
            await _download_stream(session, url, target, policy, headers, cap, timeout=timeout)
            return
        workers = [asyncio.create_task(worker()) for _ in
                   range(min(_RANGE_CONCURRENCY, len(ranges) - 1))]
        await asyncio.gather(*workers)
        with target.open("wb") as output:
            for part in parts:
                output.write(await _run_in_thread_uncancellable(part.read_bytes))
    finally:
        for task in workers:
            if not task.done():
                task.cancel()
        # 取消态下这里的 await 会立刻抛出，分片就没人清理；先收尾再补抛取消。
        cancelled = False
        try:
            if workers:
                await asyncio.gather(*workers, return_exceptions=True)
        except asyncio.CancelledError:
            cancelled = True
        for part in parts:
            part.unlink(missing_ok=True)
        if cancelled:
            raise asyncio.CancelledError()
    if target.stat().st_size > cap:
        raise ValueError("视频超过大小上限")


async def _download_stream(
    session: aiohttp.ClientSession,
    url: str,
    target: Path,
    policy: URLFetchPolicy,
    headers: dict[str, str],
    cap: int,
    *,
    timeout: aiohttp.ClientTimeout | None = None,
) -> None:
    """流式写入本次临时文件，用已有字节数请求续传；服务端忽略 Range 时重新覆盖。

    所有尝试累计校验最多六次重定向；只有特定异常且已保留字节时才重试，最多三次。
    有断点而收到 416 时先返回，最终完整性仍由上层容器检查决定。
    """
    current = url
    auth_origin = url
    redirects = 0
    # 续传时用来确认服务端给的仍是同一份文件，避免把两个版本拼在一起。
    entity: list[tuple[str, str]] = []
    for attempt in range(_MAX_ATTEMPTS):
        resume = target.stat().st_size if target.exists() else 0
        if resume >= cap:
            raise ValueError("视频超过大小上限")
        request_headers = dict(headers or {})
        if resume and (not entity or not _strong_etag(entity[0])):
            # 旧断点没有可靠身份，只能从零重写，不能拼接未知实体。
            resume = 0
            entity.clear()
        if resume:
            request_headers["Range"] = f"bytes={resume}-"
            request_headers["If-Range"] = _strong_etag(entity[0])
        try:
            while True:
                await ensure_url_allowed(current, policy)
                async with session.get(
                    current,
                    headers=_redirect_headers(auth_origin, current, request_headers)
                    or None,
                    allow_redirects=False,
                    timeout=timeout,
                ) as resp:
                    await ensure_peer_allowed(resp, current, policy)
                    if resp.status in _REDIRECT_STATUSES:
                        redirects += 1
                        if redirects > _MAX_REDIRECTS:
                            raise ValueError("视频重定向次数过多")
                        location = (resp.headers.get("Location") or "").strip()
                        if not location:
                            raise ValueError("视频重定向缺少地址")
                        current = urljoin(current, location)
                        continue
                    if resp.status == 416 and resume:
                        # 服务端认为续传偏移已越过文件末尾；最终仍要检查本地容器。
                        return
                    if resp.status not in {200, 206}:
                        raise ValueError(f"视频下载失败: HTTP {resp.status}")
                    expected_total: int | None = None
                    if resp.status == 206:
                        match = _RANGE_PATTERN.fullmatch(
                            (resp.headers.get("Content-Range") or "").strip()
                        )
                        if (
                            not match
                            or int(match.group(1)) != resume
                            or int(match.group(2)) < int(match.group(1))
                            or int(match.group(2)) + 1 != int(match.group(3))
                        ):
                            raise RuntimeError("服务商返回了意外的视频字节范围")
                        # 串行完整请求和断点续传都必须包含实体末尾。
                        expected_total = int(match.group(3))
                        fresh = _entity_tag(resp.headers)
                        if entity:
                            _check_entity(entity[0], fresh, resume)
                        else:
                            entity.append(fresh)
                        mode = "ab" if resume else "wb"
                    else:
                        # 服务端忽略 Range 时从零开始重写，不把完整响应追加到旧断点后。
                        resume = 0
                        mode = "wb"
                        entity.clear()
                        entity.append(_entity_tag(resp.headers))
                    written = resume
                    with target.open(mode) as output:
                        async for chunk in resp.content.iter_chunked(64 * 1024):
                            written += len(chunk)
                            if written > cap:
                                raise ValueError("视频超过大小上限")
                            output.write(chunk)
                    declared = resp.headers.get("Content-Length")
                    if expected_total is not None:
                        if written != expected_total:
                            raise ValueError("视频响应字节数与声明范围不一致")
                        if declared and declared.isdigit() and written - resume != int(declared):
                            raise ValueError("视频响应字节数与声明长度不一致")
                    if declared and declared.isdigit() and resp.status == 200:
                        if written != int(declared):
                            raise RuntimeError("视频文件下载不完整")
                    return
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, RuntimeError):
            if attempt + 1 >= _MAX_ATTEMPTS:
                raise
            kept = target.stat().st_size if target.exists() else 0
            if not kept:
                raise
            await asyncio.sleep(min(2 ** attempt, 8))


async def download_video(
    url: str,
    directory: Path,
    policy: URLFetchPolicy,
    *,
    max_bytes: int | None = None,
    timeout: float | None = None,
    headers: dict[str, str] | None = None,
    parallel: bool = True,
) -> Path:
    """下载到本次临时文件，容器校验通过后改为最终路径，finally 清理临时文件。

    下载上限默认 256 MiB，可由 max_bytes 收紧；容器校验仍有固定的 256 MiB 上限。
    请求超时未给或为零时采用 180 秒，套接字读超时 30 秒；复用共享 HTTP 会话。
    请求头交由 _redirect_headers 做跨源过滤，解析到不同来源后不再传入原始请求头。
    只有允许并行、解析地址与原始文本相同且探测总长大于 4 MiB 时采用并行分片；
    其他情况走流式下载，已有部分字节的特定失败才尝试续传。
    """
    cap = max_bytes if max_bytes is not None else MAX_VIDEO_BYTES
    target = str(url or "").strip()
    if not target:
        raise ValueError("缺少视频地址")
    auth = dict(headers or {})
    auth_origin = origin(target)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{uuid.uuid4().hex}.mp4"
    partial = destination.with_name(f"{destination.name}.part")
    timeout_total = aiohttp.ClientTimeout(total=timeout or 180, sock_read=30)
    # 复用进程内共享会话，连接与 DNS 缓存跨任务生效；关会话由插件统一负责。
    session = await current_session()
    try:
        resolved = await _resolve_direct_url(
            session, target, policy, auth, timeout=timeout_total
        )
        use_headers = auth if auth and origin(resolved) == auth_origin else {}
        if parallel and resolved == target:
            total, _ = await _probe(
                session, resolved, policy, use_headers, cap, timeout=timeout_total
            )
            if total > _RANGE_THRESHOLD:
                await _download_ranges(
                    session, resolved, partial, total, use_headers, cap, policy,
                    timeout=timeout_total,
                )
                await asyncio.to_thread(validate_video_file, partial, cap)
                os.replace(partial, destination)
                return destination
        await _download_stream(
            session, resolved, partial, policy, use_headers, cap, timeout=timeout_total
        )
        await asyncio.to_thread(validate_video_file, partial, cap)
        os.replace(partial, destination)
        return destination
    finally:
        partial.unlink(missing_ok=True)
