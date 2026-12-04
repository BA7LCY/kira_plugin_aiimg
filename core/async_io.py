"""本地 I/O 线程的取消安全等待，不依赖机器人框架。"""

from __future__ import annotations

import asyncio
from typing import Any, Callable


async def run_in_thread_uncancellable(func: Callable[..., Any], /, *args: Any) -> Any:
    """在线程中执行；调用方取消后先等待副作用完成，再继续抛出原取消。"""
    worker = asyncio.ensure_future(asyncio.to_thread(func, *args))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # 线程不能取消；再次收到取消仍等待，避免清理后又被线程写出文件。
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        raise
