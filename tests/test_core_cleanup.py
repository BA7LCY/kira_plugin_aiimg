"""公共线程与查询转义的离线回归；可直接使用标准库 unittest 运行。"""

from __future__ import annotations

import asyncio
import inspect
import sqlite3
import sys
import threading
import unittest

from core.async_io import run_in_thread_uncancellable
from core.gallery_query import build_gallery_where
from core.query_utils import escape_like


class ThreadWaitTests(unittest.IsolatedAsyncioTestCase):
    async def test_returns_worker_value_and_arguments(self):
        self.assertEqual(await run_in_thread_uncancellable(sum, [1, 2, 3]), 6)

    async def test_runs_outside_event_loop_thread(self):
        self.assertNotEqual(
            await run_in_thread_uncancellable(threading.get_ident), threading.get_ident(),
        )

    async def test_preserves_original_worker_exception(self):
        original = LookupError("原始线程异常")

        def fail():
            raise original

        with self.assertRaises(LookupError) as caught:
            await run_in_thread_uncancellable(fail)
        self.assertIs(caught.exception, original)

    async def _cancel_case(self, *, repeat=False, worker_fails=False):
        started = asyncio.Event()
        released = threading.Event()
        finished = threading.Event()
        loop = asyncio.get_running_loop()
        diagnostics = []
        old_handler = loop.get_exception_handler()
        expected_failure = RuntimeError("取消期间的线程异常")
        # 只收集并核对本例的预期诊断；意外诊断仍使断言失败。
        loop.set_exception_handler(lambda running_loop, context: diagnostics.append(context))

        def worker():
            loop.call_soon_threadsafe(started.set)
            try:
                if not released.wait(2):
                    raise AssertionError("测试线程未收到释放信号")
                if worker_fails:
                    raise expected_failure
                return 7
            finally:
                finished.set()

        task = asyncio.create_task(run_in_thread_uncancellable(worker))
        try:
            await asyncio.wait_for(started.wait(), 1)
            task.cancel("原取消")
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            if repeat:
                task.cancel("再次取消")
                await asyncio.sleep(0)
                self.assertFalse(task.done())
            self.assertFalse(finished.is_set())
            released.set()
            with self.assertRaises(asyncio.CancelledError) as caught:
                await asyncio.wait_for(task, 2)
            # 3.10 的 Task/Future 把取消抛给 await 方时会换成一个空的
            # CancelledError，取消时给的文字从 3.11 起才保留。
            if sys.version_info >= (3, 11):
                self.assertEqual(str(caught.exception), "原取消")
            self.assertTrue(finished.is_set())
            await asyncio.sleep(0)
            if worker_fails:
                for context in diagnostics:
                    self.assertIs(context.get("exception"), expected_failure)
            else:
                self.assertEqual(diagnostics, [])
        finally:
            try:
                released.set()
                if not task.done():
                    try:
                        await asyncio.wait_for(task, 2)
                    except asyncio.CancelledError:
                        pass
            finally:
                loop.set_exception_handler(old_handler)

    async def test_cancellation_waits_until_thread_finishes(self):
        await self._cancel_case()

    async def test_repeated_cancellation_still_waits(self):
        await self._cancel_case(repeat=True)

    async def test_worker_failure_during_cancellation_preserves_cancel(self):
        await self._cancel_case(worker_fails=True)


class QueryEscapeTests(unittest.TestCase):
    def test_escape_order(self):
        slash = chr(92)
        self.assertEqual(escape_like(slash + "%_"), slash * 2 + slash + "%" + slash + "_")

    def test_plain_text_unchanged(self):
        self.assertEqual(escape_like("普通文字 abc 123"), "普通文字 abc 123")

    def test_sqlite_matches_literal_wildcards_and_slashes(self):
        cases = [
            ("100%", ["100%", "100x", "x100%tail"], [0, 2]),
            ("one_two", ["one_two", "oneXtwo", "one_two suffix"], [0, 2]),
            (chr(92) + "path", [chr(92) + "path", "xpath", chr(92) + "path2"], [0, 2]),
            (chr(92) + "%_", [chr(92) + "%_", chr(92) + "xx", "%_", "x"], [0]),
        ]
        for query, prompts, expected in cases:
            with self.subTest(query=query), sqlite3.connect(":memory:") as db:
                db.execute("CREATE TABLE images (id INTEGER, prompt TEXT, archived INTEGER)")
                db.executemany("INSERT INTO images VALUES (?, ?, 0)", enumerate(prompts))
                where, args = build_gallery_where(query=query)
                found = db.execute("SELECT id FROM images" + where + " ORDER BY id", args).fetchall()
                self.assertEqual([row[0] for row in found], expected)

    def test_existing_private_import_names_remain_aliases(self):
        from core import gallery_query, image_store, video_file

        self.assertIs(gallery_query._escape_like, escape_like)
        self.assertIs(image_store._escape_like, escape_like)
        self.assertIs(image_store._run_in_thread_uncancellable, run_in_thread_uncancellable)
        self.assertIs(video_file._run_in_thread_uncancellable, run_in_thread_uncancellable)
        parameters = list(inspect.signature(run_in_thread_uncancellable).parameters.values())
        self.assertEqual(parameters[0].kind, inspect.Parameter.POSITIONAL_ONLY)
        self.assertEqual(parameters[1].kind, inspect.Parameter.VAR_POSITIONAL)


if __name__ == "__main__":
    unittest.main()
