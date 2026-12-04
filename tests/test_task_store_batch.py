"""任务页批量读取与索引的 SQLite 回归，不需要真实插件数据。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from core import task_store


class TaskStoreBatchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.store = task_store.TaskStore(self.folder)
        self.addCleanup(self.store.close)

    def batch(self, label):
        record = self.store.create(kind="generate_image_batch", sid=label, prompt=label)
        self.store.seed_items(record.task_id, [(2, label + "-2"), (0, label + "-0")])
        self.store.set_item(record.task_id, 0, "done", image_ref=label + "-image")
        self.store.set_item(record.task_id, 2, "failed", error=label + "-error")
        return record.task_id

    def test_batch_query_is_single_statement_and_preserves_item_shape(self):
        one, two, other = (self.batch(name) for name in ("one", "two", "outside"))
        statements = []
        self.store._db.set_trace_callback(statements.append)
        groups = self.store.list_items_for_tasks(iter([two, one, "missing", two]))
        self.store._db.set_trace_callback(None)
        self.assertEqual(list(groups), [two, one, "missing"])
        self.assertNotIn(other, groups)
        self.assertEqual(len(statements), 1)
        self.assertIn("WHERE task_id IN (", statements[0])
        self.assertEqual(groups["missing"], [])
        self.assertEqual(groups[two], self.store.list_items(two))
        self.assertEqual(groups[one], [
            {"index": 0, "prompt": "one-0", "state": "done", "error": "", "image_ref": "one-image"},
            {"index": 2, "prompt": "one-2", "state": "failed", "error": "one-error", "image_ref": ""},
        ])

    def test_empty_ids_need_no_sql_and_large_input_is_chunked(self):
        last = self.batch("last")
        statements = []
        self.store._db.set_trace_callback(statements.append)
        self.assertEqual(self.store.list_items_for_tasks([]), {})
        self.assertEqual(statements, [])
        groups = self.store.list_items_for_tasks([*map(str, range(510)), last])
        self.assertEqual(len(statements), 2)
        self.assertEqual([row["index"] for row in groups[last]], [0, 2])
        self.assertEqual(groups["509"], [])

    def test_created_at_index_preserves_rowid_ties_states_and_pages_after_reopen(self):
        with patch.object(task_store, "_now", return_value=100):
            keys = [self.batch(str(i)) for i in range(5)]
            self.store.set_error(keys[1], "synthetic")
            self.store.set_result(keys[3], "synthetic")
        with patch.object(task_store, "_now", return_value=200):
            newest = self.batch("new")
        self.store.close()
        self.store = task_store.TaskStore(self.folder)
        self.addCleanup(self.store.close)
        rows, total = self.store.search_tasks(state="all", limit=3, offset=1)
        self.assertEqual(total, 6)
        self.assertEqual([row.task_id for row in rows], keys[2:5][::-1])
        active, total = self.store.search_tasks(state="running")
        self.assertEqual(total, 4)
        self.assertEqual([row.task_id for row in active], [newest, keys[4], keys[2], keys[0]])
        plan = self.store._db.execute(
            "EXPLAIN QUERY PLAN SELECT * FROM tasks ORDER BY created_at DESC,rowid DESC LIMIT 3"
        ).fetchall()
        self.assertTrue(any("idx_tasks_created_at" in row["detail"] for row in plan))
        self.assertFalse(any("TEMP B-TREE" in row["detail"] for row in plan))

    def test_close_failure_only_adds_debug(self):
        broken = Mock()
        broken.close.side_effect = OSError("synthetic")
        with patch.object(self.store, "_db", broken), patch.object(task_store.logger, "debug") as debug:
            self.store.close()
        debug.assert_any_call("关闭任务库连接失败", exc_info=True)


if __name__ == "__main__":
    unittest.main()
