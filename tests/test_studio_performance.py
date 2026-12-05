"""摄影棚持久化与路径缓存的边界回归（可直接用 unittest 运行）。"""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from core import studio


class StudioPerformanceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.library = studio.StudioLibrary(self.data)
        self.item = studio.build_fragment({
            "id": "row-1", "category": "style", "name": "风格",
            "prompt": "水彩", "aliases": ["水彩风"],
        }, now=123)

    def make_image_dir(self):
        folder = self.library.image_dir
        folder.mkdir(parents=True)
        return folder

    def link(self, source, target, *, directory=False):
        try:
            source.symlink_to(target, target_is_directory=directory)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"当前环境不允许创建符号链接：{exc}")

    def test_compact_json_keeps_shape_and_skips_identical_write_but_not_cas(self):
        self.library.replace_all([self.item])
        path = self.library.path
        body = path.read_text("utf-8")
        self.assertEqual(json.loads(body), {"version": 1, "items": [self.item.to_dict()]})
        self.assertIn("水彩", body)
        self.assertNotIn("\n", body)
        self.assertNotIn(": ", body)
        rows, revision = self.library.snapshot()
        with patch.object(type(path), "write_text", side_effect=AssertionError("不应写盘")):
            self.library.replace_all(rows, expected_revision=revision)
        self.assertEqual(self.library.snapshot(), (rows, revision + 1))
        with self.assertRaises(studio.StudioConflictError):
            self.library.replace_all(rows, expected_revision=revision)

    def test_noop_after_canonical_load_and_no_noop_after_external_replacement(self):
        self.library.replace_all([self.item])
        path = self.library.path
        reopened = studio.StudioLibrary(self.data)
        with patch.object(studio.time, "time", return_value=123):
            rows = reopened.items()
        with patch.object(type(path), "write_text", side_effect=AssertionError("不应写盘")):
            reopened.replace_all(rows)
        other = path.with_suffix(".new")
        other.write_text('{"version":1,"items":[]}', "utf-8")
        other.replace(path)
        reopened.replace_all(rows)
        self.assertEqual(json.loads(path.read_text("utf-8"))["items"], [self.item.to_dict()])

    def test_old_list_and_inexact_json_values_normalize_on_write(self):
        path = self.library.path
        path.parent.mkdir()
        row = self.item.to_dict()
        for incoming in ([row], {"version": True, "items": [row]},
                         {"version": 1, "items": [{**row, "use_image": 0}]}):
            with self.subTest(incoming=incoming):
                path.write_text(json.dumps(incoming), "utf-8")
                reopened = studio.StudioLibrary(self.data)
                with patch.object(studio.time, "time", return_value=123):
                    rows = reopened.items()
                reopened.replace_all(rows)
                current = json.loads(path.read_text("utf-8"))
                self.assertEqual(current, {"version": 1, "items": [row]})
                self.assertIs(type(current["version"]), int)
                self.assertIs(current["items"][0]["use_image"], False)

    def test_warm_path_only_resolves_leaf_and_keeps_rejection_rules(self):
        folder = self.make_image_dir()
        if not folder.stat().st_ino:
            self.skipTest("文件系统不提供可用于安全缓存的目录身份")
        file = folder / "不存在.png"
        self.assertEqual(self.library.resolve_image(str(file)), file.resolve())
        seen = []
        resolve = type(folder).resolve

        def count(path, *args, **kwargs):
            seen.append(path)
            return resolve(path, *args, **kwargs)

        with patch.object(type(folder), "resolve", count):
            self.assertEqual(self.library.resolve_image("studio/images/不存在.png"), file.resolve())
        self.assertEqual(seen, [file, file])
        for bad in ("studio/library.json", "studio/images/library.json.tmp", "studio/images/.dot",
                    "studio/images/deeper/nested.png", "studio/images/../../else.png", str(folder)):
            with self.subTest(bad=bad):
                self.assertIsNone(self.library.resolve_image(bad))

    def test_leaf_link_cannot_leave_warm_image_root(self):
        folder = self.make_image_dir()
        outside = self.data / "elsewhere.png"
        outside.touch()
        inside = folder / "valid.png"
        inside.touch()
        self.assertEqual(self.library.resolve_image(str(inside)), inside.resolve())
        link = folder / "link.png"
        self.link(link, outside)
        self.assertIsNone(self.library.resolve_image(str(link)))
        link.unlink()
        self.link(link, inside)
        self.assertEqual(self.library.resolve_image(str(link)), inside.resolve())

    def test_a_resolved_external_target_is_rejected_even_with_a_warm_root(self):
        folder = self.make_image_dir()
        link = folder / "link.png"
        outside = (self.data / "elsewhere.png").resolve()
        self.assertEqual(self.library.resolve_image(str(link)), link.resolve())
        resolve = type(folder).resolve

        def redirected(path, *args, **kwargs):
            return outside if path == link else resolve(path, *args, **kwargs)

        with patch.object(type(folder), "resolve", redirected):
            self.assertIsNone(self.library.resolve_image(str(link)))

    def test_cache_tracks_moved_same_directory_then_retargeted_symlink(self):
        folder = self.make_image_dir()
        self.assertEqual(self.library.resolve_image("studio/images/pic.png"), (folder / "pic.png").resolve())
        moved = folder.with_name("moved")
        folder.rename(moved)
        self.link(folder, moved, directory=True)
        self.assertEqual(self.library.resolve_image("studio/images/pic.png"), (moved / "pic.png").resolve())
        new = folder.with_name("new")
        new.mkdir()
        folder.unlink()
        self.link(folder, new, directory=True)
        self.assertIsNone(self.library.resolve_image(str(moved / "pic.png")))
        self.assertEqual(self.library.resolve_image("studio/images/pic.png"), (new / "pic.png").resolve())


    def startup_library(self):
        folder = self.make_image_dir()
        if not folder.stat().st_ino:
            self.skipTest("文件系统不提供可用于安全清理的目录身份")
        live = folder / "shared.png"
        live.write_bytes(b"shared fixture")
        first = replace(self.item, image="studio/images/shared.png")
        second = replace(first, id="row-2", name="共享配图")
        self.library.replace_all([first, second])
        orphan = folder / "orphan.png"
        orphan.write_bytes(b"orphan fixture")
        return studio.StudioLibrary(self.data), live, orphan

    def test_startup_prune_keeps_shared_image_and_does_not_fill_main_cache(self):
        library, live, orphan = self.startup_library()
        self.assertEqual(library.prune_orphan_images(startup=True), 1)
        self.assertEqual(live.read_bytes(), b"shared fixture")
        self.assertFalse(orphan.exists())
        self.assertIsNone(library._items)

    def test_startup_prune_stops_when_upload_has_not_yet_committed(self):
        library, live, orphan = self.startup_library()
        folder = library.image_dir
        iterdir = type(folder).iterdir
        uploaded = []

        def with_inflight_write(path):
            if path == folder:
                uploaded.append(library.write_image("new", b"new fixture", "png"))
            return iterdir(path)

        with patch.object(type(folder), "iterdir", with_inflight_write):
            self.assertEqual(library.prune_orphan_images(startup=True), 0)
        self.assertEqual(len(uploaded), 1)
        self.assertEqual((self.data / uploaded[0]).read_bytes(), b"new fixture")
        self.assertTrue(orphan.exists() and live.exists())

    def test_startup_prune_leaves_files_after_external_index_replacement(self):
        library, live, orphan = self.startup_library()
        folder = library.image_dir
        iterdir = type(folder).iterdir

        def with_changed_index(path):
            if path == folder:
                newer = studio.StudioLibrary(self.data)
                newer.replace_all([*newer.items(), replace(
                    self.item, id="new", name="新引用", image="studio/images/orphan.png"
                )])
            return iterdir(path)

        with patch.object(type(folder), "iterdir", with_changed_index):
            self.assertEqual(library.prune_orphan_images(startup=True), 0)
        self.assertTrue(orphan.exists() and live.exists())

    def test_startup_prune_stops_if_images_directory_is_replaced(self):
        library, live, orphan = self.startup_library()
        folder = library.image_dir
        iterdir = type(folder).iterdir
        moved = folder.with_name("moved-images")

        def with_changed_folder(path):
            if path == folder:
                folder.rename(moved)
                folder.mkdir()
                orphan.write_bytes(b"replacement fixture")
            return iterdir(path)

        with patch.object(type(folder), "iterdir", with_changed_folder):
            self.assertEqual(library.prune_orphan_images(startup=True), 0)
        self.assertEqual(orphan.read_bytes(), b"replacement fixture")
        self.assertTrue((moved / live.name).is_file() and (moved / orphan.name).is_file())

    def test_startup_prune_does_not_use_an_incomplete_index(self):
        library, live, orphan = self.startup_library()
        data = json.loads(library.path.read_text("utf-8"))
        data["items"].append(False)
        library.path.write_text(json.dumps(data), "utf-8")
        self.assertEqual(library.prune_orphan_images(startup=True), 0)
        self.assertTrue(orphan.exists() and live.exists())


if __name__ == "__main__":
    unittest.main()
