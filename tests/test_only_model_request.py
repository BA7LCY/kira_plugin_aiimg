"""0.15.0「连接多模型行」契约的标准库回归。

不依赖 pytest：直接导入核心模块，覆盖模型行归一化、功能链、旧写法检测、
设置保存校验、原话点名冻结，以及 main.py 的四处接线。
"""
from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import chains  # noqa: E402
from core import generation_planning  # noqa: E402
from core import model_presets as models  # noqa: E402
from core import settings  # noqa: E402

IMAGE_ROWS = [
    {"model": "gpt-image-2.6", "name": "安卓"},
    {"model": "gpt-image-2.5-flare", "name": "苹果"},
]


def provider(pid, rows=None, *, template="openai_images", **extra):
    base = {
        "id": pid,
        "template_key": template,
        "base_url": "https://example.invalid/v1",
        "api_keys": ["demo-key-0001"],
        "model": "gpt-image-2.6",
        "models": [dict(row) if isinstance(row, dict) else row for row in (IMAGE_ROWS if rows is None else rows)],
    }
    base.update(extra)
    return base


def config(providers=None, chains_map=None):
    return {
        "providers": providers if providers is not None else [provider("p1")],
        "chains": chains_map if chains_map is not None else {},
    }


def chain_map():
    return {
        "generate_image": [
            {"provider": "p2", "model": "gpt-6.1-sol"},
            {"provider": "p1", "model": "gpt-image-2.5-flare"},
            {"provider": "p1", "model": "gpt-image-2.6"},
        ],
        "edit_image": [{"provider": "p1", "model": "gpt-image-2.5-flare"}],
    }


def two_provider_config():
    return config(
        [
            provider("p1"),
            provider("p2", [{"model": "gpt-6.1-sol", "name": "苹果"}]),
        ],
        chain_map(),
    )


def qwen_config():
    return config(
        [
            provider("p1"),
            provider(
                "provider3",
                [{"model": "1053546432776152534", "name": "Qwen"}],
                template="tensorart_tams",
            ),
        ],
        {},
    )


class ModelRowTests(unittest.TestCase):
    def test_alias_defaults_to_model_id(self):
        rows = models.normalize_models(provider("p1", [{"model": "m-1"}]))
        self.assertEqual(rows[0]["name"], "m-1")
        self.assertEqual(rows[0]["model"], "m-1")
        self.assertTrue(rows[0]["id"].startswith("model_"))

    def test_features_follow_template(self):
        rows = models.normalize_models(provider("p1"))
        self.assertIn("generate_image", rows[0]["features"])
        self.assertIn("edit_image", rows[0]["features"])

    def test_blank_rows_are_ignored(self):
        # 页面上加了行但没填模型 ID，保存时直接忽略，不报错。
        rows = models.normalize_models(provider("p1", [{}, {"model": ""}, {"name": "", "params": ""}, {"model": "m-1"}]))
        self.assertEqual([row["model"] for row in rows], ["m-1"])

    def test_row_errors(self):
        cases = [
            ([{"name": "无模型"}], "模型 ID"),
            ([{"model": "m", "name": "a"}, {"model": "m", "name": "b"}], "模型 ID 重复"),
            ([{"model": "m1", "name": "a"}, {"model": "m2", "name": "A"}], "别名重复"),
            ([{"extra": 1}], "找不到模型 ID"),
            ([{"model": "m", "params": {"x": 1}}], "只有 TAMS"),
            ([{"model": "m", "params": "{bad"}], "JSON"),
        ]
        for rows, needle in cases:
            with self.subTest(needle=needle):
                with self.assertRaises(ValueError) as ctx:
                    models.normalize_models(provider("p1", rows))
                self.assertIn(needle, str(ctx.exception))

    def test_internal_row_without_params_normalizes(self):
        # 远端磁盘上存过「带 id/features/parameters 却没有 params」的内部行，
        # 再规范化时必须能读回来并补上 params，否则页面看不到模型、选链全失败。
        stored = {
            "id": "model_7d1f0c2b9a4e5f60",
            "enabled": True,
            "template_key": "openai_images",
            "model": "gpt-image-2.6",
            "name": "安卓",
            "default_size": "",
            "features": ["generate_image", "edit_image"],
            "video_modes": [],
            "parameters": {},
        }
        rows = models.normalize_models(provider("p1", [stored]))
        self.assertEqual(rows[0]["model"], "gpt-image-2.6")
        self.assertEqual(rows[0]["name"], "安卓")
        self.assertEqual(rows[0]["params"], "")
        shown = models.models_for_display(config([provider("p1", [stored])]))
        self.assertEqual(shown["p1"], [{"model": "gpt-image-2.6", "name": "安卓"}])

    def test_unknown_row_keys_are_dropped(self):
        # 一行脏数据不再让整个连接的模型读不出来：能认出模型 ID 就投影，其余键丢掉。
        rows = models.normalize_models(provider("p1", [{"model": "m", "extra": 1, "id": "model_x"}]))
        self.assertEqual(rows[0]["model"], "m")
        self.assertEqual(rows[0]["params"], "")

    def test_retired_text_row_requires_a_current_model_object(self):
        with self.assertRaisesRegex(ValueError, "模型 ID 和别名"):
            models.normalize_models(provider("p1", ["gpt-image-2.6"]))

    def test_models_for_display_survives_broken_rows(self):
        # 规范化失败（别名重复）时也要把已存的行显示出来，用户才能改好再保存。
        broken = provider("p1", [{"model": "m1", "name": "a"}, {"model": "m2", "name": "A"}])
        shown = models.models_for_display(config([broken]))
        self.assertEqual([row["model"] for row in shown["p1"]], ["m1", "m2"])
        with self.assertRaises(ValueError):
            models.normalize_models(broken)

    def test_tams_row_jsonc_merges_connection_defaults(self):
        p = provider(
            "tams",
            [{"model": "1057474735492838357", "name": "MOSS", "params": "{\n  // 只要 8 步\n  \"image\": {\"steps\": 8, \"cfgScale\": 1.0,},\n}"}],
            template="tensorart_tams",
        )
        p["tams"] = {"image": {"steps": 20, "sampler": "DPM++ 2M Karras"}}
        rows = models.normalize_models(p)
        tams = rows[0]["parameters"]["tams"]
        self.assertEqual(tams["image"]["steps"], 8)
        self.assertEqual(tams["image"]["cfgScale"], 1.0)

    def test_tams_model_id_must_be_digits(self):
        with self.assertRaises(ValueError):
            models.normalize_models(provider("tams", [{"model": "not-a-number"}], template="tensorart_tams"))

    def test_keeps_unknown_provider_fields(self):
        """1.0 只读 models 行：废弃字段既不迁移也不清理，原样留着。"""
        p = provider("p1")
        p["model_presets"] = [{"name": "旧预设"}]
        p["default_image_preset"] = "旧默认"
        p["supports_edit"] = True
        kept = models.normalize_provider_model_fields(p)
        self.assertEqual(kept["default_image_preset"], "旧默认")
        self.assertTrue(kept["supports_edit"])
        self.assertEqual(len(kept["models"]), 2)

    def test_find_model_by_alias_and_id(self):
        rows = models.normalize_models(provider("p1"))
        self.assertEqual(models.find_model(rows, "安卓")["model"], "gpt-image-2.6")
        self.assertEqual(models.find_model(rows, "gpt-image-2.5-flare")["name"], "苹果")
        self.assertIsNone(models.find_model(rows, "不存在"))


class ChainParseTests(unittest.TestCase):
    def test_valid_item(self):
        item = chains.parse_chain_item({"provider": "p1", "model": "m-1", "output": "1024x1024"})
        self.assertEqual((item.provider_id, item.model, item.output), ("p1", "m-1", "1024x1024"))

    def test_rejects_broken_shapes(self):
        # @root 现在只是普通模型 ID，不再特殊拒绝；model_preset 缺 model 仍然算坏项
        for value in (
            {"provider": "p1"},
            {"provider": "p1", "model_preset": "旧预设"},
            "p1:1024x1024",
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    chains.parse_chain_item(value)


class ChainIssueTests(unittest.TestCase):
    def codes(self, cfg):
        return [issue["code"] for issue in models.chain_issues(cfg)]

    def test_clean_config(self):
        self.assertEqual(self.codes(two_provider_config()), [])

    def test_broken_chain_items(self):
        cfg = config([provider("p1")], {"generate_image": [{"provider": "p1"}, {"provider": "p1", "model": "@root"}, {"provider": "p1", "model_preset": "旧"}]})
        # 前两项缺 model，第三项 @root 不是这条连接里的模型
        self.assertEqual(
            self.codes(cfg), ["chain-item-missing-model", "missing-model", "chain-item-missing-model"]
        )

    def test_missing_model(self):
        cfg = config([provider("p1")], {"generate_image": [{"provider": "p1", "model": "不存在"}]})
        self.assertEqual(self.codes(cfg), ["missing-model"])

    def test_old_provider_payloads_raise_nothing(self):
        p = provider("p1")
        p["model_presets"] = [{"name": "旧"}]
        p["default_video_preset"] = "旧"
        self.assertEqual(self.codes(config([p], {})), [])


class SettingsTests(unittest.TestCase):
    def test_save_normalizes_alias_to_model_id(self):
        cfg = two_provider_config()
        saved = settings.normalize(cfg, strict_chains=True)
        self.assertEqual(saved["chains"]["generate_image"][1]["model"], "gpt-image-2.5-flare")

    def test_save_rejects_legacy_shapes(self):
        for item, needle in (
            ({"provider": "p1", "model_preset": "旧"}, "没有选模型"),
            ({"provider": "p1"}, "没有选模型"),
            ({"provider": "nope", "model": "m"}, "连接不存在"),
            ({"provider": "p1", "model": "不在这个连接"}, "不在这条连接"),
        ):
            with self.subTest(item=item):
                cfg = config([provider("p1")], {"generate_image": [item]})
                with self.assertRaises(ValueError) as ctx:
                    settings.normalize(cfg, strict_chains=True)
                self.assertIn(needle, str(ctx.exception))

    def test_provider_can_be_saved_without_model_rows(self):
        # 没有模型行也能先保存连接，模型可以稍后再加。
        saved = settings.normalize(config([provider("p1", [], model="")], {}), strict_chains=True)
        self.assertEqual(saved["providers"][0]["models"], [])

    def test_provider_with_blank_row_saves_empty(self):
        saved = settings.normalize(config([provider("p1", [{"model": ""}])], {}), strict_chains=True)
        self.assertEqual(saved["providers"][0]["models"], [])

    def test_lenient_load_keeps_broken_item_for_repair(self):
        cfg = config([provider("p1")], {"generate_image": [{"provider": "p1", "model_preset": "旧"}]})
        saved = settings.normalize(cfg)
        self.assertIn("model_preset", saved["chains"]["generate_image"][0])


class ResolveChainTests(unittest.TestCase):
    def pairs(self, items):
        return [(item.provider_id, item.model) for item in items]

    def test_unnamed_follows_chain_order(self):
        items = models.resolve_model_chain(two_provider_config(), "generate_image")
        self.assertEqual(self.pairs(items), [("p2", "gpt-6.1-sol"), ("p1", "gpt-image-2.5-flare"), ("p1", "gpt-image-2.6")])

    def test_named_alias_prefers_then_falls_back(self):
        items = models.resolve_model_chain(two_provider_config(), "generate_image", model="苹果")
        self.assertEqual(self.pairs(items)[0], ("p2", "gpt-6.1-sol"))
        self.assertIn(("p1", "gpt-image-2.6"), self.pairs(items))

    def test_strict_locks_same_name_group(self):
        items = models.resolve_model_chain(two_provider_config(), "generate_image", model="苹果", strict=True)
        self.assertEqual(self.pairs(items), [("p2", "gpt-6.1-sol"), ("p1", "gpt-image-2.5-flare")])

    def test_strict_with_provider_locks_single_entry(self):
        items = models.resolve_model_chain(two_provider_config(), "generate_image", provider="p1", model="苹果", strict=True)
        self.assertEqual(self.pairs(items), [("p1", "gpt-image-2.5-flare")])

    def test_unknown_name_rejected(self):
        with self.assertRaises(models.ModelSelectionError):
            models.resolve_model_chain(two_provider_config(), "generate_image", model="不存在")

    def test_feature_filter(self):
        items = models.resolve_model_chain(two_provider_config(), "edit_image")
        self.assertEqual(self.pairs(items), [("p1", "gpt-image-2.5-flare")])

    def test_unlisted_connections_not_auto_appended(self):
        cfg = config([provider("p1", [{"model": "m-1", "name": "甲"}]), provider("p2", [{"model": "m-2", "name": "乙"}])], {"generate_image": [{"provider": "p1", "model": "m-1"}]})
        self.assertEqual(self.pairs(models.resolve_model_chain(cfg, "generate_image")), [("p1", "m-1")])

    def test_empty_chain_uses_default_link(self):
        # 功能链留空＝默认链路：按服务商列表顺序把可用模型依次试。
        cfg = config([provider("p1"), provider("p2", [{"model": "gpt-6.1-sol", "name": "苹果"}])], {})
        self.assertEqual(
            self.pairs(models.resolve_model_chain(cfg, "generate_image")),
            [("p1", "gpt-image-2.6"), ("p1", "gpt-image-2.5-flare"), ("p2", "gpt-6.1-sol")],
        )

    def test_default_link_without_providers_is_empty(self):
        self.assertEqual(models.resolve_model_chain(config([]), "generate_image"), [])

    def test_strict_without_target_rejected(self):
        with self.assertRaises(models.ModelSelectionError):
            models.resolve_model_chain(config(), "generate_image", strict=True)


class CatalogTests(unittest.TestCase):
    def test_groups_follow_chain_order(self):
        catalog = models.model_catalog(two_provider_config())
        groups = catalog["groups"]["generate_image"]
        apple = next(group for group in groups if group["name"] == "苹果")
        self.assertEqual(apple["order_source"], "feature_chain_then_providers")
        self.assertEqual([(m["provider"], m["model"]) for m in apple["members"]], [("p2", "gpt-6.1-sol"), ("p1", "gpt-image-2.5-flare")])
        self.assertEqual(catalog["errors"], {})


class ModelIndexTests(unittest.TestCase):
    def test_index_line_groups_aliases_by_feature(self):
        line = models.model_index_line(models.model_catalog(two_provider_config()), [("generate_image", "文生图"), ("edit_image", "改图")])
        self.assertTrue(line.startswith("可用模型别名（点名直接填 model，不用先查 list_image_models）："))
        self.assertIn("文生图、改图：苹果、安卓", line)
        self.assertIn("用户说「只用某个名字」时，把 strict 填 true", line)

    def test_index_line_folds_case_and_merges_same_features(self):
        catalog = {"groups": {"edit_image": [{"name": "Qwen"}], "generate_selfie": [{"name": "qwen"}], "generate_video": []}}
        line = models.model_index_line(catalog, [("edit_image", "改图"), ("generate_selfie", "自拍"), ("generate_video", "视频")])
        self.assertIn("改图、自拍：Qwen", line)
        self.assertNotIn("视频", line)
        self.assertEqual(line.count("Qwen"), 1)

    def test_index_line_caps_long_lists(self):
        catalog = {"groups": {"generate_image": [{"name": f"m{i}"} for i in range(45)]}}
        line = models.model_index_line(catalog, [("generate_image", "文生图")])
        self.assertIn("m0、m1", line)
        self.assertIn("m39", line)
        self.assertNotIn("m40", line)
        self.assertIn("另有 5 个未列出", line)

    def test_index_line_ignores_broken_catalog(self):
        for catalog in (None, {}, {"groups": []}, {"groups": {"generate_image": []}}, {"groups": {"generate_image": [{}]}}):
            with self.subTest(catalog=catalog):
                self.assertEqual(models.model_index_line(catalog, [("generate_image", "文生图")]), "")


class SnapshotTests(unittest.TestCase):
    def test_envelope_is_stable(self):
        cfg = two_provider_config()
        rows = models.normalize_models(cfg["providers"][0])
        snap = models.snapshot_for_preset(cfg["providers"][0], rows[0], "generate_image")
        payload = json.loads(snap.payload_json)
        self.assertEqual(set(payload), {"preset_id", "name", "template_key", "model", "default_size", "features", "video_modes", "parameters"})
        self.assertEqual(payload["model"], "gpt-image-2.6")
        models.validate_model_options(payload, cfg["providers"][0], feature="generate_image")

    def test_unknown_fields_rejected(self):
        with self.assertRaises(ValueError):
            models.validate_model_options({"preset_id": "x"}, provider("p1"))


class IntentTests(unittest.TestCase):
    cfg = two_provider_config()

    def test_only_locks(self):
        sel = models.resolve_request_selection(self.cfg, "用AIImage，只用安卓画一只橘猫，蓝色背景，正方形，一张。")
        self.assertEqual((sel.model, sel.strict, sel.user_locked), ("安卓", True, True))

    def test_only_quoted(self):
        sel = models.resolve_request_selection(self.cfg, "只用「苹果」画一张")
        self.assertEqual((sel.model, sel.strict), ("苹果", True))

    def test_only_model_id(self):
        sel = models.resolve_request_selection(self.cfg, "只用 gpt-image-2.6 画一只猫")
        self.assertEqual((sel.model, sel.strict), ("gpt-image-2.6", True))

    def test_plain_naming_is_preference(self):
        sel = models.resolve_request_selection(self.cfg, "用安卓画一只猫")
        self.assertEqual((sel.model, sel.strict), ("安卓", False))

    def test_negated_and_styled_not_locked(self):
        for text in ("不要用安卓，画一只猫", "只用安卓风格的画", "画一只猫"):
            with self.subTest(text=text):
                sel = models.resolve_request_selection(self.cfg, text)
                self.assertEqual((sel.model, sel.strict, sel.user_locked), ("", None, False))

    def test_conflicting_tool_model_rejected(self):
        with self.assertRaises(models.ModelSelectionError):
            models.resolve_request_selection(self.cfg, "只用安卓画猫", model="苹果")

    def test_unnamed_tool_model_and_provider_are_cleared(self):
        # 用户没说名字，工具自己顺手带的 Qwen / provider3 不能当成点名。
        cfg = qwen_config()
        sel = models.resolve_request_selection(
            cfg, "正常自拍一张", provider="provider3", model="Qwen"
        )
        self.assertEqual((sel.provider, sel.model, sel.strict), ("", "", None))

    def test_named_model_keeps_model_but_clears_unnamed_provider(self):
        cfg = qwen_config()
        sel = models.resolve_request_selection(
            cfg, "用Qwen画一只猫", provider="provider3", model="Qwen"
        )
        self.assertEqual((sel.provider, sel.model, sel.strict), ("", "Qwen", None))

    def test_named_provider_keeps_provider_but_clears_unnamed_model(self):
        cfg = qwen_config()
        sel = models.resolve_request_selection(
            cfg, "用provider3画一只猫", provider="provider3", model="Qwen"
        )
        self.assertEqual((sel.provider, sel.model, sel.strict), ("provider3", "", None))

    def test_provider_and_model_both_named(self):
        cfg = qwen_config()
        sel = models.resolve_request_selection(
            cfg, "用provider3的Qwen画一只猫", provider="provider3", model="Qwen"
        )
        self.assertEqual((sel.provider, sel.model, sel.strict), ("provider3", "Qwen", None))

    def test_continuation_keeps_unnamed_model(self):
        cfg = qwen_config()
        for text in ("上一张继续用Qwen", "还是刚才那个，再画一张", "重试上一张"):
            with self.subTest(text=text):
                sel = models.resolve_request_selection(
                    cfg, text, provider="provider3", model="Qwen"
                )
                self.assertEqual((sel.provider, sel.model), ("provider3", "Qwen"))

    def test_negated_model_is_cleared(self):
        cfg = qwen_config()
        sel = models.resolve_request_selection(
            cfg, "不要Qwen，画一只猫", provider="provider3", model="Qwen"
        )
        self.assertEqual((sel.provider, sel.model), ("", ""))

    def test_explicit_allow_unnamed_model_keeps_tool_choice(self):
        cfg = qwen_config()
        sel = models.resolve_request_selection(
            cfg, "正常自拍一张", provider="provider3", model="Qwen",
            allow_unnamed_model=True,
        )
        self.assertEqual((sel.provider, sel.model), ("provider3", "Qwen"))

    def test_multiple_only_targets_rejected(self):
        with self.assertRaises(models.ModelSelectionError):
            models.resolve_request_selection(self.cfg, "只用安卓，还是只用苹果？")

    def test_frozen_plan_legacy_and_mismatch(self):
        sel = models.resolve_request_selection(self.cfg, "只用安卓画猫")
        with self.assertRaises(models.ModelSelectionError):
            sel.check_frozen_plan([{"provider": "p1", "model_options": None}])
        with self.assertRaises(models.ModelSelectionError):
            sel.check_frozen_plan([{"provider": "p1", "model_options": {"name": "苹果", "model": "x"}}])
        sel.check_frozen_plan([{"provider": "p1", "model_options": {"name": "安卓", "model": "gpt-image-2.6"}}])


class MediaIntentTests(unittest.TestCase):
    def test_media_phrases_hit(self):
        for text in (
            "画一只橘猫",
            "用K2自拍一张",
            "生成一张横版海报",
            "帮我改一下这张图",
            "整一段十秒的视频",
        ):
            self.assertTrue(generation_planning.has_media_intent(text), text)

    def test_chat_phrases_miss(self):
        for text in ("今天天气不错", "我们聊聊代码", "这个函数为什么报错"):
            self.assertFalse(generation_planning.has_media_intent(text), text)

    def test_empty_input(self):
        self.assertFalse(generation_planning.has_media_intent(""))
        self.assertFalse(generation_planning.has_media_intent(None))


class WiringTests(unittest.TestCase):
    def read(self, rel):
        return (ROOT / rel).read_text(encoding="utf-8")

    def test_four_creation_sites_freeze_selection(self):
        tree = ast.parse(self.read("main.py"))
        calls = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "_request_model_selection":
                calls += 1
        self.assertEqual(calls, 4)
        src = self.read("main.py")

        self.assertIn("_chain_issue_text", src)
        self.assertIn("ChainItem(", src)

    def test_runtime_has_no_removed_symbols(self):
        for rel in ("main.py", "core/model_presets.py", "core/chains.py", "core/settings.py", "core/provider_registry.py", "core/credential_guard.py"):
            src = self.read(rel)
            for symbol in ("ROOT_MODEL_REF", "assert_root_model_credentials", "_append_fallback", "normalize_model_presets"):
                self.assertNotIn(symbol, src, rel)

    def test_schema_and_docs_use_model_rows(self):
        schema = json.loads(self.read("schema.json"))
        self.assertIn("models", schema["providers"]["hint"])
        self.assertIn("provider", schema["chains"]["hint"])
        self.assertNotIn("model_presets", schema["providers"]["hint"])
        readme = self.read("README.md")
        self.assertIn("模型行", readme)
        self.assertNotIn("模型预设字段表", readme)

    def test_ui_metadata_contract(self):
        # 界面靠这份元数据渲染模型行上限和能力表；键名对不上就整块读不到。
        self.assertIn('"model_row_meta": settings_mod.model_row_meta()', self.read("main.py"))
        meta = settings.model_row_meta()
        self.assertIn("max_models_per_provider", meta)
        self.assertIsInstance(meta["template_features"], dict)
        self.assertTrue(meta["template_features"])
        self.assertGreaterEqual(meta["max_models_per_provider"], 1)
        web = self.read("web/configuration-state.js")
        self.assertIn("data.model_row_meta", web)
        self.assertIn("template_features", self.read("web/chain-view.js"))

    def test_tool_guide_does_not_require_lookup(self):
        src = self.read("main.py")
        self.assertNotIn("未知名称先查list_image_models", src)
        # 三个生成工具的 model 字段各一句；常驻说明 _TOOL_GUIDE 已在 0.15.9 删除。
        self.assertEqual(src.count("只有用户本轮原话点名才填"), 3)
        self.assertIn('self._set_front_hint(req, "aiimg_models",', src)
        self.assertIn("不要自行补场景、穿搭、光线、表情、镜头或动作", src)
        self.assertIn("_SELFIE_DEFAULT_PROMPT", src)
        self.assertIn("selfie_prompt_prefix", src)
        planning = self.read("core/generation_planning.py")
        self.assertIn("def has_media_intent(text: str) -> bool", planning)

    def test_py310_syntax(self):
        files = ["main.py", "core/model_presets.py", "core/chains.py", "core/settings.py", "core/provider_registry.py", "core/credential_guard.py", "compat/kira_runtime.py"]
        for rel in files:
            ast.parse(self.read(rel), feature_version=(3, 10))


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1)
    total = result.result.testsRun
    failures = len(result.result.failures) + len(result.result.errors)
    print(json.dumps({"kind": "model-rows-regression", "tests_run": total, "failures": failures, "passed": failures == 0}, ensure_ascii=False))
    sys.exit(0 if failures == 0 else 1)
