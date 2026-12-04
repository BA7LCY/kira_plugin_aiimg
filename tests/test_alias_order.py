"""0.15.0「同名别名」手排顺序（alias_order）的标准库回归。

覆盖三块：
1. `normalize_alias_order` 的容错（坏数据不拦加载/保存，只丢掉这一条）；
2. `resolve_model_chain` 点名时跨连接的先后：首选连接 → 手排顺序 → 链路 → 连接顺序；
3. `settings.normalize` / `mask_providers` / `revision` 对该键的保存与透传。

不依赖 pytest，直接 `python tests/test_alias_order.py`。
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import model_presets as models  # noqa: E402
from core import settings  # noqa: E402

APPLE_MODEL = "gpt-image-2.5-flare"
ANDROID_MODEL = "gpt-image-2.6"

PINYIN_APPLE = "苹果"


def provider(pid, rows, *, template="openai_images"):
    return {
        "id": pid,
        "template_key": template,
        "base_url": "https://example.invalid/v1",
        "api_keys": ["demo-key-0001"],
        "models": [dict(row) for row in rows],
    }


def two_provider_config(chains_map=None, alias_order=None):
    config = {
        "providers": [
            provider("p1", [{"model": APPLE_MODEL, "name": PINYIN_APPLE}]),
            provider("p2", [{"model": ANDROID_MODEL, "name": PINYIN_APPLE}]),
        ],
        "chains": chains_map if chains_map is not None else {},
    }
    if alias_order is not None:
        config["alias_order"] = alias_order
    return config


def rows_of_order(config, model=PINYIN_APPLE, **kwargs):
    return [[item.provider_id, item.model] for item in models.resolve_model_chain(config, "generate_image", model=model, **kwargs)]


class NormalizeAliasOrderTests(unittest.TestCase):
    def test_non_mapping_returns_empty(self):
        for raw in (None, [], "x", 3, [{"provider": "p1"}]):
            self.assertEqual(models.normalize_alias_order(raw), {}, msg=repr(raw))

    def test_keeps_order_and_strips_whitespace(self):
        order = models.normalize_alias_order({
            " 苹果 ": [
                {"provider": " p2 ", "model": " " + ANDROID_MODEL + " "},
                {"provider": "p1", "model": APPLE_MODEL},
            ],
        })
        self.assertEqual(list(order), [PINYIN_APPLE])
        self.assertEqual(order[PINYIN_APPLE], [
            {"provider": "p2", "model": ANDROID_MODEL},
            {"provider": "p1", "model": APPLE_MODEL},
        ])

    def test_drops_bad_members_without_raising(self):
        order = models.normalize_alias_order({
            "苹果": [
                {"provider": "p1", "model": APPLE_MODEL},
                {"provider": "p1", "model": APPLE_MODEL},  # 重复
                {"provider": "", "model": APPLE_MODEL},  # 缺连接
                {"provider": "p1", "model": ""},  # 缺模型
                "p1/" + APPLE_MODEL,  # 不是对象
                {"provider": "p2", "model": ANDROID_MODEL},
            ],
            "视频组": "p1/" + APPLE_MODEL,  # 值不是列表
            "空的": [{"provider": "", "model": ""}],  # 全坏
            12: [{"provider": "p1", "model": APPLE_MODEL}],  # 键是数字
        })
        self.assertEqual(order["苹果"], [
            {"provider": "p1", "model": APPLE_MODEL},
            {"provider": "p2", "model": ANDROID_MODEL},
        ])
        self.assertNotIn("视频组", order)
        self.assertNotIn("空的", order)
        self.assertIn("12", order)

    def test_filters_unknown_rows_when_providers_given(self):
        providers = two_provider_config()["providers"]
        order = models.normalize_alias_order({
            "苹果": [
                {"provider": "p9", "model": APPLE_MODEL},  # 连接不存在
                {"provider": "p1", "model": "not-a-model"},  # 模型不在这一行
                {"provider": "p2", "model": ANDROID_MODEL},
                {"provider": "p1", "model": APPLE_MODEL},
            ],
            "整组都没了": [{"provider": "p9", "model": APPLE_MODEL}],
        }, providers)
        self.assertEqual(order["苹果"], [
            {"provider": "p2", "model": ANDROID_MODEL},
            {"provider": "p1", "model": APPLE_MODEL},
        ])
        self.assertNotIn("整组都没了", order)

    def test_alias_name_is_truncated(self):
        long_name = "别" * (models.ALIAS_NAME_LIMIT + 20)
        order = models.normalize_alias_order({long_name: [{"provider": "p1", "model": APPLE_MODEL}]})
        self.assertEqual(list(order), [long_name[: models.ALIAS_NAME_LIMIT]])

    def test_limits_members_and_groups(self):
        pairs = [{"provider": "p%d" % index, "model": "m"} for index in range(models.MAX_ALIAS_ORDER_MEMBERS + 5)]
        single = models.normalize_alias_order({"一组": pairs})
        self.assertEqual(len(single["一组"]), models.MAX_ALIAS_ORDER_MEMBERS)
        many = models.normalize_alias_order({
            "别名%d" % index: [{"provider": "p1", "model": "m"}] for index in range(models.MAX_ALIAS_ORDER_NAMES + 5)
        })
        self.assertEqual(len(many), models.MAX_ALIAS_ORDER_NAMES)

    def test_alias_keys_are_case_sensitive_for_storage(self):
        order = models.normalize_alias_order({
            "Apple": [{"provider": "p1", "model": APPLE_MODEL}],
            "apple": [{"provider": "p2", "model": ANDROID_MODEL}],
        })
        self.assertEqual(len(order), 2)


class ResolveChainAliasOrderTests(unittest.TestCase):
    def test_default_order_without_manual(self):
        # 不排就是默认链路：按连接顺序把所有可用模型依次试。
        config = two_provider_config()
        self.assertEqual(rows_of_order(config), [["p1", APPLE_MODEL], ["p2", ANDROID_MODEL]])

    def test_manual_order_overrides_provider_order(self):
        config = two_provider_config(alias_order={
            PINYIN_APPLE: [
                {"provider": "p2", "model": ANDROID_MODEL},
                {"provider": "p1", "model": APPLE_MODEL},
            ],
        })
        self.assertEqual(rows_of_order(config), [["p2", ANDROID_MODEL], ["p1", APPLE_MODEL]])

    def test_manual_order_beats_chain_order(self):
        config = two_provider_config(
            {"generate_image": [
                {"provider": "p2", "model": ANDROID_MODEL},
                {"provider": "p1", "model": APPLE_MODEL},
            ]},
            alias_order={
                PINYIN_APPLE: [
                    {"provider": "p1", "model": APPLE_MODEL},
                    {"provider": "p2", "model": ANDROID_MODEL},
                ],
            },
        )
        self.assertEqual(rows_of_order(config), [["p1", APPLE_MODEL], ["p2", ANDROID_MODEL]])

    def test_member_missing_from_manual_falls_back_to_chain(self):
        # 只排了 p2：它先试；p1 没排过，仍按链路顺序跟在后面。
        config = two_provider_config(
            {"generate_image": [
                {"provider": "p1", "model": APPLE_MODEL},
                {"provider": "p2", "model": ANDROID_MODEL},
            ]},
            alias_order={PINYIN_APPLE: [{"provider": "p2", "model": ANDROID_MODEL}]},
        )
        self.assertEqual(rows_of_order(config), [["p2", ANDROID_MODEL], ["p1", APPLE_MODEL]])

    def test_alias_key_and_request_are_case_insensitive(self):
        config = {
            "providers": [
                provider("p1", [{"model": APPLE_MODEL, "name": "Apple"}]),
                provider("p2", [{"model": ANDROID_MODEL, "name": "apple"}]),
            ],
            "chains": {},
            "alias_order": {"APPLE": [
                {"provider": "p2", "model": ANDROID_MODEL},
                {"provider": "p1", "model": APPLE_MODEL},
            ]},
        }
        self.assertEqual(rows_of_order(config, model="Apple"), [["p2", ANDROID_MODEL], ["p1", APPLE_MODEL]])

    def test_preferred_provider_wins_over_manual_order(self):
        config = two_provider_config(alias_order={
            PINYIN_APPLE: [
                {"provider": "p1", "model": APPLE_MODEL},
                {"provider": "p2", "model": ANDROID_MODEL},
            ],
        })
        self.assertEqual(rows_of_order(config, provider="p2"), [["p2", ANDROID_MODEL], ["p1", APPLE_MODEL]])

    def test_strict_keeps_only_preferred_provider(self):
        config = two_provider_config(alias_order={
            PINYIN_APPLE: [
                {"provider": "p2", "model": ANDROID_MODEL},
                {"provider": "p1", "model": APPLE_MODEL},
            ],
        })
        self.assertEqual(rows_of_order(config, provider="p1", strict=True), [["p1", APPLE_MODEL]])
        self.assertEqual(rows_of_order(config, provider="p1"), [["p1", APPLE_MODEL], ["p2", ANDROID_MODEL]])

    def test_stale_alias_order_is_harmless(self):
        # 删过连接、换过模型 ID 之后，旧顺序里的条目就失效；有效的部分继续生效。
        config = two_provider_config(alias_order={
            PINYIN_APPLE: [
                {"provider": "gone", "model": APPLE_MODEL},
                {"provider": "p2", "model": ANDROID_MODEL},
                {"provider": "p1", "model": APPLE_MODEL},
            ],
        })
        self.assertEqual(rows_of_order(config), [["p2", ANDROID_MODEL], ["p1", APPLE_MODEL]])

    def test_broken_alias_order_does_not_raise(self):
        config = two_provider_config(alias_order={"苹果": "p2/" + ANDROID_MODEL})
        self.assertEqual(rows_of_order(config), [["p1", APPLE_MODEL], ["p2", ANDROID_MODEL]])

    def test_fallback_still_follows_chains(self):
        # 手排只决定「点名这一组的先后」；组后面的兜底仍按功能链路。
        config = two_provider_config(
            {"generate_image": [
                {"provider": "p2", "model": ANDROID_MODEL},
                {"provider": "p1", "model": APPLE_MODEL},
            ]},
            alias_order={
                PINYIN_APPLE: [
                    {"provider": "p1", "model": APPLE_MODEL},
                    {"provider": "p2", "model": ANDROID_MODEL},
                ],
            },
        )
        self.assertEqual(rows_of_order(config), [["p1", APPLE_MODEL], ["p2", ANDROID_MODEL]])
        self.assertEqual(rows_of_order(config, model=ANDROID_MODEL), [["p2", ANDROID_MODEL], ["p1", APPLE_MODEL]])


class SettingsAliasOrderTests(unittest.TestCase):
    def test_normalize_keeps_only_existing_rows(self):
        config = two_provider_config(alias_order={
            PINYIN_APPLE: [
                {"provider": "p2", "model": ANDROID_MODEL},
                {"provider": "p9", "model": APPLE_MODEL},
            ],
        })
        saved = settings.normalize(config, strict_chains=True)
        self.assertEqual(saved["alias_order"], {PINYIN_APPLE: [{"provider": "p2", "model": ANDROID_MODEL}]})

    def test_normalize_omits_key_when_absent(self):
        saved = settings.normalize(two_provider_config(), strict_chains=True)
        self.assertNotIn("alias_order", saved)

    def test_mask_providers_passes_order_through(self):
        config = two_provider_config(alias_order={
            PINYIN_APPLE: [
                {"provider": "p2", "model": ANDROID_MODEL},
                {"provider": "p1", "model": APPLE_MODEL},
            ],
        })
        masked = settings.mask_providers(settings.normalize(config, strict_chains=True))
        self.assertEqual(masked["alias_order"][PINYIN_APPLE], [
            {"provider": "p2", "model": ANDROID_MODEL},
            {"provider": "p1", "model": APPLE_MODEL},
        ])

    def test_revision_changes_with_order(self):
        plain = settings.normalize(two_provider_config(), strict_chains=True)
        ordered = settings.normalize(two_provider_config(alias_order={
            PINYIN_APPLE: [{"provider": "p2", "model": ANDROID_MODEL}],
        }), strict_chains=True)
        self.assertNotEqual(settings.revision(plain), settings.revision(ordered))

    def test_with_defaults_keeps_order(self):
        config = settings.normalize(two_provider_config(alias_order={
            PINYIN_APPLE: [{"provider": "p2", "model": ANDROID_MODEL}],
        }), strict_chains=True)
        self.assertIn("alias_order", settings.with_defaults(config))
        self.assertEqual(settings.with_defaults(config)["alias_order"], config["alias_order"])

    def test_order_survives_a_normalize_round_trip(self):
        # 前端保存发回后端拿到的配置，再规范化一次不能把顺序弄丢或弄乱。
        first = settings.normalize(two_provider_config(alias_order={
            PINYIN_APPLE: [
                {"provider": "p2", "model": ANDROID_MODEL},
                {"provider": "p1", "model": APPLE_MODEL},
            ],
        }), strict_chains=True)
        # 真实保存时 main.py 会先 restore_keys 再把掩码换回已存密钥，这里照同一条路子走。
        incoming = settings.restore_keys(settings.mask_providers(first), first)
        second = settings.normalize(incoming, strict_chains=True)
        self.assertEqual(second["alias_order"], first["alias_order"])


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1)
    total = result.result.testsRun
    failures = len(result.result.failures) + len(result.result.errors)
    print(json.dumps({"kind": "alias-order-regression", "tests_run": total, "failures": failures, "passed": failures == 0}, ensure_ascii=False))
    sys.exit(0 if failures == 0 else 1)
