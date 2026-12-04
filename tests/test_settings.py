"""设置辅助函数测试：默认值、修订号、校验与链规范化。"""

import pytest

from core import prompt as P
from core import settings as S


def _provider(template="openai_images", provider_id="main", **overrides):
    values = dict(S.provider_defaults(template))
    values["id"] = provider_id
    values["base_url"] = overrides.pop("base_url", "https://api.example.com/v1")
    values["models"] = [{"model": overrides.pop("model", "gpt-image-1"), "name": ""}]
    values.update(overrides)
    return values


def test_with_defaults_fills_every_section():
    config = S.with_defaults({})

    assert config["section_queue"]["max_running"] == 2
    assert config["section_gallery"]["max_count"] == 50
    assert config["providers"] == []
    assert config["chains"] == {}
    assert set(S.sections()) <= set(config)


def test_feature_defaults_use_1024_sizes():
    features = S.with_defaults({})["section_features"]

    assert features["prefer_resolution"] is True
    assert features["draw_default_output"] == "1024x1024"
    assert features["edit_default_output"] == "1024x1024"
    assert features["selfie_default_output"] == "768x1024"


def test_video_whitelist_multiline_keeps_string_config():
    field = S.sections()["section_features"]["fields"]["video_whitelist"]
    assert field["type"] == "textarea"
    assert S.normalize({})["section_features"]["video_whitelist"] == ""

    saved = "123456\r\nqq:6789\n"
    config = {"section_features": {"video_whitelist": saved}}
    assert S.normalize(config)["section_features"]["video_whitelist"] == saved
    for value, reason in ((["123456"], "文字"), ("1" * 20001, "20000")):
        with pytest.raises(ValueError, match=reason):
            S.normalize({"section_features": {"video_whitelist": value}})


def test_revision_is_stable_and_content_sensitive():
    first = {"a": 1, "b": [1, 2]}
    second = {"b": [1, 2], "a": 1}

    assert S.revision(first) == S.revision(second)
    assert len(S.revision(first)) == 64
    assert S.revision(first) != S.revision({"a": 2, "b": [1, 2]})


def test_normalize_keeps_sections_and_parses_chain_items():
    """1.0 只认「连接 + 模型」的链项；旧字符串写法读不出来，直接跳过。"""
    config = S.with_defaults({})
    config["providers"] = [_provider(), _provider(provider_id="backup")]
    config["chains"] = {
        "generate_image": [
            {"provider": "main", "model": "gpt-image-1"},
            {"provider": "backup", "model": "gpt-image-1", "output": "4K"},
            "backup:4K",
        ]
    }

    normalized = S.normalize(config)

    assert normalized["section_queue"]["max_running"] == 2
    assert [item["id"] for item in normalized["providers"]] == ["main", "backup"]
    assert normalized["chains"]["generate_image"] == [
        {"provider": "main", "model": "gpt-image-1", "output": ""},
        {"provider": "backup", "model": "gpt-image-1", "output": "4K"},
    ]


def test_normalize_rejects_wrong_section_type():
    config = S.with_defaults({})
    config["section_queue"]["max_running"] = "two"

    with pytest.raises(ValueError, match="整数"):
        S.normalize(config)


def test_batch_limits_have_no_upper_bound():
    config = S.with_defaults({})
    config["section_queue"]["batch_max_count"] = 500
    config["section_queue"]["batch_concurrency"] = 64

    normalized = S.normalize(config)

    assert normalized["section_queue"]["batch_max_count"] == 500
    assert normalized["section_queue"]["batch_concurrency"] == 64
    fields = S.sections()["section_queue"]["fields"]
    assert "max" not in fields["batch_max_count"]
    assert "max" not in fields["batch_concurrency"]


def test_normalize_provider_reports_missing_field():
    config = S.with_defaults({})
    provider = _provider()
    provider["base_url"] = ""
    config["providers"] = [provider]

    with pytest.raises(ValueError, match="还缺接口地址"):
        S.normalize(config)


def test_normalize_rejects_duplicate_provider_ids():
    config = S.with_defaults({})
    config["providers"] = [_provider(), _provider()]

    with pytest.raises(ValueError, match="重复"):
        S.normalize(config)


def test_provider_defaults_match_template_kind():
    chat = S.provider_defaults("openai_chat")
    video = S.provider_defaults("agnes_video")

    assert chat["prompt_template"].startswith("{{prompt}}")
    assert "Return exactly one image" in chat["prompt_template"]
    assert chat["generate_request_mode"] == "auto"
    assert chat["max_concurrent"] == 0
    assert "supports_edit" not in video
    assert video["max_concurrent"] == 0
    assert video["request_interval_seconds"] == 61
    assert video["timeout_seconds"] == 1800
    assert video["poll_interval_seconds"] == 61
    assert video["max_retries"] == 3
    assert video["mode"] == "auto"
    assert video["size"] == "720P"
    assert video["aspect_ratio"] == "16:9"


def test_provider_concurrency_is_editable_in_every_template():
    fields = S.field_meta()

    assert fields["max_concurrent"]["type"] == "integer"
    assert fields["max_concurrent"]["maximum"] == 32
    for template in S.template_catalog():
        assert "max_concurrent" in template["fields"], template["key"]


def test_queue_exposes_circuit_breaker_fields():
    fields = S.sections()["section_queue"]["fields"]

    assert fields["provider_failure_threshold"]["default"] == 3
    assert fields["provider_cooldown_seconds"]["default"] == 120


def test_warnings_report_unknown_chain_provider():
    config = S.with_defaults({})
    config["chains"] = {"generate_image": ["ghost"]}

    notes = S.warnings(config)

    assert any("ghost" in note for note in notes)
    assert any("还没有配置服务商" in note for note in notes)


def test_textarea_fields_reject_list_values():
    config = S.with_defaults({})
    config["section_access"]["whitelist"] = ["qq:123", "456"]

    with pytest.raises(ValueError, match="需要填文字"):
        S.normalize(config)


def test_info_fields_are_not_written_to_config():
    config = S.with_defaults({})

    assert "welcome_info" not in config


def test_framework_schema_hides_console_only_fields():
    features = S.schema()["section_features"]["fields"]
    studio = S.schema()["section_studio"]["fields"]

    assert "selfie_reference_files" not in features
    assert "selfie_include_uploads" not in features
    assert "selfie_use_persona" not in features
    # 自拍三项搬进摄影棚，设置页的「功能」里不再有它们。
    assert "selfie_follow_edit_chain" not in features
    assert "selfie_follow_edit_chain" not in studio


def test_prompt_keys_live_only_in_the_prompt_card():
    features = S.schema()["section_features"]["fields"]
    prompts = S.schema()["section_prompts"]["fields"]
    studio = S.schema()["section_studio"]["fields"]

    for key in (
        "result_notification_prompt",
        "draw_presets",
        "edit_presets",
        "presets_prompt",
    ):
        assert key not in features
        assert key in prompts
    for key in ("selfie_prompt_prefix", "selfie_video_frame_template"):
        assert key not in features
        assert key not in prompts
        assert key in studio


def test_console_sections_expose_console_only_fields():
    fields = S.sections()[S.CONSOLE_ONLY_SECTION]["fields"]

    for name, definition in S.CONSOLE_ONLY_FIELDS.items():
        assert fields[name]["name"] == definition["name"]
        assert fields[name]["hint"] == definition.get("note", "")


def test_console_only_fields_follow_the_order_of_the_saved_layout():
    keys = list(S.sections()["section_studio"]["fields"])
    features = list(S.sections()["section_features"]["fields"])

    assert keys[:10] == [
        "random_enabled",
        "random_chance_style",
        "random_chance_hair",
        "random_chance_clothing",
        "random_chance_scene",
        "random_chance_action",
        "random_chance_expression",
        "random_chance_camera",
        "random_chance_item",
        "random_chance_unclassified",
    ]
    assert keys[10:12] == [
        "selfie_prompt_prefix",
        "selfie_video_frame_template",
    ]
    assert keys[12] == "selfie_reference_files"
    assert "selfie_reference_files" not in features
    assert "selfie_use_persona" not in features


def test_prompt_card_keeps_only_the_wording_people_can_edit():
    keys = list(S.sections()["section_prompts"]["fields"])

    assert keys == [
        "result_notification_prompt",
        "draw_presets",
        "edit_presets",
        "video_presets",
        "presets_prompt",
    ]


def test_reference_notes_are_no_longer_configurable():
    prompts = S.schema()["section_prompts"]["fields"]

    assert not [key for key in prompts if key.startswith("reference_")]
    assert "media_hint_with_images" not in prompts
    assert "media_hint_without_images" not in prompts
    # 文案还在，只是搬进代码，由提示词模块直接给出。
    assert P.REFERENCE_ROLE_PROMPTS["persona"]
    assert "{{count}}" in P.MEDIA_HINT_WITH_IMAGES


def test_studio_card_hides_the_obsolete_chain_switch():
    fields = S.schema()["section_studio"]["fields"]

    assert "selfie_follow_edit_chain" not in fields
    assert fields["selfie_prompt_prefix"]["default"] == ""
    assert "留空时用内置默认" in fields["selfie_prompt_prefix"]["note"]
    assert "{{prompt}}" in fields["selfie_video_frame_template"]["default"]


@pytest.mark.parametrize(("section", "name", "value"), (
    ("section_studio", "rotate_enabled", True),
    ("section_studio", "selfie_follow_edit_chain", False),
    ("section_features", "selfie_follow_edit_chain", True),
    ("section_prompts", "selfie_prompt_prefix", "旧前缀原文"),
    ("section_prompts", "selfie_video_frame_template", "旧模板原文"),
    ("section_features", "selfie_use_persona", None),
    ("section_features", "selfie_include_uploads", True),
    ("section_access", "people_scope", "global"),
    ("section_features", "people_scope", {"old": True}),
    ("", "selfie_use_persona", False),
    ("", "people_scope", ["旧配置"]),
))
def test_obsolete_studio_and_access_keys_are_kept_verbatim(section, name, value):
    """1.0 起不再识别旧配置：旧键既不迁移也不报错，原样留在配置里。"""
    config = S.with_defaults({})
    target = config[section] if section else config
    target[name] = value

    out = S.normalize(config)

    kept = out[section][name] if section else out[name]
    assert kept == value, f"{section}.{name} 应当原样保留"
    assert config["section_studio"]["selfie_prompt_prefix"] == ""


def test_current_selfie_options_remain_in_the_studio_card():
    config = S.normalize({"section_studio": {"selfie_prompt_prefix": "现行前缀"}})
    assert config["section_studio"]["selfie_prompt_prefix"] == "现行前缀"
    assert "selfie_prompt_prefix" not in config["section_prompts"]


def test_the_people_list_is_never_written_back():
    config = S.with_defaults({})
    config["section_studio"]["selfie_reference_files"] = "refs/a.png"

    out = S.normalize(config)

    assert "selfie_reference_files" not in out["section_studio"]


def test_gallery_cleanup_defaults_are_finite():
    fields = S.schema()["section_gallery"]["fields"]

    assert fields["max_count"]["default"] == 50
    assert fields["retention_days"]["default"] == 14
    assert fields["selfie_max_count"]["default"] == 50
    assert fields["selfie_retention_days"]["default"] == 14
    assert fields["video_max_count"]["default"] == 20
    assert fields["video_retention_days"]["default"] == 14


def test_delivery_timeouts_are_declared_first_in_advanced():
    fields = S.schema()["section_advanced"]["fields"]
    keys = list(fields)

    assert keys[:2] == ["delivery_timeout_seconds", "video_send_timeout_seconds"]
    assert fields["delivery_timeout_seconds"]["default"] == 90
    assert fields["delivery_timeout_seconds"]["min"] == 10
    assert fields["delivery_timeout_seconds"]["max"] == 300
    assert fields["video_send_timeout_seconds"]["default"] == 180
    assert fields["video_send_timeout_seconds"]["min"] == 30
    assert fields["video_send_timeout_seconds"]["max"] == 600


def test_prompt_values_live_only_in_the_new_card():
    config = S.with_defaults({})
    config["section_prompts"]["draw_presets"] = "手办化:figurine"

    out = S.normalize(config)

    assert out["section_prompts"]["draw_presets"] == "手办化:figurine"
    assert "draw_presets" not in out["section_features"]


def test_framework_schema_hides_legacy_chain_toggle_and_keeps_fixed_persona_selfies():
    fields = S.schema()["section_features"]["fields"]
    studio = S.schema()["section_studio"]["fields"]

    assert "selfie_use_persona" not in fields
    assert "selfie_use_persona" not in S.CONSOLE_ONLY_FIELDS
    assert "selfie_follow_edit_chain" not in fields
    assert "selfie_follow_edit_chain" not in studio
    assert "selfie_reference_files" not in fields
    assert "Kira当前人设" in fields["selfie_enabled"]["note"]
    assert "不会回退" in fields["selfie_enabled"]["note"]


def test_people_library_layout_hint_describes_names_and_per_person_access():
    field = S.sections()["section_studio"]["fields"]["selfie_reference_files"]

    assert field["name"] == "合影人物参考图"
    assert "人设自拍图由Kira人设设置；上传的是人物库" in field["hint"]
    assert "每人最多2张" in field["hint"]
    assert "本人ID" in field["hint"]
    assert "allowed_senders" in field["hint"]
    assert "留空默认本人" in field["hint"]
    assert "本人ID也空时仅管理员能用" in field["hint"]


@pytest.mark.parametrize("legacy_files", ["", "refs/old.png", ["refs/old.png"], {"files": ["refs/old.png"]}, None])
def test_layout_only_values_stay_out_of_the_saved_config(legacy_files):
    config = S.with_defaults({})
    assert config["section_studio"]["selfie_reference_files"] == ""
    config["section_studio"]["selfie_reference_files"] = legacy_files
    config["section_prompts"]["draw_presets"] = "手办化:figurine"

    out = S.normalize(config)

    assert out["section_prompts"]["draw_presets"] == "手办化:figurine"
    assert "draw_presets" not in out["section_features"]
    # 无论有没有残留旧值，后端文件元数据都不能进入配置。
    assert "selfie_reference_files" not in out["section_studio"]
    assert config["section_studio"]["selfie_reference_files"] == legacy_files
    assert "people" not in out
    assert "people_library" not in out


def test_sections_start_collapsed():
    for definition in S.sections().values():
        assert definition.get("collapsed") is True
