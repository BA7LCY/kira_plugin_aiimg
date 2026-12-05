"""参数档位回退：识别被拒参数、过滤与落盘。"""

import json

import pytest

from core.param_tiers import DROPPABLE, ParamTiers


def test_keys_in_reads_the_rejected_parameter_names():
    assert ParamTiers.keys_in("Unknown parameter: quality") == {"quality"}
    assert ParamTiers.keys_in("unsupported field 'output_compression'") == {
        "output_compression"
    }
    assert ParamTiers.keys_in("compression must be between 0 and 100") == {
        "output_compression"
    }
    assert ParamTiers.keys_in("moderation is not available for this model") == {"moderation"}
    assert ParamTiers.keys_in("") == set()
    assert ParamTiers.keys_in("HTTP 400 bad request") == set()


def test_keys_in_ignores_structural_parameters():
    """n 与 output_format 是用户明确要的，不能悄悄降级。"""
    assert ParamTiers.keys_in("invalid n: must be 1") == set()
    assert ParamTiers.keys_in("image format not supported") == set()


def test_filter_drops_only_what_this_provider_rejected():
    tiers = ParamTiers(None)
    params = {"quality": "high", "output_compression": 80, "output_format": "webp"}

    assert tiers.filter("p1", params) == params
    tiers.note_rejected("p1", ["output_compression"])

    assert tiers.filter("p1", params) == {"quality": "high", "output_format": "webp"}
    assert tiers.filter("p2", params) == params
    assert params == {
        "quality": "high",
        "output_compression": 80,
        "output_format": "webp",
    }


def test_note_rejected_ignores_unknown_keys():
    tiers = ParamTiers(None)
    assert tiers.note_rejected("p1", ["n", "output_format"]) == set()
    assert tiers.dropped("p1") == set()


def test_records_survive_a_reload(tmp_path):
    path = tmp_path / "param_tiers.json"
    tiers = ParamTiers(path)
    tiers.note_rejected("p1", ["quality", "background"])

    reloaded = ParamTiers(path)

    assert reloaded.dropped("p1") == {"quality", "background"}
    assert reloaded.dropped("p2") == set()


def test_corrupt_file_is_ignored(tmp_path):
    path = tmp_path / "param_tiers.json"
    path.write_text("{not json", encoding="utf-8")

    assert ParamTiers(path).dropped("p1") == set()


def test_corrupt_file_is_backed_up_before_a_rewrite(tmp_path):
    path = tmp_path / "param_tiers.json"
    path.write_text("{not json", encoding="utf-8")

    tiers = ParamTiers(path)
    tiers.note_rejected("p1", ["quality"])

    backups = list(tmp_path.glob("param_tiers.json.bad-*"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == "{not json"
    # 新记录照常可用，坏文件已经留档。
    assert ParamTiers(path).dropped("p1") == {"quality"}


def test_unknown_keys_in_the_file_are_dropped_on_load(tmp_path):
    path = tmp_path / "param_tiers.json"
    path.write_text(
        json.dumps({"version": 1, "providers": {"p1": ["quality", "n", "bogus"]}}),
        encoding="utf-8",
    )

    assert ParamTiers(path).dropped("p1") == {"quality"}


def test_reset_clears_one_provider_or_everything(tmp_path):
    path = tmp_path / "param_tiers.json"
    tiers = ParamTiers(path)
    tiers.note_rejected("p1", ["quality"])
    tiers.note_rejected("p2", ["background"])

    tiers.reset("p1")
    assert tiers.dropped("p1") == set()
    assert tiers.dropped("p2") == {"background"}

    tiers.reset()
    assert ParamTiers(path)._dropped == {}


def test_every_droppable_key_has_an_alias_entry():
    from core.param_tiers import _ALIASES

    assert set(_ALIASES) == set(DROPPABLE)


@pytest.mark.parametrize("provider_id", ["", "未知"])
def test_missing_provider_ids_do_not_crash(provider_id):
    tiers = ParamTiers(None)
    assert tiers.dropped(provider_id) == set()
    assert tiers.filter(provider_id, {"quality": "high"}) == {"quality": "high"}

@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("HTTP 400: unknown parameter 'quality'", {"quality"}),
        ("unsupported field 'output_compression'; quality=high", {"output_compression"}),
        ("quality is not supported for this model", {"quality"}),
        ("Invalid value for background", {"background"}),
        ("compression must be between 0 and 100", {"output_compression"}),
        ("moderation字段不支持", {"moderation"}),
        ("不支持参数 quality", {"quality"}),
        ("HTTP 500: quality upstream failure", set()),
        ("HTTP 400: unknown parameter 'low_quality'", set()),
        ("unknown field output_format; quality=high", set()),
        ("HTTP 400: bad request; background timeout", set()),
    ],
)
def test_rejected_keys_requires_an_explicit_named_rejection(message, expected):
    assert ParamTiers.rejected_keys(message) == expected

