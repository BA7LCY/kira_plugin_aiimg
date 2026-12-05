"""参考图桥接测试：来源校验、去重与字节预算。"""

from __future__ import annotations

from pathlib import Path

import pytest

from core import refbridge


def _photo(path: Path, payload: bytes = b"") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload or (b"\x89PNG\r\n\x1a\n" + path.name.encode("utf-8")))
    return path


def test_classify_names_every_source(tmp_path):
    attachments = [_photo(tmp_path / "msg.png")]
    quoted = [_photo(tmp_path / "quoted.png")]
    gallery = _photo(tmp_path / "gallery" / "g.png")
    upload = _photo(tmp_path / "refs" / "u.png")
    persona = _photo(tmp_path / "persona.png")
    studio = _photo(tmp_path / "studio" / "images" / "s.png")

    assert (
        refbridge.classify(
            attachments[0], attachments=attachments, gallery_dir=tmp_path / "gallery"
        )
        == refbridge.SOURCE_MESSAGE
    )
    assert (
        refbridge.classify(quoted[0], quoted=quoted, gallery_dir=tmp_path / "gallery")
        == refbridge.SOURCE_QUOTED
    )
    assert (
        refbridge.classify(gallery, gallery_dir=tmp_path / "gallery")
        == refbridge.SOURCE_GALLERY
    )
    assert (
        refbridge.classify(upload, refs_dir=tmp_path / "refs")
        == refbridge.SOURCE_UPLOAD
    )
    assert refbridge.classify(persona, persona=persona) == refbridge.SOURCE_PERSONA
    assert (
        refbridge.classify(studio, studio_dir=tmp_path / "studio" / "images")
        == refbridge.SOURCE_STUDIO
    )


def test_classify_refuses_a_path_from_nowhere(tmp_path):
    stranger = _photo(tmp_path / "elsewhere" / "secret.png")

    assert (
        refbridge.classify(
            stranger,
            attachments=[],
            gallery_dir=tmp_path / "gallery",
            refs_dir=tmp_path / "refs",
        )
        == ""
    )


def test_a_studio_picture_keeps_its_role_and_takes_no_temporary_slot(tmp_path):
    message = _photo(tmp_path / "msg.png", b"\x89PNG\r\n\x1a\nmsg")
    studio = _photo(tmp_path / "studio" / "images" / "s.png", b"\x89PNG\r\n\x1a\nstudio")
    studio_dir = tmp_path / "studio" / "images"

    kept, notes = refbridge.plan_references(
        [(message, "subject"), (studio, "background")],
        attachments=[message],
        gallery_dir=tmp_path / "gallery",
        studio_dir=studio_dir,
        temporary_paths=[message, studio],
        temporary_roles=["pose"],
    )

    assert [item.role for item in kept] == ["pose", "background"]
    assert notes == []


def test_a_studio_picture_is_the_first_reference_to_go(tmp_path):
    message = _photo(tmp_path / "msg.png", b"\x89PNG\r\n\x1a\nmsg")
    studio = _photo(tmp_path / "studio" / "images" / "s.png", b"\x89PNG\r\n\x1a\nstudio")

    kept, notes = refbridge.plan_references(
        [(message, "subject"), (studio, "background")],
        attachments=[message],
        gallery_dir=tmp_path / "gallery",
        studio_dir=tmp_path / "studio" / "images",
        temporary_paths=[studio],
        max_images=1,
        trim_excess=True,
    )

    assert [item.role for item in kept] == ["subject"]
    assert "省略临时参考图：s.png" in notes[0]


def test_unknown_source_is_skipped_with_a_note(tmp_path):
    stranger = _photo(tmp_path / "elsewhere" / "secret.png")

    kept, notes = refbridge.plan_references(
        [(stranger, "base")], gallery_dir=tmp_path / "gallery"
    )

    assert kept == []
    assert notes == ["跳过来源不明的图片：secret.png"]


def test_identical_bytes_are_sent_once(tmp_path):
    payload = b"\x89PNG\r\n\x1a\nsame-bytes"
    first = _photo(tmp_path / "refs" / "a.png", payload)
    second = _photo(tmp_path / "refs" / "b.png", payload)

    kept, notes = refbridge.plan_references(
        [(first, "subject"), (second, "subject")], refs_dir=tmp_path / "refs"
    )

    assert [item.path for item in kept] == [first]
    assert notes == ["跳过重复的图片：b.png"]


def test_a_more_specific_role_upgrades_the_duplicate(tmp_path):
    payload = b"\x89PNG\r\n\x1a\nsame-bytes"
    first = _photo(tmp_path / "refs" / "a.png", payload)
    second = _photo(tmp_path / "refs" / "b.png", payload)

    kept, notes = refbridge.plan_references(
        [(first, "subject"), (second, "style")], refs_dir=tmp_path / "refs"
    )

    assert len(kept) == 1
    assert kept[0].role == "style"
    assert notes == ["同一张图出现多次，b.png 的角色改为 style"]


def test_the_edited_picture_keeps_its_role(tmp_path):
    payload = b"\x89PNG\r\n\x1a\nsame-bytes"
    base = _photo(tmp_path / "refs" / "base.png", payload)
    again = _photo(tmp_path / "refs" / "again.png", payload)

    kept, notes = refbridge.plan_references(
        [(base, "base"), (again, "style")], refs_dir=tmp_path / "refs"
    )

    assert kept[0].role == "base"
    assert notes == ["跳过重复的图片：again.png"]


def test_a_single_picture_over_the_limit_is_refused(tmp_path):
    big = tmp_path / "refs" / "big.png"
    big.parent.mkdir(parents=True, exist_ok=True)
    big.write_bytes(b"x" * (2 * 1024 * 1024))

    with pytest.raises(ValueError, match="每张参考图不能超过 1 MB"):
        refbridge.plan_references(
            [(big, "subject")], refs_dir=tmp_path / "refs", max_each_mb=1
        )


def test_the_total_budget_is_refused_before_it_overflows(tmp_path):
    first = tmp_path / "refs" / "a.png"
    second = tmp_path / "refs" / "b.png"
    for index, path in enumerate((first, second)):
        path.parent.mkdir(parents=True, exist_ok=True)
        # 图片内容要不同：相同字节会先被去重，
        # 无法触及总预算。
        path.write_bytes(bytes([index + 1]) * (700 * 1024))

    with pytest.raises(ValueError, match="参考图总量不能超过 1 MB"):
        refbridge.plan_references(
            [(first, "subject"), (second, "subject")],
            refs_dir=tmp_path / "refs",
            max_total_mb=1,
        )


def test_too_many_pictures_is_an_error_not_a_silent_cut(tmp_path):
    pairs = [
        (_photo(tmp_path / "refs" / f"{index}.png"), "subject") for index in range(3)
    ]

    with pytest.raises(ValueError, match="参考图最多 2 张，现在有 3 张"):
        refbridge.plan_references(pairs, refs_dir=tmp_path / "refs", max_images=2)


def test_describe_counts_sources_and_bytes(tmp_path):
    quoted = _photo(tmp_path / "quoted.png")
    upload = _photo(tmp_path / "refs" / "u.png")
    kept, _notes = refbridge.plan_references(
        [(quoted, "base"), (upload, "style")],
        quoted=[quoted],
        refs_dir=tmp_path / "refs",
    )

    text = refbridge.describe(kept)

    assert text.startswith("2 张（引用消息 1 张，参考图库 1 张，共 ")
    assert text.endswith(" KB）")
    assert refbridge.describe([]) == "无"


def test_digest_is_stable_and_content_based(tmp_path):
    payload = b"\x89PNG\r\n\x1a\ncontent"
    first = _photo(tmp_path / "a.png", payload)
    second = _photo(tmp_path / "b.png", payload)

    assert refbridge.digest_of(first) == refbridge.digest_of(second)
    assert len(refbridge.digest_of(first)) == 64


@pytest.mark.parametrize("fixed_role", ["base", "persona", "subject"])
def test_temporary_purposes_skip_a_copy_of_a_required_picture(tmp_path, fixed_role):
    payload = b"\x89PNG\r\n\x1a\nfixed-picture"
    fixed = _photo(tmp_path / "refs" / "fixed.png", payload)
    copy = _photo(tmp_path / "copy.png", payload)
    style = _photo(tmp_path / "style.png")
    kept, notes = refbridge.plan_references(
        [(fixed, fixed_role), (copy, "subject"), (style, "subject")],
        refs_dir=tmp_path / "refs", attachments=[copy, style],
        required_paths=[fixed], trim_excess=True,
        temporary_roles=["style"], temporary_paths=[copy, style],
    )
    assert [(item.path, item.role) for item in kept] == [(fixed, fixed_role), (style, "style")]
    assert any(copy.name in note and "重复" in note for note in notes)


def test_temporary_purposes_count_identical_message_pictures_once(tmp_path):
    first = _photo(tmp_path / "first.png", b"same-temporary")
    copy = _photo(tmp_path / "copy.png", b"same-temporary")
    second = _photo(tmp_path / "second.png")
    kept, _notes = refbridge.plan_references(
        [(first, "subject"), (copy, "subject"), (second, "subject")],
        attachments=[first, copy, second], temporary_roles=["clothing", "object"],
    )
    assert [(item.path, item.role) for item in kept] == [(first, "clothing"), (second, "object")]


def test_temporary_purposes_refuse_more_labels_than_unique_temporary_pictures(tmp_path):
    first = _photo(tmp_path / "first.png", b"same-temporary")
    copy = _photo(tmp_path / "copy.png", b"same-temporary")
    with pytest.raises(ValueError, match="用途数量不能超过临时参考图数量"):
        refbridge.plan_references(
            [(first, "subject"), (copy, "subject")],
            attachments=[first, copy], temporary_roles=["style", "object"],
        )


def test_authorized_library_and_persona_pictures_do_not_consume_temporary_purposes(tmp_path):
    persona = _photo(tmp_path / "persona.png")
    library = _photo(tmp_path / "refs" / "library.png")
    temporary = _photo(tmp_path / "temporary.png")
    kept, _notes = refbridge.plan_references(
        [(persona, "persona"), (library, "subject"), (temporary, "subject")],
        persona=persona, refs_dir=tmp_path / "refs", attachments=[persona, library, temporary],
        temporary_roles=["object"], temporary_paths=[temporary], trim_excess=True,
    )
    assert [item.role for item in kept] == ["persona", "subject", "object"]


def test_explicit_trimming_drops_optional_pictures_after_the_callers_order(tmp_path):
    base = _photo(tmp_path / "base.png")
    person = _photo(tmp_path / "refs" / "person.png")
    first = _photo(tmp_path / "first.png")
    second = _photo(tmp_path / "second.png")
    # 调用方先放人物参考图，再放原图，最后放可选图片；
    # 裁减只能从末尾进行，因此不能重新排列发送顺序。
    kept, notes = refbridge.plan_references(
        [(person, "subject"), (base, "base"), (first, "subject"), (second, "subject")],
        attachments=[base, first, second], refs_dir=tmp_path / "refs",
        required_paths=[base, person], max_images=3, trim_excess=True,
        temporary_roles=["style", "object"], temporary_paths=[first, second],
    )
    assert [(item.path, item.role) for item in kept] == [
        (person, "subject"), (base, "base"), (first, "style")
    ]
    assert any(second.name in note and "省略临时参考图" in note for note in notes)


def test_required_pictures_never_silently_overflow_the_image_budget(tmp_path):
    pictures = [_photo(tmp_path / f"{index}.png") for index in range(3)]
    with pytest.raises(ValueError, match="不会自动跳过人物"):
        refbridge.plan_references(
            [(path, "subject") for path in pictures], attachments=pictures,
            required_paths=pictures, max_images=2, trim_excess=True,
        )


@pytest.mark.parametrize("missing", ["candidate", "source", "file"])
def test_a_required_picture_is_refused_when_it_is_unavailable(tmp_path, missing):
    picture = _photo(tmp_path / "required.png")
    if missing == "file":
        picture.unlink()
    with pytest.raises(ValueError, match="必要的|来源不明|不存在"):
        refbridge.plan_references(
            [] if missing == "candidate" else [(picture, "base")],
            attachments=[] if missing == "source" else [picture], required_paths=[picture],
        )
