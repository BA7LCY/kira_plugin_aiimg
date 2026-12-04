"""上传的自拍参考图按顺序建立索引，并标注角色。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from core import refs


def _photo(data_dir: Path, name: str, mtime: float | None = None) -> Path:
    path = data_dir / "refs" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def test_appended_uploads_keep_their_order_and_default_role(tmp_path):
    data_dir = tmp_path / "data"
    _photo(data_dir, "a.png")
    _photo(data_dir, "b.png")

    refs.append_entry(data_dir, "refs/a.png")
    refs.append_entry(data_dir, "refs/b.png")

    entries = refs.list_entries(data_dir)
    assert [entry["file"] for entry in entries] == ["refs/a.png", "refs/b.png"]
    assert [entry["role"] for entry in entries] == ["subject", "subject"]

    saved = json.loads((data_dir / "refs" / "index.json").read_text(encoding="utf-8"))
    assert isinstance(saved, list)
    assert isinstance(saved[0]["added_at"], int)
    assert not (data_dir / "refs" / "index.json.tmp").exists()


def test_corrupt_index_is_backed_up_before_overwriting(tmp_path):
    """A broken index must survive: the next save keeps it as a .bad copy."""
    data_dir = tmp_path / "data"
    _photo(data_dir, "hong.png")
    refs.save_entries(
        data_dir,
        [{"file": "refs/hong.png", "role": "subject", "name": "小红",
          "user_id": "webchat:admin", "allowed_senders": ["webchat:admin"]}],
    )
    index = data_dir / "refs" / "index.json"
    broken = index.read_text(encoding="utf-8")[:-5] + "broken"
    index.write_text(broken, encoding="utf-8")

    entries = refs.list_entries(data_dir)
    assert [entry["file"] for entry in entries] == ["refs/hong.png"]
    assert entries[0]["name"] == ""

    refs.save_entries(
        data_dir,
        [{"file": "refs/hong.png", "role": "subject", "name": "小红"}],
    )

    backups = sorted((data_dir / "refs").glob(".index.json.bad-*"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == broken
    saved = json.loads(index.read_text(encoding="utf-8"))
    assert saved[0]["name"] == "小红"
    assert [entry["file"] for entry in refs.list_entries(data_dir)] == ["refs/hong.png"]


def test_unindexed_files_append_after_indexed_entries_by_mtime(tmp_path):
    data_dir = tmp_path / "data"
    _photo(data_dir, "indexed.png")
    refs.save_entries(
        data_dir,
        [{"file": "refs/indexed.png", "role": "clothing", "added_at": 1}],
    )
    _photo(data_dir, "later.png", mtime=300)
    _photo(data_dir, "earlier.png", mtime=100)

    entries = refs.list_entries(data_dir)

    assert [entry["file"] for entry in entries] == [
        "refs/indexed.png",
        "refs/earlier.png",
        "refs/later.png",
    ]
    assert [entry["role"] for entry in entries] == ["clothing", "subject", "subject"]


def test_a_missing_indexed_file_is_skipped(tmp_path):
    data_dir = tmp_path / "data"
    refs.save_entries(
        data_dir,
        [{"file": "refs/gone.png", "role": "subject", "added_at": 1}],
    )

    assert refs.list_entries(data_dir) == []


def test_set_role_persists_and_validates(tmp_path):
    data_dir = tmp_path / "data"
    _photo(data_dir, "a.png")
    refs.append_entry(data_dir, "refs/a.png")

    refs.set_role(data_dir, "refs/a.png", "style")

    assert refs.read_index(data_dir)[0]["role"] == "style"
    with pytest.raises(ValueError):
        refs.set_role(data_dir, "refs/a.png", "face")
    with pytest.raises(KeyError):
        refs.set_role(data_dir, "refs/missing.png", "pose")


def test_reorder_requires_the_full_list(tmp_path):
    data_dir = tmp_path / "data"
    for name in ("a.png", "b.png", "c.png"):
        _photo(data_dir, name)
        refs.append_entry(data_dir, f"refs/{name}")

    refs.reorder(data_dir, ["refs/c.png", "refs/a.png", "refs/b.png"])
    assert [entry["file"] for entry in refs.list_entries(data_dir)] == [
        "refs/c.png",
        "refs/a.png",
        "refs/b.png",
    ]

    with pytest.raises(ValueError):
        refs.reorder(data_dir, ["refs/a.png"])
    with pytest.raises(ValueError):
        refs.reorder(data_dir, ["refs/a.png", "refs/a.png", "refs/b.png"])
    with pytest.raises(ValueError):
        refs.reorder(data_dir, ["refs/a.png", "refs/b.png", "refs/nope.png"])
    with pytest.raises(ValueError):
        refs.reorder(data_dir, [])


def test_remove_entry_only_drops_the_deleted_photo(tmp_path):
    data_dir = tmp_path / "data"
    first = _photo(data_dir, "a.png")
    _photo(data_dir, "b.png")
    refs.append_entry(data_dir, "refs/a.png")
    refs.append_entry(data_dir, "refs/b.png")

    first.unlink()
    refs.remove_entry(data_dir, "refs/a.png")

    assert [entry["file"] for entry in refs.list_entries(data_dir)] == ["refs/b.png"]


def test_a_missing_file_keeps_its_person_binding(tmp_path):
    """A temporarily absent photo must not lose its owner and allowlist."""
    data_dir = tmp_path / "data"
    first = _photo(data_dir, "hong.png")
    _photo(data_dir, "lan.png")
    refs.save_entries(
        data_dir,
        [{"file": "refs/hong.png", "role": "subject", "name": "小红",
          "user_id": "webchat:admin", "allowed_senders": ["webchat:admin"]}],
    )
    refs.append_entry(data_dir, "refs/lan.png")
    first.unlink()

    # 保存别的条目时，缺席那张的人物归属与授权名单必须原样留着。
    refs.set_person(data_dir, "refs/lan.png", "小蓝", "webchat:admin", ["webchat:admin"])

    saved = json.loads((data_dir / "refs" / "index.json").read_text(encoding="utf-8"))
    by_file = {item["file"]: item for item in saved}
    assert by_file["refs/hong.png"]["name"] == "小红"
    assert by_file["refs/hong.png"]["allowed_senders"] == ["webchat:admin"]

    # 文件回来以后，绑定照旧生效。
    first.write_bytes(b"\x89PNG\r\n\x1a\n")
    names = {entry["file"]: entry["name"] for entry in refs.list_entries(data_dir)}
    assert names == {"refs/hong.png": "小红", "refs/lan.png": "小蓝"}


def test_index_file_is_never_treated_as_a_photo(tmp_path):
    data_dir = tmp_path / "data"
    _photo(data_dir, "a.png")
    refs.append_entry(data_dir, "refs/a.png")

    assert [entry["file"] for entry in refs.list_entries(data_dir)] == ["refs/a.png"]


def test_corrupt_index_falls_back_to_scan(tmp_path):
    data_dir = tmp_path / "data"
    _photo(data_dir, "a.png")
    (data_dir / "refs" / "index.json").write_text("not json", encoding="utf-8")

    entries = refs.list_entries(data_dir)

    assert [(entry["file"], entry["role"]) for entry in entries] == [
        ("refs/a.png", "subject")
    ]


def test_normalize_file_strips_the_prefix_and_blocks_traversal(tmp_path):
    assert refs.normalize_file("a.png") == "refs/a.png"
    assert refs.normalize_file("refs/a.png") == "refs/a.png"
    assert refs.normalize_file("refs\\a.png") == "refs/a.png"
    for bad in ("", "refs/", "../evil.png", "sub/a.png", ".hidden"):
        assert refs.normalize_file(bad) == ""
    with pytest.raises(ValueError):
        refs.append_entry(tmp_path, "../evil.png")
    with pytest.raises(ValueError):
        refs.append_entry(tmp_path, "refs/a.png", role="face")


def test_roles_are_validated_on_read(tmp_path):
    data_dir = tmp_path / "data"
    _photo(data_dir, "a.png")
    (data_dir / "refs" / "index.json").write_text(
        json.dumps([{"file": "refs/a.png", "role": "unknown", "added_at": "x"}]),
        encoding="utf-8",
    )

    entry = refs.list_entries(data_dir)[0]

    assert entry["role"] == refs.DEFAULT_ROLE
    assert entry["added_at"] == 0


def test_person_photos_share_owner_and_permissions_without_conflicting(tmp_path):
    for filename in ("one.png", "two.png", "third.png"):
        _photo(tmp_path, filename)
    refs.set_person(tmp_path, "one.png", "小红", "qq:1", ["qq:2"])
    refs.set_person(tmp_path, "two.png", "小 红")
    group = [row for row in refs.read_index(tmp_path) if row["name"]]
    assert len(group) == 2
    assert all(row["name"] == "小红" and row["user_id"] == "qq:1" and row["allowed_senders"] == ["qq:2"] for row in group)
    refs.set_person(tmp_path, "two.png", "小红", "qq:3", [])
    group = [row for row in refs.read_index(tmp_path) if row["name"]]
    assert all(row["user_id"] == "qq:3" and row["allowed_senders"] == [] for row in group)
    before = refs.read_index(tmp_path)
    with pytest.raises(ValueError, match="2 张"):
        refs.set_person(tmp_path, "third.png", "小红")
    assert refs.read_index(tmp_path) == before


def test_owner_is_unique_across_people_but_same_person_two_photos_is_valid(tmp_path):
    for filename in ("one.png", "two.png", "other.png"):
        _photo(tmp_path, filename)
    refs.set_person(tmp_path, "one.png", "Alice", "qq:123")
    refs.set_person(tmp_path, "two.png", "a l I c e", "qq:123")
    with pytest.raises(ValueError, match="一个 ID"):
        refs.set_person(tmp_path, "other.png", "别人", "123")
    refs.set_person(tmp_path, "other.png", "别人", "webchat:123")


@pytest.mark.parametrize("bad", ["self", "ME", "", " " * 4, "x" * 41, "!!!", 123])
def test_name_validation_or_explicit_unbinding(tmp_path, bad):
    _photo(tmp_path, "one.png")
    if bad in ("", " " * 4):
        refs.set_person(tmp_path, "one.png", "小红", "qq:1", ["qq:2"])
        refs.set_person(tmp_path, "one.png", bad)
        row = refs.read_index(tmp_path)[0]
        assert row["name"] == row["user_id"] == "" and row["allowed_senders"] == []
    else:
        with pytest.raises(ValueError):
            refs.set_person(tmp_path, "one.png", bad)


@pytest.mark.parametrize("bad", ["qq:1", [1], [""]])
def test_invalid_permissions_do_not_change_the_index(tmp_path, bad):
    _photo(tmp_path, "one.png")
    refs.set_person(tmp_path, "one.png", "小红", "qq:1", [])
    before = refs.read_index(tmp_path)
    with pytest.raises(ValueError):
        refs.set_person(tmp_path, "one.png", "小红", allowed_senders=bad)
    assert refs.read_index(tmp_path) == before


def test_unindexed_role_photos_are_not_migrated_into_people(tmp_path):
    _photo(tmp_path, "legacy.png")
    refs.save_entries(tmp_path, [{"file": "refs/legacy.png", "role": "clothing"}])
    row = refs.list_entries(tmp_path)[0]
    assert row["name"] == row["user_id"] == "" and row["allowed_senders"] == []


def test_append_cannot_bypass_identity_validation(tmp_path):
    for filename in ("one.png", "two.png", "third.png"):
        _photo(tmp_path, filename)
    refs.append_entry(tmp_path, "one.png", name="小红", user_id="qq:1")
    refs.append_entry(tmp_path, "two.png", name="小红", user_id="qq:1")
    with pytest.raises(ValueError, match="2 张"):
        refs.append_entry(tmp_path, "third.png", name="小红")


def test_file_normalization_also_blocks_windows_stream_paths():
    assert refs.normalize_file("a.png:secret") == ""
