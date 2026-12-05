"""具名人物身份、逐人物访问权限与任务持有参考图的不变性测试。"""

import threading
from pathlib import Path

import pytest

from core import people as people_mod


def _photo(tmp_path, name, payload=b"png"):
    path = tmp_path / "refs" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload + name.encode("utf-8"))
    return path


def _library(tmp_path, people, *, persona=None):
    library = people_mod.PersonLibrary(persona=persona)
    for person, count in people.items():
        for index in range(count):
            library.add(person, _photo(tmp_path, f"{person}-{index}.png"),
                        user_id="qq:owner" if person == "主人" else "")
    return library


@pytest.mark.parametrize("source", [
    "用人物库里的“小红”和我同框合影，红色背景",
    "用人物库中小红和我合影",
    "我和人物库里的「小红」合影",
])
def test_library_source_is_not_a_person(tmp_path, source):
    library = _library(tmp_path, {"小红": 1, "主人": 1})
    people = people_mod.resolve_people(library, source, user_id="qq:owner", requested=["小红", "me"])
    assert [person.name for person in people] == ["小红", "主人"]
    assert people_mod.precheck(library, source, people, self_bound=False, user_id="qq:owner")[0]


@pytest.mark.parametrize("requested", [None, ["小红", "me"]])
def test_explicit_unknown_library_name_is_not_skipped(tmp_path, requested):
    library = _library(tmp_path, {"小红": 1, "主人": 1})
    with pytest.raises(ValueError, match="没有认出人物「小红帽」"):
        people_mod.resolve_people(library, "用人物库里的“小红帽”和我合影", user_id="qq:owner", requested=requested)


def test_me_and_library_name_remain_one_identity(tmp_path):
    library = people_mod.PersonLibrary(persona=_photo(tmp_path, "bot.png"))
    photo = _photo(tmp_path, "person.png")
    library.add("小红", photo, user_id="qq:owner")
    shot = "我在海边拍一张"
    assert people_mod.wants_own_portrait(shot)
    assert not people_mod.wants_own_portrait("我在海边拍一张橘猫")
    people = people_mod.resolve_people(library, shot, user_id="qq:owner")
    assert [(person.source, person.photos) for person in people] == [("me", [photo])]
    source = "我和小红合影"
    ok, reason, _ = people_mod.precheck(library, source, people, self_bound=True, user_id="qq:owner")
    assert not ok and "本人就是「小红」" in reason and "另一位" in reason
    for selection in (None, ["小红"], ["me", "小红"], ["self", "小红"]):
        with pytest.raises(ValueError, match="同一人物.*另一位"):
            people_mod.resolve_people(library, source, user_id="qq:owner", requested=selection)


@pytest.mark.parametrize("text,expected", [
    ("用人物库里的“小红”和我同框合影", True), ("你和小红一起合影", True),
    ("画一张小红的肖像", True), ("我在海边拍一张", True), ("让小红入镜", True),
    ("和小红一起拍", True), ("小红和你合个影", True),
    ("画一张小红帽的油画", False),
    ("画两只猫的合影", False), ("人物库里有哪些人", False),
    ("画一个名叫小红的虚构角色", False), ("帮我画一只猫", False),
    ("我在海边拍一张猫的照片", False), ("给我画一张照片", False),
])
def test_cast_intent_requires_people_in_the_picture(tmp_path, text, expected):
    assert people_mod.has_cast_intent(_library(tmp_path, {"小红": 1}), text) == expected


def test_match_names_reserves_all_longer_hits_before_single_names(tmp_path):
    library = _library(tmp_path, {"小红": 1, "红": 1})
    assert people_mod.match_names(library, "和小红一起拍，和小红合影") == ["小红"]
    assert people_mod.match_names(library, "和小红、和红合影") == ["小红", "红"]


def test_match_names_returns_original_order_not_length_order(tmp_path):
    library = _library(tmp_path, {"小红": 1, "长名字人物": 1})
    assert people_mod.match_names(library, "小红和长名字人物合影") == ["小红", "长名字人物"]


def test_match_names_ignores_unicode_whitespace_case_and_casefold_expansion(tmp_path):
    library = _library(tmp_path, {"Alice": 1, "Straße": 1})
    assert people_mod.match_names(library, "和 a l i\tc e 合影") == ["Alice"]
    assert people_mod.match_names(library, "STRASSE 的肖像") == ["Straße"]


@pytest.mark.parametrize("word,expected", [
    ("和红合影", ["红"]), ("红的照片", ["红"]), ("红色的衣服", []),
    ("跟 A 合影", ["A"]), ("A的肖像", ["A"]), ("ABC外套", []),
    ("请让红出镜", ["红"]), ("给红拍一张", ["红"]), ("红入境了", []),
])
def test_single_char_names_only_match_casting_adjacency(tmp_path, word, expected):
    library = _library(tmp_path, {"红": 1, "A": 1})
    assert people_mod.match_names(library, word) == expected


def test_single_char_name_named_in_a_casting_phrase_is_never_dropped(tmp_path):
    library = _library(tmp_path, {"汐": 1})
    assert people_mod.match_names(library, "请让汐出镜") == ["汐"]
    resolved = people_mod.resolve_people(library, "请让汐出镜")
    assert [(person.name, person.source) for person in resolved] == [("汐", "named")]


@pytest.mark.parametrize("text", ["画一只橘猫", "给我画橘猫", "帮我画一只猫", "背景用红色"])
def test_ordinary_drawing_does_not_implicitly_cast_anyone(tmp_path, text):
    library = _library(tmp_path, {"主人": 1, "小红": 1})
    assert people_mod.resolve_people(library, text, user_id="qq:owner") == []


def test_named_group_implicitly_uses_robot_not_the_bound_speaker(tmp_path):
    persona = _photo(tmp_path, "persona.png")
    library = _library(tmp_path, {"主人": 1, "小红": 2}, persona=persona)
    resolved = people_mod.resolve_people(library, "和小红一起合影", user_id="qq:owner")
    assert [(p.name, p.source) for p in resolved] == [("self", "self"), ("小红", "named")]
    assert len(resolved[1].photos) == 2


def test_first_person_group_does_not_add_an_unrequested_robot(tmp_path):
    library = _library(tmp_path, {"主人": 1, "小红": 1})
    resolved = people_mod.resolve_people(library, "我和小红合影", user_id="qq:owner")
    assert [(p.name, p.source) for p in resolved] == [("主人", "me"), ("小红", "named")]


def test_bare_group_resolves_self_and_me(tmp_path):
    persona = _photo(tmp_path, "persona.png")
    library = _library(tmp_path, {"主人": 1}, persona=persona)
    resolved = people_mod.resolve_people(library, "来张合影", user_id="qq:owner")
    assert [p.source for p in resolved] == ["self", "me"]


@pytest.mark.parametrize("requested,expected", [
    (["me"], [("主人", "me")]), (["self"], [("self", "self")]),
    (["A"], [("A", "named")]), (["小红"], [("小红", "named")]),
])
def test_explicit_choices_are_exact_and_do_not_add_other_people(tmp_path, requested, expected):
    persona = _photo(tmp_path, "persona.png")
    library = _library(tmp_path, {"主人": 1, "A": 1, "小红": 1}, persona=persona)
    resolved = people_mod.resolve_people(library, "坐在窗边", user_id="qq:owner", requested=requested)
    assert [(p.name, p.source) for p in resolved] == expected


def test_explicit_four_people_are_not_silently_replaced_or_extended(tmp_path):
    names = [f"人物{i}" for i in range(4)]
    library = _library(tmp_path, dict.fromkeys(names, 2))
    resolved = people_mod.resolve_people(library, "合影", requested=names)
    assert [p.name for p in resolved] == names
    assert all(len(p.photos) == 2 for p in resolved)


@pytest.mark.parametrize("requested", [["不存在"], ["me"], ["self"], [1], [""], "小红"])
def test_invalid_or_missing_explicit_people_are_rejected(tmp_path, requested):
    library = _library(tmp_path, {"小红": 1})
    with pytest.raises(ValueError):
        people_mod.resolve_people(library, "普通描述", requested=requested)


def test_missing_original_cast_is_rejected_even_with_explicit_self(tmp_path):
    persona = _photo(tmp_path, "persona.png")
    library = _library(tmp_path, {"主人": 1, "小红": 1}, persona=persona)
    with pytest.raises(ValueError, match="遗漏"):
        people_mod.resolve_people(library, "我和小红合影", user_id="qq:owner", requested=["self"])


def test_more_than_four_people_is_a_hard_error(tmp_path):
    names = [f"人物{i}" for i in range(5)]
    library = _library(tmp_path, dict.fromkeys(names, 1))
    with pytest.raises(ValueError, match="最多 4"):
        people_mod.resolve_people(library, "、".join(names) + "合影")
    with pytest.raises(ValueError, match="最多 4"):
        people_mod.resolve_people(library, "合影", requested=names)


def test_library_refuses_a_third_photo_or_an_owner_on_another_person(tmp_path):
    library = _library(tmp_path, {"主人": 2})
    with pytest.raises(ValueError, match="2 张"):
        library.add("主人", _photo(tmp_path, "third.png"), user_id="qq:owner")
    with pytest.raises(ValueError, match="一个 ID"):
        library.add("别人", _photo(tmp_path, "other.png"), user_id="owner")


def test_bound_identity_is_unique_and_qualified_ids_do_not_cross_adapters(tmp_path):
    library = people_mod.PersonLibrary()
    library.add("甲", _photo(tmp_path, "one.png"), user_id="qq:123")
    library.add("乙", _photo(tmp_path, "two.png"), user_id="webchat:123")
    assert library.person_by_user_id("qq:123") == "甲"
    assert library.person_by_user_id("webchat:123") == "乙"
    with pytest.raises(ValueError, match="多个"):
        library.person_by_user_id("123")
    assert library.person_by_user_id("") is None


@pytest.mark.parametrize("owner,allowed,sender,expected", [
    ("qq:owner", [], "qq:owner", True),
    ("qq:owner", [], "qq:other", False),
    ("qq:owner", ["other"], "qq:owner", False),
    ("qq:owner", ["other"], "qq:other", True),
    ("qq:owner", ["qq:other"], "webchat:other", False),
    ("qq:owner", ["qq:owner", "other"], "qq:owner", True),
    ("", [], "qq:anyone", False),
    ("", ["other"], "qq:other", True),
    ("", ["other"], "qq:anyone", False),
    ("qq:owner", [], "", False),
])
def test_access_is_per_person_and_nonempty_list_does_not_implicitly_include_owner(
    tmp_path, owner, allowed, sender, expected
):
    library = people_mod.PersonLibrary()
    library.add("主人", _photo(tmp_path, "owner.png"), user_id=owner, allowed_senders=allowed)
    assert library.is_allowed("主人", sender) is expected


def test_unbound_person_is_private_until_explicitly_authorized(tmp_path):
    library = _library(tmp_path, {"小红": 1})
    assert not library.is_allowed("小红", "qq:anyone")
    assert not library.is_allowed("不存在", "qq:anyone")
    shared = people_mod.PersonLibrary()
    shared.add("小红", _photo(tmp_path, "shared.png"), allowed_senders=["anyone"])
    assert shared.is_allowed("小红", "qq:anyone")
    assert not shared.is_allowed("小红", "qq:other")


@pytest.mark.parametrize("bad", ["qq:owner", [1], [""], None])
def test_bad_permission_shapes_never_become_open_access(tmp_path, bad):
    if bad is None:
        return
    library = people_mod.PersonLibrary()
    with pytest.raises(ValueError):
        library.add("小红", _photo(tmp_path, "bad.png"), allowed_senders=bad)


def test_command_words_before_a_cast_name_are_not_read_as_people(tmp_path):
    library = _library(tmp_path, {"小红": 1, "主人": 1})
    resolved = people_mod.resolve_people(
        library, "用aiimg给我和小红拍一张合影", user_id="qq:owner"
    )
    assert "小红" in [person.name for person in resolved]


@pytest.mark.parametrize(
    "text",
    [
        "重新拍一张新的我和小红的合影",
        "重拍一张我和小红的合影",
        "再拍一张我和小红的合照",
        "另外拍一张我和小红的合影",
        "换个场景拍一张我和小红的合影",
    ],
)
def test_time_and_retry_adverbs_are_not_read_as_people(tmp_path, text):
    library = _library(tmp_path, {"小红": 1, "主人": 1})
    resolved = people_mod.resolve_people(library, text, user_id="qq:owner")
    assert [person.name for person in resolved] == ["主人", "小红"]


def test_unregistered_name_in_a_casting_phrase_is_still_refused(tmp_path):
    library = _library(tmp_path, {"小红": 1, "主人": 1})
    with pytest.raises(ValueError) as caught:
        people_mod.resolve_people(library, "给我和小明拍一张合影", user_id="qq:owner")
    assert "小明" in str(caught.value)


def test_precheck_requires_two_people_for_group_and_all_original_names(tmp_path):
    library = _library(tmp_path, {"小红": 1, "小明": 1})
    resolved = people_mod.resolve_people(library, "小红肖像")
    ok, reason, _ = people_mod.precheck(library, "小红合影", resolved, self_bound=False)
    assert not ok and "至少" in reason
    ok, reason, _ = people_mod.precheck(library, "小红和小明合影", resolved, self_bound=False)
    assert not ok
    assert people_mod.precheck(library, "橘猫", [], self_bound=False) == (True, "", [])


def test_precheck_asks_for_uploads_when_library_and_persona_are_missing(tmp_path):
    ok, reason, names = people_mod.precheck(people_mod.PersonLibrary(), "来张合影", [], self_bound=False)
    assert not ok and "上传参考图" in reason and names == []


def test_trim_reference_images_preserves_priority_order(tmp_path):
    paths = [_photo(tmp_path, f"p{i}.png") for i in range(12)]
    assert people_mod.trim_references(paths) == (paths[:10], True)
    assert people_mod.trim_references(paths[:3]) == (paths[:3], False)


def test_temp_registry_copies_without_deleting_sources_and_survives_reload(tmp_path):
    source = _photo(tmp_path, "message.png")
    registry = people_mod.TempImageRegistry(tmp_path / "temp")
    copies = registry.register([source], "task-1")
    assert copies[0] != source and registry.is_active(copies[0])
    reloaded = people_mod.TempImageRegistry(tmp_path / "temp")
    assert reloaded.files("task-1") == copies
    assert reloaded.cleanup("task-1") == 1
    assert reloaded.cleanup("task-1") == 0
    assert source.exists() and not copies[0].exists()


def test_multiple_registration_calls_do_not_overwrite_previous_copies(tmp_path):
    source = _photo(tmp_path, "message.png")
    registry = people_mod.TempImageRegistry(tmp_path / "temp")
    first = registry.register([source], "task-1")
    second = registry.register([source], "task-1")
    assert first != second and len(registry.files("task-1")) == 2
    assert registry.cleanup("task-1") == 2


def test_owner_lock_serializes_manifest_updates_across_registries(tmp_path):
    base = tmp_path / "temp"
    first = people_mod.TempImageRegistry(base)
    second = people_mod.TempImageRegistry(base)
    holding = threading.Event()
    release = threading.Event()

    def hold():
        with first._owner_lock("task-1"):
            holding.set()
            release.wait(5.0)

    owner_thread = threading.Thread(target=hold)
    owner_thread.start()
    assert holding.wait(5.0)
    entered = threading.Event()

    def contender():
        with second._owner_lock("task-1"):
            entered.set()

    rival = threading.Thread(target=contender)
    rival.start()
    try:
        assert not entered.wait(0.3)
    finally:
        release.set()
        owner_thread.join(5.0)
        rival.join(5.0)
    assert entered.is_set()


@pytest.mark.parametrize("owner", ["../escape", "", "a/b", "qq:1", "CON", "nul.txt", "task."])
def test_temp_owner_rejects_path_traversal_and_windows_reserved_names(tmp_path, owner):
    registry = people_mod.TempImageRegistry(tmp_path / "temp")
    with pytest.raises(ValueError):
        registry.register([_photo(tmp_path, "message.png")], owner)


def test_copy_failure_rolls_back_its_new_copies_but_keeps_old_ones(tmp_path):
    source = _photo(tmp_path, "message.png")
    registry = people_mod.TempImageRegistry(tmp_path / "temp")
    first = registry.register([source], "task-1")
    with pytest.raises(OSError):
        registry.register([source, tmp_path / "missing.png"], "task-1")
    assert registry.files("task-1") == first
    assert sorted((tmp_path / "temp" / "task-1").iterdir()) == sorted(first + [tmp_path / "temp" / "task-1" / ".owned.json"])


def test_cleanup_and_shutdown_leave_unrelated_files_and_other_owners_alone(tmp_path):
    source = _photo(tmp_path, "message.png")
    registry = people_mod.TempImageRegistry(tmp_path / "temp")
    first = registry.register([source], "task-1")
    second = registry.register([source], "task-2")
    unrelated = tmp_path / "temp" / "task-1" / "keep.txt"
    unrelated.write_text("keep", encoding="utf-8")
    assert registry.cleanup("task-1") == 1 and unrelated.exists()
    assert second[0].exists() and not first[0].exists()
    registry.shutdown()
    assert unrelated.exists() and source.exists() and not second[0].exists()


def test_selected_cleanup_keeps_another_submission_batch_for_the_same_owner(tmp_path):
    source = _photo(tmp_path, "message.png")
    registry = people_mod.TempImageRegistry(tmp_path / "temp")
    first = registry.register([source], "task-1")
    second = registry.register([source], "task-1")

    assert registry.cleanup("task-1", files=second) == 1
    assert registry.files("task-1") == first
    assert first[0].exists() and not second[0].exists() and source.exists()
    assert people_mod.TempImageRegistry(tmp_path / "temp").cleanup("task-1") == 1


def test_selected_cleanup_rejects_files_outside_its_owner_directory(tmp_path):
    source = _photo(tmp_path, "message.png")
    registry = people_mod.TempImageRegistry(tmp_path / "temp")
    first = registry.register([source], "task-1")
    second = registry.register([source], "task-2")

    with pytest.raises(ValueError, match="本任务"):
        registry.cleanup("task-1", files=second)
    assert registry.files("task-1") == first
    assert registry.files("task-2") == second
    assert source.exists()


def test_owner_scan_ignores_unrelated_folders_and_preserves_corrupt_manifests(tmp_path):
    source = _photo(tmp_path, "message.png")
    base = tmp_path / "temp"
    registry = people_mod.TempImageRegistry(base)
    copies = registry.register([source], "task-1")
    unrelated = base / "unrelated"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("keep", encoding="utf-8")
    broken = base / "broken"
    broken.mkdir()
    (broken / ".owned.json").write_text("{broken", encoding="utf-8")
    (broken / "keep.png").write_bytes(b"keep")

    assert people_mod.TempImageRegistry(base).owners() == ["task-1"]
    assert copies[0].exists() and (broken / "keep.png").exists()
    assert (broken / ".owned.json").read_text(encoding="utf-8") == "{broken"
    assert (unrelated / "keep.txt").exists()


def test_failed_copy_rollback_records_undeletable_files_for_a_later_retry(tmp_path, monkeypatch):
    source = _photo(tmp_path, "message.png")
    base = tmp_path / "temp"
    registry = people_mod.TempImageRegistry(base)
    original_unlink = Path.unlink
    blocked = []

    def deny_first_copy(path, *args, **kwargs):
        if path.parent == base / "task-1" and path.name.endswith("-message.png"):
            blocked.append(path)
            raise PermissionError("temporary copy is busy")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", deny_first_copy)
    with pytest.raises(OSError, match="回滚待重试"):
        registry.register([source, tmp_path / "missing.png"], "task-1")
    assert len(blocked) == 1
    reloaded = people_mod.TempImageRegistry(base)
    assert reloaded.owners() == ["task-1"]
    assert reloaded.files("task-1") == blocked

    monkeypatch.setattr(Path, "unlink", original_unlink)
    assert reloaded.cleanup("task-1") == 1
    assert reloaded.owners() == [] and source.exists()
