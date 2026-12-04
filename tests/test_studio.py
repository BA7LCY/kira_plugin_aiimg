"""自拍摄影棚测试：存储、名称扫描与两段式文本块。"""

import json

import pytest

from core import studio as studio_mod


def _draft(name, category, prompt, **extra):
    return studio_mod.build_fragment(
        {"name": name, "category": category, "prompt": prompt, **extra}
    )


def _library(tmp_path):
    return studio_mod.StudioLibrary(tmp_path)


# -- 片段 ---------------------------------------------------------


def test_names_keep_the_name_first_and_drop_duplicate_aliases():
    item = _draft("白裙", "clothing", "白色连衣裙", aliases=["白裙子", "白裙", "白裙子"]) 
    assert item.names() == ("白裙", "白裙子")
    assert item.to_dict()["aliases"] == ["白裙子"]


def test_a_fragment_without_a_name_is_refused():
    with pytest.raises(studio_mod.StudioError):
        _draft("", "scene", "海边")


def test_a_long_name_is_accepted_without_a_length_cap(tmp_path):
    library = _library(tmp_path)
    name = "很长的素材名字" * 5
    item = library.add(_draft(name, "style", "长名字也要能存"))
    assert item.name == name
    assert [row.name for row in library.reload()] == [name]


def test_a_long_alias_is_accepted_without_a_length_cap():
    alias = "草薙宁宁 Wonderlands×Showtime初期团体服"
    item = _draft("草薙宁宁 初期团体服", "clothing", "长别名也要能存", aliases=[alias])
    assert item.aliases == (alias,)


def test_a_long_alias_does_not_make_the_import_skip_the_row():
    alias = "草薙宁宁 Wonderlands×Showtime初期团体服"
    document = {
        "fragments": [
            {
                "name": "草薙宁宁 初期团体服",
                "category": "clothing",
                "prompt": "长别名也要能存",
                "aliases": [alias],
            }
        ]
    }
    plan = studio_mod.plan_import(document, [])
    assert plan.skipped == 0
    assert [item.name for item in plan.items] == ["草薙宁宁 初期团体服"]
    assert plan.items[0].aliases == (alias,)


def test_an_unknown_category_is_refused():
    with pytest.raises(studio_mod.StudioError):
        _draft("海边", "mood", "海边")


# -- 存储 -----------------------------------------------------------


def test_a_new_library_is_empty_and_survives_a_reload(tmp_path):
    library = _library(tmp_path)
    assert library.items() == []
    item = library.add(_draft("白裙", "clothing", "白色连衣裙"))
    again = studio_mod.StudioLibrary(tmp_path)
    assert [row.id for row in again.items()] == [item.id]


def test_the_same_name_cannot_live_in_two_categories(tmp_path):
    library = _library(tmp_path)
    library.add(_draft("海边", "scene", "海边的沙滩"))
    with pytest.raises(studio_mod.StudioError) as err:
        library.add(_draft("海边", "style", "海边色调"))
    assert "重名" in str(err.value)


def test_an_alias_collides_with_another_fragment_name(tmp_path):
    library = _library(tmp_path)
    library.add(_draft("白裙", "clothing", "白色连衣裙", aliases=["白裙子"]))
    with pytest.raises(studio_mod.StudioError):
        library.add(_draft("白裙子", "style", "淡雅画风"))


def test_update_keeps_the_creation_time_and_lets_the_name_stay(tmp_path):
    library = _library(tmp_path)
    item = library.add(_draft("白裙", "clothing", "白色连衣裙"))
    edited = library.update(
        item.id,
        studio_mod.build_fragment(
            {"name": "白裙", "category": "clothing", "prompt": "米色长裙"},
            item_id=item.id,
        ),
    )
    assert edited.prompt == "米色长裙"
    assert edited.created_at == item.created_at


def test_remove_deletes_the_picture_too(tmp_path):
    library = _library(tmp_path)
    item = library.add(_draft("白裙", "clothing", "白色连衣裙"))
    rel = library.write_image(item.id, b"png-bytes", "png")
    saved = library.update(
        item.id,
        studio_mod.build_fragment(
            {"name": "白裙", "category": "clothing", "prompt": "白裙", "image": rel},
            item_id=item.id,
        ),
    )
    image = library.resolve_image(saved.image)
    assert image is not None and image.is_file()
    assert library.remove(item.id) is True
    assert not image.exists()
    assert library.items() == []


def test_a_picture_path_may_never_leave_the_studio_folder(tmp_path):
    library = _library(tmp_path)
    assert library.resolve_image("studio/images/a.png") is not None
    assert library.resolve_image("../refs/a.png") is None
    assert library.resolve_image("studio/../../etc/passwd") is None
    assert library.resolve_image("") is None


def test_a_broken_library_file_reads_as_empty_instead_of_crashing(tmp_path):
    data = tmp_path / "studio"
    data.mkdir(parents=True)
    (data / "library.json").write_text("{not json", "utf-8")
    assert _library(tmp_path).items() == []


# -- 在一句话中识别名称 -------------------------------------


def test_a_longer_name_claims_its_span_before_a_shorter_one():
    items = [_draft("海边", "scene", "海边"), _draft("海边日落", "scene", "日落海边")]
    hits = studio_mod.find_mentions("来一张海边日落的照片", items)
    assert [hit.item.name for hit in hits] == ["海边日落"]


def test_a_single_character_name_needs_its_category_word_nearby():
    items = [_draft("甲", "scene", "山谷"), _draft("乙", "clothing", "红裙")]
    assert [hit.item.name for hit in studio_mod.find_mentions("场景甲穿乙拍照", items)] == [
        "甲",
        "乙",
    ]
    assert studio_mod.find_mentions("甲乙一起拍照", items) == []


def test_an_english_name_only_matches_on_word_edges():
    items = [_draft("cat", "item", "一只猫")]
    assert [hit.item.name for hit in studio_mod.find_mentions("抱着 cat 拍照", items)] == ["cat"]
    assert studio_mod.find_mentions("concatenate 一下", items) == []


def test_an_alias_hits_but_the_fragment_still_counts_once():
    items = [_draft("白裙", "clothing", "白色连衣裙", aliases=["白裙子"])]
    hits = studio_mod.find_mentions("白裙配白裙子自拍", items)
    assert len(hits) == 1
    assert hits[0].item.name == "白裙"


def test_hits_come_back_in_the_order_they_were_written():
    items = [_draft("海边", "scene", "海边"), _draft("白裙", "clothing", "白裙")]
    hits = studio_mod.find_mentions("穿白裙去海边拍照", items)
    assert [hit.item.name for hit in hits] == ["白裙", "海边"]


# -- 模型选材部分 ----------------------------------------------------


def test_the_model_names_resolve_and_unknown_ones_are_ignored():
    items = [_draft("白裙", "clothing", "白裙", aliases=["白裙子"])]
    assert [item.name for item in studio_mod.pick_by_name(items, ["白裙子", "不存在"])] == [
        "白裙"
    ]


def test_a_category_the_model_chose_overrides_what_was_scanned():
    items = [_draft("白裙", "clothing", "白裙"), _draft("海边", "scene", "海边")]
    scanned = studio_mod.find_mentions("穿白裙去海边", items)
    chosen = [items[0]]
    merged = studio_mod.merge_mentions(scanned, chosen)
    assert [hit.item.name for hit in merged] == ["海边", "白裙"]
    assert merged[-1].picked_by_model is True


def test_a_rolled_fragment_is_not_reported_as_the_model_choice():
    item = _draft("白裙", "clothing", "白色连衣裙")
    hit = studio_mod.Mention(item=item, start=-1, end=-1, rolled=True)
    block, trace = studio_mod.compose_block([hit], text="自拍", cast=["小红"])
    assert block == "小红：白色连衣裙。"
    assert trace[0]["rolled"] is True
    assert trace[0]["picked_by_model"] is False


# -- 两段文本 ------------------------------------------------


def test_the_block_puts_the_picture_first_and_the_person_after():
    items = [
        _draft("海边", "scene", "海边沙滩"),
        _draft("白裙", "clothing", "白色连衣裙"),
    ]
    text = "给小红穿白裙去海边拍照"
    hits = studio_mod.find_mentions(text, items)
    block, trace = studio_mod.compose_block(hits, text=text, cast=["小红"])
    assert block == "画面设定：海边沙滩。\n小红：白色连衣裙。"
    assert sorted(row["owner"] for row in trace) == ["", "小红"]


def test_a_shared_picture_level_fragment_sits_in_the_first_line_only():
    items = [_draft("海边", "scene", "海边沙滩")]
    text = "来一张海边的合影"
    block, _ = studio_mod.compose_block(
        studio_mod.find_mentions(text, items), text=text, cast=["小红", "小明"]
    )
    assert block == "画面设定：海边沙滩。"


def test_a_camera_fragment_gets_its_own_line_before_the_picture():
    items = [
        _draft("俯拍", "camera", "从高处俯拍，手机举在头顶"),
        _draft("海边", "scene", "海边沙滩"),
    ]
    text = "俯拍一张海边的自拍"
    hits = studio_mod.find_mentions(text, items)
    block, _trace = studio_mod.compose_block(hits, text=text, cast=["小红"])
    assert block == "机位：从高处俯拍，手机举在头顶。\n画面设定：海边沙滩。"


def test_a_fragment_already_spelled_out_in_the_request_is_skipped():
    items = [_draft("白裙", "clothing", "白色连衣裙")]
    text = "穿白裙，白色连衣裙，自拍一张"
    block, trace = studio_mod.compose_block(
        studio_mod.find_mentions(text, items), text=text, cast=["小红"]
    )
    assert block == ""
    assert trace == []


def test_the_only_cast_member_takes_an_unowned_person_fragment():
    items = [_draft("白裙", "clothing", "白色连衣裙")]
    text = "穿白裙自拍"
    block, _ = studio_mod.compose_block(
        studio_mod.find_mentions(text, items), text=text, cast=["小红"]
    )
    assert block == "小红：白色连衣裙。"


def test_an_empty_selection_composes_nothing():
    block, trace = studio_mod.compose_block([], text="自拍一张", cast=["小红"])
    assert (block, trace) == ("", [])


# -- 索引行 ----------------------------------------------------


def test_the_index_line_counts_each_category_and_vanishes_when_empty():
    items = [
        _draft("海边", "scene", "海边"),
        _draft("白裙", "clothing", "白裙"),
        _draft("红裙", "clothing", "红裙"),
    ]
    line = studio_mod.index_line(items)
    assert "衣柜(2)" in line and "场景(1)" in line
    assert "studio_list" in line
    assert studio_mod.index_line([]) == ""


def test_only_a_turn_that_will_make_a_picture_asks_for_the_index():
    assert studio_mod.has_use_intent("来一张自拍") is True
    assert studio_mod.has_use_intent("今天吃什么") is False


# -- 导入与导出 -------------------------------------------------


def test_a_preset_studio_document_lands_in_the_right_buckets():
    document = {
        "presets": [
            {"name": "电影感", "artist_prompt": "电影级摄影", "negative_prompt": "模糊"},
        ],
        "fragments": [
            {"name": "白裙", "category": "clothing", "prompt": "白色连衣裙"},
            {"name": "小雨", "category": "character", "prompt": "短发少女"},
            {"name": "海边", "category": "scene", "prompt": "海边沙滩"},
        ],
        "defaults": {"model": "nai-diffusion-4"},
    }
    plan = studio_mod.plan_import(json.dumps(document), [])
    assert [item.name for item in plan.items] == ["电影感", "白裙", "小雨", "海边"]
    assert [item.category for item in plan.items] == [
        "style",
        "clothing",
        "unclassified",
        "scene",
    ]
    assert plan.duplicates == ()
    assert plan.ignored == 2
    assert "将导入 4 条" in plan.summary()


def test_names_already_in_the_library_are_reported_not_written():
    existing = [_draft("白裙", "clothing", "白色连衣裙")]
    document = {"fragments": [{"name": "白裙", "category": "clothing", "prompt": "白裙"}]}
    plan = studio_mod.plan_import(document, existing)
    assert plan.items == ()
    assert plan.duplicates == ("白裙",)


def test_overwrite_replaces_the_matching_item_and_keeps_its_id():
    old = studio_mod.build_fragment(
        {
            "id": "st_keep",
            "name": "白裙",
            "category": "clothing",
            "prompt": "旧裙子",
            "aliases": ["白裙子"],
            "image": "studio/images/old.png",
            "use_image": True,
        },
        now=1000,
    )
    document = {
        "fragments": [
            {"name": "白裙", "category": "clothing", "prompt": "新裙子"},
        ]
    }
    plan = studio_mod.plan_import(document, [old], overwrite=True)

    assert len(plan.items) == 1
    assert plan.items[0].id == "st_keep"
    assert plan.items[0].prompt == "新裙子"
    # 替换保留原创建时间，聊天里已经引用的 id 也不会变。
    assert plan.items[0].created_at == 1000
    assert plan.overwritten == ("白裙",)
    assert plan.duplicates == ()
    assert "同名覆盖 1 条" in plan.summary()


def test_overwrite_skips_a_row_that_would_replace_two_items():
    existing = [
        _draft("红裙", "clothing", "红色长裙", aliases=["红色"]),
        _draft("白裙", "clothing", "白色长裙", aliases=["白色"]),
    ]
    document = {
        "items": [
            {"name": "红裙", "category": "style", "prompt": "一条会撞两边的提示词", "aliases": ["白裙"]},
        ]
    }
    plan = studio_mod.plan_import(document, existing, overwrite=True)

    assert plan.items == ()
    assert plan.overwritten == ()
    assert plan.duplicates == ("红裙",)


def test_two_rows_in_one_import_cannot_overwrite_the_same_item_twice():
    existing = [_draft("红裙", "clothing", "红色长裙")]
    document = {
        "fragments": [
            {"name": "红裙", "category": "clothing", "prompt": "第一次"},
            {"name": "红裙", "category": "clothing", "prompt": "第二次"},
        ]
    }
    plan = studio_mod.plan_import(document, existing, overwrite=True)

    assert [item.prompt for item in plan.items] == ["第一次"]
    assert plan.overwritten == ("红裙",)
    assert plan.duplicates == ("红裙",)


def test_a_broken_document_is_refused_with_plain_wording():
    with pytest.raises(studio_mod.StudioError):
        studio_mod.plan_import("{not json", [])


def test_an_imported_id_that_already_exists_gets_a_new_id(tmp_path):
    library = _library(tmp_path)
    library.add(_draft("苹果", "style", "旧提示词", id="abc"))
    plan = studio_mod.plan_import(
        {"items": [{"id": "abc", "name": "青苹果", "category": "style", "prompt": "新提示词"}]},
        library.items(),
    )

    assert len(plan.items) == 1
    assert plan.items[0].id != "abc"

    library.replace_all([*library.items(), *plan.items])
    assert [item.name for item in library.reload()] == ["苹果", "青苹果"]


def test_two_imported_rows_with_the_same_id_are_both_kept(tmp_path):
    plan = studio_mod.plan_import(
        {"items": [
            {"id": "same", "name": "甲", "category": "style", "prompt": "甲提示词"},
            {"id": "same", "name": "乙", "category": "style", "prompt": "乙提示词"},
        ]},
        [],
    )

    assert [item.name for item in plan.items] == ["甲", "乙"]
    assert len({item.id for item in plan.items}) == 2


def test_orphan_pictures_are_pruned_only_after_a_complete_read(tmp_path):
    library = _library(tmp_path)
    live = library.write_image("live", b"live", "png")
    library.add(
        _draft("白裙", "clothing", "白色连衣裙", id="live", image=live, use_image=True)
    )
    library.reload()
    orphan = library.image_dir / "orphan.png"
    orphan.write_bytes(b"orphan")

    assert library.prune_orphan_images() == 1
    assert not orphan.exists()
    assert (tmp_path / live).is_file()


def test_a_broken_library_does_not_make_pictures_look_orphaned(tmp_path):
    library = _library(tmp_path)
    library.path.parent.mkdir(parents=True, exist_ok=True)
    library.path.write_text("{broken", "utf-8")
    orphan = library.image_dir
    orphan.mkdir(parents=True, exist_ok=True)
    picture = orphan / "keep.png"
    picture.write_bytes(b"keep")

    library.reload()

    assert library.prune_orphan_images() == 0
    assert picture.is_file()


def test_our_own_export_reads_back_into_the_same_fragments():
    items = [
        _draft("电影感", "style", "电影级摄影"),
        _draft("白裙", "clothing", "白色连衣裙", aliases=["白裙子"]),
        _draft("短发", "hair", "齐肩短发"),
    ]
    document = studio_mod.export_document(items)
    assert len(document["presets"]) == 1
    back = studio_mod.plan_import(document, [])
    assert [(item.name, item.category, item.prompt) for item in back.items] == [
        ("电影感", "style", "电影级摄影"),
        ("白裙", "clothing", "白色连衣裙"),
        ("短发", "hair", "齐肩短发"),
    ]

def test_remove_many_keeps_a_shared_picture_when_another_item_still_uses_it(tmp_path):
    library = _library(tmp_path)
    first = library.add(_draft("白裙", "clothing", "白色连衣裙"))
    second = library.add(_draft("红裙", "clothing", "红色连衣裙"))
    shared = library.write_image("shared", b"png-bytes", "png")
    for item in (first, second):
        library.update(
            item.id,
            studio_mod.build_fragment(
                {"name": item.name, "category": "clothing", "prompt": item.prompt, "image": shared},
                item_id=item.id,
            ),
        )
    picture = library.resolve_image(shared)
    assert picture is not None and picture.is_file()

    assert [item.id for item in library.remove_many([first.id])] == [first.id]
    assert picture.is_file()

    assert [item.id for item in library.remove_many([second.id])] == [second.id]
    assert not picture.exists()


def test_remove_many_deletes_a_shared_picture_when_all_owners_go_together(tmp_path):
    library = _library(tmp_path)
    first = library.add(_draft("白裙", "clothing", "白色连衣裙"))
    second = library.add(_draft("红裙", "clothing", "红色连衣裙"))
    shared = library.write_image("shared", b"png-bytes", "png")
    for item in (first, second):
        library.update(
            item.id,
            studio_mod.build_fragment(
                {"name": item.name, "category": "clothing", "prompt": item.prompt, "image": shared},
                item_id=item.id,
            ),
        )
    picture = library.resolve_image(shared)
    assert picture is not None and picture.is_file()

    removed = library.remove_many([first.id, second.id])

    assert [item.id for item in removed] == [first.id, second.id]
    assert not picture.exists()
    assert library.items() == []


def test_a_long_prompt_is_saved_without_a_length_cap(tmp_path):
    library = _library(tmp_path)
    prompt = "长提示词，" * 800  # 约 4000 字，远超原来的 1200 字
    item = library.add(_draft("长提示词素材", "style", prompt))
    assert item.prompt == prompt.strip()
    assert [row.prompt for row in library.reload()] == [prompt.strip()]


def test_the_description_is_still_capped_at_two_hundred_characters(tmp_path):
    with pytest.raises(studio_mod.StudioError, match="200"):
        _draft("说明太长", "style", "短提示词", description="说明" * 101)
