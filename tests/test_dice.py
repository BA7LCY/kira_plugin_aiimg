"""摄影棚素材架的随机自拍素材测试（0.12.0）。"""

from __future__ import annotations

from core import dice as dice_mod
from core import studio as studio_mod


def _frag(name, category):
    return studio_mod.build_fragment(
        {"name": name, "category": category, "prompt": name + "的描述"}
    )


class _Dice:
    """A random stand-in with a fixed roll and a fixed index."""

    def __init__(self, roll=0, index=0):
        self.roll = roll
        self.index = index

    def randrange(self, stop):
        if stop == 100:
            return self.roll % 100
        return self.index % stop


def _shelf():
    return [
        _frag("白裙", "clothing"),
        _frag("毛衣", "clothing"),
        _frag("校服", "clothing"),
        _frag("海边", "scene"),
        _frag("教室", "scene"),
        _frag("公园", "scene"),
        _frag("马尾", "hair"),
        _frag("比耶", "action"),
    ]


def _all_categories():
    return [
        _frag("水彩", "style"),
        _frag("马尾", "hair"),
        _frag("白裙", "clothing"),
        _frag("海边", "scene"),
        _frag("比耶", "action"),
        _frag("俯拍", "camera"),
        _frag("相机", "item"),
        _frag("随手拍", "unclassified"),
    ]


def test_every_category_has_its_own_chance():
    odds = dice_mod.chances({})
    assert odds == {
        "style": 20,
        "hair": 40,
        "clothing": 60,
        "scene": 60,
        "action": 40,
        "expression": 0,
        "camera": 20,
        "item": 20,
        "unclassified": 0,
    }
    assert dice_mod.chances({"random_chance_hair": "85"})["hair"] == 85
    assert dice_mod.chances({"random_chance_scene": 500})["scene"] == 100
    assert dice_mod.chances({"random_chance_item": -3})["item"] == 0
    assert dice_mod.chances({"random_chance_item": "随便"})["item"] == 20


def test_words_the_user_already_used_are_noticed():
    assert dice_mod.concerns("穿毛衣在教室自拍") == {"clothing", "scene"}
    assert dice_mod.concerns("换个发型，坐在窗边") == {"hair"}
    assert dice_mod.concerns("比耶挥手") == {"action"}
    assert dice_mod.concerns("来个俯拍") == {"camera"}
    assert dice_mod.concerns("水彩画风来一张") == {"style"}
    assert dice_mod.concerns("手里拿着相机") == {"item"}
    assert dice_mod.concerns("今天吃什么") == set()
    assert dice_mod.concerns("") == set()


def test_one_picture_can_carry_one_fragment_or_every_category(tmp_path):
    everything = dict(dice_mod.DEFAULT_CHANCES)
    everything["unclassified"] = 100
    shelf = _all_categories()
    one = dice_mod.Dice(tmp_path / "one").roll(
        shelf,
        chances={"style": 0, "hair": 0, "clothing": 0, "scene": 0,
                 "action": 0, "camera": 0, "item": 0, "unclassified": 0},
        rng=_Dice(),
    )
    assert one == []
    every = dice_mod.Dice(tmp_path / "every").roll(
        shelf, chances=everything, rng=_Dice(roll=0)
    )
    assert {item.category for item in every} == {
        "style", "hair", "clothing", "scene", "action", "camera", "item",
        "unclassified",
    }
    single = dice_mod.Dice(tmp_path / "single").roll(
        shelf,
        chances={"style": 0, "hair": 0, "clothing": 0, "scene": 100,
                 "action": 0, "camera": 0, "item": 0, "unclassified": 0},
        rng=_Dice(roll=0),
    )
    assert [item.category for item in single] == ["scene"]


def test_a_roll_of_ninety_nine_still_misses_a_fifty_percent_chance(tmp_path):
    odds = dict(dice_mod.DEFAULT_CHANCES)
    odds["clothing"] = 50
    picks = dice_mod.Dice(tmp_path).roll(
        [_frag("白裙", "clothing")], chances=odds, rng=_Dice(roll=99)
    )
    assert picks == []


def test_a_category_the_sentence_already_used_is_skipped(tmp_path):
    picks = dice_mod.Dice(tmp_path).roll(
        _shelf(), text="穿毛衣在教室自拍", rng=_Dice()
    )
    assert {item.category for item in picks} == {"hair", "action"}
    same = dice_mod.Dice(tmp_path / "skip").roll(
        _shelf(), skip={"clothing"}, rng=_Dice()
    )
    assert "clothing" not in {item.category for item in same}


def test_a_fragment_sits_the_next_two_rolls_out(tmp_path):
    shelf = [_frag("白裙", "clothing"), _frag("毛衣", "clothing")]
    odds = {"clothing": 100}
    dice = dice_mod.Dice(tmp_path)
    first = dice.roll(shelf, chances=odds, rng=_Dice(index=0))
    second = dice.roll(shelf, chances=odds, rng=_Dice(index=0))
    third = dice.roll(shelf, chances=odds, rng=_Dice(index=0))
    assert [item.name for item in first] == ["白裙"]
    assert [item.name for item in second] == ["毛衣"]
    assert [item.name for item in third] == ["白裙"]


def test_the_pool_falls_back_when_everything_is_on_cooldown(tmp_path):
    shelf = [_frag("白裙", "clothing")]
    dice = dice_mod.Dice(tmp_path)
    odds = {"clothing": 100}
    names = [
        dice.roll(shelf, chances=odds, rng=_Dice())[0].name for _ in range(3)
    ]
    assert names == ["白裙", "白裙", "白裙"]


def test_opening_the_page_never_rolls(tmp_path):
    shelf = _shelf()
    dice = dice_mod.Dice(tmp_path)
    empty = dice.snapshot(shelf)
    assert empty["ready"] is False and empty["picks"] == []
    assert dice.path is not None and not dice.path.exists()
    picked = dice.roll(shelf, rng=_Dice())
    seen = dice.snapshot(shelf)
    assert seen["ready"] is True
    assert [row["name"] for row in seen["picks"]] == [item.name for item in picked]
    assert seen["picks"][0]["label"]


def test_a_fragment_deleted_behind_our_back_is_reported(tmp_path):
    shelf = _shelf()
    dice = dice_mod.Dice(tmp_path)
    picked = dice.roll(shelf, rng=_Dice())
    gone = {item.id for item in picked}
    kept = [item for item in shelf if item.id not in gone]
    assert dice.snapshot(kept)["ready"] is False
    again = dice.roll(kept, rng=_Dice())
    assert again and not ({item.id for item in again} & gone)


def test_every_call_is_a_fresh_roll(tmp_path):
    shelf = _shelf()
    dice = dice_mod.Dice(tmp_path)
    odds = {"clothing": 100, "scene": 100}
    first = dice.roll(shelf, chances=odds, rng=_Dice(index=0))
    second = dice.roll(shelf, chances=odds, rng=_Dice(index=1))
    assert [item.id for item in first] != [item.id for item in second]


def test_without_a_data_directory_it_still_answers():
    dice = dice_mod.Dice(None)
    picks = dice.roll(_shelf(), rng=_Dice())
    assert picks
    assert dice.snapshot(_shelf())["ready"] is False
