"""表情片段保持可选、可追溯归属与可移植。"""

from __future__ import annotations

import ast
import base64
import io
import json
from pathlib import Path
import random
import zipfile

import pytest

from core import dice as dice_mod
from core import settings as settings_mod
from core import studio as studio_mod
from test_studio_api import (  # noqa: F401
    PNG_1PX, _shelf, _start, _tool_event, plugin_module,
)

# 导出现行实现是"先写临时文件、再由 FileResponse 分块下载"，这里只取落盘字节，
# 不依赖 tests/test_studio_api.py 里的 ASGI 驱动小桩（本机环境驱动不出 body）。
async def _read_export_archive(response):
    target = Path(response.path)
    assert target.is_file() and not hasattr(response, "body")
    try:
        return target.read_bytes()
    finally:
        target.unlink(missing_ok=True)


def _expression(name="甜笑", prompt="嘴角自然上扬", **extra):
    return studio_mod.build_fragment({
        "name": name, "category": "expression", "prompt": prompt, **extra,
    })


def test_expression_is_a_named_person_level_category_with_a_supported_role():
    assert studio_mod.normalize_category(" Expression ") == "expression"
    assert studio_mod.category_label("expression") == "表情"
    assert "expression" in studio_mod.PERSON_LEVEL
    assert "expression" not in studio_mod.PICTURE_LEVEL
    assert studio_mod.CATEGORY_ROLES["expression"] == "pose"
    assert set(studio_mod.CATEGORIES) == set(studio_mod.CATEGORY_LABELS)


def test_expression_save_reload_and_edit_leave_existing_fragments_alone(tmp_path):
    shelf = studio_mod.StudioLibrary(tmp_path)
    scene = shelf.add(studio_mod.build_fragment({
        "name": "海边", "category": "scene", "prompt": "海边沙滩",
    }))
    item = shelf.add(_expression(aliases=["微笑"] ))
    again = studio_mod.StudioLibrary(tmp_path)
    assert {row.id: row.to_dict() for row in again.items()}[scene.id] == scene.to_dict()
    assert next(row for row in again.items() if row.id == item.id).category == "expression"
    changed = again.update(item.id, studio_mod.build_fragment({
        "name": "甜笑", "category": "expression", "prompt": "自然微笑",
    }, item_id=item.id))
    assert changed.category == "expression"
    assert next(row for row in again.items() if row.id == scene.id).to_dict() == scene.to_dict()


def test_expression_mentions_and_one_character_names_use_the_category_context():
    item = _expression(aliases=["微笑"])
    assert [hit.item.id for hit in studio_mod.find_mentions("来张微笑自拍", [item])] == [item.id]
    short = _expression(name="甜")
    assert studio_mod.find_mentions("甜", [short]) == []
    assert [hit.item.id for hit in studio_mod.find_mentions("甜表情自拍", [short])] == [short.id]


def test_expressions_attach_to_the_named_person_without_replacing_actions():
    smile = _expression()
    serious = _expression("严肃", "神情严肃")
    action = studio_mod.build_fragment({
        "name": "比耶", "category": "action", "prompt": "举手比耶",
    })
    text = "小红用甜笑比耶，小蓝用严肃，合影"
    hits = studio_mod.find_mentions(text, [smile, serious, action])
    block, trace = studio_mod.compose_block(hits, text=text, cast=["小红", "小蓝"])
    assert "小红：" in block and "小蓝：神情严肃。" in block
    assert "嘴角自然上扬" in block and "举手比耶" in block
    assert {row["owner"] for row in trace if row["category"] == "expression"} == {"小红", "小蓝"}


def test_expression_exports_with_legacy_action_and_round_trips_its_own_category():
    item = _expression(aliases=["微笑"])
    document = studio_mod.export_document([item])
    row = document["fragments"][0]
    assert row["category"] == "action"
    assert row["category_ours"] == "expression"
    imported = studio_mod.plan_import(document, [])
    assert len(imported.items) == 1
    assert imported.items[0].category == "expression"
    assert imported.items[0].aliases == ("微笑",)
    assert "表情(1)" in studio_mod.index_line(imported.items)


def test_native_expression_import_does_not_become_unclassified():
    plan = studio_mod.plan_import({"fragments": [{
        "name": "甜笑", "category": "expression", "prompt": "嘴角自然上扬",
    }]}, [])
    assert plan.ignored == 0
    assert plan.items[0].category == "expression"


def test_expression_randomness_is_opt_in_and_manual_expression_wins(tmp_path):
    item = _expression()
    assert dice_mod.DEFAULT_CHANCES["expression"] == 0
    assert dice_mod.chances({})["expression"] == 0
    assert dice_mod.Dice(tmp_path / "default").roll([item], rng=random.Random(1)) == []
    assert [row.id for row in dice_mod.Dice(tmp_path / "enabled").roll(
        [item], chances={"expression": 100}, rng=random.Random(1),
    )] == [item.id]
    assert dice_mod.Dice(tmp_path / "manual").roll(
        [item], chances={"expression": 100}, text="微笑自拍", rng=random.Random(1),
    ) == []


def test_expression_slider_matches_default_and_existing_category_probabilities():
    field = settings_mod.sections()["section_studio"]["fields"]["random_chance_expression"]
    assert field["name"] == "表情" and field["default"] == 0
    odds = dice_mod.chances({})
    assert {key: value for key, value in odds.items() if key != "expression"} == {
        "style": 20, "hair": 40, "clothing": 60, "scene": 60,
        "action": 40, "camera": 20, "item": 20, "unclassified": 0,
    }


def test_studio_ui_and_model_tool_discover_the_same_categories():
    root = Path(__file__).resolve().parents[1]
    source = (root / "web/studio.js").read_text("utf-8")
    line = next(line for line in source.splitlines() if line.startswith("const CATEGORY_KEYS = "))
    assert json.loads(line.split("=", 1)[1].strip().rstrip(";")) == list(studio_mod.CATEGORIES)
    assert 'expression: "表情"' in source
    assert 'data-cat="expression"' in (root / "web/studio.css").read_text("utf-8")
    tree = ast.parse((root / "main.py").read_text("utf-8"))
    method = next(node for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef) and node.name == "studio_list")
    params = next(keyword.value for decorator in method.decorator_list if isinstance(decorator, ast.Call)
                  for keyword in decorator.keywords if keyword.arg == "params")
    assert "['', *studio_mod.CATEGORIES]" in ast.unparse(params)


async def test_expression_api_category_counts_and_tool_filtering(plugin_module, tmp_path):
    plugin = await _start(plugin_module, tmp_path)
    try:
        await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩")
        saved = await _shelf(plugin, name="甜笑", category="expression", prompt="嘴角自然上扬")
        assert saved["ok"] and saved["item"]["category_label"] == "表情"
        state = await plugin.api_studio()
        assert next(row for row in state["categories"] if row["key"] == "expression")["count"] == 1
        response = json.loads(await plugin.studio_list(_tool_event(), category="expression"))
        assert response["ok"] and response["total"] == 1
        assert response["items"][0]["name"] == "甜笑"
        assert response["items"][0]["category"] == "表情"
    finally:
        await plugin.terminate()


async def test_expression_picture_survives_a_full_share_archive_round_trip(plugin_module, tmp_path):
    # 分享包导出走宿主 FastAPI；CI 只装运行时依赖，没有 fastapi 时跳过而不是报错。
    pytest.importorskip("fastapi")
    plugin = await _start(plugin_module, tmp_path)
    try:
        saved = await _shelf(plugin, name="甜笑", category="expression", prompt="嘴角自然上扬")
        stored = await plugin.api_studio_image({
            "id": saved["item"]["id"],
            "data_url": "data:image/png;base64," + base64.b64encode(PNG_1PX).decode("ascii"),
        })
        assert stored["ok"]
        response = await plugin.api_studio_export()
    finally:
        await plugin.terminate()
    # 导出已改成先落盘再分块下载，按现行方式读回压缩包字节。
    archive = await _read_export_archive(response)
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        document = json.loads(bundle.read("studio.json"))
        assert document["fragments"][0]["category_ours"] == "expression"
    fresh = await _start(plugin_module, tmp_path / "fresh")
    try:
        applied = await fresh.api_studio_import({
            "archive": "data:application/zip;base64," + base64.b64encode(archive).decode("ascii"),
            "apply": True,
        })
        assert applied["ok"] and applied["imported"] == 1 and applied["images"] == 1
        item = applied["items"][0]
        assert item["category"] == "expression" and item["use_image"] is True
        assert fresh._studio.resolve_image(item["image"]).read_bytes() == PNG_1PX
    finally:
        await fresh.terminate()
