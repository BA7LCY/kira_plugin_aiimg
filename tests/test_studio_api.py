"""摄影棚的接口、工具与提示词拼装。"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import types
import zipfile
from pathlib import Path

import pytest

from core import studio as studio_mod

from test_plugin_lifecycle import (  # noqa: F401
    PNG_1PX,
    _Ctx,
    _config,
    _configured_provider_config,
    _message_event,
    _ref_file,
    _tool_event,
    plugin_module,
)


async def _start(plugin_module, tmp_path, *, source=None):
    """仅生成入口传连接配置，普通素材 API 仍保留空连接前提。"""
    config = _config() if source is None else source
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), config)
    await plugin.initialize()
    return plugin


def _edit_source():
    # 本组测试只核对素材与参考图，使用当前的默认功能链。
    source = _configured_provider_config()
    source["chains"] = {}
    return source


async def _shelf(plugin, **fields):
    payload = {"name": fields.pop("name"), "prompt": fields.pop("prompt")}
    payload.update(fields)
    return await plugin.api_studio_save(payload)


async def test_studio_api_shows_every_category_on_an_empty_shelf(plugin_module, tmp_path):
    plugin = await _start(plugin_module, tmp_path)
    try:
        state = await plugin.api_studio()
    finally:
        await plugin.terminate()

    assert state["ok"] is True
    assert state["total"] == 0
    assert [row["label"] for row in state["categories"]] == [
        "画风", "发型", "衣柜", "场景", "动作", "表情", "机位", "物品", "待分类",
    ]
    assert all(row["count"] == 0 for row in state["categories"])


async def test_studio_api_saves_updates_and_refuses_a_clashing_name(plugin_module, tmp_path):
    plugin = await _start(plugin_module, tmp_path)
    try:
        saved = await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩，海风吹乱头发")
        assert saved["ok"] is True
        assert saved["total"] == 1
        item = saved["item"]
        assert item["category_label"] == "场景"
        assert item["prompt"] == "海边沙滩，海风吹乱头发"

        clash = await _shelf(plugin, name="海边", category="style", prompt="电影级光影")
        assert clash["ok"] is False
        assert "重名了" in clash["error"]

        updated = await plugin.api_studio_save(
            {"item": {"id": item["id"], "name": "海边", "category": "scene", "prompt": "黄昏海边"}}
        )
        assert updated["ok"] is True
        assert updated["total"] == 1
        assert updated["item"]["prompt"] == "黄昏海边"
        assert updated["item"]["created_at"] == item["created_at"]

        missing = await plugin.api_studio_save({"item": {"id": "st_gone", "name": "落日", "prompt": "落日"}})
        assert missing["ok"] is False
        assert "不在了" in missing["error"]
    finally:
        await plugin.terminate()


async def test_studio_api_accepts_a_name_longer_than_the_old_limit(plugin_module, tmp_path):
    plugin = await _start(plugin_module, tmp_path)
    name = "很长的素材名字" * 5
    try:
        saved = await _shelf(plugin, name=name, category="style", prompt="长名字也要能存")
    finally:
        await plugin.terminate()

    assert saved["ok"] is True
    assert saved["item"]["name"] == name
    assert saved["total"] == 1


async def test_studio_api_deletes_an_item_and_its_picture(plugin_module, tmp_path):
    plugin = await _start(plugin_module, tmp_path)
    try:
        saved = await _shelf(plugin, name="海边", category="scene", prompt="海边")
        item_id = saved["item"]["id"]
        data_url = "data:image/png;base64," + base64.b64encode(PNG_1PX).decode("ascii")
        stored = await plugin.api_studio_image({"id": item_id, "data_url": data_url})
        assert stored["ok"] is True
        relative = stored["item"]["image"]
        assert relative.startswith("studio/images/")
        assert stored["item"]["use_image"] is True
        path = plugin._studio.resolve_image(relative)
        assert path is not None and path.is_file()

        served = await plugin.api_studio_image_raw(id=item_id, thumb=1)
        assert served["ok"] is True
        assert served["data_url"].startswith("data:image/")

        removed = await plugin.api_studio_delete({"id": item_id})
        assert removed["ok"] is True
        assert removed["total"] == 0
        assert not path.exists()

        again = await plugin.api_studio_delete({"id": item_id})
        assert again["ok"] is False
        assert "不在了" in again["error"]
    finally:
        await plugin.terminate()


async def test_studio_delete_many_removes_selected_items_and_their_pictures(plugin_module, tmp_path):
    plugin = await _start(plugin_module, tmp_path)
    try:
        first = await _shelf(plugin, name="海边", category="scene", prompt="海边")
        second = await _shelf(plugin, name="白裙", category="clothing", prompt="白色连衣裙")
        third = await _shelf(plugin, name="马尾", category="hair", prompt="高马尾")
        data_url = "data:image/png;base64," + base64.b64encode(PNG_1PX).decode("ascii")
        pictures = []
        for saved in (first, second):
            stored = await plugin.api_studio_image(
                {"id": saved["item"]["id"], "data_url": data_url}
            )
            assert stored["ok"] is True
            path = plugin._studio.resolve_image(stored["item"]["image"])
            assert path is not None and path.is_file()
            pictures.append(path)

        removed = await plugin.api_studio_delete_many(
            {"ids": [first["item"]["id"], second["item"]["id"], "st_gone"]}
        )
        assert removed["ok"] is True
        assert removed["deleted"] == 2
        assert removed["missing"] == 1
        assert removed["total"] == 1
        assert [item["name"] for item in removed["items"]] == ["马尾"]
        assert all(not path.exists() for path in pictures)

        empty = await plugin.api_studio_delete_many({"ids": []})
        assert empty["ok"] is False
        assert "没有选中素材" in empty["error"]

        again = await plugin.api_studio_delete_many({"ids": [first["item"]["id"]]})
        assert again["ok"] is False
        assert "不在了" in again["error"]
        assert third["item"]["id"] in {item["id"] for item in (await plugin.api_studio())["items"]}
    finally:
        await plugin.terminate()


async def test_studio_import_previews_then_applies_a_nai_document(plugin_module, tmp_path):
    document = json.dumps(
        {
            "presets": [{"name": "电影感", "artist_prompt": "电影级光影", "negative_prompt": "模糊"}],
            "fragments": [{"name": "白裙", "category": "clothing", "prompt": "白色连衣裙"}],
            "defaults": {"model": "flx"},
        },
        ensure_ascii=False,
    )
    plugin = await _start(plugin_module, tmp_path)
    try:
        preview = await plugin.api_studio_import({"text": document})
        assert preview["ok"] is True
        assert preview["preview"] is True
        assert preview["will_import"] == 2
        assert preview["ignored"] >= 1
        assert preview["duplicates"] == []
        assert "将导入" in preview["message"]

        applied = await plugin.api_studio_import({"text": document, "apply": True})
        assert applied["ok"] is True
        assert applied["imported"] == 2
        assert applied["total"] == 2
        categories = {row["key"]: row["count"] for row in applied["categories"]}
        assert categories["style"] == 1
        assert categories["clothing"] == 1

        again = await plugin.api_studio_import({"text": document})
        assert again["will_import"] == 0
        assert len(again["duplicates"]) == 2
    finally:
        await plugin.terminate()


async def test_studio_import_overwrite_is_opt_in_and_keeps_the_old_picture(
    plugin_module, tmp_path
):
    plugin = await _start(plugin_module, tmp_path)
    try:
        old_rel = "studio/images/old.png"
        old_path = plugin._studio.image_dir / "old.png"
        old_path.parent.mkdir(parents=True, exist_ok=True)
        old_path.write_bytes(PNG_1PX)
        plugin._studio.add(
            studio_mod.build_fragment(
                {
                    "id": "st_old",
                    "name": "白裙",
                    "category": "clothing",
                    "prompt": "旧裙子",
                    "image": old_rel,
                    "use_image": True,
                }
            )
        )
        document = json.dumps(
            {"fragments": [{"name": "白裙", "category": "clothing", "prompt": "新裙子"}]},
            ensure_ascii=False,
        )

        untouched = await plugin.api_studio_import({"text": document, "apply": True})
        assert untouched["ok"] is True
        assert untouched["imported"] == 0
        assert untouched["total"] == 1
        assert untouched["items"][0]["prompt"] == "旧裙子"

        preview = await plugin.api_studio_import({"text": document, "overwrite": True})
        assert preview["ok"] is True
        assert preview["will_import"] == 1
        assert preview["overwritten"] == 1
        assert preview["overwritten_names"] == ["白裙"]
        assert preview["duplicates"] == []
        assert "同名覆盖 1 条" in preview["message"]

        applied = await plugin.api_studio_import(
            {"text": document, "apply": True, "overwrite": True}
        )
        assert applied["ok"] is True
        assert applied["imported"] == 1
        assert applied["overwritten"] == 1
        assert applied["total"] == 1
        row = applied["items"][0]
        assert row["id"] == "st_old"
        assert row["prompt"] == "新裙子"
        # 新包没带图：覆盖只换文字，旧配图不能被顺手删掉。
        assert row["image"] == old_rel
        assert old_path.is_file()
    finally:
        await plugin.terminate()


async def test_studio_import_overwrite_replaces_the_picture_too(plugin_module, tmp_path):
    plugin = await _start(plugin_module, tmp_path)
    try:
        old_rel = "studio/images/old.png"
        old_path = plugin._studio.image_dir / "old.png"
        old_path.parent.mkdir(parents=True, exist_ok=True)
        old_path.write_bytes(PNG_1PX)
        plugin._studio.add(
            studio_mod.build_fragment(
                {
                    "id": "st_old",
                    "name": "白裙",
                    "category": "clothing",
                    "prompt": "旧裙子",
                    "image": old_rel,
                    "use_image": True,
                }
            )
        )
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(
                "studio.json",
                json.dumps(
                    {
                        "items": [
                            {
                                "name": "白裙",
                                "category": "clothing",
                                "prompt": "带新图的裙子",
                                "image": "images/new.png",
                                "use_image": True,
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
            )
            archive.writestr("images/new.png", PNG_1PX)
        data_url = (
            "data:application/zip;base64,"
            + base64.b64encode(buffer.getvalue()).decode("ascii")
        )

        preview = await plugin.api_studio_import(
            {"archive": data_url, "overwrite": True}
        )
        assert preview["ok"] is True
        assert preview["will_import"] == 1
        assert preview["with_images"] == 1
        assert preview["overwritten_names"] == ["白裙"]

        applied = await plugin.api_studio_import(
            {"archive": data_url, "apply": True, "overwrite": True}
        )
        assert applied["ok"] is True
        assert applied["imported"] == 1
        assert applied["images"] == 1
        assert applied["overwritten"] == 1
        row = applied["items"][0]
        assert row["id"] == "st_old"
        assert row["prompt"] == "带新图的裙子"
        assert row["image"] != old_rel
        assert plugin._studio.resolve_image(row["image"]).is_file()
        assert not old_path.exists()
    finally:
        await plugin.terminate()


async def test_studio_items_have_no_manual_cap(plugin_module, tmp_path):
    """素材条数不设上限：常量已移除，导入多少条都收。"""
    assert not hasattr(studio_mod, "MAX_ITEMS")
    document = json.dumps(
        {
            "items": [
                {"name": "甲", "category": "style", "prompt": "甲提示词"},
                {"name": "乙", "category": "style", "prompt": "乙提示词"},
                {"name": "丙", "category": "style", "prompt": "丙提示词"},
            ]
        },
        ensure_ascii=False,
    )
    plugin = await _start(plugin_module, tmp_path)
    try:
        applied = await plugin.api_studio_import({"text": document, "apply": True})
        assert applied["ok"] is True
        assert applied["imported"] == 3
        assert applied["total"] == 3
    finally:
        await plugin.terminate()


async def test_studio_image_upload_has_no_size_limit(plugin_module, tmp_path):
    plugin = await _start(plugin_module, tmp_path)
    try:
        saved = await _shelf(plugin, name="大图", category="style", prompt="大图")
        item_id = saved["item"]["id"]
        # 24MB 是旧校验器的上限；素材架现在只检查
        # 文件魔数，因此超过这个大小的图片仍须成功入库。
        blob = b"\x89PNG\r\n\x1a\n" + b"\x00" * (24 * 1024 * 1024 + 1)
        data_url = "data:image/png;base64," + base64.b64encode(blob).decode("ascii")
        stored = await plugin.api_studio_image({"id": item_id, "data_url": data_url})
        assert stored["ok"] is True, stored
        path = plugin._studio.resolve_image(stored["item"]["image"])
        assert path is not None and path.stat().st_size == len(blob)
    finally:
        await plugin.terminate()


async def test_studio_import_keeps_a_picture_over_the_old_size_limit(plugin_module, tmp_path):
    blob = b"\x89PNG\r\n\x1a\n" + b"\x00" * (24 * 1024 * 1024 + 1)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "studio.json",
            json.dumps(
                {
                    "items": [
                        {
                            "name": "大图",
                            "category": "style",
                            "prompt": "大图",
                            "image": "images/big.png",
                            "use_image": True,
                        }
                    ]
                },
                ensure_ascii=False,
            ),
        )
        archive.writestr("images/big.png", blob)
    del blob
    data_url = "data:application/zip;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    plugin = await _start(plugin_module, tmp_path)
    try:
        applied = await plugin.api_studio_import({"archive": data_url, "apply": True})
        assert applied["ok"] is True, applied
        assert applied["imported"] == 1
        item = applied["items"][0]
        path = plugin._studio.resolve_image(item["image"])
        assert path is not None and path.stat().st_size > 24 * 1024 * 1024
    finally:
        await plugin.terminate()


async def _send_export(response, send):
    """按 ASGI 2.4 声明作用域再发正文。

    starlette 1.10 的 FileResponse 在 ASGI 2.0 下会并发等 http.disconnect：
    假作用域一上来就回 disconnect，会在发出正文前取消传输。这里显式声明
    2.4，让正文按块发完后再回收归档；不验证宿主传输层语义。
    """

    async def receive():
        return {"type": "http.disconnect"}

    scope = {"type": "http", "method": "GET", "headers": [], "asgi": {"spec_version": "2.4"}}
    await response(scope, receive, send)


async def _read_export_bytes(response):
    target = Path(response.path)
    assert target.is_file() and not hasattr(response, "body")
    chunks = []

    async def send(message):
        if message["type"] == "http.response.body":
            chunks.append(message["body"])

    await _send_export(response, send)
    assert not target.exists()
    return b"".join(chunks)


async def test_studio_export_wraps_the_library_in_a_zip(plugin_module, tmp_path):
    pytest.importorskip("fastapi")
    plugin = await _start(plugin_module, tmp_path)
    try:
        await _shelf(plugin, name="电影感", category="style", prompt="电影级光影")
        await _shelf(plugin, name="白裙", category="clothing", prompt="白色连衣裙")
        response = await plugin.api_studio_export()
    finally:
        await plugin.terminate()

    assert response.media_type == "application/zip"
    assert "studio-" in response.headers["Content-Disposition"]
    with zipfile.ZipFile(io.BytesIO(await _read_export_bytes(response))) as bundle:
        assert bundle.testzip() is None
        document = json.loads(bundle.read("studio.json").decode("utf-8"))
    assert [row["name"] for row in document["presets"]] == ["电影感"]
    assert [row["name"] for row in document["fragments"]] == ["白裙"]
    assert document["defaults"] == {}


async def test_studio_export_selected_only_packs_the_picked_items(
    plugin_module, tmp_path
):
    pytest.importorskip("fastapi")
    plugin = await _start(plugin_module, tmp_path)
    try:
        sea = await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩")
        await _shelf(plugin, name="白裙", category="clothing", prompt="白色连衣裙")
        tail = await _shelf(plugin, name="马尾", category="hair", prompt="高马尾")
        data_url = "data:image/png;base64," + base64.b64encode(PNG_1PX).decode("ascii")
        stored = await plugin.api_studio_image(
            {"id": sea["item"]["id"], "data_url": data_url}
        )
        assert stored["ok"] is True

        response = await plugin.api_studio_export_selected(
            {"ids": [sea["item"]["id"], tail["item"]["id"]]}
        )
        assert response.media_type == "application/zip"
        with zipfile.ZipFile(io.BytesIO(await _read_export_bytes(response))) as bundle:
            document = json.loads(bundle.read("studio.json").decode("utf-8"))
            packed = [name for name in bundle.namelist() if name.startswith("images/")]
        assert {row["name"] for row in document["fragments"]} == {"海边", "马尾"}
        assert len(document["fragments"]) == 2
        assert [row["name"] for row in document["presets"]] == []
        assert packed == [f"images/{stored['item']['image'].rsplit('/', 1)[-1]}"]

        missing = await plugin.api_studio_export_selected({"ids": ["st_gone"]})
        assert missing["ok"] is False
        assert "不在了" in missing["error"]
    finally:
        await plugin.terminate()


async def test_studio_export_packs_the_pictures_and_import_reads_them_back(
    plugin_module, tmp_path
):
    pytest.importorskip("fastapi")
    plugin = await _start(plugin_module, tmp_path)
    try:
        saved = await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩")
        data_url = "data:image/png;base64," + base64.b64encode(PNG_1PX).decode("ascii")
        stored = await plugin.api_studio_image({"id": saved["item"]["id"], "data_url": data_url})
        assert stored["ok"] is True
        response = await plugin.api_studio_export()
    finally:
        await plugin.terminate()

    output = await _read_export_bytes(response)
    with zipfile.ZipFile(io.BytesIO(output)) as bundle:
        packed = [name for name in bundle.namelist() if name.startswith("images/")]
        assert packed == [f"images/{stored['item']['image'].rsplit('/', 1)[-1]}"]
        assert bundle.read(packed[0]) == PNG_1PX
        document = json.loads(bundle.read("studio.json").decode("utf-8"))
    row = document["fragments"][0]
    assert row["image"] == packed[0]
    assert row["use_image"] is True

    archive = "data:application/zip;base64," + base64.b64encode(output).decode("ascii")
    fresh = await _start(plugin_module, tmp_path / "fresh")
    try:
        preview = await fresh.api_studio_import({"archive": archive})
        assert preview["ok"] is True
        assert preview["with_images"] == 1
        assert preview["ignored_defaults"] == 0

        applied = await fresh.api_studio_import({"archive": archive, "apply": True})
        assert applied["ok"] is True
        assert applied["imported"] == 1
        assert applied["images"] == 1
        item = applied["items"][0]
        assert item["name"] == "海边"
        assert item["image"].startswith("studio/images/")
        assert item["use_image"] is True
        written = fresh._studio.resolve_image(item["image"])
    finally:
        await fresh.terminate()

    assert written is not None and written.is_file()
    assert written.read_bytes() == PNG_1PX


@pytest.mark.parametrize("interrupt", [None, OSError, asyncio.CancelledError])
async def test_studio_export_sends_chunks_and_releases_only_its_archive(plugin_module, tmp_path, interrupt):
    pytest.importorskip("fastapi")
    plugin = await _start(plugin_module, tmp_path)
    try:
        item = (await _shelf(plugin, name="大图", prompt="测试分块"))["item"]
        original = PNG_1PX + bytes(256 * 1024)
        stored = await plugin.api_studio_image({"id": item["id"], "data_url": base64.b64encode(original).decode()})
        source = plugin._studio.resolve_image(stored["item"]["image"])
        response = await plugin.api_studio_export()
        sibling = await plugin.api_studio_export()
        target, other = Path(response.path), Path(sibling.path)
        chunks = []

        async def send(message):
            assert target.is_file(), "发送未结束时不能回收归档"
            if message["type"] == "http.response.body":
                chunks.append(message["body"])
                if interrupt and message.get("more_body"):
                    raise interrupt()

        try:
            if interrupt:
                with pytest.raises(interrupt):
                    await _send_export(response, send)
            else:
                await _send_export(response, send)
                assert len(chunks) > 1
                with zipfile.ZipFile(io.BytesIO(b"".join(chunks))) as bundle:
                    assert bundle.getinfo(f"images/{source.name}").compress_type == zipfile.ZIP_STORED
                    assert bundle.read(f"images/{source.name}") == original
            assert chunks and max(map(len, chunks)) <= response.chunk_size
            assert not target.exists() and other.is_file()
            assert source.read_bytes() == original
        finally:
            await _read_export_bytes(sibling)
    finally:
        await plugin.terminate()


async def test_studio_export_does_not_remove_colliding_file_and_cleans_partial_archive(plugin_module, tmp_path, monkeypatch):
    plugin = await _start(plugin_module, tmp_path)
    try:
        exports = plugin._export_dir()
        old = exports / ".aiimg-studio-existing.zip"
        old.write_bytes(b"another request")
        monkeypatch.setattr(plugin_module, "uuid4", lambda: types.SimpleNamespace(hex="existing"))
        with pytest.raises(FileExistsError):
            await plugin.api_studio_export()
        assert old.read_bytes() == b"another request"

        def fail(library, items, output):
            output.write(b"partial")
            raise OSError("synthetic write failure")

        monkeypatch.setattr(plugin_module, "uuid4", lambda: types.SimpleNamespace(hex="partial"))
        monkeypatch.setattr(plugin, "_studio_export_zip", fail)
        with pytest.raises(OSError, match="synthetic write failure"):
            await plugin.api_studio_export()
        assert list(exports.iterdir()) == [old]
    finally:
        await plugin.terminate()


async def test_studio_image_can_be_taken_off_again(plugin_module, tmp_path):
    """编辑器里的「删掉这张图」不该报错，文件也别留在数据目录里。"""
    plugin = await _start(plugin_module, tmp_path)
    try:
        saved = await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩")
        item_id = saved["item"]["id"]
        data_url = "data:image/png;base64," + base64.b64encode(PNG_1PX).decode("ascii")
        stored = await plugin.api_studio_image({"id": item_id, "data_url": data_url})
        assert stored["ok"] is True
        written = plugin._studio.resolve_image(stored["item"]["image"])
        assert written is not None and written.is_file()

        cleared = await plugin.api_studio_image({"id": item_id, "data_url": ""})
    finally:
        await plugin.terminate()

    assert cleared["ok"] is True
    assert cleared["item"]["image"] == ""
    assert cleared["item"]["use_image"] is False
    assert written is not None and not written.is_file()


async def test_studio_import_reads_a_package_that_names_pictures_by_id(plugin_module, tmp_path):
    document = {
        "presets": [{"id": "ab12", "name": "水彩", "artist_prompt": "水彩风格"}],
        "fragments": [
            {"id": "cd34", "name": "白裙", "category_ours": "clothing", "prompt": "白色连衣裙"}
        ],
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("presets.json", json.dumps(document, ensure_ascii=False))
        bundle.writestr("previews/ab12.png", PNG_1PX)
        bundle.writestr("previews/cd34.png", PNG_1PX)
    archive = base64.b64encode(buffer.getvalue()).decode("ascii")

    plugin = await _start(plugin_module, tmp_path)
    try:
        preview = await plugin.api_studio_import({"archive": archive})
        assert preview["ok"] is True
        assert preview["will_import"] == 2
        assert preview["with_images"] == 2

        applied = await plugin.api_studio_import({"archive": archive, "apply": True})
    finally:
        await plugin.terminate()

    assert applied["ok"] is True
    assert applied["imported"] == 2
    assert applied["images"] == 2
    for item in applied["items"]:
        assert item["image"].startswith("studio/images/")
        assert item["use_image"] is True


async def test_studio_import_folder_reads_documents_and_pictures(plugin_module, tmp_path):
    folder = tmp_path / "presets"
    (folder / "previews").mkdir(parents=True)
    document = {
        "fragments": [
            {"id": "ef56", "name": "海边", "category_ours": "scene", "prompt": "海边沙滩"}
        ]
    }
    (folder / "presets.json").write_text(json.dumps(document, ensure_ascii=False), "utf-8")
    (folder / "previews" / "ef56.png").write_bytes(PNG_1PX)

    plugin = await _start(plugin_module, tmp_path / "state")
    try:
        preview = await plugin.api_studio_import_folder({"path": str(folder)})
        assert preview["ok"] is True
        assert preview["with_images"] == 1

        applied = await plugin.api_studio_import_folder({"path": str(folder), "apply": True})
    finally:
        await plugin.terminate()

    assert applied["ok"] is True
    assert applied["imported"] == 1
    assert applied["images"] == 1
    assert applied["items"][0]["name"] == "海边"
    assert applied["items"][0]["use_image"] is True


async def test_studio_import_folder_explains_a_wrong_path(plugin_module, tmp_path):
    plugin = await _start(plugin_module, tmp_path)
    try:
        blank = await plugin.api_studio_import_folder({"path": ""})
        relative = await plugin.api_studio_import_folder({"path": "presets"})
        missing = await plugin.api_studio_import_folder({"path": str(tmp_path / "nope")})
        empty = tmp_path / "empty"
        empty.mkdir()
        nothing = await plugin.api_studio_import_folder({"path": str(empty)})
    finally:
        await plugin.terminate()

    assert blank["ok"] is False and "文件夹路径" in blank["error"]
    assert relative["ok"] is False and "完整的文件夹路径" in relative["error"]
    assert missing["ok"] is False and "不是文件夹" in missing["error"]
    assert nothing["ok"] is False and "没有 studio.json" in nothing["error"]


async def test_studio_import_reports_a_broken_package(plugin_module, tmp_path):
    plugin = await _start(plugin_module, tmp_path)
    try:
        not_zip = "data:application/zip;base64," + base64.b64encode(b"hello").decode("ascii")
        broken = await plugin.api_studio_import({"archive": not_zip})

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as bundle:
            bundle.writestr("images/a.png", PNG_1PX)
        empty = await plugin.api_studio_import(
            {"archive": base64.b64encode(buffer.getvalue()).decode("ascii")}
        )

        nothing = await plugin.api_studio_import({"archive": ""})
    finally:
        await plugin.terminate()

    assert broken["ok"] is False and "压缩包" in broken["error"]
    assert empty["ok"] is False and "studio.json" in empty["error"]
    assert nothing["ok"] is False and "没有读到导入内容" in nothing["error"]

async def test_studio_import_only_decompresses_referenced_images(
    plugin_module, tmp_path, monkeypatch
):
    """MEDIA-005：导入只按需解压被引用的图片。

    包里放一个未被引用、展开后很大的条目；预览与提交都不能去解压它，
    常驻内存保持在「单张图片」而不是「所有图片之和」。
    """
    big = b"\x00" * (64 * 1024 * 1024)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "studio.json",
            json.dumps(
                {
                    "fragments": [
                        {
                            "id": "st_lazy",
                            "name": "海边",
                            "category_ours": "scene",
                            "prompt": "海边沙滩",
                            "image": "images/real.png",
                            "use_image": True,
                        }
                    ]
                },
                ensure_ascii=False,
            ),
        )
        archive.writestr("images/real.png", PNG_1PX)
        archive.writestr("images/unreferenced.bin", big)
    del big
    data_url = "data:application/zip;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

    reads: list[str] = []
    original_read = zipfile.ZipFile.read

    def counting_read(self, name, *args, **kwargs):
        reads.append(name)
        return original_read(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "read", counting_read)

    plugin = await _start(plugin_module, tmp_path)
    try:
        preview = await plugin.api_studio_import({"archive": data_url, "apply": False})
        assert preview["ok"] is True, preview
        assert preview["with_images"] == 1
        # 预览只读文档，不碰任何图片条目。
        assert reads == ["studio.json"]

        reads.clear()
        applied = await plugin.api_studio_import({"archive": data_url, "apply": True})
        assert applied["ok"] is True, applied
        assert applied["imported"] == 1
        assert applied["images"] == 1
        # 提交会重新解析包（先读文档），然后只解压被引用的那一张；
        # 未引用的大条目始终不解压。
        assert reads == ["studio.json", "images/real.png"]
    finally:
        await plugin.terminate()


async def test_studio_list_tool_pages_through_the_shelf(plugin_module, tmp_path):
    plugin = await _start(plugin_module, tmp_path)
    try:
        await _shelf(plugin, name="白裙", category="clothing", prompt="白色连衣裙", aliases=["小白裙"])
        await _shelf(plugin, name="黑夹克", category="clothing", prompt="黑色皮夹克")
        await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩")

        every = json.loads(await plugin.studio_list(_tool_event()))
        assert every["ok"] is True
        assert every["total"] == 3
        assert [row["name"] for row in every["items"]] == ["白裙", "黑夹克", "海边"]

        clothes = json.loads(await plugin.studio_list(_tool_event(), category="clothing"))
        assert clothes["total"] == 2
        assert [row["name"] for row in clothes["items"]] == ["白裙", "黑夹克"]

        found = json.loads(await plugin.studio_list(_tool_event(), query="小白"))
        assert [row["name"] for row in found["items"]] == ["白裙"]

        first = json.loads(await plugin.studio_list(_tool_event(), limit=2))
        assert len(first["items"]) == 2 and first["has_more"] is True
        second = json.loads(await plugin.studio_list(_tool_event(), offset=2, limit=2))
        assert len(second["items"]) == 1 and second["has_more"] is False

        broken = json.loads(await plugin.studio_list(_tool_event(), category="mood"))
        assert broken["ok"] is False
        assert "没有「mood」这个分类" in broken["error"]
    finally:
        await plugin.terminate()


async def test_selfie_prompt_carries_the_named_materials(plugin_module, tmp_path):
    data_dir = tmp_path / "data"
    base = _ref_file(data_dir / "input.png")
    plugin = await _start(plugin_module, tmp_path, source=_edit_source())
    captured = []

    async def fake_submit(record, runner, **kwargs):
        captured.append(record)
        return record.task_id

    plugin._submit = fake_submit
    try:
        await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩，海风吹乱头发")
        await _shelf(plugin, name="电影感", category="style", prompt="电影级光影")
        text = "把背景换成海边，电影感一点"
        ack = await plugin.edit_image(_message_event(plugin_module, base, text=text), prompt=text)
    finally:
        await plugin.terminate()

    assert json.loads(ack)["status"] == "accepted", ack
    record = captured[0]
    assert record.prompt.startswith("画面设定：")
    assert "海边沙滩，海风吹乱头发" in record.prompt
    assert "电影级光影" in record.prompt
    assert record.extra["studio"] == [
        {"name": "海边", "category": "scene", "owner": "", "picked_by_model": False, "rolled": False},
        {"name": "电影感", "category": "style", "owner": "", "picked_by_model": False, "rolled": False},
    ]


async def test_studio_block_dresses_the_named_person_only(plugin_module, tmp_path):
    plugin = await _start(plugin_module, tmp_path)
    try:
        await _shelf(plugin, name="白裙", category="clothing", prompt="白色连衣裙")
        await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩")
        block, trace, images = plugin._studio_block("给小红穿白裙，在海边拍一张", ["小红", "小蓝"], None)
    finally:
        await plugin.terminate()

    assert block == "画面设定：海边沙滩。\n小红：白色连衣裙。"
    assert [(row["name"], row["owner"]) for row in trace] == [("白裙", "小红"), ("海边", "")]
    assert images == []  # 没配图的素材不会变成参考图


async def test_a_named_fragment_brings_its_picture_along(plugin_module, tmp_path):
    data_dir = tmp_path / "data"
    base = _ref_file(data_dir / "input.png")
    plugin = await _start(plugin_module, tmp_path, source=_edit_source())
    captured = []

    async def fake_submit(record, runner, **kwargs):
        captured.append(record)
        return record.task_id

    plugin._submit = fake_submit
    try:
        saved = await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩")
        data_url = "data:image/png;base64," + base64.b64encode(PNG_1PX).decode("ascii")
        stored = await plugin.api_studio_image(
            {"id": saved["item"]["id"], "data_url": data_url}
        )
        picture = plugin._studio.resolve_image(stored["item"]["image"])
        text = "把背景换成海边"
        ack = await plugin.edit_image(_message_event(plugin_module, base, text=text), prompt=text)
    finally:
        await plugin.terminate()

    assert json.loads(ack)["status"] == "accepted", ack
    record = captured[0]
    assert record.prompt.startswith("画面设定：")
    assert str(picture.resolve()) in record.extra["reference_images"]
    index = record.extra["reference_images"].index(str(picture.resolve()))
    assert record.extra["reference_roles"][index] == "background"


async def test_the_shelf_index_only_shows_up_when_the_user_wants_to_browse(plugin_module, tmp_path):
    plugin = await _start(plugin_module, tmp_path)
    try:
        await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩")
        request = types.SimpleNamespace(system_prompt=[], user_prompt=[])
        for text in ("今天吃什么", "来张自拍", "再拍一张"):
            await plugin._inject_studio_index(_message_event(plugin_module, text=text), request)
            assert request.user_prompt == []

        browse = _message_event(plugin_module, text="摄影棚有哪些场景素材")
        await plugin._inject_studio_index(browse, request)
        assert request.system_prompt == []
        assert len(request.user_prompt) == 1
        line = request.user_prompt[0].content
        assert "自拍素材库" in line and "场景(1)" in line and "studio_list" in line
        assert "海边沙滩" not in line

        again = types.SimpleNamespace(
            system_prompt=[],
            user_prompt=[types.SimpleNamespace(name="aiimg_studio", content="旧的")],
        )
        await plugin._inject_studio_index(browse, again)
        assert again.system_prompt == []
        assert len(again.user_prompt) == 1
        assert again.user_prompt[0].content == line
    finally:
        await plugin.terminate()


# -- 随机自拍素材 ------------------------------------------------------

# 打开开关并只让衣柜和场景必中，别的类别一律 0：抽签也要能断言的断言。
_CHANCES = {
    "random_chance_style": 0,
    "random_chance_hair": 0,
    "random_chance_clothing": 100,
    "random_chance_scene": 100,
    "random_chance_action": 0,
    "random_chance_camera": 0,
    "random_chance_item": 0,
    "random_chance_unclassified": 0,
}


async def _start_rolling(plugin_module, tmp_path, **studio):
    config = _config()
    if studio:
        config["section_studio"] = dict(studio)
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), config)
    await plugin.initialize()
    return plugin


async def test_studio_state_reports_the_random_switch_and_the_last_roll(plugin_module, tmp_path):
    plugin = await _start_rolling(plugin_module, tmp_path)
    try:
        state = await plugin.api_studio()
    finally:
        await plugin.terminate()

    rolled = state["random"]
    assert rolled["enabled"] is False
    assert rolled["chances"]["clothing"] == 60
    assert rolled["chances"]["style"] == 20
    assert rolled["picks"] == []
    assert rolled["ready"] is False


async def test_the_random_switch_stays_out_of_pictures_with_no_people(plugin_module, tmp_path):
    plugin = await _start_rolling(plugin_module, tmp_path, random_enabled=True, **_CHANCES)
    try:
        await _shelf(plugin, name="白裙", category="clothing", prompt="白色连衣裙")
        await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩")
        block, trace, images = plugin._studio_block("把这张照片换个背景", [], None)
    finally:
        await plugin.terminate()

    assert block == ""
    assert trace == []
    assert images == []


async def test_a_solo_selfie_puts_rolled_materials_on_the_person(plugin_module, tmp_path):
    plugin = await _start_rolling(plugin_module, tmp_path, random_enabled=True, **_CHANCES)
    try:
        await _shelf(plugin, name="白裙", category="clothing", prompt="白色连衣裙")
        await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩")
        block, trace, _ = plugin._studio_block("来一张自拍", ["self"], None)
    finally:
        await plugin.terminate()

    rows = {row["name"]: row for row in trace}
    assert "你自己：白色连衣裙" in block
    assert "画面设定：" in block and "海边沙滩" in block
    assert rows["白裙"]["owner"] == "你自己"
    assert rows["海边"]["owner"] == ""


async def test_a_rolled_fragment_joins_the_prompt_without_being_named(plugin_module, tmp_path):
    plugin = await _start_rolling(plugin_module, tmp_path, random_enabled=True, **_CHANCES)
    try:
        await _shelf(plugin, name="白裙", category="clothing", prompt="白色连衣裙")
        await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩")
        block, trace, images = plugin._studio_block("来一张自拍", ["小红"], None)
    finally:
        await plugin.terminate()

    assert "白色连衣裙" in block and "海边沙滩" in block
    assert images == []
    assert trace and all(row["rolled"] for row in trace)
    assert all(row["picked_by_model"] is False for row in trace)


async def test_naming_the_outfit_yourself_leaves_the_dice_out_of_it(plugin_module, tmp_path):
    plugin = await _start_rolling(plugin_module, tmp_path, random_enabled=True, **_CHANCES)
    try:
        await _shelf(plugin, name="白裙", category="clothing", prompt="白色连衣裙")
        await _shelf(plugin, name="毛衣", category="clothing", prompt="灰色毛衣")
        await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩")
        block, trace, _ = plugin._studio_block("穿白裙拍一张", ["小红"], None)
    finally:
        await plugin.terminate()

    rows = {row["name"]: row for row in trace}
    assert "白色连衣裙" in block
    assert rows["白裙"]["rolled"] is False
    assert rows["白裙"]["picked_by_model"] is False
    assert "毛衣" not in rows
    assert rows["海边"]["rolled"] is True


async def test_asking_to_draw_from_the_wardrobe_ignores_the_random_switch(plugin_module, tmp_path):
    """用户点名要抽时，开关关着也照抽：开关只决定插件要不要自己发挥。"""
    plugin = await _start_rolling(plugin_module, tmp_path, **_CHANCES)
    try:
        await _shelf(plugin, name="白裙", category="clothing", prompt="白色连衣裙")
        await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩")
        block, trace, _ = plugin._studio_block(
            "从衣柜抽一套穿来自拍看看", ["self"], None
        )
    finally:
        await plugin.terminate()

    assert "白色连衣裙" in block
    assert trace and all(row["rolled"] for row in trace)


async def test_a_requested_draw_without_people_only_takes_picture_level_materials(
    plugin_module, tmp_path
):
    """「抽个场景」这类没有人物出镜的要求，只抽画面层素材。"""
    plugin = await _start_rolling(plugin_module, tmp_path, **_CHANCES)
    try:
        await _shelf(plugin, name="白裙", category="clothing", prompt="白色连衣裙")
        await _shelf(plugin, name="海边", category="scene", prompt="海边沙滩")
        block, trace, _ = plugin._studio_block("从素材库抽个场景画一只猫", [], None)
    finally:
        await plugin.terminate()

    assert "海边沙滩" in block
    assert "白色连衣裙" not in block
    assert trace and all(row["category"] in studio_mod.PICTURE_LEVEL for row in trace)


def test_the_draw_trigger_needs_a_material_target(plugin_module):
    """「随机」本身不是抽素材：没有点名素材时仍然由开关决定。"""
    assert plugin_module.AIImagePlugin._studio_roll_requested("从衣柜抽十套穿来")
    assert plugin_module.AIImagePlugin._studio_roll_requested("随机挑几套衣服")
    assert not plugin_module.AIImagePlugin._studio_roll_requested("随机画一只猫")
    assert not plugin_module.AIImagePlugin._studio_roll_requested("画一只橘猫")

