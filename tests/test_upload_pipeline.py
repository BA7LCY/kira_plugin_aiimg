"""Exercise chat submission, original files and delivery with a local HTTP endpoint."""
import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image, PngImagePlugin

from test_plugin_lifecycle import (
    _Ctx, _configured_provider_config, _message_event, _ref_file,
    plugin_module,  # noqa: F401
)


@pytest.mark.parametrize("operation", ["draw", "edit", "batch", "flow"])
@pytest.mark.parametrize("form_upload", [False, True])
async def test_originals_from_tool_to_local_server(plugin_module, tmp_path, operation, form_upload):  # noqa: F811
    long_prompt = "山" * 9100 + "独特的尾标"
    backend_prompts = {}
    indexed = {}
    generated, received, sent, notices = [], [], [], []
    completed = asyncio.Event()

    async def accept(req):
        if form_upload:
            form = await req.post()
            assert not req.query and form["album"] == "art"
            data = form["file"].file.read()
            indexed[data] = {"prompt": form["prompt"]}
            received.append(data)
        else:
            received.append(await req.read())
        return web.json_response({"success": True, "data": {"url": f"https://images.example.test/{len(received)}.png"}})

    async def sample(*args, **kwargs):
        output = io.BytesIO()
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("offline", "original metadata " + str(len(generated)))
        Image.new("RGB", (8, 8), "navy").save(output, format="PNG", pnginfo=metadata)
        generated.append(output.getvalue())
        if operation != "flow":
            task = args[2]
            backend_prompts[generated[-1]] = task.extra.get("final_prompt") or task.prompt
        return [SimpleNamespace(data=generated[-1], model="fixture", size="8x8", ext="png")]

    async def upsample(**kwargs):
        return SimpleNamespace(images=await sample(), svg_text="", media_id="demo", manifest={}, resolution="2k")

    async def send(sid, chain, **kwargs):
        sent.extend(chain)
        return plugin_module.DeliveryResult(True, 1, sent=1, total=1)

    async def notify(record, elements, template, facts, **kwargs):
        notices.append((record, facts, len(sent)))
        completed.set()
        return True

    app = web.Application()
    app.router.add_route("POST" if form_upload else "PUT", "/upload", accept)
    async with TestServer(app, host="127.0.0.1") as server:
        cfg = _configured_provider_config()
        cfg["upload"] = {"enabled": True, "format": "put", "delivery": "link",
                         "url": str(server.make_url("/upload"))}
        if form_upload:
            cfg["upload"].update(format="multipart", params='{"album":"art","prompt":"{{prompt}}"}')
        p = plugin_module.AIImagePlugin(_Ctx(tmp_path), cfg)
        await p.initialize()
        try:
            assert p._ready
            p._call_image_backend = sample
            p._registry.list_flow_providers = lambda: [{"id": "p1", "has_keys": True}]
            p._registry.get_flow_backend = lambda _: SimpleNamespace(upsample=upsample)
            p._safe_send = send
            p._send_media = AsyncMock(side_effect=AssertionError("raw media not allowed"))
            p._publish_notification = notify
            event = _message_event(plugin_module, text="画只猫")
            if operation == "flow":
                ack = await p.flow_image_tool(event, action="upsample", media_id="sample")
            elif operation == "edit":
                photo = _ref_file(tmp_path / "input.png")
                ack = await p.edit_image(_message_event(plugin_module, photo, text="换背景"), prompt=long_prompt if form_upload else "换背景")
            elif operation == "batch":
                ack = await p.generate_image(event, prompts=[long_prompt if form_upload else "猫", "狗"])
            else:
                ack = await p.generate_image(event, prompt=long_prompt if form_upload else "猫")
            assert json.loads(ack)["status"] == "accepted", ack
            await asyncio.wait_for(completed.wait(), 10)
            assert len(notices) == 1
            record, facts, before_notice = notices[0]
            paths = json.loads(record.result)["media"]
            expected = 2 if operation == "batch" else 1
            assert len(generated) == len(received) == before_notice == len(sent) == expected
            assert sorted(generated) == sorted(received) == sorted(Path(path).read_bytes() for path in paths)
            assert all(b"original metadata" in raw for raw in received)
            if form_upload:
                for path in paths:
                    row = p._gallery.find_by_path(path, sid=event.sid)
                    prompt = indexed[Path(path).read_bytes()]["prompt"]
                    if operation == "flow":
                        assert not row and prompt == ""
                    else:
                        detail = await p.api_gallery_item(row["id"])
                        assert prompt and prompt == detail["item"]["prompt"].strip()
                        assert prompt == backend_prompts[Path(path).read_bytes()].strip()
                if operation != "flow":
                    assert any(long_prompt in item["prompt"] for item in indexed.values())
                if operation == "batch":
                    assert len({item["prompt"] for item in indexed.values()}) == 2
            assert all(isinstance(elem, plugin_module.Text) and elem.text.startswith("https://images.example.test/") for elem in sent)
            assert facts["sent_count"] == facts["uploaded_count"] == str(expected)
            assert "https://" not in str(facts)
            p._send_media.assert_not_awaited()
        finally:
            await p.terminate()
