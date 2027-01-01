"""仅用回环服务器和离线替身，不连接外部图床或生图服务。"""

import asyncio
import unittest
from copy import deepcopy

from test_plugin_lifecycle import PNG_1PX as PNG
from aiohttp import web
from aiohttp.test_utils import TestServer
from core.settings import normalize, with_defaults
from core.upload_queue import (
    MASK,
    merge_config,
    public_config,
)
from core.upload_transport import (
    UnknownUpload,
    UploadError,
    parse_link,
    upload,
)

LINK = "https://img.example.com/test.png"


def config(**kwargs):
    return dict(
        with_defaults({})["upload"], enabled=True, url="https://upload.example.com/new", **kwargs
    )


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_redirect_and_malformed_response(self):
        release = asyncio.Event()
        seen = []

        async def respond(req):
            seen.append(req.path)
            await req.read()
            if req.path == "/slow":
                await release.wait()
            if req.path == "/redirect":
                raise web.HTTPTemporaryRedirect("/other")
            return web.Response(text="not-a-link")

        app = web.Application()
        app.router.add_post("/{path}", respond)
        async with TestServer(app, host="127.0.0.1") as server:
            cfg = config(timeout=1, format="post")
            try:
                for name, error in [
                    ("redirect", UploadError),
                    ("bad", UnknownUpload),
                    ("slow", UnknownUpload),
                ]:
                    cfg["url"] = str(server.make_url("/" + name))
                    with self.assertRaises(error):
                        await upload(cfg, "test.png", PNG, "image/png")
            finally:
                release.set()
        self.assertEqual(seen, ["/redirect", "/bad", "/slow"])

    async def test_upload_bytes_and_headers(self):
        received = []

        async def accept(req):
            if req.content_type == "multipart/form-data":
                form = await req.post()
                data = form["picture"].file.read()
                self.assertEqual(form["album"], "art")
                self.assertNotIn("prompt", form)
            else:
                data = await req.read()
                if req.path.startswith("/bucket/"):
                    self.assertFalse(req.query)
                else:
                    self.assertEqual(req.query["prompt"], "{{prompt}}")
            received.append((req.method, req.path, req.headers["Authorization"], data))
            if req.path.startswith("/bucket/"):
                return web.Response(status=200)
            if req.method == "PUT":
                return web.Response(text=LINK)
            return web.json_response({"result": [{"image": "/test.png"}]})

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", accept)
        async with TestServer(app, host="127.0.0.1") as server:
            base = str(server.make_url("/")).rstrip("/")
            cfg = config(
                auth_value="Demo offline",
                params='{"album":"art"}',
                file_field="picture",
                result_path="result.0.image",
                link_prefix="https://img.example.com",
            )
            cfg["url"] = base + "/upload/{filename}"
            for kind in ("multipart", "post", "put"):
                cfg["format"] = kind
                if kind != "multipart":
                    cfg["params"] = '{"prompt":"{{prompt}}"}'
                self.assertEqual(
                    await upload(cfg, "date/test.png", PNG, "image/png"), LINK
                )
            cfg.update(
                backend="s3",
                bucket="bucket",
                endpoint=base,
                public_url="https://img.example.com",
                access_key="testid",
                secret_key="offline",
            )
            result = await upload(cfg, "a b/test.png", PNG, "image/png")
            self.assertEqual(result, "https://img.example.com/a%20b/test.png")
        self.assertEqual([r[0] for r in received], ["POST", "POST", "PUT", "PUT"])
        self.assertEqual(received[-1][1], "/bucket/a b/test.png")
        self.assertIn("AWS4-HMAC-SHA256 Credential=testid/", received[-1][2])
        for item in received[:3]:
            self.assertEqual(item[1:3], ("/upload/test.png", "Demo offline"))
        self.assertTrue(all(r[3] == PNG for r in received))

    def test_secrets_and_invalid_links(self):
        current = {"upload": config(auth_value="offline-value")}
        view = public_config(deepcopy(current))
        self.assertEqual(view["upload"]["auth_value"], MASK)
        self.assertEqual(merge_config(view, current), current)
        view["upload"]["url"] = "https://other.example.com"
        with self.assertRaises(ValueError):
            merge_config(view, current)
        for raw in (
            b"{}",
            b"javascript:bad",
            b"https://user:pass@example.org",
            b"https://example.org/ hi",
        ):
            with self.assertRaises(UnknownUpload):
                parse_link(raw, config())
        with self.assertRaises(ValueError):
            normalize({"upload": {"enabled": True}})
