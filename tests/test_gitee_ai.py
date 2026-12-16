"""GiteeAIBackend 与 gitee_sizes 的本地 aiohttp 模拟服务测试。"""

import asyncio
import io
from pathlib import Path

import aiohttp
import aiohttp.web

from core.gitee_sizes import resolve_ratio_size, size_to_ratio
from core.net import URLFetchPolicy
from core.output_spec import OutputIntent
from core.providers.base import ProviderSettings
from core.providers.gitee_ai import GiteeAIBackend, normalize_gitee_base_url


def _png_bytes(width: int = 64, height: int = 64) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (max(1, width), max(1, height)), (200, 120, 90)).save(buffer, format="PNG")
    return buffer.getvalue()


PNG_BYTES = _png_bytes()


def _settings(base_url: str, **kw) -> ProviderSettings:
    values = {
        "id": "mock",
        "template_key": "gitee_ai",
        "base_url": base_url,
        "api_keys": ["sk-test"],
        "model": "Qwen-Image-Edit-2511",
        "max_retries": 1,
        "num_inference_steps": 4,
        "poll_interval": 1,
    }
    values.update(kw)
    return ProviderSettings(**values)


async def _start(app):
    runner = aiohttp.web.AppRunner(app)
    await runner.setup()
    site = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return f"http://127.0.0.1:{port}", runner


def test_normalize_base_url():
    assert normalize_gitee_base_url("") == "https://ai.gitee.com/v1"
    assert normalize_gitee_base_url("https://ai.gitee.com/v1") == "https://ai.gitee.com/v1"
    assert normalize_gitee_base_url("https://gw.example.com") == "https://gw.example.com/v1"
    assert normalize_gitee_base_url("https://gw.example.com/v1/async/images/edits") == \
        "https://gw.example.com/v1"


def test_gitee_size_helpers():
    assert size_to_ratio("576x1024") == "9:16"
    assert resolve_ratio_size("9:16")[0] == "576x1024"
    assert resolve_ratio_size("1:1", overrides={"1:1": "2048x2048"})[0] == "2048x2048"


def test_edit_flow(tmp_path):
    src = tmp_path / "input.png"
    src.write_bytes(PNG_BYTES)

    async def scenario():
        state = {"polls": 0}
        app = aiohttp.web.Application()

        async def create_edit(request):
            form = await request.post()
            items = []
            for key in form:
                value = form[key]
                items.append((key, getattr(value, "filename", value)))
            state["form_items"] = items
            state["task_types"] = [v for k, v in items if k == "task_types"]
            return aiohttp.web.json_response({"task_id": "t-edit"})

        async def task_status(request):
            state["polls"] += 1
            if state["polls"] < 2:
                return aiohttp.web.json_response({"status": "running"})
            origin = f"{request.scheme}://{request.host}"
            return aiohttp.web.json_response({
                "status": "success",
                "output": {"file_url": f"{origin}/file.png"},
            })

        async def serve_file(request):
            return aiohttp.web.Response(body=PNG_BYTES, content_type="image/png")

        app.router.add_post("/v1/async/images/edits", create_edit)
        app.router.add_get("/v1/task/{task_id}", task_status)
        app.router.add_get("/file.png", serve_file)
        origin, runner = await _start(app)
        backend = GiteeAIBackend(
            _settings(f"{origin}/v1"),
            policy=URLFetchPolicy(trusted_origins=frozenset({origin})),
        )
        try:
            results = await backend.edit(
                "restyle it", [Path(src)], extra={"task_types": ["style", "bogus"]},
            )
        finally:
            await backend.close()
            await runner.cleanup()
        assert results[0].data == PNG_BYTES
        fields = dict(state["form_items"])
        assert fields["prompt"] == "restyle it"
        assert fields["model"] == "Qwen-Image-Edit-2511"
        assert fields["num_inference_steps"] == "4"
        assert fields["image"] == "input.png"
        assert state["task_types"] == ["style"]

    asyncio.run(scenario())


def test_generate_flow():
    async def scenario():
        state = {}
        app = aiohttp.web.Application()

        async def create_gen(request):
            state["json"] = await request.json()
            origin = f"{request.scheme}://{request.host}"
            return aiohttp.web.json_response({"data": [{"url": f"{origin}/file.png"}]})

        async def task_status(request):
            origin = f"{request.scheme}://{request.host}"
            return aiohttp.web.json_response({
                "status": "success",
                "output": {"file_url": f"{origin}/file.png"},
            })

        async def serve_file(request):
            return aiohttp.web.Response(body=PNG_BYTES, content_type="image/png")

        app.router.add_post("/v1/images/generations", create_gen)
        app.router.add_get("/v1/task/{task_id}", task_status)
        app.router.add_get("/file.png", serve_file)
        origin, runner = await _start(app)
        backend = GiteeAIBackend(
            _settings(origin, model=""),
            policy=URLFetchPolicy(trusted_origins=frozenset({origin})),
        )
        try:
            results = await backend.generate(
                "a landscape", intent=OutputIntent(exact_size="1024x1024"),
            )
        finally:
            await backend.close()
            await runner.cleanup()
        assert results[0].data == PNG_BYTES
        assert state["json"]["model"] == "z-image-turbo"
        assert state["json"]["prompt"] == "a landscape"
        assert state["json"]["size"] == "1024x1024"
        assert state["json"]["num_inference_steps"] == 4

    asyncio.run(scenario())


def test_failed_task_status():
    async def scenario():
        app = aiohttp.web.Application()

        async def create_gen(request):
            await request.read()
            return aiohttp.web.json_response({"message": "boom failed"}, status=400)

        async def task_status(request):
            return aiohttp.web.json_response({"status": "failed", "message": "boom failed"})

        app.router.add_post("/v1/images/generations", create_gen)
        app.router.add_get("/v1/task/{task_id}", task_status)
        origin, runner = await _start(app)
        backend = GiteeAIBackend(_settings(origin))
        raised = ""
        try:
            await backend.generate("x")
        except RuntimeError as exc:
            raised = str(exc)
        finally:
            await backend.close()
            await runner.cleanup()
        assert "boom failed" in raised

    asyncio.run(scenario())


def test_generate_b64_flow():
    import base64

    async def scenario():
        app = aiohttp.web.Application()

        async def create_gen(request):
            await request.read()
            encoded = base64.b64encode(PNG_BYTES).decode()
            return aiohttp.web.json_response({"data": [{"b64_json": encoded}]})

        app.router.add_post("/v1/images/generations", create_gen)
        origin, runner = await _start(app)
        backend = GiteeAIBackend(_settings(origin, model="custom-model"))
        try:
            results = await backend.generate("a square")
        finally:
            await backend.close()
            await runner.cleanup()
        assert results[0].data == PNG_BYTES
        assert results[0].model == "custom-model"

    asyncio.run(scenario())

