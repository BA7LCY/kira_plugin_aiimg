"""OpenAICompatBackend 的本地 aiohttp 模拟服务测试。"""

import asyncio
import base64
import io

import aiohttp
import aiohttp.web
import pytest

from core.net import URLFetchPolicy, origin
from core.output_spec import OutputIntent
from core.providers.base import ProviderSettings
from core.providers.openai_compat import OpenAICompatBackend, _build_collage

def _png_bytes(width: int = 64, height: int = 64) -> bytes:
    """A real, non-placeholder PNG for the mock server to return."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (90, 120, 200)).save(buffer, format="PNG")
    return buffer.getvalue()


PNG_1PX = _png_bytes()
B64_1PX = base64.b64encode(PNG_1PX).decode()


def _settings(base_url: str, **kw) -> ProviderSettings:
    values = dict(
        id="mock",
        template_key="openai_images",
        base_url=base_url,
        api_keys=["sk-test"],
        model="z-image-turbo",
        max_retries=1,
    )
    values.update(kw)
    return ProviderSettings(**values)


class MockServer:
    def __init__(self):
        self.requests = []
        self.responses = {}
        self.generations_404 = False
        self.generations_error_status = 0
        self.generations_error_body = ""
        self.require_response_format = False
        self.include_internal_url = False
        self.async_task = False
        self.reject_multi_image = False
        self.async_mode_payloads = []
        self.task_polls = 0
        self.task_poll_states = ["running", "success"]
        self.task_poll_url = ""
        self.task_result_data_url = False
        self.app = aiohttp.web.Application()
        self.app.router.add_post("/v1/images/generations", self.handle_generations)
        self.app.router.add_post("/v1/images/edits", self.handle_edits)
        self.app.router.add_get("/api/image-tasks", self.handle_task_status)
        self.app.router.add_get("/files/out.png", self.handle_file)

    async def __aenter__(self):
        self.runner = aiohttp.web.AppRunner(self.app)
        await self.runner.setup()
        self.site = aiohttp.web.TCPSite(self.runner, "127.0.0.1", 0)
        await self.site.start()
        self.port = self.site._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self.root_url = f"http://127.0.0.1:{self.port}"
        return self

    async def __aexit__(self, *exc):
        await self.runner.cleanup()

    async def handle_generations(self, request: aiohttp.web.Request):
        payload = await request.json()
        self.requests.append(("generations", payload))
        if self.generations_404:
            return aiohttp.web.Response(status=404, text="endpoint missing")
        if self.generations_error_status:
            return aiohttp.web.Response(
                status=self.generations_error_status,
                text=self.generations_error_body,
            )
        if self.require_response_format and payload.get("response_format") != "b64_json":
            return aiohttp.web.json_response(
                {"error": {"code": "bad_request", "message": "bad_request"}}, status=400
            )
        if self.async_task:
            self.async_mode_payloads.append(bool(payload.get("async")))
            task_id = "api_gen_test_1"
            poll_url = self.task_poll_url or f"{self.root_url}/api/image-tasks?ids={task_id}"
            return aiohttp.web.json_response(
                {
                    "object": "image_task",
                    "id": task_id,
                    "task_id": task_id,
                    "status": "queued",
                    "poll_url": poll_url,
                },
                status=202,
            )
        item = {"b64_json": B64_1PX}
        if self.include_internal_url:
            item["url"] = "http://127.0.0.1:9/never-downloaded.png"
        return aiohttp.web.json_response({"data": [item]})

    async def handle_task_status(self, request: aiohttp.web.Request):
        index = min(self.task_polls, len(self.task_poll_states) - 1)
        state = self.task_poll_states[index]
        self.task_polls += 1
        item = {"id": "api_gen_test_1", "status": state, "terminal": state == "success"}
        if state == "success":
            if self.task_result_data_url:
                item["results"] = [
                    {"b64_json": f"data:image/png;base64,{B64_1PX}"}
                ]
            else:
                item["results"] = [{"url": f"{self.root_url}/files/out.png", "b64_json": ""}]
        return aiohttp.web.json_response({"items": [item]})

    async def handle_file(self, request: aiohttp.web.Request):
        return aiohttp.web.Response(body=PNG_1PX, content_type="image/png")

    async def handle_edits(self, request: aiohttp.web.Request):
        body = await request.read()
        ctype = request.headers.get("Content-Type", "")
        self.requests.append(("edits", {"body": body, "content_type": ctype}))
        if self.reject_multi_image and b'name="image[]"' in body:
            return aiohttp.web.json_response(
                {
                    "error": {
                        "message": "image file is required",
                        "type": "invalid_request_error",
                    }
                },
                status=400,
            )
        return aiohttp.web.json_response({"data": [{"b64_json": B64_1PX}]})


@pytest.fixture
def server():
    return MockServer()


async def _run(coro):
    return await asyncio.wait_for(coro, timeout=10)


def test_generate_b64_json(server):
    async def scenario():
        async with server:
            backend = OpenAICompatBackend(_settings(server.base_url))
            result = (await _run(backend.generate("一只猫")))[0]
            assert result.data == PNG_1PX
            assert result.mime == "image/png"
            assert result.model == "z-image-turbo"
            assert result.size == "1024x1024"
            method, payload = server.requests[0]
            assert method == "generations"
            assert payload["model"] == "z-image-turbo"
            assert payload["prompt"] == "一只猫"
            assert payload["size"] == "1024x1024"
            await backend.close()

    asyncio.run(scenario())


def test_generate_prefers_inline_bytes_over_internal_url(server):
    async def scenario():
        async with server:
            backend = OpenAICompatBackend(_settings(server.base_url))
            server.include_internal_url = True
            result = (await _run(backend.generate("一只猫")))[0]
            assert result.data == PNG_1PX
            await backend.close()

    asyncio.run(scenario())


def test_generate_retries_with_inline_format_on_bad_request(server):
    async def scenario():
        async with server:
            backend = OpenAICompatBackend(_settings(server.base_url))
            server.require_response_format = True
            result = (await _run(backend.generate("一只猫")))[0]
            assert result.data == PNG_1PX
            assert len(server.requests) == 2
            _, retry_payload = server.requests[1]
            assert retry_payload["response_format"] == "b64_json"
            await backend.close()

    asyncio.run(scenario())


def test_generate_size_hint(server):
    async def scenario():
        async with server:
            backend = OpenAICompatBackend(_settings(server.base_url))
            await _run(backend.generate("狗", size_hint="512x768"))
            _, payload = server.requests[0]
            assert payload["size"] == "512x768"
            await backend.close()

    asyncio.run(scenario())


def test_generate_404_cooldown(server):
    async def scenario():
        async with server:
            backend = OpenAICompatBackend(_settings(server.base_url))
            server.generations_404 = True
            with pytest.raises(RuntimeError) as e1:
                await _run(backend.generate("x"))
            assert "404" in str(e1.value)
            # 第二次调用触发冷却。
            with pytest.raises(RuntimeError) as e2:
                await _run(backend.generate("y"))
            assert "temporarily disabled" in str(e2.value)
            await backend.close()

    asyncio.run(scenario())


def test_error_text_mentioning_404_does_not_start_a_cooldown(server):
    """Only the real status code counts: a 404 inside the body is not a missing endpoint."""

    async def scenario():
        async with server:
            backend = OpenAICompatBackend(_settings(server.base_url))
            server.generations_error_status = 400
            server.generations_error_body = (
                '{"error":{"message":"request 4049bad: size not supported"}}'
            )
            with pytest.raises(RuntimeError) as e1:
                await _run(backend.generate("x"))
            assert "404" in str(e1.value)

            server.generations_error_status = 0
            await _run(backend.generate("y"))
            assert server.requests[-1][1]["prompt"] == "y"
            await backend.close()

    asyncio.run(scenario())


def test_edit_single_image_multipart(server):
    async def scenario():
        async with server:
            backend = OpenAICompatBackend(_settings(server.base_url))
            png_path = _write_temp(server)
            result = (await _run(backend.edit("改一下", [png_path])))[0]
            assert result.data == PNG_1PX
            method, entry = server.requests[0]
            assert method == "edits"
            assert "multipart/form-data" in entry["content_type"]
            body = entry["body"]
            assert b"z-image-turbo" in body
            assert b"model" in body
            assert "改一下".encode("utf-8") in body
            assert PNG_1PX in body
            await backend.close()

    asyncio.run(scenario())


def test_collage_keeps_reference_order_and_proportions_and_skips_invalid_image():
    from PIL import Image

    def png(mode, size, color):
        with Image.new(mode, size, color) as image, io.BytesIO() as output:
            image.save(output, format="PNG")
            return output.getvalue()

    first = png("RGBA", (64, 80), (230, 25, 65, 64))
    second = png("L", (72, 48), 106)
    jpeg = _build_collage([first, b"bad image", second])
    with Image.open(io.BytesIO(jpeg)) as image:
        assert image.format == "JPEG"
        assert image.size == (614 + 1152, 768)
        assert image.getpixel((300, 384)) == pytest.approx((230, 25, 65), abs=4)
        assert image.getpixel((1100, 384)) == pytest.approx((106, 106, 106), abs=4)


def test_collage_keeps_original_fallback_for_empty_single_or_invalid_inputs():
    invalid = b"first invalid image"
    assert _build_collage([]) == b""
    assert _build_collage([PNG_1PX]) is PNG_1PX
    assert _build_collage([invalid, b"second invalid image"]) is invalid


def test_edit_multiple_images_use_openai_array_field(server):
    """多图必须走 OpenAI 的 image[] 字段，否则网关当成没带图。"""

    async def scenario():
        async with server:
            backend = OpenAICompatBackend(_settings(server.base_url, model="gpt-image-1"))
            first = _write_temp(server)
            second = _write_temp(server)
            await _run(backend.edit("把两个人放到一起", [first, second]))
            method, entry = server.requests[0]
            assert method == "edits"
            body = entry["body"]
            assert body.count(b'name="image[]"') == 2
            assert body.replace(b'name="image[]"', b"").count(b'name="image"') == 0
            assert PNG_1PX in body
            await backend.close()

    asyncio.run(scenario())


def test_edit_falls_back_to_single_image_when_gateway_rejects_array(server):
    """只认单张 image 的网关，收到 image[] 会回「image file is required」。"""

    async def scenario():
        server.reject_multi_image = True
        async with server:
            backend = OpenAICompatBackend(_settings(server.base_url, model="gpt-image-1"))
            first = _write_temp(server)
            second = _write_temp(server)
            result = (await _run(backend.edit("把两个人放到一起", [first, second])))[0]
            assert result.data == PNG_1PX
            assert len(server.requests) == 2
            first_body = server.requests[0][1]["body"]
            second_body = server.requests[1][1]["body"]
            assert first_body.count(b'name="image[]"') == 2
            assert b'name="image[]"' not in second_body
            assert b'name="image"; filename=' in second_body
            assert b"image/jpeg" in second_body
            await backend.close()

    asyncio.run(scenario())


def _write_temp(server) -> "pathlib.Path":
    import pathlib
    import tempfile

    path = pathlib.Path(tempfile.mkdtemp()) / "input.png"
    path.write_bytes(PNG_1PX)
    return path


def test_edit_not_supported(server):
    async def scenario():
        async with server:
            backend = OpenAICompatBackend(_settings(server.base_url, supports_edit=False))
            png_path = _write_temp(server)
            with pytest.raises(RuntimeError) as exc:
                await _run(backend.edit("x", [png_path]))
            assert "does not support edit" in str(exc.value)
            await backend.close()

    asyncio.run(scenario())


def test_generate_no_model(server):
    async def scenario():
        async with server:
            backend = OpenAICompatBackend(_settings(server.base_url, model=""))
            with pytest.raises(RuntimeError) as exc:
                await _run(backend.generate("x"))
            assert "no model" in str(exc.value)
            await backend.close()

    asyncio.run(scenario())


def test_no_api_key_raises(server):
    async def scenario():
        async with server:
            backend = OpenAICompatBackend(_settings(server.base_url, api_keys=[]))
            with pytest.raises(RuntimeError) as exc:
                await _run(backend.generate("x"))
            assert "no API key" in str(exc.value)
            await backend.close()

    asyncio.run(scenario())


def test_url_download_uses_trusted_origins(server):
    async def scenario():
        async with server:
            backend = OpenAICompatBackend(
                _settings(server.base_url),
                policy=URLFetchPolicy(trusted_origins={origin(server.base_url)}),
            )
            result = (await _run(backend.generate("url")))[0]
            assert result.data == PNG_1PX
            await backend.close()

    asyncio.run(scenario())


def test_generate_polls_async_task_to_completion(server):
    async def scenario():
        async with server:
            backend = OpenAICompatBackend(
                _settings(server.base_url, async_mode="on"),
                policy=URLFetchPolicy(trusted_origins={origin(server.base_url)}),
            )
            backend.extra_body = {"poll_interval": 1}
            server.async_task = True
            result = (await _run(backend.generate("异步出图")))[0]
            assert result.data == PNG_1PX
            assert server.async_mode_payloads == [True]
            assert server.task_polls == 2
            await backend.close()

    asyncio.run(scenario())


def test_generate_auto_mode_detects_task_response(server):
    async def scenario():
        async with server:
            backend = OpenAICompatBackend(
                _settings(server.base_url),
                policy=URLFetchPolicy(trusted_origins={origin(server.base_url)}),
            )
            backend.extra_body = {"poll_interval": 1}
            server.async_task = True
            result = (await _run(backend.generate("自动探测")))[0]
            assert result.data == PNG_1PX
            assert server.async_mode_payloads == [False]
            await backend.close()

    asyncio.run(scenario())


def test_async_result_with_a_data_url_payload_is_decoded(server):
    async def scenario():
        async with server:
            backend = OpenAICompatBackend(
                _settings(server.base_url, async_mode="on"),
                policy=URLFetchPolicy(trusted_origins={origin(server.base_url)}),
            )
            backend.extra_body = {"poll_interval": 1}
            server.async_task = True
            server.task_result_data_url = True
            result = (await _run(backend.generate("异步出图自带 data URL")))[0]
            assert result.data == PNG_1PX
            assert result.mime == "image/png"
            await backend.close()

    asyncio.run(scenario())


def test_async_poll_url_outside_the_policy_is_refused(server):
    async def scenario():
        async with server:
            backend = OpenAICompatBackend(
                _settings(server.base_url, async_mode="on"),
                policy=URLFetchPolicy(trusted_origins={origin(server.base_url)}),
            )
            backend.extra_body = {"poll_interval": 1}
            server.async_task = True
            server.task_poll_url = "http://127.0.0.1:9/api/image-tasks?ids=steal"
            with pytest.raises(Exception) as caught:
                await _run(backend.generate("把轮询地址换到内网"))
            message = str(caught.value)
            assert "不允许" in message or "内网" in message, message
            assert server.task_polls == 0
            await backend.close()

    asyncio.run(scenario())


def _plain_backend(**kw) -> OpenAICompatBackend:
    return OpenAICompatBackend(_settings("http://127.0.0.1:9/v1", **kw))


def test_ratio_and_resolution_become_size_without_allowed_sizes():
    backend = _plain_backend()
    resolved = backend.resolve_output_intent(OutputIntent(aspect_ratio="16:9", resolution="4K"))
    assert resolved == {"size": "3840x2160"}


def test_ratio_alone_uses_1k_tier_without_allowed_sizes():
    backend = _plain_backend()
    resolved = backend.resolve_output_intent(OutputIntent(aspect_ratio="16:9"))
    assert resolved == {"size": "1280x720"}


def test_resolution_hint_is_converted_instead_of_sent_raw():
    backend = _plain_backend()
    final_size, _, _ = backend._resolve_size(None, "4k", size_hint="4K")
    assert final_size == "4096x4096"


def test_allowed_sizes_still_win_over_ratio_table():
    backend = _plain_backend(allowed_sizes=["1920x1080"])
    resolved = backend.resolve_output_intent(OutputIntent(aspect_ratio="16:9", resolution="4K"))
    assert resolved == {"size": "1920x1080"}
