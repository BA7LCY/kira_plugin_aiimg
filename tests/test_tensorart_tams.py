"""TAMS 离线契约测试：请求体、显式工作流与安全任务传输。

有意分别测试文档中的协议变体；这些测试不表示任何一个变体，
模型 ID 或工作流已经过真实服务验证。
"""

import asyncio
import copy
import io
import json
import time
import traceback
from collections import deque
from pathlib import Path
from unittest.mock import AsyncMock

import aiohttp
import pytest

from core.output_spec import OutputIntent
from core.providers import tensorart_tams as tams_module
from core.providers.base import FormatMismatchError, ProviderSettings, StopProviderChain
from core.providers.tensorart_tams import TensorArtTAMSBackend, _prompt_with_lora_trigger


IMAGE_MODEL = "664602165660323756"
VIDEO_MODEL = "834845675863700019"
LORA_MODEL = "648628718430054626"
TEMPLATE_ID = "676018193025756628"
JOB_ID = "123456789"
API_KEY = "test-tams-key-a"
IMAGE_URL = "https://cdn.example.test/result.png?signature=opaque"
VIDEO_URL = "https://cdn.example.test/result.mp4?signature=opaque"


@pytest.fixture(autouse=True)
def _forbid_live_network(monkeypatch):
    for name in ("current_session", "ensure_url_allowed", "ensure_peer_allowed"):
        monkeypatch.setattr(
            tams_module,
            name,
            AsyncMock(side_effect=AssertionError(f"TAMS tests must not use live {name}")),
        )


@pytest.fixture
def png_bytes():
    from PIL import Image

    stream = io.BytesIO()
    Image.new("RGB", (2, 3), (12, 34, 56)).save(stream, format="PNG")
    return stream.getvalue()


@pytest.fixture
def backend_factory():
    def make(tams=None, **settings):
        config = {
            "seed": 0,
            "image": {"width": 1024, "height": 1024},
            "video_model": VIDEO_MODEL,
            "video": {"width": 480, "height": 832, "fps": 16, "totalFrames": 49},
            "video_frame_step": 16,
        }
        config.update(copy.deepcopy(tams or {}))
        values = {
            "id": "tams-test",
            "template_key": "tensorart_tams",
            "base_url": "https://tams.example.test",
            "api_keys": [API_KEY, "test-tams-key-b"],
            "model": IMAGE_MODEL,
            "timeout": 30,
            "request_timeout": 5,
            "poll_interval": 1,
            "max_retries": 2,
            "tams": config,
        }
        values.update(settings)
        backend = TensorArtTAMSBackend(ProviderSettings(**values))
        backend.request_interval = 0
        backend.poll_interval = 0
        return backend

    return make


@pytest.mark.asyncio
async def test_recover_video_only_reads_the_existing_successful_job(backend_factory):
    backend = backend_factory()
    backend._api_json = AsyncMock(return_value={"job": {
        "id": JOB_ID, "status": "SUCCESS", "credits": 59.4,
        "successInfo": {"images": [{"url": VIDEO_URL}]},
    }})
    backend._cleanup_remote = AsyncMock()
    backend._usage_completed = AsyncMock()
    backend._run = AsyncMock(side_effect=AssertionError("Recovery must never generate"))
    result = await backend.recover_video(JOB_ID)
    assert result.url == VIDEO_URL
    assert result.model == ""
    call = backend._api_json.await_args
    assert call.args[:3] == ("GET", "/jobs/" + JOB_ID, API_KEY)
    assert len(call.args) == 4 and call.kwargs == {}
    backend._api_json.assert_awaited_once()
    backend._cleanup_remote.assert_not_awaited()
    backend._usage_completed.assert_not_awaited()
    backend._run.assert_not_awaited()
    assert not backend._operations
    await backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("job_id", ["", "../123", "1?key=private", "1" * 33, True, 123])
async def test_recover_video_refuses_invalid_ids_without_network(backend_factory, job_id):
    backend = backend_factory()
    backend._api_json = AsyncMock()
    with pytest.raises(ValueError):
        await backend.recover_video(job_id)
    backend._api_json.assert_not_awaited()
    await backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("job", [
    {"id": "different", "status": "SUCCESS"},
    {"id": JOB_ID, "status": "RUNNING"},
    {"id": JOB_ID, "status": "FAILED"},
    {"id": JOB_ID, "status": "SUCCESS", "successInfo": {"images": [{"url": IMAGE_URL}]}},
    {"id": JOB_ID, "status": "SUCCESS", "successInfo": {"videos": [
        {"url": VIDEO_URL}, {"url": "https://cdn.example.test/other.mp4"},
    ]}},
])
async def test_recover_video_never_recreates_or_cancels_unusable_jobs(backend_factory, job):
    backend = backend_factory()
    backend._api_json = AsyncMock(return_value={"job": job})
    backend._cleanup_remote = AsyncMock()
    with pytest.raises(StopProviderChain):
        await backend.recover_video(JOB_ID)
    backend._api_json.assert_awaited_once()
    assert backend._api_json.await_args.args[0] == "GET"
    backend._cleanup_remote.assert_not_awaited()
    await backend.close()


@pytest.mark.asyncio
async def test_closing_backend_cancels_recovery_without_cancelling_upstream(backend_factory):
    backend = backend_factory()
    entered = asyncio.Event()

    async def lookup(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    backend._api_json = lookup
    backend._cleanup_remote = AsyncMock()
    operation = asyncio.create_task(backend.recover_video(JOB_ID))
    await entered.wait()
    await backend.close()
    with pytest.raises(asyncio.CancelledError):
        await operation
    backend._cleanup_remote.assert_not_awaited()
    assert not backend._operations


def test_redact_finds_template_field_values_and_nested_key_lists(backend_factory):
    secrets = ["workflow-private-key-00001", "nested-private-token-00002", "list-private-key-00003", "object-private-key-00004"]
    backend = backend_factory({
        "image_workflow": {"fields": {"fieldAttrs": [
            {"nodeId": "1", "fieldName": "modelAccessKey", "fieldValue": secrets[0]},
            {"nodeId": "2", "fieldName": "lora_access_key", "fieldValue": secrets[1]},
        ]}},
        "future_options": {"api_keys": [secrets[2], {"value": secrets[3]}]},
    })

    redacted = backend._redact(" ".join(secrets) + " " + IMAGE_URL)

    assert redacted == "[redacted] [redacted] [redacted] [redacted] https://cdn.example.test/result.png?…"
    assert all(secret not in redacted for secret in secrets)


class _Response:
    def __init__(self, status=200, body=b"", *, headers=None):
        self.status = status
        self.body = body
        self.headers = headers or {}
        self.content = self

    @classmethod
    def json(cls, body, status=200):
        return cls(status, json.dumps(body).encode("utf-8"))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def iter_chunked(self, size):
        for offset in range(0, len(self.body), size):
            yield self.body[offset:offset + size]


class _Session:
    """A finite request script; an unexpected request fails instead of networking."""

    def __init__(self, *responses):
        self.responses = deque(responses)
        self.requests = []

    def request(self, method, url, **kwargs):
        self.requests.append((method, url, copy.deepcopy(kwargs)))
        assert self.responses, "Unexpected additional TAMS HTTP request"
        response = self.responses.popleft()
        if isinstance(response, BaseException):
            raise response
        return response


def _install_session(monkeypatch, *responses):
    session = _Session(*responses)
    monkeypatch.setattr(tams_module, "current_session", AsyncMock(return_value=session))
    # 分别观察 DNS 与对端检查，不通过真实网络执行。
    url_check = AsyncMock()
    peer_check = AsyncMock()
    monkeypatch.setattr(tams_module, "ensure_url_allowed", url_check)
    monkeypatch.setattr(tams_module, "ensure_peer_allowed", peer_check)
    return session, url_check, peer_check


def _success(kind="image", **job_fields):
    info = {"videos" if kind == "video" else "images": [{"url": VIDEO_URL if kind == "video" else IMAGE_URL}]}
    return {"job": {"id": JOB_ID, "status": "SUCCESS", "successInfo": info, **job_fields}}


def _bindings(*sources):
    targets = {
        "prompt": ("1", "text"),
        "image:0": ("2", "image"),
        "image:1": ("3", "image"),
        "width": ("4", "width"),
        "height": ("4", "height"),
        "n": ("4", "batch_size"),
        "seed": ("5", "seed"),
        "model": ("6", "ckpt_name"),
        "seconds": ("10", "duration"),
        "last_frame": ("11", "image"),
        "reference_video": ("12", "reference"),
    }
    return [{"source": source, "nodeId": targets[source][0], "fieldName": targets[source][1]} for source in sources]


def _raw_workflow(*sources, check=False):
    # 节点夹具只测试对象与边的保留，不代表远端图可运行。
    return {
        "params": {
            "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "old prompt", "clip": ["6", 1]}},
            "2": {"classType": "LoadImage", "inputs": {"image": "old-first"}},
            "3": {"classType": "LoadImage", "inputs": {"image": "old-second"}},
            "4": {"classType": "EmptyLatentImage", "inputs": {"width": 640, "height": 360, "batch_size": 1}},
            "5": {"classType": "KSampler", "inputs": {"seed": 0, "model": ["6", 0], "positive": ["1", 0]}},
            "6": {"classType": "CheckpointLoaderSimple", "inputs": {"ckpt_name": IMAGE_MODEL}},
        },
        "bindings": _bindings(*sources),
        "check": check,
    }


def _template_workflow(*sources, check=False):
    return {"templateId": TEMPLATE_ID, "bindings": _bindings(*sources), "check": check}


def _template_fields(bindings):
    attrs = [{"nodeId": b["nodeId"], "fieldName": b["fieldName"], "fieldValue": None} for b in bindings]
    attrs.append({"nodeId": "99", "fieldName": "options", "fieldValue": {"keep": True}})
    attrs.append({"nodeId": "88", "fieldName": "defaults", "fieldValue": {"sampler": "euler", "nested": [1, True]}})
    return {"fieldAttrs": attrs}


def _install_jobs(monkeypatch, backend, png_bytes, *, kind="image", created=None, polled=None, fields=None, valid=True):
    calls = []
    statuses = deque(polled or [_success(kind)])

    async def api(method, route, key, deadline, body=None):
        calls.append((method, route, key, copy.deepcopy(body)))
        if method == "GET" and route == "/workflows/" + TEMPLATE_ID:
            return {"templateId": TEMPLATE_ID, "fields": copy.deepcopy(fields)}
        if method == "POST" and route in {"/jobs/workflow/params/check", "/workflows/template/check"}:
            return {"valid": valid, "credits": 1.25}
        if method == "POST" and route in {"/jobs", "/jobs/workflow", "/jobs/workflow/template"}:
            return copy.deepcopy(created if created is not None else _success(kind))
        if method == "GET" and route == "/jobs/" + JOB_ID:
            assert statuses, "Unexpected additional TAMS poll"
            return copy.deepcopy(statuses.popleft())
        if method == "DELETE" and route == "/jobs/" + JOB_ID:
            return {"jobId": JOB_ID}
        raise AssertionError(f"Unexpected TAMS API call: {method} {route}")

    upload = AsyncMock(side_effect=["resource-first", "resource-second", "resource-last"])
    transfer = AsyncMock(return_value=png_bytes)
    monkeypatch.setattr(backend, "_api_json", api)
    monkeypatch.setattr(backend, "_upload_image", upload)
    monkeypatch.setattr(backend, "_transfer", transfer)
    return calls, upload, transfer


def test_image_payload_uses_formal_lora_list_and_preserves_config(backend_factory):
    config = {"image": {"width": 1024, "height": 768, "steps": "20", "clipSkip": 0,
                        "lora": {"items": [{"loraModel": LORA_MODEL, "weight": 1.1, "blockWeight": "1:lbw=1,0"},
                                           {"loraModel": "648628718430054627", "weight": -0.4}]}}}
    original = copy.deepcopy(config)
    backend = backend_factory(config)
    before = copy.deepcopy(backend.tams)
    body = backend.build_image_payload("two people", image_ids=["resource-first"], extra={"n": 2})
    initialize, diffusion = body["stages"]
    assert initialize == {"type": "INPUT_INITIALIZE", "inputInitialize": {"seed": 0, "count": 2, "imageResourceId": "resource-first"}}
    assert diffusion["type"] == "DIFFUSION"
    assert diffusion["diffusion"]["sdModel"] == IMAGE_MODEL
    assert diffusion["diffusion"]["prompts"] == [{"text": "two people"}]
    assert diffusion["diffusion"]["steps"] == 20
    assert diffusion["diffusion"]["lora"] == original["image"]["lora"]
    assert config == original and backend.tams == before
    assert isinstance(body["requestId"], str) and body["requestId"]
    assert backend.build_image_payload("next")["requestId"] != body["requestId"]


@pytest.mark.parametrize("trigger,prompt,has_lora,expected", [
    ("<qwen-style>", "draw a cat", True, "draw a cat <qwen-style>"),
    ("<qwen-style>", "draw a cat <qwen-style>", True, "draw a cat <qwen-style>"),
    ("", "draw a cat", True, "draw a cat"),
    ("<k2-style>", "draw a cat", False, "draw a cat"),
])
def test_lora_trigger_appends_only_for_effective_lora_without_duplicate(trigger, prompt, has_lora, expected):
    tams = {"image": {"lora": {"items": [{"loraModel": LORA_MODEL, "weight": 0.8}]}}} if has_lora else {"image": {"lora": {"items": []}}}
    assert _prompt_with_lora_trigger(prompt, trigger, tams) == expected


@pytest.mark.asyncio
async def test_model_row_trigger_reaches_actual_tams_image_request(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory()
    calls, _, _ = _install_jobs(monkeypatch, backend, png_bytes)
    model_options = {
        "preset_id": "row-qwen", "name": "Qwen image", "template_key": "tensorart_tams",
        "model": IMAGE_MODEL, "default_size": "",
        "features": ["generate_image", "edit_image", "generate_selfie", "generate_image_batch"],
        "video_modes": ["text", "image", "keyframe", "reference"],
        "parameters": {"tams": {"image": {"sdModel": IMAGE_MODEL, "lora": {
            "items": [{"loraModel": LORA_MODEL, "weight": 0.8}],
        }}}},
        "lora_trigger_word": "<qwen-style>",
    }
    await backend.generate("draw a cat", model_options=model_options)
    payload = next(call[3] for call in calls if call[0] == "POST" and call[1] == "/jobs")
    diffusion = payload["stages"][1]["diffusion"]
    assert diffusion["prompts"] == [{"text": "draw a cat <qwen-style>"}]
    assert diffusion["lora"]["items"][0]["loraModel"] == LORA_MODEL


@pytest.mark.asyncio
async def test_tams_fallback_rows_do_not_leak_lora_trigger_words(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory()
    calls, _, _ = _install_jobs(monkeypatch, backend, png_bytes)
    common = {
        "template_key": "tensorart_tams", "default_size": "",
        "features": ["generate_image"], "video_modes": ["text", "image", "keyframe", "reference"],
    }
    qwen = {
        **common, "preset_id": "row-qwen", "name": "Qwen", "model": IMAGE_MODEL,
        "parameters": {"tams": {"image": {"sdModel": IMAGE_MODEL, "lora": {
            "items": [{"loraModel": LORA_MODEL, "weight": 0.8}],
        }}}},
        "lora_trigger_word": "<qwen-style>",
    }
    moss = {
        **common, "preset_id": "row-moss", "name": "MOSS", "model": "777777777777777777",
        "parameters": {"tams": {"image": {"sdModel": "777777777777777777", "lora": {"items": []}}}},
        "lora_trigger_word": "<moss-style>",
    }
    await backend.generate("draw a cat", model_options=qwen)
    await backend.generate("draw a cat", model_options=moss)
    payloads = [call[3] for call in calls if call[0] == "POST" and call[1] == "/jobs"]
    assert [body["stages"][1]["diffusion"]["prompts"] for body in payloads] == [
        [{"text": "draw a cat <qwen-style>"}], [{"text": "draw a cat"}],
    ]


@pytest.mark.asyncio
async def test_model_row_trigger_is_not_added_to_actual_tams_video_request(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory()
    calls, _, transfer = _install_jobs(monkeypatch, backend, png_bytes, kind="video")
    model_options = {
        "preset_id": "row-video", "name": "Video", "template_key": "tensorart_tams",
        "model": VIDEO_MODEL, "default_size": "", "features": ["generate_video"],
        "video_modes": ["text"],
        "parameters": {"tams": {"image": {"lora": {"items": [
            {"loraModel": LORA_MODEL, "weight": 0.8},
        ]}}, "video": {"sdModel": VIDEO_MODEL, "width": 480, "height": 832, "fps": 16, "totalFrames": 49}}},
        "lora_trigger_word": "<must-not-appear>",
    }
    await backend.generate_video("make a video", model_options=model_options)
    payload = next(call[3] for call in calls if call[0] == "POST" and call[1] == "/jobs")
    prompts = payload["stages"][1]["video_diffusion"]["prompts"]
    assert prompts == [{"text": "make a video"}]


def test_image_defaults_include_the_parameters_required_by_tams_v1(backend_factory):
    diffusion = backend_factory().build_image_payload("x")["stages"][1]["diffusion"]
    assert diffusion["negativePrompts"] == []
    assert diffusion["sdVae"] == "Automatic"
    assert diffusion["sampler"] == "DPM++ 2M Karras"
    assert diffusion["steps"] == 20
    assert diffusion["cfgScale"] == 7
    assert "clipSkip" not in diffusion


@pytest.mark.parametrize("steps, cfg_scale", [(1, 2.5), (60, 30)])
def test_explicit_sampling_controls_are_preserved(backend_factory, steps, cfg_scale):
    diffusion = backend_factory({"image": {"steps": steps, "cfgScale": cfg_scale}}).build_image_payload("x")["stages"][1]["diffusion"]
    assert diffusion["steps"] == steps
    assert diffusion["cfgScale"] == cfg_scale


@pytest.mark.parametrize("sampler", ["Euler", "DPM++ 2M Karras"])
def test_an_explicit_image_sampler_is_preserved(backend_factory, sampler):
    backend = backend_factory({"image": {"sampler": sampler}})
    assert backend.build_image_payload("x")["stages"][1]["diffusion"]["sampler"] == sampler


@pytest.mark.parametrize("vae", ["Automatic", "123456789"])
def test_an_explicit_image_vae_is_preserved(backend_factory, vae):
    backend = backend_factory({"image": {"sdVae": vae}})
    assert backend.build_image_payload("x")["stages"][1]["diffusion"]["sdVae"] == vae


@pytest.mark.parametrize("clip_skip", [-(2**31), -1, 0, 2**31 - 1])
def test_optional_diffusion_fields_accept_the_documented_boundaries(backend_factory, clip_skip):
    backend = backend_factory({"image": {"steps": 60, "cfgScale": 30, "clipSkip": clip_skip}})
    diffusion = backend.build_image_payload("x")["stages"][1]["diffusion"]
    assert diffusion["steps"] == 60
    assert diffusion["cfgScale"] == 30
    assert diffusion["clipSkip"] == clip_skip


@pytest.mark.parametrize("field, value", [
    ("steps", 0), ("steps", 61),
    ("clipSkip", -(2**31) - 1), ("clipSkip", 2**31),
    ("cfgScale", True), ("cfgScale", "7"),
    ("cfgScale", float("nan")), ("cfgScale", float("inf")), ("cfgScale", 31),
])
def test_optional_diffusion_fields_reject_invalid_values_before_creating(backend_factory, field, value):
    backend = backend_factory({"image": {field: value}})
    with pytest.raises(ValueError, match=field):
        backend.build_image_payload("x")


@pytest.mark.parametrize("weight", [True, "1.1", float("nan"), float("inf")])
def test_lora_requires_finite_numeric_weights(backend_factory, weight):
    backend = backend_factory({"image": {"lora": {"items": [{"loraModel": LORA_MODEL, "weight": weight}]}}})
    with pytest.raises(ValueError, match="weight"):
        backend.build_image_payload("x")


@pytest.mark.parametrize("model", ["0", "not-a-model", str(2**64), True])
def test_model_ids_are_uint64_strings(backend_factory, model):
    with pytest.raises(ValueError):
        backend_factory(model=model).build_image_payload("x")


@pytest.mark.parametrize("count", [0, 5, True, 1.5])
def test_ordinary_image_count_is_bounded(backend_factory, count):
    with pytest.raises(ValueError):
        backend_factory().build_image_payload("x", extra={"n": count})


@pytest.mark.parametrize("size", ["480x832", "640x360", "2048x2048"])
def test_ordinary_image_dimensions_do_not_accept_workflow_video_sizes(backend_factory, size):
    with pytest.raises(FormatMismatchError):
        backend_factory().build_image_payload("x", intent=OutputIntent(exact_size=size))


@pytest.mark.parametrize("option", ["quality", "complexity", "background", "moderation", "output_compression"])
def test_openai_only_image_options_are_not_silently_dropped(backend_factory, option):
    with pytest.raises(FormatMismatchError):
        backend_factory().build_image_payload("x", extra={option: "explicit"})


@pytest.mark.parametrize("dialect,key,lora_key,generation", [
    ("camel", "videoDiffusion", "loraModel", "TEXT_TO_VIDEO"),
    ("workspace", "video_diffusion", "lora_model", "STABLE"),
])
def test_video_document_dialects_are_explicit(backend_factory, dialect, key, lora_key, generation):
    backend = backend_factory({"video_dialect": dialect,
                               "video": {"width": 480, "height": 832, "fps": 16, "totalFrames": 49,
                                         "lora": {"items": [{"loraModel": LORA_MODEL, "weight": 1.0}]}}})
    before = copy.deepcopy(backend.tams)
    body = backend.build_video_payload("a cheerful girl", mode="text")
    stage = body["stages"][1]
    assert set(stage) == {"type", key} and stage["type"] == "VIDEO_DIFFUSION"
    assert stage[key]["sdModel"] == VIDEO_MODEL
    assert stage[key]["generationMode"] == generation
    assert stage[key]["lora"]["items"] == [{lora_key: LORA_MODEL, "weight": 1.0}]
    assert {name: stage[key][name] for name in ("width", "height", "fps", "totalFrames")} == {
        "width": 480, "height": 832, "fps": 16, "totalFrames": 49,
    }
    assert backend.tams == before


@pytest.mark.parametrize("dialect,mode", [("camel", "STABLE"), ("workspace", "TEXT_TO_VIDEO")])
def test_generation_mode_is_not_guessed_across_document_dialects(backend_factory, dialect, mode):
    backend = backend_factory({"video_dialect": dialect,
                               "video": {"width": 480, "height": 832, "fps": 16, "totalFrames": 49, "generationMode": mode}})
    with pytest.raises(ValueError, match="generationMode"):
        backend.build_video_payload("x")


def test_video_default_dialect_is_workspace(backend_factory):
    body = backend_factory().build_video_payload("a cheerful girl", mode="text")
    stage = body["stages"][1]
    assert stage["type"] == "VIDEO_DIFFUSION"
    assert set(stage) == {"type", "video_diffusion"}
    assert stage["video_diffusion"]["generationMode"] == "STABLE"


def test_video_first_last_frames_and_existing_reference_id(backend_factory):
    body = backend_factory({"video_dialect": "camel"}).build_video_payload("cat", image_ids=["first"], last_frame_id="last", extra={"reference_video": "existing-video-id"})
    initialize = body["stages"][0]["inputInitialize"]
    video = body["stages"][1]["videoDiffusion"]
    assert "imageResourceId" not in initialize
    assert video["generationMode"] == "IMAGE_TO_VIDEO"
    assert video["inp"] == {"args": [{"startImageResourceId": "first", "endImageResourceId": "last"}]}
    assert video["controlnet"] == {"args": [{"inputVideoResourceId": "existing-video-id", "preprocessor": "depth"}]}
    first_only = backend_factory().build_video_payload("cat", image_ids=["first"])
    assert first_only["stages"][0]["inputInitialize"]["imageResourceId"] == "first"


@pytest.mark.parametrize("reference", ["https://example.test/video.mp4", "D:/movie.mp4", "../movie.mp4", "video id"])
def test_video_reference_must_be_existing_resource_id(backend_factory, reference):
    with pytest.raises(ValueError, match="资源 ID"):
        backend_factory().build_video_payload("x", extra={"reference_video": reference})


@pytest.mark.parametrize("kwargs", [
    {"last_frame_id": "last"},
    {"image_ids": ["first", "second"]},
    {"mode": "text", "image_ids": ["first"]},
    {"mode": "text", "extra": {"reference_video": "existing-id"}},
])
def test_video_input_conflicts_are_rejected(backend_factory, kwargs):
    with pytest.raises(ValueError):
        backend_factory().build_video_payload("x", **kwargs)


def test_video_model_dimensions_frames_and_ratio_are_independent_of_image_defaults(backend_factory):
    backend = backend_factory({"video_dialect": "camel", "video_sizes": {"16:9": [832, 480]}})
    video = backend.build_video_payload("x", seconds="4", extra={"aspect_ratio": "16:9"})["stages"][1]["videoDiffusion"]
    assert (video["width"], video["height"], video["fps"], video["totalFrames"]) == (832, 480, 16, 65)
    assert video["sdModel"] != backend.settings.model
    with pytest.raises(FormatMismatchError):
        backend.build_video_payload("x", extra={"aspect_ratio": "1:1"})


@pytest.mark.parametrize("frames", [0, 32, 257])
def test_video_frames_obey_configured_step_and_public_cap(backend_factory, frames):
    backend = backend_factory({"video": {"width": 480, "height": 832, "fps": 16, "totalFrames": frames}})
    with pytest.raises(ValueError):
        backend.build_video_payload("x")


@pytest.mark.asyncio
async def test_raw_workflow_preserves_graph_and_binds_both_images(monkeypatch, backend_factory, png_bytes):
    config = _raw_workflow("prompt", "image:0", "image:1", check=True)
    original = copy.deepcopy(config)
    backend = backend_factory({"image_workflow": config})
    calls, upload, transfer = _install_jobs(monkeypatch, backend, png_bytes)
    result = await backend.edit("two people", [Path("first.png"), Path("second.png")])
    assert [(c[0], c[1]) for c in calls] == [("POST", "/jobs/workflow/params/check"), ("POST", "/jobs/workflow")]
    body = calls[-1][3]
    assert isinstance(body["params"], dict) and "workflow" not in body and "stages" not in body
    assert body["params"]["1"]["classType"] == "CLIPTextEncode" and "class_type" not in body["params"]["1"]
    assert body["params"]["1"]["inputs"] == {"text": "two people", "clip": ["6", 1]}
    assert body["params"]["2"]["inputs"]["image"] == "resource-first"
    assert body["params"]["3"]["inputs"]["image"] == "resource-second"
    assert calls[0][3] == {"params": body["params"]}
    assert upload.await_count == 2 and transfer.await_count == 1 and result[0].data == png_bytes
    assert config == original and backend.tams["image_workflow"] == original


@pytest.mark.asyncio
async def test_template_preserves_defaults_and_json_values_with_explicit_images(monkeypatch, backend_factory, png_bytes):
    config = _template_workflow("prompt", "image:0", "image:1", check=True)
    override = {"list": [1, "two"], "enabled": False}
    config["fields"] = {"fieldAttrs": [{"nodeId": "99", "fieldName": "options", "fieldValue": override}]}
    fields = _template_fields(config["bindings"])
    original = copy.deepcopy(fields)
    backend = backend_factory({"image_workflow": config})
    calls, upload, _ = _install_jobs(monkeypatch, backend, png_bytes, fields=fields)
    await backend.edit("two people", [Path("first.png"), Path("second.png")])
    assert [(c[0], c[1]) for c in calls] == [
        ("GET", "/workflows/" + TEMPLATE_ID), ("POST", "/workflows/template/check"), ("POST", "/jobs/workflow/template"),
    ]
    body = calls[-1][3]
    assert body["templateId"] == TEMPLATE_ID and "params" not in body
    attrs = {(a["nodeId"], a["fieldName"]): a["fieldValue"] for a in body["fields"]["fieldAttrs"]}
    assert attrs == {
        ("1", "text"): "two people", ("2", "image"): "resource-first", ("3", "image"): "resource-second",
        ("99", "options"): override, ("88", "defaults"): {"sampler": "euler", "nested": [1, True]},
    }
    assert calls[1][3] == {"templateId": TEMPLATE_ID, "fields": body["fields"]}
    assert fields == original and upload.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["raw", "template"])
async def test_failed_workflow_preflight_never_creates_job(monkeypatch, backend_factory, png_bytes, kind):
    config = _raw_workflow("prompt", check=True) if kind == "raw" else _template_workflow("prompt", check=True)
    backend = backend_factory({"image_workflow": config})
    calls, _, _ = _install_jobs(monkeypatch, backend, png_bytes, fields=_template_fields(config["bindings"]), valid=False)
    with pytest.raises(ValueError, match="预检"):
        await backend.generate("x")
    assert not any(method == "POST" and route in {"/jobs/workflow", "/jobs/workflow/template"} for method, route, _, _ in calls)


@pytest.mark.asyncio
async def test_template_unknown_and_unfilled_fields_never_create_job(monkeypatch, backend_factory, png_bytes):
    for unknown in (False, True):
        config = _template_workflow("prompt")
        fields = _template_fields(config["bindings"])
        if unknown:
            config["fields"] = {"fieldAttrs": [{"nodeId": "missing", "fieldName": "image", "fieldValue": "id"}]}
        else:
            fields["fieldAttrs"].append({"nodeId": "25", "fieldName": "image", "fieldValue": None})
        backend = backend_factory({"image_workflow": config})
        calls, _, _ = _install_jobs(monkeypatch, backend, png_bytes, fields=fields)
        with pytest.raises(ValueError):
            await backend.generate("x")
        assert all(method == "GET" for method, _, _, _ in calls)


@pytest.mark.asyncio
async def test_missing_multi_image_binding_is_rejected_before_upload(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory({"image_workflow": _raw_workflow("prompt", "image:0")})
    calls, upload, _ = _install_jobs(monkeypatch, backend, png_bytes)
    with pytest.raises(ValueError, match="绑定"):
        await backend.edit("two people", [Path("first.png"), Path("second.png")])
    assert calls == [] and upload.await_count == 0


@pytest.mark.parametrize("mutation", ["duplicate", "missing-node", "unknown-source", "both-types", "string-params"])
def test_invalid_workflow_mapping_or_string_graph_is_rejected(backend_factory, mutation):
    config = _raw_workflow("prompt")
    if mutation == "duplicate":
        config["bindings"].append(copy.deepcopy(config["bindings"][0]))
    elif mutation == "missing-node":
        config["bindings"][0]["nodeId"] = "missing"
    elif mutation == "unknown-source":
        config["bindings"][0]["source"] = "images"
    elif mutation == "both-types":
        config["templateId"] = TEMPLATE_ID
    else:
        config["params"] = json.dumps(config["params"])
    with pytest.raises(ValueError):
        backend_factory({"image_workflow": config})._workflow_config("image", set())


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [{"extra": {"n": 2}}, {"model": "123"}, {"intent": OutputIntent(exact_size="640x360")}, {"size_hint": "640x360"}])
async def test_workflow_does_not_drop_explicit_image_parameters(monkeypatch, backend_factory, png_bytes, kwargs):
    backend = backend_factory({"image_workflow": _raw_workflow("prompt")})
    calls, upload, _ = _install_jobs(monkeypatch, backend, png_bytes)
    with pytest.raises(FormatMismatchError, match="绑定"):
        await backend.generate("x", **kwargs)
    assert calls == [] and upload.await_count == 0


@pytest.mark.asyncio
async def test_workflow_allows_arbitrary_dimensions_and_maps_explicit_model_count(monkeypatch, backend_factory, png_bytes):
    config = _raw_workflow("prompt", "width", "height", "n", "model")
    backend = backend_factory({"image_workflow": config, "image": {"width": 640, "height": 360}})
    calls, _, _ = _install_jobs(monkeypatch, backend, png_bytes)
    await backend.generate("x", intent=OutputIntent(exact_size="640x360"), model="123", extra={"n": 2})
    params = calls[-1][3]["params"]
    assert params["4"]["inputs"] == {"width": 640, "height": 360, "batch_size": 2}
    assert params["6"]["inputs"]["ckpt_name"] == "123"


@pytest.mark.asyncio
async def test_workflow_size_hint_is_applied_when_both_dimensions_are_bound(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory({"image_workflow": _raw_workflow("prompt", "width", "height")})
    calls, _, _ = _install_jobs(monkeypatch, backend, png_bytes)
    await backend.generate("x", size_hint="640x360")
    assert calls[-1][3]["params"]["4"]["inputs"] == {"width": 640, "height": 360, "batch_size": 1}


@pytest.mark.asyncio
async def test_video_template_binds_first_last_existing_reference_and_seconds(monkeypatch, backend_factory, png_bytes):
    config = _template_workflow("prompt", "image:0", "last_frame", "reference_video", "seconds")
    backend = backend_factory({"video_workflow": config})
    calls, upload, transfer = _install_jobs(monkeypatch, backend, png_bytes, kind="video", fields=_template_fields(config["bindings"]))
    result = await backend.generate_video("cat", images=[Path("first.png")], last_frame=Path("last.png"), seconds="3", extra={"reference_video": "existing-video-id"})
    attrs = {a["nodeId"]: a["fieldValue"] for a in calls[-1][3]["fields"]["fieldAttrs"]}
    assert attrs["1"] == "cat" and attrs["2"] == "resource-first" and attrs["11"] == "resource-second"
    assert attrs["12"] == "existing-video-id" and attrs["10"] == 3
    assert attrs["99"] == {"keep": True} and attrs["88"] == {"sampler": "euler", "nested": [1, True]}
    assert upload.await_count == 2 and transfer.await_count == 0 and result.url == VIDEO_URL
    assert all("video" not in route or route == "/jobs/workflow/template" for _, route, _, _ in calls)


@pytest.mark.asyncio
async def test_video_workflow_rejects_unbound_seconds_before_upload(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory({"video_workflow": _template_workflow("prompt")})
    calls, upload, _ = _install_jobs(monkeypatch, backend, png_bytes, kind="video")
    with pytest.raises(FormatMismatchError, match="seconds"):
        await backend.generate_video("cat", seconds="3")
    assert calls == [] and upload.await_count == 0


@pytest.mark.asyncio
async def test_running_preview_is_not_terminal_and_poll_keeps_creation_key(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory()
    preview = {"workflowFinishItem": {"nodes": {"9": {"outputUi": {"images": [{"filename": "https://cdn.example.test/preview.png"}]}}}}}
    created = {"job": {"id": JOB_ID, "status": "RUNNING", "runningInfo": preview}}
    calls, _, transfer = _install_jobs(monkeypatch, backend, png_bytes, created=created)
    result = await backend.generate("cat")
    assert [(c[0], c[1], c[2]) for c in calls] == [("POST", "/jobs", API_KEY), ("GET", "/jobs/" + JOB_ID, API_KEY)]
    assert transfer.await_args.args[:2] == ("GET", IMAGE_URL)
    assert result[0].data == png_bytes and result[0].size == "2x3"


def test_success_outputs_are_nested_and_workflow_filename_is_a_url():
    workflow = {"nodes": {"9": {"outputUi": {"images": [{"filename": IMAGE_URL}, {"filename": VIDEO_URL}]}}}}
    job = {"successInfo": {"images": [{"url": IMAGE_URL}], "videos": [{"url": VIDEO_URL}], "workflowFinishItem": workflow},
           "runningInfo": {"images": [{"url": "https://cdn.example.test/preview.png"}]}}
    assert TensorArtTAMSBackend._result_urls(job, "image") == [IMAGE_URL]
    assert TensorArtTAMSBackend._result_urls(job, "video") == [VIDEO_URL]
    assert TensorArtTAMSBackend._result_urls({"videos": [{"url": VIDEO_URL}]}, "video") == []
    assert TensorArtTAMSBackend._result_urls({"successInfo": {"workflowFinishItem": workflow}}, "video") == [VIDEO_URL]


@pytest.mark.parametrize("suffix", ["mp4", "MP4", "mov", "webm", "m4v"])
def test_video_in_success_images_keeps_media_types_separate(suffix):
    video = f"https://cdn.example.test/result.{suffix}?signature=opaque"
    preview = IMAGE_URL + "&download=result.mp4"
    job = {"successInfo": {"images": [
        {"url": preview}, {"url": video, "meta": {"image": {"width": 480, "height": 832}}},
        {"url": video}, None, "ignored",
    ], "videos": []}}
    assert TensorArtTAMSBackend._result_urls(job, "video") == [video]
    assert TensorArtTAMSBackend._result_urls(job, "image") == [preview]


@pytest.mark.asyncio
async def test_video_in_success_images_completes_once_and_records_cost(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory()
    created = {"job": {"id": JOB_ID, "status": "SUCCESS", "credits": 59.4, "successInfo": {
        "images": [{"id": "video-resource", "url": VIDEO_URL, "expiredIn": "3600",
                    "meta": {"image": {"width": 480, "height": 832}}}],
    }}}
    calls, upload, transfer = _install_jobs(monkeypatch, backend, png_bytes, kind="video", created=created)
    result = await backend.generate_video("cat", seconds="4", mode="text")
    assert result.url == VIDEO_URL and result.size == "480x832"
    assert [(c[0], c[1]) for c in calls] == [("POST", "/jobs")]
    assert upload.await_count == 0 and transfer.await_count == 0
    assert backend._balance.snapshot()["last_usage"]["credits"] == "59.4"


@pytest.mark.parametrize("url", ["file:///secret.mp4", "https://user:password@example.test/video.mp4", "https://example.test/video.mp4#fragment"])
def test_video_in_success_images_rejects_unsafe_urls(url):
    with pytest.raises(ValueError):
        TensorArtTAMSBackend._result_urls({"successInfo": {"images": [{"url": url}]}}, "video")


@pytest.mark.parametrize("url", ["file:///secret.png", "https://user:password@example.test/image.png", "https://example.test/image.png#fragment"])
def test_output_urls_reject_local_files_credentials_and_fragments(url):
    with pytest.raises(ValueError):
        TensorArtTAMSBackend._result_urls({"successInfo": {"images": [{"url": url}]}}, "image")


@pytest.mark.asyncio
async def test_ordinary_video_reuses_existing_reference_without_video_upload(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory({"video_dialect": "camel"})
    calls, upload, transfer = _install_jobs(monkeypatch, backend, png_bytes, kind="video")
    result = await backend.generate_video("cat", extra={"reference_video": "existing-video-id"})
    assert upload.await_count == 0 and transfer.await_count == 0
    assert calls[0][3]["stages"][1]["videoDiffusion"]["controlnet"]["args"][0]["inputVideoResourceId"] == "existing-video-id"
    assert result.url == VIDEO_URL and result.model == VIDEO_MODEL and result.size == "480x832"


@pytest.mark.asyncio
@pytest.mark.parametrize("method,route,status", [("POST", "/jobs", 429), ("POST", "/jobs/workflow", 503), ("POST", "/jobs/workflow/template", 502), ("DELETE", "/jobs/" + JOB_ID, 503)])
async def test_creation_and_cancel_requests_are_not_automatically_retried(monkeypatch, backend_factory, method, route, status):
    session, _, _ = _install_session(monkeypatch, _Response.json({"message": "try later"}, status), _Response.json(_success()))
    with pytest.raises(StopProviderChain):
        await backend_factory()._api_json(method, route, API_KEY, time.monotonic() + 5, {"requestId": "same-request"} if method == "POST" else None)
    assert len(session.requests) == 1 and session.requests[0][2]["allow_redirects"] is False


@pytest.mark.asyncio
async def test_get_retries_use_same_bearer_key_even_after_429(monkeypatch, backend_factory):
    session, url_check, peer_check = _install_session(monkeypatch, _Response.json({}, 503), _Response.json({}, 429), _Response.json(_success()))
    response = await backend_factory()._api_json("GET", "/jobs/" + JOB_ID, API_KEY, time.monotonic() + 5)
    assert response["job"]["id"] == JOB_ID and len(session.requests) == 3
    assert all(call[2]["headers"] == {"Authorization": "Bearer " + API_KEY} for call in session.requests)
    assert url_check.await_count == peer_check.await_count == 3


@pytest.mark.asyncio
async def test_uncertain_creation_network_failure_never_reposts(monkeypatch, backend_factory):
    session, _, _ = _install_session(monkeypatch, aiohttp.ClientConnectionError("connection reset"), _Response.json(_success()))
    with pytest.raises(StopProviderChain, match="不会自动重新创建"):
        await backend_factory()._api_json("POST", "/jobs/workflow/template", API_KEY, time.monotonic() + 5, {"requestId": "stable-request"})
    assert len(session.requests) == 1


@pytest.mark.asyncio
async def test_image_upload_put_and_cdn_redirect_do_not_receive_tams_bearer(monkeypatch, backend_factory, png_bytes, tmp_path):
    path = tmp_path / "input.png"
    path.write_bytes(png_bytes)
    put_url = "https://upload.example.test/presigned?signature=upload-secret"
    headers = {"Content-Type": "application/octet-stream", "X-Oss-Callback": "callback"}
    session, url_check, _ = _install_session(monkeypatch,
        _Response.json({"resourceId": "uploaded-image-id", "putUrl": put_url, "headers": headers}),
        _Response(),
        _Response(302, headers={"Location": "https://other-cdn.example.test/final.png?signature=download-secret"}),
        _Response(body=png_bytes),
    )
    backend = backend_factory()
    deadline = time.monotonic() + 5
    assert await backend._upload_image(path, API_KEY, deadline) == "uploaded-image-id"
    assert await backend._transfer("GET", IMAGE_URL, deadline) == png_bytes
    api, put, first_get, redirected_get = session.requests
    assert api[2]["headers"] == {"Authorization": "Bearer " + API_KEY}
    assert api[2]["json"] == {"expireSec": 3600}
    assert put[:2] == ("PUT", put_url) and put[2]["data"] == png_bytes and put[2]["headers"] == headers
    for _, _, options in (put, first_get, redirected_get):
        assert "authorization" not in {name.lower() for name in (options.get("headers") or {})}
        assert options["allow_redirects"] is False
    assert url_check.await_count == 4


@pytest.mark.asyncio
async def test_upload_redirect_is_not_followed(monkeypatch, backend_factory):
    session, _, _ = _install_session(monkeypatch, _Response(307, headers={"Location": "https://other.example.test/upload"}))
    with pytest.raises(StopProviderChain):
        await backend_factory()._transfer("PUT", "https://upload.example.test/image", time.monotonic() + 5, data=b"bytes", headers={})
    assert len(session.requests) == 1


@pytest.mark.asyncio
async def test_media_and_json_transfer_caps_are_enforced(monkeypatch, backend_factory):
    backend = backend_factory()
    backend.image_max_bytes = 4
    _install_session(monkeypatch, _Response(body=b"too-large"))
    with pytest.raises(StopProviderChain, match="大小限制"):
        await backend._transfer("GET", IMAGE_URL, time.monotonic() + 5)
    monkeypatch.setattr(tams_module, "_MAX_JSON_BYTES", 32)
    with pytest.raises(ValueError, match="JSON"):
        await backend._api_json("POST", "/jobs", API_KEY, time.monotonic() + 5, {"value": "x" * 100})
    _install_session(monkeypatch, _Response(body=b"x" * 64))
    with pytest.raises(StopProviderChain, match="JSON"):
        await backend._api_json("GET", "/jobs/" + JOB_ID, API_KEY, time.monotonic() + 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b"not-json", b"[]", b'{"code":2,"message":"denied"}'])
async def test_invalid_api_json_and_business_errors_stop_chain(monkeypatch, backend_factory, body):
    _install_session(monkeypatch, _Response(body=body))
    with pytest.raises(StopProviderChain):
        await backend_factory()._api_json("GET", "/jobs/" + JOB_ID, API_KEY, time.monotonic() + 5)


@pytest.mark.asyncio
async def test_api_error_redacts_keys_and_signed_query(monkeypatch, backend_factory):
    _install_session(monkeypatch, _Response.json({"message": API_KEY + " https://cdn.example.test/result.png?signature=secret"}, 400))
    with pytest.raises(StopProviderChain) as exc:
        await backend_factory()._api_json("POST", "/jobs", API_KEY, time.monotonic() + 5, {})
    assert API_KEY not in str(exc.value) and "signature=secret" not in str(exc.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["FAILED", "CANCELED", "NEW_UNKNOWN_STATE"])
async def test_terminal_failure_or_unknown_status_never_recreates(monkeypatch, backend_factory, png_bytes, state):
    backend = backend_factory()
    calls, _, transfer = _install_jobs(monkeypatch, backend, png_bytes, created={"job": {"id": JOB_ID, "status": state, "failedInfo": {"reason": "denied"}}})
    with pytest.raises(StopProviderChain):
        await backend.generate("cat")
    assert [(c[0], c[1]) for c in calls] == [("POST", "/jobs"), ("DELETE", "/jobs/" + JOB_ID)]
    assert transfer.await_count == 0 and not backend._operations


@pytest.mark.asyncio
async def test_success_without_required_output_does_not_create_or_cancel_again(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory()
    calls, _, _ = _install_jobs(monkeypatch, backend, png_bytes, created={"job": {"id": JOB_ID, "status": "SUCCESS", "successInfo": {"videos": [{"url": VIDEO_URL}]}}})
    with pytest.raises(StopProviderChain, match="产物"):
        await backend.generate("cat")
    assert [(c[0], c[1]) for c in calls] == [("POST", "/jobs")]


@pytest.mark.asyncio
async def test_multiple_video_outputs_are_not_silently_discarded(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory()
    created = _success("video")
    created["job"]["successInfo"]["videos"].append({"url": "https://cdn.example.test/second.mp4"})
    calls, _, transfer = _install_jobs(monkeypatch, backend, png_bytes, kind="video", created=created)
    with pytest.raises(StopProviderChain, match="多段视频"):
        await backend.generate_video("cat")
    assert len(calls) == 1 and transfer.await_count == 0


@pytest.mark.asyncio
async def test_wait_timeout_stops_chain_and_cancels_known_job_with_creation_key(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory()
    calls, _, _ = _install_jobs(monkeypatch, backend, png_bytes, created={"job": {"id": JOB_ID, "status": "RUNNING"}})
    monkeypatch.setattr(backend, "_wait_job", AsyncMock(side_effect=TimeoutError("test timeout")))
    with pytest.raises(StopProviderChain, match="任务超时.*不会自动重新创建") as exc:
        await backend.generate("cat")
    assert isinstance(exc.value.__cause__, TimeoutError) and str(exc.value.__cause__) == "test timeout"
    assert [(c[0], c[1], c[2]) for c in calls] == [("POST", "/jobs", API_KEY), ("DELETE", "/jobs/" + JOB_ID, API_KEY)]
    assert not backend._operations


@pytest.mark.asyncio
@pytest.mark.parametrize("close_backend", [False, True])
async def test_user_cancel_or_close_cancels_remote_job_without_closing_shared_session(monkeypatch, backend_factory, png_bytes, close_backend):
    backend = backend_factory()
    calls, _, _ = _install_jobs(monkeypatch, backend, png_bytes, created={"job": {"id": JOB_ID, "status": "RUNNING"}})
    ready = asyncio.Event()
    never = asyncio.Event()

    async def wait_job(job, key, deadline):
        ready.set()
        await never.wait()

    monkeypatch.setattr(backend, "_wait_job", wait_job)
    task = asyncio.create_task(backend.generate("cat"))
    try:
        await asyncio.wait_for(ready.wait(), timeout=1)
        if close_backend:
            await asyncio.wait_for(backend.close(), timeout=1)
        else:
            task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert [(c[0], c[1], c[2]) for c in calls] == [("POST", "/jobs", API_KEY), ("DELETE", "/jobs/" + JOB_ID, API_KEY)]
    assert not backend._operations
    await backend.close()


@pytest.mark.asyncio
async def test_failed_cancel_is_best_effort_and_preserves_timeout_stop_chain(monkeypatch, backend_factory):
    backend = backend_factory()
    calls = []

    async def api(method, route, key, deadline, body=None):
        calls.append((method, route, key))
        if method == "POST":
            return {"job": {"id": JOB_ID, "status": "RUNNING"}}
        raise StopProviderChain("cancel unconfirmed")

    monkeypatch.setattr(backend, "_api_json", api)
    monkeypatch.setattr(backend, "_wait_job", AsyncMock(side_effect=TimeoutError("original timeout")))
    with pytest.raises(StopProviderChain, match="任务超时.*不会自动重新创建") as exc:
        await backend.generate("cat")
    assert isinstance(exc.value.__cause__, TimeoutError) and str(exc.value.__cause__) == "original timeout"
    assert calls == [("POST", "/jobs", API_KEY), ("DELETE", "/jobs/" + JOB_ID, API_KEY)]


@pytest.mark.asyncio
async def test_create_without_job_id_is_not_recreated_or_cancelled(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory()
    calls, _, _ = _install_jobs(monkeypatch, backend, png_bytes, created={"job": {"status": "CREATED"}})
    with pytest.raises(StopProviderChain, match="job.id"):
        await backend.generate("cat")
    assert [(c[0], c[1]) for c in calls] == [("POST", "/jobs")]


@pytest.mark.asyncio
async def test_polling_different_job_id_stops_and_cancels_original(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory()
    created = {"job": {"id": JOB_ID, "status": "PENDING"}}
    calls, _, _ = _install_jobs(monkeypatch, backend, png_bytes, created=created, polled=[{"job": {"id": "different", "status": "SUCCESS"}}])
    with pytest.raises(StopProviderChain, match="不同任务"):
        await backend.generate("cat")
    assert [(c[0], c[1]) for c in calls] == [("POST", "/jobs"), ("GET", "/jobs/" + JOB_ID), ("DELETE", "/jobs/" + JOB_ID)]


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [{"audio": Path("audio.mp3")}, {"audios": [Path("audio.mp3")]}])
async def test_audio_input_is_not_silently_accepted(monkeypatch, backend_factory, png_bytes, kwargs):
    backend = backend_factory()
    calls, upload, _ = _install_jobs(monkeypatch, backend, png_bytes, kind="video")
    with pytest.raises(FormatMismatchError, match="音频"):
        await backend.generate_video("cat", **kwargs)
    assert calls == [] and upload.await_count == 0


@pytest.mark.parametrize("image,expected", [
    ({}, (768, 1024)),
    ({"width": 512, "height": 1536}, (512, 1536)),
    ({"width": 512}, (512, 1024)),
])
def test_image_size_uses_provider_default_with_per_dimension_tams_override(backend_factory, image, expected):
    backend = backend_factory({"image": image}, default_size="768x1024")
    diffusion = backend.build_image_payload("cat")["stages"][1]["diffusion"]
    assert (diffusion["width"], diffusion["height"]) == expected


def test_explicit_image_size_wins_over_tams_and_provider_defaults(backend_factory):
    backend = backend_factory({"image": {"width": 512, "height": 512}}, default_size="768x1024")
    diffusion = backend.build_image_payload("cat", intent=OutputIntent(exact_size="1280x768"))["stages"][1]["diffusion"]
    assert (diffusion["width"], diffusion["height"]) == (1280, 768)
    hinted = backend.build_image_payload("cat", size_hint="1536x1024")["stages"][1]["diffusion"]
    assert (hinted["width"], hinted["height"]) == (1536, 1024)


@pytest.mark.asyncio
async def test_workflow_uses_arbitrary_provider_default_size_when_bound(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory({"image": {}, "image_workflow": _raw_workflow("prompt", "width", "height")}, default_size="640x360")
    calls, _, _ = _install_jobs(monkeypatch, backend, png_bytes)
    await backend.generate("cat")
    assert calls[-1][3]["params"]["4"]["inputs"] == {"width": 640, "height": 360, "batch_size": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("actual_format,mime,ext", [("PNG", "image/png", "png"), ("JPEG", "image/jpeg", "jpg")])
async def test_image_result_keeps_remote_bytes_and_actual_mime_without_local_conversion(monkeypatch, backend_factory, actual_format, mime, ext):
    from PIL import Image

    stream = io.BytesIO()
    Image.new("RGB", (2, 3), (12, 34, 56)).save(stream, format=actual_format)
    remote = stream.getvalue()
    backend = backend_factory()
    calls, _, transfer = _install_jobs(monkeypatch, backend, remote)
    result = (await backend.generate("cat", extra={"output_format": "webp"}))[0]
    assert result.data == remote and (result.mime, result.ext, result.size) == (mime, ext, "2x3")
    assert len(calls) == 1 and transfer.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("output_format", ["gif", "svg", "pdf"])
async def test_unsupported_requested_image_format_fails_before_upload(monkeypatch, backend_factory, png_bytes, output_format):
    backend = backend_factory()
    calls, upload, transfer = _install_jobs(monkeypatch, backend, png_bytes)
    with pytest.raises(FormatMismatchError, match="png/jpeg/webp"):
        await backend.edit("cat", [Path("first.png")], extra={"output_format": output_format})
    assert calls == [] and upload.await_count == transfer.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [
    {"Authorization": "Bearer " + API_KEY},
    {"X-Debug": API_KEY},
    {"X-Callback": "prefix " + API_KEY + " suffix"},
    {"X-Debug": "test-tams-key-b"},
])
async def test_provider_upload_headers_cannot_exfiltrate_any_tams_key(monkeypatch, backend_factory, headers):
    session, url_check, peer_check = _install_session(monkeypatch)
    with pytest.raises(StopProviderChain, match="headers.*API 密钥"):
        await backend_factory()._transfer("PUT", "https://upload.example.test/image", time.monotonic() + 5, data=b"bytes", headers=headers)
    assert session.requests == [] and url_check.await_count == peer_check.await_count == 0


@pytest.mark.asyncio
async def test_global_wait_for_timeout_stops_chain_and_cleans_known_job(monkeypatch, backend_factory, png_bytes):
    backend = backend_factory()
    backend.timeout = 0.03
    calls, _, _ = _install_jobs(monkeypatch, backend, png_bytes, created={"job": {"id": JOB_ID, "status": "RUNNING"}})
    ready = asyncio.Event()
    exited = asyncio.Event()
    never = asyncio.Event()

    async def blocked_wait(job, key, deadline):
        ready.set()
        try:
            await never.wait()
        finally:
            exited.set()

    monkeypatch.setattr(backend, "_wait_job", blocked_wait)
    task = asyncio.create_task(backend.generate("cat"))
    try:
        await asyncio.wait_for(ready.wait(), timeout=1)
        with pytest.raises(StopProviderChain, match="任务超时.*不会自动重新创建"):
            await asyncio.wait_for(task, timeout=1)
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert exited.is_set() and not backend._operations
    assert [(c[0], c[1], c[2]) for c in calls] == [("POST", "/jobs", API_KEY), ("DELETE", "/jobs/" + JOB_ID, API_KEY)]
    await backend.close()


@pytest.mark.asyncio
async def test_remote_cancel_wait_is_bounded_and_does_not_escape_on_timeout(monkeypatch, backend_factory):
    backend = backend_factory()
    real_wait_for = asyncio.wait_for
    timeouts = []
    never = asyncio.Event()

    async def blocked_delete(method, route, key, deadline, body=None):
        assert (method, route, key) == ("DELETE", "/jobs/" + JOB_ID, API_KEY)
        await never.wait()

    async def shortened_wait_for(awaitable, timeout):
        timeouts.append(timeout)
        return await real_wait_for(awaitable, timeout=0.01)

    delete = AsyncMock(side_effect=blocked_delete)
    monkeypatch.setattr(backend, "_api_json", delete)
    monkeypatch.setattr(tams_module.asyncio, "wait_for", shortened_wait_for)
    await backend._cancel_remote(JOB_ID, API_KEY)
    assert timeouts == [5] and delete.await_count == 1


@pytest.mark.asyncio
async def test_job_id_in_usage_log_is_redacted(monkeypatch, backend_factory, png_bytes, caplog):
    backend = backend_factory()
    created = _success("video", id="job-" + API_KEY)
    _install_jobs(monkeypatch, backend, png_bytes, kind="video", created=created)
    with caplog.at_level("INFO", logger=tams_module.logger.name):
        await backend.generate_video("cat")
    assert API_KEY not in caplog.text and "job-[redacted]" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_kind", ["ordinary", "raw", "template"])
@pytest.mark.parametrize("kwargs", [
    {"mode": "text", "images": [Path("first.png")]},
    {"mode": "text", "extra": {"reference_video": "existing-video-id"}},
    {"mode": "text", "images": [Path("first.png")], "last_frame": Path("last.png")},
    {"mode": "keyframe"},
    {"mode": "reference"},
    {"last_frame": Path("last.png")},
    {"mode": "unknown"},
])
async def test_all_video_paths_reject_mode_input_conflicts_before_upload(monkeypatch, backend_factory, png_bytes, workflow_kind, kwargs):
    sources = ["prompt"] + [f"image:{i}" for i in range(len(kwargs.get("images", [])))]
    if kwargs.get("last_frame"):
        sources.append("last_frame")
    if kwargs.get("extra", {}).get("reference_video"):
        sources.append("reference_video")
    config = None
    if workflow_kind == "template":
        config = _template_workflow(*sources)
    elif workflow_kind == "raw":
        config = _raw_workflow(*sources)
        # 不执行的加载器目标使映射有效；被拒绝的图不会提交。
        config["params"]["11"] = {"classType": "LoadImage", "inputs": {"image": "old-last"}}
        config["params"]["12"] = {"classType": "LoadImage", "inputs": {"image": "old-reference"}}
        for binding in config["bindings"]:
            if binding["source"] == "reference_video":
                binding["fieldName"] = "image"
    backend = backend_factory({"video_workflow": config} if config is not None else {})
    fields = _template_fields(config["bindings"]) if config is not None else None
    calls, upload, transfer = _install_jobs(monkeypatch, backend, png_bytes, kind="video", fields=fields)
    with pytest.raises(ValueError):
        await backend.generate_video("cat", **kwargs)
    assert calls == [] and upload.await_count == transfer.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["image", "video"])
@pytest.mark.parametrize("error_type", [ValueError, FormatMismatchError])
async def test_local_error_after_create_attempt_stops_chain_without_another_post(monkeypatch, backend_factory, kind, error_type):
    backend = backend_factory()
    calls = []

    async def failed_create(method, route, key, deadline, body=None):
        calls.append((method, route, key))
        raise error_type("create response could not be interpreted")

    monkeypatch.setattr(backend, "_api_json", failed_create)
    with pytest.raises(StopProviderChain):
        if kind == "image":
            await backend.generate("cat")
        else:
            await backend.generate_video("cat")
    assert calls == [("POST", "/jobs", API_KEY)] and not backend._operations


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_kind", ["ordinary", "raw", "template"])
@pytest.mark.parametrize("failure", ["invalid-image", "invalid-output-url", "format-error"])
async def test_successful_job_output_validation_failure_never_recreates_or_falls_back(monkeypatch, backend_factory, workflow_kind, failure):
    config = _raw_workflow("prompt") if workflow_kind == "raw" else _template_workflow("prompt") if workflow_kind == "template" else None
    backend = backend_factory({"image_workflow": config} if config is not None else {})
    created = _success()
    if failure == "invalid-output-url":
        created["job"]["successInfo"]["images"][0]["url"] = "file:///unsafe.png"
    fields = _template_fields(config["bindings"]) if config is not None else None
    calls, _, transfer = _install_jobs(monkeypatch, backend, b"not an image", created=created, fields=fields)
    if failure == "format-error":
        transfer.side_effect = FormatMismatchError("remote image format could not be read")
    with pytest.raises(StopProviderChain):
        await backend.generate("cat")
    creates = [c for c in calls if c[0] == "POST" and c[1] in {"/jobs", "/jobs/workflow", "/jobs/workflow/template"}]
    assert len(creates) == 1 and not any(c[0] == "DELETE" for c in calls)
    assert transfer.await_count == (0 if failure == "invalid-output-url" else 1)
    assert not backend._operations

@pytest.mark.parametrize("extra", [{}, {"output_format": "png"}])
async def test_unexpected_gif_output_stops_after_completion_without_recreation(monkeypatch, backend_factory, png_bytes, extra):
    from io import BytesIO
    from PIL import Image

    backend = backend_factory()
    calls, _, transfer = _install_jobs(monkeypatch, backend, png_bytes)
    with BytesIO() as buffer:
        Image.new("RGB", (1, 1), "white").save(buffer, format="GIF")
        transfer.return_value = buffer.getvalue()
    with pytest.raises(StopProviderChain, match="产物"):
        await backend.generate("x", extra=extra)
    assert len([call for call in calls if call[0] == "POST" and call[1] == "/jobs"]) == 1
    assert not any(call[0] == "DELETE" for call in calls)


@pytest.mark.asyncio
async def test_upload_dns_rejection_reports_stage_before_put_or_job(monkeypatch, backend_factory, png_bytes, tmp_path):
    path = tmp_path / "input.png"
    path.write_bytes(png_bytes)
    put_url = "https://upload.example.test:9443/private-upload-path?signature=upload-secret"
    session, url_check, peer_check = _install_session(monkeypatch,
        _Response.json({"resourceId": "reference-id", "putUrl": put_url, "headers": {"Content-Type": "image/png"}}),
    )

    async def reject_upload(url, policy):
        if url == put_url:
            raise ValueError("图片地址不允许指向内网")

    url_check.side_effect = reject_upload
    backend = backend_factory()
    with pytest.raises(ValueError) as caught:
        await backend.edit("cat", [path])
    message = str(caught.value)
    assert "图片地址不允许指向内网" in message
    assert "阶段=参考图上传PUT" in message and "检查=DNS" in message
    assert "origin=https://upload.example.test:9443" in message
    assert "private-upload-path" not in message and "upload-secret" not in message
    assert [(method, url) for method, url, _ in session.requests] == [("POST", backend.base_url + "/resource/image")]
    assert url_check.await_count == 2 and peer_check.await_count == 1
    assert not backend._operations and not backend._cleanup


@pytest.mark.asyncio
async def test_result_dns_rejection_stops_after_one_create_without_recreation(monkeypatch, backend_factory):
    session, url_check, peer_check = _install_session(monkeypatch, _Response.json(_success()))

    async def reject_result(url, policy):
        if url == IMAGE_URL:
            raise ValueError("图片地址不允许指向内网")

    url_check.side_effect = reject_result
    backend = backend_factory()
    with pytest.raises(StopProviderChain) as caught:
        await backend.generate("cat")
    message = str(caught.value)
    assert "TAMS 任务创建后处理失败，不会自动重新创建" in message
    assert "阶段=结果GET" in message and "检查=DNS" in message
    assert "origin=https://cdn.example.test" in message
    assert "result.png" not in message and "signature" not in message and API_KEY not in message
    assert [(method, url) for method, url, _ in session.requests] == [("POST", backend.base_url + "/jobs")]
    assert url_check.await_count == 2 and peer_check.await_count == 1
    assert not backend._operations and not backend._cleanup


@pytest.mark.asyncio
@pytest.mark.parametrize("route,stage", [("/resource/image", "API资源"), ("/jobs/" + JOB_ID, "其它API")])
async def test_api_dns_rejection_reports_resource_or_other_stage_before_request(monkeypatch, backend_factory, route, stage):
    session, url_check, peer_check = _install_session(monkeypatch)
    url_check.side_effect = ValueError("图片地址不允许指向内网")
    backend = backend_factory()
    with pytest.raises(ValueError) as caught:
        await backend._api_json("GET", route, API_KEY, time.monotonic() + 5)
    message = str(caught.value)
    assert f"阶段={stage}" in message and "检查=DNS" in message
    assert "origin=https://tams.example.test" in message
    assert route not in message and JOB_ID not in message and API_KEY not in message
    assert session.requests == [] and url_check.await_count == 1 and peer_check.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("route,method,stage", [
    ("/resource/image", "POST", "API资源"),
    ("/jobs/" + JOB_ID, "GET", "其它API"),
    (None, "PUT", "参考图上传PUT"),
    (None, "GET", "结果GET"),
])
async def test_peer_rejection_reports_each_stage_without_retry(monkeypatch, backend_factory, route, method, stage):
    session, url_check, peer_check = _install_session(monkeypatch, _Response())
    peer_check.side_effect = ValueError("图片地址实际连接到内网")
    backend = backend_factory()
    with pytest.raises(ValueError) as caught:
        if route is not None:
            await backend._api_json(method, route, API_KEY, time.monotonic() + 5)
        else:
            await backend._transfer(method, IMAGE_URL, time.monotonic() + 5, data=b"image" if method == "PUT" else None)
    message = str(caught.value)
    assert "图片地址实际连接到内网" in message
    assert f"阶段={stage}" in message and "检查=peer" in message and "检查=DNS" not in message
    assert "result.png" not in message and "signature" not in message and API_KEY not in message
    assert len(session.requests) == 1 and url_check.await_count == peer_check.await_count == 1
    if route is None:
        assert "authorization" not in {name.lower() for name in (session.requests[0][2].get("headers") or {})}


@pytest.mark.asyncio
async def test_address_diagnostic_hides_foreign_exception_text_and_chain(monkeypatch, backend_factory):
    url = f"https://{API_KEY}.cdn.example.test:9443/private-path?signature=private-query"
    secrets = [API_KEY, "private-user", "private-password", "private-path", "private-query", "private-fragment", "private-header"]
    leaked = f"https://private-user:private-password@cdn.example.test/private-path?signature=private-query#private-fragment Authorization: Bearer {API_KEY}; X-Upload: private-header"
    session, url_check, peer_check = _install_session(monkeypatch)
    url_check.side_effect = ValueError(leaked)
    with pytest.raises(ValueError) as caught:
        await backend_factory()._transfer("GET", url, time.monotonic() + 5)
    message = str(caught.value)
    displayed_chain = "".join(traceback.format_exception(caught.value))
    assert "图片地址校验失败" in message
    assert "阶段=结果GET" in message and "检查=DNS" in message
    assert "origin=https://[redacted].cdn.example.test:9443" in message
    assert all(secret not in message and secret not in displayed_chain for secret in secrets)
    assert "Authorization" not in message and "X-Upload" not in message
    assert caught.value.__suppress_context__
    assert session.requests == [] and url_check.await_count == 1 and peer_check.await_count == 0


@pytest.mark.parametrize("url,expected", [
    ("https://cdn.example.test:9443/private-path?signature=private-query#private-fragment", "https://cdn.example.test:9443"),
    ("https://private-user:private-password@cdn.example.test/private-path?signature=private-query#private-fragment", "[unknown]"),
    ("https://@cdn.example.test/private-path", "[unknown]"),
    ("https://[invalid/private-path", "[unknown]"),
    ("", "[unknown]"),
])
def test_address_diagnostic_origin_is_credential_free_and_exception_safe(backend_factory, url, expected):
    message = str(backend_factory()._address_error(ValueError("图片地址不允许指向内网"), url, "结果GET", "DNS"))
    assert f"origin={expected}" in message
    assert all(secret not in message for secret in ("private-user", "private-password", "private-path", "private-query", "private-fragment"))


def test_address_diagnostic_origin_failure_preserves_rejection(monkeypatch, backend_factory):
    def fail_origin(url):
        raise ValueError("private-origin-error")

    backend = backend_factory()
    monkeypatch.setattr(tams_module, "origin", fail_origin)
    error = backend._address_error(ValueError("图片地址不允许指向内网"), IMAGE_URL, "结果GET", "DNS")
    assert isinstance(error, ValueError)
    assert "图片地址不允许指向内网" in str(error) and "origin=[unknown]" in str(error)
    assert "private-origin-error" not in str(error)
