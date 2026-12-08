"""服务商容错测试：退避、熔断与逐服务商并发限制。"""

import asyncio
import io
import json
from types import SimpleNamespace

from PIL import Image


def _png():
    output = io.BytesIO()
    Image.new("RGB", (2, 2), "red").save(output, "PNG")
    return output.getvalue()

import pytest

from core.delivery import DeliveryResult
from core.http import backoff_delay, retry_after_seconds
from core.provider_stats import ProviderStats
from core.providers.base import ImageResult
from core.task_store import TaskRecord
from test_plugin_lifecycle import _Ctx, _config, plugin_module  # noqa: F401


def test_backoff_delay_grows_then_caps():
    low = [backoff_delay(0, base=0.5) for _ in range(20)]
    high = [backoff_delay(5, base=0.5, cap=8.0) for _ in range(20)]

    assert all(0.4 <= value <= 0.6 for value in low)
    assert all(6.8 <= value <= 8.0 for value in high)
    assert len(set(round(value, 3) for value in low)) > 1


def test_retry_after_seconds_only_accepts_numbers():
    assert retry_after_seconds("7") == 7.0
    assert retry_after_seconds(" 0.5 ") == 0.5
    assert retry_after_seconds("999") == 300.0
    assert retry_after_seconds("Wed, 21 Oct 2015 07:28:00 GMT") is None
    assert retry_after_seconds(None) is None


def test_stats_snapshot_reports_latency_and_success_rate():
    stats = ProviderStats(None, threshold=2, cooldown=60)

    asyncio.run(stats.record_success("p1", 100))
    asyncio.run(stats.record_success("p1", 300))
    asyncio.run(stats.record_failure("p1", 500, "HTTP 500"))

    row = stats.snapshot()[0]

    assert row["attempts"] == 3
    assert row["success_rate"] == pytest.approx(0.667, abs=0.001)
    assert row["p50_ms"] == 300.0
    assert row["p95_ms"] == 500.0
    assert row["last_error"] == "HTTP 500"


def test_stats_cool_down_then_recover(tmp_path):
    stats = ProviderStats(tmp_path, threshold=2, cooldown=60)

    asyncio.run(stats.record_failure("p1", 10, "boom"))
    assert stats.cooling_seconds("p1") == 0

    asyncio.run(stats.record_failure("p1", 10, "boom"))
    assert stats.cooling_seconds("p1") > 0

    reloaded = ProviderStats(tmp_path, threshold=2, cooldown=60)
    assert reloaded.cooling_seconds("p1") > 0

    asyncio.run(reloaded.record_success("p1", 10))
    assert reloaded.cooling_seconds("p1") == 0


class _Gallery:
    async def register_video(self, path, **kwargs):
        return path

    async def save_image(self, data, **kwargs):
        return "media/fake.png"

    def latest_image_paths(self, sid, limit=1):
        return []


class _Store:
    def set_audit(self, *args, **kwargs):
        return None

    def upsert(self, record):
        return None

    def patch(self, *args, **kwargs):
        return True


class _ProviderSettings:
    def __init__(self, max_concurrent=0):
        self.max_concurrent = max_concurrent
        self.default_size = "1024x1024"


class _Backend:
    supports_edit = True

    def __init__(self, *, fail=False, delay=0.0, ok=True):
        self.fail = fail
        self.delay = delay
        self.ok = ok
        self.calls = 0
        self.inflight = 0
        self.max_inflight = 0

    async def generate(self, prompt, *, intent=None, size_hint=""):
        self.calls += 1
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.fail:
                raise RuntimeError("HTTP 500: boom")
            return [
                ImageResult(data=_png(), mime="image/png", ext="png", size="1024x1024", model="fake")
            ]
        finally:
            self.inflight -= 1

    async def edit(self, prompt, images, *, intent=None, size_hint=""):
        return await self.generate(prompt)


class _Registry:
    def __init__(self, backends, settings=None):
        self._backends = backends
        self._settings = settings or {
            provider_id: _ProviderSettings() for provider_id in backends
        }

    def get_backend(self, provider_id):
        if provider_id not in self._backends:
            raise KeyError(provider_id)
        return self._backends[provider_id]

    def get_settings(self, provider_id):
        if provider_id not in self._settings:
            raise KeyError(provider_id)
        return self._settings[provider_id]

    def image_provider_ids(self):
        return list(self._backends)

    def video_provider_ids(self):
        return list(self._backends)


def _prepare(plugin_module, tmp_path, backends, *, threshold=3, settings=None, config=None):
    cfg = config or _config()
    cfg.setdefault("section_queue", {})
    cfg["section_queue"]["provider_failure_threshold"] = threshold
    cfg["section_queue"]["provider_cooldown_seconds"] = 60
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path), cfg)
    plugin._data_dir = tmp_path
    plugin._registry = _Registry(backends, settings)
    plugin._stats = ProviderStats(tmp_path / "stats", threshold=threshold, cooldown=60)
    plugin._gallery = _Gallery()
    plugin._store = _Store()
    return plugin


def _record(chain):
    return TaskRecord(
        task_id="t1",
        kind="generate_image",
        prompt="a cat",
        chain=list(chain),
        extra={"chain_items": [{"provider": p, "output": ""} for p in chain]},
    )


def test_chain_skips_provider_in_cooldown(plugin_module, tmp_path):
    bad = _Backend(fail=True)
    good = _Backend()
    plugin = _prepare(plugin_module, tmp_path, {"bad": bad, "good": good}, threshold=2)

    for _ in range(2):
        result = asyncio.run(plugin._run_image_chain(_record(["bad", "good"]), kind="generate"))
        assert result["provider"] == "good"

    assert bad.calls == 2
    assert plugin._stats.cooling_seconds("bad") > 0

    result = asyncio.run(plugin._run_image_chain(_record(["bad", "good"]), kind="generate"))

    assert result["provider"] == "good"
    assert bad.calls == 2


def test_chain_still_uses_cooling_provider_when_it_is_the_only_option(plugin_module, tmp_path):
    bad = _Backend(fail=True)
    plugin = _prepare(plugin_module, tmp_path, {"bad": bad}, threshold=1)

    # 链尾统一抛 AcceptedThenFailedError（所有服务商均失败），这条只关心冷却后仍会被调用。
    with pytest.raises(plugin_module.AcceptedThenFailedError):
        asyncio.run(plugin._run_image_chain(_record(["bad"]), kind="generate"))
    assert plugin._stats.cooling_seconds("bad") > 0

    with pytest.raises(plugin_module.AcceptedThenFailedError):
        asyncio.run(plugin._run_image_chain(_record(["bad"]), kind="generate"))

    assert bad.calls == 2


def test_per_provider_concurrency_limits_inflight_calls(plugin_module, tmp_path):
    backend = _Backend(delay=0.05)
    settings = {"p1": _ProviderSettings(max_concurrent=1)}
    plugin = _prepare(plugin_module, tmp_path, {"p1": backend}, settings=settings)

    async def run_twice():
        await asyncio.gather(
            plugin._run_image_chain(_record(["p1"]), kind="generate"),
            plugin._run_image_chain(_record(["p1"]), kind="generate"),
        )

    asyncio.run(run_twice())

    assert backend.calls == 2
    assert backend.max_inflight == 1


def test_unlimited_provider_runs_in_parallel(plugin_module, tmp_path):
    backend = _Backend(delay=0.05)
    plugin = _prepare(plugin_module, tmp_path, {"p1": backend})

    async def run_twice():
        await asyncio.gather(
            plugin._run_image_chain(_record(["p1"]), kind="generate"),
            plugin._run_image_chain(_record(["p1"]), kind="generate"),
        )

    asyncio.run(run_twice())

    assert backend.max_inflight == 2


def test_metrics_endpoint_lists_provider_health(plugin_module, tmp_path):
    plugin = _prepare(plugin_module, tmp_path, {"p1": _Backend()})
    asyncio.run(plugin._stats.record_success("p1", 42))

    payload = asyncio.run(plugin.api_metrics())

    assert payload["providers"][0]["id"] == "p1"
    assert payload["providers"][0]["success_rate"] == 1.0
    assert payload["generated_at"] > 0


class _EmptyBackend(_Backend):
    async def generate(self, prompt, *, intent=None, size_hint=""):
        self.calls += 1
        return []


class _GarbageBackend(_Backend):
    async def generate(self, prompt, *, intent=None, size_hint=""):
        self.calls += 1
        return [
            ImageResult(
                data=b"<html>not an image</html>",
                mime="image/png",
                ext="png",
                size="1024x1024",
                model="fake",
            )
        ]


def test_http_200_without_an_image_is_a_failure(plugin_module, tmp_path):
    backend = _EmptyBackend()
    plugin = _prepare(plugin_module, tmp_path, {"p1": backend})

    with pytest.raises(plugin_module.AcceptedThenFailedError, match="可用的图片"):
        asyncio.run(plugin._run_image_chain(_record(["p1"]), kind="generate"))

    row = plugin._stats.snapshot()[0]
    assert row["failures"] == 1
    assert row["successes"] == 0


def test_bytes_that_are_not_an_image_do_not_count_as_success(plugin_module, tmp_path):
    backend = _GarbageBackend()
    plugin = _prepare(plugin_module, tmp_path, {"p1": backend})

    with pytest.raises(plugin_module.AcceptedThenFailedError, match="可用的图片"):
        asyncio.run(plugin._run_image_chain(_record(["p1"]), kind="generate"))

    assert plugin._stats.snapshot()[0]["successes"] == 0


def test_video_url_must_be_fetchable(plugin_module, tmp_path):
    plugin = _prepare(plugin_module, tmp_path, {"p1": _Backend()})
    with pytest.raises(ValueError):
        asyncio.run(plugin._download_video(""))
    with pytest.raises(ValueError):
        asyncio.run(plugin._download_video("http://127.0.0.1:9/nope.mp4"))


@pytest.mark.parametrize("data", [b"\x89PNG", b"\x89PNG\r\n\x1a\n", b"GIF89a", b"RIFF0000WEBP"])
def test_truncated_image_signatures_are_rejected(plugin_module, data):
    assert not plugin_module._looks_like_image(data)


def test_valid_image_is_decodable(plugin_module):
    assert plugin_module._looks_like_image(_png())
    assert not plugin_module._looks_like_image(_png()[:40])


def test_gallery_failure_keeps_the_image_without_regenerating(plugin_module, tmp_path):
    backend = _Backend()
    plugin = _prepare(plugin_module, tmp_path, {"p1": backend})

    async def fail_save(*args, **kwargs):
        raise OSError("disk full")

    plugin._gallery.save_image = fail_save
    result = asyncio.run(plugin._run_image_chain(_record(["p1"]), kind="generate"))
    # 图到手就算成功：不再换服务商重新生成，图落到临时目录继续发。
    assert backend.calls == 1
    assert len(result["media"]) == 1
    assert (tmp_path / "recovered").exists()
    row = plugin._stats.snapshot()[0]
    assert (row["attempts"], row["successes"], row["failures"]) == (1, 1, 0)


@pytest.mark.parametrize("download_ok", [True, False])
def test_video_success_requires_saved_media(plugin_module, tmp_path, download_ok):
    """视频已经生成后本地下载失败，不再换下一家重建（避免重复计费）。

    服务商侧已经产出并可能计费，换家等于再付一次钱；按用户 2026-12-03 的决定直接停链。
    """
    plugin = _prepare(plugin_module, tmp_path, {"p1": _Backend()})
    generated = []

    async def generate(*args, **kwargs):
        generated.append(kwargs)
        return SimpleNamespace(url="https://example.com/clip.mp4", model="m", size="720p", duration=5)

    async def download(url, provider_id=""):
        if not download_ok:
            raise ValueError("invalid video")
        path = tmp_path / "clip.mp4"
        path.write_bytes(b"saved")
        return path

    plugin._registry.get_video_backend = lambda pid: SimpleNamespace(generate_video=generate)
    plugin._download_video = download
    if download_ok:
        result = asyncio.run(plugin._run_video(_record(["p1"])))
        assert result["media"] == [str(tmp_path / "clip.mp4")]
        assert not result["url"]
    else:
        # 链上留了第二家：第一家已经生成过，本地保存失败就停链，不再让第二家重建。
        with pytest.raises(plugin_module.StopProviderChain, match="不会换下一家"):
            asyncio.run(plugin._run_video(_record(["p1", "p2"])))
        assert len(generated) == 1
    row = plugin._stats.snapshot()[0]
    assert row["successes"] == int(download_ok)
    assert row["failures"] == int(not download_ok)


def test_a_corrupt_stats_file_is_reported_instead_of_vanishing(tmp_path, caplog):
    import logging

    (tmp_path / "provider_stats.json").write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        stats = ProviderStats(tmp_path)
    assert stats.snapshot() == []
    assert any("服务商统计读取失败" in item.getMessage() for item in caplog.records)

@pytest.mark.parametrize("broken", [{"attempts": "bad"}, {"latencies": 5},
                                    {"latencies": ["NaN"]}, {"cooling_until": "Infinity"}])
def test_corrupt_stats_row_does_not_break_initialization(tmp_path, broken):
    (tmp_path / "provider_stats.json").write_text(json.dumps({"providers": {
        "broken": broken, "good": {"attempts": 1, "successes": 1}
    }}), encoding="utf-8")
    stats = ProviderStats(tmp_path)
    assert [row["id"] for row in stats.snapshot()] == ["good"]


@pytest.mark.parametrize("payload", [{"media": ["clip.mp4"]}, {"url": "https://example.com/old.mp4"}])
def test_video_notification_matches_framework_constructor(plugin_module, tmp_path, payload):
    plugin = _prepare(plugin_module, tmp_path, {"p1": _Backend()})
    plugin._ready = True
    sent = []

    async def send(sid, chain):
        sent.extend(chain)

    async def publish(*args, **kwargs):
        return True

    plugin._safe_send = send
    plugin._publish_notification = publish
    record = _record(["p1"])
    record.status = "succeeded"
    record.result = json.dumps(payload)
    asyncio.run(plugin._on_task_finished(record))
    assert len(sent) == 1
    assert sent[0].kw["file"] == (payload.get("url") or payload["media"][0])


def test_finished_notification_carries_text_only(plugin_module, tmp_path):
    """图片直接投递，通知轮只交文字事实：图上不上模型那一轮。"""
    plugin = _prepare(plugin_module, tmp_path, {"p1": _Backend()})
    plugin._ready = True
    sent, notifications = [], []

    async def send(sid, chain):
        sent.extend(chain)
        return DeliveryResult(True, 1, sent=len(chain), total=len(chain))

    async def publish(record, elements, template, facts, **kwargs):
        notifications.append((record.task_id, list(elements), dict(facts)))
        return True

    plugin._safe_send = send
    plugin._publish_notification = publish
    record = _record(["p1"])
    record.status = "succeeded"
    record.result = json.dumps({"media": ["a.png", "b.png"], "refs": ["img-1", "img-2"], "count": 2})
    asyncio.run(plugin._on_task_finished(record))

    assert [type(item).__name__ for item in sent] == ["Image", "Image"]
    assert len(notifications) == 1
    _, elements, facts = notifications[0]
    assert [type(item).__name__ for item in elements] == ["Text"]
    assert facts["count"] == "2" and facts["status"] == "succeeded"
    # 提示词和尺寸不再进通知轮：模型看不到图，给了提示词只会照着描绘一遍。
    assert "prompt" not in facts and "final_prompt" not in facts
    assert "size" not in facts and "model" not in facts
    assert facts.get("sent_count") == "2"


def test_delivery_hint_forbids_describing_the_picture(plugin_module):
    """通知轮看不到图，提示里必须明确禁止描述画面。"""
    hint = plugin_module._delivery_hint(
        {"status": "succeeded", "count": "10", "sent_count": "10"}
    )
    assert "不要描述画面" in hint
    assert "不要调用任何工具" in hint


class _SafetyBackend(_Backend):
    """审核拒绝：内容问题也换下一家试，但不记这家失败。"""

    async def generate(self, prompt, *, intent=None, size_hint="", **kwargs):
        self.calls += 1
        raise RuntimeError("HTTP 400: content_policy_violation")


def test_safety_rejection_falls_back_to_next_provider_without_cooling_the_blocked_one(
    plugin_module, tmp_path
):
    blocked = _SafetyBackend()
    spare = _Backend()
    plugin = _prepare(plugin_module, tmp_path, {"blocked": blocked, "spare": spare})

    result = asyncio.run(
        plugin._run_image_chain(_record(["blocked", "spare"]), kind="generate")
    )

    assert blocked.calls == 1
    assert spare.calls == 1
    assert result["media"]
    assert result["provider"] == "spare"
    # 内容问题不是服务商故障：被拦的那家不记失败、不进冷却。
    rows = {row["id"]: row for row in plugin._stats.snapshot()}
    assert "blocked" not in rows
    assert rows["spare"]["successes"] == 1


class _VideoBackend:
    """能正常交回视频地址的服务商。"""

    def __init__(self):
        self.calls = 0

    async def generate_video(self, prompt, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            url="https://example.com/clip.mp4", model="m", size="720p", duration=5
        )


class _SafetyVideoBackend(_VideoBackend):
    """视频审核拒绝：内容问题不停链，也不记这家失败。"""

    async def generate_video(self, prompt, **kwargs):
        self.calls += 1
        raise RuntimeError("HTTP 400: content_policy_violation")


class _BrokenVideoBackend(_VideoBackend):
    def __init__(self, message):
        super().__init__()
        self.message = message

    async def generate_video(self, prompt, **kwargs):
        self.calls += 1
        raise RuntimeError(self.message)


def _video_plugin(plugin_module, tmp_path, backends):
    plugin = _prepare(plugin_module, tmp_path, {pid: _Backend() for pid in backends})
    plugin._registry.get_video_backend = lambda pid: backends[pid]
    return plugin


def test_video_safety_rejection_continues_to_next_provider(plugin_module, tmp_path):
    """安全拦截不拦链：第一家被审了继续换下一家，且不记第一家失败。"""
    blocked = _SafetyVideoBackend()
    spare = _VideoBackend()
    plugin = _video_plugin(plugin_module, tmp_path, {"blocked": blocked, "spare": spare})
    saved = tmp_path / "clip.mp4"
    saved.write_bytes(b"saved")

    async def download(url, provider_id=""):
        return saved

    plugin._download_video = download
    result = asyncio.run(plugin._run_video(_record(["blocked", "spare"])))

    assert blocked.calls == 1
    assert spare.calls == 1
    assert result["provider"] == "spare"
    assert result["media"] == [str(saved)]
    rows = {row["id"]: row for row in plugin._stats.snapshot()}
    assert "blocked" not in rows
    assert rows["spare"]["successes"] == 1


def test_video_chain_reports_all_providers_failed(plugin_module, tmp_path):
    """整条视频链都失败才报错，并把最后一条错误带上。"""
    first = _BrokenVideoBackend("HTTP 500: boom")
    second = _BrokenVideoBackend("HTTP 401: bad key")
    plugin = _video_plugin(plugin_module, tmp_path, {"first": first, "second": second})

    with pytest.raises(RuntimeError, match="所有服务商均失败") as info:
        asyncio.run(plugin._run_video(_record(["first", "second"])))

    assert first.calls == 1
    assert second.calls == 1
    assert "HTTP 401" in str(info.value)
    rows = {row["id"]: row for row in plugin._stats.snapshot()}
    assert rows["first"]["failures"] == 1
    assert rows["second"]["failures"] == 1


class _PickyBackend(_Backend):
    """后端不认 quality，其余参数照收。"""

    def __init__(self):
        super().__init__()
        self.extras = []

    async def generate(self, prompt, *, intent=None, size_hint="", extra=None):
        self.calls += 1
        self.extras.append(dict(extra or {}))
        if extra and "quality" in extra:
            raise RuntimeError("HTTP 400: unknown parameter 'quality'")
        return [
            ImageResult(data=_png(), mime="image/png", ext="png", size="1024x1024", model="fake")
        ]


def test_rejected_parameter_is_dropped_then_remembered(plugin_module, tmp_path):
    backend = _PickyBackend()
    plugin = _prepare(plugin_module, tmp_path, {"p1": backend})
    record = _record(["p1"])
    record.extra["image_params"] = {"quality": "high", "output_format": "png"}

    result = asyncio.run(plugin._run_image_chain(record, kind="generate"))

    assert result["provider"] == "p1"
    assert backend.calls == 2
    assert backend.extras[0] == {"quality": "high", "output_format": "png"}
    assert backend.extras[1] == {"output_format": "png"}
    assert plugin._tiers.dropped("p1") == {"quality"}

    again = _record(["p1"])
    again.extra["image_params"] = {"quality": "high", "output_format": "png"}
    asyncio.run(plugin._run_image_chain(again, kind="generate"))

    # 记住之后第一次就只发剩下的参数。
    assert backend.calls == 3
    assert backend.extras[2] == {"output_format": "png"}


def test_unknown_parameter_problem_without_a_known_knob_is_not_retried(
    plugin_module, tmp_path
):

    class _Opaque(_Backend):
        async def generate(self, prompt, *, intent=None, size_hint="", extra=None):
            self.calls += 1
            raise RuntimeError("HTTP 400: bad request")

    backend = _Opaque()
    plugin = _prepare(plugin_module, tmp_path, {"p1": backend})
    record = _record(["p1"])
    record.extra["image_params"] = {"quality": "high"}

    with pytest.raises(plugin_module.AcceptedThenFailedError):
        asyncio.run(plugin._run_image_chain(record, kind="generate"))

    assert backend.calls == 1
    assert plugin._tiers.dropped("p1") == set()


def test_rate_limited_failures_are_labelled_for_the_user(plugin_module, tmp_path):
    class _Busy(_Backend):
        async def generate(self, prompt, *, intent=None, size_hint="", **kwargs):
            self.calls += 1
            raise RuntimeError("HTTP 429: rate limit exceeded")

    plugin = _prepare(plugin_module, tmp_path, {"p1": _Busy()})

    with pytest.raises(plugin_module.AcceptedThenFailedError):
        asyncio.run(plugin._run_image_chain(_record(["p1"]), kind="generate"))

    assert plugin._error_kind("HTTP 429: rate limit exceeded") == "限流"
    assert plugin._error_kind("HTTP 400: content_policy_violation") == "安全拦截"

@pytest.mark.parametrize(
    "message",
    [
        "HTTP 400: content_policy_violation; moderation is not supported",
        "HTTP 500: unknown parameter 'quality'",
        "HTTP 429: unsupported parameter 'quality'",
        "HTTP 401: unknown parameter 'quality'",
        "HTTP 400: bad request; quality=high",
    ],
)
def test_non_parameter_failures_do_not_teach_a_tier(plugin_module, tmp_path, message):
    class Rejecting(_Backend):
        async def generate(self, prompt, *, intent=None, size_hint="", extra=None):
            self.calls += 1
            raise RuntimeError(message)

    backend = Rejecting()
    plugin = _prepare(plugin_module, tmp_path, {"p1": backend})
    record = _record(["p1"])
    record.extra["image_params"] = {"quality": "high", "moderation": "low"}

    with pytest.raises(plugin_module.StopProviderChain):
        asyncio.run(plugin._run_image_chain(record, kind="generate"))

    assert backend.calls == 1
    assert plugin._tiers.dropped("p1") == set()


@pytest.mark.parametrize("kind", ["generate", "edit"])
def test_result_records_only_the_parameters_that_were_sent(plugin_module, tmp_path, kind):
    class Capturing(_PickyBackend):
        async def edit(self, prompt, images, *, intent=None, size_hint="", extra=None):
            self.images = list(images)
            return await self.generate(prompt, intent=intent, size_hint=size_hint, extra=extra)

    backend = Capturing()
    plugin = _prepare(plugin_module, tmp_path, {"p1": backend})
    record = _record(["p1"])
    record.extra["image_params"] = {"quality": "high", "output_format": "png"}
    record.extra["final_prompt"] = "the actual final prompt"
    result = asyncio.run(plugin._run_image_chain(record, kind=kind, images=[]))

    assert result["effective_image_params"] == {"output_format": "png"}
    assert record.extra["image_params"] == {"quality": "high", "output_format": "png"}
    assert result["final_prompt"] == "the actual final prompt"
    assert result["model"] == "fake"
    # 尺寸按实际像素记账：夹具产图只有 2x2，服务商声明的 1024x1024 只是请求值。
    assert result["size"] == "2x2"


def test_batch_preserves_per_item_audit_after_persistence(plugin_module, tmp_path):
    from core.task_store import TaskStore

    plugin = _prepare(plugin_module, tmp_path, {})
    store = TaskStore(tmp_path)
    plugin._store = store
    record = store.create(
        kind="generate_image_batch",
        sid="s1",
        prompt="batch",
        extra={"prompts": ["cat", "dog", "failed item"]},
    )

    async def run_image(sub, *, kind, images=None, execution=None):
        index = int(sub.task_id.rsplit("-", 1)[1])
        if index == 2:
            raise RuntimeError("HTTP 400: rejected")
        return {
            "provider": f"provider-{index}",
            "model": f"model-{index}",
            "size": f"size-{index}",
            "final_prompt": f"final-{sub.prompt}",
            "effective_image_params": {"n": index + 1},
            "output": f"output-{index}",
            "media": [f"gallery/{index}.png"],
            "refs": [f"img-{index}"],
        }

    plugin._run_image_chain = run_image
    try:
        result = asyncio.run(plugin._run_batch(record))
        store.set_result(record.task_id, json.dumps(result))
        persisted = json.loads(store.get(record.task_id).result)
        assert len(persisted["items"]) == 3
        for index in (0, 1):
            item = persisted["items"][index]
            assert item["index"] == index
            assert item["state"] == "done"
            assert item["provider"] == f"provider-{index}"
            assert item["model"] == f"model-{index}"
            assert item["effective_image_params"] == {"n": index + 1}
            assert item["output"] == f"output-{index}"
            assert item["final_prompt"] == f"final-{item['prompt']}"
            assert item["finished_at"] >= item["started_at"] > 0
        failed = persisted["items"][2]
        assert failed["state"] == "failed"
        assert "rejected" in failed["error"]
        assert failed["final_prompt"] == "failed item"
    finally:
        store.close()

@pytest.mark.parametrize(
    "message",
    [
        "HTTP 400: unknown parameter 'moderation'",
        "HTTP 400: moderation字段不支持",
    ],
)
def test_only_an_explicit_moderation_parameter_rejection_can_teach_a_tier(
    plugin_module, tmp_path, message,
):
    class PickyModeration(_PickyBackend):
        async def generate(self, prompt, *, intent=None, size_hint="", extra=None):
            self.calls += 1
            self.extras.append(dict(extra or {}))
            if extra and "moderation" in extra:
                raise RuntimeError(message)
            return [ImageResult(
                data=_png(), mime="image/png", ext="png", size="1024x1024", model="fake",
            )]

    backend = PickyModeration()
    plugin = _prepare(plugin_module, tmp_path, {"p1": backend})
    record = _record(["p1"])
    record.extra["image_params"] = {"moderation": "low", "n": 1}
    result = asyncio.run(plugin._run_image_chain(record, kind="generate"))
    assert backend.calls == 2
    assert backend.extras == [{"moderation": "low", "n": 1}, {"n": 1}]
    assert plugin._tiers.dropped("p1") == {"moderation"}
    assert result["effective_image_params"] == {"n": 1}
    assert record.extra["image_params"] == {"moderation": "low", "n": 1}
