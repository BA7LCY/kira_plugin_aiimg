"""统一模型路由与快照的集成检查：只用模拟对象。

1.0 之后功能链的每一项都是「连接 + 模型行」，不再有 @root 和连接默认指针；
空链就是默认链路，按服务商顺序把所有可用模型行依次排上。本文件只保留
这些仍然存在的语义，旧预设/默认指针的用例已随 1.0 删除。
"""
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest

from test_plugin_lifecycle import (  # noqa: F401
    _Ctx, _PersonaMgr, _Registry, _config, _message_event, _ready_plugin,
    _ref_file, _tool_event, plugin_module,
)

FEATURES = (
    "generate_image", "edit_image", "generate_selfie",
    "generate_image_batch", "generate_video",
)
ENTRIES = ("image", "batch", "edit", "selfie", "legacy-selfie", "video")
ENTRY_FEATURE = {
    "image": "generate_image", "batch": "generate_image_batch", "edit": "edit_image",
    "selfie": "generate_selfie", "legacy-selfie": "generate_selfie", "video": "generate_video",
}
# 四个模拟连接各自的模型行；A/B/C 共用别名，D 是无关模型。
MODEL = {"A": "101", "B": "102", "C": "103", "D": "104"}
ALIAS = {"A": "Shared model", "B": "Shared model", "C": "Shared model", "D": "Unrelated model"}
CHAIN_ORDER = {
    "generate_image": ("C", "A", "C"),
    "generate_image_batch": ("C", "A", "C"),
    "edit_image": ("A", "B", "A"),
    "generate_selfie": ("C", "B", "C"),
    "generate_video": ("B", "C", "B"),
}
# 同名组顺序 = 链路顺序优先，其余按连接顺序。
GROUP_ORDER = {
    "generate_image": ("C", "A", "B"),
    "generate_image_batch": ("C", "A", "B"),
    "edit_image": ("A", "B", "C"),
    "generate_selfie": ("C", "B", "A"),
    "generate_video": ("B", "C", "A"),
}


@pytest.fixture(autouse=True)
def _forbid_http(monkeypatch):
    request = AsyncMock(side_effect=AssertionError("This integration suite never sends HTTP"))
    monkeypatch.setattr(aiohttp.ClientSession, "_request", request)
    yield
    request.assert_not_awaited()


def _provider(provider_id, *, template="tensorart_tams", model=None, name=None):
    owner = {
        "id": provider_id, "template_key": template,
        "base_url": "https://fake.invalid", "api_keys": [f"unit-test-key-{provider_id}"],
        "default_size": "768x768",
        "models": [{"model": model or MODEL.get(provider_id, provider_id),
                    "name": name if name is not None else ALIAS.get(provider_id, provider_id)}],
    }
    if template == "tensorart_tams":
        owner["tams"] = {
            "video_model": "9001", "image": {"sdModel": "9000"}, "video": {"sdModel": "9001"},
        }
    return owner


def _model_config(chains=None, *, extra_providers=()):
    config = _config()
    config["providers"] = [_provider(pid) for pid in ("A", "B", "C", "D")] + list(extra_providers)
    config["chains"] = deepcopy(chains) if chains is not None else {
        feature: [
            {"provider": provider_id, "model": MODEL[provider_id], "output": "1:1"}
            for provider_id in CHAIN_ORDER[feature]
        ]
        for feature in FEATURES
    }
    config["section_features"]["video_enabled"] = True
    return config


class _ModelRegistry(_Registry):
    def __init__(self, config, *, no_key=(), unavailable=()):
        owners = config["providers"]
        ids = [owner["id"] for owner in owners if owner["id"] not in unavailable]
        super().__init__(images=ids, videos=ids)
        self.settings = {}
        self.backends = {}
        self.backend_calls = []
        self.video_backend_calls = []
        for owner in owners:
            row = deepcopy(owner)
            row["api_keys"] = [] if owner["id"] in no_key else row["api_keys"]
            row["max_concurrent"] = 1
            row["extra_body"] = {}
            self.settings[owner["id"]] = SimpleNamespace(**row)
            self.backends[owner["id"]] = SimpleNamespace(
                settings=self.settings[owner["id"]], supports_edit=True,
                generate=AsyncMock(side_effect=AssertionError("Unscheduled fake image backend executed")),
                edit=AsyncMock(side_effect=AssertionError("Unscheduled fake edit backend executed")),
                generate_video=AsyncMock(side_effect=AssertionError("Unscheduled fake video backend executed")),
            )

    def get_settings(self, provider_id):
        return self.settings[provider_id]

    def get_backend(self, provider_id):
        self.backend_calls.append(provider_id)
        return self.backends[provider_id]

    def get_video_backend(self, provider_id):
        self.video_backend_calls.append(provider_id)
        return self.backends[provider_id]

    def list_settings(self):
        return [{"id": provider_id, "template_key": row.template_key} for provider_id, row in self.settings.items()]


def _static_plugin(module, tmp_path, config=None, **registry_options):
    config = _model_config() if config is None else config
    plugin = module.AIImagePlugin(_Ctx(tmp_path), config)
    plugin._registry = _ModelRegistry(config, **registry_options)
    return plugin


async def _admission_plugin(module, tmp_path, monkeypatch, config=None, **registry_options):
    plugin, data_dir = await _ready_plugin(module, tmp_path)
    config = _model_config() if config is None else config
    plugin.plugin_cfg = config
    plugin.ctx.persona_mgr = _PersonaMgr(str(_ref_file(data_dir / "persona.png")))
    plugin._registry = _ModelRegistry(config, **registry_options)
    plugin._debounce.configure(60.0)
    monkeypatch.setattr(plugin, "_submit", AsyncMock(return_value="fake-submitted"))
    monkeypatch.setattr(plugin, "_send_media", AsyncMock(side_effect=AssertionError("No platform sends are allowed")))
    monkeypatch.setattr(plugin, "_download_video", AsyncMock(side_effect=AssertionError("No video download is allowed")))
    return plugin, data_dir


def _plan_ids(items):
    return [(item["provider"], item.get("model") or "") for item in items]


def _snapshot(item):
    return item.get("model_options") or {}


def _named_text(provider, model):
    text = f"用 {str(provider or '').strip()} 画一只橘猫"
    if model:
        text += f"，模型用 {model}"
    return text


async def _call(plugin, module, data_dir, entry, provider="", model="", *, strict=None, **extra):
    # 原话里点名连接和模型，插件才肯保留工具传的值。
    text = _named_text(provider, model)
    kwargs = {"prompt": "测试模型路由", "provider": provider, "model": model}
    if strict is not None:
        kwargs["strict"] = strict
    kwargs.update(extra)
    if entry == "image":
        return await plugin.generate_image(_message_event(module, text=text), **kwargs)
    if entry == "batch":
        return await plugin.generate_image(_message_event(module, text=text), prompts=["第一张", "第二张"], **kwargs)
    if entry == "edit":
        photo = _ref_file(data_dir / "input.png")
        return await plugin.edit_image(_message_event(module, photo, text=text), image=str(photo), **kwargs)
    if entry == "selfie":
        return await plugin.edit_image(_message_event(module, text=text), selfie=True, **kwargs)
    if entry == "legacy-selfie":
        return await plugin.generate_selfie(_message_event(module, text=text), **kwargs)
    return await plugin.generate_video(_message_event(module, text=text), mode="text", **kwargs)


@pytest.mark.parametrize("entry", ENTRIES)
async def test_empty_chain_is_the_default_chain_over_every_model_row(plugin_module, tmp_path, monkeypatch, entry):
    plugin, data_dir = await _admission_plugin(plugin_module, tmp_path, monkeypatch, _model_config({}))
    try:
        result = json.loads(await _call(plugin, plugin_module, data_dir, entry))
        assert result["status"] == "accepted", result
        record = plugin._store.get(result["task_id"])
        expected = [(pid, MODEL[pid]) for pid in ("A", "B", "C", "D")]
        assert _plan_ids(record.extra["chain_items"]) == expected
        assert record.chain == [pid for pid, _ in expected]
        assert record.extra["model_selection"] == {"provider": "", "model": "", "strict": False}
        for item in record.extra["chain_items"]:
            assert _snapshot(item)["model"] == item["model"]
        plugin._submit.assert_awaited_once()
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("entry", ENTRIES)
async def test_configured_chain_keeps_its_rows_outputs_and_order(plugin_module, tmp_path, monkeypatch, entry):
    chains = {
        feature: [
            {"provider": "C", "model": MODEL["C"], "output": "768x768"},
            {"provider": "A", "model": MODEL["A"], "output": "1:1"},
            {"provider": "C", "model": MODEL["C"], "output": "768x768"},
        ]
        for feature in FEATURES
    }
    plugin, data_dir = await _admission_plugin(plugin_module, tmp_path, monkeypatch, _model_config(chains))
    before = deepcopy(plugin.plugin_cfg)
    try:
        result = json.loads(await _call(plugin, plugin_module, data_dir, entry))
        assert result["status"] == "accepted", result
        record = plugin._store.get(result["task_id"])
        assert _plan_ids(record.extra["chain_items"]) == [("C", MODEL["C"]), ("A", MODEL["A"])]
        assert [item["output"] for item in record.extra["chain_items"]] == ["768x768", "1:1"]
        assert record.chain == ["C", "A"]
        plugin._submit.assert_awaited_once()
        assert plugin.plugin_cfg == before
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("strict", (False, True))
async def test_named_alias_follows_chain_order_then_provider_order(plugin_module, tmp_path, monkeypatch, entry, strict):
    plugin, data_dir = await _admission_plugin(plugin_module, tmp_path, monkeypatch)
    feature = ENTRY_FEATURE[entry]
    try:
        result = json.loads(await _call(plugin, plugin_module, data_dir, entry, "", "Shared model", strict=strict))
        assert result["status"] == "accepted", result
        record = plugin._store.get(result["task_id"])
        expected = [(pid, MODEL[pid]) for pid in GROUP_ORDER[feature]]
        assert _plan_ids(record.extra["chain_items"]) == expected
        assert record.provider == expected[0][0]
        assert record.extra["model_selection"] == {"provider": "", "model": "Shared model", "strict": strict}
        for item in record.extra["chain_items"]:
            snapshot = _snapshot(item)
            assert snapshot["name"] == "Shared model"
            assert snapshot["model"] == item["model"]
            assert snapshot["preset_id"].startswith("model_")
            assert "unit-test-key-" not in json.dumps(snapshot)
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("entry", ENTRIES)
async def test_preferred_connection_moves_first_and_strict_single_locks_it(plugin_module, tmp_path, monkeypatch, entry):
    plugin, data_dir = await _admission_plugin(plugin_module, tmp_path, monkeypatch)
    feature = ENTRY_FEATURE[entry]
    outside = next(pid for pid in ("A", "B", "C", "D") if pid not in CHAIN_ORDER[feature])
    order = [outside] + [pid for pid in GROUP_ORDER[feature] if pid != outside]
    try:
        preferred = json.loads(await _call(plugin, plugin_module, data_dir, entry, outside, "Shared model"))
        assert preferred["status"] == "accepted", preferred
        record = plugin._store.get(preferred["task_id"])
        assert _plan_ids(record.extra["chain_items"]) == [(pid, MODEL[pid]) for pid in order]
        single = json.loads(await _call(plugin, plugin_module, data_dir, entry, outside, "Shared model", strict=True))
        assert single["status"] == "accepted", single
        assert _plan_ids(plugin._store.get(single["task_id"]).extra["chain_items"]) == [(outside, MODEL[outside])]
        assert single["task_id"] != preferred["task_id"]
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("entry", ENTRIES)
async def test_naming_only_a_connection_prefers_its_rows_then_falls_back_along_the_chain(plugin_module, tmp_path, monkeypatch, entry):
    plugin, data_dir = await _admission_plugin(plugin_module, tmp_path, monkeypatch)
    feature = ENTRY_FEATURE[entry]
    expected = [("B", MODEL["B"])] + [
        (pid, MODEL[pid]) for pid in dict.fromkeys(CHAIN_ORDER[feature]) if pid != "B"
    ]
    try:
        result = json.loads(await _call(plugin, plugin_module, data_dir, entry, "B", ""))
        assert result["status"] == "accepted", result
        record = plugin._store.get(result["task_id"])
        assert _plan_ids(record.extra["chain_items"]) == expected
        assert record.extra["model_selection"] == {"provider": "B", "model": "", "strict": False}
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("failure", ("unknown-model", "no-key", "missing-provider", "strict-without-name"))
async def test_unusable_named_target_denies_instead_of_falling_back(plugin_module, tmp_path, monkeypatch, entry, failure):
    registry_options = {}
    provider, model, strict = "", "Shared model", None
    if failure == "unknown-model":
        model = "Not configured"
    elif failure == "no-key":
        registry_options["no_key"] = ("A", "B", "C")
    elif failure == "missing-provider":
        provider = "missing"
    else:
        provider, model, strict = "", "", True
    plugin, data_dir = await _admission_plugin(plugin_module, tmp_path, monkeypatch, **registry_options)
    try:
        result = json.loads(await _call(plugin, plugin_module, data_dir, entry, provider, model, strict=strict))
        assert result["status"] == "denied", result
        assert plugin._store.list_recent() == []
        plugin._submit.assert_not_awaited()
        for backend in plugin._registry.backends.values():
            backend.generate.assert_not_awaited()
            backend.edit.assert_not_awaited()
            backend.generate_video.assert_not_awaited()
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("entry", ENTRIES)
async def test_same_call_dedups_but_changed_row_parameters_do_not(plugin_module, tmp_path, monkeypatch, entry):
    plugin, data_dir = await _admission_plugin(plugin_module, tmp_path, monkeypatch)
    options = {"provider": "B", "model": "Shared model", "strict": True}
    try:
        first = json.loads(await _call(plugin, plugin_module, data_dir, entry, **options))
        repeated = json.loads(await _call(plugin, plugin_module, data_dir, entry, **options))
        assert first["status"] == repeated["status"] == "accepted"
        assert repeated["task_id"] == first["task_id"]
        assert repeated["state"] == "reused"
        owner = next(row for row in plugin.plugin_cfg["providers"] if row["id"] == "B")
        owner["models"][0]["params"] = '{"seed": 7}'
        changed = json.loads(await _call(plugin, plugin_module, data_dir, entry, **options))
        assert changed["status"] == "accepted", changed
        assert changed["task_id"] != first["task_id"]
        assert len(plugin._store.list_recent()) == 2
        assert plugin._submit.await_count == 2
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("entry", ENTRIES)
async def test_retry_without_a_new_selection_reuses_the_frozen_plan(plugin_module, tmp_path, monkeypatch, entry):
    plugin, data_dir = await _admission_plugin(plugin_module, tmp_path, monkeypatch)
    try:
        first = json.loads(await _call(plugin, plugin_module, data_dir, entry, "B", "Shared model", strict=True))
        assert first["status"] == "accepted", first
        source = plugin._store.get(first["task_id"])
        frozen = deepcopy(source.extra["chain_items"])
        selection = deepcopy(source.extra["model_selection"])
        plugin._store.set_error(source.task_id, "fake failure before any generation")
        for owner in plugin.plugin_cfg["providers"]:
            owner["models"][0]["model"] = "777"
            owner["models"][0]["name"] = f"Renamed {owner['id']}"
        plugin.plugin_cfg["chains"] = {feature: ["D"] for feature in FEATURES}
        retry = json.loads(await _call(plugin, plugin_module, data_dir, entry, "", "", retry_last=True,
                                       feedback="沿用上次的目标，不要重新选"))
        assert retry["status"] == "accepted", retry
        record = plugin._store.get(retry["task_id"])
        assert record.task_id != source.task_id
        assert record.extra["retry_of"] == source.task_id
        assert record.extra["chain_items"] == frozen
        assert record.extra["model_selection"] == selection
        assert "D" not in record.chain
        assert plugin._store.get(source.task_id).extra["chain_items"] == frozen
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("kind", ("generate", "edit"))
async def test_backend_receives_a_private_copy_of_the_frozen_snapshot(plugin_module, tmp_path, monkeypatch, kind):
    plugin, data_dir = await _admission_plugin(plugin_module, tmp_path, monkeypatch)
    entry = "edit" if kind == "edit" else "image"
    try:
        result = json.loads(await _call(plugin, plugin_module, data_dir, entry, "B", "Shared model", strict=True))
        assert result["status"] == "accepted", result
        record = plugin._store.get(result["task_id"])
        model_options = record.extra["chain_items"][0]["model_options"]
        expected = deepcopy(model_options)
        config_before = deepcopy(plugin.plugin_cfg)
        settings_before = deepcopy(vars(plugin._registry.get_settings("B")))
        received = []

        async def fake_backend(*args, **kwargs):
            received.append(deepcopy(kwargs["model_options"]))
            assert kwargs["model_options"] is not model_options
            assert kwargs["model_options"]["parameters"] is not model_options["parameters"]
            kwargs["model_options"]["parameters"]["tams"]["seed"] = 888
            kwargs["model_options"]["features"].clear()
            return []

        backend = plugin._registry.backends["B"]
        monkeypatch.setattr(backend, "edit" if kind == "edit" else "generate", AsyncMock(side_effect=fake_backend))
        images = [_ref_file(data_dir / "backend-reference.png")] if kind == "edit" else None
        await plugin._call_image_backend(
            "B", backend, record, kind=kind, images=images,
            intent=plugin_module.OutputIntent(), image_params={"quality": "high"},
            model_options=model_options,
        )
        assert received == [expected]
        assert model_options == expected
        assert plugin._store.get(record.task_id).extra["chain_items"][0]["model_options"] == expected
        assert plugin.plugin_cfg == config_before
        assert vars(plugin._registry.get_settings("B")) == settings_before
        plugin._send_media.assert_not_awaited()
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("selection", ("unpointed", "group"))
async def test_runner_uses_each_frozen_target_once_in_order(plugin_module, tmp_path, monkeypatch, selection):
    plugin, data_dir = await _admission_plugin(plugin_module, tmp_path, monkeypatch)
    provider = ""
    model = "" if selection == "unpointed" else "Shared model"
    # 没点名时走配置里的功能链（默认 _model_config 是 C→A→C，同一个连接只算一次）。
    expected = (
        [("C", MODEL["C"]), ("A", MODEL["A"])]
        if selection == "unpointed"
        else [(pid, MODEL[pid]) for pid in GROUP_ORDER["generate_image"]]
    )
    try:
        result = json.loads(await _call(plugin, plugin_module, data_dir, "image", provider, model))
        assert result["status"] == "accepted", result
        record = plugin._store.get(result["task_id"])
        frozen = deepcopy(record.extra["chain_items"])
        assert _plan_ids(frozen) == expected
        attempted = []

        for provider_id, backend in plugin._registry.backends.items():
            async def fake_generate(*args, _provider_id=provider_id, **kwargs):
                attempted.append((_provider_id, (kwargs.get("model_options") or {})["model"]))
                raise ConnectionError("fake-only pre-create outage")

            monkeypatch.setattr(backend, "generate", AsyncMock(side_effect=fake_generate))

        with pytest.raises(plugin_module.AcceptedThenFailedError, match="所有服务商均失败"):
            await plugin._run_image_chain(record, kind="generate")
        assert attempted == expected
        assert plugin._registry.backend_calls == [pid for pid, _ in expected]
        assert record.extra["chain_items"] == frozen
        assert plugin._store.get(record.task_id).extra["chain_items"] == frozen
        plugin._send_media.assert_not_awaited()
    finally:
        await plugin.terminate()


async def test_uncertain_create_continues_without_repeating_a_provider(
    plugin_module, tmp_path, monkeypatch
):
    """结果不确定也只算这一家失败：照用户口径继续换下一家，但同一家不会重复请求。"""
    plugin, data_dir = await _admission_plugin(plugin_module, tmp_path, monkeypatch)
    try:
        result = json.loads(await _call(plugin, plugin_module, data_dir, "image", "", "Shared model"))
        assert result["status"] == "accepted", result
        record = plugin._store.get(result["task_id"])
        frozen = deepcopy(record.extra["chain_items"])
        attempted = []

        for provider_id, backend in plugin._registry.backends.items():
            async def fake_generate(*args, _provider_id=provider_id, **kwargs):
                attempted.append((_provider_id, deepcopy(kwargs["model_options"])))
                raise plugin_module.StopProviderChain("fake uncertain create")

            monkeypatch.setattr(backend, "generate", AsyncMock(side_effect=fake_generate))

        with pytest.raises(plugin_module.AcceptedThenFailedError, match="所有服务商均失败"):
            await plugin._run_image_chain(record, kind="generate")
        expected = [item["provider"] for item in frozen]
        assert [pid for pid, _ in attempted] == expected
        assert len(set(expected)) == len(expected)
        assert [options for _, options in attempted] == [item["model_options"] for item in frozen]
        assert record.extra["chain_items"] == frozen
        plugin._send_media.assert_not_awaited()
    finally:
        await plugin.terminate()


@pytest.mark.parametrize("damage", ("missing-name", "null-envelope", "wrong-model"))
async def test_corrupt_frozen_snapshot_fails_without_any_backend_call(plugin_module, tmp_path, monkeypatch, damage):
    plugin, data_dir = await _admission_plugin(plugin_module, tmp_path, monkeypatch)
    try:
        result = json.loads(await _call(plugin, plugin_module, data_dir, "image", "B", "Shared model"))
        assert result["status"] == "accepted", result
        record = plugin._store.get(result["task_id"])
        frozen = deepcopy(record.extra["chain_items"])
        damaged = deepcopy(record)
        # 每一项都坏：快照坏了就当这一家失败跳过，不能偷偷回退到实时配置，
        # 最终仍要明确报「所有服务商均失败」。
        for item in damaged.extra["chain_items"]:
            if damage == "missing-name":
                item["model_options"].pop("name")
            elif damage == "null-envelope":
                item["model_options"] = None
            else:
                item["model_options"]["model"] = "999"
        with pytest.raises(plugin_module.AcceptedThenFailedError, match="所有服务商均失败"):
            await plugin._run_image_chain(damaged, kind="generate")
        for backend in plugin._registry.backends.values():
            backend.generate.assert_not_awaited()
            backend.edit.assert_not_awaited()
            backend.generate_video.assert_not_awaited()
        assert plugin._store.get(record.task_id).extra["chain_items"] == frozen
        plugin._send_media.assert_not_awaited()
    finally:
        await plugin.terminate()


async def test_text_only_video_row_skips_the_opening_frame(plugin_module, tmp_path, monkeypatch):
    config = _model_config({"generate_video": [{"provider": "V", "model": "v1"}]})
    config["providers"].append(_provider("V", template="agnes_video", model="v1", name="Video model"))
    plugin, data_dir = await _admission_plugin(plugin_module, tmp_path, monkeypatch, config)
    try:
        result = json.loads(await _call(plugin, plugin_module, data_dir, "video", "V", "Video model", strict=True))
        assert result["status"] == "accepted", result
        record = plugin._store.get(result["task_id"])
        frozen = deepcopy(record.extra["chain_items"])
        received = []

        async def fake_video(*args, **kwargs):
            received.append(deepcopy(kwargs))
            # 上游已生成、只是本地下载失败：按用户口径停在这一家，不再换家重建。
            return SimpleNamespace(url="https://fake.invalid/text-only.mp4", model="v1", size="", duration="")

        monkeypatch.setattr(plugin._registry.backends["V"], "generate_video", AsyncMock(side_effect=fake_video))
        render = AsyncMock(side_effect=AssertionError("Text-only video must not render a first frame"))
        opening = AsyncMock(side_effect=AssertionError("Text-only video must not generate a first frame"))
        monkeypatch.setattr(plugin, "_render_video_frame", render)
        monkeypatch.setattr(plugin, "_video_opening_frame", opening)
        with pytest.raises(plugin_module.StopProviderChain, match="视频已生成"):
            await plugin._run_video(record)
        assert plugin._registry.video_backend_calls == ["V"]
        assert len(received) == 1
        assert received[0]["mode"] == "text"
        assert received[0]["images"] is None
        assert received[0]["last_frame"] is None
        assert received[0]["model_options"] == frozen[0]["model_options"]
        assert received[0]["model_options"]["video_modes"] == ["text"]
        assert record.extra["chain_items"] == frozen
        render.assert_not_awaited()
        opening.assert_not_awaited()
        plugin._download_video.assert_awaited_once()
        plugin._send_media.assert_not_awaited()
    finally:
        await plugin.terminate()


async def test_explicit_first_frame_is_passed_through_without_an_opener(plugin_module, tmp_path, monkeypatch):
    plugin, data_dir = await _admission_plugin(plugin_module, tmp_path, monkeypatch)
    try:
        source = _ref_file(data_dir / "native-first-frame.png")
        event = _message_event(plugin_module, source, text=_named_text("B", "Shared model"))
        result = json.loads(await plugin.generate_video(
            event, prompt="测试首帧", provider="B", model="Shared model", strict=True,
            image=str(source), mode="image",
        ))
        assert result["status"] == "accepted", result
        record = plugin._store.get(result["task_id"])
        frozen = deepcopy(record.extra["chain_items"])
        received = []

        async def fake_video(*args, **kwargs):
            received.append(deepcopy(kwargs))
            return SimpleNamespace(url="https://fake.invalid/first-frame.mp4", model="102", size="", duration="")

        monkeypatch.setattr(plugin._registry.backends["B"], "generate_video", AsyncMock(side_effect=fake_video))
        render = AsyncMock(return_value=None)
        opening = AsyncMock(side_effect=AssertionError("An explicit first frame must not request an opener"))
        monkeypatch.setattr(plugin, "_render_video_frame", render)
        monkeypatch.setattr(plugin, "_video_opening_frame", opening)
        with pytest.raises(plugin_module.StopProviderChain, match="视频已生成"):
            await plugin._run_video(record)
        assert plugin._registry.video_backend_calls == ["B"]
        assert len(received) == 1
        assert received[0]["images"] == [source]
        assert received[0]["last_frame"] is None
        assert received[0]["mode"] == "image"
        assert received[0]["model_options"] == frozen[0]["model_options"]
        assert received[0]["model_options"]["video_modes"] == ["text", "image", "keyframe", "reference"]
        render.assert_awaited_once_with(record, source, execution=None)
        opening.assert_not_awaited()
        plugin._download_video.assert_awaited_once()
        plugin._send_media.assert_not_awaited()
    finally:
        await plugin.terminate()


async def test_named_frame_edit_binds_the_model_row_snapshot(plugin_module, tmp_path, monkeypatch):
    config = _model_config()
    config["chains"]["edit_image"] = [{"provider": "B", "model": MODEL["B"]}]
    config.setdefault("section_studio", {})["selfie_video_frame_template"] = "Fake still for {prompt}"
    plugin, data_dir = await _admission_plugin(plugin_module, tmp_path, monkeypatch, config)
    try:
        result = json.loads(await _call(plugin, plugin_module, data_dir, "video", "B", "Shared model", strict=True))
        assert result["status"] == "accepted", result
        record = plugin._store.get(result["task_id"])
        frozen = deepcopy(record.extra["chain_items"])
        source = _ref_file(data_dir / "named-frame-edit.png")
        backend = plugin._registry.backends["B"]
        backend.supports_edit = False
        config_before = deepcopy(plugin.plugin_cfg)
        received = []

        async def fake_edit(*args, **kwargs):
            received.append(deepcopy(kwargs["model_options"]))
            kwargs["model_options"]["parameters"]["tams"]["seed"] = 999
            return []

        monkeypatch.setattr(backend, "edit", AsyncMock(side_effect=fake_edit))
        save_image = AsyncMock(side_effect=AssertionError("The fake frame edit returns no generated image"))
        monkeypatch.setattr(plugin._gallery, "save_image", save_image)
        assert await plugin._render_video_frame(record, source) is None
        backend.edit.assert_awaited_once()
        assert len(received) == 1
        assert received[0] == frozen[0]["model_options"]
        assert received[0]["preset_id"].startswith("model_")
        assert received[0]["name"] == "Shared model"
        assert record.extra["chain_items"] == frozen
        assert plugin.plugin_cfg == config_before
        save_image.assert_not_awaited()
        plugin._download_video.assert_not_awaited()
        plugin._send_media.assert_not_awaited()
    finally:
        await plugin.terminate()
