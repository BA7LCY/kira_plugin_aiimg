"""未点名时走默认链路；显式写下的链只走链里的目标，绝不追加别的服务商。"""
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest

from test_plugin_lifecycle import (  # noqa: F401
    _Ctx, _PersonaMgr, _Registry, _config, _ready_plugin, _ref_file, plugin_module,
)
from test_provider_selection import _call_entry

IDS = ("fair", "lh", "tams")
FEATURES = (
    "generate_image", "edit_image", "generate_selfie",
    "generate_image_batch", "generate_video",
)
ENTRIES = ("image", "batch", "edit", "selfie", "legacy-selfie", "video")
IMAGE_TEMPLATE = "openai_images"
VIDEO_TEMPLATE = "agnes_video"


@pytest.fixture(autouse=True)
def _forbid_http(monkeypatch):
    request = AsyncMock(side_effect=AssertionError("Strict admission suite never sends HTTP"))
    monkeypatch.setattr(aiohttp.ClientSession, "_request", request)
    yield
    request.assert_not_awaited()


class _ChainRegistry(_Registry):
    def __init__(self, *, no_key=()):
        super().__init__(images=IDS, videos=IDS)
        self.no_key = set(no_key)
        self.backend_calls = []

    def get_settings(self, provider_id):
        return SimpleNamespace(
            api_keys=[] if provider_id in self.no_key else ["unit-test-only"],
            template_key="",
        )

    def get_backend(self, provider_id):
        self.backend_calls.append(provider_id)
        return SimpleNamespace(supports_edit=True)


def _model(provider_id):
    return f"m-{provider_id}"


def _template(feature):
    """视频和图片用不同接口类型：模型行支持哪些功能由连接的接口类型决定。"""
    return VIDEO_TEMPLATE if feature == "generate_video" else IMAGE_TEMPLATE


def _chain_key(feature):
    """批量出图复用 generate_image 那条链，自己不是一个独立功能。"""
    return "generate_image" if feature == "generate_image_batch" else feature


def _feature_of(entry):
    return {
        "image": "generate_image",
        "batch": "generate_image_batch",
        "edit": "edit_image",
        "selfie": "generate_selfie",
        "legacy-selfie": "generate_selfie",
        "video": "generate_video",
    }[entry]


def _providers(template, override=None):
    override = dict(override or {})
    return [
        {
            "id": provider_id,
            "template_key": override.get(provider_id, template),
            "base_url": "https://strict-chain.invalid/v1",
            "api_keys": ["fixture-strict-chain"],
            "models": [{"model": _model(provider_id), "name": ""}],
        }
        for provider_id in IDS
    ]


def _link(provider_id, output=""):
    link = {"provider": provider_id, "model": _model(provider_id)}
    if output:
        link["output"] = output
    return link


def _targets(items):
    """只比（连接、画幅覆盖、模型）：链项还会带模型行快照，那是快照不是目标本身。"""
    return [(item.provider_id, item.output, item.model) for item in items]


def _plugin(module, tmp_path, feature, chains, *, providers_template=None, **registry_options):
    config = _config()
    config["chains"] = {_chain_key(feature): list(chains)}
    config["section_studio"] = {}
    config["section_features"] = dict(config.get("section_features") or {})
    config["section_features"]["video_enabled"] = True
    config["providers"] = _providers(_template(feature), providers_template)
    plugin = module.AIImagePlugin(_Ctx(tmp_path), config)
    plugin._registry = _ChainRegistry(**registry_options)
    return plugin


@pytest.mark.parametrize("feature", FEATURES)
def test_explicit_chain_never_appends_unselected_providers(plugin_module, tmp_path, feature):
    plugin = _plugin(plugin_module, tmp_path, feature, [_link("tams", "4K")])
    before = deepcopy(plugin.plugin_cfg)
    assert _targets(plugin._chain_for_feature(feature)) == [("tams", "4K", _model("tams"))]
    assert plugin.plugin_cfg == before


@pytest.mark.parametrize("feature", FEATURES)
def test_explicit_chain_keeps_order_and_output_of_usable_listed_providers(plugin_module, tmp_path, feature):
    plugin = _plugin(plugin_module, tmp_path, feature, [_link("tams", "4K"), _link("lh", "512x512")])
    assert _targets(plugin._chain_for_feature(feature)) == [
        ("tams", "4K", _model("tams")),
        ("lh", "512x512", _model("lh")),
    ]


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize(
    "raw, options",
    [
        pytest.param([{"provider": "missing", "model": "m-missing"}], {}, id="missing-provider"),
        pytest.param([{"provider": "tams", "model": "not-there"}], {}, id="missing-model"),
        pytest.param([_link("tams")], {"no_key": ("tams",)}, id="no-key"),
    ],
)
def test_explicit_unusable_chain_does_not_pick_another_default(plugin_module, tmp_path, feature, raw, options):
    plugin = _plugin(plugin_module, tmp_path, feature, raw, **options)
    assert plugin._chain_for_feature(feature) == []


@pytest.mark.parametrize("feature", ("edit_image", "generate_selfie"))
def test_non_editing_provider_does_not_escape_an_explicit_chain(plugin_module, tmp_path, feature):
    """只写了一个不能改图的连接时，不会偷偷改用别的家。"""
    plugin = _plugin(
        plugin_module, tmp_path, feature, [_link("tams")],
        providers_template={"tams": VIDEO_TEMPLATE},
    )
    assert plugin._chain_for_feature(feature) == []


@pytest.mark.parametrize("feature", FEATURES)
def test_empty_chain_falls_back_to_the_configured_provider_order(plugin_module, tmp_path, feature):
    """空链不是「没有目标」：按服务商顺序把可用模型行依次试一遍。"""
    plugin = _plugin(plugin_module, tmp_path, feature, [])
    assert _targets(plugin._chain_for_feature(feature)) == [
        (provider_id, "", _model(provider_id)) for provider_id in IDS
    ]


def test_empty_selfie_chain_uses_its_own_default_not_the_edit_chain(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path, "generate_selfie", [])
    plugin.plugin_cfg["chains"]["edit_image"] = [_link("tams")]
    assert [item.provider_id for item in plugin._selfie_chain()] == list(IDS)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("provider", ("", "fair"))
async def test_real_admission_keeps_explicit_chain_and_prioritizes_named_connection(
    plugin_module, tmp_path, entry, provider,
):
    feature = _feature_of(entry)
    plugin, data_dir = await _ready_plugin(plugin_module, tmp_path)
    plugin.ctx.persona_mgr = _PersonaMgr(str(_ref_file(data_dir / "persona.png")))
    plugin.plugin_cfg["section_features"]["video_enabled"] = True
    plugin.plugin_cfg["providers"] = _providers(_template(feature))
    plugin.plugin_cfg["chains"] = {
        _chain_key(name): [_link("tams", "512x512")] for name in FEATURES
    }
    plugin._registry = _ChainRegistry()
    plugin._submit = AsyncMock()
    plugin._send_media = AsyncMock(side_effect=AssertionError("No real session sends in chain admission"))
    plugin._download_video = AsyncMock(side_effect=AssertionError("No real video downloads in chain admission"))
    try:
        result = json.loads(await _call_entry(plugin, plugin_module, data_dir, entry, provider))
        assert result["status"] == "accepted", result
        plugin._submit.assert_awaited_once()
        record = plugin._submit.await_args.args[0]
        expected = [provider, "tams"] if provider else ["tams"]
        assert record.chain == expected
        assert record.provider == expected[0]
        assert [item["provider"] for item in record.extra["chain_items"]] == expected
        assert record.extra["chain_items"][-1]["output"] == "512x512"
    finally:
        await plugin.terminate()
        plugin._send_media.assert_not_awaited()
        plugin._download_video.assert_not_awaited()


@pytest.mark.parametrize("entry", ENTRIES)
async def test_real_admission_empty_chain_goes_to_the_default_order(plugin_module, tmp_path, entry):
    """空链不拦人：没说用谁就按服务商顺序来。"""
    feature = _feature_of(entry)
    plugin, data_dir = await _ready_plugin(plugin_module, tmp_path)
    plugin.ctx.persona_mgr = _PersonaMgr(str(_ref_file(data_dir / "persona.png")))
    plugin.plugin_cfg["section_features"]["video_enabled"] = True
    plugin.plugin_cfg["providers"] = _providers(_template(feature))
    plugin.plugin_cfg["chains"] = {_chain_key(name): [] for name in FEATURES}
    plugin._registry = _ChainRegistry()
    plugin._submit = AsyncMock()
    plugin._send_media = AsyncMock(side_effect=AssertionError("No real session sends in chain admission"))
    plugin._download_video = AsyncMock(side_effect=AssertionError("No real video downloads in chain admission"))
    try:
        result = json.loads(await _call_entry(plugin, plugin_module, data_dir, entry, ""))
        assert result["status"] == "accepted", result
        plugin._submit.assert_awaited_once()
        record = plugin._submit.await_args.args[0]
        assert record.chain == list(IDS)
    finally:
        await plugin.terminate()
        plugin._send_media.assert_not_awaited()
        plugin._download_video.assert_not_awaited()


@pytest.mark.parametrize("entry", ENTRIES)
async def test_real_admission_empty_chain_puts_a_named_connection_first(plugin_module, tmp_path, entry):
    """空链也听点名：说了某一家就先走那一家，剩下的还留着兜底。"""
    feature = _feature_of(entry)
    plugin, data_dir = await _ready_plugin(plugin_module, tmp_path)
    plugin.ctx.persona_mgr = _PersonaMgr(str(_ref_file(data_dir / "persona.png")))
    plugin.plugin_cfg["section_features"]["video_enabled"] = True
    plugin.plugin_cfg["providers"] = _providers(_template(feature))
    plugin.plugin_cfg["chains"] = {_chain_key(name): [] for name in FEATURES}
    plugin._registry = _ChainRegistry()
    plugin._submit = AsyncMock()
    plugin._send_media = AsyncMock(side_effect=AssertionError("No real session sends in chain admission"))
    plugin._download_video = AsyncMock(side_effect=AssertionError("No real video downloads in chain admission"))
    try:
        result = json.loads(await _call_entry(plugin, plugin_module, data_dir, entry, "tams"))
        assert result["status"] == "accepted", result
        plugin._submit.assert_awaited_once()
        record = plugin._submit.await_args.args[0]
        assert record.chain == ["tams", "fair", "lh"]
        assert record.provider == "tams"
    finally:
        await plugin.terminate()
        plugin._send_media.assert_not_awaited()
        plugin._download_video.assert_not_awaited()


@pytest.mark.parametrize("entry", ENTRIES)
async def test_real_admission_empty_chain_with_strict_only_uses_the_named_connection(
    plugin_module, tmp_path, entry,
):
    """说了「只用某一家」就只走那一家：strict 不追加兜底。"""
    feature = _feature_of(entry)
    plugin, data_dir = await _ready_plugin(plugin_module, tmp_path)
    plugin.ctx.persona_mgr = _PersonaMgr(str(_ref_file(data_dir / "persona.png")))
    plugin.plugin_cfg["section_features"]["video_enabled"] = True
    plugin.plugin_cfg["providers"] = _providers(_template(feature))
    plugin.plugin_cfg["chains"] = {_chain_key(name): [] for name in FEATURES}
    plugin._registry = _ChainRegistry()
    plugin._submit = AsyncMock()
    plugin._send_media = AsyncMock(side_effect=AssertionError("No real session sends in chain admission"))
    plugin._download_video = AsyncMock(side_effect=AssertionError("No real video downloads in chain admission"))
    try:
        result = json.loads(await _call_entry(plugin, plugin_module, data_dir, entry, "tams", strict=True))
        assert result["status"] == "accepted", result
        plugin._submit.assert_awaited_once()
        record = plugin._submit.await_args.args[0]
        assert record.chain == ["tams"]
    finally:
        await plugin.terminate()
        plugin._send_media.assert_not_awaited()
        plugin._download_video.assert_not_awaited()


@pytest.mark.parametrize("feature", FEATURES)
def test_missing_chain_key_is_the_same_as_an_empty_chain(plugin_module, tmp_path, feature):
    plugin = _plugin(plugin_module, tmp_path, feature, [])
    plugin.plugin_cfg["chains"] = {}
    assert [item.provider_id for item in plugin._chain_for_feature(feature)] == list(IDS)
