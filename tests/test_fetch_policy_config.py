"""结果地址白名单与模板内置来源：传播到注册表、后端与下载，旧 fakeIP 字段被忽略。"""

from __future__ import annotations

import socket
import types

import pytest

from core import settings as S
from core.http import ProviderHTTP
from core.net import (
    TEMPLATE_TRUSTED_ORIGINS,
    ensure_peer_allowed,
    ensure_url_allowed,
    trusted_origins_from_config,
)
from test_plugin_lifecycle import plugin_module  # noqa: F401


def _recorder(monkeypatch, module):
    class Recorder:
        def __init__(self):
            self.records = []

        def add(self, level):
            def record(message, *args, **kwargs):
                self.records.append((level, message % args if args else message))

            return record

        def __getattr__(self, name):
            if name in ("debug", "info", "warning", "error"):
                return self.add(name)
            raise AttributeError(name)

        def warnings(self):
            return [text for level, text in self.records if level == "warning"]

    recorder = Recorder()
    monkeypatch.setattr(module, "logger", recorder)
    return recorder


def _response_with_peer(peer: str) -> object:
    def get_extra_info(name: str):
        return (peer, 443) if name == "peername" else None

    transport = types.SimpleNamespace(get_extra_info=get_extra_info)
    return types.SimpleNamespace(connection=types.SimpleNamespace(transport=transport))


def test_schema_has_no_fake_ip_fields_and_documents_whitelist():
    fields = S.schema()["section_advanced"]["fields"]
    assert not {"fake_ip_compat", "fake_ip_cidrs", "fake_ip_doh_urls"} & set(fields)
    assert fields["trusted_result_origins"]["name"] == "结果地址白名单"
    assert "fakeIP" in fields["trusted_result_origins"]["note"]
    assert "fakeIP" in fields["allow_private_result_origins"]["note"]
    assert "flow2api_video" in fields["trusted_result_origins"]["note"]
    assert "tensorart_tams" in fields["trusted_result_origins"]["note"]
    assert "模板内置" in fields["trusted_result_origins"]["note"]
    assert "不需要打开本开关" in fields["allow_private_result_origins"]["note"]


def test_template_origins_are_collected_only_for_configured_templates():
    assert TEMPLATE_TRUSTED_ORIGINS == {
        "flow2api_video": frozenset({"https://flow-content.google"}),
        "tensorart_tams": frozenset({
            "https://tams-resource.oss-cn-hongkong.aliyuncs.com",
            "https://tams-resource-sf-signature.7022ae40757f8d53295a57619de9b364.r2.cloudflarestorage.com",
            "https://tams-bff.tensor.art",
        }),
    }
    assert trusted_origins_from_config({}) == frozenset()
    assert trusted_origins_from_config({"providers": []}) == frozenset()

    flow_only = trusted_origins_from_config({
        "providers": [{
            "template_key": "flow2api_video",
            "base_url": "https://flow-api.example.test/v1",
        }]
    })
    assert flow_only == frozenset({
        "https://flow-content.google",
        "https://flow-api.example.test",
    })

    tams_only = trusted_origins_from_config({
        "providers": [{
            "template_key": "tensorart_tams",
            "base_url": "https://tams.example.test",
        }]
    })
    assert tams_only == TEMPLATE_TRUSTED_ORIGINS["tensorart_tams"] | {
        "https://tams.example.test"
    }

    unknown = trusted_origins_from_config({
        "providers": [
            {"template_key": "openai_chat", "base_url": "https://chat.example.test/v1"},
            "not-a-provider",
        ]
    })
    assert unknown == frozenset({"https://chat.example.test"})


@pytest.mark.asyncio
async def test_fetch_policy_reads_whitelist_and_ignores_legacy_fake_ip_fields(
    plugin_module, tmp_path, monkeypatch  # noqa: F811
):
    from test_plugin_lifecycle import _config, _ready_plugin

    recorder = _recorder(monkeypatch, plugin_module)
    default_cfg = _config()
    default_cfg["section_advanced"] = {}
    plugin, _ = await _ready_plugin(plugin_module, tmp_path, config=default_cfg)
    try:
        policy = plugin._fetch_policy()
        assert policy.trusted_origins == frozenset()
        assert policy.trusted_result_origins == frozenset()
        assert policy.allow_private_result_origins is False
        assert policy.dns_timeout_seconds == 2.0
        assert not hasattr(policy, "fake_ip_compat")
        assert not hasattr(policy, "fake_ip_cidrs")
        assert not hasattr(policy, "fake_ip_doh_urls")
    finally:
        await plugin.terminate()

    custom_cfg = _config()
    custom_cfg["section_advanced"] = {
        "trusted_result_origins": "https://files.example.test/a.png\nhttps://flow-content.google\n",
        "allow_private_result_origins": True,
        "fake_ip_compat": False,
        "fake_ip_cidrs": "198.18.0.0/15\nbad\n10.0.0.0/8",
        "fake_ip_doh_urls": "https://dns.alidns.com/resolve\nhttp://bad.example/resolve",
    }
    recorder.records.clear()
    plugin2, _ = await _ready_plugin(plugin_module, tmp_path / "custom", config=custom_cfg)
    try:
        policy = plugin2._fetch_policy()
        assert policy.trusted_result_origins == frozenset(
            {"https://files.example.test", "https://flow-content.google"}
        )
        assert policy.allow_private_result_origins is True
        assert not hasattr(policy, "fake_ip_compat")
        assert not hasattr(policy, "fake_ip_cidrs")
        assert not hasattr(policy, "fake_ip_doh_urls")
        advanced = plugin2._cfg("section_advanced")
        assert advanced["fake_ip_compat"] is False
        assert advanced["fake_ip_cidrs"] == "198.18.0.0/15\nbad\n10.0.0.0/8"
        assert advanced["fake_ip_doh_urls"] == (
            "https://dns.alidns.com/resolve\nhttp://bad.example/resolve"
        )
        assert not any(
            "fakeIP" in str(text) or "DoH" in str(text)
            for text in recorder.warnings()
        )
    finally:
        await plugin2.terminate()


@pytest.mark.asyncio
async def test_legacy_fake_ip_fields_do_not_bypass_the_download_policy(
    plugin_module, tmp_path, monkeypatch  # noqa: F811
):
    from test_plugin_lifecycle import _config, _ready_plugin

    cfg = _config()
    cfg["section_advanced"] = {
        "fake_ip_compat": True,
        "fake_ip_cidrs": "198.18.0.0/15",
        "fake_ip_doh_urls": "https://dns.alidns.com/resolve",
    }
    plugin, _ = await _ready_plugin(plugin_module, tmp_path, config=cfg)
    try:
        def resolve(host, *args, **kwargs):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.0.42", 0))]

        monkeypatch.setattr(socket, "getaddrinfo", resolve)
        with pytest.raises(ValueError, match="内网"):
            await ensure_url_allowed(
                "https://flow-content.google/video/result.mp4", plugin._fetch_policy()
            )
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_fetch_policy_reaches_registry_backends_and_video_download(
    plugin_module, tmp_path, monkeypatch  # noqa: F811
):
    from test_plugin_lifecycle import _config, _ready_plugin

    cfg = _config()
    cfg["section_features"]["video_enabled"] = True
    cfg["providers"] = [
        {
            "id": "flowvid",
            "template_key": "flow2api_video",
            "base_url": "https://flow-api.example.test",
            "api_keys": ["ak-flow"],
            "api_protocol": "gemini",
            "models": [{"model": "omni-1.2-flash"}],
        },
        {
            "id": "chat1",
            "template_key": "openai_chat",
            "base_url": "https://chat.example.test/v1",
            "api_keys": ["ak-chat"],
            "models": [{"model": "chat-image-model"}],
        },
        {
            "id": "tams1",
            "template_key": "tensorart_tams",
            "base_url": "https://tams.example.test",
            "api_keys": ["ak-tams"],
            "models": [{"model": "111"}],
        },
    ]
    cfg["section_advanced"] = {
        "trusted_result_origins": "https://flow-content.google\n",
        "allow_private_result_origins": True,
        "fake_ip_compat": True,
        "fake_ip_cidrs": "198.19.0.0/16",
        "fake_ip_doh_urls": "https://doh.example.test/resolve",
    }
    cfg["chains"] = {
        "generate_image": [],
        "edit_image": [],
        "generate_selfie": [],
        "generate_video": [{"provider": "flowvid", "model": "omni-1.2-flash"}],
    }
    plugin, _ = await _ready_plugin(plugin_module, tmp_path, config=cfg)
    try:
        registry = plugin._registry
        assert registry.validate() == []
        policy = registry._policy
        assert policy.trusted_result_origins == frozenset({"https://flow-content.google"})
        assert policy.allow_private_result_origins is True
        assert not hasattr(policy, "fake_ip_compat")
        assert not hasattr(policy, "fake_ip_cidrs")
        assert not hasattr(policy, "fake_ip_doh_urls")
        chat_backend = registry.get_backend("chat1")
        tams_backend = registry.get_backend("tams1")
        assert chat_backend is not None and tams_backend is not None
        assert chat_backend._policy is policy
        assert tams_backend.policy is policy
        assert registry.get_video_backend("tams1") is tams_backend
        assert ProviderHTTP(policy=policy).policy is policy

        captured = {}

        async def fake_download(url, gallery_dir, fetch_policy, **kwargs):
            captured.update(
                url=url, gallery_dir=gallery_dir, policy=fetch_policy, kwargs=kwargs
            )
            fake_file = tmp_path / "downloaded.mp4"
            fake_file.write_bytes(b"video")
            return fake_file

        monkeypatch.setattr(plugin_module, "download_video", fake_download)
        result = await plugin._download_video(
            "https://flow-content.google/video/result.mp4", "flowvid"
        )
        assert result == tmp_path / "downloaded.mp4"
        assert captured["url"] == "https://flow-content.google/video/result.mp4"
        assert captured["gallery_dir"] == plugin._data_dir / "gallery"
        captured_policy = captured["policy"]
        assert captured_policy.trusted_result_origins == frozenset(
            {"https://flow-content.google"}
        )
        assert captured_policy.allow_private_result_origins is True
        assert not hasattr(captured_policy, "fake_ip_compat")
        assert not hasattr(captured_policy, "fake_ip_cidrs")
        assert not hasattr(captured_policy, "fake_ip_doh_urls")
        assert captured["kwargs"]["max_bytes"] == 256 * 1024 * 1024
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_configured_templates_directly_trust_origins_without_switch(
    plugin_module, tmp_path, monkeypatch  # noqa: F811
):
    from test_plugin_lifecycle import _config, _ready_plugin

    cfg = _config()
    cfg["section_features"]["video_enabled"] = True
    cfg["providers"] = [
        {
            "id": "flowvid",
            "template_key": "flow2api_video",
            "base_url": "https://flow-api.example.test",
            "api_keys": ["ak-flow"],
            "api_protocol": "gemini",
            "models": [{"model": "omni-1.2-flash"}],
        },
        {
            "id": "tams1",
            "template_key": "tensorart_tams",
            "base_url": "https://tams.example.test",
            "api_keys": ["ak-tams"],
            "models": [{"model": "111"}],
        },
    ]
    cfg["section_advanced"] = {
        "trusted_result_origins": "",
        "allow_private_result_origins": False,
    }
    cfg["chains"] = {
        "generate_image": [],
        "edit_image": [],
        "generate_selfie": [],
        "generate_video": [{"provider": "flowvid", "model": "omni-1.2-flash"}],
    }
    plugin, _ = await _ready_plugin(plugin_module, tmp_path, config=cfg)
    try:
        policy = plugin._fetch_policy()
        assert policy.trusted_result_origins == frozenset()
        assert policy.allow_private_result_origins is False
        expected = frozenset({
            "https://flow-api.example.test",
            "https://tams.example.test",
            "https://flow-content.google",
            "https://tams-resource.oss-cn-hongkong.aliyuncs.com",
            "https://tams-resource-sf-signature.7022ae40757f8d53295a57619de9b364.r2.cloudflarestorage.com",
            "https://tams-bff.tensor.art",
        })
        assert policy.trusted_origins == expected
        assert plugin._registry._policy.trusted_origins == expected

        def resolve(host, *args, **kwargs):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.0.42", 0))]

        monkeypatch.setattr(socket, "getaddrinfo", resolve)
        trusted_urls = [
            "https://flow-content.google/video/result.mp4",
            "https://tams-resource.oss-cn-hongkong.aliyuncs.com/result.mp4",
            "https://tams-resource-sf-signature.7022ae40757f8d53295a57619de9b364.r2.cloudflarestorage.com/result.mp4",
            "https://tams-bff.tensor.art/tams-platform-web/v1/credits",
        ]
        for url in trusted_urls:
            await ensure_url_allowed(url, policy)
            await ensure_peer_allowed(_response_with_peer("198.18.0.42"), url, policy)

        untrusted_urls = [
            "https://flow-content.google.evil.test/video/result.mp4",
            "http://flow-content.google/video/result.mp4",
            "https://unlisted.example.test/video/result.mp4",
        ]
        for url in untrusted_urls:
            with pytest.raises(ValueError, match="内网"):
                await ensure_url_allowed(url, policy)
            with pytest.raises(ValueError, match="实际连接到内网"):
                await ensure_peer_allowed(_response_with_peer("198.18.0.42"), url, policy)
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("template_key", "provider", "configured_base", "unconfigured_urls"),
    [
        (
            "flow2api_video",
            {
                "id": "flowvid",
                "template_key": "flow2api_video",
                "base_url": "https://flow-api.example.test",
                "api_keys": ["ak-flow"],
                "models": [{"model": "omni-1.2-flash"}],
            },
            "https://flow-api.example.test",
            [
                "https://tams-resource.oss-cn-hongkong.aliyuncs.com/result.mp4",
                "https://tams-resource-sf-signature.7022ae40757f8d53295a57619de9b364.r2.cloudflarestorage.com/result.mp4",
                "https://tams-bff.tensor.art/tams-platform-web/v1/credits",
            ],
        ),
        (
            "tensorart_tams",
            {
                "id": "tams1",
                "template_key": "tensorart_tams",
                "base_url": "https://tams.example.test",
                "api_keys": ["ak-tams"],
                "models": [{"model": "111"}],
            },
            "https://tams.example.test",
            ["https://flow-content.google/video/result.mp4"],
        ),
    ],
)
async def test_unconfigured_template_origins_stay_untrusted(
    plugin_module,  # noqa: F811
    tmp_path,
    monkeypatch,
    template_key,
    provider,
    configured_base,
    unconfigured_urls,
):
    from test_plugin_lifecycle import _config, _ready_plugin

    cfg = _config()
    cfg["section_features"]["video_enabled"] = True
    cfg["providers"] = [provider]
    cfg["section_advanced"] = {
        "trusted_result_origins": "",
        "allow_private_result_origins": False,
    }
    cfg["chains"] = {
        "generate_image": [],
        "edit_image": [],
        "generate_selfie": [],
        "generate_video": [],
    }
    plugin, _ = await _ready_plugin(plugin_module, tmp_path, config=cfg)
    try:
        policy = plugin._fetch_policy()
        expected = TEMPLATE_TRUSTED_ORIGINS[template_key] | {configured_base}
        assert policy.trusted_origins == expected
        for other_template, origins in TEMPLATE_TRUSTED_ORIGINS.items():
            if other_template != template_key:
                assert not (origins & policy.trusted_origins)

        def resolve(host, *args, **kwargs):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.0.42", 0))]

        monkeypatch.setattr(socket, "getaddrinfo", resolve)
        for url in unconfigured_urls:
            with pytest.raises(ValueError, match="内网"):
                await ensure_url_allowed(url, policy)
            with pytest.raises(ValueError, match="实际连接到内网"):
                await ensure_peer_allowed(_response_with_peer("198.18.0.42"), url, policy)
    finally:
        await plugin.terminate()
