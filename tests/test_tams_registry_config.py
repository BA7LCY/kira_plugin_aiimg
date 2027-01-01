"""TAMS 配置封装与图片、视频共用注册表的生命周期测试。"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from core import settings as S
from core.model_presets import resolve_model_chain
from core.provider_registry import ProviderRegistry, REQUIRED_FIELDS
from core.providers.base import ImageBackend, ProviderSettings, VideoBackend


def _provider(**overrides):
    provider = S.provider_defaults("tensorart_tams")
    provider.update(
        id="tams",
        base_url="https://tams.example.test",
        api_keys=["tams-secret-key-for-roundtrip"],
        # 0.15.0 连接不再带默认模型，模型改由连接下的模型行声明；
        # TAMS 模型 ID 必须是数字文本。
        models=[{"model": "111", "name": "图片"}, {"model": "222", "name": "影片"}],
        tams={"video_model": "video-model"},
    )
    provider.update(overrides)
    return provider


def test_tams_defaults_and_metadata_are_independent_of_agnes():
    template = next(
        item for item in S.template_catalog() if item["key"] == "tensorart_tams"
    )
    defaults = S.provider_defaults("tensorart_tams")
    fields = S.field_meta()

    assert template["kind"] == "image_video"
    assert template["capabilities"] == ["image", "video"]
    assert REQUIRED_FIELDS[template["key"]] == ("base_url", "api_keys")
    assert {"tams", "max_concurrent"} <= set(template["fields"])
    # 1.0 之后连接不再有「模型名」和「支持改图」：模型写在模型目录行里，
    # 能不能改图由接口类型决定，所以这两项不再出现在表单字段里。
    assert "model" not in template["fields"]
    assert "supports_edit" not in template["fields"]
    assert all(field in fields for field in template["fields"])
    assert fields["tams"]["type"] == "json"
    assert json.loads(fields["tams"]["example"]) == {"video_model": ""}
    assert "model" not in defaults
    assert defaults["tams"] == {}
    # 0.15.0 连接不再自带模型，新连接从空模型行开始。
    assert defaults["models"] == []
    assert defaults["timeout_seconds"] == 600
    assert defaults["request_timeout_seconds"] == 120
    assert defaults["poll_interval_seconds"] == 5
    assert defaults["max_retries"] == 2
    assert defaults["max_concurrent"] == 0
    assert defaults["key_cooldown_seconds"] == 300
    assert not {"seconds", "size", "aspect_ratio", "mode"} & defaults.keys()


def test_tams_defaults_do_not_share_mutable_options():
    first = S.provider_defaults("tensorart_tams")
    second = S.provider_defaults("tensorart_tams")
    first["tams"]["video_model"] = "changed"
    assert second["tams"] == {}
    settings = ProviderSettings("first")
    other = ProviderSettings("second")
    settings.tams["video_model"] = "changed"
    assert other.tams == {}


def test_tams_json_roundtrip_preserves_opaque_nested_values():
    # 连接上的 tams 只认白名单字段，这里用允许的 video 子对象验证嵌套值原样往返。
    opaque = {
        "video_model": "video-model",
        "video": {"array": [1, {"value": False}, None], "text": "原文"},
    }
    provider = _provider(tams=opaque)
    normalized = S.normalize_provider(provider, 0)
    assert [row["model"] for row in normalized["models"]] == ["111", "222"]
    assert normalized["tams"] == opaque
    assert normalized["tams"] is not opaque
    normalized["tams"]["video"]["array"].append("changed")
    assert opaque["video"]["array"] == [1, {"value": False}, None]

    parsed = S.normalize_provider(_provider(tams=json.dumps(opaque)), 0)
    assert parsed["tams"] == opaque
    current = {"providers": [provider]}
    masked = S.mask_providers(current)
    assert masked["providers"][0]["api_keys"] != provider["api_keys"]
    assert masked["providers"][0]["tams"] == opaque
    restored = S.restore_keys(masked, current)
    expected = {
        "providers": [
            {
                **provider,
                "models": [
                    {**row, "lora_trigger_word": ""}
                    for row in provider["models"]
                ],
            }
        ]
    }
    assert restored == expected
    assert S.normalize(S.with_defaults(restored))["providers"][0]["tams"] == opaque


@pytest.mark.parametrize(
    "invalid", [None, [], [1], 0, False, True, "[]", "null", "false", "0", "{bad"],
)
def test_tams_json_rejects_non_objects(invalid):
    with pytest.raises(ValueError, match="TAMS 专用配置"):
        S.normalize_provider(_provider(tams=invalid), 0)


def test_tams_model_is_not_required_for_workflow_configuration(tmp_path):
    provider = S.normalize_provider(_provider(tams={}), 0)
    registry = ProviderRegistry({"providers": [provider]}, data_dir=tmp_path)
    assert registry.validate() == []
    assert registry.get_settings("tams").model == ""
    assert registry.get_settings("tams").tams == {}


def test_tams_minimal_config_uses_tams_defaults_in_both_normalized_and_raw_registry(tmp_path):
    raw = {
        "id": "tams", "template_key": "tensorart_tams",
        "base_url": "https://tams.example.test", "api_keys": ["key"],
    }
    normalized = S.normalize_provider(raw, 0)
    assert normalized["models"] == []
    assert normalized.get("model", "") == ""
    assert normalized["tams"] == {}
    for provider in (raw, normalized):
        registry = ProviderRegistry({"providers": [provider]}, data_dir=tmp_path)
        settings = registry.get_settings("tams")
        assert registry.validate() == []
        assert settings.timeout == 600
        assert settings.request_timeout == 120
        assert settings.poll_interval == 5
        assert settings.max_retries == 2
        assert settings.poll_retries == 2
        assert settings.supports_edit is True


@pytest.mark.parametrize("retries", [0, 10])
def test_tams_retry_boundaries_and_zero_key_cooldown_survive_normalization(tmp_path, retries):
    provider = S.normalize_provider(
        _provider(max_retries=retries, key_cooldown_seconds=0), 0,
    )
    registry = ProviderRegistry({"providers": [provider]}, data_dir=tmp_path)
    settings = registry.get_settings("tams")
    assert settings.max_retries == retries
    assert settings.poll_retries == retries
    assert settings.key_cooldown_seconds == 0


def test_tams_registry_has_one_settings_entry_and_both_capabilities(tmp_path):
    provider = S.normalize_provider(_provider(), 0)
    registry = ProviderRegistry({"providers": [provider]}, data_dir=tmp_path)
    assert registry.validate() == []
    assert registry.image_provider_ids() == ["tams"]
    assert registry.video_provider_ids() == ["tams"]
    assert registry._image["tams"] is registry._video["tams"]
    assert registry.list_providers()[0]["capabilities"] == ["generate", "edit", "video"]
    listed = registry.list_settings()
    assert len(listed) == 1
    assert listed[0]["model"] == ""
    assert listed[0]["tams"] == {"video_model": "video-model"}
    registry.get_settings("tams").tams["video_model"] = "changed"
    assert provider["tams"]["video_model"] == "video-model"
    assert listed[0]["tams"]["video_model"] == "video-model"


def test_tams_edit_capability_comes_from_the_template_not_the_old_switch(tmp_path):
    """改图能力由接口类型决定；连接上残留的旧「支持改图」开关不再生效。"""
    provider = S.normalize_provider(_provider(supports_edit=False), 0)
    assert provider["supports_edit"] is True
    registry = ProviderRegistry({"providers": [provider]}, data_dir=tmp_path)
    assert registry.image_provider_ids() == ["tams"]
    assert registry.video_provider_ids() == ["tams"]
    assert registry.list_providers()[0]["capabilities"] == ["generate", "edit", "video"]


def test_tams_one_id_resolves_in_both_feature_chains(tmp_path):
    config = S.normalize(S.with_defaults({
        "providers": [_provider()],
        "chains": {
            "generate_image": [{"provider": "tams", "model": "111"}],
            "generate_video": [{"provider": "tams", "model": "111"}],
        },
    }))
    registry = ProviderRegistry(config, data_dir=tmp_path)
    for feature, available in (
        ("generate_image", registry.image_provider_ids()),
        ("generate_video", registry.video_provider_ids()),
    ):
        items = resolve_model_chain(config, feature, available=set(available))
        assert [item.provider_id for item in items] == ["tams"]
        assert [item.model for item in items] == ["111"]


@pytest.mark.parametrize("missing", ["base_url", "api_keys"])
def test_tams_registry_still_requires_connection_fields(tmp_path, missing):
    provider = _provider(**{missing: [] if missing == "api_keys" else ""})
    registry = ProviderRegistry({"providers": [provider]}, data_dir=tmp_path)
    assert not registry.has("tams")
    assert any(missing in error for error in registry.validate())


@pytest.mark.parametrize("invalid", [None, [], [1], False, 0, "{}"])
def test_tams_registry_rejects_non_object_raw_envelopes(tmp_path, invalid):
    registry = ProviderRegistry(
        {"providers": [_provider(tams=invalid)]}, data_dir=tmp_path,
    )
    assert registry.image_provider_ids() == []
    assert registry.video_provider_ids() == []
    assert any("tams 配置不是对象" in error for error in registry.validate())


@pytest.fixture
def fake_tams_backend(monkeypatch):
    created = []

    class FakeTAMSBackend(ImageBackend, VideoBackend):
        def __init__(self, settings, *, data_dir, policy, image_max_bytes):
            self.settings = settings
            self.provider_id = settings.id
            self.supports_edit = settings.supports_edit
            self.options = (data_dir, policy, image_max_bytes)
            self.close_calls = 0
            self.close_error = False
            self.close_cancelled = False
            created.append(self)

        async def close(self):
            self.close_calls += 1
            if self.close_cancelled:
                self.close_cancelled = False
                raise asyncio.CancelledError
            if self.close_error:
                raise RuntimeError("cleanup failed")

    module = ModuleType("core.providers.tensorart_tams")
    module.TensorArtTAMSBackend = FakeTAMSBackend
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return created


@pytest.mark.asyncio
@pytest.mark.parametrize("video_first", [False, True])
async def test_tams_factory_shares_instance_and_closes_once(
    tmp_path, fake_tams_backend, video_first,
):
    registry = ProviderRegistry(
        {"providers": [_provider(supports_edit=False)]},
        data_dir=tmp_path, image_max_bytes=12345,
    )
    if video_first:
        video = registry.get_video_backend("tams")
        image = registry.get_backend("tams")
    else:
        image = registry.get_backend("tams")
        video = registry.get_video_backend("tams")
    assert image is video
    assert fake_tams_backend == [image]
    assert image.options == (Path(tmp_path), registry._policy, 12345)
    assert image.settings is registry.get_settings("tams")
    assert image.supports_edit is False
    assert image.settings.tams["video_model"] == "video-model"
    await registry.close()
    await registry.close()
    assert image.close_calls == 1
    assert registry._image_backends == {}
    assert registry._video_backends == {}


@pytest.mark.asyncio
async def test_tams_close_failure_does_not_double_close_or_skip_other_instances(
    tmp_path, fake_tams_backend,
):
    registry = ProviderRegistry({"providers": [
        _provider(id="first"), _provider(id="second"),
    ]}, data_dir=tmp_path)
    first = registry.get_backend("first")
    second = registry.get_video_backend("second")
    first.close_error = True
    await registry.close()
    await registry.close()
    assert first.close_calls == second.close_calls == 1
    assert registry._image_backends == registry._video_backends == {}


@pytest.mark.asyncio
async def test_tams_cancelled_close_remains_retryable_without_reclosing_finished_backend(
    tmp_path, fake_tams_backend,
):
    registry = ProviderRegistry({"providers": [
        _provider(id="first"), _provider(id="second"),
    ]}, data_dir=tmp_path)
    first = registry.get_backend("first")
    second = registry.get_backend("second")
    second.close_cancelled = True
    with pytest.raises(asyncio.CancelledError):
        await registry.close()
    assert registry._image_backends == {"second": second}
    assert registry._video_backends == {"second": second}
    await registry.close()
    assert first.close_calls == 1
    assert second.close_calls == 2
    assert registry._image_backends == registry._video_backends == {}
