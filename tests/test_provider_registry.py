"""ProviderRegistry 的配置加载、校验与后端构造测试。"""

import asyncio
from pathlib import Path

from core.provider_registry import ProviderRegistry


def _registry(tmp_path: Path, providers: list[dict]) -> ProviderRegistry:
    return ProviderRegistry({"providers": providers}, data_dir=tmp_path)


def test_gemini_native_settings_and_backend(tmp_path):
    from core.providers.gemini_native import GeminiNativeBackend

    registry = _registry(
        tmp_path,
        [
            {
                "id": "g1",
                "template_key": "gemini_native",
                "base_url": "https://generativelanguage.googleapis.com/v1beta/models",
                "api_keys": ["sk-1"],
                "timeout": 42,
                "thinking_level": "high",
            }
        ],
    )
    assert registry.validate() == []
    settings = registry.get_settings("g1")
    assert settings.timeout == 42
    assert settings.thinking_level == "high"
    assert isinstance(registry.get_backend("g1"), GeminiNativeBackend)
    asyncio.run(registry.close())


def test_gitee_ai_settings_and_backend(tmp_path):
    from core.providers.gitee_ai import GiteeAIBackend

    registry = _registry(
        tmp_path,
        [
            {
                "id": "t1",
                "template_key": "gitee_ai",
                "api_keys": ["sk-1"],
                "num_inference_steps": 7,
                "poll_interval": 3,
            }
        ],
    )
    assert registry.validate() == []
    settings = registry.get_settings("t1")
    assert settings.num_inference_steps == 7
    assert settings.poll_interval == 3
    backend = registry.get_backend("t1")
    assert isinstance(backend, GiteeAIBackend)
    assert backend.base_url == "https://ai.gitee.com/v1"
    asyncio.run(registry.close())


def test_load_image_provider(tmp_path):
    registry = _registry(
        tmp_path,
        [
            {
                "id": "p1",
                "template_key": "openai_images",
                "base_url": "https://ai.example.com/v1",
                "api_keys": ["sk-1"],
                "model": "z-image-turbo",
            }
        ],
    )
    assert registry.validate() == []
    assert registry.image_provider_ids() == ["p1"]
    settings = registry.get_settings("p1")
    assert settings.template_key == "openai_images"
    assert settings.api_keys == ["sk-1"]
    assert settings.model == "z-image-turbo"
    assert "1024x1024" in settings.allowed_sizes
    asyncio.run(registry.close())


def test_openai_timeout_field_is_applied(tmp_path):
    registry = _registry(
        tmp_path,
        [
            {
                "id": "p1",
                "template_key": "openai_images",
                "base_url": "https://ai.example.com/v1",
                "api_keys": ["sk-1"],
                "timeout": 10,
            }
        ],
    )
    assert registry.validate() == []
    assert registry.get_settings("p1").timeout == 10
    # async_task 为空时轮询总预算回落 max(60, timeout)。
    assert registry.get_backend("p1")._task_spec().timeout == 60
    asyncio.run(registry.close())


def test_video_timeout_seconds_still_applies(tmp_path):
    registry = _registry(
        tmp_path,
        [
            {
                "id": "v",
                "template_key": "agnes_video",
                "base_url": "https://api.agnes.test/v1",
                "api_keys": ["k"],
                "timeout_seconds": 1800,
            }
        ],
    )
    assert registry.get_settings("v").timeout == 1800
    asyncio.run(registry.close())


def test_timeout_defaults_when_absent(tmp_path):
    registry = _registry(
        tmp_path,
        [
            {
                "id": "p1",
                "template_key": "openai_images",
                "base_url": "https://ai.example.com/v1",
                "api_keys": ["sk-1"],
            }
        ],
    )
    assert registry.get_settings("p1").timeout == 600
    asyncio.run(registry.close())


def test_openai_poll_interval_field_is_applied(tmp_path):
    registry = _registry(
        tmp_path,
        [
            {
                "id": "p1",
                "template_key": "openai_images",
                "base_url": "https://ai.example.com/v1",
                "api_keys": ["sk-1"],
                "poll_interval": 30,
            }
        ],
    )
    assert registry.validate() == []
    assert registry.get_settings("p1").poll_interval == 30
    assert registry.get_backend("p1")._task_spec().interval == 30
    asyncio.run(registry.close())


def test_poll_interval_extra_body_takes_precedence(tmp_path):
    registry = _registry(
        tmp_path,
        [
            {
                "id": "p1",
                "template_key": "openai_images",
                "base_url": "https://ai.example.com/v1",
                "api_keys": ["sk-1"],
                "poll_interval": 30,
                "extra_body": {"poll_interval": 9},
            }
        ],
    )
    assert registry.get_backend("p1")._task_spec().interval == 9
    asyncio.run(registry.close())


def test_default_size_blank_is_preserved(tmp_path):
    registry = _registry(
        tmp_path,
        [
            {
                "id": "p1",
                "template_key": "openai_images",
                "base_url": "https://ai.example.com/v1",
                "api_keys": ["sk-1"],
                "default_size": "",
            },
            {
                "id": "p2",
                "template_key": "openai_images",
                "base_url": "https://ai.example.com/v1",
                "api_keys": ["sk-1"],
                "default_size": "512x512",
            },
        ],
    )
    assert registry.get_settings("p1").default_size == ""
    assert registry.get_settings("p2").default_size == "512x512"
    asyncio.run(registry.close())


def test_full_url_template_hides_async_fields(tmp_path):
    from core.settings import TEMPLATE_CATALOG
    by_key = {item["key"]: item for item in TEMPLATE_CATALOG}
    assert {"async_mode", "poll_interval", "async_task"}.isdisjoint(
        by_key["openai_full_url_images"]["fields"]
    )
    assert "poll_interval" in by_key["openai_images"]["fields"]
    registry = _registry(tmp_path, [])
    asyncio.run(registry.close())


def test_missing_required(tmp_path):
    registry = _registry(tmp_path, [{"id": "p", "template_key": "openai_images"}])
    assert registry.has("p") is False
    assert any("缺少必填" in e for e in registry.validate())


def test_unknown_template(tmp_path):
    registry = _registry(tmp_path, [{"id": "p", "template_key": "weird", "base_url": "https://x"}])
    assert any("未知模板" in e for e in registry.validate())


def test_providers_not_list(tmp_path):
    registry = ProviderRegistry({"providers": "nope"}, data_dir=tmp_path)
    assert any("不是数组" in e for e in registry.validate())


def test_video_provider_backend(tmp_path):
    registry = _registry(
        tmp_path,
        [
            {
                "id": "v",
                "template_key": "agnes_video",
                "api_keys": ["k"],
                "base_url": "https://api.agnes.test/v1",
                "model": "agnes-video-2.5-flash",
            }
        ],
    )
    assert registry.video_provider_ids() == ["v"]
    backend = registry.get_video_backend("v")
    assert backend.provider_id == "v"
    asyncio.run(registry.close())


def test_list_providers(tmp_path):
    registry = _registry(
        tmp_path,
        [
            {
                "id": "p",
                "template_key": "openai_images",
                "base_url": "https://x/v1",
                "model": "m",
                "supports_edit": False,
            }
        ],
    )
    item = registry.list_providers()[0]
    assert item["id"] == "p"
    assert item["capabilities"] == ["generate"]
    assert item["has_keys"] is False


def test_list_settings_roundtrip(tmp_path):
    registry = _registry(
        tmp_path,
        [
            {
                "id": "p",
                "template_key": "openai_images",
                "base_url": "https://x/v1",
                "api_keys": ["sk-1"],
                "model": "m",
            }
        ],
    )
    settings = registry.list_settings()[0]
    assert settings["id"] == "p"
    assert settings["template_key"] == "openai_images"
    assert settings["api_keys"] == ["sk-1"]
    assert settings["model"] == "m"


def test_get_backend_unknown_raises(tmp_path):
    registry = _registry(tmp_path, [])
    try:
        registry.get_backend("nope")
        assert False, "expected KeyError"
    except KeyError:
        pass
