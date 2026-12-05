"""使用实际递归 Web 模块、假 DOM 与离线元数据核验 TAMS 行为。"""
from __future__ import annotations

import pytest

from core import settings as S
from core.provider_registry import REQUIRED_FIELDS
from web_module_driver import run_web_scenario


_SCENARIOS = r"""
(async () => {
  const notices = [];
  Object.assign(state, input.state);
  state.view = 'providers'; state.providerTab = 'connections';
  state.original = structuredClone(state.config);
  render = () => {}; updateTopbar = () => {};
  toast = (...args) => notices.push(args);
  const provider = selectedProvider();
  const mount = field => {
    const wrap = providerInput(provider, field);
    root('view').append(wrap);
    return wrap;
  };
  let result;
  if (input.op === 'models') {
    render = () => {};
    const card = renderProviderEditor();
    root('view').append(card);
    const template = state.templates.find(item => item.key === provider.template_key);
    const detail = providerRow(provider, template, () => {}).textContent;
    const emptyDetail = providerRow({ ...provider, models: [] }, template, () => {}).textContent;
    result = {
      fetchButtons: card.querySelectorAll('[data-action="model-row-fetch"]').length,
      tamsControls: card.querySelectorAll('[data-provider-field="tams"]').length,
      rowCount: card.querySelectorAll('.model-row-item').length,
      detail, emptyDetail, complete: providerComplete(provider),
    };
  } else if (input.op === 'page') {
    const card = renderProviderEditor();
    root('view').append(card);
    result = {
      tamsControls: card.querySelectorAll('[data-provider-field="tams"]').length,
      paramButtons: card.querySelectorAll('[data-action="model-row-params"]').length,
      fillButtons: card.querySelectorAll('[data-action="tams-fill-template"]').length,
      rowCount: card.querySelectorAll('.model-row-item').length,
      legacyFields: card.querySelectorAll(
        '[data-provider-field="model"], [data-provider-field="supports_edit"]').length,
    };
  } else if (input.op === 'rowparams') {
    root('view').append(renderModelRows(provider));
    handleModelRowAction(el('button', { 'data-action': 'model-row-params',
      'data-provider': provider.id, 'data-index': '0' }));
    root('view').replaceChildren(renderModelRows(provider));
    const area = root('view').querySelector('textarea[data-model-field="params"]');
    result = { rendered: Boolean(area), value: area ? area.value : '' };
  } else if (input.op === 'switch') {
    const control = el('select', { 'data-provider-id': 'template' });
    control.value = 'openai_images';
    onViewChange({ target: control });
    result = provider;
  } else if (input.op === 'coverage') {
    if (input.providers) state.config.providers = input.providers;
    if (input.templates) state.templates = input.templates;
    state.config.section_features = input.features || {};
    result = compatCoverage();
  } else throw new Error('Unknown TAMS scenario: ' + input.op);
  return result;
})()
"""


def _run(scenario: str, **extra) -> dict:
    provider = S.provider_defaults("tensorart_tams")
    provider.update(
        id="tams", base_url="https://tams.example.test", api_keys=["masked-key"],
        proxy_url="http://proxy.example.test", model="image-model",
        tams={"video_model": "video-model", "opaque": {"array": [1, False, None]}},
    )
    provider.update(extra.pop("provider", {}))
    templates = S.template_catalog()
    state = {
        "templates": templates,
        "fields": S.field_meta(),
        "required": REQUIRED_FIELDS,
        "providerDefaults": {
            template["key"]: S.provider_defaults(template["key"])
            for template in templates
        },
        "config": {"providers": [provider]},
        "selected": "tams",
        "metrics": [],
        "saving": False,
    }
    return run_web_scenario(scenario, _SCENARIOS, state=state, **extra)


def test_tams_page_keeps_models_in_model_rows_and_no_connection_tams():
    result = _run("models", provider={"models": [{
        "model": "1053546432776152534", "name": "Qwen",
        "params": '{"image":{"steps":8}}',
    }]})
    assert result["fetchButtons"] == 1
    assert result["tamsControls"] == 0
    assert result["rowCount"] == 1
    assert "1 个模型：Qwen" in result["detail"]
    assert "还没有模型" in result["emptyDetail"]
    assert result["complete"] is True


def test_tams_completes_without_connection_model_and_without_rows():
    result = _run("models", provider={"model": "", "models": []})
    assert result["complete"] is True
    assert result["rowCount"] == 0
    assert "还没有模型" in result["detail"]


def test_tams_connection_page_keeps_params_in_model_rows_only():
    result = _run("page", provider={"models": [{
        "model": "1053546432776152534", "name": "Qwen",
        "params": '{"image":{"steps":8,"cfgScale":1.0}}',
    }]})
    assert result["tamsControls"] == 0
    assert result["paramButtons"] == 1
    assert result["rowCount"] == 1
    assert result["fillButtons"] == 0
    # 连接上旧的「模型名」和「支持改图」已删除：即使配置里还留着旧值也不渲染。
    assert result["legacyFields"] == 0


def test_tams_row_params_toggle_shows_jsonc_textarea():
    result = _run("rowparams", provider={"models": [{
        "model": "1053546432776152534", "name": "Qwen",
        "params": '{"image":{"steps":8}}',
    }]})
    assert result["rendered"] is True
    assert "steps" in result["value"]


@pytest.mark.parametrize(
    "template_key",
    ["openai_images", "openai_chat", "openai_full_url_images", "agnes_video", "tensorart_tams"],
)
def test_connection_form_never_renders_model_name_or_supports_edit(template_key):
    result = _run("page", provider={"template_key": template_key, "models": []})
    assert result["legacyFields"] == 0


def test_switching_away_from_tams_keeps_connection_fields_and_stale_params():
    result = _run("switch")
    assert result["id"] == "tams"
    assert result["template_key"] == "openai_images"
    assert result["base_url"] == "https://tams.example.test"
    assert result["api_keys"] == ["masked-key"]
    assert result["proxy_url"] == "http://proxy.example.test"
    # 换模板后连接级不再有「模型名」字段：模型写在模型行里，旧 TAMS 参数继续跟着连接走。
    assert "model" not in result
    assert "tams" in result
    assert result["models"] == []


def test_tams_compat_coverage_includes_image_and_video_with_workflow_model():
    result = _run("coverage", provider={"model": ""})
    assert result == {"tags": ["<img>", "<selfie>", "<video>"], "pending": 0}


@pytest.mark.parametrize(
    "template_key, expected",
    [("openai_images", ["<img>", "<selfie>"]), ("agnes_video", ["<video>"])],
)
def test_ordinary_template_compat_coverage_is_unchanged(template_key, expected):
    provider = S.provider_defaults(template_key)
    provider.update(id="ordinary", base_url="https://example.test", api_keys=["key"], model="model")
    assert _run("coverage", providers=[provider]) == {"tags": expected, "pending": 0}


def test_incomplete_tams_does_not_claim_compat_coverage():
    result = _run("coverage", provider={"api_keys": []})
    assert result == {"tags": [], "pending": 1}


def test_tams_compat_coverage_respects_selfie_disabled():
    result = _run("coverage", features={"selfie_enabled": False})
    assert result == {"tags": ["<img>", "<video>"], "pending": 0}


@pytest.mark.parametrize(
    "capabilities, expected",
    [
        ([], []),
        (["video"], ["<video>"]),
        (["generate"], ["<img>", "<selfie>"]),
        (["generate", "video"], ["<img>", "<selfie>", "<video>"]),
        (["image", "video"], ["<img>", "<selfie>", "<video>"]),
    ],
)
def test_provider_capabilities_override_template_compat_coverage(capabilities, expected):
    result = _run("coverage", provider={"capabilities": capabilities})
    assert result == {"tags": expected, "pending": 0}


def test_template_capabilities_override_kind_for_compat_coverage():
    templates = [{"key": "tensorart_tams", "kind": "image", "capabilities": ["video"]}]
    result = _run("coverage", templates=templates)
    assert result == {"tags": ["<video>"], "pending": 0}


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("image", ["<img>", "<selfie>"]),
        ("video", ["<video>"]),
        ("image_video", ["<img>", "<selfie>", "<video>"]),
    ],
)
def test_compat_coverage_falls_back_to_template_kind(kind, expected):
    result = _run("coverage", templates=[{"key": "tensorart_tams", "kind": kind}])
    assert result == {"tags": expected, "pending": 0}
