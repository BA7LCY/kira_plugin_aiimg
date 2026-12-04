"""离线核验实际 TAMS JSONC 模块、填模板事件与保存按钮锁定。"""
from __future__ import annotations

import json

import pytest

from web_module_driver import function_source, run_web_scenario

_SCENARIOS = r"""
(async () => {
  const data = input;
  try {
    let value;
    if (data.op === 'parse') value = parseTamsJSONC(data.text);
    else if (data.op === 'value') value = tamsTemplateValue(data.text);
    else if (data.op === 'text') {
      const text = tamsTemplateText(data.text);
      value = { text, data: parseTamsJSONC(text) };
    } else {
      const trace = { events: 0, requests: 0, saves: 0, focused: false, notices: [] };
      const provider = { id: 'tams-test', template_key: data.template || 'tensorart_tams',
        models: [{ model: '1053546432776152534', name: 'Qwen', params: '' }] };
      state.config = { providers: [provider] }; state.original = structuredClone(state.config);
      state.selected = provider.id; state.view = 'providers'; state.providerTab = 'connections';
      state.saving = Boolean(data.saving);
      const control = el('textarea', { 'data-model-field': 'params', 'data-kind': data.kind || 'jsonc' });
      control.value = data.text; control.__lastGood = data.good || {};
      const button = el('button', { 'data-action': 'tams-fill-template' });
      root('view').append(el('div', { class: 'model-row-detail' }, control, button));
      const focus = control.focus.bind(control);
      control.focus = () => { trace.focused = true; focus(); };
      control.addEventListener('input', event => { trace.events += 1; onViewInput(event); });
      render = () => {};
      toast = (message, tone) => trace.notices.push({ message, tone });
      fetch = () => { trace.requests += 1; throw new Error('Unexpected fetch'); };
      api = () => { trace.requests += 1; throw new Error('Unexpected API'); };
      save = () => { trace.saves += 1; throw new Error('Unexpected save'); };
      if (data.op === 'busy') {
        state.saving = true; updateTopbar();
        const duringSave = button.disabled;
        state.saving = false; updateTopbar();
        value = { duringSave, afterSave: button.disabled };
      } else if (data.op === 'fill') {
        fillTamsTemplate(button);
        let draft = data.good || {};
        // 只有填充真的改了控件（发出 input）才重新解析；填充失败时保留上一份合法草稿。
        if (trace.events > 0) {
          try { draft = readControl(control, 'jsonc'); } catch (error) { draft = data.good || {}; }
        }
        value = { text: control.value, data: draft, invalid: control.dataset.invalidJson || '', trace };
      } else {
        const draft = readControl(control, control.dataset.kind);
        value = { text: control.value, data: draft, invalid: control.dataset.invalidJson || '', trace };
      }
    }
    return { value, polluted: Object.prototype.polluted === true };
  } catch (error) { return { error: error.message }; }
})()
"""


def run_node(op: str, text: str, **extra):
    return run_web_scenario(op, _SCENARIOS, text=text, **extra)


@pytest.mark.parametrize("text,expected", [
    ("", {}), (" // only comment", {}), ("/* 中文 */", {}),
    ('{"seed":0}// eof', {"seed": 0}),
    ('{/*before*/"seed"/*after*/:0}', {"seed": 0}),
    ('// first\r\n{"seed":0} // last', {"seed": 0}),
    ('{"url":"https://host/x//y?z=/*abc*/"}', {"url": "https://host/x//y?z=/*abc*/"}),
    ('{"s":"quote: \\" // remains"}', {"s": 'quote: " // remains'}),
    ('{"s":"backslash: \\\\"} /* end */', {"s": "backslash: \\"}),
    ('{"s":"a\\nb","n":1/* a\nb */}', {"s": "a\nb", "n": 1}),
])
def test_jsonc_preserves_strings_and_handles_comments(text, expected):
    assert run_node("parse", text)["value"] == expected


@pytest.mark.parametrize("text", [
    '{"a":1/*split*/2}', '{"a":tru/*split*/e}', '{"a":1,}',
    '{"a":1} /* unfinished', '{"a":"unfinished}', '{"a":1} other',
])
def test_jsonc_does_not_repair_invalid_json(text):
    assert "error" in run_node("parse", text)


@pytest.mark.parametrize("text", ["[]", "null", "3", '"text"', "true"])
def test_template_rejects_non_object_roots(text):
    assert "error" in run_node("value", text)


@pytest.mark.parametrize("image", [None, [], "wrong", 3, False])
def test_template_does_not_overwrite_non_object_image(image):
    assert "error" in run_node("value", json.dumps({"image": image}))


def test_template_fills_basic_parameters_but_does_not_activate_optional_examples():
    result = run_node("text", "{}")
    value = result["value"]
    assert value["data"] == {
        "seed": 0,
        "image": {"width": 512, "height": 512, "cfgScale": 3, "steps": 20,
                  "sampler": "DPM++ 2M Karras", "sdVae": "Automatic",
                  "negativePrompts": [], "denoisingStrength": 0.75},
    }
    assert '"lora"' in value["text"] and '"image_workflow"' in value["text"]
    assert "默认不启用" in value["text"]
    assert "lora" not in value["data"]["image"] and "image_workflow" not in value["data"]
    assert '"video_model"' in value["text"] and '"totalFrames"' in value["text"]
    assert "video_model" not in value["data"] and "video" not in value["data"]
    assert "video_workflow" not in value["data"]


def test_template_keeps_reviewed_wording_and_independent_optional_comment_blocks():
    value = run_node("text", "{}")["value"]
    assert "测试用 Qwen-Image 2.1 要求 1–4" in value["text"]
    assert value["text"].count("\n/*\n") == 3
    assert value["text"].count("\n*/\n") == 3
    assert "video_preprocessor" not in value["data"]
    assert set(value["data"]) == {"seed", "image"}


def test_template_preserves_explicit_values_unknown_keys_arrays_and_existing_optional_data():
    original = {
        "seed": 42, "custom": {"url": "https://host/a//b", "values": [1, None]},
        "image": {"cfgScale": 1.5, "width": 1024, "steps": 4,
                  "negativePrompts": [{"text": "bad /* photo */"}],
                  "lora": {"items": [{"loraModel": "123", "weight": 0}]}},
        "image_workflow": {"templateId": "456", "check": False},
    }
    value = run_node("text", json.dumps(original))["value"]["data"]
    for key, item in original.items():
        if key != "image":
            assert value[key] == item
    for key, item in original["image"].items():
        assert value["image"][key] == item


def test_template_does_not_pollute_object_prototype():
    result = run_node("text", '{"__proto__":{"polluted":true},"constructor":{"value":1}}')
    assert result["polluted"] is False
    assert result["value"]["data"]["__proto__"] == {"polluted": True}


def test_template_button_recovers_after_saving():
    assert run_node("busy", "{}")["value"] == {"duringSave": True, "afterSave": False}


def test_template_button_only_updates_draft_via_input():
    result = run_node("fill", '{"image":{"cfgScale":2}}')["value"]
    assert result["data"]["image"]["cfgScale"] == 2
    assert result["data"]["image"]["steps"] == 20
    assert result["trace"]["events"] == 1
    assert result["trace"]["requests"] == result["trace"]["saves"] == 0
    assert "可选 LoRA" in result["text"]


@pytest.mark.parametrize("text", ['{"image":', '{"image":null}', "[]"])
def test_bad_template_input_keeps_raw_text_and_good_draft(text):
    good = {"image": {"cfgScale": 2}}
    result = run_node("fill", text, good=good)["value"]
    assert result["text"] == text and result["data"] == good
    assert result["trace"]["events"] == 0
    assert result["trace"]["focused"] is True
    assert result["trace"]["requests"] == result["trace"]["saves"] == 0


@pytest.mark.parametrize("extra", [{"saving": True}, {"template": "openai"}])
def test_button_ignores_busy_or_wrong_field(extra):
    result = run_node("fill", "{}", **extra)["value"]
    assert result["text"] == "{}" and result["data"] == {}
    assert result["trace"]["events"] == result["trace"]["requests"] == 0


@pytest.mark.parametrize("kind,invalid", [("json", "1"), ("jsonc", "")])
def test_real_read_control_keeps_other_json_fields_strict(kind, invalid):
    result = run_node("read", '{/* comment */"image":{"cfgScale":3}}', kind=kind,
                      good={"previous": True})["value"]
    assert result["invalid"] == invalid
    assert result["data"] == ({"previous": True} if invalid else {"image": {"cfgScale": 3}})


def test_jsonc_bad_edit_retains_last_good_and_blocks_save():
    result = run_node("read", '{"image": /*broken*/', good={"previous": True})["value"]
    assert result["invalid"] == "1" and result["data"] == {"previous": True}
    assert "[data-invalid-json='1']" in function_source("saveConfigurationScopes")
    assert "ROW_LEVEL_FIELDS.includes(field)" in function_source("renderProviderEditor")
    assert '"data-model-field": "params"' in function_source("renderModelRows")
    assert ".model-row-detail" in function_source("fillTamsTemplate")
    assert 'action === "tams-fill-template"' in function_source("handleProviderEditorAction")
