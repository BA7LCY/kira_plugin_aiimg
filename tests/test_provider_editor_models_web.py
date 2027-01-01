"""获取模型名使用本地草稿 Key；真实前端模块与合成 DOM 回归。"""
import pytest
from web_module_driver import run_native_web_scenario

SCENARIO = r"""
(async () => {
  const { createProviderEditor } = await import('./provider-editor.js');
  const modal = root('modal');
  const provider = {id: 'draft-provider', template_key: 'openai_images',
    base_url: 'https://fixture.invalid/v1', api_keys: input.keys, models: []};
  const before = JSON.stringify(provider);
  const state = {saving: false, selected: provider.id, config: {providers: [provider]},
    original: {providers: []}, fields: {}, templates: [], modelRowMeta: {max_models_per_provider: 100}};
  const requests = [], toasts = [];
  let renders = 0;
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) if (value != null) node.setAttribute(key, value);
    node.append(...children); return node;
  };
  const editor = createProviderEditor({state, selectedProvider: () => provider,
    api: async (path, options) => {
      requests.push({path, method: options.method, payload: JSON.parse(options.body)});
      if (input.fail) throw Error('先填好API Key再获取模型');
      return {models: ['fixture-alpha', 'fixture-beta']};
    }, render: () => {renders++;}, providerRequiredFields: () => [],
    ui: {el, $: selector => document.querySelector(selector), iconNode: () => el('span'),
      readControl: () => '', toast: (...args) => toasts.push(args)}});
  editor.handleProviderEditorAction({dataset: {action: 'model-row-fetch', provider: provider.id}});
  for (let i = 0; i < 20; i++) await Promise.resolve();
  const unchangedAfterRead = before === JSON.stringify(provider);
  if (!input.fail) {
    const choice = modal.querySelector('[data-model-name="fixture-alpha"]');
    choice.checked = true; choice.emit('change');
    modal.querySelectorAll('button').find(x => x.textContent === '添加 1 个').click();
  }
  return {requests, unchangedAfterRead, models: provider.models, renders,
    original: state.original, status: modal.querySelector('.hint').textContent, toasts};
})()
"""

@pytest.mark.parametrize("keys,expected", [
    ([" draft-one "], "draft-one"),
    (["", "draft-one", "draft-two"], "draft-one"),
    ("\r\ndraft-one\r\ndraft-two", "draft-one"),
    (["saved…mask", "draft-two"], "draft-two"),
    (["saved…mask"], None),
    ([], None),
])
def test_models_discovery_web_uses_draft_key_without_saving(tmp_path, keys, expected):
    result = run_native_web_scenario(tmp_path, SCENARIO, keys=keys, fail=False)
    assert len(result["requests"]) == 1
    request = result["requests"][0]
    assert (request["path"], request["method"]) == ("/models", "POST")
    assert request["payload"]["provider"] == "draft-provider"
    if expected is None:
        assert "api_key" not in request["payload"]
    else:
        assert request["payload"]["api_key"] == expected
    assert result["unchangedAfterRead"]
    assert result["models"] == [{"model": "fixture-alpha", "name": "", "params": ""}]
    assert result["renders"] == 1
    assert result["original"] == {"providers": []}


def test_models_discovery_web_failed_read_keeps_unsaved_draft(tmp_path):
    result = run_native_web_scenario(tmp_path, SCENARIO, keys=[], fail=True)
    assert len(result["requests"]) == 1
    assert result["unchangedAfterRead"] and result["models"] == []
    assert result["renders"] == 0
    assert "先填好API Key" in result["status"]


TAMS_TRIGGER_SCENARIO = r"""
(async () => {
  const { createProviderEditor } = await import('./provider-editor.js');
  const provider = {id: 'tams', template_key: 'tensorart_tams', models: [
    {model: '111', name: 'Qwen', lora_trigger_word: ''},
    {model: '222', name: 'K2', lora_trigger_word: '<k2>'},
  ]};
  const state = {saving: false, selected: 'tams', config: {providers: [provider], chains: {}},
    fields: {}, templates: [], modelRowMeta: {max_models_per_provider: 100}};
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) if (value != null) node.setAttribute(key, value);
    node.append(...children); return node;
  };
  const editor = createProviderEditor({state, api: async () => ({}), providerRequiredFields: () => [],
    selectedProvider: () => provider, providerKeysField: () => el('div'), renameProvider: () => {},
    render: () => {}, updateTopbar: () => {}, providerComplete: () => true,
    ui: {el, iconNode: () => el('span'), toast: () => {}, $: () => null, readControl: () => ''}});
  const closedRows = editor.renderModelRows(provider);
  const closedTriggerCount = closedRows.querySelectorAll('input[data-model-field="lora_trigger_word"]').length;
  editor.handleModelRowAction(closedRows.querySelector('[data-action="model-row-params"]'));
  const rows = editor.renderModelRows(provider);
  const detail = rows.querySelector('.model-row-detail');
  const inputs = rows.querySelectorAll('input[data-model-field="lora_trigger_word"]');
  const insideDetail = detail && detail.querySelectorAll('input[data-model-field="lora_trigger_word"]').length === inputs.length;
  inputs[0].value = '<qwen-style>';
  editor.onModelRowChange(inputs[0]);
  const nonTams = {id: 'other', template_key: 'openai_images', models: [{model: '333', name: 'Other'}]};
  const nonTamsRows = editor.renderModelRows(nonTams);
  return {closedTriggerCount, insideDetail,
    nonTamsTriggerCount: nonTamsRows.querySelectorAll('input[data-model-field="lora_trigger_word"]').length,
    models: provider.models};
})()
""";

def test_tams_trigger_web_editor_is_row_scoped_and_inside_expanded_parameters(tmp_path):
    result = run_native_web_scenario(tmp_path, TAMS_TRIGGER_SCENARIO)
    assert result["closedTriggerCount"] == 0
    assert result["insideDetail"]
    assert result["nonTamsTriggerCount"] == 0
    assert result["models"][0]["lora_trigger_word"] == "<qwen-style>"
    assert result["models"][1]["lora_trigger_word"] == "<k2>"
