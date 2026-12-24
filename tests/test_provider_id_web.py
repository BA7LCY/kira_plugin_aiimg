"""服务商 ID 新增/保存行为：真实前端模块与合成 DOM 回归。"""
from web_module_driver import run_native_web_scenario


ADD_SCENARIO = r"""
(async () => {
  const { createProviderView } = await import('./provider-view.js');
  const state = {
    templates: [{key: 'flow2api_video', label: 'flow2api 视频'}],
    providerDefaults: {flow2api_video: {base_url: '', api_keys: [], generate_request_mode: 'stream', timeout_seconds: 1800, max_concurrent: 0}},
    required: {flow2api_video: ['base_url', 'api_keys']},
    config: {providers: [], chains: {}},
    original: {providers: []},
    selected: null, providerError: '', saving: false, metrics: [], features: [],
    jsonDrafts: {renameOwner: () => {}},
    providerSavedIds: new WeakMap(),
    modelSelectionEpoch: 0,
  };
  const toasts = [];
  let renders = 0;
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) if (value != null) node.setAttribute(key, value);
    node.append(...children); return node;
  };
  const view = createProviderView({
    state, render: () => {renders++;}, save: async () => true, saveScopes: async () => true,
    renderProviderEditor: () => el('div'), renderChains: () => {}, renderModelOverview: () => el('div'),
    ui: {el, iconNode: () => el('span'), toast: (...args) => toasts.push(args), confirmAction: () => true},
  });
  view.addProvider();
  const first = state.config.providers[0];
  const started = {id: first.id, template: first.template_key, models: first.models, selected: state.selected};
  const completeBeforeId = view.providerComplete(first);
  view.addProvider();
  const countAfterBlockedAdd = state.config.providers.length;
  const blockedAddToast = toasts.at(-1)?.[0] || '';
  first.id = 'video-main';
  state.selected = 'video-main';
  first.base_url = 'https://gateway.invalid/v1';
  first.api_keys = ['fixture-key'];
  const completeAfterId = view.providerComplete(first);
  view.renameProvider(' video-renamed ');
  const renamed = {id: first.id, selected: state.selected, count: state.config.providers.length};
  return {started, completeBeforeId, countAfterBlockedAdd, blockedAddToast,
    completeAfterId, renamed, renders, toasts};
})()
"""


SAVE_SCENARIO = r"""
(async () => {
  const { createConfigurationState } = await import('./configuration-state.js');
  const provider = {id: '', template_key: 'flow2api_video',
    base_url: 'https://gateway.invalid/v1', api_keys: ['fixture-key'], models: []};
  const state = {
    saving: false, view: 'providers', providerTab: 'connections', selected: '',
    providerError: '', revision: 'rev-1', sections: {},
    config: {providers: [provider], chains: {}},
    original: {providers: [], chains: {}},
    templates: [], fields: {}, features: [], providerDefaults: {}, modelRowMeta: {},
    required: {}, status: {}, notes: [],
    jsonDrafts: {firstInvalid: () => null, clear: () => {}, hasChanges: () => false},
    providerSavedIds: new WeakMap(), modelSelectionEpoch: 0, modelRequestId: 0,
  };
  const toasts = [], requests = [];
  let renders = 0;
  const api = async (path, options) => {
    const body = JSON.parse(options.body);
    requests.push({path, method: options.method, body});
    const savedProviders = JSON.parse(JSON.stringify(body.config.providers));
    return {config: {providers: savedProviders, chains: {}}, revision: 'rev-2',
      sections: {}, status: {}, notes: [],
      model_catalog: {targets: [], groups: [], errors: {}}, meta: {}};
  };
  const controller = createConfigurationState({
    state, api, render: () => {renders++;}, updateTopbar: () => {},
    validateModelConfig: () => true,
    ui: {$: () => root('view'), toast: (...args) => toasts.push(args), confirmAction: () => true},
  });
  const blankSaved = await controller.saveConfigurationScopes(['providers']);
  const blank = {saved: blankSaved, requests: requests.length, toast: toasts.at(-1)?.[0] || '',
    view: state.view, tab: state.providerTab, selected: state.selected};
  provider.id = 'video-one';
  state.selected = 'video-one';
  const validSaved = await controller.saveConfigurationScopes(['providers']);
  const valid = {saved: validSaved, requests: requests.length,
    requestId: requests[0]?.body.config.providers[0]?.id, renderCount: renders};
  state.config.providers.push({id: 'video-one', template_key: 'flow2api_video', models: []});
  const duplicateSaved = await controller.saveConfigurationScopes(['providers']);
  const duplicate = {saved: duplicateSaved, requests: requests.length,
    toast: toasts.at(-1)?.[0] || '', selected: state.selected, renders};
  return {blank, valid, duplicate, toasts};
})()
"""


def test_new_provider_starts_blank_and_requires_id(tmp_path):
    result = run_native_web_scenario(tmp_path, ADD_SCENARIO)
    assert result["started"] == {"id": "", "template": "flow2api_video", "models": [], "selected": ""}
    assert result["completeBeforeId"] is False
    assert result["countAfterBlockedAdd"] == 1
    assert "填好服务商 ID" in result["blockedAddToast"]
    assert result["completeAfterId"] is True
    assert result["renamed"] == {"id": "video-renamed", "selected": "video-renamed", "count": 1}
    assert result["renders"] == 3


def test_configuration_save_blocks_blank_and_duplicate_provider_ids(tmp_path):
    result = run_native_web_scenario(tmp_path, SAVE_SCENARIO)
    assert result["blank"]["saved"] is False
    assert result["blank"]["requests"] == 0
    assert "还没有填 ID" in result["blank"]["toast"]
    assert (result["blank"]["view"], result["blank"]["tab"]) == ("providers", "connections")
    assert result["valid"]["saved"] is True
    assert result["valid"]["requests"] == 1
    assert result["valid"]["requestId"] == "video-one"
    assert result["duplicate"]["saved"] is False
    assert result["duplicate"]["requests"] == 1
    assert "不能重复" in result["duplicate"]["toast"]
    assert result["duplicate"]["selected"] == "video-one"
