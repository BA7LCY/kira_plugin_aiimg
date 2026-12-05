"""同名别名卡的展示位置：使用实际 Web 模块，仅替换 DOM 和离线传输。

1.0 里「同名别名」是拿各连接里的模型行算出来的：卡片只出现在「功能链路」页的
功能链卡之后，用来排同名行先试谁；「服务商」页的连接表单里只有模型目录。
0.15.0 之前那张卡读服务端 model_catalog.groups、挂在模型页里的写法已经删除，
这里不再伪造那种目录。
"""
from __future__ import annotations

import pytest

if __package__:
    from .web_module_driver import node_executable, run_web_scenario
else:
    from web_module_driver import node_executable, run_web_scenario

pytestmark = pytest.mark.skipif(node_executable() is None, reason="离线 WebUI 检查需要 Node.js")

GROUP_SCENARIO = r"""
(async () => {
  const clone = value => structuredClone(value);
  const features = [
    { key: 'generate_image', label: '绘图' }, { key: 'generate_image_batch', label: '批量绘图' },
    { key: 'edit_image', label: '编辑' }, { key: 'generate_selfie', label: '自拍' },
    { key: 'generate_video', label: '视频' },
  ];
  const row = (model, name = '') => ({ model, name, params: '' });
  const provider = (id, rows) => ({ id, template_key: 'openai_images', enabled: true,
    base_url: 'https://' + id + '.models.invalid', api_keys: ['mock-only'], models: rows });
  const savedProviders = () => [
    provider('north', [row('north-apple', '苹果')]),
    provider('south', [row('south-apple', '苹果'), row('south-android', '安卓')]),
    provider('west', [row('west-android', '安卓')]),
  ];
  const config = { providers: savedProviders(), chains: Object.fromEntries(features.map(feature => [feature.key, []])) };
  if (input.unused_alias) {
    // 两个连接里同名、却没有任何功能链引用它：分组只看模型行，仍然要列出来。
    config.providers[0].models.push(row('north-nebula', '星云'));
    config.providers[2].models.push(row('west-nebula', '星云'));
  }
  const data = { config, revision: 'r1', features,
    templates: [{ key: 'openai_images', kind: 'image', label: '图片接口' }],
    fields: { base_url: { type: 'text' }, api_keys: { type: 'list' } },
    meta: { model_row_meta: { template_features: {}, max_models_per_provider: 100 } },
    model_catalog: { targets: [], groups: [], errors: {} },
  };
  applyConfig(clone(data));
  state.view = 'providers';
  state.providerTab = 'chains';
  state.selected = input.selected === undefined ? 'north' : input.selected;
  const requests = [], messages = [];
  toast = (message, type) => messages.push({ message, type });
  let server = clone(config);
  api = async (path, options = {}) => {
    if (path !== '/config' || options.method !== 'PUT') throw new Error('Unexpected offline request: ' + path);
    const body = JSON.parse(options.body);
    requests.push({ path, method: options.method, body });
    server = { ...server, ...clone(body.config) };
    if (input.op === 'refresh' && body.config.providers) {
      // 服务商保存后服务器多返回一行同名模型：卡片要按服务器返回重建，而不是留着草稿里的分组。
      server.providers = server.providers.map(item => item.id === 'west'
        ? { ...item, models: [...item.models.filter(model => model.model !== 'west-apple'), row('west-apple', '苹果')] }
        : item);
    }
    return { ...clone(data), config: clone(server), revision: 'r' + (requests.length + 1) };
  };
  const groupRows = () => root('view').querySelectorAll('.model-group').map(group => ({
    alias: String(group.querySelector('.model-group-alias')?.textContent || '').trim(),
    names: group.querySelectorAll('.model-group-name').map(node => node.textContent),
    idx: group.querySelectorAll('.idx').map(node => node.textContent),
    targets: JSON.parse(group.querySelector('[data-action="alias-move"]')?.dataset.aliasMembers || '[]'),
    hint: group.querySelector('.hint')?.textContent || '',
  }));
  const snapshot = () => {
    const card = root('view').querySelector('.model-groups-card');
    const host = card ? card.parentElement : null;
    const children = host ? host.children : [];
    return {
      cards: root('view').querySelectorAll('.model-groups-card').length,
      blocks: root('view').querySelectorAll('.model-groups').length,
      heading: root('view').querySelector('.model-groups h4')?.textContent || '',
      hint: root('view').querySelector('.model-groups .hint')?.textContent || '',
      rows: groupRows(),
      chainCards: host ? host.querySelectorAll('.chain-card').length : 0,
      groupCardLast: Boolean(card) && children[children.length - 1] === card,
      text: root('view').querySelector('.model-groups')?.textContent || '',
      view: root('view').textContent,
    };
  };
  const expected = () => [
    { alias: '苹果', names: ['north / north-apple', 'south / south-apple'] },
    { alias: '安卓', names: ['south / south-android', 'west / west-android'] },
  ];
  const beforeConfig = JSON.stringify(state.config), beforeCatalog = JSON.stringify(state.modelCatalog);
  const makeDraft = source => {
    // 两个范围各挑一处不改变分组内容的改动：改连接地址、往链路里加一条已有目标。
    if (source === 'providers') state.config.providers[0].base_url = 'https://draft.invalid';
    else state.config.chains.generate_image = [{ provider: 'north', model: 'north-apple', output: '' }];
  };
  switch (input.op) {
    case 'connections': {
      if (input.empty_rows) state.config.providers[0].models = [];
      state.original = clone(state.config);
      state.providerTab = 'connections';
      const stable = JSON.stringify(state.config);
      render();
      return { ...snapshot(), unchanged: stable === JSON.stringify(state.config),
        directory: root('view').textContent.includes('模型目录'),
        empty: root('view').textContent.includes('还没有模型。点上面的「获取模型名」从接口导入'),
        rows_edited: root('view').querySelectorAll('[data-model-row]').length,
        fields: root('view').querySelectorAll('[data-model-field]').map(item => item.dataset.modelField) };
    }
    case 'saved': {
      render(); const first = snapshot(); render();
      return { ...snapshot(), expected: expected(), repeated: JSON.stringify(first) === JSON.stringify(snapshot()),
        config_unchanged: beforeConfig === JSON.stringify(state.config),
        catalog_unchanged: beforeCatalog === JSON.stringify(state.modelCatalog), requests };
    }
    case 'draft': {
      makeDraft(input.source); render();
      return { ...snapshot(), expected: expected(),
        dirty_providers: dirty('providers'), dirty_chains: dirty('chains'),
        config_unchanged: beforeConfig !== JSON.stringify(state.config),
        catalog_unchanged: beforeCatalog === JSON.stringify(state.modelCatalog), requests };
    }
    case 'refresh': {
      makeDraft(input.source);
      state.providerTab = input.source === 'providers' ? 'connections' : 'chains';
      render();
      const saved = await save();
      state.providerTab = 'chains';
      render();
      return { ...snapshot(), saved, requests, expected: [],
        dirty_providers: dirty('providers'), dirty_chains: dirty('chains'), revision: state.revision };
    }
    case 'partial': {
      makeDraft('providers'); makeDraft('chains'); render();
      const savedChain = await save();
      const partial = { ...snapshot(), dirty_providers: dirty('providers'), dirty_chains: dirty('chains') };
      const savedProvider = await saveConfigurationScopes(['providers']);
      return { ...snapshot(), savedChain, savedProvider, partial, requests,
        dirty_providers: dirty('providers'), dirty_chains: dirty('chains') };
    }
    case 'empty': {
      if (input.empty === 'providers') state.config.providers = [];
      else if (input.empty === 'catalog') state.modelCatalog = null;
      else if (input.empty === 'groups') state.modelCatalog = { targets: [], defaults: {} };
      else if (input.empty === 'empty_groups') state.modelCatalog = { groups: {} };
      else if (input.empty === 'null_groups') state.modelCatalog = { groups: { generate_image: null } };
      else throw new Error('Unknown empty fixture');
      state.original = clone(state.config);
      const stable = JSON.stringify(state.config);
      render();
      return { ...snapshot(), unchanged: stable === JSON.stringify(state.config), requests };
    }
    default: throw new Error('Unknown group-location scenario: ' + input.op);
  }
})()
"""


def _run(name: str, **values) -> dict:
    return run_web_scenario(name, GROUP_SCENARIO, **values)


def _rows(result: dict) -> list[tuple[str, list[str]]]:
    return [(row["alias"], row["names"]) for row in result["rows"]]


def test_provider_connections_tab_shows_model_rows_without_the_alias_group_card() -> None:
    result = _run("connections")
    assert result["cards"] == result["blocks"] == 0 and not result["rows"]
    assert result["unchanged"]
    assert result["directory"]
    assert result["rows_edited"] == 1
    assert result["fields"] == ["model", "name"]


def test_provider_connections_tab_without_model_rows_points_at_the_model_directory() -> None:
    result = _run("connections", empty_rows=True)
    assert result["cards"] == result["blocks"] == 0 and not result["rows"]
    assert result["unchanged"]
    assert result["directory"] and result["empty"]
    assert result["rows_edited"] == 0


@pytest.mark.parametrize("selected", ["north", "west", None])
def test_chain_tab_shows_all_saved_groups_without_provider_filter(selected: str | None) -> None:
    result = _run("saved", selected=selected)
    assert result["cards"] == result["blocks"] == 1
    assert result["heading"] == "同名别名"
    assert "从最上面开始试" in result["hint"]
    # 五个功能各一张链路卡，同名别名卡排在它们之后。
    assert result["chainCards"] == 5 and result["groupCardLast"]
    assert _rows(result) == [
        ("苹果", ["north / north-apple", "south / south-apple"]),
        ("安卓", ["south / south-android", "west / west-android"]),
    ]
    assert [row["idx"] for row in result["rows"]] == [["1", "2"], ["1", "2"]]
    assert [row["targets"] for row in result["rows"]] == [
        [["north", "north-apple"], ["south", "south-apple"]],
        [["south", "south-android"], ["west", "west-android"]],
    ]
    assert [row["hint"] for row in result["rows"]] == ["这一组 2 行 · 改名到「服务商」页的模型行里改"] * 2
    assert result["repeated"] and result["config_unchanged"] and result["catalog_unchanged"]
    assert not result["requests"]


def test_chain_tab_lists_alias_groups_that_no_chain_references() -> None:
    result = _run("saved", unused_alias=True)
    assert result["cards"] == result["blocks"] == 1
    rows = {row["alias"]: row["names"] for row in result["rows"]}
    assert len(result["rows"]) == 3
    # 分组只看连接里的模型行；没有功能链引用、也没有服务端目录都不会漏掉。
    assert rows["星云"] == ["north / north-nebula", "west / west-nebula"]
    assert rows["苹果"] == ["north / north-apple", "south / south-apple"]
    assert not result["requests"]


@pytest.mark.parametrize("source", ["providers", "chains"])
def test_chain_tab_marks_either_dirty_scope_as_unsaved_draft(source: str) -> None:
    result = _run("draft", source=source)
    assert result["cards"] == result["blocks"] == 1 and len(result["rows"]) == 2
    assert result["heading"] == "同名别名（未保存草稿）"
    assert "从最上面开始试" in result["hint"]
    assert _rows(result) == [
        ("苹果", ["north / north-apple", "south / south-apple"]),
        ("安卓", ["south / south-android", "west / west-android"]),
    ]
    assert result["dirty_" + source]
    # 只画界面：草稿改动不被渲染函数顺手写回，也不会偷偷发保存请求。
    assert result["config_unchanged"] and result["catalog_unchanged"]
    assert not result["requests"]


@pytest.mark.parametrize("source", ["providers", "chains"])
def test_save_rebuilds_alias_groups_from_the_server_response(source: str) -> None:
    result = _run("refresh", source=source)
    assert result["saved"] and result["revision"] == "r2"
    assert result["cards"] == result["blocks"] == 1
    assert result["heading"] == "同名别名"
    assert not result["dirty_providers"] and not result["dirty_chains"]
    assert len(result["requests"]) == 1 and set(result["requests"][0]["body"]["config"]) == {source}
    rows = {row["alias"]: row["names"] for row in result["rows"]}
    assert rows["安卓"] == ["south / south-android", "west / west-android"]
    if source == "providers":
        # 草稿里没有 west-apple 这一行；它只出现在服务端保存后的返回里，说明卡片按返回重建。
        assert rows["苹果"] == ["north / north-apple", "south / south-apple", "west / west-apple"]
    else:
        assert rows["苹果"] == ["north / north-apple", "south / south-apple"]


def test_chain_only_save_does_not_hide_unsaved_provider_draft() -> None:
    result = _run("partial")
    assert result["savedChain"] and result["savedProvider"]
    assert result["partial"]["dirty_providers"] and not result["partial"]["dirty_chains"]
    assert result["partial"]["heading"] == "同名别名（未保存草稿）"
    assert result["heading"] == "同名别名" and len(result["rows"]) == 2
    assert not result["dirty_providers"] and not result["dirty_chains"]
    assert [set(request["body"]["config"]) for request in result["requests"]] == [{"chains"}, {"providers"}]


@pytest.mark.parametrize("empty", ["providers", "catalog", "groups", "empty_groups", "null_groups"])
def test_group_card_handles_missing_providers_or_catalog(empty: str) -> None:
    result = _run("empty", empty=empty)
    assert result["unchanged"] and not result["requests"]
    if empty == "providers":
        assert result["cards"] == result["blocks"] == 0 and not result["rows"]
        assert "先添加服务商" in result["view"]
    else:
        # 服务端目录缺失只影响下拉框里的可用性说明；同名别名由连接里的模型行算，照常显示。
        assert result["cards"] == result["blocks"] == 1
        assert [row["alias"] for row in result["rows"]] == ["苹果", "安卓"]
