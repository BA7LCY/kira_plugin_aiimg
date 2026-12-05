"""使用实际递归 Web 模块与假 DOM 核验「同名别名」手排顺序（alias_order）。

覆盖三件事：卡片按什么顺序列出成员、上移下移写回什么、保存「链路」时 alias_order
会不会一起提交；顺带盯住别名在卡片里只读（不改名）与大小写不敏感的分组。
服务端排序规则另有 tests/test_alias_order.py。
"""
from __future__ import annotations

import copy

from core import settings as S
from core.provider_registry import REQUIRED_FIELDS
from web_module_driver import run_web_scenario


_SCENARIOS = r"""
(async () => {
  const notices = [];
  Object.assign(state, input.state);
  state.view = 'providers'; state.providerTab = 'chains';
  if (!state.original) state.original = structuredClone(state.config);
  let renders = 0;
  let topbars = 0;
  render = () => { renders += 1; };
  updateTopbar = () => { topbars += 1; };
  toast = (...args) => notices.push(args);
  // 组与组之间的先后只影响摆在哪，测试按别名点名取组，别依赖整卡顺序。
  const pickGroup = (wrap) => {
    const groups = wrap.querySelectorAll('.model-group');
    if (!input.alias) return groups[0];
    return groups.find(group => {
      const node = group.querySelector('.model-group-alias');
      return String(node ? node.textContent : '').trim() === input.alias;
    }) || groups[0];
  };
  let result;
  if (input.op === 'render' || input.op === 'move') {
    const wrap = renderModelGroups();
    const groups = wrap.querySelectorAll('.model-group').map(group => {
      const control = group.querySelector('.model-group-alias');
      const firstMove = group.querySelector('[data-action="alias-move"]');
      return {
        alias: String(control ? control.textContent : '').trim(),
        aliasTag: control ? String(control.tagName).toLowerCase() : '',
        inputs: group.querySelectorAll('input').length,
        targets: JSON.parse((firstMove && firstMove.dataset.aliasMembers) || '[]'),
        names: group.querySelectorAll('.model-group-name').map(node => node.textContent),
        idx: group.querySelectorAll('.idx').map(node => node.textContent),
        hints: group.querySelectorAll('.hint').map(node => node.textContent),
        buttons: group.querySelectorAll('[data-action="alias-move"]').map(node => ({
          index: Number(node.dataset.index), delta: Number(node.dataset.delta), disabled: node.disabled,
        })),
      };
    });
    const title = wrap.querySelector('h4');
    const hint = wrap.querySelector('.hint');
    if (input.op === 'render') {
      result = { groups, groupCount: groups.length, inputs: wrap.querySelectorAll('input').length,
        title: title ? title.textContent : '', hint: hint ? hint.textContent : '' };
    } else if (input.op === 'move') {
      const rows = pickGroup(wrap).querySelectorAll('.model-group-row');
      const row = rows[input.index];
      const button = row.querySelectorAll('[data-action="alias-move"]')
        .find(node => Number(node.dataset.delta) === input.delta);
      const handled = handleChainAction(button);
      result = { handled, order: state.config.alias_order || null, renders, topbars, groups };
    }
  } else if (input.op === 'chains') {
    root('view').replaceChildren();
    renderChains(root('view'));
    const wrap = root('view').firstElementChild;
    const children = wrap ? wrap.children : [];
    result = {
      classes: children.map(node => node.className),
      chainCards: wrap ? wrap.querySelectorAll('.chain-card').length : -1,
      groupRows: wrap ? wrap.querySelectorAll('.model-group-row').length : -1,
      lastHasGroups: Boolean(children.length)
        && String(children[children.length - 1].className || '').includes('model-groups-card'),
    };
  } else if (input.op === 'groups') {
    result = aliasGroups(
      state.config.providers || [],
      state.config.chains || {},
      (state.features || []).map(feature => feature.key),
      state.config.alias_order || {},
    ).map(group => ({
      name: group.name,
      source: group.order_source,
      members: group.members.map(member => member.provider + '/' + member.model),
    }));
  } else if (input.op === 'scope') {
    const payload = scopePayload(state.config, 'chains');
    result = {
      keys: Object.keys(payload),
      chains: JSON.parse(JSON.stringify(payload.chains || {})),
      hasAliasOrder: Object.prototype.hasOwnProperty.call(payload, 'alias_order'),
      aliasOrder: payload.alias_order || null,
      dirty: dirty('chains'),
      dirtyProviders: dirty('providers'),
      saved: JSON.parse(JSON.stringify(state.config.alias_order || null)),
    };
  } else throw new Error('Unknown alias order scenario: ' + input.op);
  return result;
})()
"""


def _provider(provider_id: str, models: list, template_key: str = "openai_images") -> dict:
    provider = S.provider_defaults(template_key)
    provider.update(
        id=provider_id,
        base_url="https://" + provider_id + ".example.test",
        api_keys=["masked-key"],
        models=models,
    )
    return provider


def _android_pair():
    """两个连接各有一个「安卓」：默认组序 = 连接顺序。"""
    return [
        _provider("p1", [{"model": "m-a-1", "name": "安卓"}]),
        _provider("p2", [{"model": "m-b-1", "name": "安卓"}]),
    ]


def _two_groups():
    """两个别名各跨两个连接，用来确认改一个不动另一个。"""
    return [
        _provider("p1", [
            {"model": "m-a-1", "name": "安卓"},
            {"model": "m-a-2", "name": "苹果"},
        ]),
        _provider("p2", [
            {"model": "m-b-1", "name": "安卓"},
            {"model": "m-b-2", "name": "苹果"},
        ]),
    ]


def _run(op: str, providers=None, alias_order=None, original=None, **extra) -> dict:
    config = {"providers": providers or [], "chains": {}}
    if alias_order is not None:
        config["alias_order"] = alias_order
    state = {
        "templates": S.template_catalog(),
        "fields": S.field_meta(),
        "required": REQUIRED_FIELDS,
        "providerDefaults": {},
        "config": config,
        "original": copy.deepcopy(original) if original is not None else copy.deepcopy(config),
        "features": [
            {"key": "generate_image", "label": "生图", "hint": "画一张图"},
            {"key": "edit_image", "label": "改图", "hint": "按参考图改"},
        ],
        "modelRowMeta": {"template_features": {}},
        "modelCatalog": {"targets": []},
        "saving": False,
        "metrics": [],
        "selected": "",
    }
    return run_web_scenario(op, _SCENARIOS, state=state, **extra)


def test_alias_card_lists_rows_in_provider_order_without_manual_order():
    result = _run("render", providers=_android_pair())
    assert result["groupCount"] == 1
    group = result["groups"][0]
    assert group["alias"] == "安卓"
    assert group["names"] == ["p1 / m-a-1", "p2 / m-b-1"]
    assert group["targets"] == [["p1", "m-a-1"], ["p2", "m-b-1"]]
    assert group["idx"] == ["1", "2"]
    assert group["hints"] == ["这一组 2 行 · 改名到「服务商」页的模型行里改"]
    # 别名只读：卡片里没有输入框，名字是普通文本，改名只能去服务商页。
    assert group["aliasTag"] == "span"
    assert group["inputs"] == 0
    assert result["inputs"] == 0
    assert "同名别名" in result["title"]
    assert "未保存草稿" not in result["title"]
    assert "从最上面开始试" in result["hint"]
    # 每行「上移/下移」：首行的上移、末行的下移都禁用。
    assert [button["disabled"] for button in group["buttons"]] == [True, False, False, True]


def test_manual_order_overrides_provider_order_in_the_card():
    order = {"安卓": [
        {"provider": "p2", "model": "m-b-1"},
        {"provider": "p1", "model": "m-a-1"},
    ]}
    result = _run("render", providers=_android_pair(), alias_order=order)
    group = result["groups"][0]
    assert group["names"] == ["p2 / m-b-1", "p1 / m-a-1"]
    assert group["targets"] == [["p2", "m-b-1"], ["p1", "m-a-1"]]
    assert group["idx"] == ["1", "2"]


def test_alias_order_key_ignores_case_and_outer_spaces():
    providers = [
        _provider("p1", [{"model": "a", "name": "Android"}]),
        _provider("p2", [{"model": "b", "name": "android"}]),
    ]
    order = {" android ": [{"provider": "p2", "model": "b"}, {"provider": "p1", "model": "a"}]}
    result = _run("render", providers=providers, alias_order=order)
    assert result["groups"][0]["names"] == ["p2 / b", "p1 / a"]


def test_alias_groups_report_manual_order_source():
    order = {"安卓": [{"provider": "p2", "model": "m-b-1"}, {"provider": "p1", "model": "m-a-1"}]}
    automatic = _run("groups", providers=_android_pair())
    manual = _run("groups", providers=_android_pair(), alias_order=order)
    assert automatic == [{"name": "安卓", "source": "feature_chain_then_providers",
                          "members": ["p1/m-a-1", "p2/m-b-1"]}]
    assert manual == [{"name": "安卓", "source": "manual_alias_order",
                       "members": ["p2/m-b-1", "p1/m-a-1"]}]


def test_card_marks_unsaved_draft_when_order_differs_from_saved_config():
    providers = _android_pair()
    order = {"安卓": [{"provider": "p2", "model": "m-b-1"}, {"provider": "p1", "model": "m-a-1"}]}
    saved = {"providers": providers, "chains": {}}
    result = _run("render", providers=providers, alias_order=order, original=saved)
    assert "未保存草稿" in result["title"]


def test_card_is_placed_after_chain_cards():
    result = _run("chains", providers=_android_pair())
    assert result["chainCards"] == 2
    assert result["groupRows"] == 2
    assert result["classes"][:-1] == ["card chain-card", "card chain-card"]
    assert result["lastHasGroups"] is True


def test_move_down_writes_manual_order_and_rerenders():
    result = _run("move", providers=_android_pair(), alias="安卓", index=0, delta=1)
    assert result["handled"] is True
    assert result["order"] == {"安卓": [
        {"provider": "p2", "model": "m-b-1"},
        {"provider": "p1", "model": "m-a-1"},
    ]}
    assert result["renders"] == 1
    assert result["topbars"] == 1
    assert result["groups"][0]["names"] == ["p1 / m-a-1", "p2 / m-b-1"]


def test_move_up_on_first_row_is_a_no_op():
    result = _run("move", providers=_android_pair(), alias="安卓", index=0, delta=-1)
    assert result["handled"] is True
    assert result["order"] is None
    assert result["renders"] == 0
    assert result["topbars"] == 0


def test_move_keeps_the_other_alias_order_untouched():
    order = {"苹果": [
        {"provider": "p2", "model": "m-b-2"},
        {"provider": "p1", "model": "m-a-2"},
    ]}
    result = _run("move", providers=_two_groups(), alias_order=order, alias="安卓", index=0, delta=1)
    assert result["order"]["苹果"] == order["苹果"]
    assert result["order"]["安卓"] == [
        {"provider": "p2", "model": "m-b-1"},
        {"provider": "p1", "model": "m-a-1"},
    ]


def test_card_alias_is_read_only_text_without_inputs():
    result = _run("render", providers=_two_groups())
    assert result["inputs"] == 0
    assert sorted(group["alias"] for group in result["groups"]) == ["安卓", "苹果"]
    for group in result["groups"]:
        assert group["aliasTag"] == "span"
        assert group["inputs"] == 0
    # 提示说清改名去哪：不再暗示卡片里能就地改。
    assert "改名到「服务商」页的模型行里改" in result["hint"]
    assert "改名到「服务商」页的模型行里改" in result["groups"][0]["hints"][0]


def test_same_alias_in_different_case_is_one_group_and_moves_together():
    providers = [
        _provider("p1", [{"model": "a", "name": "Qwen"}]),
        _provider("p2", [{"model": "b", "name": "qwen"}]),
    ]
    render = _run("render", providers=providers)
    assert render["groupCount"] == 1
    group = render["groups"][0]
    assert group["alias"] == "Qwen"
    assert group["aliasTag"] == "span"
    assert group["names"] == ["p1 / a", "p2 / b"]
    moved = _run("move", providers=providers, alias="Qwen", index=0, delta=1)
    assert moved["order"] == {"Qwen": [
        {"provider": "p2", "model": "b"},
        {"provider": "p1", "model": "a"},
    ]}


def test_chain_save_scope_carries_alias_order():
    order = {"安卓": [{"provider": "p2", "model": "m-b-1"}, {"provider": "p1", "model": "m-a-1"}]}
    result = _run("scope", providers=_android_pair(), alias_order=order)
    assert result["keys"] == ["chains", "alias_order"]
    assert result["chains"] == {}
    assert result["hasAliasOrder"] is True
    assert result["aliasOrder"] == order
    assert result["dirty"] is False
    assert result["dirtyProviders"] is False


def test_chain_save_scope_omits_alias_order_key_when_config_has_none():
    result = _run("scope", providers=_android_pair())
    assert result["keys"] == ["chains"]
    assert result["hasAliasOrder"] is False


def test_alias_order_change_marks_only_the_chain_scope_dirty():
    providers = _android_pair()
    order = {"安卓": [{"provider": "p2", "model": "m-b-1"}, {"provider": "p1", "model": "m-a-1"}]}
    saved = {"providers": providers, "chains": {}}
    result = _run("scope", providers=providers, alias_order=order, original=saved)
    assert result["dirty"] is True
    assert result["dirtyProviders"] is False
    assert result["saved"] == order
