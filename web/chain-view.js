// 功能链编辑与同名别名分组；空链表示默认链路（按连接顺序用全部可用模型），实际路由仍由服务端决定。
import { chainTargetValue, chainTargetIdentity, chainTargetChoices, parseChainTarget, aliasGroups, findModelRow, modelNameKey } from "./model-presets.js";

// 每行必须是「连接 + 模型」；只有连接没有模型的旧项要重新选。
const MISSING_MODEL_TEXT = "这一行没有选模型";

export { chainConfigProblems } from "./model-presets.js";

export function createChainView(ctx) {
  const { state, dirty, render, updateTopbar } = ctx;
  const { el, iconNode, toast } = ctx.ui;

  function templateSupports(provider, feature) {
    // 服务端没下发能力表就不在这里拦，交给保存接口判断。
    const supported = state.modelRowMeta?.template_features?.[provider?.template_key];
    return Array.isArray(supported) ? supported.includes(feature) : true;
  }

  function chainTargetProblem(provider, row, feature) {
    if (!provider) return "连接不存在";
    if (provider.enabled === false) return "连接已停用";
    if (!row) return "模型不存在";
    if (!templateSupports(provider, feature)) return "这个连接不支持该功能";
    return "";
  }

  function modelChainChoices(providers, feature) {
    // 标签只说明可用性，不计算灾备顺序；实际请求顺序由服务端按链路决定。
    const useSavedCatalog = !dirty("providers");
    const catalog = state.modelCatalog?.targets || [];
    return chainTargetChoices(providers).map((choice) => {
      const provider = providers.find((entry) => entry.id === choice.provider);
      const row = findModelRow(provider, choice.model);
      let reason = chainTargetProblem(provider, row, feature);
      const saved = useSavedCatalog && catalog.find((target) => target.provider === choice.provider && target.model === choice.model);
      if (!reason && saved?.available === false) reason = "服务器目录里暂时不可用";
      return { ...choice, unavailable: Boolean(reason) || choice.disabled === true,
        label: choice.label + (reason ? "（不可用：" + reason + "）" : "") };
    });
  }

  function chainTargetOptions(item, providers, feature) {
    const current = chainTargetValue(item);
    const choices = modelChainChoices(providers, feature);
    if (!choices.some((choice) => chainTargetValue(choice) === current)) {
      const provider = providers.find((entry) => entry.id === item.provider);
      const label = !item.provider || !item.model
        ? "请选择连接和模型（数据保留）"
        : provider
          ? provider.id + " / " + item.model + "（不可用：失效引用，保存前请修复，数据保留）"
          : item.provider + " / " + item.model + "（不可用：连接已不存在，数据保留）";
      choices.unshift({ ...item, label, unavailable: true });
    }
    return choices.map((choice) => {
      const isCurrent = chainTargetValue(choice) === current;
      // 当前选中的无效项必须保持可选，否则下拉框会显示空白。
      return el("option", {
        value: chainTargetValue(choice), selected: isCurrent,
        disabled: choice.unavailable === true && !isCurrent,
      }, choice.label);
    });
  }

  function renderModelGroups() {
    // 「同名别名」卡：成员像功能链路一样列出来，能上移下移。
    // 名字只在这里显示，改名去「服务商」页的模型行；排在上面的先试。
    const wrap = el("div", { class: "model-groups" });
    const providers = state.config.providers || [];
    const features = (state.features || []).map((feature) => feature.key);
    const groups = aliasGroups(providers, state.config.chains || {}, features, state.config.alias_order || {})
      .filter((group) => group.members.length > 1);
    if (!groups.length) return wrap;
    const draft = dirty("providers") || dirty("chains");
    wrap.append(
      el("h4", {}, "同名别名" + (draft ? "（未保存草稿）" : "")),
      el("div", { class: "hint" },
        "把同一个别名的模型行排成一条顺序：点名这个别名时，从最上面开始试，试不通再往下换；改名到「服务商」页的模型行里改。")
    );
    for (const group of groups) {
      // 行的身份是「连接 + 模型」，重绘前后都靠它定位。
      const targets = JSON.stringify(group.members.map((member) => [member.provider, member.model]));
      const rows = el("div", { class: "model-group-rows" });
      group.members.forEach((member, index) => {
        const moveButton = (delta, label) => el("button", {
          type: "button",
          class: "btn ghost",
          "data-action": "alias-move",
          "data-alias-members": targets,
          // 组里各行的别名可能大小写不同，键名固定用这一组显示的那个，别跟着换行漂移。
          "data-alias-name": group.name,
          "data-index": String(index),
          "data-delta": String(delta),
          disabled: index + delta < 0 || index + delta >= group.members.length,
          title: label,
        }, label);
        rows.append(el("div", { class: "model-group-row" },
          el("span", { class: "idx" }, String(index + 1)),
          el("span", { class: "model-group-name" }, member.provider + " / " + member.model),
          el("div", { class: "chain-actions" }, moveButton(-1, "上移"), moveButton(1, "下移"))));
      });
      wrap.append(el("div", { class: "model-group" },
        el("div", { class: "model-group-head" },
          el("span", { class: "model-group-alias" }, group.name),
          el("span", { class: "hint" },
            "这一组 " + group.members.length + " 行 · 改名到「服务商」页的模型行里改")),
        rows));
    }
    return wrap;
  }

  function renderChains(root) {
    const providers = state.config.providers || [];
    const wrap = el("div", {});
    if (!providers.length) {
      wrap.append(
        el(
          "div",
          { class: "card" },
          el(
            "div",
            { class: "blank" },
            iconNode("plug"),
            el("strong", {}, "先添加服务商"),
            el("p", {}, "有了连接和模型，这里才能排顺序")
          )
        )
      );
      root.append(wrap);
      return;
    }
    for (const feature of state.features) {
      const chain = state.config.chains?.[feature.key] || [];
      const card = el("div", { class: "card chain-card" });
      const body = el("div", { class: "card-body" });
      body.append(
        el(
          "div",
          { class: "chain-title" },
          el("h3", {}, feature.label || feature.key),
          el("span", { class: "hint" }, feature.hint || "")
        )
      );
      const rows = el("div", { class: "chain-rows" });
      if (!chain.length) {
        rows.append(el("div", { class: "empty" }, "还没有排顺序：不排就用默认链路，按服务商列表顺序把可用模型依次试一遍。"));
      }
      chain.forEach((item, index) => {
        rows.append(
          el(
            "div",
            { class: "chain-row" },
            el("div", { class: "idx" }, String(index + 1)),
            el(
              "select",
              {
                "data-chain": feature.key,
                "data-chain-index": String(index),
                "data-chain-field": "target",
              },
              ...chainTargetOptions(item, providers, feature.key)
            ),
            el("input", {
              type: "text",
              class: "output",
              value: item.output || "",
              placeholder: "画幅（可留空）",
              "data-chain": feature.key,
              "data-chain-index": String(index),
              "data-chain-field": "output",
            }),
            el(
              "div",
              { class: "chain-actions" },
              el(
                "button",
                {
                  class: "btn ghost icon-btn small",
                  type: "button",
                  title: "上移",
                  "data-action": "chain-move",
                  "data-feature": feature.key,
                  "data-index": String(index),
                  "data-delta": "-1",
                  disabled: index === 0,
                },
                iconNode("up")
              ),
              el(
                "button",
                {
                  class: "btn ghost icon-btn small",
                  type: "button",
                  title: "下移",
                  "data-action": "chain-move",
                  "data-feature": feature.key,
                  "data-index": String(index),
                  "data-delta": "1",
                  disabled: index === chain.length - 1,
                },
                iconNode("down")
              ),
              el(
                "button",
                {
                  class: "btn ghost icon-btn small",
                  type: "button",
                  title: "移除",
                  "data-action": "chain-remove",
                  "data-feature": feature.key,
                  "data-index": String(index),
                },
                iconNode("close")
              )
            )
          )
        );
        if (!item.provider || !item.model) {
          rows.append(el("div", { class: "hint", style: "color: var(--danger)" }, MISSING_MODEL_TEXT));
        }
      });
      body.append(rows, el("div", { class: "hint model-chain-hint" },
        "不排顺序就是默认链路：按服务商列表顺序自动试用可用模型。每一行都要选连接和模型，没选的行不能保存。"));
      const available = modelChainChoices(providers, feature.key).filter((target) =>
        !target.unavailable && !chain.some((item) => chainTargetIdentity(item, providers) === chainTargetIdentity(target, providers))
      );
      body.append(
        el(
          "div",
          { class: "chain-add" },
          el(
            "select",
            { "data-chain-add": feature.key, disabled: available.length === 0 },
            el(
              "option",
              { value: "" },
              available.length ? "添加连接和模型…" : "可用的模型都已在链路上"
            ),
            ...available.map((target) => el("option", { value: chainTargetValue(target) }, target.label))
          )
        )
      );
      card.append(body);
      wrap.append(card);
    }
    // 同名别名放在所有功能链卡之后、模型总览之前，卡与卡之间和其它卡一样留 12px。
    const groups = renderModelGroups();
    if (groups.children.length) wrap.append(el("div", { class: "card model-groups-card" },
      el("div", { class: "card-body" }, groups)));
    root.append(wrap);
  }

  function handleChainAction(button) {
    const action = button.dataset.action;
    if (action === "alias-move") {
      moveAliasMember(button);
      return true;
    }
    if (action === "chain-move") {
      const feature = button.dataset.feature;
      const index = Number(button.dataset.index);
      const delta = Number(button.dataset.delta);
      const chain = state.config.chains?.[feature] || [];
      const next = index + delta;
      if (next < 0 || next >= chain.length) return true;
      [chain[index], chain[next]] = [chain[next], chain[index]];
      render();
      return true;
    }
    if (action === "chain-remove") {
      const feature = button.dataset.feature;
      const index = Number(button.dataset.index);
      state.config.chains[feature].splice(index, 1);
      render();
      return true;
    }
    return false;
  }

  function aliasOrderMap() {
    // alias_order 只存「别名 → 连接 + 模型」，坏值当空处理，不拦保存。
    const raw = state.config.alias_order;
    return raw && typeof raw === "object" && !Array.isArray(raw) ? raw : null;
  }

  function rememberAliasOrder(alias, members) {
    if (!alias) return;
    if (!aliasOrderMap()) state.config.alias_order = {};
    const order = state.config.alias_order;
    const key = modelNameKey(alias);
    for (const existing of Object.keys(order)) {
      if (existing !== alias && modelNameKey(existing) === key) delete order[existing];
    }
    order[alias] = members.map(([provider, model]) => ({ provider, model }));
  }

  function moveAliasMember(button) {
    // 上移/下移只调这个别名跨连接的先后，保存「链路」时一起提交。
    if (state.saving) return;
    let members = [];
    try { members = JSON.parse(button.dataset.aliasMembers || "[]"); } catch { members = []; }
    if (!Array.isArray(members) || !members.length) return;
    const index = Number(button.dataset.index);
    const delta = Number(button.dataset.delta);
    const next = index + delta;
    if (!Number.isInteger(index) || !Number.isInteger(delta) || next < 0 || next >= members.length) return;
    const providers = state.config.providers || [];
    [members[index], members[next]] = [members[next], members[index]];
    let alias = String(button.dataset.aliasName || "").trim();
    for (const pair of members) {
      if (alias) break;
      if (!Array.isArray(pair)) continue;
      const row = findModelRow(providers.find((item) => item.id === pair[0]), pair[1]);
      alias = String(row?.name ?? "").trim();
    }
    rememberAliasOrder(alias, members);
    render();
    updateTopbar();
  }

  function onChainChange(target) {
    if (target.matches("[data-chain-field]")) {
      const feature = target.dataset.chain;
      const index = Number(target.dataset.chainIndex);
      const chain = state.config.chains?.[feature];
      if (!chain || !chain[index]) return true;
      const item = chain[index];
      if (target.dataset.chainField === "target") {
        const choice = parseChainTarget(target.value);
        if (!choice) return true;
        const providers = state.config.providers || [];
        if (chain.some((other) => other !== item && chainTargetIdentity(other, providers) === chainTargetIdentity(choice, providers))) {
          toast("这个模型已经在当前链路里了", "error"); render(); return true;
        }
        item.provider = choice.provider;
        item.model = choice.model;
        if (!Object.prototype.hasOwnProperty.call(item, "output")) item.output = "";
        render();
      } else {
        item[target.dataset.chainField] = target.value;
        updateTopbar();
      }
      return true;
    }
    if (target.matches("[data-chain-add]")) {
      const feature = target.dataset.chainAdd;
      if (!target.value) return true;
      const providers = state.config.providers || [];
      // 新加入的链路项必须同时带连接和模型，不再有只填连接的写法。
      const choice = parseChainTarget(target.value);
      if (!choice) return true;
      if (!state.config.chains) state.config.chains = {};
      const chain = state.config.chains[feature] || [];
      if (!chain.some((item) => chainTargetIdentity(item, providers) === chainTargetIdentity(choice, providers))) {
        state.config.chains[feature] = [...chain, { provider: choice.provider, model: choice.model, output: "" }];
      }
      render();
      return true;
    }
    return false;
  }

  return { modelChainChoices, chainTargetOptions, renderModelGroups, renderChains, handleChainAction, onChainChange };
}
