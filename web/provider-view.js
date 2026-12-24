// 连接列表、可用状态、选择及增删改名；凭据归属仍由配置控制器统一管理。
import { providerModels, rowLabel } from "./model-presets.js";

export function createProviderView(ctx) {
  const { state, render, save, saveScopes, renderProviderEditor, renderChains, renderModelOverview } = ctx;
  const { el, iconNode, confirmAction, toast } = ctx.ui;

  const healthRows = new WeakMap();

  function providerRow(provider, template, onClick, highlight = false) {
    // 连接只描述账号和网络；这里只汇总这个连接里配了哪些模型行。
    const rows = providerModels(provider);
    const models = rows.length
      ? rows.length + " 个模型：" + rows.map((row) => rowLabel(row)).join("、")
      : "还没有模型";
    const detail = (template?.label || provider.template_key || "未选类型") + " · " + models;
    const dot = el("span", { class: "dot" });
    const detailNode = el("span", { class: "detail" }, detail);
    const row = el(
      "button",
      {
        class: "provider-row",
        type: "button",
        "data-selected": highlight && provider.id === state.selected ? "true" : false,
        onclick: onClick,
      },
      dot,
      el("span", { class: "meta" }, el("span", { class: "name" }, provider.id || "未命名"), detailNode)
    );
    const binding = { provider, dot, detailNode, badge: null };
    healthRows.set(row, binding);
    updateProviderHealth(binding);
    return row;
  }

  function updateProviderHealth(binding) {
    const { provider, dot, detailNode } = binding;
    const health = providerHealth(provider.id);
    const warning = (health?.cooling_seconds || 0) > 0 || !providerComplete(provider);
    const classes = warning ? "dot warn" : "dot ok";
    if (dot.className !== classes) dot.className = classes;
    const text = healthText(health);
    if (text) {
      if (!binding.badge) {
        binding.badge = el("span", { class: "health" }, text);
        detailNode.append(binding.badge);
      } else if (binding.badge.textContent !== text) binding.badge.textContent = text;
    } else if (binding.badge) {
      binding.badge.remove();
      binding.badge = null;
    }
  }

  // 健康回包只更新圆点和提示，不替换可点的连接行。
  function refreshProviderRows(root) {
    for (const row of root.querySelectorAll(".provider-row")) {
      const binding = healthRows.get(row);
      if (binding) updateProviderHealth(binding);
    }
  }

  function providerHealth(providerId) {
    return (state.metrics || []).find((row) => row.id === providerId) || null;
  }

  function healthText(row) {
    if (!row) return "";
    if ((row.cooling_seconds || 0) > 0) return "冷却 " + Math.ceil(row.cooling_seconds) + " 秒";
    if (row.success_rate === null || row.success_rate === undefined) return "";
    const percent = Math.round(row.success_rate * 100);
    const median = row.p50_ms ? (row.p50_ms / 1000).toFixed(1) + " 秒" : "-";
    return "成功率 " + percent + "% · 中位 " + median;
  }

  function providerRequiredFields(provider) {
    // 必填项由服务端按连接类型下发；模型写在模型行里，不再列在必填项里。
    return state.required[provider.template_key] || [];
  }

  function providerComplete(provider) {
    if (!String(provider.id || "").trim()) return false;
    const required = providerRequiredFields(provider);
    return required.every((field) => {
      const value = provider[field];
      return Array.isArray(value) ? value.length > 0 : String(value || "").trim().length > 0;
    });
  }

  function providerTab() {
    return state.providerTab === "chains" ? "chains" : "connections";
  }

  function renderProviderTabs() {
    const active = providerTab();
    const bar = el("div", { class: "tabs provider-tabs", role: "tablist" });
    for (const [key, label] of [["connections", "服务商"], ["chains", "功能链路"]]) {
      bar.append(el("button", {
        type: "button",
        role: "tab",
        "data-action": "provider-tab",
        "data-tab": key,
        "aria-selected": key === active ? "true" : "false",
      }, label));
    }
    return bar;
  }

  // 「功能链路」标签页：每个功能排一个顺序，顺序就是兜底顺序；留空就是默认链路。
  function renderChainTab(root) {
    const wrap = el("div", { class: "chain-page" });
    const chains = el("div", {});
    renderChains(chains);
    wrap.append(chains);
    if (typeof renderModelOverview === "function") wrap.append(renderModelOverview());
    root.append(wrap);
  }

  function renderProviders(root) {
    root.append(renderProviderTabs());
    if (providerTab() === "chains") renderChainTab(root);
    else renderConnections(root);
  }

  function renderConnections(root) {
    const providers = state.config.providers || [];
    const split = el("div", { class: "split" });

    const list = el("div", { class: "card panel-list" });
    list.append(
      el(
        "div",
        { class: "list-head" },
        el("strong", { style: "font-size:12px" }, "连接（" + providers.length + "）"),
        el("span", { class: "spacer", style: "margin-left:auto" }),
        el(
          "button",
          { class: "btn small", type: "button", "data-action": "provider-add" },
          iconNode("plus"),
          "新增"
        )
      )
    );
    if (!providers.length) {
      list.append(el("div", { class: "empty" }, "还没有服务商，点上面的新增开始"));
    } else {
      for (const provider of providers) {
        const template = state.templates.find((item) => item.key === provider.template_key);
        list.append(
          providerRow(provider, template, () => {
            if (state.selected !== provider.id) state.modelSelectionEpoch += 1;
            state.selected = provider.id;
            state.providerError = "";
            render();
          }, true)
        );
      }
    }
    split.append(list, renderProviderEditor());
    root.append(split);
  }

  function selectedProvider() {
    return (state.config.providers || []).find((item) => item.id === state.selected) || null;
  }

  function addProvider() {
    const providers = state.config.providers;
    const template = state.templates[0];
    if (!template) return;
    const blank = providers.find((item) => !String(item.id || "").trim());
    if (blank) {
      state.selected = blank.id;
      state.providerError = "";
      toast("先给当前新连接填好服务商 ID，再新增下一个连接", "error");
      render();
      return;
    }
    const defaults = structuredClone(state.providerDefaults[template.key] || {});
    // 新连接自带空模型列表；ID 留给用户填写，保存前会检查非空与唯一。
    providers.push({ ...defaults, id: "", template_key: template.key, models: [] });
    state.modelSelectionEpoch += 1;
    state.selected = "";
    state.providerError = "";
    render();
  }

  function providerChainNames(providerId) {
    return Object.entries(state.config.chains || {})
      .filter(([, chain]) => (chain || []).some((item) => item.provider === providerId))
      .map(([feature]) => feature);
  }

  async function deleteProvider() {
    const provider = selectedProvider();
    if (!provider || state.saving) return;
    const used = providerChainNames(provider.id);
    // 删除连接不再要求先去功能链路手工摘掉：摘掉它在链路里的位置，别动链上其它目标。
    const labels = new Map((state.features || []).map((feature) => [feature?.key, feature?.label || feature?.key]));
    const names = used.map((feature) => labels.get(feature) || feature);
    const hint = used.length
      ? "功能链里这些目标会一起去掉这个连接、其它目标保留：" + names.join("、") + "。"
      : "";
    if (!confirmAction("删除服务商「" + provider.id + "」？这个连接里的模型行也会一起删除。" + hint)) {
      return;
    }
    const beforeProviders = state.config.providers;
    const beforeChains = state.config.chains;
    const beforeAliasOrder = state.config.alias_order;
    state.config.providers = beforeProviders.filter((item) => item.id !== provider.id);
    if (used.length) {
      const chains = {};
      for (const [feature, chain] of Object.entries(beforeChains || {})) {
        // 只摘掉指向这个连接的项，剩下的顺序原样保留；链变空就按默认链路走。
        chains[feature] = (chain || []).filter((item) => item.provider !== provider.id);
      }
      state.config.chains = chains;
      if (beforeAliasOrder && typeof beforeAliasOrder === "object") {
        const aliasOrder = {};
        for (const [name, items] of Object.entries(beforeAliasOrder)) {
          const kept = (items || []).filter((item) => item.provider !== provider.id);
          if (kept.length) aliasOrder[name] = kept;
        }
        state.config.alias_order = aliasOrder;
      }
    }
    state.selected = state.config.providers[0]?.id || null;
    render();
    const saved = used.length ? await saveScopes(["providers", "chains"]) : await save();
    if (!saved) {
      // 删除须保存成功才生效；服务端拒绝时恢复原卡片和原链路。
      state.config.providers = beforeProviders;
      if (used.length) {
        state.config.chains = beforeChains;
        state.config.alias_order = beforeAliasOrder;
      }
      state.selected = provider.id;
      render();
    }
  }

  function renameProvider(nextId) {
    const provider = selectedProvider();
    if (!provider) return;
    const clean = String(nextId || "").trim();
    if (!clean || clean === provider.id) {
      render();
      return;
    }
    if ((state.config.providers || []).some((item) => item.id === clean)) {
      toast("已经有叫「" + clean + "」的服务商了", "error");
      render();
      return;
    }
    const savedId = state.providerSavedIds.get(provider);
    if ((state.original.providers || []).some(item => item.id === clean && item.id !== savedId)) {
      toast("该名称仍属于另一已保存账号，不能用改名接管其凭据", "error"); render(); return;
    }
    const previous = provider.id;
    provider.id = clean;
    // 草稿改名后仍保留原凭据归属，直到连接范围保存成功。
    state.jsonDrafts?.renameOwner(previous, clean);
    state.modelSelectionEpoch = (state.modelSelectionEpoch || 0) + 1;
    for (const [feature, chain] of Object.entries(state.config.chains || {})) {
      state.config.chains[feature] = (chain || []).map((item) =>
        item.provider === previous ? { ...item, provider: clean } : item
      );
    }
    state.selected = clean;
    render();
  }

  function handleProviderAction(button) {
    const action = button.dataset.action;
    if (action === "provider-tab") {
      const next = button.dataset.tab === "chains" ? "chains" : "connections";
      if (state.providerTab === next) return true;
      state.providerTab = next;
      render();
      return true;
    }
    if (action === "provider-add") {
      addProvider();
      return true;
    }
    if (action === "provider-delete") {
      deleteProvider();
      return true;
    }
    return false;
  }

  return { providerRow, refreshProviderRows, providerHealth, healthText, providerRequiredFields, providerComplete, renderProviders, renderConnections, selectedProvider, addProvider, providerChainNames, deleteProvider, renameProvider, handleProviderAction };
}
