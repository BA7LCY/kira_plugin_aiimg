// 模型页：功能链路编辑器（复用链路组件）+ 只读模型总览。
// 连接里的模型行在「服务商」页改；这里只排顺序、看总览。
import { providerModels, rowLabel, rowProblems } from "./model-presets.js";

export function createModelEditor(ctx) {
  const { state, render, renderChains, openJsonDraft } = ctx;
  const { el, toast } = ctx.ui;

  function renderModelOverview() {
    const providers = state.config?.providers || [];
    const card = el("div", { class: "card model-overview" });
    const body = el("div", { class: "card-body" });
    body.append(
      el("h3", {}, "模型总览"),
      el("p", { class: "hint" }, "这里只能看，不能改。要加模型、改别名或填参数，请到「服务商」页改对应连接。")
    );
    if (!providers.length) {
      body.append(el("div", { class: "empty" }, "还没有服务商，先去「服务商」页新增连接和模型。"));
      card.append(body);
      return card;
    }
    for (const provider of providers) {
      const template = (state.templates || []).find((item) => item.key === provider.template_key);
      const rows = providerModels(provider);
      const group = el("div", { class: "model-overview-group" },
        el("div", { class: "model-overview-head" },
          el("strong", {}, provider.id),
          el("span", { class: "hint" }, (template?.label || provider.template_key || "")
            + (provider.enabled === false ? " · 已停用" : ""))));
      if (!rows.length) group.append(el("div", { class: "hint" }, "这个连接还没有模型行。"));
      for (const row of rows) {
        const problems = rowProblems(provider, row);
        group.append(el("div", { class: "model-overview-row" },
          el("span", { class: "name" }, rowLabel(row)),
          el("code", {}, String(row.model || "")),
          problems.length ? el("span", { class: "hint model-row-problem" }, problems.join("；")) : null));
      }
      body.append(group);
    }
    card.append(body);
    return card;
  }

  function renderModelPage(root) {
    // 和「功能链路」页共用一套卡片间距。
    const wrap = el("div", { class: "chain-page" });
    const chains = el("div", {});
    renderChains(chains);
    wrap.append(chains);
    wrap.append(renderModelOverview());
    root.append(wrap);
  }

  function validateModelConfig() {
    // 保存前逐行检查；有问题先带人到能改的地方。
    const problems = [];
    for (const provider of state.config.providers || []) {
      for (const row of providerModels(provider)) {
        const issues = rowProblems(provider, row);
        if (issues.length) problems.push({ provider: provider.id, message: provider.id + "：" + issues.join("；") });
      }
    }
    if (problems.length) {
      const owner = problems[0].provider;
      if ((state.config.providers || []).some((item) => item.id === owner)) state.selected = owner;
      state.view = "providers";
      state.providerTab = "connections";
      state.modelSelectionEpoch = (state.modelSelectionEpoch || 0) + 1;
      render();
      toast(problems[0].message + (problems.length > 1 ? "（共 " + problems.length + " 处）" : ""), "error");
      return false;
    }
    return true;
  }

  function handleModelEditorAction(button) {
    const action = button.dataset.action;
    if (action === "json-draft-open") {
      openJsonDraft(state.jsonDrafts.firstInvalid());
      return true;
    }
    return false;
  }

  return { renderModelOverview, renderModelPage, validateModelConfig, handleModelEditorAction };
}
