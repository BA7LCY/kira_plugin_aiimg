// 配置范围、凭据归属与保存的唯一控制器；全局无效 JSON 会拦住任意范围的保存。
// 未保存范围继续沿用原草稿对象，功能链单独保存不会运输或丢失连接参数。
import { chainConfigProblems } from "./chain-view.js";

export const SCOPE_LABELS = {
  providers: "保存服务商",
  chains: "保存链路",
  settings: "保存设置",
};

export function createConfigurationState(ctx) {
  const { state, api, render, updateTopbar, validateModelConfig } = ctx;
  const { $, toast, confirmAction } = ctx.ui;

  // 服务器返回的连接对象才有已保存归属；新连接不能凭界面上的掩码读取旧密钥。
  function rememberProviderOrigins() {
    for (const provider of state.config?.providers || []) {
      state.providerSavedIds.set(provider, provider.id);
    }
  }

  // 一次配置响应提供表单和状态；人物库及健康统计单独更新。
  function applyConfig(data) {
    state.config = data.config || {};
    state.original = structuredClone(state.config);
    state.jsonDrafts.clear();
    state.modelSelectionEpoch += 1;
    state.modelRequestId += 1;
    rememberProviderOrigins();
    state.revision = data.revision || "";
    state.sections = data.sections || {};
    state.templates = data.templates || [];
    state.fields = data.fields || {};
    state.features = data.features || [];
    state.providerDefaults = data.provider_defaults || {};
    state.modelRowMeta = data.meta?.model_row_meta || data.model_row_meta || {};
    state.modelCatalog = data.model_catalog || { targets: [], groups: [], errors: {} };
    state.required = data.required || {};
    state.status = data.status || {};
    state.notes = data.notes || [];
    state.providerError = "";
    state.loadError = "";
    const providers = state.config.providers || [];
    if (!providers.length) state.selected = null;
    else if (!providers.some((item) => item.id === state.selected)) {
      state.selected = providers[0].id;
    }
  }

  function currentScope() {
    // 服务商页两个标签页各存各的：连接列表存服务商，功能链路存链路。
    if (state.view === "providers") return state.providerTab === "chains" ? "chains" : "providers";
    // 摄影棚底部挂了设置卡（自拍三项和人物库），所以它也用设置那份保存。
    if (state.view === "settings" || state.view === "studio") return "settings";
    return "";
  }

  function sectionKeys() {
    return Object.keys(state.sections || {}).filter((key) => key === "upload" || key.startsWith("section_"));
  }

  function scopePayload(config, scope) {
    const source = config || {};
    if (scope === "providers") return { providers: source.providers || [] };
    if (scope === "chains") {
      const payload = { chains: source.chains || {} };
      // 「同名别名」的手排顺序跟着链路一起保存；原本没有这个键就不带，免得白改一次配置。
      if (Object.prototype.hasOwnProperty.call(source, "alias_order")) payload.alias_order = source.alias_order || {};
      return payload;
    }
    const payload = {};
    for (const key of sectionKeys()) payload[key] = source[key] || {};
    return payload;
  }

  function dirty(scope = currentScope()) {
    if (!scope || !state.config || !state.original) return false;
    return (
      JSON.stringify(scopePayload(state.config, scope)) !==
      JSON.stringify(scopePayload(state.original, scope))
      || Boolean(state.jsonDrafts?.hasChanges(scope))
    );
  }

  function providerBindingsForSave() {
    const providers = state.config.providers || [];
    const bindings = Object.create(null);
    const used = new Set();
    for (const provider of providers) {
      const savedId = state.providerSavedIds.get(provider);
      if (!savedId) continue;
      if (used.has(savedId)) throw new Error("同一已保存连接不能绑定到多个草稿连接");
      const owner = (state.original.providers || []).find(item => item.id === provider.id);
      if (owner && owner.id !== savedId) throw new Error("连接名称仍属于另一已保存账号，不能挪用其凭据所有权");
      if (provider.id !== savedId && providers.some(item => item !== provider && item.id === savedId)) throw new Error("改名来源不能同时保留为另一连接");
      used.add(savedId);
      bindings[provider.id] = savedId;
    }
    return bindings;
  }

  async function save(allowReload = false) {
    const scope = currentScope();
    return scope ? saveConfigurationScopes([scope], allowReload) : false;
  }

  async function saveConfigurationScopes(scopes, allowReload = false) {
    const requested = [...new Set(scopes)].filter(scope => ["providers", "chains", "settings"].includes(scope));
    if (!requested.length || state.saving) return false;
    const invalid = document.querySelector("[data-invalid-json='1']");
    if (invalid) {
      toast("有配置项的 JSON 还不合法，先按标红的地方改好再保存", "error");
      invalid.focus();
      return false;
    }
    const hiddenInvalid = state.jsonDrafts?.firstInvalid();
    if (hiddenInvalid) {
      toast("还有未修正的 JSON 草稿，请返回标红的参数后保存", "error");
      openJsonDraft(hiddenInvalid);
      return false;
    }
    if (requested.includes("providers")) {
      const providers = state.config.providers || [];
      const missingIndex = providers.findIndex((item) => !String(item?.id || "").trim());
      if (missingIndex >= 0) {
        state.view = "providers";
        state.providerTab = "connections";
        state.selected = "";
        state.modelSelectionEpoch = (state.modelSelectionEpoch || 0) + 1;
        render();
        document.querySelector("[data-provider-id='1']")?.focus();
        toast("第 " + (missingIndex + 1) + " 个服务商还没有填 ID；填好并确保不重复后才能保存", "error");
        return false;
      }
      const seen = new Set();
      for (const provider of providers) {
        const id = String(provider?.id || "").trim();
        if (seen.has(id)) {
          state.view = "providers";
          state.providerTab = "connections";
          state.selected = id;
          state.modelSelectionEpoch = (state.modelSelectionEpoch || 0) + 1;
          render();
          document.querySelector("[data-provider-id='1']")?.focus();
          toast("服务商 ID 不能重复：" + id, "error");
          return false;
        }
        seen.add(id);
      }
    }
    // 只有这次真的在改链路才逐项核对：只改服务商时，旧链路里暂时失效的项留给服务端保留并提示。
    if (requested.includes("chains")) {
      const chainIssues = chainConfigProblems(state.config.providers || [], state.config.chains || {}, state.features || []);
      if (chainIssues.length) {
        state.view = "providers";
        state.providerTab = "chains";
        state.modelSelectionEpoch += 1;
        render();
        toast(chainIssues[0].message + (chainIssues.length > 1 ? "（共 " + chainIssues.length + " 处）" : ""), "error");
        return false;
      }
    }
    if ((requested.includes("providers") || requested.includes("chains")) && !validateModelConfig()) return false;
    const config = Object.assign({}, ...requested.map(scope => scopePayload(state.config, scope)));
    let bindings;
    try { if (requested.includes("providers")) bindings = providerBindingsForSave(); }
    catch (error) { toast(String(error.message || error), "error"); return false; }
    state.saving = true;
    state.modelRequestId = (state.modelRequestId || 0) + 1;
    state.modelSelectionEpoch = (state.modelSelectionEpoch || 0) + 1;
    lockConfigurationControls(true);
    updateTopbar();
    try {
      const data = await api("/config", {
        method: "PUT",
        body: JSON.stringify({
          revision: state.revision,
          config,
          allow_reload: allowReload,
          ...(bindings && Object.keys(bindings).length ? { provider_bindings: bindings } : {}),
        }),
      });
      const saved = data.config;
      const expectedKeys = ["providers", "chains", ...Object.keys(config),
        ...sectionKeys().filter(key => Object.hasOwn(state.original, key))];
      if (!saved || typeof saved !== "object" || Array.isArray(saved)
        || !Array.isArray(saved.providers) || !saved.chains || typeof saved.chains !== "object" || Array.isArray(saved.chains)
        || expectedKeys.some(key => !Object.hasOwn(saved, key))) {
        throw new Error("保存响应未返回完整配置；草稿已保留，请重新读取后核对");
      }
      const keep = {};
      for (const key of ["providers", "chains", ...sectionKeys()]) {
        if (!(key in config)) keep[key] = state.config[key];
      }
      state.config = { ...saved, ...keep };
      // 只有完整的 providers 保存成功后，才重建已保存连接的凭据归属。
      if (requested.includes("providers")) rememberProviderOrigins();
      for (const scope of requested) state.jsonDrafts?.clear(scope);
      state.modelCatalog = data.model_catalog || state.modelCatalog;
      state.modelRowMeta = data.meta?.model_row_meta || data.model_row_meta || state.modelRowMeta;
      state.modelSelectionEpoch = (state.modelSelectionEpoch || 0) + 1;
      state.modelRequestId = (state.modelRequestId || 0) + 1;
      state.original = structuredClone(saved);
      state.revision = data.revision || state.revision;
      state.status = data.status || state.status;
      state.notes = data.notes || [];
      state.providerError = "";
      state.saving = false;
      lockConfigurationControls(false);
      const leftovers = requested.includes("providers") && !requested.includes("chains")
        ? chainConfigProblems(state.config.providers || [], state.config.chains || {}, state.features || [])
        : [];
      toast(leftovers.length
        ? "已保存并生效；有 " + leftovers.length + " 处功能链项目前用不了，请到「功能链路」重选"
        : (requested.length > 1 ? "已原子保存并生效" : "已保存并生效"));
      render();
      return true;
    } catch (error) {
      const message = String(error.message || error);
      if (!allowReload && message.includes("任务在跑") && confirmAction(`${message}。现在就应用吗？`)) {
        state.saving = false;
        return await saveConfigurationScopes(requested, true);
      }
      toast(message, "error");
      return false;
    } finally {
      state.saving = false;
      lockConfigurationControls(false);
      updateTopbar();
    }
  }

  function openJsonDraft(draft) {
    if (!draft) return;
    state.modelSelectionEpoch += 1;
    if (draft.scope === "providers") {
      state.view = "providers"; state.selected = draft.owner;
    } else state.view = "settings";
    if (location.hash !== `#${state.view}`) location.hash = `#${state.view}`;
    render();
    const invalid = $("#view").querySelector("[data-invalid-json='1']");
    invalid?.scrollIntoView({ block: "center" }); invalid?.focus();
  }

  function lockConfigurationControls(locked) {
    for (const control of $("#view").querySelectorAll("input, select, textarea, button")) {
      if (locked) {
        if (control.dataset.saveDisabled === undefined) control.dataset.saveDisabled = control.disabled ? "1" : "0";
        control.disabled = true;
      } else if (control.dataset.saveDisabled !== undefined) {
        control.disabled = control.dataset.saveDisabled === "1";
        delete control.dataset.saveDisabled;
      }
    }
  }

  function pendingConfiguration() {
    if (!state.config || !state.original) return false;
    return ["providers", "chains", "settings"].some((scope) => dirty(scope));
  }

  function discardConfigDrafts() {
    state.config = structuredClone(state.original);
    state.jsonDrafts.clear();
    state.modelSelectionEpoch += 1; state.modelRequestId += 1;
    rememberProviderOrigins();
  }

  async function savePendingConfiguration() {
    const scopes = ["providers", "chains", "settings"].filter(scope => dirty(scope));
    return scopes.length ? saveConfigurationScopes(scopes) : true;
  }

  return { rememberProviderOrigins, applyConfig, currentScope, sectionKeys, scopePayload, dirty, providerBindingsForSave, save, saveConfigurationScopes, openJsonDraft, lockConfigurationControls, pendingConfiguration, discardConfigDrafts, savePendingConfiguration };
}
