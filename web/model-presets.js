// 连接里的「模型行」辅助逻辑：一行 = 连接 + 模型 ID + 可选别名 + 可选 JSONC 参数。
// 路由顺序、凭据和兼容性校验仍由服务端负责；这里只给界面、保存前检查和同名分组用。
// 每个连接最多多少行由服务端下发（meta.model_row_meta.max_models_per_provider），这里只是兜底。
export const MAX_MODELS_DEFAULT = 100;

// 只在模型行里填的字段：连接表单上不再显示。TAMS 参数每行一份，保存时浅并到连接参数上。
export const ROW_LEVEL_FIELDS = ["tams"];

export function providerModels(provider) {
  const rows = Array.isArray(provider?.models) ? provider.models : [];
  return rows.filter((row) => row && typeof row === "object" && !Array.isArray(row));
}

export function modelNameKey(value) {
  // 别名按 Unicode 不区分大小写比较，但保留无点 i 的区别；服务端也用同一套规则查重。
  return Array.from(String(value ?? "").trim(), (char) =>
    char === "\u0131" ? char : char.toUpperCase().toLowerCase().toUpperCase().toLowerCase()).join("");
}

export function rowLabel(row) {
  // 别名空就显示模型 ID：界面上永远有个能认的名字。
  return String(row?.name ?? "").trim() || String(row?.model ?? "").trim();
}

export function rowKey(provider, row) {
  // 行的身份固定是「连接 + 模型 ID」，别名只是给人看的。
  const providerId = typeof provider === "string" ? provider : provider?.provider || provider?.id || "";
  const model = typeof row === "string" ? row : row?.model || "";
  return JSON.stringify([String(providerId || ""), String(model || "").trim()]);
}

export function findModelRow(provider, model) {
  const wanted = String(model ?? "").trim();
  if (!wanted) return null;
  return providerModels(provider).find((row) => String(row.model ?? "").trim() === wanted) || null;
}

export function newModelRow() {
  return { model: "", name: "", params: "" };
}

export function rowProblems(provider, row) {
  const problems = [];
  const model = String(row?.model ?? "").trim();
  const name = String(row?.name ?? "").trim();
  const paramsText = String(row?.params ?? "").trim();
  const loraTrigger = row?.lora_trigger_word ?? "";
  // 完全空着的行先不报错（保存时会自动忽略）；填了别名或参数却没填模型才提示。
  if (!model) {
    if (name || paramsText || String(loraTrigger).trim()) problems.push("模型 ID 必填");
  } else if (Array.from(model).length > 256) problems.push("模型 ID 最多 256 字");
  if (Array.from(name).length > 80 || /[\x00-\x1f]/.test(name)) problems.push("别名不能含控制字符或超过 80 字");
  if (loraTrigger !== "" && provider?.template_key !== "tensorart_tams") problems.push("LoRA 触发词只适用于 TAMS 模型行");
  if (typeof loraTrigger !== "string" || Array.from(loraTrigger).length > 500 || /[\x00-\x1f]/.test(loraTrigger)) problems.push("LoRA 触发词最多 500 字且不能含控制字符");
  const rows = providerModels(provider);
  if (model && rows.filter((item) => String(item.model ?? "").trim() === model).length > 1) {
    problems.push("模型 ID 在这个连接里重复");
  }
  if (name && rows.filter((item) => modelNameKey(item.name) === modelNameKey(name)).length > 1) {
    problems.push("别名在这个连接里重复");
  }
  const params = row?.params;
  if (params !== undefined && params !== null && typeof params !== "string") {
    problems.push("参数必须是文本");
  } else if (String(params ?? "").trim() && provider?.template_key !== "tensorart_tams") {
    // JSONC 的内容由服务端按 TAMS 规则解析；这里只拦「不该填的连接」。
    problems.push("只有 TAMS 连接能填参数");
  }
  return problems;
}

export function chainTargetValue(choice) {
  // 链路目标固定两段：连接 + 模型。模型必填，没有「只选连接」的写法。
  return JSON.stringify([String(choice?.provider || ""), String(choice?.model || "")]);
}

export function parseChainTarget(value) {
  let data;
  try { data = JSON.parse(value); } catch { return null; }
  if (!Array.isArray(data) || data.length !== 2) return null;
  if (typeof data[0] !== "string" || !data[0]) return null;
  if (typeof data[1] !== "string" || !data[1]) return null;
  return { provider: data[0], model: data[1] };
}

export function chainTargetIdentity(item, providers) {
  const provider = (providers || []).find((entry) => entry.id === item?.provider);
  const row = findModelRow(provider, item?.model);
  return rowKey(item?.provider, row || item?.model || "");
}

export function chainTargetChoices(providers) {
  // 只列真实存在的模型行：不补合成项，也不用「连接默认」占位。
  const choices = [];
  for (const provider of providers || []) {
    for (const row of providerModels(provider)) {
      const model = String(row.model ?? "").trim();
      if (!model) continue;
      const name = String(row.name ?? "").trim();
      choices.push({
        provider: provider.id,
        model,
        disabled: provider.enabled === false,
        label: provider.id + " / " + (name ? name + "（" + model + "）" : model),
      });
    }
  }
  return choices;
}

export function aliasGroups(providers, chains, features, aliasOrder = {}) {
  // 同名别名默认按「功能链路的先后」排；用户在「同名别名」卡里手动排过，就按手排的顺序优先。
  // 服务端点名时用同一份 alias_order，界面和实际请求顺序保持一致。
  const featureKeys = (features || []).map((feature) => (typeof feature === "string" ? feature : feature?.key)).filter(Boolean);
  const chainOrder = new Map();
  let rank = 0;
  for (const feature of featureKeys) {
    for (const item of (chains || {})[feature] || []) {
      const key = rowKey(item, item);
      if (!chainOrder.has(key)) chainOrder.set(key, rank++);
    }
  }
  const providerList = providers || [];
  const providerOrder = new Map(providerList.map((provider, index) => [provider.id, index]));
  // 手排顺序：别名 → 「连接 + 模型」→ 序号，序号小的先试。
  const manualOrder = new Map();
  for (const [alias, pairs] of Object.entries(aliasOrder || {})) {
    const ranks = new Map();
    (Array.isArray(pairs) ? pairs : []).forEach((pair, index) => {
      if (!pair || typeof pair !== "object") return;
      const key = JSON.stringify([String(pair.provider ?? "").trim(), String(pair.model ?? "").trim()]);
      if (ranks.has(key)) return;
      ranks.set(key, index);
    });
    if (ranks.size) manualOrder.set(modelNameKey(alias), ranks);
  }
  const groups = new Map();
  for (const provider of providerList) {
    providerModels(provider).forEach((row, rowIndex) => {
      const name = String(row.name ?? "").trim();
      if (!name) return;
      const key = modelNameKey(name);
      if (!groups.has(key)) groups.set(key, { name, members: [] });
      groups.get(key).members.push({
        provider: provider.id,
        model: String(row.model ?? "").trim(),
        name,
        providerIndex: providerOrder.get(provider.id) || 0,
        rowIndex,
      });
    });
  }
  const memberRank = (member) => {
    const key = rowKey(member.provider, member.model);
    return chainOrder.has(key) ? chainOrder.get(key) : Number.MAX_SAFE_INTEGER;
  };
  const result = [...groups.values()].map((group) => {
    const manual = manualOrder.get(modelNameKey(group.name)) || null;
    const manualRank = (member) => {
      const index = manual ? manual.get(JSON.stringify([member.provider, member.model])) : undefined;
      return index === undefined ? Number.MAX_SAFE_INTEGER : index;
    };
    group.members.sort((a, b) => {
      const left = manualRank(a);
      const right = manualRank(b);
      if (left !== right) return left - right;
      const diff = memberRank(a) - memberRank(b);
      if (diff) return diff;
      if (a.providerIndex !== b.providerIndex) return a.providerIndex - b.providerIndex;
      return a.rowIndex - b.rowIndex;
    });
    return {
      name: group.name,
      order_source: manual ? "manual_alias_order" : "feature_chain_then_providers",
      members: group.members.map((member) => ({ provider: member.provider, model: member.model, name: member.name })),
    };
  });
  // 组也按组内第一名的位置排，看起来和链路一致。
  result.sort((a, b) => {
    const left = Math.min(...a.members.map(memberRank));
    const right = Math.min(...b.members.map(memberRank));
    if (left !== right) return left - right;
    return (providerOrder.get(a.members[0].provider) || 0) - (providerOrder.get(b.members[0].provider) || 0);
  });
  return result;
}

export function chainConfigProblems(providers, chains, features) {
  // 保存前统一检查链路：每行都必须有连接 + 模型，且该模型真的在这个连接里。
  const labels = new Map((features || []).map((feature) => [feature?.key, feature?.label || feature?.key]));
  const problems = [];
  for (const [feature, chain] of Object.entries(chains || {})) {
    const name = labels.get(feature) || feature;
    (chain || []).forEach((item, index) => {
      const where = "功能「" + name + "」的第 " + (index + 1) + " 个目标";
      if (!item?.provider) { problems.push({ feature, index, message: where + "没有选连接，请重新选择" }); return; }
      if (!String(item?.model ?? "").trim()) { problems.push({ feature, index, message: where + "没有选模型，请重新选择" }); return; }
      const provider = (providers || []).find((entry) => entry.id === item.provider);
      if (!provider) { problems.push({ feature, index, message: where + "指向的连接「" + item.provider + "」不存在，请重新选择" }); return; }
      if (!findModelRow(provider, item.model)) {
        problems.push({ feature, index, message: where + "引用的模型在连接「" + provider.id + "」里不存在，请重新选择" });
      }
    });
  }
  return problems;
}

export function saveProblems(providers, chains, features) {
  // 保存服务商或链路前跑一遍：行自身的问题 + 链路问题，一次说清。
  const problems = [];
  for (const provider of providers || []) {
    for (const row of providerModels(provider)) {
      const issues = rowProblems(provider, row);
      if (issues.length) problems.push({ provider: provider.id, message: provider.id + "：" + issues.join("；") });
    }
  }
  for (const issue of chainConfigProblems(providers, chains, features)) {
    problems.push({ feature: issue.feature, index: issue.index, message: issue.message });
  }
  return problems;
}

// 全局 JSON 草稿：只记「还没保存的原文」，不复制配置、不参与路由。
export class ModelJsonDrafts {
  constructor() { this.entries = new Map(); }

  key(target) { return JSON.stringify([target.scope, target.owner, target.model || "", target.field]); }

  restore(control, target) {
    const entry = this.entries.get(this.key(target));
    control.__draftTarget = { ...target };
    control.__draftBaseText = entry?.baseText ?? control.value;
    if (!entry) return;
    control.value = entry.raw;
    control.__lastGood = structuredClone(entry.lastGood);
    control.dataset.invalidJson = entry.invalid ? "1" : "";
    control.style.borderColor = entry.invalid ? "var(--danger)" : "";
  }

  capture(control, target, value) {
    const key = this.key(target);
    const previous = this.entries.get(key);
    const baseText = previous?.baseText ?? control.__draftBaseText ?? control.value;
    const invalid = control.dataset.invalidJson === "1";
    if (!invalid && control.value === baseText) { this.entries.delete(key); return; }
    this.entries.set(key, { ...target, raw: control.value, baseText,
      kind: control.dataset.kind, lastGood: structuredClone(value), invalid });
  }

  hasChanges(scope) { return Array.from(this.entries.values()).some((entry) => !scope || entry.scope === scope); }

  firstInvalid(target = null) {
    return Array.from(this.entries.values()).find((entry) => entry.invalid && (!target
      || Object.entries(target).every(([key, value]) => (entry[key] || "") === value))) || null;
  }

  clear(scope) {
    for (const [key, entry] of this.entries) if (!scope || entry.scope === scope) this.entries.delete(key);
  }

  remove(target) { this.entries.delete(this.key(target)); }

  removeModelRow(owner, model) {
    for (const [key, entry] of this.entries) if (entry.owner === owner && entry.model === model) this.entries.delete(key);
  }

  removeOwner(owner) {
    for (const [key, entry] of this.entries) if (entry.scope === "providers" && entry.owner === owner) this.entries.delete(key);
  }

  removeRootFields(owner, kept) {
    for (const [key, entry] of this.entries) {
      if (entry.scope === "providers" && entry.owner === owner && !entry.model && !kept.includes(entry.field)) this.entries.delete(key);
    }
  }

  renameOwner(previous, next) {
    for (const [key, entry] of Array.from(this.entries)) {
      if (entry.scope !== "providers" || entry.owner !== previous) continue;
      this.entries.delete(key);
      const changed = { ...entry, owner: next };
      this.entries.set(this.key(changed), changed);
    }
  }
}
