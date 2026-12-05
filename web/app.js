// 工作台入口：只协调共享状态、同源请求、导航与各个职责组件；原生 ES 模块无需构建。
import { createOverviewView } from "./overview-view.js";
import { createTaskView } from "./task-view.js";
import { createGalleryView } from "./gallery-view.js";
import { createGalleryDetail } from "./gallery-detail.js";
import { createStudioSettings } from "./studio-settings.js";
import { createReferenceLibrary } from "./reference-library.js";
import { createListEditor } from "./list-editor.js";
import { createPromptPresets } from "./prompt-presets.js";
import { createSettingsView } from "./settings-view.js";
import { createProviderView } from "./provider-view.js";
import { createProviderEditor } from "./provider-editor.js";
import { createModelEditor } from "./model-editor.js";
import { createChainView } from "./chain-view.js";
import { createUiControls } from "./ui-controls.js";
import { createConfigurationState, SCOPE_LABELS } from "./configuration-state.js";
import { icon } from "./icons.js";
import { renderStudio, refreshMountedStudio } from "./studio.js";

import { ModelJsonDrafts } from "./model-presets.js";

const BASE = "/api/plugin/kira_plugin_aiimg/aiimg";
const THEME_KEY = "aiimg-theme";

const VIEWS = {
  overview: {
    label: "概览",
    title: "概览",
    sub: "服务商、队列与最近一段时间的结果",
    icon: "dashboard",
  },
  providers: {
    label: "服务商",
    title: "服务商",
    sub: "配账号、地址和模型，再排每个功能的链路",
    icon: "plug",
  },
  tasks: {
    label: "任务",
    title: "任务",
    sub: "只读汇总，不会改动队列，任务明细在聊天里看",
    icon: "tasks",
  },
  studio: {
    label: "摄影棚",
    title: "摄影棚",
    sub: "画风、发型、衣柜、场景、动作、表情都存这儿，聊天里点名就生效",
    icon: "zap",
  },
  gallery: {
    label: "画廊",
    title: "画廊",
    sub: "生成结果留档，收藏的不会被自动清理",
    icon: "gallery",
  },
  settings: {
    label: "设置",
    title: "设置",
    sub: "权限、默认画幅、队列和框架接管",
    icon: "settings",
  },
};

const state = {
  view: "overview",
  // 服务商页有两个标签页：连接列表 / 功能链路。
  providerTab: "connections",
  config: null,
  original: null,
  revision: "",
  sections: {},
  templates: [],
  fields: {},
  features: [],
  providerDefaults: {},
  providerSavedIds: new WeakMap(),
  modelRowMeta: {},
  modelCatalog: { targets: [], groups: [], errors: {} },
  jsonDrafts: new ModelJsonDrafts(),
  modelSelectionEpoch: 0,
  modelRequestId: 0,
  required: {},
  status: {},
  notes: [],
  galleryTab: "all",
  selected: null,
  providerError: "",
  balancePanel: null,
  tasks: [],
  gallery: [],
  galleryTotal: 0,
  galleryPage: 1,
  galleryQuery: "",
  galleryKind: "",
  gallerySort: "new",
  galleryModel: "",
  galleryDateFrom: "",
  galleryDateTo: "",
  galleryBatch: "",
  gallerySelect: false,
  galleryPicked: [],
  galleryTimer: 0,
  galleryCovers: null,
  refFiles: [],
  refDrafts: new Map(),
  refSaving: new Set(),
  metrics: [],
  saving: false,
  exporting: false,
  polling: 0,
  loadError: "",
  // 首次读取完成前，没有配置只表示还在加载，不先判成读取失败。
  booting: true,
  startupDismissed: "",
};

// 组件收到同一个 state；具名回调在调用时读取当前入口绑定，便于替换外部操作。
const controls = createUiControls({ state, icon,
  disposeModalMedia: (...args) => disposeImageModalMedia(...args),
});
let {
  $, el, iconNode, confirmAction, toast, toLines, shortText, fitTextarea, fitTextareas, readControl,
  closeModal, askUnsaved
} = controls;
const ui = {
  $: (...args) => $(...args),
  el: (...args) => el(...args),
  iconNode: (...args) => iconNode(...args),
  confirmAction: (...args) => confirmAction(...args),
  toast: (...args) => toast(...args),
  toLines: (...args) => toLines(...args),
  shortText: (...args) => shortText(...args),
  fitTextarea: (...args) => fitTextarea(...args),
  fitTextareas: (...args) => fitTextareas(...args),
  readControl: (...args) => readControl(...args),
  closeModal: (...args) => closeModal(...args),
  replaceModalContents: (...args) => controls.replaceModalContents(...args),
  askUnsaved: (...args) => askUnsaved(...args),
};
const configuration = createConfigurationState({
  state, ui, api: (...args) => api(...args),
  render: (...args) => render(...args), updateTopbar: (...args) => updateTopbar(...args),
  validateModelConfig: (...args) => validateModelConfig(...args),
});
let {
  rememberProviderOrigins, applyConfig, currentScope, sectionKeys, scopePayload, dirty,
  providerBindingsForSave, save, saveConfigurationScopes, openJsonDraft, lockConfigurationControls,
  pendingConfiguration, discardConfigDrafts, savePendingConfiguration
} = configuration;

const componentProviderView = createProviderView({
  state, ui,
  render: (...args) => render(...args),
  save: (...args) => save(...args),
  // 删除连接要同时摘掉它在功能链里的位置，所以这里要能一次保存两个范围。
  saveScopes: (...args) => saveConfigurationScopes(...args),
  renderProviderEditor: (...args) => renderProviderEditor(...args),
  renderChains: (...args) => renderChains(...args),
  renderModelOverview: (...args) => renderModelOverview(...args),
});
let {
  providerRow, refreshProviderRows, providerHealth, healthText, providerRequiredFields, providerComplete, renderProviders,
  renderConnections, selectedProvider, addProvider, providerChainNames, deleteProvider, renameProvider,
  handleProviderAction
} = componentProviderView;

const componentProviderEditor = createProviderEditor({
  state, ui,
  api: (...args) => api(...args),
  providerRequiredFields: (...args) => providerRequiredFields(...args),
  selectedProvider: (...args) => selectedProvider(...args),
  providerKeysField: (...args) => providerKeysField(...args),
  renameProvider: (...args) => renameProvider(...args),
  render: (...args) => render(...args),
  updateTopbar: (...args) => updateTopbar(...args),
  providerComplete: (...args) => providerComplete(...args),
});
let {
  fieldMeta, fieldLabel, providerInput, fillTamsTemplate, renderProviderEditor, handleProviderEditorAction,
  onProviderChange, onModelRowChange, renderModelRows, handleModelRowAction
} = componentProviderEditor;

const componentModelEditor = createModelEditor({
  state, ui,
  renderChains: (...args) => renderChains(...args),
  render: (...args) => render(...args),
  dirty: (...args) => dirty(...args),
  openJsonDraft: (...args) => openJsonDraft(...args),
});
let {
  renderModelOverview, renderModelPage, validateModelConfig, handleModelEditorAction
} = componentModelEditor;

const componentChainView = createChainView({
  state, ui,
  dirty: (...args) => dirty(...args),
  render: (...args) => render(...args),
  updateTopbar: (...args) => updateTopbar(...args),
});
let {
  modelChainChoices, chainTargetOptions, renderModelGroups, renderChains, handleChainAction, onChainChange
} = componentChainView;

const componentOverviewView = createOverviewView({
  state, ui,
  render: (...args) => render(...args),
  providerRow: (...args) => providerRow(...args),
  loadRecentTasks: (...args) => loadRecentTasks(...args),
});
let {
  statCard, renderOverview, refreshOverviewStats
} = componentOverviewView;

const componentTaskView = createTaskView({
  state, ui, BASE,
  toast: (...args) => toast(...args),
  api: (...args) => api(...args),
  refreshStatus: (...args) => refreshStatus(...args),
  statCard: (...args) => statCard(...args),
  renderNav: (...args) => renderNav(...args),
});
let {
  loadRecentTasks, statusChip, taskTime, taskDurationSeconds, formatDuration, averageTaskTime, deliveryLabel,
  taskStatusCell, taskLine, taskList, renderTasks, loadTasks, exportRecords, startPolling, stopPolling,
  handleTaskAction, renderRecentTasks, refreshRecentTasks
} = componentTaskView;

const componentGalleryView = createGalleryView({
  state, ui, BASE,
  requestFile: (...args) => fetch(...args),
  api: (...args) => api(...args),
  refreshStatus: (...args) => refreshStatus(...args),
  render: (...args) => render(...args),
  openImage: (...args) => openImage(...args),
});
let {
  disposeGalleryCovers, renderGallery, galleryToolbar, gallerySummary, galleryKindLabel, formatBytes,
  visibleGallery, galleryPickedText, syncBulkButtons, galleryBulkBar, applyGalleryPick, selectAllGallery,
  loadGallery, galleryPager, gotoGalleryPage, galleryTile, galleryVersion, galleryFileUrl, loadThumb,
  favoriteImage, deleteImage, bulkGallery, leaveGallery, handleGalleryAction, handleGalleryShot
} = componentGalleryView;

const componentGalleryDetail = createGalleryDetail({
  state, ui, BASE,
  api: (...args) => api(...args),
  galleryKindLabel: (...args) => galleryKindLabel(...args),
  formatBytes: (...args) => formatBytes(...args),
  galleryVersion: (...args) => galleryVersion(...args),
  galleryFileUrl: (...args) => galleryFileUrl(...args),
  favoriteImage: (...args) => favoriteImage(...args),
  deleteImage: (...args) => deleteImage(...args),
});
let {
  disposeImageModalMedia, closeImageModal, openImage, imageDetailNodes, loadImageDetail, formatStamp, downloadImage,
  handleGalleryDetailAction, handleImageModalAction
} = componentGalleryDetail;

const componentStudioSettings = createStudioSettings({
  state, ui,
  referenceFilesField: (...args) => referenceFilesField(...args),
  sectionInput: (...args) => sectionInput(...args),
});
let {
  peopleLibraryCard, studioSettingsCard, chanceSlider, studioSettingsSummary, refreshStudioSettingsSummary
} = componentStudioSettings;

const componentReferenceLibrary = createReferenceLibrary({
  state, ui,
  api: (...args) => api(...args),
  refreshStudioSettingsSummary: (...args) => refreshStudioSettingsSummary(...args),
});
let {
  loadReferenceFiles, normalizeReferenceFiles, referenceFilesField, parseAllowedSenders, readReferenceDraft,
  renderReferenceManagerGrid, openReferenceManager, uploadReferences, applyReferenceFiles, deleteReference,
  saveReferencePerson, moveReference, handleReferenceAction
} = componentReferenceLibrary;

const componentListEditor = createListEditor({
  state, ui,
  api: (...args) => api(...args),
  updateTopbar: (...args) => updateTopbar(...args),
  render: (...args) => render(...args),
  save: (...args) => save(...args),
  selectedProvider: (...args) => selectedProvider(...args),
  fieldLabel: (...args) => fieldLabel(...args),
});
let {
  listValueItems, normalizeListItems, listSummaryField, listField, maskKey, providerKeysField,
  providerFullKeys, openListEditorFor, openListEditor, openListImport, handleListEditorAction
} = componentListEditor;

const componentPromptPresets = createPromptPresets({
  state, ui,
  render: (...args) => render(...args),
});
let {
  parsePresets, presetField, openPresetEditor, handlePromptPresetAction
} = componentPromptPresets;

const componentSettingsView = createSettingsView({
  state, ui,
  providerComplete: (...args) => providerComplete(...args),
  listField: (...args) => listField(...args),
  presetField: (...args) => presetField(...args),
  render: (...args) => render(...args),
  updateTopbar: (...args) => updateTopbar(...args),
});
let {
  switchListRow, sectionInput, compatCoverage, renderSettings, onSettingsChange
} = componentSettingsView;

const API_TIMEOUT_MS = 30000;

// 超时错误文案统一从这里出，头和正文两处都用同一个说法。
function timeoutError(timeoutMs) {
  return new Error(`请求超过 ${Math.round(timeoutMs / 1000)} 秒没有响应，请稍后重试`);
}

async function api(path, options = {}) {
  const { timeoutMs = API_TIMEOUT_MS, signal, ...rest } = options;
  const controller = new AbortController();
  let timedOut = false;
  // 没有超时的请求一旦悬挂，按钮上的「处理中」标志就再也回不来，用户只能刷新整页。
  const timer = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  // 调用方自己的取消信号只能追加，不能顶掉这里这个时限，否则兜底就形同虚设。
  const relayAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) controller.abort();
    else if (typeof signal.addEventListener === "function") signal.addEventListener("abort", relayAbort);
  }
  // 超时被掐断时，浏览器给的是 AbortError，翻成人话；调用方自己取消的照原样抛。
  const explain = (error) => (timedOut ? timeoutError(timeoutMs) : error);
  let response;
  try {
    try {
      response = await fetch(`${BASE}${path}`, {
        credentials: "same-origin",
        ...rest,
        signal: controller.signal,
        headers: { "Content-Type": "application/json", ...(rest.headers || {}) },
      });
    } catch (error) {
      throw explain(error);
    }
    let data = null;
    if ((response.headers.get("content-type") || "").includes("application/json")) {
      // 响应头回来只说明服务端开始回话，正文可能还在路上；时限要一直守到读完为止。
      data = await response.json().catch((error) => {
        if (timedOut) throw timeoutError(timeoutMs);
        if (error && error.name === "AbortError") throw error;
        return null;
      });
    }
    return finish(response, data);
  } finally {
    window.clearTimeout(timer);
    if (signal && typeof signal.removeEventListener === "function") {
      signal.removeEventListener("abort", relayAbort);
    }
  }
}

// 正文读完才判状态码，避免把超时误报成「请求没有成功」。
function finish(response, data) {
  if (!response.ok) {
    const detail = data && (data.detail || data.error || data.message);
    const text =
      typeof detail === "string"
        ? detail
        : detail
        ? JSON.stringify(detail)
        : `请求没有成功（${response.status}）`;
    throw new Error(text);
  }
  return data || {};
}

let workspaceLoad = null;

function load(refresh = false) {
  if (!workspaceLoad) {
    workspaceLoad = loadWorkspace(refresh).finally(() => { workspaceLoad = null; });
  }
  return workspaceLoad;
}

async function loadWorkspace(refresh) {
  // 一次读取拿到表单、队列和启动状态。人物库和健康统计晚到也不重挂当前页面。
  const revision = state.revision;
  const data = await api("/config");
  if (refresh && (revision !== state.revision || state.saving || pendingConfiguration())) {
    toast("刷新期间有新的配置编辑，未覆盖当前内容");
    return;
  }
  const sameConfig = Boolean(revision && revision === data.revision);
  applyConfig(data);
  const view = $("#view");
  let reading = null;
  if (refresh && state.view === "studio") {
    reading = refreshMountedStudio(view, { refreshSettings: true });
  } else if (refresh && state.view === "overview" && sameConfig && refreshOverviewStats(view)) {
    reading = refreshRecentTasks();
  }
  if (reading) {
    renderChrome();
    fitTextareas(view);
  } else render();
  await Promise.all([reading, loadReferenceFiles(), loadMetrics()]);
}

// 健康统计来自插件本地记录；读取失败时只把统计退回无历史状态。
async function loadMetrics() {
  try {
    const data = await api("/metrics");
    state.metrics = data.providers || [];
  } catch (error) {
    state.metrics = [];
  }
  refreshProviderRows($("#view"));
}

const navItems = new Map();

function renderNav() {
  const nav = $("#nav");
  const providers = (state.config?.providers || []).length;
  const active = Number(state.status?.queue?.running || 0) + Number(state.status?.queue?.waiting || 0);
  for (const [key, view] of Object.entries(VIEWS)) {
    const count =
      key === "providers" ? providers : key === "tasks" ? active : key === "gallery" ? (state.status?.gallery?.total || 0) : 0;
    let item = navItems.get(key);
    if (!item) {
      const button = el("button", { class: "nav-item", type: "button", "data-nav": key },
        iconNode(view.icon), el("span", {}, view.label));
      item = { button, badge: el("span", { class: "count" }) };
      navItems.set(key, item);
      nav.append(button);
    }
    const { button, badge } = item;
    if (state.view === key) {
      if (button.getAttribute("aria-current") !== "page") button.setAttribute("aria-current", "page");
    } else if (button.hasAttribute("aria-current")) button.removeAttribute("aria-current");
    if (count) {
      if (badge.textContent !== String(count)) badge.textContent = String(count);
      if (!badge.parentNode) button.append(badge);
    } else if (badge.parentNode) badge.remove();
  }
  const version = $("#version");
  version.textContent = state.status?.version ? `v${state.status.version}` : "";
}

function updateTopbar() {
  const view = VIEWS[state.view];
  $("#view-title").textContent = view.title;
  $("#view-sub").textContent = view.sub;
  const scope = currentScope();
  const changed = Boolean(scope) && (dirty(scope) || Boolean(state.jsonDrafts?.firstInvalid()));
  $("#dirty").classList.toggle("hidden", !changed);
  $("#btn-save").classList.toggle("hidden", !changed);
  $("#btn-discard").classList.toggle("hidden", !changed);
  const saveButton = $("#btn-save");
  saveButton.disabled = state.saving;
  for (const button of document.querySelectorAll("[data-action='tams-fill-template']")) {
    button.disabled = state.saving;
  }
  state.balancePanel?.syncAccount();
  const saveLabel = state.saving ? "保存中" : SCOPE_LABELS[scope] || "保存";
  if (saveButton.dataset.label !== saveLabel) {
    saveButton.dataset.label = saveLabel;
    saveButton.replaceChildren(iconNode("save"), document.createTextNode(saveLabel));
  }
}

function renderNotes() {
  const box = $("#notes");
  box.replaceChildren();
  const notes = [...(state.status?.provider_errors || []), ...(state.notes || [])];
  if (state.providerError) notes.unshift(state.providerError);
  for (const note of notes) {
    box.append(
      el("div", { class: "note warn" }, iconNode("alert"), el("span", {}, String(note)))
    );
  }
  box.classList.toggle("hidden", notes.length === 0);
}

// 插件启动失败时仍保留页面，只在顶部显示可关闭的说明，不用错误卡挡住整屏。
function renderStartupBanner() {
  const main = $(".main");
  if (!main) return;
  const text = String(state.status?.startup_error || "").trim();
  let box = $("#startup-banner");
  if (!text || text === state.startupDismissed) {
    if (box) box.remove();
    return;
  }
  if (!box) {
    box = el("div", { id: "startup-banner", class: "startup-banner", role: "status" });
    box.addEventListener("click", (event) => {
      if (!event.target.closest("[data-action='startup-dismiss']")) return;
      state.startupDismissed = box.dataset.text || "";
      box.remove();
    });
    main.prepend(box);
  }
  // 内容只有这条说明；文字没变时不用重画。
  if (box.dataset.text === text) return;
  box.dataset.text = text;
  box.replaceChildren(
    iconNode("alert"),
    el(
      "div",
      { class: "startup-text" },
      el("strong", {}, "插件启动时出错了，部分功能不可用："),
      el("span", { class: "startup-detail" }, text)
    ),
    el(
      "button",
      {
        class: "icon-btn startup-close",
        type: "button",
        title: "关闭提醒",
        "data-action": "startup-dismiss",
      },
      iconNode("close")
    )
  );
}

// 摄影棚自己一个模块，这里只把页面共用的几件小工具递过去。
function renderStudioView(root) {
  renderStudio(root, {
    el,
    api,
    icon: iconNode,
    toast,
    confirm: confirmAction,
    peopleCard: peopleLibraryCard,
    settingsCard: studioSettingsCard,
  });
}

function renderChrome() {
  renderNav();
  updateTopbar();
  renderNotes();
  renderStartupBanner();
}

function render() {
  leaveGallery();
  state.balancePanel?.dispose();
  state.balancePanel = null;
  renderChrome();
  const view = $("#view");
  view.replaceChildren();
  stopPolling();
  if (!state.config) {
    // 首次读取确实失败后才显示错误；此前只显示安静的加载骨架。
    if (state.booting) renderSkeleton(view);
    else renderLoadError(view);
    return;
  }
  const renderer = {
    overview: renderOverview,
    providers: renderProviders,
    tasks: renderTasks,
    studio: renderStudioView,
    gallery: renderGallery,
    settings: renderSettings,
  }[state.view];
  renderer(view);
  const invalidDraft = state.jsonDrafts?.firstInvalid();
  if (invalidDraft) {
    view.prepend(el("div", { class: "note warn model-draft-note" },
      el("span", {}, "其他连接或模型行仍有不合法的 JSON；草稿已保留，保存暂不可用。"),
      el("button", { class: "btn small ghost", type: "button", "data-action": "json-draft-open" }, "返回修正")));
  }
  fitTextareas(view);
  lockConfigurationControls(state.saving);
}

// 首屏用卡片形状的骨架占位；读取慢只表示正在加载，不先宣告插件坏了。
function renderSkeleton(root) {
  const head = el(
    "div",
    { class: "card sk-card" },
    el("div", { class: "sk-line w30" }),
    el("div", { class: "sk-line w60" }),
    el("div", { class: "sk-line w80" })
  );
  const stats = el("div", { class: "grid-stats" });
  for (let index = 0; index < 3; index += 1) {
    stats.append(
      el(
        "div",
        { class: "card sk-card" },
        el("div", { class: "sk-line w40" }),
        el("div", { class: "sk-line w70" }),
        el("div", { class: "sk-line w50" })
      )
    );
  }
  root.append(stats, head);
  root.append(el("p", { class: "sk-hint", role: "status" }, "正在读取配置…"));
}

function renderLoadError(root) {
  root.append(
    el(
      "div",
      { class: "card" },
      el(
        "div",
        { class: "blank" },
        iconNode("alert"),
        el("strong", {}, "配置没有加载出来"),
        el("p", {}, state.loadError || "网络或插件没回应，稍等一下再试。"),
        el("button", { class: "btn small", type: "button", "data-action": "boot-retry" }, "再试一次")
      )
    )
  );
}

async function refreshStatus() {
  try {
    const data = await api("/status");
    state.status = data;
    await loadMetrics();
    renderNav();
    renderStartupBanner();
    if (state.view === "overview") {
      refreshOverviewStats($("#view"));
      await refreshRecentTasks();
    }
  } catch {
    /* 保留最近一次可用状态 */
  }
}

function onViewClick(event) {
  const button = event.target.closest("[data-action]");
  if (button) {
    const action = button.dataset.action;
    if (state.saving && (action.startsWith("provider-") || action.startsWith("chain-")
      || action.startsWith("model-row-") || action === "tams-fill-template")) return;
    if (action === "goto") {
      location.hash = `#${button.dataset.view}`;
      return;
    }
    if (action === "boot-retry") {
      boot();
      return;
    }
    if (action === "modal-close") {
      closeModal();
      return;
    }
    for (const handle of [
      handleProviderAction,
      handleProviderEditorAction,
      handleChainAction,
      handleTaskAction,
      handleModelEditorAction,
      handleListEditorAction,
      handleGalleryAction,
      handleReferenceAction,
      handlePromptPresetAction,
      handleGalleryDetailAction,
    ]) {
      if (handle(button)) return;
    }
  }
  handleGalleryShot(event.target);
}

function onViewChange(event) {
  if (state.saving) return;
  const target = event.target;
  if (target.matches("[data-model-field]")) {
    onModelRowChange(target);
    return;
  }
  if (onProviderChange(target)) return;
  if (onChainChange(target)) return;
  onSettingsChange(target);
}

function onViewInput(event) {
  const target = event.target;
  if (!target.matches("[data-section-field], [data-provider-field], [data-chain-field], [data-model-field]")) return;
  // 兼容性一栏改一个字符就要重绘，照旧等 blur；其余输入边打边同步，
  // 否则保存按钮要等失焦才出现，第一次点必然扑空。
  if (target.dataset.section === "section_compat") return;
  onViewChange(event);
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const button = $("#theme-toggle");
  button.replaceChildren(iconNode(theme === "dark" ? "sun" : "moon"));
  button.title = theme === "dark" ? "换成浅色" : "换成深色";
  localStorage.setItem(THEME_KEY, theme);
}

let navBusy = false;
// 导航等待确认期间串行处理，避免重复打开离页询问。

function viewFromHash() {
  const name = (location.hash || "").replace("#", "");
  return VIEWS[name] ? name : "overview";
}

// 可能丢草稿的操作共用一个离页闸门；保存或放弃在这里决定，留下就不能继续。
async function leaveGuard() {
  if (!pendingConfiguration()) return true;
  navBusy = true;
  try {
    const choice = await askUnsaved();
    if (choice === "stay") return false;
    if (choice === "save") return await savePendingConfiguration();
    discardConfigDrafts();
    return true;
  } finally {
    navBusy = false;
  }
}

async function route() {
  const next = viewFromHash();
  if (next === state.view || navBusy) return;
  // 弹出离页询问前先取消旧模型请求目的地，避免迟到响应顶替询问。
  state.modelSelectionEpoch += 1;
  state.modelRequestId += 1;
  if (!(await leaveGuard())) {
    if (state.view) location.hash = `#${state.view}`;
    return;
  }
  state.modelSelectionEpoch += 1;
  state.view = next;
  render();
  // 询问期间再点导航可能只改了 hash；恢复地址，让地址栏与当前页面一致。
  if (location.hash !== `#${next}`) location.hash = `#${next}`;
}

function bind() {
  $("#nav").addEventListener("click", (event) => {
    const button = event.target.closest("[data-nav]");
    if (button) location.hash = `#${button.dataset.nav}`;
  });
  $("#view").addEventListener("click", onViewClick);
  $("#view").addEventListener("change", onViewChange);
  $("#view").addEventListener("input", onViewInput);
  $("#btn-save").addEventListener("click", () => save(false));
  $("#btn-discard").addEventListener("click", () => {
    if (!pendingConfiguration()) return;
    if (!confirmAction("放弃所有还未保存的配置与参数草稿？")) return;
    discardConfigDrafts();
    render();
  });
  $("#btn-refresh").addEventListener("click", async (event) => {
    // 配置仍走原来的询问；摄影棚素材草稿留在原位，不需要重开编辑窗。
    const button = event.currentTarget;
    if (navBusy || button.disabled) return;
    button.disabled = true;
    try {
      if (await leaveGuard()) await load(true);
    } catch (error) {
      toast(String(error.message || error), "error");
    } finally {
      button.disabled = false;
    }
  });
  $("#theme-toggle").addEventListener("click", () => {
    applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  });
  $("#modal").addEventListener("click", async (event) => {
    if (event.target.id === "modal") {
      closeModal();
      return;
    }
    const button = event.target.closest("[data-action]");
    if (!button) return;
    const action = button.dataset.action;
    if (action === "modal-close") {
      closeModal();
      return;
    }
    await handleImageModalAction(button);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    const modal = $("#modal");
    if (!modal || modal.classList.contains("hidden")) return;
    event.preventDefault();
    // Esc 关闭也要答复等待中的询问，让导航锁能释放。
    closeModal();
  });
  window.addEventListener("beforeunload", (event) => {
    if (!pendingConfiguration()) return;
    event.preventDefault();
    // 旧浏览器仍需这个值，才会显示浏览器自己的离页提示。
    event.returnValue = "";
  });
  window.addEventListener("pagehide", () => state.balancePanel?.dispose());
  window.addEventListener("hashchange", route);
}

applyTheme(localStorage.getItem(THEME_KEY) === "dark" ? "dark" : "light");
bind();
boot();

// 首屏按 hash 选页面并显示骨架；安静重试一次仍失败后才显示读取错误。
async function boot() {
  state.booting = true;
  state.view = viewFromHash();
  render();
  const ok = await start();
  state.booting = false;
  if (ok) {
    route();
    return;
  }
  render();
  toast(state.loadError, "error");
}

async function start() {
  try {
    await load();
    return true;
  } catch (error) {
    // 框架或插件刚重启时可能错过首个请求，安静重试一次。
    await new Promise((resolve) => setTimeout(resolve, 900));
    try {
      await load();
      return true;
    } catch (retryError) {
      state.config = null;
      state.loadError = String(retryError.message || retryError);
      return false;
    }
  }
}
