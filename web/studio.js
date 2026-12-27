// 摄影棚页面：素材列表、看图、编辑、导入导出都在这里。
// 页面跑在 Kira 的 iframe 里，网络、节点构造、提示和确认一律从 ctx 取，
// 不碰 app.js 的内部状态；跨刷新续传记录由 transfer.js 自己尝试写入。
import { icon } from "./icons.js";
import { deleteUpload, downloadExport, forgetUpload, uploadFile } from "./transfer.js";

const CATEGORY_KEYS = ["style", "hair", "clothing", "scene", "action", "expression", "camera", "item", "unclassified"];
const CATEGORY_LABELS = {
  style: "画风",
  hair: "发型",
  clothing: "衣柜",
  scene: "场景",
  action: "动作",
  expression: "表情",
  camera: "机位",
  item: "物品",
  unclassified: "待分类",
};

// 说明的限额和后端 core/studio.py 一致：本地先拦一道，用户不用等一次往返才知道太长。
// 提示词不设上限，写多长都由后端原样保存。
const ALIAS_COUNT = 12;
const DESC_LIMIT = 200;

// 素材页一页 60 条，和画廊保持一致；素材几千条时也不至于一次画满整页 DOM。
const MATERIAL_PAGE = 60;
const MATERIAL_FIELDS = ["name", "category", "prompt", "description", "image", "use_image", "created_at", "updated_at"];

// 一次最多同时拉四张图：几百条素材一起发请求会把后台噎住。
const SHOT_PARALLEL = 4;
const SHOT_CACHE_LIMIT = 240;

// 切到别的标签页再回来时接着看刚才的分类和搜索词；只活在内存里，不落盘。
const memory = { tab: "", query: "" };

const shots = new Map();
const shotsInflight = new Map();
const shotsWaiting = [];
const mountedViews = new WeakMap();
let shotsBusy = 0;

function sameMaterial(previous, next) {
  if (previous === next) return true;
  if (!MATERIAL_FIELDS.every((key) => previous[key] === next[key])) return false;
  const a = previous.aliases || [], b = next.aliases || [];
  return a.length === b.length && a.every((alias, index) => alias === b[index]);
}

function shotKey(item, thumb) {
  return (thumb ? "thumb" : "full") + ":" + item.id + ":" + String(Number(item.updated_at) || 0) + ":" + (item.image || "");
}

function rememberShot(key, url) {
  if (shots.size >= SHOT_CACHE_LIMIT) {
    const oldest = shots.keys().next();
    if (!oldest.done) shots.delete(oldest.value);
  }
  shots.set(key, url);
}

// 删了素材或换了图之后旧地址一定要失效，否则网格里会一直显示上一张。
function forgetShots(id) {
  for (const cache of [shots, shotsInflight]) {
    for (const key of cache.keys()) {
      if (key.startsWith("thumb:" + id + ":") || key.startsWith("full:" + id + ":")) cache.delete(key);
    }
  }
}

function pumpShots() {
  while (shotsBusy < SHOT_PARALLEL && shotsWaiting.length) {
    const job = shotsWaiting.shift();
    shotsBusy += 1;
    job()
      .then(
        () => null,
        () => null
      )
      .then(() => {
        shotsBusy -= 1;
        pumpShots();
      });
  }
}

// 同一张图会因为切分类、重新渲染被反复要，所以请求一次就记住，重复的挂同一个 Promise。
function requestShot(api, item, thumb) {
  const key = shotKey(item, thumb);
  if (shots.has(key)) return Promise.resolve(shots.get(key));
  if (shotsInflight.has(key)) return shotsInflight.get(key);
  const suffix = thumb ? "&thumb=1" : "";
  const job = new Promise((resolve, reject) => {
    shotsWaiting.push(async () => {
      try {
        const data = await api("/studio/image?id=" + encodeURIComponent(item.id) + suffix);
        if (data && data.ok === false) throw new Error(data.error || "这张图读不出来");
        const url = String((data && data.data_url) || "");
        if (!url) throw new Error("这张图是空的");
        if (shotsInflight.get(key) === job) rememberShot(key, url);
        resolve(url);
      } catch (error) {
        reject(error);
      } finally {
        if (shotsInflight.get(key) === job) shotsInflight.delete(key);
      }
    });
  });
  shotsInflight.set(key, job);
  pumpShots();
  return job;
}

// 后端把「人话」错误放在 200 响应的 error 里，这里统一翻成异常，省得每处都判断。
function assertOk(data) {
  if (data && data.ok === false) throw new Error(data.error || data.message || "操作没有成功");
  return data || {};
}

// 状态码 200 也可能只收到响应头；不能把丢失的正文当成空素材库。
function requireMaterialList(data) {
  const result = assertOk(data);
  if (!Array.isArray(result.items)) throw new Error("没收到完整的素材列表，请刷新确认");
  return result;
}

function messageOf(error) {
  return String((error && error.message) || error || "操作没有成功");
}

function today() {
  const now = new Date();
  const pad = (value) => String(value).padStart(2, "0");
  return String(now.getFullYear()) + pad(now.getMonth() + 1) + pad(now.getDate());
}

// 顶栏重新读取素材时复用挂载的页面，不移除编辑中的弹窗。
export function refreshMountedStudio(root, { refreshSettings = false } = {}) {
  const mounted = mountedViews.get(root);
  if (!mounted || mounted.view.parentNode !== root) return null;
  if (refreshSettings) mounted.refreshSettings();
  return mounted.refresh();
}

export function renderStudio(root, ctx) {
  const el = ctx.el;
  const api = ctx.api;
  const drawIcon = typeof ctx.icon === "function" ? ctx.icon : icon;
  const toast = ctx.toast;
  const ask = ctx.confirm;
  // 提示只有「普通」和「出错」两种语气，包一层省得每处都写 tone。
  const say = (text) => {
    if (typeof toast === "function") toast(text);
  };
  const warn = (text) => {
    if (typeof toast === "function") toast(text, "error");
  };

  const state = {
    items: [],
    categories: [],
    total: 0,
    tab: memory.tab,
    query: memory.query,
    page: 1,
    preview: false,
    loading: true,
    error: "",
  };
  // 跨页保留：翻页不丢选择，切分类/改搜索才清空。
  const selected = new Set();
  const searchTexts = new WeakMap();
  let itemsById = new Map();
  let filtered = null;
  let pageRows = [];
  let materialGrid = null;
  const cards = new Map();
  let listVersion = 0;
  let reading = null;
  let deleteTarget = null;
  let exportingSelection = false;
  let activeModal = null;
  let searchTimer = 0;
  // 缩略图按需加载：观察器只认当前这一轮画出来的卡片。
  let shotWatcher = null;
  const pendingShots = new WeakMap();

  const view = el("div", { class: "view st-view" });

  // -- 顶部说明卡 ------------------------------------------------------

  const countLabel = el("span", { class: "st-count" }, "读取中…");
  const exportLabel = el("span", {}, "导出全部");
  const exportButton = el(
    "button",
    { class: "btn ghost", type: "button", title: "打包下载所有素材和图片" },
    drawIcon("download"),
    exportLabel
  );
  const importButton = el(
    "button",
    { class: "btn ghost", type: "button", title: "从 JSON 或导出的 .zip 导入素材" },
    drawIcon("upload"),
    "导入"
  );
  const newButton = el(
    "button",
    { class: "btn primary", type: "button", title: "新建一条素材" },
    drawIcon("plus"),
    "新建素材"
  );

  const hero = el(
    "section",
    { class: "card st-hero" },
    el(
      "div",
      { class: "st-hero-text" },
      el("h2", { class: "st-hero-title" }, "挑素材 → 拼一句话 → 出片"),
      el(
        "p",
        { class: "st-hero-sub" },
        "在聊天里点名就会用上：素材存好了，说一句「用咖啡馆门口那张」，模型就会拿它的提示词去画。"
      )
    ),
    el(
      "div",
      { class: "st-hero-actions" },
      countLabel,
      exportButton,
      importButton,
      newButton
    )
  );

  // -- 素材卡片 --------------------------------------------------------

  const tabs = el("div", { class: "tabs st-tabs", role: "tablist" });
  const searchInput = el("input", {
    class: "st-search-input",
    type: "search",
    placeholder: "搜名字、别名、提示词",
    value: state.query,
    autocomplete: "off",
  });
  const clearSearch = el(
    "button",
    { class: "icon-btn small st-search-clear", type: "button", title: "清空搜索" },
    drawIcon("close")
  );
  const filteredLabel = el("span", { class: "st-filtered" });
  const previewCheck = el("input", { type: "checkbox", checked: null });
  const previewToggle = el(
    "label",
    {
      class: "switch st-preview-switch",
      title: "在卡片上方显示配图；没有配图的显示占位",
    },
    previewCheck,
    el("span", { class: "track" }),
    "图片预览"
  );
  previewCheck.addEventListener("change", () => {
    state.preview = Boolean(previewCheck.checked);
    paintGrid();
  });
  const tools = el(
    "div",
    { class: "st-tools" },
    el("div", { class: "st-search" }, searchInput, clearSearch),
    filteredLabel,
    previewToggle
  );
  const batchCount = el("span", { class: "st-batch-count", "aria-live": "polite" }, "已选 0 条");
  const batchAllLabel = el("span", {}, "全选本页");
  const batchAll = el(
    "button",
    { class: "btn small ghost", type: "button", title: "选择或取消当前页的所有素材" },
    drawIcon("check"),
    batchAllLabel
  );
  const batchExportLabel = el("span", {}, "导出选中");
  const batchExport = el(
    "button",
    { class: "btn small", type: "button", title: "把选中的素材打包成 zip" },
    drawIcon("download"),
    batchExportLabel
  );
  const batchDeleteLabel = el("span", {}, "删除选中");
  const batchDelete = el(
    "button",
    { class: "btn small danger", type: "button", title: "删掉选中的素材和配图" },
    drawIcon("trash"),
    batchDeleteLabel
  );
  const batchCancel = el(
    "button",
    { class: "btn small ghost", type: "button", title: "清空选择" },
    "取消"
  );
  const batchBar = el(
    "div",
    { class: "st-batch-bar", hidden: true },
    batchCount,
    batchAll,
    el("span", { class: "spacer" }),
    batchExport,
    batchDelete,
    batchCancel
  );
  const readErrorText = el("span", { role: "status" });
  const retryRead = el("button", { class: "btn small ghost", type: "button" }, "再试一次");
  retryRead.addEventListener("click", () => loadStudio());
  const readError = el("div", { class: "st-tools hidden" }, readErrorText, retryRead);
  const gridBox = el("div", { class: "card-body st-body" });
  const pagePrev = el(
    "button",
    { class: "btn small ghost st-page-nav", type: "button", title: "上一页" },
    drawIcon("chevron-left"),
    "上一页"
  );
  const pageNext = el(
    "button",
    { class: "btn small ghost st-page-nav", type: "button", title: "下一页" },
    "下一页",
    drawIcon("chevron-right")
  );
  const pageInput = el("input", {
    class: "st-page-input",
    type: "text",
    inputmode: "numeric",
    autocomplete: "off",
    spellcheck: "false",
    "aria-label": "跳转到页码",
    title: "当前页码，输入后回车跳转",
  });
  const pageTotal = el("span", { class: "st-page-total" });
  const pager = el(
    "div",
    { class: "st-pager", hidden: true },
    pagePrev,
    el("div", { class: "st-page-jump" }, pageInput, pageTotal),
    pageNext
  );
  const board = el(
    "section",
    { class: "card st-board" },
    el(
      "div",
      { class: "card-head st-head" },
      el("h2", {}, "素材"),
      el("span", { class: "sub" }, "点分类就筛，名字和别名都能搜"),
      el("span", { class: "spacer" }),
      tabs
    ),
    tools,
    batchBar,
    readError,
    gridBox,
    pager
  );

  // 设置卡由外层给：轮换开关、自拍三项和人物库都合在这一张里，摆在 hero
  // 下面，不用滚到页尾才找得到。拿不到设置卡时退回单独的人物库卡片。
  view.append(hero);
  let settingsCard = typeof ctx.settingsCard === "function" ? ctx.settingsCard() : null;
  if (settingsCard) {
    view.append(settingsCard);
  } else if (typeof ctx.peopleCard === "function") {
    const peopleCard = ctx.peopleCard();
    if (peopleCard) view.append(peopleCard);
  }
  view.append(board);

  // 同一块 root 重复渲染时先把上一次的视图摘掉，避免两份叠在一起。
  const previous = mountedViews.get(root);
  if (previous && previous.view.parentNode === root) previous.view.remove();
  root.append(view);
  mountedViews.set(root, { view, refresh: loadStudio, refreshSettings: () => {
    if (!settingsCard || settingsCard.parentNode !== view) return;
    const next = ctx.settingsCard();
    if (!next) return;
    view.insertBefore(next, settingsCard);
    settingsCard.remove();
    settingsCard = next;
  } });

  // -- 列表 ------------------------------------------------------------

  // 页签上的条数来自后端，切分类不用再请求一次。
  function paintTabs() {
    const counts = new Map();
    const labels = new Map();
    for (const row of state.categories || []) {
      if (!row || !row.key) continue;
      counts.set(row.key, Number(row.count) || 0);
      if (row.label) labels.set(row.key, String(row.label));
    }
    const entries = [{ key: "", label: "全部", count: state.total || state.items.length }];
    for (const key of CATEGORY_KEYS) {
      entries.push({
        key,
        label: labels.get(key) || CATEGORY_LABELS[key],
        count: counts.get(key) || 0,
      });
    }
    const buttons = entries.map((entry) => {
      const button = el(
        "button",
        {
          type: "button",
          role: "tab",
          "data-tab": entry.key,
          "aria-selected": state.tab === entry.key ? "true" : "false",
        },
        entry.label,
        el("span", { class: "st-tab-count" }, String(entry.count))
      );
      button.addEventListener("click", () => {
        if (state.tab === entry.key) return;
        state.tab = entry.key;
        memory.tab = entry.key;
        state.page = 1;
        selected.clear();
        paintTabs();
        paintGrid();
      });
      return button;
    });
    tabs.replaceChildren(...buttons);
  }

  function paintCount() {
    const total = state.total || state.items.length;
    const withImage = state.items.filter((item) => item && item.image).length;
    countLabel.replaceChildren(
      el("b", {}, String(total)),
      " 条素材",
      el("i", {}, " / " + withImage + " 张带图")
    );
  }

  // 筛选和搜索都在前端做：素材量不过几千条，来回请求反而更慢。
  function visibleItems() {
    const query = state.query.trim().toLowerCase();
    if (filtered && filtered.items === state.items && filtered.tab === state.tab && filtered.query === query) {
      return filtered.rows;
    }
    const rows = state.items.filter((item) => item && (!state.tab || item.category === state.tab) &&
      (!query || searchTexts.get(item).includes(query)));
    filtered = { items: state.items, tab: state.tab, query, rows };
    return rows;
  }

  // 翻页器只显示当前页和总页数；只有一页时整块收起。
  function syncPager(pages) {
    const total = Math.max(1, pages);
    pageTotal.textContent = "/ " + total;
    if (document.activeElement !== pageInput) pageInput.value = String(state.page);
    pager.hidden = total <= 1;
    pagePrev.disabled = state.page <= 1;
    pageNext.disabled = state.page >= total;
  }

  // 选择状态只有一个来源：selected。批量条、卡片描边、复选框都从这里同步。
  function syncSelection() {
    const all = pageRows.length > 0 && pageRows.every((item) => selected.has(item.id));
    batchBar.hidden = selected.size === 0 || pageRows.length === 0;
    batchCount.textContent = "已选 " + selected.size + " 条";
    batchAllLabel.textContent = all ? "取消本页" : "全选本页";
    const deleting = Boolean(deleteTarget);
    batchAll.disabled = deleting || pageRows.length === 0;
    batchCancel.disabled = deleting;
    batchExport.disabled = deleting || exportingSelection || selected.size === 0;
    batchDelete.disabled = deleting || exportingSelection || selected.size === 0;
  }

  function syncVisibleSelection() {
    for (const { item, card, pick } of cards.values()) {
      const on = selected.has(item.id);
      if (card.classList.contains("is-selected") !== on) card.classList.toggle("is-selected", on);
      if (pick.checked !== on) pick.checked = on;
    }
  }

  function goToPage(value) {
    const pages = Math.max(1, Math.ceil(visibleItems().length / MATERIAL_PAGE));
    const raw = String(value === undefined || value === null ? "" : value).trim();
    const number = /^\d+$/.test(raw) ? Number(raw) : state.page;
    const target = Math.min(Math.max(1, Math.trunc(number)), pages);
    pageInput.value = String(target);
    if (target === state.page) {
      syncPager(pages);
      return;
    }
    state.page = target;
    paintGrid();
    gridBox.scrollIntoView({ block: "start" });
  }

  function showGridMessage(node) {
    if (shotWatcher) shotWatcher.disconnect();
    shotWatcher = null;
    cards.clear();
    materialGrid = null;
    gridBox.replaceChildren(node);
  }

  function paintGrid() {
    const rows = visibleItems();
    const pages = Math.max(1, Math.ceil(rows.length / MATERIAL_PAGE));
    if (state.page > pages) state.page = pages;
    const start = (state.page - 1) * MATERIAL_PAGE;
    pageRows = rows.slice(start, start + MATERIAL_PAGE);
    syncPager(pages);
    const filtering = Boolean(state.tab) || Boolean(state.query.trim());
    filteredLabel.textContent = filtering ? "筛出 " + rows.length + " 条" : "";
    clearSearch.classList.toggle("hidden", !state.query);

    if (state.loading && !listVersion) {
      showGridMessage(el("div", { class: "empty" }, "读取中…"));
      syncSelection();
      return;
    }
    if (state.error && !listVersion) {
      const retry = el("button", { class: "btn small", type: "button" }, drawIcon("refresh"), "再试一次");
      retry.addEventListener("click", () => loadStudio());
      showGridMessage(
        el(
          "div",
          { class: "blank" },
          drawIcon("alert"),
          el("strong", {}, "素材没读出来"),
          el("p", {}, state.error),
          retry
        )
      );
      syncSelection();
      return;
    }
    if (!state.items.length) {
      const start = el("button", { class: "btn primary", type: "button" }, drawIcon("plus"), "新建第一条");
      start.addEventListener("click", () => openEditor(null));
      showGridMessage(
        el(
          "div",
          { class: "blank" },
          drawIcon("gallery"),
          el("strong", {}, "还没有素材"),
          el("p", {}, "画风、发型、衣柜、场景、动作、表情、机位、物品都能单独存一条，聊天里点名就能用。"),
          start
        )
      );
      syncSelection();
      return;
    }
    if (!rows.length) {
      const reset = el("button", { class: "btn small", type: "button" }, "清空筛选");
      reset.addEventListener("click", () => {
        state.tab = "";
        memory.tab = "";
        state.query = "";
        memory.query = "";
        searchInput.value = "";
        selected.clear();
        paintTabs();
        paintGrid();
      });
      showGridMessage(
        el(
          "div",
          { class: "blank" },
          drawIcon("list"),
          el("strong", {}, "没有符合条件的素材"),
          el("p", {}, "换个词，或者把分类切回「全部」。"),
          reset
        )
      );
      syncSelection();
      return;
    }
    if (!materialGrid) {
      materialGrid = el("div", { class: "st-grid" });
      gridBox.replaceChildren(materialGrid);
    }
    const wanted = new Map(pageRows.map((item) => [item.id, item]));
    for (const [id, entry] of cards) {
      if (entry.item === wanted.get(id) && entry.preview === state.preview) continue;
      if (entry.shot) {
        if (shotWatcher) shotWatcher.unobserve(entry.shot);
        pendingShots.delete(entry.shot);
      }
      entry.card.remove();
      cards.delete(id);
    }
    for (const [index, item] of pageRows.entries()) {
      let entry = cards.get(item.id);
      if (!entry) {
        entry = materialCard(item);
        cards.set(item.id, entry);
      }
      const at = materialGrid.children[index] || null;
      if (at !== entry.card) materialGrid.insertBefore(entry.card, at);
    }
    syncVisibleSelection();
    syncSelection();
  }

  // 卡进到视口附近才真的要缩略图；没有 IntersectionObserver 就直接拿。
  function whenVisible(node, load) {
    if (typeof IntersectionObserver !== "function") {
      load();
      return;
    }
    if (!shotWatcher) {
      const observer = new IntersectionObserver((entries) => {
        if (observer !== shotWatcher) return;
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          observer.unobserve(entry.target);
          const run = pendingShots.get(entry.target);
          pendingShots.delete(entry.target);
          if (run && entry.target.isConnected) run();
        }
      }, { rootMargin: "200px" });
      shotWatcher = observer;
    }
    pendingShots.set(node, load);
    shotWatcher.observe(node);
  }

  // 预览打开时每张卡上方都摆一块 4:3 的图，没配图的留占位；关掉就只排文字，
  // 有图和没图的卡片都保持同一套骨架。
  function materialCard(item) {
    const category = CATEGORY_KEYS.includes(item.category) ? item.category : "unclassified";
    const label = CATEGORY_LABELS[category];
    const hasImage = Boolean(item.image);
    const isRef = Boolean(item.use_image);
    const flag = item.image && !state.preview
      ? el(
          "span",
          { class: "st-flag", title: item.use_image ? "出图时会拿这张当参考" : "这条素材带配图" },
          drawIcon("image"),
          item.use_image ? "参考图" : "配图"
        )
      : null;

    let cover = null, shot = null;
    if (state.preview) {
      shot = el("div", { class: "st-shot" });
      const placeholderText = el("span", {}, hasImage ? "读取中…" : "暂无配图");
      const placeholder = el("div", { class: "st-ph" }, drawIcon("image"), placeholderText);
      shot.append(placeholder);
      if (hasImage) {
        const img = el("img", { alt: "", loading: "lazy" });
        img.addEventListener("load", () => {
          img.classList.add("is-ready");
          placeholder.classList.add("hidden");
        });
        shot.append(img);
        whenVisible(shot, () => {
          requestShot(api, item, true)
            .then((url) => {
              if (shot.isConnected) img.src = url;
            })
            .catch(() => {
              if (!shot.isConnected) return;
              // 单张图挂了只让这一格退回占位，整页照常用。
              img.remove();
              placeholderText.textContent = "配图读不出来";
              placeholder.classList.remove("hidden");
            });
        });
      }
      cover = el(
        "div",
        { class: isRef ? "st-shot-wrap is-ref" : "st-shot-wrap" },
        shot,
        isRef
          ? el("span", { class: "st-ref", title: "出图时会拿这张当参考" }, drawIcon("image"), "参考图")
          : null
      );
    }

    const pick = el("input", {
      class: "st-pick",
      type: "checkbox",
      "aria-label": "选择「" + String(item.name || "未命名") + "」",
    });
    pick.checked = selected.has(item.id);
    pick.addEventListener("change", () => {
      if (deleteTarget) {
        pick.checked = selected.has(item.id);
        return;
      }
      if (pick.checked) selected.add(item.id);
      else selected.delete(item.id);
      card.classList.toggle("is-selected", pick.checked);
      syncSelection();
    });

    const editButton = el(
      "button",
      { class: "btn small ghost", type: "button", title: "改名字、提示词和图片" },
      drawIcon("edit"),
      "编辑"
    );
    const deleteText = el("span", {}, "删除");
    const deleteButton = el(
      "button",
      { class: "btn small danger st-delete", type: "button", title: "删掉这条素材" },
      drawIcon("trash"),
      deleteText
    );
    editButton.addEventListener("click", () => openEditor(item));
    deleteButton.addEventListener("click", () => removeItem(item));

    const classes = ["st-card"];
    if (state.preview) classes.push("st-card-preview");
    if (selected.has(item.id)) classes.push("is-selected");

    const card = el(
      "article",
      {
        class: classes.join(" "),
        "data-cat": category,
        "data-item-id": item.id,
      },
      cover,
      el(
        "div",
        { class: "st-card-body" },
        el(
          "div",
          { class: "st-card-top" },
          pick,
          el("h3", { class: "st-name", title: String(item.name || "") }, String(item.name || "未命名")),
          el(
            "div",
            { class: "st-card-tags" },
            flag,
            el("span", { class: "st-cat", "data-cat": category }, label)
          )
        ),
        el(
          "p",
          { class: "st-prompt", title: String(item.prompt || "") },
          String(item.prompt || "还没写提示词")
        ),
        item.description ? el("p", { class: "st-desc" }, String(item.description)) : null,
        item.aliases && item.aliases.length
          ? el("p", { class: "st-aliases", title: item.aliases.join("、") }, "也叫 ", item.aliases.join("、"))
          : null,
        el("div", { class: "st-card-actions" }, editButton, deleteButton)
      )
    );
    const entry = { item, card, pick, shot, editButton, deleteButton, deleteText, preview: state.preview };
    syncCardDelete(entry);
    return entry;
  }

  // 使用服务器完整列表和顺序，只重建实际变化的行与可见卡片。
  function applyList(data, imageChangedId = "") {
    const payload = data || {};
    if (Array.isArray(payload.items)) {
      const nextById = new Map();
      state.items = payload.items.map((next) => {
        if (!next) return next;
        const previous = itemsById.get(next.id);
        const item = previous && next.id !== imageChangedId && sameMaterial(previous, next) ? previous : next;
        if (item.id) nextById.set(item.id, item);
        if (!searchTexts.has(item)) {
          // 保留按换行拼接的字面搜索；未变的行不再拼接一次。
          const text = [item.name, item.prompt, item.description, ...(item.aliases || [])]
            .filter((part) => part !== undefined && part !== null)
            .join("\n")
            .toLowerCase();
          searchTexts.set(item, text);
        }
        return item;
      });
      itemsById = nextById;
      filtered = null;
      for (const id of selected) if (!itemsById.has(id)) selected.delete(id);
    }
    if (Array.isArray(payload.categories)) state.categories = payload.categories;
    const missing = payload.total === undefined || payload.total === null;
    state.total = missing ? state.items.length : Number(payload.total) || 0;
    listVersion += 1;
    state.error = "";
    paintReadError();
    paintTabs();
    paintCount();
    paintGrid();
  }

  function paintReadError() {
    readError.classList.toggle("hidden", !listVersion || !state.error);
    readErrorText.textContent = state.error ? "素材没读出来：" + state.error : "";
  }

  // 已有列表时，读取失败保留素材和草稿；较慢的旧读取不能盖掉刚保存的列表。
  function loadStudio() {
    if (reading) return reading;
    const before = listVersion;
    state.loading = true;
    retryRead.disabled = true;
    if (!before) paintGrid();
    reading = Promise.resolve()
      .then(() => api("/studio"))
      .then((data) => {
        state.loading = false;
        if (before === listVersion) applyList(requireMaterialList(data));
      })
      .catch((error) => {
        state.loading = false;
        if (before !== listVersion) return;
        state.error = messageOf(error);
        if (!before) {
          countLabel.textContent = "没读出来";
          paintGrid();
        }
        paintReadError();
        if (view.isConnected && view.parentNode === root) warn("素材没读出来：" + state.error);
      })
      .finally(() => {
        reading = null;
        retryRead.disabled = false;
      });
    return reading;
  }

  function syncCardDelete({ item, pick, editButton, deleteButton, deleteText }) {
    const deleting = Boolean(deleteTarget);
    pick.disabled = deleting;
    editButton.disabled = deleting;
    deleteButton.disabled = deleting;
    const label = deleteTarget?.id === item.id ? "删除中…" : "删除";
    if (deleteText.textContent !== label) deleteText.textContent = label;
  }

  function markDelete(target) {
    deleteTarget = target;
    newButton.disabled = Boolean(target);
    importButton.disabled = Boolean(target);
    batchDeleteLabel.textContent = target && !target.id ? "删除中…" : "删除选中";
    for (const entry of cards.values()) syncCardDelete(entry);
    syncSelection();
  }

  // 回执丢失时只重新读取；删除之前发出的读取不能用来判断这次删除结果。
  async function refreshAfterDeleteFailure() {
    if (reading) await reading;
    await loadStudio();
  }

  // 批量删除只发一次请求，后端一次写库；要么全删掉，要么原样不动。
  async function deleteSelected() {
    if (deleteTarget || activeModal || exportingSelection) return;
    const ids = Array.from(selected);
    if (!ids.length) return;
    if (!ask("删除选中的 " + ids.length + " 条素材？图片会一起删掉，删了找不回来。")) return;
    markDelete({ id: "" });
    try {
      const data = requireMaterialList(
        await api("/studio/delete-many", {
          method: "POST",
          body: JSON.stringify({ ids }),
        })
      );
      for (const id of ids) forgetShots(id);
      selected.clear();
      state.loading = false;
      applyList(data);
      say("已删除 " + (Number(data.deleted) || ids.length) + " 条");
    } catch (error) {
      warn(messageOf(error));
      await refreshAfterDeleteFailure();
    } finally {
      markDelete(null);
    }
  }

  // 删素材会连图片一起删，先问一句再动手。
  async function removeItem(item) {
    if (deleteTarget || activeModal) return;
    if (!ask("删除「" + (item.name || "这条素材") + "」？图片会一起删掉，删了找不回来。")) return;
    markDelete({ id: item.id });
    try {
      const data = requireMaterialList(
        await api("/studio/delete", {
          method: "POST",
          body: JSON.stringify({ id: item.id }),
        })
      );
      forgetShots(item.id);
      state.loading = false;
      applyList(data);
      say("已删除");
    } catch (error) {
      warn(messageOf(error));
      await refreshAfterDeleteFailure();
    } finally {
      markDelete(null);
    }
  }

  // -- 编辑弹窗 --------------------------------------------------------

  // 别名一行一个：去重、跳过和名字一样的，超过数量就地报错，不让后端再弹一次。
  function readAliases(text, name) {
    const seen = new Set();
    const list = [];
    for (const raw of String(text || "").split(/\r?\n/)) {
      const value = raw.trim();
      if (!value) continue;
      if (value === name || seen.has(value)) continue;
      seen.add(value);
      list.push(value);
    }
    if (list.length > ALIAS_COUNT) {
      return { error: "别名最多 " + ALIAS_COUNT + " 个，现在有 " + list.length + " 个", list: [] };
    }
    return { list, error: "" };
  }

  // 图片走「先本地预览、点保存才上传」：新建的素材还没有编号，图片接口要 id，
  // 只好等保存拿到 id 之后再传，省掉「先存空条目再回填」那一趟。
  function openEditor(item) {
    if (activeModal || deleteTarget) return;
    const editing = Boolean(item && item.id);
    const category =
      editing && CATEGORY_KEYS.includes(item.category) ? item.category : state.tab || "unclassified";
    const original = {
      name: editing ? String(item.name || "") : "",
      prompt: editing ? String(item.prompt || "") : "",
      description: editing ? String(item.description || "") : "",
      aliases: editing && Array.isArray(item.aliases) ? item.aliases.join("\n") : "",
    };
    const currentImage = editing && item.image ? String(item.image) : "";
    let imageDraft; // undefined=没动过，空串=要删掉，File=要换成这张
    let draftUrl = "";
    let previewObserver;
    let persistedId = editing ? item.id : "";
    let imageBroken = false;
    let imageLoaded = false; // 旧图要等 data_url 读回来才算能显示
    let saving = false;
    let touched = false;
    // 用户亲手动过「当参考」开关没有；没动过时新传的图仍按老规矩默认当参考。
    let useTouched = false;
    // 每次换图、删图或关窗都递增；迟到的读图结果只认自己那一代，别把新选的图盖回去。
    let imageEpoch = 0;
    let disposed = false;
    const hasImage = () => (imageDraft === undefined ? Boolean(currentImage) : Boolean(imageDraft));
    // 「当参考」最终要写什么：用户亲手点过就听用户的；没点过而这次新传了图，
    // 沿用「新图默认当参考」的老规矩；其余情况保持开关现状。
    function wantUseImage() {
      if (!hasImage() || imageBroken) return false;
      if (useTouched) return useCheck.checked;
      if (imageDraft !== undefined) return true;
      return useCheck.checked;
    }

    const wrapField = (labelText, control, hint, wide) =>
      el(
        "div",
        { class: wide ? "field wide" : "field" },
        el("label", {}, labelText),
        control,
        hint ? el("span", { class: "hint" }, hint) : null
      );

    const nameInput = el("input", {
      type: "text",
      value: original.name,
      placeholder: "比如：咖啡馆门口",
      autocomplete: "off",
    });
    const catSelect = el("select", {});
    for (const key of CATEGORY_KEYS) {
      catSelect.append(
        el("option", { value: key, selected: key === category ? "selected" : null }, CATEGORY_LABELS[key])
      );
    }
    catSelect.value = category;
    const promptInput = el(
      "textarea",
      {
        rows: "4",
        placeholder: "这一句会直接拿去出图，写清画面就好",
      },
      original.prompt
    );
    const descInput = el(
      "textarea",
      {
        class: "st-text",
        rows: "2",
        maxlength: String(DESC_LIMIT),
        placeholder: "给自己看的一句话，方便以后挑",
      },
      original.description
    );
    const aliasInput = el(
      "textarea",
      { class: "st-text", rows: "3", placeholder: "一行一个，比如：咖啡馆 和 咖啡店 各占一行" },
      original.aliases
    );

    const fileInput = el("input", {
      type: "file",
      accept: "image/png,image/jpeg,image/webp",
      class: "hidden",
    });
    const shotImg = el("img", { alt: "", class: "hidden" });
    const shotEmptyText = el("span", {}, "还没有图片");
    const shotEmpty = el("div", { class: "st-shot-empty" }, drawIcon("image"), shotEmptyText);
    const shotBox = el("div", { class: "st-shot-box" }, shotEmpty, shotImg);
    const pickLabel = el("span", {}, "选一张图");
    const pickButton = el(
      "button",
      { class: "btn small", type: "button", title: "从电脑里挑一张图" },
      drawIcon("upload"),
      pickLabel
    );
    const dropButton = el(
      "button",
      { class: "btn small danger", type: "button", title: "把这张图删掉" },
      drawIcon("trash"),
      "删掉图片"
    );
    const useCheck = el("input", {
      type: "checkbox",
      checked: editing && item.use_image ? "checked" : null,
    });
    const useRow = el(
      "label",
      { class: "switch st-switch" },
      useCheck,
      el("span", { class: "track" }),
      "生图时把这张当参考"
    );

    function paintShot() {
      const present = hasImage();
      const showImg = present && imageLoaded && !imageBroken;
      if (imageBroken) shotEmptyText.textContent = "这张图读不出来，可以重新选一张";
      shotImg.classList.toggle("hidden", !showImg);
      shotEmpty.classList.toggle("hidden", showImg);
      pickLabel.textContent = present ? "换一张" : "选一张图";
      dropButton.classList.toggle("hidden", !present);
      useRow.classList.toggle("hidden", !present);
      if (!present) useCheck.checked = false;
    }

    if (currentImage) {
      const epoch = imageEpoch;
      shotEmptyText.textContent = "读取中…";
      requestShot(api, item, false)
        .then((url) => {
          // 图还没读回来用户就换了新图或关了窗，这份旧结果不能再往上画。
          if (disposed || epoch !== imageEpoch) return;
          shotImg.src = url;
          imageLoaded = true;
          paintShot();
        })
        .catch(() => {
          if (disposed || epoch !== imageEpoch) return;
          imageBroken = true;
          paintShot();
        });
    }
    paintShot();
    // 点图片框直接挑图，省得先找那颗小按钮。
    const pickFile = () => { if (!saving) fileInput.click(); };
    shotBox.addEventListener("click", pickFile);
    pickButton.addEventListener("click", pickFile);

    function releaseDraftUrl() {
      if (!draftUrl) return;
      URL.revokeObjectURL(draftUrl);
      draftUrl = "";
    }

    fileInput.addEventListener("change", () => {
      const file = fileInput.files && fileInput.files[0];
      fileInput.value = "";
      if (!file || saving || disposed) return;
      if (!/^image\//i.test(String(file.type || ""))) {
        warn("只能选图片文件");
        return;
      }
      try {
        // 预览复用浏览器的 File，不在 JS 中再做一份 Base64 字符串。
        const url = URL.createObjectURL(file);
        imageEpoch += 1;
        releaseDraftUrl();
        draftUrl = url;
        imageDraft = file;
        imageBroken = false;
        imageLoaded = true;
        shotImg.src = draftUrl;
        touched = true;
        paintShot();
      } catch (error) {
        warn(messageOf(error));
      }
    });
    dropButton.addEventListener("click", () => {
      if (saving) return;
      // 删图同样让在途的读取作废，别让读回来的图又冒出来。
      imageEpoch += 1;
      releaseDraftUrl();
      imageDraft = "";
      imageBroken = false;
      imageLoaded = false;
      shotImg.removeAttribute("src");
      touched = true;
      paintShot();
    });
    useCheck.addEventListener("change", () => {
      useTouched = true;
      touched = true;
    });
    for (const node of [nameInput, catSelect, promptInput, descInput, aliasInput]) {
      node.addEventListener("input", () => {
        touched = true;
      });
      node.addEventListener("change", () => {
        touched = true;
      });
    }

    const cancelButton = el("button", { class: "btn ghost", type: "button" }, "取消");
    const closeButton = el("button", { class: "icon-btn", type: "button", title: "关闭" }, drawIcon("close"));
    const saveLabel = el("span", {}, "保存");
    const saveButton = el("button", { class: "btn primary", type: "button" }, drawIcon("save"), saveLabel);
    const title = editing ? "编辑素材" : "新建素材";

    const overlay = el("div", {
      class: "modal st-modal",
      role: "dialog",
      "aria-modal": "true",
      "aria-label": title,
      tabindex: "-1",
    });
    const shell = el(
      "div",
      { class: "modal-shell narrow st-editor" },
      el(
        "div",
        { class: "modal-head" },
        el("h3", { class: "modal-title" }, title),
        el("span", { class: "spacer" }),
        closeButton
      ),
      el(
        "div",
        { class: "modal-body st-editor-body" },
        el(
          "div",
          { class: "st-row" },
          wrapField("名字", nameInput, "聊天里就靠它点名，长短都行"),
          wrapField("分类", catSelect, "只影响这里的筛选，不影响出图")
        ),
        wrapField("提示词", promptInput, "这里写的话会原样拼进出图提示词", true),
        wrapField("说明", descInput, "可填可不填，写给自己看", true),
        wrapField("别名", aliasInput, "一行一个，最多 " + ALIAS_COUNT + " 个；名字本身不用重复", true),
        el(
          "div",
          { class: "field wide" },
          el("label", {}, "图片"),
          el(
            "div",
            { class: "st-picker" },
            shotBox,
            el(
              "div",
              { class: "st-picker-side" },
              el("div", { class: "st-picker-actions" }, pickButton, dropButton, fileInput),
              el("span", { class: "hint" }, "jpg / png / webp / gif，不限大小。有图的素材可以当生图参考。")
            )
          )
        ),
        useRow
      ),
      el("div", { class: "modal-actions st-foot" }, cancelButton, el("span", { class: "spacer" }), saveButton)
    );
    overlay.append(shell);

    function dispose() {
      disposed = true;
      previewObserver?.disconnect();
      releaseDraftUrl();
      imageDraft = undefined;
      if (activeModal === overlay) activeModal = null;
    }

    function close(force) {
      if (saving) return;
      if (!force && touched && !ask("这次的修改还没保存，确定关掉吗？")) return;
      dispose();
      overlay.remove();
    }
    closeButton.addEventListener("click", () => close(false));
    cancelButton.addEventListener("click", () => close(false));
    overlay.addEventListener("click", (event) => {
      if (event.target === overlay) close(false);
    });
    // Esc 只关这一层，别让外层页面也跟着处理。
    overlay.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      event.stopPropagation();
      close(false);
    });

    // 服务端存下的「当参考」和这次点的对不上时，带着它刚存下的配图路径再存一次；
    // 对得上就什么都不发，省掉一次多余的写库。
    async function alignUseImage(data, id, want) {
      const row = (data && data.item) || {};
      const stored = Boolean(row.use_image);
      const target = Boolean(want) && Boolean(String(row.image || "").trim());
      if (!id || stored === target) return data;
      return assertOk(
        await api("/studio/save", {
          method: "POST",
          body: JSON.stringify({
            item: {
              id,
              name: row.name,
              category: row.category,
              prompt: row.prompt,
              description: row.description,
              aliases: row.aliases || [],
              image: row.image,
              use_image: target,
            },
          }),
        })
      );
    }

    async function save() {
      if (saving) return;
      const name = nameInput.value.trim();
      const prompt = promptInput.value.trim();
      if (!name) {
        warn("先给素材起个名字");
        nameInput.focus();
        return;
      }
      if (!prompt) {
        warn("提示词还没写，出图时这条素材用不上");
        promptInput.focus();
        return;
      }
      const aliases = readAliases(aliasInput.value, name);
      if (aliases.error) {
        warn(aliases.error);
        aliasInput.focus();
        return;
      }
      const payload = {
        name,
        category: catSelect.value,
        prompt,
        description: descInput.value.trim(),
        aliases: aliases.list,
        use_image: wantUseImage(),
      };
      if (persistedId) payload.id = persistedId;
      const draft = imageDraft;
      const metadata = { ...payload };
      // 新配图未收到成功回执前，旧图及它的参考开关都保留。
      if (draft !== undefined) delete metadata.use_image;

      saving = true;
      saveButton.disabled = true;
      cancelButton.disabled = true;
      closeButton.disabled = true;
      saveLabel.textContent = "保存中…";
      try {
        const data = assertOk(
          await api("/studio/save", {
            method: "POST",
            body: JSON.stringify({ item: metadata }),
          })
        );
        const saved = data.item || {};
        if (saved.id) persistedId = saved.id;
        let latest = data;
        if (draft !== undefined) {
          if (!saved.id) throw new Error("素材保存了，但没拿到编号，图片没传上去");
          if (draft) {
            const params = new URLSearchParams({ id: saved.id, use_image: String(payload.use_image) });
            latest = requireMaterialList(await api("/studio/image/upload?" + params, {
              method: "POST",
              headers: { "Content-Type": "application/octet-stream" },
              body: draft,
            }));
            if (latest.item?.id !== saved.id) throw new Error("没收到配图上传确认，请刷新确认");
          } else {
            latest = assertOk(await api("/studio/image", {
              method: "POST",
              body: JSON.stringify({ id: saved.id, data_url: "", use_image: payload.use_image }),
            }));
          }
          forgetShots(saved.id);
        }
        // 以服务端确认的值为准；旧响应未遵从参考图选择时才补一次保存。
        latest = await alignUseImage(latest, saved.id, payload.use_image);
        if (disposed) return;
        touched = false;
        saving = false;
        close(true);
        if (Array.isArray(latest.items)) applyList(latest, draft !== undefined ? saved.id : "");
        else await loadStudio();
        say("已保存");
      } catch (error) {
        if (!disposed) warn(messageOf(error));
      } finally {
        saving = false;
        if (saveButton.isConnected) {
          saveButton.disabled = false;
          cancelButton.disabled = false;
          closeButton.disabled = false;
          saveLabel.textContent = "保存";
        }
      }
    }
    saveButton.addEventListener("click", save);

    activeModal = overlay;
    view.append(overlay);
    // 路由换页会直接摘掉视图，也要释放还在预览的原文件。
    if (typeof MutationObserver === "function") {
      previewObserver = new MutationObserver(() => { if (!overlay.isConnected) dispose(); });
      previewObserver.observe(root, { childList: true, subtree: true });
    }
    overlay.focus();
    nameInput.focus();
    if (editing) nameInput.setSelectionRange(nameInput.value.length, nameInput.value.length);
  }

  // -- 导入弹窗 --------------------------------------------------------

  // 导入分两步：先预览给用户看会进来多少、跳过多少，确认了才真写进库。
  function openImport() {
    if (activeModal || deleteTarget) return;
    let previewed = false;
    let willImport = 0;
    let working = false;
    // 一次只认一个来源：贴 JSON、选一个 .zip/.json（分块上传，可续传），或者填本机
    // 文件夹路径（服务端直接读那个目录里的 presets.json / studio.json）。
    let folderPath = "";
    // 选中的文件和已经传好的上传会话分开记：上传失败后点预览还能接着传。
    let pendingFile = null;
    let uploadInfo = null;
    let uploadController = null;
    let uploadPromise = null;
    // 预览算出来的结果只对发起时那份来源成立；来源或覆盖开关一变就得重新预览。
    let previewSnapshot = null;
    // 来源每变一次就 +1，迟到的预览和迟到的上传回调都只认自己那一代。
    let importEpoch = 0;
    let fileReadEpoch = null;

    // 把当前来源压成一个快照：模式、内容本身、以及会不会覆盖同名素材。
    function currentSnapshot() {
      const mode = uploadInfo && uploadInfo.completed ? "upload" : folderPath ? "folder" : "text";
      const body = mode === "upload" ? uploadInfo.upload_id : (folderPath || importArea.value.trim());
      return { mode, body, overwrite: overwriteCheck.checked, epoch: importEpoch };
    }

    function sameSnapshot(left, right) {
      if (!left || !right) return false;
      return (
        left.epoch === right.epoch &&
        left.mode === right.mode &&
        left.body === right.body &&
        left.overwrite === right.overwrite
      );
    }

    const importArea = el("textarea", {
      class: "st-import-area",
      rows: "7",
      placeholder: "把导出的 JSON 贴在这里，或者点「选文件」读一个 .json / .zip 进来",
    });
    const fileInput = el("input", {
      type: "file",
      accept: ".json,.zip,application/json,application/zip",
      class: "hidden",
    });
    const pickButton = el("button", { class: "btn small", type: "button" }, drawIcon("upload"), "选文件");
    const folderInput = el("input", {
      type: "text",
      class: "st-import-folder",
      placeholder: "或者填本机文件夹路径，例如 D:\\素材\\presets",
      spellcheck: "false",
    });
    const folderButton = el("button", { class: "btn small", type: "button" }, drawIcon("grid"), "读文件夹");
    const previewLabel = el("span", {}, "先预览");
    const previewButton = el(
      "button",
      { class: "btn small", type: "button" },
      drawIcon("eye"),
      previewLabel
    );
    const applyButton = el(
      "button",
      { class: "btn primary", type: "button", disabled: "disabled" },
      drawIcon("check"),
      "确认导入"
    );
    const cancelButton = el("button", { class: "btn ghost", type: "button" }, "取消");
    const closeButton = el("button", { class: "icon-btn", type: "button", title: "关闭" }, drawIcon("close"));
    const sourceNote = el("span", { class: "hint st-import-source" }, "");
    const overwriteCheck = el("input", { type: "checkbox" });
    const overwriteToggle = el(
      "label",
      {
        class: "switch st-overwrite-switch",
        title: "打开后，与库里同名的素材会被这次导入的内容替换",
      },
      overwriteCheck,
      el("span", { class: "track" }),
      "同名覆盖"
    );
    const result = el(
      "div",
      { class: "st-import-result" },
      el("p", { class: "hint" }, "预览只读，不会改动库里的东西。")
    );

    function statCell(label, value) {
      return el(
        "div",
        { class: "st-stat" },
        el("span", { class: "st-stat-v" }, String(Number(value) || 0)),
        el("span", { class: "st-stat-k" }, label)
      );
    }

    function paintPreview(data) {
      willImport = Number(data.will_import) || 0;
      const names = Array.isArray(data.names) ? data.names : [];
      const duplicateNames = Array.isArray(data.duplicates) ? data.duplicates : [];
      const overwrittenNames = Array.isArray(data.overwritten_names)
        ? data.overwritten_names
        : [];
      const cells = [
        statCell("将导入", willImport),
        statCell("带图", data.with_images),
        statCell("跳过", data.skipped),
      ];
      if (overwriteCheck.checked || Number(data.overwritten)) {
        cells.push(statCell("同名覆盖", data.overwritten));
      }
      cells.push(
        statCell("同名跳过", duplicateNames.length),
        statCell("用默认分类", data.ignored_defaults)
      );
      const parts = [el("div", { class: "st-stats" }, ...cells)];
      if (overwrittenNames.length) {
        const row = el(
          "div",
          { class: "st-names st-overwrite-names" },
          el("span", { class: "st-overwrite-label" }, "将覆盖")
        );
        for (const name of overwrittenNames.slice(0, 12)) {
          row.append(el("span", { class: "st-name-chip", title: String(name) }, String(name)));
        }
        const hidden = overwrittenNames.length - 12 + (Number(data.overwritten_more) || 0);
        if (hidden > 0) {
          row.append(el("span", { class: "st-name-chip st-more" }, "还有 " + hidden + " 条"));
        }
        parts.push(row);
      }
      if (names.length) {
        const chips = el("div", { class: "st-names" });
        for (const name of names.slice(0, 12)) {
          chips.append(el("span", { class: "st-name-chip", title: String(name) }, String(name)));
        }
        if (names.length > 12) {
          chips.append(el("span", { class: "st-name-chip st-more" }, "还有 " + (names.length - 12) + " 条"));
        }
        parts.push(chips);
      }
      parts.push(
        el(
          "p",
          { class: "hint" },
          willImport
            ? overwriteCheck.checked
              ? "确认之后才写进库里；同名素材会被覆盖，读不出来的会被跳过。"
              : "确认之后才写进库里；同名和读不出来的会被跳过。"
            : "这次没有能导入的素材。"
        )
      );
      result.replaceChildren(...parts);
    }

    function markUnpreviewed() {
      previewed = false;
      willImport = 0;
      previewSnapshot = null;
      importEpoch += 1;
      fileReadEpoch = null;
      previewButton.disabled = working;
      applyButton.disabled = true;
      result.replaceChildren(el("p", { class: "hint" }, "内容变了，重新点「先预览」看一眼再导入。"));
    }
    // 停止当前上传；已经传完的部分留在服务端，重选同一个文件还能接着传。
    function cancelUpload() {
      const controller = uploadController;
      uploadController = null;
      uploadPromise = null;
      uploadInfo = null;
      pendingFile = null;
      fileReadEpoch = null;
      if (activeModal === overlay) previewButton.disabled = working;
      if (controller) {
        try {
          controller.abort();
        } catch {
          // 取消失败不影响页面状态。
        }
      }
    }

    function uploadPercent(done, total) {
      if (!total) return 0;
      return Math.max(0, Math.min(100, Math.floor((Number(done) || 0) * 100 / total)));
    }

    async function startUpload(file) {
      if (!file) return null;
      const epoch = importEpoch;
      const isZip = /\.zip$/i.test(file.name) || file.type === "application/zip";
      if (uploadController) {
        try {
          uploadController.abort();
        } catch {
          // 旧上传已经结束或无法取消时忽略。
        }
      }
      const controller = new AbortController();
      uploadController = controller;
      uploadInfo = null;
      pendingFile = file;
      fileReadEpoch = epoch;
      previewButton.disabled = true;
      sourceNote.textContent = "正在上传 " + file.name + " 0%（断了可以重新选同一个文件继续）";
      const task = (async () => {
        try {
          const info = await uploadFile({
            file,
            signal: controller.signal,
            onProgress: (done, total) => {
              if (epoch !== importEpoch || activeModal !== overlay || controller !== uploadController) return;
              sourceNote.textContent = "正在上传 " + file.name + " " + uploadPercent(done, total) + "%（断了可以重新选同一个文件继续）";
            },
          });
          if (epoch !== importEpoch || activeModal !== overlay || controller !== uploadController) return null;
          uploadInfo = info;
          sourceNote.textContent = "已读入 " + file.name + (isZip
            ? "：导出包里的素材和配图会一起进来。"
            : "：只有文字，没有配图。");
          say("已读入 " + file.name);
          markUnpreviewed();
          return info;
        } catch (error) {
          if (controller !== uploadController) return null;
          if (epoch === importEpoch && activeModal === overlay && error && error.name !== "AbortError") {
            const message = messageOf(error);
            warn(message);
            sourceNote.textContent = message;
          }
          return null;
        } finally {
          // 只收尾自己这一代上传；已经换上的新上传由它自己的 finally 负责。
          if (uploadController === controller) {
            uploadPromise = null;
            if (fileReadEpoch === epoch) {
              fileReadEpoch = null;
              if (activeModal === overlay) previewButton.disabled = working;
            }
          }
        }
      })();
      uploadPromise = task;
      return task;
    }

    function ensureUploaded() {
      if (uploadInfo && uploadInfo.completed) return Promise.resolve(uploadInfo);
      if (!pendingFile) return Promise.resolve(null);
      if (uploadPromise) return uploadPromise;
      return startUpload(pendingFile);
    }

    importArea.addEventListener("input", () => {
      cancelUpload();
      folderPath = "";
      sourceNote.textContent = "";
      markUnpreviewed();
    });
    folderInput.addEventListener("input", () => {
      cancelUpload();
      folderPath = "";
      sourceNote.textContent = "";
      markUnpreviewed();
    });
    folderButton.addEventListener("click", () => {
      const value = folderInput.value.trim();
      if (!value) {
        warn("先填文件夹路径");
        folderInput.focus();
        return;
      }
      cancelUpload();
      folderPath = value;
      importArea.value = "";
      sourceNote.textContent = "已选文件夹 " + value + "：先预览看看里面能进来多少。";
      markUnpreviewed();
      runImport(false);
    });
    pickButton.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", async () => {
      const file = fileInput.files && fileInput.files[0];
      fileInput.value = "";
      if (!file) return;
      const isZip = /\.zip$/i.test(file.name) || file.type === "application/zip";
      const isJson = /\.json$/i.test(file.name) || file.type === "application/json";
      if (!isZip && !isJson) {
        warn("只支持 .zip 或 .json 文件");
        return;
      }
      // 选新文件后旧预览立即作废；上传期间迟到的回调只认自己那一代。
      markUnpreviewed();
      folderPath = "";
      importArea.value = "";
      await startUpload(file);
    });

    async function runImport(apply) {
      if (working || fileReadEpoch !== null || activeModal !== overlay) return;
      // 上传失败后点预览或导入，先把没传完的文件接着传完，不重复开新会话。
      if (pendingFile && (!uploadInfo || !uploadInfo.completed)) {
        await ensureUploaded();
        if (activeModal !== overlay || !uploadInfo || !uploadInfo.completed) return;
      }
      const text = importArea.value.trim();
      if (!text && !uploadInfo && !folderPath) {
        warn("先把 JSON 贴进来、选一个 .json / .zip，或者填本机文件夹路径");
        importArea.focus();
        return;
      }
      // 这一次请求用的是哪份来源，先记下来；真正写入之前要核对它就是预览时看的那份，
      // 否则「预览 A、确认 B」会让用户批准一堆自己没看过的东西。
      const snapshot = currentSnapshot();
      const epoch = importEpoch;
      if (apply && !sameSnapshot(snapshot, previewSnapshot)) {
        warn("预览之后来源或「覆盖同名」变过了，先重新点「先预览」看一眼");
        markUnpreviewed();
        return;
      }
      working = true;
      previewButton.disabled = true;
      applyButton.disabled = true;
      overwriteCheck.disabled = true;
      previewLabel.textContent = apply ? "导入中…" : "预览中…";
      try {
        const target = folderPath ? "/studio/import-folder" : "/studio/import";
        const overwrite = overwriteCheck.checked;
        const usingUpload = !folderPath && Boolean(uploadInfo && uploadInfo.completed);
        const payload = folderPath
          ? { path: folderPath, apply, overwrite }
          : usingUpload
            ? { upload_id: uploadInfo.upload_id, apply, overwrite }
            : { text, apply, overwrite };
        const data = assertOk(
          await api(target, {
            method: "POST",
            body: JSON.stringify(payload),
            // 大包要逐张落盘，别让 30 秒的默认超时把还在写的导入掐断。
            timeoutMs: 30 * 60 * 1000,
          })
        );
        // 成功、失败都只能落到请求时的来源和弹窗；换文件期间的旧预览不能复活。
        if (epoch !== importEpoch || activeModal !== overlay || !sameSnapshot(snapshot, currentSnapshot())) return;
        if (!apply) {
          previewed = true;
          previewSnapshot = snapshot;
          paintPreview(data);
          applyButton.disabled = willImport <= 0;
          return;
        }
        const count = Number(data.imported) || 0;
        const pictures = Number(data.images) || 0;
        const replaced = Number(data.overwritten) || 0;
        overlay.remove();
        if (activeModal === overlay) activeModal = null;
        state.tab = "";
        memory.tab = "";
        applyList(data);
        if (usingUpload && uploadInfo) {
          const uploadedId = uploadInfo.upload_id;
          const uploadedFile = pendingFile;
          if (uploadedFile) forgetUpload(uploadedFile);
          uploadInfo = null;
          pendingFile = null;
          uploadController = null;
          // 正式导入已经用完这份上传文件；删不掉就交给 24 小时清理。
          void deleteUpload({ uploadId: uploadedId });
        }
        if (count) {
          let message = "导入了 " + count + " 条素材";
          if (pictures) message += "、" + pictures + " 张配图";
          if (replaced) message += "，覆盖 " + replaced + " 条同名素材";
          say(message);
        } else {
          say("看过了，没有可导入的素材");
        }
      } catch (error) {
        if (epoch !== importEpoch || activeModal !== overlay || !sameSnapshot(snapshot, currentSnapshot())) return;
        warn(messageOf(error));
        if (!apply) result.replaceChildren(el("p", { class: "st-import-error" }, messageOf(error)));
      } finally {
        working = false;
        previewButton.disabled = fileReadEpoch !== null;
        overwriteCheck.disabled = false;
        previewLabel.textContent = "先预览";
        if (applyButton.isConnected) applyButton.disabled = fileReadEpoch !== null || !previewed || willImport <= 0 ||
          !sameSnapshot(previewSnapshot, currentSnapshot());
      }
    }

    overwriteCheck.addEventListener("change", () => {
      markUnpreviewed();
      if (importArea.value.trim() || uploadInfo || pendingFile || folderPath) runImport(false);
    });

    const overlay = el("div", {
      class: "modal st-modal",
      role: "dialog",
      "aria-modal": "true",
      "aria-label": "导入素材",
      tabindex: "-1",
    });
    const shell = el(
      "div",
      { class: "modal-shell narrow st-editor st-import" },
      el(
        "div",
        { class: "modal-head" },
        el("h3", { class: "modal-title" }, "导入素材"),
        el("span", { class: "spacer" }),
        closeButton
      ),
      el(
        "div",
        { class: "modal-body st-editor-body" },
        el(
          "div",
          { class: "field wide" },
          el("label", {}, "导入内容"),
          el("div", { class: "st-import-bar" }, pickButton, fileInput),
          importArea,
          el("div", { class: "st-import-bar" }, folderInput, folderButton),
          sourceNote,
          el(
            "div",
            { class: "st-import-options" },
            overwriteToggle,
            el(
              "span",
              { class: "hint" },
              "默认关闭；打开后与库里同名的素材会被这次导入的内容替换。新包没带配图时保留原图。"
            )
          ),
          el(
            "span",
            { class: "hint" },
            "整段 JSON 贴进来也行；本站或同类插件导出的 .zip 里带配图，会一起导进来；填本机文件夹路径时读里面的 studio.json / presets.json 和 images/、previews/ 配图。格式不对会在预览里说清楚。"
          )
        ),
        result
      ),
      el(
        "div",
        { class: "modal-actions st-foot" },
        cancelButton,
        el("span", { class: "spacer" }),
        previewButton,
        applyButton
      )
    );
    overlay.append(shell);

    const close = () => {
      if (working) return;
      cancelUpload();
      overlay.remove();
      if (activeModal === overlay) activeModal = null;
    };
    closeButton.addEventListener("click", close);
    cancelButton.addEventListener("click", close);
    overlay.addEventListener("click", (event) => {
      if (event.target === overlay) close();
    });
    overlay.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      event.stopPropagation();
      close();
    });
    previewButton.addEventListener("click", () => runImport(false));
    applyButton.addEventListener("click", () => runImport(true));

    activeModal = overlay;
    view.append(overlay);
    overlay.focus();
    importArea.focus();
  }

  // -- 导出 ------------------------------------------------------------

  // 导出先在服务端打包成文件，再由 transfer.js 分块续传下载；不再把整包读进页面内存。
  function exportProgress(label) {
    return (done, total) => {
      if (total > 0) label.textContent = "下载中 " + Math.min(100, Math.floor((done * 100) / total)) + "%";
    };
  }

  async function exportZip() {
    if (exportButton.disabled) return;
    exportButton.disabled = true;
    exportLabel.textContent = "打包中…";
    try {
      const result = await downloadExport({
        base: ctx.base,
        body: { kind: "studio", ids: null },
        filename: "studio-" + today() + ".zip",
        onStatus: (info) => {
          if (info.status === "running") exportLabel.textContent = "打包中…";
          else if (info.status === "ready") exportLabel.textContent = "下载中…";
        },
        onProgress: exportProgress(exportLabel),
      });
      say(result.mode === "range" ? "导出文件已保存" : "导出文件开始下载");
    } catch (error) {
      if (!error || error.name !== "AbortError") warn(messageOf(error));
    } finally {
      exportButton.disabled = false;
      exportLabel.textContent = "导出全部";
    }
  }

  async function exportSelected() {
    const ids = Array.from(selected);
    if (!ids.length || deleteTarget || exportingSelection) return;
    exportingSelection = true;
    syncSelection();
    batchExportLabel.textContent = "打包中…";
    try {
      const result = await downloadExport({
        base: ctx.base,
        body: { kind: "studio", ids },
        filename: "studio-selected-" + today() + ".zip",
        onStatus: (info) => {
          if (info.status === "running") batchExportLabel.textContent = "打包中…";
          else if (info.status === "ready") batchExportLabel.textContent = "下载中…";
        },
        onProgress: exportProgress(batchExportLabel),
      });
      say(result.mode === "range" ? "选中素材已保存" : "选中素材开始下载");
    } catch (error) {
      if (!error || error.name !== "AbortError") warn(messageOf(error));
    } finally {
      exportingSelection = false;
      batchExportLabel.textContent = "导出选中";
      syncSelection();
    }
  }

  // -- 串起来 ----------------------------------------------------------

  const applyQuery = (value) => {
    state.query = value;
    memory.query = value;
    state.page = 1;
    selected.clear();
    clearSearch.classList.toggle("hidden", !value);
    paintGrid();
  };

  searchInput.addEventListener("input", () => {
    // 每敲一个字就重绘整张网格太浪费，停手一小会儿再筛。
    window.clearTimeout(searchTimer);
    searchTimer = window.setTimeout(() => applyQuery(searchInput.value), 140);
  });
  clearSearch.addEventListener("click", () => {
    searchInput.value = "";
    applyQuery("");
    searchInput.focus();
  });

  pagePrev.addEventListener("click", () => goToPage(state.page - 1));
  pageNext.addEventListener("click", () => goToPage(state.page + 1));
  pageInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      goToPage(pageInput.value);
    } else if (event.key === "Escape") {
      event.stopPropagation();
      pageInput.value = String(state.page);
      pageInput.blur();
    }
  });
  pageInput.addEventListener("change", () => goToPage(pageInput.value));
  pageInput.addEventListener("focus", () => pageInput.select());

  newButton.addEventListener("click", () => openEditor(null));
  importButton.addEventListener("click", openImport);
  exportButton.addEventListener("click", exportZip);
  batchAll.addEventListener("click", () => {
    if (deleteTarget) return;
    // 当前页全选就整页取消；否则补齐，别动其他页已经选中的。
    const all = pageRows.length > 0 && pageRows.every((item) => selected.has(item.id));
    for (const item of pageRows) {
      if (all) selected.delete(item.id);
      else selected.add(item.id);
    }
    syncVisibleSelection();
    syncSelection();
  });
  batchCancel.addEventListener("click", () => {
    if (deleteTarget) return;
    selected.clear();
    syncVisibleSelection();
    syncSelection();
  });
  batchExport.addEventListener("click", exportSelected);
  batchDelete.addEventListener("click", deleteSelected);

  paintTabs();
  loadStudio();
  return view;
}
