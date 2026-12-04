// 图库控件、成功结果、多选与视频封面；纯筛选快照和请求身份由独立组件维护。
import { createVideoCoverManager } from "./video-covers.js";
import { galleryFilterSnapshot, galleryImmediateSnapshot, galleryClearFilterSnapshot, galleryQueryParams, galleryFilterIdentity, createGalleryQueryController, readGalleryArchive } from "./gallery-filters.js";

export function createGalleryView(ctx) {
  const { state, api, refreshStatus, BASE, render, openImage } = ctx;
  const { el, iconNode, confirmAction, toast, $ } = ctx.ui;
  const GALLERY_PAGE = 60;
  let gallerySeq = 0;
  let queryDraft = null;
  let queryState = { status: "idle", error: "" };
  let catalog = { models: [], batches: [] };
  let catalogSeq = 0, catalogRequest = null, catalogError = "";
  let galleryExporting = false, exportController = null;
  const objectUrlTimers = new Map();
  const requestFile = ctx.requestFile || ((...args) => fetch(...args));
  const THUMB_CONCURRENCY = 4;
  const thumbnailJobs = new Map();
  const thumbnailWaiting = new Set();
  const thumbnailActive = new Set();
  let thumbnailObserver = null;
  const galleryQueries = createGalleryQueryController({
    request: (...args) => api(...args), pageSize: GALLERY_PAGE,
    isCurrent: holder => Boolean(holder?.isConnected && state.view === "gallery" && $("#gallery-holder") === holder),
    onSuccess: (reply, previous) => {
      if (previous && galleryFilterIdentity(previous) !== galleryFilterIdentity(reply.filters)) state.galleryPicked = [];
      state.gallery = reply.items;
      state.galleryTotal = reply.total;
      state.galleryPage = reply.page;
      paintGalleryResults($("#gallery-holder"));
    },
    onState: value => { queryState = value; syncFilterStatus(); },
  });

  function disposeGalleryCovers() {
    state.galleryCovers?.dispose();
    state.galleryCovers = null;
  }

  function renderGallery(root) {
    const card = el("div", { class: "card" });
    card.append(
      el(
        "div",
        { class: "card-head gallery-head" },
        el("h2", {}, "生成的图片和视频"),
        el("span", { class: "sub", id: "gallery-count" }, gallerySummary()),
        el("span", { class: "spacer" }),
        el(
          "div",
          { class: "tabs", role: "tablist" },
          el(
            "button",
            {
              type: "button",
              "data-action": "gallery-tab",
              "data-tab": "all",
          role: "tab",
              "aria-selected": state.galleryTab === "all" ? "true" : "false",
            },
            "全部"
          ),
          el(
            "button",
            {
              type: "button",
              "data-action": "gallery-tab",
              "data-tab": "fav",
          role: "tab",
              "aria-selected": state.galleryTab === "fav" ? "true" : "false",
            },
            "收藏夹"
          )
        ),
        el(
          "button",
          { class: "btn small ghost", type: "button", "data-action": "gallery-refresh" },
          iconNode("refresh"),
          "刷新"
        )
      )
    );
    const holder = el("div", { id: "gallery-holder", class: "card-body" }, el("div", { class: "empty" }, "读取中…"));
    card.append(galleryToolbar(), holder);
    root.append(card);
    if (galleryAppliedFilters() || state.gallery.length) paintGalleryResults(holder);
    loadGallery(state.galleryPage, galleryAppliedFilters() || galleryImmediateSnapshot(state, null));
    loadGalleryCatalog();
  }

  function galleryToolbar() {
    if (queryDraft === null) queryDraft = state.galleryQuery || "";
    const search = el("input", {
      class: "gallery-search", type: "search", id: "gallery-search", placeholder: "搜索提示词…",
      "aria-label": "搜索提示词原文", title: "% 和 _ 按普通字符搜索，不拆分关键词", value: queryDraft,
    });
    const apply = () => {
      if (state.view !== "gallery" || $("#view #gallery-search") !== search) return;
      queryDraft = search.value;
      state.galleryQuery = search.value.trim();
      clearGallerySearchTimer();
      return loadGallery(1, galleryImmediateSnapshot(state, galleryAppliedFilters()));
    };
    search.addEventListener("input", () => {
      queryDraft = search.value;
      window.clearTimeout(state.galleryTimer);
      state.galleryTimer = window.setTimeout(apply, 300);
      syncFilterStatus();
    });
    search.addEventListener("keydown", (event) => {
      if (event.key !== "Enter") return;
      event.preventDefault();
      clearGallerySearchTimer();
      apply();
    });
    const kind = el("select", { class: "gallery-kind", id: "gallery-kind", title: "类型筛选", "aria-label": "全库类型筛选" });
    for (const [value, label] of [["", "全部类型"], ["image", "图片"], ["selfie", "自拍"], ["video", "视频"]]) {
      kind.append(el("option", { value, selected: state.galleryKind === value ? "selected" : null }, label));
    }
    kind.addEventListener("change", () => {
      state.galleryKind = kind.value;
      loadGallery(1, galleryImmediateSnapshot(state, galleryAppliedFilters()));
    });
    const sort = el("select", { class: "gallery-sort", id: "gallery-sort", title: "排序", "aria-label": "排序" });
    for (const [value, label] of [["new", "最新"], ["old", "最早"]]) {
      sort.append(el("option", { value, selected: state.gallerySort === value ? "selected" : null }, label));
    }
    sort.addEventListener("change", () => {
      state.gallerySort = sort.value;
      loadGallery(1, galleryImmediateSnapshot(state, galleryAppliedFilters()));
    });
    const model = el("select", { class: "gallery-model", id: "gallery-model", title: "全库历史模型", "aria-label": "全库历史模型" });
    fillGalleryOptions(model, catalog.models, state.galleryModel || "", "全部模型");
    model.addEventListener("change", () => {
      state.galleryModel = model.value;
      loadGallery(1, galleryImmediateSnapshot(state, galleryAppliedFilters()));
    });
    const dateControl = (id, key) => {
      const control = el("input", { id, type: "date", value: state[key] || "" });
      const draft = () => { state[key] = control.value; syncFilterStatus(); };
      control.addEventListener("input", draft);
      control.addEventListener("change", draft);
      control.addEventListener("keydown", event => {
        if (event.key !== "Enter") return;
        event.preventDefault(); submitGalleryFilters();
      });
      return control;
    };
    const batch = el("select", { id: "gallery-batch", title: "全库批次" });
    fillGalleryOptions(batch, catalog.batches, state.galleryBatch || "", "全部批次");
    batch.addEventListener("change", () => { state.galleryBatch = batch.value; syncFilterStatus(); });
    const field = (label, control, extra = "") => el("label", { class: "gallery-filter-field " + extra }, el("span", {}, label), control);
    return el("div", { class: "gallery-toolbar" },
      el("div", { class: "gallery-filter-row" }, search, kind, model, sort, el("span", { class: "spacer" }),
        el("button", { class: "btn small ghost", type: "button", "data-action": "gallery-select",
          "aria-pressed": state.gallerySelect ? "true" : "false" }, state.gallerySelect ? "退出多选" : "多选"),
        el("button", { class: "btn small ghost", type: "button", "data-action": "gallery-export",
          disabled: galleryExporting || !galleryAppliedFilters(), title: "导出上次成功筛选的全库图片和视频原文件及图库/缺失清单，不限本页" }, iconNode("save"), "导出筛选结果")),
      el("div", { class: "gallery-filter-row gallery-explicit-filters" },
        field("起始日期", dateControl("gallery-date-from", "galleryDateFrom")),
        field("结束日期", dateControl("gallery-date-to", "galleryDateTo")), field("批次", batch, "gallery-batch-field"),
        el("button", { class: "btn small", type: "button", "data-action": "gallery-apply" }, "筛选全库"),
        el("button", { class: "btn small ghost", type: "button", "data-action": "gallery-clear-filters" }, "清空筛选")),
      el("p", { class: "gallery-filter-help" }, "所有筛选条件都查全库；日期按服务器当地日历，包含起止日。日期和批次改好后点“筛选全库”。"),
      el("p", { class: "gallery-filter-status", id: "gallery-filter-status", role: "status", "aria-live": "polite" }));
  }

  function galleryAppliedFilters() { return galleryQueries.applied; }

  function clearGallerySearchTimer() {
    window.clearTimeout(state.galleryTimer);
    state.galleryTimer = 0;
  }

  function submitGalleryFilters() {
    clearGallerySearchTimer();
    state.galleryQuery = String(queryDraft ?? state.galleryQuery).trim();
    return loadGallery(1, galleryFilterSnapshot(state));
  }

  function clearGalleryFilters() {
    clearGallerySearchTimer(); queryDraft = "";
    Object.assign(state, galleryClearFilterSnapshot(state));
    for (const [id, key] of [["gallery-search", "galleryQuery"], ["gallery-kind", "galleryKind"],
      ["gallery-model", "galleryModel"], ["gallery-date-from", "galleryDateFrom"],
      ["gallery-date-to", "galleryDateTo"], ["gallery-batch", "galleryBatch"]]) {
      const control = $("#view #" + id);
      if (control) control.value = state[key];
    }
    syncGalleryTabs();
    return loadGallery(1, galleryFilterSnapshot(state));
  }

  function syncGalleryTabs() {
    document.querySelectorAll("#view [data-action='gallery-tab']").forEach(button => {
      button.setAttribute("aria-selected", button.dataset.tab === state.galleryTab ? "true" : "false");
    });
  }

  function syncFilterStatus() {
    const label = $("#view .gallery-filter-status");
    const applied = galleryAppliedFilters();
    const button = $("#view [data-action='gallery-export']");
    if (button) button.disabled = galleryExporting || !applied;
    if (!label) return;
    const explicitDirty = ["galleryDateFrom", "galleryDateTo", "galleryBatch"].some(key => String(state[key] || "") !== (applied?.[key] || ""));
    const immediate = galleryImmediateSnapshot({ ...state, galleryQuery: queryDraft ?? state.galleryQuery }, applied);
    let message = "正在读取图库…";
    if (queryState.status === "error") message = queryState.error + (applied ? "；已保留上次结果、页码和选择，输入没有丢失，请重试。" : "；输入已保留，请点刷新重试。");
    else if (queryState.status === "loading") message = applied ? "正在筛选全库，暂时显示上次结果…" : "正在读取图库…";
    else if (explicitDirty) message = "日期或批次还未应用；点“筛选”后生效，当前保留上次结果。";
    else if (applied && galleryQueryParams(immediate).toString() !== galleryQueryParams(applied).toString()) message = "输入的筛选还未生效，当前保留上次结果。";
    else if (applied) message = "全库筛选已生效；导出采用这次成功筛选，不限当前页。";
    if (catalogError) message += " 模型和批次目录读取失败，原选项已保留；点刷新重试。";
    label.textContent = message;
    label.classList.toggle("error", queryState.status === "error" || Boolean(catalogError));
    if (queryState.status === "error" && !applied && !state.gallery.length) {
      const holder = $("#gallery-holder");
      if (holder) holder.replaceChildren(el("div", { class: "empty" }, "画廊没有读出来，请点刷新重试"));
    }
  }

  function fillGalleryOptions(control, values, selected, allLabel) {
    const options = [...new Set(values.filter(value => typeof value === "string" && value !== ""))];
    // 上次选择即使暂未列在目录，也不能悄悄变成“全部”；不从当前页或预设补目录。
    if (selected && !options.includes(selected)) options.push(selected);
    control.replaceChildren(el("option", { value: "" }, allLabel), ...options.map(value => el("option", { value }, value)));
    control.value = selected;
  }

  async function loadGalleryCatalog() {
    const toolbar = $("#view .gallery-toolbar");
    if (!toolbar) return;
    catalogRequest?.abort();
    const controller = new AbortController(), seq = ++catalogSeq;
    catalogRequest = controller;
    const current = () => seq === catalogSeq && state.view === "gallery" && toolbar.isConnected && $("#view .gallery-toolbar") === toolbar;
    try {
      const data = await api("/gallery/filters", { signal: controller.signal });
      if (!current()) return;
      if (data?.ok !== true || !Array.isArray(data.models) || !Array.isArray(data.batches) ||
          !data.models.every(value => typeof value === "string") || !data.batches.every(value => typeof value === "string")) throw new Error("图库筛选目录响应不完整");
      catalog = { models: [...new Set(data.models)], batches: [...new Set(data.batches)] };
      catalogError = "";
      fillGalleryOptions($("#view #gallery-model"), catalog.models, state.galleryModel || "", "全部模型");
      fillGalleryOptions($("#view #gallery-batch"), catalog.batches, state.galleryBatch || "", "全部批次");
    } catch (error) {
      if (!current()) return;
      catalogError = String(error?.message || error);
    } finally {
      if (catalogRequest === controller) catalogRequest = null;
      if (current()) syncFilterStatus();
    }
  }

  function releaseGalleryObjectUrl(url) {
    if (!objectUrlTimers.has(url)) return;
    window.clearTimeout(objectUrlTimers.get(url));
    objectUrlTimers.delete(url);
    URL.revokeObjectURL(url);
  }

  async function exportGallery(button) {
    const filters = galleryAppliedFilters();
    const holder = $("#gallery-holder");
    if (galleryExporting || !filters || !holder) return;
    const seq = gallerySeq, controller = new AbortController();
    const current = () => seq === gallerySeq && state.view === "gallery" && holder.isConnected && $("#gallery-holder") === holder;
    galleryExporting = true; exportController = controller;
    if (button) button.disabled = true;
    let timedOut = false, objectUrl = "", link = null, downloaded = false;
    const deadline = window.setTimeout(() => { timedOut = true; controller.abort(); }, 30000);
    try {
      const response = await requestFile(BASE + "/gallery/export?" + galleryQueryParams(filters).toString(), {
        credentials: "same-origin", signal: controller.signal,
      });
      if (!current()) return;
      const { archive, filename } = await readGalleryArchive(response);
      if (!current()) return;
      objectUrl = URL.createObjectURL(archive);
      objectUrlTimers.set(objectUrl, 0);
      link = document.createElement("a"); link.href = objectUrl; link.download = filename;
      document.body.append(link); link.click(); downloaded = true;
      objectUrlTimers.set(objectUrl, window.setTimeout(() => releaseGalleryObjectUrl(objectUrl), 1000));
      toast("筛选结果下载已开始；缺失文件会跳过，清单保存在 ZIP 内");
    } catch (error) {
      if (current()) toast(timedOut ? "导出超过 30 秒没有响应，请重试" : String(error?.message || error), "error");
    } finally {
      window.clearTimeout(deadline);
      if (link) link.remove();
      if (objectUrl && !downloaded) releaseGalleryObjectUrl(objectUrl);
      if (exportController === controller) { exportController = null; galleryExporting = false; }
      if (button) button.disabled = false;
      syncFilterStatus();
    }
  }

  function gallerySummary() {
    const items = state.gallery || [];
    const favorites = items.filter((item) => item.favorite).length;
    const bytes = items.reduce((total, item) => total + (Number(item.bytes) || 0), 0);
    // 一页只有 GALLERY_PAGE 张：总数用服务端给的，收藏和占用只能算本页。
    const total = Number(state.galleryTotal ?? items.length) || items.length;
    const more = total > items.length ? `（本页 ${items.length} 张）` : "";
    return `${total} 张${more} · 本页收藏 ${favorites} · 本页占用 ${formatBytes(bytes)}`;
  }

  function galleryKindLabel(kind) {
    const value = String(kind || "image");
    if (value === "video") return "视频";
    if (value === "selfie") return "自拍";
    return "图片";
  }

  function formatBytes(bytes) {
    if (!bytes || bytes <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let value = bytes;
    let index = 0;
    while (value >= 1024 && index < units.length - 1) {
      value /= 1024;
      index += 1;
    }
    return `${value >= 100 || index === 0 ? Math.round(value) : value.toFixed(1)} ${units[index]}`;
  }

  function visibleGallery() {
    // 当前数组已经是成功的服务端全库筛选页；不能再按尚未生效的控件裁剪。
    return state.gallery;
  }

  function galleryPickedText() {
    return `已选 ${state.galleryPicked.length} 张`;
  }

  function syncBulkButtons() {
    const empty = state.galleryPicked.length === 0;
    document
      .querySelectorAll("[data-action='bulk-favorite'], [data-action='bulk-delete']")
      .forEach((node) => {
        node.disabled = empty;
      });
  }

  function galleryBulkBar() {
    const empty = state.galleryPicked.length === 0;
    const inFavorites = galleryAppliedFilters()?.galleryTab === "fav";
    return el(
      "div",
      { class: "gallery-bulk" },
      el("span", { class: "gallery-picked", id: "gallery-picked" }, galleryPickedText()),
      el("span", { class: "spacer" }),
      el(
        "button",
        { class: "btn small ghost", type: "button", "data-action": "gallery-pick-all" },
        "全选本页"
      ),
      el(
        "button",
        {
          class: "btn small ghost",
          type: "button",
          "data-action": "bulk-favorite",
          disabled: empty,
        },
        iconNode("star"),
        inFavorites ? "取消收藏" : "收藏"
      ),
      el(
        "button",
        {
          class: "btn small ghost danger-text",
          type: "button",
          "data-action": "bulk-delete",
          disabled: empty,
        },
        iconNode("trash"),
        "删除"
      ),
      el(
        "button",
        { class: "btn small ghost", type: "button", "data-action": "bulk-clear" },
        "清空选择"
      )
    );
  }

  function applyGalleryPick(tile, imageId) {
    if (!imageId) return;
    const index = state.galleryPicked.indexOf(imageId);
    const picked = index < 0;
    // 同ID重新勾选也有新选择身份；只更新当前控件，不重绘图库。
    state.galleryPicked = picked
      ? [...state.galleryPicked, imageId]
      : state.galleryPicked.filter((_, pickedIndex) => pickedIndex !== index);
    if (tile) tile.classList.toggle("picked", picked);
    const box = tile ? tile.querySelector(".tile-check") : null;
    if (box) box.checked = picked;
    const label = $("#gallery-picked");
    if (label) label.textContent = galleryPickedText();
    syncBulkButtons();
  }

  function selectAllGallery() {
    const shown = visibleGallery();
    const all = shown.length > 0 && shown.every((item) => state.galleryPicked.includes(item.id));
    state.galleryPicked = all ? [] : shown.map((item) => item.id);
    document.querySelectorAll("#gallery-holder .tile").forEach((tile) => {
      const picked = state.galleryPicked.includes(tile.dataset.image);
      tile.classList.toggle("picked", picked);
      const box = tile.querySelector(".tile-check");
      if (box) box.checked = picked;
    });
    const label = $("#gallery-picked");
    if (label) label.textContent = galleryPickedText();
    syncBulkButtons();
  }

  async function loadGallery(page = 1, filters = galleryImmediateSnapshot(state, galleryAppliedFilters())) {
    const holder = $("#gallery-holder");
    if (!holder || !holder.isConnected || state.view !== "gallery") return;
    const seq = gallerySeq;
    const result = await galleryQueries.load(filters, page, holder);
    if (seq !== gallerySeq || state.view !== "gallery" || $("#gallery-holder") !== holder) return;
    return result;
  }

  function paintGalleryResults(holder) {
    if (!holder) return;
    const shown = visibleGallery();
    const pages = Math.max(1, Math.ceil(state.galleryTotal / GALLERY_PAGE));
    const countLabel = $("#gallery-count");
    if (countLabel) countLabel.textContent = gallerySummary();
    disposeGalleryCovers();
    disposeThumbnails();
    if (shown.some(image => String(image.kind || "image") === "video")) state.galleryCovers = createVideoCoverManager();
    if (!shown.length) {
      const filters = galleryAppliedFilters() || galleryFilterSnapshot(state);
      const filtered = Boolean(filters.galleryQuery || filters.galleryKind || filters.galleryModel || filters.galleryDateFrom || filters.galleryDateTo || filters.galleryBatch);
      const favorite = filters.galleryTab === "fav";
      holder.replaceChildren(el("div", { class: "blank" }, iconNode("gallery"),
        el("strong", {}, filtered ? "没有匹配的结果" : favorite ? "收藏夹是空的" : "画廊还是空的"),
        el("p", {}, filtered ? "换个关键词、日期、批次或模型再试试" : favorite ? "点图片右下角的星标，收进收藏夹" : "生成图片或视频之后，结果会自动留档")));
      return;
    }
    const grid = el("div", { class: "gallery-grid" });
    for (const image of shown) grid.append(galleryTile(image));
    holder.replaceChildren(grid);
    if (pages > 1) holder.append(galleryPager(pages));
    if (state.gallerySelect) holder.append(galleryBulkBar());
    state.galleryCovers?.refresh();
    pumpThumbnails();
  }

  async function refreshGalleryAfterMutation() {
    const holder = $("#gallery-holder");
    if (!holder || state.view !== "gallery") return;
    const waiting = galleryQueries.pending?.promise;
    if (waiting) await waiting;
    // 用户又发起了筛选时，不能让旧操作的刷新撤销新请求。
    if (galleryQueries.pending || $("#gallery-holder") !== holder || state.view !== "gallery") return;
    return loadGallery(state.galleryPage, galleryAppliedFilters() || galleryImmediateSnapshot(state, null));
  }

  function galleryPager(pages) {
    const page = state.galleryPage;
    const jump = el("input", {
      class: "pager-jump",
      type: "number",
      min: "1",
      max: String(pages),
      step: "1",
      value: String(page),
      "aria-label": "当前页码，输入后回车跳转",
    });
    const commit = () => gotoGalleryPage(jump.value, pages);
    jump.addEventListener("keydown", (event) => {
      if (event.key !== "Enter") return;
      event.preventDefault();
      commit();
    });
    jump.addEventListener("change", commit);
    const nav = (target, label, glyph, disabled) =>
      el(
        "button",
        {
          class: "btn small ghost pager-nav",
          type: "button",
          "data-action": "gallery-page",
          "data-page": String(target),
          disabled: disabled ? "disabled" : null,
        },
        iconNode(glyph),
        label
      );
    return el(
      "div",
      { class: "gallery-pager" },
      nav(page - 1, "上一页", "chevron-left", page <= 1),
      el("span", { class: "pager-jump-box" }, jump, el("span", { class: "pager-total" }, `/ ${pages}`)),
      nav(page + 1, "下一页", "chevron-right", page >= pages)
    );
  }

  function gotoGalleryPage(value, pages) {
    const wanted = Math.floor(Number(value));
    if (!Number.isFinite(wanted)) return;
    const target = Math.min(Math.max(wanted, 1), Math.max(1, pages));
    if (target === state.galleryPage) return;
    loadGallery(target, galleryAppliedFilters() || galleryImmediateSnapshot(state, null));
  }

  function galleryTile(image) {
    const tile = el("div", { class: "tile" });
    tile.dataset.image = image.id;
    const isVideo = String(image.kind || "image") === "video";
    if (isVideo) {
      const video = el("video", { class: "video-cover-media", preload: "metadata", muted: true, playsinline: true });
      const shot = el("div", { class: "shot video-placeholder video-cover" }, video,
        el("span", { class: "video-cover-placeholder" },
          el("span", { class: "video-cover-loading" }, "首帧加载中"),
          el("span", { class: "video-cover-error" }, "封面读取失败，点击播放")),
        el("span", { class: "video-cover-badge", "aria-hidden": "true" }, iconNode("play")));
      shot.dataset.imageId = image.id;
      tile.append(shot);
      state.galleryCovers?.observe(shot, video, galleryFileUrl(image.id));
    } else {
      const shot = el("img", { class: "shot", alt: "", decoding: "async" });
      shot.dataset.imageId = image.id;
      loadThumb(shot, image.id);
      tile.append(shot);
    }
    if (state.gallerySelect) {
      const picked = state.galleryPicked.includes(image.id);
      tile.classList.toggle("picked", picked);
      tile.append(
        el("input", {
          class: "tile-check",
          type: "checkbox",
          "aria-label": "选择图片",
          checked: picked ? "checked" : null,
          "data-action": "gallery-pick",
          "data-image": image.id,
        })
      );
    }
    const imageFormat = String(image.format || "").toLowerCase();
    const kindLabel =
      imageFormat === "gif"
        ? "动图"
        : imageFormat === "svg"
          ? "矢量图"
          : galleryKindLabel(image.kind);
    if (imageFormat === "gif") {
      tile.append(el("span", { class: "tile-format" }, "GIF"));
    }
    tile.append(
      el(
        "div",
        { class: "tile-foot" },
        el("span", {}, kindLabel),
        el("span", {}, image.size || ""),
        el("span", { class: "spacer" }),
        el(
          "button",
          {
            class: "btn ghost icon-btn small",
            type: "button",
            title: "删除",
            "data-action": "gallery-delete",
            "data-image": image.id,
          },
          iconNode("trash")
        )
      )
    );
    tile.append(
      el(
        "button",
        {
          class: "fav",
          type: "button",
          title: image.favorite ? "取消收藏" : "收藏",
          "data-on": image.favorite ? "true" : "false",
          "data-action": "gallery-favorite",
          "data-image": image.id,
          "data-favorite": image.favorite ? "1" : "0",
        },
        iconNode("star")
      )
    );
    return tile;
  }

  function galleryVersion() {
    const value = state.status?.gallery?.encoding_version || state.status?.version || "0";
    return encodeURIComponent(String(value));
  }

  function galleryFileUrl(imageId) {
    return `${BASE}/gallery/file?image_id=${encodeURIComponent(imageId)}&v=${galleryVersion()}`;
  }

  function loadThumb(img, imageId) {
    const job = { img, url: `${BASE}/gallery/thumb?image_id=${encodeURIComponent(imageId)}&v=${galleryVersion()}`, controller: null, objectUrl: "" };
    thumbnailJobs.set(img, job);
    // 不支持观察器时仍限并发，保证旧浏览器能完整显示当前页。
    if (typeof IntersectionObserver !== "function") {
      thumbnailWaiting.add(job);
      return;
    }
    if (!thumbnailObserver) {
      thumbnailObserver = new IntersectionObserver((entries, observer) => {
        if (observer !== thumbnailObserver) return;
        for (const entry of entries) {
          const queued = thumbnailJobs.get(entry.target);
          if (!queued || queued.controller) continue;
          if (entry.isIntersecting) thumbnailWaiting.add(queued);
          else thumbnailWaiting.delete(queued);
        }
        pumpThumbnails();
      });
    }
    thumbnailObserver.observe(img);
  }

  function pumpThumbnails() {
    for (const job of thumbnailWaiting) {
      if (thumbnailActive.size >= THUMB_CONCURRENCY) break;
      thumbnailWaiting.delete(job);
      if (!job.img.isConnected || thumbnailJobs.get(job.img) !== job) continue;
      thumbnailObserver?.unobserve(job.img);
      job.controller = new AbortController();
      thumbnailActive.add(job);
      void fetchThumbnail(job);
    }
  }

  async function fetchThumbnail(job) {
    const { img, controller } = job;
    const isCurrent = () => !controller.signal.aborted && img.isConnected && thumbnailJobs.get(img) === job;
    const failed = () => { if (isCurrent()) img.alt = "图片读取失败"; };
    try {
      const response = await requestFile(job.url, { signal: controller.signal });
      if (!response.ok) throw new Error("图片读取失败");
      const blob = await response.blob();
      if (!isCurrent()) return;
      job.objectUrl = URL.createObjectURL(blob);
      img.onerror = failed;
      img.src = job.objectUrl;
    } catch {
      failed();
    } finally {
      thumbnailActive.delete(job);
      pumpThumbnails();
    }
  }

  function disposeThumbnails() {
    thumbnailObserver?.disconnect();
    thumbnailObserver = null;
    thumbnailWaiting.clear();
    for (const job of thumbnailJobs.values()) {
      if (thumbnailActive.has(job)) job.controller.abort();
      if (job.objectUrl) {
        job.img.onerror = null;
        job.img.removeAttribute("src");
        URL.revokeObjectURL(job.objectUrl);
      }
    }
    thumbnailJobs.clear();
    // 取消的请求仍占位到 finally，换页也不会短时超过四个请求。
  }

  async function favoriteImage(imageId, favorite) {
    try {
      await api("/gallery/favorite", {
        method: "POST",
        body: JSON.stringify({ image_id: imageId, favorite }),
      });
      const item = (state.gallery || []).find((row) => row.id === imageId);
      if (item) item.favorite = Boolean(favorite);
      const modalButton = document.querySelector(
        `#modal [data-action="image-favorite"][data-image="${imageId}"]`
      );
      if (modalButton) {
        modalButton.dataset.favorite = favorite ? "1" : "0";
        modalButton.classList.toggle("is-on", Boolean(favorite));
        modalButton.replaceChildren(
          iconNode("star"),
          document.createTextNode(favorite ? "取消收藏" : "收藏")
        );
      }
      const tileButton = document.querySelector(
        `#view [data-action="gallery-favorite"][data-image="${imageId}"]`
      );
      if (tileButton) {
        tileButton.dataset.favorite = favorite ? "1" : "0";
        tileButton.dataset.on = favorite ? "true" : "false";
        tileButton.title = favorite ? "取消收藏" : "收藏";
      }
      const countLabel = $("#gallery-count");
      if (countLabel) countLabel.textContent = gallerySummary();
      if (galleryAppliedFilters()?.galleryTab === "fav") await refreshGalleryAfterMutation();
      refreshStatus();
    } catch (error) {
      toast(String(error.message || error), "error");
    }
  }

  // 返回 true 表示图片确实删掉了；用户点取消或删除失败都返回 false，
  // 调用方据此决定要不要关掉详情，避免「没删掉却把详情关了」。
  async function deleteImage(imageId) {
    if (!confirmAction("删除这张图片？文件也会一起删掉。")) return false;
    try {
      const data = await api("/gallery/delete", {
        method: "POST",
        body: JSON.stringify({ image_id: imageId }),
      });
      if (data && data.ok === false) throw new Error(data.error || "删除没有成功");
      toast("已删除");
      await refreshGalleryAfterMutation();
      refreshStatus();
      return true;
    } catch (error) {
      toast(String(error.message || error), "error");
      return false;
    }
  }

  async function bulkGallery(action) {
    const selection = state.galleryPicked;
    const ids = [...selection];
    if (!ids.length) return;
    if (
      action === "delete" &&
      !confirmAction(`删除选中的 ${ids.length} 张图片？文件也会一起删掉。`)
    ) {
      return;
    }
    try {
      const data = await api("/gallery/bulk", {
        method: "POST",
        body: JSON.stringify({ action, ids }),
      });
      if (!data.ok) throw new Error(data.error || "操作没有成功");
      if (action === "delete") {
        const skipped = Number(data.skipped || 0);
        toast(
          skipped
            ? `已删除 ${data.deleted} 张，${skipped} 张收藏未删除`
            : `已删除 ${data.deleted} 张`
        );
      } else if (action === "unfavorite") {
        toast(`已取消收藏 ${data.updated || 0} 张`);
      } else {
        toast(`已收藏 ${data.updated || 0} 张`);
      }
      // 新选择（含同ID）不属于这个迟到回包，不能替用户清掉。
      if (state.galleryPicked === selection) state.galleryPicked = [];
      await refreshGalleryAfterMutation();
      refreshStatus();
    } catch (error) {
      toast(String(error.message || error), "error");
    }
  }

  function leaveGallery() {
    gallerySeq += 1;
    galleryQueries.cancel();
    clearGallerySearchTimer();
    catalogSeq += 1; catalogRequest?.abort(); catalogRequest = null;
    exportController?.abort();
    for (const url of [...objectUrlTimers.keys()]) releaseGalleryObjectUrl(url);
    disposeGalleryCovers();
    disposeThumbnails();
  }

  function handleGalleryAction(button) {
    const action = button.dataset.action;
    if (action === "gallery-tab") {
      state.galleryTab = button.dataset.tab === "fav" ? "fav" : "all";
      syncGalleryTabs();
      loadGallery(1, galleryImmediateSnapshot(state, galleryAppliedFilters()));
      return true;
    }
    if (action === "gallery-apply") { submitGalleryFilters(); return true; }
    if (action === "gallery-clear-filters") { clearGalleryFilters(); return true; }
    if (action === "gallery-export") { exportGallery(button); return true; }
    if (action === "gallery-select") {
      state.gallerySelect = !state.gallerySelect; state.galleryPicked = [];
      button.setAttribute("aria-pressed", state.gallerySelect ? "true" : "false");
      button.textContent = state.gallerySelect ? "退出多选" : "多选";
      paintGalleryResults($("#gallery-holder"));
      return true;
    }
    if (action === "gallery-pick") { applyGalleryPick(button.closest(".tile"), button.dataset.image); return true; }
    if (action === "gallery-pick-all") { selectAllGallery(); return true; }
    if (action === "bulk-favorite") { bulkGallery(galleryAppliedFilters()?.galleryTab === "fav" ? "unfavorite" : "favorite"); return true; }
    if (action === "bulk-delete") { bulkGallery("delete"); return true; }
    if (action === "bulk-clear") { state.galleryPicked = []; paintGalleryResults($("#gallery-holder")); return true; }
    if (action === "gallery-refresh") {
      loadGallery(state.galleryPage, galleryAppliedFilters() || galleryImmediateSnapshot(state, null));
      loadGalleryCatalog(); return true;
    }
    if (action === "gallery-page") {
      loadGallery(Number(button.dataset.page) || 1, galleryAppliedFilters() || galleryImmediateSnapshot(state, null)); return true;
    }
    if (action === "gallery-favorite" || action === "image-favorite") { favoriteImage(button.dataset.image, button.dataset.favorite !== "1"); return true; }
    if (action === "gallery-delete" || action === "image-delete") { deleteImage(button.dataset.image); return true; }
    return false;
  }

  function handleGalleryShot(target) {
    const shot = target.closest(".tile .shot");
    if (!shot) return false;
    const tile = shot.closest(".tile");
    if (state.gallerySelect) applyGalleryPick(tile, tile.dataset.image);
    else if (shot.dataset.imageId) openImage(shot.dataset.imageId);
    return true;
  }

  return { galleryAppliedFilters, exportGallery, disposeGalleryCovers, renderGallery, galleryToolbar, gallerySummary, galleryKindLabel, formatBytes, visibleGallery, galleryPickedText, syncBulkButtons, galleryBulkBar, applyGalleryPick, selectAllGallery, loadGallery, galleryPager, gotoGalleryPage, galleryTile, galleryVersion, galleryFileUrl, loadThumb, favoriteImage, deleteImage, bulkGallery, leaveGallery, handleGalleryAction, handleGalleryShot };
}
