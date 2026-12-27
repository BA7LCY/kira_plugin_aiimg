"""Q16 全库图库筛选和原文件 ZIP 入口；真实 ESM/离线 DOM，不代替浏览器或后端验收。"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from web_module_driver import run_native_web_scenario, run_web_scenario, web_module_sources


_ORIGINAL_MODULES = {
    "app.js", "chain-view.js", "configuration-state.js", "gallery-detail.js",
    "gallery-view.js", "icons.js", "list-editor.js", "model-editor.js",
    "model-presets.js", "overview-view.js", "prompt-presets.js", "provider-editor.js",
    "provider-view.js", "reference-library.js", "settings-view.js", "studio-settings.js",
    "studio.js", "tams-balance.js", "tams-template.js", "task-view.js", "ui-controls.js",
    "video-covers.js",
}


def _sources() -> dict[str, str]:
    sources = web_module_sources()
    before = os.environ.get("KIRA_GALLERY_WEB_SOURCE_ROOT", "")
    if before:
        for name in ("app.js", "gallery-view.js"):
            sources[name] = (Path(before) / name).read_text(encoding="utf-8")
    return sources


_SCENARIO = r"""
(async () => {
  const tick = async () => { for (let i = 0; i < 24; i++) await Promise.resolve(); };
  const params = path => Object.fromEntries(new URLSearchParams(path.split('?')[1] || ''));
  if (['serialize', 'immediate', 'date', 'controller'].includes(input.op)) {
    if (typeof galleryFilterSnapshot !== 'function' || typeof createGalleryQueryController !== 'function') return {supported: false};
    if (input.op === 'serialize') {
      const original = {...input.filters, offset: 900, limit: 2, ids: ['不应进入导出'], days: 7};
      const snapshot = galleryFilterSnapshot(original);
      const query = Object.fromEntries(galleryQueryParams(snapshot, 3));
      const exported = Object.fromEntries(galleryQueryParams(snapshot));
      original.galleryModel = '被后来的草稿改动';
      return {supported: true, query, exported, frozen: Object.isFrozen(snapshot), model: snapshot.galleryModel};
    }
    if (input.op === 'immediate') {
      const applied = galleryFilterSnapshot(input.applied);
      const next = galleryImmediateSnapshot(input.draft, applied);
      const clear = galleryClearFilterSnapshot(input.draft);
      return {supported: true, next, clear,
        sameMembers: galleryFilterIdentity(applied) === galleryFilterIdentity({...applied, gallerySort: 'old'})};
    }
    if (input.op === 'date') return {supported: true, error: galleryFilterError(galleryFilterSnapshot(input.filters))};
    const calls = [], gates = [], commits = [], statuses = [];
    let destination = {};
    const controller = createGalleryQueryController({
      request: (path, options = {}) => new Promise((resolve, reject) => {
        calls.push({path, query: params(path), signal: options.signal}); gates.push({resolve, reject});
      }),
      isCurrent: holder => holder === destination,
      onSuccess: reply => commits.push({filters: reply.filters, total: reply.total, page: reply.page, ids: reply.items.map(row => row.id)}),
      onState: value => statuses.push(value.status),
    });
    const initial = controller.load({galleryQuery: '旧结果'}, 1, destination);
    gates[0].resolve({items: [{id: 'old'}], total: 125}); await initial;
    const before = controller.applied;
    if (input.case === 'dedupe') {
      const draft = {galleryQuery: '新结果', galleryModel: ' M%_ '};
      const first = controller.load(draft, 2, destination);
      const same = controller.load({...draft}, 2, destination);
      draft.galleryQuery = '后来的输入'; draft.galleryModel = '后来的模型';
      gates[1].resolve({items: [{id: 'new'}], total: 61}); await first; await same;
      return {supported: true, shared: first === same, calls: calls.map(row => row.query), commits,
        applied: controller.applied, frozen: Object.isFrozen(controller.applied)};
    }
    if (input.case === 'stale') {
      const first = controller.load({galleryQuery: 'A'}, 1, destination);
      const second = controller.load({galleryQuery: 'B'}, 1, destination);
      const aborted = calls[1].signal.aborted;
      gates[2].resolve({items: [{id: 'B'}], total: 1}); await second;
      gates[1].reject(new Error('旧请求迟到失败')); await first;
      return {supported: true, aborted, commits, statuses, applied: controller.applied};
    }
    if (input.case === 'destination' || input.case === 'cancel') {
      const pending = controller.load({galleryQuery: '迟到'}, 1, destination);
      if (input.case === 'destination') destination = {};
      else controller.cancel();
      gates[1].resolve({items: [{id: 'late'}], total: 1}); await pending;
      return {supported: true, commits, unchanged: controller.applied === before,
        aborted: calls[1].signal.aborted};
    }
    if (input.case === 'fallback' || input.case === 'fallback-fail') {
      const pending = controller.load({galleryQuery: '同一快照', galleryBatch: '批次&中文'}, 9, destination);
      gates[1].resolve({items: [], total: 61}); await tick();
      const beforeFinal = controller.applied === before && commits.length === 1;
      if (input.case === 'fallback-fail') gates[2].reject(new Error('末页回拉失败'));
      else gates[2].resolve({items: [{id: 'last'}], total: 61});
      await pending;
      return {supported: true, calls: calls.map(row => row.query), beforeFinal, commits, statuses,
        unchanged: controller.applied === before, applied: controller.applied};
    }
    const pending = controller.load({galleryQuery: '坏响应'}, 1, destination);
    const invalid = input.case === 'bad-items' ? {items: {}, total: 1}
      : input.case === 'bad-total' ? {items: [{id: 'bad'}], total: 'NaN'}
      : {ok: false, items: [{id: 'bad'}], total: 1, error: '服务端明确失败'};
    gates[1].resolve(invalid); await pending;
    return {supported: true, unchanged: controller.applied === before, commits, statuses};
  }

  // 只模拟 DOM 连接、计时和传输；不复制组件逻辑或覆盖原生 replaceChildren。
  for (const node of nodes) delete node.isConnected;
  Object.defineProperty(FakeElement.prototype, 'isConnected', {configurable: true,
    get() { return [...roots.values()].includes(this) || this === document.body || this === document.documentElement || Boolean(this.parentNode?.isConnected); }, set() {}});
  const timers = new Map(); let nextTimer = 0;
  globalThis.setTimeout = (callback, delay) => { const id = ++nextTimer; timers.set(id, {callback, delay}); return id; };
  globalThis.clearTimeout = id => timers.delete(id);
  const advance = async delay => {
    for (const [id, timer] of [...timers]) if (timer.delay === delay) { timers.delete(id); timer.callback(); }
    await tick();
  };
  const fire = async (owner, type, extra = {}) => {
    if (!owner) return false;
    const event = {type, target: owner, preventDefault() { this.defaultPrevented = true; }, ...extra};
    for (const callback of [...(owner.events[type] || [])]) await callback(event);
    await tick(); return true;
  };
  const calls = [], queue = [], gates = [], catalogQueue = [];
  const base = {id: 'v 1&upstream=not-used', kind: 'video', format: 'mp4', model: '当前页模型', bytes: 10, favorite: false};
  const initialReply = () => ({items: [{...base}], total: 125});
  const catalog = {ok: true, models: ['当前页模型', '离页历史模型', ' M%_ ', ' ', '<img src=x onerror=alert(1)>'], batches: ['批次&中文', '历史批次']};
  api = (path, options = {}) => {
    calls.push({path, query: params(path), signal: options.signal});
    if (path === '/gallery/filters') {
      const next = catalogQueue.shift() || catalog;
      return next instanceof Error ? Promise.reject(next) : Promise.resolve(next);
    }
    if (path.startsWith('/gallery?')) {
      const next = queue.length ? queue.shift() : initialReply();
      if (next instanceof Error) return Promise.reject(next);
      if (next && next.defer) return new Promise((resolve, reject) => gates.push({resolve, reject, call: calls[calls.length - 1]}));
      return Promise.resolve(next);
    }
    if (path === '/metrics') return Promise.resolve({providers: []});
    if (path === '/status') return Promise.resolve({gallery: {total: 125}});
    return Promise.resolve({ok: true, updated: 1});
  };
  const fetchCalls = [], urls = [], revoked = [], downloads = [];
  const realCreate = document.createElement.bind(document);
  document.createElement = tag => {
    const node = realCreate(tag);
    if (tag === 'a') node.click = () => {
      downloads.push({href: node.href, name: node.download});
      if (input.click_error) throw new Error('下载点击失败');
    };
    return node;
  };
  URL.createObjectURL = archive => { const value = 'blob:offline-' + urls.length; urls.push({value, size: archive.size}); return value; };
  URL.revokeObjectURL = value => revoked.push(value);
  let exportGate = null;
  globalThis.fetch = (path, options = {}) => {
    const method = options.method || 'GET';
    let body = null;
    if (typeof options.body === 'string' && options.body) { try { body = JSON.parse(options.body); } catch {} }
    fetchCalls.push({path, method, body, credentials: options.credentials, signal: options.signal});
    const mode = input.export_mode || 'zip';
    const reply = (status, data, type = 'application/json') => ({
      ok: status >= 200 && status < 300, status,
      headers: {get(name) {
        const key = String(name).toLowerCase();
        if (key === 'content-type') return type;
        return '';
      }},
      async json() { if (type !== 'application/json') throw new Error('不是 JSON'); return data; },
    });
    const make = () => {
      if (method === 'POST') {
        if (mode === 'unauthorized') return reply(401, {error: '请先登录'});
        if (mode === 'server') return reply(500, {error: '导出服务端明确失败'});
        if (mode === 'json') return reply(200, {error: '导出服务端明确失败'});
        if (mode === 'html') return reply(200, {}, 'text/html');
        return reply(202, {ok: true, export_id: 'e1', status: 'running',
          filename: 'aiimg-gallery-20261227.zip', size: 0, error: '', expires_at: 0, download_url: ''});
      }
      if (method === 'GET') {
        if (mode === 'failed') return reply(200, {ok: true, export_id: 'e1', status: 'failed',
          filename: '历史图库.zip', size: 0, error: '打包失败', expires_at: 0, download_url: ''});
        if (mode === 'cancelled') return reply(200, {ok: true, export_id: 'e1', status: 'cancelled',
          filename: '历史图库.zip', size: 0, error: '导出已取消', expires_at: 0, download_url: ''});
        if (mode === 'empty') return reply(200, {ok: true, export_id: 'e1', status: 'ready',
          filename: '历史图库.zip', size: 0, error: '', expires_at: 0, download_url: '/transfers/exports/e1/file'});
        if (mode === 'expired') return reply(410, {error: '导出记录不存在或已过期'});
        return reply(200, {ok: true, export_id: 'e1', status: 'ready',
          filename: '历史图库.zip', size: 8, error: '', expires_at: 0, download_url: '/transfers/exports/e1/file'});
      }
      if (method === 'DELETE') return reply(200, {ok: true, status: 'cancelled'});
      return reply(404, {error: 'unexpected'});
    };
    if (input.defer_export && method === 'POST') return new Promise(resolve => { exportGate = () => resolve(make()); });
    return Promise.resolve(make());
  };
  state.view = 'gallery'; state.galleryQuery = ''; state.galleryKind = ''; state.gallerySort = 'new';
  state.galleryTab = 'all'; state.gallerySelect = true; state.galleryPicked = [];
  renderGallery(root('view')); await tick();
  const view = root('view'), holder = view.querySelector('#gallery-holder');
  const initialVideo = holder.querySelector('video'), initialGrid = holder.querySelector('.gallery-grid');
  const countBefore = view.querySelector('#gallery-count').textContent;
  applyGalleryPick(holder.querySelector('.tile'), base.id);
  const search = view.querySelector('#gallery-search');
  const dateFrom = view.querySelector('#gallery-date-from'), dateTo = view.querySelector('#gallery-date-to');
  const batch = view.querySelector('#gallery-batch'), model = view.querySelector('#gallery-model');
  const applyButton = view.querySelector('[data-action="gallery-apply"]');
  const clearButton = view.querySelector('[data-action="gallery-clear-filters"]');
  const exportButton = view.querySelector('[data-action="gallery-export"]');
  const queryCalls = () => calls.filter(row => row.path.startsWith('/gallery?'));
  const current = () => ({ids: state.gallery.map(row => row.id), total: state.galleryTotal, page: state.galleryPage,
    picked: [...state.galleryPicked], count: view.querySelector('#gallery-count')?.textContent || '',
    sameGrid: holder.querySelector('.gallery-grid') === initialGrid,
    sameVideo: holder.querySelector('video') === initialVideo,
    connected: initialVideo?.isConnected, source: initialVideo?.getAttribute('src'),
    paused: initialVideo?.paused, time: initialVideo?.currentTime, playCalls: initialVideo?.playCalls,
    status: view.querySelector('#gallery-filter-status')?.textContent || ''});
  if (input.op === 'q-enter') {
    search.value = '  a%_ word  '; await fire(search, 'input');
    const debounce = [...timers.values()].filter(timer => timer.delay === 300).length;
    const before = queryCalls().length; await fire(search, 'keydown', {key: 'Enter'});
    const after = queryCalls().length; await advance(300);
    return {supported: true, debounce, before, after, final: queryCalls().length, query: queryCalls().at(-1).query};
  }
  if (input.op === 'sort-page') {
    const sort = view.querySelector('#gallery-sort'); sort.value = 'old'; await fire(sort, 'change');
    const afterSort = [...state.galleryPicked]; await loadGallery(2); await tick();
    return {supported: true, afterSort, picked: [...state.galleryPicked], query: queryCalls().at(-1).query,
      video: {preload: holder.querySelector('video').preload, paused: holder.querySelector('video').paused,
        time: holder.querySelector('video').currentTime, plays: holder.querySelector('video').playCalls}, countBefore};
  }
  if (input.op === 'stale') {
    queue.push({defer: true}, {defer: true});
    search.value = 'A'; await fire(search, 'keydown', {key: 'Enter'});
    const kind = view.querySelector('#gallery-kind'); kind.value = 'video'; await fire(kind, 'change');
    gates[1].resolve({items: [{...base, id: 'B'}], total: 1}); await tick();
    if (input.reject) gates[0].reject(new Error('A迟到失败'));
    else gates[0].resolve({items: [{...base, id: 'A'}], total: 99});
    await tick(); return {supported: true, ...current(), queries: queryCalls().map(row => row.query)};
  }
  if (input.op === 'destination') {
    queue.push({defer: true}); const pending = loadGallery(2); await tick();
    if (input.entry === 'leave') { leaveGallery(); state.view = 'overview'; }
    else { const replacement = el('div', {id: 'gallery-holder'}); holder.parentNode.replaceChildren(replacement); }
    gates[0].resolve({items: [{...base, id: 'late'}], total: 1}); await pending; await tick();
    return {supported: true, ids: state.gallery.map(row => row.id), total: state.galleryTotal,
      lateVideos: nodes.filter(node => node.tagName === 'VIDEO' && node.src.includes('late')).length};
  }
  if (input.op === 'last-page') {
    queue.push({items: [], total: 61}, input.fail ? new Error('末页回拉失败') : {items: [{...base, id: 'last'}], total: 61});
    await loadGallery(9); await tick();
    return {supported: true, ...current(), queries: queryCalls().slice(1).map(row => row.query), countBefore};
  }
  if (!dateFrom || !dateTo || !batch || !model || !applyButton || !clearButton || !exportButton) return {supported: false};
  const draftExplicit = async () => {
    dateFrom.value = '2026-11-01'; dateTo.value = '2026-11-23'; batch.value = '批次&中文';
    await fire(dateFrom, 'input'); await fire(dateTo, 'change'); await fire(batch, 'change');
  };
  const queryThrough = async field => {
    if (field === 'q') { search.value = 'q%_'; await fire(search, 'keydown', {key: 'Enter'}); }
    if (field === 'kind') { const node = view.querySelector('#gallery-kind'); node.value = 'video'; await fire(node, 'change'); }
    if (field === 'sort') { const node = view.querySelector('#gallery-sort'); node.value = 'old'; await fire(node, 'change'); }
    if (field === 'model') { model.value = ' M%_ '; await fire(model, 'change'); }
    if (field === 'favorite') handleGalleryAction(view.querySelector('[data-action="gallery-tab"][data-tab="fav"]'));
    await tick();
  };
  if (input.op === 'explicit') {
    await draftExplicit(); const beforeImmediate = queryCalls().length;
    await queryThrough(input.field); const immediate = queryCalls().at(-1).query;
    const draftStayed = [dateFrom.value, dateTo.value, batch.value];
    handleGalleryAction(applyButton); await tick();
    return {supported: true, beforeImmediate, immediate, draftStayed, appliedQuery: queryCalls().at(-1).query};
  }
  if (input.op === 'failure') {
    await draftExplicit(); search.value = 'q%_'; await fire(search, 'input');
    queue.push(new Error('离线图库查询失败')); handleGalleryAction(applyButton); await tick();
    return {supported: true, ...current(), countBefore, inputs: [search.value, dateFrom.value, dateTo.value, batch.value]};
  }
  if (input.op === 'clear') {
    await draftExplicit(); await queryThrough('model'); await queryThrough('kind'); await queryThrough('favorite');
    await queryThrough('sort'); search.value = 'q%_'; await fire(search, 'keydown', {key: 'Enter'});
    handleGalleryAction(applyButton); await tick(); const idsBefore = state.gallery.map(row => row.id);
    if (input.fail) queue.push(new Error('清空后查询失败'));
    handleGalleryAction(clearButton); await tick();
    return {supported: true, ...current(), idsBefore, query: queryCalls().at(-1).query,
      inputs: [search.value, dateFrom.value, dateTo.value, batch.value, model.value],
      kind: view.querySelector('#gallery-kind').value, tab: state.galleryTab, sort: state.gallerySort};
  }
  if (input.op === 'catalog') {
    model.value = ' M%_ '; await fire(model, 'change');
    const modelsBefore = model.options.map(option => ({value: option.value, label: option.textContent}));
    queue.push({items: [{...base, model: '与所选不同的缓存行'}], total: 1});
    search.value = '没有所选模型的页'; await fire(search, 'keydown', {key: 'Enter'});
    if (input.fail) { catalogQueue.push(new Error('目录刷新失败')); handleGalleryAction(view.querySelector('[data-action="gallery-refresh"]')); await tick(); }
    return {supported: true, modelsBefore, modelsAfter: model.options.map(option => ({value: option.value, label: option.textContent})),
      selected: model.value, query: queryCalls().at(-1).query, catalogCalls: calls.filter(row => row.path === '/gallery/filters').length,
      discovered: calls.some(row => row.path === '/models'), injectedImages: model.querySelectorAll('img').length, status: current().status};
  }
  await draftExplicit(); await queryThrough('model'); await queryThrough('kind'); await queryThrough('favorite'); await queryThrough('sort');
  search.value = '猫%_'; await fire(search, 'keydown', {key: 'Enter'}); handleGalleryAction(applyButton); await tick();
  const appliedQuery = queryCalls().at(-1).query;
  dateFrom.value = '2001-01-01'; await fire(dateFrom, 'input'); batch.value = '未提交批次'; await fire(batch, 'change');
  queue.push({defer: true}); search.value = '新草稿'; await fire(search, 'keydown', {key: 'Enter'});
  handleGalleryAction(exportButton); handleGalleryAction(exportButton); await tick();
  const busy = exportButton.disabled;
  if (input.op === 'export-leave') { leaveGallery(); state.view = 'overview'; exportGate(); await tick(); }
  else if (input.defer_export) { exportGate(); await tick(); }
  if (gates[0]) { gates[0].reject(new Error('草稿查询失败')); await tick(); }
  await advance(1000);
  return {supported: true, appliedQuery, fetchCalls: fetchCalls.map(row => ({path: row.path, method: row.method, body: row.body, query: row.query, credentials: row.credentials, aborted: row.signal?.aborted || false})),
    busy, exportingRecords: state.exporting, disabledAfter: exportButton.disabled, urls, revoked, downloads,
    leftoverLinks: document.body.querySelectorAll('a').length, toast: root('toast').textContent};
})()
"""


def _run(operation: str, **values: object) -> dict:
    return run_web_scenario("gallery-filters", _SCENARIO, modules=_sources(), op=operation, **values)


def test_helper_serializes_literal_q_original_model_and_export_without_page():
    result = _run("serialize", filters={"galleryQuery": "  猫%_ word  ", "galleryKind": "video",
        "galleryTab": "fav", "gallerySort": "old", "galleryDateFrom": "2026-11-01",
        "galleryDateTo": "2026-11-23", "galleryBatch": "批次&中文", "galleryModel": " M%_ "})
    assert result["supported"]
    assert result["frozen"] and result["model"] == " M%_ "
    assert result["query"] == {"offset": "120", "limit": "60", "q": "猫%_ word", "kind": "video",
        "favorite": "1", "sort": "old", "date_from": "2026-11-01", "date_to": "2026-11-23",
        "batch": "批次&中文", "model": " M%_ "}
    assert result["exported"] == {key: value for key, value in result["query"].items() if key not in {"offset", "limit"}}
    assert not ({"ids", "days", "offset", "limit"} & result["exported"].keys())


@pytest.mark.parametrize("model", ["", " ", " 模型%_ "])
def test_helper_empty_model_is_all_but_nonempty_original_values_are_exact(model: str):
    result = _run("serialize", filters={"galleryModel": model})
    assert result["supported"]
    assert result["query"].get("model", "") == model
    assert ("model" in result["query"]) is bool(model)


def test_helper_immediate_filters_do_not_commit_explicit_draft_and_clear_keeps_sort():
    result = _run("immediate", applied={"galleryDateFrom": "2026-10-01", "galleryDateTo": "2026-10-31", "galleryBatch": "旧批次"},
        draft={"galleryQuery": "新q", "galleryKind": "video", "galleryTab": "fav", "gallerySort": "old",
            "galleryModel": " 原模型 ", "galleryDateFrom": "2026-11-01", "galleryDateTo": "2026-11-23", "galleryBatch": "新批次"})
    assert result["supported"] and result["sameMembers"]
    assert [result["next"][key] for key in ("galleryDateFrom", "galleryDateTo", "galleryBatch")] == ["2026-10-01", "2026-10-31", "旧批次"]
    assert result["next"]["galleryModel"] == " 原模型 "
    assert result["clear"] == {"galleryQuery": "", "galleryKind": "", "galleryTab": "all", "gallerySort": "old",
        "galleryModel": "", "galleryDateFrom": "", "galleryDateTo": "", "galleryBatch": ""}


@pytest.mark.parametrize("start,end", [("", ""), ("2026-11-23", "2026-11-23"), ("2024-02-29", "2024-03-01"), ("2026-11-01", ""), ("", "2026-11-23")])
def test_helper_local_calendar_dates_accept_inclusive_same_day_and_open_bounds(start: str, end: str):
    result = _run("date", filters={"galleryDateFrom": start, "galleryDateTo": end})
    assert result["supported"] and result["error"] == ""


@pytest.mark.parametrize("start,end", [("2026-02-29", ""), ("2026-11-31", ""), ("2026-13-01", ""), ("0000-01-01", ""), ("2026-11-24", "2026-11-23"), ("2026-11-23T00:00:00Z", "")])
def test_helper_bad_dates_are_not_silently_dropped_or_converted_to_timezone(start: str, end: str):
    result = _run("date", filters={"galleryDateFrom": start, "galleryDateTo": end})
    assert result["supported"] and result["error"]


def test_controller_same_key_shares_pending_and_captures_immutable_snapshot():
    result = _run("controller", case="dedupe")
    assert result["supported"] and result["shared"] and result["frozen"]
    assert len(result["calls"]) == 2
    assert result["applied"]["galleryQuery"] == "新结果" and result["applied"]["galleryModel"] == " M%_ "
    assert result["commits"][-1]["page"] == 2


def test_controller_late_failure_cannot_replace_success_or_status():
    result = _run("controller", case="stale")
    assert result["supported"] and result["aborted"]
    assert len(result["commits"]) == 2 and result["commits"][-1]["ids"] == ["B"]
    assert result["statuses"][-1] == "ready" and result["applied"]["galleryQuery"] == "B"


@pytest.mark.parametrize("case", ["destination", "cancel"])
def test_controller_lease_or_cancel_invalidates_even_transport_ignores_abort(case: str):
    result = _run("controller", case=case)
    assert result["supported"] and result["unchanged"] and len(result["commits"]) == 1
    if case == "cancel":
        assert result["aborted"]


@pytest.mark.parametrize("fail", [False, True])
def test_controller_last_page_retry_is_same_snapshot_and_atomic(fail: bool):
    result = _run("controller", case="fallback-fail" if fail else "fallback")
    assert result["supported"] and result["beforeFinal"]
    assert [row["offset"] for row in result["calls"][-2:]] == ["480", "60"]
    assert all(row["q"] == "同一快照" and row["batch"] == "批次&中文" for row in result["calls"][-2:])
    assert result["unchanged"] is fail
    assert result["statuses"][-1] == ("error" if fail else "ready")
    assert len(result["commits"]) == (1 if fail else 2)


@pytest.mark.parametrize("case", ["bad-items", "bad-total", "bad-ok"])
def test_controller_invalid_reply_preserves_last_applied(case: str):
    result = _run("controller", case=case)
    assert result["supported"] and result["unchanged"] and len(result["commits"]) == 1
    assert result["statuses"][-1] == "error"


def test_existing_q_300ms_enter_cancels_duplicate_without_word_splitting():
    result = _run("q-enter")
    assert result["debounce"] == 1 and result["before"] == 1
    assert result["after"] == result["final"] == 2
    assert result["query"]["q"] == "a%_ word"


def test_existing_sort_and_page_keep_multiselection_and_native_paused_video():
    result = _run("sort-page")
    assert result["afterSort"] == result["picked"] == ["v 1&upstream=not-used"]
    assert result["query"]["offset"] == "60" and result["query"]["limit"] == "60"
    assert result["query"]["sort"] == "old"
    assert result["video"] == {"preload": "metadata", "paused": True, "time": 0, "plays": 0}


@pytest.mark.parametrize("reject", [False, True])
def test_latest_q_and_kind_response_wins_without_old_video_creation(reject: bool):
    result = _run("stale", reject=reject)
    assert result["ids"] == ["B"] and result["total"] == 1
    assert result["queries"][-1]["q"] == "A" and result["queries"][-1]["kind"] == "video"
    assert result["paused"] and result["time"] == result["playCalls"] == 0


@pytest.mark.parametrize("entry", ["leave", "replace"])
def test_disconnected_holder_and_leave_ignore_late_success(entry: str):
    result = _run("destination", entry=entry)
    assert result["ids"] == ["v 1&upstream=not-used"] and result["total"] == 125
    assert result["lateVideos"] == 0


@pytest.mark.parametrize("fail", [False, True])
def test_real_gallery_last_page_success_or_failure_does_not_partially_commit(fail: bool):
    result = _run("last-page", fail=fail)
    assert [row["offset"] for row in result["queries"]] == ["480", "60"]
    assert result["picked"] == ["v 1&upstream=not-used"]
    if fail:
        assert result["ids"] == ["v 1&upstream=not-used"] and result["total"] == 125 and result["page"] == 1
        assert result["count"] == result["countBefore"] and result["sameGrid"] and result["sameVideo"] and result["connected"]
        assert "保留" in result["status"]
    else:
        assert result["ids"] == ["last"] and result["total"] == 61 and result["page"] == 2


@pytest.mark.parametrize("field", ["q", "kind", "sort", "model", "favorite"])
def test_explicit_date_batch_are_not_carried_by_any_immediate_switch(field: str):
    result = _run("explicit", field=field)
    assert result["supported"] and result["beforeImmediate"] == 1
    assert not ({"date_from", "date_to", "batch"} & result["immediate"].keys())
    assert result["draftStayed"] == ["2026-11-01", "2026-11-23", "批次&中文"]
    assert [result["appliedQuery"][key] for key in ("date_from", "date_to", "batch")] == result["draftStayed"]


def test_failed_explicit_query_keeps_inputs_count_selection_and_same_live_video():
    result = _run("failure")
    assert result["supported"] and result["sameGrid"] and result["sameVideo"] and result["connected"]
    assert result["total"] == 125 and result["page"] == 1 and result["count"] == result["countBefore"]
    assert result["picked"] == ["v 1&upstream=not-used"]
    assert result["inputs"] == ["q%_", "2026-11-01", "2026-11-23", "批次&中文"]
    assert result["paused"] and result["time"] == result["playCalls"] == 0 and "保留" in result["status"]


@pytest.mark.parametrize("fail", [False, True])
def test_clear_all_filters_keeps_sort_and_failed_read_keeps_old_rows(fail: bool):
    result = _run("clear", fail=fail)
    assert result["supported"] and result["query"] == {"offset": "0", "limit": "60", "sort": "old"}
    assert result["inputs"] == ["", "", "", "", ""] and result["kind"] == ""
    assert result["tab"] == "all" and result["sort"] == "old"
    if fail:
        assert result["ids"] == result["idsBefore"] and "保留" in result["status"]


@pytest.mark.parametrize("fail", [False, True])
def test_model_catalog_is_global_literal_safe_and_does_not_reset_on_page_or_refresh_failure(fail: bool):
    result = _run("catalog", fail=fail)
    assert result["supported"] and result["selected"] == result["query"]["model"] == " M%_ "
    assert result["modelsBefore"] == result["modelsAfter"]
    assert {entry["value"] for entry in result["modelsBefore"]} == {"", "当前页模型", "离页历史模型", " M%_ ", " ", "<img src=x onerror=alert(1)>"}
    assert all(entry["value"] == entry["label"] for entry in result["modelsBefore"] if entry["value"])
    assert result["catalogCalls"] == (2 if fail else 1) and not result["discovered"] and result["injectedImages"] == 0
    if fail:
        assert "目录" in result["status"]


def test_export_captures_successful_applied_all_filters_not_page_selection_or_draft():
    result = _run("export", defer_export=True)
    assert result["supported"] and result["busy"] and len(result["fetchCalls"]) == 2
    expected = {key: value for key, value in result["appliedQuery"].items() if key not in {"offset", "limit"}}
    expected["favorite"] = 1 if expected.get("favorite") == "1" else -1
    create = result["fetchCalls"][0]
    assert create["method"] == "POST" and create["path"].endswith("/transfers/exports")
    assert create["body"] == {"kind": "gallery", "filters": expected}
    assert create["credentials"] == "same-origin"
    assert not ({"offset", "limit", "ids", "days"} & expected.keys())
    assert result["fetchCalls"][1]["method"] == "GET" and result["fetchCalls"][1]["path"].endswith("/transfers/exports/e1")
    assert not result["urls"] and not result["revoked"]
    assert len(result["downloads"]) == 1
    assert result["downloads"][0]["name"] == "历史图库.zip" and result["leftoverLinks"] == 0
    assert not result["disabledAfter"] and not result["exportingRecords"]


@pytest.mark.parametrize("mode", ["unauthorized", "json", "server", "html", "failed", "cancelled", "empty", "expired"])
def test_export_http_mime_json_blob_and_empty_zip_failures_unlock_without_false_download(mode: str):
    result = _run("export", export_mode=mode)
    assert result["supported"] and len(result["fetchCalls"]) >= 1
    assert not result["urls"] and not result["downloads"] and not result["revoked"]
    assert not result["disabledAfter"] and not result["exportingRecords"] and result["leftoverLinks"] == 0
    assert "已开始" not in result["toast"] and "已保存" not in result["toast"] and result["toast"]


def test_export_download_click_failure_releases_its_object_url():
    result = _run("export", click_error=True)
    assert result["supported"] and not result["urls"] and not result["revoked"]
    assert len(result["downloads"]) == 1
    assert result["leftoverLinks"] == 0 and not result["disabledAfter"]
    assert "下载点击失败" in result["toast"]


def test_export_leave_aborts_and_no_late_download_is_started():
    result = _run("export-leave", defer_export=True)
    assert result["supported"] and result["fetchCalls"][0]["aborted"]
    assert any(call["method"] == "DELETE" for call in result["fetchCalls"])
    assert not result["urls"] and not result["downloads"] and result["leftoverLinks"] == 0
    assert not result["exportingRecords"]


def test_original_22_plus_filter_helper_are_all_real_linked_modules():
    result = run_web_scenario("syntax", modules=_sources())
    assert result["status"] == "linked"
    assert set(result["modules"]) == _ORIGINAL_MODULES | {"gallery-filters.js", "transfer.js"}
    assert set(result["modules"].values()) == {"linked"}


def test_new_gallery_layout_preserves_theme_two_column_mobile_and_touch_favorites():
    before = os.environ.get("KIRA_GALLERY_WEB_SOURCE_ROOT", "")
    web = Path(before) if before else Path(__file__).resolve().parents[1] / "web"
    css = (web / "app.css").read_text(encoding="utf-8")
    for selector in (".gallery-filter-row", ".gallery-filter-field", ".gallery-filter-status", ".gallery-model"):
        assert selector in css
    assert "flex-wrap: wrap;" in css.split(".gallery-filter-row {")[1].split("}")[0]
    assert "repeat(2, minmax(0, 1fr))" in css
    assert "@media (hover: none), (pointer: coarse)" in css
    assert "var(--canvas)" in css and "var(--ink)" in css


def test_native_helper_import_has_no_app_dom_or_global_toast_dependency(tmp_path: Path):
    result = run_native_web_scenario(tmp_path, r"""(async () => {
      const helper = await import('./gallery-filters.js');
      const filters = helper.galleryFilterSnapshot({galleryQuery: 'q%_', galleryModel: ' 模型 '});
      return {frozen: Object.isFrozen(filters), query: Object.fromEntries(helper.galleryQueryParams(filters)),
        toast: typeof globalThis.toast, valid: helper.galleryFilterError(filters)};
    })()""")
    assert result == {"frozen": True, "query": {"q": "q%_", "model": " 模型 ", "sort": "new"}, "toast": "undefined", "valid": ""}
