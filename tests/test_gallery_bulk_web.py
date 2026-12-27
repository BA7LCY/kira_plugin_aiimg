"""迟到批操作只清本次选择；真实 ESM/离线 DOM，不代替 Browser 或后端验收。"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from web_module_driver import run_web_scenario, web_module_sources


_ACTIONS = ("favorite", "unfavorite", "delete")
_TRANSITIONS = (
    "new-query", "same-page", "page", "reenter", "same-id",
    "pick-all", "clear-reselect", "mode-reselect", "sort-reselect",
)
_ORIGINAL_MODULES = {
    "app.js", "chain-view.js", "configuration-state.js", "gallery-detail.js",
    "gallery-view.js", "icons.js", "list-editor.js", "model-editor.js",
    "model-presets.js", "overview-view.js", "prompt-presets.js", "provider-editor.js",
    "provider-view.js", "reference-library.js", "settings-view.js", "studio-settings.js",
    "studio.js", "tams-balance.js", "tams-template.js", "task-view.js", "ui-controls.js",
    "video-covers.js", "gallery-filters.js", "transfer.js",
}


def _sources() -> dict[str, str]:
    sources = web_module_sources()
    before = os.environ.get("KIRA_GALLERY_BULK_SOURCE_ROOT", "")
    if before:
        sources["gallery-view.js"] = (Path(before) / "gallery-view.js").read_text(encoding="utf-8")
    return sources


_SCENARIO = r"""
(async () => {
  const tick = async () => { for (let i = 0; i < 64; i++) await Promise.resolve(); };
  // 只模拟连接和传输；真实模块、点选、刷新、确认及原生 replaceChildren 原样执行。
  for (const node of nodes) delete node.isConnected;
  Object.defineProperty(FakeElement.prototype, 'isConnected', {configurable: true,
    get() { return [...roots.values()].includes(this) || this === document.body || this === document.documentElement || Boolean(this.parentNode?.isConnected); }, set() {}});
  const fire = async (node, type, extra = {}) => {
    if (!node) throw new Error('公开DOM控件不存在: ' + type);
    const event = {type, target: node, preventDefault() {}, ...extra};
    for (const callback of [...(node.events[type] || [])]) await callback(event);
    await tick();
  };
  const A = 'A %_ &', B = 'B 中文';
  const rows = [A, B].map(id => ({id, kind: 'image', format: 'png', model: '历史模型',
    bytes: 10, favorite: input.action === 'unfavorite'}));
  const calls = [], posts = [], gates = [];
  let confirms = 0;
  globalThis.confirm = () => { confirms += 1; return input.accept_delete !== false; };
  api = (path, options = {}) => {
    const query = Object.fromEntries(new URLSearchParams(path.split('?')[1] || ''));
    calls.push({path, query});
    if (path === '/gallery/bulk') {
      const body = JSON.parse(options.body);
      posts.push(body);
      return new Promise((resolve, reject) => gates.push({resolve, reject}));
    }
    if (path === '/gallery/filters') return Promise.resolve({ok: true, models: ['历史模型'], batches: []});
    if (path.startsWith('/gallery?')) {
      const onlyB = query.q === 'B' || Number(query.offset || 0) >= 60;
      return Promise.resolve({items: (onlyB ? rows.filter(row => row.id === B) : rows).map(row => ({...row})),
        total: query.q === 'B' ? 1 : 125});
    }
    if (path === '/metrics') return Promise.resolve({providers: []});
    if (path === '/status') return Promise.resolve({gallery: {total: 125}});
    throw new Error('非授权离线路径: ' + path);
  };
  state.view = 'gallery'; state.galleryQuery = 'seed'; state.galleryKind = '';
  state.gallerySort = 'new'; state.galleryTab = 'all'; state.galleryModel = '';
  state.galleryDateFrom = ''; state.galleryDateTo = ''; state.galleryBatch = '';
  state.gallery = []; state.galleryTotal = 0; state.galleryPage = 1;
  state.gallerySelect = true; state.galleryPicked = [];
  const view = root('view'); view.replaceChildren(); renderGallery(view); await tick();
  const holder = () => view.querySelector('#gallery-holder');
  const tile = id => [...holder().querySelectorAll('.tile')].find(node => node.dataset.image === id);
  const button = action => view.querySelector('[data-action="' + action + '"]');
  const pick = (id, entry = 'direct') => {
    const node = tile(id);
    if (!node) throw new Error('实际图库tile不存在: ' + id);
    if (entry === 'checkbox') return handleGalleryAction(node.querySelector('.tile-check'));
    if (entry === 'shot') return handleGalleryShot(node.querySelector('.shot'));
    applyGalleryPick(node, id); return true;
  };
  const inspect = () => ({picked: [...state.galleryPicked], page: state.galleryPage,
    query: state.galleryQuery, ids: state.gallery.map(row => row.id),
    checked: [...holder().querySelectorAll('.tile')].map(node => ({id: node.dataset.image,
      checked: Boolean(node.querySelector('.tile-check')?.checked), picked: node.classList.contains('picked')})),
    label: view.querySelector('#gallery-picked')?.textContent || '',
    mode: state.gallerySelect});
  if (input.operation === 'copy') return {label: button('gallery-apply').textContent,
    help: view.querySelector('.gallery-filter-help').textContent};
  if (input.operation === 'empty') {
    await bulkGallery(input.action); await tick(); return {posts, confirms, ...inspect()};
  }
  if (input.operation === 'incremental') {
    if (input.selected) pick(A);
    const initialGrid = holder().querySelector('.gallery-grid'), initialTile = tile(A);
    const beforeCalls = calls.length, beforeRows = state.gallery;
    const handled = pick(A, input.entry); await tick();
    return {handled, sameGrid: holder().querySelector('.gallery-grid') === initialGrid,
      sameTile: tile(A) === initialTile, sameRows: state.gallery === beforeRows,
      newRequests: calls.length - beforeCalls, ...inspect()};
  }
  pick(A);
  const pending = bulkGallery(input.action); await tick();
  if (input.operation === 'reject-delete') {
    await pending; return {posts, confirms, ...inspect()};
  }
  if (gates.length !== 1) throw new Error('未形成唯一实际批操作请求');
  const success = () => ({ok: true, updated: 1, deleted: 1, skipped: 0});
  if (input.operation === 'control') {
    if (input.reply === 'reject') gates[0].reject(new Error('离线明确失败'));
    else gates[0].resolve(input.reply === 'false' ? {ok: false, error: '服务端明确失败'} : success());
    await pending; await tick(); return {posts, confirms, ...inspect()};
  }
  if (input.operation === 'overlap') {
    pick(A); pick(B);
    const own = bulkGallery(input.action); await tick();
    if (gates.length !== 2) throw new Error('新选择没有形成自己的批请求');
    gates[0].resolve(success()); await pending; await tick();
    const afterOld = inspect();
    gates[1].resolve(success()); await own; await tick();
    return {posts, afterOld, final: inspect()};
  }
  const changeQuery = async () => {
    const search = view.querySelector('#gallery-search'); search.value = 'B';
    await fire(search, 'keydown', {key: 'Enter'});
  };
  const transition = input.transition;
  if (transition === 'new-query') { await changeQuery(); pick(B); }
  else if (transition === 'same-page') { pick(A); pick(B); }
  else if (transition === 'same-id') { pick(A); pick(A); }
  else if (transition === 'page') {
    const page = view.querySelector('[data-action="gallery-page"][data-page="2"]');
    if (!page) throw new Error('实际第二页控件不存在');
    handleGalleryAction(page); await tick(); pick(B);
  } else if (transition === 'reenter') {
    leaveGallery(); state.view = 'overview'; view.replaceChildren();
    state.view = 'gallery'; renderGallery(view); await tick();
    await changeQuery(); pick(B);
  } else if (transition === 'pick-all') { handleGalleryAction(button('gallery-pick-all')); }
  else if (transition === 'clear-reselect') { handleGalleryAction(button('bulk-clear')); pick(A); }
  else if (transition === 'mode-reselect') {
    handleGalleryAction(button('gallery-select')); handleGalleryAction(button('gallery-select')); pick(B);
  } else if (transition === 'sort-reselect') {
    const sort = view.querySelector('#gallery-sort'); sort.value = 'old'; await fire(sort, 'change');
    pick(A); pick(B);
  } else throw new Error('未声明的选择入口: ' + transition);
  await tick(); const before = inspect();
  gates[0].resolve(success()); await pending; await tick();
  return {posts, confirms, before, after: inspect()};
})()
"""


def _run(operation: str, **values: object) -> dict:
    return run_web_scenario("gallery-bulk", _SCENARIO, modules=_sources(), operation=operation, **values)


def _assert_checked(result: dict) -> None:
    picked = set(result["picked"])
    for tile in result["checked"]:
        assert tile["checked"] is (tile["id"] in picked)
        assert tile["picked"] is (tile["id"] in picked)
    assert result["label"] == f"已选 {len(picked)} 张"


@pytest.mark.parametrize("action", _ACTIONS)
@pytest.mark.parametrize("transition", _TRANSITIONS)
def test_old_bulk_success_keeps_new_selection_owner(action: str, transition: str) -> None:
    result = _run("transition", action=action, transition=transition)
    expected = ["A %_ &"] if transition in {"same-id", "clear-reselect"} else (
        ["A %_ &", "B 中文"] if transition in {"page", "pick-all"} else ["B 中文"]
    )
    assert result["before"]["picked"] == expected
    assert result["posts"] == [{"action": action, "ids": ["A %_ &"]}]
    assert result["after"]["picked"] == expected
    assert result["after"]["query"] == result["before"]["query"]
    assert result["after"]["page"] == result["before"]["page"]
    assert result["after"]["ids"] == result["before"]["ids"]
    _assert_checked(result["after"])


@pytest.mark.parametrize("action", _ACTIONS)
def test_new_selection_own_success_still_clears_after_old_success(action: str) -> None:
    result = _run("overlap", action=action)
    assert result["posts"] == [
        {"action": action, "ids": ["A %_ &"]},
        {"action": action, "ids": ["B 中文"]},
    ]
    assert result["afterOld"]["picked"] == ["B 中文"]
    _assert_checked(result["afterOld"])
    assert result["final"]["picked"] == []
    _assert_checked(result["final"])


@pytest.mark.parametrize("entry", ("direct", "checkbox", "shot"))
@pytest.mark.parametrize("selected", (False, True))
def test_incremental_pick_keeps_real_dom_and_request_count(entry: str, selected: bool) -> None:
    result = _run("incremental", entry=entry, selected=selected)
    assert result["handled"] is True
    assert result["sameGrid"] and result["sameTile"] and result["sameRows"]
    assert result["newRequests"] == 0
    assert result["picked"] == ([] if selected else ["A %_ &"])
    _assert_checked(result)


@pytest.mark.parametrize("action", _ACTIONS)
@pytest.mark.parametrize("reply", ("success", "false", "reject"))
def test_bulk_normal_success_and_explicit_failure_controls(action: str, reply: str) -> None:
    result = _run("control", action=action, reply=reply)
    assert result["posts"] == [{"action": action, "ids": ["A %_ &"]}]
    assert result["picked"] == ([] if reply == "success" else ["A %_ &"])
    _assert_checked(result)


def test_rejected_delete_never_sends_or_clears_selection() -> None:
    result = _run("reject-delete", action="delete", accept_delete=False)
    assert result["posts"] == []
    assert result["confirms"] == 1
    assert result["picked"] == ["A %_ &"]
    _assert_checked(result)


@pytest.mark.parametrize("action", _ACTIONS)
def test_empty_selection_never_sends_or_confirms(action: str) -> None:
    result = _run("empty", action=action)
    assert result["posts"] == []
    assert result["confirms"] == 0
    assert result["picked"] == []
    _assert_checked(result)


def test_date_batch_button_and_help_explicitly_query_whole_gallery() -> None:
    result = _run("copy")
    assert result["label"] == "筛选全库"
    assert "所有筛选条件都查全库" in result["help"]
    assert "日期和批次改好后点“筛选全库”" in result["help"]
    assert "包含起止日" in result["help"]


def test_all_current_24_modules_link_without_a_new_helper() -> None:
    result = run_web_scenario("syntax", modules=_sources())
    assert result["status"] == "linked"
    assert set(result["modules"]) == _ORIGINAL_MODULES
    assert set(result["modules"].values()) == {"linked"}
