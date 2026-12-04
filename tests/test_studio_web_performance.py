"""摄影棚前端定向回归：加载真实模块，替换浏览器和 HTTP，不读真实素材。"""
from pathlib import Path

from web_module_driver import run_native_web_scenario


SCENARIO = r"""
(async () => {
  const { renderStudio } = await import('./studio.js');
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) {
      if (value !== null && value !== undefined) node.setAttribute(key, value);
    }
    node.append(...children);
    return node;
  };
  const timers = new Map();
  let timerId = 0;
  window.setTimeout = (run, delay) => { timers.set(++timerId, {run, delay}); return timerId; };
  window.clearTimeout = id => timers.delete(id);
  const rows = Array.from({length: input.count}, (_, n) => ({
    id: 'm' + n, name: '素材 ' + n, prompt: 'base prompt',
    description: n === 122 ? '[猫].' : '', aliases: n === 169 ? ['Alias-0169'] : [],
    category: n % 2 ? 'action' : 'style', image: '', use_image: false,
  }));
  const requests = [];
  const page = renderStudio(root('view'), {
    el, icon: () => el('span'), toast() {}, confirm: () => true,
    api: async path => { requests.push(path); return {items: rows, total: rows.length}; },
  });
  for (let i = 0; i < 12; i++) await Promise.resolve();
  const cards = () => page.querySelectorAll('[data-item-id]');
  const ids = () => cards().map(card => card.getAttribute('data-item-id'));
  const button = text => page.querySelectorAll('button').find(node => node.textContent.trim() === text);
  const selectedCount = () => page.querySelector('.st-batch-count').textContent;
  const pick = node => {
    const checkbox = node.querySelector('input.st-pick'); checkbox.checked = !checkbox.checked; checkbox.emit('change');
  };
  if (input.mode === 'search') {
    const search = page.querySelector('.st-search-input');
    const initial = ids();
    const queue = value => { search.value = value; search.emit('input'); };
    const flush = () => { for (const [id, t] of timers) { timers.delete(id); t.run(); } };
    const lower = String.prototype.toLowerCase;
    let folds = 0;
    String.prototype.toLowerCase = function() {
      if (String(this).includes('\nbase prompt\n')) folds++;
      return lower.call(this);
    };
    queue('未执行的搜索');
    queue('  aLIAS-0169  ');
    const before = ids(), delays = [...timers.values()].map(t => t.delay);
    flush(); const alias = ids();
    page.querySelector('[data-tab="style"]').click(); const wrongCategory = ids();
    page.querySelector('[data-tab="action"]').click(); const rightCategory = ids();
    page.querySelector('[data-tab=""]').click();
    queue('[猫].'); flush(); const description = ids();
    queue('素材 122\nBASE PROMPT'); flush(); const joinedFields = ids();
    page.querySelector('.st-search-clear').click(); const cleared = ids();
    String.prototype.toLowerCase = lower;
    return {initial, before, delays, alias, wrongCategory, rightCategory, description, joinedFields, cleared, folds, requests};
  }
  const first = cards()[0], neighbor = cards()[1];
  let neighborToggles = 0;
  const toggle = neighbor.classList.toggle;
  neighbor.classList.toggle = function(...args) { neighborToggles++; return toggle.apply(this, args); };
  pick(first);
  const single = {ids: ids(), count: selectedCount(), selected: first.classList.contains('is-selected'),
    same: cards()[0] === first && cards()[1] === neighbor, neighborToggles};
  page.querySelector('[title="下一页"]').click();
  const secondPage = ids();
  button('全选本页').click(); const selectedTwo = selectedCount();
  button('取消本页').click(); const onlyFirst = selectedCount();
  page.querySelector('[title="上一页"]').click();
  const stillChecked = cards()[0].querySelector('input.st-pick').checked;
  page.querySelector('[data-tab="style"]').click();
  return {single, secondPage, selectedTwo, onlyFirst, stillChecked,
    hidden: page.querySelector('.st-batch-bar').hidden, selectedAfterFilter: selectedCount(), requests};
})()
"""


def test_studio_search_keeps_literal_matching_order_and_debounce(tmp_path: Path):
    result = run_native_web_scenario(tmp_path, SCENARIO, mode="search", count=3595)
    first_page = [f"m{index}" for index in range(60)]
    assert result["initial"] == result["before"] == result["cleared"] == first_page
    assert result["delays"] == [140]
    assert result["alias"] == result["rightCategory"] == ["m169"]
    assert result["wrongCategory"] == []
    assert result["description"] == result["joinedFields"] == ["m122"]
    assert result["folds"] == 0
    assert result["requests"] == ["/studio"]


def test_studio_single_selection_only_updates_one_card_and_stays_across_pages(tmp_path: Path):
    result = run_native_web_scenario(tmp_path, SCENARIO, mode="selection", count=125)
    assert result["single"] == {
        "ids": [f"m{index}" for index in range(60)],
        "count": "已选 1 条", "selected": True, "same": True, "neighborToggles": 0,
    }
    assert result["secondPage"] == [f"m{index}" for index in range(60, 120)]
    assert result["selectedTwo"] == "已选 61 条"
    assert result["onlyFirst"] == "已选 1 条"
    assert result["stillChecked"] is True
    assert result["hidden"] is True
    assert result["selectedAfterFilter"] == "已选 0 条"
    assert result["requests"] == ["/studio"]


UPDATE_SCENARIO = r"""
(async () => {
  const { renderStudio, refreshMountedStudio } = await import('./studio.js');
  FakeElement.prototype.setSelectionRange = function() {};
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) {
      if (value !== null && value !== undefined) node.setAttribute(key, value);
    }
    node.append(...children);
    if (tag === 'textarea') node.value = node.textContent;
    return node;
  };
  const fire = (node, type = 'click') => Promise.all((node.events[type] || []).map(call => call({target: node})));
  const tick = async () => { for (let i = 0; i < 20; i++) await Promise.resolve(); };
  const dataUrl = 'data:image/png;base64,bmV3';
  const oldUrl = 'data:image/png;base64,b2xk';
  const revoked = [];
  globalThis.URL.createObjectURL = file => {
    if (!(file instanceof Blob)) throw Error('预览没有收到文件');
    return 'blob:synthetic';
  };
  globalThis.URL.revokeObjectURL = url => revoked.push(url);
  const row = n => ({id: 'm' + n, name: '素材 ' + n, category: 'style', prompt: '词',
    description: '', aliases: [], image: n === 0 && input.mode === 'upload' ? 'm0.png' : '',
    use_image: false, created_at: 1, updated_at: 2});
  let items = Array.from({length: input.mode === 'last' ? 61 : 3}, (_, n) => row(n));
  const list = (item = undefined) => structuredClone({items, total: items.length, item});
  const host = root('view'), calls = [], notices = [], pendingReads = [];
  let reads = 0, thumbs = 0, releaseOld, releaseDelete, confirmations = 0;
  const api = async (path, options) => {
    const binary = options?.body instanceof Blob;
    const data = binary ? {body: await options.body.text(), headers: options.headers} :
      options?.body ? JSON.parse(options.body) : null;
    calls.push({path, data});
    if (path === '/studio') {
      if (++reads > 1 && (input.mode.startsWith('refresh') || reads <= 3 && input.mode.startsWith('delete'))) {
        return await new Promise((resolve, reject) => pendingReads.push({resolve, reject}));
      }
      return list();
    }
    if (path === '/studio/image?id=m0&thumb=1') {
      if (++thumbs === 1) return await new Promise(resolve => { releaseOld = resolve; });
      return {data_url: dataUrl};
    }
    if (path === '/studio/image?id=m0') return {data_url: oldUrl};
    if (path === '/studio/save') {
      const newRow = {...items[0], ...data.item};
      items = [newRow, ...items.slice(1)]; return list(newRow);
    }
    if (path === '/studio/image' || path.startsWith('/studio/image/upload?')) {
      const newRow = {...items[0], image: binary ? 'm0.png' : '', use_image: binary && path.endsWith('true')};
      items = [newRow, ...items.slice(1)]; return list(newRow);
    }
    if (path === '/studio/delete-many') return await new Promise((resolve, reject) => {
       releaseDelete = input.mode === 'delete-truncated' ? () => resolve({}) : reject;
     });
    if (path === '/studio/delete') {
      items = items.filter(item => item.id !== data.id); return list();
    }
    throw Error('意外请求：' + path);
  };
  const page = renderStudio(host, {el, icon: () => el('span'), api,
    toast: (text, tone) => notices.push({text,tone}), confirm: () => { confirmations++; return true; }});
  await tick();
  const button = (label, scope = page) => scope.querySelectorAll('button').find(node => node.textContent.trim() === label);
  const card = id => page.querySelector('[data-item-id="' + id + '"]');
  const thumb = () => card('m0').querySelector('.st-shot img');
  const dialog = () => page.querySelector('.st-modal');
  const edit = id => fire(button('编辑', card(id)));
  const name = () => dialog().querySelector('input[type="text"]');
  const select = id => { const node = card(id).querySelector('.st-pick'); node.checked = true; return fire(node, 'change'); };
  const preview = value => {
    const control = page.querySelector('.st-preview-switch input'); control.checked = value; return fire(control, 'change');
  };
  if (input.mode === 'upload') {
    const initiallyOff = thumbs === 0 && thumb() === null;
    await preview(true);
    const before = card('m0'), untouched = card('m1');
    await edit('m0'); await tick();
    const picker = dialog().querySelector('input[type="file"]');
    picker.files = [new Blob(['new'], {type: 'image/png'})]; await fire(picker, 'change');
    const toggle = dialog().querySelector('.st-switch input'); toggle.checked = false; await fire(toggle, 'change');
    await fire(button('保存', dialog())); await tick();
    const local = {changed: before !== card('m0'), untouched: untouched === card('m1'), src: thumb().src};
    releaseOld({data_url: oldUrl}); await tick();
    await preview(false); await preview(true); await tick();
    const afterOld = thumb().src;
    await edit('m0'); await tick();
    await fire(button('删掉图片', dialog()));
    await fire(button('保存', dialog())); await tick();
    return {initiallyOff, local, afterOld, calls, notices, reads, thumbs, revoked, gone: thumb() === null, same: !dialog()};
  }
  if (input.mode.startsWith('refresh')) {
    const original = card('m0'), neighbor = card('m1'), staleData = list();
    await edit('m0');
    const opened = dialog(); name().value = '留住的草稿'; await fire(name(), 'input');
    const first = refreshMountedStudio(host), second = refreshMountedStudio(host);
    await tick();
    if (input.mode === 'refresh-truncated') pendingReads[0].resolve({});
    else pendingReads[0].reject(Error('合成网络断开'));
    await first;
    const failed = {same: card('m0') === original && dialog() === opened,
      draft: name().value, count: page.querySelector('.st-count').textContent,
      retry: !button('再试一次').parentNode.classList.contains('hidden')};
    const retry = fire(button('再试一次'));
    await tick(); pendingReads[1].resolve(list()); await retry;
    const recovered = button('再试一次').parentNode.classList.contains('hidden') && dialog() === opened;
    const stale = refreshMountedStudio(host); await tick();
    await fire(button('保存', dialog()));
    pendingReads[2].resolve(staleData); await stale;
    return {merged: first === second, failed, recovered, currentName: card('m0').querySelector('.st-name').textContent,
      neighbor: card('m1') === neighbor, closed: dialog() === null, reads, calls, notices};
  }
  if (input.mode === 'last') {
    await select('m0');
    page.querySelector('[title="下一页"]').click();
    await fire(button('删除', card('m60')));
    return {currentPage: page.querySelector('.st-page-input').value,
      rows: page.querySelectorAll('[data-item-id]').length, selected: card('m0').querySelector('.st-pick').checked,
      confirmations, calls};
  }
  await select('m0');
  const itemCard = card('m0');
  await edit('m0'); const editor = dialog(); name().value = '未保存'; await fire(name(), 'input');
  await fire(button('删除', card('m1'))); await fire(button('删除选中'));
  const noLoss = dialog() === editor && name().value === '未保存' && confirmations === 0;
  await fire(button('取消', dialog()));
  const staleRead = refreshMountedStudio(host);
  await tick();
  const batch = fire(button('删除选中'));
  await tick();
  const busy = button('编辑', itemCard).disabled && button('新建素材').disabled && itemCard.querySelector('.st-pick').disabled;
  await fire(button('删除', card('m1'))); await fire(button('删除中…')); await edit('m0');
  const noEdit = !dialog();
  releaseDelete(Error('合成删除回执中断'));
  await tick();
  const olderOnly = pendingReads.length === 1;
  pendingReads[0].resolve(list()); await staleRead;
  await tick();
  pendingReads[1].reject(Error('合成刷新中断')); await batch;
  const retryShown = !button('再试一次').parentNode.classList.contains('hidden');
  await fire(button('再试一次'));
  const recovered = card('m0') === itemCard && itemCard.querySelector('.st-pick').checked && !button('编辑', itemCard).disabled;
  return {noLoss, busy, noEdit, olderOnly, retryShown, recovered, calls, confirmations, notices};
})()
"""


def test_studio_reuses_upload_snapshot_and_quarantines_late_thumbnail(tmp_path: Path):
    result = run_native_web_scenario(tmp_path, UPDATE_SCENARIO, mode="upload")
    assert result["initiallyOff"] and result["reads"] == 1
    assert result["thumbs"] == 2
    assert result["local"] == {"changed": True, "untouched": True, "src": result["afterOld"]}
    assert result["afterOld"] == "data:image/png;base64,bmV3"
    assert result["gone"] and result["same"] and result["revoked"] == ["blob:synthetic"]
    writes = [call for call in result["calls"] if call["data"] is not None]
    assert [call["path"] for call in writes] == [
        "/studio/save", "/studio/image/upload?id=m0&use_image=false", "/studio/save", "/studio/image",
    ]
    assert writes[1]["data"] == {"body": "new", "headers": {"Content-Type": "application/octet-stream"}}
    assert writes[3]["data"] == {"id": "m0", "data_url": "", "use_image": False}


def test_studio_failed_refresh_is_retryable_and_keeps_draft_and_recent_save(tmp_path: Path):
    result = run_native_web_scenario(tmp_path, UPDATE_SCENARIO, mode="refresh")
    assert result["merged"] and result["recovered"]
    assert result["failed"] == {"same": True, "draft": "留住的草稿", "count": "3 条素材 / 0 张带图", "retry": True}
    assert result["currentName"] == "留住的草稿"
    assert result["neighbor"] and result["closed"]
    assert result["reads"] == 4
    assert [n["tone"] for n in result["notices"] if "tone" in n] == ["error"]


def test_studio_delete_does_not_reenter_or_discard_editor(tmp_path: Path):
    result = run_native_web_scenario(tmp_path, UPDATE_SCENARIO, mode="delete")
    assert all(result[key] for key in ("noLoss", "busy", "noEdit", "olderOnly", "retryShown", "recovered"))
    assert result["confirmations"] == 2  # 取消未保存草稿、批量删除各一次。
    writes = [call for call in result["calls"] if call["data"] is not None]
    assert writes == [{"path": "/studio/delete-many", "data": {"ids": ["m0"]}}]
    assert [call["path"] for call in result["calls"]].count("/studio") == 4


def test_studio_truncated_success_response_does_not_clear_materials_or_repeat_delete(tmp_path: Path):
    for mode in ("refresh-truncated", "delete-truncated"):
        case = tmp_path / mode
        case.mkdir()
        result = run_native_web_scenario(case, UPDATE_SCENARIO, mode=mode)
        if mode == "refresh-truncated":
            assert result["failed"]["same"] and result["failed"]["retry"]
            assert result["failed"]["draft"] == "留住的草稿" and result["recovered"]
        else:
            writes = [call["path"] for call in result["calls"] if call["data"] is not None]
            assert writes == ["/studio/delete-many"]
            assert result["olderOnly"] and result["retryShown"] and result["recovered"]
        assert any("没收到完整的素材列表" in notice["text"] for notice in result["notices"])


def test_studio_delete_last_page_clamps_without_unselecting_other_rows(tmp_path: Path):
    result = run_native_web_scenario(tmp_path, UPDATE_SCENARIO, mode="last")
    assert result == {"currentPage": "1", "rows": 60, "selected": True, "confirmations": 1, "calls": [
        {"path": "/studio", "data": None}, {"path": "/studio/delete", "data": {"id": "m60"}},
    ]}
