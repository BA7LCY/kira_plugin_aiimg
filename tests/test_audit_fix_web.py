"""单轮清单 W01–W06 的离线执行回归；原生 ESM + 合成 DOM，不代表浏览器验收。"""
import os
from pathlib import Path

import pytest

from web_module_driver import run_native_web_scenario


SCENARIO = r"""
(async () => {
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) if (value !== null && value !== undefined) node.setAttribute(key, value);
    node.append(...children); if (tag === 'textarea') node.value = node.textContent; return node;
  };
  const $ = selector => {
    if (selector === '#modal') return root('modal');
    return root('view').querySelector(selector) || root('modal').querySelector(selector);
  };
  const notices = [], ui = { el, $, iconNode: () => el('span'), toast: (message, tone) => notices.push({message, tone}),
    closeModal: () => root('modal').classList.add('hidden'), toLines: value => Array.isArray(value) ? value : String(value || '').split('\n'),
    shortText: value => String(value) };
  const tick = async () => { for (let i = 0; i < 12; i++) await Promise.resolve(); };
  const fire = (node, type = 'click') => Promise.all((node.events[type] || []).map(callback => callback({target: node})));
  if (input.op === 'keys') {
    const { createListEditor } = await import('./list-editor.js');
    const provider = { id: 'p', api_keys: ['ma…sk'] }, state = { config: { providers: [provider] }, providerSavedIds: new WeakMap([[provider, 'p']]) };
    let chosen = provider, resolve, calls = 0;
    const editor = createListEditor({ state, ui, api: () => {calls++; return new Promise(yes => {resolve = yes;});},
      selectedProvider: () => chosen, fieldLabel: value => value, render() {}, updateTopbar() {} });
    const pending = editor.openListEditorFor('provider:api_keys', '密钥');
    if (input.phase === 'fetch') provider.api_keys = ['new-draft'];
    if (input.phase === 'switch') chosen = { id: 'other' };
    if (input.phase === 'back') { chosen = {id:'other'}; state.modelSelectionEpoch = 1; chosen = provider; state.modelSelectionEpoch = 2; }
    if (input.phase === 'close') state.modelRequestId = 1;
    if (input.phase === 'modal') root('modal').append(el('div', {}, '新窗口'));
    resolve({keys: ['old-service']}); await pending;
    const opened = !!root('modal').querySelector('[data-action="list-save"]');
    if (opened) {
      const add = root('modal').querySelector('.compose-input'); add.value = 'added';
      await fire(root('modal').querySelector('.compose-send'));
      if (input.phase === 'confirm') provider.api_keys = ['new-draft'];
      if (input.phase === 'replace') state.config.providers = [{ id: 'p', api_keys: ['new-draft'] }];
      if (input.phase === 'rename') provider.id = 'renamed';
      const saving = root('modal').querySelector('[data-action="list-save"]');
      if (input.phase === 'modalconfirm') root('modal').replaceChildren(el('div', {}, '新窗口'));
      await fire(saving);
    }
    return { opened, keys: state.config.providers[0].api_keys, calls, notices, hidden: root('modal').classList.contains('hidden') };
  }
  if (input.op === 'export') {
    const { createTaskView } = await import('./task-view.js');
    let downloads = 0, revoked = 0;
    URL.createObjectURL = () => 'blob:offline'; URL.revokeObjectURL = () => {revoked++;};
    window.setTimeout = callback => { callback(); return 0; };
    globalThis.fetch = async () => ({ok: true, status: 200, headers: {get: key => key === 'content-type' ? (input.fail ? 'application/json' : 'application/zip') : ''},
      json: async () => ({error: '离线失败'}), blob: async () => new Blob(['zip'])});
    const click = FakeElement.prototype.click; FakeElement.prototype.click = function() {if (this.tag === 'a') downloads++; return click.call(this);};
    const state = {}, button = el('button');
    const task = createTaskView({state, ui, toast: ui.toast, BASE: '/offline'});
    await task.exportRecords(button);
    return {globalToast: Object.hasOwn(globalThis, 'toast'), notices, downloads, revoked, exporting: state.exporting, disabled: button.disabled};
  }
  if (input.op === 'tasks') {
    const { createTaskView } = await import('./task-view.js');
    const holder = el('div', {id: 'task-holder'}); root('view').append(holder);
    const pending = [], state = {view: 'tasks', tasks: []};
    const task = createTaskView({state, ui, api: () => new Promise((resolve, reject) => pending.push({resolve,reject})), BASE: '/offline'});
    const first = task.loadTasks();
    if (input.phase === 'newer') {const second = task.loadTasks(); pending[1].resolve({tasks: []}); await second;}
    if (input.phase === 'holder') root('view').replaceChildren(el('div', {id: 'task-holder'}, '新视图'));
    if (input.phase === 'leave') state.view = 'providers';
    if (input.reject) pending[0].reject(new Error('旧请求失败')); else pending[0].resolve({tasks: []});
    await first;
    return {text: holder.textContent, current: $('#task-holder')?.textContent, notices, tasks: state.tasks};
  }
  if (input.op === 'preview' || input.op === 'delete') {
    const { createGalleryDetail } = await import('./gallery-detail.js');
    const images = [];
    globalThis.Image = class extends FakeElement {
      constructor() { super('img'); images.push(this); }
      get src() { return this.attrs.src ? new URL(this.attrs.src, 'https://offline.invalid').href : ''; }
      set src(value) { super.src = value; }
    };
    const state = { gallery: [{id:'a',format:input.gif === false ? 'png' : 'gif'}, {id:'b'}] };
    let resolve;
    const detail = createGalleryDetail({state, ui, BASE:'/offline', api: async () => ({item: {}}), galleryVersion: () => 1,
      galleryKindLabel: value => value, formatBytes: value => value, galleryFileUrl: id => '/offline/file/' + id,
      deleteImage: () => new Promise(yes => {resolve = yes;})});
    detail.openImage('a');
    if (input.op === 'preview') {
      const full = images[0];
      if (input.success) full.onload();
      else { full.onerror(); if (input.fallbackSuccess) full.onload(); else {if (full.onerror) full.onerror(); if (full.onerror) full.onerror();} }
      return {sources: full.srcAssignments, terminated: !full.onerror, picture: root('modal').querySelector('.modal-canvas img').getAttribute('src')};
    }
    const button = root('modal').querySelector('[data-action="image-delete"]');
    const deleting = detail.handleImageModalAction(button);
    if (input.reopen) { detail.closeImageModal(); detail.openImage(input.same ? 'a' : 'b'); }
    resolve(input.removed); await deleting;
    return { hidden: root('modal').classList.contains('hidden'), image: root('modal').querySelector('#image-facts')?.dataset.image };
  }
  if (input.op === 'save_image_flag') {
    FakeElement.prototype.setSelectionRange = function(start, end) { this.selectionStart = start; this.selectionEnd = end; };
    const { renderStudio } = await import('./studio.js');
    let item = {id:'saved', name:'素材', category:'unclassified', prompt:'offline prompt', description:'', aliases:[], image:'saved.png', use_image: !input.useImage};
    const requests = [];
    const page = renderStudio(root('view'), {el, icon: () => el('span'), toast: ui.toast, confirm: () => true,
      api: async (path, options) => {
        if (path === '/studio' || path.startsWith('/studio?')) return {items:[item], total:1};
        if (path.startsWith('/studio/image?')) return {data_url:'data:image/png;base64,b2ZmbGluZQ=='};
        const body = JSON.parse(options.body); requests.push({path,body});
        item = {...item, ...body.item}; return {item, items:[item],total:1};
      }});
    await tick();
    await fire(page.querySelectorAll('button').find(node => node.textContent.trim() === '编辑')); await tick();
    const toggle = page.querySelector('.st-switch input'); toggle.checked = input.useImage; await fire(toggle,'change');
    await fire(page.querySelectorAll('button').find(node => node.textContent.trim() === '保存'));
    return {requests, notices};
  }
  if (input.op === 'import') {
    const { renderStudio } = await import('./studio.js');
    const reply = (status, data) => ({ok: status >= 200 && status < 300, status,
      headers: {get: key => String(key).toLowerCase() === 'content-type' ? 'application/json' : ''},
      json: async () => data});
    const transferCalls = [];
    let uploaded = 0;
    globalThis.fetch = async (url, options = {}) => {
      const path = String(url), method = options.method || 'GET';
      if (path.endsWith('/transfers/uploads') && method === 'POST') {
        const body = JSON.parse(options.body); transferCalls.push({method, body});
        if (input.fail) return reply(400, {ok: false, error: '上传失败'});
        uploaded = 0;
        return reply(201, {ok: true, upload_id: 'u1', filename: body.filename,
          kind: input.zip ? 'archive' : 'json', size: body.size, offset: 0, completed: false, expires_at: 0});
      }
      if (path.endsWith('/transfers/uploads/u1') && method === 'PUT') {
        transferCalls.push({method, offset: options.headers['X-Upload-Offset']});
        uploaded = 1;
        return reply(200, {ok: true, upload_id: 'u1', filename: input.zip ? 'B.zip' : 'B.json',
          kind: input.zip ? 'archive' : 'json', size: 1, offset: uploaded, completed: true, expires_at: 0});
      }
      if (path.endsWith('/transfers/uploads/u1') && method === 'DELETE') {
        transferCalls.push({method});
        return reply(200, {ok: true, deleted: true});
      }
      throw new Error('unexpected fetch ' + method + ' ' + path);
    };
    const calls = [], pending = [];
    const page = renderStudio(root('view'), {el, icon: () => el('span'), toast: ui.toast, confirm: () => true,
      api: async (path, options) => {
        if (path === '/studio' || path.startsWith('/studio?')) return {items: [], total: 0};
        const body = JSON.parse(options.body); calls.push({path, body});
        if (input.inflight && !body.apply && calls.length === 1) return await new Promise(yes => pending.push(yes));
        return body.apply ? {items: [], imported: 1, images: 0} : {will_import: 1, names: ['A']};
      }});
    await tick();
    const button = text => page.querySelectorAll('button').find(node => node.textContent.trim() === text);
    await fire(button('导入'));
    const area = page.querySelector('.st-import-area'); area.value = 'A'; await fire(area, 'input');
    const previewButton = button('先预览'), applyButton = button('确认导入');
    const first = fire(previewButton); if (!input.inflight) await first;
    const file = page.querySelector('.st-import input[type="file"]');
    file.files = [{name: input.zip ? 'B.zip' : 'B.json', size: 1, lastModified: 1,
      type: input.zip ? 'application/zip' : 'application/json', slice: () => 'X'}];
    const reading = fire(file, 'change');
    if (input.inflight) { pending[0]({will_import: 1, names:['A']}); await first; }
    const disabled = applyButton.disabled;
    await fire(applyButton); await fire(previewButton);
    const before = calls.length;
    await reading;
    const afterReadDisabled = applyButton.disabled;
    if (!input.fail) { await fire(previewButton); await fire(applyButton); }
    return { disabled, afterReadDisabled, before, calls, notices, transferCalls };
  }
  if (input.op === 'import_race') {
    const { renderStudio } = await import('./studio.js');
    const reply = (status, data) => ({ ok: status >= 200 && status < 300, status,
      headers: { get: key => String(key).toLowerCase() === 'content-type' ? 'application/json' : '' },
      json: async () => data });
    const uploads = new Map();
    const pending = {};
    const aborted = [];
    const puts = [];
    globalThis.fetch = async (url, options = {}) => {
      const path = String(url), method = options.method || 'GET';
      if (path.endsWith('/transfers/uploads') && method === 'POST') {
        const body = JSON.parse(options.body);
        const id = 'u' + uploads.size;
        uploads.set(id, { name: body.filename, size: body.size });
        return reply(201, { ok: true, upload_id: id, filename: body.filename, kind: 'json',
          size: body.size, offset: 0, completed: false });
      }
      if (method === 'PUT') {
        const id = path.split('/').pop();
        puts.push(id);
        return await new Promise((resolve, reject) => {
          const onAbort = () => { aborted.push(id); const error = new Error('aborted'); error.name = 'AbortError'; reject(error); };
          if (options.signal) options.signal.addEventListener('abort', onAbort, { once: true });
          const info = uploads.get(id);
          pending[id] = () => resolve(reply(200, { ok: true, upload_id: id, filename: info.name,
            size: info.size, offset: info.size, completed: true }));
        });
      }
      if (method === 'DELETE') return reply(200, { ok: true, deleted: true });
      throw new Error('unexpected fetch ' + method + ' ' + path);
    };
    const calls = [];
    const page = renderStudio(root('view'), { el, icon: () => el('span'), toast: ui.toast, confirm: () => true,
      api: async (path, options) => {
        if (path === '/studio' || path.startsWith('/studio?')) return { items: [], total: 0 };
        const body = JSON.parse(options.body); calls.push({ path, body });
        return body.apply ? { items: [], imported: 1, images: 0 } : { will_import: 1, names: ['A'] };
      }});
    await tick();
    const button = text => page.querySelectorAll('button').find(node => node.textContent.trim() === text);
    await fire(button('导入'));
    const file = page.querySelector('.st-import input[type="file"]');
    const makeFile = name => ({ name, size: 1, lastModified: 1, type: 'application/json', slice: () => 'X' });
    const previewButton = button('先预览'), applyButton = button('确认导入');
    const note = () => page.querySelector('.st-import-source').textContent;
    file.files = [makeFile('A.json')];
    const readingA = fire(file, 'change');
    for (let i = 0; i < 100 && !pending.u0; i++) await tick();
    file.files = [makeFile('B.json')];
    const readingB = fire(file, 'change');
    for (let i = 0; i < 100 && !pending.u1; i++) await tick();
    const duringB = { disabled: previewButton.disabled, applyDisabled: applyButton.disabled,
      aborted: aborted.slice(), note: note(), puts: puts.slice() };
    pending.u1();
    await readingB; await readingA; await tick();
    const afterB = { disabled: previewButton.disabled, note: note() };
    await fire(previewButton); await tick();
    const previewed = { applyDisabled: applyButton.disabled, calls: calls.slice() };
    await fire(applyButton); await tick();
    return { duringB, afterB, previewed, calls, puts, aborted, uploads: [...uploads.keys()], notices };
  }
  throw new Error('Unknown offline scenario');
})()
"""


def _run(tmp_path: Path, op: str, **values):
    source_root = os.environ.get("KIRA_WEB_AUDIT_SOURCE_ROOT")
    return run_native_web_scenario(tmp_path, SCENARIO, source_root=Path(source_root) if source_root else None, op=op, **values)


@pytest.mark.parametrize('phase', ['fetch', 'switch', 'modal', 'back', 'close'])
def test_w01_late_key_fetch_does_not_open_for_changed_destination(tmp_path, phase):
    result = _run(tmp_path, 'keys', phase=phase)
    assert not result['opened']
    if phase == 'fetch':
        assert result['keys'] == ['new-draft']


@pytest.mark.parametrize('phase', ['confirm', 'replace', 'rename'])
def test_w01_key_confirm_does_not_overwrite_changed_draft(tmp_path, phase):
    result = _run(tmp_path, 'keys', phase=phase)
    assert result['opened']
    assert result['keys'] == (['ma…sk'] if phase == 'rename' else ['new-draft'])


def test_w01_old_key_editor_button_cannot_close_new_modal(tmp_path):
    result = _run(tmp_path, "keys", phase="modalconfirm")
    assert result["opened"] and not result["hidden"]
    assert result["keys"] == ["ma…sk"]


def test_w01_untouched_destination_accepts_explicit_key_edit(tmp_path):
    result = _run(tmp_path, 'keys', phase='normal')
    assert result['opened'] and result['calls'] == 1
    assert result['keys'] == ['old-service', 'added']


@pytest.mark.parametrize('fail', [False, True])
def test_w03_native_esm_export_uses_injected_toast_without_app_global(tmp_path, fail):
    result = _run(tmp_path, 'export', fail=fail)
    assert not result['globalToast']
    assert not result['disabled'] and not result['exporting']
    assert result['downloads'] == (0 if fail else 1)
    assert result['revoked'] == (0 if fail else 1)
    assert len(result['notices']) == 1
    assert result['notices'][0]['message'] == ('离线失败' if fail else '导出记录下载已开始')


@pytest.mark.parametrize('phase,reject', [('newer', True), ('holder', True), ('leave', True), ('holder', False), ('leave', False)])
def test_w04_stale_task_result_never_updates_old_holder(tmp_path, phase, reject):
    result = _run(tmp_path, 'tasks', phase=phase, reject=reject)
    assert result['text'] == ('还没有任务' if phase == 'newer' else '')
    assert '旧请求失败' not in (result['current'] or '')


@pytest.mark.parametrize('reject', [False, True])
def test_w04_current_task_result_remains_visible(tmp_path, reject):
    result = _run(tmp_path, 'tasks', phase='normal', reject=reject)
    assert result['text'] == ('旧请求失败' if reject else '还没有任务')


@pytest.mark.parametrize('gif', [False, True])
def test_w05_preview_failures_are_bounded_with_absolute_src(tmp_path, gif):
    result = _run(tmp_path, 'preview', gif=gif)
    assert len(result['sources']) == (2 if gif else 1)
    assert result['terminated']
    assert '/thumb?' in result['picture']


@pytest.mark.parametrize('fallback_success', [False, True])
def test_w05_successful_preview_uses_the_actual_loaded_source(tmp_path, fallback_success):
    result = _run(tmp_path, 'preview', success=not fallback_success, fallbackSuccess=fallback_success)
    assert '/preview?' in result['picture']
    assert ('format=webp' in result['picture']) is (not fallback_success)


@pytest.mark.parametrize('same', [False, True])
def test_w06_old_delete_does_not_close_reopened_modal(tmp_path, same):
    result = _run(tmp_path, 'delete', reopen=True, same=same, removed=True)
    assert not result['hidden'] and result['image'] == ('a' if same else 'b')


@pytest.mark.parametrize('removed', [True, False])
def test_w06_current_delete_only_closes_after_actual_removal(tmp_path, removed):
    assert _run(tmp_path, 'delete', reopen=False, removed=removed)['hidden'] is removed


@pytest.mark.parametrize('zip_file,inflight,fail', [(False,False,False), (True,False,False), (False,True,False), (True,True,False), (False,False,True), (True,False,True)])
def test_w02_new_file_invalidates_old_preview_before_reader_finishes(tmp_path, zip_file, inflight, fail):
    result = _run(tmp_path, 'import', zip=zip_file, inflight=inflight, fail=fail)
    assert result['disabled'] and result['afterReadDisabled']
    assert result['before'] == 1
    assert not any(call['body']['apply'] for call in result['calls'][:result['before']])
    if not fail:
        assert len(result['calls']) == 3 and result['calls'][-1]['body']['apply']
        body = result['calls'][-1]['body']
        assert body.get('upload_id') == 'u1'
        assert 'archive' not in body and 'text' not in body
        assert any(call.get('method') == 'PUT' for call in result['transferCalls'])
        assert any(call.get('method') == 'DELETE' for call in result['transferCalls'])

def test_import_reselect_during_upload_keeps_new_file(tmp_path):
    result = _run(tmp_path, 'import_race')
    assert result['duringB']['aborted'] == ['u0']
    assert result['duringB']['disabled'] is True and result['duringB']['applyDisabled'] is True
    assert 'B.json' in result['duringB']['note']
    assert result['puts'] == ['u0', 'u1']
    assert result['afterB']['disabled'] is False and 'B.json' in result['afterB']['note']
    assert result['previewed']['applyDisabled'] is False
    assert result['calls'][0]['body'] == {'upload_id': 'u1', 'apply': False, 'overwrite': False}
    assert result['calls'][-1]['body']['upload_id'] == 'u1'
    assert result['calls'][-1]['body']['apply'] is True


@pytest.mark.parametrize('use_image', [False, True])
def test_m04_web_save_keeps_explicit_image_flag_and_omits_untouched_image(tmp_path, use_image):
    result = _run(tmp_path, 'save_image_flag', useImage=use_image)
    assert len(result['requests']) == 1
    request = result['requests'][0]
    assert request['path'] == '/studio/save'
    assert request['body']['item']['use_image'] is use_image
    assert request['body']['item']['id'] == 'saved'
    assert 'image' not in request['body']['item']

