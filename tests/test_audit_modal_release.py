"""共享模态关闭与替换的媒体释放回归；真 ESM/合成 DOM，不代替真实浏览器。"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from web_module_driver import run_native_web_scenario, run_web_scenario, web_module_sources


_APP_SCENARIO = r"""
(async () => {
  // 只补齐 DOM 连接状态和事件分发；实际入口、组件、关闭与代际逻辑均来自原模块。
  for (const node of nodes) delete node.isConnected;
  Object.defineProperty(FakeElement.prototype, 'isConnected', {
    configurable: true,
    get() { return [...roots.values()].includes(this) || this === document.body || this === document.documentElement || Boolean(this.parentNode?.isConnected); },
    set() {},
  });
  const modal = root('modal');
  const fire = async (owner, type, target = owner, extra = {}) => {
    const event = {type, target, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; }, ...extra};
    await Promise.all((owner.events[type] || []).map(callback => callback(event)));
    return event.defaultPrevented;
  };
  const tick = async () => { for (let i = 0; i < 12; i++) await Promise.resolve(); };
  const fullImages = [];
  globalThis.Image = class extends FakeElement {
    constructor() { super('img'); fullImages.push(this); }
  };
  api = async () => ({ok: true, item: {id: 'a', model: '当前详情'}});
  state.gallery = [{id: 'a', kind: input.kind || 'video', format: input.gif ? 'gif' : 'png'},
    {id: 'b', kind: 'video', format: 'mp4'}];
  bind();
  const dismiss = async (entry) => {
    if (entry === 'x') return fire(modal, 'click', modal.querySelector('[data-action="modal-close"]'));
    if (entry === 'backdrop') return fire(modal, 'click');
    if (entry === 'esc') return fire(document, 'keydown', modal, {key: 'Escape'});
    if (entry === 'external') return ui.closeModal();
    if (entry === 'view') return fire(root('view'), 'click', el('button', {'data-action': 'modal-close'}));
    if (entry === 'detail') return closeImageModal();
    throw new Error('未知关闭入口：' + entry);
  };
  const inspect = node => ({src: node.getAttribute('src'), connected: node.isConnected,
    paused: node.paused, time: node.currentTime, pauseCalls: node.pauseCalls, loadCalls: node.loadCalls,
    playCalls: node.playCalls, handlersCleared: node.onload === null && node.onerror === null});
  const traceMedia = node => {
    const trace = [];
    for (const [name, label] of [['pause', 'pause'], ['load', 'load'], ['remove', 'detach']]) {
      const original = node[name]; node[name] = function(...args) { trace.push(label); return original.apply(this, args); };
    }
    const remove = node.removeAttribute;
    node.removeAttribute = function(name) { if (name === 'src') trace.push('src'); return remove.call(this, name); };
    node.onload = () => {}; node.onerror = () => {};
    return trace;
  };
  const replace = async replacement => {
    if (replacement === 'image') { openImage(input.same ? 'a' : 'b'); return; }
    if (replacement === 'unsaved') return askUnsaved();
    if (replacement === 'preset') { state.config = {section_draw: {presets: []}}; openPresetEditor('section_draw', 'presets'); return; }
    if (replacement === 'shared') {
      const next = el('div', {class: 'new-modal'}, '替换内容');
      if (typeof ui.replaceModalContents === 'function') ui.replaceModalContents(next);
      else modal.replaceChildren(next);
      return;
    }
    if (replacement === 'list') { openListEditor({title: '离线列表', items: ['甲'], onConfirm: () => {}}); return; }
    if (replacement === 'import') { openListImport({onImport: () => {}, onCancel: () => {}}); return; }
    if (replacement === 'reference') { state.refFiles = []; openReferenceManager(); return; }
    if (replacement === 'models') {
      // 1.0 起没有连接级 model：模型行才是模型；「获取模型名」走服务商页的模型目录按钮。
      const provider = {id: 'p', models: [{model: '原模型', name: '', params: ''}], template_key: 'openai_images', api_keys: ['offline-fixture']};
      applyConfig({config: {providers: [provider], chains: {}}, templates: [{key: 'openai_images', fetch_models: true}]});
      state.view = 'providers'; state.selected = 'p'; state.providerTab = 'connections';
      api = async () => ({models: ['模型甲', '模型乙']});
      render();
      const fetchButton = root('view').querySelector('[data-action="model-row-fetch"]');
      await fire(root('view'), 'click', fetchButton);
      await tick();
      return;
    }
    throw new Error('未知替换入口：' + replacement);
  };
  if (input.op === 'close') {
    openImage('a'); await tick();
    const media = modal.querySelector('.modal-canvas img, .modal-canvas video');
    const trace = traceMedia(media);
    if (input.playing) { media.paused = false; media.currentTime = 2; }
    const before = {src: media.getAttribute('src'), connected: media.isConnected, controls: media.getAttribute('controls'),
      paused: media.paused, time: media.currentTime, preload: media.preload, playCalls: media.playCalls};
    const requestBefore = state.modelRequestId;
    const prevented = await dismiss(input.entry);
    const after = inspect(media), traceAfter = [...trace], requestFirst = state.modelRequestId;
    await dismiss(input.entry === 'x' ? 'external' : input.entry);
    return {before, after, traceAfter, traceAgain: trace, hidden: modal.classList.contains('hidden'),
      children: modal.children.length, requestBefore, requestFirst, requestAfter: state.modelRequestId, prevented};
  }
  if (input.op === 'replace') {
    openImage('a'); await tick();
    const media = modal.querySelector('.modal-canvas img, .modal-canvas video'), trace = traceMedia(media);
    media.paused = false;
    // 询问 Promise 必须保持未答复，不能为了读取快照直接 await 它。
    let pending = null;
    if (input.replacement === 'unsaved') pending = askUnsaved();
    else await replace(input.replacement);
    const after = inspect(media), visible = !modal.classList.contains('hidden');
    const current = modal.querySelector('#image-facts')?.dataset.image || '';
    const nextSource = modal.querySelector('.modal-canvas video')?.getAttribute('src') || '';
    const text = modal.textContent;
    let answer = null;
    if (pending) { ui.closeModal(); answer = await pending; }
    return {after, trace, visible, current, nextSource, text, answer};
  }
  if (input.op === 'late_preview') {
    state.gallery[0].kind = 'image'; state.gallery[0].format = input.gif ? 'gif' : 'png';
    openImage('a'); await tick();
    const media = modal.querySelector('.modal-canvas img'), full = fullImages[0];
    const late = input.event === 'load' ? full.onload : full.onerror;
    let pending = null;
    if (input.replacement === 'close') await dismiss(input.entry);
    else if (input.replacement === 'unsaved') pending = askUnsaved();
    else await replace(input.replacement);
    const assignments = media.srcAssignments.length, fullAssignments = full.srcAssignments.length;
    late(); await tick();
    const result = {after: inspect(media), assignments, afterAssignments: media.srcAssignments.length,
      fullAssignments, afterFullAssignments: full.srcAssignments.length,
      current: modal.querySelector('#image-facts')?.dataset.image || '', hidden: modal.classList.contains('hidden')};
    if (pending) { ui.closeModal(); result.answer = await pending; }
    return result;
  }
  if (input.op === 'old_delete') {
    let finishDelete, deleteCalls = 0;
    deleteImage = async () => { deleteCalls += 1; return await new Promise(resolve => { finishDelete = resolve; }); };
    openImage('a'); await tick();
    const deleting = handleImageModalAction(modal.querySelector('[data-action="image-delete"]'));
    await dismiss(input.entry); openImage(input.same ? 'a' : 'b'); await tick();
    const next = modal.querySelector('.modal-canvas video');
    next.readyState = 2;
    const before = inspect(next);
    finishDelete(true); await deleting;
    return {deleteCalls, before, after: inspect(next), hidden: modal.classList.contains('hidden'),
      current: modal.querySelector('#image-facts')?.dataset.image};
  }
  if (input.op === 'unsaved_choice') {
    let replies = 0, answer = null;
    const pending = askUnsaved().then(choice => { replies += 1; answer = choice; });
    if (input.choice === 'external') ui.closeModal();
    else if (input.choice === 'detail') closeImageModal();
    else if (input.choice === 'reference') { state.refFiles = []; openReferenceManager(); }
    else {
      const button = modal.querySelector('[data-unsaved="' + input.choice + '"]');
      button.dispatchEvent(new Event('click', {bubbles: true}));
    }
    await tick();
    const result = {replies, answer, hidden: modal.classList.contains('hidden'), reference: Boolean(modal.querySelector('.ref-grid'))};
    // 有界快照先记录未答复缺陷，再用统一关闭收尾，不让旧源 Promise 吊住驱动。
    ui.closeModal(); await pending; await tick(); return result;
  }
  if (input.op === 'navigation') {
    applyConfig({config: {providers: [{id: 'p', model: '原值'}], chains: {}}});
    state.view = 'providers'; state.config.providers[0].model = '草稿';
    location.hash = '#settings';
    const routing = route();
    const locked = navBusy, prompt = modal.querySelector('.unsaved-card') !== null;
    if (input.entry === 'x') modal.querySelector('[data-unsaved="stay"]').dispatchEvent(new Event('click', {bubbles: true}));
    else await dismiss(input.entry);
    await routing;
    const unlocked = !navBusy, firstView = state.view, draft = state.config.providers[0].model, hash = location.hash;
    location.hash = '#settings'; const second = route();
    const secondLocked = navBusy, secondPrompt = modal.querySelector('.unsaved-card') !== null;
    ui.closeModal(); await second;
    return {locked, prompt, unlocked, firstView, draft, hash, secondLocked, secondPrompt, finalUnlocked: !navBusy};
  }
  if (input.op === 'models') {
    const provider = {id: 'p', models: [{model: '原模型', name: '', params: ''}], template_key: 'openai_images', api_keys: ['offline-fixture'], base_url: 'https://offline.invalid'};
    applyConfig({config: {providers: [provider], chains: {}}, templates: [{key: 'openai_images', fetch_models: true}]});
    state.view = 'providers'; state.selected = 'p'; state.providerTab = 'connections';
    let finishFetch, calls = 0;
    api = () => { calls += 1; return new Promise(resolve => { finishFetch = resolve; }); };
    render();
    const fetchButton = root('view').querySelector('[data-action="model-row-fetch"]');
    await fire(root('view'), 'click', fetchButton);
    await tick();
    if (input.close) ui.closeModal();
    finishFetch({models: ['模型甲', '模型乙']}); await tick();
    const picker = modal.querySelector('.modal-shell.narrow');
    const listed = picker ? picker.querySelectorAll('.model-pick-row .name').map(node => node.textContent) : [];
    let added = false;
    if (picker) {
      const box = picker.querySelector('[data-model-name="模型乙"]');
      box.checked = true;
      await fire(box, 'change', box);
      const buttons = picker.querySelectorAll('.modal-actions button');
      await fire(buttons[1], 'click', buttons[1]);
      added = providerModels(provider).some(row => row.model === '模型乙');
    }
    return {calls, picker: Boolean(picker), listed, added,
      models: providerModels(provider).map(row => row.model),
      hidden: modal.classList.contains('hidden'), text: modal.textContent};
  }
  if (input.op === 'list_positive') {
    let confirms = 0, lines = ['甲'];
    openListEditor({title: '离线列表', items: lines, onConfirm: next => { confirms += 1; lines = next; }});
    const add = modal.querySelector('.compose-input'); add.value = '乙';
    await fire(add, 'input'); await fire(add, 'keydown', add, {key: 'Enter'});
    await fire(modal.querySelector('[data-action="list-import"]'), 'click');
    const area = modal.querySelector('.paste-area'); area.value = '甲\n丙\n丙';
    await fire(area, 'input');
    await fire(modal.querySelector('[data-action="list-import-save"]'), 'click');
    const rows = modal.querySelectorAll('.entry-text').map(node => node.textContent);
    if (input.cancel) ui.closeModal();
    else await fire(modal.querySelector('[data-action="list-save"]'), 'click');
    return {confirms, lines, rows, hidden: modal.classList.contains('hidden')};
  }
  if (input.op === 'prompt_positive') {
    applyConfig({config: {providers: [], chains: {}, section_draw: {presets: '原:cat'}}});
    state.view = 'settings';
    openPresetEditor('section_draw', 'presets');
    modal.querySelector('.preset-name').value = '当前'; modal.querySelector('.preset-prompt').value = 'new prompt';
    await fire(modal.querySelector('[data-action="presets-add-row"]'), 'click');
    const rows = modal.querySelectorAll('.preset-edit-row');
    rows[1].querySelector('.preset-name').value = '新增'; rows[1].querySelector('.preset-prompt').value = 'second prompt';
    if (input.cancel) ui.closeModal();
    else await fire(modal.querySelector('[data-action="presets-save"]'), 'click');
    return {presets: state.config.section_draw.presets, hidden: modal.classList.contains('hidden')};
  }
  if (input.op === 'configuration_positive') {
    applyConfig({config: {providers: [{id: 'p', models: [{model: '原模型'}]}], chains: {}, section_draw: {prompt: '原设置'}},
      sections: {section_draw: {}}, revision: 'r1'});
    state.view = 'providers'; state.providerTab = 'connections'; state.config.providers[0].models[0].model = '当前模型';
    state.config.section_draw.prompt = '其他页草稿';
    const calls = [];
    api = async (path, options) => {
      if (path !== '/config' || options.method !== 'PUT') throw new Error('未预期保存请求');
      const body = JSON.parse(options.body); calls.push(body);
      if (input.failed) throw new Error('离线保存失败');
      return {config: {...structuredClone(state.original), providers: structuredClone(body.config.providers)}, revision: 'r2'};
    };
    const saved = await save();
    return {saved, calls, saving: state.saving, providerDirty: dirty('providers'), settingsDirty: dirty('settings'),
      model: state.config.providers[0].models[0].model, draft: state.config.section_draw.prompt, revision: state.revision};
  }
  if (input.op === 'reference_positive') {
    const original = {name: 'fixture.png', person: '原人物', user_id: '', allowed_senders: [], size: 1, exists: true};
    state.refFiles = [original]; const calls = []; let finishSave;
    api = async (path, options) => {
      if (path.startsWith('/files/raw?')) return {data_url: 'data:image/png;base64,AA=='};
      if (path !== '/files/person' || options.method !== 'POST') throw new Error('未预期人物库请求');
      calls.push(JSON.parse(options.body)); return await new Promise(resolve => { finishSave = resolve; });
    };
    openReferenceManager(); const card = modal.firstElementChild; openReferenceManager();
    const sameCard = card === modal.firstElementChild, tile = modal.querySelector('.ref-tile');
    const person = tile.querySelector('[data-ref-field="person"]'), owner = tile.querySelector('[data-ref-field="user_id"]');
    const allowed = tile.querySelector('[data-ref-field="allowed_senders"]');
    person.value = '当前人物'; owner.value = 'offline-owner'; allowed.value = '离线甲,离线乙\n离线甲';
    await fire(person, 'input'); const staged = state.refDrafts.get('fixture.png');
    const saving = saveReferencePerson('fixture.png', tile); await saveReferencePerson('fixture.png', tile);
    const locked = state.refSaving.has('fixture.png');
    if (input.during) { person.value = '后续草稿'; await fire(person, 'input'); }
    finishSave(input.failed ? {ok: false, error: '离线资料保存失败'}
      : {ok: true, files: [{...original, person: '当前人物', user_id: 'offline-owner', allowed_senders: ['离线甲', '离线乙']}]});
    await saving;
    const current = modal.querySelector('[data-ref-field="person"]');
    return {sameCard, calls, staged, locked, unlocked: !state.refSaving.has('fixture.png'),
      draft: state.refDrafts.get('fixture.png') || null, person: current.value,
      enabled: !modal.querySelector('[data-action="refs-save"]').disabled, visible: !modal.classList.contains('hidden')};
  }
  if (input.op === 'release_failure') {
    openImage('a'); await tick();
    const media = modal.querySelector('.modal-canvas video'), trace = traceMedia(media);
    const canvas = media.parentNode, healthy = el('video', {src: '/offline/healthy'}); canvas.append(healthy); healthy.paused = false;
    media[input.failure] = function() {
      trace.push(({pause: 'pause', removeAttribute: 'src', load: 'load', remove: 'detach'})[input.failure]);
      throw new Error('离线释放故障：' + input.failure);
    };
    ui.closeModal();
    return {trace, healthy: inspect(healthy), hidden: modal.classList.contains('hidden'), children: modal.children.length};
  }
  throw new Error('未知媒体关闭场景：' + input.op);
})()
"""


_NATIVE_SCENARIO = r"""
(async () => {
  const {createUiControls} = await import('./ui-controls.js');
  const {createGalleryDetail} = await import('./gallery-detail.js');
  const state = {gallery: [{id: 'a', kind: 'video'}]};
  const originalReplace = root('modal').replaceChildren;
  let detail;
  const ui = createUiControls({state, icon: () => document.createElement('span'),
    disposeModalMedia: modal => detail.disposeImageModalMedia(modal)});
  detail = createGalleryDetail({state, ui, BASE: '/offline', api: async () => ({ok: true, item: {id: 'a'}}),
    galleryVersion: () => 'test', galleryFileUrl: () => '/offline/file/a', galleryKindLabel: value => value,
    formatBytes: value => String(value), deleteImage: async () => false, favoriteImage: async () => {}});
  detail.openImage('a');
  const video = root('modal').querySelector('.modal-canvas video');
  video.paused = false;
  ui.closeModal(); ui.closeModal();
  const result = {src: video.getAttribute('src'), paused: video.paused, pauseCalls: video.pauseCalls,
    loadCalls: video.loadCalls, detached: video.parentNode === null, hidden: root('modal').classList.contains('hidden'),
    globalToast: Object.hasOwn(globalThis, 'toast'), nativeReplaceIntact: root('modal').replaceChildren === originalReplace
      && !Object.hasOwn(root('modal'), 'replaceChildren'), requestId: state.modelRequestId};
  detail.openImage('a'); const shell = root('modal').firstElementChild, requestBefore = state.modelRequestId;
  const next = root('modal').querySelector('.modal-canvas video');
  if (typeof detail.disposeImageModalMedia === 'function') detail.disposeImageModalMedia(root('modal'));
  result.pure = {sameShell: root('modal').firstElementChild === shell, visible: !root('modal').classList.contains('hidden'),
    requestSame: state.modelRequestId === requestBefore, cleared: next.getAttribute('src') === null, detached: next.parentNode === null};
  return result;
})()
"""


def _sources() -> dict[str, str]:
    """红态只覆盖指定 before 文件；其他真实模块保持当前同一图，不拼接函数。"""
    sources = web_module_sources()
    baseline = os.environ.get('KIRA_MODAL_RELEASE_SOURCE_ROOT')
    if baseline:
        root = Path(baseline)
        for name in ('app.js', 'ui-controls.js', 'gallery-detail.js', 'list-editor.js',
                     'model-editor.js', 'prompt-presets.js', 'reference-library.js'):
            sources[name] = (root / name).read_text(encoding='utf-8')
    return sources


def _run(op: str, **values) -> dict:
    return run_web_scenario('modal-release', _APP_SCENARIO, modules=_sources(), op=op, **values)


@pytest.mark.parametrize('entry', ['x', 'backdrop', 'esc', 'external', 'view', 'detail'])
@pytest.mark.parametrize('kind,playing', [('video', False), ('video', True), ('image', False)])
def test_all_close_entries_release_before_detach_and_are_idempotent(entry, kind, playing):
    result = _run('close', entry=entry, kind=kind, playing=playing)
    assert result['before']['src'] and result['before']['connected']
    if kind == 'video':
        assert result['before']['controls'] == 'controls'
        assert result['before']['preload'] == 'metadata'
        assert result['before']['paused'] is (not playing)
        assert result['before']['time'] == (2 if playing else 0)
    assert result['after']['src'] is None
    assert not result['after']['connected'] and result['after']['handlersCleared']
    assert result['after']['pauseCalls'] == result['after']['loadCalls'] == 1
    assert result['traceAfter'] == result['traceAgain'] == ['pause', 'src', 'load', 'detach']
    assert result['hidden'] and result['children'] == 0
    assert result['requestFirst'] == result['requestBefore'] + 1
    assert result['requestAfter'] >= result['requestFirst']
    assert result['before']['playCalls'] == result['after']['playCalls'] == 0
    if entry == 'esc':
        assert result['prevented']


@pytest.mark.parametrize('replacement', ['image', 'unsaved', 'preset', 'shared', 'list', 'import', 'reference', 'models'])
def test_replacement_releases_old_video_without_hiding_new_content(replacement):
    result = _run('replace', replacement=replacement)
    assert result['after']['src'] is None and not result['after']['connected']
    assert result['after']['paused'] and result['after']['handlersCleared']
    assert result['trace'] == ['pause', 'src', 'load', 'detach']
    assert result['visible']
    if replacement == 'image':
        assert result['current'] == 'b' and 'image_id=b' in result['nextSource']
    elif replacement == 'unsaved':
        assert '还没保存' in result['text'] and result['answer'] == 'stay'
    elif replacement == 'preset':
        assert '预设提示词' in result['text']
    elif replacement == 'shared':
        assert result['text'] == '替换内容'
    elif replacement == 'list':
        assert '离线列表' in result['text']
    elif replacement == 'import':
        assert '批量粘贴' in result['text']
    elif replacement == 'reference':
        assert '合影人物参考图' in result['text']
    else:
        assert '模型甲' in result['text'] and '模型乙' in result['text']


@pytest.mark.parametrize('replacement', ['close', 'image', 'unsaved', 'preset'])
@pytest.mark.parametrize('event,gif', [('load', False), ('error', True)])
def test_late_preview_cannot_restore_closed_or_replaced_media(replacement, event, gif):
    result = _run('late_preview', replacement=replacement, event=event, gif=gif, entry='x')
    assert result['after']['src'] is None and not result['after']['connected']
    assert result['afterAssignments'] == result['assignments']
    assert result['afterFullAssignments'] == result['fullAssignments']
    if replacement == 'image':
        assert result['current'] == 'b' and not result['hidden']
    if replacement == 'unsaved':
        assert result['answer'] == 'stay'


@pytest.mark.parametrize('entry', ['x', 'backdrop', 'esc', 'external'])
@pytest.mark.parametrize('same', [False, True])
def test_old_delete_completion_keeps_new_native_video_visible(entry, same):
    result = _run('old_delete', entry=entry, same=same)
    assert result['deleteCalls'] == 1 and not result['hidden']
    assert result['current'] == ('a' if same else 'b')
    assert result['after'] == result['before']
    assert result['after']['connected'] and result['after']['src']
    assert result['after']['paused'] and result['after']['time'] == 0
    assert result['after']['playCalls'] == 0


@pytest.mark.parametrize('choice', ['stay', 'discard', 'save', 'external', 'detail', 'reference'])
def test_unsaved_promise_replies_once_and_keeps_choice(choice):
    result = _run('unsaved_choice', choice=choice)
    assert result['replies'] == 1
    assert result['answer'] == ('stay' if choice in ('external', 'detail', 'reference') else choice)
    assert result['hidden'] is (choice != 'reference')
    assert result['reference'] is (choice == 'reference')


@pytest.mark.parametrize('entry', ['x', 'backdrop', 'esc', 'external'])
def test_unsaved_cancel_preserves_draft_and_unlocks_real_navigation(entry):
    result = _run('navigation', entry=entry)
    assert result['locked'] and result['prompt'] and result['unlocked']
    assert result['firstView'] == 'providers' and result['draft'] == '草稿' and result['hash'] == '#providers'
    assert result['secondLocked'] and result['secondPrompt'] and result['finalUnlocked']


@pytest.mark.parametrize('close', [False, True])
def test_model_picker_ignores_closed_late_result_and_adds_selected_row(close):
    result = _run('models', close=close)
    assert result['calls'] == 1
    if close:
        # 弹窗已关：迟到的模型列表只更新被丢弃的节点，不重新弹窗，也不改连接里的模型行。
        assert result['picker'] is False and result['listed'] == [] and result['added'] is False
        assert result['models'] == ['原模型'] and '模型甲' not in result['text']
    else:
        assert result['picker'] is True and result['listed'] == ['模型甲', '模型乙']
        assert result['added'] is True and result['models'] == ['原模型', '模型乙']
    assert result['hidden'] is True


def test_native_esm_pure_release_hook_does_not_call_close_recursively(tmp_path):
    source_root = tmp_path / 'source'
    source_root.mkdir()
    for name, source in _sources().items():
        target = source_root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding='utf-8')
    result = run_native_web_scenario(tmp_path, _NATIVE_SCENARIO, source_root=source_root)
    assert result == {'src': None, 'paused': True, 'pauseCalls': 1, 'loadCalls': 1,
                      'detached': True, 'hidden': True, 'globalToast': False, 'nativeReplaceIntact': True,
                      'requestId': 2, 'pure': {'sameShell': True, 'visible': True, 'requestSame': True,
                                             'cleared': True, 'detached': True}}


@pytest.mark.parametrize('cancel', [False, True])
def test_list_editor_import_confirm_and_cancel_preserve_real_draft(cancel):
    result = _run('list_positive', cancel=cancel)
    assert result['rows'] == ['甲', '乙', '丙']
    assert result['confirms'] == (0 if cancel else 1)
    assert result['lines'] == (['甲'] if cancel else ['甲', '乙', '丙'])
    assert result['hidden']


@pytest.mark.parametrize('cancel', [False, True])
def test_prompt_editor_real_save_and_cancel_preserve_configuration(cancel):
    result = _run('prompt_positive', cancel=cancel)
    assert result == {'presets': '原:cat' if cancel else '当前:new prompt\n新增:second prompt', 'hidden': True}


@pytest.mark.parametrize('failed', [False, True])
def test_real_configuration_save_preserves_other_scope_draft(failed):
    result = _run('configuration_positive', failed=failed)
    assert result['saved'] is (not failed) and not result['saving']
    assert len(result['calls']) == 1
    assert result['calls'][0] == {'revision': 'r1',
                                  'config': {'providers': [{'id': 'p', 'models': [{'model': '当前模型'}]}]},
                                  'allow_reload': False, 'provider_bindings': {'p': 'p'}}
    assert result['providerDirty'] is failed and result['settingsDirty']
    assert result['model'] == '当前模型' and result['draft'] == '其他页草稿'
    assert result['revision'] == ('r1' if failed else 'r2')


@pytest.mark.parametrize('failed', [False, True])
@pytest.mark.parametrize('during', [False, True])
def test_reference_save_once_and_keeps_new_or_failed_draft(failed, during):
    result = _run('reference_positive', failed=failed, during=during)
    assert result['sameCard'] and result['locked'] and result['unlocked'] and result['enabled'] and result['visible']
    assert result['calls'] == [{'name': 'fixture.png', 'person': '当前人物', 'user_id': 'offline-owner',
                               'allowed_senders': ['离线甲', '离线乙']}]
    assert result['staged'] == {'person': '当前人物', 'user_id': 'offline-owner', 'allowed_senders': '离线甲,离线乙\n离线甲'}
    if failed or during:
        assert result['draft']['person'] == ('后续草稿' if during else '当前人物')
    else:
        assert result['draft'] is None
    assert result['person'] == ('后续草稿' if during else '当前人物')


@pytest.mark.parametrize('failure', ['pause', 'removeAttribute', 'load', 'remove'])
def test_release_failure_does_not_skip_other_steps_or_other_nodes(failure):
    result = _run('release_failure', failure=failure)
    assert result['trace'] == ['pause', 'src', 'load', 'detach']
    assert result['healthy']['src'] is None and not result['healthy']['connected']
    assert result['healthy']['paused'] and result['healthy']['handlersCleared']
    assert result['healthy']['pauseCalls'] == result['healthy']['loadCalls'] == 1
    assert result['hidden'] and result['children'] == 0


def test_current_module_graph_links_as_real_esm():
    result = run_web_scenario('syntax', modules=_sources())
    assert result['status'] == 'linked'
    original_modules = {
        'app.js', 'chain-view.js', 'configuration-state.js', 'gallery-detail.js',
        'gallery-view.js', 'icons.js', 'list-editor.js', 'model-editor.js',
        'model-presets.js', 'overview-view.js', 'prompt-presets.js', 'provider-editor.js',
        'provider-view.js', 'reference-library.js', 'settings-view.js', 'studio-settings.js',
        'studio.js', 'tams-balance.js', 'tams-template.js', 'task-view.js', 'ui-controls.js',
        'video-covers.js',
    }
    assert len(result['modules']) == 24
    assert set(result['modules']) == original_modules | {'gallery-filters.js', 'transfer.js'}
    assert set(result['modules'].values()) == {'linked'}
