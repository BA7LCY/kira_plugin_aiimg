"""图库缩略图的原生模块回归；只模拟观察器、DOM 与同源传输。"""
from pathlib import Path

from web_module_driver import run_native_web_scenario


THUMBNAILS = r"""
(async () => {
  const assert = (await import('node:assert/strict')).default;
  const {createGalleryView} = await import('./gallery-view.js');
  const tick = async () => { for (let i = 0; i < 64; i++) await Promise.resolve(); };
  for (const node of nodes) delete node.isConnected;
  Object.defineProperty(FakeElement.prototype, 'isConnected', {configurable: true,
    get() { return [...roots.values()].includes(this) || Boolean(this.parentNode?.isConnected); }, set() {}});
  const observers = [];
  if (input.mode !== 'fallback') globalThis.IntersectionObserver = class {
    constructor(callback) { this.callback = callback; this.watched = new Set(); observers.push(this); }
    observe(node) { this.watched.add(node); }
    unobserve(node) { this.watched.delete(node); }
    disconnect() { this.watched.clear(); }
    emit(entered, exited = []) {
      this.callback([...entered.map(target => ({target, isIntersecting: true})),
        ...exited.map(target => ({target, isIntersecting: false}))], this);
    }
  };
  const requests = [], urls = [], revoked = [], opened = [];
  let active = 0, peak = 0;
  URL.createObjectURL = blob => { const value = 'blob:local/' + blob.label; urls.push(value); return value; };
  URL.revokeObjectURL = url => revoked.push(url);
  const requestFile = (url, {signal}) => new Promise(resolve => {
    const params = new URL(url, 'http://127.0.0.1').searchParams;
    const request = {id: params.get('image_id'), version: params.get('v'), signal};
    const label = String(requests.length);
    let releaseBody;
    const body = new Promise(done => { releaseBody = done; });
    request.headers = () => resolve({ok: true, blob: () => body});
    request.finish = (ok = true) => {
      active--;
      if (ok) { request.headers(); releaseBody({label}); }
      else resolve({ok: false});
    };
    requests.push(request);
    peak = Math.max(peak, ++active);
  });
  const selectedId = '编号中 &%_';
  const rows = (offset, size) => Array.from({length: size}, (_, i) => ({
    id: i === 0 ? selectedId : 'id-' + (offset + i), kind: 'image', format: 'png',
  }));
  const state = {view: 'gallery', gallery: [], galleryPage: 1, galleryTotal: 0,
    galleryPicked: [], galleryTab: 'all', status: {gallery: {encoding_version: '旧&版'}}};
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) {
      if (value !== null && value !== undefined && value !== false) node.setAttribute(key, String(value));
    }
    node.append(...children.filter(child => child != null));
    return node;
  };
  const gallery = createGalleryView({state, BASE: '/mock', requestFile,
    api: async path => {
      if (path === '/gallery/filters') return {models: [], batches: []};
      assert.ok(path.startsWith('/gallery?'), path);
      const offset = Number(new URL(path, 'http://127.0.0.1').searchParams.get('offset'));
      return {items: rows(offset, offset ? 6 : 60), total: 66};
    },
    openImage: id => opened.push(id),
    ui: {el, iconNode: name => el('i', {}, name), $: selector => document.querySelector(selector)},
  });
  const view = root('view');
  gallery.renderGallery(view); await tick();
  const shots = () => view.querySelectorAll('.tile .shot');
  const first = shots();
  assert.equal(first.length, 60);
  if (input.mode === 'fallback') {
    assert.equal(requests.length, 4);
    requests[0].finish(false); await tick();
    assert.equal(first[0].alt, '图片读取失败');
    assert.equal(requests.length, 5);
    gallery.leaveGallery();
    assert.ok(requests.slice(1).every(request => request.signal.aborted));
    assert.equal(peak, 4);
    return {ok: true};
  }
  const before = observers[0];
  assert.equal(requests.length, 0);
  assert.equal(before.watched.size, 60);
  assert.ok(gallery.handleGalleryShot(first[0]));
  assert.deepEqual(opened, [selectedId]);
  before.emit(first.slice(0, 6));
  assert.equal(requests.length, 4);
  assert.equal(requests[0].id, selectedId);
  assert.equal(requests[0].version, '旧&版');
  requests[0].headers(); await tick();
  assert.equal(requests.length, 4, '仅返回响应头不腾出下载位');
  if (input.mode === 'visible') {
    before.emit([first[58]], first.slice(4, 6));
    requests[0].finish(); await tick();
    assert.deepEqual(requests.map(request => request.id), [selectedId, 'id-1', 'id-2', 'id-3', 'id-58']);
    assert.equal(first[0].src, 'blob:local/0');
    assert.equal(first[4].src, '');
    assert.equal(peak, 4);
    return {ok: true};
  }
  requests[0].finish(); await tick();
  assert.equal(requests.length, 5);
  const oldOutstanding = requests.slice(1);
  await gallery.loadGallery(2);
  const second = shots();
  assert.equal(second.length, 6);
  assert.notEqual(first[0], second[0]);
  assert.equal(revoked[0], 'blob:local/0');
  assert.ok(oldOutstanding.every(request => request.signal.aborted));
  assert.equal(before.watched.size, 0);
  before.emit([first[59]]);
  const after = observers[1];
  after.emit(second);
  assert.equal(requests.length, 5, '前一批取消未完成，不启动额外传输');
  oldOutstanding[0].finish(); await tick();
  assert.equal(requests.length, 6);
  assert.equal(requests[5].id, selectedId);
  assert.equal(second[0].src, '', '同 ID 的旧回包也不能写入新卡片');
  assert.deepEqual(urls, ['blob:local/0']);
  requests[5].finish(); await tick();
  assert.equal(second[0].src, 'blob:local/5');
  gallery.leaveGallery();
  assert.deepEqual(revoked, ['blob:local/0', 'blob:local/5']);
  assert.ok(requests[6].signal.aborted);
  assert.equal(peak, 4);
  return {ok: true};
})()
"""


def test_gallery_only_downloads_visible_thumbs_and_limits_full_body_concurrency(tmp_path: Path):
    assert run_native_web_scenario(tmp_path, THUMBNAILS, mode="visible")["ok"]


def test_gallery_page_change_cancels_and_ignores_late_thumbnail_results(tmp_path: Path):
    assert run_native_web_scenario(tmp_path, THUMBNAILS, mode="page")["ok"]


def test_gallery_without_intersection_observer_remains_bounded_and_shows_errors(tmp_path: Path):
    assert run_native_web_scenario(tmp_path, THUMBNAILS, mode="fallback")["ok"]
