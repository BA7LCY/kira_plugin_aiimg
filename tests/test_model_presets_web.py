"""离线验证真实 Web 模块；仅替换 DOM 与传输，不复制业务实现。

旧的「模型预设 / 默认指针」界面已删除；这里只保留仍被
tests/test_video_covers_web.py 借用的视频封面场景，以及模块链接守护。
"""
from __future__ import annotations

from pathlib import Path

import pytest

if __package__:
    from .web_module_driver import node_executable, run_web_scenario
else:
    from web_module_driver import node_executable, run_web_scenario

NODE = node_executable()
pytestmark = pytest.mark.skipif(NODE is None, reason="离线 WebUI 检查需要 Node.js")

SCENARIOS = r"""
(async () => {
  Object.assign(input, input.scenario_values || {});
  const requests = [], originalRender = render;
  function fakeEventTarget() {
    return {
      events: {}, registrations: [],
      addEventListener(type, callback, options) { (this.events[type] ||= []).push(callback); this.registrations.push({ type, options }); },
      removeEventListener(type, callback) { this.events[type] = (this.events[type] || []).filter(item => item !== callback); },
      emit(type) { for (const callback of [...(this.events[type] || [])]) callback({ type, target: this }); },
      listenerCount() { return Object.values(this.events).reduce((total, entries) => total + entries.length, 0); },
    };
  }
  function nativeCoverEnvironment(observer = true, timer = false) {
    const win = fakeEventTarget(), doc = fakeEventTarget(), instances = [], frames = new Map(), scheduled = [];
    let next = 0;
    Object.assign(win, { innerHeight: 800, innerWidth: 1000,
      setTimeout(callback, delay) { const id = ++next; frames.set(id, callback); scheduled.push({ kind: 'timer', delay }); return id; },
      clearTimeout(id) { frames.delete(id); },
    });
    if (!timer) Object.assign(win, {
      requestAnimationFrame(callback) { const id = ++next; frames.set(id, callback); scheduled.push({ kind: 'raf' }); return id; },
      cancelAnimationFrame(id) { frames.delete(id); },
    });
    Object.assign(doc, { hidden: false, documentElement: { clientHeight: 800, clientWidth: 1000 } });
    if (observer) win.IntersectionObserver = class {
      constructor(callback, options) { this.callback = callback; this.options = options; this.targets = new Set(); this.disconnectCalls = 0; instances.push(this); }
      observe(target) { this.targets.add(target); }
      disconnect() { this.disconnectCalls += 1; this.targets.clear(); }
      emit(target, visible) { this.callback([{ target, isIntersecting: visible }]); }
    };
    return { win, doc, instances, frames, scheduled,
      flush() { const pending = [...frames.values()]; frames.clear(); pending.forEach(callback => callback()); },
      pair() { const cover = new FakeElement('div'), video = new FakeElement('video'); cover.append(video); return { cover, video }; },
    };
  }
  switch (input.op) {
    case 'cover_lazy': {
      const env = nativeCoverEnvironment(), pair = env.pair(), url = '/authorized/gallery/file?id=fake';
      const manager = createVideoCoverManager({ window: env.win, document: env.doc }); manager.observe(pair.cover, pair.video, url);
      const duplicate = env.pair(); manager.observe(pair.cover, duplicate.video, '/ignored');
      manager.refresh(); const before = pair.video.getAttribute('src'); env.instances[0].emit(pair.cover, false);
      env.instances[0].emit(pair.cover, true); pair.video.currentTime = 3; pair.video.emit('loadedmetadata');
      const metadataTime = pair.video.currentTime; pair.video.emit('loadeddata');
      const ready = pair.cover.classList.contains('video-cover-ready'), source = pair.video.src;
      pair.video.paused = false; pair.video.currentTime = 1; pair.video.emit('play');
      const paused = pair.video.paused, time = pair.video.currentTime, stateBeforeDispose = pair.cover.dataset.videoCoverState;
      manager.dispose(); manager.dispose();
      return { before, source, ready, metadataTime, paused, time, stateBeforeDispose, playCalls: pair.video.playCalls, preload: pair.video.preload, muted: pair.video.muted, defaultMuted: pair.video.defaultMuted, inline: pair.video.playsInline, controls: pair.video.controls, autoplay: pair.video.autoplay, controlsAttr: pair.video.getAttribute('controls'), autoplayAttr: pair.video.getAttribute('autoplay'), after: pair.video.getAttribute('src'), duplicate: duplicate.video.srcAssignments, options: env.instances[0].options, disconnects: env.instances[0].disconnectCalls, listeners: env.win.listenerCount() + env.doc.listenerCount() };
    }
    case 'cover_release': {
      const env = nativeCoverEnvironment(), pair = env.pair(), manager = createVideoCoverManager({ window: env.win, document: env.doc });
      manager.observe(pair.cover, pair.video, '/local'); const observer = env.instances[0]; observer.emit(pair.cover, true);
      const lateReady = pair.video.events.loadeddata[0], lateError = pair.video.events.error[0]; observer.emit(pair.cover, false); lateReady();
      const released = pair.video.getAttribute('src') === null, staleReady = pair.cover.classList.contains('video-cover-ready');
      observer.emit(pair.cover, true); lateError(); const staleError = pair.cover.classList.contains('video-cover-failed');
      pair.cover.isConnected = false; manager.refresh(); const detached = pair.video.getAttribute('src') === null;
      const loads = pair.video.loadCalls; manager.dispose(); observer.emit(pair.cover, true); lateReady();
      return { released, staleReady, staleError, detached, after: pair.video.getAttribute('src'), sameLoads: pair.video.loadCalls === loads, disconnects: observer.disconnectCalls, mediaListeners: Object.values(pair.video.events).reduce((n, list) => n + list.length, 0), listeners: env.win.listenerCount() + env.doc.listenerCount() };
    }
    case 'cover_visibility': {
      const env = nativeCoverEnvironment(), pair = env.pair(), manager = createVideoCoverManager({ window: env.win, document: env.doc });
      manager.observe(pair.cover, pair.video, '/local'); const observer = env.instances[0]; observer.emit(pair.cover, true);
      env.doc.hidden = true; env.doc.emit('visibilitychange'); const hidden = pair.video.getAttribute('src');
      env.doc.hidden = false; env.doc.emit('visibilitychange'); const visible = pair.video.src;
      env.win.emit('pagehide'); manager.dispose(); observer.emit(pair.cover, true); manager.observe(...Object.values(env.pair()), '/ignored');
      return { hidden, visible, after: pair.video.getAttribute('src'), assignments: pair.video.srcAssignments, disconnects: observer.disconnectCalls, listeners: env.win.listenerCount() + env.doc.listenerCount(), playCalls: pair.video.playCalls };
    }
    case 'cover_failure': {
      const env = nativeCoverEnvironment(), pair = env.pair(), manager = createVideoCoverManager({ window: env.win, document: env.doc });
      manager.observe(pair.cover, pair.video, '/local'); const observer = env.instances[0]; observer.emit(pair.cover, true);
      const lateReady = pair.video.events.loadeddata[0]; pair.video.emit('error'); observer.emit(pair.cover, false); observer.emit(pair.cover, true);
      env.doc.hidden = true; env.doc.emit('visibilitychange'); env.doc.hidden = false; env.doc.emit('visibilitychange'); lateReady();
      const state = pair.cover.dataset.videoCoverState, failed = pair.cover.classList.contains('video-cover-failed'), ready = pair.cover.classList.contains('video-cover-ready'); manager.dispose();
      return { state, failed, ready, after: pair.video.getAttribute('src'), assignments: pair.video.srcAssignments, playCalls: pair.video.playCalls };
    }
    case 'cover_fallback': {
      const env = nativeCoverEnvironment(false, Boolean(input.timer)), manager = createVideoCoverManager({ window: env.win, document: env.doc }), pairs = [];
      for (let i = 0; i < 28; i += 1) { const pair = env.pair(); pair.cover.rect = { width: 100, height: 20, top: i < 24 ? i : 2000, bottom: i < 24 ? i + 20 : 2020, left: 0, right: 100 }; if (i === 27) pair.cover.isConnected = false; pairs.push(pair); manager.observe(pair.cover, pair.video, '/local/' + i); }
      const before = pairs.every(pair => pair.video.getAttribute('src') === null), pending = env.frames.size; env.flush();
      const initial = pairs.filter(pair => pair.video.getAttribute('src') !== null).map(pair => pairs.indexOf(pair));
      for (let i = 0; i < 12; i += 1) pairs[i].cover.rect = { width: 100, height: 20, top: -500, bottom: -480, left: 0, right: 100 };
      env.win.emit('scroll'); env.win.emit('resize'); const coalesced = env.frames.size; env.flush();
      const next = pairs.filter(pair => pair.video.getAttribute('src') !== null).map(pair => pairs.indexOf(pair)); manager.refresh(); manager.dispose(); env.flush();
      return { before, pending, coalesced, initial, next, allReleased: pairs.every(pair => pair.video.getAttribute('src') === null), pendingAfterDispose: env.frames.size, playCalls: pairs.reduce((n, pair) => n + pair.video.playCalls, 0), listeners: env.win.listenerCount() + env.doc.listenerCount(), scheduled: env.scheduled, scrollOptions: env.win.registrations.find(item => item.type === 'scroll')?.options };
    }
    case 'gallery_cover': {
      const env = nativeCoverEnvironment(); Object.assign(window, env.win); Object.assign(document, env.doc); state.view = 'gallery'; state.status = { gallery: { encoding_version: 'native-test' } };
      const holder = el('div', { id: 'gallery-holder' }); root('view').replaceChildren(holder);
      const item = { id: input.id || 'v1', kind: 'video', format: 'mp4', filename: 'fake.mp4', size: '480x832', video_url: 'https://upstream.invalid/signed?token=do-not-use' };
      const detailFilename = 'details-only.mp4';
      api = async path => {
        const prefix = '/gallery/item/';
        if (path.startsWith(prefix)) {
          requests.push({ path, detail: decodeURIComponent(path.slice(prefix.length)) });
          return { ok: true, item: { ...item, filename: detailFilename } };
        }
        requests.push({ path });
        if (!path.startsWith('/gallery?')) throw new Error('Unexpected fake request: ' + path);
        return { items: [item], total: 1 };
      };
      await loadGallery(); const cover = holder.querySelector('.video-cover'), video = cover.querySelector('video');
      const lazy = video.getAttribute('src'); env.instances[0].emit(cover, true); video.emit('loadeddata');
      const ready = cover.classList.contains('video-cover-ready'), url = video.src, badge = Boolean(cover.querySelector('.video-cover-badge')), gridControls = video.controls;
      onViewClick({ target: cover }); const modalVideo = root('modal').querySelector('video');
      await Promise.resolve();
      const detailLoaded = root('modal').querySelector('#image-facts').textContent.includes(detailFilename);
      const modal = modalVideo?.src || null, modalPreload = modalVideo?.preload || null, modalControls = modalVideo?.getAttribute('controls');
      state.view = 'providers'; originalRender(); env.instances[0].emit(cover, true);
      return { lazy, ready, url, modal, modalPreload, modalControls, badge, gridControls, gridAutoplay: video.autoplay, gridPlayCalls: video.playCalls, after: video.getAttribute('src'), disposed: state.galleryCovers === null, disconnects: env.instances[0].disconnectCalls, requests, detailLoaded, originalSourceUnused: !video.srcAssignments.some(source => source.includes('upstream.invalid')) };
    }
    case 'gallery_stale': {
      const env = nativeCoverEnvironment(); Object.assign(window, env.win); Object.assign(document, env.doc); state.view = 'gallery';
      const holder = el('div', { id: 'gallery-holder' }); root('view').replaceChildren(holder); let resolve, reject;
      api = path => { requests.push({ path }); return new Promise((yes, no) => { resolve = yes; reject = no; }); };
      const pending = loadGallery();
      if (input.holder) root('view').replaceChildren(el('div', { id: 'gallery-holder' }));
      else { state.view = 'providers'; originalRender(); }
      if (input.reject) reject(new Error('fake stale failure')); else resolve({ items: [{ id: 'v1', kind: 'video' }], total: 1 }); await pending;
      return { covers: state.galleryCovers === null, observers: env.instances.length, videos: root('view').querySelectorAll('video').length, errorExposed: root('view').textContent.includes('fake stale failure'), requests };
    }
    default: throw new Error('Unknown offline scenario: ' + input.op);
  }
})()
"""


def _run(tmp_path: Path, operation: str, **extra: object) -> dict | list:
    """沿用场景入口，交给共享加载器递归执行真实相对模块。"""
    return run_web_scenario(operation, SCENARIOS, scenario_values=extra)


def test_real_modules_parse_and_link(tmp_path: Path) -> None:
    result = _run(tmp_path, "syntax")
    assert result["status"] == result["helper"] == result["covers"] == "linked"
    expected = {"app.js", "configuration-state.js", "ui-controls.js", "provider-view.js",
                "provider-editor.js", "model-editor.js", "chain-view.js", "task-view.js",
                "gallery-view.js", "gallery-detail.js", "reference-library.js",
                "settings-view.js", "studio-settings.js", "list-editor.js", "prompt-presets.js"}
    assert expected.issubset(result["modules"])
    assert len(result["modules"]) >= 22 and set(result["modules"].values()) == {"linked"}
