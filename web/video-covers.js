// 原生暂停首帧封面；只使用调用方构造的鉴权图库原文件地址。
export function createVideoCoverManager({ window: win = globalThis.window, document: doc = globalThis.document } = {}) {
  const entries = new Map();
  let observer = null;
  let disposed = false;
  let frame = null;
  const usesAnimationFrame = typeof win.requestAnimationFrame === "function";

  function unload(entry) {
    const hadSource = entry.active || entry.video.getAttribute("src") !== null;
    entry.active = false;
    entry.generation += 1;
    for (const [type, callback] of entry.listeners) entry.video.removeEventListener(type, callback);
    entry.listeners = [];
    if (hadSource) {
      // 媒体元素本身出问题时也要把地址摘掉，否则解码器会一直占着这份资源。
      try { entry.video.pause(); } catch { /* 暂停失败不影响摘地址，继续走后面的释放步骤。 */ }
      entry.video.removeAttribute("src");
      // 部分浏览器或媒体类型不支持 load()，释放只能尽力而为，失败了也不该打断页面。
      try { entry.video.load(); } catch { /* 释放尽力而为，失败时留待页面卸载回收。 */ }
    }
    entry.cover.classList.remove("video-cover-ready");
    entry.cover.dataset.videoCoverState = entry.failed ? "failed" : "waiting";
  }

  function attach(entry) {
    if (disposed || entry.active || entry.failed || doc.hidden) return;
    entry.active = true;
    const generation = ++entry.generation;
    const current = () => !disposed && entry.active && entry.generation === generation;
    const pause = () => {
      if (!current()) return;
      try {
        entry.video.pause();
        if (entry.video.currentTime > 0) entry.video.currentTime = 0;
      } catch { /* 原生元数据预览不要求真能播放或定位，暂停失败忽略即可。 */ }
    };
    const ready = () => {
      if (!current()) return;
      pause();
      entry.cover.classList.add("video-cover-ready");
      entry.cover.dataset.videoCoverState = "ready";
    };
    const failed = () => {
      if (!current()) return;
      entry.failed = true;
      unload(entry);
      entry.cover.classList.add("video-cover-failed");
    };
    entry.listeners = [["loadedmetadata", pause], ["loadeddata", ready], ["play", pause], ["error", failed]];
    for (const [type, callback] of entry.listeners) entry.video.addEventListener(type, callback);
    entry.cover.dataset.videoCoverState = "loading";
    try {
      entry.video.src = entry.url;
      entry.video.load();
      pause();
      if (entry.video.readyState >= 2) ready();
    } catch { failed(); }
  }

  function sync(entry) {
    if (!disposed && entry.visible && !doc.hidden && entry.cover.isConnected !== false) attach(entry);
    else unload(entry);
  }

  function scanViewport() {
    if (disposed) return;
    const height = Number(win.innerHeight || doc.documentElement?.clientHeight || 0);
    const width = Number(win.innerWidth || doc.documentElement?.clientWidth || 0);
    const candidates = [];
    if (!doc.hidden && height > 0 && width > 0) {
      for (const entry of entries.values()) {
        if (entry.cover.isConnected === false) continue;
        const rect = entry.cover.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0 && rect.bottom >= -128 && rect.top <= height + 128
          && rect.right >= 0 && rect.left <= width) candidates.push({ entry, top: rect.top, left: rect.left });
      }
    }
    // 旧浏览器也按需挂载，不一次加载一页 60 个视频。
    candidates.sort((a, b) => a.top - b.top || a.left - b.left);
    const visible = new Set(candidates.slice(0, 12).map(item => item.entry));
    for (const entry of entries.values()) { entry.visible = visible.has(entry); sync(entry); }
  }

  function refresh() {
    if (disposed) return;
    if (observer) {
      for (const entry of entries.values()) sync(entry);
      return;
    }
    if (frame !== null) return;
    const scan = () => { frame = null; scanViewport(); };
    frame = usesAnimationFrame ? win.requestAnimationFrame(scan) : win.setTimeout(scan, 0);
  }

  function visibilityChanged() {
    if (doc.hidden) for (const entry of entries.values()) unload(entry);
    else refresh();
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    observer?.disconnect();
    if (frame !== null) {
      if (usesAnimationFrame) win.cancelAnimationFrame(frame);
      else win.clearTimeout(frame);
      frame = null;
    }
    doc.removeEventListener("visibilitychange", visibilityChanged);
    win.removeEventListener("pagehide", dispose);
    if (!observer) {
      win.removeEventListener("scroll", refresh, true);
      win.removeEventListener("resize", refresh);
    }
    for (const entry of entries.values()) unload(entry);
    entries.clear();
  }

  if (typeof win.IntersectionObserver === "function") {
    observer = new win.IntersectionObserver(changes => {
      if (disposed) return;
      for (const change of changes) {
        const entry = entries.get(change.target);
        if (!entry) continue;
        entry.visible = change.isIntersecting;
        sync(entry);
      }
    }, { rootMargin: "128px 0px", threshold: 0.01 });
  } else {
    win.addEventListener("scroll", refresh, { passive: true, capture: true });
    win.addEventListener("resize", refresh, { passive: true });
  }
  doc.addEventListener("visibilitychange", visibilityChanged);
  win.addEventListener("pagehide", dispose);

  function observe(cover, video, url) {
    if (disposed || entries.has(cover)) return;
    video.preload = "metadata";
    video.muted = true;
    video.defaultMuted = true;
    video.playsInline = true;
    video.controls = false;
    video.autoplay = false;
    video.setAttribute("preload", "metadata");
    video.setAttribute("muted", "");
    video.setAttribute("playsinline", "");
    video.setAttribute("aria-hidden", "true");
    video.setAttribute("tabindex", "-1");
    video.removeAttribute("controls");
    video.removeAttribute("autoplay");
    const entry = { cover, video, url, active: false, visible: false, failed: false, generation: 0, listeners: [] };
    entries.set(cover, entry);
    cover.dataset.videoCoverState = "waiting";
    if (observer) observer.observe(cover);
    else refresh();
  }

  return { observe, refresh, dispose };
}
