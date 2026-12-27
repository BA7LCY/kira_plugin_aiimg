"""transfer.js 离线场景：分块续传、导出任务、Range 写入与回退。"""

from __future__ import annotations

from pathlib import Path

from web_module_driver import run_native_web_scenario


def _run(tmp_path: Path, name: str, scenario: str) -> dict:
    root = tmp_path / name
    root.mkdir()
    return run_native_web_scenario(root, scenario)


def test_upload_resumes_from_saved_session(tmp_path):
    scenario = r"""
    (async () => {
      const mod = await import('./transfer.js');
      const data = 'abcdef';
      const file = {
        name: 'lib.zip', size: 6, lastModified: 123,
        slice(start, end) { return data.slice(start, end); },
      };
      const key = 'aiimg-upload:' + encodeURIComponent(file.name + '|' + file.size + '|' + file.lastModified);
      const storeMap = new Map([[key, JSON.stringify({ upload_id: 'u1', filename: 'lib.zip', size: 6 })]]);
      const storage = {
        getItem(k) { return storeMap.has(k) ? storeMap.get(k) : null; },
        setItem(k, v) { storeMap.set(k, String(v)); },
        removeItem(k) { storeMap.delete(k); },
      };
      const calls = [];
      let server = 'abc';
      const response = (status, body) => ({
        ok: status >= 200 && status < 300,
        status,
        headers: { get(name) { return name.toLowerCase() === 'content-type' ? 'application/json' : null; } },
        json: async () => body,
      });
      const fetchImpl = async (url, options = {}) => {
        const method = options.method || 'GET';
        calls.push({ method, url, offset: options.headers && options.headers['X-Upload-Offset'], body: options.body });
        if (method === 'GET' && url.endsWith('/transfers/uploads/u1')) {
          return response(200, { upload_id: 'u1', filename: 'lib.zip', size: 6, offset: 3, completed: false });
        }
        if (method === 'PUT' && url.endsWith('/transfers/uploads/u1')) {
          const offset = Number(options.headers['X-Upload-Offset']);
          if (offset !== server.length) return response(409, { error: 'offset', offset: server.length });
          server += options.body;
          return response(200, { upload_id: 'u1', filename: 'lib.zip', size: 6, offset: server.length, completed: server.length === 6 });
        }
        throw new Error('unexpected ' + method + ' ' + url);
      };
      const progress = [];
      const result = await mod.uploadFile({
        file, storage, fetchImpl, wait: async () => {},
        onProgress: (done, total) => progress.push([done, total]),
      });
      return {
        result,
        calls: calls.map(c => ({ method: c.method, offset: c.offset ?? null, body: c.body ?? null })),
        progress,
        stored: JSON.parse(storeMap.get(key)),
        server,
      };
    })()
    """
    result = _run(tmp_path, "resume", scenario)
    assert result["result"]["upload_id"] == "u1"
    assert result["result"]["offset"] == 6 and result["result"]["completed"] is True
    assert [(call["method"], call["offset"], call["body"]) for call in result["calls"]] == [
        ("GET", None, None),
        ("PUT", "3", "def"),
    ]
    assert result["progress"] == [[3, 6], [6, 6]]
    assert result["stored"]["upload_id"] == "u1"
    assert result["server"] == "abcdef"


def test_upload_retries_network_and_follows_server_offset(tmp_path):
    scenario = r"""
    (async () => {
      const mod = await import('./transfer.js');
      const file = {
        name: 'lib.zip', size: 4, lastModified: 1,
        slice(start, end) { return 'wxyz'.slice(start, end); },
      };
      const storage = { getItem() { return null; }, setItem() {}, removeItem() {} };
      const calls = [];
      const waits = [];
      let putCount = 0;
      const response = (status, body) => ({
        ok: status >= 200 && status < 300,
        status,
        headers: { get(name) { return name.toLowerCase() === 'content-type' ? 'application/json' : null; } },
        json: async () => body,
      });
      const fetchImpl = async (url, options = {}) => {
        const method = options.method || 'GET';
        calls.push({ method, offset: options.headers && options.headers['X-Upload-Offset'], body: options.body });
        if (method === 'POST') return response(201, { upload_id: 'u2', filename: 'lib.zip', size: 4, offset: 0 });
        if (method === 'PUT') {
          putCount += 1;
          if (putCount === 1) throw new TypeError('network down');
          return response(200, { upload_id: 'u2', filename: 'lib.zip', size: 4, offset: 4, completed: true });
        }
        throw new Error('unexpected');
      };
      const result = await mod.uploadFile({
        file, storage, fetchImpl, wait: async (ms) => waits.push(ms),
      });
      return { result, calls, waits };
    })()
    """
    result = _run(tmp_path, "retry", scenario)
    assert result["result"]["offset"] == 4 and result["result"]["completed"] is True
    assert result["waits"] == [500]
    assert [call["method"] for call in result["calls"]] == ["POST", "PUT", "PUT"]
    assert result["calls"][1]["offset"] == "0" and result["calls"][2]["offset"] == "0"
    assert result["calls"][1]["body"] == "wxyz" and result["calls"][2]["body"] == "wxyz"


def test_upload_follows_conflict_offset_and_continues(tmp_path):
    scenario = r"""
    (async () => {
      const mod = await import('./transfer.js');
      const file = {
        name: 'lib.zip', size: 4, lastModified: 1,
        slice(start, end) { return 'wxyz'.slice(start, end); },
      };
      const storage = { getItem() { return null; }, setItem() {}, removeItem() {} };
      const calls = [];
      const response = (status, body) => ({
        ok: status >= 200 && status < 300,
        status,
        headers: { get(name) { return name.toLowerCase() === 'content-type' ? 'application/json' : null; } },
        json: async () => body,
      });
      const fetchImpl = async (url, options = {}) => {
        const method = options.method || 'GET';
        calls.push({ method, offset: options.headers && options.headers['X-Upload-Offset'], body: options.body });
        if (method === 'POST') return response(201, { upload_id: 'u3', filename: 'lib.zip', size: 4, offset: 0 });
        if (method === 'PUT' && options.headers['X-Upload-Offset'] === '0') {
          return response(409, { error: 'offset', offset: 2 });
        }
        if (method === 'PUT' && options.headers['X-Upload-Offset'] === '2') {
          return response(200, { upload_id: 'u3', filename: 'lib.zip', size: 4, offset: 4, completed: true });
        }
        throw new Error('unexpected');
      };
      const result = await mod.uploadFile({ file, storage, fetchImpl, wait: async () => {} });
      return { result, calls };
    })()
    """
    result = _run(tmp_path, "conflict", scenario)
    assert result["result"]["offset"] == 4
    puts = [call for call in result["calls"] if call["method"] == "PUT"]
    assert [(call["offset"], call["body"]) for call in puts] == [("0", "wxyz"), ("2", "yz")]


def test_download_writes_ranges_into_existing_file(tmp_path):
    scenario = r"""
    (async () => {
      const mod = await import('./transfer.js');
      const data = '0123456789';
      const key = 'aiimg-download:' + encodeURIComponent('studio-2026.zip|' + JSON.stringify({ kind: 'studio', ids: null }));
      const storeMap = new Map([[key, JSON.stringify({ etag: '"v1"', size: 10, exportId: 'e1' })]]);
      const storage = {
        getItem(k) { return storeMap.has(k) ? storeMap.get(k) : null; },
        setItem(k, v) { storeMap.set(k, String(v)); },
        removeItem(k) { storeMap.delete(k); },
      };
      const chunks = [];
      const opens = [];
      let seeked = null;
      const handle = {
        async getFile() { return { size: 4 }; },
        async createWritable(options) {
          opens.push(Boolean(options && options.keepExistingData));
          return {
            async seek(offset) { seeked = offset; },
            async write(value) { chunks.push(String.fromCharCode(...value)); },
            async close() {},
          };
        },
      };
      let pickerArgs = null;
      const windowRef = { async showSaveFilePicker(args) { pickerArgs = args; return handle; } };
      const calls = [];
      const makeBody = (text) => {
        const bytes = new TextEncoder().encode(text);
        let done = false;
        return {
          getReader() {
            return {
              async read() {
                if (done) return { done: true };
                done = true;
                return { done: false, value: bytes };
              },
              releaseLock() {},
            };
          },
        };
      };
      const fetchImpl = async (url, options = {}) => {
        const method = options.method || 'GET';
        if (method === 'POST' && url.endsWith('/transfers/exports')) {
          calls.push({ method, body: JSON.parse(options.body) });
          return { ok: true, status: 202, headers: { get() { return 'application/json'; } }, json: async () => ({ export_id: 'e1', status: 'running', filename: 'studio-2026.zip', size: 0 }) };
        }
        if (method === 'GET' && url.endsWith('/transfers/exports/e1')) {
          return { ok: true, status: 200, headers: { get() { return 'application/json'; } }, json: async () => ({ export_id: 'e1', status: 'ready', filename: 'studio-2026.zip', size: 10, download_url: '/transfers/exports/e1/file' }) };
        }
        if (method === 'GET' && url.endsWith('/transfers/exports/e1/file')) {
          const range = options.headers.Range;
          calls.push({ method, range, ifRange: options.headers['If-Range'] || null });
          const match = /^bytes=(\d+)-(\d+)$/.exec(range);
          const start = Number(match[1]);
          const end = Number(match[2]);
          return {
            ok: true,
            status: 206,
            headers: {
              get(name) {
                const key = name.toLowerCase();
                if (key === 'content-range') return 'bytes ' + start + '-' + end + '/10';
                if (key === 'etag') return '"v1"';
                return null;
              },
            },
            body: makeBody(data.slice(start, end + 1)),
          };
        }
        throw new Error('unexpected ' + method + ' ' + url);
      };
      const progress = [];
      const result = await mod.downloadExport({
        base: '/api/plugin/kira_plugin_aiimg/aiimg',
        body: { kind: 'studio', ids: null },
        filename: 'studio-2026.zip',
        fetchImpl, wait: async () => {}, windowRef, documentRef: null, chunkSize: 4,
        storage, onProgress: (done, total) => progress.push([done, total]),
      });
      return { result, opens, seeked, chunks, calls, pickerArgs, progress, stored: storeMap.size };
    })()
    """
    result = _run(tmp_path, "range", scenario)
    assert result["result"]["mode"] == "range" and result["result"]["exportId"] == "e1"
    assert result["result"]["size"] == 10 and result["result"]["filename"] == "studio-2026.zip"
    assert result["opens"] == [True] and result["seeked"] == 4
    assert result["chunks"] == ["4567", "89"]
    assert result["progress"] == [[8, 10], [10, 10]]
    assert result["pickerArgs"]["suggestedName"] == "studio-2026.zip"
    assert result["calls"][0] == {"method": "POST", "body": {"kind": "studio", "ids": None}}
    assert [call["range"] for call in result["calls"][1:]] == ["bytes=4-7", "bytes=8-9"]
    assert [call["ifRange"] for call in result["calls"][1:]] == ['"v1"', '"v1"']
    assert result["stored"] == 0


def test_download_retries_and_restarts_when_server_ignores_range(tmp_path):
    scenario = r"""
    (async () => {
      const mod = await import('./transfer.js');
      const chunks = [];
      const opens = [];
      let fileCalls = 0;
      const ifRanges = [];
      const key = 'aiimg-download:' + encodeURIComponent('out.zip|' + JSON.stringify({ kind: 'gallery', filters: {} }));
      const storeMap = new Map([[key, JSON.stringify({ etag: '"v1"', size: 4, exportId: 'e2' })]]);
      const storage = {
        getItem(k) { return storeMap.has(k) ? storeMap.get(k) : null; },
        setItem(k, v) { storeMap.set(k, String(v)); },
        removeItem(k) { storeMap.delete(k); },
      };
      const handle = {
        async getFile() { return { size: 2 }; },
        async createWritable(options) {
          opens.push(Boolean(options && options.keepExistingData));
          return {
            async seek() {},
            async write(value) { chunks.push(String.fromCharCode(...value)); },
            async close() {},
          };
        },
      };
      const windowRef = { async showSaveFilePicker() { return handle; } };
      const waits = [];
      const makeBody = (text) => {
        const bytes = new TextEncoder().encode(text);
        let done = false;
        return {
          getReader() {
            return {
              async read() {
                if (done) return { done: true };
                done = true;
                return { done: false, value: bytes };
              },
              releaseLock() {},
            };
          },
        };
      };
      const fetchImpl = async (url, options = {}) => {
        const method = options.method || 'GET';
        if (method === 'POST') return { ok: true, status: 202, headers: { get() { return 'application/json'; } }, json: async () => ({ export_id: 'e2', status: 'running' }) };
        if (method === 'GET' && url.endsWith('/transfers/exports/e2')) {
          return { ok: true, status: 200, headers: { get() { return 'application/json'; } }, json: async () => ({ export_id: 'e2', status: 'ready', filename: 'out.zip', size: 4, download_url: '/transfers/exports/e2/file' }) };
        }
        if (method === 'GET' && url.endsWith('/transfers/exports/e2/file')) {
          fileCalls += 1;
          ifRanges.push(options.headers['If-Range'] || null);
          if (fileCalls === 1) throw new TypeError('network down');
          return {
            ok: true,
            status: 200,
            headers: { get(name) { return name.toLowerCase() === 'etag' ? '"v1"' : null; } },
            body: makeBody('abcd'),
          };
        }
        throw new Error('unexpected');
      };
      const result = await mod.downloadExport({
        body: { kind: 'gallery', filters: {} }, filename: 'out.zip',
        fetchImpl, wait: async (ms) => waits.push(ms), windowRef, documentRef: null,
        storage,
      });
      return { result, opens, chunks, waits, fileCalls, ifRanges, stored: storeMap.size };
    })()
    """
    result = _run(tmp_path, "restart", scenario)
    assert result["result"]["mode"] == "range" and result["result"]["size"] == 4
    assert result["opens"] == [True, False]
    assert result["chunks"] == ["abcd"]
    assert result["waits"] == [500]
    assert result["fileCalls"] == 2
    assert result["ifRanges"] == ['"v1"', '"v1"']
    assert result["stored"] == 0


def test_download_falls_back_to_native_anchor_and_picker_cancel(tmp_path):
    scenario = r"""
    (async () => {
      const mod = await import('./transfer.js');
      const clicked = [];
      const removed = [];
      const created = [];
      const appended = [];
      const anchor = {
        href: '', download: '',
        click() { clicked.push({ href: this.href, download: this.download }); },
        remove() { removed.push(true); },
      };
      const documentRef = {
        createElement(tag) { created.push(tag); return anchor; },
        body: { append(node) { appended.push(node); } },
      };
      const fetchImpl = async (url, options = {}) => {
        const method = options.method || 'GET';
        if (method === 'POST') return { ok: true, status: 202, headers: { get() { return 'application/json'; } }, json: async () => ({ export_id: 'e3', status: 'running' }) };
        if (method === 'GET' && url.endsWith('/transfers/exports/e3')) {
          return { ok: true, status: 200, headers: { get() { return 'application/json'; } }, json: async () => ({ export_id: 'e3', status: 'ready', filename: '历史图库.zip', size: 5, download_url: '/transfers/exports/e3/file' }) };
        }
        throw new Error('unexpected');
      };
      const native = await mod.downloadExport({
        base: '/api/plugin/kira_plugin_aiimg/aiimg',
        body: { kind: 'gallery', filters: {} }, filename: '历史图库.zip',
        fetchImpl, wait: async () => {}, windowRef: {}, documentRef,
      });

      let fetchCalled = 0;
      const cancelWindow = {
        async showSaveFilePicker() {
          const error = new Error('cancelled');
          error.name = 'AbortError';
          throw error;
        },
      };
      let cancelled = null;
      try {
        await mod.downloadExport({
          body: { kind: 'studio' }, filename: 'studio.zip',
          fetchImpl: async () => { fetchCalled += 1; throw new Error('must not fetch'); },
          windowRef: cancelWindow, documentRef: null,
        });
      } catch (error) {
        cancelled = { name: error.name, message: error.message };
      }
      return { native, clicked, removed, created, appended: appended.length, fetchCalled, cancelled };
    })()
    """
    result = _run(tmp_path, "native", scenario)
    assert result["native"]["mode"] == "native" and result["native"]["exportId"] == "e3"
    assert result["clicked"] == [
        {"href": "/api/plugin/kira_plugin_aiimg/aiimg/transfers/exports/e3/file", "download": "历史图库.zip"}
    ]
    assert result["created"] == ["a"] and result["appended"] == 1 and result["removed"] == [True]
    assert result["fetchCalled"] == 0 and result["cancelled"]["name"] == "AbortError"

def test_download_restarts_when_etag_changes(tmp_path):
    scenario = r"""
    (async () => {
      const mod = await import('./transfer.js');
      const chunks = [];
      const opens = [];
      const ranges = [];
      const ifRanges = [];
      const key = 'aiimg-download:' + encodeURIComponent('studio-2026.zip|' + JSON.stringify({ kind: 'studio', ids: null }));
      const storeMap = new Map([[key, JSON.stringify({ etag: '"old"', size: 4, exportId: 'e-old' })]]);
      const storage = {
        getItem(k) { return storeMap.has(k) ? storeMap.get(k) : null; },
        setItem(k, v) { storeMap.set(k, String(v)); },
        removeItem(k) { storeMap.delete(k); },
      };
      const handle = {
        async getFile() { return { size: 2 }; },
        async createWritable(options) {
          opens.push(Boolean(options && options.keepExistingData));
          return {
            async seek() {},
            async write(value) { chunks.push(String.fromCharCode(...value)); },
            async close() {},
          };
        },
      };
      const windowRef = { async showSaveFilePicker() { return handle; } };
      const makeBody = (text) => {
        const bytes = new TextEncoder().encode(text);
        let done = false;
        return {
          getReader() {
            return {
              async read() {
                if (done) return { done: true };
                done = true;
                return { done: false, value: bytes };
              },
              releaseLock() {},
            };
          },
        };
      };
      const fetchImpl = async (url, options = {}) => {
        const method = options.method || 'GET';
        if (method === 'POST') return { ok: true, status: 202, headers: { get() { return 'application/json'; } }, json: async () => ({ export_id: 'e4', status: 'running' }) };
        if (method === 'GET' && url.endsWith('/transfers/exports/e4')) {
          return { ok: true, status: 200, headers: { get() { return 'application/json'; } }, json: async () => ({ export_id: 'e4', status: 'ready', filename: 'studio-2026.zip', size: 4, download_url: '/transfers/exports/e4/file' }) };
        }
        if (method === 'GET' && url.endsWith('/transfers/exports/e4/file')) {
          const range = options.headers.Range;
          ranges.push(range);
          ifRanges.push(options.headers['If-Range'] || null);
          if (range === 'bytes=2-3') {
            return {
              ok: true, status: 206,
              headers: { get(name) { const k = name.toLowerCase(); if (k === 'content-range') return 'bytes 2-3/4'; if (k === 'etag') return '"new"'; return null; } },
              body: makeBody('cd'),
            };
          }
          if (range === 'bytes=0-3') {
            return {
              ok: true, status: 206,
              headers: { get(name) { const k = name.toLowerCase(); if (k === 'content-range') return 'bytes 0-3/4'; if (k === 'etag') return '"new"'; return null; } },
              body: makeBody('abcd'),
            };
          }
          throw new Error('unexpected range ' + range);
        }
        throw new Error('unexpected');
      };
      const result = await mod.downloadExport({
        base: '/api/plugin/kira_plugin_aiimg/aiimg',
        body: { kind: 'studio', ids: null }, filename: 'studio-2026.zip',
        fetchImpl, wait: async () => {}, windowRef, documentRef: null, chunkSize: 4, storage,
      });
      return { result, opens, chunks, ranges, ifRanges, stored: storeMap.size };
    })()
    """
    result = _run(tmp_path, "etag-change", scenario)
    assert result["result"]["mode"] == "range" and result["result"]["size"] == 4
    assert result["opens"] == [True, False]
    assert result["chunks"] == ["abcd"]
    assert result["ranges"] == ["bytes=2-3", "bytes=0-3"]
    assert result["ifRanges"] == ['"old"', None]
    assert result["stored"] == 0


def test_download_resumes_same_export_without_etag(tmp_path):
    scenario = r"""
    (async () => {
      const mod = await import('./transfer.js');
      const chunks = [];
      const opens = [];
      const ranges = [];
      const ifRanges = [];
      const key = 'aiimg-download:' + encodeURIComponent('studio-2026.zip|' + JSON.stringify({ kind: 'studio', ids: null }));
      const storeMap = new Map([[key, JSON.stringify({ etag: '', size: 4, exportId: 'e5' })]]);
      const storage = {
        getItem(k) { return storeMap.has(k) ? storeMap.get(k) : null; },
        setItem(k, v) { storeMap.set(k, String(v)); },
        removeItem(k) { storeMap.delete(k); },
      };
      const handle = {
        async getFile() { return { size: 2 }; },
        async createWritable(options) {
          opens.push(Boolean(options && options.keepExistingData));
          return {
            async seek() {},
            async write(value) { chunks.push(String.fromCharCode(...value)); },
            async close() {},
          };
        },
      };
      const windowRef = { async showSaveFilePicker() { return handle; } };
      const makeBody = (text) => {
        const bytes = new TextEncoder().encode(text);
        let done = false;
        return {
          getReader() {
            return {
              async read() {
                if (done) return { done: true };
                done = true;
                return { done: false, value: bytes };
              },
              releaseLock() {},
            };
          },
        };
      };
      const fetchImpl = async (url, options = {}) => {
        const method = options.method || 'GET';
        if (method === 'POST') return { ok: true, status: 202, headers: { get() { return 'application/json'; } }, json: async () => ({ export_id: 'e5', status: 'running' }) };
        if (method === 'GET' && url.endsWith('/transfers/exports/e5')) {
          return { ok: true, status: 200, headers: { get() { return 'application/json'; } }, json: async () => ({ export_id: 'e5', status: 'ready', filename: 'studio-2026.zip', size: 4, download_url: '/transfers/exports/e5/file' }) };
        }
        if (method === 'GET' && url.endsWith('/transfers/exports/e5/file')) {
          ranges.push(options.headers.Range);
          ifRanges.push(options.headers['If-Range'] || null);
          return {
            ok: true, status: 206,
            headers: { get(name) { return name.toLowerCase() === 'content-range' ? 'bytes 2-3/4' : null; } },
            body: makeBody('cd'),
          };
        }
        throw new Error('unexpected');
      };
      const result = await mod.downloadExport({
        base: '/api/plugin/kira_plugin_aiimg/aiimg',
        body: { kind: 'studio', ids: null }, filename: 'studio-2026.zip',
        fetchImpl, wait: async () => {}, windowRef, documentRef: null, chunkSize: 4, storage,
      });
      return { result, opens, chunks, ranges, ifRanges, stored: storeMap.size };
    })()
    """
    result = _run(tmp_path, "same-export-no-etag", scenario)
    assert result["result"]["mode"] == "range" and result["result"]["size"] == 4
    assert result["opens"] == [True]
    assert result["chunks"] == ["cd"]
    assert result["ranges"] == ["bytes=2-3"]
    assert result["ifRanges"] == [None]
    assert result["stored"] == 0


def test_download_does_not_resume_unmarked_partial_file(tmp_path):
    scenario = r"""
    (async () => {
      const mod = await import('./transfer.js');
      const chunks = [];
      const opens = [];
      const ranges = [];
      const ifRanges = [];
      const storeMap = new Map();
      const storage = {
        getItem(k) { return storeMap.has(k) ? storeMap.get(k) : null; },
        setItem(k, v) { storeMap.set(k, String(v)); },
        removeItem(k) { storeMap.delete(k); },
      };
      const handle = {
        async getFile() { return { size: 2 }; },
        async createWritable(options) {
          opens.push(Boolean(options && options.keepExistingData));
          return {
            async seek() {},
            async write(value) { chunks.push(String.fromCharCode(...value)); },
            async close() {},
          };
        },
      };
      const windowRef = { async showSaveFilePicker() { return handle; } };
      const makeBody = (text) => {
        const bytes = new TextEncoder().encode(text);
        let done = false;
        return {
          getReader() {
            return {
              async read() {
                if (done) return { done: true };
                done = true;
                return { done: false, value: bytes };
              },
              releaseLock() {},
            };
          },
        };
      };
      const fetchImpl = async (url, options = {}) => {
        const method = options.method || 'GET';
        if (method === 'POST') return { ok: true, status: 202, headers: { get() { return 'application/json'; } }, json: async () => ({ export_id: 'e6', status: 'running' }) };
        if (method === 'GET' && url.endsWith('/transfers/exports/e6')) {
          return { ok: true, status: 200, headers: { get() { return 'application/json'; } }, json: async () => ({ export_id: 'e6', status: 'ready', filename: 'studio-2026.zip', size: 4, download_url: '/transfers/exports/e6/file' }) };
        }
        if (method === 'GET' && url.endsWith('/transfers/exports/e6/file')) {
          ranges.push(options.headers.Range);
          ifRanges.push(options.headers['If-Range'] || null);
          return {
            ok: true, status: 206,
            headers: { get(name) { const k = name.toLowerCase(); if (k === 'content-range') return 'bytes 0-3/4'; if (k === 'etag') return '"v1"'; return null; } },
            body: makeBody('abcd'),
          };
        }
        throw new Error('unexpected');
      };
      const result = await mod.downloadExport({
        base: '/api/plugin/kira_plugin_aiimg/aiimg',
        body: { kind: 'studio', ids: null }, filename: 'studio-2026.zip',
        fetchImpl, wait: async () => {}, windowRef, documentRef: null, chunkSize: 4, storage,
      });
      return { result, opens, chunks, ranges, ifRanges, stored: storeMap.size };
    })()
    """
    result = _run(tmp_path, "unmarked-partial", scenario)
    assert result["result"]["mode"] == "range" and result["result"]["size"] == 4
    assert result["opens"] == [False]
    assert result["chunks"] == ["abcd"]
    assert result["ranges"] == ["bytes=0-3"]
    assert result["ifRanges"] == [None]
    assert result["stored"] == 0


def test_upload_retries_creating_session(tmp_path):
    scenario = r"""
    (async () => {
      const mod = await import('./transfer.js');
      const waits = [];
      const calls = [];
      let posts = 0;
      const storeMap = new Map();
      const storage = {
        getItem(k) { return storeMap.has(k) ? storeMap.get(k) : null; },
        setItem(k, v) { storeMap.set(k, String(v)); },
        removeItem(k) { storeMap.delete(k); },
      };
      const file = {
        name: 'B.zip', size: 4, lastModified: 7,
        slice(start, end) { return new Uint8Array([1, 2, 3, 4]).slice(start, end); },
      };
      const fetchImpl = async (url, options = {}) => {
        const method = options.method || 'GET';
        if (method === 'POST' && url.endsWith('/transfers/uploads')) {
          calls.push('POST');
          posts += 1;
          if (posts === 1) throw new TypeError('network down');
          return {
            ok: true, status: 201,
            headers: { get(name) { return name.toLowerCase() === 'x-upload-offset' ? '0' : null; } },
            json: async () => ({ upload_id: 'u1', filename: 'B.zip', size: 4, offset: 0, completed: false }),
          };
        }
        if (method === 'PUT' && url.endsWith('/transfers/uploads/u1')) {
          calls.push('PUT');
          return {
            ok: true, status: 200,
            headers: { get() { return null; } },
            json: async () => ({ upload_id: 'u1', filename: 'B.zip', size: 4, offset: 4, completed: true }),
          };
        }
        throw new Error('unexpected ' + method + ' ' + url);
      };
      const result = await mod.uploadFile({
        file, base: '/api/plugin/kira_plugin_aiimg/aiimg', storage, fetchImpl,
        wait: async (ms) => waits.push(ms),
      });
      return { result, waits, calls, stored: storeMap.size };
    })()
    """
    result = _run(tmp_path, "create-retry", scenario)
    assert result["result"]["upload_id"] == "u1"
    assert result["result"]["offset"] == 4 and result["result"]["completed"] is True
    assert result["waits"] == [500]
    assert result["calls"] == ["POST", "POST", "PUT"]
    assert result["stored"] == 1

