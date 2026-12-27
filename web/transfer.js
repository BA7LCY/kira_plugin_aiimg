// 统一的分块上传与可续传导出。只依赖浏览器 fetch 和文件 API，测试时可以注入依赖。
const API_BASE = "/api/plugin/kira_plugin_aiimg/aiimg";
const UPLOAD_CHUNK_BYTES = 1024 * 1024;
const MIN_UPLOAD_CHUNK_BYTES = 256 * 1024;
const MAX_UPLOAD_CHUNK_BYTES = 2 * 1024 * 1024;
const DOWNLOAD_CHUNK_BYTES = 512 * 1024;
const MAX_RETRIES = 6;
const RETRY_DELAY_MS = 500;
const POLL_DELAY_MS = 800;
const RETRYABLE_STATUS = new Set([408, 425, 429, 500, 502, 503, 504]);
const memoryUploads = new Map();

function baseUrl(base) {
  return String(base || API_BASE).replace(/\/+$/, "");
}

function abortError() {
  const error = new Error("已取消");
  error.name = "AbortError";
  return error;
}

function checkAbort(signal) {
  if (signal && signal.aborted) throw abortError();
}

function isAbort(error, signal) {
  return Boolean(signal && signal.aborted) || Boolean(error && error.name === "AbortError");
}

function backoff(attempt, base) {
  const delay = Number(base) > 0 ? Number(base) : RETRY_DELAY_MS;
  return Math.min(8000, delay * 2 ** Math.max(0, attempt - 1));
}

function strongEtag(value) {
  const text = String(value || "").trim();
  return text && !/^W\//i.test(text) ? text : "";
}

function responseEtag(response) {
  if (!response || !response.headers || typeof response.headers.get !== "function") return "";
  return strongEtag(response.headers.get("etag"));
}

async function discardResponse(response) {
  try {
    if (response && response.body && typeof response.body.cancel === "function") await response.body.cancel();
  } catch {
    // 丢弃响应正文失败不影响后续重试。
  }
}

function downloadKey(filename, body) {
  return "aiimg-download:" + encodeURIComponent(String(filename || "") + "|" + JSON.stringify(body || {}));
}

function defaultWait(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal && signal.aborted) {
      reject(abortError());
      return;
    }
    const onAbort = () => {
      clearTimeout(timer);
      reject(abortError());
    };
    const timer = setTimeout(() => {
      if (signal && signal.removeEventListener) signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    if (signal && signal.addEventListener) signal.addEventListener("abort", onAbort, { once: true });
  });
}

function storageFor(storage) {
  if (storage !== undefined) return storage;
  try {
    return globalThis.localStorage || null;
  } catch {
    return null;
  }
}

function storageGet(storage, key) {
  try {
    if (storage && typeof storage.getItem === "function") return storage.getItem(key);
  } catch {
    // 隐私模式等场景下不能写 localStorage，退回内存记录。
  }
  return memoryUploads.has(key) ? memoryUploads.get(key) : null;
}

function storageSet(storage, key, value) {
  try {
    if (storage && typeof storage.setItem === "function") {
      storage.setItem(key, value);
      return;
    }
  } catch {
    // 忽略存储失败，当前页面内仍可用内存续传。
  }
  memoryUploads.set(key, value);
}

function storageRemove(storage, key) {
  try {
    if (storage && typeof storage.removeItem === "function") storage.removeItem(key);
  } catch {
    // 忽略存储失败。
  }
  memoryUploads.delete(key);
}

function uploadKey(file) {
  const name = String(file && file.name ? file.name : "file");
  const size = Number(file && file.size) || 0;
  const modified = Number(file && file.lastModified) || 0;
  return "aiimg-upload:" + encodeURIComponent(name + "|" + size + "|" + modified);
}

function readRemembered(file, storage) {
  const raw = storageGet(storage, uploadKey(file));
  if (!raw) return null;
  try {
    const value = JSON.parse(raw);
    if (value && typeof value.upload_id === "string") return value;
  } catch {
    // 旧记录格式不对就丢掉。
  }
  storageRemove(storage, uploadKey(file));
  return null;
}

function rememberUpload(file, storage, info) {
  storageSet(storage, uploadKey(file), JSON.stringify({
    upload_id: info.upload_id,
    filename: info.filename || file.name,
    size: Number(info.size) || Number(file.size) || 0,
  }));
}

export function forgetUpload(file, storage) {
  storageRemove(storage, uploadKey(file));
}

function parseOffset(response, data) {
  const raw = data && data.offset !== undefined && data.offset !== null
    ? data.offset
    : (response && response.headers && typeof response.headers.get === "function"
      ? response.headers.get("x-upload-offset")
      : null);
  if (raw === null || raw === undefined || raw === "") return null;
  const value = Number(raw);
  return Number.isFinite(value) ? value : null;
}

function errorFromData(data, response, fallback) {
  const detail = data && (data.error || data.detail || data.message);
  const message = typeof detail === "string" && detail
    ? detail
    : (fallback || ("请求没有成功（" + (response ? response.status : "网络错误") + "）"));
  const error = new Error(message);
  error.status = response ? Number(response.status) || 0 : 0;
  if (data && data.code) error.code = data.code;
  const offset = Number(data && data.offset !== undefined && data.offset !== null
    ? data.offset
    : (response && response.headers && typeof response.headers.get === "function"
      ? response.headers.get("x-upload-offset")
      : NaN));
  if (Number.isFinite(offset)) error.offset = offset;
  return error;
}

async function responseError(response, fallback) {
  let data = null;
  try {
    const type = String(response && response.headers && typeof response.headers.get === "function"
      ? response.headers.get("content-type") || ""
      : "").toLowerCase();
    if (type.includes("json") && response && typeof response.json === "function") {
      data = await response.json();
    }
  } catch {
    // 错误响应不是 JSON 时用默认文案。
  }
  return errorFromData(data, response, fallback);
}

async function readJson(response) {
  try {
    if (response && typeof response.json === "function") return await response.json();
  } catch {
    // 允许空响应。
  }
  return null;
}

function makeSend(fetchImpl) {
  const send = fetchImpl || globalThis.fetch;
  if (typeof send !== "function") throw new Error("当前环境不能联网");
  return send;
}

async function queryUpload({ root, uploadId, send, signal, wait, retries, retryDelay }) {
  let attempt = 0;
  while (true) {
    checkAbort(signal);
    let response;
    try {
      response = await send(root + "/transfers/uploads/" + encodeURIComponent(uploadId), {
        method: "GET",
        credentials: "same-origin",
        signal,
      });
    } catch (error) {
      if (isAbort(error, signal)) throw error;
      attempt += 1;
      if (attempt > retries) throw new Error("读取上传进度失败，请检查网络后重试");
      await wait(backoff(attempt, retryDelay), signal);
      continue;
    }
    if (response.ok) return await readJson(response);
    if (response.status === 404 || response.status === 410) return null;
    if (RETRYABLE_STATUS.has(response.status) && attempt < retries) {
      attempt += 1;
      await wait(backoff(attempt, retryDelay), signal);
      continue;
    }
    throw await responseError(response, "读取上传进度失败");
  }
}

async function createUploadSession({ root, file, send, signal, wait, retries, retryDelay }) {
  let attempt = 0;
  while (true) {
    checkAbort(signal);
    let response;
    try {
      response = await send(root + "/transfers/uploads", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: file.name, size: Number(file.size) || 0 }),
        signal,
      });
    } catch (error) {
      if (isAbort(error, signal)) throw error;
      attempt += 1;
      if (attempt > retries) throw new Error("创建上传失败，请检查网络后重试");
      await wait(backoff(attempt, retryDelay), signal);
      continue;
    }
    if (response.ok) {
      const data = await readJson(response);
      if (!data || typeof data.upload_id !== "string" || !data.upload_id) {
        throw new Error("服务器没有返回上传编号");
      }
      return data;
    }
    if (RETRYABLE_STATUS.has(response.status) && attempt < retries) {
      attempt += 1;
      await wait(backoff(attempt, retryDelay), signal);
      continue;
    }
    throw await responseError(response, "创建上传失败");
  }
}

export async function uploadFile(options = {}) {
  const {
    file,
    base = API_BASE,
    storage,
    chunkSize = UPLOAD_CHUNK_BYTES,
    onProgress,
    signal,
    wait = defaultWait,
    fetchImpl,
    retries = MAX_RETRIES,
    retryDelay = RETRY_DELAY_MS,
  } = options;
  if (!file || typeof file.name !== "string") throw new Error("没有选到文件");
  if (!Number.isFinite(Number(file.size)) || Number(file.size) <= 0) throw new Error("文件是空的");
  if (typeof file.slice !== "function") throw new Error("当前浏览器不支持分块读取文件");
  const root = baseUrl(base);
  const send = makeSend(fetchImpl);
  const store = storageFor(storage);
  const total = Number(file.size);
  let chunk = Math.max(MIN_UPLOAD_CHUNK_BYTES, Math.min(Number(chunkSize) || UPLOAD_CHUNK_BYTES, MAX_UPLOAD_CHUNK_BYTES));

  let info = null;
  const saved = readRemembered(file, store);
  if (saved) {
    try {
      const found = await queryUpload({
        root, uploadId: saved.upload_id, send, signal, wait, retries, retryDelay,
      });
      if (found && Number(found.size) === total && found.filename === file.name) {
        info = found;
      } else {
        forgetUpload(file, store);
      }
    } catch (error) {
      if (isAbort(error, signal)) throw error;
      // 读不到旧会话时保留记录，让用户下一次还能接着传，不悄悄开新会话。
      throw error;
    }
  }
  if (!info) {
    info = await createUploadSession({ root, file, send, signal, wait, retries, retryDelay });
    rememberUpload(file, store, info);
  }
  let offset = Number(info.offset);
  if (!Number.isFinite(offset) || offset < 0 || offset > total) {
    forgetUpload(file, store);
    info = await createUploadSession({ root, file, send, signal, wait, retries, retryDelay });
    rememberUpload(file, store, info);
    offset = Number(info.offset) || 0;
  }
  if (onProgress) onProgress(offset, total);

  uploadLoop:
  while (offset < total) {
    checkAbort(signal);
    const end = Math.min(total, offset + chunk);
    const piece = file.slice(offset, end);
    let attempt = 0;
    while (true) {
      checkAbort(signal);
      let response;
      try {
        response = await send(root + "/transfers/uploads/" + encodeURIComponent(info.upload_id), {
          method: "PUT",
          credentials: "same-origin",
          headers: {
            "Content-Type": "application/octet-stream",
            "X-Upload-Offset": String(offset),
          },
          body: piece,
          signal,
        });
      } catch (error) {
        if (isAbort(error, signal)) throw error;
        attempt += 1;
        if (attempt > retries) {
          throw new Error("网络一直不稳，已上传的部分还在；重新点预览或重选同一个文件可以接着传");
        }
        await wait(backoff(attempt, retryDelay), signal);
        continue;
      }
      const data = await readJson(response);
      if (response.ok) {
        const next = parseOffset(response, data);
        if (next === null || next < offset || next > total) {
          throw new Error("服务器返回的上传位置不对，请重新选文件");
        }
        offset = next;
        info = { ...info, ...(data || {}), offset, completed: offset >= total };
        rememberUpload(file, store, info);
        if (onProgress) onProgress(offset, total);
        break;
      }
      if (response.status === 409) {
        const next = parseOffset(response, data);
        if (next !== null && next >= 0 && next <= total && next !== offset) {
          offset = next;
          info = { ...info, offset, completed: offset >= total };
          rememberUpload(file, store, info);
          if (onProgress) onProgress(offset, total);
          continue uploadLoop;
        }
        throw errorFromData(data, response, "上传位置对不上，请重新选文件");
      }
      if (response.status === 413 && chunk > MIN_UPLOAD_CHUNK_BYTES) {
        chunk = Math.max(MIN_UPLOAD_CHUNK_BYTES, Math.floor(chunk / 2));
        continue uploadLoop;
      }
      if (RETRYABLE_STATUS.has(response.status) && attempt < retries) {
        attempt += 1;
        await wait(backoff(attempt, retryDelay), signal);
        continue;
      }
      throw errorFromData(data, response, "上传没有成功");
    }
  }
  return { ...info, offset, completed: offset >= total };
}

export async function deleteUpload(options = {}) {
  const { base = API_BASE, uploadId, fetchImpl, signal } = options;
  if (!uploadId) return false;
  try {
    const send = fetchImpl || globalThis.fetch;
    if (typeof send !== "function") return false;
    await send(baseUrl(base) + "/transfers/uploads/" + encodeURIComponent(uploadId), {
      method: "DELETE",
      credentials: "same-origin",
      signal,
    });
    return true;
  } catch {
    return false;
  }
}

async function cancelExport({ root, exportId, send }) {
  try {
    await send(root + "/transfers/exports/" + encodeURIComponent(exportId), {
      method: "DELETE",
      credentials: "same-origin",
    });
  } catch {
    // 取消失败留给 24 小时清理，不打断页面操作。
  }
}

async function createExportJob({ root, body, send, signal }) {
  const response = await send(root + "/transfers/exports", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
    signal,
  });
  if (!response.ok) throw await responseError(response, "创建导出任务失败");
  const job = await readJson(response);
  if (!job || typeof job.export_id !== "string" || !job.export_id) {
    throw new Error("服务器没有返回导出编号");
  }
  return job;
}

async function pollExport({ root, exportId, send, signal, wait, retries, retryDelay, pollInterval, onStatus }) {
  let attempt = 0;
  while (true) {
    checkAbort(signal);
    let response;
    try {
      response = await send(root + "/transfers/exports/" + encodeURIComponent(exportId), {
        method: "GET",
        credentials: "same-origin",
        signal,
      });
    } catch (error) {
      if (isAbort(error, signal)) throw error;
      attempt += 1;
      if (attempt > retries) throw new Error("读取导出进度失败，请检查网络后重试");
      await wait(backoff(attempt, retryDelay), signal);
      continue;
    }
    if (response.ok) {
      const info = await readJson(response);
      if (!info) throw new Error("服务器返回的导出状态读不出来");
      if (onStatus) onStatus(info);
      if (info.status === "ready" || info.status === "failed" || info.status === "cancelled") return info;
      attempt = 0;
      await wait(pollInterval, signal);
      continue;
    }
    if (response.status === 404 || response.status === 410) {
      throw await responseError(response, "导出记录不存在或已过期");
    }
    if (RETRYABLE_STATUS.has(response.status) && attempt < retries) {
      attempt += 1;
      await wait(backoff(attempt, retryDelay), signal);
      continue;
    }
    throw await responseError(response, "读取导出进度失败");
  }
}

async function writePiece(writer, value, state, size, onProgress) {
  if (!value || !value.byteLength) return;
  if (state.offset + value.byteLength > size) {
    const error = new Error("导出文件大小对不上，请重新导出");
    error.sizeMismatch = true;
    throw error;
  }
  try {
    await writer.write(value);
  } catch (error) {
    const wrapped = new Error("保存导出文件失败，请检查磁盘空间后重试");
    wrapped.fromWriter = true;
    throw wrapped;
  }
  state.offset += value.byteLength;
  if (onProgress) onProgress(state.offset, size);
}

async function consumeResponse(response, writer, state, size, onProgress) {
  const reader = response && response.body && typeof response.body.getReader === "function"
    ? response.body.getReader()
    : null;
  if (!reader) {
    if (!response || typeof response.arrayBuffer !== "function") throw new Error("下载响应读不出来，请重试");
    const buffer = await response.arrayBuffer();
    await writePiece(writer, new Uint8Array(buffer), state, size, onProgress);
    return;
  }
  try {
    while (true) {
      const step = await reader.read();
      if (!step || step.done) break;
      await writePiece(writer, step.value, state, size, onProgress);
    }
  } finally {
    try {
      if (typeof reader.releaseLock === "function") reader.releaseLock();
    } catch {
      // 释放读取锁失败不影响已写入的数据。
    }
  }
}

async function writeRanges(options) {
  const {
    handle, url, size, signal, wait, fetchImpl, onProgress,
    retries, retryDelay, chunkSize, storage, resumeKey, exportId,
  } = options;
  const send = makeSend(fetchImpl);
  const store = storageFor(storage);
  const state = { offset: 0, etag: "" };
  const remember = () => {
    if (!resumeKey || (!state.etag && !exportId)) return;
    storageSet(store, resumeKey, JSON.stringify({
      etag: state.etag || "",
      size: Number(size) || 0,
      exportId: exportId || "",
    }));
  };
  const forget = () => {
    if (resumeKey) storageRemove(store, resumeKey);
  };
  const remembered = resumeKey ? (() => {
    const raw = storageGet(store, resumeKey);
    if (!raw) return null;
    try {
      const value = JSON.parse(raw);
      if (value && Number(value.size) === size
        && (strongEtag(value.etag) || (exportId && value.exportId === exportId))) return value;
    } catch {
      // 旧的下载记录格式不对就丢掉。
    }
    storageRemove(store, resumeKey);
    return null;
  })() : null;
  try {
    const existing = typeof handle.getFile === "function" ? await handle.getFile() : null;
    const existingSize = Number(existing && existing.size) || 0;
    if (existingSize > 0 && existingSize < size && remembered) {
      state.offset = existingSize;
      state.etag = strongEtag(remembered.etag);
    }
  } catch {
    state.offset = 0;
  }
  let writer = null;
  const openWriter = async (keep) => {
    let next = await handle.createWritable({ keepExistingData: Boolean(keep) });
    if (state.offset > 0) {
      if (typeof next.seek !== "function") {
        // 不能定位时不能从中间续写，改成从头覆盖。
        await next.close();
        state.offset = 0;
        state.etag = "";
        forget();
        next = await handle.createWritable({ keepExistingData: false });
      } else {
        await next.seek(state.offset);
      }
    }
    writer = next;
  };
  const closeWriter = async () => {
    if (!writer) return;
    const current = writer;
    writer = null;
    await current.close();
  };
  const restartFromZero = async () => {
    await closeWriter();
    state.offset = 0;
    state.etag = "";
    forget();
    await openWriter(false);
  };
  try {
    await openWriter(state.offset > 0);
    let attempt = 0;
    while (state.offset < size) {
      checkAbort(signal);
      const rangeStart = state.offset;
      const end = Math.min(size - 1, rangeStart + Math.max(1, chunkSize) - 1);
      const headers = { Range: "bytes=" + rangeStart + "-" + end };
      if (rangeStart > 0 && state.etag) headers["If-Range"] = state.etag;
      let response;
      try {
        response = await send(url, {
          method: "GET",
          credentials: "same-origin",
          headers,
          signal,
        });
      } catch (error) {
        if (isAbort(error, signal)) throw error;
        attempt += 1;
        if (attempt > retries) {
          throw new Error("下载多次重试仍失败，请检查网络后再导出一次（会重新打包，从头写入）");
        }
        await wait(backoff(attempt, retryDelay), signal);
        continue;
      }
      const etag = responseEtag(response);
      if (response.status === 200 && rangeStart > 0) {
        // 服务端忽略了 Range，或者 If-Range 不匹配，只能从头重写。
        await restartFromZero();
      } else if (response.status === 416 && rangeStart > 0) {
        await discardResponse(response);
        if (rangeStart >= size) break;
        await restartFromZero();
        continue;
      } else if (response.status === 206 && rangeStart > 0) {
        // 续传必须拿到同一个强 ETag；没有 ETag 时只认同一个导出任务。
        if (state.etag ? (!etag || etag !== state.etag) : !exportId) {
          await discardResponse(response);
          await restartFromZero();
          continue;
        }
      } else if (response.status !== 206 && response.status !== 200) {
        if (RETRYABLE_STATUS.has(response.status) && attempt < retries) {
          await discardResponse(response);
          attempt += 1;
          await wait(backoff(attempt, retryDelay), signal);
          continue;
        }
        throw await responseError(response, "下载导出文件失败");
      }
      if (response.status === 206) {
        const contentRange = String(response.headers && typeof response.headers.get === "function"
          ? response.headers.get("content-range") || ""
          : "").trim();
        const match = /^bytes\s+(\d+)-(\d+)\/(\d+)$/i.exec(contentRange);
        if (!match) {
          await discardResponse(response);
          throw new Error("下载响应没有给出有效的续传范围，请重新导出");
        }
        const start = Number(match[1]);
        const finish = Number(match[2]);
        const total = Number(match[3]);
        if (start !== state.offset || finish < start || finish >= size || total !== size) {
          await discardResponse(response);
          throw new Error("下载响应的续传范围对不上，请重新导出");
        }
      }
      if (rangeStart === 0 || !state.etag) {
        if (etag) state.etag = etag;
        remember();
      }
      const before = state.offset;
      try {
        await consumeResponse(response, writer, state, size, onProgress);
      } catch (error) {
        if (isAbort(error, signal)) throw error;
        if (error && (error.fromWriter || error.sizeMismatch)) throw error;
        attempt += 1;
        if (attempt > retries) {
          throw new Error("下载多次重试仍失败，请检查网络后再导出一次（会重新打包，从头写入）");
        }
        await wait(backoff(attempt, retryDelay), signal);
        continue;
      }
      if (state.offset <= before) {
        attempt += 1;
        if (attempt > retries) throw new Error("下载没有收到数据，请稍后重试");
        await wait(backoff(attempt, retryDelay), signal);
        continue;
      }
      attempt = 0;
    }
    try {
      await closeWriter();
    } catch {
      const error = new Error("保存导出文件失败，请检查磁盘空间后重试");
      error.fromWriter = true;
      throw error;
    }
    forget();
  } catch (error) {
    if (writer) {
      try {
        await closeWriter();
      } catch {
        // 收尾失败只保留原始错误。
      }
    }
    throw error;
  }
}

export async function downloadExport(options = {}) {
  const {
    base = API_BASE,
    body,
    filename = "aiimg-export.zip",
    signal,
    wait = defaultWait,
    fetchImpl,
    onProgress,
    onStatus,
    preferFilePicker = true,
    windowRef = globalThis.window || globalThis,
    documentRef = globalThis.document,
    chunkSize = DOWNLOAD_CHUNK_BYTES,
    retries = MAX_RETRIES,
    retryDelay = RETRY_DELAY_MS,
    pollInterval = POLL_DELAY_MS,
    storage,
    resumeKey,
  } = options;
  const root = baseUrl(base);
  const send = makeSend(fetchImpl);
  const store = storageFor(storage);
  const markKey = resumeKey || downloadKey(filename, body);

  let handle = null;
  const picker = preferFilePicker && windowRef && typeof windowRef.showSaveFilePicker === "function"
    ? windowRef.showSaveFilePicker.bind(windowRef)
    : null;
  if (picker) {
    try {
      handle = await picker({
        suggestedName: filename,
        types: [{ description: "ZIP 压缩包", accept: { "application/zip": [".zip"] } }],
      });
    } catch (error) {
      if (error && error.name === "AbortError") throw abortError();
      // 文件选择器不可用时回退到浏览器原生下载。
      handle = null;
    }
  }

  let exportId = "";
  try {
    const job = await createExportJob({ root, body, send, signal });
    exportId = job.export_id;
    if (onStatus) onStatus(job);
    const info = await pollExport({
      root, exportId, send, signal, wait, retries, retryDelay, pollInterval, onStatus,
    });
    if (info.status === "failed" || info.status === "cancelled") {
      throw new Error(info.error || "导出失败，请稍后重试");
    }
    if (info.status !== "ready") throw new Error("导出没有完成，请稍后重试");
    const size = Number(info.size) || 0;
    if (size <= 0) throw new Error("导出包是空的，重试一次试试");
    const downloadPath = info.download_url || ("/transfers/exports/" + encodeURIComponent(exportId) + "/file");
    const downloadUrl = /^https?:\/\//i.test(downloadPath)
      ? downloadPath
      : root + (downloadPath.charAt(0) === "/" ? downloadPath : "/" + downloadPath);
    const finalName = info.filename || filename;
    if (handle) {
      await writeRanges({
        handle, url: downloadUrl, size, signal, wait, fetchImpl: send,
        onProgress, retries, retryDelay, chunkSize,
        storage: store, resumeKey: markKey, exportId,
      });
      return { exportId, filename: finalName, mode: "range", size, downloadUrl };
    }
    storageRemove(store, markKey);
    const link = documentRef.createElement("a");
    link.href = downloadUrl;
    link.download = finalName;
    documentRef.body.append(link);
    try {
      link.click();
    } finally {
      link.remove();
    }
    return { exportId, filename: finalName, mode: "native", size, downloadUrl };
  } catch (error) {
    if (exportId && isAbort(error, signal)) await cancelExport({ root, exportId, send });
    throw error;
  }
}
