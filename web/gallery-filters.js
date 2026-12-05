// 图库查询的纯字段快照、请求身份和 ZIP 校验；DOM、传输及提示由调用方注入。
export function galleryFilterSnapshot(values = {}) {
  return Object.freeze({
    galleryQuery: String(values.galleryQuery ?? "").trim(),
    galleryKind: ["image", "selfie", "video"].includes(values.galleryKind) ? values.galleryKind : "",
    galleryTab: values.galleryTab === "fav" ? "fav" : "all",
    gallerySort: values.gallerySort === "old" ? "old" : "new",
    galleryModel: String(values.galleryModel ?? ""),
    galleryDateFrom: String(values.galleryDateFrom ?? ""),
    galleryDateTo: String(values.galleryDateTo ?? ""),
    galleryBatch: String(values.galleryBatch ?? ""),
  });
}

// 日期和批次只有显式提交才生效；即时切换只携带上次成功的这三个字段。
export function galleryImmediateSnapshot(draft, applied) {
  return galleryFilterSnapshot({ ...draft,
    galleryDateFrom: applied?.galleryDateFrom || "",
    galleryDateTo: applied?.galleryDateTo || "",
    galleryBatch: applied?.galleryBatch || "",
  });
}

export function galleryClearFilterSnapshot(values) {
  return galleryFilterSnapshot({ gallerySort: values.gallerySort });
}

export function galleryQueryParams(state, page = null, GALLERY_PAGE = 60) {
  const wanted = Math.max(1, Math.floor(Number(page) || 1));
  const params = page === null ? new URLSearchParams() : new URLSearchParams({
    offset: String((wanted - 1) * GALLERY_PAGE),
    limit: String(GALLERY_PAGE),
  });
  if (state.galleryQuery) params.set("q", state.galleryQuery);
  if (state.galleryKind) params.set("kind", state.galleryKind);
  if (state.galleryTab === "fav") params.set("favorite", "1");
  params.set("sort", state.gallerySort);
  if (state.galleryDateFrom) params.set("date_from", state.galleryDateFrom);
  if (state.galleryDateTo) params.set("date_to", state.galleryDateTo);
  if (state.galleryBatch) params.set("batch", state.galleryBatch);
  // 空串表示全部；非空的模型和批次必须按历史原值发送，不能 trim 或拆词。
  if (state.galleryModel) params.set("model", state.galleryModel);
  return params;
}

export function galleryFilterIdentity(values) {
  const params = galleryQueryParams(galleryFilterSnapshot(values));
  params.delete("sort");
  return params.toString();
}

function validCalendarDay(value) {
  if (!value) return true;
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(value);
  if (!match) return false;
  const [, yearText, monthText, dayText] = match;
  const year = Number(yearText), month = Number(monthText), day = Number(dayText);
  if (year < 1 || month < 1 || month > 12 || day < 1) return false;
  const leap = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
  const days = [31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  return day <= days[month - 1];
}

export function galleryFilterError(values) {
  if (!validCalendarDay(values.galleryDateFrom) || !validCalendarDay(values.galleryDateTo)) {
    return "日期不正确，请选择有效的年、月、日";
  }
  if (values.galleryDateFrom && values.galleryDateTo && values.galleryDateFrom > values.galleryDateTo) {
    return "起始日期不能晚于结束日期";
  }
  return "";
}

export function createGalleryQueryController({ request, isCurrent, onSuccess, onState, pageSize = 60 }) {
  let revision = 0;
  let pending = null;
  let applied = null;
  const notify = value => onState?.(value);

  function cancel() {
    revision += 1;
    const previous = pending;
    pending = null;
    previous?.controller.abort();
  }

  function load(values, page = 1, destination) {
    const filters = galleryFilterSnapshot(values);
    const error = galleryFilterError(filters);
    if (error) {
      cancel();
      if (isCurrent(destination)) notify({ status: "error", error, filters });
      return Promise.resolve({ status: "error", error });
    }
    const key = galleryQueryParams(filters, page, pageSize).toString();
    if (pending?.key === key && pending.destination === destination && isCurrent(destination)) return pending.promise;
    cancel();
    const ticket = { key, destination, revision, controller: new AbortController(), promise: null };
    let finish, fail;
    ticket.promise = new Promise((resolve, reject) => { finish = resolve; fail = reject; });
    pending = ticket;
    const current = () => pending === ticket && ticket.revision === revision && isCurrent(destination);
    notify({ status: "loading", error: "", filters });

    async function execute() {
      let wanted = Math.max(1, Math.floor(Number(page) || 1));
      try {
        while (current()) {
          const params = galleryQueryParams(filters, wanted, pageSize);
          const data = await request("/gallery?" + params.toString(), { signal: ticket.controller.signal });
          if (!current()) return { status: "stale" };
          if (data?.ok === false) throw new Error(data.error || "图库没有读取成功");
          const total = Number(data?.total);
          if (!Array.isArray(data?.items) || data.total == null || data.total === "" || !Number.isSafeInteger(total) || total < 0) {
            throw new Error("图库响应不完整，请稍后重试");
          }
          const pages = Math.max(1, Math.ceil(total / pageSize));
          if (wanted > pages && !data.items.length) {
            // 末页缩短只改当前请求的目标；最终页成功前不写 applied、页码或总数。
            wanted = pages;
            continue;
          }
          const previous = applied;
          const reply = { items: data.items, total, page: Math.min(wanted, pages), filters };
          applied = filters;
          try {
            onSuccess?.(reply, previous);
          } catch (error) {
            applied = previous;
            throw error;
          }
          notify({ status: "ready", error: "", filters });
          return { status: "ready", ...reply };
        }
        return { status: "stale" };
      } catch (error) {
        if (!current()) return { status: "stale" };
        const message = String(error?.message || error);
        notify({ status: "error", error: message, filters });
        return { status: "error", error: message };
      } finally {
        if (pending === ticket) pending = null;
      }
    }
    execute().then(finish, fail);
    return ticket.promise;
  }

  return { load, cancel, get applied() { return applied; }, get pending() { return pending; } };
}

export async function readGalleryArchive(response) {
  const contentType = (response.headers.get("content-type") || "").toLowerCase();
  if (contentType.includes("json")) {
    const data = await response.json().catch(() => null);
    const detail = data && (data.error || data.detail || data.message);
    throw new Error(typeof detail === "string" ? detail : "导出没有成功（" + response.status + "）");
  }
  if (!response.ok) throw new Error("导出没有成功（" + response.status + "）");
  if (!contentType.includes("application/zip")) throw new Error("导出响应不是 ZIP，请确认登录状态后重试");
  const archive = await response.blob();
  if (!archive.size) throw new Error("导出压缩包为空，请重试");
  const header = new Uint8Array(await archive.slice(0, 4).arrayBuffer());
  const signature = header[0] === 80 && header[1] === 75 &&
    ((header[2] === 3 && header[3] === 4) || (header[2] === 5 && header[3] === 6) || (header[2] === 7 && header[3] === 8));
  if (!signature) throw new Error("导出正文不是有效的 ZIP，请重试");
  const disposition = response.headers.get("content-disposition") || "";
  const extended = disposition.match(/filename\*=UTF-8''([^;]+)/i);
  const ordinary = disposition.match(/filename="?([^";]+)"?/i);
  let filename = ordinary?.[1] || "aiimg-gallery.zip";
  if (extended) {
    try { filename = decodeURIComponent(extended[1]); } catch { /* 损坏的扩展文件名退回普通文件名。 */ }
  }
  filename = filename.split(/[\\/]/).pop().replace(/[\x00-\x1f\x7f]/g, "").trim() || "aiimg-gallery.zip";
  return { archive, filename };
}
