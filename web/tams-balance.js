// 只读官方账户余额；不做校准、本地扣减或另建账本。
function creditLabel(value) {
  if (!["string", "number"].includes(typeof value)) return "未知";
  const text = String(value);
  return /^-?\d+(?:\.\d+)?$/.test(text) && text.length <= 120 && Number.isFinite(Number(text)) ? text + " 点" : "未知";
}

function node(tag, cls, text) {
  const result = document.createElement(tag);
  if (cls) result.className = cls;
  if (text !== undefined) result.textContent = text;
  return result;
}

export function createTamsBalancePanel({ api, getProvider, getSavedProvider, isSaving }) {
  const element = node("section", "field wide tams-balance");
  element.dataset.tamsBalance = "1";
  const heading = node("label", "", "官方余额");
  const value = node("strong", "", "尚未查询");
  value.dataset.balanceValue = "1";
  const timestamp = node("div", "hint", "来源：TAMS 官方管理接口；不是充值额或本地估算。 ");
  timestamp.dataset.balanceTime = "1";
  const usage = node("div", "hint", "最近一次上游消耗：未知");
  usage.dataset.balanceUsage = "1";
  const message = node("div", "hint");
  message.setAttribute("role", "status");
  message.dataset.balanceMessage = "1";
  const button = node("button", "btn small ghost", "查询官方余额");
  button.type = "button";
  button.dataset.action = "tams-query-balance";
  const help = node("div", "hint", "网页登录 Token 过期需手动更新。接口可能稍后才显示最新消费。 ");
  element.append(heading, value, timestamp, usage, message, button, help);

  let disposed = false, pending = null, abortTimer = 0, serial = 0, last = null;
  function account() {
    const provider = getProvider(), saved = getSavedProvider();
    if (!provider || !saved || saved.template_key !== "tensorart_tams") return { ready: false, dirty: false, id: "" };
    const keys = ["id", "template_key", "balance_app_id", "balance_login_token"];
    const dirty = keys.some(key => (provider[key] || "") !== (saved[key] || ""));
    return { ready: Boolean(saved.balance_app_id && saved.balance_login_token), dirty, id: saved.id };
  }
  function cancelRead() {
    serial += 1;
    pending?.abort();
    pending = null;
    window.clearTimeout(abortTimer);
  }
  function allowed() {
    const current = account();
    return !disposed && element.isConnected && document.visibilityState !== "hidden" && current.ready && !current.dirty && !isSaving();
  }
  function syncAccount() {
    if (disposed) return;
    const current = account();
    button.disabled = !current.ready || current.dirty || isSaving() || Boolean(pending);
    button.textContent = pending ? "读取中…" : "查询官方余额";
    heading.textContent = current.dirty && last ? "上次已保存账户余额" : "官方余额";
    if (current.dirty) message.textContent = "账户信息尚未保存，请先保存；已暂停旧账户查询。";
    else if (!current.ready) message.textContent = "填写并保存应用 ID 和网页登录 Token 后可查询；不影响生成。";
    else if (isSaving()) message.textContent = "保存期间暂停读取余额。";
    else if (last?.error) message.textContent = last.error;
    else message.textContent = "";
    if (!allowed() && pending) cancelRead();
  }
  function paint(result) {
    last = result;
    value.textContent = result.balance == null ? "尚未查询" : creditLabel(result.balance);
    const queried = typeof result.queried_at === "number" && result.queried_at > 0;
    timestamp.textContent = queried
      ? "官方余额查询于 " + new Date(result.queried_at * 1000).toLocaleString() + (result.error || result.stale ? "（上次值，需刷新）" : "")
      : "来源：TAMS 官方管理接口；尚无有效查询结果。";
    usage.textContent = "最近一次上游消耗：" + creditLabel(result.last_usage?.credits);
    syncAccount();
  }
  async function read(force) {
    if (!allowed() || pending) return;
    const id = account().id, request = ++serial;
    const controller = new AbortController();
    pending = controller;
    abortTimer = window.setTimeout(() => controller.abort(), 20000);
    syncAccount();
    try {
      const result = await api("/tams/balance?provider=" + encodeURIComponent(id) + "&refresh=" + (force ? "true" : "false"), {
        signal: controller.signal, timeoutMs: 20000,
      });
      if (disposed || request !== serial || account().dirty || account().id !== id) return;
      if (result.source !== "official_api" || (result.balance != null && creditLabel(result.balance) === "未知")) {
        throw new Error("官方余额响应不符合约定");
      }
      paint(result);
    } catch (error) {
      if (disposed || request !== serial) return;
      paint({ ...(last || {}), error: "余额读取失败，请检查应用 ID、网页登录 Token 和网络；没有把余额改成零。", stale: true });
    } finally {
      if (request === serial) {
        pending = null;
        window.clearTimeout(abortTimer);
        syncAccount();
      }
    }
  }
  button.addEventListener("click", () => read(true));
  document.addEventListener("visibilitychange", syncAccount);
  queueMicrotask(() => {
    syncAccount();
    if (allowed()) read(false);
  });
  return {
    element, syncAccount,
    dispose() {
      disposed = true;
      cancelRead();
      document.removeEventListener("visibilitychange", syncAccount);
    },
  };
}
