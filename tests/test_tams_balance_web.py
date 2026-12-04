"""使用确定性的 DOM 与只读 API 模拟对象检查生产余额面板。"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).parents[1] / "web"
_NODE = r"""
const assert = require("node:assert/strict");
const data = JSON.parse(require("fs").readFileSync(0, "utf8"));
(async () => {
  const { createTamsBalancePanel } = await import("data:text/javascript;base64," + Buffer.from(data.module_source).toString("base64"));
  class Element {
    constructor(tag) { this.tag = tag; this.dataset = {}; this.children = []; this.handlers = {}; this.attributes = {}; this.isConnected = true; }
    setAttribute(key, value) { this.attributes[key] = value; }
    append(...children) { this.children.push(...children); }
    addEventListener(key, callback) { this.handlers[key] = callback; }
  }
  const intervals = new Map(), timeouts = new Map(), listeners = new Map();
  let next = 0;
  global.window = {
    setInterval(fn, ms) { const id = ++next; intervals.set(id, { fn, ms }); return id; },
    clearInterval(id) { intervals.delete(id); },
    setTimeout(fn, ms) { const id = ++next; timeouts.set(id, { fn, ms }); return id; },
    clearTimeout(id) { timeouts.delete(id); },
  };
  global.document = {
    visibilityState: "visible", createElement: tag => new Element(tag),
    addEventListener(key, callback) { listeners.set(key, callback); },
    removeEventListener(key, callback) { if (listeners.get(key) === callback) listeners.delete(key); },
  };
  const original = { id: "tams", template_key: "tensorart_tams", balance_app_id: "12345", balance_login_token: "masked-test-token" };
  let provider = { ...original }, saved = { ...original }, busy = false;
  if (data.mode === "missing") provider = saved = { ...original, balance_app_id: "", balance_login_token: "" };
  const calls = [];
  const snapshot = (balance = "100", updates = {}) => ({ source: "official_api", configured: true, balance,
    queried_at: 1700000000, stale: false, error: "", last_usage: { credits: "0.4" }, ...updates });
  let behavior = () => Promise.resolve(snapshot());
  const panel = createTamsBalancePanel({
    api(path, options) { calls.push({ path, options }); return behavior(); },
    getProvider: () => provider, getSavedProvider: () => saved, isSaving: () => busy,
  });
  const get = name => panel.element.children.find(child => child.dataset[name]);
  const button = panel.element.children.find(child => child.tag === "button");
  async function flush() { for (let i = 0; i < 12; i++) await Promise.resolve(); }
  await flush();
  if (data.mode === "missing") {
    assert.equal(calls.length, 0); assert.equal(intervals.size, 0); assert.equal(button.disabled, true);
    assert.match(get("balanceMessage").textContent, /填写并保存/);
  } else if (data.mode !== "lifecycle") {
    behavior = () => Promise.resolve({ ...snapshot(), balance: data.balance, source: data.source || "official_api" });
    await button.handlers.click();
    assert.equal(get("balanceValue").textContent, "100 点");
    assert.match(get("balanceMessage").textContent, /没有把余额改成零/);
    assert.match(get("balanceTime").textContent, /上次值/);
  } else {
    assert.equal(calls.length, 1); assert.equal(get("balanceValue").textContent, "100 点");
    assert.equal(intervals.size, 0);
    const beforePassiveSync = calls.length;
    for (let i = 0; i < 5; i++) panel.syncAccount();
    assert.equal(calls.length, beforePassiveSync);
    behavior = () => Promise.resolve(snapshot("99.6"));
    await button.handlers.click();
    assert.equal(get("balanceValue").textContent, "99.6 点");
    assert.match(calls.at(-1).path, /refresh=true$/);
    behavior = () => Promise.resolve(snapshot("87.25"));
    await button.handlers.click();
    assert.equal(get("balanceValue").textContent, "87.25 点");
    assert.match(calls.at(-1).path, /refresh=true$/);
    let resolveLate;
    behavior = () => new Promise(resolve => { resolveLate = resolve; });
    const late = button.handlers.click(); await flush();
    const pending = calls.at(-1).options.signal;
    provider = { ...original, balance_app_id: "999" }; panel.syncAccount();
    assert.equal(pending.aborted, true); assert.equal(intervals.size, 0);
    assert.match(panel.element.children[0].textContent, /上次已保存账户/);
    provider = { ...original }; panel.syncAccount();
    resolveLate(snapshot("1")); await late;
    assert.equal(get("balanceValue").textContent, "87.25 点");
    behavior = () => Promise.reject(new Error("foreign-error-secret-test-token"));
    await button.handlers.click();
    assert.equal(get("balanceValue").textContent, "87.25 点");
    assert.match(get("balanceTime").textContent, /上次值/);
    assert.ok(!get("balanceMessage").textContent.includes("foreign-error-secret"));
    busy = true; panel.syncAccount();
    assert.equal(intervals.size, 0); assert.equal(button.disabled, true);
    busy = false; panel.syncAccount(); assert.equal(button.disabled, false); assert.equal(intervals.size, 0);
    document.visibilityState = "hidden"; listeners.get("visibilitychange")(); assert.equal(intervals.size, 0);
    const beforeVisibilityChange = calls.length;
    document.visibilityState = "visible"; listeners.get("visibilitychange")(); assert.equal(intervals.size, 0);
    assert.equal(calls.length, beforeVisibilityChange);
    behavior = () => new Promise(resolve => { resolveLate = resolve; });
    const leaving = button.handlers.click(); await flush();
    const leavingSignal = calls.at(-1).options.signal;
    panel.dispose(); assert.equal(leavingSignal.aborted, true);
    resolveLate(snapshot("0")); await leaving;
    assert.equal(get("balanceValue").textContent, "87.25 点");
  }
  panel.dispose();
  assert.equal(intervals.size, 0); assert.equal(timeouts.size, 0); assert.equal(listeners.size, 0);
  for (const call of calls) {
    assert.ok(call.path.startsWith("/tams/balance?provider=tams&refresh="));
    assert.equal(call.options.method, undefined); assert.equal(call.options.body, undefined);
    assert.equal(call.options.timeoutMs, 20000); assert.ok(call.options.signal instanceof AbortSignal);
    assert.ok(!call.path.includes("token"));
  }
  console.log(JSON.stringify({ passed: true, read_calls: calls.length }));
})().catch(error => { console.error(error.stack); process.exitCode = 1; });
"""


def run_panel(mode, **values):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is unavailable")
    payload = {"module_source": (WEB / "tams-balance.js").read_text(encoding="utf-8"), "mode": mode, **values}
    result = subprocess.run([node, "-e", _NODE], input=json.dumps(payload), text=True,
                            capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_official_panel_has_no_periodic_reads_cancels_stale_responses_and_stops_on_leave():
    assert run_panel("lifecycle")["passed"]


def test_unconfigured_account_does_not_query_or_poll():
    assert run_panel("missing")["read_calls"] == 0


@pytest.mark.parametrize("balance,source", [(False, "official_api"), ({}, "official_api"),
                                          ("NaN", "official_api"), ("<b>100</b>", "official_api"),
                                          ("0", "local_estimate")])
def test_invalid_or_nonofficial_response_preserves_previous_value(balance, source):
    assert run_panel("invalid", balance=balance, source=source)["passed"]
