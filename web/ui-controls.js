// 公共 DOM、输入值和弹窗控件；只保留界面临时状态，不复制配置或 JSON 草稿。
import { parseTamsJSONC } from "./tams-template.js";

const TEXTAREA_MIN = 74;
const TEXTAREA_MAX = 320;

export function createUiControls(ctx) {
  const { state, icon } = ctx;
  const $ = (selector, root = document) => root.querySelector(selector);
  let toastTimer = 0;
  let modalDismiss = null;

  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "class") node.className = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const child of children) {
      if (child === null || child === undefined) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  function iconNode(name, cls) {
    return icon(name, cls);
  }

  function confirmAction(message) {
    // Kira 的插件页位于受限 iframe 内；优先使用同源父页面的确认框，避免本页确认框被忽略。
    try {
      if (window.top && window.top !== window) return window.top.confirm(message);
    } catch (error) {
      // 父页面不同源时，退回当前页面的确认框。
    }
    return window.confirm(message);
  }

  function toast(message, tone = "info") {
    const node = $("#toast");
    node.textContent = message;
    node.className = `toast show${tone === "error" ? " error" : ""}`;
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => {
      node.className = "toast";
    }, tone === "error" ? 6000 : 2600);
  }

  function toLines(value) {
    if (Array.isArray(value)) {
      return value.map((entry) => String(entry ?? "").trim()).filter(Boolean);
    }
    return String(value ?? "")
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean);
  }

  function shortText(text, limit = 20) {
    const value = String(text || "");
    return value.length > limit ? `${value.slice(0, limit)}…` : value;
  }

  // 文本框按内容增高，长草稿不困在固定高度里。
  function fitTextarea(area) {
    if (!area || !area.isConnected) return;
    area.style.height = "auto";
    const wanted = area.scrollHeight + 2;
    area.style.height = `${Math.min(Math.max(wanted, TEXTAREA_MIN), TEXTAREA_MAX)}px`;
    area.style.overflowY = wanted > TEXTAREA_MAX ? "auto" : "hidden";
  }

  function fitTextareas(root) {
    for (const area of (root || document).querySelectorAll("textarea[data-autosize]")) {
      fitTextarea(area);
    }
  }

  function readControl(control, kind) {
    if (kind === "bool") return control.checked;
    if (kind === "int") {
      const value = Number.parseInt(control.value, 10);
      return Number.isNaN(value) ? 0 : value;
    }
    if (kind === "float") {
      const value = Number.parseFloat(control.value);
      return Number.isNaN(value) ? 0 : value;
    }
    if (kind === "list") {
      return control.value
        .split("\n")
        .map((line) => line.trim())
        .filter(Boolean);
    }
    if (kind === "keys") {
      return control.value
        .split("\n")
        .map((line) => line.trim())
        .filter(Boolean);
    }
    if (kind === "json" || kind === "jsonc") {
      const text = control.value.trim();
      if (!text) {
        control.style.borderColor = "";
        control.dataset.invalidJson = "";
        control.__lastGood = {};
        return {};
      }
      let parsed = null;
      try {
        parsed = kind === "jsonc" ? parseTamsJSONC(text) : JSON.parse(text);
      } catch {
        parsed = null;
      }
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        control.style.borderColor = "";
        control.dataset.invalidJson = "";
        control.__lastGood = parsed;
        return parsed;
      }
      // 少一个逗号不能悄悄变成「保存成空对象」：标红并拦住保存，直到改对为止。
      control.style.borderColor = "var(--danger)";
      control.dataset.invalidJson = "1";
      return control.__lastGood || {};
    }
    return control.value;
  }

  // 只释放旧详情媒体再替换内容；不更改模型请求代次或询问的答复流程。
  function replaceModalContents(...children) {
    const modal = $("#modal");
    try {
      ctx.disposeModalMedia?.(modal);
    } catch (error) {
      /* 媒体释放尽力而为，意外失败不能阻塞弹窗替换及等待方答复。 */
    }
    modal.replaceChildren(...children);
  }

  function closeModal() {
    state.modelRequestId = (state.modelRequestId || 0) + 1;
    const modal = $("#modal");
    const dismiss = modalDismiss;
    modalDismiss = null;
    modal.classList.add("hidden");
    replaceModalContents();
    // 从外部关闭弹窗也必须答复等待方，避免导航一直悬挂。
    if (dismiss) dismiss();
  }

  function askUnsaved() {
    return new Promise((resolve) => {
      const modal = $("#modal");
      replaceModalContents();
      let settled = false;
      const finish = (choice) => {
        if (settled) return;
        settled = true;
        modalDismiss = null;
        closeModal();
        resolve(choice);
      };
      // Esc、关闭按钮和背景点击都表示取消；不丢草稿，也不执行尚未确认的导航。
      modalDismiss = () => finish("stay");
      const card = el("div", { class: "modal-card unsaved-card" });
      card.append(
        el(
          "div",
          { class: "modal-head" },
          el("h3", { class: "modal-title" }, "还没保存"),
          el("span", { class: "spacer" }),
          el(
            "button",
            { class: "icon-btn", type: "button", "data-unsaved": "stay", title: "关闭" },
            iconNode("close")
          )
        ),
        el("p", { class: "modal-text" }, "还有未保存的配置或参数草稿（含其他页签），要先保存吗？"),
        el(
          "div",
          { class: "modal-actions" },
          el(
            "button",
            { class: "btn ghost", type: "button", "data-unsaved": "discard" },
            "不保存"
          ),
          el("button", { class: "btn ghost", type: "button", "data-unsaved": "stay" }, "取消"),
          el("button", { class: "btn primary", type: "button", "data-unsaved": "save" }, "保存")
        )
      );
      card.addEventListener("click", (event) => {
        const button = event.target.closest("[data-unsaved]");
        if (button) finish(button.dataset.unsaved);
      });
      replaceModalContents(card);
      modal.classList.remove("hidden");
    });
  }

  return { $, el, iconNode, confirmAction, toast, toLines, shortText, fitTextarea, fitTextareas, readControl, replaceModalContents, closeModal, askUnsaved };
}
