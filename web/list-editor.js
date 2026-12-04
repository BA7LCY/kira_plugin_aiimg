// 列表与密钥编辑器；取消不回写，确认时核对当前连接及原凭据归属。

export function createListEditor(ctx) {
  const { state, api, updateTopbar, render, save, selectedProvider, fieldLabel } = ctx;
  const { el, iconNode, toast, toLines, shortText, closeModal, $ } = ctx.ui;
  const replaceModalContents = ctx.ui.replaceModalContents || ((...children) => $("#modal").replaceChildren(...children));
  let listRequestEpoch = 0;


  function listValueItems(value) {
    return toLines(value)
      .map((line) => String(line || "").trim())
      .filter(Boolean);
  }

  // 去掉首尾空白、空行和重复项，仍保留输入顺序。
  function normalizeListItems(items) {
    const seen = new Set();
    const out = [];
    for (const raw of items || []) {
      const text = String(raw ?? "").trim();
      if (!text || seen.has(text)) continue;
      seen.add(text);
      out.push(text);
    }
    return out;
  }

  function listSummaryField(options) {
    const wrap = el("div", { class: "field wide" });
    wrap.append(
      el(
        "div",
        { class: "field-head" },
        el("label", {}, options.label || options.title),
        el(
          "button",
          {
            class: "btn small ghost",
            type: "button",
            "data-action": "list-edit",
            "data-list-target": options.target,
            "data-list-title": options.title,
          },
          iconNode(options.items.length ? "edit" : "plus"),
          options.items.length ? `编辑（${options.items.length}）` : "添加"
        )
      )
    );
    const row = el("div", { class: "preset-row" });
    if (!options.items.length) {
      row.append(el("span", { class: "hint" }, "还没有一项"));
    } else {
      options.items.slice(0, 3).forEach((text) => {
        row.append(el("span", { class: "chip", title: text }, shortText(text, 18)));
      });
      if (options.items.length > 3) {
        row.append(el("span", { class: "chip chip-more" }, `+${options.items.length - 3}`));
      }
    }
    wrap.append(row);
    if (options.hint) wrap.append(el("div", { class: "hint" }, options.hint));
    return wrap;
  }

  function listField(sectionKey, field, item, value) {
    const label = item.name || fieldLabel(field);
    return listSummaryField({
      label,
      title: label.endsWith("列表") ? label : `${label}列表`,
      hint: item.hint || "",
      items: listValueItems(value),
      target: `section:${sectionKey}:${field}`,
    });
  }

  function maskKey(value) {
    const text = String(value || "").trim();
    if (!text) return "";
    if (text.includes("…")) return text;
    if (text.length >= 20) return `${text.slice(0, 4)}…${text.slice(-4)}`;
    if (text.length >= 9) return `${text.slice(0, 2)}…${text.slice(-2)}`;
    return "…";
  }

  function providerKeysField(provider) {
    const items = (Array.isArray(provider.api_keys) ? provider.api_keys : [])
      .map((key) => maskKey(key))
      .filter(Boolean);
    return listSummaryField({
      label: fieldLabel("api_keys"),
      title: `${fieldLabel("api_keys")}列表`,
      hint: "多把密钥轮流使用，被服务商拒绝的那把会暂时停用。",
      items,
      target: "provider:api_keys",
    });
  }

  async function providerFullKeys(providerId) {
    const data = await api("/provider_keys", {
      method: "POST",
      body: JSON.stringify({ id: providerId }),
    });
    if (!data || data.ok === false) {
      throw new Error((data && data.error) || "读取密钥失败");
    }
    return normalizeListItems(data.keys || []);
  }

  async function openListEditorFor(target, title) {
    const requestEpoch = ++listRequestEpoch;
    const parts = String(target || "").split(":");
    if (parts[0] === "section") {
      const [, sectionKey, field] = parts;
      if (!sectionKey || !field) return;
      state.config[sectionKey] = state.config[sectionKey] || {};
      openListEditor({
        title,
        items: listValueItems(state.config[sectionKey][field]),
        onConfirm: (draft) => {
          state.config[sectionKey][field] = draft.join("\n");
          render();
          updateTopbar();
        },
      });
      return;
    }
    if (parts[0] === "provider") {
      const provider = selectedProvider();
      const field = parts[1];
      if (!provider || !field) return;
      const localItems = (
        Array.isArray(provider[field]) ? provider[field] : listValueItems(provider[field])
      ).map((item) => String(item || "").trim());
      let items = localItems;
      const savedId = state.providerSavedIds.get(provider);
      const providerId = provider.id;
      const draftSnapshot = JSON.stringify(provider);
      const modal = $("#modal");
      const modalContent = modal.firstElementChild;
      const modelRequestId = state.modelRequestId;
      const selectionEpoch = state.modelSelectionEpoch;
      // 连接草稿、保存归属和目的地必须仍是请求发起时那一份。
      const destinationCurrent = () => requestEpoch === listRequestEpoch &&
        selectedProvider() === provider && (state.config.providers || []).includes(provider) &&
        provider.id === providerId && state.providerSavedIds.get(provider) === savedId &&
        state.modelSelectionEpoch === selectionEpoch && JSON.stringify(provider) === draftSnapshot;
      if (field === "api_keys" && savedId) {
        // 只有本地列表仍是掩码时才向服务端要完整密钥。用户已经敲了新密钥
        // 或改过列表时，本地内容更新，不能被旧的服务端值盖回去。
        const untouched = localItems.every((item) => item.includes("…"));
        if (untouched) {
          try {
            items = await providerFullKeys(savedId);
          } catch (error) {
            if (!destinationCurrent() || modal.firstElementChild !== modalContent || state.modelRequestId !== modelRequestId) return;
            toast(String(error.message || error), "error");
            return;
          }
        }
      }
      if (!destinationCurrent() || modal.firstElementChild !== modalContent || state.modelRequestId !== modelRequestId) return;
      openListEditor({
        title,
        secret: field === "api_keys",
        items,
        onConfirm: (draft) => {
          // 确认也是异步交互的落点；迟到的旧弹窗不能覆盖后来编辑的新草稿。
          if (!destinationCurrent()) return;
          provider[field] = draft;
          render();
          updateTopbar();
        },
      });
    }
  }

  function openListEditor(options) {
    const modal = $("#modal");
    replaceModalContents();
    const draft = normalizeListItems(options.items);
    // 粘贴重开编辑器时仍保留最初列表，用于取消和未改动判断。
    const original = normalizeListItems(options.original ?? options.items);
    const secret = Boolean(options.secret);
    const card = el("div", { class: "modal-shell narrow" });
    const countChip = el("span", { class: "chip count" }, `${draft.length} 项`);
    card.append(
      el(
        "div",
        { class: "modal-head" },
        el("h3", { class: "modal-title" }, options.title || "列表"),
        countChip,
        el("span", { class: "spacer" }),
        el(
          "button",
          { class: "icon-btn", type: "button", "data-action": "modal-close", title: "关闭" },
          iconNode("close")
        )
      )
    );
    const body = el("div", { class: "modal-body" });
    const addInput = el("input", {
      type: secret ? "password" : "text",
      class: "compose-input",
      placeholder: secret ? "输入密钥后按回车添加" : "输入一项后按回车添加",
      spellcheck: "false",
      autocomplete: "off",
    });
    const addButton = el(
      "button",
      { class: "compose-send", type: "button", title: "添加到列表" },
      iconNode("plus")
    );
    addButton.disabled = true;
    body.append(el("div", { class: "compose" }, addInput, addButton));
  
    const grid = el("div", { class: "entry-grid" });
    body.append(grid);
  
    const secretEntry = (text, index) => {
      const field = el("div", { class: "secret-field" });
      const input = el("input", {
        type: "password",
        class: "secret-input",
        spellcheck: "false",
        autocomplete: "off",
      });
      input.value = text;
      input.addEventListener("input", () => {
        draft[index] = input.value;
      });
      const toggle = el(
        "button",
        {
          class: "secret-toggle",
          type: "button",
          title: "显示密钥",
          "aria-label": "显示密钥",
        },
        iconNode("eye")
      );
      toggle.addEventListener("click", () => {
        const hidden = input.type === "password";
        input.type = hidden ? "text" : "password";
        toggle.title = hidden ? "隐藏密钥" : "显示密钥";
        toggle.setAttribute("aria-label", toggle.title);
        toggle.replaceChildren(iconNode(hidden ? "eye-off" : "eye"));
      });
      field.append(input, toggle);
      return field;
    };
  
    const paint = (scrollToEnd = false) => {
      countChip.textContent = `${draft.length} 项`;
      grid.replaceChildren();
      if (!draft.length) {
        grid.append(
          el(
            "div",
            { class: "entry-hollow" },
            el("span", { class: "entry-hollow-title" }, "还没有任何一项"),
            el("span", { class: "entry-hollow-tip" }, "敲回车添加，或者用下面的批量粘贴一次贴进来")
          )
        );
        return;
      }
      draft.forEach((text, index) => {
        const row = el("div", { class: secret ? "entry entry-secret" : "entry" });
        if (secret) {
          row.append(secretEntry(text, index));
        } else {
          row.append(el("span", { class: "entry-no" }, String(index + 1).padStart(2, "0")));
          row.append(el("span", { class: "entry-text", title: text }, text));
        }
        const remove = el(
          "button",
          { class: "entry-drop", type: "button", title: "删除这一项" },
          iconNode("trash")
        );
        remove.addEventListener("click", () => {
          draft.splice(index, 1);
          paint();
        });
        row.append(remove);
        grid.append(row);
      });
      // 新行位于列表底部，添加后滚动到该行。
      if (scrollToEnd) grid.scrollTop = grid.scrollHeight;
    };
  
    const addCurrent = () => {
      const text = String(addInput.value || "").trim();
      if (!text) return;
      if (!draft.includes(text)) draft.push(text);
      addInput.value = "";
      addButton.disabled = true;
      paint(true);
      addInput.focus();
    };
    addInput.addEventListener("input", () => {
      addButton.disabled = !String(addInput.value || "").trim();
    });
    addInput.addEventListener("keydown", (event) => {
      if (event.key !== "Enter") return;
      event.preventDefault();
      addCurrent();
    });
    addButton.addEventListener("click", addCurrent);
  
    const reopen = (lines) => {
      const next = normalizeListItems([...draft, ...(lines || [])]);
      openListEditor({
        ...options,
        items: next,
        original,
        scrollToEnd: Boolean(lines && lines.length),
      });
    };
    const importButton = el(
      "button",
      { class: "btn small ghost", type: "button", "data-action": "list-import" },
      iconNode("copy"),
      "批量粘贴"
    );
    importButton.addEventListener("click", () =>
      openListImport({ onImport: reopen, onCancel: () => reopen() })
    );
  
    body.append(
      el(
        "div",
        { class: "modal-actions" },
        importButton,
        el("span", { class: "spacer" }),
        el("button", { class: "btn small ghost", type: "button", "data-action": "modal-close" }, "取消"),
        el(
          "button",
          { class: "btn small", type: "button", "data-action": "list-save" },
          iconNode("check"),
          "保存"
        )
      )
    );
    card.append(body);
    modal.append(card);
    modal.classList.remove("hidden");
    // 没改动的列表直接关闭，不回写原值。
    const save = () => {
      if (modal.firstElementChild !== card || modal.classList.contains("hidden")) return;
      const clean = normalizeListItems(draft);
      const untouched =
        clean.length === original.length && clean.every((text, index) => text === original[index]);
      closeModal();
      if (!untouched) options.onConfirm(clean);
    };
    card.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      event.stopPropagation();
      closeModal();
    });
    card.querySelector("[data-action='list-save']").addEventListener("click", save);
    paint(Boolean(options.scrollToEnd));
    addInput.focus();
  }

  function openListImport(options) {
    const modal = $("#modal");
    replaceModalContents();
    const card = el("div", { class: "modal-shell narrow" });
    const closeButton = el(
      "button",
      { class: "icon-btn", type: "button", title: "关闭" },
      iconNode("close")
    );
    closeButton.addEventListener("click", () => options.onCancel());
    card.append(
      el(
        "div",
        { class: "modal-head" },
        el("h3", { class: "modal-title" }, "批量粘贴"),
        el("span", { class: "spacer" }),
        closeButton
      )
    );
    const body = el("div", { class: "modal-body" });
    const area = el("textarea", {
      rows: "10",
      class: "paste-area",
      placeholder: "第一项\n第二项\n第三项",
      spellcheck: "false",
    });
    const countLabel = el("span", { class: "paste-count" }, "0 项");
    body.append(
      el(
        "div",
        { class: "paste-shell" },
        el(
          "div",
          { class: "paste-head" },
          el("span", { class: "paste-label" }, "每行一项"),
          countLabel
        ),
        area
      )
    );
    body.append(
      el(
        "p",
        { class: "hint paste-tip" },
        "空行会自动跳过，重复的也不会重复添加。Ctrl / ⌘ + Enter 直接导入。"
      )
    );
    const importButton = el(
      "button",
      { class: "btn small", type: "button", "data-action": "list-import-save" },
      iconNode("check"),
      "导入"
    );
    importButton.disabled = true;
    const cancelButton = el("button", { class: "btn small ghost", type: "button" }, "取消");
    cancelButton.addEventListener("click", () => options.onCancel());
    body.append(
      el("div", { class: "modal-actions" }, el("span", { class: "spacer" }), cancelButton, importButton)
    );
    const readLines = () =>
      String(area.value || "")
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter(Boolean);
    const commit = () => {
      const lines = readLines();
      if (!lines.length) return;
      options.onImport(lines);
    };
    area.addEventListener("input", () => {
      const count = readLines().length;
      countLabel.textContent = `${count} 项`;
      importButton.disabled = count === 0;
    });
    importButton.addEventListener("click", commit);
    card.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        event.stopPropagation();
        options.onCancel();
        return;
      }
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        commit();
      }
    });
    card.append(body);
    modal.append(card);
    modal.classList.remove("hidden");
    area.focus();
  }

  function handleListEditorAction(button) {
    const action = button.dataset.action;
    if (action === "list-edit") {
      openListEditorFor(button.dataset.listTarget || "", button.dataset.listTitle || "");
      return true;
    }
    return false;
  }

  return { listValueItems, normalizeListItems, listSummaryField, listField, maskKey, providerKeysField, providerFullKeys, openListEditorFor, openListEditor, openListImport, handleListEditorAction };
}
