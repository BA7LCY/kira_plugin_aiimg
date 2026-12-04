// 预设提示词列表与编辑弹窗；不参与图片和视频模型的路由。

export function createPromptPresets(ctx) {
  const { state, render } = ctx;
  const { el, iconNode, toast, toLines, shortText, closeModal, $ } = ctx.ui;
  const replaceModalContents = ctx.ui.replaceModalContents || ((...children) => $("#modal").replaceChildren(...children));


  function parsePresets(value) {
    const items = [];
    for (const raw of toLines(value)) {
      const text = String(raw || "").trim();
      if (!text) continue;
      const index = text.indexOf(":");
      if (index <= 0) continue;
      const name = text.slice(0, index).trim();
      const prompt = text.slice(index + 1).trim();
      if (!name || !prompt) continue;
      items.push({ name, prompt, raw: text });
    }
    return items;
  }

  function presetField(sectionKey, field, item, value) {
    const presets = parsePresets(value);
    const wrap = el("div", { class: "field wide" });
    wrap.append(
      el(
        "div",
        { class: "field-head" },
        el("label", {}, item.name || "预设提示词")
      )
    );
    const row = el("div", { class: "preset-row" });
    if (!presets.length) {
      row.append(el("span", { class: "hint" }, "还没有预设"));
    } else {
      row.append(
        el(
          "span",
          { class: "chip", title: presets[0].prompt },
          `${presets[0].name}:${shortText(presets[0].prompt, 16)}`
        )
      );
      if (presets.length > 1) {
        row.append(el("span", { class: "chip chip-more" }, `+${presets.length - 1}`));
      }
    }
    row.append(
      el(
        "button",
        {
          class: "btn small ghost chip-add",
          type: "button",
          "data-action": "presets-edit",
          "data-section": sectionKey,
          "data-section-field": field,
        },
        iconNode(presets.length ? "edit" : "plus"),
        presets.length ? "编辑" : "添加"
      )
    );
    wrap.append(row);
    if (item.hint) wrap.append(el("div", { class: "hint" }, item.hint));
    return wrap;
  }

  function openPresetEditor(sectionKey, field) {
    const modal = $("#modal");
    replaceModalContents();
    const list = parsePresets(state.config[sectionKey]?.[field] || []);
    const card = el("div", { class: "modal-shell narrow" });
    card.append(
      el(
        "div",
        { class: "modal-head" },
        el("h3", { class: "modal-title" }, "预设提示词"),
        el("span", { class: "spacer" }),
        el(
          "button",
          { class: "icon-btn", type: "button", "data-action": "modal-close", title: "关闭" },
          iconNode("close")
        )
      )
    );
    const body = el("div", { class: "modal-body" });
    const rows = el("div", { class: "preset-rows" });
    const addRow = (name = "", prompt = "") => {
      const row = el("div", { class: "preset-edit-row" });
      row.append(
        el("input", { type: "text", class: "preset-name", value: name, placeholder: "预设名" }),
        el("input", { type: "text", class: "preset-prompt", value: prompt, placeholder: "英文提示词" }),
        el(
          "button",
          { class: "icon-btn danger", type: "button", title: "删除" },
          iconNode("trash")
        )
      );
      row.querySelector("button").addEventListener("click", () => row.remove());
      rows.append(row);
    };
    const addBulkRow = () => {
      const wrap = el("div", { class: "preset-bulk-row" });
      const area = el("textarea", {
        rows: "3",
        class: "preset-bulk",
        placeholder: "每行一个，格式：预设名:英文提示词",
        spellcheck: "false",
      });
      const importButton = el(
        "button",
        { class: "btn small", type: "button", "data-action": "presets-import" },
        iconNode("check"),
        "导入"
      );
      importButton.addEventListener("click", () => {
        const lines = area.value.split(/\r?\n/);
        wrap.remove();
        let added = 0;
        for (const line of lines) {
          const text = String(line || "").trim();
          const index = text.indexOf(":");
          if (index <= 0) continue;
          const name = text.slice(0, index).trim();
          const prompt = text.slice(index + 1).trim();
          if (!name || !prompt) continue;
          addRow(name, prompt);
          added += 1;
        }
        if (!added) toast("没有读到可用的行，格式是 预设名:提示词", "error");
      });
      wrap.append(area, importButton);
      rows.append(wrap);
      area.focus();
    };
    list.forEach((item) => addRow(item.name, item.prompt));
    if (!list.length) addRow();
    body.append(rows);
    body.append(
      el(
        "div",
        { class: "modal-actions" },
        el(
          "button",
          { class: "btn small ghost", type: "button", "data-action": "presets-add-row" },
          iconNode("plus"),
          "添加一行"
        ),
        el(
          "button",
          { class: "btn small ghost", type: "button", "data-action": "presets-bulk" },
          iconNode("copy"),
          "批量添加"
        ),
        el("span", { class: "spacer" }),
        el(
          "button",
          { class: "btn small", type: "button", "data-action": "presets-save" },
          iconNode("check"),
          "保存"
        )
      )
    );
    card.append(body);
    modal.append(card);
    modal.classList.remove("hidden");
    modal.querySelector("[data-action='presets-add-row']").addEventListener("click", () => addRow());
    modal.querySelector("[data-action='presets-bulk']").addEventListener("click", () => addBulkRow());
    modal.querySelector("[data-action='presets-save']").addEventListener("click", () => {
      const lines = [];
      modal.querySelectorAll(".preset-edit-row").forEach((row) => {
        const name = row.querySelector(".preset-name").value.trim();
        const prompt = row.querySelector(".preset-prompt").value.trim();
        if (name && prompt) lines.push(`${name}:${prompt}`);
      });
      state.config[sectionKey][field] = lines.join("\n");
      closeModal();
      render();
    });
  }

  function handlePromptPresetAction(button) {
    const action = button.dataset.action;
    if (action === "presets-edit") {
      openPresetEditor(button.dataset.section, button.dataset.sectionField);
      return true;
    }
    return false;
  }

  return { parsePresets, presetField, openPresetEditor, handlePromptPresetAction };
}
