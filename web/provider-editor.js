// 连接字段与「模型」行编辑器；余额入口沿用原组件，不重写余额或模板业务。
// 连接只留账号、地址、代理、超时/重试/并发/轮询/画幅等通用字段，模型写在行里。
import { ROW_LEVEL_FIELDS, providerModels, newModelRow, rowLabel, rowProblems, MAX_MODELS_DEFAULT } from "./model-presets.js";
import { tamsTemplateText } from "./tams-template.js";
import { createTamsBalancePanel } from "./tams-balance.js";

export function createProviderEditor(ctx) {
  const { state, api, providerRequiredFields, selectedProvider, providerKeysField, renameProvider, render, updateTopbar, providerComplete } = ctx;
  const { el, iconNode, toast, $, readControl } = ctx.ui;
  // 每行「参数」展开状态跟着行对象走，重画、拖动都不会丢。
  const paramsOpen = new WeakMap();
  let dragging = null;

  function fieldMeta(provider, field) {
    const base = state.fields[field] || { label: field, type: "text" };
    const template = (state.templates || []).find((item) => item.key === provider.template_key);
    const override = (template?.field_overrides || {})[field] || {};
    return { ...base, ...override };
  }

  function fieldLabel(name) {
    return state.fields[name]?.label || name;
  }

  function providerInput(provider, field) {
    if (field === "api_keys") return providerKeysField(provider);
    const meta = fieldMeta(provider, field);
    const value = provider[field];
    const wrap = el("div", { class: "field" + (["textarea", "json", "list"].includes(meta.type) ? " wide" : "") });
    const required = providerRequiredFields(provider).includes(field);
    wrap.append(
      el(
        "label",
        {},
        meta.label || fieldLabel(field),
        required ? el("span", { class: "req" }, "必填") : null
      )
    );
    let control;
    if (meta.type === "switch") {
      control = el(
        "label",
        { class: "switch" },
        el("input", {
          type: "checkbox",
          checked: provider[field] === true,
          "data-provider-field": field,
          "data-kind": "bool",
        }),
        el("span", { class: "track" }),
        el("span", {}, provider[field] === true ? "已开启" : "已关闭")
      );
      control.dataset.label = provider[field] === true ? "已开启" : "已关闭";
    } else if (meta.type === "select") {
      control = el(
        "select",
        { "data-provider-field": field, "data-kind": "text" },
        ...(meta.options || []).map((option) =>
          el("option", { value: option, selected: provider[field] === option ? true : false }, option)
        )
      );
    } else if (meta.type === "integer") {
      control = el("input", {
        type: "number",
        value: provider[field] ?? "",
        min: meta.minimum ?? meta.min ?? "",
        max: meta.maximum ?? meta.max ?? "",
        "data-provider-field": field,
        "data-kind": "int",
      });
    } else if (meta.type === "json") {
      const raw = provider[field];
      const text = raw && typeof raw === "object" ? JSON.stringify(raw, null, 2) : "";
      control = el("textarea", {
        "data-provider-field": field,
        "data-kind": "json",
        spellcheck: "false",
        placeholder: meta.example || "",
      });
      control.value = text;
      control.__lastGood = raw && typeof raw === "object" ? raw : {};
      state.jsonDrafts?.restore(control, { scope: "providers", owner: provider.id, field });
    } else if (meta.type === "list") {
      control = el("textarea", {
        "data-provider-field": field,
        "data-kind": "list",
        placeholder: meta.example || "",
      });
      control.value = (Array.isArray(provider[field]) ? provider[field] : []).join("\n");
    } else if (meta.type === "textarea") {
      control = el("textarea", {
        "data-provider-field": field,
        "data-kind": "text",
        placeholder: meta.example || "",
        spellcheck: "false",
      });
      control.value = provider[field] || "";
    } else {
      control = el("input", {
        type: meta.type === "password" ? "password" : "text",
        autocomplete: meta.type === "password" ? "new-password" : undefined,
        value: provider[field] || "",
        "data-provider-field": field,
        "data-kind": "text",
        spellcheck: "false",
      });
    }
    wrap.append(control);
    if (meta.hint) wrap.append(el("div", { class: "hint" }, meta.hint));
    return wrap;
  }

  // 「填入基础模板」只作用于当前展开的这一行参数，不碰连接上的任何字段。
  function fillTamsTemplate(button) {
    const provider = selectedProvider();
    if (!provider || provider.template_key !== "tensorart_tams" || state.saving) return;
    const control = button.closest(".model-row-detail")?.querySelector("textarea[data-model-field='params']");
    if (!control) return;
    try {
      const text = tamsTemplateText(control.value);
      control.value = text;
      control.dispatchEvent(new Event("input", { bubbles: true }));
      toast("基础模板已填入，已有参数保留；请核对后点「保存服务商」");
    } catch (error) {
      toast(String(error.message || "JSONC 不合法，请先修正；模板未填入"), "error");
      control.focus();
    }
  }

  function modelRowReferences(provider, row) {
    const model = String(row?.model ?? "").trim();
    if (!model) return [];
    const found = [];
    for (const [feature, chain] of Object.entries(state.config.chains || {})) {
      if ((chain || []).some((item) => item.provider === provider.id && String(item.model ?? "").trim() === model)) {
        found.push(feature);
      }
    }
    return found;
  }

  function moveModelRow(provider, from, to) {
    // 必须直接操作连接上的数组：providerModels() 只返回一份过滤副本。
    if (!Array.isArray(provider.models)) provider.models = [];
    const rows = provider.models;
    if (!Number.isInteger(from) || from < 0 || from >= rows.length || from === to) return;
    const bounded = Math.max(0, Math.min(rows.length - 1, to));
    if (from === bounded) return;
    const [moved] = rows.splice(from, 1);
    rows.splice(bounded, 0, moved);
    render();
  }

  function addModelRow(provider) {
    if (!Array.isArray(provider.models)) provider.models = [];
    const limit = state.modelRowMeta?.max_models_per_provider || MAX_MODELS_DEFAULT;
    if (provider.models.length >= limit) {
      toast("这个连接的模型数量到上限了（最多 " + limit + " 个）", "error");
      return;
    }
    provider.models.push(newModelRow());
    render();
  }

  function renderModelRows(provider) {
    // 只保留对象行；老数据里混进来的写法在这里顺手丢掉，不显示也不保存。
    provider.models = providerModels(provider);
    const rows = provider.models;
    const tams = provider.template_key === "tensorart_tams";
    const limit = state.modelRowMeta?.max_models_per_provider || MAX_MODELS_DEFAULT;
    const section = el("section", { class: "model-presets" });
    const head = el("div", { class: "model-presets-head" },
      el("h3", {}, "模型目录" + (rows.length ? "（" + rows.length + "）" : "")),
      el("span", { class: "hint" }, "最多 " + limit + " 个"));
    head.append(el("span", { class: "spacer" }));
    head.append(el("button", {
      class: "btn small ghost", type: "button",
      "data-action": "model-row-fetch", "data-provider": provider.id,
      title: "按这个连接的接口地址拉取模型名，勾选后直接加成行",
    }, "获取模型名"));
    section.append(head);
    section.append(el("p", { class: "hint" },
      "每行一个模型：模型 ID 必填；别名只用来点名，留空就按模型 ID 点名。"
      + (tams ? "TAMS 连接可以点行末「参数」单独写这一行的 JSON。" : "")));
    const list = el("div", { class: "model-row-list" });
    if (!rows.length) {
      list.append(el("div", { class: "empty" }, "还没有模型。点上面的「获取模型名」从接口导入，或者点下面「添加模型」手填。"));
    }
    rows.forEach((row, index) => {
      const block = el("div", { class: "model-row-block" });
      const rowNode = el("div", {
        class: "model-row-item",
        "data-model-row": provider.id,
        "data-model-index": String(index),
      });
      const handle = el("span", { class: "drag-handle", draggable: "true", title: "按住拖动排序", "aria-hidden": "true" }, "≡");
      handle.addEventListener("dragstart", (event) => {
        dragging = { providerId: provider.id, index };
        try {
          event.dataTransfer.setData("text/plain", String(index));
          event.dataTransfer.effectAllowed = "move";
        } catch (error) { /* 个别内嵌页面禁止写拖拽数据，按序号兜底 */ }
        rowNode.classList.add("dragging");
      });
      handle.addEventListener("dragend", () => {
        dragging = null;
        rowNode.classList.remove("dragging");
        for (const marked of list.querySelectorAll(".drop-target")) marked.classList.remove("drop-target");
      });
      rowNode.append(handle);
      rowNode.append(el("input", {
        type: "text",
        value: row.model || "",
        placeholder: "模型 ID，如 gpt-image-2.6",
        spellcheck: "false",
        "data-model-field": "model",
        "data-model-provider": provider.id,
        "data-model-index": String(index),
      }));
      rowNode.append(el("input", {
        type: "text",
        value: row.name || "",
        placeholder: "别名，如 安卓（可留空）",
        spellcheck: "false",
        "data-model-field": "name",
        "data-model-provider": provider.id,
        "data-model-index": String(index),
      }));
      const actions = el("div", { class: "chain-actions" },
        el("button", { class: "btn ghost icon-btn small", type: "button", title: "上移", "data-action": "model-row-move", "data-provider": provider.id, "data-index": String(index), "data-delta": "-1", disabled: index === 0 }, iconNode("up")),
        el("button", { class: "btn ghost icon-btn small", type: "button", title: "下移", "data-action": "model-row-move", "data-provider": provider.id, "data-index": String(index), "data-delta": "1", disabled: index === rows.length - 1 }, iconNode("down"))
      );
      if (tams) {
        actions.append(el("button", {
          class: "btn ghost small" + (paramsOpen.get(row) ? " is-on" : ""),
          type: "button",
          title: paramsOpen.get(row) ? "收起这一行的 TAMS 参数" : "展开这一行的 TAMS 参数",
          "aria-expanded": paramsOpen.get(row) ? "true" : "false",
          "data-action": "model-row-params", "data-provider": provider.id, "data-index": String(index),
        }, "参数"));
      }
      actions.append(el("button", { class: "btn ghost icon-btn small", type: "button", title: "删除这个模型", "data-action": "model-row-delete", "data-provider": provider.id, "data-index": String(index) }, iconNode("trash")));
      rowNode.append(actions);
      rowNode.addEventListener("dragover", (event) => {
        if (!dragging || dragging.providerId !== provider.id || dragging.index === index) return;
        event.preventDefault();
        rowNode.classList.add("drop-target");
      });
      rowNode.addEventListener("dragleave", () => rowNode.classList.remove("drop-target"));
      rowNode.addEventListener("drop", (event) => {
        event.preventDefault();
        rowNode.classList.remove("drop-target");
        const from = dragging && dragging.providerId === provider.id ? dragging.index : Number(event.dataTransfer.getData("text/plain"));
        dragging = null;
        if (Number.isInteger(from)) moveModelRow(provider, from, index);
      });
      block.append(rowNode);
      if (tams) {
        const triggerField = el("div", { class: "field model-row-trigger" });
        triggerField.append(
          el("label", {}, "LoRA 触发词（可留空）"),
          el("input", {
            type: "text",
            value: row.lora_trigger_word || "",
            placeholder: "如 <lora:xxx> 这类模型触发词",
            spellcheck: "false",
            "data-model-field": "lora_trigger_word",
            "data-model-provider": provider.id,
            "data-model-index": String(index),
          }),
          el("div", { class: "hint" }, "仅当这一行的有效 TAMS 参数启用了 LoRA 时，才会把完整触发词追加到提示词；不会写进 TAMS JSON。")
        );
        block.append(triggerField);
      }
      const problems = rowProblems(provider, row);
      if (problems.length) block.append(el("div", { class: "hint model-row-problem" }, problems.join("；")));
      if (tams && paramsOpen.get(row)) {
        const detail = el("div", { class: "model-row-detail" });
        const params = el("textarea", {
          class: "model-row-params",
          spellcheck: "false",
          "data-model-field": "params",
          "data-model-provider": provider.id,
          "data-model-index": String(index),
          placeholder: '例如：{"image":{"steps":8,"cfgScale":1.0,"lora":{"items":[{"loraModel":"1057496592581443205","weight":0.8}]}}}',
        });
        params.value = row.params || "";
        detail.append(params);
        detail.append(el("button", {
          class: "btn small ghost", type: "button", "data-action": "tams-fill-template",
          disabled: state.saving, title: "只补缺失参数；不覆盖、不保存、不生图",
        }, "填入基础模板"));
        detail.append(el("div", { class: "hint" },
          "只写这一行的 TAMS 参数，支持 // 与 /* */ 注释和尾逗号；没写的用连接里的默认。注释生成时自动忽略，保存时原样保留。"));
        block.append(detail);
      }
      list.append(block);
    });
    section.append(list);
    section.append(el("div", { class: "chain-add" },
      el("button", {
        class: "btn small", type: "button",
        "data-action": "model-row-add", "data-provider": provider.id,
        disabled: rows.length >= limit,
      }, "添加模型")));
    return section;
  }

  function renderProviderEditor() {
    const card = el("div", { class: "card" });
    const providers = state.config.providers || [];
    const provider = providers.find((item) => item.id === state.selected);
    if (!provider) {
      card.append(
        el(
          "div",
          { class: "blank" },
          iconNode("plug"),
          el("strong", {}, "左边选一家，或新增一家"),
          el("p", {}, "配好账号和网络，再在下面加这个连接要用的模型")
        )
      );
      return card;
    }
    const template = state.templates.find((item) => item.key === provider.template_key) || state.templates[0];

    card.append(
      el(
        "div",
        { class: "card-head" },
        el("h2", {}, provider.id || "新服务商"),
        el("span", { class: "sub" }, template?.label || ""),
        el("span", { class: "spacer" }),
        el(
          "button",
          { class: "btn small danger", type: "button", "data-action": "provider-delete", title: "删除服务商" },
          iconNode("trash"),
          "删除"
        )
      )
    );

    const form = el("div", { class: "form" });
    form.append(
      el(
        "div",
        { class: "field" },
        el("label", {}, "服务商 ID", el("span", { class: "req" }, "必填")),
        el("input", {
          type: "text",
          value: provider.id || "",
          "data-provider-id": "1",
          spellcheck: "false",
          placeholder: "main",
        }),
        el("div", { class: "hint" }, state.fields.id?.hint || "")
      ),
      el(
        "div",
        { class: "field" },
        el("label", {}, "接口类型"),
        el(
          "select",
          { "data-provider-id": "template" },
          ...state.templates.map((item) =>
            el(
              "option",
              { value: item.key, selected: item.key === provider.template_key ? true : false },
              item.label
            )
          )
        ),
        el("div", { class: "hint" }, template?.summary || "")
      )
    );
    // 只在模型行里填的字段不放在连接表单上；其余通用字段照旧。
    const fields = (template?.fields || []).filter((field) => !ROW_LEVEL_FIELDS.includes(field));
    const renderedRows = new Set();
    const renderedFields = new Set();
    // 模型目录放在密钥下方（第一处 api_keys 之后），不再整块挂在卡片末尾。
    let modelRows = null;
    for (const field of fields) {
      if (renderedFields.has(field)) continue;
      const meta = fieldMeta(provider, field);
      if (meta.row) {
        if (renderedRows.has(meta.row)) continue;
        const groupFields = fields.filter((item) => fieldMeta(provider, item).row === meta.row);
        groupFields.forEach((item) => renderedFields.add(item));
        renderedRows.add(meta.row);
        const row = el("div", { class: "field-row" });
        for (const item of groupFields) row.append(providerInput(provider, item));
        form.append(row);
        continue;
      }
      form.append(providerInput(provider, field));
      if (field === "api_keys" && !modelRows) {
        modelRows = renderModelRows(provider);
        form.append(modelRows);
      }
    }
    // 没有密钥字段的模板，模型目录就接在最后一个字段后面。
    if (!modelRows) {
      modelRows = renderModelRows(provider);
      form.append(modelRows);
    }
    if (provider.template_key === "tensorart_tams") {
      state.balancePanel = createTamsBalancePanel({
        api,
        getProvider: () => selectedProvider(),
        getSavedProvider: () => state.original?.providers?.find(item => item.id === provider.id),
        isSaving: () => state.saving,
      });
      const accountControl = form.querySelector("[data-provider-field='balance_app_id']");
      const accountAnchor = accountControl?.closest(".field-row") || accountControl?.closest(".field");
      if (accountAnchor) form.insertBefore(state.balancePanel.element, accountAnchor);
      else form.append(state.balancePanel.element);
    }
    card.append(el("div", { class: "card-body" }, form));
    return card;
  }

  // 「获取模型名」：按这个连接的接口地址拉模型列表，勾选后直接加成行。
  function openModelPicker(provider) {
    const modal = $("#modal");
    if (!modal) return;
    if (typeof ctx.ui.replaceModalContents === "function") ctx.ui.replaceModalContents();
    else modal.replaceChildren();
    const closeIt = () => {
      if (typeof ctx.ui.closeModal === "function") ctx.ui.closeModal();
      else modal.classList.add("hidden");
    };
    const card = el("div", { class: "modal-shell narrow" });
    const closeButton = el("button", { class: "btn small ghost", type: "button" }, "关闭");
    closeButton.addEventListener("click", closeIt);
    card.append(el("div", { class: "modal-head" },
      el("h3", { class: "modal-title" }, "获取模型名"),
      el("span", { class: "spacer" }),
      closeButton));
    const body = el("div", { class: "modal-body" });
    const search = el("input", { type: "text", class: "model-pick-search", placeholder: "搜索模型名", spellcheck: "false" });
    const status = el("div", { class: "hint" }, "正在读取模型列表…");
    const list = el("div", { class: "model-pick-list" });
    const confirm = el("button", { class: "btn small", type: "button", disabled: true }, "添加所选");
    const cancel = el("button", { class: "btn small ghost", type: "button" }, "取消");
    cancel.addEventListener("click", closeIt);
    body.append(status, search, list);
    body.append(el("div", { class: "modal-actions" },
      el("span", { class: "spacer" }), cancel, confirm));
    card.append(body);
    modal.append(card);
    modal.classList.remove("hidden");

    let names = [];
    const picked = new Set();
    const paint = () => {
      const existing = new Set(
        providerModels(provider).map((row) => String(row.model || "").trim()).filter(Boolean)
      );
      const query = search.value.trim().toLowerCase();
      const visible = names.filter((name) => !query || name.toLowerCase().includes(query));
      list.replaceChildren();
      if (!visible.length) {
        list.append(el("div", { class: "empty" },
          names.length ? "没有匹配的模型名" : "接口没返回模型名，可以关掉这里手动填"));
        return;
      }
      for (const name of visible) {
        const already = existing.has(name);
        const box = el("input", { type: "checkbox", "data-model-name": name, disabled: already });
        box.checked = already || picked.has(name);
        box.addEventListener("change", () => {
          if (box.checked) picked.add(name);
          else picked.delete(name);
          confirm.disabled = picked.size === 0;
          confirm.textContent = picked.size ? "添加 " + picked.size + " 个" : "添加所选";
        });
        list.append(el("label", { class: "model-pick-row" + (already ? " is-taken" : "") },
          box,
          el("span", { class: "name" }, name),
          already ? el("span", { class: "hint" }, "已在列表里") : null));
      }
    };
    search.addEventListener("input", paint);
    confirm.addEventListener("click", () => {
      if (!picked.size) return;
      if (!Array.isArray(provider.models)) provider.models = providerModels(provider);
      const limit = state.modelRowMeta?.max_models_per_provider || MAX_MODELS_DEFAULT;
      let added = 0;
      for (const name of picked) {
        if (provider.models.length >= limit) {
          toast("模型数量到上限了（最多 " + limit + " 个）", "error");
          break;
        }
        if (providerModels(provider).some((row) => String(row.model || "").trim() === name)) continue;
        provider.models.push({ model: name, name: "", params: "" });
        added += 1;
      }
      closeIt();
      render();
      if (added) toast("已添加 " + added + " 个模型，别名按需填");
    });
    // 新连接还没保存时后端拿不到它的 Key，所以把这里填的明文 Key 一起带上；
    // 只有掩码时照旧留空，让后端按已保存连接还原。
    const rawKeys = Array.isArray(provider.api_keys)
      ? provider.api_keys
      : String(provider.api_keys || "").split("\n");
    const draftKeys = rawKeys
      .map((key) => String(key || "").trim())
      .filter((key) => key && !key.includes("…"));
    const payload = { provider: provider.id, base_url: provider.base_url || "" };
    if (draftKeys.length) payload.api_key = draftKeys[0];
    api("/models", {
      method: "POST",
      body: JSON.stringify(payload),
    })
      .then((data) => {
        names = (Array.isArray(data?.models) ? data.models : []).map((item) => String(item));
        status.textContent = names.length
          ? "共 " + names.length + " 个模型，勾选后点右下角按钮加进来"
          : "接口没有返回模型名；先把地址和 Key 填对再试一次。";
        paint();
      })
      .catch((error) => {
        status.textContent = "获取模型名失败：" + String(error?.message || "检查接口地址和 Key 后再试");
        paint();
      });
  }

  function handleModelRowAction(button) {
    const action = button.dataset.action;
    if (!action?.startsWith("model-row-")) return false;
    if (state.saving) return true;
    const provider = (state.config.providers || []).find((item) => item.id === button.dataset.provider);
    if (!provider || provider.id !== state.selected) return true;
    const index = Number(button.dataset.index);
    const row = providerModels(provider)[index];
    if (action === "model-row-add") { addModelRow(provider); return true; }
    if (action === "model-row-fetch") { openModelPicker(provider); return true; }
    if (!row) return true;
    if (action === "model-row-move") {
      moveModelRow(provider, index, index + Number(button.dataset.delta));
      return true;
    }
    if (action === "model-row-params") {
      paramsOpen.set(row, !paramsOpen.get(row));
      render();
      return true;
    }
    if (action === "model-row-delete") {
      const references = modelRowReferences(provider, row);
      if (references.length) {
        toast("这个模型还在功能链路里（" + references.join("、") + "），先到「服务商」页「功能链路」标签里移除", "error");
        return true;
      }
      // 点垃圾桶就直接删，不再二次确认；保存时才真正落盘。
      if (Array.isArray(provider.models)) provider.models.splice(index, 1);
      render();
      return true;
    }
    return true;
  }

  function handleProviderEditorAction(button) {
    const action = button.dataset.action;
    if (action === "tams-fill-template") {
      fillTamsTemplate(button);
      return true;
    }
    return handleModelRowAction(button);
  }

  function onModelRowChange(target) {
    if (state.saving) return;
    const provider = (state.config.providers || []).find((item) => item.id === target.dataset.modelProvider);
    if (!provider || provider.id !== state.selected) return;
    const index = Number(target.dataset.modelIndex);
    const row = providerModels(provider)[index];
    const field = target.dataset.modelField;
    if (!row || !field) return;
    if (field === "params") {
      // 参数按原文存成字符串，保存时服务端按 TAMS 规则解析；注释和尾逗号都保留。
      row.params = target.value;
      updateTopbar();
      return;
    }
    if (field === "name") {
      row.name = target.value.trim();
      updateTopbar();
      return;
    }
    if (field === "lora_trigger_word") {
      row.lora_trigger_word = target.value;
      updateTopbar();
      return;
    }
    row.model = target.value.trim();
    updateTopbar();
  }

  function onProviderChange(target) {
    if (target.matches("[data-provider-id='1']")) {
      renameProvider(target.value);
      return true;
    }
    if (target.matches("[data-provider-id='template']")) {
      const provider = selectedProvider();
      if (!provider || target.value === provider.template_key) return true;
      const defaults = structuredClone(state.providerDefaults[target.value] || {});
      const keptId = provider.id;
      const keeps = {};
      for (const key of ["id", "api_keys", "base_url", "proxy_url"]) {
        if (provider[key]) keeps[key] = provider[key];
      }
      // 模型行和 TAMS 专用配置跟着连接走；旧模型字段不保留。
      for (const key of ["models", "tams"]) {
        if (Object.prototype.hasOwnProperty.call(provider, key)) keeps[key] = provider[key];
      }
      const invalidRoot = state.jsonDrafts?.firstInvalid({ scope: "providers", owner: provider.id });
      if (invalidRoot) {
        toast("请先修正或放弃原连接的 JSON 草稿再更换接口", "error");
        render();
        return true;
      }
      state.modelSelectionEpoch = (state.modelSelectionEpoch || 0) + 1;
      state.jsonDrafts?.removeRootFields(provider.id, Object.keys(keeps));
      Object.keys(provider).forEach((key) => delete provider[key]);
      Object.assign(provider, defaults, keeps, { id: keptId, template_key: target.value });
      render();
      return true;
    }
    if (target.matches("[data-provider-field]")) {
      const provider = selectedProvider();
      if (!provider) return true;
      const field = target.dataset.providerField;
      const kind = target.dataset.kind;
      provider[field] = readControl(target, kind);
      if (kind === "json" || kind === "jsonc") {
        state.jsonDrafts?.capture(target, { scope: "providers", owner: provider.id, field }, provider[field]);
      }
      if (kind === "bool") {
        const text = target.parentElement.querySelector(".track + span");
        if (text) text.textContent = provider[field] ? "已开启" : "已关闭";
      }
      updateTopbar();
      const dot = $('.provider-row[data-selected="true"] .dot');
      if (dot) dot.className = "dot " + (providerComplete(provider) ? "ok" : "warn");
      return true;
    }
    return false;
  }

  return { fieldMeta, fieldLabel, providerInput, fillTamsTemplate, renderModelRows, renderProviderEditor, handleProviderEditorAction, handleModelRowAction, onProviderChange, onModelRowChange };
}
