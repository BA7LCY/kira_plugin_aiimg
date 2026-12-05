// 摄影棚设置卡与概率控件；人物库和普通设置字段复用已有组件。

export function createStudioSettings(ctx) {
  const { state, referenceFilesField, sectionInput } = ctx;
  const { el, iconNode, $ } = ctx.ui;
  let studioSettingsOpen = false;

  // 人物库放在摄影棚设置卡里，普通设置页不再重复绘制。
  function peopleLibraryCard() {
    const item = state.sections?.section_studio?.fields?.selfie_reference_files;
    return referenceFilesField(item || { name: "合影人物参考图", hint: "" });
  }

  // 随机素材、自拍设置与人物库合为一张默认收起的卡片；展开状态只在内存里保留。
  function studioSettingsCard() {
    const definition = state.sections?.section_studio;
    const values = state.config?.section_studio || {};
    const body = el("div", { class: "card-body st-settings-body" });
    const summary = el("span", { class: "st-settings-summary", id: "st-settings-summary" }, studioSettingsSummary(values));
    const toggle = el("button", {
      class: "btn ghost small st-settings-toggle",
      type: "button",
      "aria-expanded": "false",
      "aria-controls": "st-settings-body",
      title: "展开或收起摄影棚设置",
    });
    const card = el("section", { class: "card st-settings" });
    card.append(
      el(
        "div",
        { class: "card-head st-settings-head" },
        el("h2", {}, "摄影棚设置"),
        el("span", { class: "sub" }, "随机素材、自拍链路、提示词和人物库都在这一张卡里，改完点右上角保存"),
        el("span", { class: "spacer" }),
        summary,
        toggle
      ),
      body
    );
    if (!definition) return card;
  
    const form = el("div", { class: "form" });
    // 八个概率排成一张三栏小卡（类别 / 滑杆 / 数字框），整张横跨表单两列，不跟
    // 开关和文本框挤在同一格；位置就留在 schema 里 random_chance_* 那一串出现
    // 的地方，也就是开关正下方。
    const chances = el("div", { class: "st-chances" });
    const sliders = [];
    let chancePlaced = false;
    for (const [field, item] of Object.entries(definition.fields || {})) {
      if (!item || item.type === "info") continue;
      // 人物库有自己的上传与绑定界面，不在这里再画一个空文本框。
      if (field === "selfie_reference_files") continue;
      if (field.startsWith("random_chance_")) {
        if (!chancePlaced) {
          form.append(chances);
          chancePlaced = true;
        }
        sliders.push(chanceSlider(field, item, values[field]));
        continue;
      }
      form.append(sectionInput("section_studio", field, item, values[field]));
    }
    if (sliders.length) {
      chances.append(
        el("div", { class: "st-chances-title" }, "各类素材的中签概率"),
        ...sliders
      );
      // 关掉「随机自拍素材」以后这八个概率没有意义，整块跟着收起；拨回来立刻出现。
      const randomSwitch = form.querySelector(
        '[data-section="section_studio"][data-section-field="random_enabled"]'
      );
      const paintChances = () => {
        if (randomSwitch) chances.classList.toggle("hidden", !randomSwitch.checked);
      };
      if (randomSwitch) {
        randomSwitch.addEventListener("change", paintChances);
        paintChances();
      }
    }
    // 人物库跟着设置卡一起走：上传、绑定、授权名单都在这一块里。
    const people = peopleLibraryCard();
    people.classList.add("st-people");
    body.append(form, people);
    // 开关一拨，标题行的摘要要立刻跟着变，不能停在上一份保存值上：全局 change
    // 处理器在 document 上把值写回 state.config，所以等这一轮事件跑完再重算。
    body.addEventListener("change", () => queueMicrotask(refreshStudioSettingsSummary));
  
    function paintFold() {
      body.classList.toggle("hidden", !studioSettingsOpen);
      toggle.setAttribute("aria-expanded", studioSettingsOpen ? "true" : "false");
      toggle.replaceChildren(
        iconNode(studioSettingsOpen ? "up" : "down"),
        el("span", {}, studioSettingsOpen ? "收起" : "展开")
      );
    }
    toggle.addEventListener("click", () => {
      studioSettingsOpen = !studioSettingsOpen;
      paintFold();
      if (studioSettingsOpen) ctx.ui.fitTextareas(body);
    });
    paintFold();
    return card;
  }

  // 滑杆与数字框共用一份 0–100 整数；越界夹紧，非数字在失焦时退回合法值。
  function chanceSlider(field, item, value) {
    const raw = Number(value);
    let current = Number.isFinite(raw)
      ? Math.max(0, Math.min(100, Math.round(raw)))
      : Number(item.default) || 0;
    const name = item.name || field;
    const label = `${name}概率`;
    const input = el("input", {
      class: "st-chance-range",
      type: "range",
      min: "0",
      max: "100",
      step: "1",
      value: String(current),
      "data-section": "section_studio",
      "data-section-field": field,
      "data-kind": "int",
      "aria-label": label,
    });
    const number = el("input", {
      class: "st-chance-number",
      type: "number",
      min: "0",
      max: "100",
      step: "1",
      inputmode: "numeric",
      value: String(current),
      "data-section": "section_studio",
      "data-section-field": field,
      "data-kind": "int",
      "aria-label": label,
    });
    const clamp = (next, low) => Math.max(low, Math.min(100, next));
    // 拖滑杆：数字框立刻跟上，0–100 的整数原样显示。
    input.addEventListener("input", () => {
      const next = Number.parseInt(input.value, 10);
      if (Number.isFinite(next)) current = clamp(next, 0);
      input.value = String(current);
      number.value = String(current);
    });
    // 改数字框：先按整数夹紧、数字框自己落定，再把滑杆拉到同一个值；打空或写
    // 了非数字先不动，等 change 再退。
    number.addEventListener("input", () => {
      const typed = number.value.trim();
      if (!typed) return;
      const parsed = Number(typed);
      if (!Number.isFinite(parsed)) return;
      current = clamp(Math.round(parsed), 0);
      number.value = String(current);
      input.value = String(Math.round(number.value));
    });
    // 离开数字框兜底：非数字退回上一次的合法值，补发一次 input 让 state 跟上。
    number.addEventListener("change", () => {
      const typed = number.value.trim();
      const parsed = typed ? Number(typed) : NaN;
      if (Number.isFinite(parsed)) current = clamp(Math.round(parsed), 0);
      number.value = String(current);
      input.value = String(current);
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    return el(
      "div",
      { class: "st-chance" },
      el("span", { class: "st-chance-name" }, name),
      input,
      el("span", { class: "st-chance-box" }, number, el("span", { class: "st-chance-unit" }, "%"))
    );
  }

  // 摘要只说明随机素材、人物库数量与自拍是否使用单独链路。
  function studioSettingsSummary(values = {}) {
    const parts = [values.random_enabled ? "随机自拍：开" : "随机自拍：关"];
    const files = Array.isArray(state.refFiles) ? state.refFiles.length : 0;
    parts.push(files ? `人物库 ${files} 张` : "人物库空");
    parts.push("自拍：单独链路");
    return parts.join(" · ");
  }

  // 上传、删除和排序后只更新摘要，不必重画整页。
  function refreshStudioSettingsSummary() {
    const node = document.querySelector("#st-settings-summary");
    if (!node) return;
    node.textContent = studioSettingsSummary(state.config?.section_studio || {});
  }

  return { peopleLibraryCard, studioSettingsCard, chanceSlider, studioSettingsSummary, refreshStudioSettingsSummary };
}
