// 通用设置字段和兼容说明；摄影棚及人物库界面不在这里重复绘制。

export function createSettingsView(ctx) {
  const { state, providerComplete, listField, presetField, render, updateTopbar } = ctx;
  const { el, iconNode, fitTextarea, $, readControl } = ctx.ui;


  // 开关和列表摘要并排，各自在自己的列内贴顶。
  function switchListRow(switchField, listSummary) {
    const row = el("div", { class: "field-row feature-row" }, switchField, listSummary);
    return el("div", { class: "field wide" }, row);
  }

  const uploadChoices = {
    backend: { http: "自定义 HTTP", s3: "S3 兼容存储" },
    delivery: { image: "始终发送图片", link: "始终发送链接" },
    format: { multipart: "POST 表单", post: "POST 原始文件", put: "PUT 原始文件" },
  };

  function showUploadField(field, values) {
    if (["enabled", "backend", "delivery", "timeout", "concurrency", "retries"].includes(field)) return true;
    const s3 = ["endpoint", "region", "bucket", "access_key", "secret_key", "public_url", "prefix"];
    if (values.backend === "s3") return s3.includes(field);
    return !s3.includes(field) && (field !== "file_field" || (values.format || "multipart") === "multipart");
  }

  function sectionInput(sectionKey, field, item, value) {
    const labels = sectionKey === "upload" ? uploadChoices[field] : null;
    const kind = labels ? "select" : item.type || "string";
  
    if ((sectionKey === "section_features" || sectionKey === "section_prompts") &&
        (field === "draw_presets" || field === "edit_presets" || field === "video_presets")) {
      return presetField(sectionKey, field, item, value);
    }
    // 视频白名单和别处的白名单共用同一个列表编辑器。
    if (sectionKey === "section_features" && field === "video_whitelist") {
      return listField(sectionKey, field, item, value);
    }
    if (sectionKey === "section_access" && field === "whitelist") {
      return listField(sectionKey, field, item, value);
    }
    if (sectionKey === "section_advanced" && field === "trusted_result_origins") {
      return listField(sectionKey, field, item, value);
    }
    const wide = ["textarea", "list", "json", "editor", "markdown"].includes(kind);
    const compact = kind === "integer" || kind === "float" || kind === "select";
    const wrap = el("div", { class: `field${wide ? " wide" : ""}${compact ? " compact" : ""}` });
    wrap.append(el("label", {}, item.name || field));
    let control;
    if (kind === "switch") {
      control = el(
        "label",
        { class: "switch" },
        el("input", {
          type: "checkbox",
          checked: value === true,
          "data-section": sectionKey,
          "data-section-field": field,
          "data-kind": "bool",
        }),
        el("span", { class: "track" }),
        el("span", { class: "switch-text" }, value === true ? "已开启" : "已关闭")
      );
    } else if (kind === "select") {
      const choices = Array.isArray(item.options) ? item.options.map(String) : [];
      const current = value === undefined || value === null ? "" : String(value);
      control = el(
        "select",
        {
          "data-section": sectionKey,
          "data-section-field": field,
          "data-kind": "text",
        },
        ...(current && !choices.includes(current)
          ? [el("option", { value: current }, current)]
          : []),
        ...choices.map((option) =>
          el("option", { value: option, selected: option === current ? true : false }, labels?.[option] || option)
        )
      );
    } else if (kind === "integer" || kind === "float") {
      control = el("input", {
        type: "number",
        value: value ?? "",
        step: kind === "float" ? "any" : "1",
        min: item.minimum ?? item.min ?? "",
        max: item.maximum ?? item.max ?? "",
        "data-section": sectionKey,
        "data-section-field": field,
        "data-kind": kind === "float" ? "float" : "int",
      });
    } else if (kind === "list") {
      control = el("textarea", {
        class: "grow",
        "data-autosize": "1",
        "data-section": sectionKey,
        "data-section-field": field,
        "data-kind": "list",
        spellcheck: "false",
      });
      control.value = (Array.isArray(value) ? value : []).join("\n");
      control.addEventListener("input", () => fitTextarea(control));
    } else if (kind === "textarea" || kind === "json" || kind === "editor" || kind === "markdown") {
      control = el("textarea", {
        class: "grow",
        "data-autosize": "1",
        "data-section": sectionKey,
        "data-section-field": field,
        "data-kind": kind === "json" ? "json" : "text",
        spellcheck: "false",
      });
      control.value = kind === "json" ? JSON.stringify(value ?? {}, null, 2) : value ?? "";
      if (kind === "json") {
        control.__lastGood = value && typeof value === "object" ? value : {};
        state.jsonDrafts?.restore(control, { scope: "settings", owner: sectionKey, field });
      }
      control.addEventListener("input", () => fitTextarea(control));
    } else {
      control = el("input", {
        type: kind === "sensitive" ? "password" : "text",
        autocomplete: kind === "sensitive" ? "new-password" : "off",
        value: value ?? "",
        "data-section": sectionKey,
        "data-section-field": field,
        "data-kind": "text",
        spellcheck: "false",
      });
    }
    wrap.append(control);
    if (item.hint) wrap.append(el("div", { class: "hint" }, item.hint));
    return wrap;
  }

  function compatCoverage() {
    const providers = state.config.providers || [];
    // 半填的服务商既连不上，也不该在这里许诺能接管标签。
    const ready = providers.filter((item) => providerComplete(item));
    const supports = (provider, capability) => {
      const template = state.templates.find((item) => item.key === provider.template_key);
      const capabilities = Array.isArray(provider.capabilities)
        ? provider.capabilities
        : Array.isArray(template?.capabilities) ? template.capabilities : null;
      if (capabilities) {
        return capabilities.includes(capability)
          || (capability === "image" && capabilities.includes("generate"));
      }
      return capability === "image"
        ? ["image", "image_video"].includes(template?.kind)
        : ["video", "image_video"].includes(template?.kind);
    };
    const hasImage = ready.some((item) => supports(item, "image"));
    const hasVideo = ready.some((item) => supports(item, "video"));
    const selfieEnabled = state.config.section_features?.selfie_enabled !== false;
    const tags = [];
    if (hasImage) tags.push("<img>");
    if (hasImage && selfieEnabled) tags.push("<selfie>");
    if (hasVideo) tags.push("<video>");
    return { tags, pending: providers.length - ready.length };
  }

  function renderSettings(root) {
    const keys = Object.keys(state.sections);
    if (keys.includes("upload") && keys.includes("section_queue")) {
      keys.splice(keys.indexOf("upload"), 1);
      keys.splice(keys.indexOf("section_queue"), 0, "upload");
    }
    for (const sectionKey of keys) {
      const definition = state.sections[sectionKey];
      // 摄影棚的字段跟着摄影棚那一页走，设置页不再重复一遍。
      if (sectionKey === "section_studio") continue;
      const values = state.config[sectionKey] || {};
      const card = el("div", { class: "card" });
      card.append(
        el(
          "div",
          { class: "card-head" },
          el("h2", {}, definition.name || sectionKey),
          el("span", { class: "spacer" })
        )
      );
      const body = el("div", { class: "card-body" });
      if (sectionKey === "section_compat") {
        const covered = compatCoverage();
        body.append(
          el(
            "div",
            { class: "note", style: "margin-bottom:12px" },
            iconNode("info"),
            el(
              "span",
              {},
              covered.tags.length
                ? `按配置可接管的标签：${covered.tags.join("、")}${covered.tags.includes("<selfie>") ? "（自拍仍需Kira当前人设参考图，网页无法确认是否已设置）" : ""}${covered.pending ? `；另有 ${covered.pending} 家没填完必填项，填完才生效` : ""}`
                : covered.pending
                  ? `还有 ${covered.pending} 家服务商没填完必填项，填完才会接管标签`
                  : "当前没有可接管的能力，框架自带那套会继续工作"
            )
          )
        );
      }
      const form = el("div", { class: "form" });
      const fields = definition.fields || {};
      const merged = new Set();
      for (const [field, item] of Object.entries(fields)) {
        if (merged.has(field)) continue;
        if (sectionKey === "upload" && !showUploadField(field, values)) continue;
        if (item && item.type === "info") {
          const block = el("div", { class: "field wide" });
          if (item.name) block.append(el("label", {}, item.name));
          if (item.hint || item.note) block.append(el("div", { class: "hint" }, item.hint || item.note));
          form.append(block);
          continue;
        }
        // 视频开关和白名单同排：左边开关，右边列表摘要。
        if (sectionKey === "section_features" && field === "video_enabled" && fields.video_whitelist) {
          merged.add("video_whitelist");
          form.append(
            switchListRow(
              sectionInput(sectionKey, field, item, values[field]),
              sectionInput(sectionKey, "video_whitelist", fields.video_whitelist, values.video_whitelist)
            )
          );
          continue;
        }
  
        form.append(sectionInput(sectionKey, field, item, values[field]));
      }
      body.append(form);
      card.append(body);
      root.append(card);
    }
  }

  function onSettingsChange(target) {
    if (target.matches("[data-section-field]")) {
      const section = target.dataset.section;
      const field = target.dataset.sectionField;
      state.config[section] = state.config[section] || {};
      state.config[section][field] = readControl(target, target.dataset.kind);
      if (["json", "jsonc"].includes(target.dataset.kind)) {
        state.jsonDrafts?.capture(target, { scope: "settings", owner: section, field }, state.config[section][field]);
      }
      if (target.dataset.kind === "bool") {
        const text = target.parentElement.querySelector(".switch-text");
        if (text) text.textContent = state.config[section][field] ? "已开启" : "已关闭";
      }
      if (section === "section_compat" || (section === "upload" && ["backend", "format"].includes(field))) render();
      else updateTopbar();
      if (section === "section_features") updateTopbar();
      return true;
    }
    return false;
  }

  return { switchListRow, sectionInput, compatCoverage, renderSettings, onSettingsChange };
}
