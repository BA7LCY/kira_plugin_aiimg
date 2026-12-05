// 人物库文件、绑定及授权草稿；输入只保留本地草稿，确认后统一提交。

export function createReferenceLibrary(ctx) {
  const { state, api, refreshStudioSettingsSummary } = ctx;
  const { el, iconNode, confirmAction, toast, closeModal, $ } = ctx.ui;


  // 人物库图片与元数据来自后端，不写进配置。
  async function loadReferenceFiles() {
    try {
      const data = await api("/files");
      if (!Array.isArray(data?.files)) throw new Error("人物库未返回文件列表");
      applyReferenceFiles(data.files);
      return true;
    } catch (error) {
      toast(String(error.message || error), "error");
      return false;
    }
  }

  function normalizeReferenceFiles(files) {
    return (Array.isArray(files) ? files : [])
      .map((item) => ({
        ...item,
        name: String(item?.name ?? ""),
        person: String(item?.person ?? ""),
        user_id: String(item?.user_id ?? ""),
        allowed_senders: Array.isArray(item?.allowed_senders)
          ? item.allowed_senders.map((value) => String(value))
          : [],
        size: Number(item?.size || 0),
        exists: item?.exists !== false,
      }))
      .filter((item) => item.name);
  }

  function referenceFilesField(item) {
    const files = state.refFiles;
    const wrap = el("div", { class: "field wide" });
    const block = el("div", { class: "ref-block" });
    block.append(
      el(
        "div",
        { class: "field-head" },
        el("label", {}, item.name || "合影人物参考图")
      )
    );
    if (item.hint) block.append(el("div", { class: "hint" }, item.hint));
    block.append(
      el(
        "div",
        { class: "ref-actions" },
        el(
          "button",
          { class: "btn small ref-manage", type: "button", "data-action": "refs-manage" },
          iconNode("image"),
          "管理文件"
        ),
        el("span", { class: "file-count", id: "ref-count" }, `文件：${files.length}`)
      )
    );
    const row = el("div", { class: "field-row ref-row" }, block);
    wrap.append(row);
    return wrap;
  }

  function parseAllowedSenders(value) {
    return [...new Set(String(value || "").split(/[,，\r\n]+/).map((item) => item.trim()).filter(Boolean))];
  }

  function readReferenceDraft(tile) {
    return {
      person: $("[data-ref-field='person']", tile).value,
      user_id: $("[data-ref-field='user_id']", tile).value,
      allowed_senders: $("[data-ref-field='allowed_senders']", tile).value,
    };
  }

  function renderReferenceManagerGrid() {
    const modal = $("#modal");
    const grid = $(".ref-grid", modal);
    if (!grid || modal.classList.contains("hidden")) return;
    grid.replaceChildren();
    const files = state.refFiles;
    if (!files.length) {
      grid.append(el("div", { class: "blank small" }, el("p", {}, "还没有上传人物图，点下面的按钮添加")));
    }
    files.forEach((file, index) => {
      const name = file.name;
      const draft = state.refDrafts.get(name) || {
        person: file.person,
        user_id: file.user_id,
        allowed_senders: file.allowed_senders.join("\n"),
      };
      const tile = el("div", { class: "ref-tile", "data-name": name });
      const thumb = el("div", { class: "ref-thumb" });
      const img = el("img", { alt: "人物参考图" });
      api(`/files/raw?name=${encodeURIComponent(name)}&thumb=1`)
        .then((data) => {
          if (data?.data_url) img.src = data.data_url;
        })
        .catch(() => {});
      thumb.append(
        img,
        el(
          "button",
          { class: "icon-btn danger", type: "button", "data-action": "refs-delete", "data-name": name, title: "删除" },
          iconNode("trash")
        )
      );
      const person = el("input", {
        type: "text", class: "ref-person", "data-ref-field": "person",
        placeholder: "填写人物姓名", autocomplete: "off",
      });
      const owner = el("input", {
        type: "text", class: "ref-owner", "data-ref-field": "user_id",
        placeholder: "例如 qq:123 或 123（可选）", autocomplete: "off",
      });
      const allowed = el("textarea", {
        class: "ref-allowed", "data-ref-field": "allowed_senders", rows: 2,
        placeholder: "多个ID用逗号或换行分隔；留空默认本人", spellcheck: "false",
      });
      person.value = draft.person;
      owner.value = draft.user_id;
      allowed.value = draft.allowed_senders;
      // 三个字段作为同一份草稿保存，输入时不提交半份更新。
      for (const control of [person, owner, allowed]) {
        control.addEventListener("input", () => state.refDrafts.set(name, readReferenceDraft(tile)));
      }
      const fields = el("div", { class: "ref-person-fields" },
        el("label", { class: "ref-person-field" }, el("span", {}, "人物姓名"), person),
        el("label", { class: "ref-person-field" }, el("span", {}, "本人ID（可选，用于「我」）"), owner),
        el("label", { class: "ref-person-field" }, el("span", {}, "允许用户（allowed_senders，可选）"), allowed)
      );
      const saving = state.refSaving.has(name);
      const saveButton = el("button", {
        class: "btn small", type: "button", "data-action": "refs-save", "data-name": name, disabled: saving,
      }, saving ? "保存中…" : "保存资料");
      saveButton.addEventListener("click", () => saveReferencePerson(name, tile));
      const move = el(
        "div",
        { class: "ref-move" },
        el(
          "button",
          {
            class: "icon-btn", type: "button", "data-action": "refs-up", "data-name": name,
            title: "上移", disabled: index === 0,
          },
          iconNode("up")
        ),
        el(
          "button",
          {
            class: "icon-btn", type: "button", "data-action": "refs-down", "data-name": name,
            title: "下移", disabled: index === files.length - 1,
          },
          iconNode("down")
        )
      );
      tile.append(thumb, el("div", { class: "ref-controls" },
        el("div", { class: "ref-file-name", title: name }, name), fields,
        el("div", { class: "ref-person-actions" }, saveButton, move)
      ));
      grid.append(tile);
    });
    grid.querySelectorAll("[data-action='refs-delete']").forEach((button) => {
      button.addEventListener("click", () => deleteReference(button.dataset.name));
    });
    grid.querySelectorAll("[data-action='refs-up']").forEach((button) => {
      button.addEventListener("click", () => moveReference(button.dataset.name, -1));
    });
    grid.querySelectorAll("[data-action='refs-down']").forEach((button) => {
      button.addEventListener("click", () => moveReference(button.dataset.name, 1));
    });
  }

  function openReferenceManager() {
    const modal = $("#modal");
    if (!modal.classList.contains("hidden") && modal.querySelector(".ref-grid")) return;
    // 别的弹窗还可能带着没保存的草稿：走统一关闭流程，让它的等待方拿到答复。
    if (!modal.classList.contains("hidden")) closeModal();
    if (typeof ctx.ui.replaceModalContents === "function") ctx.ui.replaceModalContents();
    else modal.replaceChildren();
    const card = el("div", { class: "modal-shell narrow" });
    card.append(
      el(
        "div",
        { class: "modal-head" },
        el("h3", { class: "modal-title" }, "合影人物参考图"),
        el("span", { class: "spacer" }),
        el(
          "button",
          { class: "icon-btn", type: "button", "data-action": "modal-close", title: "关闭" },
          iconNode("close")
        )
      )
    );
    const body = el("div", { class: "modal-body" });
    body.append(
      el("p", { class: "hint ref-manager-hint" }, "人设自拍图由Kira人设设置；上传的是人物库。每人最多2张，同名人物的资料由后台同步。本人ID用于识别「我」；允许用户留空时仅已绑定的本人可用，非空时仅名单用户可用，本人也须列入。两者都为空时没有聊天用户可调用；插件用户白名单不授予人物库全局权限。填写后点击每张图的「保存资料」，姓名、本人ID和允许用户一起保存。"),
      el("div", { class: "ref-grid" })
    );
    const input = el("input", { type: "file", accept: "image/*", multiple: true, class: "hidden" });
    const uploadButton = el("button", {
      class: "btn small", type: "button", "data-action": "refs-upload",
    }, iconNode("plus"), "上传图片");
    input.addEventListener("change", async () => {
      uploadButton.disabled = true;
      try {
        await uploadReferences(input.files);
      } finally {
        input.value = "";
        uploadButton.disabled = false;
      }
    });
    uploadButton.addEventListener("click", () => input.click());
    body.append(el("div", { class: "modal-actions" }, uploadButton, input,
      el("span", { class: "spacer" }),
      el("span", { class: "hint" }, "支持 jpg/png/webp，单张不超过 10MB")
    ));
    card.append(body);
    modal.append(card);
    modal.classList.remove("hidden");
    renderReferenceManagerGrid();
  }

  async function uploadReferences(fileList) {
    const files = Array.from(fileList || []);
    let changed = false;
    let failed = false;
    for (const file of files) {
      if (file.size > 10 * 1024 * 1024) {
        toast(`${file.name} 超过 10MB，跳过`, "error");
        failed = true;
        continue;
      }
      try {
        const dataUrl = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result || ""));
          reader.onerror = () => reject(new Error("读取文件失败"));
          reader.readAsDataURL(file);
        });
        const data = await api("/files/upload", {
          method: "POST",
          body: JSON.stringify({ name: file.name, data_url: dataUrl }),
        });
        if (data?.ok === false) throw new Error(data.error || data.message || "上传失败");
        if (!Array.isArray(data?.files)) throw new Error("上传后未返回文件列表");
        applyReferenceFiles(data.files);
        changed = true;
      } catch (error) {
        failed = true;
        toast(String(error.message || error), "error");
      }
    }
    if (changed && !failed) toast("人物参考图已更新");
  }

  // 只更新人物库网格和数量，不改设置草稿或配置 revision。
  function applyReferenceFiles(files) {
    state.refFiles = normalizeReferenceFiles(files);
    const names = new Set(state.refFiles.map((item) => item.name));
    for (const name of state.refDrafts.keys()) {
      if (!names.has(name)) state.refDrafts.delete(name);
    }
    const count = $("#ref-count");
    if (count) count.textContent = `文件：${state.refFiles.length}`;
    refreshStudioSettingsSummary();
    renderReferenceManagerGrid();
  }

  async function deleteReference(name) {
    // 删掉的是文件本身，人物归属和授权名单会跟着一起没：不能一点就删。
    if (
      !confirmAction(
        "删除「" + name + "」这张参考图？文件会一起删掉，绑定的人物资料和授权名单也会一起丢失。"
      )
    ) {
      return;
    }
    try {
      const data = await api("/files/delete", {
        method: "POST",
        body: JSON.stringify({ name }),
      });
      if (data?.ok === false) throw new Error(data.error || data.message || "删除失败");
      if (!Array.isArray(data?.files)) throw new Error("删除后未返回文件列表");
      applyReferenceFiles(data.files);
    } catch (error) {
      toast(String(error.message || error), "error");
    }
  }

  async function saveReferencePerson(name, tile) {
    if (state.refSaving.has(name)) return;
    const draft = readReferenceDraft(tile);
    state.refDrafts.set(name, draft);
    if (!draft.person.trim()) {
      toast("请先填写人物姓名", "error");
      $("[data-ref-field='person']", tile).focus();
      return;
    }
    state.refSaving.add(name);
    const button = $("[data-action='refs-save']", tile);
    button.disabled = true;
    button.textContent = "保存中…";
    let data;
    try {
      data = await api("/files/person", {
        method: "POST",
        body: JSON.stringify({
          name,
          person: draft.person.trim(),
          user_id: draft.user_id.trim(),
          allowed_senders: parseAllowedSenders(draft.allowed_senders),
        }),
      });
      if (data?.ok === false) throw new Error(data.error || data.message || "人物资料保存失败");
      if (!Array.isArray(data?.files)) throw new Error("保存后未返回文件列表");
      // 请求期间继续输入会产生新草稿；旧请求完成时保留新草稿。
      if (state.refDrafts.get(name) === draft) state.refDrafts.delete(name);
    } catch (error) {
      toast(String(error.message || error), "error");
      return;
    } finally {
      state.refSaving.delete(name);
      $("#modal").querySelectorAll("[data-action='refs-save']").forEach((saveButton) => {
        if (saveButton.dataset.name !== name) return;
        saveButton.disabled = false;
        saveButton.textContent = "保存资料";
      });
    }
    applyReferenceFiles(data.files);
    toast("人物资料已保存，同名人物的资料已同步");
  }

  // 排序提交完整文件名列表；服务端不接受半份顺序。
  async function moveReference(name, delta) {
    const names = state.refFiles.map((item) => item.name);
    const index = names.indexOf(name);
    const target = index + delta;
    if (index < 0 || target < 0 || target >= names.length) return;
    // 一次只发一个全量顺序：连点两下会用同一个旧列表算出两次交换，服务端最后只认后到的那个。
    if (state.refMoving) return;
    state.refMoving = true;
    [names[index], names[target]] = [names[target], names[index]];
    try {
      const data = await api("/files/order", {
        method: "POST",
        body: JSON.stringify({ names }),
      });
      if (data?.ok === false) throw new Error(data.error || data.message || "排序失败");
      if (!Array.isArray(data?.files)) throw new Error("排序后未返回文件列表");
      applyReferenceFiles(data.files);
    } catch (error) {
      toast(String(error.message || error), "error");
    } finally {
      state.refMoving = false;
    }
  }

  function handleReferenceAction(button) {
    const action = button.dataset.action;
    if (action === "refs-manage") {
      loadReferenceFiles().then((loaded) => { if (loaded) openReferenceManager(); });
      return true;
    }
    return false;
  }

  return { loadReferenceFiles, normalizeReferenceFiles, referenceFilesField, parseAllowedSenders, readReferenceDraft, renderReferenceManagerGrid, openReferenceManager, uploadReferences, applyReferenceFiles, deleteReference, saveReferencePerson, moveReference, handleReferenceAction };
}
