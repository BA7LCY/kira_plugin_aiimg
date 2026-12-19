"""核验实际 Web 依赖图、静态界面约束与离线导出行为。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from web_module_driver import function_source, run_web_scenario, web_source

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

_EXPORT_SCENARIOS = r"""
(async () => {
  const scenario = input.op, disposition = input.disposition;
  state.exporting = scenario === 'already_busy';
  const button = { disabled: false };
  const trace = { fetches: [], links: [], notices: [], created_sizes: [], revoked: [],
    timer_delays: [], duplicate: null };
  const timers = [];
  let releaseFetch;
  function makeResponse() {
    let contentType = 'application/zip', status = 200, data = null;
    if (scenario.startsWith('json_') || scenario === 'malformed_json') {
      contentType = 'application/json; charset=utf-8';
      if (scenario === 'json_error') data = { ok: false, error: '最近7天没有可导出的记录' };
      else if (scenario === 'json_auth') { status = 401; data = { detail: '登录已失效' }; }
      else if (scenario === 'json_message') { status = 400; data = { message: '导出被拒绝' }; }
      else if (scenario === 'json_unknown') { status = 422; data = { detail: [{ msg: 'invalid query' }] }; }
    } else if (scenario === 'server_error') { status = 500; contentType = 'text/plain'; }
    else if (scenario === 'html') contentType = 'text/html';
    return {
      status, ok: status >= 200 && status < 300,
      headers: { get(name) {
        if (name === 'content-type') return contentType;
        if (name === 'content-disposition') return disposition;
        return null;
      } },
      async json() { if (scenario === 'malformed_json') throw new Error('invalid json'); return data; },
      async blob() { if (scenario === 'blob_error') throw new Error('body interrupted'); return { size: scenario === 'empty_zip' ? 0 : 24 }; },
    };
  }
  fetch = async (url, options) => {
    trace.fetches.push({ url, options });
    if (scenario === 'network_error') throw new Error('network offline');
    if (scenario === 'duplicate') return new Promise(resolve => { releaseFetch = () => resolve(makeResponse()); });
    return makeResponse();
  };
  URL.createObjectURL = blob => { trace.created_sizes.push(blob.size); return 'blob:aiimg-export'; };
  URL.revokeObjectURL = url => trace.revoked.push(url);
  window.setTimeout = (callback, delay) => { timers.push(callback); trace.timer_delays.push(delay); return timers.length; };
  document.createElement = name => {
    if (name !== 'a') throw new Error('unexpected element');
    const link = {
      href: '', download: '', clicks: 0, removals: 0, attached: false,
      click() { this.clicks += 1; if (scenario === 'click_error') throw new Error('download blocked'); },
      remove() { this.removals += 1; },
    };
    trace.links.push(link); return link;
  };
  document.body.append = link => { link.attached = true; };
  toast = (message, type = '') => trace.notices.push({ message, type });
  const pending = exportRecords(button);
  trace.inflight = { exporting: state.exporting, disabled: button.disabled };
  if (scenario === 'duplicate') {
    const secondButton = { disabled: false };
    await exportRecords(secondButton);
    trace.duplicate = { exporting: state.exporting, disabled: button.disabled,
      second_disabled: secondButton.disabled, fetch_count: trace.fetches.length };
    releaseFetch();
  }
  await pending;
  trace.after = { exporting: state.exporting, disabled: button.disabled };
  trace.revoked_before_timers = [...trace.revoked];
  for (const callback of timers) callback();
  return trace;
})()
"""


def test_scripts_parse():
    linked = run_web_scenario("syntax")
    assert linked["status"] == "linked"
    for name in ("app.js", "icons.js", "studio.js"):
        assert linked["modules"][name] == "linked", name
    assert all(status == "linked" for status in linked["modules"].values())
    evaluated = run_web_scenario("")
    assert evaluated["status"] == "evaluated"
    assert evaluated["modules"].keys() == linked["modules"].keys()
    assert all(status == "evaluated" for status in evaluated["modules"].values())
    # 真正调用图标叶模块，不能靠链接成功掩盖浏览器 DOM 契约缺项。
    dom = run_web_scenario("real-leaf-dom", r"""
      (() => {
        const glyph = icon("info", "actual-leaf-icon");
        const parent = document.createElement("div"), child = document.createElement("span");
        child.id = "dom-contract";
        const returned = parent.appendChild(child);
        return { namespace: glyph.namespaceURI, node: glyph instanceof Node,
          markup: iconMarkup("info", "actual-leaf-icon"), returned: returned === child,
          parent: child.parentNode === parent, id: child.id };
      })()
    """)
    assert dom["namespace"] == "http://www.w3.org/2000/svg"
    assert dom["node"] and dom["returned"] and dom["parent"]
    assert dom["id"] == "dom-contract"
    assert dom["markup"].startswith("<svg ")
    assert 'viewBox="0 0 24 24"' in dom["markup"]
    assert 'class="actual-leaf-icon"' in dom["markup"]


def test_page_references_existing_assets():
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    for name in ("app.js", "app.css", "icons.js", "icon.png"):
        assert (WEB_DIR / name).is_file(), f"缺少资源：{name}"
    assert "./app.js" in html
    assert "./app.css" in html


def test_gallery_uses_binary_endpoints():
    script = web_source()
    assert "/gallery/thumb?image_id=" in script
    assert "/gallery/preview?image_id=" in script
    assert "/gallery/file?image_id=" in script
    assert "/gallery/image?image_id=" not in script
    # 查看器先显示缩略图，随后换成大预览。
    assert 'picture.src = thumbUrl' in script
    assert 'const full = new Image();' in script
    assert 'let loadingUrl = previewUrl' in script
    assert 'picture.src = loadingUrl' in script
    assert '&format=webp' in script
    assert 'function galleryVersion()' in script
    assert '&v=${galleryVersion()}' in script


def test_gallery_gif_tiles_carry_a_gif_badge():
    script = web_source()
    css = (WEB_DIR / "app.css").read_text(encoding="utf-8")

    assert 'class: "tile-format"' in script
    assert 'if (imageFormat === "gif")' in script
    assert 'el("span", { class: "tile-format" }, "GIF")' in script
    assert ".tile .tile-format" in css


def test_people_library_moves_into_the_studio_page():
    script = web_source()
    studio = (WEB_DIR / "studio.js").read_text(encoding="utf-8")
    page = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    card = function_source("peopleLibraryCard")
    render = function_source("renderSettings")

    # 设置页不再显示人物库，由摄影棚页管理。
    assert "selfie_reference_files" not in render
    assert "selfie_use_persona" not in script
    assert "referenceFilesField(item || { name: \"合影人物参考图\", hint: \"\" })" in card
    assert "合影人物参考图" in function_source("referenceFilesField")
    assert "data-section-field" not in function_source("referenceFilesField")

    # 摄影棚排在图库上方，把人物库卡交给页面模块管理。
    assert script.index("studio: {") < script.index("gallery: {")
    assert "studio: renderStudioView," in script
    assert "peopleCard: peopleLibraryCard," in script
    assert "settingsCard: studioSettingsCard," in script
    # 设置卡把人物库并进来，摆在 hero 下面：不用滚到页尾才摸得到。
    settings = function_source("studioSettingsCard")
    assert "const people = peopleLibraryCard();" in settings
    assert 'people.classList.add("st-people");' in settings
    assert "body.append(form, people);" in settings
    assert "studioSettingsOpen" in settings
    assert 'studioSettingsOpen ? "收起" : "展开"' in settings
    # 开关一拨标题行摘要就要跟着变，不能停在上一份保存值上。
    assert 'body.addEventListener("change", () => queueMicrotask(refreshStudioSettingsSummary));' in settings
    assert "view.append(hero);" in studio
    assert "view.append(settingsCard);" in studio
    assert studio.index("view.append(settingsCard);") < studio.index("view.append(board);")
    assert "<link rel=\"stylesheet\" href=\"./studio.css\" />" in page
    assert "innerHTML" not in studio


def test_studio_materials_paginate_by_sixty_and_preview_is_opt_in():
    script = (WEB_DIR / "studio.js").read_text(encoding="utf-8")
    css = (WEB_DIR / "studio.css").read_text(encoding="utf-8")

    # 一页 60 条，翻页只换当前页的 DOM。
    assert "const MATERIAL_PAGE = 60;" in script
    assert "rows.slice(start, start + MATERIAL_PAGE)" in script
    assert "function syncPager(pages)" in script
    assert "function goToPage(value)" in script
    assert "pagePrev.addEventListener(\"click\", () => goToPage(state.page - 1));" in script
    assert "pageNext.addEventListener(\"click\", () => goToPage(state.page + 1));" in script
    assert 'if (event.key === "Enter")' in script
    assert "goToPage(pageInput.value);" in script
    assert 'if (event.key === "Escape")' in script
    assert 'gridBox.scrollIntoView({ block: "start" })' in script
    assert "pager.hidden = total <= 1;" in script

    # 预览默认关闭；打开后才铺 4:3 的图，没图的卡片留占位。
    assert "preview: false," in script
    assert 'type: "checkbox", checked: null' in script
    assert "state.preview = Boolean(previewCheck.checked);" in script
    assert 'typeof IntersectionObserver !== "function"' in script
    assert "whenVisible(shot, () => {" in script
    assert "if (state.preview) {" in script
    assert "暂无配图" in script
    assert "st-shot-wrap" in script
    assert "st-shot-wrap is-ref" in script
    assert "st-ref" in script
    assert "requestShot(api, item, true)" in script
    assert "NAME_LIMIT" not in script
    assert "IMAGE_LIMIT" not in script
    assert "file.size >" not in script

    for selector in (".st-pager", ".st-page-nav", ".st-page-input", ".st-page-total",
                     ".st-card-tags", ".st-flag", ".st-preview-switch", ".st-card-preview",
                     ".st-shot-wrap", ".st-shot", ".st-ph", ".st-ref"):
        assert selector + " {" in css, selector
    # 所有素材缩略图都展示整张图：竖图留边不裁切，悬停时也不放大裁边。
    assert (
        ".st-shot img {\n"
        "  display: block;\n"
        "  width: 100%;\n"
        "  height: 100%;\n"
        "  /* 所有素材都展示整张图：竖图不再盖着裁掉头和脚，悬停也不放大裁边。 */\n"
        "  object-fit: contain;\n"
        "  opacity: 0;\n"
        "  transition: opacity 0.25s ease;\n"
        "}" in css
    )
    assert "object-fit: cover;" not in css
    assert "transform: scale(1.035);" not in css
    assert ".st-shot-box img {\n  display: block;\n  width: 100%;\n  height: 100%;\n  object-fit: contain;\n}" in css
    assert "border-top-color: var(--cat, var(--line-strong));" in css


def test_studio_materials_can_be_selected_deleted_and_exported_in_bulk():
    script = (WEB_DIR / "studio.js").read_text(encoding="utf-8")
    css = (WEB_DIR / "studio.css").read_text(encoding="utf-8")

    # 选择状态只有一个来源，卡片复选框和批量条都跟着它同步。
    assert "const selected = new Set();" in script
    assert "function syncSelection()" in script
    assert 'class: "st-pick"' in script
    assert '"data-item-id": item.id' in script
    assert 'classes.push("is-selected")' in script
    assert "selected.clear();" in script

    # 批量删除/导出各发一次请求；翻页保留选择，切分类和搜索才清空。
    assert 'api("/studio/delete-many"' in script
    assert "EXPORT_SELECTED_URL" in script
    assert 'body: JSON.stringify({ ids })' in script
    assert "batchAll.addEventListener" in script
    assert "batchCancel.addEventListener" in script
    assert "batchDelete.addEventListener" in script
    assert "batchExport.addEventListener" in script
    # hero 不再重复放刷新，全局顶栏那颗是唯一入口。
    assert "refreshButton" not in script
    assert "refreshLabel" not in script

    for selector in (".st-batch-bar", ".st-batch-count", ".st-pick"):
        assert selector + " {" in css, selector
    assert ".st-card.is-selected,\n.st-card.is-selected:focus-within {" in css
    assert "align-items: stretch;" in css
    assert "height: 100%;" in css


def test_studio_import_can_overwrite_and_large_packages_do_not_time_out():
    script = (WEB_DIR / "studio.js").read_text(encoding="utf-8")
    css = (WEB_DIR / "studio.css").read_text(encoding="utf-8")

    # 同名覆盖默认关闭；打开后重新预览，覆盖名单和数量都从预览响应里取。
    assert 'const overwriteCheck = el("input", { type: "checkbox" });' in script
    assert 'class: "switch st-overwrite-switch"' in script
    assert "同名覆盖" in script
    assert "overwritten_names" in script
    assert "overwriteCheck.checked || Number(data.overwritten)" in script
    assert 'say("已读入 " + file.name)' in script

    # 整库导入要逐张落盘，不能沿用 app.js 的 30 秒默认超时。
    assert "timeoutMs: 30 * 60 * 1000" in script
    assert 'previewLabel.textContent = apply ? "导入中…" : "预览中…";' in script

    for selector in (".st-import-options", ".st-overwrite-switch", ".st-overwrite-names"):
        assert selector + " {" in css, selector


def test_studio_settings_give_every_category_a_chance_slider():
    script = web_source()
    studio = (WEB_DIR / "studio.js").read_text(encoding="utf-8")
    css = (WEB_DIR / "studio.css").read_text(encoding="utf-8")
    settings = function_source("studioSettingsCard")
    slider = function_source("chanceSlider")

    # 八类概率一行三栏：类别名 / 滑杆 / 可编辑数字框；值仍走 data-section* 那条收集路径。
    assert 'if (field.startsWith("random_chance_")) {' in settings
    assert "sliders.push(chanceSlider(field, item, values[field]));" in settings
    assert 'el("div", { class: "st-chances-title" }, "各类素材的中签概率")' in settings
    assert 'type: "range"' in slider
    assert 'type: "number"' in slider
    assert '"data-section": "section_studio"' in slider
    assert '"data-kind": "int"' in slider
    assert 'class: "st-chance-number"' in slider
    assert 'input.value = String(Math.round(number.value));' in slider
    assert ".st-chance-range {" in css
    assert ".st-chance-number {" in css
    # 关掉「随机自拍素材」时整块概率跟着收起，拨回来立刻出现。
    assert '[data-section="section_studio"][data-section-field="random_enabled"]' in settings
    assert 'chances.classList.toggle("hidden", !randomSwitch.checked);' in settings
    assert 'randomSwitch.addEventListener("change", paintChances);' in settings
    # 随机素材在每次生成时当次抽，页头不再手动重抽，也不再有隐藏的手动入口。
    assert '"再抽一次"' not in studio
    assert 'api("/studio/roll"' not in studio
    assert "diceButton" not in studio
    assert "paintRandom" not in studio
    assert "st-rotate" not in studio
    assert '"上次抽到"' not in studio


def test_provider_rows_show_health_from_the_metrics_endpoint():
    script = web_source()
    css = (WEB_DIR / "app.css").read_text(encoding="utf-8")

    assert 'api("/metrics")' in script
    assert "function healthText(row)" in script
    assert 'return "冷却 " + Math.ceil(row.cooling_seconds) + " 秒"' in script
    assert '"成功率 " + percent + "%' in script
    # 服务商页标记当前连接；概览卡不应显示选中态。
    assert "function providerRow(provider, template, onClick, highlight = false)" in script
    assert '.provider-row[data-selected="true"] {' in css
    overview = script.split("const providerCard")[1].split("providerCard.append(body)")[0]
    assert "}, true)" not in overview
    page = function_source("renderConnections")
    assert "}, true)" in page


def test_reference_edits_refresh_only_the_grid_and_keep_other_drafts():
    script = web_source()
    helper = function_source("applyReferenceFiles")
    grid = function_source("renderReferenceManagerGrid")

    assert "renderReferenceManagerGrid();" in helper
    assert "count.textContent" in helper
    assert "render();" not in helper
    assert "openReferenceManager();" not in helper
    assert "state.config" not in helper
    assert "state.revision" not in helper
    assert "state.refDrafts.get(name)" in grid
    assert "state.refDrafts.set(name, readReferenceDraft(tile))" in grid
    assert 'control.addEventListener("input"' in grid
    assert 'addEventListener("blur"' not in grid
    assert "saveReferencePerson(name, tile)" in grid
    assert "data-section-field" not in grid

    upload = function_source("uploadReferences")
    delete = function_source("deleteReference")
    assert "applyReferenceFiles(data.files)" in upload
    assert "applyReferenceFiles(data.files)" in delete


def test_reference_cards_edit_person_authorization_and_keep_file_ordering():
    script = web_source()
    grid = function_source("renderReferenceManagerGrid")
    save = function_source("saveReferencePerson")
    move = function_source("moveReference")

    for field in ("person", "user_id", "allowed_senders"):
        assert f'"data-ref-field": "{field}"' in grid
    assert "人物姓名" in grid
    assert "本人ID" in grid
    assert "允许用户" in grid
    assert '"data-action": "refs-save"' in grid
    assert 'api("/files/person"' in save
    assert "person: draft.person.trim()" in save
    assert "user_id: draft.user_id.trim()" in save
    assert "allowed_senders: parseAllowedSenders(draft.allowed_senders)" in save
    assert re.search(r"JSON\.stringify\(\{\s*name,", save)
    assert "请先填写人物姓名" in save
    assert "file.person" in grid
    assert "person: file.name" not in grid
    for obsolete in ("REFERENCE_ROLE_LABELS", "/files/role", "setReferenceRole", "ref-role"):
        assert obsolete not in script
    assert 'api("/files/order"' in move
    assert "state.refFiles.map((item) => item.name)" in move
    assert "JSON.stringify({ names })" in move
    assert "上移" in grid and "下移" in grid
    assert "refs-up" in grid and "refs-down" in grid


def test_reference_metadata_is_preserved_and_allowed_ids_accept_lines_or_commas():
    script = web_source()
    normalizer = function_source("normalizeReferenceFiles")
    parser = function_source("parseAllowedSenders")

    assert "...item" in normalizer
    assert 'person: String(item?.person ?? "")' in normalizer
    assert 'user_id: String(item?.user_id ?? "")' in normalizer
    assert "Array.isArray(item?.allowed_senders)" in normalizer
    assert "item.allowed_senders.map" in normalizer
    assert r".split(/[,，\r\n]+/)" in parser
    assert ".trim()" in parser and ".filter(Boolean)" in parser
    assert "new Set" in parser


def test_reference_save_errors_keep_drafts_and_newer_edits():
    script = web_source()
    save = function_source("saveReferencePerson")
    failed = save.split("} catch (error) {")[1].split("} finally {")[0]
    opener = function_source("openReferenceManager")

    assert "state.refDrafts.set(name, draft)" in save
    assert "state.refSaving.has(name)" in save
    assert "state.refDrafts.get(name) === draft" in save
    assert "state.refDrafts.delete(name)" not in failed
    assert "openReferenceManager" not in failed
    assert "applyReferenceFiles" not in failed
    assert 'toast(String(error.message || error), "error")' in failed
    assert "return;" in failed
    assert 'modal.querySelector(".ref-grid")) return;' in opener
    assert opener.index(".ref-grid") < opener.index("modal.replaceChildren()")


def test_reference_upload_rejects_ok_false_before_applying_files():
    script = web_source()
    upload = function_source("uploadReferences")

    assert upload.index("data?.ok === false") < upload.index("applyReferenceFiles(data.files)")
    assert upload.index("applyReferenceFiles(data.files)") < upload.index("changed = true")
    assert "if (changed && !failed)" in upload
    assert upload.index("try {") < upload.index("new FileReader()")
    assert "JSON.stringify({ name: file.name, data_url: dataUrl })" in upload


def test_people_library_hints_and_selfie_coverage_do_not_assume_uploaded_selfies():
    script = web_source()
    schema = json.loads((WEB_DIR.parent / "schema.json").read_text(encoding="utf-8"))
    coverage = function_source("compatCoverage")

    assert "人设自拍图由Kira人设设置；上传的是人物库" in script
    assert "每人最多2张" in script
    assert "允许用户留空时仅已绑定的本人可用，非空时仅名单用户可用，本人也须列入" in script
    assert "两者都为空时没有聊天用户可调用" in script
    assert "插件用户白名单不授予人物库全局权限" in script
    assert "section_features?.selfie_enabled !== false" in coverage
    assert 'if (hasImage && selfieEnabled) tags.push("<selfie>")' in coverage
    assert "pending: providers.length - ready.length" in coverage
    assert "refFiles" not in coverage
    assert "selfie_use_persona" not in coverage
    assert "网页无法确认是否已设置" in script
    assert "selfie_use_persona" not in schema["section_features"]["fields"]
    assert "selfie_reference_files" not in schema["section_features"]["fields"]
    # 参考图说明与媒体提示都写死进代码了，设置页不再给它们留位置。
    assert "reference_role_clothing" not in schema["section_prompts"]["fields"]
    assert "media_hint_with_images" not in schema["section_prompts"]["fields"]


def test_reference_controls_are_styled_for_person_fields_and_wrapping():
    css = (WEB_DIR / "app.css").read_text(encoding="utf-8")

    for selector in (
        ".ref-thumb", ".ref-controls", ".ref-person-field", ".ref-person-actions", ".ref-move"
    ):
        assert selector in css
    assert ".ref-role" not in css
    assert "minmax(min(220px, 100%), 1fr)" in css
    assert "flex-direction: column;" in css.split(".ref-controls {")[1].split("}")[0]
    assert "flex-wrap: wrap;" in css.split(".ref-person-actions {")[1].split("}")[0]


def test_gallery_toolbar_searches_filters_and_selects():
    script = web_source()

    # 画廊工具栏使用防抖搜索和类型/排序下拉框。
    assert 'class: "gallery-search"' in script
    assert "搜索提示词" in script
    assert '"", "全部类型"' in script
    assert '"image", "图片"' in script
    assert '"video", "视频"' in script
    assert '"new", "最新"' in script
    assert '"old", "最早"' in script
    assert "window.setTimeout(apply, 300)" in script

    # 筛选值进入查询参数；收藏页由服务端筛选。
    assert 'params.set("q", state.galleryQuery)' in script
    assert 'params.set("kind", state.galleryKind)' in script
    assert 'params.set("favorite", "1")' in script
    assert 'params.set("sort", state.gallerySort)' in script
    assert 'data.items' in script

    # 多选模式与批量操作条。
    assert 'data-action": "gallery-select"' in script
    assert "退出多选" in script
    assert 'class: "gallery-bulk"' in script
    assert '"data-action": "bulk-delete"' in script
    assert '"data-action": "bulk-favorite"' in script
    assert "已选" in script
    assert 'api("/gallery/bulk"' in script
    assert "JSON.stringify({ action, ids })" in script


def test_image_modal_loads_details_from_the_item_endpoint():
    script = web_source()

    assert 'class: "modal-facts"' in script
    assert 'id: "image-facts"' in script
    assert "/gallery/item/${" in script
    for label in ("服务商", "模型", "尺寸", "类型", "创建时间", "收藏", "文件大小", "文件名"):
        assert f'["{label}"' in script


def test_gallery_pages_by_sixty_with_a_jump_box():
    script = web_source()
    css = (WEB_DIR / "app.css").read_text(encoding="utf-8")

    assert "const GALLERY_PAGE = 60;" in script
    # 使用真正的分页，而不是不断追加的列表。
    assert "loadGallery(append" not in script
    assert "gallery-more" not in script
    assert 'offset: String((wanted - 1) * GALLERY_PAGE)' in script

    assert "function galleryPager(pages)" in script
    assert "上一页" in script and "下一页" in script
    assert "function gotoGalleryPage(value, pages)" in script
    # 页码可编辑，后面显示总页数。
    assert 'class: "pager-jump"' in script
    assert 'class: "pager-total"' in script
    assert "`/ ${pages}`" in script
    assert "当前页码，输入后回车跳转" in script
    assert '"chevron-left"' in script and '"chevron-right"' in script

    for selector in (".gallery-pager", ".pager-total", ".pager-jump", ".pager-nav"):
        assert selector in css


def test_tasks_page_is_a_single_line_list():
    script = web_source()
    css = (WEB_DIR / "app.css").read_text(encoding="utf-8")

    assert "function taskList(tasks)" in script
    assert 'class: "task-line"' in script
    assert "function taskStatusCell(task)" in script
    assert "task-line-progress" in script
    assert "只读汇总，不会改动队列" in script
    # 页面只读；重试和取消在会话里操作。
    assert "task-retry" not in script
    assert "task-cancel" not in script
    assert "/retry" not in script
    assert "TASK_FILTERS" not in script
    assert ".task-line" in css
    assert ".task-table" not in css
    # 提示词默认折叠：点开才是全文、被改写时的实际提示词与每张明细。
    assert "function taskDetail(task)" in script
    assert "const openTasks = new Set()" in script
    assert 'class: "task-entry"' in script
    assert 'class: "task-detail"' in script
    assert "aria-expanded" in script
    assert "实际使用的提示词" in script
    assert "每张明细" in script
    assert ".task-detail" in css and ".task-caret" in css


def test_api_keys_use_the_list_item_editor():
    script = web_source()
    css = (WEB_DIR / "app.css").read_text(encoding="utf-8")
    icons = (WEB_DIR / "icons.js").read_text(encoding="utf-8")

    assert "function providerKeysField(provider)" in script
    assert "return providerKeysField(provider);" in script
    assert 'title: `${fieldLabel("api_keys")}列表`' in script
    # 打开密钥编辑器才读取完整密钥；页面只保留掩码。
    # 新增且未保存的连接没有服务端 ID，只编辑本地列表。
    assert "async function providerFullKeys(providerId)" in script
    assert 'api("/provider_keys"' in script
    assert "const savedId = state.providerSavedIds.get(provider);" in script
    assert "items = await providerFullKeys(savedId);" in script
    assert "state.providerSavedIds.set(provider, provider.id);" in script
    # 刷新替换对象或新草稿出现后，旧弹窗不得再写回。
    assert "(state.config.providers || []).includes(provider)" in script
    assert "JSON.stringify(provider) === draftSnapshot" in script
    assert "if (!destinationCurrent()) return;" in script
    # 删除仍被功能链引用的连接时，先在确认框里说清哪些目标会跟着去掉。
    assert "function providerChainNames(providerId)" in script
    assert "功能链里这些目标会一起去掉这个连接、其它目标保留" in script
    assert "function openListEditor(options)" in script
    assert "function openListImport(options)" in script
    assert "输入一项后按回车添加" in script
    assert "输入密钥后按回车添加" in script
    assert "空行会自动跳过" in script
    # 密钥编辑项提供显示/隐藏开关。
    assert 'secret: field === "api_keys"' in script
    assert "const secret = Boolean(options.secret);" in script
    assert 'type: secret ? "password" : "text"' in script
    assert "const secretEntry = (text, index) => {" in script
    assert 'class: "secret-input"' in script
    assert 'class: "secret-toggle"' in script
    assert 'title: "显示密钥"' in script


    assert 'toggle.replaceChildren(iconNode(hidden ? "eye-off" : "eye"));' in script
    assert "eye: [" in icons
    assert '"eye-off": [' in icons
    assert 'if (action === "list-edit")' in script
    assert "if (!draft.includes(text)) draft.push(text);" in script
    # 回车后焦点留在输入框，新项滚入视野并去重。
    assert "addInput.focus();" in script
    assert "grid.scrollTop = grid.scrollHeight;" in script
    assert "function normalizeListItems(items)" in script
    # Esc 关闭弹窗；Ctrl / Cmd + Enter 提交粘贴内容。
    assert 'event.key !== "Escape"' in script
    assert "event.ctrlKey || event.metaKey" in script
    assert 'title: "删除这一项"' in script
    for selector in (
        ".compose",
        ".compose-input",
        ".compose-send",
        ".entry-grid",
        ".entry",
        ".entry-no",
        ".entry-text",
        ".entry-drop",
        ".entry-secret",
        ".secret-field",
        ".secret-input",
        ".secret-toggle",
        ".entry-hollow",
        ".paste-shell",
        ".paste-head",
        ".paste-count",
        ".paste-area",
    ):
        assert selector in css

    # 给滚动条预留空间，避免压住文字。
    assert "scrollbar-gutter: stable" in css


def test_deleting_a_provider_saves_immediately():
    script = web_source()

    assert "async function deleteProvider()" in script
    assert "const beforeProviders = state.config.providers;" in script
    # 删连接要和链路一起保存，否则功能链还指着已经删掉的连接。
    assert 'await saveScopes(["providers", "chains"])' in script
    assert "state.config.providers = beforeProviders;" in script
    assert "if (!saved) {" in script
    # 只摘掉指向这个连接的链项，其它目标原样保留，绝不把整条链清空。
    assert (
        "chains[feature] = (chain || []).filter((item) => item.provider !== provider.id);"
        in script
    )
    assert "先从「服务商」页「功能链路」标签里移除这个连接" not in script


def test_confirmations_survive_the_plugin_iframe_sandbox():
    script = web_source()

    # 插件 iframe 未开放 allow-modals，优先调用同源顶层窗口的确认框。
    assert "function confirmAction(message)" in script
    assert "return window.top.confirm(message);" in script
    assert 'if (!confirmAction("删除服务商「' in script
    assert 'window.confirm("删除服务商' not in script


def test_settings_form_tightens_numbers_and_autosizes_textareas():
    script = web_source()
    css = (WEB_DIR / "app.css").read_text(encoding="utf-8")

    # 数字和下拉输入的值放在标签正下方。
    assert 'const compact = kind === "integer" || kind === "float" || kind === "select";' in script
    assert '${compact ? " compact" : ""}' in script
    assert 'class: `field${wide ? " wide" : ""}' in script
    # 文本框随内容伸缩，但有最小与最大高度。
    assert "const TEXTAREA_MIN = 74;" in script
    assert "const TEXTAREA_MAX = 320;" in script
    assert "function fitTextarea(area)" in script
    assert "function fitTextareas(root)" in script
    assert '"data-autosize": "1"' in script
    assert "fitTextareas(view);" in script
    # 隐藏容器不参与测高；展开后再测，溢出滚动由 CSS 按实际可视高度决定。
    sizing = function_source("fitTextarea")
    assert sizing.index("!area.clientHeight") < sizing.index('area.style.height = "auto"')
    assert "style.overflowY" not in sizing
    assert "if (studioSettingsOpen) ctx.ui.fitTextareas(body);" in script
    assert "overflow-y: auto" in css.split(".field textarea.grow {")[1].split("}")[0]

    for selector in (
        ".field.compact",
        '.field.compact input[type="number"]',
        ".field.compact select",
        ".field textarea.grow",
    ):
        assert selector in css
    assert "flex-direction: row" not in css.split(".field.compact {")[1].split("}")[0]


def test_access_whitelist_uses_the_list_item_editor():
    script = web_source()

    assert 'if (sectionKey === "section_access" && field === "whitelist")' in script
    assert "return listField(sectionKey, field, item, value);" in script
    assert 'state.config[sectionKey][field] = draft.join("\\n");' in script
    # 弹窗标题沿用字段名，例如「白名单列表」。
    assert 'title: label.endsWith("列表") ? label : `${label}列表`' in script
    assert '"data-list-title": options.title' in script


def test_result_origin_allowlist_uses_the_list_item_editor():
    script = web_source()

    assert (
        'if (sectionKey === "section_advanced" && field === "trusted_result_origins")'
        in script
    )


def test_preset_editor_button_sits_next_to_the_chip():
    script = web_source()
    body = function_source("presetField")

    # 不插入占位；按钮紧跟本行标签。
    assert 'el("span", { class: "spacer" })' not in body
    assert "chip-add" in body
    assert body.count("row.append(") >= 2
    assert "presets-edit" in body


def test_advanced_section_exposes_network_knobs():
    schema = json.loads((WEB_DIR.parent / "schema.json").read_text(encoding="utf-8"))
    fields = schema["section_advanced"]["fields"]

    for name in (
        "download_timeout_seconds",
        "image_max_mb",
        "video_max_mb",
        "trusted_result_origins",
        "allow_private_result_origins",
    ):
        assert name in fields, f"缺少高级设置字段：{name}"
    assert schema["section_advanced"]["collapsed"] is True
    for name in ("thumb_width", "thumb_format", "preview_size", "preview_format"):
        assert name not in fields, f"{name} 应属于画廊设置"


def test_gallery_section_owns_the_encoding_knobs():
    schema = json.loads((WEB_DIR.parent / "schema.json").read_text(encoding="utf-8"))
    fields = schema["section_gallery"]["fields"]

    for name in (
        "thumb_quality",
        "thumb_format",
        "preview_quality",
        "preview_format",
    ):
        assert name in fields, f"缺少画廊设置字段：{name}"
    assert fields["thumb_format"]["type"] == "select"
    assert fields["thumb_format"]["options"] == ["webp", "jpeg"]
    assert fields["preview_format"]["type"] == "select"
    assert fields["preview_format"]["options"] == ["jpeg", "webp"]
    assert "thumb_width" not in fields
    assert "preview_size" not in fields


def test_settings_page_renders_select_fields_as_dropdowns():
    script = web_source()

    assert 'kind === "select"' in script
    assert '"data-section-field": field' in script


def test_video_whitelist_uses_the_list_item_editor():
    script = web_source()

    assert 'if (sectionKey === "section_features" && field === "video_whitelist")' in script
    branch = script.split('field === "video_whitelist"')[1].split("if (sectionKey")[0]
    assert "return listField(sectionKey, field, item, value);" in branch
    # 列表摘要上的按钮走 list-edit，最后仍然落到同一个列表编辑器。
    assert "function listField(sectionKey, field, item, value)" in script
    assert 'data-action": "list-edit"' in script
    assert "target: `section:${sectionKey}:${field}`" in script
    assert "function openListEditorFor(target, title)" in script
    opener = function_source("openListEditorFor")
    assert "openListEditor({" in opener
    assert "function openListEditor(options)" in script


def test_video_row_puts_the_list_summary_beside_the_switch():
    script = web_source()
    css = (WEB_DIR / "app.css").read_text(encoding="utf-8")

    # 开关这一行自己开 field-row，白名单从正常顺序里跳过，不会重复渲染。
    row = script.split('field === "video_enabled"')[1].split("continue;")[0]
    assert "fields.video_whitelist" in row
    assert "merged.add(\"video_whitelist\");" in row
    assert "function switchListRow(switchField, listSummary)" in script
    assert 'class: "field-row feature-row"' in script

    # 两列各自贴顶；列表摘要只占自己那一列，标签多了在本列内换行。
    rule = css.split(".field-row.feature-row {")[1].split("}")[0]
    assert "align-items: start;" in rule
    narrow = css.split(".field-row.feature-row > .field.wide {")[1].split("}")[0]
    assert "grid-column: auto;" in narrow
    # 复用已有的 chip 换行容器。
    assert "flex-wrap: wrap;" in css.split(".preset-row {")[1].split("}")[0]


def _export_trace(scenario: str, disposition: str = 'attachment; filename="aiimg-test.zip"') -> dict:
    """完整模块里的导出控制器，只使用有界浏览器/传输假对象。"""
    return run_web_scenario(scenario, _EXPORT_SCENARIOS, disposition=disposition)


@pytest.mark.parametrize(("disposition", "filename"), [
    ('attachment; filename="aiimg-test.zip"', "aiimg-test.zip"),
    ('attachment; filename="folder/sub/aiimg.zip"', "aiimg.zip"),
    (r'attachment; filename="folder\sub\aiimg.zip"', "aiimg.zip"),
    ("", "aiimg-records.zip"),
])
def test_export_download_starts_with_credentials_and_releases_owned_url(disposition, filename):
    trace = _export_trace("zip", disposition)

    assert trace["fetches"] == [{
        "url": "/api/plugin/kira_plugin_aiimg/aiimg/export?days=7",
        "options": {"credentials": "same-origin"},
    }]
    assert trace["inflight"] == {"exporting": True, "disabled": True}
    assert trace["after"] == {"exporting": False, "disabled": False}
    assert trace["links"] == [{
        "href": "blob:aiimg-export", "download": filename,
        "clicks": 1, "removals": 1, "attached": True,
    }]
    assert trace["notices"] == [{"message": "导出记录下载已开始", "type": ""}]
    assert trace["created_sizes"] == [24]
    assert trace["revoked_before_timers"] == []
    assert trace["timer_delays"] == [1000]
    assert trace["revoked"] == ["blob:aiimg-export"]


@pytest.mark.parametrize(("scenario", "message"), [
    ("json_error", "最近7天没有可导出的记录"),
    ("json_auth", "登录已失效"),
    ("json_message", "导出被拒绝"),
    ("json_unknown", "导出没有成功（422）"),
    ("malformed_json", "导出没有成功（200）"),
    ("server_error", "导出没有成功（500）"),
    ("html", "导出响应不是压缩包，请确认登录状态后重试"),
    ("empty_zip", "导出压缩包为空，请重试"),
    ("network_error", "network offline"),
    ("blob_error", "body interrupted"),
])
def test_export_errors_do_not_download_and_restore_the_button(scenario, message):
    trace = _export_trace(scenario)

    assert len(trace["fetches"]) == 1
    assert trace["inflight"] == {"exporting": True, "disabled": True}
    assert trace["after"] == {"exporting": False, "disabled": False}
    assert trace["notices"] == [{"message": message, "type": "error"}]
    assert trace["links"] == []
    assert trace["created_sizes"] == []
    assert trace["timer_delays"] == []
    assert trace["revoked"] == []


def test_export_duplicate_click_does_not_fetch_twice_or_release_the_first_request():
    trace = _export_trace("duplicate")

    assert len(trace["fetches"]) == 1
    assert trace["duplicate"] == {
        "exporting": True, "disabled": True, "second_disabled": False, "fetch_count": 1,
    }
    assert trace["after"] == {"exporting": False, "disabled": False}
    assert len(trace["links"]) == 1 and trace["links"][0]["clicks"] == 1
    assert trace["notices"] == [{"message": "导出记录下载已开始", "type": ""}]
    assert trace["revoked"] == ["blob:aiimg-export"]


def test_export_already_busy_is_not_reset_by_an_ignored_click():
    trace = _export_trace("already_busy")

    assert trace["fetches"] == []
    assert trace["links"] == []
    assert trace["notices"] == []
    assert trace["after"] == {"exporting": True, "disabled": False}
    assert trace["timer_delays"] == []


def test_export_download_dispatch_error_still_removes_the_link_and_releases_the_url():
    trace = _export_trace("click_error")

    assert trace["after"] == {"exporting": False, "disabled": False}
    assert trace["notices"] == [{"message": "download blocked", "type": "error"}]
    assert trace["links"][0]["clicks"] == 1
    assert trace["links"][0]["removals"] == 1
    assert trace["revoked_before_timers"] == []
    assert trace["timer_delays"] == [1000]
    assert trace["revoked"] == ["blob:aiimg-export"]

