// 任务列表、记录导出与轮询生命周期；请求序号只在本组件内维护。

export function createTaskView(ctx) {
  const { state, api, refreshStatus, statCard, BASE, renderNav, toast } = ctx;
  const { el, iconNode, $ } = ctx.ui;
  const STATUS = {
    queued: ["排队中", "wait"],
    running: ["运行中", "run"],
    succeeded: ["已完成", "ok"],
    partial: ["部分完成", "wait"],
    failed: ["失败", "fail"],
    cancelled: ["已取消", "off"],
    interrupted: ["已中断", "off"],
  };
  const DELIVERY_LABELS = {
    sent: "已送达",
    partial: "只送到一部分",
    failed: "发送失败",
    unknown: "结果未知（可能已送到）",
    interrupted: "插件停止，未发出",
  };
  const DELIVERY_TONES = {
    partial: "off",
    failed: "fail",
    unknown: "off",
    interrupted: "off",
  };
  const ITEM_LABELS = {
    done: "已完成",
    failed: "失败",
    queued: "排队中",
    running: "生成中",
    cancelled: "已取消",
  };
  const KIND_LABELS = {
    generate_image: "文生图",
    edit_image: "改图",
    generate_selfie: "自拍",
    generate_image_batch: "批量文生图",
    edit_image_batch: "批量改图",
    generate_selfie_batch: "批量自拍",
    generate_video: "视频",
  };
  let tasksSeq = 0;
  // 轮询会整体重建列表，展开状态必须留在组件里，否则每 5 秒自己合上。
  const openTasks = new Set();

  function renderRecentTasks(box, tasks) {
    box.replaceChildren();
    if (!tasks.length) {
      box.className = "empty";
      box.textContent = "还没有任务记录";
      return;
    }
    box.className = "";
    box.append(taskList(tasks));
  }

  async function loadRecentTasks() {
    const box = $("#overview-tasks");
    if (!box) return;
    try {
      const data = await api("/tasks?limit=6");
      renderRecentTasks(box, data.tasks || []);
    } catch (error) {
      box.textContent = String(error.message || error);
    }
  }

  async function refreshRecentTasks() {
    // 状态刷新失败时保留已有任务；首次加载仍会直接说明读取错误。
    const data = await api("/tasks?limit=6").catch(() => null);
    const box = $("#overview-tasks");
    if (data && box) {
      renderRecentTasks(box, data.tasks || []);
      renderNav();
    }
  }

  function statusChip(status) {
    const [label, tone] = STATUS[status] || [status || "未知", "wait"];
    return el("span", { class: `chip ${tone}` }, label);
  }

  function taskTime(ts) {
    if (!ts) return "-";
    const date = new Date(Number(ts) * 1000);
    if (Number.isNaN(date.getTime())) return "-";
    const pad = (value) => String(value).padStart(2, "0");
    return `${date.getFullYear()}/${date.getMonth() + 1}/${date.getDate()} ${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
  }

  function taskDurationSeconds(task) {
    const start = Number(task.started_at || 0);
    const end = Number(task.finished_at || 0) || (task.status === "running" ? Date.now() / 1000 : 0);
    if (!start || !end || end < start) return null;
    return Math.round(end - start);
  }

  function formatDuration(seconds) {
    if (seconds === null || seconds === undefined) return "-";
    return seconds >= 60 ? `${Math.floor(seconds / 60)}分${seconds % 60}秒` : `${seconds}秒`;
  }

  function averageTaskTime(tasks) {
    const values = tasks
      .filter((task) => task.status !== "running")
      .map(taskDurationSeconds)
      .filter((value) => value !== null);
    if (!values.length) return "-";
    return formatDuration(Math.round(values.reduce((sum, value) => sum + value, 0) / values.length));
  }

  function deliveryLabel(state) {
    const key = String(state || "");
    return DELIVERY_LABELS[key] || key;
  }

  // 没正常投递的结果用状态标记直接说明，不要求用户悬停后才看到。
  function taskStatusCell(task) {
    const cell = el("div", { class: "task-line-state" });
    const items = Array.isArray(task.items) ? task.items : [];
    cell.append(statusChip(task.status));
    const deliveryTone = DELIVERY_TONES[task.delivery_state];
    if (deliveryTone) {
      cell.append(
        el(
          "span",
          { class: `chip ${deliveryTone}`, title: `投递：${deliveryLabel(task.delivery_state)}` },
          deliveryLabel(task.delivery_state)
        )
      );
    }
    if (items.length) {
      const done = items.filter((item) => item.state === "done").length;
      const failed = items.filter((item) => item.state === "failed").length;
      cell.append(
        el(
          "span",
          { class: `task-line-progress${failed ? " is-fail" : ""}` },
          failed ? `${done}/${items.length} · ${failed} 失败` : `${done}/${items.length}`
        )
      );
    }
    const notes = [];
    if (task.error) notes.push(task.error);
    if (items.length) {
      notes.push(
        ...items.map((item, index) => {
          const label = `${Number(item.index ?? index) + 1}. ${item.state || "未知"}`;
          return item.error ? `${label}：${item.error}` : label;
        })
      );
    }
    if (task.provider) notes.push(`服务商：${task.provider}`);
    if (task.delivery_state) notes.push(`投递：${deliveryLabel(task.delivery_state)}`);
    if (notes.length) cell.title = notes.join("\n");
    return cell;
  }

  function metaRow(label, value) {
    return el(
      "div",
      { class: "task-detail-meta-row" },
      el("span", { class: "task-detail-meta-label" }, label),
      el("span", { class: "task-detail-meta-value" }, String(value))
    );
  }

  function detailText(text, muted) {
    return el("div", { class: `task-detail-text${muted ? " is-muted" : ""}` }, String(text));
  }

  // 展开区：完整提示词 + 每一张的实际提示词、状态与失败原因，都是任务记录里已有的字段。
  function taskDetail(task) {
    const nodes = [];
    const meta = el("div", { class: "task-detail-meta" });
    meta.append(metaRow("任务", task.task_id || "-"));
    meta.append(metaRow("类型", KIND_LABELS[task.kind] || task.kind || "-"));
    if (task.provider) meta.append(metaRow("服务商", task.provider));
    if (task.size) meta.append(metaRow("尺寸", task.size));
    const duration = taskDurationSeconds(task);
    if (duration !== null) meta.append(metaRow("用时", formatDuration(duration)));
    if (task.delivery_state) meta.append(metaRow("投递", deliveryLabel(task.delivery_state)));
    nodes.push(meta);

    nodes.push(el("div", { class: "task-detail-label" }, "提示词"));
    nodes.push(detailText(task.prompt || "（无提示词）"));
    if (task.final_prompt && task.final_prompt !== task.prompt) {
      nodes.push(el("div", { class: "task-detail-label" }, "实际使用的提示词"));
      nodes.push(detailText(task.final_prompt));
    }
    if (task.error) {
      nodes.push(el("div", { class: "task-detail-label" }, "错误说明"));
      nodes.push(detailText(task.error, true));
    }
    const items = Array.isArray(task.items) ? task.items : [];
    if (items.length) {
      nodes.push(el("div", { class: "task-detail-label" }, `每张明细（${items.length} 张）`));
      const list = el("div", { class: "task-detail-items" });
      items.forEach((item, index) => {
        const box = el("div", { class: "task-detail-item" });
        const head = el("div", { class: "task-detail-item-head" });
        head.append(el("span", { class: "task-detail-item-index mono" }, `#${Number(item.index ?? index + 1)}`));
        head.append(
          el(
            "span",
            { class: `task-detail-item-state is-${item.state || "unknown"}` },
            ITEM_LABELS[item.state] || item.state || "未知"
          )
        );
        if (item.image_ref) head.append(el("span", { class: "task-detail-item-ref mono" }, item.image_ref));
        box.append(head);
        if (item.prompt) box.append(detailText(item.prompt));
        if (item.error) box.append(detailText(item.error, true));
        if (!item.prompt && !item.error) box.append(detailText("（还没有记录）", true));
        list.append(box);
      });
      nodes.push(list);
    }
    return nodes;
  }

  function taskLine(task) {
    const prompt = task.prompt || "（无提示词）";
    const id = String(task.task_id || "");
    const entry = el("div", { class: "task-entry" });
    const row = el("div", {
      class: "task-line",
      role: "button",
      tabindex: "0",
      "aria-expanded": "false",
      title: "点开看完整提示词与每张明细",
    });
    row.append(
      el("span", { class: "task-caret", "aria-hidden": "true" }, "▸"),
      el("span", { class: "task-line-time mono" }, taskTime(task.created_at)),
      el("span", { class: "task-line-prompt", title: prompt }, prompt),
      taskStatusCell(task)
    );
    const detail = el("div", { class: "task-detail", hidden: true });
    const drawDetail = () => detail.replaceChildren(...taskDetail(task));
    const setOpen = (open) => {
      if (open) {
        openTasks.add(id);
        drawDetail();
        detail.hidden = false;
        entry.classList.add("is-open");
        row.setAttribute("aria-expanded", "true");
      } else {
        openTasks.delete(id);
        detail.hidden = true;
        entry.classList.remove("is-open");
        row.setAttribute("aria-expanded", "false");
      }
    };
    row.addEventListener("click", () => setOpen(!openTasks.has(id)));
    row.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      setOpen(!openTasks.has(id));
    });
    if (openTasks.has(id)) setOpen(true);
    entry.append(row, detail);
    return entry;
  }

  function taskList(tasks) {
    const list = el("div", { class: "task-list" });
    const alive = new Set();
    for (const task of tasks) {
      alive.add(String(task.task_id || ""));
      list.append(taskLine(task));
    }
    // 记录被保留期清掉后，展开状态也别无限长大。
    for (const id of [...openTasks]) if (!alive.has(id)) openTasks.delete(id);
    return list;
  }

  function renderTasks(root) {
    const queue = state.status?.queue || {};
    const stats = el("div", { class: "grid-stats task-stats" });
    stats.append(
      statCard("play", "运行中", String(queue.running || 0), `并行上限 ${queue.max_running ?? "-"}`),
      statCard("clock", "排队", String(queue.waiting || 0), `等待队列 ${queue.max_queued ?? "-"}`),
      statCard("grid", "队列上限", String(queue.max_queued ?? "-"), "达到上限就不再接新任务"),
      statCard("clock", "每张用时", "-", "最近完成的任务", "", "avg-task-time")
    );
    const card = el("div", { class: "card" });
    card.append(
      el(
        "div",
        { class: "card-head tasks-head" },
        el("h2", {}, "最近任务"),
        el("span", { class: "sub" }, "每 5 秒自动刷新"),
        el("span", { class: "spacer" }),
        el(
          "button",
          {
            class: "btn small ghost",
            type: "button",
            title: "把最近 7 天的任务记录与图片导出成 zip",
            "data-action": "tasks-export"
          },
          iconNode("save"),
          "导出记录"
        ),
        el(
          "button",
          { class: "btn small ghost", type: "button", "data-action": "tasks-refresh" },
          iconNode("refresh"),
          "刷新"
        )
      )
    );
    const holder = el("div", { id: "task-holder" }, el("div", { class: "empty" }, "读取中…"));
    card.append(holder);
    root.append(stats, card);
    loadTasks();
    startPolling();
  }

  async function loadTasks() {
    const holder = $("#task-holder");
    if (!holder) return;
    // 5 秒轮询和「刷新」可能同时在飞：只让最后一次请求落到页面上。
    const seq = ++tasksSeq;
    const destinationCurrent = () => seq === tasksSeq && state.view === "tasks" &&
      holder.isConnected && $("#task-holder") === holder;
    try {
      const data = await api("/tasks?limit=100");
      if (!destinationCurrent()) return;
      state.tasks = data.tasks || [];
      const average = $("#avg-task-time");
      if (average) average.textContent = averageTaskTime(state.tasks);
      holder.replaceChildren();
      if (!state.tasks.length) {
        holder.append(el("div", { class: "empty" }, "还没有任务"));
        return;
      }
      holder.append(taskList(state.tasks));
    } catch (error) {
      if (!destinationCurrent()) return;
      holder.replaceChildren(el("div", { class: "empty" }, String(error.message || error)));
    }
  }

  async function exportRecords(button) {
    if (state.exporting) return;
    state.exporting = true;
    if (button) button.disabled = true;
    let objectUrl = "";
    let link = null;
    try {
      const response = await fetch(`${BASE}/export?days=7`, {
        credentials: "same-origin",
      });
      const contentType = (response.headers.get("content-type") || "").toLowerCase();
      if (contentType.includes("application/json")) {
        const data = await response.json().catch(() => null);
        const detail = data && (data.error || data.detail || data.message);
        throw new Error(typeof detail === "string" ? detail : `导出没有成功（${response.status}）`);
      }
      if (!response.ok) throw new Error(`导出没有成功（${response.status}）`);
      if (!contentType.includes("application/zip")) {
        throw new Error("导出响应不是压缩包，请确认登录状态后重试");
      }
      const archive = await response.blob();
      if (!archive.size) throw new Error("导出压缩包为空，请重试");
      objectUrl = URL.createObjectURL(archive);
      const disposition = response.headers.get("content-disposition") || "";
      const filename = disposition.match(/filename="?([^";]+)"?/i);
    link = document.createElement("a");
    link.href = objectUrl;
    link.download = (filename && filename[1].split(/[\\/]/).pop()) || "aiimg-records.zip";
    document.body.append(link);
    link.click();
    toast("导出记录下载已开始");
  } catch (error) {
    toast(String(error.message || error), "error");
    } finally {
      if (link) link.remove();
      // 等浏览器开始下载后再释放临时文件 URL。
      if (objectUrl) window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
      state.exporting = false;
      if (button) button.disabled = false;
    }
  }

  function startPolling() {
    stopPolling();
    if (state.view !== "tasks") return;
    state.polling = window.setInterval(() => {
      loadTasks();
      refreshStatus();
    }, 5000);
  }

  function stopPolling() {
    if (state.polling) {
      window.clearInterval(state.polling);
      state.polling = 0;
    }
  }

  function handleTaskAction(button) {
    const action = button.dataset.action;
    if (action === "tasks-export") {
      exportRecords(button);
      return true;
    }
    if (action === "tasks-refresh") {
      loadTasks();
      refreshStatus();
      return true;
    }
    return false;
  }

  return { loadRecentTasks, statusChip, taskTime, taskDurationSeconds, formatDuration, averageTaskTime, deliveryLabel, taskStatusCell, taskLine, taskList, renderTasks, loadTasks, exportRecords, startPolling, stopPolling, handleTaskAction, renderRecentTasks, refreshRecentTasks };
}
