// 概览与统计卡片；数值通过文本节点渲染，最近任务交给任务组件读取。

export function createOverviewView(ctx) {
  const { state, render, providerRow, loadRecentTasks } = ctx;
  const { el, iconNode, $ } = ctx.ui;


  function statCard(iconName, label, value, foot, unit = "", valueId = "") {
    // 一律用文本节点：卡片上的数字来自接口，没必要为了一行小字开一条
    // innerHTML 通道，值里混进 HTML 就等于给自己留了注入点。
    const valueNode = el("div", { class: "value", id: valueId || undefined }, String(value ?? ""));
    if (unit) valueNode.append(el("small", {}, String(unit)));
    return el(
      "div",
      { class: "card stat" },
      el("div", { class: "label" }, iconNode(iconName), el("span", {}, label)),
      valueNode,
      el("div", { class: "foot" }, foot || "")
    );
  }

  const mountedStats = new WeakMap();

  function statValues() {
    const queue = state.status?.queue || {};
    const gallery = state.status?.gallery || {};
    const providers = state.config.providers || [];
    const ready = state.status?.ready ? "正常" : "未就绪";
  
    return [
      [
        "plug",
        "服务商",
        providers.length,
        `生图 ${(state.status?.image_providers || []).length} · 视频 ${(state.status?.video_providers || []).length}`,
        "家"
      ],
      [
        "zap",
        "队列",
        queue.running || 0,
        `并行上限 ${queue.max_running ?? "-"} · 排队上限 ${queue.max_queued ?? "-"}`,
        `运行 / ${queue.waiting || 0} 等待`
      ],
      [
        "gallery",
        "画廊",
        gallery.total || 0,
        `收藏 ${gallery.favorites || 0} 张`,
        "张"
      ],
      ["info", "运行状态", ready, `版本 ${state.status?.version || "-"}`],
    ];
  }

  function refreshOverviewStats(root) {
    const mounted = mountedStats.get(root);
    if (!mounted || mounted.node.parentNode !== root) return false;
    for (const [index, values] of statValues().entries()) {
      const previous = mounted.cards[index];
      if (previous && values.every((value, i) => value === previous.values[i])) continue;
      const next = statCard(...values);
      if (previous) {
        mounted.node.insertBefore(next, previous.node);
        previous.node.remove();
      } else mounted.node.append(next);
      mounted.cards[index] = { values, node: next };
    }
    return true;
  }

  function renderOverview(root) {
    const providers = state.config.providers || [];
    const stats = el("div", { class: "grid-stats" });
    const providerCard = el("div", { class: "card" });
    providerCard.append(
      el(
        "div",
        { class: "card-head" },
        el("h2", {}, "服务商"),
        el("span", { class: "sub" }, "点一行去编辑"),
        el("span", { class: "spacer" }),
        el(
          "button",
          { class: "btn small ghost", type: "button", "data-action": "goto", "data-view": "providers" },
          "打开服务商",
          iconNode("arrow")
        )
      )
    );
    if (!providers.length) {
      providerCard.append(
        el(
          "div",
          { class: "blank" },
          iconNode("plug"),
          el("strong", {}, "还没有服务商"),
          el("p", {}, "先去服务商页面添加一家，然后保存")
        )
      );
    } else {
      const body = el("div", {});
      for (const provider of providers) {
        const template = state.templates.find((item) => item.key === provider.template_key);
        body.append(providerRow(provider, template, () => {
          state.view = "providers";
          state.providerTab = "connections";
          state.selected = provider.id;
          location.hash = "#providers";
          render();
        }));
      }
      providerCard.append(body);
    }
  
    const tasksCard = el("div", { class: "card" });
    tasksCard.append(
      el(
        "div",
        { class: "card-head" },
        el("h2", {}, "最近任务"),
        el("span", { class: "spacer" }),
        el(
          "button",
          { class: "btn small ghost", type: "button", "data-action": "goto", "data-view": "tasks" },
          "全部任务"
        )
      )
    );
    tasksCard.append(el("div", { id: "overview-tasks", class: "empty" }, "读取中…"));
  
    root.append(stats, providerCard, tasksCard);
    mountedStats.set(root, { node: stats, cards: [] });
    refreshOverviewStats(root);
    loadRecentTasks();
  }

  return { statCard, renderOverview, refreshOverviewStats };
}
