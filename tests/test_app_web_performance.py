"""工作台首屏、增量更新和真实入口事件回归；不发出本地夹具以外的请求。"""
from pathlib import Path

from web_module_driver import run_native_web_scenario


APP_SCENARIO = r"""
(async () => {
  const mode = input.mode;
  const initial = mode === 'tasks' ? 'tasks' : mode === 'studio' ? 'studio' : 'overview';
  location.hash = '#' + initial;
  const view = root('view'), nav = root('nav'), refresh = root('btn-refresh');
  for (const id of ['theme-toggle', 'version']) root(id);
  FakeElement.prototype.setSelectionRange = function() {};
  const windowEvents = new Map(), timers = new Map(), intervals = new Map();
  let clock = 0, phase = 0, metricsRelease, filesRelease, configFailures = mode === 'retry' ? 2 : 0;
  window.addEventListener = (event, action) => windowEvents.set(event, action);
  window.setTimeout = (run, delay) => { const id = ++clock; timers.set(id, {run,delay}); return id; };
  window.clearTimeout = id => timers.delete(id);
  window.setInterval = (run, delay) => { const id = ++clock; intervals.set(id, {run,delay}); return id; };
  window.clearInterval = id => intervals.delete(id);
  const navigate = async target => { location.hash = '#' + target; await windowEvents.get('hashchange')(); };
  const fire = (node, type = 'click') => Promise.all((node.events[type] || []).map(call => call({target: node, currentTarget: node})));
  const tick = async () => { for (let i = 0; i < 80; i++) await Promise.resolve(); };
  const requests = [];
  const status = () => ({ready: true, version: '0.15.0', image_providers: ['test'],
    gallery: {total: phase ? 18 : 14, favorites: 2},
    queue: {running: 1, waiting: phase ? 2 : 0, max_running: 2, max_queued: 8}});
  function response(payload, code = 200) {
    return {ok: code === 200, status: code, headers: {get: () => 'application/json'},
      json: async () => structuredClone(payload)};
  }
  globalThis.fetch = async function(url, options) {
    const prefix = '/api/plugin/kira_plugin_aiimg/aiimg';
    if (typeof url !== 'string' || !url.startsWith(prefix + '/')) throw Error('意外的请求地址 ' + url);
    if (options.method) throw Error('测试不允许写请求');
    const path = url.slice(prefix.length);
    requests.push(path);
    if (path === '/config' || path === '/config?lite=1') {
      if (configFailures) { configFailures--; return response({error: '测试离线'}, 503); }
      return response({config: {providers: [{id: 'test', template_key: 'openai', models: []}]},
        revision: 'r1', templates: [{key: 'openai', label: '兼容接口'}],
        status: status(), notes: ['现场提示']});
    }
    if (path === '/metrics') {
      if (mode === 'overview' && !phase) return await new Promise(resolve => {
        metricsRelease = () => resolve(response({providers: [{id: 'test', success_rate: 0.5, p50_ms: 1200}]}));
      });
      return response({providers: [{id: 'test', cooling_seconds: phase ? 7 : 0}]});
    }
    if (path === '/files') {
      if (mode === 'overview' && !phase) return await new Promise(resolve => {
        filesRelease = () => resolve(response({files: []}));
      });
      return response({files: []});
    }
    if (path === '/status') return response(status());
    if (path === '/tasks?limit=6' || path === '/tasks?limit=100') return response({tasks: []});
    if (path === '/studio') return response({items: [{id: 'm0', name: phase ? '服务器新名字' : '最初素材',
      category: 'style', prompt: '合成记录', description: '', aliases: [], image: '', use_image: false}], total: 1});
    throw Error('从未授权的夹具路径 ' + path);
  };
  await import('./app.js');
  await tick();
  const item = name => nav.querySelector('[data-nav="' + name + '"]');
  const count = name => item(name).querySelector('.count')?.textContent || '';
  const configReads = () => requests.filter(request => request.startsWith('/config')).length;
  if (mode === 'retry') {
    const loading = view.querySelector('.sk-hint')?.textContent;
    const quiet = root('toast').textContent;
    const retryTimer = [...timers.values()].find(t => t.delay === 900);
    retryTimer.run(); await tick();
    const failed = view.textContent;
    const initialReads = configReads();
    const retry = view.querySelector('[data-action="boot-retry"]');
    view.dispatchEvent(Object.assign(new Event('click'), {target: retry}));
    await tick();
    return {loading, quiet, failed, initialReads, requests, recovered: !!view.querySelector('#overview-tasks')};
  }
  if (mode === 'tasks') {
    const holder = view.querySelector('#task-holder');
    const navTask = item('tasks');
    const initialRequests = [...requests], time = [...intervals.values()][0];
    await navigate('tasks');
    const afterSame = requests.length;
    phase = 1;
    time.run(); await tick();
    const countAfterPoll = count('tasks');
    const sameHolder = holder === view.querySelector('#task-holder');
    await navigate('overview'); await tick();
    return {initialRequests, afterSame, period: time.delay, countAfterPoll, sameHolder,
      sameNav: navTask === item('tasks'), current: item('overview').getAttribute('aria-current'),
      oldCurrent: navTask.getAttribute('aria-current'), intervals: intervals.size, requests};
  }
  if (mode === 'studio') {
    const oldCard = view.querySelector('[data-item-id="m0"]');
    const editor = oldCard.querySelectorAll('button').find(node => node.textContent.trim() === '编辑');
    await fire(editor);
    const opened = view.querySelector('.st-modal'), setting = view.querySelector('.st-settings');
    const name = opened.querySelector('input[type="text"]');
    name.value = '保持这个草稿'; await fire(name, 'input');
    phase = 1;
    const first = fire(refresh), second = fire(refresh);
    await Promise.all([first, second]); await tick();
    return {requests, draft: name.value, same: opened === view.querySelector('.st-modal'),
      settingsUpdated: setting !== view.querySelector('.st-settings'),
      serverName: view.querySelector('[data-item-id="m0"] .st-name').textContent,
      refreshAvailable: !refresh.disabled};
  }
  const taskBox = view.querySelector('#overview-tasks'), navGallery = item('gallery');
  const stats = view.querySelector('.grid-stats'), firstStat = stats.children[0], queue = stats.children[1];
  const provider = view.querySelector('.provider-row');
  const early = {hasTasks: taskBox.textContent, count: count('gallery'), metricsPending: !provider.querySelector('.health'),
    requests: [...requests]};
  metricsRelease(); filesRelease(); await tick();
  const afterMetrics = {providerSame: provider === view.querySelector('.provider-row'), health: provider.querySelector('.health').textContent};
  phase = 1;
  await fire(refresh); await tick();
  return {early, afterMetrics, requests, count: count('gallery'), notes: root('notes').textContent,
    sameNav: navGallery === item('gallery'), sameTaskBox: taskBox === view.querySelector('#overview-tasks'),
    sameStats: stats === view.querySelector('.grid-stats'), sameProviderStat: firstStat === stats.children[0],
    queueUpdated: queue !== stats.children[1], updatedHealth: provider.querySelector('.health').textContent};
})()
"""


def test_first_overview_load_and_refresh_do_not_remount_or_duplicate_requests(tmp_path: Path):
    result = run_native_web_scenario(tmp_path, APP_SCENARIO, mode="overview")
    assert result["early"]["hasTasks"] == "还没有任务记录"
    assert result["early"]["count"] == "14" and result["early"]["metricsPending"]
    assert sorted(result["early"]["requests"]) == sorted(["/config", "/files", "/metrics", "/tasks?limit=6"])
    assert result["afterMetrics"] == {"providerSame": True, "health": "成功率 50% · 中位 1.2 秒"}
    assert sorted(result["requests"]) == sorted(["/config", "/files", "/metrics", "/tasks?limit=6"] * 2)
    assert result["updatedHealth"] == "冷却 7 秒" and result["count"] == "18"
    assert result["notes"] == "现场提示"
    assert all(result[k] for k in ("sameNav", "sameTaskBox", "sameStats", "sameProviderStat", "queueUpdated"))


def test_direct_tasks_route_loads_once_and_keeps_five_second_polling(tmp_path: Path):
    result = run_native_web_scenario(tmp_path, APP_SCENARIO, mode="tasks")
    assert sorted(result["initialRequests"]) == sorted(["/config", "/tasks?limit=100", "/files", "/metrics"])
    assert result["afterSame"] == len(result["initialRequests"])
    assert result["intervals"] == 0 and result["period"] == 5000
    assert result["countAfterPoll"] == "3" and result["sameHolder"] and result["sameNav"]
    assert result["current"] == "page" and result["oldCurrent"] is None
    assert result["requests"].count("/tasks?limit=100") == 2
    assert result["requests"].count("/status") == 1 and result["requests"].count("/tasks?limit=6") == 1


def test_topbar_refresh_preserves_material_editor_and_only_refreshes_once(tmp_path: Path):
    result = run_native_web_scenario(tmp_path, APP_SCENARIO, mode="studio")
    assert sorted(result["requests"]) == sorted(["/config", "/studio", "/files", "/metrics"] * 2)
    assert result["same"] and result["settingsUpdated"] and result["refreshAvailable"]
    assert result["draft"] == "保持这个草稿" and result["serverName"] == "服务器新名字"


def test_boot_retries_quietly_then_recovers_with_one_explicit_retry(tmp_path: Path):
    result = run_native_web_scenario(tmp_path, APP_SCENARIO, mode="retry")
    assert result["loading"] == "正在读取配置…" and not result["quiet"]
    assert "配置没有加载出来" in result["failed"] and "测试离线" in result["failed"]
    assert result["initialReads"] == 2 and result["recovered"]
    assert sorted(result["requests"]) == sorted(["/config"] * 3 + ["/files", "/metrics", "/tasks?limit=6"])
