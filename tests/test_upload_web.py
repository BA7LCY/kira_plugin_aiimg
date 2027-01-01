"""Exercise the real settings components and PUT handler against a temporary config."""
import json
from pathlib import Path

from test_plugin_lifecycle import (
    _Ctx, _HostAwareManager, _config, _fastapi_stub, plugin_module,  # noqa: F401
)
from web_module_driver import run_native_web_scenario


SCENARIO = r"""async () => {
  const {createUiControls} = await import('./ui-controls.js');
  const {createSettingsView} = await import('./settings-view.js');
  const {createConfigurationState} = await import('./configuration-state.js');
  const state = {view:'settings', config:input.config, original:structuredClone(input.config),
    sections:{upload:input.sections.upload}, revision:input.revision, modelSelectionEpoch:0};
  const ui = createUiControls({state,icon:()=>null});
  const root = document.createElement('div');
  document.body.append(root);
  const requests = [];
  const ctx = {state, ui:{...ui,$:()=>root,toast:()=>{}}, updateTopbar:()=>{},
    render:()=>{root.replaceChildren(); view.renderSettings(root);},
    api:async (url,opts)=>{
      const payload = JSON.parse(opts.body);
      requests.push(payload);
      if (typeof input.live === 'function') return input.live(url,opts);
      return {config:{...state.config,upload:{...payload.config.upload,secret_key:'••••••••'}},revision:'saved'};
    }};
  const view = createSettingsView(ctx);
  const config = createConfigurationState(ctx);
  const get = key => root.querySelector('[data-section-field="'+key+'"]');
  function set(key, value) {
    const control = get(key);
    if (!control) throw new Error('missing '+key);
    if(typeof value === 'boolean') control.checked = value; else control.value = value;
    view.onSettingsChange(control);
  }
  const original = state.sections;
  state.sections = Object.fromEntries(Object.entries(input.sections).map(([key, item]) =>
    [key, {name:item.name, fields:{}}]));
  ctx.render();
  const expected = Object.keys(input.sections).filter(k => !['upload','section_studio'].includes(k));
  expected.splice(expected.indexOf('section_queue'), 0, 'upload');
  const titles = Array.from(root.querySelectorAll('h2'), node => node.textContent);
  if (JSON.stringify(titles) !== JSON.stringify(expected.map(k => input.sections[k].name))) {
    throw new Error('settings order: '+JSON.stringify(titles));
  }
  state.sections = original;
  ctx.render();
  if (!get('file_field') || get('bucket')) throw new Error('default fields');
  if (!get('enabled').checked) set('enabled',true);
  set('format','post');
  if(get('file_field')) throw new Error('raw post');
  set('format','put');
  if(get('file_field')) throw new Error('raw put');
  set('format','multipart');
  if(!get('file_field')) throw new Error('multipart');
  if (input.http) {
    const before = {};
    for (const [key, value] of Object.entries(input.http)) {
      const control = get(key);
      if (control.getAttribute('type') !== 'text') throw new Error('not plaintext: '+key);
      before[key] = control.value;
      set(key, value);
    }
    set('url', 'https://images.example.test/upload');
    if (!config.dirty() || !await config.save()) throw new Error('HTTP save failed');
    return {before, payload:requests[0], count:requests.length, dirty:config.dirty()};
  }
  set('backend','s3');
  if(get('url') || !get('bucket')) throw new Error('s3 fields');
  set('delivery','link'); set('bucket','test-bucket'); set('access_key','demoid');
  set('secret_key','offline-test-value'); set('endpoint','https://s3.example.test');
  set('public_url','https://images.example.test');
  if(!config.dirty() || !await config.save()) throw new Error('save failed');
  return {payload:requests[0],count:requests.length,masked:get('secret_key').value,
          kind:get('secret_key').getAttribute('type'),dirty:config.dirty()};
}"""


async def test_upload_form_save_round_trip(plugin_module, tmp_path, monkeypatch):  # noqa: F811
    _fastapi_stub(monkeypatch)
    original = _config()
    p = plugin_module.AIImagePlugin(_Ctx(tmp_path), original)
    p._data_dir = tmp_path
    manager = _HostAwareManager(original, plugin_module.PLUGIN_ID)
    manager.get_plugin_config = lambda ident: manager.plugin_configs[ident]
    p.ctx.plugin_mgr = manager
    monkeypatch.setattr(plugin_module.kira_runtime, "_host_plugin_config_dir", lambda: tmp_path)
    try:
        blank = {"auth_value": "", "headers": "", "params": ""}
        previous = blank
        for step, fields in enumerate((
            {"auth_value": "Demo first", "headers": '{"X-Demo":"first"}', "params": '{"prompt":"{{prompt}}"}'},
            {"auth_value": "Demo second", "headers": '{"X-Demo":"second"}', "params": '{"album":"art"}'},
            blank,
        )):
            page = tmp_path / f"http-{step}"
            page.mkdir()
            info = await p.api_config(lite=True)
            result = run_native_web_scenario(page, "(" + SCENARIO + ")()", http=fields, **info)
            assert result["before"] == previous and result["count"] == 1 and not result["dirty"]
            saved = await p.api_save_config(result["payload"])
            for response in (saved, await p.api_config(lite=True)):
                assert {k: response["config"]["upload"][k] for k in fields} == fields
            previous = fields
        info = await p.api_config(lite=True)
        result = run_native_web_scenario(tmp_path, "(" + SCENARIO + ")()", **info)
        assert result["count"] == 1 and not result["dirty"]
        assert result["kind"] == "password" and result["masked"] == "••••••••"
        saved = await p.api_save_config(result["payload"])
        assert "offline-test-value" not in str(saved)
        path = Path(tmp_path, plugin_module.PLUGIN_ID + ".json")
        upload = json.loads(path.read_text(encoding="utf-8"))["upload"]
        assert upload["backend"] == "s3" and upload["delivery"] == "link"
        assert upload["secret_key"] == "offline-test-value"
        assert (await p.api_config(lite=True))["config"]["upload"]["secret_key"] == "••••••••"
    finally:
        await p.terminate()
