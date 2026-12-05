"""离线加载实际 Web 模块：只替换浏览器环境与外部传输，不复制业务逻辑。"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath

import pytest

WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def node_executable() -> str | None:
    """沿用调用者指定的 Node，不改全局 PATH 或安装依赖。"""
    return os.environ.get("KIRA_MODEL_PRESET_TEST_NODE") or shutil.which("node")


def web_module_sources() -> dict[str, str]:
    """收集真实文件；JS 加载器只递归链接入口实际引用到的模块。"""
    return {
        path.relative_to(WEB_DIR).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(WEB_DIR.rglob("*.js"))
    }


def _reachable_sources() -> dict[str, str]:
    sources = web_module_sources()
    reached: dict[str, str] = {}
    pending = ["app.js"]
    imports = re.compile(
        r"^[ \t]*import\s+(?:[^;]*?\s+from\s+)?[\"'](\.[^\"']+)[\"']\s*;",
        re.MULTILINE,
    )
    while pending:
        name = pending.pop()
        if name in reached:
            continue
        source = sources[name]
        reached[name] = source
        for specifier in imports.findall(source):
            parts = list(PurePosixPath(name).parent.parts)
            for part in PurePosixPath(specifier).parts:
                if part == "..":
                    if not parts:
                        raise AssertionError(f"Web import 越过根目录：{name} -> {specifier}")
                    parts.pop()
                elif part != ".":
                    parts.append(part)
            pending.append("/".join(parts))
    return reached


def web_source() -> str:
    """仅供静态断言：读取入口实际依赖图，不作为可执行替代源码。"""
    return "\n".join(_reachable_sources().values())


def function_source(name: str) -> str:
    """仅供源码约束断言，按实际声明缩进定位；绝不交给 VM 执行。"""
    declaration = re.compile(
        rf"^(?P<indent>[ \t]*)(?:export[ \t]+)?(?:async[ \t]+)?function[ \t]+{re.escape(name)}[ \t]*\(",
        re.MULTILINE,
    )
    matches = [
        (path, source, match)
        for path, source in _reachable_sources().items()
        if (match := declaration.search(source)) is not None
    ]
    assert len(matches) == 1, f"必须唯一定位实际函数 {name}：{[path for path, _, _ in matches]}"
    path, source, match = matches[0]
    end = re.compile(rf"^{re.escape(match['indent'])}\}}[ \t]*;?[ \t]*$", re.MULTILINE).search(source, match.end())
    assert end is not None, f"实际函数未找到结束行：{path}:{name}"
    return source[match.start():end.end()]


_DOM = r"""
const nodes = [];
function selectorParts(selector, separator) {
  const parts = []; let part = '', bracket = 0, paren = 0, quote = '';
  for (const char of selector.trim()) {
    if (quote) { part += char; if (char === quote) quote = ''; continue; }
    if (char === '"' || char === "'") { quote = char; part += char; continue; }
    if (char === '[') bracket += 1;
    if (char === ']') bracket -= 1;
    if (char === '(') paren += 1;
    if (char === ')') paren -= 1;
    if (!bracket && !paren && separator !== ',' && /[>+~]/.test(char)) {
      if (part) parts.push(part); parts.push(char); part = ''; continue;
    }
    const split = !bracket && !paren && (separator === ',' ? char === ',' : /\s/.test(char));
    if (split) { if (part) parts.push(part); part = ''; } else part += char;
  }
  if (part) parts.push(part);
  return parts;
}
class FakeElement {
  constructor(tag, text = '') {
    this.tag = String(tag); this.tagName = this.tag.toUpperCase(); this.nodeType = tag === '#text' ? 3 : 1;
    this.children = []; this.parentNode = null; this.dataset = {}; this.attrs = {};
    this.style = {}; this.events = {}; this._text = String(text); this._value = '';
    this.checked = false; this.selected = false; this.disabled = false; this.scrollHeight = 40;
    this.isConnected = true; this.rect = { width: 500, height: 40, top: 0, left: 0, bottom: 40, right: 500 };
    this.paused = true; this.currentTime = 0; this.readyState = 0;
    this.loadCalls = 0; this.pauseCalls = 0; this.playCalls = 0; this.srcAssignments = [];
    this.controls = false; this.autoplay = false; this.muted = false; this.defaultMuted = false;
    this.playsInline = false; this.preload = '';
    const owner = this;
    this.classList = {
      add(...values) { const set = new Set(owner.className.split(/\s+/).filter(Boolean)); values.forEach(value => set.add(value)); owner.className = [...set].join(' '); },
      remove(...values) { const set = new Set(owner.className.split(/\s+/).filter(Boolean)); values.forEach(value => set.delete(value)); owner.className = [...set].join(' '); },
      contains(value) { return owner.className.split(/\s+/).includes(value); },
      toggle(value, force) { const active = force === undefined ? !this.contains(value) : Boolean(force); if (active) this.add(value); else this.remove(value); return active; },
    };
    nodes.push(this);
  }
  get className() { return this.attrs.class || ''; }
  set className(value) { this.attrs.class = String(value); }
  get id() { return this.attrs.id || ''; }
  set id(value) { this.setAttribute('id', value); }
  get outerHTML() {
    const escape = value => String(value).replace(/[&<>"]/g, character => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[character]);
    if (this.nodeType === 3) return escape(this._text);
    const attributes = Object.entries(this.attrs).map(([key, value]) => ' ' + key + '="' + escape(value) + '"').join('');
    const open = '<' + this.tag + attributes + '>';
    if (!this.namespaceURI && ['AREA', 'BASE', 'BR', 'COL', 'EMBED', 'HR', 'IMG', 'INPUT', 'LINK', 'META', 'PARAM', 'SOURCE', 'TRACK', 'WBR'].includes(this.tagName)) return open;
    return open + escape(this._text) + this.children.map(node => node.outerHTML).join('') + '</' + this.tag + '>';
  }
  get src() { return this.attrs.src || ''; }
  set src(value) { this.attrs.src = String(value); this.srcAssignments.push(String(value)); }
  pause() { this.pauseCalls += 1; this.paused = true; }
  load() { this.loadCalls += 1; }
  play() { this.playCalls += 1; throw new Error('Fake grid media must never request playback'); }
  get parentElement() { return this.parentNode; }
  get firstElementChild() { return this.children.find(node => node.nodeType === 1) || null; }
  get previousElementSibling() {
    if (!this.parentNode) return null;
    const before = this.parentNode.children.slice(0, this.parentNode.children.indexOf(this));
    return before.filter(node => node.nodeType === 1).pop() || null;
  }
  get textContent() { return this._text + this.children.map(node => node.textContent).join(''); }
  set textContent(value) { this.replaceChildren(); this._text = String(value); }
  get options() { return this.querySelectorAll('option'); }
  get value() {
    if (this.tagName === 'SELECT' && !this._explicitValue) {
      const option = this.options.find(node => node.selected) || this.options[0]; return option ? option.value : '';
    }
    return this._value;
  }
  set value(value) { this._value = String(value); this._explicitValue = true; }
  setAttribute(key, value) {
    this.attrs[key] = String(value);
    if (key.startsWith('data-')) this.dataset[key.slice(5).replace(/-([a-z])/g, (_, char) => char.toUpperCase())] = String(value);
    if (key === 'value') this.value = value;
    if (key === 'checked') this.checked = true;
    if (key === 'selected') this.selected = true;
    if (key === 'disabled') this.disabled = true;
  }
  getAttribute(key) {
    if (key.startsWith('data-')) return this.dataset[key.slice(5).replace(/-([a-z])/g, (_, char) => char.toUpperCase())] ?? null;
    return this.attrs[key] ?? null;
  }
  hasAttribute(key) { return this.getAttribute(key) !== null; }
  removeAttribute(key) {
    delete this.attrs[key];
    if (key.startsWith('data-')) delete this.dataset[key.slice(5).replace(/-([a-z])/g, (_, char) => char.toUpperCase())];
    if (key === 'disabled') this.disabled = false;
    if (key === 'checked') this.checked = false;
    if (key === 'selected') this.selected = false;
  }
  append(...items) {
    for (const item of items.flat(Infinity)) {
      if (item === null || item === undefined || item === false) continue;
      const child = item instanceof FakeElement ? item : new FakeElement('#text', String(item));
      child.remove(); child.parentNode = this; this.children.push(child);
    }
  }
  appendChild(node) {
    if (!(node instanceof FakeElement)) throw new TypeError('appendChild requires a Node');
    this.append(node); return node;
  }
  prepend(...items) { const old = [...this.children]; this.children = []; this.append(...items); for (const child of old) { child.parentNode = this; this.children.push(child); } }
  replaceChildren(...items) { this.children.forEach(node => node.parentNode = null); this.children = []; this._text = ''; this.append(...items); }
  insertBefore(node, reference) { const index = this.children.indexOf(reference); if (index < 0) this.append(node); else { node.remove(); node.parentNode = this; this.children.splice(index, 0, node); } }
  remove() { if (this.parentNode) this.parentNode.children = this.parentNode.children.filter(node => node !== this); this.parentNode = null; }
  addEventListener(type, callback) { (this.events[type] ||= []).push(callback); }
  removeEventListener(type, callback) { this.events[type] = (this.events[type] || []).filter(item => item !== callback); }
  emit(type) { return this.dispatchEvent(new Event(type)); }
  dispatchEvent(event) {
    if (!event.target) event.target = this;
    event.currentTarget = this;
    for (const callback of [...(this.events[event.type] || [])]) callback(event);
    if (event.bubbles && !event.propagationStopped && this.parentNode) this.parentNode.dispatchEvent(event);
    return !event.defaultPrevented;
  }
  click() { this.emit('click'); }
  _matchesCompound(selector) {
    if (this.nodeType !== 1) return false;
    const negative = [...selector.matchAll(/:not\(([^()]*)\)/g)];
    for (const match of negative) if (this._matchesCompound(match[1])) return false;
    let leaf = selector.replace(/:not\([^()]*\)/g, '');
    for (const pseudo of ['disabled', 'checked', 'selected']) {
      if (leaf.includes(':' + pseudo)) { if (!this[pseudo]) return false; leaf = leaf.replace(':' + pseudo, ''); }
    }
    if (leaf.includes(':first-child')) { if (this.parentNode?.firstElementChild !== this) return false; leaf = leaf.replace(':first-child', ''); }
    const attrs = [...leaf.matchAll(/\[([^\]=\s]+)(?:\s*=\s*['"]?([^'"\]]*)['"]?)?\]/g)];
    for (const match of attrs) {
      const value = this.getAttribute(match[1]); if (value === null || (match[2] !== undefined && value !== match[2])) return false;
    }
    leaf = leaf.replace(/\[[^\]]*\]/g, '');
    const tag = leaf.match(/^[a-zA-Z][\w-]*/); if (tag && tag[0].toUpperCase() !== this.tagName) return false;
    const id = leaf.match(/#([\w-]+)/); if (id && this.attrs.id !== id[1]) return false;
    for (const match of leaf.matchAll(/\.([\w-]+)/g)) if (!this.classList.contains(match[1])) return false;
    if (leaf.replace(/^[a-zA-Z][\w-]*|\*|#[\w-]+|\.[\w-]+/g, '').trim()) throw new Error('Unsupported fake DOM selector: ' + selector);
    return true;
  }
  matches(selector) {
    return selectorParts(selector, ',').some(part => {
      const chain = selectorParts(part, ' '); let node = this;
      if (!chain.length || !node._matchesCompound(chain.pop())) return false;
      while (chain.length) {
        const expected = chain.pop();
        if (expected === '>') { const parent = chain.pop(); node = node.parentNode; if (!node || !node._matchesCompound(parent)) return false; }
        else if (expected === '+' || expected === '~') {
          const sibling = chain.pop(); node = node.previousElementSibling;
          if (expected === '~') while (node && !node._matchesCompound(sibling)) node = node.previousElementSibling;
          if (!node || !node._matchesCompound(sibling)) return false;
        } else { node = node.parentNode; while (node && !node._matchesCompound(expected)) node = node.parentNode; if (!node) return false; }
      }
      return true;
    });
  }
  closest(selector) { for (let node = this; node; node = node.parentNode) if (node.matches(selector)) return node; return null; }
  querySelectorAll(selector) { const result = []; const visit = node => { for (const child of node.children) { if (child.matches(selector)) result.push(child); visit(child); } }; visit(this); return result; }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  focus() { this.focused = true; document.activeElement = this; }
  blur() { if (document.activeElement === this) document.activeElement = null; }
  scrollIntoView() { this.scrolled = true; }
  getBoundingClientRect() { return this.rect; }
}
const roots = new Map();
function root(id) {
  if (!roots.has(id)) { const node = new FakeElement(id.startsWith('btn-') ? 'button' : 'div'); node.setAttribute('id', id); roots.set(id, node); }
  return roots.get(id);
}
['view', 'modal', 'nav', 'save', 'discard', 'btn-save', 'btn-discard', 'view-title', 'view-sub', 'dirty', 'toast', 'notes'].forEach(root);
const document = {
  documentElement: new FakeElement('html'), body: new FakeElement('body'), activeElement: null, hidden: false,
  createElement: tag => new FakeElement(tag),
  createElementNS(namespace, tag) { const node = new FakeElement(tag); node.namespaceURI = namespace; return node; },
  createTextNode: value => new FakeElement('#text', String(value)),
  querySelector(selector) {
    const id = selector.match(/^#([\w-]+)(.*)$/);
    if (id) {
      let found = roots.get(id[1]);
      if (!found) for (const node of [...roots.values(), this.body]) { found = node.querySelector('#' + id[1]); if (found) break; }
      if (!found && id[1] !== 'gallery-holder') found = root(id[1]);
      return id[2].trim() ? found?.querySelector(id[2].trim()) || null : found || null;
    }
    for (const node of [...roots.values(), this.body]) { const found = node.matches(selector) ? node : node.querySelector(selector); if (found) return found; }
    return null;
  },
  querySelectorAll(selector) { return [...new Set([...roots.values(), this.body].flatMap(node => [node, ...node.querySelectorAll(selector)].filter(child => child.matches(selector))))]; },
  events: {},
  addEventListener(type, callback) { (this.events[type] ||= []).push(callback); },
  removeEventListener(type, callback) { this.events[type] = (this.events[type] || []).filter(item => item !== callback); },
};
class Event {
  constructor(type, options = {}) { this.type = type; this.bubbles = Boolean(options.bubbles); this.defaultPrevented = false; this.propagationStopped = false; }
  preventDefault() { this.defaultPrevented = true; }
  stopPropagation() { this.propagationStopped = true; }
}
function structuredClone(value) {
  const copied = __nativeStructuredClone(value), seen = new Map();
  function rehome(item) {
    if (!item || typeof item !== 'object') return item;
    if (seen.has(item)) return seen.get(item);
    const kind = Object.prototype.toString.call(item);
    let result;
    if (kind === '[object Date]') result = new Date(item.getTime());
    else if (kind === '[object RegExp]') result = new RegExp(item.source, item.flags);
    else if (kind === '[object ArrayBuffer]') { result = new ArrayBuffer(item.byteLength); new Uint8Array(result).set(new Uint8Array(item)); }
    else if (kind === '[object Map]') result = new Map();
    else if (kind === '[object Set]') result = new Set();
    else if (Array.isArray(item)) result = [];
    else if (kind === '[object Object]') result = {};
    else throw new Error('Unsupported structuredClone fixture: ' + kind);
    seen.set(item, result);
    if (kind === '[object Map]') for (const [key, entry] of item) result.set(rehome(key), rehome(entry));
    else if (kind === '[object Set]') for (const entry of item) result.add(rehome(entry));
    else if (Array.isArray(item) || kind === '[object Object]') {
      for (const key of Object.keys(item)) Object.defineProperty(result, key, { value: rehome(item[key]), enumerable: true, configurable: true, writable: true });
    }
    return result;
  }
  return rehome(copied);
}
// 浏览器 RAF 总在当前调用栈之后执行，避免管理器赋值覆盖回调清空的帧标记。
const animationFrames = new Map();
let nextAnimationFrame = 0;
function requestAnimationFrame(callback) {
  const id = ++nextAnimationFrame; animationFrames.set(id, callback);
  Promise.resolve().then(() => {
    if (!animationFrames.has(id)) return;
    animationFrames.delete(id); callback(0);
  });
  return id;
}
function cancelAnimationFrame(id) { animationFrames.delete(id); }
Object.assign(globalThis, {
  Node: FakeElement, document, Event, structuredClone,
  location: { hash: '#providers' }, localStorage: { getItem() { return null; }, setItem() {} },
  requestAnimationFrame, cancelAnimationFrame,
  setTimeout: () => 0, clearTimeout() {}, setInterval: () => 0, clearInterval() {},
  addEventListener() {}, removeEventListener() {}, matchMedia: () => ({ matches: false }),
  confirm: () => true, innerWidth: 1000, innerHeight: 800,
  fetch() { throw new Error('Unexpected external fetch in offline Web scenario'); },
  queueMicrotask: callback => Promise.resolve().then(callback),
});
globalThis.window = globalThis; globalThis.top = globalThis;
"""

_NODE = r"""
const fs = require('fs');
const vm = require('vm');
const path = require('path').posix;
const inputText = fs.readFileSync(0, 'utf8');
const input = JSON.parse(inputText);
const context = vm.createContext({ console, URL, URLSearchParams, Blob, AbortController,
  __nativeStructuredClone: structuredClone, __inputText: inputText });
vm.runInContext(input.dom, context);
vm.runInContext('globalThis.input = JSON.parse(__inputText); delete globalThis.__inputText;', context);
const modules = new Map();
function testEntry(source) {
  // 虚拟入口仅禁用浏览器启动；真实 imports、声明和工厂初始化原样保留。
  for (const footer of [
    /^applyTheme\(localStorage\.getItem\(THEME_KEY\) === "dark" \? "dark" : "light"\);\r?$/gm,
    /^bind\(\);\r?$/gm,
    /^boot\(\);\r?$/gm,
  ]) {
    const matches = [...source.matchAll(footer)];
    if (matches.length !== 1) throw new Error('Expected exactly one real app startup call: ' + footer);
    source = source.replace(footer, '');
  }
  return source + '\nexport async function __runScenario() { return await (' + (input.scenarios || 'null') + '); }\n';
}
function resolve(specifier, importer) {
  if (!specifier.startsWith('./') && !specifier.startsWith('../')) throw new Error('Only actual relative Web imports are allowed: ' + specifier);
  const name = path.normalize(path.join(path.dirname(importer), specifier));
  if (name.startsWith('../') || name.startsWith('/')) throw new Error('Web import leaves root: ' + name);
  return name;
}
function load(name) {
  if (modules.has(name)) return modules.get(name);
  if (!Object.hasOwn(input.modules, name)) throw new Error('Actual Web module is missing: ' + name);
  const source = name === 'app.js' ? testEntry(input.modules[name]) : input.modules[name];
  const module = new vm.SourceTextModule(source, { context, identifier: name,
    initializeImportMeta(meta) { meta.url = 'file:///web/' + name; },
    importModuleDynamically(specifier, importer) { throw new Error('Unexpected dynamic import: ' + importer.identifier + ' -> ' + specifier); },
  });
  modules.set(name, module);
  return module;
}
async function run() {
  const entry = load('app.js');
  await entry.link((specifier, importer) => load(resolve(specifier, importer.identifier)));
  const status = () => ({ status: entry.status,
    helper: modules.get('model-presets.js')?.status,
    covers: modules.get('video-covers.js')?.status,
    modules: Object.fromEntries([...modules].map(([name, module]) => [name, module.status])),
  });
  if (input.op === 'syntax') return status();
  await entry.evaluate();
  // 场景在 app 自身词法作用域执行，不把 toast 等入口绑定泄漏给叶模块。
  // 未被入口直接导入的真实叶模块导出也可供纯函数场景调用，仍不替换模块实现。
  for (const module of modules.values()) {
    if (module === entry) continue;
    for (const name of Object.keys(module.namespace)) {
      if (name === '__testBindings' || Object.hasOwn(context, name)) continue;
      Object.defineProperty(context, name, { configurable: true, get: () => module.namespace[name] });
    }
  }
  if (!input.scenarios) return status();
  return await entry.namespace.__runScenario();
}
run().then(result => process.stdout.write(JSON.stringify(result))).catch(error => { console.error(error.stack); process.exitCode = 1; });
"""


def run_web_scenario(name: str, scenario: str = "", **values) -> dict:
    """用实际模块跑一个离线场景，Node 缺失时沿用已有跳过行为。"""
    node = node_executable()
    if not node:
        pytest.skip("离线 WebUI 检查需要 Node.js")
    payload = {"op": name, "scenarios": scenario, "modules": web_module_sources(), "dom": _DOM, **values}
    result = subprocess.run(
        [node, "--no-warnings", "--experimental-vm-modules", "-e", _NODE],
        input=json.dumps(payload, ensure_ascii=False), capture_output=True,
        text=True, encoding="utf-8", timeout=30, check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    return json.loads(result.stdout)


def run_native_web_scenario(tmp_path: Path, scenario: str, source_root: Path | None = None, **values) -> dict:
    """原生 ESM 隔离入口：不加载 app，不改写任何业务源码，不提供全局 toast。"""
    node = node_executable()
    if not node:
        pytest.skip("离线 WebUI 检查需要 Node.js")
    web_root = tmp_path / "native-web"
    web_root.mkdir()
    (web_root / "package.json").write_text('{"type":"module"}', encoding="utf-8")
    sources = web_module_sources() if source_root is None else {
        path.relative_to(source_root).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(source_root.rglob("*.js"))
    }
    for name, source in sources.items():
        target = web_root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    program = "const __nativeStructuredClone = globalThis.structuredClone;\n" + _DOM
    program += "\nconst input = " + json.dumps(values, ensure_ascii=False) + ";\n"
    program += "const result = await (" + scenario + ");\nprocess.stdout.write(JSON.stringify(result));\n"
    runner = web_root / "scenario.mjs"
    runner.write_text(program, encoding="utf-8")
    result = subprocess.run([node, str(runner)], capture_output=True, text=True,
                            encoding="utf-8", timeout=30, check=False)
    assert result.returncode == 0, result.stderr or result.stdout
    return json.loads(result.stdout)
