"""隔离 Kira SDK 的端口验收；只使用 fake，不读真实配置或调用网络。"""
from __future__ import annotations

import ast
import asyncio
import builtins
import importlib
import logging
import sys
import types
from pathlib import Path
from uuid import uuid4

import pytest


ROOT = Path(__file__).resolve().parents[1]
SDK_EXPORTS = {
    "core.plugin": ("BasePlugin", "PageMenu", "PluginPage", "Priority", "logger", "on", "register"),
    "core.chat": ("Group", "KiraIMMessage", "KiraMessageBatchEvent", "KiraMessageEvent", "MessageChain", "Session", "User"),
    "core.chat.message_elements": ("File", "Image", "Sticker", "Text", "Video"),
    "core.prompt_manager": ("Prompt",),
    "core.provider": ("LLMRequest",),
}


def _constructor(self, *args, **kwargs):
    self.args = args
    self.__dict__.update(kwargs)


def _namespace(monkeypatch):
    name = "_aiimg_compat_ports_" + uuid4().hex
    package = types.ModuleType(name)
    package.__path__ = [str(ROOT)]
    monkeypatch.setitem(sys.modules, name, package)
    return name


def _forget_namespace(name):
    for key in tuple(sys.modules):
        if key == name or key.startswith(name + "."):
            sys.modules.pop(key, None)


def _as_async_callable(call, *, as_object=False):
    """异步函数与异步可调用对象都遵守现行一次 await 契约。"""
    if not as_object:
        return call

    class AsyncCallable:
        async def __call__(self, *args, **kwargs):
            return await call(*args, **kwargs)

    return AsyncCallable()


def _recording_call(value, calls, *, is_async=True, as_object=False):
    def call(*args, **kwargs):
        calls.append((args, kwargs))
        return value

    if not is_async:
        return call

    async def async_call(*args, **kwargs):
        return call(*args, **kwargs)

    return _as_async_callable(async_call, as_object=as_object)


@pytest.fixture
def runtime_module(monkeypatch):
    """仅安装原入口公开的最小 SDK 名称，不加载真实框架。"""
    monkeypatch.setitem(sys.modules, "core", types.ModuleType("core"))
    monkeypatch.delitem(sys.modules, "core.adapter", raising=False)
    for module_name, names in SDK_EXPORTS.items():
        module = types.ModuleType(module_name)
        for name in names:
            setattr(module, name, type(name, (), {"__init__": _constructor}))
        monkeypatch.setitem(sys.modules, module_name, module)
    package_name = _namespace(monkeypatch)
    try:
        yield importlib.import_module(package_name + ".compat.kira_runtime")
    finally:
        _forget_namespace(package_name)


def _install_capability(monkeypatch):
    module = types.ModuleType("core.adapter")
    module.IMCapability = type("IMCapability", (), {})
    monkeypatch.setitem(sys.modules, "core.adapter", module)
    return module.IMCapability


def test_python_310_syntax_and_standard_library_ports():
    for relative in ("core/ports.py", "compat/__init__.py", "compat/kira_runtime.py", "tests/test_compat_ports.py"):
        tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"), feature_version=(3, 10))
        if relative == "core/ports.py":
            imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
            assert set(imports) <= {"__future__", "collections.abc", "pathlib", "typing"}
            assert not any(isinstance(node, ast.Import) for node in ast.walk(tree))
            assert not any(isinstance(node, ast.FunctionDef) and node.name == "current_plugin" for node in ast.walk(tree))
        if relative in ("core/ports.py", "compat/kira_runtime.py"):
            assert not any(isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "get_plugin_data_dir" for node in ast.walk(tree))


def test_ports_and_compat_package_import_without_sdk(monkeypatch):
    package_name = _namespace(monkeypatch)
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert name != "core" and not name.startswith("core."), "纯端口或兼容包入口不应加载 SDK"
        return original_import(name, *args, **kwargs)

    try:
        with monkeypatch.context() as scope:
            scope.setattr(builtins, "__import__", guarded)
            ports = importlib.import_module(package_name + ".core.ports")
            compat = importlib.import_module(package_name + ".compat")
        assert not hasattr(ports.PluginConfigPort, "current_plugin")
        assert "BasePlugin" not in vars(compat)
    finally:
        _forget_namespace(package_name)


def test_public_sdk_reexports_keep_identity(runtime_module):
    for module_name, names in SDK_EXPORTS.items():
        for name in names:
            assert getattr(runtime_module, name) is getattr(sys.modules[module_name], name)
    assert "core.adapter" not in sys.modules


@pytest.mark.parametrize("as_object", [False, True])
@pytest.mark.parametrize("result_kind", ["none", "opaque"])
def test_sender_transparent_result_and_arguments(runtime_module, as_object, result_kind):
    result = None if result_kind == "none" else object()
    calls = []
    sender = _recording_call(result, calls, as_object=as_object)
    port = runtime_module.KiraMessageSender(lambda: sender)
    session, chain, extra, bot = object(), object(), object(), object()
    assert asyncio.run(port(session, chain, extra, bot=bot)) is result
    assert calls == [((session, chain, extra), {"bot": bot})]


def test_sender_uses_current_getter(runtime_module):
    calls = []
    first, second = object(), object()
    holder = {"sender": _recording_call(first, calls)}
    port = runtime_module.KiraMessageSender(lambda: holder["sender"])
    assert asyncio.run(port("会话", [])) is first
    holder["sender"] = _recording_call(second, calls)
    assert asyncio.run(port("会话", [])) is second
    assert len(calls) == 2


@pytest.mark.parametrize("error_type", [TimeoutError, TypeError, asyncio.CancelledError])
def test_sender_exception_is_not_retried(runtime_module, error_type):
    calls = []
    error = error_type("模拟发送失败")

    async def sender(*args, **kwargs):
        calls.append((args, kwargs))
        raise error

    # 3.10 的 Task 把取消抛给 await 方时会换成空 CancelledError，身份和消息都丢；
    # 在协程内部捕获再返回，各版本都能拿到原来那个异常对象。
    async def run():
        try:
            await runtime_module.KiraMessageSender(lambda: sender)("会话", [], bot="机器人")
        except BaseException as exc:  # noqa: BLE001 - 要原样取回异常对象
            return exc
        raise AssertionError("发送失败必须抛出原异常")

    caught = asyncio.run(run())
    assert caught is error
    assert calls == [(("会话", []), {"bot": "机器人"})]


def test_sender_missing_interface_fails(runtime_module):
    with pytest.raises(RuntimeError, match="消息发送接口不可用"):
        asyncio.run(runtime_module.KiraMessageSender(lambda: None)("会话", []))


@pytest.mark.parametrize("as_object", [False, True])
@pytest.mark.parametrize("error_type", [TimeoutError, ConnectionResetError, BrokenPipeError])
def test_sender_unknown_delivery_never_retries_or_splits(runtime_module, as_object, error_type):
    """经过窄发送端口后，仍由项目原投递逻辑判未知且只发一次。"""
    package_name = runtime_module.__package__.rsplit(".", 1)[0]
    delivery = importlib.import_module(package_name + ".core.delivery")
    calls = []
    error = error_type("模拟结果未知")
    chain = ["文字", "媒体占位"]

    def send(*args, **kwargs):
        calls.append((args, kwargs))
        raise error

    async def async_send(*args, **kwargs):
        return send(*args, **kwargs)

    def forbidden_split(_):
        pytest.fail("结果未知时不能再拆链发送")

    sender = _as_async_callable(async_send, as_object=as_object)
    port = runtime_module.KiraMessageSender(lambda: sender)
    result = asyncio.run(delivery.deliver_chain(
        port, "会话", chain, make_chain=forbidden_split,
        logger=logging.getLogger(__name__), attempts=3, base_delay=0.0,
    ))
    assert calls == [(("会话", chain), {})]
    assert calls[0][0][1] is chain
    assert result.ok is False and result.unknown is True
    assert result.attempts == 1 and result.sent == 0 and result.total == 2


@pytest.mark.parametrize("as_object", [False, True])
def test_sender_none_result_keeps_delivery_success(runtime_module, as_object):
    """轻量 fake 返回 None 的原有成功语义不被兼容端口改写。"""
    package_name = runtime_module.__package__.rsplit(".", 1)[0]
    delivery = importlib.import_module(package_name + ".core.delivery")
    calls = []
    sender = _recording_call(None, calls, as_object=as_object)
    port = runtime_module.KiraMessageSender(lambda: sender)
    chain = ["文字", "媒体占位"]
    result = asyncio.run(delivery.deliver_chain(
        port, "会话", chain, make_chain=list,
        logger=logging.getLogger(__name__), attempts=3, base_delay=0.0,
    ))
    assert calls == [(("会话", chain), {})]
    assert result.ok is True and result.unknown is False
    assert result.attempts == 1 and result.sent == result.total == 2


def test_history_passes_exact_filters_without_extra_queries(runtime_module):
    queries, links = [], []
    record, memory = object(), {"content": "已有描述"}
    history = types.SimpleNamespace(
        get_message=_recording_call(record, queries),
        get_linked_memory=_recording_call(memory, links),
    )
    port = runtime_module.KiraHistory(lambda: history)
    assert asyncio.run(port.get_message(session_id="会话", platform_message_id="消息", self_id="机器人")) is record
    assert queries == [((), {"session_id": "会话", "platform_message_id": "消息", "self_id": "机器人"})]
    assert asyncio.run(port.get_message(session_id="会话", platform_message_id="消息", direction="outgoing")) is record
    assert queries[-1] == ((), {"session_id": "会话", "platform_message_id": "消息", "direction": "outgoing"})
    assert asyncio.run(port.get_message("内部消息", direction="incoming")) is record
    assert queries[-1] == (("内部消息",), {"direction": "incoming"})
    assert len(queries) == 3
    assert asyncio.run(port.get_linked_memory(record)) is memory
    assert links == [((record,), {})]


def test_history_manager_and_method_are_dynamic(runtime_module):
    calls = []
    first, second = object(), object()
    holder = {"history": types.SimpleNamespace(get_message=_recording_call(first, calls))}
    port = runtime_module.KiraHistory(lambda: holder["history"])
    assert asyncio.run(port.get_message(platform_message_id=0, self_id="")) is first
    holder["history"] = types.SimpleNamespace(get_message=_recording_call(second, calls))
    assert asyncio.run(port.get_message(platform_message_id=0, self_id="")) is second
    assert calls == [((), {"platform_message_id": 0, "self_id": ""})] * 2


@pytest.mark.parametrize("manager", [None, types.SimpleNamespace()])
def test_optional_readers_accept_minimal_context(runtime_module, manager):
    getter = lambda: manager
    assert asyncio.run(runtime_module.KiraHistory(getter).get_message(session_id="会话")) is None
    assert asyncio.run(runtime_module.KiraHistory(getter).get_linked_memory(object())) is None
    assert asyncio.run(runtime_module.KiraPersona(getter).reference_image()) is None
    sessions = runtime_module.KiraSessions(getter, lambda: None)
    assert asyncio.run(sessions.flatten_content("会话")) == []
    assert asyncio.run(sessions.get_capabilities("会话")) == {}
    config = runtime_module.KiraPluginConfig(getter, "测试插件")
    assert config.get_config() is None
    assert config.current_plugin() is None


def test_persona_reference_uses_current_manager(runtime_module, tmp_path):
    calls = []
    first, second = tmp_path / "人设一.png", tmp_path / "人设二.png"
    holder = {"manager": types.SimpleNamespace(get_reference_image=_recording_call(str(first), calls))}
    port = runtime_module.KiraPersona(lambda: holder["manager"])
    assert asyncio.run(port.reference_image()) == first
    holder["manager"] = types.SimpleNamespace(get_reference_image=_recording_call(second, calls))
    assert asyncio.run(port.reference_image()) == second
    assert calls == [((), {}), ((), {})]


@pytest.mark.parametrize("as_object", [False, True])
@pytest.mark.parametrize("has_path", [False, True])
def test_media_uses_element_path_interface_once(runtime_module, tmp_path, as_object, has_path):
    calls = []
    path = tmp_path / "图片.png"
    value = str(path) if has_path else None
    element = types.SimpleNamespace(to_path=_recording_call(value, calls, as_object=as_object))
    port = runtime_module.KiraMedia(lambda: None, lambda **kwargs: None)
    assert asyncio.run(port.to_path(element)) == (path if has_path else None)
    assert calls == [((), {})]
    assert asyncio.run(port.to_path(object())) is None


def test_media_cache_and_constructor_are_replaceable(runtime_module, monkeypatch, tmp_path):
    hashes, lookups, constructions = [], [], []

    class FakeImage:
        def __init__(self, image):
            constructions.append(image)
            self.hash_image = _recording_call("哈希一", hashes)

    monkeypatch.setattr(runtime_module, "Image", FakeImage)
    holder = {"cache": types.SimpleNamespace(get=_recording_call("已有描述一", lookups))}
    port = runtime_module.KiraMedia(lambda: holder["cache"], lambda **kwargs: runtime_module.Image(**kwargs))
    path = tmp_path / "缓存图片.png"
    assert asyncio.run(port.cached_description(path)) == "已有描述一"

    def replacement(image):
        constructions.append(image)
        return types.SimpleNamespace(hash_image=_recording_call("哈希二", hashes))

    monkeypatch.setattr(runtime_module, "Image", replacement)
    holder["cache"] = types.SimpleNamespace(get=_recording_call(None, lookups))
    assert asyncio.run(port.cached_description(path)) is None
    assert constructions == [str(path), str(path)]
    assert hashes == [((), {}), ((), {})]
    assert lookups == [(("哈希一",), {}), (("哈希二",), {})]


@pytest.mark.parametrize("cache_missing", [False, True])
def test_media_does_not_create_request_when_cache_or_hash_is_missing(runtime_module, tmp_path, cache_missing):
    calls = []
    cache = None if cache_missing else types.SimpleNamespace(get=_recording_call("不应读取", calls))

    def factory(**kwargs):
        assert not cache_missing, "没有缓存时不应创建媒体对象"
        return object()

    port = runtime_module.KiraMedia(lambda: cache, factory)
    assert asyncio.run(port.cached_description(tmp_path / "图片.png")) is None
    assert not calls


@pytest.mark.parametrize("as_object", [False, True])
def test_llm_request_constructor_and_client_are_dynamic(runtime_module, monkeypatch, as_object):
    chats = []
    holder = {"client": types.SimpleNamespace(chat=_recording_call(types.SimpleNamespace(text_response="计划一"), chats, as_object=as_object))}
    port = runtime_module.KiraTextLLM(lambda: holder["client"], lambda **kwargs: runtime_module.LLMRequest(**kwargs))
    messages = [{"role": "user", "content": "拆分提示词"}]
    assert asyncio.run(port.complete(messages)) == "计划一"
    assert chats[0][0][0].messages is messages

    def replacement(**kwargs):
        return types.SimpleNamespace(marker="替换构造", **kwargs)

    monkeypatch.setattr(runtime_module, "LLMRequest", replacement)
    holder["client"] = types.SimpleNamespace(chat=_recording_call(types.SimpleNamespace(text_response="计划二"), chats, as_object=not as_object))
    assert asyncio.run(port.complete(messages)) == "计划二"
    assert chats[1][0][0].marker == "替换构造"
    assert chats[1][0][0].messages is messages
    assert all(len(args) == 1 and not kwargs for args, kwargs in chats)
    assert len(chats) == 2


def test_llm_missing_client_does_not_construct_or_chat(runtime_module):
    def forbidden(**kwargs):
        pytest.fail("没有模型时不应创建请求")

    assert asyncio.run(runtime_module.KiraTextLLM(lambda: None, forbidden).complete([])) is None


@pytest.mark.parametrize("response", [None, types.SimpleNamespace(), types.SimpleNamespace(text_response=None)])
def test_llm_empty_response_preserves_original_text_normalization(runtime_module, response):
    calls = []
    client = types.SimpleNamespace(chat=_recording_call(response, calls))
    port = runtime_module.KiraTextLLM(lambda: client, lambda **kwargs: object())
    assert asyncio.run(port.complete([])) == ""
    assert len(calls) == 1


@pytest.mark.parametrize("as_object", [False, True])
def test_session_manager_is_async_but_flatten_is_synchronous(runtime_module, as_object):
    calls, flattened = [], []
    content = [{"role": "user", "content": "已有消息"}]
    session = types.SimpleNamespace(flatten_content=_recording_call(content, flattened, is_async=False))
    manager = types.SimpleNamespace(get_session=_recording_call(session, calls, as_object=as_object))
    port = runtime_module.KiraSessions(lambda: manager, lambda: None)
    assert asyncio.run(port.flatten_content("会话")) is content
    assert calls == [(("会话",), {})]
    assert flattened == [((), {})]


def test_session_async_flatten_is_rejected_without_await(runtime_module):
    calls = []

    class UnexpectedAwaitable:
        def __await__(self):
            pytest.fail("flatten_content 的返回值不能 await")
            yield

    session = types.SimpleNamespace(flatten_content=_recording_call(UnexpectedAwaitable(), calls, is_async=False))
    manager = types.SimpleNamespace(get_session=_recording_call(session, []))
    port = runtime_module.KiraSessions(lambda: manager, lambda: None)
    with pytest.raises(TypeError, match="必须是同步方法"):
        asyncio.run(port.flatten_content("会话"))
    assert calls == [((), {})]


def test_session_coroutine_flatten_is_closed_without_running(runtime_module):
    async def forbidden():
        pytest.fail("错误的异步 flatten_content 不应运行")

    session = types.SimpleNamespace(flatten_content=forbidden)
    port = runtime_module.KiraSessions(lambda: types.SimpleNamespace(get_session=_recording_call(session, [])), lambda: None)
    with pytest.raises(TypeError, match="必须是同步方法"):
        asyncio.run(port.flatten_content("会话"))


def test_session_capability_reads_and_writes_use_current_interfaces(runtime_module):
    reads, writes = [], []
    caps = {"tool": {"enabled": False}}
    holder = {
        "manager": types.SimpleNamespace(update_session_capabilities=_recording_call(None, writes)),
        "reader": _recording_call(caps, reads),
    }
    port = runtime_module.KiraSessions(lambda: holder["manager"], lambda: holder["reader"])
    assert asyncio.run(port.get_capabilities("会话")) is caps
    assert asyncio.run(port.update_capabilities("会话", caps)) is None
    holder["reader"] = _recording_call({}, reads)
    holder["manager"] = types.SimpleNamespace(update_session_capabilities=_recording_call(None, writes))
    assert asyncio.run(port.get_capabilities("会话")) == {}
    assert asyncio.run(port.update_capabilities("会话", None)) is None
    assert reads == [(("会话",), {}), (("会话",), {})]
    assert writes == [(("会话", caps), {}), (("会话", None), {})]


@pytest.mark.parametrize("kind", ["session", "config"])
def test_missing_write_interface_is_not_reported_as_success(runtime_module, kind):
    if kind == "session":
        operation = runtime_module.KiraSessions(lambda: None, lambda: None).update_capabilities("会话", {})
    else:
        operation = runtime_module.KiraPluginConfig(lambda: None, "测试插件").update_config({})
    with pytest.raises(RuntimeError, match="写入接口不可用"):
        asyncio.run(operation)


@pytest.mark.parametrize("as_object", [False, True])
@pytest.mark.parametrize("result_kind", ["none", "opaque", "dict"])
def test_config_save_and_read_are_transparent(runtime_module, as_object, result_kind):
    result = {"saved": True} if result_kind == "dict" else (None if result_kind == "none" else object())
    reads, writes = [], []
    manager = types.SimpleNamespace(
        get_plugin_config=_recording_call(result, reads, is_async=False),
        update_plugin_config=_recording_call(result, writes, as_object=as_object),
    )
    port = runtime_module.KiraPluginConfig(lambda: manager, "测试插件")
    payload = {"video": {"fps": 16}}
    assert port.get_config() is result
    assert asyncio.run(port.update_config(payload)) is result
    assert reads == [(("测试插件",), {})]
    assert writes == [(("测试插件", payload), {})]
    assert writes[0][0][1] is payload
    assert payload == {"video": {"fps": 16}}


def test_config_resolves_replaced_getter_and_manager_after_save(runtime_module):
    lookups, writes = [], []
    retired, live, newest = object(), object(), object()
    manager = types.SimpleNamespace(get_plugin_inst=_recording_call(retired, lookups, is_async=False))
    holder = {"manager": manager}

    async def save(plugin_id, payload):
        writes.append((plugin_id, payload))
        manager.get_plugin_inst = _recording_call(live, lookups, is_async=False)
        return payload

    manager.update_plugin_config = save
    port = runtime_module.KiraPluginConfig(lambda: holder["manager"], "测试插件")
    payload = {"enabled": True}
    assert asyncio.run(port.update_config(payload)) is payload
    assert lookups == []
    assert port.current_plugin() is live
    holder["manager"] = types.SimpleNamespace(get_plugin_inst=_recording_call(newest, lookups, is_async=False))
    assert port.current_plugin() is newest
    assert lookups == [(("测试插件",), {}), (("测试插件",), {})]
    assert writes == [("测试插件", payload)]


@pytest.mark.parametrize("kind", ["history", "persona", "media", "llm", "config"])
def test_external_exception_is_transparent_and_not_retried(runtime_module, kind):
    calls = []
    error = RuntimeError("模拟外部接口失败")

    async def fail(*args, **kwargs):
        calls.append((args, kwargs))
        raise error

    if kind == "history":
        operation = runtime_module.KiraHistory(lambda: types.SimpleNamespace(get_message=fail)).get_message(session_id="会话")
    elif kind == "persona":
        operation = runtime_module.KiraPersona(lambda: types.SimpleNamespace(get_reference_image=fail)).reference_image()
    elif kind == "media":
        operation = runtime_module.KiraMedia(lambda: None, lambda **kwargs: None).to_path(types.SimpleNamespace(to_path=fail))
    elif kind == "llm":
        operation = runtime_module.KiraTextLLM(lambda: types.SimpleNamespace(chat=fail), lambda **kwargs: object()).complete([])
    else:
        operation = runtime_module.KiraPluginConfig(lambda: types.SimpleNamespace(update_plugin_config=fail), "测试插件").update_config({})
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(operation)
    assert caught.value is error
    assert len(calls) == 1


@pytest.mark.parametrize("as_object", [False, True])
@pytest.mark.parametrize("elements", [[], ["text", "video"]])
def test_modern_message_capability_preserves_empty_metadata(runtime_module, monkeypatch, as_object, elements):
    capability_type = _install_capability(monkeypatch)
    metadata_calls, capability_calls = [], []
    metadata = types.SimpleNamespace(supported_elements=elements)
    capability = types.SimpleNamespace(get_message_metadata=_recording_call(metadata, metadata_calls, as_object=as_object))
    adapter = types.SimpleNamespace(get_capability=_recording_call(capability, capability_calls, is_async=False))

    actual = asyncio.run(runtime_module.supported_message_elements(adapter))
    assert actual == elements and actual is not elements
    assert capability_calls == [((capability_type,), {})]
    assert metadata_calls == [((), {})]


@pytest.mark.parametrize("missing_kind", ["unavailable", "metadata"])
def test_missing_modern_capability_does_not_add_defaults(runtime_module, monkeypatch, missing_kind):
    _install_capability(monkeypatch)
    calls = []

    def get_capability(capability_type):
        calls.append(capability_type)
        if missing_kind == "unavailable":
            raise ValueError("模拟没有即时消息能力")
        return object()

    adapter = types.SimpleNamespace(get_capability=get_capability)
    assert asyncio.run(runtime_module.supported_message_elements(adapter)) == []
    assert len(calls) == 1


@pytest.mark.parametrize("shape", [
    {"supported_elements": ["video"]},
    {"supported_elements": []},
    {"capabilities": types.SimpleNamespace(supported_elements=["image"])},
    {},
])
def test_old_message_capability_attributes_are_not_used(runtime_module, shape):
    adapter = types.SimpleNamespace(**shape)
    with pytest.raises(RuntimeError, match="消息能力接口不可用"):
        asyncio.run(runtime_module.supported_message_elements(adapter))
    assert "core.adapter" not in sys.modules


def test_removed_legacy_reader_keyword_is_rejected_before_call(runtime_module):
    calls = []
    adapter, result = object(), ["自定义元素"]
    legacy_reader = _recording_call(result, calls, is_async=False)
    with pytest.raises(TypeError, match="legacy_reader"):
        asyncio.run(runtime_module.supported_message_elements(adapter, legacy_reader=legacy_reader))
    assert calls == []
    assert not hasattr(runtime_module, "legacy_supported_message_elements")
    assert not hasattr(runtime_module, "_legacy_supported_elements")


def test_message_metadata_failure_is_not_retried(runtime_module, monkeypatch):
    _install_capability(monkeypatch)
    calls = []
    error = RuntimeError("模拟元数据读取失败")

    async def fail():
        calls.append(1)
        raise error

    adapter = types.SimpleNamespace(get_capability=lambda capability_type: types.SimpleNamespace(get_message_metadata=fail))
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(runtime_module.supported_message_elements(adapter))
    assert caught.value is error and calls == [1]
