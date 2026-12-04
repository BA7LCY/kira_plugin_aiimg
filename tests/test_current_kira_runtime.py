"""Q19 现行 Kira 3.2.1 窄端口边界；只用合成替身，不执行真实配置或网络。"""
from __future__ import annotations

import ast
import asyncio
import importlib
import inspect
import logging
import sys
import types
from pathlib import Path

import pytest

from test_compat_ports import ROOT, _install_capability, runtime_module


ASYNC_OPERATIONS = (
    "sender", "history", "linked_memory", "persona", "to_path", "hash_image",
    "cache", "chat", "get_session", "get_capabilities", "update_capabilities",
    "update_config", "metadata",
)


async def _return(value):
    return value


def _case(module, kind, external, monkeypatch):
    """只注入当前调用点需要的服务，不构造整个 PluginContext。"""
    sid = "合成会话"
    payload = {"tool": {"enabled": False}}
    expected_args, expected_kwargs = (), {}
    value = None
    if kind == "sender":
        chain, bot = [object()], object()
        expected_args, expected_kwargs = (sid, chain), {"bot": bot}
        operation = module.KiraMessageSender(lambda: external)(sid, chain, bot=bot)
        value = object()
    elif kind == "history":
        expected_args = ("内部消息",)
        expected_kwargs = {
            "session_id": sid, "platform_message_id": 0,
            "self_id": "", "direction": "outgoing",
        }
        port = module.KiraHistory(lambda: types.SimpleNamespace(get_message=external))
        operation = port.get_message(*expected_args, **expected_kwargs)
        value = object()
    elif kind == "linked_memory":
        record = object()
        expected_args = (record,)
        port = module.KiraHistory(lambda: types.SimpleNamespace(get_linked_memory=external))
        operation = port.get_linked_memory(record)
        value = {"content": "已有描述"}
    elif kind == "persona":
        port = module.KiraPersona(lambda: types.SimpleNamespace(get_reference_image=external))
        operation = port.reference_image()
        value = "合成参考.png"
    elif kind == "to_path":
        port = module.KiraMedia(lambda: None, lambda **kwargs: None)
        operation = port.to_path(types.SimpleNamespace(to_path=external))
        value = "合成媒体.png"
    elif kind == "hash_image":
        cache = types.SimpleNamespace(get=lambda digest: _return(None))
        port = module.KiraMedia(
            lambda: cache, lambda **kwargs: types.SimpleNamespace(hash_image=external),
        )
        operation = port.cached_description(Path("合成媒体.png"))
        value = "合成哈希"
    elif kind == "cache":
        expected_args = ("合成哈希",)
        image = types.SimpleNamespace(hash_image=lambda: _return("合成哈希"))
        port = module.KiraMedia(
            lambda: types.SimpleNamespace(get=external), lambda **kwargs: image,
        )
        operation = port.cached_description(Path("合成媒体.png"))
        value = "缓存描述"
    elif kind == "chat":
        request = object()
        expected_args = (request,)
        port = module.KiraTextLLM(
            lambda: types.SimpleNamespace(chat=external), lambda **kwargs: request,
        )
        operation = port.complete([{"role": "user", "content": "合成请求"}])
        value = types.SimpleNamespace(text_response="合成回复")
    elif kind == "get_session":
        expected_args = (sid,)
        port = module.KiraSessions(lambda: types.SimpleNamespace(get_session=external), lambda: None)
        operation = port.flatten_content(sid)
        value = types.SimpleNamespace(flatten_content=lambda: [])
    elif kind == "get_capabilities":
        expected_args = (sid,)
        port = module.KiraSessions(lambda: None, lambda: external)
        operation = port.get_capabilities(sid)
        value = payload
    elif kind == "update_capabilities":
        expected_args = (sid, payload)
        manager = types.SimpleNamespace(update_session_capabilities=external)
        operation = module.KiraSessions(lambda: manager, lambda: None).update_capabilities(sid, payload)
    elif kind == "update_config":
        expected_args = ("合成插件", payload)
        manager = types.SimpleNamespace(update_plugin_config=external)
        operation = module.KiraPluginConfig(lambda: manager, "合成插件").update_config(payload)
        value = payload
    elif kind == "metadata":
        _install_capability(monkeypatch)
        capability = types.SimpleNamespace(get_message_metadata=external)
        adapter = types.SimpleNamespace(get_capability=lambda capability_type: capability)
        operation = module.supported_message_elements(adapter)
        value = types.SimpleNamespace(supported_elements=[])
    else:
        raise AssertionError("未知合成调用点")
    return types.SimpleNamespace(
        operation=operation, args=expected_args, kwargs=expected_kwargs, value=value,
    )


class SingleAwaitable:
    """若端口误做二次 await，测试当场失败。"""
    def __init__(self):
        self.value = None
        self.await_count = 0

    def __await__(self):
        self.await_count += 1
        assert self.await_count == 1, "外部结果只能 await 一次"
        if False:
            yield
        return self.value


@pytest.mark.parametrize("kind", ASYNC_OPERATIONS)
def test_current_async_operation_calls_and_awaits_exactly_once(runtime_module, monkeypatch, kind):
    calls = []
    result = SingleAwaitable()

    def external(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    case = _case(runtime_module, kind, external, monkeypatch)
    result.value = case.value
    asyncio.run(case.operation)
    assert calls == [(case.args, case.kwargs)]
    assert result.await_count == 1


@pytest.mark.parametrize("kind", ASYNC_OPERATIONS)
def test_old_sync_result_is_rejected_not_silently_adapted(runtime_module, monkeypatch, kind):
    calls = []

    def old_sync(*args, **kwargs):
        calls.append((args, kwargs))
        return None

    case = _case(runtime_module, kind, old_sync, monkeypatch)
    with pytest.raises(TypeError):
        asyncio.run(case.operation)
    assert calls == [(case.args, case.kwargs)]


@pytest.mark.parametrize("kind", ASYNC_OPERATIONS)
@pytest.mark.parametrize("error_type", [TypeError, RuntimeError, asyncio.CancelledError])
def test_current_async_failure_preserves_object_and_never_retries(runtime_module, monkeypatch, kind, error_type):
    calls = []
    error = error_type("合成原异常")

    async def external(*args, **kwargs):
        calls.append((args, kwargs))
        raise error

    case = _case(runtime_module, kind, external, monkeypatch)

    # 3.10 的 Task 把取消抛给 await 方时会换成空 CancelledError，身份和消息都丢；
    # 在协程内部捕获再返回，各版本都能拿到原来那个异常对象。
    async def run():
        try:
            await case.operation
        except BaseException as exc:  # noqa: BLE001 - 要原样取回异常对象
            return exc
        raise AssertionError("外部调用失败必须抛出原异常")

    caught = asyncio.run(run())
    assert caught is error
    assert calls == [(case.args, case.kwargs)]


@pytest.mark.parametrize("error_type", [TypeError, RuntimeError, asyncio.CancelledError])
def test_sync_capability_getter_keeps_original_failure_once(runtime_module, monkeypatch, error_type):
    capability_type = _install_capability(monkeypatch)
    calls = []
    error = error_type("合成能力查询失败")

    def get_capability(*args, **kwargs):
        calls.append((args, kwargs))
        raise error

    async def run():
        try:
            await runtime_module.supported_message_elements(types.SimpleNamespace(get_capability=get_capability))
        except BaseException as exc:  # noqa: BLE001 - 要原样取回异常对象
            return exc
        raise AssertionError("能力查询失败必须抛出原异常")

    caught = asyncio.run(run())
    assert caught is error
    assert calls == [((capability_type,), {})]


def test_default_llm_getter_and_constructor_remain_sync(runtime_module):
    steps = []
    messages = [{"role": "user", "content": "只用合成请求"}]
    request = object()

    async def chat(actual):
        steps.append(("chat", actual))
        return types.SimpleNamespace(text_response="当前回复")

    client = types.SimpleNamespace(chat=chat)

    def get_client():
        steps.append(("getter",))
        return client

    def make_request(**kwargs):
        steps.append(("request", kwargs))
        return request

    port = runtime_module.KiraTextLLM(get_client, make_request)
    assert asyncio.run(port.complete(messages)) == "当前回复"
    assert steps == [("getter",), ("request", {"messages": messages}), ("chat", request)]
    assert steps[1][1]["messages"] is messages


def test_old_adapter_properties_are_never_read(runtime_module):
    class OldAdapter:
        @property
        def supported_elements(self):
            pytest.fail("旧 supported_elements 属性不能充当能力来源")

        @property
        def capabilities(self):
            pytest.fail("旧 capabilities 属性不能充当能力来源")

    with pytest.raises(RuntimeError, match="消息能力接口不可用"):
        asyncio.run(runtime_module.supported_message_elements(OldAdapter()))
    assert "core.adapter" not in sys.modules


def test_public_legacy_wiring_is_absent(runtime_module):
    assert tuple(inspect.signature(runtime_module.supported_message_elements).parameters) == ("adapter",)
    for name in ("_legacy_supported_elements", "legacy_supported_message_elements", "_await_if_needed"):
        assert not hasattr(runtime_module, name)
        assert name not in runtime_module.__all__


def test_file_constructor_is_current_sync_and_narrow(runtime_module, monkeypatch):
    calls = []
    element = object()

    def make_file(**kwargs):
        calls.append(kwargs)
        return element

    monkeypatch.setattr(runtime_module, "File", make_file)
    path = Path("合成附件.png")
    chain = [object(), types.SimpleNamespace(file=""), types.SimpleNamespace(file=path)]
    assert runtime_module.file_elements(chain) == [element]
    assert calls == [{"file": str(path)}]


def test_file_constructor_failure_refuses_candidate_once(runtime_module, monkeypatch):
    calls = []

    def make_file(**kwargs):
        calls.append(kwargs)
        raise ValueError("合成构造拒绝")

    monkeypatch.setattr(runtime_module, "File", make_file)
    assert runtime_module.file_elements([types.SimpleNamespace(file="合成.png")]) == []
    assert calls == [{"file": "合成.png"}]


def test_sdk_without_current_file_fails_import_explicitly(runtime_module, monkeypatch):
    monkeypatch.delattr(sys.modules["core.chat.message_elements"], "File")
    with pytest.raises(ImportError, match="File"):
        importlib.reload(runtime_module)


def test_platform_refusal_of_file_is_not_reported_as_success(runtime_module):
    """仅合成平台拒绝，运行当前兼容端口与同包真实投递核心；不验证实机平台。"""
    package = runtime_module.__package__.rsplit(".", 1)[0]
    delivery = importlib.import_module(package + ".core.delivery")
    media = importlib.import_module(package + ".core.media_delivery")
    candidates, platform_calls, effects = [], [], []

    async def platform_sender(sid, chain):
        platform_calls.append((sid, chain))
        if any(type(element).__name__ == "File" for element in chain):
            raise ValueError("合成平台不支持 file 能力")
        effects.append((sid, chain))
        return None

    port = runtime_module.KiraMessageSender(lambda: platform_sender)

    async def safe_send(sid, chain):
        candidates.append(type(chain[0]).__name__)
        if candidates[-1] == "Image":
            return delivery.DeliveryResult(False, 1, sent=0, total=1)
        return await delivery.deliver_chain(
            port, sid, chain, make_chain=list, logger=logging.getLogger(__name__),
            attempts=3, base_delay=0.0,
        )

    result = asyncio.run(media.deliver_media(
        "合成会话", [runtime_module.Image(file="合成.png")], send_chain=safe_send,
        make_chain=list, make_video=runtime_module.Video, file_elements=runtime_module.file_elements,
    ))
    assert candidates == ["Image", "File"]
    assert len(platform_calls) == 1 and platform_calls[0][0] == "合成会话"
    assert effects == []
    assert not result.ok and result.unknown and result.sent == 0 and result.total == 1
    assert result.attempts == 2


def test_touched_sources_use_python_310_syntax_only():
    for relative in (
        "compat/kira_runtime.py", "tests/test_compat_ports.py",
        "tests/test_audit_fix_delivery.py", "tests/test_current_kira_runtime.py",
    ):
        ast.parse((ROOT / relative).read_text(encoding="utf-8"), feature_version=(3, 10))
