"""compat 域加固回归：投递边界的不确定与负面语义（audit-r1-compat-002/005/006）。

只测 core/delivery.py 的公开行为，不依赖 KiraAI 运行时：
- 002：非握手类发送异常按结果未知处理，只发一次、unknown=True；握手类明确失败仍重试。
- 005：适配器显式返回 False 是明确负面，不计 sent，不伪装成功；None 保持旧 void fake 成功契约。
- 006：部分已确认送达 + 余项结果未知时保留 unknown，不谎报明确 partial。
"""

import asyncio
import logging

from core.delivery import deliver_chain

LOG = logging.getLogger("test.hardening_compat")


def _run(sender, elements, **kwargs):
    """与 test_delivery_chain.py 相同的直跑方式，统一 attempts/base_delay 默认。"""
    options = {
        "make_chain": lambda items: list(items),
        "logger": LOG,
        "attempts": 3,
        "base_delay": 0.0,
        "timeout_seconds": 0.0,
    }
    options.update(kwargs)

    async def scenario():
        return await deliver_chain(sender, "s1", list(elements), **options)

    return asyncio.run(scenario())


# ---------- audit-r1-compat-002：结果未知的发送异常 ----------

def test_unknown_send_exception_is_not_retried_and_marks_unknown():
    """对端已接受后抛出的解析类异常（如 RuntimeError）：只发一次，unknown=True。"""
    calls = []

    async def sender(sid, chain):
        calls.append(list(chain))
        raise RuntimeError("audit post-send parse failure")

    result = _run(sender, ["a"], attempts=3)

    assert len(calls) == 1  # 首次结果未知即停止，不再重试
    assert result.ok is False
    assert result.unknown is True
    assert result.sent == 0
    assert result.total == 1


def test_generic_exception_is_unknown_by_default():
    """未知异常类型默认按结果未知处理：不重发，避免重复消息/附件。"""
    calls = []

    async def sender(sid, chain):
        calls.append(list(chain))
        raise ValueError("模拟未知的发送失败")

    result = _run(sender, ["a"], attempts=3)

    assert len(calls) == 1
    assert result.unknown is True


def test_connection_refused_still_retried_as_clear_failure():
    """握手阶段就失败的连接拒绝：一个字节都没送出，保持有界重试。"""
    calls = []

    async def sender(sid, chain):
        calls.append(list(chain))
        if len(calls) < 2:
            raise ConnectionRefusedError(10061, "拒绝连接")
        return True

    result = _run(sender, ["a"], attempts=3)

    assert len(calls) == 2
    assert result.ok is True


def test_bare_connection_aborted_is_unknown_and_not_retried():
    """裸连接中止不能证明发生在握手；第二次发送必须被阻止。"""
    calls = []

    async def sender(sid, chain):
        calls.append(list(chain))
        if len(calls) < 2:
            raise ConnectionAbortedError(10053, "连接被中止")
        return True

    result = _run(sender, ["a"], attempts=3)

    assert len(calls) == 1
    assert result.ok is False and result.unknown is True
    assert result.sent == 0 and result.total == 1


def test_connector_wrapped_aborted_still_retries_clear_handshake_failure():
    """连接器包装证明握手未完成，即使底层错误是10053仍有界重试。"""
    from types import SimpleNamespace

    import aiohttp

    calls = []
    connection_key = SimpleNamespace(host="offline.example.test", port=443, ssl=True)

    async def sender(sid, chain):
        calls.append(list(chain))
        if len(calls) < 2:
            raise aiohttp.ClientConnectorError(connection_key, ConnectionAbortedError(10053, "握手中止"))
        return True

    result = _run(sender, ["a"], attempts=3)

    assert len(calls) == 2
    assert result.ok is True and result.unknown is False
    assert result.sent == 1 and result.total == 1


# ---------- audit-r1-compat-005：显式 False 的负面契约 ----------

def test_plain_false_from_sender_is_a_failure_not_success():
    """适配器显式返回 False：明确负面，不计 sent，保留有界重试。"""
    calls = []

    async def sender(sid, chain):
        calls.append(list(chain))
        return False

    result = _run(sender, ["a"], attempts=2)

    assert len(calls) == 2  # 已确认拒绝仍可重试
    assert result.ok is False
    assert result.sent == 0
    assert result.unknown is False


def test_none_result_keeps_void_fake_success_contract():
    """None 保持旧 void fake 的成功契约，不被误判为失败。"""
    calls = []

    async def sender(sid, chain):
        calls.append(list(chain))
        return None

    result = _run(sender, ["a"], attempts=2)

    assert len(calls) == 1
    assert result.ok is True
    assert result.sent == 1


# ---------- audit-r1-compat-006：部分送达 + 余项未知的聚合 ----------

def test_partial_success_with_unknown_element_keeps_unknown_flag():
    """整条被拒后拆分：e1 确认送达、e2 超时未知 → sent=1 且 unknown=True。"""
    async def sender(sid, chain):
        items = list(chain)
        if len(items) > 1:
            return False  # 整条被拒（裸 False 也必须是负面，见 005）
        if items[0] == "slow":
            await asyncio.sleep(0.2)
            raise asyncio.TimeoutError()
        return items[0] == "good"

    result = _run(sender, ["good", "slow"], timeout_seconds=0.05, attempts=1)

    assert result.ok is False
    assert result.sent == 1
    assert result.total == 2
    assert result.unknown is True  # 余项不确定必须保留，不能伪装成明确 partial
    assert result.partial is True  # 已确认送达的部分照常可见
