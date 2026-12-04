"""投递语义：超时记结果未知且不重发，只送到一部分不能算成功。"""

import asyncio
import logging

import aiohttp

from core.delivery import deliver_chain

LOG = logging.getLogger("test.delivery")


class Reply:
    """适配器返回的成功/失败对象（_send_once 读 result.ok）。"""

    def __init__(self, ok: bool, err: str = "") -> None:
        self.ok = ok
        self.err = err


def _run(sender, elements, **kwargs):
    options = {
        "make_chain": lambda items: list(items),
        "logger": LOG,
        "attempts": 2,
        "base_delay": 0.0,
        "timeout_seconds": 0.0,
    }
    options.update(kwargs)

    async def scenario():
        return await deliver_chain(sender, "s1", list(elements), **options)

    return asyncio.run(scenario())


def test_a_timeout_is_unknown_and_never_retried():
    calls = []

    async def sender(sid, chain):
        calls.append(list(chain))
        await asyncio.sleep(0.2)
        return Reply(True)

    result = _run(sender, ["a", "b"], timeout_seconds=0.05, attempts=3)

    assert calls == [["a", "b"]]
    assert result.ok is False
    assert result.unknown is True
    assert result.sent == 0
    assert result.total == 2


def test_split_delivery_only_reports_success_when_every_element_arrived():
    async def sender(sid, chain):
        items = list(chain)
        if len(items) > 1:
            return Reply(False, "一条消息里有格式不对的元素")
        good = items[0] == "good"
        return Reply(good, "" if good else "坏图")

    partial = _run(sender, ["good", "bad"])
    assert partial.ok is False
    assert partial.sent == 1
    assert partial.total == 2
    assert partial.partial is True

    complete = _run(sender, ["good", "good"])
    assert complete.ok is True
    assert complete.sent == 2
    assert complete.partial is False


def test_an_unknown_element_does_not_hide_the_one_that_arrived():
    async def sender(sid, chain):
        items = list(chain)
        if len(items) > 1:
            return Reply(False, "整条被拒")
        if items[0] == "slow":
            await asyncio.sleep(0.2)
        return Reply(items[0] == "good")

    result = _run(sender, ["good", "slow"], timeout_seconds=0.05)

    assert result.ok is False
    assert result.sent == 1
    assert result.total == 2
    # 006 加固：余项结果未知时必须保留 unknown（原断言锁死了丢失 unknown 的 bug 行为，
    # 见 test_hardening_compat.py 与报告 compat.md 的 audit-r1-compat-006 一节）。
    assert result.unknown is True
    assert result.partial is True


def test_a_plain_false_from_the_sender_is_a_failure():
    async def sender(sid, chain):
        return Reply(False, "适配器说不行")

    result = _run(sender, ["a"])

    assert result.ok is False
    assert result.sent == 0
    assert result.attempts == 2
def test_a_connection_that_was_never_made_is_retried():
    """连不上（端口拒绝、DNS 失败）一个字节都没送出去，必须重试。"""
    calls = []

    async def sender(sid, chain):
        calls.append(list(chain))
        if len(calls) < 2:
            raise ConnectionRefusedError(10061, "拒绝连接")
        return Reply(True)

    result = _run(sender, ["a"], attempts=3)

    assert len(calls) == 2
    assert result.ok is True


def test_a_connection_dropped_after_the_request_is_unknown():
    """请求发出去之后连接断了，可能已经送达，重发会变成两条。"""
    calls = []

    async def sender(sid, chain):
        calls.append(list(chain))
        raise ConnectionResetError(10054, "连接被重置")

    result = _run(sender, ["a"], attempts=3)

    assert len(calls) == 1
    assert result.unknown is True
    assert result.sent == 0


def test_aiohttp_connector_failures_retry_while_a_dropped_socket_does_not():
    key = aiohttp.client_reqrep.ConnectionKey(
        host="127.0.0.1",
        port=1,
        is_ssl=False,
        ssl=True,
        proxy=None,
        proxy_auth=None,
        proxy_headers_hash=None,
    )
    calls = []

    async def connector(sid, chain):
        calls.append(1)
        if len(calls) < 2:
            raise aiohttp.ClientConnectorError(key, OSError(111, "refused"))
        return Reply(True)

    assert _run(connector, ["a"], attempts=3).ok is True
    assert len(calls) == 2

    calls.clear()

    async def dropped(sid, chain):
        calls.append(1)
        raise aiohttp.ServerDisconnectedError("gone")

    result = _run(dropped, ["a"], attempts=3)
    assert len(calls) == 1
    assert result.unknown is True
