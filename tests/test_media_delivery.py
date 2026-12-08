"""真实分条投递服务的离线测试，只替换消息构造、发送及文件形状边界。"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from core.delivery import DeliveryResult, deliver_chain
from core.media_delivery import deliver_media, delivery_tally, media_chains


@dataclass
class Image:
    file: str


@dataclass
class Video:
    file: str


@dataclass
class File:
    file: str


@dataclass
class Text:
    text: str


class _Sender:
    """记录外部发送边界；所有分组、候选和计数仍由真实服务执行。"""

    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls: list[tuple[str, Any]] = []

    async def __call__(self, sid, chain):
        self.calls.append((sid, chain))
        reply = next(self.replies)
        if isinstance(reply, BaseException):
            raise reply
        return reply


def _forbidden_fallback(chain):
    raise AssertionError("当前结果不应触发文件形状补发")


async def _deliver(sender, elements, **options):
    ports = {
        "send_chain": sender,
        "make_chain": list,
        "make_video": Video,
        "file_elements": _forbidden_fallback,
    }
    ports.update(options)
    return await deliver_media("s1", elements, **ports)


@pytest.mark.parametrize(("count", "sizes"), [(0, []), (1, [1]), (4, [4]), (5, [4, 1]), (9, [4, 4, 1])])
def test_images_group_by_four_without_mutating_elements(count, sizes):
    elements = [Image(f"image-{index}") for index in range(count)]
    before = list(elements)

    chains = media_chains(elements)

    assert [len(chain) for chain in chains] == sizes
    assert elements == before
    assert [element for chain in chains for element in chain] == before
    assert all(actual is original for actual, original in zip(
        [element for chain in chains for element in chain], before,
    ))


def test_mixed_elements_keep_single_video_and_non_image_chains_before_images():
    images = [Image(f"image-{index}") for index in range(5)]
    first, second, text = Video("first"), Video("second"), Text("说明")
    elements = [images[0], images[1], first, images[2], text, images[3], second, images[4]]

    assert media_chains(elements) == [[first], [text], [second], images[:4], images[4:]]


@pytest.mark.parametrize(
    ("result", "expected", "sent", "unknown"),
    [
        (True, 2, 2, False),
        (object(), 2, 2, False),
        (False, 2, 0, False),
        (None, 2, 0, False),
        (DeliveryResult(True, 7), 2, 2, False),
        (DeliveryResult(False, 7, sent=1, total=2), 2, 1, False),
        (DeliveryResult(False, 7, unknown=True, total=2), 2, 0, True),
    ],
)
def test_tally_keeps_opaque_truthiness_and_element_counts(result, expected, sent, unknown):
    assert delivery_tally(result, expected) == (sent, unknown)


@pytest.mark.asyncio
async def test_empty_input_never_constructs_or_sends_a_message():
    def forbidden(*args, **kwargs):
        raise AssertionError("空结果不应调用外部边界")

    report = await deliver_media(
        "s1", [], send_chain=forbidden, make_chain=forbidden, make_video=forbidden, file_elements=forbidden,
    )

    assert not report
    assert (report.attempts, report.sent, report.total, report.unknown) == (0, 0, 0, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [True, object(), {"opaque": "success"}])
async def test_opaque_success_counts_the_whole_image_chain_once(reply):
    elements = [Image("a"), Image("b")]
    sender = _Sender([reply])

    report = await _deliver(sender, elements)

    assert report.ok
    assert (report.attempts, report.sent, report.total, report.unknown) == (1, 2, 2, False)
    assert sender.calls == [("s1", elements)]


@pytest.mark.asyncio
async def test_mixed_media_use_real_grouping_and_count_each_outer_shape():
    images = [Image(f"image-{index}") for index in range(5)]
    first, second, text = Video("first"), Video("second"), Text("说明")
    elements = [images[0], images[1], first, images[2], text, images[3], second, images[4]]
    sender = _Sender([True] * 5)

    report = await _deliver(sender, elements)

    assert report.ok
    assert (report.attempts, report.sent, report.total) == (5, 8, 8)
    assert [chain for _, chain in sender.calls] == [[first], [text], [second], images[:4], images[4:]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "expected"),
    [("auto", "local.mp4"), ("file", "local.mp4"), ("url", "https://cdn.example.test/video?signature=private"),
     (" URL ", "https://cdn.example.test/video?signature=private"), ("invalid", "local.mp4")],
)
async def test_video_modes_keep_url_in_memory_and_send_one_candidate(mode, expected, caplog):
    url = "https://cdn.example.test/video?signature=private"
    sender = _Sender([True])

    report = await _deliver(sender, [Video("local.mp4")], send_mode=mode, video_url=url, task_id="task-1")

    assert report.ok
    assert (report.attempts, report.sent, report.total) == (1, 1, 1)
    assert sender.calls == [("s1", [Video(expected)])]
    assert "signature" not in json.dumps(vars(report))
    assert url not in caplog.text


@pytest.mark.asyncio
async def test_auto_video_switches_to_url_only_after_confirmed_failure():
    sender = _Sender([False, True])
    url = "https://cdn.example.test/video"

    report = await _deliver(sender, [Video("local.mp4")], video_url=url)

    assert report.ok
    assert (report.attempts, report.sent, report.total) == (2, 1, 1)
    assert sender.calls == [("s1", [Video("local.mp4")]), ("s1", [Video(url)])]


@pytest.mark.asyncio
async def test_unknown_video_does_not_try_another_route():
    sender = _Sender([DeliveryResult(False, 9, unknown=True, total=1)])

    report = await _deliver(sender, [Video("local.mp4")], video_url="https://cdn.example.test/video")

    assert not report
    assert (report.attempts, report.sent, report.total, report.unknown) == (1, 0, 1, True)
    assert sender.calls == [("s1", [Video("local.mp4")])]


@pytest.mark.asyncio
async def test_unknown_video_is_not_repeated_while_other_planned_media_remain_independent():
    sender = _Sender([DeliveryResult(False, 9, unknown=True, total=1), True])

    report = await _deliver(sender, [Video("local.mp4"), Image("still.png")], video_url="https://cdn.example.test/video")

    assert not report
    assert (report.attempts, report.sent, report.total, report.unknown) == (2, 1, 2, True)
    assert sender.calls == [("s1", [Video("local.mp4")]), ("s1", [Image("still.png")])]


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "local", "url"), [("url", "local.mp4", ""), ("file", "", "remote"), ("auto", "", "")])
async def test_video_mode_without_a_candidate_makes_zero_attempts(mode, local, url):
    sender = _Sender([])

    report = await _deliver(sender, [Video(local)], send_mode=mode, video_url=url)

    assert not report
    assert (report.attempts, report.sent, report.total, report.unknown) == (0, 0, 1, False)
    assert sender.calls == []


@pytest.mark.asyncio
async def test_equal_video_routes_are_deduplicated_by_existing_planner():
    sender = _Sender([True])

    report = await _deliver(sender, [Video("same-value")], video_url="same-value")

    assert report.ok and report.attempts == 1
    assert sender.calls == [("s1", [Video("same-value")])]


@pytest.mark.asyncio
@pytest.mark.parametrize(("sent", "unknown"), [(1, False), (0, True), (1, True)])
async def test_partial_or_unknown_images_never_trigger_whole_chain_file_fallback(sent, unknown):
    elements = [Image("a"), Image("b")]
    sender = _Sender([DeliveryResult(False, 9, sent=sent, total=2, unknown=unknown)])

    report = await _deliver(sender, elements)

    assert not report
    assert (report.attempts, report.sent, report.total, report.unknown) == (1, sent, 2, unknown)
    assert sender.calls == [("s1", elements)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fallback_reply", "ok", "sent", "unknown"),
    [(True, True, 2, False), (False, False, 0, False),
     (DeliveryResult(False, 9, sent=1, total=2), False, 1, False),
     (DeliveryResult(False, 9, unknown=True, total=2), False, 0, True)],
)
async def test_confirmed_image_failure_allows_one_file_shape_attempt(fallback_reply, ok, sent, unknown):
    elements = [Image("a"), Image("b")]
    files = [File("a"), File("b")]
    calls = []
    sender = _Sender([False, fallback_reply])

    def fallback(chain):
        calls.append(chain)
        return files

    report = await _deliver(sender, elements, file_elements=fallback)

    assert report.ok is ok
    assert (report.attempts, report.sent, report.total, report.unknown) == (2, sent, 2, unknown)
    assert calls == [elements]
    assert sender.calls == [("s1", elements), ("s1", files)]


@pytest.mark.asyncio
async def test_unavailable_file_shape_does_not_count_an_attempt():
    elements = [Image("a")]
    sender = _Sender([False])

    report = await _deliver(sender, elements, file_elements=lambda chain: [])

    assert not report
    assert (report.attempts, report.sent, report.total) == (1, 0, 1)
    assert sender.calls == [("s1", elements)]


@pytest.mark.asyncio
async def test_video_constructor_failure_counts_shape_but_does_not_duplicate_sdk_send():
    url = "https://cdn.example.test/video"
    constructed = []
    sender = _Sender([True])

    def video(*, file):
        constructed.append(file)
        if file == "local.mp4":
            raise ValueError("offline file shape")
        return Video(file)

    report = await _deliver(sender, [Video("local.mp4")], make_video=video, video_url=url)

    assert report.ok and report.attempts == 2
    assert constructed == ["local.mp4", url]
    assert sender.calls == [("s1", [Video(url)])]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [TypeError("offline signature"), RuntimeError("offline send")])
async def test_port_exception_reports_unknown_after_one_call_without_an_alternate_send(error):
    sender = _Sender([error])

    report = await _deliver(sender, [Video("local.mp4")], video_url="https://cdn.example.test/video")

    assert sender.calls == [("s1", [Video("local.mp4")])]
    assert report.ok is False and report.unknown is True and report.partial is False
    assert (report.sent, report.total, report.attempts) == (0, 1, 1)
    assert type(error).__name__ in report.error


@pytest.mark.asyncio
async def test_cancelled_send_is_not_retried():
    sender = _Sender([asyncio.CancelledError()])

    with pytest.raises(asyncio.CancelledError):
        await _deliver(sender, [Video("local.mp4")], video_url="https://cdn.example.test/video")

    assert sender.calls == [("s1", [Video("local.mp4")])]


@pytest.mark.asyncio
async def test_dynamic_sender_getter_is_resolved_at_each_candidate():
    first, second = _Sender([False]), _Sender([True])
    holder = {"sender": first}

    async def switch_after_first(sid, chain):
        result = await first(sid, chain)
        holder["sender"] = second
        return result

    holder["sender"] = switch_after_first
    port = lambda sid, chain: holder["sender"](sid, chain)
    url = "https://cdn.example.test/video"

    report = await _deliver(port, [Video("local.mp4")], video_url=url)

    assert report.ok and report.attempts == 2
    assert first.calls == [("s1", [Video("local.mp4")])]
    assert second.calls == [("s1", [Video(url)])]


@pytest.mark.asyncio
async def test_injected_group_and_tally_callbacks_still_call_real_business_on_opaque_values():
    elements = [Image("a"), Image("b")]
    opaque = object()
    sender = _Sender([opaque])
    groups, tallies = [], []

    def split(items):
        groups.append(items)
        return media_chains(items)

    def tally(result, expected):
        tallies.append((result, expected))
        return delivery_tally(result, expected)

    report = await _deliver(sender, elements, split_chains=split, tally=tally)

    assert report.ok
    assert len(groups) == 1 and groups[0] is elements
    assert len(tallies) == 1 and tallies[0][0] is opaque and tallies[0][1] == 2
    assert sender.calls[0][1][0] is elements[0]


@pytest.mark.asyncio
async def test_service_accepts_a_narrow_log_interface():
    records = []

    class Log:
        def info(self, message, *args):
            records.append(("info", message, args))

        def debug(self, message, *args):
            records.append(("debug", message, args))

        def warning(self, message, *args):
            records.append(("warning", message, args))

    report = await _deliver(_Sender([True]), [Image("a")], logger=Log())

    assert report.ok
    # 每条发送明细降到 DEBUG：正常流程只在日志里留投递汇总。
    assert records == [("debug", "[aiimg] 发送第 %d/%d 条：%s %d 个", (1, 1, "图片", 1))]


@pytest.mark.asyncio
async def test_real_delivery_retry_does_not_inflate_media_outer_attempts():
    """真实投递核心可重试，媒体服务只记录一次外层形状尝试。"""
    elements = [Image("a"), Image("b")]
    sender = _Sender([SimpleNamespace(ok=False, err="offline rejection"), SimpleNamespace(ok=True)])

    async def safe_send(sid, chain):
        return await deliver_chain(
            sender, sid, chain, make_chain=list, logger=logging.getLogger(__name__),
            attempts=2, base_delay=0.0, split_media=False,
        )

    report = await _deliver(safe_send, elements)

    assert report.ok
    assert (report.attempts, report.sent, report.total, report.unknown) == (1, 2, 2, False)
    assert sender.calls == [("s1", elements), ("s1", elements)]


@pytest.mark.asyncio
async def test_real_delivery_unknown_stops_retry_and_alternate_video_route():
    """真实核心识别未知发送后，不再重试，也不换视频链接。"""
    sender = _Sender([asyncio.TimeoutError()])

    async def safe_send(sid, chain):
        return await deliver_chain(
            sender, sid, chain, make_chain=list, logger=logging.getLogger(__name__),
            attempts=3, base_delay=0.0,
        )

    report = await _deliver(safe_send, [Video("local.mp4")], video_url="https://cdn.example.test/video")

    assert not report
    assert (report.attempts, report.sent, report.total, report.unknown) == (1, 0, 1, True)
    assert sender.calls == [("s1", [Video("local.mp4")])]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "file", "url"])
@pytest.mark.parametrize(("ok", "sent"), [(True, 0), (True, 1), (False, 0), (False, 1)])
async def test_video_unknown_precedes_truthiness_and_preserves_confirmed_counts(mode, ok, sent, caplog):
    """视频结果即使为真值，未知仍优先，不猜送达数、不换候选重发。"""
    url = "https://cdn.example.test/video?signature=offline-unknown"
    reply = DeliveryResult(ok, 2, sent=sent, total=1, unknown=True)
    sender = _Sender([reply])

    report = await _deliver(sender, [Video("local.mp4")], send_mode=mode, video_url=url)

    expected_file = url if mode == "url" else "local.mp4"
    assert sender.calls == [("s1", [Video(expected_file)])]
    assert report.ok is False and report.unknown is True
    assert report.partial is bool(sent)
    # 聚合仍计一次外层候选，不叠加端口报告的两次内部尝试。
    assert (report.sent, report.attempts, report.total) == (sent, 1, 1)
    assert (reply.ok, reply.sent, reply.attempts, reply.total, reply.unknown) == (ok, sent, 2, 1, True)
    assert url not in caplog.text and url not in json.dumps(vars(report))


@pytest.mark.asyncio
async def test_video_truthy_unknown_keeps_previous_sent_and_independent_later_media():
    """未知视频不补发，之前送达和之后独立图片仍进入原汇总。"""
    sender = _Sender([True, DeliveryResult(True, 2, sent=1, total=1, unknown=True), True])
    elements = [Video("first.mp4"), Video("second.mp4"), Image("still.png")]

    report = await _deliver(sender, elements, video_url="https://cdn.example.test/video")

    assert sender.calls == [("s1", [elements[0]]), ("s1", [elements[1]]), ("s1", [elements[2]])]
    assert report.ok is False and report.unknown is True and report.partial is True
    assert (report.sent, report.attempts, report.total) == (3, 3, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [False, None])
async def test_video_raw_false_or_none_still_allows_confirmed_candidate_fallback(reply):
    """绕过安全端口时，裸假值仍按原媒体服务契约视为明确拒绝。"""
    url = "https://cdn.example.test/video"
    sender = _Sender([reply, True])

    report = await _deliver(sender, [Video("local.mp4")], video_url=url)

    assert sender.calls == [("s1", [Video("local.mp4")]), ("s1", [Video(url)])]
    assert report.ok is True and report.unknown is False
    assert (report.sent, report.attempts, report.total) == (1, 2, 1)


@pytest.mark.asyncio
async def test_video_real_delivery_none_return_stays_success_without_url_repeat():
    """真实安全端口保留旧式 SDK 无返回成功，媒体服务不二次投递。"""
    sender = _Sender([None])

    async def safe_send(sid, chain):
        return await deliver_chain(
            sender, sid, chain, make_chain=list, logger=logging.getLogger(__name__),
            attempts=2, base_delay=0.0,
        )

    report = await _deliver(safe_send, [Video("local.mp4")], video_url="https://cdn.example.test/video")

    assert sender.calls == [("s1", [Video("local.mp4")])]
    assert report.ok is True and report.unknown is False
    assert (report.sent, report.attempts, report.total) == (1, 1, 1)
