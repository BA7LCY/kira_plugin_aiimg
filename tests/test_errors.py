"""错误分类：四类判定、状态码提取与给用户的说明文案。"""

import pytest

from core.errors import ErrorClass, advice, classify, describe, status_of


@pytest.mark.parametrize(
    "status, message",
    [
        (400, "content_policy_violation: your request was rejected"),
        (400, "Your request was blocked by the safety system"),
        (400, "moderation failed"),
        (422, "内容审核未通过"),
    ],
)
def test_safety_is_recognised_before_the_status_code(status, message):
    """审核拒绝也带 400/422，只看状态码会误判成参数错误。"""
    assert classify(status, message) is ErrorClass.SAFETY


@pytest.mark.parametrize(
    "status, message",
    [
        (429, ""),
        (503, "rate limit exceeded, retry later"),
        (400, "quota exceeded for this account"),
        (400, "并发超过上限"),
    ],
)
def test_rate_limits_cover_status_text_and_quota_words(status, message):
    assert classify(status, message) is ErrorClass.RATE_LIMITED


@pytest.mark.parametrize(
    "status, message",
    [
        (500, ""),
        (502, ""),
        (503, "service unavailable"),
        (408, ""),
        (None, "read timed out"),
        (None, "connection reset by peer"),
        (None, "服务商没有返回可用的图片"),
    ],
)
def test_transient_failures_are_retryable(status, message):
    assert classify(status, message) is ErrorClass.RETRYABLE


@pytest.mark.parametrize(
    "status, message",
    [
        (401, "invalid api key"),
        (403, "forbidden"),
        (404, "model not found"),
        (400, "size must be one of 1024x1024"),
        (None, "something nobody has seen before"),
    ],
)
def test_dead_ends_are_not_retryable(status, message):
    assert classify(status, message) is ErrorClass.NON_RETRYABLE


def test_classify_reads_the_status_out_of_the_exception():

    class Boom(RuntimeError):
        status_code = 429

    assert classify(Boom("slow down")) is ErrorClass.RATE_LIMITED


def test_status_of_reads_ints_texts_and_exceptions():
    assert status_of(404) == 404
    assert status_of("图片接口 HTTP 429，第 1/2 次重试") == 429
    assert status_of(RuntimeError("HTTP 502 from upstream")) == 502
    assert status_of(RuntimeError("no status here")) is None
    assert status_of(True) is None
    assert status_of(999) is None


def test_advice_is_a_short_sentence_per_class():
    for error_class in ErrorClass:
        text = advice(error_class)
        assert text and len(text) <= 40
    assert advice("not-a-class") == advice(ErrorClass.NON_RETRYABLE)


def test_describe_keeps_the_original_detail_after_the_advice():
    line = describe(RuntimeError("HTTP 500 boom"), detail="HTTP 500 boom")
    assert line.startswith(advice(ErrorClass.RETRYABLE))
    assert line.endswith("HTTP 500 boom")

    safety = describe(RuntimeError("blocked by content_policy"))
    assert safety.startswith(advice(ErrorClass.SAFETY))


def test_describe_without_detail_still_returns_one_line():
    assert describe(RuntimeError("")) == advice(ErrorClass.NON_RETRYABLE)

@pytest.mark.parametrize(
    "message",
    [
        "HTTP 400: unknown parameter 'moderation'",
        "HTTP 422: moderation is not supported for this model",
        "HTTP 400: moderation字段不支持",
        "HTTP 400: 不支持参数 moderation",
    ],
)
def test_rejected_moderation_parameter_is_not_a_safety_decision(message):
    assert classify(message) is ErrorClass.NON_RETRYABLE


@pytest.mark.parametrize(
    "message",
    [
        "HTTP 400: unknown parameter 'moderation'; content_policy_violation",
        "HTTP 400: moderation is not supported; blocked by the safety system",
        "HTTP 400: moderation字段不支持；内容审核未通过",
        "HTTP 400: unknown parameter 'moderation'; moderation failed",
    ],
)
def test_parameter_rejection_never_masks_an_independent_safety_marker(message):
    assert classify(message) is ErrorClass.SAFETY


def test_failure_messages_match_the_actual_fallback_behaviour():
    """失败提示必须与「会继续换下一家」的实际行为一致（A23）。"""
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    providers = root / "core" / "providers"
    sources = {
        name: (providers / f"{name}.py").read_text(encoding="utf-8")
        for name in ("openai_compat", "openai_chat", "openai_full_url")
    }
    for name, source in sources.items():
        assert "会继续换下一家" in source, name
        for stale in ("不会重发或换服务商", "不会自动换服务商重新生成", "不再换服务商"):
            assert stale not in source, (name, stale)
    # 结果不明时说清「这家可能已计费」，不要再说不会换。
    assert "不会重发，会继续换下一家（这家可能已计费）" in sources["openai_compat"]
    # 唯一例外：视频已生成、只是本地保存失败时明确写不重建，避免重复付费。
    video = (root / "main.py").read_text(encoding="utf-8")
    assert "视频已生成，但下载或保存失败；不会换下一家重新生成" in video

