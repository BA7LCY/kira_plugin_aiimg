"""真实规划服务的离线测试，只替换文本请求和日志边界。"""
from __future__ import annotations

import asyncio
import builtins
import importlib.util
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from core.generation_planning import plan_batch, parse_intent_text, resolve_chain_intent
from core.output_spec import OutputIntent


class _TextLLM:
    """仅提供一次文本请求边界，不实现任何规划业务。"""

    def __init__(self, reply: str | None, error: BaseException | None = None):
        self.reply = reply
        self.error = error
        self.calls: list[list[dict[str, Any]]] = []

    async def complete(self, messages: list[dict[str, Any]]) -> str | None:
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return self.reply


def _reply(count: int) -> str:
    return json.dumps(
        {"prompts": [{"prompt": f"构图 {index}", "aspect_ratio": "1:1"} for index in range(count)]},
        ensure_ascii=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("count", "limit", "expected"),
    [(0, 8, 4), (-3, 8, 1), (30, 2, 2), (0, 2, 2), (0, 0, 4), (0, -2, 1)],
)
async def test_batch_count_defaults_and_caps_before_one_request(count, limit, expected):
    llm = _TextLLM(_reply(8))
    items, problem = await plan_batch("雨夜的猫", count, llm=llm, batch_max_count=limit)

    assert problem == ""
    assert len(items) == expected
    assert len(llm.calls) == 1
    assert llm.calls[0][0]["role"] == "user"
    assert f"拆成 {expected} 条" in llm.calls[0][0]["content"]
    assert "需求：雨夜的猫" in llm.calls[0][0]["content"]


@pytest.mark.asyncio
async def test_batch_can_tell_the_planner_to_leave_outfits_to_the_plugin():
    """逐张抽素材时，规划只安排画面差异，不替用户写穿搭。"""
    llm = _TextLLM(_reply(2))

    await plan_batch("自拍十张", 2, llm=llm, avoid_looks=True)

    content = llm.calls[0][0]["content"]
    assert "不要写穿搭、发型、服装" in content
    assert "逐张随机搭配" in content


@pytest.mark.asyncio
async def test_batch_keeps_the_plain_template_without_the_flag():
    llm = _TextLLM(_reply(2))

    await plan_batch("自拍十张", 2, llm=llm)

    assert "不要写穿搭" not in llm.calls[0][0]["content"]


@pytest.mark.asyncio
async def test_batch_leaves_the_frame_to_the_single_image_defaults():
    """没要求画幅时，批量与单张走同一条默认画幅链，规划不许自己定。"""
    llm = _TextLLM(json.dumps({"prompts": [
        {"prompt": "猫，正面近景", "aspect_ratio": "3:4"},
        {"prompt": "猫，雨中背影", "aspect_ratio": "16:9"},
        {"prompt": "猫，天台俯拍", "aspect_ratio": "3:4"},
    ]}, ensure_ascii=False))

    items, problem = await plan_batch("雨夜的猫", 3, llm=llm)

    assert problem == ""
    assert [item["prompt"] for item in items] == ["猫，正面近景", "猫，雨中背影", "猫，天台俯拍"]
    assert all("output" not in item for item in items)
    request = llm.calls[0][0]["content"]
    assert "不要写画幅、比例或尺寸" in request
    assert "至少用两种不同画幅" not in request
    assert "1:1、3:4、4:3、16:9、9:16" not in request
    assert len(llm.calls) == 1


@pytest.mark.asyncio
async def test_batch_spreads_frames_only_when_the_user_asked_for_variety():
    llm = _TextLLM(json.dumps({"prompts": [
        {"prompt": "猫，正面近景", "aspect_ratio": "3:4"},
        {"prompt": "猫，雨中背影", "aspect_ratio": "16:9"},
        {"prompt": "猫，天台俯拍", "aspect_ratio": "3:4"},
    ]}, ensure_ascii=False))

    items, problem = await plan_batch("雨夜的猫，不同画幅", 3, llm=llm, vary_ratios=True)

    assert problem == ""
    assert items[0]["output"] == "3:4"
    assert items[1]["output"] == "16:9"
    assert items[2]["output"] not in ("", "3:4", "16:9")
    assert "1:1、3:4、4:3、16:9、9:16" in llm.calls[0][0]["content"]
    assert len(llm.calls) == 1


@pytest.mark.asyncio
async def test_batch_uses_real_parser_for_duplicates_and_missing_ratios():
    llm = _TextLLM(json.dumps({"prompts": [
        {"prompt": "  猫  ", "aspect_ratio": "1:1"},
        {"prompt": "猫", "aspect_ratio": "16:9"},
        {"prompt": "狗", "aspect_ratio": "unsupported"},
    ]}, ensure_ascii=False))

    items, problem = await plan_batch("动物", 4, llm=llm, vary_ratios=True)

    assert problem == ""
    assert [item["prompt"] for item in items] == ["猫", "狗"]
    assert items[0]["output"] == "1:1"
    assert items[1]["output"] not in ("", "1:1", "unsupported")
    assert len(llm.calls) == 1


@pytest.mark.asyncio
async def test_batch_without_a_client_preserves_existing_message():
    llm = _TextLLM(None)

    items, problem = await plan_batch("一句话", 0, llm=llm)

    assert items == []
    assert problem == "没有可用的模型来拆分提示词，请直接给 prompts"
    assert len(llm.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("offline failure"), TypeError("offline signature")])
async def test_batch_request_failures_are_not_retried(error):
    llm = _TextLLM(None, error)

    items, problem = await plan_batch("一句话", 2, llm=llm)

    assert items == []
    assert problem == "拆分提示词失败，请稍后再试，或者直接给 prompts"
    assert len(llm.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["", "not-json", "{}", '{"prompts": [{"prompt": "   "}]}'])
async def test_batch_bad_replies_use_real_parser_error_without_another_request(reply):
    llm = _TextLLM(reply)

    items, problem = await plan_batch("一句话", 2, llm=llm)

    assert items == []
    assert problem == "批量规划没有返回可用的提示词"
    assert len(llm.calls) == 1


@pytest.mark.asyncio
async def test_batch_cancellation_propagates_without_retry():
    llm = _TextLLM(None, asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await plan_batch("一句话", 2, llm=llm)

    assert len(llm.calls) == 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("4K 16:9 ignored", OutputIntent(aspect_ratio="16:9", resolution="4K")),
        ("1024x768 3:4", OutputIntent(exact_size="1024x768")),
        ("auto default 默认 ignored", OutputIntent()),
        ("", OutputIntent()),
    ],
)
def test_intent_text_uses_real_parser_and_keeps_token_rules(text, expected):
    assert parse_intent_text(text) == expected


@pytest.mark.parametrize(
    ("prompt", "explicit", "plan_output", "chain_output", "expected"),
    [
        ("竖版 9:16，4K", {"size": "1024x768"}, "3:4 2K", "16:9 1K", OutputIntent(exact_size="1024x768")),
        ("9:16 4K", {"aspect_ratio": "3:4", "resolution": "2K"}, "16:9 1K", "1:1 4K", OutputIntent(aspect_ratio="3:4", resolution="2K")),
        ("9:16 4K", {}, "3:4 2K", "16:9 1K", OutputIntent(aspect_ratio="9:16", resolution="4K")),
        ("猫", {}, "3:4 2K", "16:9 4K", OutputIntent(aspect_ratio="3:4", resolution="2K")),
        ("猫", {}, "", "16:9 4K", OutputIntent(aspect_ratio="16:9", resolution="4K")),
        ("猫", {}, "", "", OutputIntent()),
        ("晚上 23:15 的猫", {}, "", "", OutputIntent()),
    ],
)
def test_output_precedence_uses_real_merge_without_provider_defaults(prompt, explicit, plan_output, chain_output, expected):
    assert resolve_chain_intent(
        prompt, explicit=explicit, plan_output=plan_output, chain_output=chain_output,
    ) == expected


def test_output_inputs_are_read_only_and_parser_callback_still_runs_real_logic():
    values = {"resolution": "2K", "aspect_ratio": "3:4"}
    explicit = MappingProxyType(values)
    seen = []

    def observed_parse(text):
        seen.append(text)
        return parse_intent_text(text)

    result = resolve_chain_intent(
        "猫", explicit=explicit, plan_output="9:16 4K", chain_output="1:1", parse_intent=observed_parse,
    )

    assert seen == ["3:4", "2K", "9:16 4K", "1:1"]
    assert result == OutputIntent(aspect_ratio="3:4", resolution="2K")
    assert values == {"resolution": "2K", "aspect_ratio": "3:4"}


@pytest.mark.parametrize("prefer_resolution", [True, False])
def test_exact_size_still_short_circuits_lower_priority_defaults(prefer_resolution):
    result = resolve_chain_intent(
        "猫", explicit={"size": "1024x768"}, chain_output="16:9 4K", prefer_resolution=prefer_resolution,
    )
    assert result == OutputIntent(exact_size="1024x768")


@pytest.mark.asyncio
async def test_batch_accepts_a_narrow_logger_without_a_runtime_object():
    records = []

    class Log:
        def info(self, message, *args):
            records.append(("info", message, args))

        def warning(self, message, *args):
            records.append(("warning", message, args))

    items, problem = await plan_batch("猫", 1, llm=_TextLLM(_reply(1)), logger=Log())

    assert problem == "" and len(items) == 1
    # 批量规划不再刷日志；这部分信息去任务页看。
    assert records == []


@pytest.mark.parametrize(
    ("module_name", "entry"),
    [("generation_planning", "plan_batch"), ("media_delivery", "deliver_media")],
)
def test_real_service_modules_import_without_loading_robot_sdk(monkeypatch, module_name, entry):
    """加载实际服务源文件；不以假插件或复制的入口代替导入检查。"""
    original_import = builtins.__import__
    blocked = ("core.chat", "core.plugin", "core.provider", "compat")

    def without_sdk(name, *args, **kwargs):
        if any(name == prefix or name.startswith(prefix + ".") for prefix in blocked):
            raise AssertionError(f"核心不应导入 SDK：{name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_sdk)
    path = Path(__file__).resolve().parents[1] / "core" / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(f"core._isolated_{module_name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(getattr(module, entry))
