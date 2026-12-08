"""日志安静度：正常出图只在 INFO 留阶段行，明细交给 DEBUG 与任务页。

测试环境里的宿主 logger 是空实现，这里换成一个只记录消息的替身，
直接看插件自己会写出哪些行。
"""

import asyncio
from unittest.mock import AsyncMock

from test_plugin_lifecycle import plugin_module  # noqa: F401
from test_resilience import _Backend, _prepare, _record


class _Recorder:
    def __init__(self):
        self.records = []

    def _add(self, level):
        def record(message, *args, **kwargs):
            self.records.append((level, message % args if args else message))

        return record

    def __getattr__(self, name):
        if name in ("debug", "info", "warning", "error"):
            return self._add(name)
        raise AttributeError(name)

    def at(self, *levels):
        return [text for level, text in self.records if level in levels]


def _recording(monkeypatch, plugin_module):
    recorder = _Recorder()
    monkeypatch.setattr(plugin_module, "logger", recorder)
    return recorder


def test_successful_single_image_keeps_info_logs_empty(plugin_module, tmp_path, monkeypatch):
    """一张成功出图不该在 INFO 里逐条报进度。"""
    recorder = _recording(monkeypatch, plugin_module)
    plugin = _prepare(plugin_module, tmp_path, {"p1": _Backend()})
    plugin._gallery.save_image = AsyncMock(return_value="media/ok.png")

    asyncio.run(plugin._run_image_chain(_record(["p1"]), kind="generate"))

    assert recorder.at("info", "warning", "error") == []


def test_generation_detail_and_prompt_live_at_debug(plugin_module, tmp_path, monkeypatch):
    """开始出图、逐张保存这类明细与提示词原文都只在 DEBUG。"""
    recorder = _recording(monkeypatch, plugin_module)
    plugin = _prepare(plugin_module, tmp_path, {"p1": _Backend()})
    plugin._gallery.save_image = AsyncMock(return_value="media/ok.png")

    asyncio.run(plugin._run_image_chain(_record(["p1"]), kind="generate"))

    debug_lines = recorder.at("debug")
    assert any("开始出图" in line for line in debug_lines)
    assert any("第 1 张已保存" in line for line in debug_lines)
    assert recorder.at("info", "warning", "error") == []


def test_switching_provider_still_leaves_one_info_line(plugin_module, tmp_path, monkeypatch):
    """换家必须留痕：失败原因与「第 2 家」这一行都不降级。"""
    recorder = _recording(monkeypatch, plugin_module)
    plugin = _prepare(plugin_module, tmp_path, {"p1": _Backend(fail=True), "p2": _Backend()})
    plugin._gallery.save_image = AsyncMock(return_value="media/ok.png")

    asyncio.run(plugin._run_image_chain(_record(["p1", "p2"]), kind="generate"))

    info_lines = recorder.at("info", "warning", "error")
    assert any("第 2/2 次尝试" in line for line in info_lines)
    assert any("失败" in line for line in info_lines)
    # 首发不单独记一行：INFO 里出现尝试行只有换家那一次。
    assert sum("次尝试" in line for line in info_lines) == 1

def test_batch_children_stay_silent_until_the_one_summary_line(plugin_module, tmp_path, monkeypatch):
    """批量子项逐张失败不单独打，整批结束只补一行汇总。"""
    recorder = _recording(monkeypatch, plugin_module)
    plugin = _prepare(plugin_module, tmp_path, {"p1": _Backend(fail=True), "p2": _Backend()})
    plugin._gallery.save_image = AsyncMock(return_value="media/ok.png")
    parent = "t1"
    child = _record(["p1", "p2"])
    child.extra["_gallery_parent_task_id"] = parent

    asyncio.run(plugin._run_image_chain(child, kind="generate"))

    assert recorder.at("info", "warning", "error") == []

    plugin._flush_batch_failures(_record(["p1"]))

    lines = recorder.at("warning")
    assert len(lines) == 1
    assert "批量汇总" in lines[0]
    assert "p1 1 张" in lines[0]
    assert "接口异常" in lines[0]

