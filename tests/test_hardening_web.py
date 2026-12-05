"""WebUI 加固回归：详情关闭释放媒体、密钥草稿不被旧值覆盖。

对应第一轮审查的 R1-WEB-001（详情关闭只隐藏不释放媒体）与
R1-WEB-002（密钥列表重开无条件用服务端旧值覆盖已编辑草稿）。
这里只做静态断言，不启动浏览器；需要执行语义的场景由 test_model_presets_web 覆盖。
"""
from __future__ import annotations

from pathlib import Path

WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def _source(name: str) -> str:
    return (WEB_DIR / name).read_text(encoding="utf-8")


def test_closing_the_detail_releases_media_nodes() -> None:
    """关闭详情必须暂停、摘地址并移除节点，不能只加 hidden。"""
    source = _source("gallery-detail.js")
    assert "function releaseModalMedia(modal)" in source
    assert "modal.querySelectorAll(\".modal-canvas img, .modal-canvas video\")" in source
    # 关闭路径必须真的调用释放函数，而不是只切换 class。
    assert "releaseModalMedia(modal);" in source
    assert "modal.classList.add(\"hidden\");" in source
    # 视频要暂停；图片与视频都要摘掉 src 并触发一次 load 释放解码资源。
    assert "if (typeof node.pause === \"function\") node.pause();" in source
    assert "node.removeAttribute(\"src\");" in source
    assert "if (typeof node.load === \"function\") node.load();" in source
    assert "if (typeof node.remove === \"function\") node.remove();" in source


def test_detail_close_bumps_epoch_so_late_loads_are_ignored() -> None:
    """关闭也要推进代际号，迟到的加载结果才不会被当成当前详情。"""
    source = _source("gallery-detail.js")
    assert "let modalEpoch = 0;" in source
    close_body = source.split("function closeImageModal()", 1)[1].split("}", 1)[0]
    assert "modalEpoch += 1;" in close_body
    assert "if (epoch !== modalEpoch) return;" in source


def test_key_editor_keeps_a_draft_that_is_not_pure_mask() -> None:
    """本地已输入或改过的密钥不得被服务端旧值盖回去。"""
    source = _source("list-editor.js")
    assert "const localItems =" in source
    assert "let items = localItems;" in source
    # 只有「每一项都还是掩码」才去服务端取完整密钥。
    assert "const untouched = localItems.every((item) => item.includes(\"…\"));" in source
    assert "if (untouched) {" in source
    # 取完整密钥仍只在已保存的连接上发生。
    assert "const savedId = state.providerSavedIds.get(provider);" in source
    assert "if (field === \"api_keys\" && savedId) {" in source


def test_key_editor_still_fetches_full_keys_when_list_is_untouched() -> None:
    """未改动的掩码列表仍要取回完整密钥，否则用户看不到也编辑不了真实值。"""
    source = _source("list-editor.js")
    assert "items = await providerFullKeys(savedId);" in source
    # 读取失败要提示并中止，不能带着空列表进入编辑。
    assert "toast(String(error.message || error), \"error\");" in source
