"""工程文案守卫：strict 省略语义与示例模型名必须与真实行为一致。

本文件只读文档与源码文本，不联网、不写仓库文件。
覆盖两条发现：
- ENG-R1-001：strict 不写时的语义说明必须说清「不写等于 false、插件不替用户猜」。
- ENG-R1-002：示例正文点名的模型必须与示例代码里的字面量一致。
另外把 README 配置表与 schema.json 的逐字一致性固定下来（R7/R8）。
"""
import json
import re
from pathlib import Path
from unittest.mock import AsyncMock

import aiohttp
import pytest

from test_model_presets_integration import _model_config, _static_plugin
from test_plugin_lifecycle import plugin_module  # noqa: F401


REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"
SCHEMA = REPO / "schema.json"
GPT_PARAMS = REPO / "doc" / "GPT-Image-2.6-API传参文档.md"
PROMPTING = REPO / "doc" / "openai-images" / "image-prompting.md"

# 反引号用常量拼，避免正则里直接写符号引起阅读歧义。
TICK = chr(96)


@pytest.fixture(autouse=True)
def no_real_http(monkeypatch):
    request = AsyncMock(side_effect=AssertionError("文案守卫用例从不发起网络请求"))
    monkeypatch.setattr(aiohttp.ClientSession, "_request", request)
    yield
    request.assert_not_awaited()


def _read(path):
    return path.read_text(encoding="utf-8")


def _read_doc(path):
    """doc/ 是内部资料，不进公开仓库；没有这些文件的检出（例如 CI）跳过读文档的用例。"""
    if not path.is_file():
        pytest.skip(f"doc/ 不进公开仓库，跳过读文档的用例：{path.name}")
    return _read(path)


def _readme_row(key):
    """取出 README 配置表里某个配置项那一行的第二列。"""
    pattern = re.compile(
        r"^\|\s*[^|]*（" + TICK + re.escape(key) + TICK + r"）\s*\|\s*(.*?)\s*\|\s*$",
        re.MULTILINE,
    )
    found = pattern.findall(_read(README))
    assert len(found) == 1, "README 配置表里应有且仅有一行 " + key
    return found[0]


def _schema_hint(key):
    """取出 schema.json 里某个字段的提示文字；providers/chains 是顶层字段。"""
    schema = json.loads(_read(SCHEMA))
    if isinstance(schema.get(key), dict) and "hint" in schema[key]:
        return schema[key]["hint"]
    for section in schema.values():
        fields = section.get("fields") if isinstance(section, dict) else None
        if isinstance(fields, dict) and key in fields:
            row = fields[key]
            return row.get("note") or row.get("hint") or ""
    raise AssertionError("schema.json 里找不到配置项 " + key)


# ---------------------------------------------------------------- ENG-R1-001

def test_readme_says_omitted_strict_equals_false():
    """README 必须直说：strict 不写就是 false，只有用户明确说「只用」才写 true。"""
    text = _read(README)
    assert "只有用户明确说「只用」才填 true" in text
    assert "不写就是 false" in text
    assert "省略时按用户原话判断" not in text, "旧措辞会让读者以为不写 strict 也会被当成只用"


def test_gpt_params_doc_says_omitted_strict_equals_false():
    """参数表里的 strict 行也必须写清不写等于 false。"""
    text = _read_doc(GPT_PARAMS)
    assert "只接受 true 或 false，不写等于 false" in text
    assert "插件不会从用户原话里自己猜" in text
    assert "省略时按用户原话判断" not in text


def test_docs_agree_with_tool_description():
    """工具说明三处都应声明不填为普通优先，与文档口径一致。"""
    source = _read(REPO / "main.py")
    assert source.count("不填为普通优先") == 3, "三处工具说明都应声明不填为普通优先"


def test_omitted_strict_behaves_like_false(plugin_module, tmp_path):  # noqa: F811
    """不写 strict 必须与显式 false 得到同一条链，且 true 只锁点名组。"""
    # 链路前面放一个不属于同名组的模型行（D），strict=True 必须把它排除。
    config = _model_config({
        "generate_image": [
            {"provider": "D", "model": "104", "output": "1:1"},
            {"provider": "C", "model": "103", "output": "1:1"},
            {"provider": "A", "model": "101", "output": "1:1"},
        ],
    })
    plugin = _static_plugin(plugin_module, tmp_path, config)
    fallback = plugin._image_chain("generate_image")

    def ids(chain):
        return [(item.provider_id, item.model or "@root") for item in chain]

    omitted = plugin._select_model_chain("generate_image", fallback, model="Shared model")
    explicit_false = plugin._select_model_chain(
        "generate_image", fallback, model="Shared model", strict=False,
    )
    explicit_none = plugin._select_model_chain(
        "generate_image", fallback, model="Shared model", strict=None,
    )
    explicit_true = plugin._select_model_chain(
        "generate_image", fallback, model="Shared model", strict=True,
    )
    assert ids(omitted) == ids(explicit_false), "不写 strict 必须与显式 false 完全一致"
    assert ids(explicit_none) == ids(explicit_false), "strict=None 必须落成 false"
    assert len(explicit_true) < len(omitted), "strict=True 只锁同名组，不得再挂原功能链"
    assert all(item.model for item in explicit_true), "strict=True 只允许点名组内的目标"
    assert "104" not in {item.model for item in explicit_true}, "同名组之外的链项不得混进只用结果"


def test_strict_true_without_target_is_rejected(plugin_module, tmp_path):  # noqa: F811
    """只用模式却没点名时必须拒绝，与文档「只有确认用户说只用才填 true」配套。"""
    plugin = _static_plugin(plugin_module, tmp_path)
    with pytest.raises(plugin_module.models_mod.ModelSelectionError):
        plugin._select_model_chain("generate_image", [], strict=True)


# ---------------------------------------------------------------- ENG-R1-002

def test_prompting_intro_matches_example_model():
    """正文点名的模型必须与四处示例代码里的 model 字面量一致。"""
    text = _read_doc(PROMPTING)
    assert "pinned to " + TICK + "gpt-image-2.5-sunburst" + TICK in text
    section = text[text.index("## Run a complete example", text.index("## Run a complete example") + 1):]
    code_models = re.findall(r'model\s*[:=]\s*"([A-Za-z0-9._-]+)"', section)
    assert code_models, "示例代码里应能找到 model 字面量"
    assert set(code_models) == {"gpt-image-2.5-sunburst"}, code_models
    assert len(code_models) == 4, "生成与编辑的 Python、Ruby 共四处 model 字面量"


def test_prompting_argparse_example_still_takes_model():
    """第一份 2.6 示例靠命令行传 model，不得被硬改成某个默认。"""
    text = _read_doc(PROMPTING)
    assert 'parser.add_argument("model"' in text
    assert "parser.parse_args().model" in text


# ---------------------------------------------------------------- R7 / R8

@pytest.mark.parametrize("key", [
    "video_enabled", "delivery_timeout_seconds", "video_send_timeout_seconds",
    "video_send_mode", "delivery_attempts", "task_lease_seconds",
    "task_max_attempts", "providers", "chains", "selfie_video_direct",
])
def test_readme_config_table_matches_schema_verbatim(key):
    """README 配置表声明「与配置页逐字相同」，这里逐字核对。"""
    assert _readme_row(key) == _schema_hint(key)


def test_readme_claims_verbatim_parity():
    """README 那句声明本身要在，否则上面的逐字核对失去依据。"""
    assert "以下提示与配置页逐字相同" in _read(README)
