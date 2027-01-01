"""模型预设、冻结参数与按功能选择目标；不负责账户请求和持久化。"""
from __future__ import annotations

import hashlib
import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable

from .chains import ChainItem, DEFAULT_CHAIN_KEY, FEATURES, parse_chain_item
from collections.abc import Iterable, Mapping
from .credential_guard import (
    LEGACY_JSON_FIELDS as _JSON_FIELDS, _key_name, _secret_name,
    collect_credentials, credential_values, make_credential_check,
)

MAX_PRESETS_PER_PROVIDER = 100
MAX_PARAMETER_BYTES = 256 * 1024
MAX_PLAN_BYTES = 8 * 1024 * 1024
# 「同名别名」的手排顺序：配置顶层键 alias_order，值是 {别名: [{provider, model}, …]}。
ALIAS_ORDER_KEY = "alias_order"
MAX_ALIAS_ORDER_NAMES = 200
MAX_ALIAS_ORDER_MEMBERS = 100
ALIAS_NAME_LIMIT = 80
# 注入系统提示的别名索引上限；超出时只列前一部分，并提示用列表工具查全部。
MAX_MODEL_INDEX_NAMES = 40
IMAGE_FEATURES = tuple(key for key in FEATURES if key != "generate_video")
VIDEO_MODES = ("text", "image", "keyframe", "reference")
# TAMS 模型 ID 的取值范围，与消费侧 core/providers/tensorart_tams.py 的 _model_id 对齐（uint64）
TAMS_MODEL_ID_MIN = 1
TAMS_MODEL_ID_MAX = (1 << 64) - 1
ASYNC_PARSING_KEYS = frozenset({
    "id_paths", "id_prefixes", "state_paths", "result_paths", "success_states", "failure_states",
})
TAMS_MODEL_KEYS = frozenset({
    "image", "seed", "video", "video_dialect", "video_model", "video_sizes",
    "video_frame_step", "video_preprocessor", "image_workflow", "video_workflow",
})
_COMPAT_PARAMETERS = (
    "extra_body", "output_format", "allowed_sizes", "ratio_default_sizes", "async_mode", "async_task",
)
PARAMETERS_BY_TEMPLATE = {
    "openai_images": _COMPAT_PARAMETERS,
    "openai_chat": _COMPAT_PARAMETERS + (
        "prompt_template", "generate_request_mode", "edit_request_mode",
        "enable_stream_generate", "enable_stream_edit",
    ),
    "openai_full_url_images": ("extra_body", "edit_model"),
    "gemini_native": ("extra_body",),
    "gitee_ai": ("extra_body",),
    "flow_tools": (),
    "agnes_video": ("extra_body", "mode", "seconds", "size", "aspect_ratio"),
    "flow2api_video": (),
    "tensorart_tams": ("tams", "mode", "seconds", "aspect_ratio"),
}
MODEL_PARAMETER_KEYS = frozenset(key for fields in PARAMETERS_BY_TEMPLATE.values() for key in fields)
_TEMPLATE_FEATURES = {
    "openai_images": IMAGE_FEATURES,
    "openai_chat": IMAGE_FEATURES,
    "openai_full_url_images": IMAGE_FEATURES,
    "gemini_native": IMAGE_FEATURES,
    "gitee_ai": IMAGE_FEATURES,
    "flow_tools": (),
    "agnes_video": ("generate_video",),
    "flow2api_video": ("generate_video",),
    "tensorart_tams": FEATURES,
}
_BOOL_FIELDS = frozenset({"enable_stream_generate", "enable_stream_edit"})
_PRESET_KEYS = frozenset({
    "id", "name", "enabled", "model", "default_size", "features", "video_modes", "parameters", "template_key",
})
_NETWORK_NAMES = frozenset({
    "baseurl", "serverurl", "proxy", "proxyurl", "fullgenerateurl", "fullediturl", "pollurl",
    "pollinterval", "pollretries", "requesttimeout", "timeout", "interval", "maxpollerrors",
    "maxretries", "maxconcurrent", "keycooldownseconds", "balanceappid", "balancelogintoken",
})
_BAD_OBJECT_KEYS = frozenset({"__proto__", "prototype", "constructor"})


class ModelSelectionError(ValueError):
    """无法按调用者指定的范围选择目标时，拒绝悄悄改变意图。"""


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _fold(value: Any) -> str:
    return str(value or "").strip().casefold()


def credential_check_for_config(
    config: dict, *, extra_values: Iterable[str] = (),
) -> Callable[[Any], None]:
    """从每个连接收集完整范围；接口标识按连接边界处理。"""
    owners = config.get("providers", []) if isinstance(config, dict) else []
    if not isinstance(owners, (list, tuple)) or any(not isinstance(owner, Mapping) for owner in owners):
        raise ValueError("连接配置无效，无法检查模型预设凭据")
    return make_credential_check(collect_credentials(owners, extra_values=extra_values))


def _scoped_credential_check(
    owner: Any, credential_check: Callable[[Any], None] | None,
) -> Callable[[Any], None]:
    """组合单连接兜底与调用者的完整范围，mock不会取消本地保护。"""
    local_check = make_credential_check(credential_values(owner))
    if credential_check is None:
        return local_check

    def check(value: Any) -> None:
        local_check(value)
        credential_check(value)

    return check


def _check_tree(value: Any, path: str = "parameters", depth: int = 0) -> None:
    if depth > 64:
        raise ValueError("模型参数嵌套过深")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("模型参数对象的键必须是文本")
            normalized = _key_name(key)
            if key in _BAD_OBJECT_KEYS or _secret_name(key) or normalized in _NETWORK_NAMES:
                raise ValueError(f"模型参数不能包含凭据或连接设置：{path}.{key}")
            if normalized in {"fieldname", "inputname"} and isinstance(item, str) and _secret_name(item):
                raise ValueError("模型工作流参数不能包含访问密钥绑定，请保留在连接旧默认配置中")
            _check_tree(item, f"{path}.{key}", depth + 1)
    elif isinstance(value, list):
        for item in value:
            _check_tree(item, path, depth + 1)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("模型参数不能包含非有限数值")
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise ValueError("模型参数必须是可保存的 JSON 数据")


def _parsing_options(value: Any, path: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{path} 必须是 JSON 对象")
    unknown = set(value) - ASYNC_PARSING_KEYS
    if unknown:
        raise ValueError(f"{path} 只能配置解析字段，轮询地址和预算由连接保留")
    for key, item in value.items():
        if not isinstance(item, (str, list)) or isinstance(item, list) and any(not isinstance(v, str) for v in item):
            raise ValueError(f"{path}.{key} 必须是文本或文本列表")


def normalize_parameters(
    parameters: Any, *, template_key: str, allow_incompatible: bool = False,
    credential_check: Callable[[Any], None] | None = None,
) -> dict:
    """只接受模型参数；调用者可注入完整配置范围的凭据检查。"""
    if parameters is None:
        parameters = {}
    if credential_check is not None:
        credential_check(parameters)
    if isinstance(parameters, str):
        try:
            parameters = json.loads(parameters or "{}")
        except (TypeError, ValueError) as exc:
            raise ValueError("模型参数必须是有效 JSON 对象") from exc
    if credential_check is not None:
        credential_check(parameters)
    if not isinstance(parameters, dict):
        raise ValueError("模型参数必须是 JSON 对象")
    _check_tree(parameters)
    allowed = MODEL_PARAMETER_KEYS if allow_incompatible else set(PARAMETERS_BY_TEMPLATE.get(template_key, ()))
    unknown = set(parameters) - set(allowed)
    if unknown:
        raise ValueError("此接口不支持的模型参数：" + "、".join(sorted(unknown)))
    result = deepcopy(parameters)
    for key, value in result.items():
        if key in _JSON_FIELDS:
            if not isinstance(value, dict):
                raise ValueError(f"模型参数 {key} 必须是 JSON 对象")
        elif key in _BOOL_FIELDS:
            if type(value) is not bool:
                raise ValueError(f"模型参数 {key} 必须是布尔值")
        elif key == "allowed_sizes":
            if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
                raise ValueError("allowed_sizes 必须是文本列表")
        elif not isinstance(value, str):
            raise ValueError(f"模型参数 {key} 必须是文本")
    if "ratio_default_sizes" in result and any(not isinstance(v, str) for v in result["ratio_default_sizes"].values()):
        raise ValueError("ratio_default_sizes 的画幅必须是文本")
    if result.get("async_mode", "auto") not in {"auto", "on", "off"}:
        raise ValueError("模型 async_mode 只能为 auto、on 或 off")
    if result.get("mode", "auto") not in {"auto", "text", "image", "keyframe", "reference"}:
        raise ValueError("模型 mode 只能为 auto、text、image、keyframe 或 reference")
    if "async_task" in result:
        _parsing_options(result["async_task"], "parameters.async_task")
    extra = result.get("extra_body", {})
    if "async_task" in extra:
        _parsing_options(extra["async_task"], "parameters.extra_body.async_task")
    if "tams" in result:
        unknown_tams = set(result["tams"]) - TAMS_MODEL_KEYS
        if unknown_tams:
            raise ValueError("模型 TAMS 参数不支持这些字段：" + "、".join(sorted(unknown_tams)))
    if len(_compact(result).encode("utf-8")) > MAX_PARAMETER_BYTES:
        raise ValueError("单个模型参数超过 256 KiB，请减少参数内容")
    if credential_check is not None:
        credential_check(result)
    return result


def _model_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("模型 ID 必须是文本或整数")
    return str(value).strip()


def _normalize_tams_model_id(value: str) -> str:
    """把 TAMS 模型 ID 收成消费侧能直接用的规范形式：1 到 2^64-1 的整数文本。

    消费侧 core/providers/tensorart_tams.py 用 _model_id 把值转成 uint64 并
    str(int) 规范化，因此这里同样拒绝 0、超过 2^64-1 以及带前导零的写法，
    否则保存时能过、真正请求时却对不上或直接报错。
    """
    text = value.strip()
    if not re.fullmatch(r"[0-9]+", text):
        raise ValueError("TAMS 模型 ID 必须是数字文本")
    number = int(text, 10)
    if number < TAMS_MODEL_ID_MIN or number > TAMS_MODEL_ID_MAX:
        raise ValueError("TAMS 模型 ID 必须是数字文本")
    return str(number)


def _json_model(preset: dict, feature: str) -> str:
    params = preset.get("parameters") or {}
    if preset.get("template_key") == "tensorart_tams":
        tams = params.get("tams") or {}
        section = tams.get("video" if feature == "generate_video" else "image") or {}
        if not isinstance(section, dict):
            return ""
        value = (tams.get("video_model") or section.get("sdModel")) if feature == "generate_video" else section.get("sdModel")
        return _model_text(value)
    return _model_text((params.get("extra_body") or {}).get("model"))


def model_for_feature(preset: dict, feature: str) -> str:
    if preset.get("template_key") == "openai_full_url_images" and feature in {"edit_image", "generate_selfie"}:
        editing = (preset.get("parameters") or {}).get("edit_model")
        if editing:
            return str(editing).strip()
    return str(preset.get("model") or "").strip() or _json_model(preset, feature)



def _strip_jsonc(text: str) -> str:
    """把 JSONC 文本收成 JSON：去掉 // 与 /* */ 注释和尾逗号。"""
    out: list[str] = []
    index, size = 0, len(text)
    in_string = False
    quote = ""
    while index < size:
        char = text[index]
        if in_string:
            out.append(char)
            if char == "\\" and index + 1 < size:
                out.append(text[index + 1])
                index += 2
                continue
            if char == quote:
                in_string = False
            index += 1
            continue
        if char in {"\"", "'"}:
            in_string = True
            quote = char
            out.append(char)
            index += 1
            continue
        if char == "/" and index + 1 < size and text[index + 1] == "/":
            while index < size and text[index] not in "\r\n":
                index += 1
            continue
        if char == "/" and index + 1 < size and text[index + 1] == "*":
            index += 2
            while index + 1 < size and not (text[index] == "*" and text[index + 1] == "/"):
                index += 1
            index = min(size, index + 2)
            continue
        out.append(char)
        index += 1
    cleaned = "".join(out)
    while True:
        updated = re.sub(r",(\s*[}\]])", r"\1", cleaned)
        if updated == cleaned:
            return cleaned
        cleaned = updated


MAX_MODELS_PER_PROVIDER = MAX_PRESETS_PER_PROVIDER

_ROW_KEYS = frozenset({"model", "name", "params", "lora_trigger_word"})
# 运行时内部行多出来的字段；保存回配置后再次读入时必须能还原成公开行字段。
_INTERNAL_ROW_KEYS = frozenset({
    "id", "enabled", "template_key", "default_size", "features", "video_modes", "parameters",
})


def _row_source(row: dict) -> dict:
    """内部行、公开行、老格式行统一收敛成 model/name/params 三键。

    只要行里出现这三个键或任一运行时内部键，就按三键投影；混进来的历史残留键直接丢掉，
    免得一行脏数据让整个连接的模型都读不出来。整行一个可识别的键都没有时返回空字典。
    """
    if not isinstance(row, dict):
        return {}
    if not (_ROW_KEYS.intersection(row) or _INTERNAL_ROW_KEYS.intersection(row)):
        return {}
    source: dict = {"model": row.get("model"), "name": row.get("name")}
    params = row.get("params")
    if isinstance(params, str) and params.strip():
        source["params"] = params
    elif isinstance(params, dict) and params:
        source["params"] = params
    if "lora_trigger_word" in row:
        source["lora_trigger_word"] = row.get("lora_trigger_word")
    return source


def public_row(row: dict) -> dict:
    """把运行时内部行还原成配置里、页面上看到的「模型 ID / 别名 / 行内参数」。"""
    if not isinstance(row, dict):
        return {}
    source = _row_source(row)
    result = {"model": str(source.get("model") or ""), "name": str(source.get("name") or "")}
    params = source.get("params")
    if isinstance(params, str) and params.strip():
        result["params"] = params
    if row.get("template_key") == "tensorart_tams":
        result["lora_trigger_word"] = str(source.get("lora_trigger_word") or "")
    return result


def public_rows(rows: Any) -> list[dict]:
    """按原顺序投影一批行，内部行与公开行都能吃。"""
    if not isinstance(rows, list):
        return []
    return [public_row(row) for row in rows if isinstance(row, dict)]


def _row_parameters(provider: dict, raw_params: Any, *, check: Callable[[Any], None]) -> dict:
    """把行内 JSONC 参数并到连接默认上；非 TAMS 接口不允许单行参数。"""
    template = str(provider.get("template_key") or "")
    if raw_params in (None, ""):
        parsed: dict = {}
    elif isinstance(raw_params, dict):
        parsed = deepcopy(raw_params)
    elif isinstance(raw_params, str):
        try:
            parsed = json.loads(_strip_jsonc(raw_params) or "{}")
        except (TypeError, ValueError) as exc:
            raise ValueError("行内参数不是有效的 JSON（支持 // 注释和末尾多余逗号）") from exc
    else:
        raise ValueError("行内参数必须是 JSON 文本")
    if not isinstance(parsed, dict):
        raise ValueError("行内参数必须是 JSON 对象")
    if template != "tensorart_tams":
        if parsed:
            raise ValueError("只有 TAMS 连接可以给单个模型写参数；其它接口的参数统一填在连接上")
        return {}
    base = provider.get("tams")
    merged = deepcopy(base) if isinstance(base, dict) else {}
    merged.update(parsed)
    check(merged)
    return normalize_parameters({"tams": merged}, template_key=template, credential_check=check)


def _row_id(provider_id: str, model: str) -> str:
    return "model_" + hashlib.sha256((provider_id + "\0" + model).encode("utf-8")).hexdigest()[:16]


def normalize_models(
    provider: dict, *, credential_check: Callable[[Any], None] | None = None,
) -> list[dict]:
    """把连接里的「模型 ID + 别名」行规范成内部行，不再有预设与默认指针。"""
    raw = provider.get("models", [])
    if raw is None:
        raw = []
    if not isinstance(raw, list) or len(raw) > MAX_MODELS_PER_PROVIDER:
        raise ValueError("每个连接的 models 必须是最多100项的列表")
    template = str(provider.get("template_key") or "")
    provider_id = str(provider.get("id") or "")
    check = _scoped_credential_check(provider, credential_check)
    default_size = str(provider.get("default_size") or "").strip()
    features = list(_TEMPLATE_FEATURES.get(template, ()))
    if template == "tensorart_tams":
        modes = list(VIDEO_MODES)
    elif template == "flow2api_video":
        modes = ["text", "image", "keyframe", "reference"]
    else:
        modes = ["text"] if "generate_video" in features else []
    result: list[dict] = []
    seen_models: set[str] = set()
    seen_names: set[str] = set()
    seen_ids: set[str] = set()
    for value in raw:
        if not isinstance(value, dict):
            raise ValueError("模型条目需要填写模型 ID 和别名，不能只写一段文本")
        # 保存过的内部行（带 id/features/参数结果）也按三键重新读，二次规范化不会报错；
        # 混进来的历史残留键直接丢掉，不让一行脏数据把整个连接卡死。
        source = _row_source(value)
        if not source:
            # 完全没填的空行直接忽略：允许先保存服务商、模型以后再加。
            if not value or not any(str(item or "").strip() for item in value.values()):
                continue
            extra = "、".join(str(key) for key in value) or "空对象"
            raise ValueError(
                "模型条目只能写 model（模型 ID）、name（别名）和 params（行内参数），"
                f"这一条里找不到模型 ID：{extra}"
            )
        check(source)
        model = _model_text(source.get("model"))
        if not model:
            # 只填了别名或参数、模型 ID 还空着的行也当作没填完，保存时忽略。
            if not str(source.get("name") or "").strip() and not str(source.get("params") or "").strip() and not str(source.get("lora_trigger_word") or "").strip():
                continue
            raise ValueError("模型 ID 不能为空、最多256字，且不能含控制字符")
        if len(model) > 256 or any(ord(c) < 32 for c in model):
            raise ValueError("模型 ID 不能为空、最多256字，且不能含控制字符")
        raw_name = source.get("name", "")
        if raw_name is None:
            raw_name = ""
        if not isinstance(raw_name, str):
            raise ValueError("模型别名必须是文本")
        name = raw_name.strip()
        check(name)
        if len(name) > 80 or any(ord(c) < 32 for c in name):
            raise ValueError("模型别名最多 80 字，也不能含控制字符")
        if template == "tensorart_tams":
            model = _normalize_tams_model_id(model)
        if model in seen_models:
            raise ValueError(f"同一连接里模型 ID 重复：{model}")
        resolved_name = name or model
        if _fold(resolved_name) in seen_names:
            raise ValueError(f"同一连接里别名重复：{resolved_name}")
        row_id = _row_id(provider_id, model)
        if row_id in seen_ids:
            raise ValueError("同一连接里模型行重复")
        seen_models.add(model)
        seen_names.add(_fold(resolved_name))
        seen_ids.add(row_id)
        raw_params = source.get("params")
        parameters = _row_parameters(provider, raw_params, check=check)
        raw_trigger = source.get("lora_trigger_word", "")
        if raw_trigger is None:
            raw_trigger = ""
        if not isinstance(raw_trigger, str):
            raise ValueError("LoRA 触发词必须是文字")
        lora_trigger_word = raw_trigger.strip()
        check(lora_trigger_word)
        if len(lora_trigger_word) > 500 or any(ord(char) < 32 for char in lora_trigger_word):
            raise ValueError("LoRA 触发词最多 500 字，且不能含控制字符")
        if template != "tensorart_tams" and lora_trigger_word:
            raise ValueError("LoRA 触发词只适用于 TAMS 模型行")
        if template != "tensorart_tams":
            lora_trigger_word = ""
        params_text = (
            raw_params if isinstance(raw_params, str)
            else json.dumps(raw_params, ensure_ascii=False) if isinstance(raw_params, dict) and raw_params else ""
        )
        row = {
            "id": row_id, "name": resolved_name, "enabled": True, "template_key": template,
            "model": model, "default_size": default_size, "features": features, "video_modes": modes,
            "parameters": parameters, "params": params_text,
        }
        if template == "tensorart_tams":
            row["lora_trigger_word"] = lora_trigger_word
        check(row)
        result.append(row)
    return result


def find_model(rows: list[dict], reference: str) -> dict | None:
    """按稳定 ID、模型 ID 或别名找行；别名优先于模型 ID 的大小写折叠匹配。"""
    text = str(reference or "").strip()
    if not text:
        return None
    exact = next((row for row in rows if row["id"] == text or row["model"] == text), None)
    if exact is not None:
        return exact
    folded = _fold(text)
    by_name = next((row for row in rows if _fold(row["name"]) == folded), None)
    if by_name is not None:
        return by_name
    matches = [row for row in rows if _fold(row["model"]) == folded]
    return matches[0] if len(matches) == 1 else None


def normalize_provider_model_fields(
    provider: dict, *, credential_check: Callable[[Any], None] | None = None,
) -> dict:
    """校验模型行；其它字段原样保留，插件不读也不清理。"""
    result = dict(provider)
    result["models"] = normalize_models(provider, credential_check=credential_check)
    return result



@dataclass(frozen=True)
class ModelOptionsSnapshot:
    """单个任务目标的不可变模型默认值，不保存连接凭据。"""
    payload_json: str

    def as_dict(self) -> dict:
        return json.loads(self.payload_json)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.payload_json.encode("utf-8")).hexdigest()


def snapshot_for_preset(
    provider: dict, preset: dict, feature: str, *,
    credential_check: Callable[[Any], None] | None = None,
) -> ModelOptionsSnapshot:
    """投影完成后再冻结模型默认值，不保存或捕获账户状态。"""
    check = _scoped_credential_check(provider, credential_check)
    check(preset)
    parameters = normalize_parameters(
        preset["parameters"], template_key=str(provider.get("template_key") or ""),
        credential_check=check,
    )
    model_view = dict(preset, parameters=parameters)
    envelope = {
        "preset_id": preset["id"], "name": preset["name"], "template_key": str(provider.get("template_key") or ""),
        "model": model_for_feature(model_view, feature), "default_size": preset["default_size"],
        "features": list(preset["features"]), "video_modes": list(preset["video_modes"]),
        "parameters": parameters,
    }
    if envelope["template_key"] == "tensorart_tams":
        envelope["lora_trigger_word"] = str(preset.get("lora_trigger_word") or "").strip()
    # 与 validate_model_options 的「有界文本」规则对齐：控制字符快照不可重放，这里直接拒绝
    if not isinstance(envelope["model"], str) or any(ord(c) < 32 for c in envelope["model"]):
        raise ValueError("模型任务快照模型ID无效")
    if not isinstance(envelope["default_size"], str) or any(ord(c) < 32 for c in envelope["default_size"]):
        raise ValueError("模型任务快照画幅无效")
    check(tuple(value.strip() for value in (envelope["name"], envelope["model"], envelope["default_size"]) if isinstance(value, str)))
    check(envelope)
    return ModelOptionsSnapshot(_compact(envelope))


def validate_model_options(
    value: Any, owner: Any, *, feature: str = "", template_key: str = "",
    credential_check: Callable[[Any], None] | None = None,
) -> dict:
    """校验冻结外壳，不读取可变默认；允许注入完整凭据范围。"""
    required = {"preset_id", "name", "template_key", "model", "default_size", "features", "video_modes", "parameters"}
    allowed = required | {"lora_trigger_word"}
    if not isinstance(value, dict) or set(value) not in (required, allowed):
        raise ValueError("模型任务快照字段不完整")
    check = _scoped_credential_check(owner, credential_check)
    check(value)
    preset_id, name, model, size, template = (value[key] for key in ("preset_id", "name", "model", "default_size", "template_key"))
    if not isinstance(preset_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", preset_id):
        raise ValueError("模型任务快照ID无效")
    if not isinstance(name, str) or not name.strip() or len(name) > 80 or any(ord(c) < 32 for c in name):
        raise ValueError("模型任务快照名称无效")
    if not isinstance(model, str) or len(model) > 256 or any(ord(c) < 32 for c in model):
        raise ValueError("模型任务快照模型ID无效")
    if not isinstance(size, str) or len(size) > 80 or any(ord(c) < 32 for c in size):
        raise ValueError("模型任务快照画幅无效")
    check((name.strip(), model.strip(), size.strip()))
    if not isinstance(template, str) or template not in PARAMETERS_BY_TEMPLATE or template_key and template != template_key:
        raise ValueError("模型任务快照接口无效")
    if "lora_trigger_word" in value:
        trigger = value["lora_trigger_word"]
        if template != "tensorart_tams" or not isinstance(trigger, str) or len(trigger) > 500 or any(ord(char) < 32 for char in trigger):
            raise ValueError("模型任务快照 LoRA 触发词无效")
    features, modes, parameters = value["features"], value["video_modes"], value["parameters"]
    if not isinstance(features, list) or not features or len(features) > len(FEATURES) or any(not isinstance(f, str) or f not in FEATURES for f in features):
        raise ValueError("模型任务快照功能列表无效")
    if len(set(features)) != len(features) or set(features) - set(_TEMPLATE_FEATURES.get(template, ())):
        raise ValueError("模型任务快照声明了接口不支持的功能")
    if feature and feature not in features:
        raise ValueError("模型任务快照不支持本次功能")
    if not isinstance(modes, list) or len(modes) > len(VIDEO_MODES) or any(not isinstance(m, str) or m not in VIDEO_MODES for m in modes) or len(set(modes)) != len(modes):
        raise ValueError("模型任务快照视频模式无效")
    if not isinstance(parameters, dict):
        raise ValueError("模型任务快照参数必须是JSON对象")
    normalized = normalize_parameters(parameters, template_key=template, credential_check=check)
    selected = model.strip()
    if template == "tensorart_tams" and selected:
        # 与消费侧 _model_id 的 uint64 契约一致：0、2^64 及带前导零的写法直接拒绝
        _normalize_tams_model_id(selected)
    if not selected and template in {"openai_images", "openai_chat"}:
        raise ValueError("模型任务快照缺少模型ID")
    if not selected and template == "tensorart_tams":
        tams = normalized.get("tams") or {}
        workflow = tams.get("video_workflow" if feature == "generate_video" else "image_workflow") if feature else tams.get("image_workflow") or tams.get("video_workflow")
        if not workflow:
            raise ValueError("模型任务快照缺少模型ID或工作流")
    snapshot = deepcopy(value)
    snapshot["parameters"] = normalized
    model_view = {"model": model, "template_key": template, "parameters": normalized}
    for declared_feature in features:
        check((model_for_feature(model_view, declared_feature), _json_model(model_view, declared_feature)))
    check(snapshot)
    if len(_compact(snapshot).encode("utf-8")) > MAX_PARAMETER_BYTES + 2048:
        raise ValueError("模型任务快照过大")
    return snapshot

@dataclass(frozen=True)
class ModelRequestSelection:
    """本轮有效目标；原话明确只用时，不允许工具漏参放宽范围。"""
    provider: str
    model: str
    strict: bool | None
    user_locked: bool = False

    def check_frozen_plan(self, plan: list[dict] | None) -> None:
        """旧快照只可原样复用，不能把越界目标重新标成严格锁定。"""
        if not self.user_locked or plan is None:
            return
        if not isinstance(plan, list) or not plan:
            raise ModelSelectionError("上次模型目标快照不存在，无法确认本轮只用范围")
        for item in plan:
            if not isinstance(item, dict):
                raise ModelSelectionError("上次模型目标快照格式不对")
            owner = str(item.get("provider") or "")
            options = item.get("model_options")
            if not isinstance(options, dict):
                raise ModelSelectionError("上次任务的模型目标快照不完整，无法确认本轮只用范围，请重新生成")
            if self.provider and owner != self.provider:
                raise ModelSelectionError("上次模型快照超出本轮只用范围，本次不会继续生成")
            if self.model:
                name = str(options.get("name") or "")
                selected_model = str(options.get("model") or "")
                folded = _fold(self.model)
                matches = folded == _fold(name) or folded == _fold(selected_model)
                if not matches:
                    raise ModelSelectionError("上次模型快照超出本轮只用范围，本次不会继续生成")


_ONLY_REQUEST_RE = re.compile(r"(?:只|仅)(?:使用|用)|(?<![A-Za-z])only[ ]+use[ ]+", re.IGNORECASE)
_REQUEST_QUOTES_RE = re.compile(
    r'''(?:"[^"]*"|(?<![A-Za-z0-9_])'[^']*'(?![A-Za-z0-9_])|“[^”]*”|‘[^’]*’|「[^」]*」)'''
    + "|" + chr(96) + "[^" + chr(96) + "]*" + chr(96)
)
_REQUEST_NEGATED_RE = re.compile(r"(?:不要|不用|不必|不能|无需|不需要|不是|(?:^|请|先|暂时|千万|一定|麻烦|都|[ ,，;；])别|do not|don't|(?<![A-Za-z])not)$", re.IGNORECASE)
_REQUEST_NON_MODEL_CONTEXT_RE = re.compile(r"(?:颜色|配色|背景色|风格|画法|笔触|字体|材质|灯光|构图|尺寸|比例|提示词|文本|文字)(?:方面|上|中|里)?$")
_REQUEST_NAME_QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’", "「": "」", chr(96): chr(96)}
_REQUEST_VERBS = ("画", "绘", "生成", "编辑", "修改", "出图", "做", "来", "帮", "给", "把", "将", "重试", "模型", "预设", "连接")


def _take_request_reference(text: str, reference: str) -> tuple[str, bool] | None:
    """字面匹配配置名称；保留大小写精确度，不把前缀当完整名称。"""
    value = text.lstrip()
    closer = _REQUEST_NAME_QUOTES.get(value[:1])
    if closer:
        value = value[1:]
    folded, wanted = "", _fold(reference)
    if not wanted:
        return None
    consumed = 0
    for index, character in enumerate(value, 1):
        folded += character.casefold()
        consumed = index
        if len(folded) >= len(wanted):
            break
    if folded != wanted:
        return None
    tail = value[consumed:]
    exact = value[:consumed] == reference
    if closer:
        if not tail.startswith(closer):
            return None
        tail = tail[len(closer):]
    return tail, exact


def _request_name_boundary(tail: str) -> bool:
    return not tail or tail[0].isspace() or tail[0] in ",，。.!！?？;；:：、)]}）】" or tail.startswith(_REQUEST_VERBS)



def _request_reference_candidates(rows_by_provider: dict[str, list[dict]]) -> list[tuple[str, str]]:
    """可被原话点名的名称：别名优先，其次模型 ID；按长度倒序做最长匹配。"""
    names: dict[str, str] = {}
    for rows in rows_by_provider.values():
        for row in rows:
            for value in (row.get("name"), row.get("model")):
                text = str(value or "").strip()
                if text:
                    names.setdefault(_fold(text), text)
    return sorted(names.items(), key=lambda pair: -len(pair[0]))


def _reference_after(text: str, start: int, candidates: list[tuple[str, str]]) -> str:
    """从指定位置往后找第一个完整的已配置名称；边界不对或只是前缀时返回空串。"""
    window = text[start:start + 80]
    stripped = window.lstrip()
    offset = len(window) - len(stripped)
    closer = ""
    first = stripped[:1]
    if first in _REQUEST_NAME_QUOTES:
        closer = _REQUEST_NAME_QUOTES[first]
        stripped = stripped[1:]
        offset += 1
    folded = stripped.casefold()
    for key, value in candidates:
        if not folded.startswith(key):
            continue
        tail = stripped[len(key):]
        if closer:
            if not tail.startswith(closer):
                continue
            tail = tail[len(closer):]
        if _request_name_boundary(tail):
            return value
    return ""


_REQUEST_PREFIX_VERBS = tuple(_REQUEST_VERBS) + ("用", "使用", "选", "指定", "走")


def _plain_reference_at(text: str, index: int) -> bool:
    """名称前面必须像“动词/介词/空白/标点”，避免把词语中间的字当成点名。"""
    prefix = text[:index].rstrip()
    if not prefix:
        return True
    if prefix[-1] in "，。！？；：、,.!?;:()（）【】[]{}“”\"'「」‘’" or prefix[-1].isspace():
        return True
    return prefix.endswith(_REQUEST_PREFIX_VERBS) or prefix[-1] in "和与跟及或还是的"


_CONTINUATION_RE = re.compile(
    r"(?:上一张|上一幅|上一次|上次那张|上次的图|上次那个|刚才那张|刚才的图|刚才那个|"
    r"还是这(?:个|张)|还是刚才|同一个|同一款|照旧|老样子|继续|接着|重试|重画|"
    r"再来一张|再画一张|再生成一张|再出一次)"
)


def _has_continuation(text: str) -> bool:
    """用户明确要接着上一张或重试时，才允许沿用工具传的模型。"""
    return bool(_CONTINUATION_RE.search(str(text or "")))


def _named_in_text(text: str, names: Iterable[str]) -> bool:
    """名称是否在本轮原话里被非否定地点到；用于挡住模型自己顺手挑一个。"""
    body = str(text or "")
    folded = body.casefold()
    for name in names:
        key = _fold(name)
        if not key:
            continue
        start = 0
        while True:
            index = folded.find(key, start)
            if index < 0:
                break
            start = index + len(key)
            if not _plain_reference_at(body, index):
                continue
            tail = body[index + len(key):]
            if not _request_name_boundary(tail) and (not tail or tail[0] not in "”’」的"):
                continue
            prefix = folded[:index].rstrip("「『“‘\"'")
            if re.search(r"(?:不要|不用|不必|无需|不需要|别)(?:使用|用)?$", prefix):
                continue
            return True
    return False


def _provider_named_in_text(config: dict, provider_id: str, text: str) -> bool:
    """连接 ID 或页面显示名在本轮原话里被点到时，才允许保留 provider。"""
    wanted = str(provider_id or "").strip()
    if not wanted:
        return False
    names = [wanted]
    providers = (config or {}).get("providers") if isinstance(config, dict) else None
    for provider in providers if isinstance(providers, list) else []:
        if isinstance(provider, dict) and str(provider.get("id") or "") == wanted:
            display = str(provider.get("name") or "").strip()
            if display:
                names.append(display)
            break
    return _named_in_text(text, names)


def resolve_request_selection(
    config: dict, text: str, *, provider: str = "", model: str = "", strict: bool | None = None,
    allow_unnamed_model: bool = False,
) -> ModelRequestSelection:
    """把本轮原话里的点名冻结成有效参数；没点名时默认不沿用工具自己挑的模型。"""
    if strict is not None and type(strict) is not bool:
        raise ModelSelectionError("strict 必须是布尔值")
    requested_provider = str(provider or "").strip()
    requested_model = str(model or "").strip()
    _, rows_by_provider, _errors = _provider_data(config)
    candidates = _request_reference_candidates(rows_by_provider)
    body = str(text or "")
    if not allow_unnamed_model:
        # provider 可以在 strict 判断前清掉：用户说「只用安卓」时，工具顺手带的
        # 连接不能反过来把候选缩小到一个不存在的组合。
        continuation = _has_continuation(body)
        if requested_provider and not continuation and not _provider_named_in_text(config, requested_provider, body):
            requested_provider = ""
    locked: list[str] = []
    for match in _ONLY_REQUEST_RE.finditer(body):
        prefix = body[:match.start()].rstrip()
        if prefix and _REQUEST_NEGATED_RE.search(prefix):
            continue
        found = _reference_after(body, match.end(), candidates)
        if found:
            locked.append(found)
    distinct_locked: list[str] = []
    for value in locked:
        if _fold(value) not in {_fold(seen) for seen in distinct_locked}:
            distinct_locked.append(value)
    if len(distinct_locked) > 1:
        raise ModelSelectionError("原话里说了多个不同的模型，请一次只说一个")
    if distinct_locked:
        target = distinct_locked[0]
        matches: list[tuple[str, dict]] = [
            (provider_id, row)
            for provider_id, rows in rows_by_provider.items()
            for row in rows
            if _fold(row.get("name")) == _fold(target) or _fold(row.get("model")) == _fold(target)
        ]
        if requested_provider:
            matches = [pair for pair in matches if pair[0] == requested_provider]
            if not matches:
                raise ModelSelectionError("原话点名的模型不在这个连接里，请换一个连接或改说法")
        if requested_model and not any(
            _fold(row.get("name")) == _fold(requested_model) or _fold(row.get("model")) == _fold(requested_model)
            for _pid, row in matches
        ):
            raise ModelSelectionError("工具传的模型和原话里的「只用」不一致，本次不会生成")
        return ModelRequestSelection(requested_provider, target, True, True)
    if not allow_unnamed_model and requested_model and not _has_continuation(body):
        # strict 冲突检查必须先看到工具原值；到这里才清掉“没点名却顺手带的模型”。
        if not _named_in_text(body, (requested_model,)):
            requested_model = ""
    if requested_model:
        return ModelRequestSelection(requested_provider, requested_model, strict, False)
    plain: list[str] = []
    for key, value in candidates:
        start = 0
        while True:
            index = _fold(body).find(key, start)
            if index < 0:
                break
            start = index + len(key)
            if not _plain_reference_at(body, index):
                continue
            prefix = _fold(body[:index])
            if re.search(r"(?:不要|不用|不必|无需|不需要|别)(?:使用|用)?$", prefix):
                continue
            if _REQUEST_NON_MODEL_CONTEXT_RE.search(prefix):
                continue
            candidate = value
            if _request_name_boundary(body[index + len(candidate):]) is False:
                continue
            if _fold(candidate) not in {_fold(seen) for seen in plain}:
                plain.append(candidate)
    if len(plain) == 1:
        return ModelRequestSelection(requested_provider, plain[0], strict if strict is not None else False, False)
    return ModelRequestSelection(requested_provider, "", strict, False)


def target_key(item: ChainItem) -> tuple[str, str]:
    return item.provider_id, item.model


def _chain_feature(feature: str) -> str:
    return "generate_image" if feature == "generate_image_batch" else feature


def _raw_chain(config: dict, feature: str) -> list[ChainItem]:
    chains = config.get("chains") or {}
    key = _chain_feature(feature)
    raw = chains.get(key, chains.get(DEFAULT_CHAIN_KEY))
    values = raw if isinstance(raw, (list, tuple)) else [] if raw is None or raw is False else [raw]
    result: list[ChainItem] = []
    for value in values:
        try:
            result.append(parse_chain_item(value))
        except ValueError:
            continue
    return result


def _provider_data(
    config: dict, *, credential_check: Callable[[Any], None] | None = None,
) -> tuple[list[dict], dict[str, list[dict]], dict[str, str]]:
    """只投影模型行；完整配置扫描失败时不返回任何模型行。"""
    providers = [p for p in (config.get("providers") or []) if isinstance(p, dict) and str(p.get("id") or "").strip()]
    rows: dict[str, list[dict]] = {}
    errors: dict[str, str] = {}
    try:
        check = credential_check if credential_check is not None else credential_check_for_config(config)
    except ValueError:
        for provider in providers:
            rows[str(provider["id"])] = []
            errors[str(provider["id"])] = "连接配置无法安全读取模型行，请先修正参数"
        return providers, rows, errors
    for provider in providers:
        provider_id = str(provider["id"])
        try:
            rows[provider_id] = normalize_models(provider, credential_check=check)
        except ValueError as exc:
            rows[provider_id] = []
            errors[provider_id] = str(exc)
    return providers, rows, errors


def models_for_display(config: dict) -> dict[str, list[dict]]:
    """只返回公开的模型行（模型 ID / 别名 / 行内参数），不含运行字段与连接凭据。

    规范化失败的连接也尽量把已存的行投影出来（best-effort），页面能显示、能改、能保存，
    存一次就自愈；真正不能用时由 model_catalog 与选链去报错，不在这里静默返空。
    """
    providers = (config or {}).get("providers")
    if not isinstance(providers, list):
        return {}
    result: dict[str, list[dict]] = {}
    for provider in providers:
        if not isinstance(provider, dict):
            continue
        provider_id = str(provider.get("id") or "")
        if not provider_id:
            continue
        try:
            rows = normalize_models(provider)
        except ValueError:
            # 出问题时也要让用户看见已存的行，否则页面上没法修。
            rows = []
            stored = provider.get("models")
            for value in stored if isinstance(stored, list) else []:
                source = _row_source(value)
                if source.get("model"):
                    row = {"model": source.get("model"), "name": source.get("name") or ""}
                    if provider.get("template_key") == "tensorart_tams":
                        row["lora_trigger_word"] = str(source.get("lora_trigger_word") or "")
                    rows.append(row)
        result[provider_id] = public_rows(rows)
    return result


def _provider_id(providers: list[dict], requested: str) -> str:
    ids = [str(p["id"]) for p in providers]
    if requested in ids:
        return requested
    matches = [p for p in ids if p.casefold() == requested.casefold()]
    if len(matches) == 1:
        return matches[0]
    raise ModelSelectionError("点名连接不存在或大小写有歧义，请使用配置中的准确连接 ID")


def normalize_alias_order(raw: Any, providers: list[dict] | None = None) -> dict[str, list[dict[str, str]]]:
    """把「同名别名」的手排顺序收拾成 {别名: [{provider, model}, …]}。

    给了 ``providers`` 时只保留真实存在的模型行；格式不对、重复或越界的条目直接跳过，
    坏数据不拦加载也不拦保存，最多就是不生效。
    """
    if not isinstance(raw, dict):
        return {}
    known: set[tuple[str, str]] | None = None
    if providers is not None:
        known = set()
        for provider in providers:
            if not isinstance(provider, dict):
                continue
            provider_id = str(provider.get("id") or "").strip()
            if not provider_id:
                continue
            for row in provider.get("models") or []:
                model = str(row.get("model") or "").strip() if isinstance(row, dict) else ""
                if model:
                    known.add((provider_id, model))
    result: dict[str, list[dict[str, str]]] = {}
    for name, pairs in raw.items():
        if len(result) >= MAX_ALIAS_ORDER_NAMES:
            break
        alias = str(name or "").strip()[:ALIAS_NAME_LIMIT]
        if not alias or not isinstance(pairs, (list, tuple)):
            continue
        members: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for pair in pairs:
            if len(members) >= MAX_ALIAS_ORDER_MEMBERS:
                break
            if not isinstance(pair, dict):
                continue
            provider_id = str(pair.get("provider") or "").strip()
            model = str(pair.get("model") or "").strip()
            identity = (provider_id, model)
            if not provider_id or not model or identity in seen:
                continue
            if known is not None and identity not in known:
                continue
            seen.add(identity)
            members.append({"provider": provider_id, "model": model})
        if members:
            result[alias] = members
    return result


def _alias_order_map(config: dict) -> dict[str, dict[tuple[str, str], int]]:
    """别名（忽略大小写）→ {(连接, 模型): 序号}；点名时先按手排顺序，其次才看链路。"""
    order = normalize_alias_order((config or {}).get(ALIAS_ORDER_KEY))
    return {
        _fold(alias): {(member["provider"], member["model"]): index for index, member in enumerate(members)}
        for alias, members in order.items()
    }


def resolve_model_chain(
    config: dict, feature: str, *, available: set[str] | None = None,
    is_usable: Callable[[ChainItem], bool] | None = None, provider: str = "", model: str = "",
    strict: bool = False, video_mode: str = "", include_fallback: bool = True,
) -> list[ChainItem]:
    """按功能链顺序算候选：未点名只看链，点名优先，只用只锁同名。"""
    if feature not in FEATURES:
        raise ModelSelectionError("不支持的模型功能")
    if type(strict) is not bool:
        raise ModelSelectionError("strict 必须是布尔值")
    requested_provider = str(provider or "").strip()
    requested_model = str(model or "").strip()
    if strict and not (requested_provider or requested_model):
        raise ModelSelectionError("只用模式必须明确连接或模型")
    try:
        credential_check = credential_check_for_config(config)
    except ValueError:
        credential_check = None
    providers, rows_by_provider, errors = _provider_data(config, credential_check=credential_check)
    by_id = {str(p["id"]): p for p in providers}
    available = set(by_id) if available is None else available
    raw = _raw_chain(config, feature)
    provider_order = {str(p["id"]): index for index, p in enumerate(providers)}
    chain_rank: dict[tuple[str, str], int] = {}
    for index, item in enumerate(raw):
        chain_rank.setdefault((item.provider_id, item.model), index)
    provider_chain_rank: dict[str, int] = {}
    for index, item in enumerate(raw):
        provider_chain_rank.setdefault(item.provider_id, index)
    alias_order = _alias_order_map(config)

    def rank(provider_id: str) -> tuple[int, int]:
        return ((0, provider_chain_rank[provider_id]) if provider_id in provider_chain_rank else (1, provider_order.get(provider_id, 100000)))

    def materialize(provider_id: str, row: dict, output: str = "") -> ChainItem | None:
        if provider_id not in available or provider_id not in by_id:
            return None
        if row["template_key"] != str(by_id[provider_id].get("template_key") or "") or feature not in row["features"]:
            return None
        if feature == "generate_video" and (not row["video_modes"] or video_mode in VIDEO_MODES and video_mode not in row["video_modes"]):
            return None
        snapshot = snapshot_for_preset(by_id[provider_id], row, feature, credential_check=credential_check)
        item = ChainItem(provider_id, output, row["model"], snapshot.payload_json)
        return item if is_usable is None or is_usable(item) else None

    def chain_rows() -> list[tuple[str, dict, str]]:
        """按链路顺序返回（连接、行、输出覆盖）；链路里重复的同一行只算一次。

        链路留空就是默认链路：按服务商列表顺序把所有可用模型依次排上。
        """
        rows: list[tuple[str, dict, str]] = []
        seen: set[tuple[str, str]] = set()
        entries = raw
        if not entries:
            entries = [
                ChainItem(provider_id, "", row["model"])
                for provider_id, provider_rows in rows_by_provider.items()
                for row in provider_rows
            ]
        for entry in entries:
            if entry.provider_id not in by_id:
                continue
            row = find_model(rows_by_provider.get(entry.provider_id, []), entry.model)
            if row is None:
                continue
            identity = (entry.provider_id, row["model"])
            if identity in seen:
                continue
            seen.add(identity)
            rows.append((entry.provider_id, row, entry.output))
        return rows

    def group(reference: str, preferred: str = "", only_preferred: bool = False) -> list[ChainItem]:
        folded = _fold(reference)
        members = [
            (provider_id, row)
            for provider_id, rows in rows_by_provider.items()
            for row in rows
            if _fold(row["name"]) == folded or row["model"] == reference or _fold(row["model"]) == folded
        ]

        def member_key(pair: tuple[str, dict]) -> tuple[int, int, int]:
            # 首选连接永远第一；其余先看「同名别名」卡里的手排顺序，再按链路，最后按连接顺序。
            provider_id, row = pair
            if preferred and provider_id == preferred:
                return (0, 0, 0)
            manual = alias_order.get(_fold(row["name"])) or {}
            index = manual.get((provider_id, row["model"]))
            if index is not None:
                return (1, index, 0)
            return (2, chain_rank.get((provider_id, row["model"]), 1 << 20), rank(provider_id)[1])

        members.sort(key=member_key)
        result: list[ChainItem] = []
        for provider_id, row in members:
            if only_preferred and provider_id != preferred:
                continue
            item = materialize(provider_id, row)
            if item is not None:
                result.append(item)
        return result

    if requested_provider:
        requested_provider = _provider_id(providers, requested_provider)
    if requested_provider and requested_provider in errors:
        raise ModelSelectionError("点名连接的模型行配置有误，请先修正设置")
    primary: list[ChainItem] = []
    if requested_model:
        primary = group(requested_model, requested_provider, only_preferred=bool(requested_provider) and strict)
    elif requested_provider:
        listed: list[dict] = []
        seen_models: set[str] = set()
        for provider_id, row, _output in chain_rows():
            if provider_id == requested_provider and row["model"] not in seen_models:
                seen_models.add(row["model"])
                listed.append(row)
        for row in rows_by_provider.get(requested_provider, []):
            if row["model"] not in seen_models:
                seen_models.add(row["model"])
                listed.append(row)
        for row in listed:
            item = materialize(requested_provider, row)
            if item is not None:
                primary.append(item)
    if (requested_provider or requested_model) and not primary:
        target = " / ".join(part for part in (requested_provider, requested_model) if part)
        raise ModelSelectionError(
            f"点名目标「{target}」不可用：可能已停用、缺少可用连接，或这个模型不支持本次功能/视频模式")
    fallback: list[ChainItem] = []
    if include_fallback and not strict:
        for provider_id, row, output in chain_rows():
            item = materialize(provider_id, row, output)
            if item is not None:
                fallback.append(item)
    result: list[ChainItem] = []
    seen: set[tuple[str, str]] = set()
    for item in primary + fallback:
        identity = target_key(item)
        if identity not in seen:
            seen.add(identity)
            result.append(item)
    if sum(len(item.model_options_json.encode("utf-8")) for item in result) > MAX_PLAN_BYTES:
        raise ModelSelectionError("本次模型 fallback 快照超过8 MiB，请减少链项或模型参数")
    return result


def model_catalog(config: dict, *, available: set[str] | None = None) -> dict:
    """返回有界公开目录；排序由功能链和连接顺序决定。"""
    try:
        check = credential_check_for_config(config)
    except ValueError:
        return {"targets": [], "groups": {feature: [] for feature in FEATURES}, "errors": {"configuration": "连接配置无法安全读取模型目录，请先修正参数"}}
    providers, rows_by_provider, errors = _provider_data(config, credential_check=check)
    by_id = {str(p["id"]): p for p in providers}
    if available is None:
        available = {str(p["id"]) for p in providers if any(str(k or "").strip() for k in p.get("api_keys", []))}
    targets: list[dict] = []
    for provider_id, provider in by_id.items():
        for row in rows_by_provider.get(provider_id, []):
            targets.append({
                "provider": provider_id, "id": row["id"], "name": row["name"], "template_key": row["template_key"],
                "model": row["model"], "features": list(row["features"]), "video_modes": list(row["video_modes"]),
                "enabled": True, "available": provider_id in available and row["template_key"] == str(provider.get("template_key") or ""),
            })
    groups: dict[str, list[dict]] = {}
    provider_order = {p: i for i, p in enumerate(by_id)}
    for feature in FEATURES:
        chain_order: dict[tuple[str, str], int] = {}
        for index, item in enumerate(_raw_chain(config, feature)):
            chain_order.setdefault((item.provider_id, item.model), index)
        eligible = [row for row in targets if row["available"] and feature in row["features"] and (feature != "generate_video" or row["video_modes"])]
        eligible.sort(key=lambda row: chain_order.get((row["provider"], row["model"]), 1 << 20) if (row["provider"], row["model"]) in chain_order else (1 << 20) + provider_order[row["provider"]])
        grouped: dict[str, dict] = {}
        for row in eligible:
            key = _fold(row["name"])
            grouped.setdefault(key, {"name": row["name"], "members": [], "order_source": "feature_chain_then_providers"})
            member = deepcopy(row)
            source = find_model(rows_by_provider[row["provider"]], row["id"])
            member["model"] = model_for_feature(source, feature) if source else row["model"]
            grouped[key]["members"].append(member)
        groups[feature] = list(grouped.values())
    result = {"targets": targets, "groups": groups, "errors": errors}
    try:
        check(result)
    except ValueError:
        return {"targets": [], "groups": {feature: [] for feature in FEATURES}, "errors": {"configuration": "模型目录含不可公开内容，请先修正设置"}}
    return result


def model_index_line(catalog: dict, features: Iterable[tuple[str, str]]) -> str:
    """把模型目录压成一行点名索引，省掉模型先查列表的一次往返。"""
    if not isinstance(catalog, dict) or not isinstance(catalog.get("groups"), dict):
        return ""
    groups = catalog["groups"]
    buckets: list[dict[str, Any]] = []
    positions: dict[tuple[str, ...], int] = {}
    for feature, label in features:
        names: list[str] = []
        seen: set[str] = set()
        for group in groups.get(str(feature), []) or []:
            name = str((group or {}).get("name") or "").strip() if isinstance(group, dict) else ""
            key = _fold(name)
            if not name or key in seen:
                continue
            seen.add(key)
            names.append(name)
        if not names:
            continue
        signature = tuple(_fold(name) for name in names)
        if signature in positions:
            buckets[positions[signature]]["labels"].append(str(label))
            continue
        positions[signature] = len(buckets)
        buckets.append({"labels": [str(label)], "names": names})
    total = sum(len(bucket["names"]) for bucket in buckets)
    if not total:
        return ""
    remaining = MAX_MODEL_INDEX_NAMES
    parts: list[str] = []
    shown = 0
    for bucket in buckets:
        if remaining <= 0:
            break
        take = bucket["names"][:remaining]
        remaining -= len(take)
        shown += len(take)
        parts.append("、".join(bucket["labels"]) + "：" + "、".join(take))
    text = "可用模型别名（点名直接填 model，不用先查 list_image_models）：" + "；".join(parts)
    if shown < total:
        text += f"；另有 {total - shown} 个未列出，可调用 list_image_models 查看全部"
    text += "。同名别名在多个连接都有时不用填 provider，按功能链顺序兜底；要限定连接才填 provider。"
    text += "用户没点名时 model 留空，不要沿用上一张或自己挑。"
    text += "用户说「只用某个名字」时，把 strict 填 true。"
    return text

def template_features() -> dict[str, list[str]]:
    """公开模板支持的功能表，供界面判断某个连接能不能挂某个功能；只读拷贝。"""
    return {key: list(value) for key, value in _TEMPLATE_FEATURES.items()}


def chain_issues(config: dict) -> list[dict]:
    """列出需要修复的链路问题；只报告结构，不回显任何参数值。"""
    chains = config.get("chains") or {}
    if not isinstance(chains, dict):
        return []
    try:
        _providers, rows_by_provider, errors = _provider_data(config)
    except (ValueError, TypeError, RecursionError):
        rows_by_provider, errors = {}, {}
    issues: list[dict] = []
    for feature in FEATURES:
        configured = chains.get(feature, chains.get(DEFAULT_CHAIN_KEY))
        if configured is None or configured is False or configured == "":
            continue
        items = list(configured) if isinstance(configured, (list, tuple)) else [configured]
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                issues.append(_chain_issue("chain-item-format", "", feature, index, "链条目格式不对，请重新选一个连接和模型"))
                continue
            owner = str(item.get("provider") or "").strip()
            target = str(item.get("model") or "").strip()
            if not owner:
                issues.append(_chain_issue("chain-item-missing-provider", "", feature, index, "链条目缺少连接"))
                continue
            if not target:
                issues.append(_chain_issue("chain-item-missing-model", owner, feature, index, "链条目没有选模型"))
                continue
            if owner in errors:
                issues.append(_chain_issue("broken-provider", owner, feature, index, "连接的模型行配置有误，请先修正连接"))
                continue
            if find_model(rows_by_provider.get(owner, []), target) is None:
                issues.append(_chain_issue("missing-model", owner, feature, index, "链条目引用的模型不在这个连接里了，请重新选择"))
    return issues


def _chain_issue(code: str, provider: str, feature: str, index: int, message: str) -> dict:
    return {"code": code, "provider": provider, "feature": feature, "index": index, "message": message}


def _row_model_map(provider: Mapping) -> dict[str, str]:
    """列出连接里的「模型 ID -> 别名」，用于判断模型行是不是改了名。"""
    result: dict[str, str] = {}
    for entry in provider.get("models") or []:
        if not isinstance(entry, Mapping):
            continue
        model = str(entry.get("model") or "").strip()
        if model:
            result[model] = str(entry.get("name") or "").strip()
    return result


def _rename_cycle(provider_map: dict[str, str]) -> list[str] | None:
    """找出一条改名环（例如 A→B→A），这类互换不能靠推断完成。"""
    for start in provider_map:
        seen: list[str] = []
        node = start
        while node in provider_map:
            if node in seen:
                return seen[seen.index(node):] + [node]
            seen.append(node)
            node = provider_map[node]
    return None


def rename_cycle_message(bindings: Any) -> str:
    """直接互换两个已保存连接的名字时，返回「先改临时名」的提示；没有环返回空串。"""
    provider_map: dict[str, str] = {}
    if isinstance(bindings, Mapping):
        for target, source in bindings.items():
            new_id, old_id = str(target or "").strip(), str(source or "").strip()
            if new_id and old_id and new_id != old_id:
                provider_map[old_id] = new_id
    cycle = _rename_cycle(provider_map)
    if not cycle:
        return ""
    first, second = cycle[0], cycle[1]
    return (
        f"「{first}」和「{second}」互换了名字，插件不会替你猜先后；"
        f"先把其中一个改成临时名（例如「{second}_tmp」）保存，再改另一个，最后改回来"
    )


def rename_maps(
    current: dict, incoming: dict, bindings: Any,
) -> tuple[dict[str, str], dict[tuple[str, str], str]]:
    """按本次保存的绑定推出连接改名，再凭同名别名推出模型行改名。"""
    saved_rows = {
        str(row.get("id") or "").strip(): row
        for row in current.get("providers") or [] if isinstance(row, Mapping)
    }
    draft_rows = {
        str(row.get("id") or "").strip(): row
        for row in incoming.get("providers") or [] if isinstance(row, Mapping)
    }
    provider_map: dict[str, str] = {}
    pairs: list[tuple[str, str]] = []
    if isinstance(bindings, Mapping):
        for target, source in bindings.items():
            new_id, old_id = str(target or "").strip(), str(source or "").strip()
            if not new_id or not old_id or old_id not in saved_rows or new_id not in draft_rows:
                continue
            if new_id != old_id:
                provider_map[old_id] = new_id
            pairs.append((old_id, new_id))
    known = {old for old, _ in pairs}
    for old_id in saved_rows:
        if old_id not in known and old_id in draft_rows:
            pairs.append((old_id, old_id))
    cycle_message = rename_cycle_message(bindings)
    if cycle_message:
        raise ValueError(cycle_message)
    model_map: dict[tuple[str, str], str] = {}
    for old_id, new_id in pairs:
        old_row, new_row = saved_rows.get(old_id), draft_rows.get(new_id)
        if not old_row or not new_row:
            continue
        old_models = _row_model_map(old_row)
        new_models = _row_model_map(new_row)
        for model, alias in old_models.items():
            if not alias or model in new_models:
                continue
            candidates = [
                other for other, other_alias in new_models.items()
                if other not in old_models and _fold(other_alias) == _fold(alias)
            ]
            if len(candidates) == 1:
                model_map[(old_id, model)] = candidates[0]
    return provider_map, model_map


def migrate_config_refs(
    current: dict, incoming: dict, merged: dict, bindings: Any,
) -> tuple[dict, int]:
    """同一次保存里，把功能链和同名顺序里的旧连接/模型引用换成新名字。"""
    provider_map, model_map = rename_maps(current, incoming, bindings)
    if not provider_map and not model_map:
        return merged, 0
    moved = 0

    def remap(item: Any) -> Any:
        nonlocal moved
        if not isinstance(item, Mapping):
            return item
        row = dict(item)
        provider = str(row.get("provider") or "").strip()
        model = str(row.get("model") or "").strip()
        new_provider = provider_map.get(provider, provider)
        new_model = model_map.get((provider, model), model)
        if new_provider != provider or new_model != model:
            row["provider"] = new_provider
            if "model" in row or new_model:
                row["model"] = new_model
            moved += 1
        return row

    chains = deepcopy(merged.get("chains"))
    if isinstance(chains, Mapping):
        merged["chains"] = {
            key: [remap(item) for item in value] if isinstance(value, list) else value
            for key, value in chains.items()
        }
    order = deepcopy(merged.get("alias_order"))
    if isinstance(order, Mapping):
        merged["alias_order"] = {
            key: [remap(item) for item in value] if isinstance(value, list) else value
            for key, value in order.items()
        }
    return merged, moved


def has_model_output_defaults(options: dict | None) -> bool:
    if not options:
        return False
    if str(options.get("default_size") or "").strip():
        return True
    params = options.get("parameters") or {}
    tams = params.get("tams") or {}
    image = tams.get("image") or {}
    extra = params.get("extra_body") or {}
    generation = extra.get("generationConfig") or {}
    image_config = generation.get("imageConfig") if isinstance(generation, dict) else {}
    image_config = image_config if isinstance(image_config, dict) else {}
    return bool(
        tams.get("image_workflow")
        or isinstance(image, dict) and image.get("width") and image.get("height")
        or extra.get("size") or extra.get("image_size")
        or image_config.get("imageSize") or image_config.get("aspectRatio")
    )

