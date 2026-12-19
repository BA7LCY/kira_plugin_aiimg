"""只决定聊天模型本轮能看到的工具说明，不决定生成、权限或路由。"""
from __future__ import annotations

import re
from collections.abc import Iterable
from copy import deepcopy


# 这几种字段每轮都给一句说明；其余字段常驻但只给类型和枚举，省上下文也给模型留了入口。
_IMAGE_FIELDS = {
    "generate_image": (
        "prompt", "model", "aspect_ratio", "count", "prompts", "image",
        "output_format", "frame_count", "frame_duration_ms",
    ),
    "edit_image": ("prompt", "model", "image", "aspect_ratio", "count", "prompts", "brief", "selfie"),
}
# 枚举值不直观、填错就会坏的字段保留可选值；其余枚举交给服务端校验。
_ENUM_FIELDS = ("quality", "background", "output_format")
_SPEAK_AFTER_TOOL = "调用本工具时别先写接单话术，等返回后再统一回复。"
_IMAGE_DESCRIPTIONS = {
    "generate_image": "按原话画新图，不补画面；只用本工具，别用同名生图工具。要几张填 count，一次调用内部出，别逐张调。要本人出镜用 edit_image 填 selfie。"
                       + _SPEAK_AFTER_TOOL,
    "edit_image": "改原图、自拍、点名人物都用这个。要几张填 count，一次调用内部出，别逐张调。不写人物长相，只写要改的动作和场景。"
                  + _SPEAK_AFTER_TOOL,
}
_SHORT_FIELDS = {
    "prompt": "照原话写画什么或改什么。",
    "model": "点名才填，照抄别名或 ID。",
    "aspect_ratio": "画幅比例，如 3:4。",
    "count": "要几张（1 到上限）。",
    "prompts": "多条画面，一条一项。",
    "image": "reply/latest/编号。",
    "selfie": "自拍填 true，插件加人设图。",
    "output_format": "要 GIF 动图填 gif，其余填 png/jpeg/webp/svg。",
    "frame_count": "GIF 帧数 2-64，默认 9。",
    "frame_duration_ms": "GIF 每帧毫秒 20-2000，默认 200。",
}
# 名单注入用另一组触发词：它只决定要不要告诉模型库里有什么，不参与字段可见性。
_PEOPLE_CUES = re.compile(
    r"合影|合照|合个影|同框|一起拍|一起照|一起出镜|我们俩|我们两个|我俩|咱俩"
    r"|人物库|人物参考|出镜|入镜|独照",
    re.IGNORECASE,
)
# 进度问句：只决定要不要把在途任务的真实进度说出来，不影响任何工具的可见性。
_PROGRESS_CUES = re.compile(
    r"好了吗|好了没|好没好|出好了|出了吗|出来了吗|出了没|还没好|没好|在跑吗|还在跑|"
    r"跑完了吗|跑完没|进度|第几张|几张了|出了几张|剩(?:下|余)几张|还要多久|多久能好|"
    r"要多久|完成了吗|完了吗|收到了吗|收到没|没收到|图呢|我的图呢|卡住了吗|是不是卡了",
    re.IGNORECASE,
)
_ASK_CUES = re.compile(r"有哪些|有什么|有啥|都有啥|都有什么|能用哪些|列(?:出|一下|一列)|列表|清单|查(?:看|询|找)|给我看看(?:都)?有|目录|支持哪些")
_MODEL_QUERY = re.compile(r"模型|别名")
_STUDIO_QUERY = re.compile(r"摄影棚|素材|衣柜|(?:场景|姿势|服装|穿搭)库")
_GALLERY = re.compile(
    r"图库|历史(?:图片|照片|出图|作品)|(?:以前|之前)(?:画|发|生成|的图|的照片)|"
    r"昨天(?:画|发|生成|自拍|的?那张|的图|的照片)|图号|图片编号|"
    r"刚才(?:画的|发的|那张)|上(?:次|一张|张)|那张(?:图片?|照片|自拍)|原图"
)
_GALLERY_ACTION = re.compile(r"找|翻|查|取(?:回|出)|下载|发(?:来|给我|一下|我)|(?:重|补|再|转)发")
_GALLERY_LOOK = re.compile(r"(?:给我)?看(?:看|一下)?\s*$")
_VIDEO = re.compile(r"视频|短片|首尾帧|尾帧|首帧.{0,6}动|动起来|\b(?:i2v|t2v|keyframe)\b", re.IGNORECASE)
_PRESET_QUERY = re.compile(r"预设|风格模板")
# Flow 图像工具是专用入口：只有明说分割/拆层/放大/SVG 这类操作时才补发，避免常驻普通轮增加体积。
_FLOW_TOOL = re.compile(r"分割|拆层|图层|抠图|svg|放大|超分|upsample|segment|decompose", re.IGNORECASE)
_ASK_BEFORE = re.compile(
    r"(?<!检)(?:查(?:一下)?|(?:给我)?看(?:看|一下))\s*"
    r"(?:下?面(?:的)?|现有(?:的)?|全部(?:的)?|可用(?:的)?)?\s*$"
)


def _asks_about(text: str, subject: re.Pattern[str]) -> bool:
    return any(_ASK_CUES.search(text) or _ASK_BEFORE.search(text[:match.start()])
               for match in subject.finditer(text))


def _literal(text: str, word: str) -> bool:
    return bool(re.search(r"(?<![a-z0-9_])" + re.escape(word) + r"(?![a-z0-9_])", text, re.IGNORECASE))


def wants_tool(name: str, text: str) -> bool:
    """只在主动查模型、素材、旧图或要视频时补发对应工具。"""
    if _literal(text, name):
        return True
    if name == "list_image_models":
        return _asks_about(text, _MODEL_QUERY)
    if name == "studio_list":
        return _asks_about(text, _STUDIO_QUERY)
    if name == "find_image":
        return any(_GALLERY_ACTION.search(text) or _GALLERY_LOOK.search(text[:match.start()])
                   for match in _GALLERY.finditer(text))
    if name == "generate_video":
        return bool(_VIDEO.search(text))
    if name == "flow_image_tool":
        return bool(_FLOW_TOOL.search(text))
    return True


def wants_preset_list(text: str) -> bool:
    return _asks_about(text, _PRESET_QUERY)


def needs_people_names(text: str) -> bool:
    """提到合影、同框或人物库时，值得把库里有哪些人告诉模型。"""
    return bool(_PEOPLE_CUES.search(str(text or "")))


def wants_task_progress(text: str) -> bool:
    """问「好了吗 / 出了几张 / 还要多久」时，值得把真实进度或最近一条结果说出来。"""
    return bool(_PROGRESS_CUES.search(str(text or "")))


def mentioned_names(text: str, names: Iterable[str]) -> tuple[str, ...]:
    return tuple(name for name in names if name and _literal(text, name))


def image_schema(name: str, schema: dict, *, casting_intent: bool = False) -> tuple[str, dict]:
    """生成独立副本：字段名全给，常用字段带一句说明，其余只留类型和枚举。"""
    properties = schema.get("properties") or {}
    result = {key: deepcopy(value) for key, value in schema.items() if key != "properties"}
    result["properties"] = {}
    basic = _IMAGE_FIELDS[name]
    for field, original in properties.items():
        spec: dict = {}
        if field in _ENUM_FIELDS and "enum" in original:
            spec["enum"] = deepcopy(original["enum"])
        if "type" in original:
            spec["type"] = original["type"]
        if "maxItems" in original:
            spec["maxItems"] = original["maxItems"]
        items = original.get("items")
        if isinstance(items, dict):
            kept = {key: deepcopy(items[key]) for key in ("type", "enum") if key in items}
            if kept:
                spec["items"] = kept
        if field in basic and field in _SHORT_FIELDS:
            spec["description"] = _SHORT_FIELDS[field]
        result["properties"][field] = spec
    if "required" in result:
        result["required"] = [field for field in result["required"] if field in result["properties"]]
    description = _IMAGE_DESCRIPTIONS[name]
    if casting_intent:
        if name == "generate_image":
            description += "本轮要求真实人物出镜，改用 edit_image 并填 people，不能只写人名生图。"
        else:
            description += "按原话用 people 指定出镜人物；本人独照填 [me]，selfie 留空，不加机器人。"
    return description, result
