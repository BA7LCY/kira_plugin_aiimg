"""只决定聊天模型本轮能看到的工具说明，不决定生成、权限或路由。"""
from __future__ import annotations

import re
from collections.abc import Iterable
from copy import deepcopy


_IMAGE_FIELDS = {
    "generate_image": ("prompt", "model", "aspect_ratio", "count", "prompts"),
    "edit_image": ("prompt", "model", "image", "aspect_ratio", "selfie"),
}
_IMAGE_DESCRIPTIONS = {
    "generate_image": "按用户原话画新图，不自行补画面。多张不同画面填 prompts，一项一个画面；同一画面要几个版本填 count。要拍自己或让本人出镜改用 edit_image 并填 selfie；别在这里描述人物长相。",
    "edit_image": "改原图、自拍、或让具体人物出镜都用这个。不描述人物长相——参考图里已有；只写动作、场景要改的地方。普通自拍可不填 prompt。",
}
_SHORT_FIELDS = {
    "prompt": "画什么或改什么，照用户原话。",
    "model": "点名照填别名或 ID，不先查表；没点名留空。",
    "aspect_ratio": "画幅比例，如 3:4。",
    "count": "同一画面要几个版本；多张不同画面改用 prompts。",
    "prompts": "多张不同画面：一项一个画面，按顺序各出一张；只画一张时留空用 prompt。",
    "n": "一次服务商请求用同一提示词出几张，不做批量拆词。",
    "reference_roles": "按额外参考图的顺序填写用途，不算原图、人设图、人物库图片或重复副本。只有原图时留空。",
    "selfie": "用户说要拍自己、发自拍、让本人出现在画面里就填 true；不用自带参考图，插件会自动用人设照，也不用再描述长相。",
    "image": "用 reply、latest 或已知图片编号；改图可留空以使用引用图或附图。",
    "provider": "用户点名的连接 ID；不要为同名组擅自指定连接。",
    "strict": "明确只用才填 true；仅模型锁同名组，加连接锁单入口。",
    "retry_last": "用最近一次任务的参数再画；仅覆盖用户明确修改的项。",
    "feedback": "重画时用户这次的修改意见。",
    "preset": "点名的预设名称；正文由插件展开。",
    "look": "用户点名的摄影棚素材名；没点名留空，不替用户挑。",
    "people": "出镜人物的准确名字；self 是机器人，me 是当前账号绑定的本人。me 和本人的库名是同一位。",
}

# 口语提示只影响是否展示字段。显式写字段名同样能打开对应选项。
_FIELD_CUES = {
    "provider": r"连接(?:\s*(?:ID|编号|叫|[A-Za-z0-9_-]))?|接口|服务商|供应商|中转|\bprovider[\w-]+\b",
    "strict": r"(?:只|仅)(?:使用|用)|只能用|只准用|只允许用|only\s+use|不要换(?:家|模型|连接)|不(?:准|许|要)?走(?:兜底|备用)",
    "size": r"\d{2,5}\s*[x×*]\s*\d{2,5}|(?:精确|像素|指定)尺寸|尺寸.{0,12}像素",
    "resolution": r"(?<![0-9])[1248]\s*k(?![a-z0-9])|分辨率",
    "quality": r"画质|品质(?:档位)?|高清(?:画质|档位)|质量档位",
    "complexity": r"复杂度",
    "background": r"透明(?:的)?背景|背景(?:要)?透明|透明底|不透明背景|去(?:掉)?背景|抠图",
    "output_format": r"(?<![a-z0-9])(?:gif|svg|png|jpe?g|webp)(?![a-z0-9])|动图|矢量图|输出格式|文件格式",
    "output_compression": r"压缩(?:率|质量|到)?|压到.{0,10}%",
    "moderation": r"审核(?:强度|档位|等级)|内容审核",
    "prompts": r"这组提示词|每条提示词|按(?:下列|以下)提示词|多条提示词|分别(?:按|用).{0,12}提示词",
    "brief": r"批量(?:创意|需求|策划|简报)|一(?:段|句)话.{0,10}(?:拆|规划).{0,10}(?:图|张)",
    "look": (
        r"摄影棚素材|服装素材|姿势素材|场景素材|穿那套|用那套|指定(?:穿搭|素材)"
        r"|(?:摄影棚|素材库|衣柜).{0,12}(?:服装|场景|姿势|表情|发型|道具|机位)\s*[0-9]{1,4}"
        r"|(?:服装|场景|姿势|表情|发型|道具|机位)\s*[0-9]{1,4}(?![0-9])"
        r"|穿(?:上|那|这)套|那套(?:衣服|服装|裙子|场景)"
    ),
    "reference_roles": r"参考.{0,10}(?:姿势|动作|服装|穿搭|构图|人物|场景|背景|风格|道具|用途)|(?:第?[一二两三四1234]张|这张).{0,10}(?:作|参考).{0,10}(?:姿势|服装|背景|风格)",
}
_CUES = {field: re.compile(pattern, re.IGNORECASE) for field, pattern in _FIELD_CUES.items()}
# 名单注入用另一组触发词：它只决定要不要告诉模型库里有哪些人，
# 不参与字段可见性，免得「画两只猫的合影」把 people 字段也展开。
_PEOPLE_CUES = re.compile(
    r"合影|合照|合个影|同框|一起拍|一起照|一起出镜|我们俩|我们两个|我俩|咱俩"
    r"|人物库|人物参考|出镜|入镜|独照",
    re.IGNORECASE,
)
_RETRY = re.compile(r"重试|重画|重绘|重新(?:画|拍|出图|生成|做)|再[来画拍做](?:一|1)?(?:张|次)|原参数|沿用(?:上次|刚才)|刚才那张.{0,10}改")
_REFERENCE = re.compile(r"引用图|参考图|带图|用图|图生图|参考.{0,12}(?:图|照|这张|那张|上张|配色)|(?:用|照着|按).{0,6}(?:这张|那张|上一张|底图)|图号|图片编号|\b(?:reply|latest)\b", re.IGNORECASE)
_MULTI_EDIT = re.compile(r"(?:[2-9]|10|两|二|三|四|五|六|七|八|九|十|多|几)\s*(?:张|版|个版本)|多几个版本")
_NATIVE_N = re.compile(r"(?:单次|一次请求|每条提示词|同一提示词).{0,14}(?:张|图)|同一批.{0,10}(?:同款|同构图)")
_GIF = re.compile(r"\bgif\b|动图|逐帧|帧(?:数|时长)|每帧", re.IGNORECASE)
_ADVANCED = re.compile(r"(?:高级|完整|全部|所有)参数|完整工具(?:定义|参数)")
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
    return True


def wants_preset_list(text: str) -> bool:
    return _asks_about(text, _PRESET_QUERY)


def needs_people_names(text: str) -> bool:
    """提到合影、同框或人物库时，值得把库里有哪些人告诉模型。"""
    return bool(_PEOPLE_CUES.search(str(text or "")))


def mentioned_names(text: str, names: Iterable[str]) -> tuple[str, ...]:
    return tuple(name for name in names if name and _literal(text, name))


def image_schema(
    name: str, schema: dict, text: str, *, has_reference: bool = False,
    has_preset: bool = False, named_provider: bool = False, casting_intent: bool = False,
) -> tuple[str, dict]:
    """从完整注册定义生成独立副本，沿用原类型、数组约束和枚举。"""
    properties = schema["properties"]
    visible = dict.fromkeys(_IMAGE_FIELDS[name])
    extras = {field for field, cue in _CUES.items() if cue.search(text)}
    named = {field for field in properties if _literal(text, field)}
    extras.update(named)
    # 「完整参数」只下发键名和类型：逐字段说明太占上下文，只给用户点名的字段留说明。
    terse = bool(_ADVANCED.search(text))
    if terse:
        extras.update(properties)
    if has_reference or _REFERENCE.search(text):
        extras.add("image")
    if has_preset or _PRESET_QUERY.search(text):
        extras.add("preset")
    if named_provider:
        extras.add("provider")
    if casting_intent:
        extras.add("people")
    if _RETRY.search(text) or extras.intersection(("retry_last", "feedback")):
        extras.update(("retry_last", "feedback"))
    if _GIF.search(text) and name == "generate_image":
        extras.update(("output_format", "frame_count", "frame_duration_ms"))
    if _NATIVE_N.search(text) or (name == "edit_image" and _MULTI_EDIT.search(text)):
        extras.add("n")
    visible.update(dict.fromkeys(field for field in properties if field in extras))
    result = deepcopy({key: value for key, value in schema.items() if key != "properties"})
    result["properties"] = {}
    for field in visible:
        if field not in properties:
            continue
        if terse and field not in named:
            # 「完整参数」只留键名和类型：枚举值、数组结构这些装饰太占上下文，
            # 只在用户点名某个字段时才随完整定义下发。
            spec: dict = {}
            if properties[field].get("type"):
                spec["type"] = properties[field]["type"]
            if field in _IMAGE_FIELDS[name] and field in _SHORT_FIELDS:
                spec["description"] = _SHORT_FIELDS[field]
        else:
            spec = deepcopy(properties[field])
            if field in _SHORT_FIELDS:
                spec["description"] = _SHORT_FIELDS[field]
        if name == "generate_image" and field == "image":
            spec["description"] = "参考图：reply、latest 或本会话图片编号；留空按文字画。"
        result["properties"][field] = spec
    if "required" in result:
        result["required"] = [field for field in result["required"] if field in result["properties"]]
    description = _IMAGE_DESCRIPTIONS[name]
    if name == "generate_image" and "n" in result["properties"]:
        description += "单次用同一提示词出多张填 n，不填 count。"
    if casting_intent:
        if name == "generate_image":
            description += "本轮要求真实人物出镜，改用 edit_image 并填 people，不能只写人名生图。"
        else:
            description += "按原话用 people 指定出镜人物；本人独照填 [me]，selfie 留空，不加机器人。"
    return description, result
