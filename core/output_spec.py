"""解析、合并图片输出意图，并按供应商能力映射具体尺寸。

像素尺寸、宽高比和分辨率档位分别保存；解析与选择规则只提供本地结果，
不发送请求，也不保证直通的具体尺寸已经被供应商接受。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass


_EXACT_RE = re.compile(r"^(\d{2,5})\s*[xX×]\s*(\d{2,5})$")
_RATIO_RE = re.compile(r"^(\d{1,2}):(\d{1,2})$")
_RESOLUTION_RE = re.compile(r"^(?:1K|2K|4K)$", re.IGNORECASE)
_PROMPT_EXACT_RE = re.compile(r"(?<!\d)(\d{2,5})\s*[xX×]\s*(\d{2,5})(?!\d)")
_PROMPT_RATIO_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[:比/]\s*(\d{1,2})(?!\d)")
_PROMPT_RESOLUTION_RE = re.compile(r"(?<!\w)(1K|2K|4K)(?!\w)", re.IGNORECASE)


@dataclass(frozen=True)
class OutputIntent:
    """保存具体尺寸、宽高比与分辨率档位，不在此校验或填充默认值。"""

    exact_size: str | None = None
    aspect_ratio: str | None = None
    resolution: str | None = None

    @property
    def is_empty(self) -> bool:
        """判断三个输出字段是否均为空。"""
        return not (self.exact_size or self.aspect_ratio or self.resolution)


def _normalize_exact(value: str) -> str | None:
    """将两边各 16 至 8192 的像素尺寸规范为宽x高；格式或范围不符返回 None。"""
    match = _EXACT_RE.fullmatch(str(value or "").strip())
    if not match:
        return None
    width, height = int(match.group(1)), int(match.group(2))
    if not (16 <= width <= 8192 and 16 <= height <= 8192):
        return None
    return f"{width}x{height}"


def _normalize_ratio(value: str) -> str | None:
    """识别一到两位整数构成的比例，去掉前导零，不做约分。"""
    match = _RATIO_RE.fullmatch(str(value or "").strip())
    if not match:
        return None
    return f"{int(match.group(1))}:{int(match.group(2))}"


def _ratio_from_dims(width: int, height: int) -> str:
    """用最大公约数将宽高约成最简整数比例。"""
    divisor = math.gcd(width, height)
    return f"{width // divisor}:{height // divisor}"


def parse_output_intent(value: str | None) -> OutputIntent:
    """解析一个尺寸、比例或 1K/2K/4K 档位；默认值返回空意图，非法值报错。"""
    raw = str(value or "").strip()
    if not raw or raw.lower() in {"auto", "default", "默认"}:
        return OutputIntent()
    exact = _normalize_exact(raw)
    if exact:
        return OutputIntent(exact_size=exact)
    ratio = _normalize_ratio(raw)
    if ratio:
        return OutputIntent(aspect_ratio=ratio)
    if _RESOLUTION_RE.fullmatch(raw):
        return OutputIntent(resolution=raw.upper())
    raise ValueError(f"无效输出参数: {value}")


_CLOCK_CONTEXT: tuple[str, ...] = (
    "点",
    "时",
    "分",
    "钟",
    "上午",
    "下午",
    "晚上",
    "早上",
    "凌晨",
    "中午",
    "傍晚",
    "深夜",
    "时间",
)


def _looks_like_clock(text: str, match: re.Match[str]) -> bool:
    """结合两位数对的时分范围和周边时间词，判断是否应按时刻而非比例处理。"""
    hour, minute = int(match.group(1)), int(match.group(2))
    if not (
        len(match.group(1)) == 2
        and len(match.group(2)) == 2
        and hour <= 23
        and minute <= 59
    ):
        return False
    window = text[max(0, match.start() - 6) : match.end() + 3]
    return any(word in window for word in _CLOCK_CONTEXT)


def extract_output_intent_from_prompt(prompt: str | None) -> OutputIntent:
    """优先取提示词中最后一个像素尺寸候选，再取最后的比例和档位。

    只要存在尺寸候选便不再提取比例或档位，即使该尺寸超出归一化范围。
    没有尺寸候选时排除疑似时刻的比例匹配，并可同时保留比例与分辨率档位。
    """
    text = str(prompt or "")
    exact = list(_PROMPT_EXACT_RE.finditer(text))
    if exact:
        match = exact[-1]
        return OutputIntent(exact_size=_normalize_exact(f"{match.group(1)}x{match.group(2)}"))
    ratio_match = [
        match for match in _PROMPT_RATIO_RE.finditer(text) if not _looks_like_clock(text, match)
    ]
    resolution_match = list(_PROMPT_RESOLUTION_RE.finditer(text))
    if not ratio_match and not resolution_match:
        return OutputIntent()
    ratio = _normalize_ratio(
        f"{ratio_match[-1].group(1)}:{ratio_match[-1].group(2)}"
    ) if ratio_match else None
    resolution = resolution_match[-1].group(1).upper() if resolution_match else None
    return OutputIntent(aspect_ratio=ratio, resolution=resolution)


def merge_output_intents(*intents: OutputIntent | None) -> OutputIntent:
    """按入参先后填充仍为空的字段，较早的非空值优先。

    未取得比例和档位时遇到具体尺寸便直接返回；已有任一字段时，仅从该尺寸
    推导缺失的比例或档位，不再保留具体尺寸字段。
    """
    aspect_ratio = resolution = None
    for intent in intents:
        if intent is None or intent.is_empty:
            continue
        if intent.exact_size:
            if not aspect_ratio and not resolution:
                return intent
            width, height = map(int, intent.exact_size.split("x", 1))
            aspect_ratio = aspect_ratio or _ratio_from_dims(width, height)
            resolution = resolution or ("1K" if max(width, height) <= 1024 else "2K" if max(width, height) <= 2048 else "4K")
            continue
        aspect_ratio = aspect_ratio or intent.aspect_ratio
        resolution = resolution or intent.resolution
    return OutputIntent(aspect_ratio=aspect_ratio, resolution=resolution)


def apply_conflict_rule(intent: OutputIntent, *, prefer_resolution: bool = True) -> OutputIntent:
    """具体尺寸和比例同时存在时按偏好保留一侧。

    prefer_resolution 为 True 时只保留具体尺寸；为 False 时保留比例和已有
    分辨率档位。不为被舍弃的一侧补值，没有这类冲突时返回原意图。
    """
    if not (intent.exact_size and intent.aspect_ratio):
        return intent
    if prefer_resolution:
        return OutputIntent(exact_size=intent.exact_size)
    return OutputIntent(aspect_ratio=intent.aspect_ratio, resolution=intent.resolution)


def resolve_output_intent(
    *,
    prompt: str,
    output: str = "",
    aspect_ratio: str = "",
    resolution: str = "",
) -> OutputIntent:
    """逐项解析比例、档位和 output，提示词只补显式参数留下的空缺。"""
    structured: list[str] = []
    for value in (aspect_ratio, resolution):
        text = str(value or "").strip()
        if text and text.lower() not in {"auto", "default", "默认"}:
            structured.append(text)
    output_text = str(output or "").strip()
    # 比例与分辨率来自独立字段，分别解析；不拼成单值解析器无法识别的字符串。
    structured_intent = OutputIntent()
    for text in structured:
        try:
            structured_intent = merge_output_intents(
                structured_intent, parse_output_intent(text)
            )
        except ValueError:
            raise ValueError(f"无效输出参数: {text}") from None
    output_intent = parse_output_intent(output_text) if output_text and output_text.lower() not in {"auto", "default", "默认"} else OutputIntent()
    explicit = merge_output_intents(structured_intent, output_intent)
    from_prompt = extract_output_intent_from_prompt(prompt)
    if explicit.is_empty:
        return from_prompt
    # 显式传入的字段优先，提示词只补工具参数尚未指定的部分。
    return merge_output_intents(explicit, from_prompt)


def output_intent_dict(intent: OutputIntent) -> dict[str, str | None]:
    """把三个输出意图字段转换为字典，保留空值。"""
    return {
        "exact_size": intent.exact_size,
        "aspect_ratio": intent.aspect_ratio,
        "resolution": intent.resolution,
    }


def format_output_intent(intent: OutputIntent | None) -> str:
    """格式化显示文本；具体尺寸优先，否则连接比例和档位，空意图返回空串。"""
    if intent is None or intent.is_empty:
        return ""
    if intent.exact_size:
        return intent.exact_size
    return " ".join(value for value in (intent.aspect_ratio, intent.resolution) if value)


def aspect_ratio_from_size(size: str | None) -> str | None:
    """从有效像素尺寸计算约分后的比例；尺寸无效时返回 None。"""
    normalized = _normalize_exact(str(size or ""))
    if not normalized:
        return None
    width, height = map(int, normalized.split("x", 1))
    return _ratio_from_dims(width, height)


def to_request_size_args(intent: OutputIntent) -> dict[str, str]:
    """只生成 size 或 resolution 请求字段，具体尺寸优先；比例另由调用方处理。"""
    if intent.exact_size:
        return {"size": intent.exact_size}
    if intent.resolution:
        return {"resolution": intent.resolution}
    return {}


def resolution_from_size(size: str | None) -> str | None:
    """有效尺寸按最长边分档：1024 内为 1K、2048 内为 2K，其余为 4K；无效返回 None。"""
    normalized = _normalize_exact(str(size or ""))
    if not normalized:
        return None
    width, height = map(int, normalized.split("x", 1))
    longest = max(width, height)
    if longest <= 1024:
        return "1K"
    if longest <= 2048:
        return "2K"
    return "4K"


# gpt-image-2 内置自适应尺寸表：将分辨率档位和比例映射为具体像素尺寸，
# 例如把 4K 与 16:9 组合转换为对应尺寸。
GPT_IMAGE_2_SIZE_MAP: dict[str, dict[str, str]] = {
    "1K": {
        "1:1": "1024x1024",
        "16:9": "1280x720",
        "9:16": "720x1280",
        "5:4": "1040x832",
        "4:5": "832x1040",
        "4:3": "1024x768",
        "3:4": "768x1024",
        "3:2": "1008x672",
        "2:3": "672x1008",
        "21:9": "1344x576",
    },
    "2K": {
        "1:1": "2048x2048",
        "16:9": "2048x1152",
        "9:16": "1152x2048",
        "5:4": "2080x1664",
        "4:5": "1664x2080",
        "4:3": "2048x1536",
        "3:4": "1536x2048",
        "3:2": "2064x1376",
        "2:3": "1376x2064",
        "21:9": "2016x864",
    },
    "4K": {
        "1:1": "2880x2880",
        "16:9": "3840x2160",
        "9:16": "2160x3840",
        "5:4": "3200x2560",
        "4:5": "2560x3200",
        "4:3": "3264x2448",
        "3:4": "2448x3264",
        "3:2": "3504x2336",
        "2:3": "2336x3504",
        "21:9": "3808x1632",
    },
}


def is_gpt_image_2_model(model: str | None) -> bool:
    """规范化模型名后判断是否包含 gpt-image-2，不要求精确相等。"""
    normalized = re.sub(r"[_\s]+", "-", str(model or "").strip().lower())
    return "gpt-image-2" in normalized


def resolve_gpt_image_2_size(
    intent: OutputIntent,
    *,
    default_size: str | None = None,
    default_resolution: str = "1K",
    default_aspect_ratio: str = "1:1",
) -> str | None:
    """按内置表解析 gpt-image-2 自适应尺寸，显式具体尺寸直接返回。

    显式比例或档位不受表支持时返回 None；缺项先从默认尺寸推导，再使用
    传入的默认值，最终退回 1K 和 1:1。
    """
    if intent.exact_size:
        return intent.exact_size

    resolution = str(intent.resolution or "").strip().upper()
    if intent.resolution and resolution not in GPT_IMAGE_2_SIZE_MAP:
        return None
    if resolution not in GPT_IMAGE_2_SIZE_MAP:
        resolution = resolution_from_size(default_size)
    if resolution not in GPT_IMAGE_2_SIZE_MAP:
        resolution = default_resolution.upper()
    if resolution not in GPT_IMAGE_2_SIZE_MAP:
        resolution = "1K"

    aspect_ratio = str(intent.aspect_ratio or "").strip()
    if intent.aspect_ratio and aspect_ratio not in GPT_IMAGE_2_SIZE_MAP[resolution]:
        return None
    if not aspect_ratio:
        aspect_ratio = aspect_ratio_from_size(default_size)
    if not aspect_ratio:
        aspect_ratio = default_aspect_ratio
    if aspect_ratio not in GPT_IMAGE_2_SIZE_MAP[resolution]:
        aspect_ratio = "1:1"

    return GPT_IMAGE_2_SIZE_MAP[resolution][aspect_ratio]


RATIO_SIZE_TABLE = GPT_IMAGE_2_SIZE_MAP


def size_from_ratio_and_resolution(
    aspect_ratio: str | None,
    resolution: str | None = None,
    *,
    default_size: str | None = None,
) -> str | None:
    """供应商未列尺寸时，按内置表将比例和档位组合映射为像素尺寸。

    比例为空或不在表中时返回 None；档位无效时先从默认尺寸推导，再退回 1K。
    """
    ratio = str(aspect_ratio or "").strip()
    if not ratio:
        return None
    tier = str(resolution or "").strip().upper()
    if tier not in RATIO_SIZE_TABLE:
        tier = resolution_from_size(default_size) or ""
    if tier not in RATIO_SIZE_TABLE:
        tier = "1K"
    return RATIO_SIZE_TABLE.get(tier, {}).get(ratio)


def select_allowed_size(
    intent: OutputIntent,
    allowed_sizes: list[str] | tuple[str, ...],
    *,
    default_size: str | None = None,
) -> str | None:
    """在供应商有效尺寸列表中，按比例及目标长边选择最接近项。

    列表有效项为空时返回 None；否则显式具体尺寸直接返回，不在此验证成员资格。
    显式比例没有匹配项时返回 None；仅默认比例不匹配时仍可从全列表选择。
    候选按长边距离优先、面积距离次优先，同分时保持原列表先后。
    """
    normalized_sizes = [
        normalized
        for item in allowed_sizes
        if (normalized := _normalize_exact(item)) is not None
    ]
    if not normalized_sizes:
        return None
    if intent.exact_size:
        return intent.exact_size

    desired_ratio = intent.aspect_ratio or aspect_ratio_from_size(default_size)
    candidates = normalized_sizes
    if desired_ratio:
        same_ratio = [
            size
            for size in normalized_sizes
            if aspect_ratio_from_size(size) == desired_ratio
        ]
        if same_ratio:
            candidates = same_ratio
        elif intent.aspect_ratio:
            return None

    resolution_targets = {"1K": 1024, "2K": 2048, "4K": 4096}
    target_edge = resolution_targets.get(str(intent.resolution or "").upper())
    if target_edge is None:
        normalized_default = _normalize_exact(default_size)
        if normalized_default:
            width_text, height_text = normalized_default.split("x", 1)
            target_edge = max(int(width_text), int(height_text))
        else:
            target_edge = 1024

    def distance(size: str) -> tuple[int, int]:
        """返回候选长边距离与面积距离，供最小值选择使用。"""
        width_text, height_text = size.split("x", 1)
        width = int(width_text)
        height = int(height_text)
        return abs(max(width, height) - target_edge), abs(
            width * height - target_edge**2
        )

    return min(candidates, key=distance)
