"""随机自拍素材选择与最近素材记录（0.11.0 起）。

旧做法按一天中的五个时段切换服装和场景，容易让自拍像固定排班。
本模块改为调用 roll 时重新抽样，各分类独立按概率决定是否参与。
调用方开启随机素材后，可为自拍、人物改图和自拍视频重新选择素材。
抽样不根据时钟；时间戳只记录状态更新时间。

每个分类保留最近两个不同素材 ID；有其他候选时，优先避开这些素材。
用户文本关键词命中或调用方明确跳过的分类，本次不参与随机选择。
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .studio import CATEGORIES, Fragment, category_label

logger = logging.getLogger(__name__)

STATE_FILE = "dice.json"
VERSION = 2

# 每个分类对应一个概率滑块；键的顺序也是页面的展示顺序。
CHANCE_FIELDS: dict[str, str] = {
    category: f"random_chance_{category}" for category in CATEGORIES
}

# 默认概率偏重服装、场景和头发等人物细节，画风与道具只偶尔加入。
# 待分类素材默认不参与，等用户整理到明确分类后再按对应概率抽取。
DEFAULT_CHANCES: dict[str, int] = {
    "style": 20,
    "hair": 40,
    "clothing": 60,
    "scene": 60,
    "action": 40,
    "expression": 0,
    "camera": 20,
    "item": 20,
    "unclassified": 0,
}

# 每类保留最近两个素材 ID，有其他候选时暂时避开它们。
COOLDOWN = 2

# 用关键词粗略识别用户已指定的分类；命中后，本次随机选择跳过该分类。
CONCERN_WORDS: dict[str, tuple[str, ...]] = {
    "style": (
        "画风", "风格", "水彩", "油画", "二次元", "动漫", "写实", "素描",
        "像素", "插画", "国风", "复古", "黑白", "胶片", "电影感", "赛博",
    ),
    "clothing": (
        "穿", "衣服", "服装", "上衣", "裙", "裤", "外套", "毛衣", "卫衣",
        "衬衫", "t恤", "制服", "睡衣", "泳衣", "泳装", "西装", "旗袍",
        "汉服", "校服", "背心", "风衣", "大衣", "袜", "鞋", "帽", "围巾",
        "手套", "打扮",
    ),
    "scene": (
        "场景", "地点", "地方", "背景", "教室", "海边", "沙滩", "公园",
        "街头", "咖啡", "卧室", "床", "浴室", "厨房", "图书", "车站",
        "天台", "雨", "雪", "森林", "商场", "办公", "地铁", "泳池",
        "花园", "房间", "客厅", "阳台", "楼梯", "窗外",
    ),
    "hair": (
        "发型", "头发", "刘海", "马尾", "丸子头", "短发", "长发", "卷发",
        "直发", "编发", "发色", "披发", "扎",
    ),
    "action": (
        "动作", "姿势", "坐着", "躺", "站着", "蹲", "比耶", "挥手",
        "托腮", "抱", "跑", "跳", "转身", "低头", "抬头", "伸懒腰",
        "回头", "靠", "趴", "举",
    ),
    "expression": (
        "表情", "神情", "微笑", "大笑", "笑容", "严肃", "惊讶",
        "嘟嘴", "皱眉", "害羞", "眨眼",
    ),
    "camera": (
        "机位", "角度", "视角", "镜头", "仰拍", "俯拍", "俯视", "仰视",
        "平视", "特写", "近景", "中景", "远景", "半身", "全身", "构图",
    ),
    "item": (
        "物品", "道具", "拿着", "手里", "杯子", "相机", "手机", "书",
        "花", "伞", "吉他", "耳机", "包", "玩偶", "抱枕", "气球",
    ),
    "unclassified": ("待分类",),
}


def allowed_categories(value: list[str] | None) -> frozenset[str] | None:
    """None keeps the legacy roll; an empty set disables automatic picks."""
    if value is None or value == ["all"]:
        return None
    if not isinstance(value, list) or any(not isinstance(v, str) or v not in CATEGORIES for v in value):
        raise ValueError(
            'studio_random 请填分类数组（' + '、'.join(CATEGORIES) + '），'
            '不自动抽取填 []，全部允许请单独填 ["all"]。'
        )
    return frozenset(value)


def chances(section: Mapping[str, Any] | None) -> dict[str, int]:
    """读取各分类概率，缺省使用默认值，并限制到 0–100。"""
    values = section if isinstance(section, Mapping) else {}
    out: dict[str, int] = {}
    for category in CATEGORIES:
        fallback = DEFAULT_CHANCES.get(category, 0)
        raw = values.get(CHANCE_FIELDS[category])
        number = _percent(raw, fallback)
        out[category] = number
    return out


def _percent(raw: Any, fallback: int) -> int:
    """将配置转为 0–100 的整数概率；布尔值对应 100 或 0。"""
    if raw is None:
        return max(0, min(100, fallback))
    if isinstance(raw, bool):
        return 100 if raw else 0
    try:
        number = int(float(str(raw).strip()))
    except (TypeError, ValueError):
        return max(0, min(100, fallback))
    return max(0, min(100, number))


def concerns(text: str) -> set[str]:
    """返回文本关键词命中的分类，供本次抽样避让。"""
    body = str(text or "").lower()
    if not body:
        return set()
    return {
        category
        for category, words in CONCERN_WORDS.items()
        if any(word in body for word in words)
    }


@dataclass(frozen=True)
class Pick:
    """记录一次选中的素材，字段与页面使用的数据结构一致。"""

    id: str
    name: str
    category: str

    def to_dict(self) -> dict[str, Any]:
        """返回素材标识、名称、分类及中文分类名。"""
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "label": category_label(self.category),
        }


def _recent(raw: Any) -> dict[str, list[str]]:
    """整理各分类最近素材 ID，跳过非列表或元组项以及空值。"""
    out: dict[str, list[str]] = {}
    if not isinstance(raw, Mapping):
        return out
    for key, value in raw.items():
        if not isinstance(value, (list, tuple)):
            continue
        out[str(key)] = [str(entry) for entry in value if str(entry or "").strip()]
    return out


def _resolve(raw: Any, items: Sequence[Fragment]) -> list[Fragment] | None:
    """按保存顺序将 ID 解析成当前素材；记录无效或任一素材已删除时返回 None。"""
    if not isinstance(raw, list):
        return None
    if not raw:
        return []
    shelf = {item.id: item for item in items}
    out: list[Fragment] = []
    for row in raw:
        if not isinstance(row, Mapping):
            return None
        item = shelf.get(str(row.get("id") or ""))
        if item is None:
            return None
        out.append(item)
    return out


class Dice:
    """按图片重新抽样，并用每类最近素材记录减少重复。"""

    def __init__(self, data_dir: Path | str | None):
        """保存可选数据目录；未提供目录时不持久化随机状态。"""
        self._data_dir = Path(data_dir) if data_dir else None

    @property
    def path(self) -> Path | None:
        """返回 studio 下的状态文件路径；无数据目录时返回 None。"""
        if self._data_dir is None:
            return None
        return self._data_dir / "studio" / STATE_FILE

    # -- 状态存储 ------------------------------------------------------

    def _read(self) -> dict[str, Any]:
        """读取 JSON 状态；文件缺失、损坏或结构不是映射时返回空字典。"""
        path = self.path
        if path is None or not path.is_file():
            return {}
        try:
            raw = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("[aiimg] 随机素材状态读不出来，这一张重新抽：%s", exc)
            return {}
        return dict(raw) if isinstance(raw, Mapping) else {}

    def _write(self, state: Mapping[str, Any]) -> None:
        """先写临时 JSON 再替换状态文件；无目录时跳过，I/O 错误只记警告。"""
        path = self.path
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + ".tmp")
            temp.write_text(
                json.dumps(state, ensure_ascii=False, indent=2), "utf-8"
            )
            temp.replace(path)
        except OSError as exc:
            logger.warning("[aiimg] 随机素材状态写不进去：%s", exc)

    # -- 随机选择 ------------------------------------------------------

    def roll(
        self,
        items: Iterable[Fragment],
        *,
        chances: Mapping[str, int] | None = None,
        text: str = "",
        skip: Iterable[str] = (),
        rng: random.Random | None = None,
    ) -> list[Fragment]:
        """为本张图重新按分类概率抽样，跳过指定分类并尽量避开最近素材。"""
        shelf = [item for item in items if item.category in CATEGORIES]
        dice = rng if rng is not None else random.Random()
        odds = dict(chances) if chances is not None else dict(DEFAULT_CHANCES)
        pools: dict[str, list[Fragment]] = {}
        for item in shelf:
            pools.setdefault(item.category, []).append(item)
        blocked = {str(name) for name in (skip or ()) if str(name or "").strip()}
        blocked |= concerns(text)
        state = self._read()
        recent = _recent(state.get("recent"))
        picks: list[Fragment] = []
        for category in CATEGORIES:
            if category in blocked:
                continue
            pool = pools.get(category) or []
            if not pool:
                continue
            chance = _percent(odds.get(category), 0)
            if chance <= 0 or dice.randrange(100) >= chance:
                continue
            history = recent.get(category) or []
            cold = history[-COOLDOWN:] if COOLDOWN > 0 else []
            fresh = [item for item in pool if item.id not in cold]
            bag = fresh or pool
            picks.append(bag[dice.randrange(len(bag))])
        for item in picks:
            history = [
                ident for ident in (recent.get(item.category) or [])
                if ident != item.id
            ]
            history.append(item.id)
            recent[item.category] = history[-COOLDOWN:] if COOLDOWN > 0 else history
        self._write({
            "version": VERSION,
            "picks": [
                {"id": item.id, "name": item.name, "category": item.category}
                for item in picks
            ],
            "recent": recent,
            "updated_at": int(time.time()),
        })
        logger.info(
            "[aiimg] 随机素材：%s",
            "、".join(item.name for item in picks) or "空",
        )
        return picks

    def snapshot(self, items: Iterable[Fragment]) -> dict[str, Any]:
        """返回页面用的最近选择快照；缺失素材时标记未就绪，不重新抽样。"""
        shelf = [item for item in items if item.category in CATEGORIES]
        state = self._read()
        kept = _resolve(state.get("picks"), shelf)
        rows = [
            {"id": item.id, "name": item.name, "category": item.category,
             "label": category_label(item.category)}
            for item in (kept or ())
        ]
        return {
            "ready": kept is not None,
            "updated_at": int(state.get("updated_at") or 0),
            "picks": rows,
        }
