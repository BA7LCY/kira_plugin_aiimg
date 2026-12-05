"""具名人物参考、原话出镜选择和任务拥有的临时参考图管理。"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .logbook import get_logger

logger = get_logger("people")

MAX_PEOPLE = 4
MAX_IMAGES_PER_PERSON = 2
MAX_TOTAL_REFERENCES = 10
GROUP_WORDS = (
    "合影", "合照", "合个影", "同框", "一起拍", "一起出镜",
    "我们俩", "我们两个", "我俩", "咱俩",
)


def _normalize_name(name: object) -> str:
    """将名字转换为去空白、大小写折叠后的身份匹配键。"""
    return "".join(str(name or "").split()).casefold()


def clean_person_name(name: object, *, allow_empty: bool = False) -> str:
    """去除名字中的空白，再校验长度、有效字符、控制字符和保留名。

    allow_empty 只允许清理后为空的名字；非空名字仍需通过全部检查。
    """
    if not isinstance(name, str):
        raise ValueError("人物名字必须是字符串")
    clean = "".join(name.split())
    if not clean and allow_empty:
        return ""
    if not 1 <= len(clean) <= 40 or not any(char.isalnum() for char in clean):
        raise ValueError("人物名字需为 1 至 40 个字，且不能只含符号或空白")
    if any(unicodedata.category(char).startswith("C") for char in clean):
        raise ValueError("人物名字不能包含控制字符")
    if clean.casefold() in {"self", "me"}:
        raise ValueError("self 和 me 是保留人物名，请使用其他名字")
    return clean


def clean_user_id(value: object) -> str:
    """校验用户 ID 为字符串并去首尾空白；None 转为空串。"""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("用户 ID 必须是字符串")
    return value.strip()


def clean_allowed_senders(value: object) -> list[str]:
    """校验字符串列表，拒绝清理后为空的 ID，并按原顺序去重。"""
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError("允许使用的用户 ID 必须是字符串列表")
    cleaned: list[str] = []
    for item in value:
        item = item.strip()
        if not item:
            raise ValueError("允许使用的用户 ID 不能包含空字符串")
        if item not in cleaned:
            cleaned.append(item)
    return cleaned


def user_ids_match(left: object, right: object) -> bool:
    """裸 ID 可匹配 adapter:ID 的末段；两边都带适配器时必须完整相等。"""
    first, second = clean_user_id(left), clean_user_id(right)
    if not first or not second:
        return False
    if first == second:
        return True
    if ":" in first and ":" in second:
        return False
    qualified, bare = (first, second) if ":" in first else (second, first)
    adapter, separator, identifier = qualified.partition(":")
    return bool(separator and adapter and identifier == bare)


@dataclass
class PersonPhoto:
    """一张具名参考照片及其本人 ID、允许使用名单和来源元数据。"""

    name: str
    file: Path
    source: str = "upload"
    user_id: str = ""
    allowed_senders: list[str] = field(default_factory=list)


@dataclass
class PersonRef:
    """本次已解析人物的名字、参考路径列表和身份来源。"""

    name: str
    photos: list[Path]
    source: str = "named"


@dataclass
class PersonLibrary:
    """内存中的具名人物照片与机器人参考图，提供已有的绑定和许可查询。"""

    photos: list[PersonPhoto] = field(default_factory=list)
    persona: Path | None = None

    def _group(self, name: str) -> list[PersonPhoto]:
        """按去空白和大小写折叠后的名字取同名照片组。"""
        key = _normalize_name(name)
        return [photo for photo in self.photos if _normalize_name(photo.name) == key]

    def _metadata(self, name: str) -> tuple[str, list[str]]:
        """读取同名组共有的本人 ID 和许可名单；缺组或元数据冲突时报错。"""
        group = self._group(name)
        if not group:
            raise ValueError(f"没有名为「{name}」的人物，请检查人物库名字")
        owners = [clean_user_id(photo.user_id) for photo in group]
        allowed = [clean_allowed_senders(photo.allowed_senders) for photo in group]
        if any(owner != owners[0] for owner in owners[1:]) or any(
            set(items) != set(allowed[0]) for items in allowed[1:]
        ):
            raise ValueError(f"人物「{group[0].name}」的共享元数据冲突，请先在人物库修正")
        return owners[0], allowed[0]

    def add(
        self, name: str, file: Path, *, user_id: str = "", allowed_senders: list[str] | None = None
    ) -> None:
        """向内存人物组加入参考路径，保持同名组的身份和许可元数据一致。

        每人最多两张；拒绝跨人物重复绑定本人 ID 或重复使用同一路径。
        不在此复制图片文件或保存人物库配置。
        """
        clean = clean_person_name(name)
        owner = clean_user_id(user_id)
        group = self._group(clean)
        if len(group) >= MAX_IMAGES_PER_PERSON:
            raise ValueError(f"人物「{clean}」最多只能绑定 2 张参考图")
        allowed = clean_allowed_senders(allowed_senders) if allowed_senders is not None else None
        if group:
            current_owner, current_allowed = self._metadata(clean)
            if owner and owner != current_owner:
                raise ValueError(f"人物「{clean}」的本人用户 ID 冲突，请统一同名人物元数据")
            if allowed is not None and set(allowed) != set(current_allowed):
                raise ValueError(f"人物「{clean}」的允许使用名单冲突，请统一同名人物元数据")
            clean, owner = group[0].name, current_owner
            allowed = current_allowed
        for photo in self.photos:
            if _normalize_name(photo.name) != _normalize_name(clean) and user_ids_match(photo.user_id, owner):
                raise ValueError(f"用户 ID {owner} 已绑定「{photo.name}」，一个 ID 只能绑定一个人物")
        target = Path(file)
        if any(photo.file == target for photo in self.photos):
            raise ValueError("同一张参考图不能重复绑定或绑定给不同人物")
        self.photos.append(PersonPhoto(clean, target, user_id=owner, allowed_senders=list(allowed or [])))

    def named_photos(self, name: str) -> list[Path]:
        """取同名人物的参考路径，并核对照片数量和共享元数据，不检查磁盘文件。"""
        group = self._group(name)
        if len(group) > MAX_IMAGES_PER_PERSON:
            raise ValueError(f"人物「{name}」超过 2 张参考图，请先整理人物库")
        if group:
            self._metadata(name)
        return [Path(photo.file) for photo in group]

    def all_names(self) -> list[str]:
        """按首次登记顺序返回去重的人物显示名。"""
        names: dict[str, str] = {}
        for photo in self.photos:
            names.setdefault(_normalize_name(photo.name), photo.name)
        return list(names.values())

    def person_by_user_id(self, user_id: str) -> str | None:
        """按本人 ID 解析唯一人物；裸 ID 匹配多个人物时同样按歧义报错。"""
        key = clean_user_id(user_id)
        if not key:
            return None
        matches = {
            _normalize_name(photo.name): photo.name
            for photo in self.photos
            if user_ids_match(photo.user_id, key)
        }
        if len(matches) > 1:
            raise ValueError(f"本人用户 ID {key} 对应多个不同人物，请使用 adapter:ID 并修正唯一绑定")
        if not matches:
            return None
        name = next(iter(matches.values()))
        self._metadata(name)
        return self._group(name)[0].name

    def is_allowed(self, name: str, user_id: str) -> bool:
        """按现有共享规则判断用户能否使用人物，元数据冲突时返回 False。

        允许名单非空时按名单匹配；名单为空且本人 ID 非空时回退到本人 ID。
        """
        if not self._group(name):
            return False
        try:
            owner, allowed = self._metadata(name)
            return any(user_ids_match(sender, user_id) for sender in (allowed or ([owner] if owner else [])))
        except ValueError:
            return False


def _compact(text: str) -> tuple[str, list[int]]:
    """去空白并折叠大小写，同时保留每个结果字符对应的原文位置。"""
    chars: list[str] = []
    positions: list[int] = []
    for index, char in enumerate(text):
        if not char.isspace():
            folded = char.casefold()
            chars.extend(folded)
            positions.extend([index] * len(folded))
    return "".join(chars), positions


def _hit_spans(text: str, name: str) -> list[tuple[int, int]]:
    """查找名字的全部命中区间，包括重叠匹配，并映射回原文位置。"""
    source, positions = _compact(text)
    key = _normalize_name(name)
    spans: list[tuple[int, int]] = []
    start = 0
    while key:
        found = source.find(key, start)
        if found < 0:
            break
        spans.append((positions[found], positions[found + len(key) - 1] + 1))
        start = found + 1
    return spans


# 单字人物名需要这些出镜词或相邻语法，减少普通文字中的误命中。
_SINGLE_CHAR_ACTIONS = (
    "出镜", "入镜", "合影", "合照", "自拍", "肖像", "照片", "写真", "人像", "生活照",
)
_SINGLE_CHAR_VERBS = "让给请把帮叫"


def _single_char_hits(text: str, char: str) -> list[tuple[int, int]]:
    """结合连接词、所属词和出镜语法匹配单字名，拒绝嵌在 ASCII 标识符中的单字。"""
    hits: list[tuple[int, int]] = []
    for start, end in _hit_spans(text, char):
        before, after = text[:start].rstrip(), text[end:].lstrip()
        if char.isascii() and (
            (before and re.match(r"[A-Za-z0-9_]", before[-1]))
            or (after and re.match(r"[A-Za-z0-9_]", after[0]))
        ):
            continue
        casting = after.startswith(_SINGLE_CHAR_ACTIONS) or (
            bool(before)
            and before[-1] in _SINGLE_CHAR_VERBS
            and after[:1] in "画拍站坐来"
        )
        if (before and before[-1] in "和跟与") or after.startswith("的") or casting:
            hits.append((start, end))
    return hits


def _name_hits(library: PersonLibrary, text: str) -> list[tuple[int, str]]:
    """优先为长名字占用全部命中区间，再按各名字首次出现位置排序。"""
    occupied: list[tuple[int, int]] = []
    first_hits: list[tuple[int, str]] = []
    for name in sorted(library.all_names(), key=lambda value: len(_normalize_name(value)), reverse=True):
        spans = _hit_spans(text, name) if len(name) >= 2 else _single_char_hits(text, name)
        accepted: list[int] = []
        for start, end in spans:
            if any(start < high and low < end for low, high in occupied):
                continue
            occupied.append((start, end))
            accepted.append(start)
        if accepted:
            first_hits.append((min(accepted), name))
    return sorted(first_hits, key=lambda item: item[0])


def match_names(library: PersonLibrary, text: str) -> list[str]:
    """先预留长名字的全部命中，再按首次出现顺序返回人物名。"""
    return [name for _position, name in _name_hits(library, str(text or ""))]


def index_line(names: Sequence[str], *, limit: int = 20) -> str:
    """把人物库名字拼成一行提示，空库返回空串。

    只发显示名，不发用户 ID、权限和文件路径；超过上限时只提示还有几位。
    """
    shown = [str(name).strip() for name in names if str(name).strip()]
    if not shown:
        return ""
    head = "、".join(shown[:limit])
    extra = len(shown) - limit
    tail = f"，另有 {extra} 位没列出" if extra > 0 else ""
    return (
        f"人物库里有：{head}{tail}。"
        "用户提到这些名字时，用 edit_image 的 people 填准名字，不要只用文字描述长相。"
    )


_REQUEST_FOR_ME = r"(?:给|帮|为)我(?:画|拍|生成)(?:一|几|两|[0-9]+)?(?:幅|张)?(?:照片|写真|肖像|人像|生活照|照)"
_ME_PATTERNS = (
    r"我(?:和|跟|与|以及|、)",
    r"(?:和|跟|与)我(?!们)",
    r"(?:我们(?:俩|两个)?|我俩|咱俩)",
    r"(?:画|拍)(?:一下|一拍)?我(?!们|的)",
    _REQUEST_FOR_ME,
    r"我的(?:自拍|照片|写真|肖像|人像|生活照)",
    r"(?:^|[，。！？!?；;])我(?:想|要)?(?:在|到|去)[^，。！？!?；;]{1,24}?拍(?:一)?张"
    r"(?=$|[，。！？!?；;]|(?:人像|写真|肖像|独照|个人照|照|看看)(?:$|[，。！？!?；;]))",
    r"(?:让|把)我(?:入镜|出镜|画|拍|站|坐)",
    r"(?<![A-Za-z0-9_])me(?![A-Za-z0-9_])",
)
_SELF_PATTERNS = (
    r"你(?:和|跟|与|以及|、)",
    r"(?:和|跟|与)你(?!们)",
    r"你的(?:自拍|照片|写真|肖像|人像|生活照)",
    r"(?:给|帮|为)你(?:画|拍)(?:一|几|两|[0-9]+)?(?:幅|张)?(?:照片|写真|肖像|人像|照)",
    r"(?<![A-Za-z0-9_])self(?![A-Za-z0-9_])",
)


def _mention_position(text: str, patterns: Sequence[str]) -> int | None:
    """返回各提及模式的最早匹配起点，没有匹配时返回 None。"""
    positions = [match.start() for pattern in patterns for match in re.finditer(pattern, text, re.I)]
    return min(positions) if positions else None


def _has_group(text: str) -> bool:
    """判断文字是否包含已有的合影关键词。"""
    return any(word in text for word in GROUP_WORDS)


_LEAD_IN_WORDS = (
    "请|麻烦|帮我|给我|为我|重新|重拍|再|另外|换个|换一种|一张|新的|一幅|张|来|画|拍|生成|做|整|弄|让|把"
)
_CALL_WORDS = "用|通过|借助|调用|使用"
_CAST_VERBS = "一起|在|穿|站|坐|开心|微笑|的|拍|画|生成"
_FRAME_WORDS = "重新|重拍|新的|另外|换个|换一种|再来|一次|场景|照片|合影|合照"
_LIBRARY_SOURCE = r"人物(?:参考)?库(?:里[面头]?|中|内)?(?:的|[:：])?"
_GROUP_EXPR = "|".join(map(re.escape, GROUP_WORDS))
_CAST_ACTION = re.compile(rf"画|拍|生成|出镜|入镜|同框|写真|人像|肖像|独照|{_GROUP_EXPR}")
_CAST_QUERY = re.compile(r"(?:有哪些|有什么|有谁|怎么看|怎么设置|列出|列一下|清单|查看|查询)")
_CAST_NEGATED = re.compile(r"(?:不用|别用|不使用|不要用|不需要)人物(?:参考)?库|不(?:要)?(?:出镜|入镜|同框|合影|合照)")
_FICTIONAL_CAST = re.compile(r"虚构|原创角色|(?:名叫|叫做).{1,24}(?:的角色|的人物)")
_NAMED_CAST = re.compile(rf"同框|出镜|入镜|独照|写真|肖像|人像|一起(?:拍|照)|{_GROUP_EXPR}")
_NAME_QUOTES = "“”‘’「」『』\"'"
_EXPLICIT_ME = tuple(pattern for pattern in _ME_PATTERNS if pattern != _REQUEST_FOR_ME)


def wants_own_portrait(text: str) -> bool:
    """明确要求本人单独出镜时，不把它当作机器人的自拍。"""
    source, _positions = _compact(str(text or ""))
    return (
        not _has_group(source)
        and not _CAST_NEGATED.search(source)
        and _mention_position(source, _EXPLICIT_ME) is not None
        and _mention_position(source, _SELF_PATTERNS) is None
    )


def has_cast_cue(text: str) -> bool:
    """在没有拍摄或出镜线索的轮次，不为识别库名读取人物索引。"""
    return bool(_CAST_ACTION.search(str(text or "")))


def has_cast_intent(library: PersonLibrary | None, text: str) -> bool:
    """仅判定本轮是否需要人物参考图，不解析授权或挑选参考文件。"""
    source, _positions = _compact(str(text or ""))
    # 不把问人物库、虚构角色、文本里的猫狗合影当成真实人物出镜。
    for clause in re.split(r"[，。！？!?；;]", source):
        if not _CAST_ACTION.search(clause) or _CAST_QUERY.search(clause) or _CAST_NEGATED.search(clause):
            continue
        if re.search(_LIBRARY_SOURCE, clause) or _mention_position(clause, _EXPLICIT_ME + _SELF_PATTERNS) is not None:
            return True
        if library is not None and not _FICTIONAL_CAST.search(clause):
            if _NAMED_CAST.search(clause) and match_names(library, clause):
                return True
            if any(re.search(rf"(?:画|拍|让|把)(?:一张|张|一幅)?[{_NAME_QUOTES}]*{re.escape(_normalize_name(name))}"
                             rf"[{_NAME_QUOTES}]*(?:$|在|穿|坐|站|的(?:照片|写真|肖像|人像|独照))", clause)
                   for name in library.all_names()):
                return True
    return False


_SELF_PORTRAIT = re.compile(
    r"自拍|自拍照|对镜自拍|"
    r"(?:换成|变成|扮成|当作|替代|代替|作为)你(?:自己|本人)?|"
    r"你(?:自己|本人)(?:出镜|入镜|上场|来拍)"
)
# 「画一个爱自拍的女孩」「自拍照风格的美女」都是画别人，不是在要我自己出镜。
_NEW_SUBJECT = re.compile(r"(?:画|生成|出)(?:一个|一位|一名|一只|一条|两只|两个)|自拍照?(?:片)?(?:的)?(?:风格|风)")


def wants_person_reference(library: PersonLibrary | None, text: str) -> bool:
    """本轮必须借人设或人物库参考图才做得到，纯文生图做不到。"""
    source, _positions = _compact(str(text or ""))
    if _CAST_QUERY.search(source) or _CAST_NEGATED.search(source):
        return False
    if has_cast_intent(library, source):
        return True
    if _SELF_PORTRAIT.search(source) is None:
        return False
    return _NEW_SUBJECT.search(source) is None


def _strip_lead_in(piece: str) -> str:
    """最多六轮剥离人物名前的命令引导词，例如「用 aiimg 给我」。"""
    text = str(piece or "").strip()
    for _round in range(6):
        before = text
        text = re.sub(rf"^(?:{_LEAD_IN_WORDS})+", "", text)
        text = re.sub(rf"^(?:{_CALL_WORDS})[A-Za-z0-9_.\-/]*", "", text)
        text = re.sub(rf"^(?:{_LEAD_IN_WORDS})+", "", text)
        if text == before:
            break
    return text.strip()


def _looks_like_a_name(token: str) -> bool:
    """为未知人物启发式检查筛选短中文候选，排除字母数字、场景词和命令标记。"""
    if re.search(r"[A-Za-z0-9]", token):
        return False
    if len(token) > 8:
        return False
    if re.search(_FRAME_WORDS, token):
        return False
    return not re.search(r"[给帮请用让把画拍生成插件工具消息图片照片]", token)


def _check_unknown_mentions(library: PersonLibrary, text: str) -> None:
    """只在带合影词和人物连接词的高置信句式中检查未登记的人物候选。"""
    known = {_normalize_name(name) for name in library.all_names()}
    aliases = {"我", "你", "me", "self", "我们", "我们俩", "我们两个", "我俩", "咱俩"}

    def check(token: str, *, exact: bool = False) -> None:
        """显式库名必须准确；无来源说明的候选仍按原启发式判断。"""
        token = (token if exact else _strip_lead_in(token)).strip(_NAME_QUOTES)
        if not token or token in aliases or _normalize_name(token) in known:
            return
        if not exact and (
            any(token.startswith(name) or token.endswith(name) for name in known)
            or any(token.endswith(alias) for alias in aliases)
            or not _looks_like_a_name(token)
        ):
            return
        shown = token[:40] + ("…" if len(token) > 40 else "")
        close = [name for name in library.all_names() if token in name or name in token]
        hint = f"；库里相近的是：{'、'.join(close[:5])}" if close else ""
        raise ValueError(
            f"没有认出人物「{shown}」，请先在人物库绑定这个名字，或改用已配置的准确名字{hint}"
        )

    for quoted in re.finditer(rf"{_LIBRARY_SOURCE}[{_NAME_QUOTES}]([^{_NAME_QUOTES}]+)[{_NAME_QUOTES}]", text):
        check(quoted[1], exact=True)

    for clause in re.split(r"[，。！？!?;；\n]", text):
        if not _has_group(clause):
            continue
        before_group = re.split(_GROUP_EXPR, clause, maxsplit=1)[0]
        if not re.search(r"和|跟|与|以及|还有|、", before_group):
            continue
        pieces = re.split(r"和|跟|与|以及|还有|、", before_group)
        for index, piece in enumerate(pieces):
            if index == 0:
                piece = _strip_lead_in(piece)
            namespace = re.match(_LIBRARY_SOURCE, piece)
            if namespace:
                piece = piece[namespace.end():]
                quoted = re.match(rf"[{_NAME_QUOTES}]([^{_NAME_QUOTES}]+)[{_NAME_QUOTES}]", piece)
                # 引号内的名字整体校验，不在「的」「拍」等字上截断。
                check(quoted[1] if quoted else re.split(_CAST_VERBS, piece, maxsplit=1)[0], exact=True)
            else:
                check(re.split(_CAST_VERBS, piece, maxsplit=1)[0])


def _bound_group_conflict(library: PersonLibrary, names: Sequence[str], user_id: str) -> str:
    """原话只点到本人和本人的库名时，不允许用模型额外添人凑成合影。"""
    bound = library.person_by_user_id(user_id) if user_id and names else None
    if bound and all(_normalize_name(name) == _normalize_name(bound) for name in names):
        return f"你绑定的本人就是「{bound}」，是同一人物。请确认改拍本人独照，或指定另一位一起合影。"
    return ""


def resolve_people(
    library: PersonLibrary,
    text: str,
    *,
    self_ref: Path | None = None,
    user_id: str = "",
    limit: int = MAX_PEOPLE,
    requested: Sequence[str] | None = None,
) -> list[PersonRef]:
    """将原话中的人物要求与工具显式选择合并，返回有序且去重的出镜人物。

    按已有合影规则补全 self 或 me；显式选择不得遗漏原话点名的人物。
    身份缺失、歧义、显式重复或超量时报错，不在此判断人物的共享使用许可。
    """
    try:
        cap = min(MAX_PEOPLE, int(limit))
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("人物数量上限必须是 1 至 4 的整数") from exc
    if cap < 1:
        raise ValueError("人物数量上限必须是 1 至 4 的整数")
    source = str(text or "")
    compact, _positions = _compact(source)
    group = _has_group(compact)
    me_position = _mention_position(compact, _ME_PATTERNS)
    self_position = _mention_position(compact, _SELF_PATTERNS)
    named_hits = _name_hits(library, source)
    _check_unknown_mentions(library, compact)
    if group and me_position is not None and self_position is None:
        conflict = _bound_group_conflict(library, [name for _pos, name in named_hits], user_id)
        if conflict:
            raise ValueError(conflict)
    selected: list[PersonRef] = []

    def resolve(key: str) -> PersonRef:
        """将 self、发言者 me 或准确人物名解析为参考路径，不用其他身份替代。"""
        normalized = _normalize_name(key)
        if normalized == "self":
            photo = self_ref if self_ref is not None else library.persona
            if photo is None:
                raise ValueError("本次需要机器人 self，但尚未设置人设参考图；请先设置参考图，不能用其他人物替代")
            return PersonRef("self", [Path(photo)], "self")
        if normalized == "me":
            name = library.person_by_user_id(user_id)
            if name is None:
                raise ValueError("发言者尚未绑定唯一的本人身份 me，请在人物库填写本人用户 ID；允许使用名单不能代替本人绑定")
            return PersonRef(name, library.named_photos(name), "me")
        matches = [name for name in library.all_names() if _normalize_name(name) == normalized]
        if len(matches) != 1:
            raise ValueError(f"人物「{key}」未配置或存在歧义，请使用人物库中的准确名字（或 self / me）")
        return PersonRef(matches[0], library.named_photos(matches[0]), "named")

    def identity(person: PersonRef) -> str:
        """统一人物去重键：机器人使用 self，其余使用规范化人物名。"""
        return "self" if person.source == "self" else _normalize_name(person.name)

    def append(person: PersonRef, *, strict: bool = False) -> None:
        """按身份键加入人物；重复时通常跳过，strict 模式则报错。"""
        if any(identity(item) == identity(person) for item in selected):
            if strict:
                raise ValueError("同一人物不能通过 me 与名字等不同写法重复加入；可以改拍一人，或指定另一位出镜人物")
            return
        selected.append(person)

    if requested is not None:
        if isinstance(requested, (str, bytes)) or not isinstance(requested, Sequence):
            raise ValueError("people 必须是人物名字字符串列表，可填写 self、me 或准确名字")
        if any(not isinstance(key, str) or not _normalize_name(key) for key in requested):
            raise ValueError("people 里的每个人物必须是非空名字字符串")
        if len(requested) > cap:
            raise ValueError(f"本次选择了 {len(requested)} 位人物，最多 {cap} 位；请明确减少人物后重试")
        for key in requested:
            append(resolve(key), strict=True)
        if group and len(selected) == 1 and selected[0].source == "named":
            partner = resolve("me" if me_position is not None else "self")
            if identity(partner) != identity(selected[0]):
                selected.insert(0, partner)
    else:
        ordered = [(position, name) for position, name in named_hits]
        if me_position is not None:
            ordered.append((source.find("我") if "我" in source else me_position, "me"))
        if self_position is not None:
            ordered.append((source.find("你") if "你" in source else self_position, "self"))
        for _position, key in sorted(ordered, key=lambda item: item[0]):
            append(resolve(key))
        if group and not named_hits:
            append(resolve("self"))
            append(resolve("me"))
            if me_position is None and self_position is None:
                selected.sort(key=lambda item: item.source != "self")
        elif group and len(selected) == 1 and selected[0].source == "named" and me_position is None:
            selected.insert(0, resolve("self"))

    required = [name for _position, name in named_hits]
    if me_position is not None:
        required.append("me")
    if self_position is not None:
        required.append("self")
    actual = {identity(person) for person in selected}
    for key in required:
        if identity(resolve(key)) not in actual:
            raise ValueError(f"出镜人物遗漏了原话明确要求的「{key}」，请补充 people；不能用自拍替代")
    if len(selected) > cap:
        raise ValueError(f"本次需要 {len(selected)} 位人物，最多 {cap} 位；请明确减少人物后重试")
    return selected


def precheck(
    library: PersonLibrary,
    text: str,
    people: list[PersonRef],
    *,
    self_bound: bool,
    user_id: str = "",
) -> tuple[bool, str, list[str]]:
    """供请求发起前离线检查出镜完整性、身份、参考数量和原话要求。

    返回是否通过、失败原因和现有名字列表，不检查磁盘文件或共享授权。
    """
    source, _positions = _compact(str(text or ""))
    names = match_names(library, str(text or ""))
    group = _has_group(source)
    me_required = _mention_position(source, _ME_PATTERNS) is not None
    self_required = _mention_position(source, _SELF_PATTERNS) is not None
    if not group and not names and not me_required and not self_required and not people:
        return True, "", []
    available = (["self"] if self_bound else []) + library.all_names()

    def fail(reason: str) -> tuple[bool, str, list[str]]:
        """将失败原因与现有可列出的名字一起返回。"""
        return False, reason, available

    if not self_bound and not library.all_names() and (group or names):
        return fail("想拍合影需要先上传参考图并绑定人物名字，机器人 self 需要设置人设参考图。")
    try:
        _check_unknown_mentions(library, source)
        identities = ["self" if person.source == "self" else _normalize_name(person.name) for person in people]
        if len(people) > MAX_PEOPLE:
            return fail("合影最多 4 位人物，请明确减少人物后重试。")
        if len(set(identities)) != len(identities):
            return fail("同一人物不能重复出镜，请修正 people。")
        if group and me_required and not self_required:
            conflict = _bound_group_conflict(library, names, user_id)
            if conflict:
                return fail(conflict)
        if group and len(people) < 2:
            return fail("原请求是合影，至少需要两位明确的出镜人物；请补充 people，不能用单人自拍代替。")
        for person in people:
            if not person.photos or len(person.photos) > MAX_IMAGES_PER_PERSON:
                return fail(f"人物「{person.name}」需要 1 至 2 张参考图，请修正人物库。")
            if person.source == "self":
                if not self_bound:
                    return fail("本次需要 self，但尚未设置机器人参考图。")
            elif not library.named_photos(person.name):
                return fail(f"人物「{person.name}」未配置，请使用人物库准确名字。")
        if any(_normalize_name(name) not in identities for name in names):
            return fail("出镜人物遗漏了原话点名的人物，请补全 people；不能用自拍替代。")
        if me_required:
            me_name = library.person_by_user_id(user_id) if user_id else None
            if not any(person.source == "me" for person in people) and (
                me_name is None or _normalize_name(me_name) not in identities
            ):
                return fail("原话要求 me，但发言者未绑定唯一本人身份或 people 遗漏了本人，请检查本人用户 ID。")
        if self_required and "self" not in identities:
            return fail("原话要求机器人 self，请补充 self 并设置人设参考图。")
    except ValueError as exc:
        return fail(str(exc))
    if not people and (group or names or me_required or self_required):
        return fail("没认出这次要拍谁，请使用人物库准确名字或 self / me。")
    return True, "", []


def trim_references(
    referenced: Sequence[Path], *, max_total: int = MAX_TOTAL_REFERENCES
) -> tuple[list[Path], bool]:
    """按调用方顺序截取参考路径，并返回是否超量，不自行识别人物或用途。

    必要人物的保护取决于调用方安排的优先顺序；本函数只执行列表截取。
    """
    cap = max(1, int(max_total or MAX_TOTAL_REFERENCES))
    return [Path(path) for path in referenced[:cap]], len(referenced) > cap


class TempImageRegistry:
    """按任务清单保存临时副本所有权，共享同一根目录时可在重载后恢复排队图片。"""

    _MANIFEST = ".owned.json"
    _LOCK_DIR = ".locks"
    _OWNER_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
    _RESERVED_OWNERS = {"CON", "PRN", "AUX", "NUL"} | {
        f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10)
    }

    def __init__(self, base_dir: Path | None = None) -> None:
        """准备临时图根目录和进程内锁；不传根目录时新建系统临时目录。"""
        self._base = (Path(base_dir) if base_dir is not None else Path(tempfile.mkdtemp(prefix="aiimg-temp-"))).resolve()
        self._base.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _folder(self, owner: str) -> Path:
        """验证任务 ID 和系统保留名，拒绝链接或越界目录后返回任务路径。"""
        if not isinstance(owner, str) or not self._OWNER_PATTERN.fullmatch(owner) or owner.endswith("."):
            raise ValueError("任务 owner 必须是安全的非空任务 ID，只能包含字母、数字、下划线、点和连字符")
        if owner.split(".", 1)[0].upper() in self._RESERVED_OWNERS:
            raise ValueError("任务 owner 不能使用系统保留目录名")
        folder = self._base / owner
        if folder.is_symlink() or folder.resolve().parent != self._base:
            raise ValueError("任务 owner 目录不能跳出临时图根目录")
        return folder

    def _load(self, owner: str) -> tuple[Path, list[str]]:
        """读取并校验所有权清单；缺清单按空记录，损坏时报错且不清理文件。"""
        folder = self._folder(owner)
        manifest = folder / self._MANIFEST
        if manifest.is_symlink():
            raise ValueError("临时图所有权清单不能是链接")
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return folder, []
        except (OSError, ValueError) as exc:
            raise ValueError(f"任务 {owner} 的临时图所有权清单损坏，未清理任何文件") from exc
        if not isinstance(payload, dict) or payload.get("owner") != owner:
            raise ValueError("临时图任务 owner 与所有权清单不匹配")
        names = payload.get("files")
        if not isinstance(names, list) or any(
            not isinstance(name, str) or not name or name.startswith(".")
            or Path(name).name != name or any(char in name for char in "/\\:")
            for name in names
        ):
            raise ValueError("临时图所有权清单含有无效路径，未清理任何文件")
        return folder, list(dict.fromkeys(names))

    def _save(self, folder: Path, owner: str, names: list[str]) -> None:
        """通过本次唯一临时文件替换保存任务清单，结束时清理该临时文件。"""
        folder.mkdir(parents=True, exist_ok=True)
        temporary = folder / f".owned-{uuid.uuid4().hex}.tmp"
        try:
            temporary.write_text(json.dumps({"owner": owner, "files": names}), encoding="utf-8")
            temporary.replace(folder / self._MANIFEST)
        finally:
            temporary.unlink(missing_ok=True)

    def _owned_file(self, folder: Path, name: str) -> bool:
        """检查清单路径为任务目录内现存的普通文件，而非链接或越界目标。"""
        path = folder / name
        return not path.is_symlink() and path.resolve().parent == folder.resolve() and path.is_file()

    @contextlib.contextmanager
    def _owner_lock(self, owner: str):
        """用文件锁串行化共享同一根目录、同一任务的清单更新。"""
        self._folder(owner)
        folder = self._base / self._LOCK_DIR
        folder.mkdir(parents=True, exist_ok=True)
        handle = (folder / f"{owner}.lock").open("a+b")
        try:
            self._lock_handle(handle, owner)
            yield
        finally:
            try:
                self._unlock_handle(handle)
            finally:
                handle.close()

    @staticmethod
    def _lock_handle(handle, owner: str) -> None:
        """按平台获取非阻塞文件锁，最多重试十秒；Windows 锁首字节，其他平台用 flock。"""
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        deadline = time.monotonic() + 10.0
        while True:
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except OSError:
                if time.monotonic() >= deadline:
                    raise OSError(f"任务 {owner} 的临时图清单正被占用，请稍后重试") from None
                time.sleep(0.05)

    @staticmethod
    def _unlock_handle(handle) -> None:
        """按当前平台释放文件锁，忽略解锁时的 I/O 错误。"""
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass

    def register(self, files: Sequence[Path], owner: str) -> list[Path]:
        """把整批来源复制到任务目录，成功后将新副本加入原有所有权清单。

        失败时尝试回滚新副本；未清理副本尽力写回清单，并透出可重试错误。
        """
        with self._lock, self._owner_lock(owner):
            folder, previous = self._load(owner)
            if not files:
                return []
            folder.mkdir(parents=True, exist_ok=True)
            copies: list[Path] = []
            source: Path | None = None
            try:
                for item in files:
                    source = Path(item)
                    target = folder / f"{uuid.uuid4().hex}-{source.name}"
                    target.touch(exist_ok=False)
                    copies.append(target)
                    shutil.copy2(source, target)
                self._save(folder, owner, previous + [path.name for path in copies])
            except (OSError, ValueError) as exc:
                remaining: list[str] = []
                rollback_errors: list[str] = []
                for path in copies:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError as removing:
                        remaining.append(path.name)
                        rollback_errors.append(str(removing))
                try:
                    if previous or remaining:
                        self._save(folder, owner, previous + remaining)
                    else:
                        (folder / self._MANIFEST).unlink(missing_ok=True)
                except (OSError, ValueError) as saving:
                    rollback_errors.append(f"剩余副本清单保存失败：{saving}")
                try:
                    folder.rmdir()
                except OSError:
                    pass
                detail = "；回滚待重试：" + "；".join(rollback_errors) if rollback_errors else ""
                raise OSError(f"任务 {owner} 复制临时参考图失败（{source}）：{exc}{detail}") from exc
            return copies

    def owners(self) -> list[str]:
        """列出可恢复的任务清单；无清单目录跳过，坏清单保留文件并告警。"""
        with self._lock:
            owners: list[str] = []
            for folder in sorted(self._base.iterdir(), key=lambda path: path.name):
                if (
                    not folder.is_dir()
                    or folder.is_symlink()
                    or folder.name == self._LOCK_DIR
                ):
                    continue
                manifest = folder / self._MANIFEST
                if not manifest.exists() and not manifest.is_symlink():
                    continue
                try:
                    self._load(folder.name)
                except (OSError, ValueError) as exc:
                    logger.warning("任务 %s 的临时图清单不可恢复，保留全部文件：%s", folder.name, exc)
                    continue
                owners.append(folder.name)
            return owners

    def files(self, owner: str) -> list[Path]:
        """返回任务清单中现存的安全副本，包括注册表重载前登记的副本。"""
        with self._lock:
            folder, names = self._load(owner)
            return [folder / name for name in names if self._owned_file(folder, name)]

    def cleanup(self, owner: str, *, files: Sequence[Path] | None = None) -> int:
        """清理本任务清单拥有的安全副本，可用 files 限定本次提交的副本。

        不删除无关文件；未选中或删除失败的有效副本继续保留在清单中。
        没有有效副本后移除本任务清单，并尝试移除空任务目录。
        删除失败时透出可重试错误，无法校验的清单不进入文件清理。
        """
        with self._lock, self._owner_lock(owner):
            folder, names = self._load(owner)
            selected: set[str] | None = None
            if files is not None:
                selected = set()
                for item in files:
                    candidate = Path(item)
                    if candidate.parent.resolve() != folder.resolve():
                        raise ValueError("只能清理本任务清单中的临时副本")
                    selected.add(candidate.name)
            removed = 0
            remaining: list[str] = []
            failure: OSError | None = None
            for name in names:
                if not self._owned_file(folder, name):
                    continue
                if selected is not None and name not in selected:
                    remaining.append(name)
                    continue
                try:
                    (folder / name).unlink()
                    removed += 1
                except OSError as exc:
                    remaining.append(name)
                    failure = exc
            if remaining:
                self._save(folder, owner, remaining)
            else:
                (folder / self._MANIFEST).unlink(missing_ok=True)
                try:
                    folder.rmdir()
                except OSError:
                    pass
            if failure is not None:
                raise OSError(f"任务 {owner} 的临时图未全部清理，可重试：{failure}") from failure
            return removed


    def is_active(self, path: Path) -> bool:
        """确认安全且现存的副本仍登记在任务清单中；路径或清单错误时返回 False。"""
        try:
            candidate = Path(path)
            if candidate.is_symlink() or not candidate.is_file():
                return False
            resolved = candidate.resolve()
            if resolved.parent.parent != self._base:
                return False
            with self._lock:
                folder, names = self._load(resolved.parent.name)
                return resolved.name in names and self._owned_file(folder, resolved.name)
        except (OSError, ValueError, RuntimeError):
            return False

    def shutdown(self) -> None:
        """尽力清理各任务的已登记副本及空清单、空目录，忽略错误，不删除无关文件。"""
        with self._lock:
            if not self._base.exists():
                return
            for folder in list(self._base.iterdir()):
                if (
                    folder.is_dir()
                    and not folder.is_symlink()
                    and folder.name != self._LOCK_DIR
                ):
                    try:
                        self.cleanup(folder.name)
                    except (OSError, ValueError):
                        continue
            try:
                self._base.rmdir()
            except OSError:
                pass
