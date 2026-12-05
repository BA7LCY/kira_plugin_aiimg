"""自拍素材库：素材存放、名字识别、导入导出与可追踪的提示词拼装。

名字匹配与组合只处理传入的本轮文本及素材选择，不读取聊天历史或额外调用模型。
用户点名、工具选择或随机已选素材都能参与组合；不会自动展开整库提示词。
索引行只给分类计数，工具摘要才按需提供素材正文；持久化另有 ID 和时间戳。
"""

from __future__ import annotations

import json
import logging
import re
import stat
import time
import uuid
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

logger = logging.getLogger(__name__)

VERSION = 1
LIBRARY_FILE = "library.json"
# 配图目录里不该被当成配图的名字：索引文件与它的临时文件。
_RESERVED_IMAGE_NAMES = frozenset({LIBRARY_FILE, f"{LIBRARY_FILE}.tmp"})
IMAGE_DIR = "images"

# 九种素材分类；“全部”由页面提供，不是持久化分类。
# 画风、场景、机位、物品属于画面层；发型、衣柜、动作、表情属于人物层。
# 机位与人物动作、表情独立，待分类素材不自动指定人物。
CATEGORIES: tuple[str, ...] = (
    "style",
    "hair",
    "clothing",
    "scene",
    "action",
    "expression",
    "camera",
    "item",
    "unclassified",
)
CATEGORY_LABELS: dict[str, str] = {
    "style": "画风",
    "hair": "发型",
    "clothing": "衣柜",
    "scene": "场景",
    "action": "动作",
    "expression": "表情",
    "camera": "机位",
    "item": "物品",
    "unclassified": "待分类",
}
PICTURE_LEVEL = frozenset({"style", "scene", "camera", "item"})
PERSON_LEVEL = frozenset({"hair", "clothing", "action", "expression"})

# 每条素材可带一张配图，按分类映射成对应的参考图角色。
CATEGORY_ROLES: dict[str, str] = {
    "style": "style",
    "hair": "clothing",
    "clothing": "clothing",
    "scene": "background",
    "action": "pose",
    "expression": "pose",
    "camera": "pose",
    "item": "object",
    "unclassified": "subject",
}

ALIAS_COUNT = 12
DESCRIPTION_LIMIT = 200
# 索引只存名字和大小，不截断合法媒体；保留常量与参数兼容已有调用。
MEDIA_INDEX_LIMIT = 0

# 单字名字容易误命中，只有前后四个字符内出现对应分类词才计入。
# 例如：场景甲 / 甲场景 / 穿b / 3动作；待分类没有可用分类词。
CATEGORY_NOUNS: dict[str, tuple[str, ...]] = {
    "style": ("画风", "风格", "质感", "照片"),
    "hair": ("发型", "头发", "发"),
    "clothing": ("穿", "衣服", "服装", "上衣", "裙", "裤", "外套", "打扮"),
    "scene": ("场景", "地点", "地方", "背景", "场合"),
    "action": ("动作", "姿势", "摆", "做"),
    "expression": ("表情", "神情"),
    "camera": ("机位", "角度", "视角", "镜头", "仰拍", "俯拍", "平视", "构图"),
    "item": ("物品", "道具", "东西", "拿着", "手里", "带着"),
    "unclassified": (),
}
_NOUN_WINDOW = 4
_OWNER_WINDOW = 12

# 这些关键词只表示本轮可能涉及图片或视频，不保证实际生成。
# 上层据此决定是否将素材计数索引加入系统提示词。
USE_WORDS: tuple[str, ...] = (
    "自拍",
    "合影",
    "合照",
    "合个影",
    "同框",
    "拍一张",
    "拍张",
    "拍照",
    "照片",
    "出镜",
    "拍个",
    "写真",
    "证件照",
    "视频",
)

_TRAILING = "，,。.；;、 "


class StudioError(ValueError):
    """供调用方直接展示的素材校验或存储错误，保留原有大白话错误消息。"""


class StudioConflictError(StudioError):
    """导入快照已过期，调用方应仅回收本次未登记配图并提示重新预览。"""


def normalize_category(value: Any) -> str:
    """清理并校验分类键，空值默认待分类；未知分类抛出 StudioError。"""
    key = str(value or "").strip().lower() or "unclassified"
    if key not in CATEGORIES:
        raise StudioError(f"没有「{key}」这个分类")
    return key


def category_label(key: str) -> str:
    """按原键返回中文分类名，未知键显示待分类，不做键的大小写归一化。"""
    return CATEGORY_LABELS.get(str(key or ""), "待分类")


def new_id() -> str:
    """生成 st_ 开头的短 UUID 素材 ID。"""
    return "st_" + uuid.uuid4().hex[:8]


def _clean_name(value: Any, *, field: str = "名字") -> str:
    """去除名字首尾空白并拒绝空名、回车或换行；字段名用于错误提示。"""
    text = str(value or "").strip()
    if not text:
        raise StudioError(f"还没有填{field}")
    if any(ch in text for ch in "\r\n"):
        raise StudioError(f"{field}不能换行")
    return text


def _clean_aliases(value: Any, *, name: str) -> tuple[str, ...]:
    """拆分字符串或读取列表/元组别名，去空、去同名和精确重复，最多保留十二个。"""
    raw: Iterable[Any]
    if isinstance(value, str):
        raw = re.split(r"[\n,，、;；]+", value)
    elif isinstance(value, (list, tuple)):
        raw = value
    else:
        raw = ()
    seen: set[str] = set()
    out: list[str] = []
    for entry in raw:
        text = str(entry or "").strip()
        if not text or text == name or text in seen:
            continue
        seen.add(text)
        out.append(text)
        if len(out) >= ALIAS_COUNT:
            break
    return tuple(out)


def _clean_text(
    value: Any, *, field: str, limit: int | None = None, required: bool = False
) -> str:
    """清理正文首尾空白，limit 不是 None 时才按字符数限制长度。"""
    text = str(value or "").strip()
    if required and not text:
        raise StudioError(f"还没有填{field}")
    if limit is not None and len(text) > limit:
        raise StudioError(f"{field}不要超过 {limit} 个字")
    return text


@dataclass(frozen=True)
class Fragment:
    """一条不可变素材记录，包含名字、别名、分类、提示词、可选配图和时间戳。"""

    id: str
    name: str
    category: str
    prompt: str
    description: str = ""
    aliases: tuple[str, ...] = ()
    image: str = ""
    use_image: bool = False
    created_at: int = 0
    updated_at: int = 0

    @property
    def has_image(self) -> bool:
        """只判断配图路径文本是否非空，不检查文件存在性、格式或读取权限。"""
        return bool(str(self.image or "").strip())

    def names(self) -> tuple[str, ...]:
        """按主名在前、别名在后的顺序返回所有名字，不另行去重。"""
        return (self.name, *self.aliases)

    def to_dict(self) -> dict[str, Any]:
        """转换为保存或页面字段；没有非空配图路径时 use_image 强制为 False。"""
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "prompt": self.prompt,
            "description": self.description,
            "aliases": list(self.aliases),
            "image": self.image,
            "use_image": bool(self.use_image and self.has_image),
            "created_at": int(self.created_at),
            "updated_at": int(self.updated_at),
        }

    def summary(self) -> dict[str, Any]:
        """返回工具使用的简要字段，包含实际提示词；配图仅表示有无，不返回路径。"""
        data: dict[str, Any] = {
            "name": self.name,
            "category": category_label(self.category),
            "prompt": self.prompt,
        }
        if self.description:
            data["description"] = self.description
        if self.aliases:
            data["aliases"] = list(self.aliases)
        if self.has_image:
            data["image"] = True
        return data


def build_fragment(
    data: Mapping[str, Any] | None,
    *,
    item_id: str = "",
    now: int | None = None,
) -> Fragment:
    """清理名字、分类、正文和别名并构造素材，保留已有非零创建时间。

    item_id 优先，缺少 ID 时生成短 ID；now 用于统一更新时间。
    只有配图路径非空时才允许启用 use_image，不检查图片文件本身。
    """
    body = dict(data or {})
    name = _clean_name(body.get("name"))
    category = normalize_category(body.get("category"))
    # 提示词不设字数上限：多长都原样保存，真嫌太长由上游请求体总量兜底。
    prompt = _clean_text(body.get("prompt"), field="提示词", required=True)
    description = _clean_text(
        body.get("description"), field="说明", limit=DESCRIPTION_LIMIT
    )
    aliases = _clean_aliases(body.get("aliases"), name=name)
    image = str(body.get("image") or "").strip()
    use_image = bool(body.get("use_image"))
    stamp = int(now if now is not None else time.time())
    return Fragment(
        id=str(item_id or body.get("id") or "").strip() or new_id(),
        name=name,
        category=category,
        prompt=prompt,
        description=description,
        aliases=aliases,
        image=image,
        use_image=use_image and bool(image),
        created_at=int(body.get("created_at") or stamp),
        updated_at=stamp,
    )

class StudioLibrary:
    """用单份 JSON 保存素材并惰性缓存记录，配图放在摄影棚目录下。"""

    def __init__(self, data_dir: Path | str | None):
        """保存可选数据目录，初始化惰性缓存及完整读取标记；不读写磁盘。"""
        self._data_dir = Path(data_dir) if data_dir else None
        self._items: list[Fragment] | None = None
        # 只有整份库都读懂了，才允许按「没有条目引用」清理配图。
        self._read_ok = False
        # 同一实例内同步读写推进版本，跨 await 的导入必须按快照版本提交。
        self._revision = 0
        self._disk_stamp: tuple[int, int, int, int, int] | None = None
        self._image_root_cache: tuple[Path, tuple[int, int], Path] | None = None
        self._startup_prune_lock = Lock()
        self._startup_prune_stopped = False

    @property
    def root(self) -> Path | None:
        """返回摄影棚根目录路径；未准备数据目录时返回 None，不创建目录。"""
        if self._data_dir is None:
            return None
        return self._data_dir / "studio"

    @property
    def path(self) -> Path | None:
        """返回素材库 JSON 路径或 None，不检查文件是否存在。"""
        root = self.root
        return root / LIBRARY_FILE if root is not None else None

    @property
    def image_dir(self) -> Path | None:
        """返回素材配图目录路径或 None，不创建目录。"""
        root = self.root
        return root / IMAGE_DIR if root is not None else None

    def items(self) -> list[Fragment]:
        """首次访问时读取素材库，后续复用缓存，并返回一份列表副本。"""
        if self._items is None:
            self._items = self._read()
        return list(self._items)

    def reload(self) -> list[Fragment]:
        """重新读取磁盘并替换缓存，返回当前素材列表副本。"""
        self._stop_startup_prune()
        self._items = self._read()
        self._revision += 1
        return self.items()

    def snapshot(self) -> tuple[list[Fragment], int]:
        """同步取得条目副本及版本；调用方须在任何异步等待前取得并用于 CAS。"""
        items = self.items()
        return items, self._revision

    def _read(self) -> list[Fragment]:
        """读取 JSON 并构造素材，跳过非对象行、素材校验失败行和重复 ID。

        只有列表中所有行都成功构造且 ID 不重复时才标记完整，供配图清理判断。
        文件缺失、JSON 不可读或结构不符时按原分支返回空列表。
        """
        self._read_ok = False
        self._disk_stamp = None
        path = self.path
        if path is None or not path.is_file():
            return []
        try:
            before = self._file_stamp(path)
            raw = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError) as exc:
            logger.error("[aiimg] 摄影棚素材库读不出来，先按空库处理：%s", exc)
            return []
        rows = raw.get("items") if isinstance(raw, Mapping) else raw
        if not isinstance(rows, list):
            return []
        out: list[Fragment] = []
        seen: set[str] = set()
        complete = True
        canonical = (
            isinstance(raw, dict) and raw.keys() == {"version", "items"}
            and type(raw["version"]) is int and raw["version"] == VERSION
        )
        for row in rows:
            if not isinstance(row, Mapping):
                complete = False
                continue
            try:
                item = build_fragment(row)
            except StudioError as exc:
                logger.warning("[aiimg] 摄影棚跳过一条读不懂的素材：%s", exc)
                complete = False
                continue
            if item.id in seen:
                complete = False
                continue
            seen.add(item.id)
            out.append(item)
            if canonical and row.get("updated_at") == item.updated_at:
                normalized = item.to_dict()
                canonical = row == normalized and all(
                    type(row[key]) is type(value) for key, value in normalized.items()
                )
            else:
                canonical = False
        self._read_ok = complete
        if complete and canonical and before == self._file_stamp(path):
            self._disk_stamp = before
        return out

    @staticmethod
    def _file_stamp(path: Path) -> tuple[int, int, int, int, int] | None:
        """文件被外部替换或修改后，不再用内存记录判断是否可以跳过写盘。"""
        try:
            info = path.lstat()
        except OSError:
            return None
        if not stat.S_ISREG(info.st_mode):
            return None
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    def _writable(self) -> bool:
        """判断当前状态是否允许把整库写回磁盘。

        四种情形：已完整读过 → 允许；还没读过 → 先按需读一次再判断（replace_all
        可能跳过 items() 直接写，不能只看缓存是否存在）；读不完整 → 拒绝；
        库文件本来就不存在 → 属于首次初始化，允许写。
        """
        if self._items is None:
            self._items = self._read()
        if self._read_ok:
            return True
        path = self.path
        return path is not None and not path.exists()

    def _write(self, items: Sequence[Fragment]) -> None:
        """用同目录临时 JSON 替换素材库并更新缓存，写成功后把缓存标记为完整。

        保存门：只有当前库能完整读出（或本来就还没有库文件）时才允许写回。
        读不出来或只读懂一部分时，缓存只是残缺视图，拿它覆盖源库会把剩余素材
        和读不懂的行一起洗掉，所以这里拒写并抛出可重试错误，让调用方报错而不是
        静默丢数据。
        """
        path = self.path
        if path is None:
            raise StudioError("插件数据目录还没有准备好")
        if not self._writable():
            raise StudioError("素材库读不完整，已停止保存；请先修复或备份 studio/library.json 再重试")
        rows = list(items)
        unchanged = (
            rows == self._items and self._disk_stamp is not None
            and self._disk_stamp == self._file_stamp(path)
        )
        if not unchanged:
            self._stop_startup_prune()
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"version": VERSION, "items": [item.to_dict() for item in rows]}
            temp = path.with_name(path.name + ".tmp")
            temp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), "utf-8")
            temp.replace(path)
            self._disk_stamp = self._file_stamp(path)
            self._items = rows
        # 成功提交仍使等待中的导入快照过期，即使这次没有改动磁盘。
        self._revision += 1
        # 刚写回去的就是这份库的完整内容，缓存可以当作可靠视图，后续写入不必再拦。
        self._read_ok = True

    def find(self, item_id: str) -> Fragment | None:
        """按清理后的 ID 精确查找首个素材，未找到时返回 None。"""
        target = str(item_id or "").strip()
        for item in self.items():
            if item.id == target:
                return item
        return None

    def conflict(self, names: Iterable[str], *, exclude_id: str = "") -> Fragment | None:
        """按名字和别名精确检查跨分类冲突，忽略指定 ID，返回首个冲突素材。"""
        wanted = {str(name).strip() for name in names if str(name or "").strip()}
        if not wanted:
            return None
        for item in self.items():
            if item.id == exclude_id:
                continue
            if wanted & set(item.names()):
                return item
        return None

    def _clash_error(self, clash: Fragment, name: str) -> StudioError:
        """构造包含已有素材名与分类的重名错误，不修改素材库。"""
        label = category_label(clash.category)
        return StudioError(
            f"「{name}」和已有素材「{clash.name}」（{label}）重名了，换个名字"
        )

    def add(self, draft: Fragment) -> Fragment:
        """校验全库名字/别名冲突后追加并保存，不重新构造 draft。"""
        items = self.items()
        clash = self.conflict(draft.names())
        if clash is not None:
            raise self._clash_error(clash, draft.name)
        items.append(draft)
        self._write(items)
        return draft

    def update(self, item_id: str, draft: Fragment) -> Fragment:
        """替换指定 ID，保留旧 ID 和非零创建时间；检查冲突后移至列表末尾并保存。"""
        items = self.items()
        target = str(item_id or "").strip()
        merged: Fragment | None = None
        out: list[Fragment] = []
        for item in items:
            if item.id != target:
                out.append(item)
                continue
            merged = Fragment(
                id=item.id,
                name=draft.name,
                category=draft.category,
                prompt=draft.prompt,
                description=draft.description,
                aliases=draft.aliases,
                image=draft.image,
                use_image=draft.use_image,
                created_at=item.created_at or draft.created_at,
                updated_at=draft.updated_at,
            )
        if merged is None:
            raise StudioError("这条素材已经不在了，刷新页面看看")
        clash = self.conflict(merged.names(), exclude_id=target)
        if clash is not None:
            raise self._clash_error(clash, merged.name)
        out.append(merged)
        self._write(out)
        return merged

    def remove(self, item_id: str) -> bool:
        """移除指定 ID 的素材记录，先保存库再核对引用并尽力删除配图；没有命中时返回 False。"""
        items = self.items()
        target = str(item_id or "").strip()
        removed = [item for item in items if item.id == target]
        if not removed:
            return False
        kept = [item for item in items if item.id != target]
        self._write(kept)
        self._delete_images(removed, kept)
        return True

    def remove_many(self, item_ids: Iterable[str]) -> list[Fragment]:
        """一次写库移除全部命中 ID，再一次性核对引用并尽力删除配图，按库顺序返回实际移除项。

        图片删除失败不会撤销已经保存的记录移除；未知 ID 和空选择不产生写入。
        """
        wanted = {str(item_id or "").strip() for item_id in item_ids}
        wanted.discard("")
        if not wanted:
            return []
        items = self.items()
        removed = [item for item in items if item.id in wanted]
        if not removed:
            return []
        kept = [item for item in items if item.id not in wanted]
        self._write(kept)
        self._delete_images(removed, kept)
        return removed

    def _image_write_target(self, item_id: str, ext: str) -> tuple[Path, str]:
        """分配摄影棚配图的本地位置和可保存的相对路径。"""
        folder = self.image_dir
        if folder is None:
            raise StudioError("插件数据目录还没有准备好")
        self._stop_startup_prune()
        folder.mkdir(parents=True, exist_ok=True)
        suffix = str(ext or "png").lstrip(".").lower()
        if suffix not in {"jpg", "jpeg", "png", "webp", "gif"}:
            suffix = "png"
        stem = sanitize(item_id, 40) or new_id()
        # 文件名带 UUID 片段，保证同秒多次上传互不覆盖。
        name = f"{stem}-{int(time.time())}-{uuid.uuid4().hex[:8]}.{suffix}"
        return folder / name, f"studio/{IMAGE_DIR}/{name}"

    def write_image(self, item_id: str, data: bytes, ext: str) -> str:
        """写入配图字节；扩展名不在白名单时使用 png，不解码图片。"""
        target, relative = self._image_write_target(item_id, ext)
        with target.open("xb") as output:
            output.write(data)
        return relative

    def publish_image(self, item_id: str, source: Path, ext: str) -> str:
        """将已完整写入、同盘暂存的配图移到正式位置，不复制或覆盖旧文件。"""
        target, relative = self._image_write_target(item_id, ext)
        with target.open("xb"):
            pass
        try:
            source.replace(target)
        except OSError:
            target.unlink(missing_ok=True)
            raise
        return relative

    def delete_image(self, item: Fragment) -> None:
        """删除这条素材的配图文件；路径非法、文件不在或仍被引用时静默跳过。

        配图可能是共享的：导入时同一张图可能被多条素材引用，物理去重也会让不同
        条目指向同一个文件。因此删除前必须按「当前库」重新核对一次引用，只有确实
        没人再引用这个文件时才 unlink。调用方通常在 update 之后才删除旧图，此时
        新记录若仍指向同一路径，这里就会跳过，不会把刚保存的配图删掉。
        """
        self._delete_images([item], self.items())

    def _image_targets(self, items: Iterable[Fragment]) -> set[Path]:
        """把一批素材的配图解析成去重路径；非法路径、空路径和不存在的文件都忽略。"""
        targets: set[Path] = set()
        for item in items:
            target = self.resolve_image(item.image)
            if target is not None and target.is_file():
                targets.add(target)
        return targets

    def _delete_images(
        self, removed: Sequence[Fragment], kept: Sequence[Fragment]
    ) -> None:
        """批量删除被移除素材的配图，只扫描一次保留素材。

        先算出要删的已解析路径，再遍历保留素材记录仍被引用的路径，最后只删除
        没人引用的文件。这样一次批量删除的图片核对是 O(保留素材数) 而不是
        O(删除数 × 库大小)；共享配图、写库失败不删图、单个 unlink 失败只记日志
        的语义保持不变。
        """
        wanted = self._image_targets(removed)
        if not wanted:
            return
        referenced: set[Path] = set()
        for item in kept:
            target = self.resolve_image(item.image)
            if target in wanted:
                referenced.add(target)
                if len(referenced) == len(wanted):
                    return
        for target in wanted - referenced:
            try:
                target.unlink()
            except OSError as exc:
                logger.warning("[aiimg] 删除素材图片失败：%s", exc)

    def _stop_startup_prune(self) -> None:
        """主实例一旦开始变动，不再按启动时的索引清理。"""
        with self._startup_prune_lock:
            self._startup_prune_stopped = True

    def prune_orphan_images(self, *, startup: bool = False) -> int:
        """只在完整索引中检查未引用的配图，不递归清理目录。

        启动后台线程单独读取索引，不占用正在服务的缓存；有索引或配图写入时停止。
        库损坏、外部替换索引或改指目录时，不按过期记录删除文件。
        """
        folder = self.image_dir
        if folder is None or not folder.is_dir():
            return 0
        source = self
        index = self.path
        index_stamp = None
        directory_id = None
        if startup:
            if self._startup_prune_stopped or index is None:
                return 0
            index_stamp = self._file_stamp(index)
            if index_stamp is None:
                return 0
            info = folder.stat()
            if not info.st_ino:
                return 0
            directory_id = info.st_dev, info.st_ino
            source = StudioLibrary(self._data_dir)

        items = source.items()
        if not source._read_ok:
            return 0
        live: set[Path] = set()
        for item in items:
            if startup and self._startup_prune_stopped:
                return 0
            target = source.resolve_image(item.image)
            if target is not None:
                live.add(target)
        removed = 0
        for path in folder.iterdir():
            if startup and self._startup_prune_stopped:
                break
            try:
                if not path.is_file() or path.resolve() in live:
                    continue
                if startup:
                    # 只在一次 unlink 的短窗口内加锁，不串行化整轮目录扫描。
                    with self._startup_prune_lock:
                        if self._startup_prune_stopped or self._file_stamp(index) != index_stamp:
                            break
                        info = folder.stat()
                        if (info.st_dev, info.st_ino) != directory_id:
                            break
                        path.unlink()
                else:
                    path.unlink()
                removed += 1
            except OSError:
                continue
        if removed:
            logger.info("[aiimg] 清掉 %d 张没有素材引用的配图", removed)
        return removed

    def resolve_image(self, value: str) -> Path | None:
        """相对数据目录解析配图路径，只接受摄影棚 images 目录内的文件，否则 None。

        这是配图读写的唯一入口，因此必须挡住「素材的 image 字段指向素材库索引、
        别的目录或符号链接越界」这类越权：早先只限摄影棚根目录及其后代，写进
        image 字段的 studio/library.json 会在删除素材时被当成配图 unlink，整库
        索引一次清空。这里收紧为 images 目录的直接子项，并拒绝索引/隐藏文件。

        不检查文件是否存在或是不是图片：素材可以先保存路径、后补文件；解析发生
        OSError 时返回 None。
        """
        root = self.root
        text = str(value or "").strip()
        if root is None or self._data_dir is None or not text:
            return None
        try:
            image_dir = root / IMAGE_DIR
            folder = self._resolve_image_root(image_dir)
            candidate = (self._data_dir / text).resolve()
            if candidate.parent != folder and self._image_root_cache is not None:
                # 目录可保留原 inode，但移动后经链接访问就不是原来的真实路径。
                current = image_dir.resolve()
                if current != folder:
                    self._image_root_cache = None
                    folder = current
        except (OSError, RuntimeError):
            return None
        # 只认 images 目录的直接子项：再深的子目录、别的目录、根目录本身都不算配图。
        if candidate.parent != folder:
            return None
        name = candidate.name
        # 索引与临时文件、点开头的隐藏文件都不是配图。
        if not name or name.startswith(".") or name.lower() in _RESERVED_IMAGE_NAMES:
            return None
        return candidate

    def _resolve_image_root(self, folder: Path) -> Path:
        """缓存已有目录的真实路径；目录移动或链接改指时重新解析。"""
        absolute = folder.absolute()
        try:
            info = absolute.stat()
        except OSError:
            self._image_root_cache = None
            return absolute.resolve()
        identity = info.st_dev, info.st_ino
        cached = self._image_root_cache
        if cached is not None and (absolute, identity) == cached[:2]:
            resolved = cached[2]
            if absolute == resolved:
                return resolved
            # 链接仍可能指向同一目录，但其原有真实位置已移动。
            try:
                previous = resolved.lstat()
                if stat.S_ISDIR(previous.st_mode) and identity == (previous.st_dev, previous.st_ino):
                    return resolved
            except OSError:
                pass
        resolved = absolute.resolve()
        self._image_root_cache = (absolute, identity, resolved) if info.st_ino and stat.S_ISDIR(info.st_mode) else None
        return resolved

    def replace_all(
        self, items: Sequence[Fragment], *, expected_revision: int | None = None
    ) -> None:
        """原样同步替换全库；指定快照版本时拒绝陈旧提交，不写库也不清理图片。"""
        if expected_revision is not None and expected_revision != self._revision:
            raise StudioConflictError("素材库刚被修改过，已停止导入；请重新预览后再导入")
        self._write(list(items))


def sanitize(value: str, limit: int = 24) -> str:
    """保留字母数字、连字符、下划线和全部非 ASCII 字符，再截取命名片段。

    这里只生成片段，不承诺整个结果在所有平台都是合法文件名。
    """
    kept = [
        char
        for char in str(value or "")
        if char.isalnum() or char in "-_" or ord(char) > 127
    ]
    return "".join(kept)[:limit]

@dataclass(frozen=True)
class Mention:
    """一条素材选用及文本位置；工具选择或随机选择可使用负位置占位。"""

    item: Fragment
    start: int
    end: int
    # 为真表示随机选择，而不是用户点名或模型显式选择。
    rolled: bool = False

    @property
    def picked_by_model(self) -> bool:
        """起点为负且不是随机选择时，判定为模型选择。"""
        return self.start < 0 and not self.rolled


def _ascii_word(char: str) -> bool:
    """判断是否为非空、只含 ASCII 字母或数字的文本。"""
    return bool(char) and char.isascii() and char.isalnum()


def _boundary_ok(text: str, start: int, end: int, name: str) -> bool:
    """名字的 ASCII 字母/数字端不能贴住相邻 ASCII 字母或数字，避免截中长词。"""
    head = name[:1]
    tail = name[-1:]
    if _ascii_word(head) and start > 0 and _ascii_word(text[start - 1]):
        return False
    if _ascii_word(tail) and end < len(text) and _ascii_word(text[end]):
        return False
    return True


def _noun_ok(text: str, start: int, end: int, item: Fragment, matched: str) -> bool:
    """单字命中须在前后四字符窗口内找到分类词；多字直接通过，无分类词则拒绝。"""
    if len(matched) > 1:
        return True
    nouns = CATEGORY_NOUNS.get(item.category, ())
    if not nouns:
        return False
    before = text[max(0, start - _NOUN_WINDOW):start]
    after = text[end:end + _NOUN_WINDOW]
    return any(noun in before or noun in after for noun in nouns)


def _candidates(items: Sequence[Fragment]) -> list[tuple[str, Fragment]]:
    """汇总非空主名与别名，按长度降序、名字升序排列，不转换大小写。"""
    pairs: list[tuple[str, Fragment]] = []
    for item in items:
        for name in item.names():
            if name:
                pairs.append((name, item))
    # 长名字先占用文本跨度，避免较短名字截走同一段。
    pairs.sort(key=lambda pair: (-len(pair[0]), pair[0]))
    return pairs


_EDIT_CLAUSE_BREAK = re.compile(r"[，。！？!?；;\n]")
_EDIT_MATERIAL_SOURCE = re.compile(r"(?:用|套用|换成|改成|选择|指定)(?:摄影棚|素材库|(?:背景|场景|服装|姿势|风格)素材)(?:里[面]?|中|内)?(?:的|[：:])?\s*$")
_EDIT_SELECT = re.compile(r"(?:换成|改成|改为|换为|换上|换到|调成|用|套用|穿|换个|换一个)\s*$")
_LITERAL_BACKGROUND = re.compile(r"[红橙黄绿青蓝紫黑白灰粉棕金银](?:色)?(?:纯色|单色|不透明){0,2}(?:的)?(?:背景|底)|(?:纯色|单色|透明)(?:的)?(?:背景|底)")


def _explicit_edit_mention(text: str, start: int, end: int, item: Fragment, matched: str) -> bool:
    """改原图只搭配主动点选的素材，不把普通要求当成素材别名。"""
    before = _EDIT_CLAUSE_BREAK.split(text[:start])[-1].rstrip()
    after = _EDIT_CLAUSE_BREAK.split(text[end:], maxsplit=1)[0].lstrip()
    if _EDIT_MATERIAL_SOURCE.search(before.rstrip("「“『\"")):
        return True
    if item.category == "scene" and _LITERAL_BACKGROUND.search(before + matched + after):
        return False
    if (before[-1:], after[:1]) in (("「", "」"), ("“", "”"), ("『", "』"), ('"', '"')):
        return True
    if matched != item.name:
        return False
    if item.category == "style" and not before and after in ("", "一点", "一些", "风格"):
        return True
    return not after and bool(_EDIT_SELECT.search(before))


def find_mentions(text: str, items: Sequence[Fragment], *, edit_original: bool = False) -> list[Mention]:
    """按长名字优先、大小写敏感的规则扫描本轮文本，校验边界和单字分类词。

    每个素材 ID 最多命中一次、命中跨度不重叠，最终按文本起点排序；不读历史或调用模型。
    """
    body = str(text or "")
    if not body:
        return []
    taken: list[tuple[int, int]] = []
    hits: dict[str, Mention] = {}
    for name, item in _candidates(items):
        if item.id in hits:
            continue
        start = body.find(name)
        while start >= 0:
            end = start + len(name)
            free = all(end <= a or start >= b for a, b in taken)
            if (
                free
                and _boundary_ok(body, start, end, name)
                and _noun_ok(body, start, end, item, name)
                and (not edit_original or _explicit_edit_mention(body, start, end, item, name))
            ):
                taken.append((start, end))
                hits[item.id] = Mention(item=item, start=start, end=end)
                break
            start = body.find(name, start + 1)
    return sorted(hits.values(), key=lambda hit: hit.start)


def pick_by_name(items: Sequence[Fragment], names: Iterable[str]) -> list[Fragment]:
    """按传入名字或别名精确选择素材，忽略未知名，按素材 ID 去重并保留请求顺序。"""
    out: list[Fragment] = []
    seen: set[str] = set()
    for raw in names or ():
        wanted = str(raw or "").strip()
        if not wanted:
            continue
        for item in items:
            if item.id in seen:
                continue
            if wanted in item.names():
                out.append(item)
                seen.add(item.id)
                break
    return out


def merge_mentions(
    scanned: Sequence[Mention],
    chosen: Sequence[Fragment],
) -> list[Mention]:
    """传入选择按分类覆盖同分类扫描项；未被指定的分类仍保留原扫描结果。

    新选项以负文本位置标记，不重新做名字匹配，也不重新扫描原话。
    """
    if not chosen:
        return list(scanned)
    claimed = {item.category for item in chosen}
    merged = [hit for hit in scanned if hit.item.category not in claimed]
    known = {hit.item.id for hit in merged}
    for item in chosen:
        if item.id not in known:
            merged.append(Mention(item=item, start=-1, end=-1))
    return merged


def owner_of(text: str, start: int, cast: Iterable[str]) -> str:
    """取素材位置前十二字符内最近出现的人物标签，同位置优先较长标签。

    负起点或未找到标签时返回空串，不校验人物权限或自行补选人物。
    """
    body = str(text or "")
    window = body[max(0, start - _OWNER_WINDOW):max(0, start)] if start >= 0 else ""
    if not window:
        return ""
    best = ""
    best_at = -1
    for label in cast or ():
        label = str(label or "")
        if not label:
            continue
        at = window.rfind(label)
        if at < 0:
            continue
        if at > best_at or (at == best_at and len(label) > len(best)):
            best = label
            best_at = at
    return best


def _join_parts(parts: Sequence[str]) -> str:
    """清理首尾空白和指定末尾标点，精确去重后用中文逗号连接，非空时补句号。"""
    seen: set[str] = set()
    kept: list[str] = []
    for part in parts:
        text = str(part or "").strip().rstrip(_TRAILING)
        if not text or text in seen:
            continue
        seen.add(text)
        kept.append(text)
    if not kept:
        return ""
    return "，".join(kept) + "。"


def compose_block(
    mentions: Sequence[Mention],
    *,
    text: str,
    cast: Iterable[str] = (),
) -> tuple[str, list[dict[str, Any]]]:
    """组合机位、画面设定和按首次出现顺序排列的人物段落，并返回素材选用轨迹。

    空提示词或完整提示词已作为子串出现在原话中时不再补入，也不记录该次轨迹。
    人物层素材从原话推断归属；只有一个人物时可默认归给该人物，否则归入画面设定。
    机位始终独立成行，其他段落中的重复文本由拼接步骤去重。
    """
    body = str(text or "")
    labels = [str(label) for label in (cast or ()) if str(label or "").strip()]
    camera: list[str] = []
    picture: list[str] = []
    people: dict[str, list[str]] = {}
    trace: list[dict[str, Any]] = []
    for hit in mentions:
        item = hit.item
        piece = str(item.prompt or "").strip()
        if not piece or (piece and piece in body):
            continue
        owner = ""
        if item.category in PERSON_LEVEL:
            owner = owner_of(body, hit.start, labels)
            if not owner and len(labels) == 1:
                owner = labels[0]
        if item.category == "camera":
            camera.append(piece)
        elif owner:
            people.setdefault(owner, []).append(piece)
        else:
            picture.append(piece)
        trace.append(
            {
                "name": item.name,
                "category": item.category,
                "owner": owner,
                "picked_by_model": hit.picked_by_model,
                "rolled": bool(hit.rolled),
            }
        )
    lines: list[str] = []
    # 机位单独成行，说明镜头位置；画面设定则描述镜头里看见的内容。
    # 不把镜头位置混入人物动作或画面内容。
    shot = _join_parts(camera)
    if shot:
        lines.append("机位：" + shot)
    group = _join_parts(picture)
    if group:
        lines.append("画面设定：" + group)
    for owner, parts in people.items():
        line = _join_parts(parts)
        if line:
            lines.append(owner + "：" + line)
    return "\n".join(lines), trace


def has_use_intent(text: str) -> bool:
    """仅按关键词子串判断是否可能用到素材，不保证本轮实际执行图片或视频生成。"""
    body = str(text or "")
    return any(word in body for word in USE_WORDS)


def index_line(
    items: Sequence[Fragment],
    *,
    show_names: bool = False,
    per_category: int = 4,
) -> str:
    """只输出内置分类的非零计数和选材工具提示，不展开素材正文。

    没有可展示分类时返回空串；是否注入本轮提示词由上层决定。
    show_names 只给每类前几条名字当样例，帮模型认出「服装001」这类点名，
    不整库下发。
    """
    counts = {key: 0 for key in CATEGORIES}
    samples: dict[str, list[str]] = {}
    for item in items:
        counts[item.category] = counts.get(item.category, 0) + 1
        if show_names and item.name:
            bucket = samples.setdefault(item.category, [])
            if len(bucket) < per_category:
                bucket.append(item.name)
    parts = [
        f"{CATEGORY_LABELS[key]}({counts[key]})"
        for key in CATEGORIES
        if counts.get(key)
    ]
    if not parts:
        return ""
    line = "自拍素材库（在聊天里点名就会用上，没点名不用管）：" + " ".join(parts)
    if show_names:
        shown = [
            f"{CATEGORY_LABELS[key]}：{'、'.join(samples[key])}"
            for key in CATEGORIES
            if samples.get(key)
        ]
        if shown:
            line += "。例如 " + "；".join(shown)
    return line + "。要挑素材时调用 studio_list 工具，它会给出名字和说明。"

# 兼容预设工作室格式：发型按 clothing、表情按 action、机位按 unclassified 导出。
# category_ours 保留本库分类，导入时可据此恢复原分类。
# 其余外部分片分类通过下面的映射表读取，未知分类归入待分类。
NAI_CATEGORIES: dict[str, str] = {
    "character": "unclassified",
    "clothing": "clothing",
    "scene": "scene",
    "action": "action",
    "expression": "expression",
    "item": "item",
    "unclassified": "unclassified",
}
NAI_EXPORT: dict[str, str] = {
    "style": "style",
    "hair": "clothing",
    "clothing": "clothing",
    "scene": "scene",
    "action": "action",
    "expression": "action",
    "camera": "unclassified",
    "item": "item",
    "unclassified": "unclassified",
}


@dataclass
class ImportPlan:
    """只在内存中描述导入候选、重复/坏行/忽略计数和覆盖名单，不写素材库。"""

    items: tuple[Fragment, ...] = ()
    # 与 items 一一对齐的来源 ID，可能为空，供上层匹配导入包中的原配图。
    # 预设工作室包常用 previews/{id}.png，匹配时需要来源 ID 而非重分配后的 ID。
    sources: tuple[str, ...] = ()
    skipped: int = 0
    duplicates: tuple[str, ...] = ()
    ignored: int = 0
    # 打开「同名覆盖」时，这些是库里被替换掉的旧素材名字。
    overwritten: tuple[str, ...] = ()

    def summary(self) -> str:
        """将本方案中的候选和各类计数格式化成预览摘要，不执行导入。"""
        bits = [f"将导入 {len(self.items)} 条"]
        if self.overwritten:
            bits.append(f"同名覆盖 {len(self.overwritten)} 条")
        if self.duplicates:
            bits.append(f"同名跳过 {len(self.duplicates)} 条")
        if self.skipped:
            bits.append(f"读不懂跳过 {self.skipped} 条")
        if self.ignored:
            bits.append(f"忽略 {self.ignored} 条默认设置")
        return "，".join(bits) + "。"


def _row_name(row: Mapping[str, Any]) -> str:
    """按 name、title、label 顺序取首个清理后非空的名字，缺失时返回空串。"""
    for key in ("name", "title", "label"):
        text = str(row.get(key) or "").strip()
        if text:
            return text
    return ""


def _rows_from_document(raw: Any) -> tuple[list[dict[str, Any]], int]:
    """兼容本库 items、预设/分片格式或裸列表，返回候选行和忽略项计数。

    外部分类映射为本库分类；预设/分片已有候选时不再叠加 items。
    默认设置和负面提示词不导入，忽略计数也包括部分缺少正文的外部条目。
    """
    if isinstance(raw, list):
        return [dict(row) for row in raw if isinstance(row, Mapping)], 0
    if not isinstance(raw, Mapping):
        raise StudioError("这个文件不像是素材库")
    rows: list[dict[str, Any]] = []
    ignored = 0
    presets = raw.get("presets")
    if isinstance(presets, list):
        for row in presets:
            if not isinstance(row, Mapping):
                continue
            name = _row_name(row)
            if not name:
                continue
            text = str(row.get("artist_prompt") or row.get("prompt") or "").strip()
            if not text:
                ignored += 1
                continue
            rows.append(
                {
                    "name": name,
                    "category": "style",
                    "prompt": text,
                    "description": str(row.get("description") or ""),
                    "aliases": row.get("aliases") or (),
                    "image": str(row.get("image") or ""),
                    "use_image": bool(row.get("use_image")),
                    "source_id": str(row.get("id") or "").strip(),
                }
            )
            if row.get("negative_prompt"):
                ignored += 1
    fragments = raw.get("fragments")
    if isinstance(fragments, list):
        for row in fragments:
            if not isinstance(row, Mapping):
                continue
            name = _row_name(row)
            text = str(row.get("prompt") or "").strip()
            if not name or not text:
                ignored += 1
                continue
            ours = str(row.get("category_ours") or "").strip().lower()
            if ours in CATEGORIES:
                category = ours
            else:
                category = NAI_CATEGORIES.get(
                    str(row.get("category") or "").strip().lower(),
                    "unclassified",
                )
            rows.append(
                {
                    "name": name,
                    "category": category,
                    "prompt": text,
                    "description": str(row.get("description") or ""),
                    "aliases": row.get("aliases") or (),
                    "image": str(row.get("image") or ""),
                    "use_image": bool(row.get("use_image")),
                    "source_id": str(row.get("id") or "").strip(),
                }
            )
    items = raw.get("items")
    if isinstance(items, list) and not rows:
        for row in items:
            if isinstance(row, Mapping):
                rows.append(dict(row))
    defaults = raw.get("defaults")
    if isinstance(defaults, Mapping):
        ignored += len(defaults)
    if raw.get("default_model"):
        ignored += 1
    return rows, ignored


def plan_import(
    payload: Any,
    existing: Sequence[Fragment],
    *,
    now: int | None = None,
    overwrite: bool = False,
) -> ImportPlan:
    """解析对象或 JSON 文本并生成导入方案，不写库，也不套用手工新增上限。

    默认跳过重名；开启覆盖时，匹配名必须只落在一个既有 ID，且未被本批占用或覆盖。
    覆盖保留旧 ID 和非零创建时间，但不承诺沿用旧配图；跨多个旧条目的冲突仍跳过。
    无重名而传入 ID 已被占用时重新生成 ID，来源 ID 另行与候选对齐保存。
    """
    raw: Any = payload
    if isinstance(payload, (str, bytes)):
        text = payload.decode("utf-8", "ignore") if isinstance(payload, bytes) else payload
        try:
            raw = json.loads(text)
        except ValueError as exc:
            raise StudioError(f"这个 JSON 读不出来：{exc}") from exc
    rows, ignored = _rows_from_document(raw)
    known = {name: item for item in existing for name in item.names()}
    taken = set(known)
    taken_ids = {item.id for item in existing}
    planned_names: set[str] = set()
    replaced_ids: set[str] = set()
    picked: list[Fragment] = []
    sources: list[str] = []
    duplicates: list[str] = []
    overwritten: list[str] = []
    skipped = 0
    stamp = int(now if now is not None else time.time())
    for row in rows:
        try:
            draft = build_fragment(row, now=stamp)
        except StudioError:
            skipped += 1
            continue
        clash = [name for name in draft.names() if name in taken]
        if clash:
            targets = {
                known[name].id: known[name]
                for name in draft.names()
                if name in known
            }
            claimed = any(name in planned_names for name in draft.names())
            if not overwrite or claimed or len(targets) != 1:
                duplicates.append(clash[0])
                continue
            target = next(iter(targets.values()))
            if target.id in replaced_ids:
                duplicates.append(clash[0])
                continue
            draft = replace(
                draft,
                id=target.id,
                created_at=target.created_at or draft.created_at,
            )
            for name in target.names():
                taken.discard(name)
                known.pop(name, None)
            taken.update(draft.names())
            planned_names.update(draft.names())
            replaced_ids.add(target.id)
            overwritten.append(target.name)
            picked.append(draft)
            sources.append(str(row.get("source_id") or ""))
            continue
        # 名字没撞、但外部 JSON 带的 id 撞了：换新 id 保留这一条。
        # 直接追加会让重启时的 _read() 按 id 丢掉后写的一条。
        while draft.id in taken_ids:
            draft = replace(draft, id=new_id())
        taken_ids.add(draft.id)
        taken.update(draft.names())
        planned_names.update(draft.names())
        picked.append(draft)
        sources.append(str(row.get("source_id") or ""))
    return ImportPlan(
        items=tuple(picked),
        sources=tuple(sources),
        skipped=skipped,
        duplicates=tuple(duplicates),
        ignored=ignored,
        overwritten=tuple(overwritten),
    )


class LazyMedia:
    """导入包内媒体的惰性索引：先只记名字和大小，读字节时才去解压单个条目。

    导入预览只判断「条目在不在」，导入提交也只逐张取图；
    把整包的 images/ 与 previews/ 一次全读出来，常驻内存会等于所有图片之和，
    大库导出（几千张图）足以把进程撑爆。
    这个索引把常驻内存从「所有图片之和」降到「单张图片」，
    同时不设总量上限：只要单张读得下，整包多大都能导入。

    读取失败不抛异常，只记一条警告并当作没有这张图，
    让上层按「素材文字仍值得保留」的既有策略继续导入。
    """

    __slots__ = ("_index", "_read", "_close", "_closed", "_alias")

    def __init__(
        self,
        index: Mapping[str, int],
        read: Callable[[str], bytes],
        *,
        limit: int = MEDIA_INDEX_LIMIT,
        close: Callable[[], None] | None = None,
        alias: Mapping[str, str] | None = None,
    ) -> None:
        # limit 仅保留调用兼容；条目顺序或预算不得让合法引用静默消失。
        self._index = {str(name): int(size) for name, size in index.items()}
        self._read = read
        # 压缩包句柄等外部资源的释放钩子；调用方不 close 也不影响正确性，
        # 只是让句柄早一点还给系统，不靠垃圾回收的时机。
        self._close = close
        self._closed = False
        # 别名表：索引里用的短名 -> 包内真实条目名，用于 previews/ 按去扩展名的名字取图。
        self._alias = dict(alias) if alias else {}

    def _resolve(self, name: Any) -> str:
        """把外部给的名字翻成包内真实条目名；不在索引里返回空串。"""
        key = str(name or "").strip()
        if key in self._index:
            return key
        target = self._alias.get(key)
        if target and target in self._index:
            return target
        return ""

    def __contains__(self, name: object) -> bool:
        return bool(self._resolve(name))

    def __iter__(self) -> Iterator[str]:
        return iter(self._index)

    def __len__(self) -> int:
        return len(self._index)

    def __enter__(self) -> LazyMedia:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def keys(self) -> Any:
        """包内媒体名，顺序与压缩包内条目顺序一致。"""
        return self._index.keys()

    def size(self, name: Any) -> int:
        """单个条目的字节数；名字不在包里时返回 0。"""
        return int(self._index.get(self._resolve(name), 0))

    def total_bytes(self) -> int:
        """所有媒体条目的字节数之和，只用于日志和页面提示，不参与拦截。"""
        return sum(self._index.values())

    def close(self) -> None:
        """释放底层资源（例如压缩包句柄）；重复调用安全，失败只记警告。"""
        if self._closed:
            return
        self._closed = True
        if self._close is None:
            return
        try:
            self._close()
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("[aiimg] 导入包句柄关闭失败：%s", exc)

    def get(self, name: Any, default: Any = None) -> Any:
        """按名取一张图，语义与 dict.get 一致；取用时才真正解压这一张。"""
        key = self._resolve(name)
        if not key:
            return default
        blob = self.read(key)
        return blob if blob else default

    def read(self, name: Any) -> bytes:
        """解压并返回一个条目的全部字节；名字不在包里或读失败时返回空 bytes。"""
        key = self._resolve(name)
        if not key:
            return b""
        # 别名索引（例如 previews 按去扩展名的名字）只在这里换成真实条目名，
        # 保证委托给上游的读函数时拿到的是包内路径。
        target = self._alias.get(key, key)
        try:
            return self._read(target)
        except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
            logger.warning("[aiimg] 导入包里的 %s 读不出来：%s", Path(key).name, exc)
            return b""

    def preview_index(self, prefix: str = "previews/") -> LazyMedia:
        """按「去掉扩展名的文件名」索引 previews/ 下的条目，语义等同旧的预览字典。

        旧实现把所有 previews/ 条目先全读成 bytes 再按 stem 建字典；
        这里只建名字表，取图时才解压那一张。同名条目后到者胜，与旧字典一致。
        """
        index: dict[str, int] = {}
        alias: dict[str, str] = {}
        for name, size in self._index.items():
            if not name.startswith(prefix):
                continue
            stem = Path(name).stem
            if not stem:
                continue
            index[stem] = size
            alias[stem] = name
        return LazyMedia(
            index,
            self.read,
            limit=0,
            close=self.close,
            alias=alias,
        )


def export_document(items: Sequence[Fragment]) -> dict[str, Any]:
    """构造兼容预设工作室的导出字典，不写文件；画风进 presets，其他进 fragments。

    所有分类保留可选别名，非画风另保留 category_ours；配图与时间戳不写入这里。
    """
    presets: list[dict[str, Any]] = []
    fragments: list[dict[str, Any]] = []
    for item in items:
        if item.category == "style":
            presets.append(
                {
                    "id": item.id,
                    "name": item.name,
                    "artist_prompt": item.prompt,
                    "description": item.description,
                    **({"aliases": list(item.aliases)} if item.aliases else {}),
                }
            )
            continue
        row: dict[str, Any] = {
            "id": item.id,
            "name": item.name,
            "category": NAI_EXPORT.get(item.category, "unclassified"),
            "category_ours": item.category,
            "prompt": item.prompt,
            "description": item.description,
        }
        if item.aliases:
            row["aliases"] = list(item.aliases)
        fragments.append(row)
    return {"presets": presets, "fragments": fragments, "defaults": {}}
