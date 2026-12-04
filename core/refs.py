"""维护按序参考图索引、人物绑定及组内共享的本人 ID 与许可名单。

旧角色标签继续兼容读取，但角色本身不会创建或命名人物。
临时消息图片由独立清单管理，不混入持久的人物库。
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterable
from pathlib import Path

from .logbook import get_logger
from .people import (
    MAX_IMAGES_PER_PERSON,
    _normalize_name,
    clean_allowed_senders,
    clean_person_name,
    clean_user_id,
    user_ids_match,
)

logger = get_logger("refs")

ROLES: tuple[str, ...] = ("subject", "object", "clothing", "style", "pose", "background")

DEFAULT_ROLE = "subject"

# 临时消息图片不加入持久的人物库。
PURPOSE_TEMP = "临时参考"
PURPOSE_LIBRARY = "人物库"
INDEX_NAME = "index.json"
_TEMP_NAME = f"{INDEX_NAME}.tmp"
# Windows 文件名不区分大小写：index.JSON 与 index.json 是同一个文件，
# 保护名单和磁盘扫描都必须按小写比较，否则换个大小写就能删掉索引。
_PROTECTED_NAMES = frozenset({INDEX_NAME.lower(), _TEMP_NAME.lower()})


def is_protected(name: object) -> bool:
    """按文件名末段、不区分大小写识别索引及其临时文件，避免当成参考图。"""
    return Path(str(name or "")).name.strip().lower() in _PROTECTED_NAMES


def refs_dir(data_dir: Path) -> Path:
    """返回参考图库目录路径，不创建或检查目录。"""
    return Path(data_dir) / "refs"


def normalize_file(value: object) -> str:
    """将单个文件名或 refs/文件名规范为存储路径，拒绝隐藏名、嵌套路径和索引名。"""
    text = str(value or "").strip().replace("\\", "/")
    if text.startswith("refs/"):
        text = text[len("refs/"):]
    if not text or text.startswith(".") or "/" in text or ":" in text:
        return ""
    if text.lower() in _PROTECTED_NAMES:
        return ""
    return f"refs/{text}"


def _scan(directory: Path) -> list[tuple[float, str]]:
    """扫描文件项，按修改时间和文件名升序排列；跳过隐藏名、索引名与读取失败项。"""
    try:
        children = list(directory.iterdir())
    except OSError:
        return []
    found: list[tuple[float, str]] = []
    for path in children:
        if path.name.startswith(".") or path.name.lower() in _PROTECTED_NAMES:
            continue
        if not path.is_file():
            continue
        try:
            found.append((path.stat().st_mtime, path.name))
        except OSError:
            continue
    found.sort()
    return found


_CORRUPT_WARNED: set[str] = set()


def _quarantine_index(directory: Path) -> Path | None:
    """读取索引并尽力将非列表或损坏的 JSON 移到旁边，成功时返回备份路径。

    文件缺失、内容为列表时返回 None；读取或备份发生 OSError 则记录并抛出。
    读不出来不等于损坏，不能用目录扫描结果覆盖暂时不可读的人物身份与许可名单；
    备份失败同样中止改写，避免损坏索引被覆盖后失去恢复机会。
    """
    target = directory / INDEX_NAME
    if not target.is_file():
        return None
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        logger.error(
            "[aiimg] 参考图索引读不出来，本次不改写索引：%s（%s）", target, exc
        )
        raise
    try:
        payload = json.loads(text)
    except ValueError:
        payload = None
    if isinstance(payload, list):
        return None
    backup = directory / f".{INDEX_NAME}.bad-{int(time.time())}-{uuid.uuid4().hex[:8]}"
    try:
        target.replace(backup)
    except OSError:
        # 备份失败必须中止本次改写：源文件还在，不能带着不可读的索引往下写。
        logger.error("[aiimg] 参考图索引损坏，备份失败：%s", target)
        raise
    logger.warning(
        "[aiimg] 参考图索引损坏，原文件已备份为 %s，人物归属与授权名单需要重新设置",
        backup.name,
    )
    return backup


def read_index(data_dir: Path) -> list[dict]:
    """解析并清理索引条目；缺失、不可读或非列表时返回空列表，扫描由上层完成。"""
    path = refs_dir(data_dir) / INDEX_NAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        key = str(path)
        if key not in _CORRUPT_WARNED:
            _CORRUPT_WARNED.add(key)
            logger.warning(
                "[aiimg] 参考图索引读不出来（%s），本次按目录扫描显示；"
                "读不出来的索引不会被覆盖，人物归属和授权名单需要等它恢复或手动修复",
                path,
            )
        return []
    if not isinstance(payload, list):
        return []
    entries: list[dict] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        file = normalize_file(item.get("file"))
        if not file:
            continue
        role = str(item.get("role") or DEFAULT_ROLE).strip().lower()
        if role not in ROLES:
            role = DEFAULT_ROLE
        added = item.get("added_at")
        entries.append(
            {
                "file": file,
                "role": role,
                "name": str(item.get("name") or "").strip(),
                "user_id": clean_user_id(item.get("user_id")),
                "allowed_senders": clean_allowed_senders(item.get("allowed_senders", [])),
                "added_at": int(added) if isinstance(added, (int, float)) else 0,
            }
        )
    return entries


def list_entries(data_dir: Path) -> list[dict]:
    """先保留磁盘上仍存在的索引条目，再按修改时间补入未索引的文件并设默认角色。"""
    if data_dir is None:
        return []
    scan = _scan(refs_dir(data_dir))
    on_disk = {f"refs/{name}" for _mtime, name in scan}
    entries: list[dict] = []
    seen: set[str] = set()
    for item in read_index(data_dir):
        if item["file"] in seen or item["file"] not in on_disk:
            continue
        seen.add(item["file"])
        entries.append(item)
    for mtime, name in scan:
        file = f"refs/{name}"
        if file in seen:
            continue
        entries.append(
            {
                "file": file,
                "role": DEFAULT_ROLE,
                "name": "",
                "user_id": "",
                "allowed_senders": [],
                "added_at": int(mtime),
            }
        )
        seen.add(file)
    return entries


def save_entries(
    data_dir: Path, entries: list[dict], *, drop: Iterable[object] = ()
) -> None:
    """先写临时 JSON，再替换索引；读取旧索引失败时拒绝改写。

    传入条目优先。旧索引中暂时不在磁盘、也未列入 drop 的遗漏条目继续保留，
    避免还原、同步或占用造成暂缺时丢失人物身份和许可名单。
    drop 允许指定的遗漏条目不被补回；此函数不删除图片文件。
    """
    directory = refs_dir(data_dir)
    _quarantine_index(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "file": entry["file"],
            "role": entry.get("role") or DEFAULT_ROLE,
            "name": str(entry.get("name") or "").strip(),
            "user_id": clean_user_id(entry.get("user_id")),
            "allowed_senders": clean_allowed_senders(entry.get("allowed_senders", [])),
            "added_at": int(entry.get("added_at") or 0),
        }
        for entry in entries
    ]
    known = {item["file"] for item in payload}
    dropped = {normalize_file(item) for item in drop}
    on_disk = {f"refs/{name}" for _mtime, name in _scan(directory)}
    for item in read_index(data_dir):
        file = item["file"]
        if file in known or file in dropped or file in on_disk:
            continue
        known.add(file)
        payload.append(item)
    target = directory / INDEX_NAME
    temp = directory / _TEMP_NAME
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temp.replace(target)
    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry["role"]] = counts.get(entry["role"], 0) + 1
    logger.info(
        "[aiimg] 参考图索引：共 %d 张（%s）",
        len(payload),
        "，".join(f"{role} {count}" for role, count in sorted(counts.items())) or "空",
    )


def append_entry(
    data_dir: Path,
    file: object,
    role: str = DEFAULT_ROLE,
    *,
    name: object = "",
    user_id: object = None,
    allowed_senders: object = None,
) -> list[dict]:
    """登记或更新上传图片的角色；新图片默认未绑定，仅非空合法人物名触发绑定。"""
    target = normalize_file(file)
    if not target:
        raise ValueError("文件名不对")
    if role not in ROLES:
        raise ValueError("角色只能是 subject、object、clothing、style、pose、background")
    entries = list_entries(data_dir)
    hit = next((entry for entry in entries if entry["file"] == target), None)
    if hit is None:
        hit = {"file": target, "role": role, "name": "", "user_id": "",
               "allowed_senders": [], "added_at": int(time.time())}
        entries.append(hit)
    hit["role"] = role
    if _clean_name(name):
        _bind_person(entries, target, name, user_id, allowed_senders)
    save_entries(data_dir, entries)
    return entries


def set_role(data_dir: Path, file: object, role: str) -> list[dict]:
    """校验角色后修改已有条目并保存；找不到文件对应条目时抛出 KeyError。"""
    name = normalize_file(file)
    if role not in ROLES:
        raise ValueError("角色只能是 subject、object、clothing、style、pose、background")
    entries = list_entries(data_dir)
    for entry in entries:
        if entry["file"] == name:
            entry["role"] = role
            save_entries(data_dir, entries)
            return entries
    raise KeyError(name)


def _clean_name(value: object) -> str:
    """清理人物显示名，允许空名表示未绑定；规范身份键由绑定步骤另行计算。"""
    return clean_person_name(value, allow_empty=True)


def _bind_person(
    entries: list[dict], target: str, name: object,
    user_id: object = None, allowed_senders: object = None,
) -> list[dict]:
    """非空名先校验同名组的数量、本人 ID 和许可名单，再统一更新该组。

    未传元数据时优先继承目标同名组，否则沿用当前条目；本人 ID 不得属于其他人。
    空名只清除目标条目的绑定、本人 ID 和许可名单，不改其他图片。
    """
    clean = _clean_name(name)
    hit = next((entry for entry in entries if entry["file"] == target), None)
    if hit is None:
        raise KeyError(target)
    if not clean:
        hit.update(name="", user_id="", allowed_senders=[])
        return entries
    key = _normalize_name(clean)
    group = [entry for entry in entries if entry is not hit and _normalize_name(entry.get("name")) == key]
    if len(group) + 1 > MAX_IMAGES_PER_PERSON:
        raise ValueError(f"人物「{clean}」最多只能绑定 2 张参考图")
    inherited = group or [hit]
    owners = [clean_user_id(entry.get("user_id")) for entry in inherited]
    permissions = [clean_allowed_senders(entry.get("allowed_senders", [])) for entry in inherited]
    if user_id is None and any(owner != owners[0] for owner in owners[1:]):
        raise ValueError(f"人物「{clean}」的本人用户 ID 冲突，请明确填写统一的本人 ID")
    if allowed_senders is None and any(set(items) != set(permissions[0]) for items in permissions[1:]):
        raise ValueError(f"人物「{clean}」的允许使用名单冲突，请明确填写统一的名单")
    owner = clean_user_id(user_id) if user_id is not None else owners[0]
    allowed = clean_allowed_senders(allowed_senders) if allowed_senders is not None else permissions[0]
    for entry in entries:
        if entry is hit or _normalize_name(entry.get("name")) == key or not entry.get("name"):
            continue
        if owner and user_ids_match(entry.get("user_id"), owner):
            raise ValueError(f"用户 ID {owner} 已经绑给「{entry.get('name')}」，一个 ID 只能绑一个人")
    display = _clean_name(group[0]["name"]) if group else clean
    for entry in group + [hit]:
        entry.update(name=display, user_id=owner, allowed_senders=list(allowed))
    return entries


def set_person(
    data_dir: Path, file: object, name: object,
    user_id: object = None, allowed_senders: object = None,
) -> list[dict]:
    """绑定或解除一张图片的人物身份并保存；元数据为 None 时保留或继承目标组。"""
    target = normalize_file(file)
    if not target:
        raise ValueError("文件名不对")
    entries = _bind_person(list_entries(data_dir), target, name, user_id, allowed_senders)
    save_entries(data_dir, entries)
    logger.info("[aiimg] 人物参考图 %s 的绑定与权限已更新", target)
    return entries


def person_owners(data_dir: Path) -> dict[str, str]:
    """按小写人物名取索引中的首个本人 ID；未绑定 ID 的人物仍保留空字符串。"""
    owners: dict[str, str] = {}
    for entry in list_entries(data_dir):
        name = _clean_name(entry.get("name"))
        if not name or name.lower() in owners:
            continue
        owners[name.lower()] = str(entry.get("user_id") or "")
    return owners


def reorder(data_dir: Path, names: list[object]) -> list[dict]:
    """应用并保存完整的新顺序；名单为空、文件名无效或未恰好包含全部条目时拒绝。"""
    entries = list_entries(data_dir)
    current = [entry["file"] for entry in entries]
    wanted = [normalize_file(item) for item in names]
    if not wanted or any(not item for item in wanted) or sorted(wanted) != sorted(current):
        raise ValueError(f"顺序必须包含全部 {len(current)} 张参考图")
    by_file = {entry["file"]: entry for entry in entries}
    ordered = [by_file[name] for name in wanted]
    save_entries(data_dir, ordered)
    return ordered


def remove_entry(data_dir: Path, file: object) -> list[dict]:
    """仅移除并保存索引条目，不删除磁盘文件，也不补回该条目的暂缺记录。

    文件仍在磁盘时，下次扫描可能重新将其列为未绑定图片。
    """
    name = normalize_file(file)
    entries = [entry for entry in list_entries(data_dir) if entry["file"] != name]
    save_entries(data_dir, entries, drop=[name])
    return entries