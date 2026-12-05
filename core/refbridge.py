"""参考图桥接：核对来源、按内容去重，并限制数量和字节预算。

读取校验使用调用方明确提供的当前消息、引用消息、人设和已存图库路径，
或图库、参考图库、摄影棚目录的直接子路径。计划函数拒绝使用无法归属的图；
单纯来源标注不等于授权读取任意本地文件。

同内容通常保留首次出现的路径与来源，非受保护项可升级为更高优先级用途。
原图、身份图及必要路径不继承临时用途；临时用途按唯一消息图片的顺序分配。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MAX_IMAGES = 8
DEFAULT_MAX_EACH_MB = 20
DEFAULT_MAX_TOTAL_MB = 64

SOURCE_MESSAGE = "message"
SOURCE_QUOTED = "quoted"
SOURCE_GALLERY = "gallery"
SOURCE_UPLOAD = "upload"
SOURCE_PERSONA = "persona"
SOURCE_STUDIO = "studio"

SOURCE_LABELS: dict[str, str] = {
    SOURCE_MESSAGE: "当前消息",
    SOURCE_QUOTED: "引用消息",
    SOURCE_GALLERY: "画廊",
    SOURCE_UPLOAD: "参考图库",
    SOURCE_PERSONA: "人设参考",
    SOURCE_STUDIO: "摄影棚",
}

# base 是待改原图，persona 是固定身份图；两者优先级高于普通 subject，
# 去重时还会单独保护它们，避免被后来的临时用途覆盖。
_ROLE_RANK: dict[str, int] = {
    "subject": 0,
    "base": 1,
    "persona": 1,
    "clothing": 2,
    "style": 2,
    "pose": 2,
    "background": 2,
    "object": 2,
}


@dataclass
class ReferenceImage:
    """一张输入参考图的路径、用途、来源、内容摘要和字节数。"""

    path: Path
    role: str
    source: str
    digest: str
    size: int


def _under(path: Path, directory: Path | None) -> bool:
    """检查解析后的父目录是否正是指定目录，不递归接受更深子目录。"""
    if directory is None:
        return False
    try:
        return path.parent.resolve() == Path(directory).resolve()
    except OSError:
        return False


def digest_of(path: Path, *, chunk: int = 1 << 20) -> str:
    """分块流式计算文件的 SHA-256 摘要。"""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def classify(
    path: Path,
    *,
    attachments: list[Path] | None = None,
    quoted: list[Path] | None = None,
    gallery_dir: Path | None = None,
    refs_dir: Path | None = None,
    persona: Path | None = None,
    stored_paths: list[Path] | None = None,
    studio_dir: Path | None = None,
) -> str:
    """按显式来源清单和受控目录的直接子路径分类，无法归属时返回空串。

    依次匹配当前消息、引用消息、人设、图库路径和图库/参考图库/摄影棚目录，
    不在此检查文件存在性或图片内容是否合法。
    """
    target = Path(path)
    try:
        resolved = target.resolve()
    except OSError:
        resolved = target
    for candidate in attachments or []:
        if Path(candidate).resolve() == resolved:
            return SOURCE_MESSAGE
    for candidate in quoted or []:
        if Path(candidate).resolve() == resolved:
            return SOURCE_QUOTED
    if persona is not None and Path(persona).resolve() == resolved:
        return SOURCE_PERSONA
    if any(Path(candidate).resolve() == resolved for candidate in stored_paths or []):
        return SOURCE_GALLERY
    if _under(resolved, gallery_dir):
        return SOURCE_GALLERY
    if _under(resolved, refs_dir):
        return SOURCE_UPLOAD
    if _under(resolved, studio_dir):
        return SOURCE_STUDIO
    return ""


def _limit_bytes(megabytes: float) -> int:
    """把 MiB 预算转为字节整数，负值按零处理。"""
    return int(max(0.0, float(megabytes)) * 1024 * 1024)


def plan_references(
    candidates: list[tuple[Path, str]],
    *,
    attachments: list[Path] | None = None,
    quoted: list[Path] | None = None,
    gallery_dir: Path | None = None,
    refs_dir: Path | None = None,
    persona: Path | None = None,
    max_images: int = DEFAULT_MAX_IMAGES,
    max_each_mb: float = DEFAULT_MAX_EACH_MB,
    max_total_mb: float = DEFAULT_MAX_TOTAL_MB,
    required_paths: list[Path] | None = None,
    trim_excess: bool = False,
    stored_paths: list[Path] | None = None,
    temporary_roles: list[str] | None = None,
    temporary_paths: list[Path] | None = None,
    studio_dir: Path | None = None,
) -> tuple[list[ReferenceImage], list[str]]:
    """校验来源、去重并检查预算，返回发送顺序中的保留图及跳过或用途变更说明。

    必要路径必须列入候选且有效；不明来源的可选图跳过。默认上限为 8 张、
    每张 20 MiB、总计 64 MiB。trim_excess 仅可舍弃数量超限时的非必要、
    非 base/persona 可选项；单图或总字节超限始终报错。
    临时用途只给去重后的消息图片按顺序分配，摄影棚图片保留自身用途且不占槽位。
    同内容保留首次路径和来源，只有未受保护的用途可按优先级升级。
    """
    required = {Path(path).resolve() for path in required_paths or []}
    candidate_paths = {Path(path).resolve() for path, _role in candidates}
    if required - candidate_paths:
        raise ValueError("必要的原图或人物参考图未列入请求，本次不会发起生成")
    # 保持调用方计划的顺序；人物参考和原图不在此重新排序。
    ordered = list(candidates)
    each_cap = _limit_bytes(max_each_mb)
    total_cap = _limit_bytes(max_total_mb)
    kept: list[ReferenceImage] = []
    notes: list[str] = []
    by_digest: dict[str, ReferenceImage] = {}
    temporary_digests: set[str] = set()
    temporary_targets = (
        {Path(path).resolve() for path in temporary_paths}
        if temporary_paths is not None else None
    )
    total = 0
    for raw_path, raw_role in ordered:
        path = Path(raw_path)
        is_required = path.resolve() in required
        role = str(raw_role or "subject").strip().lower() or "subject"
        source = classify(
            path,
            attachments=attachments,
            quoted=quoted,
            gallery_dir=gallery_dir,
            refs_dir=refs_dir,
            persona=persona,
            stored_paths=stored_paths,
            studio_dir=studio_dir,
        )
        if not source:
            if is_required:
                raise ValueError(f"原图或人物参考图来源不明：{path.name}，请重新发送或检查人物库")
            notes.append(f"跳过来源不明的图片：{path.name}")
            continue
        if not path.is_file():
            if is_required:
                raise ValueError(f"原图或人物参考图不存在：{path.name}，本次不会发起生成")
            continue
        size = path.stat().st_size
        if size > each_cap:
            raise ValueError(
                f"每张参考图不能超过 {int(max_each_mb)} MB：{path.name} 有 "
                f"{size // (1024 * 1024)} MB"
            )
        digest = digest_of(path)
        seen = by_digest.get(digest)
        is_temporary = (
            not is_required and role not in {"base", "persona"}
            and (
                path.resolve() in temporary_targets
                if temporary_targets is not None
                else source in {SOURCE_MESSAGE, SOURCE_QUOTED}
            )
        )
        if temporary_roles is not None and is_temporary:
            if seen is not None or digest in temporary_digests:
                notes.append(f"跳过重复的图片：{path.name}")
                continue
            # 用途按本次唯一消息图片的顺序分配；摄影棚图保留自己的用途，不占槽位。
            if source in {SOURCE_MESSAGE, SOURCE_QUOTED}:
                index = len(temporary_digests)
                temporary_digests.add(digest)
                role = temporary_roles[index] if index < len(temporary_roles) else "subject"
        if seen is not None:
            # 原图、身份图和必要路径不继承后来的临时用途。
            protected = seen.role in {"base", "persona"} or seen.path.resolve() in required
            if not protected and _ROLE_RANK.get(role, 2) > _ROLE_RANK.get(seen.role, 0):
                notes.append(
                    f"同一张图出现多次，{path.name} 的角色改为 {role}"
                )
                seen.role = role
            else:
                notes.append(f"跳过重复的图片：{path.name}")
            continue
        if len(kept) >= max_images:
            if trim_excess and not is_required and role not in {"base", "persona"}:
                notes.append(f"参考图最多 {max_images} 张，已按优先顺序省略临时参考图：{path.name}")
                continue
            raise ValueError(
                f"参考图最多 {max_images} 张，现在有 {len(kept) + 1} 张（已去重）："
                "请减少图片或出镜人物，本次不会自动跳过人物。"
            )
        total += size
        if total > total_cap:
            raise ValueError(
                f"参考图总量不能超过 {int(max_total_mb)} MB，"
                f"现在加上 {path.name} 会到 {total // (1024 * 1024)} MB"
            )
        entry = ReferenceImage(
            path=path, role=role, source=source, digest=digest, size=size
        )
        by_digest[digest] = entry
        kept.append(entry)
    if temporary_roles is not None and len(temporary_roles) > len(temporary_digests):
        raise ValueError(
            "reference_roles 从原图之后的第一张临时参考图开始；用途数量不能超过临时参考图数量，"
            "不计原图、人设图或人物库图片，同内容副本只计一次"
        )
    return kept, notes


def describe(references: list[ReferenceImage]) -> str:
    """生成紧凑日志摘要，列出图片数量、来源分布和总字节量。"""
    if not references:
        return "无"
    counts: dict[str, int] = {}
    for item in references:
        label = SOURCE_LABELS.get(item.source, item.source)
        counts[label] = counts.get(label, 0) + 1
    parts = "，".join(f"{label} {count} 张" for label, count in counts.items())
    total = sum(item.size for item in references)
    return f"{len(references)} 张（{parts}，共 {total // 1024} KB）"

# -- 参考图引用链与会话路由 ------------------------------------------------

# 两种参考图来源：消息里现发的图是「临时参考」，网页上传并命名的图是
# 「人物库」。临时图只在任务期间存在，不入库、不占名字、按消息顺序编号；
# 人物库长期有效、可按名字叫。两者同时出现时逐张标注用途，临时图不得被
# 当成出镜人物的脸。用途文案见 core/refs.py。
TEMP_SOURCE = "temp"
LIBRARY_SOURCE = "library"


@dataclass
class ReferenceSource:
    """记录参考路径、临时或人物库来源标签，以及人类可读用途。"""

    path: Path
    source: str
    purpose: str


def _file_mtime(path: Path) -> float:
    """尽力读取文件修改时间；文件失效或 I/O 失败时返回零，供排序使用。"""
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return 0.0


def collect_chain_images(
    chain: list[Path],
    *,
    exclude_self: bool = True,
    self_path: Path | None = None,
) -> list[Path]:
    """按内容去重收集引用链中的有效文件，保持传入顺序并跳过不可读项。

    exclude_self 为真且能读取 self_path 的摘要时，跳过内容相同的图片；
    无法读取该摘要时不执行头像过滤。每种内容只保留第一条路径。
    """
    seen: set[str] = set()
    kept: list[Path] = []
    self_digest: str | None = None
    if exclude_self and self_path is not None:
        try:
            self_digest = digest_of(self_path)
        except OSError:
            self_digest = None
    for raw in chain:
        path = Path(raw)
        if not path.is_file():
            continue
        try:
            digest = digest_of(path)
        except OSError:
            continue
        if self_digest is not None and digest == self_digest:
            continue
        if digest in seen:
            continue
        seen.add(digest)
        kept.append(path)
    return kept


def resolve_context_refs(
    session: object,
    reply_chain: list[Path],
    *,
    max_files: int = 8,
    attachments: list[Path] | None = None,
    refs_dir: Path | None = None,
    exclude_self: bool = True,
    self_path: Path | None = None,
) -> list[Path]:
    """合并引用链、当前附件和最近图片，按内容去重后按修改时间倒序截取。

    先将 reply_chain 与 attachments 合并去重，再加入会话最近图片；同内容
    保留先遇到的路径，修改时间相同时保持合并顺序，最多返回 max_files 张。
    session 可为带 recent 键的字典，或提供 recent_images/latest_image_paths
    的对象；对象查询使用其可选 sid 属性。最近图片方法失败时尽力继续。
    exclude_self 过滤仅用于引用链和当前附件，最近集合不额外过滤；refs_dir
    参数当前不参与筛选或排序。无可用图片时返回空列表。
    """
    cap = max(1, int(max_files or 8))
    recent: list[Path] = []
    if session is not None:
        if isinstance(session, dict):
            recent = [Path(p) for p in session.get("recent") or []]
        else:
            sid = str(getattr(session, "sid", "") or "")
            recents = getattr(session, "recent_images", None)
            if callable(recents):
                try:
                    recent = [Path(p) for p in recents(sid)]
                except Exception:
                    recent = []
            latest = getattr(session, "latest_image_paths", None)
            if callable(latest):
                try:
                    for path in latest(sid, limit=cap):
                        candidate = Path(path)
                        if candidate not in recent:
                            recent.append(candidate)
                except Exception:
                    pass
    chain = collect_chain_images(
        [*reply_chain, *(attachments or [])],
        exclude_self=exclude_self,
        self_path=self_path,
    )
    combined: list[tuple[float, Path]] = []
    seen_digests: set[str] = set()
    seen_paths: set[Path] = set()
    for raw in [*chain, *recent]:
        path = Path(raw)
        if path in seen_paths or not path.is_file():
            continue
        seen_paths.add(path)
        try:
            digest = digest_of(path)
        except OSError:
            continue
        if digest in seen_digests:
            continue
        seen_digests.add(digest)
        combined.append((_file_mtime(path), path))
    combined.sort(key=lambda item: item[0], reverse=True)
    return [path for _mtime, path in combined[:cap]]


def context_continuation(
    history: list[dict],
    last_ref: object | None = None,
) -> dict:
    """从按时间先后排列的历史条目中，取最近仍有有效文件的图片和提示词。

    不检查任务成功状态。last_ref 匹配条目 ID 时，只查该条及更早范围；
    未给或未找到时查全部历史。返回 images 路径列表与 prompt，无可用文件时
    返回空图片列表和 None 提示词。
    """
    entries = list(history or [])
    start = len(entries)
    if last_ref is not None:
        for index, entry in enumerate(entries):
            if str(entry.get("id", "")) == str(last_ref):
                start = index + 1
                break
    for entry in reversed(entries[:start]):
        if not isinstance(entry, dict):
            continue
        images = entry.get("images") or []
        paths = [Path(p) for p in images if Path(p).is_file()]
        if not paths:
            continue
        return {"images": paths, "prompt": entry.get("prompt") or None}
    return {"images": [], "prompt": None}
