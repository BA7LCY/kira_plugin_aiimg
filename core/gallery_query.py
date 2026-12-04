"""图库查询条件和服务器本地日历转换，不依赖插件框架。"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from math import isfinite
from typing import Any

from .query_utils import escape_like as _escape_like


def _parse_date(value: str, label: str) -> date | None:
    """只接受前端原样传来的 YYYY-MM-DD；空串表示不限定这一端。"""
    if not isinstance(value, str):
        raise ValueError(f"{label}日期必须使用 YYYY-MM-DD 格式")
    if value == "":
        return None
    try:
        day = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{label}日期无效，请使用 YYYY-MM-DD 格式") from exc
    # Python 新版还接受紧凑日期、周日期；接口仍保持同一明确格式。
    if day.isoformat() != value:
        raise ValueError(f"{label}日期必须使用 YYYY-MM-DD 格式")
    return day


def _local_midnight_timestamp(day: date) -> float:
    """由服务器的本地日历规则解释该日午夜，不固定为当前 UTC 偏移。"""
    return datetime.combine(day, time.min).timestamp()


def _date_timestamp(day: date, label: str) -> float:
    """把平台不能表示的本地时间转换为清晰的参数错误。"""
    try:
        value = float(_local_midnight_timestamp(day))
    except (OverflowError, OSError, ValueError, TypeError) as exc:
        raise ValueError(f"{label}日期超出服务器可表示的本地时间范围") from exc
    if not isfinite(value):
        raise ValueError(f"{label}日期超出服务器可表示的本地时间范围")
    return value


def local_date_bounds(
    date_from: str = "", date_to: str = "",
) -> tuple[float | None, float | None]:
    """返回起日午夜含、止日翌日午夜不含的服务器本地时间戳边界。

    翌日按日历加一天后重新解释午夜；夏令时日可能是 23 或 25 小时，
    因此不能在起日或止日时间戳上直接加固定秒数。
    """
    first = _parse_date(date_from, "开始")
    last = _parse_date(date_to, "结束")
    if first is not None and last is not None and first > last:
        raise ValueError("开始日期不能晚于结束日期")
    following = None
    if last is not None:
        try:
            following = last + timedelta(days=1)
        except OverflowError as exc:
            raise ValueError("结束日期超出可表示的日历范围") from exc
    since = _date_timestamp(first, "开始") if first is not None else None
    before = _date_timestamp(following, "结束") if following is not None else None
    return since, before


def _time_bound(value: float, label: str) -> float:
    """拒绝无法绑定为有限时间戳的内部筛选值。"""
    try:
        timestamp = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{label}时间戳无效") from exc
    if not isfinite(timestamp):
        raise ValueError(f"{label}时间戳必须是有限数值")
    return timestamp


def build_gallery_where(
    *, include_archived: bool = False, query: str = "", kind: str = "",
    favorite: bool | None = None, since: float | None = None,
    before: float | None = None, batch_id: str = "", model: str = "",
) -> tuple[str, list[Any]]:
    """为分页、总数和全库迭代构造同一组参数化条件。

    批次采用 EXISTS，避免一个媒体的多条关联把结果和计数重复展开。
    模型和批次按原值等值匹配；空串才表示没有这一条件。
    """
    clauses: list[str] = []
    args: list[Any] = []
    if not include_archived:
        clauses.append("archived = 0")
    name = str(kind or "").strip().lower()
    if name:
        clauses.append("kind = ?")
        args.append(name)
    if favorite is not None:
        clauses.append("favorite = ?")
        args.append(1 if favorite else 0)
    text = str(query or "").strip()
    if text:
        clauses.append(f"prompt LIKE ? ESCAPE '{chr(92)}'")
        args.append(f"%{_escape_like(text)}%")
    if since is not None:
        clauses.append("created_at >= ?")
        args.append(_time_bound(since, "开始"))
    if before is not None:
        clauses.append("created_at < ?")
        args.append(_time_bound(before, "结束"))
    batch = str(batch_id or "")
    if batch:
        clauses.append(
            "EXISTS (SELECT 1 FROM image_batch_links AS batch_link "
            "WHERE batch_link.image_id = images.id AND batch_link.batch_id = ?)"
        )
        args.append(batch)
    historical_model = str(model or "")
    if historical_model:
        clauses.append("model = ?")
        args.append(historical_model)
    return (f" WHERE {' AND '.join(clauses)}" if clauses else ""), args
