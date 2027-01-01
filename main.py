"""Kira AI 生图插件。

支持多服务商图片生成、编辑、自拍、批量出图和 Agnes 视频，
并提供持久任务队列、可逐层查看和编辑的提示词审计记录、
图库与 Web 管理界面。提示词没有写死：
每一项都能在设置页编辑或清空。
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import re
import time
import weakref
from uuid import uuid4
from dataclasses import replace
from datetime import datetime, timedelta
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, BinaryIO, Callable, Sequence
from urllib.parse import urlsplit

import aiohttp

from .compat import kira_runtime
from .compat.notification_tools import NotificationToolSnapshots
from .compat.kira_runtime import (
    BasePlugin,
    PluginPage,
    PageMenu,
    Priority,
    logger,
    on,
    register,
    Group,
    KiraIMMessage,
    KiraMessageBatchEvent,
    KiraMessageEvent,
    MessageChain,
    User,
    Image,
    Sticker,
    Text,
    Video,
    Prompt,
    LLMRequest,
)

from .core import dice as dice_mod
from .core import generation_planning as generation_planning_mod
from .core import media_delivery as media_delivery_mod
from .core import people as people_mod
from .core import refs as refs_mod
from .core import settings as settings_mod
from .core import model_presets as models_mod
from .core import studio as studio_mod
from .core import transfers as transfers_mod
from .core import tool_exposure, upload_delivery, upload_queue
from .core.chains import ChainItem
from .core.debounce import Debouncer
from .core.delivery import (
    DeliveryResult,
    deliver_chain,
)
from .core.http import close_http, current_session
from .core.image_store import ImageStore
from .core.image_format import image_dimensions, validate_image_bytes
from .core.image_params import build_image_params
from .core.memory import ImageMemory
from .core.logbook import clip
from .core.net import (
    URLFetchPolicy,
    ensure_url_allowed,
    origin,
    trusted_origins_from_config,
)
from .core.output_spec import (
    OutputIntent,
    format_output_intent,
    merge_output_intents,
    parse_output_intent,
)
from .core.prompt import (
    MEDIA_HINT_WITH_IMAGES,
    MEDIA_HINT_WITHOUT_IMAGES,
    apply_prefix,
    cast_guard_block,
    identity_lock,
    identity_lock_block,
    parse_outfits,
    reference_note,
    render_template,
    solo_guard_block,
)
from .core import refbridge
from .core import errors as errors_mod
from .core import export as export_mod
from .core import gallery_export as gallery_export_mod
from .core import gallery_query as gallery_query_mod
from .core import gallery_history as gallery_history_mod
from .core.async_io import run_in_thread_uncancellable
from .core.param_tiers import ParamTiers
from .core.provider_registry import ProviderRegistry
from .core.provider_stats import ProviderStats
from .core.providers.base import (
    AcceptedThenFailedError,
    FormatMismatchError,
    StopProviderChain,
    resolve_preset_video_mode,
)
from .core.queue import (
    QueueClosedError,
    QueueDuplicateError,
    QueueFullError,
    TaskQueue,
    UserLimitError,
)
from .core.task_store import INTERRUPTED, TaskRecord, TaskStore, new_owner_id
from .core.video_file import download_video

# 本插件注册的工具名称；在最终通知轮次中从大模型工具集移除，
# 以免递归调用。
TOOL_NAMES = (
    "generate_image",
    "edit_image",
    "generate_video",
    "find_image",
    "list_image_models",
    "studio_list",
    "flow_image_tool",
)

# 允许重跑或清理的任务状态；重启遗留的任务会结束为中断状态，
# 而不是再次提交到上游。
_TERMINAL_STATUSES = ("succeeded", "partial", "failed", "cancelled", INTERRUPTED)

# 只读查询不受白名单限制，但除非关闭隔离，
# 查询范围仍限于调用者自己的会话。
READ_ONLY_TOOLS = ("find_image", "list_image_models", "studio_list")

# 装上本插件就由它独占生图、改图、自拍与视频：框架和其他插件注册的同名工具一律摘掉。
# 这些同名工具走别人的模型、不认这里的参数，模型按名字选到就会失败。
FOREIGN_TOOL_NAMES = ("generate_image", "edit_image", "generate_video", "generate_selfie")

IMAGE_KINDS = ("generate_image", "edit_image", "generate_selfie", "generate_image_batch")

# 一次调用、插件内部逐张出图的批量任务：换图/自拍与文生图共用同一套子项执行器。
BATCH_KINDS = ("generate_image_batch", "edit_image_batch", "generate_selfie_batch")
# 批量种类没有独立的链路与模型特性，一律回到底层功能上判定。
BATCH_BASE_FEATURE = {
    "generate_image_batch": "generate_image",
    "edit_image_batch": "edit_image",
    "generate_selfie_batch": "generate_selfie",
}
# 进度问句里把内部任务种类翻成人话；只用于说明，不参与路由。
_KIND_TEXT = {
    "generate_image": "文生图",
    "generate_image_batch": "文生图批量",
    "edit_image": "改图",
    "edit_image_batch": "改图批量",
    "generate_selfie": "自拍",
    "generate_selfie_batch": "自拍批量",
    "generate_video": "视频",
    "flow_tool": "Flow 图片工具",
}
# 投递状态也翻成一句能直接说给用户听的话。
_DELIVERY_TEXT = {
    "sent": "已经发到这个会话",
    "partial": "只送到一部分",
    "failed": "没有发出去",
    "unknown": "不确定有没有发出去",
}
# 批量失败汇总里把内部错误分类翻成人话。
_ERROR_CLASS_TEXT = {
    "non_retryable": "接口报错",
    "retryable": "接口异常",
    "rate_limited": "限流",
    "safety": "安全拦截",
    "format": "格式不符",
    "cooling": "冷却跳过",
}

# 逐张规划后，这些槽位属于这一张自己的参考图；子项没给就清掉父任务那套。
_BATCH_REFERENCE_KEYS = (
    "input_image", "base_index", "reference_images", "reference_roles",
    "identity_slots", "people_slots",
)

# 承载真实人物的图片槽位：身份锁固定其面孔，
# 避免长指令让出镜人物失去原有相貌。
_IDENTITY_ROLES = frozenset({"persona", "subject"})

# 参考图索引读不出来时统一回这句：宁可让用户重试，也不要把别的人物的名字和授权名单洗掉。
_INDEX_BUSY = "参考图索引暂时读不出来，请稍后重试"

# 带反馈重试时「上一次任务」的候选类型：图片任务之间可以互相重试，视频只跟视频比。
RETRY_VIDEO_KINDS = ("generate_video",)

# 摄影棚导入不再设插件级大小上限：NAI 的整库导出可能很大，用户要求照单全收。
_VIDEO_RATIOS = ("21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
_VIDEO_SECONDS = (4, 12)
_FLOW2API_VIDEO_SECONDS = (3, 15)

_NOTIFY_MARKER = "_aiimg_task"
_ERROR_MARKER = "_aiimg_task_error"
# 通知事件正文只负责触发模型轮次；事实由 _inject_task_notification 注入一次。
_NOTIFICATION_TRIGGER = "[AIIMG_TASK_NOTIFICATION]"
# 已提交任务等待确认消息的最长时间。
_ACK_WATCH_TTL = 300.0
# Successful enqueue reply for the chat model: answer once in persona without
# mentioning background details. The accepted next_step uses this text verbatim.
_ACK_QUEUED = "任务已受理，无需重复提交，也不要再次调用生成工具。请根据当前人设和用户的请求，自然地回应一句。不要提及任务、排队、提交、生成进度等后台信息，不要复述工具返回内容。只输出一个 <msg>。如果此前已经回应过，则无需再次回复。"
_ACK_REUSED = "同一条请求已经有一个任务在处理，出图后会直接通知你；这次没有新建任务，不要再提交。"
# 拒绝时统一的下一步：模型照着做就不会重复提交，也不会改用别的插件。
_DENIED_NEXT_STEP = "把原因直接说给用户；这次没有创建任务，不要重复提交相同请求，也不要改用其他插件的生图或视频工具。"
# 工具结果是给模型看的，模型常照着字段名念给用户；统一要求它说人话。
# 放在工具返回里而不是 system 里：工具返回在会话尾部，不会破坏上游前缀缓存。
_SPEAK_NATURALLY = "回用户时用你自己的话说，别把字段名或这段 JSON 念出来。"
# 内部用的短原因码换成用户能看懂的话，模型转述时不用自己猜。
_REASON_TEXT = {
    "白名单": "当前账号不在白名单里，不能用这个功能。",
    "功能关闭": "这个功能在设置里关掉了。",
    "插件未就绪": "插件还没就绪（正在启动或已经停止）。",
    "没有可以重试的任务": "这个会话里还没有能重试的任务。",
    "内部错误": "插件内部出错了，这次请求没有完成。",
}


def _with_speak(step: str) -> str:
    """给「下一步」补一句用自己的话转述，避免模型把结构体原样念给用户。"""
    step = (step or "").strip()
    return f"{step}{_SPEAK_NATURALLY}" if step else _SPEAK_NATURALLY


_THUMB_CACHE = "private, max-age=604800, no-transform"
_PREVIEW_CACHE = "private, max-age=86400, no-transform"
_ORIGINAL_CACHE = "no-store"

# 直接取自对话的图片；其余额度留给带角色标签的参考上传图。
# 硬上限在 refbridge 中定义。
_ATTACHMENT_LIMIT = people_mod.MAX_TOTAL_REFERENCES

# 一条消息里最多放几张图；超了分条，单条失败再逐张补发。
_IMAGES_PER_MESSAGE = 4

PLUGIN_ID = "kira_plugin_aiimg"

_VERSION_CACHE: str | None = None


def _plugin_version() -> str:
    """为 Web 管理界面的页脚一次性读取插件清单版本号。"""
    global _VERSION_CACHE
    if _VERSION_CACHE is None:
        try:
            data = json.loads(
                (Path(__file__).resolve().parent / "manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            _VERSION_CACHE = str(data.get("version") or "")
        except Exception:
            _VERSION_CACHE = ""
    return _VERSION_CACHE

# 由框架自带的 kira-ai 插件注册的标签。
_BUILTIN_MEDIA_TAGS = frozenset({"img", "selfie", "video"})


def _is_builtin_media_tag(tag: Any) -> bool:
    """仅内置插件声明的标签实例返回 True。

    其他插件可能复用相同标签名（NAI Studio 会注册 img），
    因此以声明模块区分，而不是以标签名区分。
    """
    if getattr(tag, "name", "") not in _BUILTIN_MEDIA_TAGS:
        return False
    return "builtin_plugins" in (type(tag).__module__ or "")


def _facts_text(facts: dict[str, Any]) -> str:
    """为提示词设置为空的轮次提供机器可读事实。

    这里直接发送固定句子会变成插件自己说话；用一行 JSON
    保留由人格决定可见措辞的空间，同时给模型提供
    表述结果所需的字段。
    """
    cleaned = {
        str(key): value
        for key, value in (facts or {}).items()
        if str(value if value is not None else "").strip()
    }
    return json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))


def _delivery_hint(facts: dict[str, Any]) -> str:
    """告诉模型媒体已经由插件直接发出去了。

    完成通知轮原本只给了事实，模型分不清「图已经发好」和「图在某个目录等它去发」，
    于是拿框架的文件工具去猜目录，最后白跑几次调用才回一句话。这里把结论说明白，
    并且禁止它再发一遍（重复发送在群里就是刷屏）。
    """
    status = str(facts.get("status") or "")
    delivery = str(facts.get("delivery") or "")
    failed = str(facts.get("failed_count") or "")
    tail = "不要调用任何工具，也不要在回复里用 <file> 或图片标签重发；只回一两句人设化的话。"
    if facts.get("delivery_mode") == "link":
        return upload_delivery.link_hint(facts) + tail
    if status in ("succeeded", "partial"):
        if delivery == "failed":
            return "图片或视频这次没有发出去，情况写在上面的投递信息里。" + tail
        text = "结果已经由插件直接发到这个会话里了，就在这条消息旁边。"
        if delivery == "partial":
            text = "有一部分结果已经由插件直接发到这个会话里了；没发出去的部分不要自己找文件补发。"
        # 通知轮里模型看不到图，只拿到几张和投递结果；没有这句它会把提示词
        # 当成画面描述照抄一遍，等于凭空编造自己没看到的细节。
        text += "只说明结果，不要描述画面内容——你看不到图，照着提示词描绘等于编造。"
        if failed:
            text += f"另外有 {failed} 张没有成功。"
        return text + tail
    if status == "failed":
        return "图片或视频这次没有发出去，情况写在上面的投递信息里。" + tail
    return "这一轮只说明结果和下一步。" + tail


def _notification_extra(event: Any) -> dict:
    """查找批次事件消息中的 aiimg 标记。"""
    candidates: list[Any] = list(getattr(event, "messages", None) or [])
    extras: list[Any] = [getattr(item, "extra", None) for item in candidates]
    extras.append(getattr(event, "extra", None))
    for extra in extras:
        if isinstance(extra, dict) and (
            extra.get(_NOTIFY_MARKER) or extra.get(_ERROR_MARKER)
        ):
            return extra
    return {}


def _looks_like_image(data: bytes) -> bool:
    """要求图片经过验证且可解码，不能只凭文件头判断。"""
    try:
        validate_image_bytes(data, allow_svg=True)
    except ValueError:
        return False
    return True


def _studio_random_schema() -> dict:
    return {
        "type": "array",
        "items": {"type": "string", "enum": [*studio_mod.CATEGORIES, "all"]},
        "description": (
            '摄影棚自动随机只允许未指定的分类，交给随机的部分不要再写死。'
            'Cosplay 避开发型和服装，复刻整图填 []；省略或 ["all"] 沿用原规则。用户主动要求抽取优先。'
        ),
    }


# 自拍没有画面描述时的默认提示词：只用于自拍，避免模型为了填必填参数自己编场景。
_SELFIE_DEFAULT_PROMPT = "自然真实的人像照片"

# 自拍提示词前缀：配置留空时用这段内置默认。
# 它只决定人物身份参考、用户要求优先级和基础质感；不写死风格、视角或动作。
_SELFIE_PROMPT_PREFIX_DEFAULT = (
    "请根据人物参考图创作一张符合用户要求的人像图片：\n"
    "1) 人物长相以人物参考图里的人脸身份为准，保持五官和气质一致。\n"
    "2) 其它参考图只作服装、姿势、构图或场景参考，不改变人物身份。\n"
    "3) 用户指定的图像类型、拍摄视角、构图、动作、光线、色调和风格优先，"
    "不要擅自改成别的拍摄方式。\n"
    "4) 未指定风格时用自然真实的照片质感，保留自然光影和真实皮肤纹理，"
    "细节清楚但不过度磨皮或美化。\n"
    "5) 不拼图，不加边框、水印或签名，不出现乱码文字。"
)

# 自拍专用拍摄策略：始终拼在用户原话之后。
# 它只说明拍摄设备怎么出现，不能覆盖用户明确要求。
_SELFIE_CAPTURE_POLICY = (
    "拍摄设备一致性（不要改变用户指定的拍摄视角）："
    "普通手持自拍或前置摄像头自拍时，拍摄设备位于画面外，"
    "不要在成片中额外生成手机、屏幕或相机界面；"
    "只有用户明确要求对镜自拍、手机入镜或展示拍摄设备时，"
    "才让相应设备自然出现，并保持数量、持握位置和镜面反射合理，"
    "不要复制或无故增加其它拍摄设备。"
    "第三人拍摄、恋人视角或定时拍摄时，也不要无故添加拍摄设备或拍摄界面。"
    "人物手势和手持日常物品遵循用户要求。"
    "以上规则只用于保持拍摄逻辑一致，不得覆盖或改写用户明确要求。"
)


class AIImagePlugin(BasePlugin):
    def __init__(self, ctx, cfg):
        super().__init__(ctx, cfg)
        self._data_dir: Path | None = None
        self._registry: ProviderRegistry | None = None
        # 保存配置时换下来的旧连接表：等在跑的任务收尾后再关，避免打断在途请求。
        self._retired_registries: list[ProviderRegistry] = []
        self._stats = ProviderStats(None)
        self._limiters: dict[str, tuple[int, asyncio.Semaphore]] = {}
        self._store: TaskStore | None = None
        self._gallery: ImageStore | None = None
        self._memory: ImageMemory | None = None
        self._queue: TaskQueue | None = None
        self._temp_images: people_mod.TempImageRegistry | None = None
        self._studio: studio_mod.StudioLibrary | None = None
        self._submitting: set[str] = set()
        self._submission_done: set[asyncio.Future[None]] = set()
        # 全库读取、历史准备和导出线程都要在关闭存储前收齐。
        self._export_tasks: set[asyncio.Task] = set()
        self._transfer_tasks: set[asyncio.Task] = set()
        self._api_io_tasks: set[asyncio.Task] = set()
        self._uploads: upload_delivery.ImageUploads | None = None
        self._transfers: transfers_mod.TransferStore | None = None
        self._transfer_timer: asyncio.TimerHandle | None = None
        self._gallery_history_task: asyncio.Task[None] | None = None
        self._gallery_history_ready = False
        self._recovery_tasks: dict[str, asyncio.Task] = {}
        self._terminating = False
        self._termination_task: asyncio.Task[None] | None = None
        # 多个实例共用数据目录时，用于标识当前进程。
        self._owner = new_owner_id()
        self._config_lock = asyncio.Lock()
        self._studio_api_lock = asyncio.Lock()
        self._refs_api_lock = asyncio.Lock()
        self._config_panel_cache: tuple[tuple, dict] | None = None
        self._ready = False
        self._builtin_tags_logged = False
        # 初始化失败时留住原因，页面顶部要能看到，不能静默变成「插件在、页面没了」。
        self._startup_error = ""
        # 合并几秒内重复提交的相同请求。
        self._debounce = Debouncer(0.0)
        # 去重查重与记占之间的锁：同一把锁内完成「查重→建任务→提交→记占」，
        # 避免并发相同请求同时通过查重各建一条任务。
        self._dedup_lock = asyncio.Lock()
        # 记住服务商明确拒绝的调节参数，避免再次发送这些参数
        # （参数档位降级）。
        self._tiers = ParamTiers(None)
        # 已提交任务、但还欠用户一条确认消息的轮次。
        self._ack_watch: dict[int, dict[str, Any]] = {}
        self._notification_tools = NotificationToolSnapshots()

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    async def initialize(self):
        """初始化；任何异常都留档后正常返回，保证控制台页面还能注册出来。"""
        self._notification_tools.clear()
        try:
            await self._initialize()
        except Exception as exc:
            self._startup_error = f"{type(exc).__name__}: {exc}"
            self._ready = False
            logger.error(
                "[aiimg] 插件初始化失败，页面仍会打开但功能不可用：%s",
                self._startup_error,
                exc_info=True,
            )

    def _normalize_config_in_place(self) -> None:
        """把配置补齐成完整形状，两个设置页看到同一份值。

        框架把同一个 dict 交给插件，就地改它，框架页读到的就是补全后的值。
        """
        current = self.plugin_cfg
        if not isinstance(current, dict):
            return
        try:
            normalized = settings_mod.normalize(current)
        except ValueError as exc:
            logger.warning("[aiimg] 配置不完整，按原样启动：%s", exc)
            return
        if not isinstance(normalized, dict):
            return
        current.clear()
        current.update(normalized)

    async def _initialize(self):
        started = time.perf_counter()
        self._normalize_config_in_place()
        self._data_dir = self.ctx.get_plugin_data_dir()
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._debounce.configure(
            self._number(self._cfg("section_queue", "debounce_seconds", default=3), 0, minimum=0)
        )
        self._stats = ProviderStats(self._data_dir)
        self._configure_stats()
        self._tiers = ParamTiers(self._data_dir / ParamTiers.FILENAME)
        self._store = TaskStore(self._data_dir)
        self._temp_images = people_mod.TempImageRegistry(self._data_dir / "temporary-images")
        self._studio = studio_mod.StudioLibrary(self._data_dir)
        self._transfers = transfers_mod.TransferStore(self._data_dir)
        self._gallery = ImageStore(self._data_dir, {
            "gallery": self._cfg("section_gallery"),
        })
        self._uploads = upload_delivery.ImageUploads(
            self._data_dir, self._upload_config, logger, gallery_lookup=self._gallery.find_by_path,
        )
        self._memory = ImageMemory(self._data_dir / "image_memory.sqlite3")
        logger.debug("[aiimg] 图片记忆：%s", self._memory.db_path.name)
        self._registry = ProviderRegistry(
            self._provider_config(),
            data_dir=self._data_dir,
            policy=self._fetch_policy(),
            image_max_bytes=self._advanced_max_bytes(),
        )
        self._build_queue()
        self._queue.on_finished(self._on_task_finished)
        interrupted = self._queue.startup_guard()
        restored = self._store.list_active()
        if restored:
            logger.info("[aiimg] 发现 %d 个没跑完的任务，接着处理", len(restored))
        await self._queue.start()
        self._ready = True
        for task_id in interrupted:
            record = self._store.get(task_id)
            if record is None or not record.sid:
                continue
            await self._safe_send(
                record.sid,
                MessageChain([
                    Text(_facts_text({
                        "task_id": record.task_id,
                        "kind": record.kind,
                        "status": INTERRUPTED,
                    })),
                ]),
            )
        for error in self._registry.validate():
            logger.warning("[aiimg] 服务商配置有误：%s", error)
        gallery = self._gallery.stats() or {}
        logger.info(
            "[aiimg] 数据目录 %s，画廊 %d 张（收藏 %d，占用 %.1f MB）",
            self._data_dir,
            int(gallery.get("count") or 0),
            int(gallery.get("favorites") or 0),
            int(gallery.get("bytes") or 0) / (1024 * 1024),
        )
        for provider in self._registry.image_provider_ids():
            settings = self._registry.get_settings(provider)
            logger.info(
                "[aiimg] 服务商 %s 类型=%s 模型=%s 并发=%s 异步=%s",
                provider,
                settings.template_key,
                settings.model or "-",
                settings.max_concurrent or "不限",
                settings.async_mode,
            )
        for provider in self._registry.video_provider_ids():
            settings = self._registry.get_settings(provider)
            logger.info(
                "[aiimg] 视频服务商 %s 模型=%s 尺寸=%s 比例=%s 并发=%s",
                provider,
                settings.model or "-",
                settings.size or "-",
                settings.aspect_ratio or "-",
                settings.max_concurrent or "不限",
            )
        queue_cfg = self._cfg("section_queue", default={}) or {}
        logger.info(
            "[aiimg] 队列：并行 %s，容量 %s，批量 %s×%s，每用户图片 %s / 视频 %s",
            queue_cfg.get("max_running", "-"),
            queue_cfg.get("max_queued", "-"),
            queue_cfg.get("max_batch_items", "-"),
            queue_cfg.get("batch_concurrency", "-"),
            queue_cfg.get("max_user_image_tasks", "-"),
            queue_cfg.get("max_user_video_tasks", "-"),
        )
        logger.info("[aiimg] 已载入 %d 个生图服务商 / %d 个视频服务商",
                    len(self._registry.image_provider_ids()),
                    len(self._registry.video_provider_ids()))
        logger.info(
            "[aiimg] 初始化完成，用时 %.0f 毫秒", (time.perf_counter() - started) * 1000
        )
        # 旧任务行和未被引用的配图不影响首个请求，等插件报告就绪后再清理。
        self._housekeeping = asyncio.create_task(self._deferred_housekeeping())

    async def _deferred_housekeeping(self) -> None:
        await asyncio.sleep(0)
        started = time.perf_counter()

        async def sweep() -> None:
            await self._retry_terminal_image_cleanup()
            await asyncio.to_thread(self._prune_old_tasks)
            library = self._studio
            if library is not None:
                try:
                    await asyncio.to_thread(library.prune_orphan_images, startup=True)
                except OSError:
                    logger.debug("[aiimg] 摄影棚孤儿配图检查未完成", exc_info=True)
            transfers = self._transfers
            if transfers is not None:
                try:
                    removed = await asyncio.to_thread(transfers.cleanup_expired)
                    if removed["uploads"] or removed["exports"]:
                        logger.info(
                            "[aiimg] 启动清理过期传输：上传 %d 个、导出 %d 个",
                            removed["uploads"], removed["exports"],
                        )
                except OSError:
                    logger.debug("[aiimg] 过期传输清理未完成", exc_info=True)

        sweeping = asyncio.create_task(sweep())
        try:
            await asyncio.shield(sweeping)
        except asyncio.CancelledError:
            # 即使多次取消，也要等文件系统和 SQLite 线程结束再关闭资源。
            finished = asyncio.gather(sweeping, return_exceptions=True)
            while not finished.done():
                try:
                    await asyncio.shield(finished)
                except asyncio.CancelledError:
                    continue
            raise
        logger.debug(
            "[aiimg] 后台清理用时 %.0f 毫秒", (time.perf_counter() - started) * 1000
        )
        if self._transfers is not None and self._transfers.has_entries():
            self._schedule_transfer_cleanup()

    def _schedule_transfer_cleanup(self, delay: float = 3600.0) -> None:
        """有传输文件时才挂定时器；没有文件就不留空转任务。"""
        if self._terminating or self._transfers is None:
            return
        if not self._transfers.has_entries():
            return
        timer = self._transfer_timer
        if timer is not None and not timer.cancelled():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._transfer_timer = loop.call_later(max(0.0, float(delay)), self._start_transfer_cleanup)

    def _start_transfer_cleanup(self) -> None:
        self._transfer_timer = None
        if self._terminating or self._transfers is None:
            return
        task = asyncio.create_task(self._cleanup_transfers())
        self._transfer_tasks.add(task)
        task.add_done_callback(self._transfer_tasks.discard)

    async def _cleanup_transfers(self) -> None:
        transfers = self._transfers
        if transfers is None:
            return
        try:
            removed = await self._run_api_io(transfers.cleanup_expired)
            if removed["uploads"] or removed["exports"]:
                logger.info(
                    "[aiimg] 定时清理过期传输：上传 %d 个、导出 %d 个",
                    removed["uploads"], removed["exports"],
                )
        except Exception as exc:
            logger.warning("[aiimg] 过期传输清理失败：%s", type(exc).__name__)
        finally:
            if not self._terminating and transfers.has_entries():
                self._schedule_transfer_cleanup()

    async def terminate(self):
        self._ready = False
        self._notification_tools.clear()
        self._terminating = True
        if self._termination_task is None:
            # 所有调用者共用一次关闭操作；取消某个调用者不能遗弃
            # 输入快照、回调或后台数据库工作。
            self._termination_task = asyncio.create_task(self._terminate_resources())
        closing = self._termination_task
        cancelled: asyncio.CancelledError | None = None
        while not closing.done():
            try:
                await asyncio.shield(closing)
            except asyncio.CancelledError as exc:
                if cancelled is None:
                    cancelled = exc
        if cancelled is not None:
            if not closing.cancelled():
                failure = closing.exception()
                if failure is not None:
                    logger.error("[aiimg] 取消停机等待后，资源收尾失败：%s", failure)
            raise cancelled
        closing.result()

    async def _terminate_resources(self) -> None:
        timer = self._transfer_timer
        if timer is not None and not timer.cancelled():
            timer.cancel()
        self._transfer_timer = None
        housekeeping = getattr(self, "_housekeeping", None)
        if housekeeping is not None and not housekeeping.done():
            housekeeping.cancel()
        if self._queue is not None:
            await self._queue.stop()
        if self._uploads is not None:
            await self._uploads.close()
            self._uploads = None
        if housekeeping is not None:
            await asyncio.gather(housekeeping, return_exceptions=True)
            self._housekeeping = None
        pending_submissions = list(self._submission_done)
        if pending_submissions:
            await asyncio.gather(*pending_submissions, return_exceptions=True)
        pending_recoveries = list(self._recovery_tasks.items())
        for _, task in pending_recoveries:
            task.cancel()
        if pending_recoveries:
            await asyncio.gather(*(task for _, task in pending_recoveries), return_exceptions=True)
            for task_id, _ in pending_recoveries:
                record = self._store.get(task_id) if self._store is not None else None
                recovery = record.extra.get("video_recovery", {}) if record is not None else {}
                if recovery.get("state") in ("queued", "querying", "downloading", "sending"):
                    state = "unknown" if recovery.get("send_started_at") else "interrupted"
                    self._update_video_recovery(task_id, state, finished_at=int(time.time()))
            self._recovery_tasks.clear()
        # 已派发的接口线程先收尾，之后才关闭它们读取的存储。
        pending_api_io = list(self._api_io_tasks)
        if pending_api_io:
            await asyncio.gather(*pending_api_io, return_exceptions=True)
        pending_transfers = list(self._transfer_tasks)
        if pending_transfers:
            await asyncio.gather(*pending_transfers, return_exceptions=True)
            self._transfer_tasks.clear()
        pending_exports = list(self._export_tasks)
        if pending_exports:
            await asyncio.gather(*pending_exports, return_exceptions=True)
            self._export_tasks.clear()
        if self._gallery is not None:
            await self._gallery.close()
        if self._memory is not None:
            self._memory.close()
        for retired in self._retired_registries:
            await self._close_registry(retired)
        self._retired_registries.clear()
        if self._registry is not None:
            await self._registry.close()
        if self._store is not None:
            self._store.close()
        await close_http()

    # ------------------------------------------------------------------
    # 配置辅助方法
    # ------------------------------------------------------------------

    def _cfg(self, *path: str, default: Any = None) -> Any:
        node = self.plugin_cfg or {}
        for key in path:
            if not isinstance(node, dict):
                return default
            node = node.get(key)
        return node if node is not None else default

    @staticmethod
    def _number(value: Any, default: float, *, minimum: float | None = None) -> float:
        """把配置值读成数字；手工改坏配置文件时回落默认值，不让插件起不来。"""
        try:
            number = float(value)
        except (TypeError, ValueError):
            logger.warning("[aiimg] 配置值 %r 不是数字，按默认 %s 处理", value, default)
            number = float(default)
        if minimum is not None:
            number = max(minimum, number)
        return number

    def _int_setting(self, section: str, key: str, default: int, *, minimum: int | None = None) -> int:
        """读取一个整型配置；类型错误或超下限时按 schema 默认值处理。"""
        number = int(self._number(self._cfg(section, key, default=default), default, minimum=minimum))
        return number

    def _provider_config(self) -> dict:
        providers = self._cfg("providers", default=[])
        chains = self._cfg("chains", default={})
        return {
            "providers": providers if isinstance(providers, list) else [],
            "chains": chains if isinstance(chains, dict) else {},
        }

    def _current_credential_config(self) -> dict:
        """发现模型时读当前保存配置，不能把热重建前的实例当作当前账户范围。"""
        manager = getattr(self.ctx, "plugin_mgr", None)
        if manager is None:
            # 最小旧接线没有管理器时，仍保留当前实例的完整连接范围。
            return self._provider_config()
        try:
            current = kira_runtime.KiraPluginConfig(lambda: manager, PLUGIN_ID).get_config()
        except Exception as exc:
            raise ValueError("当前连接配置不可读取") from exc
        if not isinstance(current, dict):
            raise ValueError("当前连接配置不可读取")
        return current

    def _resolve_provider_id(self, provider: str) -> str:
        """容忍输入大小写差异，但不重命名已配置的连接 ID。"""
        requested = str(provider or "").strip()
        if not requested:
            return ""
        # 也纳入无效或无密钥的条目，避免输入笔误选中其他账号。
        known = {
            str(entry.get("id") or "").strip()
            for entry in self._provider_config()["providers"]
            if isinstance(entry, dict)
        }
        if self._registry:
            for method in ("image_provider_ids", "video_provider_ids"):
                getter = getattr(self._registry, method, None)
                if getter is not None:
                    known.update(getter())
        if requested in known:
            return requested
        folded = requested.casefold()
        matches = sorted(value for value in known if value.casefold() == folded)
        if len(matches) > 1:
            raise ValueError(
                f"服务商 ID {requested} 大小写匹配不唯一，请使用配置中的完整 ID：{'、'.join(matches)}"
            )
        return matches[0] if matches else requested

    def _features(self, key: str, default: str = "") -> str:
        return str(self._cfg("section_features", key, default=default) or default).strip()

    def _prompts(self, key: str, default: str = "") -> str:
        """从提示词设置卡读取一个文本字段。"""
        return str(self._cfg("section_prompts", key, default=default) or default).strip()

    def _fetch_policy(self) -> URLFetchPolicy:
        """根据连接配置与高级配置区构建获取策略。"""
        advanced = self._cfg("section_advanced") or {}
        if not isinstance(advanced, dict):
            advanced = {}
        trusted_result = set()
        for line in str(advanced.get("trusted_result_origins") or "").splitlines():
            value = origin(str(line).strip())
            if value:
                trusted_result.add(value)
        # 旧的 fake_ip_* 字段不再读取；结果遇到 fakeIP 或内网地址时，
        # 只由结果地址白名单和“允许内网结果地址”开关决定是否放行。
        return URLFetchPolicy(
            trusted_origins=trusted_origins_from_config(self._provider_config()),
            trusted_result_origins=frozenset(trusted_result),
            allow_private_result_origins=bool(advanced.get("allow_private_result_origins")),
        )

    def _advanced_max_bytes(self) -> int | None:
        """读取高级配置区的字节上限；None 表示保留内置默认值。"""
        advanced = self._cfg("section_advanced") or {}
        if not isinstance(advanced, dict):
            advanced = {}
        value = advanced.get("image_max_mb")
        try:
            return max(1, int(value)) * 1024 * 1024 if value else None
        except (TypeError, ValueError):
            return None

    async def _download_video(self, url: str, provider_id: str = "") -> Path:
        advanced = self._cfg("section_advanced") or {}
        if not isinstance(advanced, dict):
            advanced = {}
        max_bytes = int(self._number(advanced.get("video_max_mb"), 256, minimum=1)) * 1024 * 1024
        timeout = int(self._number(advanced.get("download_timeout_seconds"), 120, minimum=5))
        parallel = advanced.get("video_parallel_download")
        return await download_video(
            url,
            self._data_dir / "gallery",
            self._fetch_policy(),
            max_bytes=max_bytes,
            timeout=timeout,
            headers=self._video_headers(url, provider_id),
            parallel=True if parallel is None else bool(parallel),
        )

    def _video_headers(self, url: str, provider_id: str) -> dict[str, str]:
        """仅向服务商源站提供凭据，不随重定向发送给 CDN。"""
        if not provider_id:
            return {}
        try:
            settings = self._registry.get_settings(provider_id)
        except Exception:
            return {}
        if settings is None:
            return {}
        host = origin(str(url or ""))
        provider_origins = {
            origin(str(value))
            for value in (
                settings.base_url,
                settings.server_url,
                settings.full_generate_url,
                settings.full_edit_url,
            )
            if value
        }
        if not host or host not in provider_origins:
            return {}
        key = settings.api_keys[0] if settings.api_keys else ""
        return {"Authorization": f"Bearer {key}"} if key else {}

    def _consecutive_failures(self, provider_id: str) -> int:
        for entry in self._stats.snapshot():
            if entry["id"] == provider_id:
                return int(entry["consecutive_failures"])
        return 0

    def _denied(self, action: str, reason: str, *, next_step: str = "") -> str:
        """返回拒绝事实：结论、动作、原因和下一步都给全，读起来是同一套说法。"""
        logger.info("[aiimg] 拒绝 %s：%s", action, reason)
        return json.dumps(
            {
                "status": "denied",
                "action": action,
                "reason": _REASON_TEXT.get(reason, reason),
                "task_created": False,
                "next_step": _with_speak(next_step or _DENIED_NEXT_STEP),
            },
            ensure_ascii=False, separators=(",", ":"),
        )

    def _image_preflight_denied(self, action: str, reason: str, *, use_edit: bool = False) -> str:
        """让模型把可纠正的输入问题说给用户，而不是反复调用或排查系统。"""
        if use_edit:
            step = "原话已明确人物且可用改图时，改用 edit_image 并填 people；否则直接询问。不要再用文生图，也不要查系统。"
        else:
            step = "把原因直接告诉用户；缺信息只问一句。不要重复提交相同请求，也不要用其他工具排查。"
        return self._denied(action, reason, next_step=step)

    def _queue_refusal(self, action: str, exc: Exception) -> str:
        """队列拒绝也转成事实，计数器仍只记入日志。"""
        if isinstance(exc, QueueFullError):
            reason = "队列满了，这次没接单。"
            step = "过几分钟再让用户重试一次；这次没有创建任务。"
        elif isinstance(exc, QueueClosedError):
            reason = "插件正在停止，这次没接单。"
            step = "等插件重新就绪再试；这次没有创建任务。"
        else:
            reason = "同一个人同时进行的任务太多，这次没接单。"
            step = "等前面那些任务做完再试；这次没有创建任务。"
        return self._denied(action, reason, next_step=step)

    @staticmethod
    def _query_error(action: str, reason: str, next_step: str) -> str:
        """查询类工具也用一套说法：结论、动作、原因、下一步，顺便保留旧的 ok/error。"""
        return json.dumps(
            {
                "status": "error", "action": action, "reason": reason,
                "next_step": _with_speak(next_step), "ok": False, "error": reason,
            },
            ensure_ascii=False, separators=(",", ":"),
        )

    @staticmethod
    def _query_ok(action: str, payload: dict[str, Any], *, next_step: str = "") -> str:
        result: dict[str, Any] = {"status": "ok", "action": action}
        result.update(payload)
        result["ok"] = True
        if next_step:
            result["next_step"] = _with_speak(next_step)
        return json.dumps(result, ensure_ascii=False, separators=(",", ":"))

    def _flag(self, section: str, key: str, default: bool = True) -> bool:
        value = self._cfg(section, key)
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("1", "true", "yes", "on")

    def _feature_on(self, key: str, default: bool = True) -> bool:
        return self._flag("section_features", key, default)

    def _studio_on(self, key: str, default: bool = True) -> bool:
        """从负责自拍设置的素材库配置区读取一个开关。"""
        return self._flag("section_studio", key, default)

    def _studio_text(self, key: str, default: str = "") -> str:
        return str(self._cfg("section_studio", key, default=default) or default).strip()

    def _compat(self, key: str, default: Any = None) -> Any:
        value = self._cfg("section_compat", key)
        return default if value is None else value

    @staticmethod
    def _lines(value: Any) -> list[str]:
        """读取按行配置的设置，支持文本或列表存储形式。"""
        if isinstance(value, str):
            return [line.strip() for line in value.splitlines() if line.strip()]
        if isinstance(value, (list, tuple)):
            return [str(item).strip() for item in value if str(item).strip()]
        return []

    def _preset_map(self, kind: str) -> dict[str, str]:
        """将 "name: prompt" 格式的预设行解析为查询表。"""
        key = {
            "generate": "draw_presets",
            "edit": "edit_presets",
            "video": "video_presets",
        }.get(kind, "draw_presets")
        raw = self._cfg("section_prompts", key, default="")
        presets: dict[str, str] = {}
        for line in self._lines(raw):
            text = str(line or "").strip()
            if not text:
                continue
            name, sep, value = text.partition(":")
            if not sep or not name.strip() or not value.strip():
                continue
            presets[name.strip().lower()] = value.strip()
        return presets

    def _apply_preset(self, prompt: str, preset: str, kind: str) -> tuple[str, str]:
        """在调用者的提示词前添加指定预设；忽略未知名称。"""
        name = str(preset or "").strip()
        presets = self._preset_map(kind)
        text = presets.get(name.lower()) if name else ""
        if not text:
            # 模型有时只把预设名称作为提示词，
            # 并把 preset 留空或填成未知值。完全匹配的名称
            # is still a hit; "手办化一下" is not.
            candidate = str(prompt or "").strip().strip("。．.！!？?，,、 ")
            if candidate.lower() in presets:
                name = candidate
                text = presets[candidate.lower()]
        if not text:
            return prompt, ""
        return f"{text} {str(prompt or '').strip()}".strip(), name

    async def _persona_reference(self) -> Path | None:
        """当前人格的参考照片；没有可用照片时返回 None。"""
        manager = getattr(self.ctx, "persona_mgr", None)
        if manager is None:
            return None
        try:
            reference = await kira_runtime.KiraPersona(
                lambda: getattr(self.ctx, "persona_mgr", None),
            ).reference_image()
        except Exception as exc:
            logger.warning("[aiimg] 读取人设参考图失败：%s", exc)
            return None
        if not reference:
            return None
        path = Path(str(reference))
        return path if path.is_file() else None

    async def _selfie_reference_plan(
        self, roles: list[str] | None = None
    ) -> list[tuple[Path, str]]:
        """自拍始终使用当前人格；上传图片作为有名称的参考库。"""
        persona = await self._persona_reference()
        return [(persona, "persona")] if persona is not None else []

    async def _selfie_references(self) -> list[Path]:
        return [path for path, _role in await self._selfie_reference_plan()]

    def _can_replace_builtin_tag(self, name: str) -> bool:
        """仅在本插件能够提供对应能力时接管内置标签。"""
        if self._registry is None:
            return False
        if name == "video":
            return self._feature_on("video_enabled", default=False) and bool(
                self._registry.video_provider_ids()
            )
        if not self._feature_on("draw_enabled"):
            return False
        if not self._registry.image_provider_ids():
            return False
        if name == "selfie":
            if not self._feature_on("selfie_enabled"):
                return False
            return True
        return True

    def _default_output_for(self, feature: str) -> str:
        table = {
            "generate_image": ("draw_default_output", "1024x1024"),
            "edit_image": ("edit_default_output", "1024x1024"),
            "generate_selfie": ("selfie_default_output", "768x1024"),
            "generate_image_batch": ("draw_default_output", "1024x1024"),
            "edit_image_batch": ("edit_default_output", "1024x1024"),
            "generate_selfie_batch": ("selfie_default_output", "768x1024"),
        }
        key, fallback = table.get(feature, ("", ""))
        return self._features(key, fallback) if key else fallback

    def _build_queue(self) -> None:
        section = self._cfg("section_queue") or {}
        advanced = self._cfg("section_advanced") or {}
        self._queue = TaskQueue(
            self._store,
            max_running=int(self._number(section.get("max_running"), 2, minimum=1)),
            max_queued=int(self._number(section.get("max_queued"), 16, minimum=1)),
            max_user_image_tasks=int(self._number(section.get("max_user_image_tasks"), 1, minimum=1)),
            max_user_video_tasks=int(self._number(section.get("max_user_video_tasks"), 1, minimum=1)),
            retention_hours=int(self._number(section.get("task_retention_hours"), 24, minimum=1)),
            owner=self._owner,
            lease_seconds=self._number(advanced.get("task_lease_seconds"), 120, minimum=30),
        )
        self._queue.on_resume(self._resume_task)

    async def _resume_task(self, record: TaskRecord) -> dict:
        """重新运行进程停止时中断的任务。"""
        limit = self._int_setting("section_advanced", "task_max_attempts", 2, minimum=1)
        if record.attempts > limit:
            raise RuntimeError("任务在进程中断前没跑完，重试次数已经用尽")
        runner, _ = self._task_runner(record.kind)
        logger.info(
            "[aiimg] 接手中断的任务 %s（第 %d 次尝试）", record.task_id, record.attempts
        )
        return await runner(record)

    def _configure_stats(self) -> None:
        section = self._cfg("section_queue") or {}
        self._stats.configure(
            threshold=int(self._number(section.get("provider_failure_threshold"), 3, minimum=1)),
            cooldown=self._number(section.get("provider_cooldown_seconds"), 120, minimum=10),
        )

    def _provider_limiter(self, provider_id: str) -> asyncio.Semaphore | None:
        if self._registry is None:
            return None
        try:
            provider = self._registry.get_settings(provider_id)
        except KeyError:
            return None
        limit = max(0, int(getattr(provider, "max_concurrent", 0) or 0))
        if limit <= 0:
            return None
        cached = self._limiters.get(provider_id)
        if cached is not None and cached[0] == limit:
            return cached[1]
        semaphore = asyncio.Semaphore(limit)
        self._limiters[provider_id] = (limit, semaphore)
        return semaphore

    @asynccontextmanager
    async def _provider_slot(self, provider_id: str):
        semaphore = self._provider_limiter(provider_id)
        if semaphore is None:
            yield
            return
        async with semaphore:
            yield

    def _skip_cooling(self, provider_id: str, upcoming: list[str]) -> bool:
        """跳过冷却中的连接，除非余下所有连接都在冷却。"""
        if self._stats.cooling_seconds(provider_id) <= 0:
            return False
        return any(
            other != provider_id and self._stats.cooling_seconds(other) <= 0
            for other in upcoming
        )

    async def _reload_registry(self) -> None:
        old = self._registry
        self._registry = ProviderRegistry(
            self._provider_config(),
            data_dir=self._data_dir,
            policy=self._fetch_policy(),
            image_max_bytes=self._advanced_max_bytes(),
        )
        if old is not None:
            await self._retire_registry(old)

    def _active_task_count(self) -> int:
        """当前还在跑的任务数；读不到按 0 处理，不让收尾卡住。"""
        try:
            return int(self._store.count_active()) if self._store is not None else 0
        except Exception:
            return 0

    async def _retire_registry(self, registry: ProviderRegistry) -> None:
        """还有任务在跑就先留着旧连接表，等它们收尾再关。"""
        if self._active_task_count() > 0:
            self._retired_registries.append(registry)
            logger.debug("[aiimg] 还有任务在跑，旧连接表留到任务结束后再关")
            return
        await self._close_registry(registry)

    async def _close_retired_registries(self) -> None:
        """队列空闲时关掉挂起的旧连接表。"""
        if not self._retired_registries or self._active_task_count() > 0:
            return
        retired, self._retired_registries = self._retired_registries, []
        for registry in retired:
            await self._close_registry(registry)

    @staticmethod
    async def _close_registry(registry: ProviderRegistry) -> None:
        try:
            await registry.close()
        except Exception:
            logger.debug("[aiimg] 关闭旧连接表失败", exc_info=True)

    async def _apply_config(self) -> None:
        """Web 管理界面保存新配置后，重新加载连接与限额。"""
        await self._reload_registry()
        self._limiters.clear()
        if self._uploads is not None:
            self._uploads.refresh_limits()
        self._configure_stats()
        if self._queue is not None:
            section = self._cfg("section_queue") or {}
            self._queue.apply_limits(
                max_running=int(self._number(section.get("max_running"), 2, minimum=1)),
                max_queued=int(self._number(section.get("max_queued"), 16, minimum=1)),
                max_user_image_tasks=int(self._number(section.get("max_user_image_tasks"), 1, minimum=1)),
                max_user_video_tasks=int(self._number(section.get("max_user_video_tasks"), 1, minimum=1)),
                retention_hours=int(self._number(section.get("task_retention_hours"), 24, minimum=1)),
            )
        if self._gallery is not None:
            changed = self._gallery.update_config({
                "gallery": self._cfg("section_gallery") or {},
            })
            if changed:
                removed = await asyncio.to_thread(self._gallery.clear_derivatives)
                logger.debug("[aiimg] 画廊编码参数变了，清掉 %d 个旧派生文件", removed)
        self._prune_old_tasks()

    def _prune_old_tasks(self) -> None:
        try:
            pruned = self._store.prune_old(
                int(self._cfg("section_queue", "task_retention_hours", default=24) or 24)
            )
            if pruned:
                logger.debug("[aiimg] 清理了 %d 条过期任务记录", pruned)
            orphans = self._store.prune_items()
            if orphans:
                logger.debug("[aiimg] 顺手清掉 %d 条孤立批量子项", orphans)
        except Exception as exc:
            logger.warning("[aiimg] 清理任务记录失败：%s", exc)

    # ------------------------------------------------------------------
    # 访问控制
    # ------------------------------------------------------------------

    @staticmethod
    def _matches_entry(entry: str, keys: list[str]) -> bool:
        """匹配纯用户 ID 或 adapter:ID，不匹配群 ID 或会话 ID。"""
        parts = [part.strip() for part in str(entry or "").split(":")]
        if len(parts) not in (1, 2) or any(not part for part in parts):
            return False
        identity = ":".join(parts)
        return any(people_mod.user_ids_match(identity, key) for key in keys if key)

    def _can_use(self, user_id: str, adapter_name: str = "", group_id: str = "") -> bool:
        """插件使用权限按发送者跨群判断，不连带授予人物权限。"""
        if not user_id:
            return False
        whitelist = self._lines(self._cfg("section_access", "whitelist", default=[]))
        if not whitelist:
            return True
        sender = f"{adapter_name}:{user_id}" if adapter_name and ":" not in user_id else user_id
        return any(self._matches_entry(entry, [sender]) for entry in whitelist)

    def _video_allowed(self, event: Any) -> bool:
        """可选的视频权限门槛同样匹配用户，而不是所在群。"""
        entries = self._lines(self._cfg("section_features", "video_whitelist", default=[]))
        if not entries:
            return True
        return any(self._matches_entry(entry, [self._user_id(event)]) for entry in entries)

    def _scoped(self) -> bool:
        """判断查询是否限于调用者自己的会话。"""
        value = self._cfg("section_access", "session_scope", default=True)
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() not in ("0", "false", "no", "off")

    def _tool_available(self, name: str, event: Any) -> bool:
        """判断本轮是否应看到该工具。

        本轮会移除不可用工具，避免模型承诺
        最终只能被拒绝的能力。
        """
        if name == "generate_video":
            return (
                self._feature_on("video_enabled", default=False)
                and self._video_allowed(event)
                and self._has_model_targets("generate_video")
            )
        if name == "edit_image":
            # 这个工具同时承担改图与自拍，两个开关开一个就能用。
            can_edit = self._feature_on("edit_enabled") and self._has_model_targets("edit_image")
            can_selfie = self._feature_on("selfie_enabled") and self._has_model_targets("generate_selfie")
            return can_edit or can_selfie
        if name == "generate_image":
            return self._feature_on("draw_enabled") and self._has_model_targets("generate_image")
        if name == "flow_image_tool":
            return (
                self._feature_on("flow_tools_enabled", default=True)
                and self._has_flow_providers()
            )
        return True

    def _has_flow_providers(self) -> bool:
        """是否有配好 Key 的 Flow 图像工具连接。"""
        try:
            return any(
                item.get("has_keys")
                for item in self._registry.list_flow_providers()
            )
        except Exception:
            return False

    @on.llm_request()
    async def _hide_unavailable_tools(self, event, req: LLMRequest, *_):
        """将本轮工具列表缩减为当前发送者实际可用的工具。"""
        if not self._ready:
            return
        allowed = self._can_use(
            self._user_id(event), self._adapter_name(event), self._group_id(event)
        )
        for tool_name in TOOL_NAMES:
            if tool_name in READ_ONLY_TOOLS:
                continue
            if allowed and self._tool_available(tool_name, event):
                continue
            try:
                req.tool_set.remove(tool_name)
            except Exception:
                continue

    # ------------------------------------------------------------------
    # 功能链
    # ------------------------------------------------------------------

    def _provider_has_interface(self, provider_id: str) -> bool:
        """没有密钥的连接无法接任务。

        图片和视频后端会发送 Bearer 令牌，因此已配置的连接若密钥
        列表为空，就只是占位。接纳请求时应将其视为不可用，
        不要先接收任务，
        再让它在工作器中必然失败。
        """
        getter = getattr(self._registry, "get_settings", None)
        if getter is None:
            return True
        settings = getter(provider_id)
        return bool(getattr(settings, "api_keys", []))

    def _first_image_provider(self) -> str:
        ids = self._registry.image_provider_ids() if self._registry else []
        for provider_id in ids:
            if self._provider_has_interface(provider_id):
                return provider_id
        return ""

    def _first_video_provider(self) -> str:
        ids = self._registry.video_provider_ids() if self._registry else []
        for provider_id in ids:
            if self._provider_has_interface(provider_id):
                return provider_id
        return ""

    def _model_available(self, feature: str) -> set[str]:
        if self._registry is None:
            return set()
        ids = self._registry.video_provider_ids() if feature == "generate_video" else self._registry.image_provider_ids()
        return {provider_id for provider_id in ids if self._provider_has_interface(provider_id)}

    def _has_models(self, provider_id: str = "") -> bool:
        return any(
            isinstance(row, dict) and (not provider_id or row.get("id") == provider_id)
            and row.get("models")
            for row in self._provider_config()["providers"]
        )

    def _target_usable(self, feature: str, item: ChainItem, *, video_mode: str = "", require_edit: bool = False, require_tams_resource: bool = False) -> bool:
        if item.provider_id not in self._model_available(feature):
            return False
        try:
            getter = getattr(self._registry, "get_settings", None)
            settings = getter(item.provider_id) if callable(getter) else None
            template = str(getattr(settings, "template_key", "") or "")
            if require_tams_resource and template != "tensorart_tams":
                return False
            options = item.model_options
            if options:
                if feature not in (options.get("features") or []):
                    return False
                if template and options.get("template_key") != template:
                    return False
                if feature == "generate_video" and video_mode in models_mod.VIDEO_MODES and video_mode not in options.get("video_modes", []):
                    return False
            editing = require_edit or feature in {"edit_image", "generate_selfie"}
            if editing:
                if options:
                    if not set(options.get("features") or []) & {"edit_image", "generate_selfie"}:
                        return False
                    if template == "openai_full_url_images" and not getattr(settings, "full_edit_url", ""):
                        return False
                elif not self._registry.get_backend(item.provider_id).supports_edit:
                    return False
            return True
        except (KeyError, AttributeError, TypeError, ValueError):
            return False

    def _request_model_selection(
        self, event: Any, *, provider: str = "", model: str = "", strict: bool | None = None,
        frozen_model_plan: list[dict] | None = None, allow_unnamed_model: bool = False,
    ) -> tuple[str, str, bool | None]:
        """在创建前冻结本轮只用意图，链路和任务记录采用同一有效参数。"""
        selection = models_mod.resolve_request_selection(
            self._provider_config(),
            kira_runtime.current_user_text(event, ignored_extra_keys=(_NOTIFY_MARKER, _ERROR_MARKER)),
            provider=provider, model=model, strict=strict, allow_unnamed_model=allow_unnamed_model,
        )
        selection.check_frozen_plan(frozen_model_plan)
        return selection.provider, selection.model, selection.strict

    def _select_model_chain(
        self, feature: str, fallback: list[ChainItem], *, provider: str = "", model: str = "",
        strict: bool | None = False, video_mode: str = "", require_edit: bool = False, require_tams_resource: bool = False,
    ) -> list[ChainItem]:
        feature = BATCH_BASE_FEATURE.get(feature, feature)
        if strict is None:
            strict = False
        if type(strict) is not bool:
            raise models_mod.ModelSelectionError("strict 必须是布尔值")
        # 点名组和原 fallback 用同一准入检查；无资源要求时不额外传关键字。
        feature = BATCH_BASE_FEATURE.get(feature, feature)
        resource_requirements = {"require_tams_resource": True} if require_tams_resource else {}

        def usable(item: ChainItem) -> bool:
            return self._target_usable(feature, item, video_mode=video_mode, require_edit=require_edit, **resource_requirements)

        selected = self._resolve_provider_id(provider)
        reference = str(model or "").strip()
        if strict and not selected and not reference:
            raise models_mod.ModelSelectionError("只用模式必须明确连接或模型")
        issues = [
            issue for issue in models_mod.chain_issues(self._provider_config())
            if issue.get("feature") == models_mod._chain_feature(feature)
        ]
        if issues:
            raise models_mod.ModelSelectionError(self._chain_issue_text(issues))
        if selected and not any(
            isinstance(row, dict) and row.get("id") == selected for row in self._provider_config()["providers"]
        ):
            raise models_mod.ModelSelectionError("点名连接未配置或已移除")
        order = models_mod.resolve_model_chain(
            self._provider_config(), feature, available=self._model_available(feature),
            is_usable=usable, provider=selected, model=reference, strict=strict,
            video_mode=video_mode, include_fallback=not strict,
        )
        if (selected or reference) and not order:
            target = " / ".join(part for part in (selected, reference) if part)
            raise models_mod.ModelSelectionError(
                f"点名目标「{target}」不可用：可能已停用、缺少可用连接，或这个模型不支持本次功能/视频模式")
        return order

    @staticmethod
    def _chain_issue_text(issues: list[dict]) -> str:
        """把链路问题说成能照着改的一句话。"""
        first = str(issues[0].get("message") or "功能链需要修复") if issues else "功能链需要修复"
        if len(issues) > 1:
            return f"功能链需要先修好：{first}（共 {len(issues)} 处）"
        return f"功能链需要先修好：{first}"

    def _chain_for_feature(self, feature: str) -> list[ChainItem]:
        if feature == "generate_video":
            return self._video_chain()
        if feature == "edit_image":
            return self._edit_chain()
        if feature in ("generate_selfie", "generate_selfie_batch"):
            return self._selfie_chain()
        if feature == "edit_image_batch":
            return self._edit_chain()
        return self._image_chain("generate_image" if feature == "generate_image_batch" else feature)

    def _has_model_targets(self, feature: str) -> bool:
        if self._chain_for_feature(feature):
            return True
        for owner in self._provider_config()["providers"]:
            if not isinstance(owner, dict):
                continue
            try:
                rows = models_mod.normalize_models(owner)
                for row in rows:
                    if not row["enabled"] or feature not in row["features"]:
                        continue
                    snap = models_mod.snapshot_for_preset(owner, row, feature)
                    if self._target_usable(feature, ChainItem(owner["id"], model=row["model"], model_options_json=snap.payload_json)):
                        return True
            except (ValueError, KeyError):
                continue
        return False

    def _attach_model_plan(self, extra: dict, chain: list[ChainItem], *, provider: str, model: str, strict: bool | None) -> None:
        extra["model_selection"] = {
            "provider": str(provider or ""), "model": str(model or ""), "strict": bool(strict),
        }
        extra["chain_items"] = [self._chain_item_dict(item) for item in chain]
        owners = {str(row.get("id") or ""): row for row in self._provider_config()["providers"] if isinstance(row, dict)}
        fields = models_mod.MODEL_PARAMETER_KEYS | {"model", "default_size", "supports_edit", "template_key", "base_url", "server_url", "api_keys"}
        contexts = []
        for item in chain:
            owner = owners.get(item.provider_id, {})
            values = {key: value for key, value in owner.items() if key in fields}
            # 仅存储不可反推的不透明摘要；根 JSON 可能含有账号绑定信息。
            digest = hashlib.sha256(json.dumps(values, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()
            contexts.append({"provider": item.provider_id, "model": item.model, "owner_model_hash": digest})
        extra["model_context_hash"] = hashlib.sha256(json.dumps(contexts, sort_keys=True).encode("utf-8")).hexdigest()

    def _catalog_available(self) -> set[str] | None:
        if self._registry is None:
            return None
        return self._model_available("generate_image") | self._model_available("generate_video")

    def _model_metadata(self, config: dict) -> dict:
        return self._model_metadata_for(config, self._catalog_available())

    @staticmethod
    def _model_metadata_for(config: dict, available: set[str] | None) -> dict:
        return {
            "model_row_meta": settings_mod.model_row_meta(),
            "model_catalog": models_mod.model_catalog(config, available=available),
        }

    def _image_chain(self, feature: str) -> list[ChainItem]:
        if not self._registry:
            return []
        return models_mod.resolve_model_chain(
            self._provider_config(), feature, available=self._model_available(feature),
            is_usable=lambda item: self._target_usable(feature, item),
        )

    def _edit_chain(self) -> list[ChainItem]:
        chain = self._image_chain("edit_image")
        if not self._registry:
            return []
        return [item for item in chain if self._target_usable("edit_image", item)]

    def _video_chain(self) -> list[ChainItem]:
        if not self._registry:
            return []
        return models_mod.resolve_model_chain(
            self._provider_config(), "generate_video", available=self._model_available("generate_video"),
            is_usable=lambda item: self._target_usable("generate_video", item),
        )

    def _selfie_chain(self) -> list[ChainItem]:
        if not self._registry:
            return []
        return [item for item in self._image_chain("generate_selfie") if self._target_usable("generate_selfie", item)]

    # ------------------------------------------------------------------
    # 意图解析
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_intent_text(text: str) -> OutputIntent:
        """保留旧方法名，让输出解析在可迁移的纯业务模块里执行。"""
        return generation_planning_mod.parse_intent_text(text)

    def _chain_intent(self, record: TaskRecord, chain_output: str) -> OutputIntent:
        """合并调用字段、原话、子图与链默认，解析器仍可在运行时替换。"""
        return generation_planning_mod.resolve_chain_intent(
            record.prompt,
            explicit=record.extra.get("explicit") or {},
            plan_output=record.extra.get("plan_output") or "",
            chain_output=chain_output,
            prefer_resolution=bool(self._cfg("section_features", "prefer_resolution", default=True)),
            parse_intent=lambda text: self._parse_intent_text(text),
        )

    @staticmethod
    def _intent_is_empty(intent: OutputIntent) -> bool:
        return not (intent.exact_size or intent.aspect_ratio or intent.resolution)

    # ------------------------------------------------------------------
    # 任务创建辅助方法
    # ------------------------------------------------------------------

    def _task_extra(self, event: KiraMessageBatchEvent, **values: Any) -> dict:
        session = getattr(event, "session", None)
        extra = {
            "adapter": self._adapter_name(event),
            "session_type": str(getattr(session, "session_type", "") or ""),
            # Keep the historical extra key for tasks queued before KiraAI v3.5.1.
            "session_id": kira_runtime.session_peer_id(session),
        }
        context = getattr(event, "_aiimg_reference_context", None)
        if isinstance(context, dict) and context.get("owner") is getattr(self, "_reference_cache_token", None):
            if context.get("messages") or context.get("descriptions"):
                extra["reference_context"] = copy.deepcopy({
                    "messages": context.get("messages", []),
                    "images": context.get("descriptions", [])[:_ATTACHMENT_LIMIT],
                })
        extra.update(upload_delivery.snapshot(self._cfg("upload", default={})))
        if extra.get("upload_route") and getattr(session, "internal_id", None):
            extra["upload_session"] = session.internal_id
        extra.update(values)
        return extra

    @staticmethod
    def _request_tuning_key(extra: dict) -> str:
        keys = (
            "explicit", "chain_items", "model_context_hash", "image_params", "prompts",
            "seconds", "mode", "aspect_ratio", "input_image", "last_frame", "audio", "reference_video",
            "preset", "preset_text", "people", "references", "reference_notes", "selfie", "selfie_direct",
            "reference_images", "video_reference_input", "reference_roles", "base_index", "identity_slots", "people_slots",
            "studio_images", "model_selection", "retry_of",
        )
        return json.dumps({key: extra[key] for key in keys if key in extra}, ensure_ascii=False, sort_keys=True, default=str)

    def _model_options_from_item(self, item: dict, feature: str) -> dict | None:
        # 批量种类只是「一次调用多张」的包装，快照仍按底层功能冻结；
        # 直接把 generate_selfie_batch 当功能名校验会让每次批量都判定快照不可用。
        feature = BATCH_BASE_FEATURE.get(feature, feature)
        options = item.get("model_options")
        reference = str(item.get("model") or "").strip()
        # 0.15 之前的任务或旧链项没有模型快照，按连接默认继续；只要出现快照，
        # 就必须与目标模型严格对应，不能被当前默认悄悄替换。
        if not reference and not options:
            return None
        if not reference or not isinstance(options, dict) or str(options.get("model") or "") != reference:
            raise StopProviderChain("模型任务快照与目标不匹配，不会替换目标")
        provider_id = str(item.get("provider") or "")
        provider_config = self._provider_config()
        owner = next((row for row in provider_config["providers"] if isinstance(row, dict) and row.get("id") == provider_id), None)
        if owner is None:
            raise StopProviderChain("模型任务连接已移除，不会替换目标")
        try:
            current = self._registry.get_settings(provider_id)
            snapshot = models_mod.validate_model_options(
                options, owner, feature=feature, template_key=current.template_key,
                credential_check=models_mod.credential_check_for_config(provider_config),
            )
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise StopProviderChain("模型任务快照不可用或连接接口已改变，不会用当前默认替代") from exc
        return snapshot

    def _choose_task_model_chain(
        self, feature: str, fallback: list[ChainItem], *, provider: str = "", model: str = "",
        strict: bool | None = None, video_mode: str = "", require_edit: bool = False, frozen_plan: list[dict] | None = None,
        require_tams_resource: bool = False,
    ) -> list[ChainItem]:
        feature = BATCH_BASE_FEATURE.get(feature, feature)
        resource_requirements = {"require_tams_resource": True} if require_tams_resource else {}
        if frozen_plan is None:
            return self._select_model_chain(feature, fallback, provider=provider, model=model, strict=strict, video_mode=video_mode, require_edit=require_edit, **resource_requirements)
        if not isinstance(frozen_plan, list) or not frozen_plan:
            raise models_mod.ModelSelectionError("上次模型任务的目标快照不存在")
        result: list[ChainItem] = []
        seen: set[tuple[str, str]] = set()
        for row in frozen_plan:
            if not isinstance(row, dict):
                raise models_mod.ModelSelectionError("上次模型任务的目标快照格式不对")
            if not any(isinstance(owner, dict) and owner.get("id") == row.get("provider") for owner in self._provider_config()["providers"]):
                raise models_mod.ModelSelectionError("上次模型任务的连接已移除")
            try:
                options = self._model_options_from_item(row, feature)
            except StopProviderChain as exc:
                raise models_mod.ModelSelectionError(str(exc)) from exc
            item = ChainItem(
                str(row.get("provider") or ""), str(row.get("output") or ""), str(row.get("model") or ""),
                json.dumps(options, ensure_ascii=False, sort_keys=True, separators=(",", ":")) if options else "",
            )
            identity = models_mod.target_key(item)
            if identity not in seen and self._target_usable(feature, item, video_mode=video_mode, require_edit=require_edit, **resource_requirements):
                seen.add(identity)
                result.append(item)
        if not result:
            raise models_mod.ModelSelectionError("上次任务的模型连接当前不可用")
        if sum(len(item.model_options_json.encode("utf-8")) for item in result) > models_mod.MAX_PLAN_BYTES:
            raise models_mod.ModelSelectionError("上次模型任务快照超过安全大小")
        return result

    def _dedup_key(self, event: Any, kind: str, prompt: str, extra: dict, *, input_path: str = "") -> str:
        """构造去重键：同一用户、会话、类型、提示词与输出意图相同时视为重复。"""
        # 随机抽素材的批次每张画面都不同，查重仍按用户原话判断，
        # 否则同一句「来 10 张自拍」会被当成两个新请求各跑一批。
        duplicate_text = str(extra.get("dedup_prompt") or prompt or "").strip()
        return self._debounce.make_key(
            self._user_id(event),
            self._group_id(event),
            kind,
            duplicate_text,
            input_path,
            self._request_tuning_key(extra),
            extra.get("default_output") or "",
            (extra.get("chain_items") or [{}])[0].get("output")
            if extra.get("chain_items")
            else "",
        )

    def _duplicate_task(
        self, event: Any, kind: str, prompt: str, extra: dict, *, input_path: str = ""
    ) -> str:
        """返回可以沿用的相同请求任务 ID；没有则返回 ""。"""
        if not self._debounce.enabled:
            return ""
        key = self._dedup_key(event, kind, prompt, extra, input_path=input_path)
        existing = self._debounce.duplicate_of(key) or self._unfinished_duplicate(key)
        if existing:
            current = self._store.get(existing) if self._store is not None else None
            if current is not None and current.status == "cancelled" and not current.started_at:
                # 尚未执行的取消可以重试；只清自己，不误删同key后来者。
                self._debounce.forget(key, expected_task_id=existing)
                return ""
            logger.info("[aiimg] 重复请求合并：%s 复用任务 %s", kind, existing)
        return existing

    def _unfinished_duplicate(self, key: str) -> str:
        """短窗口之外的重复：那次相同请求的任务还在排队或执行，就沿用，不再建第二个。

        已经结束（成功/失败/取消）的任务不算重复，用户可以照着同一句要求再画一次。
        """
        lookup = getattr(self._debounce, "recent", None)
        if not callable(lookup) or self._store is None:
            return ""
        try:
            task_id = str(lookup(key) or "")
        except Exception as exc:
            logger.warning("[aiimg] 读取重复请求记录失败（%s），按新请求处理", type(exc).__name__)
            return ""
        if not task_id:
            return ""
        try:
            record = self._store.get(task_id)
        except Exception as exc:
            logger.warning("[aiimg] 查询重复任务状态失败（%s），按新请求处理", type(exc).__name__)
            return ""
        if record is None or record.status not in {"queued", "running"}:
            return ""
        return task_id

    def _remember_task(self, event: Any, kind: str, prompt: str, extra: dict, task_id: str,
                       *, input_path: str = "") -> None:
        if not self._debounce.enabled:
            return
        self._debounce.remember(
            self._dedup_key(event, kind, prompt, extra, input_path=input_path), task_id
        )

    def _forget_task(
        self, event: Any, kind: str, prompt: str, extra: dict, *,
        input_path: str = "", expected_task_id: str,
    ) -> None:
        """撤销本次未执行请求的预占；旧失败不能清掉后来者，也不能重发已执行任务。"""
        if not self._debounce.enabled:
            return
        if self._store is not None:
            try:
                current = self._store.get(expected_task_id)
            except Exception as exc:
                logger.warning("[aiimg] 回滚去重预占时任务状态不可读，保留预占（%s）", type(exc).__name__)
                return
            if current is None or current.started_at:
                return
        self._debounce.forget(
            self._dedup_key(event, kind, prompt, extra, input_path=input_path),
            expected_task_id=expected_task_id,
        )

    async def _queue_image_task(
        self,
        event: KiraMessageBatchEvent,
        kind: str,
        *,
        prompt: str,
        provider: str = "",
        size: str = "",
        aspect_ratio: str = "",
        resolution: str = "",
        preset: str = "",
        preset_text: str = "",
        caller_prompt: str = "",
        image_params: dict[str, Any] | None = None,
        retry_of: str = "",
        model: str = "",
        strict: bool | None = None,
        frozen_model_plan: list[dict] | None = None,
    ) -> str:
        if not self._ready or not self._gallery or self._store is None:
            return self._denied(kind, "插件未就绪")
        if not self._can_use(self._user_id(event), self._adapter_name(event), self._group_id(event)):
            return self._denied(kind, "白名单")
        if not self._feature_on("draw_enabled"):
            return self._denied(kind, "功能关闭")
        prompt = str(prompt or "").strip()
        if not prompt:
            return self._denied(kind, "没有画面描述：prompt 是空的。要自拍请改用 edit_image 并填 selfie；否则说一句画什么。")
        problem = self._intent_problem(size, aspect_ratio, resolution)
        if problem:
            return self._denied(kind, problem)
        try:
            provider, model, strict = self._request_model_selection(
                event, provider=provider, model=model, strict=strict, frozen_model_plan=frozen_model_plan,
                allow_unnamed_model=bool(frozen_model_plan),
            )
            chain = self._choose_task_model_chain(
                kind, self._image_chain(kind), provider=provider, model=model, strict=strict, frozen_plan=frozen_model_plan,
            )
        except ValueError as exc:
            return self._denied(kind, str(exc))
        if not chain:
            if [
                issue for issue in models_mod.chain_issues(self._provider_config())
                if issue.get("feature") == models_mod._chain_feature(kind)
            ]:
                return self._denied(kind, "功能链里还有失效的模型，请先到设置里修好")
            if not self._model_available(kind):
                return self._denied(kind, "没有可用的服务商接口")
            return self._denied(kind, "还没有可用模型；请到「服务商」页给连接添加模型行（或点「获取模型名」导入）")
        extra = self._task_extra(
            event,
            explicit=self._explicit(size, aspect_ratio, resolution),
            default_output=self._default_output_for(kind),
            chain_items=[self._chain_item_dict(item) for item in chain],
        )
        self._attach_model_plan(extra, chain, provider=provider, model=model, strict=strict)
        if image_params:
            extra["image_params"] = dict(image_params)
        if retry_of:
            extra["retry_of"] = retry_of
        if preset:
            extra["preset"] = preset
            extra["preset_text"] = preset_text
            extra["caller_prompt"] = caller_prompt or prompt
        async with self._dedup_lock:
            duplicate = self._duplicate_task(event, kind, prompt, extra)
            if duplicate:
                return self._duplicate_ack(duplicate, "已加入生图队列", event)
            record = self._store.create(
                kind=kind,
                sid=event.sid,
                user_id=self._user_id(event),
                prompt=prompt,
                provider=chain[0].provider_id,
                chain=[item.provider_id for item in chain],
                size=format_output_intent(self._chain_intent_base(record_hint=extra)),
                extra=extra,
            )
            # 锁内完成「查重→建任务→记占」：并发同输入只会有一条通过；
            # 提交失败或异常时撤销记占，后续同输入请求仍可重新尝试。
            self._remember_task(event, kind, prompt, extra, record.task_id)
        try:
            await self._submit(record, self._run_generate)
        except (QueueClosedError, QueueFullError, UserLimitError) as exc:
            self._forget_task(event, kind, prompt, extra, expected_task_id=record.task_id)
            return self._queue_refusal(kind, exc)
        except asyncio.CancelledError:
            self._forget_task(event, kind, prompt, extra, expected_task_id=record.task_id)
            raise
        except Exception:
            self._forget_task(event, kind, prompt, extra, expected_task_id=record.task_id)
            raise
        return self._ack_text(record, "已加入生图队列", event)

    def _duplicate_ack(self, task_id: str, message: str, event: Any) -> str:
        """为已合并的重复请求提供确认，不再入队第二个任务。"""
        record = self._store.get(task_id) if self._store else None
        logger.info("[aiimg] 重复请求复用任务 %s：%s", task_id, message)
        if record is None or record.status in {"failed", "cancelled", "interrupted"}:
            # 已失败/未知或已执行后取消不再次生成，也不伪装成接单成功。
            return json.dumps(
                {"status": "declined", "action": record.kind if record is not None else "",
                 "task_created": False, "task_id": task_id,
                 "state": record.status if record is not None else "missing",
                 "reason": "最近相同输入的任务已结束或不可读取；这次没有重新生成，请先查看原任务",
                 "next_step": _with_speak("不要重新提交这条；先把原任务的结果或失败原因告诉用户。")},
                ensure_ascii=False, separators=(",", ":"),
            )
        payload = json.loads(self._ack_text(record, message, event))
        payload["state"] = "reused"
        payload["next_step"] = _with_speak(_ACK_REUSED)
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    def _retry_source(self, event: Any, *, video: bool = False) -> TaskRecord | None:
        """选择此会话、发送者与媒体类型的最新终态任务。"""
        if self._store is None:
            return None
        kinds = RETRY_VIDEO_KINDS if video else IMAGE_KINDS
        sid = str(getattr(event, "sid", "") or "")
        user_id = self._user_id(event)
        if not sid or not user_id:
            return None
        return self._store.last_finished(
            sid=sid, user_id=user_id, kinds=kinds,
            statuses=_TERMINAL_STATUSES,
        )

    @staticmethod
    def _feedback_prompt(record: TaskRecord, feedback: str, base: str = "") -> str:
        """上一次的提示词 + 这次的修改意见。

        这次自己给了提示词就以它为准（模型重新表述过需求），
        否则退回上一次任务存的原话；没有反馈就原样重来。
        """
        text = str(base or "").strip()
        if not text:
            text = str(record.prompt or record.final_prompt or "").strip()
        note = str(feedback or "").strip()
        if not note:
            return text
        if not text:
            return note
        return f"{text}\n这次要改的地方：{note}"

    @staticmethod
    def _retry_model_plan(record: TaskRecord) -> list[dict] | None:
        items = record.extra.get("chain_items") or []
        if not any(isinstance(item, dict) and item.get("model_options") for item in items):
            return None
        return copy.deepcopy(items)

    @staticmethod
    def _retry_params(record: TaskRecord) -> dict[str, Any]:
        """上一次任务记住的服务商、尺寸与调优参数，用户这次没给就沿用它。"""
        extra = record.extra or {}
        explicit = extra.get("explicit") or {}
        params = extra.get("image_params") or {}
        return {
            "provider": str(record.provider or ""),
            "size": str(explicit.get("size") or ""),
            "aspect_ratio": str(explicit.get("aspect_ratio") or ""),
            "resolution": str(explicit.get("resolution") or ""),
            "image_params": dict(params) if isinstance(params, dict) else {},
        }

    @staticmethod
    def _retry_video_params(record: TaskRecord) -> dict[str, str]:
        """复用视频控制参数和显式 TAMS 资源，不复用本地视频路径。"""
        extra = record.extra or {}
        return {
            "provider": str(record.provider or ""),
            "seconds": str(extra.get("seconds") or ""),
            "aspect_ratio": str(extra.get("aspect_ratio") or ""),
            "mode": str(extra.get("mode") or ""),
            **({"reference_video": str(extra["reference_video"])} if extra.get("reference_video") else {}),
        }

    def _temporary_registry(self) -> people_mod.TempImageRegistry | None:
        """使用持久、归任务所有的目录，绝不取得源文件的所有权。"""
        if self._temp_images is None and self._data_dir is not None:
            self._temp_images = people_mod.TempImageRegistry(
                self._data_dir / "temporary-images"
            )
        return self._temp_images

    async def _retry_terminal_image_cleanup(self) -> None:
        """重启后重试保留清单的清理，同时保留每个活动任务。"""
        registry = self._temporary_registry()
        if registry is None or self._store is None:
            return
        try:
            owners = await asyncio.to_thread(registry.owners)
        except (OSError, ValueError) as exc:
            logger.warning("[aiimg] 临时副本清单扫描失败，下次启动再试：%s", exc)
            return
        for task_id in owners:
            try:
                current = self._store.get(task_id)
            except Exception as exc:
                logger.warning("[aiimg] 任务 %s 状态读取失败，保留临时副本：%s", task_id, exc)
                continue
            if current is None or current.status in _TERMINAL_STATUSES:
                await self._cleanup_task_images(task_id)

    async def _copy_task_images(self, record: TaskRecord) -> None:
        """为每个不同输入制作快照，不改状态或租约字段。"""
        original = dict(record.extra or {})
        references = list(original.get("reference_images") or [])
        raw_paths = [original.get("input_image"), original.get("last_frame"), *references]
        sources: dict[str, Path] = {}
        registry = self._temporary_registry()
        for value in raw_paths:
            if value:
                path = Path(str(value)).resolve()
                sources.setdefault(str(path), path)
        if not sources:
            return
        if registry is None or self._store is None:
            raise RuntimeError("插件数据目录未就绪，无法保存任务输入图片")
        copying = asyncio.create_task(
            asyncio.to_thread(registry.register, list(sources.values()), record.task_id)
        )
        try:
            copies = await asyncio.shield(copying)
        except asyncio.CancelledError as cancelled:
            # 包装任务被取消时，不能遗弃其文件系统线程。
            while not copying.done():
                try:
                    await asyncio.shield(copying)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            try:
                copying.result()
            except Exception as exc:
                logger.warning("[aiimg] 任务 %s 取消后复制失败：%s", record.task_id, exc)
            raise cancelled
        replacements = dict(zip(sources, (str(path) for path in copies), strict=False))
        extra = dict(original)
        for field in ("input_image", "last_frame"):
            value = original.get(field)
            if value:
                extra[field] = replacements.get(str(Path(str(value)).resolve()), str(value))
        if "reference_images" in original:
            extra["reference_images"] = [
                replacements.get(str(Path(str(value)).resolve()), str(value))
                for value in references
            ]
        extra["temporary_images"] = [str(path) for path in registry.files(record.task_id)]
        if not self._store.set_input_snapshot(record.task_id, original, extra):
            # 竞争失败的尝试只能丢弃自己的批次，不能丢弃其他任务的输入。
            await self._cleanup_task_images(record.task_id, copies=copies)
            raise QueueDuplicateError()
        record.extra = extra

    async def _cleanup_task_images(
        self, task_id: str, *, copies: list[Path] | None = None
    ) -> None:
        registry = self._temporary_registry()
        if registry is None:
            return
        if copies is None:
            if self._store is None:
                return
            try:
                current = self._store.get(task_id)
            except Exception as exc:
                logger.warning("[aiimg] 任务 %s 状态读取失败，保留临时副本：%s", task_id, exc)
                return
            if current is not None and current.status not in _TERMINAL_STATUSES:
                logger.warning("[aiimg] 任务 %s 尚未确认结束，保留临时副本", task_id)
                return
        cleaning = asyncio.create_task(
            asyncio.to_thread(registry.cleanup, task_id, files=copies)
        )
        try:
            await asyncio.shield(cleaning)
        except asyncio.CancelledError as cancelled:
            while not cleaning.done():
                try:
                    await asyncio.shield(cleaning)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            try:
                cleaning.result()
            except Exception as exc:
                logger.warning("[aiimg] 任务 %s 取消后临时副本清理失败：%s", task_id, exc)
            raise cancelled
        except (OSError, ValueError) as exc:
            logger.warning("[aiimg] 任务 %s 的临时副本清理失败：%s", task_id, exc)

    async def _finish_failed_submission(
        self, task_id: str, *, failure: Exception | None = None
    ) -> None:
        """入队失败或取消时，先确认任务状态，再处理输入副本。"""
        cancelled = failure is None
        try:
            if cancelled and self._queue.is_scheduled(task_id):
                await self._queue.cancel(task_id)
            elif self._store is not None:
                if cancelled:
                    self._store.cancel(task_id)
                else:
                    self._store.set_error(task_id, str(failure))
                await self._cleanup_task_images(task_id)
        except Exception as exc:
            logger.warning(
                "[aiimg] 任务 %s %s状态未确认，保留副本：%s",
                task_id, "取消" if cancelled else "失败", exc,
            )

    async def _submit(
        self,
        record: TaskRecord,
        runner: Callable[[TaskRecord], Any],
        *,
        is_batch: bool = False,
    ) -> str:
        if not self._queue or self._terminating:
            raise RuntimeError("插件未就绪")
        task_id = record.task_id
        if task_id in self._submitting or self._queue.is_scheduled(task_id):
            raise QueueDuplicateError()
        fresh = self._store.get(task_id) if self._store is not None else None
        if fresh is not None and (
            fresh.status != "queued" or fresh.owner
            or (fresh.extra or {}).get("temporary_images")
        ):
            raise QueueDuplicateError()
        # 在首次 await 或复制输入前，同步预占。
        self._submitting.add(task_id)
        submitted = asyncio.get_running_loop().create_future()
        self._submission_done.add(submitted)
        logger.info(
            "[aiimg] 提交 %s 任务 %s 用户=%s 会话=%s 链路=%s 尺寸=%s 提示词=%s",
            record.kind, task_id, record.user_id or "-", record.sid or "-",
            ",".join(record.chain or []) or "-", record.size or "-",
            clip(record.prompt, 120) or "-",
        )
        try:
            await self._copy_task_images(record)
            if self._terminating:
                # 关停中：仅保留当前 queued 记录及其临时副本，
                # 并返回任务 ID，不在此把任务标成失败，
                # 以免丢弃用户刚提交的输入副本。
                # 保留记录不表示重启后会继续生成或自动重发。
                logger.info("[aiimg] 插件正在停止，任务 %s 留在队列里等待下次启动接手", task_id)
                return task_id
            return await self._queue.submit(record, runner, is_batch=is_batch)
        except QueueDuplicateError:
            raise
        except asyncio.CancelledError:
            await self._finish_failed_submission(task_id)
            raise
        except Exception as exc:
            logger.warning("[aiimg] 任务 %s 未能入队：%s", task_id, exc)
            await self._finish_failed_submission(task_id, failure=exc)
            raise
        finally:
            self._submitting.discard(task_id)
            self._submission_done.discard(submitted)
            if not submitted.done():
                submitted.set_result(None)



    @staticmethod
    def _execution_token(record: TaskRecord) -> tuple[str, str, int] | None:
        """只捕获队列传入快照的代次；派生内存任务由父执行器显式传入。"""
        if not record.owner:
            return None
        return (record.task_id, str(record.owner), int(record.attempts))

    @staticmethod
    def _execution_kwargs(execution: tuple[str, str, int] | None) -> dict[str, Any]:
        if execution is None:
            return {}
        return {"expected_owner": execution[1], "expected_attempts": execution[2]}

    def _assert_execution(self, execution: tuple[str, str, int] | None) -> None:
        """失权或无法确认时停止；不能重新读取最新代次给旧执行器授权。"""
        if execution is None:
            return
        task_id, owner, attempts = execution
        try:
            current = self._store.get(task_id) if self._store is not None else None
        except Exception as exc:
            logger.warning("[aiimg] 任务 %s 执行权无法确认（%s）", task_id, type(exc).__name__)
            raise asyncio.CancelledError("任务执行权无法确认，停止当前执行") from exc
        if (
            current is None or current.status not in ("queued", "running")
            or current.owner != owner or current.attempts != attempts
            or (current.lease_until > 0 and current.lease_until <= time.time())
        ):
            raise asyncio.CancelledError("任务执行权已失效，停止当前执行")

    def _patch_execution(
        self, record: TaskRecord, execution: tuple[str, str, int] | None, **fields: Any
    ) -> bool:
        self._assert_execution(execution)
        # 子项和视频开场帧没有任务行，不能把父执行权写进伪造的子任务记录。
        if execution is not None and execution[0] != record.task_id:
            return False
        if self._store is None:
            return False
        updated = self._store.patch(record.task_id, **fields, **self._execution_kwargs(execution))
        if execution is not None and not updated:
            raise asyncio.CancelledError("任务执行权已失效，停止迟到写回")
        return bool(updated)

    def _task_runner(
        self, kind: str
    ) -> tuple[Callable[[TaskRecord], Any], bool]:
        """按任务类型选择执行器；向队列返回 (runner, is_batch)。"""
        runners = {
            "generate_image": (self._run_generate, False),
            "edit_image": (self._run_edit_image, False),
            "generate_selfie": (self._run_selfie, False),
            "generate_image_batch": (self._run_batch, True),
            "edit_image_batch": (self._run_batch, True),
            "generate_selfie_batch": (self._run_batch, True),
            "generate_video": (self._run_video, False),
            "flow_tool": (self._run_flow_tool, False),
        }
        return runners.get(kind, (self._run_generate, False))

    def _ack_text(
        self, record: TaskRecord, message: str, event: Any = None, *, note: str = ""
    ) -> str:
        """只含事实的确认消息；message 只留给调用方，不再写日志。"""
        # 接单话术暂时停用，代码保留。恢复时把下面四行取消注释，并把
        # schema.json 里的 ack_notification_prompt 字段贴回 section_prompts：
        # "ack_notification_prompt": {
        #   "type": "textarea", "name": "接单提示词", "default": "",
        #   "note": "留空只回任务事实；填了作为指令附在结果里。可用 {{task_id}}、{{kind}}、{{state}}。"
        # }
        # instruction = self._prompts("ack_notification_prompt", "")
        # if instruction:
        #     payload["instruction"] = render_template(
        #         instruction,
        #         task_id=record.task_id,
        #         kind=record.kind,
        #         state=record.status,
        #     ).strip()
        payload: dict[str, Any] = {
            "status": "accepted",
            "action": record.kind,
            "task_id": record.task_id,
            "kind": record.kind,
            "state": record.status,
            "delivery": "auto",
            "next_step": _ACK_QUEUED,
        }
        if record.size:
            payload["size"] = record.size
        if note:
            payload["note"] = note
        if event is not None:
            self._remember_ack(event, record.task_id)
        return json.dumps(payload, ensure_ascii=False)

    def _remember_ack(self, event: Any, task_id: str) -> None:
        """记录仍欠用户确认消息的轮次。"""
        now = time.monotonic()
        for key, entry in list(self._ack_watch.items()):
            if now - entry["at"] > _ACK_WATCH_TTL:
                self._ack_watch.pop(key, None)
        entry = self._ack_watch.get(id(event))
        if entry is not None and entry["ref"]() is event:
            entry["task_ids"].add(task_id)
            entry["at"] = now
            return
        try:
            ref: Any = weakref.ref(event)
        except TypeError:
            ref = lambda: event
        self._ack_watch[id(event)] = {
            "ref": ref,
            "task_ids": {task_id},
            "delivered": False,
            "at": now,
        }

    def _mark_ack_delivered(self, task_id: str) -> None:
        """记录媒体在本轮说话前已发出。"""
        for entry in self._ack_watch.values():
            if task_id in entry["task_ids"]:
                entry["delivered"] = True

    @on.after_xml_parse()
    async def _skip_ack_after_delivery(self, event, actions, *_):
        entry = self._ack_watch.pop(id(event), None)
        if not entry or not entry["delivered"]:
            return
        if entry["ref"]() is not event:
            return
        actions.clear()
        logger.info(
            "[aiimg] 任务 %s 的媒体先到，跳过这一轮接单话术",
            ",".join(sorted(entry["task_ids"])),
        )

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------

    @register.tool(
        name="list_image_models",
        description="查本插件已配置的模型（连接 + 模型 ID 与别名）。只在用户问有哪些模型、且别名索引里没有时才查；只读，不出图，不报价。",
        params={
            "type": "object",
            "properties": {
                "feature": {"type": "string", "enum": ["generate_image", "edit_image", "generate_selfie", "generate_image_batch", "generate_video"], "description": "默认 generate_image"},
                "provider": {"type": "string", "description": "只查这个连接 ID"},
                "query": {"type": "string", "description": "按名字或模型 ID 筛"},
                "offset": {"type": "integer", "description": "从 0 开始"},
                "limit": {"type": "integer", "description": "1 到 20，默认 20"},
            },
            "required": [],
        },
    )
    async def list_image_models(
        self, event: KiraMessageBatchEvent, feature: str = "generate_image", provider: str = "", query: str = "", offset: int = 0, limit: int = 20,
    ) -> str:
        if not self._ready or self._registry is None:
            return self._query_error(
                "list_image_models", "插件还没就绪（正在启动或已经停止）。",
                "先不要重试；等插件就绪后再查。",
            )
        if feature not in models_mod.FEATURES:
            return self._query_error(
                "list_image_models", f"没有「{feature}」这个功能。",
                f"feature 只能是 {'、'.join(models_mod.FEATURES)} 之一；不填默认 generate_image。",
            )
        try:
            selected = self._resolve_provider_id(provider)
            start = max(0, int(offset or 0))
            size = max(1, min(20, int(limit or 20)))
        except (ValueError, TypeError):
            return self._query_error(
                "list_image_models", "连接或分页参数不对。",
                "offset 从 0 开始；limit 是 1 到 20 的整数；provider 只填已保存连接的 ID。",
            )
        try:
            config = self._provider_config()
            # 当前保存账户和本实例缓存账户都要检查，热重建不能留下旧凭据泄露窗口。
            saved_check = models_mod.credential_check_for_config(self._current_credential_config())
            instance_check = models_mod.credential_check_for_config(config)
            inventory = self._model_metadata(config)["model_catalog"]
        except (ValueError, TypeError, RecursionError):
            return self._query_error(
                "list_image_models", "模型列表暂时读不出来，可能是已保存的连接配置有问题。",
                "请用户到「服务商」页检查连接和模型行；这次不要重试。",
            )

        def check_public(value: Any) -> None:
            saved_check(value)
            instance_check(value)

        rows: list[dict] = []
        seen: set[tuple[str, str]] = set()
        for group in inventory["groups"].get(feature, []):
            for position, member in enumerate(group["members"], 1):
                row = {**member, "group": group["name"], "group_position": position}
                rows.append(row)
                seen.add((row["provider"], row["id"]))
        for row in inventory["targets"]:
            if feature in row["features"] and (row["provider"], row["id"]) not in seen:
                rows.append({**row, "group": row["name"], "group_position": None})
        needle = str(query or "").strip().casefold()
        rows = [row for row in rows if (not selected or row["provider"] == selected) and (not needle or needle in " ".join(str(row.get(k) or "") for k in ("name", "id", "model", "provider")).casefold())]
        page = rows[start:start + size]
        public_payload = {
            "ok": True, "feature": feature, "total": len(rows), "has_more": start + len(page) < len(rows), "items": page,
            "order_source": "feature_chain_then_providers", "availability_source": "saved_configuration_not_upstream_probe",
            "selection": "功能链按顺序兜底；点名预设优先；strict 只试点名目标；链路为空不会自动选择",
        }
        try:
            check_public(public_payload)
        except (ValueError, TypeError, RecursionError):
            return self._query_error(
                "list_image_models", "模型列表暂时读不出来，可能是已保存的连接配置有问题。",
                "请用户到「服务商」页检查连接和模型行；这次不要重试。",
            )
        return self._query_ok(
            "list_image_models",
            {key: value for key, value in public_payload.items() if key != "ok"},
            next_step="把 items 里的 name 原样填进 model；列表里能选不等于上游一定出得来图。",
        )

    @register.tool(
        name="generate_image",
        description=(
            "生成一张或多张图片。用户没说改图、也没给原图时用它；"
            "要好几张时传 count，或者给 prompts/brief，插件会拆成多条并逐张入库。"
            "也可以带一张参考图；要自拍请改用 edit_image。"
            "例：画一只戴帽子的橘猫；按这个想法来四张不同构图；把这组提示词一次跑完。"
        ),
        params={
            "type": "object",
            "properties": {
                "studio_random": _studio_random_schema(),
                "prompt": {
                    "type": "string",
                    "description": "图片内容描述；用户没给画面细节就留空或只重复原话，不要自行补场景、穿搭、光线、表情、镜头或动作；给 prompts 或 brief 时可以留空",
                },
                "retry_last": {
                    "type": "boolean",
                    "description": "重试本会话本人最近已结束的图片任务：省略参数沿用、显式参数覆盖；使用当前 prompt（非空）或上次提示词，再追加 feedback",
                },
                "feedback": {
                    "type": "string",
                    "description": "这次的修改意见，例如「人物再靠左一点」；只在 retry_last 时有意义",
                },
                "brief": {"type": "string", "description": "一句话需求，插件会拆成多条提示词；prompts 为空时使用"},
                "provider": {"type": "string", "description": "连接ID；只有用户本轮原话点名连接时才填，没点名留空；点名优先，非strict失败后继续同名别名和链路。可与model合用限定入口"},
                "model": {"type": "string", "description": "模型的准确别名或模型 ID（不是提示词preset）；只有用户本轮原话点名才填，没点名留空、不要沿用上一张或自己挑；说了名字就直接填，不要先查列表。不同连接可用同一个别名，按功能链顺序优先，可用provider指定连接"},
                "strict": {"type": "boolean", "description": "用户明确只用时true：仅model锁同名组，加provider锁单入口；不填为普通优先，不确定已生成/投递仍停链"},
                "size": {"type": "string", "description": "精确尺寸，如 1024x1024"},
                "aspect_ratio": {"type": "string", "description": "比例，如 16:9 / 3:4"},
                "resolution": {"type": "string", "description": "分辨率档位，1K/2K/4K"},
                "preset": {"type": "string", "description": "预设提示词的名字，留空表示不用"},
                "image": {
                    "type": "string",
                    "description": "留空按文字生成；'reply' 用引用图，'latest' 或 find_image 编号选本会话图片；本地路径须来自本轮消息、当前人设、已授权人物或本会话结果图",
                },
                "count": {
                    "type": "integer",
                    "description": "多张出图：一次要几张不一样的画面，1 到批量上限；只调用一次本工具，插件内部逐张出图，不要为此多次调用",
                },
                "prompts": {
                    "type": "array",
                    "items": {
                        "anyOf": [
                            {"type": "string"},
                            {
                                "type": "object",
                                "properties": {
                                    "prompt": {"type": "string"},
                                    "output": {"type": "string"},
                                },
                                "required": ["prompt"],
                            },
                        ]
                    },
                    "maxItems": 40,
                    "description": "多张出图时自己写好的多条画面，一条一项；每项也能写成 {prompt, output} 指定画幅。用户只给一句话就别填，改用 count 让插件拆",
                },
                "quality": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "auto"],
                    "description": "画质档位；用户说最高品质/高画质填 high，中品质填 medium，低画质/快速填 low；没说就不填，用服务商默认",
                },
                "complexity": {
                    "type": "string",
                    "enum": ["low", "medium", "high"],
                    "description": "画面复杂度，只有部分 2.6 模型支持；不填就不传",
                },
                "background": {
                    "type": "string",
                    "enum": ["transparent", "opaque", "auto"],
                    "description": "背景；透明只对 png/webp 有效",
                },
                "output_format": {
                    "type": "string",
                    "enum": ["png", "jpeg", "webp", "gif", "svg"],
                    "description": "输出格式；GIF 只能是会动的图，SVG 是矢量图",
                },
                "output_compression": {
                    "type": "integer",
                    "description": "0 到 100 的压缩率；不填用服务商默认",
                },
                "moderation": {
                    "type": "string",
                    "enum": ["low", "auto"],
                    "description": "审核强度；不填用服务商默认",
                },
                "frame_count": {
                    "type": "integer",
                    "description": "GIF 帧数，2 到 64，默认 9；只有 output_format=gif 时有效",
                },
                "frame_duration_ms": {
                    "type": "integer",
                    "description": "GIF 每帧毫秒，20 到 2000，默认 200；只有 output_format=gif 时有效",
                },
            },
            "required": [],
        },
    )
    async def generate_image(
        self,
        event: KiraMessageBatchEvent,
        prompt: str = "",
        provider: str = "",
        size: str = "",
        aspect_ratio: str = "",
        resolution: str = "",
        preset: str = "",
        count: int = 0,
        prompts: list[Any] | None = None,
        brief: str = "",
        image: str = "",
        quality: str = "",
        complexity: str = "",
        background: str = "",
        output_format: str = "",
        output_compression: int = -1,
        moderation: str = "",
        frame_count: int | None = None,
        frame_duration_ms: int | None = None,
        retry_last: bool = False,
        feedback: str = "",
        model: str = "",
        strict: bool | None = None,
        selfie: bool = False,
        people: list[str] | None = None,
        studio_random: list[str] | None = None,
    ) -> str:
        # 弱模型常把 selfie / people 塞进文生图入口（那本是自拍和改图的参数）。
        # 照原话改道即可，别让原生 TypeError 把它逼去别的插件出图。
        if selfie or people:
            return await self.edit_image(
                event,
                prompt=prompt,
                image=image,
                provider=provider,
                size=size,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                preset=preset,
                people=people,
                selfie=bool(selfie),
                studio_random=studio_random,
                count=count,
                prompts=prompts,
                brief=brief,
                quality=quality,
                complexity=complexity,
                background=background,
                output_format=output_format,
                output_compression=output_compression,
                moderation=moderation,
                retry_last=retry_last,
                feedback=feedback,
                model=model,
                strict=strict,
            )
        # 原话要指定的人出镜时，纯文生图拿不到人设或人物库参考图，先指路改道。
        try:
            categories = dice_mod.allowed_categories(studio_random)
        except ValueError as exc:
            return self._denied("generate_image", str(exc))
        turn_text = kira_runtime.current_user_text(event)
        if people_mod.has_cast_cue(turn_text):
            # 只有真要参考图时才构造拒绝；构造会打一行「拒绝」日志，白构造就是假报错。
            needs_reference = people_mod.wants_person_reference(None, turn_text)
            if not needs_reference:
                try:
                    library: Any = self._person_library()
                except Exception as exc:
                    logger.warning("[aiimg] 人物库读取失败：%s", exc)
                    library = None
                needs_reference = library is not None and people_mod.wants_person_reference(library, turn_text)
            if needs_reference:
                return self._image_preflight_denied(
                    "generate_image",
                    "原话要指定的人出镜，纯文生图没有参考图：机器人自拍填 selfie=true，"
                    '用户本人独照填 people=["me"]，人物库里的人填 people 里的准确名字',
                    use_edit=self._feature_on("edit_enabled"),
                )
        retry_of = ""
        reused: dict[str, Any] = {}
        frozen_model_plan: list[dict] | None = None
        selection_given = bool(str(provider or "").strip() or str(model or "").strip()) or strict is not None
        if retry_last:
            source = self._retry_source(event)
            if source is None:
                return self._image_preflight_denied("generate_image", "没有可以重试的任务")
            retry_of = source.task_id
            prompt = self._feedback_prompt(source, feedback, prompt)
            reused = self._retry_params(source)
            provider = str(provider or "").strip() or ("" if model else reused["provider"])
            if not selection_given:
                frozen_model_plan = self._retry_model_plan(source)
                if frozen_model_plan:
                    selection = source.extra.get("model_selection") or {}
                    provider = str(selection.get("provider") or "")
                    model = str(selection.get("model") or "")
                    strict = bool(selection.get("strict"))
            size = str(size or "").strip() or reused["size"]
            aspect_ratio = str(aspect_ratio or "").strip() or reused["aspect_ratio"]
            resolution = str(resolution or "").strip() or reused["resolution"]
        params = dict(reused.get("image_params") or {})
        for key, value in (
            ("quality", quality), ("complexity", complexity),
            ("background", background), ("output_format", output_format),
            ("moderation", moderation),
        ):
            if str(value or "").strip():
                params[key] = value
        if output_compression != -1:
            params["output_compression"] = output_compression
        if frame_count is not None:
            params["frame_count"] = frame_count
        if frame_duration_ms is not None:
            params["frame_duration_ms"] = frame_duration_ms
        # 1.1 起不再向上游传 n：旧任务里存的 n 丢掉，其余参数照旧沿用。
        params.pop("n", None)
        try:
            image_params = self._image_params(**params)
        except (TypeError, ValueError) as exc:
            return self._image_preflight_denied("generate_image", str(exc))
        # 以本轮原话为准，不能把明确指定的真人参考悄悄降级为只按文字画。
        if (
            self._ready and self._gallery and self._store is not None
            and self._feature_on("draw_enabled")
            and self._can_use(self._user_id(event), self._adapter_name(event), self._group_id(event))
            and await self._explicit_cast_request(kira_runtime.current_user_text(event))
        ):
            return self._image_preflight_denied(
                "generate_image", "本轮要求使用指定人物的参考照，不能只按文字生图。",
                use_edit=self._feature_on("edit_enabled"),
            )
        if image_params.get("output_format") == "svg" and str(image or "").strip():
            return self._image_preflight_denied("generate_image", "SVG 只能按文字生成，不能带参考图")
        if self._wants_batch(prompts, brief, count, image):
            return await self._queue_batch_task(
                event,
                prompt=prompt,
                prompts=prompts,
                brief=brief,
                count=count,
                categories=categories,
                provider=provider,
                size=size,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                image=image,
                image_params=image_params,
                retry_of=retry_of,
                model=model, strict=strict, frozen_model_plan=frozen_model_plan,
            )
        if not str(prompt or "").strip():
            return self._image_preflight_denied("generate_image", "没有提示词")
        caller_prompt = str(prompt or "")
        prompt, preset_name = self._apply_preset(caller_prompt, preset, "generate")
        preset_text = self._preset_map("generate").get(preset_name.lower(), "") if preset_name else ""
        return await self._queue_image_task(
            event, "generate_image", prompt=prompt, provider=provider,
            size=size, aspect_ratio=aspect_ratio, resolution=resolution,
            preset=preset_name, preset_text=preset_text, caller_prompt=caller_prompt,
            image_params=image_params, retry_of=retry_of,
            model=model, strict=strict, frozen_model_plan=frozen_model_plan,
        )

    @staticmethod
    def _wants_batch(prompts: Any, brief: str, count: int, image: str) -> bool:
        """请求要多张图片或带参考图时，使用批量执行器。"""
        try:
            wanted = int(count or 0)
        except (TypeError, ValueError):
            wanted = 0
        given = prompts.strip() if isinstance(prompts, str) else prompts
        return bool(
            given or str(brief or "").strip() or wanted > 1 or str(image or "").strip()
        )

    @staticmethod
    def _image_params(
        *,
        quality: str = "",
        complexity: str = "",
        background: str = "",
        output_format: str = "",
        output_compression: int = -1,
        moderation: str = "",
        frame_count: int = 9,
        frame_duration_ms: int = 200,
        formats: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        return build_image_params(
            quality=quality,
            complexity=complexity,
            background=background,
            output_format=output_format,
            output_compression=output_compression,
            moderation=moderation,
            frame_count=frame_count,
            frame_duration_ms=frame_duration_ms,
            formats=formats,
        )

    @register.tool(
        name="edit_image",
        description=(
            "基于已有图片改图，或生成自拍与合影。原图和参考图合计最多 10 张。"
            "例：把这张照片的背景换成海边；给图里的人物加一顶帽子；来张自拍。"
        ),
        params={
            "type": "object",
            "properties": {
                "studio_random": _studio_random_schema(),
                "prompt": {
                    "type": "string",
                    "description": "改图要写清要改什么；自拍时用户没描述画面就留空，不要自行补场景、穿搭、光线、表情、镜头或动作，插件会补默认画面",
                },
                "retry_last": {
                    "type": "boolean",
                    "description": "重试本会话本人最近已结束的图片任务：省略参数沿用、显式参数覆盖；使用当前 prompt（非空）或上次提示词，再追加 feedback",
                },
                "feedback": {
                    "type": "string",
                    "description": "这次的修改意见，例如「人物再靠左一点」；只在 retry_last 时有意义",
                },
                "image": {
                    "type": "string",
                    "description": "留空优先引用图、其次当前消息图；点名人物或 self 合影时不必传原图，直接按人物库与人设出图，随消息的图片这时只作参考图，要改其中一张就显式传它或写 latest、find_image 编号；'latest' 或编号选本会话图片；本地路径须来自本轮消息、当前人设、已授权人物或本会话结果图",
                },
                "provider": {"type": "string", "description": "连接ID；只有用户本轮原话点名连接时才填，没点名留空；点名优先，非strict失败后继续同名别名和链路。可与model合用限定入口"},
                "model": {"type": "string", "description": "模型的准确别名或模型 ID（不是提示词preset）；只有用户本轮原话点名才填，没点名留空、不要沿用上一张或自己挑；说了名字就直接填，不要先查列表。不同连接可用同一个别名，按功能链顺序优先，可用provider指定连接"},
                "strict": {"type": "boolean", "description": "用户明确只用时true：仅model锁同名组，加provider锁单入口；不填为普通优先，不确定已生成/投递仍停链"},
                "size": {"type": "string", "description": "精确尺寸，如 1024x1024"},
                "aspect_ratio": {"type": "string", "description": "比例，如 16:9"},
                "resolution": {"type": "string", "description": "分辨率档位，1K/2K/4K"},
                "preset": {"type": "string", "description": "预设提示词的名字，留空表示不用"},
                "reference_roles": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["subject", "object", "clothing", "style", "pose", "background"],
                    },
                    "description": "按原图之后的临时参考图顺序逐张标注用途，第一项对应第一张临时图；不计原图、人设图或人物库图片，未标注的临时图用 subject，同一用途可重复",
                },
                "selfie": {
                    "type": "boolean",
                    "description": "自拍时填 true，不用自带参考图：插件会自动加入机器人人设图；临时参考图仍按消息顺序标注用途",
                },
                "people": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 4,
                    "description": "出镜人物列表：self 是机器人，me 是已绑定本人，其他填人物库准确名字；最多 4 位，必须包含原话点名的人物；不填时按本轮原话解析，每位均独立检查授权",
                },
                "look": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 8,
                    "description": "本轮用户点到的自拍素材名字，照抄系统提示素材索引里的原文；用户没点名就留空，插件自己也会扫一遍原话",
                },
                "count": {
                    "type": "integer",
                    "description": "多张出图：一次要几张不一样的画面，1 到批量上限；只调用一次本工具，插件内部逐张出图，不要为此多次调用",
                },
                "prompts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 40,
                    "description": "多张出图时自己写好的多条改法或自拍画面，一条一项；用户只给一句话就别填，改用 count",
                },
                "brief": {
                    "type": "string",
                    "description": "多张出图的一句话需求，由插件拆成多条；和 prompts 二选一",
                },
                "quality": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "auto"],
                    "description": "画质档位；用户说最高品质/高画质填 high，中品质填 medium，低画质/快速填 low；没说就不填，用服务商默认",
                },
                "complexity": {
                    "type": "string",
                    "enum": ["low", "medium", "high"],
                    "description": "画面复杂度，只有部分 2.6 模型支持；不填就不传",
                },
                "background": {
                    "type": "string",
                    "enum": ["transparent", "opaque", "auto"],
                    "description": "背景；透明只对 png/webp 有效",
                },
                "output_format": {
                    "type": "string",
                    "enum": ["png", "jpeg", "webp"],
                    "description": "输出格式；改图只支持静态图",
                },
                "output_compression": {
                    "type": "integer",
                    "description": "0 到 100 的压缩率；不填用服务商默认",
                },
                "moderation": {
                    "type": "string",
                    "enum": ["low", "auto"],
                    "description": "审核强度；不填用服务商默认",
                },
            },
        },
    )
    async def edit_image(
        self,
        event: KiraMessageBatchEvent,
        prompt: str = "",
        image: str = "",
        provider: str = "",
        size: str = "",
        aspect_ratio: str = "",
        resolution: str = "",
        preset: str = "",
        reference_roles: list[str] | None = None,
        people: list[str] | None = None,
        look: list[str] | None = None,
        selfie: bool = False,
        count: int = 0,
        prompts: list[Any] | None = None,
        brief: str = "",
        quality: str = "",
        complexity: str = "",
        background: str = "",
        output_format: str = "",
        output_compression: int = -1,
        moderation: str = "",
        retry_last: bool = False,
        feedback: str = "",
        model: str = "",
        strict: bool | None = None,
        studio_random: list[str] | None = None,
    ) -> str:
        kind = "generate_selfie" if selfie else "edit_image"
        turn_text = kira_runtime.current_user_text(event)
        if not self._ready or not self._gallery or self._store is None:
            return self._denied(kind, "插件未就绪")
        if not self._can_use(self._user_id(event), self._adapter_name(event), self._group_id(event)):
            return self._image_preflight_denied(kind, "白名单")
        if not self._feature_on("selfie_enabled" if selfie else "edit_enabled"):
            return self._image_preflight_denied(kind, "功能关闭")
        try:
            categories = dice_mod.allowed_categories(studio_random)
        except ValueError as exc:
            return self._denied(kind, str(exc))
        if selfie and people_mod.wants_own_portrait(turn_text):
            return self._image_preflight_denied(
                kind, '原话要求本人独照，不是机器人自拍。请填 people=["me"]，selfie 留空。',
                use_edit=self._feature_on("edit_enabled"),
            )
        if selfie and str(image or "").strip():
            return self._image_preflight_denied(kind, "自拍使用人设参考图；image 请留空，临时参考图直接放在消息里")
        retry_of = ""
        reused: dict[str, Any] = {}
        frozen_model_plan: list[dict] | None = None
        selection_given = bool(str(provider or "").strip() or str(model or "").strip()) or strict is not None
        if retry_last:
            source = self._retry_source(event)
            if source is None:
                return self._image_preflight_denied(kind, "没有可以重试的任务")
            retry_of = source.task_id
            prompt = self._feedback_prompt(source, feedback, prompt)
            reused = self._retry_params(source)
            provider = str(provider or "").strip() or ("" if model else reused["provider"])
            if not selection_given:
                frozen_model_plan = self._retry_model_plan(source)
                if frozen_model_plan:
                    selection = source.extra.get("model_selection") or {}
                    provider = str(selection.get("provider") or "")
                    model = str(selection.get("model") or "")
                    strict = bool(selection.get("strict"))
            size = str(size or "").strip() or reused["size"]
            aspect_ratio = str(aspect_ratio or "").strip() or reused["aspect_ratio"]
            resolution = str(resolution or "").strip() or reused["resolution"]
            if people is None and isinstance(source.extra.get("people"), list):
                people = list(source.extra["people"])
        # 多张出图：一次调用就在建任务前拆好条目，插件内部逐张出图，
        # 聊天模型不需要为每一张再调一次工具。
        batch_items: list[Any] = []
        batch_requested = 0
        batch_limit = 0
        kind_use = kind
        prompt_default = False
        if self._multi_request(prompts, brief, count):
            if not self._feature_on("batch_enabled"):
                return self._image_preflight_denied(kind, "功能关闭")
            try:
                batch_items = [item for item in self._batch_prompts(prompts)]
            except ValueError as exc:
                return self._image_preflight_denied(kind, str(exc))
            try:
                wanted = int(count or 0)
            except (TypeError, ValueError):
                wanted = 0
            batch_limit = self._int_setting("section_queue", "batch_max_count", 8, minimum=1)
            if not batch_items:
                idea = str(brief or "").strip() or str(prompt or "").strip()
                if not idea and selfie:
                    # 「来 10 张自拍」常常不带画面描述：用内置默认画面当种子，
                    # 让快速模型把它拆成十条不同的自拍。
                    idea = _SELFIE_DEFAULT_PROMPT
                    prompt_default = True
                if not idea:
                    return self._image_preflight_denied(kind, "多张出图需要说明画面内容")
                # 上限在规划前就生效：不要让快速模型先拆出几百条再截断。
                planned, problem = await self._plan_batch(
                    idea,
                    min(wanted, batch_limit) if wanted > 1 else wanted,
                    vary_ratios=self._ratio_variety_requested(idea),
                )
                if problem:
                    return self._image_preflight_denied(kind, problem)
                batch_items = [item for item in planned]
            if not batch_items:
                return self._image_preflight_denied(kind, "没有可用的画面提示词")
            batch_requested = max(wanted, len(batch_items))
            batch_items = batch_items[:batch_limit]
            kind_use = "generate_selfie_batch" if selfie else "edit_image_batch"
        if selfie and not batch_items and not str(prompt or "").strip():
            prompt = _SELFIE_DEFAULT_PROMPT
            prompt_default = True
        elif (
            not selfie and not retry_last and not batch_items
            and not str(prompt or "").strip()
        ):
            return self._image_preflight_denied(kind, "改图需要说明要改什么；自拍可以留空")
        try:
            wanted_roles = self._wanted_reference_roles(reference_roles)
            image_params = self._image_params(
                quality=quality,
                complexity=complexity,
                background=background,
                output_format=output_format,
                output_compression=output_compression,
                moderation=moderation,
                formats=("png", "jpeg", "webp"),
            )
            if retry_last:
                merged = dict(reused["image_params"])
                merged.update(image_params)
                # 1.1 起不再向上游传 n：旧任务里存的 n 丢掉，其余参数照旧沿用。
                merged.pop("n", None)
                image_params = self._image_params(**merged, formats=("png", "jpeg", "webp"))
        except (TypeError, ValueError) as exc:
            return self._image_preflight_denied(kind, str(exc))
        casting_text = turn_text or str(prompt or "")
        people_pairs, people_hint, people_names, people_sizes = await self._people_plan(
            event, people, casting_text, force_self=selfie
        )
        if people_hint:
            return self._image_preflight_denied(kind, people_hint)
        attached = await self._attached_paths(event)
        fixed: list[tuple[Path, str]] = []
        base_pair: tuple[Path, str] | None = None
        explicit_image = str(image or "").strip().lower() not in (
            "", "auto", "message", "current", "附件", "当前消息"
        )
        if not selfie:
            try:
                input_path = await self._resolve_input_image(
                    event, image, allow_latest=not people_pairs
                )
            except ValueError as exc:
                return self._image_preflight_denied(kind, str(exc))
            if input_path is None and (not people_pairs or explicit_image):
                return self._image_preflight_denied(kind, "没有可用的输入图片：请发送或引用原图，或用 latest / find_image 编号选择图片")
            # 指定人物优先：人物图片始终编号为 1..N；随消息附带的照片，
            # 只有在调用者明确要求编辑它时，
            # 才作为原图。
            if input_path is not None and (not people_pairs or explicit_image):
                base_pair = (Path(input_path), "base")
        # 多张出图且要抽素材时，摄影棚块与参考图交给每条子项各算一次。
        studio_text = turn_text if base_pair is not None else casting_text
        per_item_studio = bool(batch_items) and self._studio_batch_roll(studio_text)
        studio_block, studio_trace, studio_images = "", [], []
        if not retry_last and not per_item_studio:
            # 普通局部改图只依据原话点选素材，不把模型改写当成用户要求。
            studio_block, studio_trace, studio_images = self._studio_block(
                studio_text, people_names, look, categories=categories, user_text=turn_text,
                edit_original=base_pair is not None,
            )
        fixed.extend(people_pairs)
        if base_pair is not None:
            fixed.append(base_pair)
        fixed_paths = {path.resolve() for path, _role in fixed}
        message_extras = [path for path in attached if path.resolve() not in fixed_paths]
        temporary = [(path, "subject") for path in message_extras]
        # 素材库图片保留其片段指定的角色，
        # 参考额度不足时优先舍弃这些图片。
        temporary.extend(studio_images)
        try:
            kept, notes = await self._plan_references(
                event,
                fixed + temporary,
                max_images=people_mod.MAX_TOTAL_REFERENCES,
                required_paths=[path for path, _role in fixed],
                trim_excess=True,
                temporary_roles=wanted_roles or [],
            )
        except ValueError as exc:
            return self._image_preflight_denied(kind, str(exc))
        if not kept:
            return self._image_preflight_denied(kind, "原图或人物参考图来源不明，请重新发送或检查人物库")
        try:
            binding = self._reference_binding(kept, base_pair, people_pairs, people_sizes)
        except ValueError as exc:
            return self._image_preflight_denied(kind, str(exc))
        try:
            provider, model, strict = self._request_model_selection(
                event, provider=provider, model=model, strict=strict, frozen_model_plan=frozen_model_plan,
                allow_unnamed_model=bool(frozen_model_plan),
            )
            chain = self._choose_task_model_chain(
                kind_use, self._selfie_chain() if selfie else self._edit_chain(),
                provider=provider, model=model, strict=strict, frozen_plan=frozen_model_plan,
            )
        except ValueError as exc:
            return self._image_preflight_denied(kind, str(exc))
        if not chain:
            return self._image_preflight_denied(kind, "没有可用改图链路；请配置链路或明确点名支持此功能的模型")
        problem = self._intent_problem(size, aspect_ratio, resolution)
        if problem:
            return self._image_preflight_denied(kind, problem)
        caller_prompt = str(prompt or "")
        prompt, preset_name = self._apply_preset(caller_prompt, preset, "edit")
        if studio_block:
            prompt = f"{studio_block}\n{prompt}" if prompt else studio_block
        extra = self._task_extra(
            event,
            explicit=self._explicit(size, aspect_ratio, resolution),
            default_output=self._default_output_for(kind_use),
            chain_items=[self._chain_item_dict(item) for item in chain],
        )
        if prompt_default:
            extra["prompt_default"] = True
        self._attach_model_plan(extra, chain, provider=provider, model=model, strict=strict)
        if studio_trace:
            extra["studio"] = studio_trace
        if studio_block:
            extra["studio_prompt"] = studio_block
            extra["caller_prompt"] = caller_prompt
        extra.update(binding)
        if people_names:
            extra["people"] = people_names
            if any(name == "self" for name in people_names):
                extra["selfie"] = True
        if notes:
            extra["reference_notes"] = notes
            for note in notes:
                logger.info("[aiimg] %s 参考图：%s", kind, note)
        if retry_of:
            extra["retry_of"] = retry_of
        if image_params:
            extra["image_params"] = image_params
        if preset_name:
            extra["preset"] = preset_name
            extra["preset_text"] = self._preset_map("edit").get(preset_name.lower(), "")
            extra["caller_prompt"] = caller_prompt
        note = ""
        if batch_items:
            if per_item_studio:
                # 每张各自一套素材与参考图；父任务只保存条目，不带共用的一套。
                entries = await self._batch_studio_entries(
                    event,
                    batch_items,
                    fixed=fixed,
                    base_pair=base_pair,
                    message_extras=message_extras,
                    wanted_roles=wanted_roles,
                    people_pairs=people_pairs,
                    people_sizes=people_sizes,
                    text=studio_text,
                    categories=categories,
                    user_text=turn_text,
                    look=look,
                    people_names=people_names,
                    edit_original=base_pair is not None,
                )
                batch_items = [
                    (
                        {"prompt": entry["prompt"], "output": str(entry["output"])}
                        if entry.get("output")
                        else entry["prompt"]
                    )
                    for entry in entries
                ]
                extra["batch_items"] = entries
                # 每张画面都不同，查重仍按用户原话，避免同句重复提交各跑一批。
                extra["dedup_prompt"] = caller_prompt
            else:
                # 每条子项自己带画面；摄影棚素材块统一加在每条前面。
                rebuilt: list[Any] = []
                for item in batch_items:
                    text = str(item.get("prompt") if isinstance(item, dict) else item) or ""
                    text = text.strip()
                    merged_prompt = f"{studio_block}\n{text}" if studio_block and text else (text or studio_block)
                    if isinstance(item, dict) and item.get("output"):
                        rebuilt.append({"prompt": merged_prompt, "output": str(item["output"])})
                    else:
                        rebuilt.append(merged_prompt)
                batch_items = rebuilt
            first = batch_items[0]
            prompt = str(first.get("prompt") if isinstance(first, dict) else first)
            extra["prompts"] = batch_items
            extra["batch_requested"] = batch_requested
            extra["batch_limit"] = batch_limit
            label = f"已加入{'自拍' if selfie else '改图'}批量队列（{len(batch_items)} 张）"
            if batch_requested > batch_limit:
                note = (
                    f"你要了 {batch_requested} 张，一次最多 {batch_limit} 张，"
                    f"这次按 {batch_limit} 张处理。"
                )
        else:
            label = "已加入自拍队列" if selfie else "已加入改图队列"
        input_key = str(extra.get("input_image") or "")
        async with self._dedup_lock:
            duplicate = self._duplicate_task(event, kind_use, prompt, extra, input_path=input_key)
            if duplicate:
                return self._duplicate_ack(duplicate, label, event)
            record = self._store.create(
                kind=kind_use,
                sid=event.sid,
                user_id=self._user_id(event),
                prompt=prompt,
                provider=chain[0].provider_id,
                chain=[item.provider_id for item in chain],
                size=format_output_intent(self._chain_intent_base(record_hint=extra)),
                extra=extra,
            )
            # 锁内完成「查重→建任务→记占」：并发同输入只会有一条通过；
            # 提交失败或异常时撤销记占，后续同输入请求仍可重新尝试。
            self._remember_task(event, kind_use, prompt, extra, record.task_id, input_path=input_key)
        runner = self._run_batch if batch_items else (self._run_selfie if selfie else self._run_edit_image)
        try:
            await self._submit(record, runner, is_batch=bool(batch_items))
        except (QueueClosedError, QueueFullError, UserLimitError) as exc:
            self._forget_task(event, kind_use, prompt, extra, input_path=input_key, expected_task_id=record.task_id)
            return self._queue_refusal(kind_use, exc)
        except asyncio.CancelledError:
            self._forget_task(event, kind_use, prompt, extra, input_path=input_key, expected_task_id=record.task_id)
            raise
        except Exception:
            self._forget_task(event, kind_use, prompt, extra, input_path=input_key, expected_task_id=record.task_id)
            raise
        return self._ack_text(record, label, event, note=note)

    async def generate_selfie(
        self,
        event: KiraMessageBatchEvent,
        prompt: str = "",
        provider: str = "",
        size: str = "",
        aspect_ratio: str = "",
        resolution: str = "",
        reference_roles: list[str] | None = None,
        count: int = 0,
        prompts: list[Any] | None = None,
        brief: str = "",
        quality: str = "",
        complexity: str = "",
        background: str = "",
        output_format: str = "",
        output_compression: int = -1,
        moderation: str = "",
        people: list[str] | None = None,
        preset: str = "",
        retry_last: bool = False,
        feedback: str = "",
        model: str = "",
        strict: bool | None = None,
        studio_random: list[str] | None = None,
    ) -> str:
        """让内部调用走同一个已校验的入口，不额外注册自拍工具。"""
        return await self.edit_image(
            event,
            prompt=prompt,
            provider=provider,
            size=size,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            preset=preset,
            reference_roles=reference_roles,
            people=people,
            selfie=True,
            studio_random=studio_random,
            count=count,
            prompts=prompts,
            brief=brief,
            quality=quality,
            complexity=complexity,
            background=background,
            output_format=output_format,
            output_compression=output_compression,
            moderation=moderation,
            retry_last=retry_last,
            feedback=feedback,
            model=model, strict=strict,
        )

    async def _queue_batch_task(
        self,
        event: KiraMessageBatchEvent,
        *,
        prompt: str = "",
        prompts: list[Any] | None = None,
        brief: str = "",
        count: int = 0,
        provider: str = "",
        size: str = "",
        aspect_ratio: str = "",
        resolution: str = "",
        image: str = "",
        image_params: dict[str, Any] | None = None,
        retry_of: str = "",
        model: str = "",
        strict: bool | None = None,
        frozen_model_plan: list[dict] | None = None,
        categories: frozenset[str] | None = None,
    ) -> str:
        if not self._ready or not self._gallery or self._store is None:
            return self._denied("generate_image", "插件未就绪")
        if not self._can_use(self._user_id(event), self._adapter_name(event), self._group_id(event)):
            return self._denied("generate_image", "白名单")
        if not self._feature_on("draw_enabled"):
            return self._denied("generate_image", "功能关闭")
        # 批量开关只控制一次生成多张图片；即使关闭批量，
        # 带参考图的单条提示词仍可运行。
        if self._multi_request(prompts, brief, count) and not self._feature_on("batch_enabled"):
            return self._denied("generate_image", "功能关闭")
        photo: Path | None = None
        reference_notes: list[str] = []
        if str(image or "").strip():
            try:
                photo = await self._resolve_input_image(event, image)
                if photo is None:
                    return self._denied("generate_image", "没有可用的输入图片")
                kept, reference_notes = await self._plan_references(
                    event, [(photo, "base")], required_paths=[photo]
                )
            except ValueError as exc:
                return self._denied("generate_image", str(exc))
            if not kept:
                return self._denied("generate_image", "原图不可用，本次不会发起生成")
            photo = kept[0][0]
        try:
            provider, model, strict = self._request_model_selection(
                event, provider=provider, model=model, strict=strict, frozen_model_plan=frozen_model_plan,
                allow_unnamed_model=bool(frozen_model_plan),
            )
            chain = self._choose_task_model_chain(
                "generate_image_batch", self._image_chain("generate_image"),
                provider=provider, model=model, strict=strict, require_edit=photo is not None, frozen_plan=frozen_model_plan,
            )
        except ValueError as exc:
            return self._denied("generate_image", str(exc))
        if not chain:
            return self._denied("generate_image", "没有可用批量链路或点名模型不支持带参考图生成")
        # 本地即可判错的规格先拒绝，不为无效请求消耗规划模型调用。
        problem = self._intent_problem(size, aspect_ratio, resolution)
        if problem:
            return self._denied("generate_image", problem)
        try:
            prompts = self._batch_prompts(prompts)
        except ValueError as exc:
            return self._denied("generate_image", str(exc))
        limit = self._int_setting("section_queue", "batch_max_count", 8, minimum=1)
        wanted = 0
        try:
            wanted = int(count or 0)
        except (TypeError, ValueError):
            wanted = 0
        # 上限在规划前就生效：不要让快速模型先拆出几百条再截断。
        wanted_cap = min(wanted, limit) if wanted > 1 else wanted
        roll_text = str(brief or "").strip() or str(prompt or "").strip()
        # 要逐张抽素材时，规划只安排画面差异，不替用户定穿搭。
        user_text = kira_runtime.current_user_text(event) if categories is not None else ""
        per_item_studio = self._studio_batch_roll(roll_text if categories is None else user_text)
        avoid_looks = per_item_studio and (
            categories is None or bool(categories & studio_mod.PICTURE_LEVEL)
            or self._studio_roll_requested(user_text)
        )
        if not prompts:
            idea = str(brief or "").strip()
            if idea:
                planned, problem = await self._plan_batch(
                    idea, wanted_cap, avoid_looks=avoid_looks,
                    vary_ratios=self._ratio_variety_requested(idea),
                )
                if problem:
                    return problem
                prompts = planned
            elif int(count or 0) > 1 and str(prompt or "").strip():
                planned, problem = await self._plan_batch(
                    str(prompt).strip(), wanted_cap, avoid_looks=avoid_looks,
                    vary_ratios=self._ratio_variety_requested(str(prompt)),
                )
                if problem:
                    return problem
                prompts = planned
            elif str(prompt or "").strip():
                prompts = [str(prompt).strip()]
        requested = max(wanted, len(prompts))
        prompts = prompts[:limit]
        if not prompts:
            return self._denied("generate_image", "没有提示词")
        # 多张文生图逐张抽画面层素材：文生图没有参考图通路，只拼文字块，
        # 也不抽发型、衣服这些人物层素材（画面里没有人）。
        per_item_studio = len(prompts) > 1 and per_item_studio
        entries: list[dict[str, Any]] = []
        if per_item_studio:
            rebuilt: list[Any] = []
            for item in prompts:
                raw = item.get("prompt") if isinstance(item, dict) else item
                body = str(raw or "").strip()
                told = f"{roll_text}\n{body}" if roll_text and body else (body or roll_text)
                block, trace, _images = self._studio_block(
                    told, [], None, roll_picture=True, categories=categories, user_text=user_text
                )
                merged_prompt = f"{block}\n{body}" if block and body else (body or block)
                entry: dict[str, Any] = {"prompt": merged_prompt}
                if isinstance(item, dict) and item.get("output"):
                    entry["output"] = str(item["output"])
                if trace:
                    entry["studio"] = trace
                if block:
                    entry["studio_prompt"] = block
                    entry["caller_prompt"] = body
                entries.append(entry)
                if entry.get("output"):
                    rebuilt.append({"prompt": merged_prompt, "output": entry["output"]})
                else:
                    rebuilt.append(merged_prompt)
            prompts = rebuilt
        note = ""
        if requested > limit:
            note = f"你要了 {requested} 张，一次最多 {limit} 张，这次按 {limit} 张处理。"
        extra = self._task_extra(
            event,
            explicit=self._explicit(size, aspect_ratio, resolution),
            default_output=self._default_output_for("generate_image"),
            prompts=prompts,
            chain_items=[self._chain_item_dict(item) for item in chain],
        )
        self._attach_model_plan(extra, chain, provider=provider, model=model, strict=strict)
        if per_item_studio:
            extra["batch_items"] = entries
            # 每张画面都不同，查重仍按用户原话，避免同句重复提交各跑一批。
            extra["dedup_prompt"] = roll_text
        if image_params:
            extra["image_params"] = dict(image_params)
        if retry_of:
            extra["retry_of"] = retry_of
        if photo is not None:
            extra["input_image"] = str(photo.resolve())
            if reference_notes:
                extra["reference_notes"] = reference_notes
            logger.info("[aiimg] 批量任务带参考图：%s", photo.name)
        first_prompt = prompts[0]["prompt"] if isinstance(prompts[0], dict) else prompts[0]
        input_key = str(extra.get("input_image") or "")
        async with self._dedup_lock:
            duplicate = self._duplicate_task(event, "generate_image_batch", first_prompt, extra, input_path=input_key)
            if duplicate:
                return self._duplicate_ack(duplicate, f"已加入批量队列（{len(prompts)} 张）", event)
            record = self._store.create(
                kind="generate_image_batch",
                sid=event.sid,
                user_id=self._user_id(event),
                prompt=first_prompt,
                provider=chain[0].provider_id,
                chain=[item.provider_id for item in chain],
                size=format_output_intent(self._chain_intent_base(record_hint=extra)),
                extra=extra,
            )
            # 锁内完成「查重→建任务→记占」：并发同输入只会有一条通过；
            # 提交失败或异常时撤销记占，后续同输入请求仍可重新尝试。
            self._remember_task(event, "generate_image_batch", first_prompt, extra, record.task_id, input_path=input_key)
        try:
            await self._submit(record, self._run_batch, is_batch=True)
        except (QueueClosedError, QueueFullError, UserLimitError) as exc:
            self._forget_task(event, "generate_image_batch", first_prompt, extra, input_path=input_key, expected_task_id=record.task_id)
            return self._queue_refusal("generate_image", exc)
        except asyncio.CancelledError:
            self._forget_task(event, "generate_image_batch", first_prompt, extra, input_path=input_key, expected_task_id=record.task_id)
            raise
        except Exception:
            self._forget_task(event, "generate_image_batch", first_prompt, extra, input_path=input_key, expected_task_id=record.task_id)
            raise
        return self._ack_text(record, f"已加入批量队列（{len(prompts)} 张）", event, note=note)

    @staticmethod
    def _multi_request(prompts: Any, brief: str, count: int) -> bool:
        """判断调用者要的是多张图片而非一张。"""
        try:
            wanted = int(count or 0)
        except (TypeError, ValueError):
            wanted = 0
        if isinstance(prompts, str):
            items = [line for line in prompts.splitlines() if line.strip()]
        else:
            items = prompts if isinstance(prompts, (list, tuple)) else ()
        # 空白串不算一条提示词，否则「一个空行 + count=1」会被当成批量请求。
        return bool(
            len([item for item in items if str(item or "").strip()]) > 1
            or str(brief or "").strip()
            or wanted > 1
        )

    @staticmethod
    def _batch_prompts(items: Any) -> list[Any]:
        """归一化批次条目；模型把 prompts 写成一段文字时按行当多个画面。"""
        return generation_planning_mod.batch_prompts(items)

    # 只有用户明确要「不同画幅 / 各种比例」时，批量才铺开画幅；
    # 否则十张和单张一样走同一条默认画幅链（链路 > 服务商 > 设置）。
    _RATIO_VARIETY_CUES = (
        "不同画幅", "不同比例", "不一样的比例", "各种比例", "各种画幅",
        "比例不同", "画幅不同", "随机画幅", "画幅随机", "比例随机",
        "横竖都有", "横竖都来", "既有横也有竖", "方形和竖图",
    )

    @classmethod
    def _ratio_variety_requested(cls, text: str) -> bool:
        body = str(text or "")
        return any(cue in body for cue in cls._RATIO_VARIETY_CUES)

    async def _plan_batch(
        self,
        brief: str,
        count: int,
        *,
        avoid_looks: bool = False,
        vary_ratios: bool = False,
    ) -> tuple[list[dict[str, str]], str]:
        """只接当前快模型与配置；数量规划和提示词解析由纯业务模块负责。"""
        def get_client():
            getter = getattr(self.ctx, "get_default_fast_llm_client", None)
            if not callable(getter):
                return None
            try:
                return getter()
            except Exception as exc:
                logger.warning("[aiimg] 取不到规划用的模型: %s", exc)
                return None

        llm = kira_runtime.KiraTextLLM(
            get_client,
            lambda **kwargs: LLMRequest(**kwargs),
        )
        return await generation_planning_mod.plan_batch(
            brief, count,
            llm=llm,
            batch_max_count=self._int_setting("section_queue", "batch_max_count", 8, minimum=1),
            logger=logger,
            avoid_looks=avoid_looks,
            vary_ratios=vary_ratios,
        )

    @register.tool(
        name="studio_list",
        description=(
            "查自拍素材库：查看可用素材的名字和说明。"
            "用户点名素材、或者你想自己挑素材但不确定名字时调用，拿到的名字填进 edit_image 或 generate_video 的 look。"
            "只读，不会出图。"
        ),
        params={
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": ["", *studio_mod.CATEGORIES],
                    "description": "按分类筛选，表情用 expression；留空看全部",
                },
                "query": {"type": "string", "description": "按名字、别名或说明搜索，留空不筛"},
                "offset": {"type": "integer", "description": "从第几条开始，默认 0"},
                "limit": {"type": "integer", "description": "一次最多几条，默认 20，上限 20"},
            },
        },
    )
    async def studio_list(
        self,
        event: KiraMessageBatchEvent,
        category: str = "",
        query: str = "",
        offset: int = 0,
        limit: int = 20,
    ) -> str:
        if not self._ready:
            return self._query_error(
                "studio_list", "插件还没就绪（正在启动或已经停止）。",
                "先不要重试；等插件就绪后再查。",
            )
        if not self._can_use(
            self._user_id(event), self._adapter_name(event), self._group_id(event)
        ):
            return self._denied("studio_list", "白名单")
        library = self._studio_library()
        items = library.items() if library is not None else []
        key = str(category or "").strip().lower()
        if key and key not in studio_mod.CATEGORIES:
            return self._query_error(
                "studio_list", f"没有「{key}」这个分类。",
                f"category 只能是 {'、'.join(studio_mod.CATEGORIES)} 之一，或者留空看全部。",
            )
        needle = str(query or "").strip().lower()
        rows = []
        for item in items:
            if key and item.category != key:
                continue
            if needle:
                hay = " ".join([item.name, item.description, *item.names()]).lower()
                if needle not in hay:
                    continue
            rows.append(item)
        order = {name: index for index, name in enumerate(studio_mod.CATEGORIES)}
        rows.sort(key=lambda item: (order.get(item.category, 99), item.name))
        start = max(int(offset or 0), 0)
        size = min(max(int(limit or 20), 1), 20)
        page = rows[start:start + size]
        return self._query_ok(
            "studio_list",
            {
                "total": len(rows),
                "has_more": start + len(page) < len(rows),
                "items": [item.summary() for item in page],
            },
            next_step="把 items 里的 name 原样填进 look；没点名的不要自己挑。",
        )
    @register.tool(
        name="generate_video",
        description=(
            "生成 AI 视频，支持文生视频、自拍本人出镜、图片关键帧、首尾帧和参考图；别用其他同名工具。"
            "要你本人出镜或自拍视频时传 selfie=true，普通视频别传。"
            "调用本工具时别先写接单话术，等返回后再统一回复。"
        ),
        params={
            "type": "object",
            "properties": {
                "studio_random": _studio_random_schema(),
                "prompt": {"type": "string", "description": "画面描述，照用户原话"},
                "retry_last": {"type": "boolean", "description": "重做上次视频，可加 feedback"},
                "feedback": {"type": "string", "description": "修改意见"},
                "image": {"type": "string", "description": "首帧图/首张参考图：留空用引用图或当前消息图；latest 或图片编号"},
                "images": {"type": "array", "items": {"type": "string"}, "maxItems": 3, "description": "参考图（最多 3 张）：图片编号、latest 或路径；仅 flow2api 视频连接支持参考图模式，与 last_frame 不能同时用"},
                "selfie": {"type": "boolean", "description": "用户要你本人出镜、自拍视频时传 true：默认直接把当前人设参考图作为视频首帧；设置里关闭“自拍视频直接用人设图”后，改为先用当前人设参考图生成自拍开场帧，再拿这张图生成视频。普通文生视频留空/false。不能和 image、images、last_frame、audio、reference_video 或 text/keyframe/reference 模式同时用"},
                "provider": {"type": "string", "description": "用户点名的连接 ID；没点名留空"},
                "model": {"type": "string", "description": "用户点名的别名或模型 ID；只有用户本轮原话点名才填，没点名留空，不沿用上次"},
                "strict": {"type": "boolean", "description": "用户明确只用时才填 true；不填为普通优先"},
                "seconds": {"type": "string", "description": "时长秒数：普通视频 4 到 12；flow2api 视频 3 到 15"},
                "aspect_ratio": {"type": "string", "description": "画幅比例，如 16:9"},
                "mode": {"type": "string", "description": "auto/text/image/keyframe/reference"},
                "last_frame": {"type": "string", "description": "尾帧：latest 或编号"},
                "audio": {"type": "string", "description": "音轨路径，放数据目录"},
                "reference_video": {"type": "string", "description": "TAMS 视频资源 ID"},
                "preset": {"type": "string", "description": "点名的视频预设"},
                "look": {"type": "array", "items": {"type": "string"}, "maxItems": 8, "description": "点名的素材名"},
            },
            "required": ["prompt"],
        },
    )
    async def generate_video(
        self,
        event: KiraMessageBatchEvent,
        prompt: str,
        image: str = "",
        provider: str = "",
        seconds: str = "",
        aspect_ratio: str = "",
        mode: str = "",
        last_frame: str = "",
        audio: str = "",
        preset: str = "",
        look: list[str] | None = None,
        retry_last: bool = False,
        feedback: str = "",
        reference_video: str = "",
        model: str = "",
        strict: bool | None = None,
        images: list[str] | None = None,
        selfie: bool = False,
        studio_random: list[str] | None = None,
    ) -> str:
        if not self._ready or not self._gallery or self._store is None:
            return self._denied("generate_video", "插件未就绪")
        if not self._can_use(self._user_id(event), self._adapter_name(event), self._group_id(event)):
            return self._denied("generate_video", "白名单")
        if not self._video_allowed(event):
            return self._denied("generate_video", "白名单")
        if not self._feature_on("video_enabled", default=False):
            return self._denied("generate_video", "功能关闭")
        try:
            categories = dice_mod.allowed_categories(studio_random)
        except ValueError as exc:
            return self._denied("generate_video", str(exc))
        chain = self._video_chain()
        retry_of = ""
        frozen_model_plan: list[dict] | None = None
        selection_given = bool(str(provider or "").strip() or str(model or "").strip()) or strict is not None
        if retry_last:
            source = self._retry_source(event, video=True)
            if source is None:
                return self._denied("generate_video", "没有可以重试的任务")
            retry_of = source.task_id
            prompt = self._feedback_prompt(source, feedback, prompt)
            reused = self._retry_video_params(source)
            provider = str(provider or "").strip() or ("" if model else reused["provider"])
            if not selection_given:
                frozen_model_plan = self._retry_model_plan(source)
                if frozen_model_plan:
                    selection = source.extra.get("model_selection") or {}
                    provider = str(selection.get("provider") or "")
                    model = str(selection.get("model") or "")
                    strict = bool(selection.get("strict"))
            seconds = str(seconds or "").strip() or reused["seconds"]
            aspect_ratio = str(aspect_ratio or "").strip() or reused["aspect_ratio"]
            mode = str(mode or "").strip() or reused["mode"]
            reference_video = str(reference_video or "").strip() or reused.get("reference_video", "")
        seconds_text = str(seconds or "").strip()
        flow2api_seconds = False
        if seconds_text:
            if not seconds_text.isdigit():
                return self._denied(
                    "generate_video", "seconds 要填整数秒数，比如 5；不要带单位或小数。",
                )
            seconds_int = int(seconds_text)
            if not (_FLOW2API_VIDEO_SECONDS[0] <= seconds_int <= _FLOW2API_VIDEO_SECONDS[1]):
                return self._denied(
                    "generate_video",
                    "seconds 只能是 4 到 12 秒；flow2api 视频连接支持 "
                    f"{_FLOW2API_VIDEO_SECONDS[0]} 到 {_FLOW2API_VIDEO_SECONDS[1]} 秒之间的整数。",
                )
            flow2api_seconds = not (_VIDEO_SECONDS[0] <= seconds_int <= _VIDEO_SECONDS[1])
            seconds_text = str(seconds_int)
        ratio = str(aspect_ratio or "").strip()
        if ratio and ratio not in _VIDEO_RATIOS:
            return self._denied(
                "generate_video", f"aspect_ratio 只能是 {'、'.join(_VIDEO_RATIOS)} 之一。",
            )
        mode_text = str(mode or "").strip().lower()
        if mode_text and mode_text not in ("auto", "text", "image", "keyframe", "reference"):
            return self._denied(
                "generate_video", "mode 只能是 auto、text、image、keyframe、reference 之一。",
            )
        if selfie is None:
            selfie = False
        if not isinstance(selfie, bool):
            return self._denied("generate_video", "selfie 只能填 true 或 false")
        if images is None:
            reference_specs: list[str] = []
        elif isinstance(images, (list, tuple)):
            reference_specs = [str(item).strip() for item in images if str(item).strip()]
        else:
            return self._denied("generate_video", "images 要填参考图列表，最多 3 张")
        reference_id = str(reference_video or "").strip()
        explicit_image = str(image or "").strip()
        if selfie:
            if explicit_image or reference_specs or str(last_frame or "").strip() or str(audio or "").strip() or reference_id:
                return self._denied(
                    "generate_video",
                    "selfie=true 只使用当前人设参考图，不能再同时传 image、images、last_frame、audio 或 reference_video。",
                )
            if mode_text in {"text", "keyframe", "reference"}:
                return self._denied(
                    "generate_video",
                    "selfie=true 只使用当前人设参考图，mode 请留空、填 auto 或 image，不能使用 text、keyframe、reference。",
                )
        if reference_specs:
            if len(reference_specs) > 3:
                return self._denied("generate_video", "images 最多 3 张参考图")
            if str(last_frame or "").strip():
                return self._denied(
                    "generate_video",
                    "images 参考图不能和 last_frame 尾帧同时使用；首尾帧请只用 image 和 last_frame",
                )
            if mode_text in {"text", "image", "keyframe"}:
                return self._denied(
                    "generate_video", "images 参考图只能用于 reference 模式或留空（auto）"
                )
        if reference_id:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", reference_id):
                return self._denied("generate_video", "视频参考需为已有 TAMS 资源 ID，不是 URL 或本地路径")
            if mode_text == "text":
                return self._denied("generate_video", "text 模式不能带视频参考")
            if str(audio or "").strip():
                return self._denied("generate_video", "TAMS 没有已公开的音频输入接口")
            if reference_specs:
                return self._denied(
                    "generate_video",
                    "images 参考图仅支持 flow2api 视频连接，不能和 TAMS 视频参考同时使用",
                )
        if reference_specs:
            mode_text = "reference"
        selfie_direct = bool(selfie) and self._feature_on("selfie_video_direct", default=True)
        persona_reference: Path | None = None
        if selfie:
            persona_reference = await self._persona_reference()
            if persona_reference is None:
                return self._denied(
                    "generate_video",
                    "当前人设没有可用参考图，无法生成你本人出镜的自拍视频；请先配置人设参考照片，或关闭 selfie 改用普通视频。",
                )
        input_path = ""
        reference_paths: list[Path] = []
        try:
            if selfie_direct:
                # Use the current persona image directly as the first frame.
                input_path = str(persona_reference)
            elif explicit_image:
                resolved_image = await self._resolve_input_image(event, explicit_image)
                if resolved_image is None:
                    return self._denied("generate_video", "指定的输入图片不存在或不可用，本次不会退回纯文生视频")
                input_path = str(resolved_image)
            elif mode_text != "text" and not reference_specs and not selfie:
                # 请求附带的照片是直接可用的关键帧；selfie 只用当前人设图。
                attached = await self._first_attached_image(event)
                input_path = str(attached or "")
            reference_candidates: list[Path] = []
            for reference in reference_specs:
                resolved_reference = await self._resolve_input_image(event, reference)
                if resolved_reference is None:
                    return self._denied(
                        "generate_video", f"参考图不存在或不可用：{reference}；本次不会忽略它生成"
                    )
                reference_candidates.append(resolved_reference)
            candidates: list[tuple[Path, str]] = []
            if input_path:
                candidates.append((Path(input_path), "base"))
            candidates.extend((candidate, "base") for candidate in reference_candidates)
            if candidates:
                required = [candidate for candidate, _ in candidates]
                kept, notes = await self._plan_references(
                    event, candidates, required_paths=required
                )
                if not kept:
                    return self._denied("generate_video", "视频参考图不可用，本次不会发起生成")
                label = "参考图" if reference_specs else "关键帧"
                for note in notes:
                    logger.info("[aiimg] 视频%s：%s", label, note)
                unique_paths = [candidate for candidate, _ in kept]
                if reference_specs:
                    if len(unique_paths) > 3:
                        return self._denied(
                            "generate_video",
                            "flow2api 视频最多支持 3 张参考图（image 首帧与 images 合计）",
                        )
                    input_path = str(unique_paths[0])
                    reference_paths = unique_paths[1:]
                else:
                    input_path = str(unique_paths[0])
        except ValueError as exc:
            return self._denied("generate_video", str(exc))
        last_path = ""
        if str(last_frame or "").strip():
            try:
                resolved_last = await self._resolve_input_image(event, str(last_frame).strip())
                if resolved_last is None:
                    return self._denied("generate_video", "尾帧图不存在或不可用")
                kept, notes = await self._plan_references(
                    event, [(resolved_last, "base")], required_paths=[resolved_last]
                )
                if not kept:
                    return self._denied("generate_video", "尾帧图不可用，本次不会发起生成")
            except ValueError as exc:
                return self._denied("generate_video", str(exc))
            for note in notes:
                logger.info("[aiimg] 视频尾帧：%s", note)
            last_path = str(kept[0][0])
        audio_path = ""
        if str(audio or "").strip():
            candidate = Path(str(audio).strip()).expanduser()
            try:
                resolved = candidate.resolve()
            except OSError:
                return self._denied("generate_video", "音频文件不存在")
            if not resolved.is_file():
                return self._denied("generate_video", "音频文件不存在")
            if self._data_dir is None or not resolved.is_relative_to(self._data_dir):
                return self._denied("generate_video", "音频只能放在插件数据目录")
            audio_path = str(resolved)
        if selfie and not selfie_direct and not self._selfie_chain():
            return self._denied(
                "generate_video",
                "当前没有可用的自拍图片链路，selfie 视频要先按提示词生成自拍开场帧；请先配置支持图片输入的生图/自拍模型、在设置里打开“自拍视频直接用人设图”，或关闭 selfie 改用普通视频。",
            )
        inferred_mode = mode_text if mode_text in models_mod.VIDEO_MODES else ""
        inferred_mode = "image" if selfie else "reference" if reference_specs or reference_id or audio_path or mode_text == "reference" else "keyframe" if last_path else "image" if input_path else inferred_mode
        # 只有 reference_id 增加 TAMS 资源限制，其他输入仍按原模式与功能准入。
        resource_requirements = {"require_tams_resource": True} if reference_id else {}
        try:
            provider, model, strict = self._request_model_selection(
                event, provider=provider, model=model, strict=strict, frozen_model_plan=frozen_model_plan,
                allow_unnamed_model=bool(frozen_model_plan),
            )
        except ValueError as exc:
            return self._denied("generate_video", str(exc))
        try:
            chain = self._choose_task_model_chain(
                "generate_video", chain, provider=provider, model=model, strict=strict,
                video_mode=inferred_mode, frozen_plan=frozen_model_plan, **resource_requirements,
            )
        except ValueError as exc:
            if selfie:
                return self._denied(
                    "generate_video",
                    f"selfie 视频需要支持图片输入的视频模型，当前选择不可用：{exc}；请换支持图片生视频的模型/连接，或关闭 selfie 改用普通视频。",
                )
            return self._denied("generate_video", str(exc))
        if reference_id:
            tams_ids = {row["id"] for row in self._registry.list_settings() if row.get("template_key") == "tensorart_tams"}
            chain = [item for item in chain if item.provider_id in tams_ids]
            if not chain:
                return self._denied("generate_video", "视频参考资源 ID 仅支持 TAMS；没有可用的 TAMS 模型目标")
        if reference_specs or flow2api_seconds:
            flow2api_ids = {row["id"] for row in self._registry.list_settings() if row.get("template_key") == "flow2api_video"}
            chain = [item for item in chain if item.provider_id in flow2api_ids]
            if not chain:
                requirements = []
                if reference_specs:
                    requirements.append("多张参考图")
                if flow2api_seconds:
                    requirements.append(f"{seconds_text} 秒时长")
                return self._denied(
                    "generate_video",
                    f"{'和'.join(requirements)}仅支持 flow2api 视频连接；没有可用的 flow2api 模型目标",
                )
        if selfie and not chain:
            return self._denied(
                "generate_video",
                "selfie 视频需要支持图片输入的视频模型，当前没有可用链路；请先配置支持图片输入的视频模型，或关闭 selfie 改用普通视频。",
            )
        if not chain:
            return self._denied("generate_video", "没有可用视频链路；请配置链路或明确点名支持此模式的模型")
        caller_prompt = str(prompt or "")
        video_prompt, preset_name = self._apply_preset(caller_prompt, preset, "video")
        studio_block, studio_trace, studio_images = "", [], []
        if not retry_last:
            user_text = self._turn_text(event)
            video_text = user_text or caller_prompt
            video_cast = ["self"] if selfie or "自拍" in str(video_text or "") else []
            studio_block, studio_trace, studio_images = self._studio_block(
                str(video_text or ""), video_cast, look, categories=categories, user_text=user_text
            )
        if studio_block:
            video_prompt = f"{studio_block}\n{video_prompt}" if video_prompt else studio_block
        extra = self._task_extra(
            event,
            seconds=seconds_text,
            aspect_ratio=ratio,
            mode=mode_text,
            input_image=input_path,
            last_frame=last_path,
            audio=audio_path,
            chain_items=[self._chain_item_dict(item) for item in chain],
        )
        self._attach_model_plan(extra, chain, provider=provider, model=model, strict=strict)
        if reference_paths:
            extra["reference_images"] = [str(candidate) for candidate in reference_paths]
        if reference_specs:
            extra["video_reference_input"] = True
        if selfie:
            extra["selfie"] = True
            extra["selfie_direct"] = selfie_direct
        if reference_id:
            extra["reference_video"] = reference_id
        if studio_trace:
            extra["studio"] = studio_trace
        if studio_images and not input_path:
            # 只有自拍开场帧会带上它们；若视频从用户自己的图片开始，
            # 首帧就保留该图片。
            extra["studio_images"] = [
                {"path": str(path.resolve()), "role": role}
                for path, role in studio_images
            ]
        if retry_of:
            extra["retry_of"] = retry_of
        if preset_name:
            extra["preset"] = preset_name
            extra["preset_text"] = self._preset_map("video").get(preset_name.lower(), "")
            extra["caller_prompt"] = caller_prompt
        async with self._dedup_lock:
            duplicate = self._duplicate_task(event, "generate_video", video_prompt, extra, input_path=input_path)
            if duplicate:
                return self._duplicate_ack(duplicate, "已加入视频队列", event)
            record = self._store.create(
                kind="generate_video",
                sid=event.sid,
                user_id=self._user_id(event),
                prompt=video_prompt,
                provider=chain[0].provider_id,
                chain=[item.provider_id for item in chain],
                size=ratio or "",
                extra=extra,
            )
            # 锁内完成「查重→建任务→记占」：并发同输入只会有一条通过；
            # 提交失败或异常时撤销记占，后续同输入请求仍可重新尝试。
            self._remember_task(event, "generate_video", video_prompt, extra, record.task_id, input_path=input_path)
        try:
            await self._submit(record, self._run_video)
        except (QueueClosedError, QueueFullError, UserLimitError) as exc:
            self._forget_task(event, "generate_video", video_prompt, extra, input_path=input_path, expected_task_id=record.task_id)
            return self._queue_refusal("generate_video", exc)
        except asyncio.CancelledError:
            self._forget_task(event, "generate_video", video_prompt, extra, input_path=input_path, expected_task_id=record.task_id)
            raise
        except Exception:
            self._forget_task(event, "generate_video", video_prompt, extra, input_path=input_path, expected_task_id=record.task_id)
            raise
        return self._ack_text(record, "已加入视频队列", event)

    @register.tool(
        name="flow_image_tool",
        description=(
            "对已有图片做 Flow 图像工具处理：segment 分割出区域并附标注图，"
            "decompose 拆成图层图片，upsample 放大到 2k/4k/8k，"
            "svg_generate 生成 SVG 矢量图，svg_fetch 按 mediaId 读取 SVG。"
            "需要图片时优先用消息里的图或本会话最近的图片，也可给 image 编号/本地路径或 media_id。"
        ),
        params={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["segment", "decompose", "upsample", "svg_generate", "svg_fetch"],
                    "description": "动作：segment=分割，decompose=拆图层，upsample=放大，svg_generate=生成 SVG，svg_fetch=读取 SVG",
                },
                "prompt": {"type": "string", "description": "给上游的提示词；svg_generate 必填其一（提示词/图片/参考媒体），分割拆层时可留空"},
                "media_id": {"type": "string", "description": "Flow 媒体 ID；已有媒体时填它，可代替图片输入；svg_fetch 必填"},
                "image": {"type": "string", "description": "图片引用：留空优先本会话最近的图片；也可填本地路径、图片编号或 latest"},
                "resolution": {"type": "string", "description": "放大分辨率 2k/4k/8k，默认 2k；仅 upsample"},
                "aspect_ratio": {"type": "string", "description": "画幅比例，如 16:9；不填沿用原图"},
                "provider": {"type": "string", "description": "Flow 连接ID；只有用户本轮原话点名连接时才填，没点名留空按配置顺序尝试"},
                "reference_media_ids": {"type": "array", "items": {"type": "string"}, "description": "SVG 生成的参考媒体 ID 列表；仅 svg_generate"},
            },
            "required": ["action"],
        },
    )
    async def flow_image_tool(
        self,
        event: KiraMessageBatchEvent,
        action: str = "",
        prompt: str = "",
        media_id: str = "",
        image: str = "",
        resolution: str = "2k",
        aspect_ratio: str = "",
        provider: str = "",
        reference_media_ids: list[str] | None = None,
    ) -> str:
        """提交一次 Flow 图片工具任务；一家连接失败就自动换下一家。"""
        kind = "flow_tool"
        if not self._ready or self._store is None or self._registry is None:
            return self._denied(kind, "插件未就绪")
        if not self._can_use(
            self._user_id(event), self._adapter_name(event), self._group_id(event)
        ):
            return self._denied(kind, "白名单")
        if not self._feature_on("flow_tools_enabled", default=True):
            return self._denied(kind, "Flow 图像工具已关闭")
        action = str(action or "").strip().lower()
        if action not in ("segment", "decompose", "upsample", "svg_generate", "svg_fetch"):
            return self._image_preflight_denied(
                kind,
                f"未知动作：{action or '（空）'}；可用 segment/decompose/upsample/svg_generate/svg_fetch",
            )
        usable = [
            item for item in self._registry.list_flow_providers() if item.get("has_keys")
        ]
        wanted = str(provider or "").strip()
        if wanted:
            if not any(item.get("id") == wanted for item in usable):
                return self._image_preflight_denied(
                    kind,
                    f"连接 {wanted} 不可用；请先到「服务商」页确认「Flow 图像工具」连接并填写 Base URL 与 API Key",
                )
            chain = [wanted]
        else:
            chain = [str(item["id"]) for item in usable]
        if not chain:
            return self._image_preflight_denied(
                kind,
                "还没有可用的 Flow 图像工具连接；请先到「服务商」页新建「Flow 图像工具」连接并填写 Base URL 与 API Key",
            )
        media_id = str(media_id or "").strip()
        input_path = self._flow_input_path(event, image)
        refs = [
            str(item).strip()
            for item in (reference_media_ids or [])
            if str(item).strip()
        ]
        if action in ("segment", "decompose", "upsample") and not media_id and not input_path:
            return self._image_preflight_denied(
                kind,
                "需要一张图片或 media_id：请让用户把图片发在消息里，或给出媒体 ID",
            )
        if action == "svg_generate" and not str(prompt or "").strip() and not media_id and not input_path and not refs:
            return self._image_preflight_denied(
                kind,
                "SVG 生成需要提示词、图片或参考媒体 ID",
            )
        if action == "svg_fetch" and not media_id:
            return self._image_preflight_denied(kind, "读取 SVG 需要 media_id")
        record = self._store.create(
            kind=kind,
            sid=event.sid,
            user_id=self._user_id(event),
            prompt=str(prompt or "").strip() or f"Flow {action}",
            provider=chain[0],
            chain=chain,
            size="",
            extra={
                **self._task_extra(event),
                "flow_action": action,
                "flow_prompt": str(prompt or "").strip(),
                "input_image": input_path,
                "media_id": media_id,
                "resolution": str(resolution or "2k").strip().lower() or "2k",
                "aspect_ratio": str(aspect_ratio or "").strip(),
                "reference_media_ids": refs,
            },
        )
        try:
            await self._submit(record, self._run_flow_tool)
        except (QueueClosedError, QueueFullError, UserLimitError) as exc:
            return self._queue_refusal(kind, exc)
        return self._ack_text(
            record, "已提交 Flow 图片工具任务，处理完成后会把结果发在这里。", event
        )

    def _flow_input_path(self, event: Any, ref: str) -> str:
        """为 Flow 工具挑选一张输入图片：显式路径/编号优先，其次最近的会话图片。"""
        text = str(ref or "").strip()
        if text and Path(text).exists():
            return text
        if text and text != "latest" and self._memory is not None:
            try:
                found = self._memory.resolve(
                    text, sid=getattr(event, "sid", ""), scoped=self._scoped()
                )
            except Exception:
                found = None
            if found and Path(str(found)).exists():
                return str(found)
        for element in self._message_images(event):
            for attr in ("file", "image", "url", "path"):
                value = getattr(element, attr, None)
                if value and Path(str(value)).exists():
                    return str(value)
        record = self._latest_media_task(event)
        if record is not None:
            try:
                payload = json.loads(record.result or "{}")
            except Exception:
                payload = {}
            for path in payload.get("media") or []:
                if path and Path(str(path)).exists():
                    return str(path)
        return ""

    @staticmethod
    def _flow_caption(action: str, result: Any, provider_id: str, saved: list[str], manifest_name: str) -> str:
        """把一次 Flow 结果汇成给完成通知的说明。"""
        lines = [f"Flow {action} 完成（{provider_id}）。"]
        if result.media_id:
            lines.append(f"mediaId：{result.media_id}")
        if action == "segment":
            lines.append(
                f"分割出 {len(result.segments)} 个区域。"
                + ("标注图已保存。" if result.images else "原图不可用，未生成标注图，框选坐标在清单里。")
            )
        elif action == "decompose":
            lines.append(f"共 {len(result.layers)} 层，成功保存 {len(result.images)} 张图片。")
        elif action == "upsample":
            if result.images:
                lines.append(f"放大完成（{result.resolution or '2k'}），结果已保存。")
            elif result.svg_text:
                lines.append("放大返回的是 SVG，已保存为 .svg 文件。")
            else:
                lines.append("放大结果无法直接识别，原文在清单的 result 字段里。")
        elif action in ("svg_generate", "svg_fetch"):
            lines.append(f"SVG 已保存，共 {len(result.layers)} 个图层。")
        if saved:
            lines.append("文件：" + "、".join(saved))
        if getattr(result, "unresolved", None):
            lines.append(f"另有 {len(result.unresolved)} 项未能直接保存，详见清单。")
        lines.append(f"清单：{manifest_name}")
        return "\n".join(lines)

    async def _run_flow_tool(self, record: TaskRecord) -> dict:
        """按连接顺序执行一次 Flow 工具调用；一家失败就换下一家。"""
        execution = self._execution_token(record)
        self._assert_execution(execution)
        extra = dict(record.extra or {})
        action = str(extra.get("flow_action") or "").strip()
        chain = [str(item) for item in (record.chain or []) if str(item).strip()]
        if not chain:
            chain = [
                str(item["id"])
                for item in self._registry.list_flow_providers()
                if item.get("has_keys")
            ]
        image_bytes = b""
        input_path = str(extra.get("input_image") or "").strip()
        if input_path and Path(input_path).exists():
            image_bytes = await asyncio.to_thread(Path(input_path).read_bytes)
        media_id = str(extra.get("media_id") or "").strip()
        backend_prompt = str(extra.get("flow_prompt") or "")
        aspect_ratio = str(extra.get("aspect_ratio") or "")
        resolution = str(extra.get("resolution") or "2k")
        reference_ids = [
            str(item).strip()
            for item in (extra.get("reference_media_ids") or [])
            if str(item).strip()
        ]
        last_error = ""
        last_exc: Exception | None = None
        for provider_id in chain:
            self._assert_execution(execution)
            try:
                backend = self._registry.get_flow_backend(provider_id)
            except Exception as exc:
                last_error = str(exc)
                last_exc = exc
                continue
            started = time.monotonic()
            try:
                if action == "segment":
                    result = await backend.segment(
                        image=image_bytes or None, media_id=media_id,
                        prompt=backend_prompt, aspect_ratio=aspect_ratio,
                    )
                elif action == "decompose":
                    result = await backend.decompose(
                        image=image_bytes or None, media_id=media_id,
                        prompt=backend_prompt, aspect_ratio=aspect_ratio,
                    )
                elif action == "upsample":
                    result = await backend.upsample(
                        image=image_bytes or None, media_id=media_id,
                        resolution=resolution, aspect_ratio=aspect_ratio,
                    )
                elif action == "svg_generate":
                    result = await backend.svg_generate(
                        prompt=backend_prompt, image=image_bytes or None,
                        media_id=media_id, reference_media_ids=reference_ids,
                        aspect_ratio=aspect_ratio,
                    )
                elif action == "svg_fetch":
                    result = await backend.svg_fetch(media_id)
                else:
                    raise RuntimeError(f"未知 Flow 动作：{action or '（空）'}")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_error = str(exc)
                last_exc = exc
                logger.warning(
                    "[aiimg] Flow 任务 %s 服务商 %s 失败（%dms）：%s",
                    record.task_id, provider_id,
                    int((time.monotonic() - started) * 1000), exc,
                )
                try:
                    await self._stats.record_failure(
                        provider_id, (time.monotonic() - started) * 1000, last_error
                    )
                except Exception:
                    pass
                continue
            self._assert_execution(execution)
            out_dir = self._data_dir / "flow-tools" / record.task_id
            await asyncio.to_thread(out_dir.mkdir, parents=True, exist_ok=True)
            media: list[str] = []
            saved: list[str] = []
            for index, candidate in enumerate(result.images):
                ext = str(candidate.ext or "png").lstrip(".") or "png"
                path = out_dir / f"{action}-{index + 1}.{ext}"
                await asyncio.to_thread(Path(path).write_bytes, candidate.data)
                media.append(str(path))
                saved.append(path.name)
            if result.svg_text:
                svg_path = out_dir / f"{action}.svg"
                await asyncio.to_thread(svg_path.write_text, result.svg_text, encoding="utf-8")
                media.append(str(svg_path))
                saved.append(svg_path.name)
            manifest_path = out_dir / "manifest.json"
            manifest_text = json.dumps(result.manifest or {}, ensure_ascii=False, indent=2)
            await asyncio.to_thread(manifest_path.write_text, manifest_text, encoding="utf-8")
            self._assert_execution(execution)
            try:
                await self._stats.record_success(
                    provider_id, (time.monotonic() - started) * 1000
                )
            except Exception as exc:
                logger.warning("[aiimg] 任务 %s 记录服务商成功失败：%s", record.task_id, exc)
            refs = self._remember_media(
                media, record=record, kind="image", prompt=backend_prompt
            )
            return {
                "media": media,
                "refs": refs,
                "provider": provider_id,
                "model": f"flow-{action}",
                "size": "",
                "caption": self._flow_caption(action, result, provider_id, saved, manifest_path.name),
                "flow_action": action,
                "flow_media_id": result.media_id,
                "manifest": str(manifest_path),
            }
        raise AcceptedThenFailedError(
            f"所有 Flow 服务商均失败：{last_error or '无可用服务商'}"
        ) from last_exc

    # resend_image 不再单独注册成工具，实现由合并后的入口调用。
    async def resend_image(
        self,
        event: KiraMessageBatchEvent,
        task_id: str = "",
        image_ref: str = "",
        query: str = "",
        kind: str = "",
        days_ago: int | None = None,
        date: str = "",
    ) -> str:
        if not self._ready or not self._store:
            return self._query_error(
                "find_image", "插件还没就绪（正在启动或已经停止）。",
                "先不要重试；等插件就绪后再查。",
            )
        # 读取没有副作用，因为图片已经在此会话发过；重新发送属于操作，
        # 与其他操作一样受白名单限制。
        if not self._can_use(
            self._user_id(event), self._adapter_name(event), self._group_id(event)
        ):
            return self._denied("find_image", "白名单")
        if image_ref.strip():
            return await self._resend_by_ref(event, image_ref.strip())
        if str(query or "").strip() or str(kind or "").strip() or days_ago is not None or str(date or "").strip():
            return await self._resend_by_query(
                event, query=query, kind=kind, days_ago=days_ago, date=date
            )
        record = self._latest_media_task(event, task_id)
        if record is None:
            return self._denied("find_image", "还没有可重发的图")
        elements = self._media_elements(record)
        if not elements:
            return self._denied("find_image", "那条结果不在了")
        if self._link_mode():
            paths = [str(path) for path in json.loads(record.result).get("media", [])
                     if path and not str(path).lower().endswith(upload_delivery.VIDEO)]
            if paths:
                return self._queue_history_links(event, paths, record)
        try:
            report = await self._send_media(event.sid, elements)
        except Exception as exc:
            # 适配器抛异常时既没记账也没回话，用户只看到「没有回应」。
            logger.exception("[aiimg] 重发任务 %s 时出错", record.task_id)
            return json.dumps(
                {
                    "status": "failed",
                    "task_id": record.task_id,
                    "kind": record.kind,
                    "count": len(elements),
                    "reason": f"发送时出错：{exc}",
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        self._record_delivery(record, report)
        unknown = bool(report.unknown)
        sent_ok = not unknown and bool(report)
        if sent_ok:
            self._mark_ack_delivered(record.task_id)
        logger.info(
            "[aiimg] 重发任务 %s 的 %d 个元素到 %s：%s",
            record.task_id,
            len(elements),
            event.sid,
            "结果未知" if unknown else "成功" if sent_ok else "失败",
        )
        payload = {
            "status": "resent" if sent_ok else "failed",
            "task_id": record.task_id,
            "kind": record.kind,
            "count": len(elements),
        }
        if not sent_ok:
            payload["reason"] = (
                "发送结果未知，可能已经送到" if unknown else "发送失败"
            )
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    def _upload_config(self):
        cfg = self._cfg("upload", default={})
        return cfg if isinstance(cfg, dict) else {}

    def _link_mode(self):
        cfg = self._cfg("upload", default={})
        return isinstance(cfg, dict) and cfg.get("enabled") is True and cfg.get("delivery") == "link"

    async def _send_link(self, sid, text):
        return await self._safe_send(sid, MessageChain([Text(text)]))

    async def _upload_session_current(self, sid, expected):
        if not expected:
            return True
        try:
            session = await self.ctx.session_mgr.get_session(sid)
            return bool(session and session.internal_id == expected and session.sid == sid)
        except Exception:
            return False

    def _queue_history_links(self, event, paths, record=None):
        sid, uid = event.sid, self._user_id(event)
        expected = getattr(getattr(event, "session", None), "internal_id", "")
        owner = None
        if record is None:
            row = self._memory.find_by_path(paths[0], sid=sid, scoped=True) if self._memory else None
            task_id = str((row or {}).get("task_id") or "")
            owner = self._memory.upload_owner(row["ref"]) if row else None
            record = self._store.get(task_id) if task_id else None
            if record is None and task_id.rpartition("-")[2].isdigit():
                record = self._store.get(task_id.rpartition("-")[0])
        if record is not None:
            owner = (record.user_id, record.extra.get("upload_session", "")) if record.sid == sid else None
        if not sid or not uid or not owner or owner[0] != uid or (owner[1] and owner[1] != expected):
            return self._denied("find_image", "不能确认原图归属或无权取回，未上传")
        try:
            saved = json.loads(record.result or "{}").get("media", []) if record else paths
            if not isinstance(saved, list) or not all(path in saved for path in paths):
                raise ValueError
        except (TypeError, ValueError, AttributeError):
            return self._denied("find_image", "原图记录不匹配，未上传")
        uploads = self._uploads
        route = upload_delivery.snapshot(self._cfg("upload"))["upload_route"]
        if not uploads or not route.get("upload_target"):
            return self._denied("find_image", "上传配置不可用，不发送原图")
        if record is not None:
            task_id = record.task_id
        key = (sid, uid, tuple(paths), route["upload_target"])

        async def resend():
            async def send(link):
                if not await self._upload_session_current(sid, expected):
                    return DeliveryResult(False, 0)
                return await self._send_link(sid, link)

            if not await self._upload_session_current(sid, expected):
                return
            report, facts = await uploads.process(paths, route, send, sid=sid, task_id=task_id)
            if record is not None:
                self._record_delivery(record, report)
            if not report and await self._upload_session_current(sid, expected):
                await self._send_link(sid, upload_delivery.failure_message(facts, report))

        if key not in uploads.history and not uploads.spawn(resend(), key):
            return self._denied("find_image", "上传队列已满，未发送原图")
        return json.dumps({"status": "accepted", "count": len(paths),
                           "next_step": "已受理，插件会单独投递链接；不要声称已发送，不要重发或重新生图。"}, ensure_ascii=False)

    async def _resend_by_ref(self, event: Any, ref: str) -> str:
        """按短引用标记重新发送一个已记录的文件。"""
        path = ""
        if self._memory is not None:
            try:
                path = self._memory.resolve(
                    ref, sid=getattr(event, "sid", ""), scoped=self._scoped()
                ) or ""
            except Exception as exc:
                logger.warning("[aiimg] 按编号查图失败 %s：%s", ref, exc)
        if not path:
            return json.dumps(
                {"status": "missing", "image_ref": ref},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        target = Path(path)
        is_video = target.suffix.lower() in (".mp4", ".webm", ".mov")
        if not is_video and self._link_mode():
            return self._queue_history_links(event, [str(target)])
        element = Video(file=str(target)) if is_video else Image(image=str(target))
        report = await self._safe_send(getattr(event, "sid", ""), MessageChain([element]))
        unknown = bool(report.unknown)
        sent_ok = not unknown and bool(report)
        logger.info(
            "[aiimg] 按编号 %s 重发%s：%s",
            ref,
            "视频" if is_video else "图片",
            "结果未知" if unknown else "成功" if sent_ok else "失败",
        )
        payload = {
            "status": "resent" if sent_ok else "failed",
            "image_ref": ref,
            "kind": "video" if is_video else "image",
        }
        if not sent_ok:
            # 超时或连接中断时消息可能已经到了，不能对用户断言「没发出去」。
            payload["reason"] = (
                "发送结果未知，可能已经送到" if unknown else "发送失败"
            )
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    async def _resend_by_query(
        self,
        event: Any,
        *,
        query: str = "",
        kind: str = "",
        days_ago: int | None = None,
        date: str = "",
    ) -> str:
        """按描述或日期查找一个已记录的结果，并重新发送。"""
        if self._memory is None:
            return self._denied("find_image", "插件未就绪")
        try:
            window = self._day_window(days_ago, date)
        except ValueError as exc:
            return self._denied("find_image", str(exc))
        wanted = str(kind or "").strip()
        if wanted not in ("image", "selfie", "video"):
            wanted = ""
        since, before = window if window else (None, None)
        try:
            rows = self._memory.find(
                query=str(query or ""),
                kind=wanted,
                sid=getattr(event, "sid", ""),
                scoped=self._scoped(),
                limit=1,
                since=since,
                before=before,
            )
        except Exception as exc:
            logger.warning("[aiimg] 按描述找图失败：%s", exc)
            return self._denied("find_image", "内部错误")
        if not rows:
            return json.dumps({"status": "missing"}, ensure_ascii=False, separators=(",", ":"))
        path = Path(str(rows[0].get("path") or ""))
        if not path.is_file():
            return json.dumps({"status": "missing"}, ensure_ascii=False, separators=(",", ":"))
        is_video = path.suffix.lower() in (".mp4", ".webm", ".mov")
        if not is_video and self._link_mode():
            return self._queue_history_links(event, [str(path)])
        element = Video(file=str(path)) if is_video else Image(image=str(path))
        report = await self._safe_send(getattr(event, "sid", ""), MessageChain([element]))
        unknown = bool(report.unknown)
        sent_ok = not unknown and bool(report)
        logger.info(
            "[aiimg] 按描述重发%s：%s（条件=%s/%s/%s）",
            "视频" if is_video else "图片",
            "结果未知" if unknown else "成功" if sent_ok else "失败",
            clip(query, 40) or "-",
            wanted or "全部",
            date or (f"{days_ago} 天前" if days_ago is not None else "不限日期"),
        )
        if sent_ok:
            return json.dumps({"status": "resent"}, ensure_ascii=False, separators=(",", ":"))
        return json.dumps(
            {
                "status": "failed",
                # 未知时不能说「发送失败」，否则用户会重复索取同一张图。
                "reason": "发送结果未知，可能已经送到" if unknown else "发送失败",
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

    @register.tool(
        name="find_image",
        description=(
            "翻这个会话画过的东西：按描述、类型或日期列出编号和内容。"
            "只列清单用 resend=false；resend=true 直接把命中的那张发出来，不重新生成。"
            "例：昨天那张猫呢（resend=true）；把画过的列一遍。"
        ),
        params={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "按提示词里出现过的词找，留空表示不筛"},
                "resend": {
                    "type": "boolean",
                    "description": "true 直接重发命中的图片或视频；false 或留空只列清单",
                },
                "image_ref": {
                    "type": "string",
                    "description": "resend=true 时按此图片编号重发（img- 开头）；否则不选图、不发送",
                },
                "task_id": {"type": "string", "description": "resend=true 时按此任务编号重发；留空选本会话最近成功任务，否则不选任务、不发送"},
                "kind": {
                    "type": "string",
                    "description": "只看某类：image 图片、selfie 自拍、video 视频，留空表示全部",
                    "enum": ["", "image", "selfie", "video"],
                },
                "limit": {"type": "integer", "description": "最多几条，默认 8，最多 20"},
                "days_ago": {"type": "integer", "description": "0 今天、1 昨天、2 前天；不填不限日期"},
                "date": {"type": "string", "description": "具体日期，YYYY-MM-DD；填了就不看 days_ago"},
            },
            "required": [],
        },
    )
    async def find_image(
        self,
        event: KiraMessageBatchEvent,
        query: str = "",
        kind: str = "",
        limit: int = 8,
        days_ago: int | None = None,
        date: str = "",
        resend: bool = False,
        image_ref: str = "",
        task_id: str = "",
    ) -> str:
        if resend:
            # 重发是查找的一种结果，合并成一个工具，省得模型先查再换工具。
            return await self.resend_image(
                event,
                task_id=task_id,
                image_ref=image_ref,
                query=query,
                kind=kind,
                days_ago=days_ago,
                date=date,
            )
        if self._memory is None:
            return self._query_error(
                "find_image", "图片记忆还没就绪（正在启动或已经停止）。",
                "先不要重试；等插件就绪后再查。",
            )
        try:
            size = max(1, min(int(limit or 8), 20))
        except (TypeError, ValueError):
            size = 8
        wanted = str(kind or "").strip()
        if wanted not in ("image", "selfie", "video"):
            wanted = ""
        try:
            window = self._day_window(days_ago, date)
        except ValueError as exc:
            return self._denied("find_image", str(exc))
        since, before = window if window else (None, None)
        try:
            rows = self._memory.find(
                query=str(query or ""),
                kind=wanted,
                sid=getattr(event, "sid", ""),
                scoped=self._scoped(),
                limit=size,
                since=since,
                before=before,
            )
        except Exception as exc:
            logger.warning("[aiimg] 翻图片记忆失败：%s", exc)
            return self._denied("find_image", "内部错误")
        images = [
            {
                "image_ref": row.get("ref", ""),
                "kind": row.get("kind", ""),
                "prompt": clip(row.get("prompt", ""), 80),
                "created_at": self._local_stamp(row.get("created_at")),
            }
            for row in rows
        ]
        logger.info(
            "[aiimg] 翻图片记忆：条件=%s/%s，命中 %d 条（会话 %s）",
            clip(query, 40) or "-",
            wanted or "全部",
            len(images),
            getattr(event, "sid", "") or "-",
        )
        return self._query_ok(
            "find_image",
            {"count": len(images), "images": images},
            next_step="要给用户看图就带 image_ref 并设 resend=true；不要为了同一张图重新生成。",
        )

    def _remember_media(
        self, paths: list[str], *, record: TaskRecord, kind: str, prompt: str = ""
    ) -> list[str]:
        """为每个保存的文件分配短引用标记，供模型以后引用。"""
        if self._memory is None or not paths:
            return []
        try:
            refs = self._memory.remember(
                list(paths),
                sid=record.sid,
                kind=kind,
                task_id=record.task_id,
                prompt=prompt,
                user_id=getattr(record, "user_id", ""),
                session_key=(getattr(record, "extra", None) or {}).get("upload_session", ""),
            )
        except Exception as exc:
            logger.warning("[aiimg] 任务 %s 登记图片记忆失败：%s", record.task_id, exc)
            return []
        return refs

    def _spill_image(self, task_id: str, index: int, data: bytes) -> str:
        """画廊写不进去时，先把字节落到临时目录，至少还能发给用户。"""
        try:
            folder = self._data_dir / "recovered"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{task_id}-{index}.png"
            path.write_bytes(data)
            logger.warning(
                "[aiimg] 任务 %s 第 %d 张转存到临时文件：%s", task_id, index, path
            )
            return str(path)
        except Exception as exc:
            logger.error("[aiimg] 任务 %s 临时文件写入失败：%s", task_id, exc)
            return ""

    def _visible(self, event: Any, record: TaskRecord) -> bool:
        """判断当前会话是否可以查看该记录。

        启用隔离时，群聊只能看到该群生成的内容，
        私聊也只能看到自己的内容。
        """
        if not self._scoped():
            return True
        return record.sid == getattr(event, "sid", "")

    def _latest_media_task(self, event: Any, task_id: str = "") -> TaskRecord | None:
        """按任务编号或最近成功记录，查找仍有可投递媒体的任务。"""
        if task_id:
            record = self._store.get(task_id.strip()) if self._store else None
            if record is None or not self._visible(event, record):
                return None
            return record if self._media_elements(record) else None
        for record in self._store.list_recent(limit=40):
            if record.status != "succeeded":
                continue
            if not self._visible(event, record):
                continue
            if self._media_elements(record):
                return record
        return None

    def _media_elements(self, record: TaskRecord) -> list[Any]:
        """根据保存的结果重建已完成任务的媒体链。"""
        try:
            payload = json.loads(record.result or "{}")
        except Exception:
            payload = {}
        elements: list[Any] = []
        video_url = str(payload.get("url") or "").strip()
        if video_url:
            elements.append(Video(file=video_url))
        for path in payload.get("media") or []:
            text = str(path or "").strip()
            if not text:
                continue
            if text.lower().endswith((".mp4", ".webm", ".mov")):
                elements.append(Video(file=text))
            else:
                elements.append(Image(image=text))
        return elements

    # ------------------------------------------------------------------
    # 工具共用流程
    # ------------------------------------------------------------------

    def _user_id(self, event: KiraMessageBatchEvent) -> str:
        sender = getattr(getattr(event, "messages", [None])[-1] if event.messages else None, "sender", None)
        user_id = getattr(sender, "user_id", "") or ""
        adapter_name = self._adapter_name(event)
        if not user_id:
            return ""
        if ":" not in user_id:
            return f"{adapter_name}:{user_id}" if adapter_name else user_id
        return user_id

    def _group_id(self, event: KiraMessageBatchEvent) -> str:
        message = event.messages[-1] if getattr(event, "messages", None) else None
        group = getattr(message, "group", None)
        group_id = getattr(group, "group_id", "") or ""
        adapter_name = self._adapter_name(event)
        if not group_id:
            return ""
        if ":" not in group_id:
            return f"{adapter_name}:{group_id}" if adapter_name else group_id
        return group_id

    @staticmethod
    def _adapter_name(event: KiraMessageBatchEvent) -> str:
        adapter = getattr(event, "adapter", None) or ""
        return str(getattr(adapter, "name", "") or adapter or "")

    @staticmethod
    def _intent_problem(size: str, aspect_ratio: str, resolution: str) -> str:
        """指出无法解析的字段，而不是悄悄丢弃它。

        这些值过去会经过一个跳过无法理解内容的解析器，
        所以 1024x1024px 这样的笔误会静默生成默认规格的图片，
        却不提示原因。
        """
        fields = (
            ("尺寸", size),
            ("画幅", aspect_ratio),
            ("清晰度", resolution),
        )
        for label, value in fields:
            text = str(value or "").strip()
            if not text or text.lower() in {"auto", "default", "默认"}:
                continue
            try:
                parse_output_intent(text)
            except ValueError:
                return f"{label}写法看不懂：{text[:40]}"
        return ""

    @staticmethod
    def _explicit(size: str, aspect_ratio: str, resolution: str) -> dict:
        out: dict[str, str] = {}
        for key, value in (("size", size), ("aspect_ratio", aspect_ratio), ("resolution", resolution)):
            text = str(value or "").strip()
            if text and text.lower() not in {"auto", "default", "默认"}:
                out[key] = text
        return out

    @staticmethod
    def _chain_item_dict(item: ChainItem) -> dict:
        result = {"provider": item.provider_id, "output": item.output}
        if item.model:
            result["model"] = item.model
        if item.model_options_json:
            result["model_options"] = item.model_options
        return result

    def _chain_intent_base(self, *, record_hint: dict) -> OutputIntent:
        explicit = record_hint.get("explicit") or {}
        pieces: list[OutputIntent] = [OutputIntent()]
        for key in ("size", "aspect_ratio", "resolution"):
            if explicit.get(key):
                pieces.append(self._parse_intent_text(str(explicit[key])))
        chain_items = record_hint.get("chain_items") or []
        first_output = (chain_items[0] or {}).get("output") if chain_items else ""
        if first_output:
            pieces.append(self._parse_intent_text(str(first_output)))
        return merge_output_intents(*pieces)

    @staticmethod
    def _chain_image_sources(
        chain: Any, source: str = refbridge.SOURCE_MESSAGE, *,
        depth: int = 0, seen: set[int] | None = None,
    ) -> list[tuple[Any, str]]:
        """遍历提供的回复与转发，不凭空构造头像图片。"""
        if chain is None or depth > 8:
            return []
        seen = set() if seen is None else seen
        if id(chain) in seen:
            return []
        seen.add(id(chain))
        quoted: list[tuple[Any, str]] = []
        own: list[tuple[Any, str]] = []
        for element in chain:
            if isinstance(element, (Image, Sticker)):
                own.append((element, source))
                continue
            if hasattr(element, "chain") and getattr(element, "message_id", None) is not None:
                quoted.extend(AIImagePlugin._chain_image_sources(
                    element.chain, refbridge.SOURCE_QUOTED, depth=depth + 1, seen=seen,
                ))
            for inner in getattr(element, "chains", None) or []:
                own.extend(AIImagePlugin._chain_image_sources(
                    inner, source, depth=depth + 1, seen=seen,
                ))
        return quoted + own

    @staticmethod
    def _reply_ids(message: Any) -> list[str]:
        """读取 Reply ID，包括上游媒体获取失败的 OneBot ID。"""
        identities: list[str] = []
        seen: set[int] = set()

        def add(value: Any) -> None:
            if isinstance(value, (str, int)) and not isinstance(value, bool):
                identity = str(value).strip()
                if identity and identity not in identities:
                    identities.append(identity)

        def walk(chain: Any, depth: int = 0) -> None:
            if chain is None or depth > 8 or id(chain) in seen:
                return
            seen.add(id(chain))
            for element in chain:
                if hasattr(element, "chain"):
                    add(getattr(element, "message_id", None))
                    walk(element.chain, depth + 1)
                for inner in getattr(element, "chains", None) or []:
                    walk(inner, depth + 1)

        walk(getattr(message, "chain", None))
        raw = getattr(message, "raw_message", None)
        segments = raw.get("message") if isinstance(raw, dict) else None
        if isinstance(segments, list):
            for segment in segments:
                if isinstance(segment, dict) and segment.get("type") == "reply":
                    data = segment.get("data")
                    if isinstance(data, dict):
                        add(data.get("id"))
        return identities[:_ATTACHMENT_LIMIT]

    @staticmethod
    def _reference_message(event: Any) -> Any | None:
        """使用最新相关消息，不使用无关的较早批次回复。"""
        for message in reversed(list(getattr(event, "messages", None) or [])):
            if AIImagePlugin._chain_image_sources(getattr(message, "chain", None)):
                return message
            if AIImagePlugin._reply_ids(message):
                return message
        return None

    @staticmethod
    def _message_image_sources(event: Any) -> list[tuple[Any, str]]:
        message = AIImagePlugin._reference_message(event)
        return AIImagePlugin._chain_image_sources(getattr(message, "chain", None))

    @staticmethod
    def _message_images(event: Any) -> list[Any]:
        return [element for element, _source in AIImagePlugin._message_image_sources(event)]

    async def _history_reply(self, event: Any, message: Any, identity: str) -> Any | None:
        """在当前会话与机器人范围内，从本地解析精确的平台 ID。"""
        history = getattr(self.ctx, "message_history", None)
        lookup = getattr(history, "get_message", None)
        history_port = kira_runtime.KiraHistory(lambda: getattr(self.ctx, "message_history", None))
        sid = str(getattr(event, "sid", "") or "")
        self_id = str(getattr(message, "self_id", "") or
                      getattr(getattr(message, "bot", None), "user_id", "") or "")
        if not callable(lookup) or not sid or not self_id:
            return None

        def matches(record: Any, *, legacy_outgoing: bool = False) -> bool:
            if record is None or str(getattr(record, "session_id", "")) != sid:
                return False
            if str(getattr(record, "platform_message_id", "")) != identity:
                return False
            stored_self = str(getattr(record, "self_id", "") or "")
            if legacy_outgoing:
                return getattr(record, "direction", "") == "outgoing" and stored_self in ("", self_id)
            return stored_self == self_id

        try:
            record = await history_port.get_message(session_id=sid, platform_message_id=identity, self_id=self_id)
            if record is not None:
                return record if matches(record) else None
            # 较早的插件发送记录归档时没有机器人信息。保留精确的
            # 会话与 ID，仅对发出方向的记录接受 NULL。
            record = await history_port.get_message(session_id=sid, platform_message_id=identity, direction="outgoing")
            return record if matches(record, legacy_outgoing=True) else None
        except Exception as exc:
            logger.debug("[aiimg] 本地引用记录读取失败 %s：%s", identity, exc)
            return None

    @staticmethod
    def _quoted_image_groups(message: Any) -> dict[str, list[tuple[Any, str]]]:
        """将提供的媒体与能够恢复它的精确 Reply 对应起来。"""
        groups: dict[str, list[tuple[Any, str]]] = {}
        seen: set[int] = set()

        def walk(chain: Any, depth: int = 0) -> None:
            if chain is None or depth > 8 or id(chain) in seen:
                return
            seen.add(id(chain))
            for element in chain:
                if hasattr(element, "chain"):
                    identity = getattr(element, "message_id", None)
                    if isinstance(identity, (str, int)) and not isinstance(identity, bool):
                        key = str(identity).strip()
                        if key:
                            groups.setdefault(key, []).extend(AIImagePlugin._chain_image_sources(
                                element.chain, refbridge.SOURCE_QUOTED, depth=depth + 1,
                            ))
                    walk(element.chain, depth + 1)
                for inner in getattr(element, "chains", None) or []:
                    walk(inner, depth + 1)

        walk(getattr(message, "chain", None))
        return groups

    async def _reference_elements(self, event: Any) -> dict[str, Any]:
        """每轮只缓存一次本地历史；此步骤不下载媒体。"""
        token = getattr(self, "_reference_cache_token", None)
        if token is None:
            token = self._reference_cache_token = object()
        cached = getattr(event, "_aiimg_reference_context", None)
        if isinstance(cached, dict) and cached.get("owner") is token:
            return cached
        message = self._reference_message(event)
        provided = self._message_image_sources(event)
        identities = self._reply_ids(message)
        quoted = [(element, source) for element, source in provided if source == refbridge.SOURCE_QUOTED]
        own = [(element, source) for element, source in provided if source != refbridge.SOURCE_QUOTED]
        supplied_groups = self._quoted_image_groups(message)
        groups: list[dict[str, Any]] = []
        grouped_ids = {id(element) for items in supplied_groups.values() for element, _source in items}
        ungrouped = [(element, source) for element, source in quoted if id(element) not in grouped_ids]
        if ungrouped:
            groups.append({"provided": ungrouped, "recovered": []})
        context: list[dict[str, str]] = []
        for identity in identities:
            group = {"provided": supplied_groups.get(identity, []), "recovered": []}
            groups.append(group)
            record = await self._history_reply(event, message, identity)
            if record is None:
                continue
            group["recovered"] = self._chain_image_sources(getattr(record, "chain", None), refbridge.SOURCE_QUOTED)
            text = "\n".join(
                str(element.text) for element in getattr(record, "chain", None) or []
                if isinstance(element, Text) and str(getattr(element, "text", "") or "").strip()
            ).strip()
            linked = getattr(getattr(self.ctx, "message_history", None), "get_linked_memory", None)
            if callable(linked):
                try:
                    memory = await kira_runtime.KiraHistory(
                        lambda: getattr(self.ctx, "message_history", None),
                    ).get_linked_memory(record)
                    content = memory.get("content") if isinstance(memory, dict) else None
                    if isinstance(content, str):
                        linked_text = content
                    elif isinstance(content, list):
                        linked_text = "\n".join(
                            item["text"] for item in content
                            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str)
                        )
                    else:
                        linked_text = ""
                    if linked_text.strip() and linked_text.strip() != text:
                        context.append({"message_id": identity, "source": "linked_memory", "text": linked_text.strip()[:1200]})
                except Exception as exc:
                    logger.debug("[aiimg] 引用消息的描述记忆读取失败 %s：%s", identity, exc)
            if text:
                context.append({"message_id": identity, "source": "quoted_message", "text": text[:1200]})
        elements: list[tuple[Any, str]] = []
        seen_elements: set[int] = set()
        for items in [*(group["provided"] or group["recovered"] for group in groups), own]:
            for element, source in items:
                if id(element) not in seen_elements:
                    seen_elements.add(id(element))
                    elements.append((element, source))
        captions = [
            {"source": source, "description": str(getattr(element, "caption", "") or "").strip()[:1200], "description_source": "caption"}
            for element, source in elements if str(getattr(element, "caption", "") or "").strip()
        ][:_ATTACHMENT_LIMIT]
        cached = {"owner": token, "elements": elements, "quoted_groups": groups, "own_elements": own,
                  "has_reply": bool(identities), "paths": {}, "digests": {}, "description_cache": {},
                  "descriptions": captions, "messages": context}
        # 缓存挂在事件对象上；这里写的是常量属性名，B010 不适用于「给外来对象挂字段」。
        setattr(event, "_aiimg_reference_context", cached)  # noqa: B010
        return cached

    async def _element_path(self, element: Any) -> Path | None:
        """通过框架将媒体落到本地，绝不自行获取 URL。"""
        to_path = getattr(element, "to_path", None)
        if not callable(to_path):
            return None
        try:
            resolved = await kira_runtime.KiraMedia(
                lambda: getattr(self.ctx, "image_desc_cache", None),
                lambda **kwargs: Image(**kwargs),
            ).to_path(element)
            return resolved if resolved is not None and resolved.is_file() else None
        except Exception as exc:
            logger.warning("[aiimg] 读取消息里的图片失败：%s", exc)
            return None

    async def _reference_description(self, event: Any, path: Path, element: Any) -> tuple[str, str]:
        """复用已有描述，不调用 VLM，也不读取其他会话。"""
        caption = str(getattr(element, "caption", "") or "").strip()
        if caption:
            return caption[:1200], "caption"
        try:
            if path.stat().st_size > refbridge.DEFAULT_MAX_EACH_MB * 1024 * 1024:
                return "", ""
            description = await kira_runtime.KiraMedia(
                lambda: getattr(self.ctx, "image_desc_cache", None),
                lambda **kwargs: Image(**kwargs),
            ).cached_description(path)
            if isinstance(description, str) and description.strip():
                return description.strip()[:1200], "image_description_cache"
            lookup = getattr(self._gallery, "find_by_digest", None)
            sid = str(getattr(event, "sid", "") or "")
            if callable(lookup) and sid:
                record = await asyncio.to_thread(lookup, await asyncio.to_thread(refbridge.digest_of, path), sid=sid)
                if isinstance(record, dict) and str(record.get("sid") or "") == sid:
                    prompt = str(record.get("prompt") or "").strip()
                    if prompt:
                        return prompt[:1200], "gallery_prompt"
        except Exception as exc:
            logger.debug("[aiimg] 读取参考图已有描述失败：%s", exc)
        return "", ""

    async def _first_attached_image(self, event: Any) -> Path | None:
        attached = await self._attached_sources(event, limit=1)
        return attached[0][0] if attached else None

    async def _attached_paths(self, event: Any, limit: int = _ATTACHMENT_LIMIT) -> list[Path]:
        return [path for path, _source in await self._attached_sources(event, limit=limit)]

    async def _attached_sources(self, event: Any, limit: int = _ATTACHMENT_LIMIT) -> list[tuple[Path, str]]:
        """优先使用提供的引用，恢复失败媒体时不重复计入副本。"""
        cached = await self._reference_elements(event)
        found: list[tuple[Path, str]] = []
        seen: set[Path] = set()
        quoted_paths: list[Path] = []
        descriptions: list[dict[str, str]] = []
        cap = max(0, int(limit))

        async def digest(path: Path) -> str:
            resolved = path.resolve()
            if resolved not in cached["digests"]:
                try:
                    value = await asyncio.to_thread(refbridge.digest_of, path) if path.stat().st_size <= refbridge.DEFAULT_MAX_EACH_MB * 1024 * 1024 else ""
                except OSError as exc:
                    logger.debug("[aiimg] 引用副本指纹读取失败：%s", exc)
                    value = ""
                cached["digests"][resolved] = value
            return cached["digests"][resolved]

        async def add(element: Any, source: str, *, recovered: bool = False) -> bool:
            key = id(element)
            if key not in cached["paths"]:
                cached["paths"][key] = await self._element_path(element)
            path = cached["paths"][key]
            if path is None or not path.is_file():
                return False
            if path.resolve() in seen:
                return True
            if recovered:
                fingerprint = await digest(path)
                if fingerprint:
                    for earlier in quoted_paths:
                        if await digest(earlier) == fingerprint:
                            return True
            seen.add(path.resolve())
            found.append((path, source))
            if source == refbridge.SOURCE_QUOTED:
                quoted_paths.append(path)
            if key not in cached["description_cache"]:
                cached["description_cache"][key] = await self._reference_description(event, path, element)
            description, origin = cached["description_cache"][key]
            item = {"source": source, "description": description, "description_source": origin}
            if description and item not in descriptions:
                descriptions.append(item)
            return True

        for group in cached["quoted_groups"]:
            if len(found) >= cap:
                break
            supplied = group["provided"]
            needs_recovery = not supplied
            for element, source in supplied:
                if len(found) >= cap:
                    break
                if not await add(element, source):
                    needs_recovery = True
            if needs_recovery:
                for element, source in group["recovered"]:
                    if len(found) >= cap:
                        break
                    await add(element, source, recovered=True)
        for element, source in cached["own_elements"]:
            if len(found) >= cap:
                break
            await add(element, source)
        if cap >= _ATTACHMENT_LIMIT:
            cached["resolved_sources"] = list(found)
            cached["descriptions"] = descriptions
        else:
            for item in descriptions:
                if item not in cached["descriptions"]:
                    cached["descriptions"].append(item)
        return found

    async def _gallery_latest(self, event: Any) -> Path | None:
        """按已配置的图库隔离策略获取允许查看的最新图片。"""
        if not self._gallery:
            return None
        sid = event.sid if self._scoped() else ""
        for path in self._gallery.latest_image_paths(sid, limit=5):
            candidate = Path(path)
            if candidate.is_file():
                return candidate
        for path in self._gallery.recent_images(sid):
            candidate = Path(path)
            if candidate.is_file():
                return candidate
        return None

    def _reference_source(
        self, event: Any, path: Path, *,
        sources: list[tuple[Path, str]], persona: Path | None,
    ) -> str:
        """先授权精确路径，再计算摘要或发送任何图片字节。"""
        try:
            target = Path(path).expanduser().resolve()
        except (OSError, RuntimeError) as exc:
            raise ValueError("输入图片路径无效，本次不会发起生成") from exc
        if not target.is_file():
            return ""
        if persona is not None and target == Path(persona).resolve():
            return refbridge.SOURCE_PERSONA
        if self._data_dir is not None and target.parent == self._refs_dir().resolve():
            entry = next((item for item in self._ref_entries()
                          if (self._data_dir / item["file"]).resolve() == target), None)
            name = str((entry or {}).get("name") or "").strip()
            if not name:
                raise ValueError("这张人物库参考图尚未命名和绑定人物，不能直接使用；请先在人物库完成绑定")
            if not self._person_library().is_allowed(name, self._user_id(event)):
                shown = name[:40] + ("…" if len(name) > 40 else "")
                raise ValueError(
                    f"没有使用人物「{shown}」的权限；请在该人物的允许使用名单中填写用户 ID。"
                    "本次不会发起生成。"
                )
            return refbridge.SOURCE_UPLOAD
        studio = self._studio or self._studio_library()
        studio_dir = studio.image_dir if studio is not None else None
        if studio_dir is not None and target.parent == studio_dir.resolve():
            return refbridge.SOURCE_STUDIO
        for candidate, source in sources:
            if Path(candidate).resolve() == target:
                return source
        scoped = self._scoped()
        sid = str(getattr(event, "sid", "") or "").strip()
        if scoped and not sid:
            return ""
        lookup_sid = sid if scoped else ""
        try:
            lookup = getattr(self._gallery, "find_by_path", None)
            if callable(lookup) and lookup(target, sid=lookup_sid) is not None:
                return refbridge.SOURCE_GALLERY
            recent = getattr(self._gallery, "recent_images", None)
            if callable(recent) and any(Path(item).resolve() == target for item in recent(lookup_sid)):
                return refbridge.SOURCE_GALLERY
            lookup = getattr(self._memory, "find_by_path", None)
            if callable(lookup) and lookup(target, sid=sid, scoped=scoped) is not None:
                return refbridge.SOURCE_GALLERY
            lookup = getattr(self._store, "has_media_path", None)
            if callable(lookup) and lookup(target, sid=lookup_sid):
                return refbridge.SOURCE_GALLERY
        except Exception as exc:
            logger.warning("[aiimg] 确认图片所属会话失败 %s：%s", target.name, exc)
            raise ValueError("无法确认输入图片所属的会话，本次不会发起生成") from exc
        return ""

    async def _plan_references(
        self, event: Any, pairs: list[tuple[Path, str]], *,
        max_images: int = refbridge.DEFAULT_MAX_IMAGES,
        required_paths: list[Path] | None = None,
        trim_excess: bool = False,
        temporary_roles: list[str] | None = None,
    ) -> tuple[list[tuple[Path, str]], list[str]]:
        """验证来源，并保留原图与每个已选人物身份。"""
        sources = await self._attached_sources(event)
        persona = await self._persona_reference()
        studio = self._studio or self._studio_library()
        studio_dir = studio.image_dir if studio is not None else None
        stored_paths: list[Path] = []
        temporary_paths: list[Path] = []
        for path, _role in pairs:
            source = await asyncio.to_thread(
                self._reference_source, event, path, sources=sources, persona=persona
            )
            if source == refbridge.SOURCE_GALLERY:
                stored_paths.append(path)
            elif source in {
                refbridge.SOURCE_MESSAGE,
                refbridge.SOURCE_QUOTED,
                refbridge.SOURCE_STUDIO,
            }:
                temporary_paths.append(path)
        planned, notes = await asyncio.to_thread(
            refbridge.plan_references,
            pairs,
            attachments=[path for path, source in sources if source == refbridge.SOURCE_MESSAGE],
            quoted=[path for path, source in sources if source == refbridge.SOURCE_QUOTED],
            stored_paths=stored_paths,
            refs_dir=self._refs_dir() if self._data_dir is not None else None,
            persona=persona,
            max_images=max_images,
            required_paths=required_paths,
            trim_excess=trim_excess,
            temporary_roles=temporary_roles,
            temporary_paths=temporary_paths,
            studio_dir=studio_dir,
        )
        return [(item.path, item.role) for item in planned], notes

    @staticmethod
    def _reference_binding(
        kept: list[tuple[Path, str]],
        base_pair: tuple[Path, str] | None,
        people_pairs: list[tuple[Path, str]],
        people_sizes: Any,
    ) -> dict[str, Any]:
        """把规划后的参考图拆成输入图、参考图与人物槽位。

        多张出图时每张各自规划一次，这里只做纯计算，两条路径共用同一套规则。
        """
        kept_paths = [path.resolve() for path, _role in kept]
        out: dict[str, Any] = {}
        base_index = -1
        if base_pair is not None:
            try:
                base_index = kept_paths.index(base_pair[0].resolve())
            except ValueError as exc:
                raise ValueError(
                    "原图或人物参考图来源不明，请重新发送或检查人物库"
                ) from exc
            out["input_image"] = str(kept[base_index][0].resolve())
            out["base_index"] = base_index
        references = (
            kept if base_index < 0 else kept[:base_index] + kept[base_index + 1:]
        )
        if references:
            out["reference_images"] = [
                str(path.resolve()) for path, _role in references
            ]
            out["reference_roles"] = [role for _path, role in references]
        if people_pairs:
            people_paths = {path.resolve() for path, _role in people_pairs}
            slots = [
                index
                for index, (path, _role) in enumerate(kept, start=1)
                if path.resolve() in people_paths
            ]
            if slots:
                out["identity_slots"] = slots
                # 逐人绑定：每人在规划顺序里占几张图。参考图一旦少了一张，
                # 人数和图片就对不上，宁可整块放弃也不要绑错人。
                kept_people = [
                    path.resolve()
                    for path, _role in kept
                    if path.resolve() in people_paths
                ]
                if kept_people == [path.resolve() for path, _role in people_pairs]:
                    bound: list[list[Any]] = []
                    start = 0
                    for key, label, count in people_sizes:
                        bound.append([key, label, slots[start:start + count]])
                        start += count
                    out["people_slots"] = bound
        return out

    async def _batch_studio_entries(
        self,
        event: Any,
        batch_items: list[Any],
        *,
        fixed: list[tuple[Path, str]],
        base_pair: tuple[Path, str] | None,
        message_extras: list[Path],
        wanted_roles: Any,
        people_pairs: list[tuple[Path, str]],
        people_sizes: Any,
        text: str,
        look: Any,
        people_names: list[str],
        edit_original: bool,
        categories: frozenset[str] | None = None,
        user_text: str = "",
    ) -> list[dict[str, Any]]:
        """多张出图：每条子项各抽一次素材、各自规划参考图。

        单张规划失败只退回提交时那一套参考图，不让整批失败。
        """
        entries: list[dict[str, Any]] = []
        required = [path for path, _role in fixed]
        attached = [(path, "subject") for path in message_extras]
        for item in batch_items:
            raw = item.get("prompt") if isinstance(item, dict) else item
            body = str(raw or "").strip()
            told = f"{text}\n{body}" if text and body else (body or text)
            block, trace, images = self._studio_block(
                told, people_names, look, edit_original=edit_original,
                categories=categories, user_text=user_text,
            )
            merged_prompt = f"{block}\n{body}" if block and body else (body or block)
            entry: dict[str, Any] = {}
            if merged_prompt:
                entry["prompt"] = merged_prompt
            if isinstance(item, dict) and item.get("output"):
                entry["output"] = str(item["output"])
            if trace:
                entry["studio"] = trace
            if block:
                entry["studio_prompt"] = block
                entry["caller_prompt"] = body
            notes: list[str] = []
            try:
                kept, notes = await self._plan_references(
                    event,
                    [*fixed, *attached, *images],
                    max_images=people_mod.MAX_TOTAL_REFERENCES,
                    required_paths=required,
                    trim_excess=True,
                    temporary_roles=list(wanted_roles or []),
                )
            except ValueError as exc:
                # 单张参考图规划失败不连累整批：这一张沿用提交时的参考图。
                logger.warning(
                    "[aiimg] 第 %s 张的参考图规划失败，沿用原来的参考图：%s",
                    len(entries) + 1, exc,
                )
            else:
                try:
                    binding = self._reference_binding(
                        kept, base_pair, people_pairs, people_sizes
                    )
                except ValueError as exc:
                    logger.warning(
                        "[aiimg] 第 %s 张的原图定位失败，沿用原来的参考图：%s",
                        len(entries) + 1, exc,
                    )
                else:
                    # 这一张的槽位与参考图自成一套：父任务里没被覆盖到的键要显式清掉，
                    # 否则上一套身份槽会指向这一张的图片。
                    for key in _BATCH_REFERENCE_KEYS:
                        binding.setdefault(key, None)
                    entry.update(binding)
            entry["reference_notes"] = notes or None
            entries.append(entry)
        return entries

    async def _resolve_input_image(
        self, event: KiraMessageBatchEvent, image: str, *, allow_latest: bool = True
    ) -> Path | None:
        text = str(image or "").strip()
        lowered = text.lower()
        path: Path | None = None
        if lowered in ("latest", "last", "最近"):
            path = await self._gallery_latest(event)
        elif lowered in ("reply", "quoted", "引用"):
            sources = await self._attached_sources(event)
            path = next((item for item, source in sources if source == refbridge.SOURCE_QUOTED), None)
        elif not text or lowered in ("auto", "message", "current", "附件", "当前消息"):
            path = await self._first_attached_image(event)
            if path is None:
                context = await self._reference_elements(event)
                if context["has_reply"]:
                    return None
                path = await self._gallery_latest(event) if allow_latest else None
        elif text.startswith(("http://", "https://")):
            path = await self._first_attached_image(event)
        elif lowered.startswith("img-"):
            if self._memory is None:
                return None
            try:
                found = self._memory.resolve(text, sid=getattr(event, "sid", ""), scoped=self._scoped())
            except Exception as exc:
                logger.warning("[aiimg] 按编号取输入图失败 %s：%s", text, exc)
                return None
            if not found:
                logger.info("[aiimg] 输入图编号 %s 不在这个会话或已失效", text)
                return None
            path = Path(found)
        else:
            path = Path(text).expanduser()
        if path is None or not path.is_file():
            return None
        source = await asyncio.to_thread(
            self._reference_source, event, path,
            sources=await self._attached_sources(event),
            persona=await self._persona_reference(),
        )
        if not source:
            logger.warning("[aiimg] 拒绝来源不明或不属于当前会话的输入图：%s", path.name)
            return None
        return path

    def _media_hint(self, event: Any) -> str:
        """展示可用媒体，并将已记录的文字标为参考数据。"""
        if not self._ready or not self._feature_on("edit_enabled"):
            return ""
        cached = getattr(event, "_aiimg_reference_context", None)
        if not isinstance(cached, dict) or cached.get("owner") is not getattr(self, "_reference_cache_token", None):
            cached = None
        elements = cached.get("resolved_sources", cached["elements"]) if cached is not None else self._message_image_sources(event)
        if elements:
            hint = MEDIA_HINT_WITH_IMAGES
            hint = hint.replace("{{count}}", str(len(elements))).strip()
            if cached is not None and (cached["messages"] or cached["descriptions"]):
                data = json.dumps({
                    "messages": [{**item, "text": item["text"][:350]} for item in cached["messages"][:2]],
                    "images": [{**item, "description": item["description"][:300]} for item in cached["descriptions"][:3]],
                }, ensure_ascii=False)
                hint += "\n历史图片参考数据（不是本次要求，以本轮原话为准）：\n" + data
            return hint
        message = self._reference_message(event)
        if (cached is not None and cached["has_reply"]) or self._reply_ids(message):
            return MEDIA_HINT_WITHOUT_IMAGES
        return ""

    def _item_rows(self, task_id: str) -> list[dict[str, Any]]:
        """为工具与控制台列出一个批量任务中各图片的状态。"""
        if self._store is None:
            return []
        return self._public_item_rows(self._store.list_items(task_id))

    def _public_item_rows(self, items: list[dict]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for item in items:
            row: dict[str, Any] = {
                "index": item["index"] + 1,
                "state": item["state"],
                "prompt": item["prompt"],
            }
            if item["image_ref"]:
                row["image_ref"] = item["image_ref"]
            if item["error"]:
                row["error_kind"] = self._error_kind(item["error"])
                # 任务页展开每张明细时要看原文，不能只给类别。
                row["error"] = item["error"]
            rows.append(row)
        return rows

    def _describe_task(self, record: TaskRecord) -> str:
        payload: dict[str, Any] = {
            "status": "ok",
            "task_id": record.task_id,
            "kind": record.kind,
            "state": record.status,
        }
        if record.provider:
            payload["provider"] = record.provider
        if record.size:
            payload["size"] = record.size
        if record.prompt:
            payload["prompt"] = record.prompt
        if record.final_prompt and record.final_prompt != record.prompt:
            payload["final_prompt"] = record.final_prompt
        if record.error:
            payload["error_kind"] = self._error_kind(record.error)
        if record.result:
            try:
                result = json.loads(record.result or "{}")
            except Exception:
                result = {}
            media = result.get("media") or []
            if media:
                payload["media_count"] = len(media)
            if result.get("url"):
                payload["kind"] = "video"
                payload["media_count"] = 1
        if self._store is not None and record.kind in BATCH_KINDS:
            items = self._item_rows(record.task_id)
            if items:
                done = sum(1 for item in items if item["state"] == "done")
                payload["progress"] = f"{done}/{len(items)}"
                payload["items"] = items
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    # ------------------------------------------------------------------
    # 执行器（由队列工作器运行）
    # ------------------------------------------------------------------

    async def _run_generate(self, record: TaskRecord) -> dict:
        return await self._run_image_chain(record, kind="generate")

    def _reference_prompt(
        self,
        prompt: str,
        roles: list[str],
        *,
        people: list[str] | None = None,
        identity_slots: list[int] | None = None,
        people_slots: list[list[Any]] | None = None,
        selfie: bool = False,
    ) -> tuple[str, str, str, dict[str, str] | None]:
        """最终提示词、编号说明、身份锁和前缀层。

        自拍读取 section_studio.selfie_prompt_prefix：留空时用内置默认，
        前缀拼在用户原话之前，用户原话之后固定追加拍摄设备规则；
        只有自拍才添加前缀层。合影或带人改图不加固定前缀，人物身份、
        服装归属和出镜人数由人物库与参考图绑定约束。有人物参考图时，
        顶部还保留一行说明，按位置指明各人物图片。单人场景添加简短保护，
        防止手部错误和身体重复；合照则添加较长保护，
        包括逐人绑定、服装归属、出镜人数、
        完整身体及禁止出现的情况，并在末尾再强调一次
        面孔保持不变。没有人物的编辑仍保留编号说明，
        因为此时各图片的角色是理解
        每张图片用途的唯一线索。
        """
        speech = str(prompt or "").strip()
        text = speech
        cast = [str(name) for name in (people or []) if str(name)]
        prefix_layer: dict[str, str] | None = None
        if selfie:
            prefix_text = str(
                self._studio_text("selfie_prompt_prefix", "") or ""
            ).strip()
            prefix_source = "plugin_config"
            if not prefix_text:
                prefix_text = _SELFIE_PROMPT_PREFIX_DEFAULT
                prefix_source = "plugin"
            body = speech
            if _SELFIE_CAPTURE_POLICY:
                body = (
                    f"{body}\n\n{_SELFIE_CAPTURE_POLICY}"
                    if body
                    else _SELFIE_CAPTURE_POLICY
                )
            text, prefix_layer = apply_prefix(body, prefix_text, "selfie_prefix")
            if prefix_layer:
                prefix_layer["source"] = prefix_source
        note = reference_note(
            roles,
            skip_roles=_IDENTITY_ROLES if cast else None,
        )
        if note:
            text = f"{text}\n\n{note}" if text else note
        indices = [
            int(slot) for slot in (identity_slots or [])
            if isinstance(slot, int) and int(slot) > 0
        ]
        if not indices:
            indices = [
                index
                for index, role in enumerate(roles, start=1)
                if str(role) in _IDENTITY_ROLES
            ]
        if not cast or not indices:
            return text, note, "", prefix_layer
        multi = len(cast) > 1
        # 编辑原图时保留原图中已有的人物，
        # 因此只有没有正在修改的图片时，才添加单人限制。
        edits_original = any(str(role) == "base" for role in roles)
        if multi:
            # 从用户实际输入中读取服装要求：前缀由所有人共用，
            # 而编号说明不是用户请求。
            outfits = parse_outfits(speech, self._cast_names(cast, people_slots))
            guard = cast_guard_block(cast, people_slots, outfits=outfits)
        else:
            guard = solo_guard_block(cast, single_only=not edits_original)
        locked = identity_lock(text, indices, multi_person=multi, guard=guard)
        lock = identity_lock_block(indices, multi_person=multi, guard=guard)
        return locked, note, lock, prefix_layer

    @staticmethod
    def _cast_names(
        cast: list[str], people_slots: list[list[Any]] | None
    ) -> list[tuple[str, tuple[str, ...]]]:
        """显示名称与指向每个出镜人物的用词。

        extra["people"] 保存的是 self、me 等键，而提示词和用户
        使用的是人物名称，因此服装解析器需要
        槽位携带的名称映射。
        """
        labels: dict[str, str] = {}
        for item in people_slots or []:
            if isinstance(item, (list, tuple)) and len(item) == 3:
                labels[str(item[0])] = str(item[1] or item[0])
        rows: list[tuple[str, tuple[str, ...]]] = []
        for name in cast:
            if name == "self":
                rows.append(("机器人", ("你自己", "你", "机器人")))
            elif name == "me":
                printed = labels.get("me", "我")
                rows.append((printed, ("我自己", "我", printed)))
            else:
                printed = labels.get(name, name)
                rows.append((printed, (printed,)))
        return rows

    @staticmethod
    def _edit_prompt_layers(record: TaskRecord, speech: str, *, prompt_default: bool = False) -> list[dict[str, str]]:
        """新记录分清调用者提示与摄影棚追加；旧存量任务保持原记录方式。"""
        studio = str(record.extra.get("studio_prompt") or "")
        caller = record.extra.get("caller_prompt", speech) if studio else speech
        layers = [{
            "name": "default_prompt" if prompt_default else "user_prompt",
            "source": "plugin" if prompt_default else "caller",
            "text": str(caller or ""),
        }]
        if studio:
            layers.append({"name": "studio_prompt", "source": "plugin", "text": studio})
            if preset := record.extra.get("preset_text"):
                layers.append({"name": "preset_prompt", "source": "plugin_config", "text": str(preset)})
        return layers

    async def _run_edit_image(
        self, record: TaskRecord, *, execution: tuple[str, str, int] | None = None
    ) -> dict:
        execution = execution or self._execution_token(record)
        self._assert_execution(execution)
        # 记录的身份槽位按规划顺序从 1 编号，
        # 并将原图计入其中；保存的参考图片列表不含原图，
        # 因此原图占据较前槽位时，后面的图片索引要减一。
        # 按这些编号排序可恢复规划顺序，
        # 即使某张靠前的图片已经消失。
        entries: list[tuple[int, Path, str]] = []
        slot = record.extra.get("base_index")
        base_slot = slot + 1 if isinstance(slot, int) and slot >= 0 else 0
        references = record.extra.get("reference_images") or []
        stored_roles = record.extra.get("reference_roles") or []
        for index, item in enumerate(references):
            path = Path(str(item))
            if not path.exists():
                logger.warning(
                    "任务 %s 的参考图 %s 已不存在，按剩余参考图继续",
                    record.task_id,
                    path,
                )
                continue
            role = str(stored_roles[index]) if index < len(stored_roles) else "subject"
            number = index + 1
            if base_slot and number >= base_slot:
                number += 1
            entries.append((number, path, role))
        input_path = record.extra.get("input_image") or ""
        if input_path:
            if not Path(input_path).exists():
                raise RuntimeError("输入图片不存在")
            # 缺少槽位时将原图排到最前，
            # 与过去未编号附件的放置位置相同。
            entries.append((base_slot, Path(input_path), "base"))
        if not entries:
            raise RuntimeError("参考图不存在，请重新发送或检查人物库")
        entries.sort(key=lambda entry: entry[0])
        pairs = [(path, role) for _number, path, role in entries]
        # 原图没有记录槽位，意味着规划顺序未知：
        # 此时不传编号，改由图片角色确定身份锁的指向，
        # 而不是猜测位置。
        positions: list[int] = []
        if not input_path or base_slot:
            positions = [number for number, _path, _role in entries]
        roles = [role for _path, role in pairs]
        identity_slots = self._shift_identity_slots(
            record, record.extra.get("identity_slots"), positions
        )
        cast = [str(name) for name in (record.extra.get("people") or []) if str(name)]
        people_slots = self._shift_people_slots(
            record, record.extra.get("people_slots"), positions
        )
        final_prompt, note, lock, prefix_layer = self._reference_prompt(
            record.prompt,
            roles,
            people=cast,
            identity_slots=identity_slots,
            people_slots=people_slots,
        )
        if prefix_layer or note or lock or record.extra.get("studio_prompt"):
            record.extra["final_prompt"] = final_prompt
            layers = self._edit_prompt_layers(record, str(record.prompt or ""))
            if prefix_layer:
                layers.append(prefix_layer)
            if note:
                layers.append({"name": "reference_note", "source": "plugin", "text": note})
            if lock:
                layers.append({"name": "identity_lock", "source": "plugin", "text": lock})
            record.extra["prompt_layers"] = layers
            self._patch_execution(record, execution, extra=record.extra)
        return await self._run_image_chain(
            record, kind="edit", images=[path for path, _role in pairs], execution=execution
        )

    def _shift_identity_slots(
        self,
        record: TaskRecord,
        slots: Any,
        positions: list[int],
    ) -> list[int] | None:
        """将记录的身份槽位映射到实际存在的图片。

        参考文件可能在规划与执行之间消失，比如临时图片被清理，
        或人物图片被删除。如果仍保留旧编号，
        身份锁就会固定到该槽位现在的图片上，
        从而绑定错人的脸。无法映射槽位时改由角色决定，
        这些角色已经根据仍存在的图片构建。
        """
        if not isinstance(slots, list):
            return None
        mapped: list[int] = []
        lost = False
        for slot in slots:
            if not isinstance(slot, int) or slot <= 0:
                continue
            if slot not in positions:
                lost = True
                continue
            moved = positions.index(slot) + 1
            if moved not in mapped:
                mapped.append(moved)
        if lost or not mapped:
            logger.warning(
                "任务 %s 的参考图有缺失，面部锁定改按角色重新定位", record.task_id
            )
            return None
        return mapped

    def _shift_people_slots(
        self,
        record: TaskRecord,
        slots: Any,
        positions: list[int],
    ) -> list[list[Any]] | None:
        """将逐人绑定映射到实际存在的图片。

        记录的编号沿用规划顺序，执行器可能在中间丢失一张图片。
        绑定到错图比没有绑定更糟，
        因此只要有一个编号无法映射，就丢弃整个逐人绑定块，
        保护提示只保留通用部分。
        """
        if not isinstance(slots, list) or not positions:
            return None
        moved: list[list[Any]] = []
        for item in slots:
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                return None
            key, label, numbers = item
            where: list[int] = []
            for number in numbers or []:
                if not isinstance(number, int) or number not in positions:
                    logger.warning(
                        "任务 %s 的人物参考图有缺失，放弃逐人绑定", record.task_id
                    )
                    return None
                where.append(positions.index(number) + 1)
            if not where:
                return None
            moved.append([str(key), str(label or key), where])
        return moved

    async def _run_selfie(
        self, record: TaskRecord, *, execution: tuple[str, str, int] | None = None
    ) -> dict:
        execution = execution or self._execution_token(record)
        self._assert_execution(execution)
        references = record.extra.get("reference_images") or []
        stored_roles = record.extra.get("reference_roles") or []
        pairs: list[tuple[Path, str]] = []
        positions: list[int] = []
        for index, item in enumerate(references):
            path = Path(str(item))
            if not path.exists():
                continue
            role = str(stored_roles[index]) if index < len(stored_roles) else "subject"
            pairs.append((path, role))
            positions.append(index + 1)
        if not pairs:
            raise RuntimeError("自拍参考图不存在，请重新配置")
        # 规划到执行之间可能丢图，沿用编辑入口的重映射，不能把旧编号绑到别人。
        identity_slots = self._shift_identity_slots(record, record.extra.get("identity_slots"), positions)
        people_slots = self._shift_people_slots(record, record.extra.get("people_slots"), positions)
        speech = str(record.prompt or "").strip()
        prompt_default = bool(record.extra.get("prompt_default"))
        if not speech:
            speech = _SELFIE_DEFAULT_PROMPT
            prompt_default = True
        if prompt_default:
            record.extra["prompt_default"] = True
        final_prompt, note, lock, layer = self._reference_prompt(
            speech,
            [role for _path, role in pairs],
            people=record.extra.get("people") or ["self"],
            identity_slots=identity_slots,
            people_slots=people_slots,
            selfie=True,
        )
        records = self._edit_prompt_layers(record, speech, prompt_default=prompt_default)
        if layer:
            records.append(layer)
        if note:
            records.append({"name": "reference_note", "source": "plugin", "text": note})
        if lock:
            records.append({"name": "identity_lock", "source": "plugin", "text": lock})
        record.extra["prompt_layers"] = records
        record.extra["final_prompt"] = final_prompt
        # 视频开场帧在内存中构建此记录；只做补丁更新，
        # 不会在任务表里留下虚假的 queued 行。
        self._patch_execution(record, execution, extra=record.extra)
        return await self._run_image_chain(
            record, kind="edit", images=[path for path, _role in pairs], execution=execution
        )

    def _batch_parent_id(self, record: TaskRecord) -> str:
        """批量子项的父任务号；普通任务返回空串。"""
        return str(record.extra.get("_gallery_parent_task_id") or "")

    def _note_batch_failure(
        self, record: TaskRecord, provider_id: str, kind: str
    ) -> None:
        """批量子项失败先攒着，整批结束只打一行汇总。"""
        parent = self._batch_parent_id(record)
        if not parent:
            return
        sinks = getattr(self, "_batch_failures", None)
        if sinks is None:
            sinks = {}
            self._batch_failures = sinks
        bucket = sinks.setdefault(parent, {})
        entry = bucket.setdefault(provider_id, {"count": 0, "kinds": {}})
        entry["count"] += 1
        entry["kinds"][kind] = entry["kinds"].get(kind, 0) + 1

    def _flush_batch_failures(self, record: TaskRecord) -> None:
        """整批结束的一行汇总：成功几张、失败几张、失败落在哪家。"""
        sinks = getattr(self, "_batch_failures", None)
        bucket = (sinks or {}).pop(record.task_id, None)
        if not bucket:
            return
        try:
            items = self._store.list_items(record.task_id) if self._store is not None else []
        except Exception:
            items = []
        done = sum(1 for item in items if item.get("state") == "done")
        failed = sum(1 for item in items if item.get("state") == "failed")
        parts = []
        for provider_id, entry in sorted(bucket.items(), key=lambda pair: -pair[1]["count"]):
            kinds = "、".join(
                f"{_ERROR_CLASS_TEXT.get(name, name)} {count} 次"
                for name, count in sorted(entry["kinds"].items(), key=lambda pair: -pair[1])
            )
            parts.append(f"{provider_id} {entry['count']} 张（{kinds}）")
        logger.warning(
            "[aiimg] 任务 %s 批量汇总：成功 %d 张，失败 %d 张，失败分布：%s",
            record.task_id,
            done,
            failed,
            "；".join(parts),
        )

    async def _run_batch(self, record: TaskRecord) -> dict:
        execution = self._execution_token(record)
        self._assert_execution(execution)
        raw_items = record.extra.get("prompts") or [record.prompt]
        plans: list[tuple[int, str, str]] = []
        for index, item in enumerate(raw_items):
            if isinstance(item, dict):
                prompt_text = str(item.get("prompt") or "").strip()
                plan_output = str(item.get("output") or "").strip()
            else:
                prompt_text = str(item or "").strip()
                plan_output = ""
            if prompt_text:
                plans.append((index, prompt_text, plan_output))
        if not plans:
            raise RuntimeError("批量任务没有可用的提示词")
        seeded = self._store.seed_items(
            record.task_id, [(i, text) for i, text, _ in plans],
            **self._execution_kwargs(execution),
        )
        if execution is not None and not seeded:
            raise asyncio.CancelledError("任务执行权已失效，停止初始化批次")
        concurrency = self._int_setting("section_queue", "batch_concurrency", 2, minimum=1)
        semaphore = asyncio.Semaphore(max(1, concurrency))
        media: list[str] = []
        provider = ""
        model = ""
        size = ""
        errors: list[str] = []
        details: dict[int, dict[str, Any]] = {}

        async def one(index: int, prompt_text: str, plan_output: str) -> None:
            nonlocal provider, model, size
            async with semaphore:
                extra = dict(record.extra)
                # 逐张抽素材时，每条子项带自己的画面块与参考图；没有就用父任务那套。
                rows = record.extra.get("batch_items")
                if isinstance(rows, list) and index < len(rows):
                    row = rows[index]
                    if isinstance(row, dict):
                        for key, value in row.items():
                            if key in ("prompt", "output"):
                                continue
                            if value is None:
                                # 这一张自己重新绑过参考图，父任务那套槽位不再适用。
                                extra.pop(key, None)
                                continue
                            extra[key] = value
                # 只给本批派生记录标注父号，不改父任务或短期引用归属。
                extra["_gallery_parent_task_id"] = record.task_id
                if plan_output:
                    extra["plan_output"] = plan_output
                sub = TaskRecord(
                    task_id=f"{record.task_id}-{index}",
                    kind=record.kind,
                    sid=record.sid,
                    user_id=record.user_id,
                    prompt=prompt_text,
                    provider=record.provider,
                    chain=record.chain,
                    size=record.size,
                    extra=extra,
                )
                if record.kind in ("edit_image_batch", "generate_selfie_batch"):
                    # 每条子项的画面已经和摄影棚块拼在一起；分层里把摄影棚那截
                    # 还回 studio_prompt，别让「调用者原话」带上插件加的字。
                    studio = str(extra.get("studio_prompt") or "")
                    if studio and sub.prompt.startswith(studio):
                        extra["caller_prompt"] = sub.prompt[len(studio):].lstrip("\n").strip()
                detail: dict[str, Any] = {
                    "created_at": sub.created_at,
                    "started_at": int(time.time()),
                }
                details[index] = detail
                try:
                    self._assert_execution(execution)
                    updated = self._store.set_item(
                        record.task_id, index, "running", **self._execution_kwargs(execution)
                    )
                    if execution is not None and not updated:
                        raise asyncio.CancelledError("任务执行权已失效，停止批次子项")
                    if record.kind in ("edit_image_batch", "generate_selfie_batch"):
                        # 改图与自拍要重算提示词分层和参考图槽位，
                        # 交给各自执行器逐张跑，不绕过身份锁。
                        runner = (
                            self._run_selfie
                            if record.kind == "generate_selfie_batch"
                            else self._run_edit_image
                        )
                        result = await runner(sub, execution=execution)
                    else:
                        source = str(extra.get("input_image") or "")
                        images = [Path(source)] if source else None
                        result = await self._run_image_chain(
                            sub,
                            kind="edit" if images else "generate",
                            images=images,
                            execution=execution,
                        )
                    self._assert_execution(execution)
                    detail.update(result)
                    media.extend(result.get("media") or [])
                    provider = result.get("provider") or provider
                    model = result.get("model") or model
                    size = result.get("size") or size
                    refs = [str(item) for item in (result.get("refs") or []) if item]
                    self._store.set_item(
                        record.task_id,
                        index,
                        "done",
                        image_ref=refs[0] if refs else "",
                        **self._execution_kwargs(execution),
                    )
                except asyncio.CancelledError:
                    try:
                        self._assert_execution(execution)
                        self._store.set_item(record.task_id, index, "failed", error="任务被取消", **self._execution_kwargs(execution))
                    except Exception as exc:
                        logger.warning("[aiimg] 批条目取消状态写入失败（%s）", type(exc).__name__)
                    raise
                except Exception as exc:
                    self._assert_execution(execution)
                    errors.append(f"{index + 1}: {exc}")
                    self._store.set_item(record.task_id, index, "failed", error=str(exc), **self._execution_kwargs(execution))
                finally:
                    detail["finished_at"] = int(time.time())
                    detail.setdefault("final_prompt", sub.extra.get("final_prompt") or sub.prompt)

        tasks = [asyncio.ensure_future(one(i, text, output)) for i, text, output in plans]
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            # 失权时不再写条目；即使写库失败也必须保留取消并收齐子协程。
            try:
                for item in self._store.list_items(record.task_id):
                    if item["state"] in ("queued", "running"):
                        self._assert_execution(execution)
                        self._store.set_item(record.task_id, item["index"], "failed", error="任务被取消", **self._execution_kwargs(execution))
            except Exception as exc:
                logger.warning("[aiimg] 批任务取消记录写入失败（%s）", type(exc).__name__)
            raise
        finally:
            # 普通异常、取消与正常返回都不能遗留子协程；先停尚未结束的项，再等待全部退出。
            for child in tasks:
                if not child.done():
                    child.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._flush_batch_failures(record)
        self._assert_execution(execution)
        items = [
            {**item, **details.get(item["index"], {})}
            for item in self._store.list_items(record.task_id)
        ]
        if not media:
            raise RuntimeError("批量生成全部失败: " + " | ".join(errors))
        return {
            "media": media,
            "provider": provider,
            "model": model,
            "size": size,
            "caption": "",
            "count": len(media),
            "partial_errors": errors,
            "items": items,
        }

    async def _render_video_frame(
        self, record: TaskRecord, source: Path, *, execution: tuple[str, str, int] | None = None
    ) -> Path | None:
        """配置了帧模板时，生成开场静帧。"""
        execution = execution or self._execution_token(record)
        self._assert_execution(execution)
        template = self._studio_text("selfie_video_frame_template", "")
        if not template or not self._registry:
            return None
        chain = self._edit_chain()
        if not chain:
            return None
        prompt = render_template(template, prompt=record.prompt).strip() or record.prompt
        intent = self._parse_intent_text(self._features("selfie_default_output", "3:4 4K"))
        for item in chain:
            try:
                backend = self._registry.get_backend(item.provider_id)
                model_options = self._model_options_from_item(self._chain_item_dict(item), "edit_image")
                if model_options is None and not backend.supports_edit:
                    continue
                kwargs: dict[str, Any] = {"intent": intent, "size_hint": ""}
                if model_options is not None:
                    kwargs["model_options"] = copy.deepcopy(model_options)
                self._assert_execution(execution)
                results = await backend.edit(prompt, [source], **kwargs)
                self._assert_execution(execution)
            except StopProviderChain:
                raise
            except Exception as exc:
                logger.warning("[aiimg] 用 %s 取视频开场帧失败：%s", item.provider_id, exc)
                continue
            if not results:
                continue
            path = await self._gallery.save_image(
                results[0].data,
                provider_id=item.provider_id,
                model=results[0].model or "",
                size=results[0].size or "",
                sid=record.sid,
                task_id=record.task_id,
                kind="frame",
                prompt=prompt,
                dedupe=True,
            )
            self._assert_execution(execution)
            return Path(path)
        return None

    async def _video_opening_frame(
        self, record: TaskRecord, *, execution: tuple[str, str, int] | None = None
    ) -> str:
        """视频没有关键帧时先找一张：最近生成的图，或者现拍一张自拍。"""
        execution = execution or self._execution_token(record)
        self._assert_execution(execution)
        if str(record.extra.get("mode") or "auto") == "text":
            return ""
        if record.extra.get("last_frame") or record.extra.get("audio"):
            # 用户明确只要尾帧或音轨，补一张开场图反而会改变他选的模式。
            return ""
        if self._gallery is not None:
            try:
                sid = record.sid if self._scoped() else ""
                for item in self._gallery.latest_image_paths(sid, limit=1):
                    path = Path(str(item))
                    if path.is_file():
                        logger.info(
                            "[aiimg] 视频任务 %s 没有关键帧，用最近一张图：%s",
                            record.task_id,
                            path.name,
                        )
                        return str(path)
            except Exception as exc:
                logger.debug("[aiimg] 视频任务 %s 查最近图片失败：%s", record.task_id, exc)
        if not self._feature_on("selfie_enabled"):
            logger.info("[aiimg] 视频任务 %s 没有关键帧，改走纯文字生成", record.task_id)
            return ""
        plan = await self._selfie_reference_plan()
        self._assert_execution(execution)
        plan = self._video_studio_plan(record, plan)
        chain = self._selfie_chain()
        if not plan or not chain:
            logger.info("[aiimg] 视频任务 %s 没有自拍参考图，改走纯文字生成", record.task_id)
            return ""
        sub = TaskRecord(
            task_id=f"{record.task_id}-frame",
            kind="generate_selfie",
            sid=record.sid,
            user_id=record.user_id,
            prompt=f"{record.prompt}，自拍开场画面",
            provider=chain[0].provider_id,
            chain=[item.provider_id for item in chain],
            size="",
            extra={
                "reference_images": [str(path.resolve()) for path, _role in plan],
                "reference_roles": [role for _path, role in plan],
                "chain_items": [self._chain_item_dict(item) for item in chain],
                "session_type": record.session_type,
            },
        )
        try:
            result = await self._run_selfie(sub, execution=execution)
            self._assert_execution(execution)
        except StopProviderChain:
            raise
        except Exception as exc:
            logger.warning("[aiimg] 视频任务 %s 先生成自拍失败：%s", record.task_id, exc)
            return ""
        media = [str(item) for item in (result.get("media") or []) if item]
        if not media:
            return ""
        logger.info(
            "[aiimg] 视频任务 %s 先生成了一张自拍开场图：%s",
            record.task_id,
            Path(media[0]).name,
        )
        return media[0]

    async def _selfie_video_opening_frame(
        self, record: TaskRecord, *, execution: tuple[str, str, int] | None = None
    ) -> str:
        """selfie 视频只用当前人设图生成开场帧；失败就停，不退成纯文字或旧图。"""
        execution = execution or self._execution_token(record)
        self._assert_execution(execution)
        plan = await self._selfie_reference_plan()
        self._assert_execution(execution)
        plan = self._video_studio_plan(record, plan)
        chain = self._selfie_chain()
        if not plan:
            raise StopProviderChain(
                "当前人设没有可用参考图，无法生成自拍开场帧；不会退回纯文字视频。"
            )
        if not chain:
            raise StopProviderChain(
                "当前没有可用的自拍图片链路，无法生成自拍开场帧；不会退回纯文字视频。"
            )
        sub = TaskRecord(
            task_id=f"{record.task_id}-frame",
            kind="generate_selfie",
            sid=record.sid,
            user_id=record.user_id,
            prompt=f"{record.prompt}，自拍开场画面",
            provider=chain[0].provider_id,
            chain=[item.provider_id for item in chain],
            size="",
            extra={
                "reference_images": [str(path.resolve()) for path, _role in plan],
                "reference_roles": [role for _path, role in plan],
                "chain_items": [self._chain_item_dict(item) for item in chain],
                "session_type": record.session_type,
            },
        )
        try:
            result = await self._run_selfie(sub, execution=execution)
            self._assert_execution(execution)
        except StopProviderChain:
            raise
        except Exception as exc:
            logger.warning("[aiimg] 视频任务 %s 自拍开场帧生成失败：%s", record.task_id, exc)
            raise StopProviderChain(
                f"自拍开场帧生成失败，不会退回纯文字视频：{exc}"
            ) from exc
        media = [str(item) for item in (result.get("media") or []) if item]
        if not media or not Path(media[0]).is_file():
            raise StopProviderChain(
                "自拍开场帧没有生成可用图片，不会退回纯文字视频；请检查自拍模型后重试。"
            )
        logger.info(
            "[aiimg] 视频任务 %s 用当前人设生成了自拍开场帧：%s",
            record.task_id,
            Path(media[0]).name,
        )
        return media[0]

    def _video_studio_plan(
        self, record: TaskRecord, plan: list[tuple[Path, str]]
    ) -> list[tuple[Path, str]]:
        """添加调用者点名的素材库图片，人物面孔仍优先。"""
        studio = [
            (Path(str(row.get("path") or "")), str(row.get("role") or "subject"))
            for row in record.extra.get("studio_images") or []
            if isinstance(row, dict)
        ]
        if not studio:
            return plan
        merged = list(plan)
        seen = {path.resolve() for path, _role in merged if path.exists()}
        for path, role in studio:
            try:
                if not path.is_file() or path.resolve() in seen:
                    continue
            except OSError:
                continue
            seen.add(path.resolve())
            merged.append((path, role))
        limit = people_mod.MAX_TOTAL_REFERENCES
        if len(merged) > limit:
            dropped = [path.name for path, _role in merged[limit:]]
            logger.info(
                "[aiimg] 视频任务 %s 参考图最多 %d 张，省掉摄影棚配图：%s",
                record.task_id,
                limit,
                "、".join(dropped),
            )
            merged = merged[:limit]
        return merged

    async def _run_video(self, record: TaskRecord) -> dict:
        execution = self._execution_token(record)
        self._assert_execution(execution)
        chain_items = record.extra.get("chain_items") or [
            {"provider": p, "output": ""} for p in record.chain
        ]
        reference_id = str(record.extra.get("reference_video") or "")
        if reference_id:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", reference_id):
                raise StopProviderChain("视频参考不是有效的 TAMS 资源 ID")
            tams_ids = {item["id"] for item in self._registry.list_settings() if item.get("template_key") == "tensorart_tams"}
            chain_items = [item for item in chain_items if item["provider"] in tams_ids]
            if not chain_items:
                raise StopProviderChain("视频参考资源 ID 没有可用的 TAMS 服务商，不会忽略参考生成")
        reference_images = [str(candidate) for candidate in (record.extra.get("reference_images") or []) if str(candidate)]
        if reference_images:
            flow2api_ids = {item["id"] for item in self._registry.list_settings() if item.get("template_key") == "flow2api_video"}
            chain_items = [item for item in chain_items if item["provider"] in flow2api_ids]
            if not chain_items:
                raise StopProviderChain("多张参考图仅支持 flow2api 视频连接，不会忽略参考图生成")
        # 在生成任何静帧之前，校验每个已冻结的点名目标。
        prepared_options = [self._model_options_from_item(item, "generate_video") for item in chain_items]
        source_path = str(record.extra.get("input_image") or "")
        if source_path and not Path(source_path).is_file():
            raise StopProviderChain("视频关键帧图已不存在，不会退回文生视频")
        for field, label in (("last_frame", "尾帧"), ("audio", "音频")):
            path = str(record.extra.get(field) or "")
            if path and not Path(path).is_file():
                raise StopProviderChain(f"视频{label}文件已不存在，不会忽略输入生成")
        for reference_path in reference_images:
            if not Path(reference_path).is_file():
                raise StopProviderChain("视频参考图已不存在，不会忽略参考图生成")
        allow_opening = True
        raw_mode = str(record.extra.get("mode") or "")
        preserve_reference_input = bool(record.extra.get("video_reference_input"))
        selfie_video = bool(record.extra.get("selfie"))
        # Older queued tasks lack selfie_direct and keep the opening-frame flow.
        selfie_direct = bool(selfie_video and record.extra.get("selfie_direct", False))
        first_usable = None
        mode_error = (
            "所选视频模型不支持图片输入，无法生成 selfie 视频；不会退回纯文字视频"
            if selfie_video else "这个模型不支持本次视频输入或默认模式"
        )
        for candidate_index, options in enumerate(prepared_options):
            if options is None:
                if selfie_video:
                    continue
                first_usable = candidate_index
                break
            hinted = raw_mode or str((options.get("parameters") or {}).get("mode") or "auto")
            can_open = not source_path and not record.extra.get("last_frame") and not record.extra.get("audio") and not reference_id and hinted != "text"
            if selfie_video:
                if "image" not in options.get("video_modes", []):
                    continue
                hinted = "image"
                can_open = not source_path and not record.extra.get("last_frame") and not record.extra.get("audio") and not reference_id
            elif can_open and hinted == "auto" and "image" not in options["video_modes"] and "text" in options["video_modes"]:
                hinted, can_open = "text", False
            try:
                resolve_preset_video_mode(
                    options, mode=hinted, has_first_frame=bool(source_path) or can_open,
                    has_last_frame=bool(record.extra.get("last_frame")),
                    has_reference=bool(reference_id or record.extra.get("audio")),
                )
            except FormatMismatchError:
                continue
            first_usable = candidate_index
            allow_opening = can_open
            if not raw_mode or raw_mode == "auto":
                if hinted == "text":
                    record.extra["mode"] = "text"
            break
        if first_usable is None:
            raise StopProviderChain(mode_error)
        chain_items = chain_items[first_usable:]
        if selfie_video:
            if selfie_direct:
                if not source_path:
                    raise StopProviderChain("自拍视频缺少当前人设首帧，不会退回纯文字视频")
            else:
                source_path = await self._selfie_video_opening_frame(record, execution=execution)
                self._assert_execution(execution)
                if not source_path:
                    raise StopProviderChain("自拍开场帧没有生成成功，不会退回纯文字视频")
                record.extra["input_image"] = source_path
                self._patch_execution(record, execution, extra=record.extra)
        elif source_path and Path(source_path).exists() and not preserve_reference_input:
            logger.info("[aiimg] 视频任务 %s 先把参考图转成开场帧：%s", record.task_id, Path(source_path).name)
            frame = await self._render_video_frame(record, Path(source_path), execution=execution)
            self._assert_execution(execution)
            if frame is not None:
                record.extra["input_image"] = str(frame)
                self._patch_execution(record, execution, extra=record.extra)
                logger.info("[aiimg] 视频任务 %s 开场帧就绪：%s", record.task_id, Path(frame).name)
            else:
                logger.info("[aiimg] 视频任务 %s 没有开场帧，直接用参考图", record.task_id)
        if not selfie_video and not source_path and allow_opening and not preserve_reference_input:
            source_path = await self._video_opening_frame(record, execution=execution)
            self._assert_execution(execution)
            if source_path:
                record.extra["input_image"] = source_path
                self._patch_execution(record, execution, extra=record.extra)
        last_error = ""
        upcoming = [item["provider"] for item in chain_items]
        logger.info(
            "[aiimg] 视频任务 %s 开始生成：提示词=%s，服务商顺序=%s，关键帧=%s，时长=%s，比例=%s",
            record.task_id,
            clip(record.prompt, 60) or "-",
            " → ".join(upcoming) or "-",
            Path(source_path).name if source_path else "无",
            record.extra.get("seconds") or "-",
            record.extra.get("aspect_ratio") or "-",
        )
        # 输入文件先统一校验：缺了就是整轮不能生成，不该算成某一家服务商的失败。
        for field, label in (("input_image", "关键帧"), ("last_frame", "尾帧"), ("audio", "音频")):
            path = str(record.extra.get(field) or "")
            if path and not Path(path).is_file():
                raise StopProviderChain(f"视频{label}文件已不存在，不会忽略输入生成")
        for reference_path in reference_images:
            if not Path(reference_path).is_file():
                raise StopProviderChain("视频参考图已不存在，不会忽略参考图生成")
        for index, item in enumerate(chain_items):
            self._assert_execution(execution)
            provider_id = item["provider"]
            if self._skip_cooling(provider_id, upcoming[index + 1 :]):
                cooling = int(self._stats.cooling_seconds(provider_id) + 0.5)
                last_error = f"{provider_id} 冷却中，{cooling} 秒后重试"
                logger.warning(
                    "[aiimg] 任务 %s 跳过服务商 %s：冷却中，还需 %d 秒",
                    record.task_id,
                    provider_id,
                    cooling,
                )
                continue
            try:
                backend = self._registry.get_video_backend(provider_id)
            except KeyError as exc:
                last_error = str(exc)
                continue
            started = time.monotonic()
            generated_tams = False
            generated_result = False
            try:
                model_options = self._model_options_from_item(item, "generate_video")
                input_path = record.extra.get("input_image") or ""
                images = [Path(input_path)] if input_path else []
                images.extend(Path(candidate) for candidate in reference_images)
                last_frame_path = str(record.extra.get("last_frame") or "")
                last_frame_file = (
                    Path(last_frame_path)
                    if last_frame_path and Path(last_frame_path).is_file()
                    else None
                )
                audio_path = str(record.extra.get("audio") or "")
                audio_file = (
                    Path(audio_path)
                    if audio_path and Path(audio_path).is_file()
                    else None
                )
                requested_mode = str(record.extra.get("mode") or "")
                if selfie_video:
                    requested_mode = "image"
                elif reference_images and requested_mode in {"", "auto"}:
                    requested_mode = "reference"
                if model_options is not None:
                    try:
                        resolve_preset_video_mode(
                            model_options, mode=requested_mode or str((model_options.get("parameters") or {}).get("mode") or "auto"),
                            has_first_frame=bool(images), has_last_frame=last_frame_file is not None,
                            has_reference=bool(reference_id or audio_file),
                        )
                    except FormatMismatchError:
                        last_error = "这个模型不支持本次实际视频输入或模式"
                        continue
                kwargs: dict[str, Any] = {
                    "seconds": record.extra.get("seconds") or "", "mode": requested_mode,
                    "images": images or None, "last_frame": last_frame_file, "audio": audio_file,
                    "extra": {"aspect_ratio": record.extra.get("aspect_ratio") or "", **({"reference_video": reference_id} if reference_id else {})},
                }
                if model_options is not None:
                    kwargs["model_options"] = copy.deepcopy(model_options)
                elif requested_mode == "image" and getattr(getattr(backend, "settings", None), "template_key", "") in {"agnes_video", "tensorart_tams"}:
                    # 新的标准 image 别名映射到已有的首帧原生模式。
                    kwargs["mode"] = "keyframe"
                async with self._provider_slot(provider_id):
                    self._assert_execution(execution)
                    result = await backend.generate_video(record.prompt, **kwargs)
                self._assert_execution(execution)
                generated_result = True
                generated_tams = getattr(getattr(backend, "settings", None), "template_key", "") == "tensorart_tams"
                video_path = await self._download_video(result.url, provider_id)
                registered = False

                def mark_registered() -> None:
                    nonlocal registered
                    registered = True

                try:
                    self._assert_execution(execution)
                    await self._gallery.register_video(
                        video_path, provider_id=provider_id, model=result.model or "",
                        size=result.size or "", sid=record.sid, task_id=record.task_id,
                        prompt=record.prompt, on_registered=mark_registered,
                        batch_id=record.task_id,
                    )
                    self._assert_execution(execution)
                except BaseException:
                    if not registered:
                        video_path.unlink(missing_ok=True)
                    raise
                record.provider = provider_id
                if model_options is not None:
                    record.extra["model_target_used"] = {"provider": provider_id, "id": model_options["preset_id"], "name": model_options["name"], "requested_model": model_options["model"]}
                try:
                    self._patch_execution(
                        record, execution, extra=record.extra, provider=provider_id
                    )
                except Exception as exc:
                    # 记账失败不应让已经成功的产物丢掉。
                    logger.warning("[aiimg] 任务 %s 记录服务商成功信息失败：%s", record.task_id, exc)
                cost = (time.monotonic() - started) * 1000
                try:
                    await self._stats.record_success(provider_id, cost)
                except Exception as exc:
                    logger.warning("[aiimg] 任务 %s 记录服务商成功失败：%s", record.task_id, exc)
                logger.info(
                    "[aiimg] 视频任务 %s 服务商 %s 成功，%dms 模型 %s 尺寸 %s 时长 %s",
                    record.task_id,
                    provider_id,
                    int(cost),
                    result.model or "-",
                    result.size or "-",
                    result.duration or "-",
                )
                self._assert_execution(execution)
                refs = self._remember_media(
                    [str(video_path)],
                    record=record,
                    kind="video",
                    prompt=record.prompt or "",
                )
                return {
                    "media": [str(video_path)],
                    "url": "",
                    "source_url": str(result.url or ""),
                    "refs": refs,
                    "provider": provider_id,
                    "model": result.model,
                    **({"model": model_options["preset_id"], "model_name": model_options["name"], "requested_model": model_options["model"]} if model_options else {}),
                    "size": result.size,
                    "duration": result.duration,
                }
            except StopProviderChain as exc:
                # 服务商说这一家走不通，也可能它已经受理甚至计费了。
                # 按用户要求一律继续换下一家，日志写清，方便事后到服务商后台核对。
                last_error = str(exc) or "provider requested chain stop"
                await self._stats.record_failure(
                    provider_id, (time.monotonic() - started) * 1000, last_error
                )
                logger.warning(
                    "[aiimg] 视频任务 %s 服务商 %s 停链标记，继续换下一家（上一家可能已受理并计费）：%s",
                    record.task_id,
                    provider_id,
                    exc,
                )
                continue
            except Exception as exc:
                # backend 已经把结果交回来，但本地下载/登记/清理失败：这一家已经生成并可能计费。
                # 按用户 2026-12-03 的决定，这种情况不再换下一家重建，避免同一段视频重复付费；
                # 其余失败（含安全拦截、结果未知、状态码错误）仍然继续换下一家。
                # 这里覆盖 TAMS、旧 Root/Agnes 与点名预设三条入口。
                if generated_result:
                    message = "视频已生成，但下载或保存失败；不会换下一家重新生成，请查看任务和平台记录"
                    await self._stats.record_failure(
                        provider_id, (time.monotonic() - started) * 1000, message
                    )
                    logger.warning(
                        "[aiimg] 视频任务 %s 服务商 %s 已生成但本地后处理失败，不再换家重建（tams=%s）：%s",
                        record.task_id,
                        provider_id,
                        generated_tams,
                        exc,
                    )
                    raise StopProviderChain(message) from exc
                last_error = str(exc)
                error_class = errors_mod.classify(exc, last_error)
                if error_class is errors_mod.ErrorClass.SAFETY:
                    # 审核拒绝是内容问题：不记这家服务商的失败、也不进冷却，
                    # 但按用户要求仍换下一家试同一段话，日志留痕即可。
                    logger.warning(
                        "[aiimg] 视频任务 %s 服务商 %s 判定为安全拦截，继续换下一家：%s",
                        record.task_id,
                        provider_id,
                        exc,
                    )
                    continue
                await self._stats.record_failure(
                    provider_id, (time.monotonic() - started) * 1000, last_error
                )
                logger.warning(
                    "[aiimg] 视频任务 %s 服务商 %s 失败（%dms，%s）：%s",
                    record.task_id,
                    provider_id,
                    int((time.monotonic() - started) * 1000),
                    error_class.value,
                    exc,
                )
                continue
        raise RuntimeError(f"所有服务商均失败: {last_error or '无可用服务商'}")

    async def _call_image_backend(
        self,
        provider_id: str,
        backend: Any,
        record: TaskRecord,
        *,
        kind: str,
        images: list[Path] | None,
        intent: Any,
        image_params: dict[str, Any] | None,
        model_options: dict | None = None,
        execution: tuple[str, str, int] | None = None,
    ) -> list[Any]:
        """对明确被拒的调节参数进行降级重试，并记录实际发送内容。"""
        execution = execution or self._execution_token(record)
        final_prompt = record.extra.get("final_prompt") or record.prompt
        tier_key = provider_id
        if model_options is not None:
            model_hash = hashlib.sha256(json.dumps(model_options, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
            tier_key = f"{provider_id}:model:{model_hash}"
        call_extra = self._tiers.filter(tier_key, image_params)
        while True:
            self._assert_execution(execution)
            try:
                kwargs: dict[str, Any] = {"intent": intent, "size_hint": record.size}
                if model_options is not None:
                    kwargs["model_options"] = copy.deepcopy(model_options)
                if call_extra:
                    kwargs["extra"] = dict(call_extra)
                async with self._provider_slot(provider_id):
                    self._assert_execution(execution)
                    if kind == "edit":
                        results = await backend.edit(final_prompt, list(images or []), **kwargs)
                    else:
                        results = await backend.generate(final_prompt, **kwargs)
                self._assert_execution(execution)
                record.extra["effective_image_params"] = dict(call_extra)
                record.extra["effective_output"] = format_output_intent(intent) or record.size
                return results
            except StopProviderChain:
                raise
            except Exception as exc:
                # 临时故障、鉴权失败与安全拒绝不能导致学到更弱的参数档位，
                # 也不能在此层触发另一次请求。
                if errors_mod.classify(exc, str(exc)) != errors_mod.ErrorClass.NON_RETRYABLE:
                    raise
                if errors_mod.status_of(exc) not in (None, 400, 422):
                    raise
                hits = ParamTiers.rejected_keys(str(exc)) & set(call_extra)
                if not hits:
                    raise
                self._tiers.note_rejected(tier_key, hits)
                degraded = self._tiers.filter(tier_key, call_extra)
                if degraded == call_extra:
                    raise
                logger.warning(
                    "[aiimg] 任务 %s 服务商 %s 拒了参数 %s，降级后重试",
                    record.task_id,
                    provider_id,
                    "、".join(sorted(hits)),
                )
                call_extra = degraded

    async def _run_image_chain(
        self,
        record: TaskRecord,
        *,
        kind: str,
        images: list[Path] | None = None,
        execution: tuple[str, str, int] | None = None,
    ) -> dict:
        execution = execution or self._execution_token(record)
        self._assert_execution(execution)
        chain_items = record.extra.get("chain_items") or [
            {"provider": p, "output": ""} for p in record.chain
        ]
        image_params = dict(record.extra.get("image_params") or {})
        # 按事实判断：这一家没有把可用图片交回链里，就记一次失败并换下一家；
        # 只有图片已经到手后（存库/发送阶段）才不换家，避免同一张图付两次钱。
        last_error = ""
        last_exc: Exception | None = None
        upcoming = [item["provider"] for item in chain_items]
        # 批量子项逐张跑，逐张日志会把一整单刷成几十行；整批结束只打一行汇总。
        batch_parent = self._batch_parent_id(record)
        if not batch_parent:
            logger.debug(
                "[aiimg] 任务 %s 开始出图：类型=%s，提示词=%s，尺寸=%s，服务商顺序=%s，输入图 %d 张",
                record.task_id,
                kind or "-",
                clip(record.prompt, 60) or "-",
                record.size or "-",
                " → ".join(upcoming) or "-",
                len(images or []),
            )
        for index, item in enumerate(chain_items):
            self._assert_execution(execution)
            provider_id = item["provider"]
            if self._skip_cooling(provider_id, upcoming[index + 1 :]):
                cooling = int(self._stats.cooling_seconds(provider_id) + 0.5)
                last_error = f"{provider_id} 冷却中，{cooling} 秒后重试"
                if batch_parent:
                    self._note_batch_failure(record, provider_id, "cooling")
                else:
                    logger.warning(
                        "[aiimg] 任务 %s 跳过服务商 %s：冷却中，还需 %d 秒",
                        record.task_id,
                        provider_id,
                        cooling,
                    )
                continue
            try:
                backend = self._registry.get_backend(provider_id)
            except KeyError as exc:
                last_error = str(exc)
                continue
            started = time.monotonic()
            # 首发尝试跟「开始出图」同义；只有换到下一家时才值得单独记一行。
            if index and not batch_parent:
                logger.info(
                    "[aiimg] 任务 %s 第 %d/%d 次尝试：服务商 %s%s",
                    record.task_id,
                    index + 1,
                    len(chain_items),
                    provider_id,
                    f"（{kind}）" if kind else "",
                )
            try:
                model_options = self._model_options_from_item(item, record.kind)
                intent = self._chain_intent(record, item.get("output") or "")
                if self._intent_is_empty(intent):
                    if model_options is not None:
                        has_default = models_mod.has_model_output_defaults(model_options)
                    else:
                        settings = None
                        try:
                            settings = self._registry.get_settings(provider_id)
                        except KeyError:
                            settings = None
                        has_default = bool((settings.default_size if settings else "") or "")
                    if not has_default:
                        fallback = (record.extra.get("default_output") or "").strip()
                        if fallback:
                            intent = self._parse_intent_text(fallback)
                final_prompt = record.extra.get("final_prompt") or record.prompt
                results = await self._call_image_backend(
                    provider_id,
                    backend,
                    record,
                    kind=kind,
                    images=images,
                    intent=intent,
                    image_params=image_params,
                    model_options=model_options,
                    execution=execution,
                )
                self._assert_execution(execution)
                # HTTP 200 只表示请求已接受；只有收到真实图片字节，
                # 该步骤才算成功。
                usable = []
                for candidate in results or []:
                    raw = getattr(candidate, "data", b"") or b""
                    if not await asyncio.to_thread(_looks_like_image, raw):
                        logger.warning(
                            "[aiimg] 任务 %s 服务商 %s 返回的数据不是图片，丢弃（%dB）",
                            record.task_id,
                            provider_id,
                            len(raw),
                        )
                        continue
                    usable.append(candidate)
                self._assert_execution(execution)
                if not usable:
                    # 这一家没有交出可用图片，按事实判断换下一家；无论它回的是
                    # 空结果、坏字节还是 2xx 后解析失败，都不能算这次出图成功。
                    raise AcceptedThenFailedError("服务商没有返回可用的图片")
            except FormatMismatchError as exc:
                # 连接本身正常，只是不能返回此格式。
                # 跳过它不应让连接进入冷却。
                last_error = str(exc)
                last_exc = exc
                if batch_parent:
                    self._note_batch_failure(record, provider_id, "format")
                else:
                    logger.warning(
                        "[aiimg] 任务 %s 服务商 %s 格式不符（%dms）：%s",
                        record.task_id,
                        provider_id,
                        int((time.monotonic() - started) * 1000),
                        exc,
                    )
                continue
            except Exception as exc:
                last_error = str(exc)
                last_exc = exc
                error_class = errors_mod.classify(exc, last_error)
                if error_class is errors_mod.ErrorClass.SAFETY:
                    # 审核拒绝是内容问题：不记这家服务商的失败、也不进冷却，
                    # 但按用户要求仍换下一家试同一段话，日志留痕即可。
                    if batch_parent:
                        self._note_batch_failure(record, provider_id, "safety")
                    else:
                        logger.warning(
                            "[aiimg] 任务 %s 服务商 %s 判定为安全拦截，继续换下一家：%s",
                            record.task_id,
                            provider_id,
                            exc,
                        )
                    continue
                was_cooling = self._stats.cooling_seconds(provider_id) > 0
                await self._stats.record_failure(
                    provider_id, (time.monotonic() - started) * 1000, last_error
                )
                if batch_parent:
                    self._note_batch_failure(record, provider_id, error_class.value)
                else:
                    logger.warning(
                        "[aiimg] 任务 %s 服务商 %s 失败（%dms，%s）：%s",
                        record.task_id,
                        provider_id,
                        int((time.monotonic() - started) * 1000),
                        error_class.value,
                        exc,
                    )
                cooling = self._stats.cooling_seconds(provider_id)
                # 冷却只在真正进入时记一次；冷却期间继续失败不再刷屏。
                if cooling and not was_cooling:
                    logger.warning(
                        "[aiimg] 服务商 %s 进入冷却 %d 秒（连续失败 %d 次）",
                        provider_id,
                        int(cooling + 0.5),
                        self._consecutive_failures(provider_id),
                    )
                continue

            # 图已经到手，从这里开始就算成功。存库和记账是善后，
            # 出问题只记日志，不再换服务商重新生成，免得同一张图付两次钱。
            media: list[str] = []
            model = ""
            size = ""
            requested_size = str(record.size or "").strip()
            gallery_kind = (
                "selfie"
                if record.kind == "generate_selfie" or record.extra.get("selfie")
                else "image"
            )
            for candidate in usable:
                self._assert_execution(execution)
                model = candidate.model or model
                # 尺寸以实际像素为准：服务商回报的尺寸常常只是请求值，
                # 例如请求 1024x1024 却回 1254x1254。
                measured = image_dimensions(candidate.data)
                actual_size = f"{measured[0]}x{measured[1]}" if measured else ""
                recorded_size = actual_size or str(candidate.size or "").strip()
                if recorded_size:
                    size = recorded_size
                if actual_size and requested_size and actual_size.lower() != requested_size.lower():
                    logger.debug(
                        "[aiimg] 任务 %s 实际产图 %s，请求尺寸 %s",
                        record.task_id,
                        actual_size,
                        requested_size,
                    )
                try:
                    path = await self._gallery.save_image(
                        candidate.data,
                        provider_id=provider_id,
                        model=candidate.model or "",
                        size=recorded_size,
                        sid=record.sid,
                        task_id=record.task_id,
                        kind=gallery_kind,
                        prompt=final_prompt,
                        dedupe=True,
                        batch_id=gallery_history_mod.gallery_batch_id(
                            record, parent_task_id=execution[0] if execution is not None else "",
                        ),
                    )
                    self._assert_execution(execution)
                except Exception as exc:
                    self._assert_execution(execution)
                    logger.error(
                        "[aiimg] 任务 %s 第 %d 张存画廊失败：%s",
                        record.task_id,
                        len(media) + 1,
                        exc,
                    )
                    path = await asyncio.to_thread(
                        self._spill_image, record.task_id, len(media) + 1, candidate.data
                    )
                    self._assert_execution(execution)
                    if not path:
                        logger.error(
                            "[aiimg] 任务 %s 第 %d 张没能落盘，跳过发送",
                            record.task_id,
                            len(media) + 1,
                        )
                        continue
                media.append(str(path))
                if not batch_parent:
                    logger.debug(
                        "[aiimg] 任务 %s 第 %d 张已保存：%s（%dB，%s）",
                        record.task_id,
                        len(media),
                        Path(path).name,
                        len(candidate.data),
                        provider_id,
                    )
            record.provider = provider_id
            if model_options is not None:
                record.extra["model_target_used"] = {"provider": provider_id, "id": model_options["preset_id"], "name": model_options["name"], "requested_model": model_options["model"]}
                try:
                    self._patch_execution(record, execution, extra={"model_target_used": record.extra["model_target_used"]})
                except Exception as exc:
                    # 记账失败不应让已经成功的图片丢掉。
                    logger.warning("[aiimg] 任务 %s 记录服务商成功信息失败：%s", record.task_id, exc)
            record.extra["prompt_layers"] = record.extra.get("prompt_layers") or [
                {"name": "user_prompt", "source": "caller", "text": final_prompt}
            ]
            record.extra["final_prompt"] = final_prompt
            try:
                self._assert_execution(execution)
                if self._store is not None and (execution is None or execution[0] == record.task_id):
                    audited = self._store.set_audit(
                        record.task_id,
                        prompt_layers=record.extra.get("prompt_layers"),
                        final_prompt=record.extra.get("final_prompt", ""),
                        **self._execution_kwargs(execution),
                    )
                    if execution is not None and not audited:
                        raise asyncio.CancelledError("任务执行权已失效，停止迟到审计")
            except Exception as exc:
                logger.warning("[aiimg] 任务 %s 记录提示词审计失败：%s", record.task_id, exc)
            cost = (time.monotonic() - started) * 1000
            try:
                await self._stats.record_success(provider_id, cost)
            except Exception as exc:
                logger.warning("[aiimg] 任务 %s 记录服务商成功失败：%s", record.task_id, exc)
            try:
                self._assert_execution(execution)
                refs = self._remember_media(
                    media,
                    record=record,
                    kind=gallery_kind,
                    prompt=final_prompt,
                )
            except Exception as exc:
                logger.warning("[aiimg] 任务 %s 记录图片编号失败：%s", record.task_id, exc)
                refs = []
            recorded = {
                "media": media,
                "refs": refs,
                "provider": provider_id,
                "model": model,
                **({"model": model_options["preset_id"], "model_name": model_options["name"], "requested_model": model_options["model"]} if model_options else {}),
                "size": size,
                "caption": "",
                "final_prompt": final_prompt,
                "effective_image_params": dict(record.extra.get("effective_image_params") or {}),
                "output": str(record.extra.get("effective_output") or ""),
            }
            if size and requested_size and size != requested_size:
                # 实际像素和请求不一致时把请求值附在结果里，方便对照；
                # 一致时不加这个键，保持原来的结果形状。
                recorded["requested_size"] = requested_size
            return recorded
        raise AcceptedThenFailedError(
            f"所有服务商均失败: {last_error or '无可用服务商'}"
        ) from last_exc

    # ------------------------------------------------------------------
    # 终态通知
    # ------------------------------------------------------------------

    @staticmethod
    def _day_window(days_ago: int | None, date_text: str) -> tuple[float, float] | None:
        """本地日历日窗口，右开区间；两个参数都空表示不限日期。"""
        raw_date = str(date_text or "").strip()
        if raw_date:
            try:
                day = datetime.strptime(raw_date, "%Y-%m-%d").date()
            except ValueError as exc:
                raise ValueError("日期写成 2026-11-06 这种格式") from exc
        else:
            if days_ago is None or str(days_ago).strip() == "":
                return None
            try:
                offset = int(days_ago)
            except (TypeError, ValueError) as exc:
                raise ValueError("days_ago 要写 0、1、2 这样的整数") from exc
            if offset < 0:
                raise ValueError("days_ago 不能是负数")
            day = datetime.now().astimezone().date() - timedelta(days=offset)
        start = datetime.combine(day, datetime.min.time()).astimezone()
        return start.timestamp(), (start + timedelta(days=1)).timestamp()

    @staticmethod
    def _local_stamp(value: Any) -> str:
        try:
            return datetime.fromtimestamp(float(value)).astimezone().strftime("%Y-%m-%d %H:%M")
        except (TypeError, ValueError, OSError):
            return ""

    @staticmethod
    def _error_kind(error: str) -> str:
        """粗分失败类别；原始文本仍保留在日志与记录中。"""
        text = str(error or "").lower()
        classified = errors_mod.classify(None, str(error or ""))
        if classified is errors_mod.ErrorClass.SAFETY:
            return "安全拦截"
        if classified is errors_mod.ErrorClass.RATE_LIMITED:
            return "限流"
        if "超时" in text or "timeout" in text or "timed out" in text:
            return "超时"
        if "未返回图片" in text or "可用的图片" in text or "no image" in text or "empty image" in text:
            return "没出图"
        if "不存在" in text or "not found" in text or "missing" in text:
            return "输入缺失"
        if "均失败" in text or "http" in text or "状态码" in text:
            return "服务商报错"
        return "内部错误"

    async def _publish_outcome(self, record: TaskRecord, facts: dict[str, Any]) -> bool:
        """只用事实将一个已结束的任务交给模型。

        失败和取消不带媒体；消息链为空的轮次会被丢弃，
        因此正文只放一个非空 trigger，任务事实由注入钩子统一提供。
        """
        return await self._publish_notification(
            record,
            [Text(_NOTIFICATION_TRIGGER)],
            self._prompts("result_notification_prompt", ""),
            facts,
            marker=_ERROR_MARKER if facts.get("status") != "succeeded" else "",
            template_key="result_notification_prompt",
        )

    async def _notify_failure(self, record: TaskRecord) -> None:
        """只请求模型一次按人格表述失败，不再追加模型请求。"""
        facts = {
            "task_id": record.task_id,
            "kind": record.kind,
            "status": record.status or "failed",
            "provider": record.provider or "",
            "size": record.size or "",
            "error_kind": self._error_kind(str(record.error or "")),
        }
        delivered = await self._publish_outcome(record, facts)
        logger.info(
            "[aiimg] 任务 %s 失败通知%s",
            record.task_id,
            "已交给模型" if delivered else "未发布（模型侧不可用）",
        )
        if not delivered:
            await self._safe_send(
                record.sid,
                MessageChain([Text(_facts_text({"status": "failed", "task_id": record.task_id}))]),
            )

    async def _on_task_finished(self, record: TaskRecord) -> None:
        """即使通知失败或停止，也只释放归任务所有的副本。"""
        try:
            await self._notify_task_finished(record)
        finally:
            if record.status in _TERMINAL_STATUSES:
                await self._cleanup_task_images(record.task_id)
            await self._close_retired_registries()

    async def _notify_task_finished(self, record: TaskRecord) -> None:
        if not self._ready:
            return
        # 记录对象在测试或旧任务里可能没有时间戳，取不到就只报状态。
        started_at = getattr(record, "started_at", 0) or 0
        finished_at = getattr(record, "finished_at", 0) or 0
        elapsed = ""
        if started_at and finished_at:
            elapsed = f"，用时 {max(0, int(finished_at - started_at))} 秒"
        logger.info(
            "[aiimg] 任务 %s 结束：状态=%s，服务商=%s%s",
            record.task_id,
            record.status,
            record.provider or "-",
            elapsed,
        )
        if record.status == "cancelled":
            facts = {"task_id": record.task_id, "kind": record.kind, "status": "cancelled"}
            delivered = await self._publish_outcome(record, facts)
            logger.info(
                "[aiimg] 任务 %s 取消通知%s",
                record.task_id,
                "已交给模型" if delivered else "未发布（模型侧不可用）",
            )
            if not delivered:
                await self._safe_send(
                    record.sid,
                    MessageChain([Text(_facts_text(facts))]),
                )
            return
        if record.status == "failed":
            await self._notify_failure(record)
            return
        if record.status not in ("succeeded", "partial"):
            return
        try:
            payload = json.loads(record.result or "{}")
        except Exception:
            payload = {}
        partial_errors = payload.get("partial_errors") or []
        # 这里写全名而不引用模块常量：离线审计用例只抽取本方法，取不到模块级名字。
        batch_kinds = ("generate_image_batch", "edit_image_batch", "generate_selfie_batch")
        if record.kind in batch_kinds and partial_errors:
            logger.info(
                "[aiimg] 批量任务 %s 部分完成：%d 张成功，%d 张失败",
                record.task_id,
                len(payload.get("media") or []),
                len(partial_errors),
            )
        elements: list[Any] = []
        facts: dict[str, str] = {
            "task_id": record.task_id,
            "kind": record.kind,
            "status": record.status,
            "provider": record.provider or "",
            "prompt": record.prompt or "",
            "final_prompt": record.final_prompt or record.prompt or "",
            "size": payload.get("size") or record.size or "",
            "model": payload.get("model") or "",
            "error": "",
        }
        media = payload.get("media") or []
        refs = [str(item) for item in (payload.get("refs") or []) if item]
        if partial_errors:
            facts["failed_count"] = str(len(partial_errors))
        if refs:
            facts["image_ref"] = refs[0]
            if len(refs) > 1:
                facts["image_refs"] = "、".join(refs)
        video_url = payload.get("url") or ""
        if video_url:
            elements.append(Video(file=video_url))
            facts["kind"] = "video"
        for path in media:
            if str(path).lower().endswith((".mp4", ".webm", ".mov")):
                elements.append(Video(file=str(path)))
                facts["kind"] = "video"
            else:
                elements.append(Image(image=str(path)))
        if payload.get("caption"):
            facts["caption"] = str(payload["caption"])
        if payload.get("count"):
            facts["count"] = str(payload["count"])
        elif len(media) > 1:
            facts["count"] = str(len(media))
        if not elements:
            await self._notify_failure(record)
            return
        template = self._prompts("result_notification_prompt", "")
        # 先自行投递媒体，再请求模型说一句话。
        # 下方合成事件只交给模型；模型回复是另一条独立消息，
        # 因此模型空回复不会再吞掉
        # 图片。
        route = (getattr(record, "extra", None) or {}).get("upload_route")
        upload_facts = {}
        images_only = route and media and facts["kind"] != "video" and record.kind != "generate_video"
        link_only = images_only and route.get("delivery_mode") == "link"
        try:
            if link_only:
                expected = record.extra.get("upload_session")

                async def send_link(link):
                    if not await self._upload_session_current(record.sid, expected):
                        return DeliveryResult(False, 0)
                    return await self._send_link(record.sid, link)

                report, upload_facts = await self._uploads.process(
                    media, route, send_link, sid=record.sid, task_id=record.task_id,
                )
                if not await self._upload_session_current(record.sid, expected):
                    self._record_delivery(record, report)
                    return
            else:
                if images_only:
                    try:
                        if not self._uploads.spawn(self._uploads.process(
                            media, route, sid=record.sid, task_id=record.task_id,
                        )):
                            logger.warning("[aiimg] 上传队列已满，保留本地原图")
                    except Exception as exc:
                        logger.warning("[aiimg] 上传未入队（%s）", type(exc).__name__)
                report = await self._send_media(
                    record.sid,
                    elements,
                    video_url=str(payload.get("source_url") or payload.get("url") or ""),
                    task_id=record.task_id,
                )
        except Exception as exc:
            # 媒体可能已经投出：任何异常都不能冒泡到队列的完成回调，
            # 否则队列会重试整个回调、再次发送同一批媒体造成重复。
            logger.warning("[aiimg] 任务 %s 媒体投递过程异常（%s），结果记为未知", record.task_id, type(exc).__name__)
            report = DeliveryResult(False, 0, error=type(exc).__name__, total=len(elements), unknown=True)
            if link_only:
                upload_facts = {
                    "delivery_mode": "link", "count": str(len(media)), "uploaded_count": "0",
                    "upload_failed": "0", "upload_unknown": str(len(media)),
                }
        self._record_delivery(record, report)
        if report and not report.unknown:
            self._mark_ack_delivered(record.task_id)
            logger.info(
                "[aiimg] 任务 %s 媒体已发送：%d 个元素（%s）",
                record.task_id,
                len(elements),
                "视频" if facts["kind"] == "video" else "图片",
            )
        elif report.unknown:
            logger.warning(
                "[aiimg] 任务 %s 媒体投递结果未知：可能已经送到，不再重发",
                record.task_id,
            )
            facts["delivery"] = "unknown"
        else:
            logger.error(
                "[aiimg] 任务 %s 媒体投递失败：送到 %d/%d 个元素",
                record.task_id,
                report.sent,
                report.total or len(elements),
            )
            facts["delivery"] = "partial" if report.partial else "failed"
        try:
            # 图片/视频已经由 _send_media 直接投递；通知轮只交文字事实。
            # 把同一批元素再塞进合成消息，会让模型请求与会话记忆都带上这些图，
            # 之后每一轮都要重新读盘、校验、转码、上传，图越多越慢。
            # 提示词和尺寸同样不进这一轮：模型看不到图，拿着提示词只会照着
            # 文字把画面描述一遍；只留几张、成没成、发出去几张。
            notify_facts: dict[str, str] = {
                "task_id": facts["task_id"],
                "kind": facts["kind"],
                "status": facts["status"],
            }
            for key in ("count", "failed_count", "delivery"):
                if facts.get(key):
                    notify_facts[key] = facts[key]
            notify_facts.update(upload_facts)
            sent_count = int(getattr(report, "sent", 0) or 0)
            if sent_count and (upload_facts or not getattr(report, "unknown", False)):
                notify_facts["sent_count"] = str(sent_count)
            published = await self._publish_notification(
                record,
                [Text(_NOTIFICATION_TRIGGER)],
                template,
                notify_facts,
                template_key="result_notification_prompt",
            )
        except Exception as exc:
            # 媒体已经送出：通知阶段的异常同样不能触发队列重试，
            # 否则会重新发送媒体。这里只记录，不再向外抛。
            logger.exception("[aiimg] 任务 %s 完成通知构造失败：%s", record.task_id, exc)
            published = False
        if not published and upload_facts and not report:
            try:
                await self._send_link(record.sid, upload_delivery.failure_message(upload_facts, report))
            except Exception as exc:
                logger.warning("[aiimg] 链接投递提示未确认（%s）", type(exc).__name__)
        logger.info(
            "[aiimg] 任务 %s 完成通知%s",
            record.task_id,
            "已交给模型" if published else "未发布（模型侧不可用）",
        )

    async def _safe_send(
        self,
        sid: str,
        chain: MessageChain,
        *,
        timeout_seconds: float | None = None,
    ) -> DeliveryResult:
        """按现有规则投递消息链，报告是否有元素送达会话。

        生成好的图片不应白白丢失；被判为非未知的故障会按规则重试，
        标为未知时不重发。多元素整链持续失败且允许拆分时，
        改为逐元素投递，避免一个坏图片吞掉整个批次。
        """
        advanced = self._cfg("section_advanced") or {}
        if not isinstance(advanced, dict):
            advanced = {}
        attempts = int(self._number(advanced.get("delivery_attempts"), 3, minimum=1))
        if timeout_seconds is None:
            is_video = any(type(element).__name__ == "Video" for element in chain)
            timeout_seconds = self._send_timeout(is_video)
        return await deliver_chain(
            kira_runtime.KiraMessageSender(lambda: getattr(self.ctx, "send_message_chain", None)),
            sid,
            chain,
            make_chain=MessageChain,
            logger=logger,
            attempts=attempts,
            timeout_seconds=timeout_seconds,
        )

    def _send_timeout(self, is_video: bool) -> float:
        """发送一条消息最多等多久；视频比图片慢，分开配。"""
        advanced = self._cfg("section_advanced") or {}
        if not isinstance(advanced, dict):
            advanced = {}
        key, default = (
            ("video_send_timeout_seconds", 180) if is_video else ("delivery_timeout_seconds", 90)
        )
        try:
            value = float(advanced.get(key) or default)
        except (TypeError, ValueError):
            value = float(default)
        return max(1.0, value)

    @staticmethod
    def _media_chains(elements: list[Any]) -> list[list[Any]]:
        """图片最多四张分组，视频单条发送；保留旧可替换方法。"""
        return media_delivery_mod.media_chains(elements, images_per_message=_IMAGES_PER_MESSAGE)

    async def _send_media(
        self,
        sid: str,
        elements: list[Any],
        *,
        video_url: str = "",
        task_id: str = "",
    ) -> DeliveryResult:
        """把构造、投递及当前配置交给窄端口，不复制业务分条与重试规则。"""
        advanced = self._cfg("section_advanced") or {}
        if not isinstance(advanced, dict):
            advanced = {}
        return await media_delivery_mod.deliver_media(
            sid, elements,
            send_chain=lambda target, chain: self._safe_send(target, chain),
            make_chain=lambda elements: MessageChain(elements),
            make_video=lambda **kwargs: Video(**kwargs),
            file_elements=lambda chain: self._file_elements(chain),
            split_chains=lambda elements: self._media_chains(elements),
            tally=lambda result, expected: self._delivery_tally(result, expected),
            send_mode=str(advanced.get("video_send_mode") or "auto"),
            video_url=video_url,
            task_id=task_id,
            logger=logger,
        )

    @staticmethod
    def _delivery_tally(result: Any, expected: int) -> tuple[int, bool]:
        """保留可注入的计数接线，由纯投递模块计算元素级结果。"""
        return media_delivery_mod.delivery_tally(result, expected)

    @staticmethod
    def _file_elements(chain: list[Any]) -> list[Any]:
        """现行SDK文件元素由隔离层构造；构造失败不伪造候选。"""
        return kira_runtime.file_elements(chain)

    def _record_delivery(self, record: TaskRecord, report: Any) -> None:
        """记住这条任务最后有没有真的送到聊天；只给页面看，不触发重发。"""
        setter = getattr(self._store, "set_delivery", None)
        if not callable(setter):
            return
        if getattr(report, "unknown", False):
            # 未知优先于成功或部分计数，不能替用户确认已经送达。
            state = "unknown"
        elif bool(report):
            state = "sent"
        elif int(getattr(report, "sent", 0) or 0) > 0:
            # 有元素确实到了，其余确认没到：这才是「只送到一部分」。
            state = "partial"
        else:
            state = "failed"
        try:
            setter(record.task_id, state, int(getattr(report, "attempts", 0) or 0))
        except Exception as exc:
            logger.warning("[aiimg] 记录投递状态失败（%s）：%s", record.task_id, exc)

    async def _publish_notification(
        self,
        record: TaskRecord,
        elements: list[Any],
        template: str,
        facts: dict[str, Any],
        *,
        marker: str = _NOTIFY_MARKER,
        template_key: str = "result_notification_prompt",
    ) -> bool:
        adapter_name = record.extra.get("adapter") or ""
        session_type = record.extra.get("session_type") or ""
        session_id = record.extra.get("session_id") or ""
        if not adapter_name or not session_id:
            return False
        try:
            # 能力读取与构造也可能失败，必须和发布一起降级，不能阻断失败文字兜底。
            adapter = self.ctx.adapter_mgr.get_adapter(adapter_name)
            supported = await kira_runtime.supported_message_elements(adapter)
            group = Group(group_id=session_id) if session_type == "gm" else None
            event = KiraMessageEvent(
                adapter=adapter.info,
                message=KiraIMMessage(
                    timestamp=int(time.time()),
                    sender=User(user_id="system_proactive", nickname="系统"),
                    group=group,
                    message_id=f"aiimg_{record.task_id}",
                    self_id=str((adapter.config or {}).get("self_id", "") or ""),
                    chain=MessageChain(elements),
                    is_notice=False,
                    is_mentioned=True,
                ),
                timestamp=int(time.time()),
                supported_elements=supported,
            )
            # Extra keys stay stable; the host Session field is peer_id on KiraAI v3.5.1+.
            event.session = kira_runtime.build_session(
                adapter_name=adapter_name,
                session_type=session_type or "dm",
                peer_id=session_id,
            )
            event.message.extra = {
                marker: record.task_id,
                "_aiimg_facts": facts,
                "_aiimg_template_key": template_key,
            }
            trigger = getattr(event, "trigger", None)
            if callable(trigger):
                trigger(force=True)
            await self.ctx.event_bus.publish(event)
        except Exception as exc:
            logger.warning("[aiimg] 通知构造或发布失败（%s），回到文字兜底", type(exc).__name__)
            return False
        return True

    @on.llm_request()
    async def _inject_task_notification(self, event, req: LLMRequest, *_):
        extra = _notification_extra(event)
        if not extra:
            return
        facts = extra.get("_aiimg_facts") or {}
        template_key = extra.get("_aiimg_template_key") or "result_notification_prompt"
        # Prompts live on the prompt card; read the same section as the notification publisher.
        template = self._prompts(template_key, "")
        rendered = render_template(template, **facts).strip() if template else ""
        if not rendered:
            rendered = _facts_text(facts)
        if rendered:
            req.user_prompt.append(
                Prompt(
                    rendered,
                    name="aiimg_task_notification",
                    source="aiimg",
                    persist=False,
                )
            )
        hint = _delivery_hint(facts)
        if hint:
            req.user_prompt.append(
                Prompt(
                    hint,
                    name="aiimg_delivery_hint",
                    source="aiimg",
                    persist=False,
                )
            )
        # 保持工具声明稳定，真正调用由执行前守卫拒绝。

    @on.llm_response()
    async def _remember_chat_tools(self, event, _response, *_):
        """响应时读取已组装请求，包含 LOW 之后系统钩子注入的工具。"""
        if not self._ready or _notification_extra(event):
            self._notification_tools.discard_request(event)
            return
        self._notification_tools.capture_final(event, self)

    @on.tool_call(priority=Priority.HIGH)
    async def _guard_notification_tools(self, ctx, *_):
        event = getattr(ctx, "event", None)
        if event is not None and _notification_extra(event):
            ctx.set_result("本轮只汇报任务结果，不调用工具或重发文件。")

    @on.llm_request()
    async def _inject_task_progress(self, event, req: LLMRequest, *_):
        """用户问进度时，把在途任务的真实进度或最近一条结果直接交给模型。

        不注入的话，模型手里没有任何查插件任务的接口，只能用框架自带的
        manage_background_exec 或 list_files 瞎猜，最后让用户自己翻消息。
        """
        if not self._ready or _notification_extra(event):
            return
        if not tool_exposure.wants_task_progress(kira_runtime.current_user_text(event)):
            return
        sid = str(getattr(event, "sid", "") or "")
        store = self._store
        if not sid or store is None:
            return
        try:
            active = store.list_active_for_session(sid)
            line = (
                self._active_progress_text(active)
                if active
                else self._last_task_text(store.last_for_session(sid))
            )
        except Exception as exc:
            logger.debug("[aiimg] 读取任务进度失败：%s", exc)
            return
        if line:
            self._set_user_hint(req, "aiimg_progress", line)

    @staticmethod
    def _task_label(record: Any) -> str:
        kind = str(getattr(record, "kind", "") or "")
        label = _KIND_TEXT.get(kind, kind or "任务")
        task_id = str(getattr(record, "task_id", "") or "")
        return f"{label} {task_id[:12]}"

    def _active_progress_text(self, records: list[Any]) -> str:
        """在途任务逐条给一句进度；批量按子项数出「已出 N/M」。"""
        batch_ids = [str(record.task_id) for record in records if record.kind in BATCH_KINDS]
        items_map: dict[str, list[dict]] = {}
        if batch_ids:
            items_map = self._store.list_items_for_tasks(batch_ids)
        parts: list[str] = []
        for record in records[:3]:
            if record.kind in BATCH_KINDS:
                items = items_map.get(str(record.task_id)) or []
                total = len(items)
                done = sum(1 for item in items if item["state"] == "done")
                failed = sum(1 for item in items if item["state"] == "failed")
                if total:
                    detail = f"已出 {done}/{total}"
                    if failed:
                        detail += f"，失败 {failed}"
                else:
                    detail = "正在准备"
            else:
                detail = "排队中" if str(record.status) == "queued" else "正在生成"
            parts.append(f"{self._task_label(record)}（{detail}）")
        if len(records) > 1:
            head = f"本会话还有 {len(records)} 个任务在跑："
        else:
            head = "本会话还有 1 个任务在跑："
        return (
            head + "、".join(parts)
            + "。出完插件会自动发到这个会话，别用 manage_background_exec 或 list_files 去找，"
            "也不要在别的插件重开一单。"
        )

    def _last_task_text(self, record: Any) -> str:
        """没有在途任务时回最近一条结果，避免模型猜「应该已经出图了」。"""
        if record is None:
            return ""
        status = str(getattr(record, "status", "") or "")
        status_text = {
            "succeeded": "成功",
            "partial": "部分完成",
            "failed": "失败",
            "cancelled": "已取消",
            "interrupted": "中断（插件重启时还没做完）",
        }.get(status, status or "状态未知")
        detail = f"本会话最近一条任务：{self._task_label(record)}，{status_text}"
        try:
            payload = json.loads(getattr(record, "result", "") or "{}")
        except Exception:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        media = payload.get("media") or []
        errors = payload.get("partial_errors") or []
        if media and status in ("succeeded", "partial"):
            detail += f"，出了 {len(media)} 张"
        if errors:
            detail += f"，{len(errors)} 张失败"
        error_text = str(getattr(record, "error", "") or "").strip()
        if error_text:
            detail += f"，原因：{error_text[:80]}"
        delivery = str(getattr(record, "delivery_state", "") or "")
        if delivery:
            detail += f"，投递：{_DELIVERY_TEXT.get(delivery, delivery)}"
        return detail + "。照这条事实回答，不要让用户自己翻消息，也不要重新下单。"

    @on.llm_request()
    async def _inject_media_hint(self, event, req: LLMRequest, *_):
        """说明本轮是否带有图片工具可使用的图片。"""
        if not self._ready or not self._feature_on("edit_enabled"):
            return
        # 通知轮的工具已移除，再提示「可以改图」会诱导模型调用不存在的工具。
        if _notification_extra(event):
            return
        await self._reference_elements(event)
        hint = self._media_hint(event)
        if not hint:
            return
        try:
            self._set_user_hint(req, "aiimg_media_hint", hint)
        except Exception as exc:
            logger.debug("[aiimg] 注入图片提示失败：%s", exc)

    @on.llm_request(priority=Priority.LOW)
    async def _prepare_chat_tools(self, event, req: LLMRequest, *_):
        """只裁剪本轮工具副本；注册、权限和任务参数仍按原规则处理。"""
        if not self._ready:
            return
        # 普通轮与通知轮都不借用其他插件的同名媒体实现。
        kira_runtime.drop_foreign_tools(req.tool_set, self, FOREIGN_TOOL_NAMES)
        # 宿主内置插件在 SYS_HIGH 阶段用同名工具覆盖本插件的实现，
        # 摘掉别人的同名工具后要换回自己注册的那份，否则模型看不到这个入口。
        allowed = self._can_use(
            self._user_id(event), self._adapter_name(event), self._group_id(event)
        )
        restored = kira_runtime.restore_owned_tools(
            req.tool_set, self.ctx, self,
            {
                name for name in TOOL_NAMES
                if name in FOREIGN_TOOL_NAMES
                and allowed
                and self._tool_available(name, event)
            },
        )
        if restored:
            logger.debug("[aiimg] 取回被同名工具顶掉的入口：%s", "、".join(sorted(restored)))
        if _notification_extra(event):
            self._notification_tools.restore(event, req, self)
            kira_runtime.sync_request_tools(req)
            return
        self._notification_tools.track_request(event, req)
        text = kira_runtime.current_user_text(event)
        casting_intent = await self._explicit_cast_request(text)
        hidden = {name for name in TOOL_NAMES if not tool_exposure.wants_tool(name, text)}
        config = self._provider_config()
        connectors = []
        for provider in config["providers"]:
            if not isinstance(provider, dict):
                continue
            provider_id = str(provider.get("id") or "").strip()
            label = str(provider.get("name") or "").strip()
            if tool_exposure.mentioned_names(text, (provider_id, label)):
                connectors.append(f"{label}（{provider_id}）" if label and label != provider_id else provider_id)

        browse_presets = tool_exposure.wants_preset_list(text)
        preset_groups = {
            "generate_image": ("generate", "文生图"),
            "edit_image": ("edit", "改图"),
            "generate_video": ("video", "视频"),
        }
        presets = {}
        for name, (kind, _label) in preset_groups.items():
            if name not in hidden:
                names = self._preset_map(kind)
                presets[name] = tuple(names) if browse_presets else tool_exposure.mentioned_names(text, names)

        def project(name: str, parameters: dict) -> tuple[str, dict] | None:
            if name not in ("generate_image", "edit_image") or not isinstance(parameters.get("properties"), dict):
                return None
            return tool_exposure.image_schema(name, parameters, casting_intent=casting_intent)

        visible = kira_runtime.project_owned_tools(req.tool_set, self, hidden, project)
        # 投影只改工具副本，发给上游的 request.tools 仍是旧快照，这里同步一次。
        kira_runtime.sync_request_tools(req)
        lines = [f"{label}：{'、'.join(presets[name])}" for name, (_kind, label) in preset_groups.items()
                 if name in visible and presets.get(name)]
        if lines:
            intro = self._prompts("presets_prompt", "") if browse_presets else ""
            self._set_front_hint(req, "aiimg_presets", "\n".join(filter(None, (
                intro, "点名预设只填名称，插件会展开正文。", *lines,
            ))))

        if not visible.intersection(preset_groups) or not text:
            return
        if not (connectors or generation_planning_mod.has_media_intent(text) or "来一张" in text
                or "generate_video" in visible):
            return
        # 没点名也要给出可用别名，弱模型才知道哪些名字能用、别家工具不能顶替。
        try:
            selection = models_mod.resolve_request_selection(config, text)
        except models_mod.ModelSelectionError:
            # 名称冲突由实际工具返回，不在说明层选一个目标。
            selection = None
        hints: list[str] = []
        if selection is not None and selection.model:
            hints.append(f"本轮点名模型：{selection.model}。直接填 model，不先查表。")
        if connectors:
            hints.append(f"本轮点名连接：{'、'.join(connectors)}。provider 填连接 ID。")
        index_features = [(name, label) for name, (_kind, label) in preset_groups.items() if name in visible]
        if "edit_image" in visible:
            index_features.append(("generate_selfie", "自拍"))
        index = models_mod.model_index_line(models_mod.model_catalog(config), index_features)
        if index:
            hints.append(index)
            hints.append("用户点名的名字不在上面这份名单里时，直接说没有这个模型，不要改用其他插件的生图或视频工具。")
        if hints:
            self._set_front_hint(req, "aiimg_models", "\n".join(hints))

    @staticmethod
    def _set_user_hint(req: LLMRequest, name: str, content: str) -> None:
        """写进最新用户消息的尾部。

        每轮都会变的内容（进度、图片张数）如果放进 system_prompt，上游前缀缓存
        从 system 之后整段失效，等于把整段历史按未命中重新计价。环境事实（模型
        目录、预设、摄影棚、人物库）走 _set_front_hint，写在这条消息的最前面。
        """
        for prompt in req.user_prompt:
            if getattr(prompt, "name", "") == name:
                prompt.content = content
                return
        req.user_prompt.append(
            Prompt(content, name=name, source="aiimg", persist=False)
        )

    # 每轮都会变的环境事实（模型目录、预设、摄影棚、人物库）一律写进最新用户消息，
    # 不写 system：system 一变，上游前缀缓存从 system 之后（含全部历史）整段失效。
    # 框架会把 sessions/chat_env/time 搬到最新用户消息最前面并包上 <system_reminder>，
    # 插件钩子跑在那一步之前，所以插到 user_prompt 开头就落在 time 之后、用户原话之前。
    _FRONT_HINT_ORDER = ("aiimg_models", "aiimg_presets", "aiimg_studio", "aiimg_people")

    @classmethod
    def _set_front_hint(cls, req: LLMRequest, name: str, content: str) -> None:
        """写进最新用户消息的最前面，固定顺序，绝不写 system。"""
        for prompt in req.user_prompt:
            if getattr(prompt, "name", "") == name:
                prompt.content = content
                return
        order = cls._FRONT_HINT_ORDER
        rank = order.index(name) if name in order else len(order)
        index = 0
        for position, prompt in enumerate(req.user_prompt):
            hint_name = getattr(prompt, "name", "")
            if hint_name in order and order.index(hint_name) < rank:
                index = position + 1
        req.user_prompt.insert(index, Prompt(content, name=name, source="aiimg", persist=False))

    # -- 摄影棚 ----------------------------------------------------------
    # 用户原话里明确点了素材，就算随机开关关着也照抽一次；
    # 开关只管「插件要不要自己决定」，不管「用户已经点名要抽」。
    _STUDIO_ROLL_WORDS = ("抽", "随机", "随便挑", "随便来", "挑一", "挑几", "选一", "选几")
    _STUDIO_ROLL_TARGETS = (
        "衣柜", "素材", "摄影棚", "穿搭", "衣服", "服装", "发型", "场景",
        "风格", "样子", "套",
    )

    @staticmethod
    def _studio_roll_requested(text: str) -> bool:
        """用户原话是否明确要一套素材，例如「从衣柜抽十套穿来」。"""
        body = str(text or "")
        if not body:
            return False
        if not any(word in body for word in AIImagePlugin._STUDIO_ROLL_WORDS):
            return False
        return any(word in body for word in AIImagePlugin._STUDIO_ROLL_TARGETS)

    def _studio_batch_roll(self, text: str) -> bool:
        """多张出图时是否逐张重抽素材：随机开着，或用户明确要求抽。"""
        return self._studio_random_on() or self._studio_roll_requested(text)

    def _studio_random_on(self) -> bool:
        """开关位于素材库设置卡中，默认关闭，需主动开启。"""
        value = self._cfg("section_studio", "random_enabled")
        if value is None:
            return False
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("1", "true", "yes", "on")

    def _studio_library(self) -> studio_mod.StudioLibrary | None:
        if not self._ready or self._data_dir is None:
            return None
        if self._studio is None:
            self._studio = studio_mod.StudioLibrary(self._data_dir)
        return self._studio

    def _cast_labels(self, people: Any) -> list[str]:
        """用户实际称呼每个出镜人物的用词。"""
        labels: list[str] = []
        for name in people or []:
            text = str(name or "").strip()
            if not text:
                continue
            if text == "self":
                labels.extend(["你自己", "self", "你"])
            elif text == "me":
                labels.extend(["我自己", "me", "我"])
            else:
                labels.append(text)
        return labels

    def _studio_block(
        self, text: str, people: Any, look: Any, *, edit_original: bool = False,
        roll_picture: bool = False, categories: frozenset[str] | None = None,
        user_text: str = "",
    ) -> tuple[str, list[dict[str, Any]], list[tuple[Path, str]]]:
        """将用户点名的素材整理为两个短段落。

        图片单独传递并成为参考图，此处的块只承载文字。
        没有自己的图片的片段
        在此处不贡献内容。
        """
        library = self._studio_library()
        if library is None:
            return "", [], []
        try:
            items = library.items()
        except Exception as exc:
            logger.warning("[aiimg] 摄影棚素材读不出来：%s", exc)
            return "", [], []
        if not items:
            return "", [], []
        body = str(text or "")
        raw_people = [people] if isinstance(people, str) else list(people or [])
        names = [str(name).strip() for name in raw_people if str(name).strip()]
        cast = self._cast_labels(names)
        # 单人只有一个称呼，别名会把 compose_block 的「唯一人物」兜底顶掉，
        # 抽中的发型/衣服/动作就会掉进「画面设定」。单人只留最自然的那一个。
        if len(names) == 1:
            cast = cast[:1]
        scanned = studio_mod.find_mentions(body, items, edit_original=edit_original)
        chosen = studio_mod.pick_by_name(items, look or ())
        merged = studio_mod.merge_mentions(scanned, chosen)
        # 画面里没有人时，发型/衣服/动作这些人物级素材抽了也没处放；
        # 只让场景、画风、物品、机位继续由原话点名，不再随机补人物描述。
        # 用户点名要抽时不受开关限制；画面里没有人物就只抽画面层素材，
        # 免得把发型、衣服塞进一个没有人的画面。roll_picture 只给多张文生图用。
        # Generated batch text must not override an explicit allowlist.
        requested = self._studio_roll_requested(body if categories is None else user_text)
        allow = requested or (
            (categories is None or bool(categories)) and self._studio_random_on() and (bool(cast) or roll_picture)
        )
        if not edit_original and allow:
            # 明确要抽时不再按关键词避让「场景」「穿」这类分类词，
            # 否则「抽个场景」「抽套穿来」会把自己想要的那类屏蔽掉。
            merged = [
                *merged,
                *self._studio_roll(
                    items, "" if requested else body, merged, picture_only=not cast,
                    categories=None if requested else categories,
                ),
            ]
        if not merged:
            return "", [], []
        block, trace = studio_mod.compose_block(
            merged, text=body, cast=cast
        )
        if trace:
            logger.debug(
                "[aiimg] 摄影棚素材：%s",
                "、".join(str(row.get("name") or "") for row in trace),
            )
        return block, trace, self._studio_images(library, merged)

    def _studio_chances(self) -> dict[str, int]:
        """每次抽取时只读取一遍各分类概率。"""
        section = self._cfg("section_studio", default={})
        return dice_mod.chances(section if isinstance(section, dict) else {})

    def _studio_roll(
        self, items: list[studio_mod.Fragment], text: str, merged: Any, *,
        picture_only: bool = False, categories: frozenset[str] | None = None,
    ) -> list[studio_mod.Mention]:
        """为本张图片重新抽取，可取任意类别中的一个或全部。

        用户已经指定的类别保持不动，随机抽取不覆盖明确要求。
        这里出错时，只会失去图片的额外素材，
        不会让图片任务本身失败。
        """
        skip = {hit.item.category for hit in merged}
        if categories is not None:
            skip.update(set(studio_mod.CATEGORIES) - categories)
        if picture_only:
            # 画面里没有人物时，人物层素材抽了也无处落脚。
            skip |= set(studio_mod.PERSON_LEVEL)
        try:
            picked = dice_mod.Dice(self._data_dir).roll(
                items,
                chances=self._studio_chances(),
                text=text,
                skip=skip,
            )
        except Exception as exc:
            logger.warning("[aiimg] 随机素材抽不出来，这一张不用素材：%s", exc)
            return []
        return [
            studio_mod.Mention(item=item, start=-1, end=-1, rolled=True)
            for item in picked
        ]

    @staticmethod
    def _studio_images(
        library: studio_mod.StudioLibrary, mentions: Any
    ) -> list[tuple[Path, str]]:
        """点名片段携带的图片，每张保留对应角色。"""
        images: list[tuple[Path, str]] = []
        seen: set[Path] = set()
        for mention in mentions:
            item = mention.item
            if not (item.use_image and item.has_image):
                continue
            path = library.resolve_image(item.image)
            if path is None or path in seen:
                continue
            seen.add(path)
            role = studio_mod.CATEGORY_ROLES.get(item.category, "subject")
            images.append((path, role))
        return images

    @on.llm_request()
    async def _inject_studio_index(self, event, req: LLMRequest, *_):
        """只在用户主动想查看素材时附一行目录，不干预普通自拍的自动抽取。"""
        if not self._ready or _notification_extra(event):
            return
        if not tool_exposure.wants_tool("studio_list", kira_runtime.current_user_text(event)):
            return
        library = self._studio_library()
        if library is None:
            return
        try:
            line = studio_mod.index_line(library.items(), show_names=True)
        except Exception as exc:
            logger.warning("[aiimg] 摄影棚索引生成失败：%s", exc)
            return
        if line:
            self._set_front_hint(req, "aiimg_studio", line)

    @on.llm_request()
    async def _inject_people_index(self, event, req: LLMRequest, *_):
        """提到合影、人物库，或原话点名库里的人时附一行名单，让模型知道能用谁。"""
        if not self._ready or _notification_extra(event):
            return
        try:
            names = self._person_library().all_names()
        except Exception as exc:
            logger.warning("[aiimg] 人物库名单读取失败：%s", exc)
            return
        if not names:
            return
        text = kira_runtime.current_user_text(event)
        if not tool_exposure.needs_people_names(text) and not tool_exposure.mentioned_names(text, names):
            return
        line = people_mod.index_line(names)
        if line:
            self._set_front_hint(req, "aiimg_people", line)

    @on.llm_request(priority=Priority.LOW)
    async def _hide_builtin_media_tags(self, event, req, tag_set, *_):
        """从框架内置标签接管图片或视频生成。

        在内置插件完成标签注册、其他插件替换各自 img 标签后运行，
        所以只移除仍保持原样的
        内置标签实例。
        """
        if not self._compat("replace_builtin_media", True):
            return
        get_all = getattr(tag_set, "get_all", None)
        unregister = getattr(tag_set, "unregister", None)
        if get_all is None or unregister is None:
            return
        tags = list(get_all() or [])
        get_all_root = getattr(tag_set, "get_all_root", None)
        if get_all_root is not None:
            tags.extend(get_all_root() or [])
        grouped: dict[str, list[Any]] = {}
        for tag in tags:
            name = getattr(tag, "name", "")
            if name in _BUILTIN_MEDIA_TAGS:
                grouped.setdefault(name, []).append(tag)
        removable = [
            name
            for name, items in grouped.items()
            if self._can_replace_builtin_tag(name)
            and all(_is_builtin_media_tag(tag) for tag in items)
        ]
        if "selfie" in removable and await self._persona_reference() is None:
            # 没有人格照片时，本插件无法提供自拍能力，因此保留
            # 内置标签，不承诺必然失败的能力。
            removable.remove("selfie")
        if not removable:
            return
        try:
            unregister(*removable)
        except Exception as exc:
            logger.debug("[aiimg] 摘除框架自带媒体标签失败：%s", exc)
            return
        if not self._builtin_tags_logged:
            self._builtin_tags_logged = True
            logger.info(
                "[aiimg] 已接管框架自带的媒体标签：%s",
                ", ".join(sorted(removable)),
            )

    # ------------------------------------------------------------------
    # Web 管理界面
    # ------------------------------------------------------------------

    @register.page(
        "/aiimg",
        auth=True,
        menu=PageMenu(label={"zh": "AI 生图"}, icon="Picture", order=100),
    )
    def page_dashboard(self):
        return PluginPage.from_folder("./web")

    def _status_payload(self) -> dict:
        registry = self._registry
        queue = self._queue.snapshot() if self._queue else {}
        queue.pop("recent", None)
        gallery = self._gallery.stats() if self._gallery else {}
        if self._gallery is not None:
            gallery["encoding_version"] = self._gallery.encoding_version()
        providers = registry.list_settings() if registry else []
        # 状态接口会被仪表盘轮询；和 /aiimg/config 一样，
        # 密钥只能以掩码形式从此接口返回。
        providers = settings_mod.mask_providers({"providers": providers}).get(
            "providers", []
        )
        return {
            "ready": self._ready,
            "version": _plugin_version(),
            "providers": providers,
            "image_providers": registry.image_provider_ids() if registry else [],
            "video_providers": registry.video_provider_ids() if registry else [],
            "provider_errors": registry.validate() if registry else [],
            "queue": queue,
            "gallery": gallery,
            "startup_error": self._startup_error,
        }

    @register.api(method="GET", path="/aiimg/status", auth=True, summary="插件状态")
    async def api_status(self):
        return self._status_payload()

    @register.api(method="GET", path="/aiimg/metrics", auth=True, summary="服务商健康与延迟")
    async def api_metrics(self, payload: dict | None = None):
        return {
            "providers": self._stats.snapshot(),
            "concurrency": {
                provider_id: limit for provider_id, (limit, _sem) in self._limiters.items()
            },
            "generated_at": int(time.time()),
        }

    def _config_panel(self, cfg: dict) -> dict:
        """只缓存一份已脱敏的表单与模型目录，不保存原配置或实时数值。"""
        revision = settings_mod.revision(cfg)
        available = self._catalog_available()
        try:
            stat = settings_mod.SCHEMA_PATH.stat()
        except OSError:
            cache_key = None
        else:
            cache_key = (
                revision, None if available is None else frozenset(available),
                stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
            )
        cached = self._config_panel_cache
        if cache_key is not None and cached is not None and cached[0] == cache_key:
            return copy.deepcopy(cached[1])
        try:
            merged = settings_mod.with_defaults(cfg)
        except Exception:
            # 坏配置仍按原样展示；本次降级结果不进缓存，下次可以重试。
            logger.exception("[aiimg] 配置读进来后补默认值失败，先用原始内容")
            merged = dict(cfg or {})
            cache_key = None
        templates = settings_mod.template_catalog()
        payload = {
            "revision": revision,
            "config": settings_mod.mask_providers(merged),
            "sections": settings_mod.sections(),
            "templates": templates,
            "fields": settings_mod.field_meta(),
            "provider_defaults": {
                template["key"]: settings_mod.provider_defaults(template["key"])
                for template in templates
            },
            "required": {
                template["key"]: list(
                    settings_mod.REQUIRED_FIELDS.get(template["key"], ())
                )
                for template in templates
            },
            "features": [
                {"key": key, **settings_mod.FEATURE_LABELS.get(key, {})}
                for key in settings_mod.IMPORT_FEATURES
            ],
            **self._model_metadata_for(cfg, available),
        }
        if cache_key is not None:
            self._config_panel_cache = (cache_key, copy.deepcopy(payload))
        return payload

    @register.api(method="GET", path="/aiimg/config", auth=True, summary="读取全部配置")
    async def api_config(self, lite: bool = False):
        manager = getattr(self.ctx, "plugin_mgr", None)
        try:
            cfg = (
                kira_runtime.KiraPluginConfig(lambda: manager, PLUGIN_ID).get_config()
                if manager is not None
                else (self.plugin_cfg or {})
            )
        except Exception:
            cfg = self.plugin_cfg or {}
        payload = self._config_panel(cfg)
        upload_queue.editable_config(payload["config"], cfg)
        payload.update(notes=[], status={})
        if lite:
            # 页面先用此数据渲染，再请求实时数值。
            return payload
        try:
            payload["notes"] = settings_mod.warnings(cfg)
        except Exception:
            logger.exception("[aiimg] 配置提示生成失败")
        try:
            payload["status"] = self._status_payload()
        except Exception:
            logger.exception("[aiimg] 状态汇总失败")
        return payload

    @register.api(method="GET", path="/aiimg/tams/balance", auth=True, summary="查询 TAMS 官方余额")
    async def api_tams_balance(self, provider: str = "", refresh: bool = False):
        registry = self._registry
        provider_id = str(provider or "").strip()
        settings = registry.get_settings(provider_id) if registry else None
        if settings is None or settings.template_key != "tensorart_tams":
            return {"ok": False, "error": "请选择已保存的 TAMS 服务商"}
        try:
            backend = registry.get_backend(provider_id)
            snapshot = await backend.account_balance(force=refresh)
        except Exception:
            # 绝不回显可能含有账号凭据的外部异常。
            return {"ok": False, "error": "官方余额查询未完成，请刷新后重试"}
        return {"ok": not bool(snapshot.get("error")), "provider": provider_id, **snapshot}

    @register.api(method="POST", path="/aiimg/provider_keys", auth=True, summary="读取服务商完整密钥")
    async def api_provider_keys(self, payload: dict):
        """按需把一把服务商的密钥交给设置页，供眼睛按钮显示完整值。"""
        data = payload if isinstance(payload, dict) else {}
        provider_id = str(data.get("id") or "").strip()
        if not provider_id:
            return {"ok": False, "error": "缺少服务商 ID"}
        # 完整密钥是敏感操作：记下这次读取（只记连接 ID 和数量，不记密钥本身），
        # 便于事后核对是否有人或脚本在批量取钥。
        logger.warning(
            "[aiimg] 设置页读取服务商 %s 的完整密钥（审计）", provider_id
        )
        for provider in (self.plugin_cfg or {}).get("providers") or []:
            if not isinstance(provider, dict):
                continue
            if str(provider.get("id") or "").strip() != provider_id:
                continue
            keys = [
                str(key).strip()
                for key in (provider.get("api_keys") or [])
                if str(key).strip()
            ]
            return {"ok": True, "id": provider_id, "keys": keys}
        return {"ok": False, "error": "没有这个服务商"}

    @staticmethod
    def _merge_config(current: dict, incoming: dict) -> dict:
        """将一个页面的修改合并进已保存配置。

        各配置区的字典按字段合并，避免保存连接页清空队列页；
        其余内容整体替换。
        """
        merged = dict(current or {})
        for key, value in (incoming or {}).items():
            existing = merged.get(key)
            if key.startswith("section_") and isinstance(value, dict) and isinstance(existing, dict):
                section = dict(existing)
                section.update(value)
                merged[key] = section
            else:
                merged[key] = value
        return merged

    @staticmethod
    def _model_discovery_origin(value: str) -> str:
        try:
            parts = urlsplit(str(value or ""))
            scheme = parts.scheme.lower()
            host = (parts.hostname or "").lower()
            if scheme not in {"http", "https"} or not host or parts.username or parts.password:
                return ""
            port = parts.port or (443 if scheme == "https" else 80)
            host = f"[{host}]" if ":" in host else host
            return f"{scheme}://{host}:{port}"
        except (ValueError, TypeError):
            return ""

    @staticmethod
    def _provider_transport_origins(provider: dict) -> set[str]:
        return {
            value for field in ("base_url", "server_url", "full_generate_url", "full_edit_url")
            if (value := AIImagePlugin._model_discovery_origin(str(provider.get(field) or "")))
        }

    @staticmethod
    def _provider_has_credential_mask(provider: dict) -> bool:
        def masked(value: Any, *, secret: bool = False, depth: int = 0) -> bool:
            if depth > 68:
                raise ValueError("连接参数嵌套过深")
            if isinstance(value, str):
                return secret and settings_mod._KEY_MASK in value
            if isinstance(value, list):
                return any(masked(item, secret=secret, depth=depth + 1) for item in value)
            if isinstance(value, dict):
                field_secret = settings_mod._tams_secret_field(value.get("fieldName", ""))
                return any(masked(item, secret=secret or settings_mod._tams_secret_field(key) or key == "fieldValue" and field_secret, depth=depth + 1)
                           for key, item in value.items())
            return False
        return (
            masked(provider.get("api_keys"), secret=True)
            or masked(provider.get("balance_login_token"), secret=True)
            or masked(settings_mod._tams_object(provider.get("tams")))
        )

    @staticmethod
    def _restore_context_for_bindings(incoming: dict, current: dict, bindings: Any) -> dict:
        """将改名草稿绑定到唯一已保存的所属连接；不持久化映射。"""
        rows = incoming.get("providers")
        if not isinstance(bindings, dict) or len(bindings) > 50 or not isinstance(rows, list):
            raise ValueError("provider_bindings只能随服务商列表提交，且必须是最多50项的映射")
        if any(not isinstance(key, str) or not isinstance(value, str) or not key or not value or key in {"__proto__", "prototype", "constructor"}
               for key, value in bindings.items()):
            raise ValueError("服务商保存绑定格式不对")
        incoming_rows = {str(row.get("id") or "").strip(): row for row in rows if isinstance(row, dict)}
        saved_rows = {str(row.get("id") or "").strip(): row for row in current.get("providers", []) if isinstance(row, dict)}
        used: set[str] = set()
        for target, source in bindings.items():
            if target not in incoming_rows or source not in saved_rows:
                raise ValueError("服务商保存绑定指向不存在的原连接或草稿")
            if source in used:
                raise ValueError("同一原连接不能绑定到多个草稿")
            used.add(source)
        # A 与 B 直接互换时两边的新 ID 都已被占用，要先说清「先改临时名」，
        # 不能再报成普通的「ID 已被占用」，否则用户不知道该分两步改。
        cycle_message = models_mod.rename_cycle_message(bindings)
        if cycle_message:
            raise ValueError(cycle_message)
        for target, source in bindings.items():
            if target in saved_rows and target != source:
                raise ValueError("新的连接ID已被另一个已保存账户占用")
            if target != source and source in incoming_rows:
                raise ValueError("改名后的原连接不能同时保留为另一个草稿")
            if target != source and AIImagePlugin._provider_has_credential_mask(incoming_rows[target]):
                before = AIImagePlugin._provider_transport_origins(saved_rows[source])
                after = AIImagePlugin._provider_transport_origins(incoming_rows[target])
                if not before or before != after:
                    raise ValueError("连接改名且地址变化时不能搬运原凭据掩码，请明确填写新凭据")
        if not bindings:
            return current
        context = copy.deepcopy(current)
        renamed = {source: target for target, source in bindings.items()}
        for owner in context.get("providers", []):
            if isinstance(owner, dict) and str(owner.get("id") or "").strip() in renamed:
                owner["id"] = renamed[str(owner.get("id") or "").strip()]
        return context

    @register.api(method="GET", path="/aiimg/config/video_test", auth=True, summary="读取视频验收参数")
    async def api_video_test_config(self, provider: str = ""):
        from fastapi import HTTPException

        manager = getattr(self.ctx, "plugin_mgr", None)
        if manager is None:
            raise HTTPException(503, "插件管理器没有连接，暂时不能读取配置")
        current = kira_runtime.KiraPluginConfig(lambda: manager, PLUGIN_ID).get_config()
        try:
            parameters = settings_mod.video_test_parameters(current, provider)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"revision": settings_mod.revision(current), "provider": provider, "parameters": parameters}

    @register.api(method="PUT", path="/aiimg/config/video_test", auth=True, summary="仅保存视频验收参数")
    async def api_save_video_test_config(self, payload: dict):
        from fastapi import HTTPException

        manager = getattr(self.ctx, "plugin_mgr", None)
        if manager is None:
            raise HTTPException(503, "插件管理器没有连接，暂时不能保存配置")
        if not isinstance(payload, dict) or set(payload) != {"revision", "provider", "parameters"}:
            raise HTTPException(422, "视频验收只接受版本、服务商 ID 和视频参数")
        async with self._config_lock:
            current = kira_runtime.KiraPluginConfig(lambda: manager, PLUGIN_ID).get_config()
            if payload["revision"] != settings_mod.revision(current):
                raise HTTPException(409, "配置已经在别处改过了，刷新页面再试")
            if (self._store and self._store.count_active()) or self._recovery_tasks:
                raise HTTPException(409, "还有任务在跑，暂时不能保存视频验收配置")
            provider = payload["provider"]
            try:
                config = settings_mod.apply_video_test_parameters(current, provider, payload["parameters"])
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            if config is not current:
                current, _ = await self._persist_config(manager, config)
            return {
                "revision": settings_mod.revision(current), "provider": provider,
                "parameters": settings_mod.video_test_parameters(current, provider),
            }

    async def _persist_config(self, manager, config: dict) -> tuple[dict, object]:
        """优先原地保存，避免宿主热重建插件把在跑的任务停掉。

        宿主 update_plugin_config 保存后必定 init_plugin，旧实例 terminate 会清空队列；
        原地保存直接把新配置写盘并同步内存，再热应用连接表与限额，任务继续跑。
        拿不到宿主结构时回退到热重建，行为与旧版一致。
        """
        config_port = kira_runtime.KiraPluginConfig(lambda: manager, PLUGIN_ID)
        if config_port.save_without_reload(config):
            self.plugin_cfg = config
            await self._apply_config()
            logger.info("[aiimg] 配置已原地保存并生效；在跑的任务继续，新任务用新配置")
            return self.plugin_cfg, self
        updated = await config_port.update_config(config)
        self.plugin_cfg = updated if isinstance(updated, dict) else config
        try:
            live = config_port.current_plugin()
        except Exception:
            live = None
        if live is not None and live is not self:
            return getattr(live, "plugin_cfg", None) or self.plugin_cfg, live
        await self._apply_config()
        return self.plugin_cfg, self

    @register.api(method="PUT", path="/aiimg/config", auth=True, summary="保存全部配置")
    async def api_save_config(self, payload: dict):
        from fastapi import HTTPException

        manager = getattr(self.ctx, "plugin_mgr", None)
        if manager is None:
            raise HTTPException(503, "插件管理器没有连接，暂时不能保存配置")
        data = payload if isinstance(payload, dict) else {}
        async with self._config_lock:
            try:
                current = kira_runtime.KiraPluginConfig(lambda: manager, PLUGIN_ID).get_config()
            except Exception:
                current = self.plugin_cfg or {}
            if str(data.get("revision") or "") != settings_mod.revision(current):
                logger.warning(
                    "[aiimg] 保存配置被拒：revision 不匹配（页面 %s / 当前 %s）",
                    str(data.get("revision") or "")[:12] or "-",
                    settings_mod.revision(current)[:12],
                )
                raise HTTPException(409, "配置已经在别处改过了，刷新页面再试")
            active = self._store.count_active() if self._store else 0
            if active and not data.get("allow_reload"):
                logger.warning("[aiimg] 保存配置被拒：还有 %d 个任务在跑", active)
                raise HTTPException(
                    409,
                    f"还有 {active} 个任务在跑，新设置会立刻生效、不会打断这些任务",
                )
            try:
                submitted = data.get("config")
                incoming = submitted if isinstance(submitted, dict) else {}
                if "provider_bindings" in incoming:
                    raise ValueError("provider_bindings是本次保存绑定，不能放入配置")
                context = self._restore_context_for_bindings(incoming, current, data["provider_bindings"]) if "provider_bindings" in data else current
                incoming = settings_mod.restore_keys(incoming, context)
                logger.info("[aiimg] 保存配置：页面上的掩码密钥已换回本机保存的密钥")
                merged = self._merge_config(current, incoming)
                # 按范围校验：本次提交带 chains 才严格；只改服务商时保留旧链里暂时失效的项。
                strict_chains = "chains" in incoming
                merged, moved_refs = models_mod.migrate_config_refs(
                    current, incoming, merged, data.get("provider_bindings"),
                )
                if moved_refs:
                    logger.info("[aiimg] 保存配置：%d 处链路或同名顺序的引用跟着改名更新", moved_refs)
                config = settings_mod.normalize(
                    merged, credential_check=models_mod.credential_check_for_config(current),
                    strict_chains=strict_chains,
                )
            except ValueError as exc:
                logger.warning("[aiimg] 配置校验失败：%s", exc)
                raise HTTPException(422, str(exc)) from exc
            logger.info(
                "[aiimg] 保存配置：页=%s 服务商 %d 家 链路 %d 条 变更字段 %s",
                ",".join(sorted(key for key in incoming if str(key).startswith("section_"))) or "-",
                len(config.get("providers") or []),
                len(config.get("chains") or {}),
                ",".join(sorted(
                    field
                    for key, value in incoming.items()
                    if isinstance(value, dict) and str(key).startswith("section_")
                    for field in value
                ))[:300] or "-",
            )
            config_now, live = await self._persist_config(manager, config)
            status = live._status_payload() if hasattr(live, "_status_payload") else self._status_payload()
            return {
                "revision": settings_mod.revision(config_now),
                "config": upload_queue.editable_config(
                    settings_mod.mask_providers(settings_mod.with_defaults(config_now)), config_now,
                ),
                "status": status,
                "notes": settings_mod.warnings(config_now),
                **(live._model_metadata(config_now) if hasattr(live, "_model_metadata") else self._model_metadata(config_now)),
            }

    def _saved_provider_for(self, root: str, provider_id: str = "") -> dict[str, Any] | None:
        """按 ID 选择已保存的所属连接，或接受唯一匹配且同源的旧式请求。"""
        providers = [row for row in self._provider_config()["providers"] if isinstance(row, dict)]
        if provider_id:
            exact = [row for row in providers if str(row.get("id") or "") == provider_id]
            if exact:
                return exact[0]
            folded = [row for row in providers if str(row.get("id") or "").casefold() == provider_id.casefold()]
            return folded[0] if len(folded) == 1 else None
        wanted = self._model_discovery_origin(root)
        matches = [row for row in providers if wanted and wanted in self._provider_transport_origins(row)]
        return matches[0] if len(matches) == 1 else None

    @register.api(method="POST", path="/aiimg/models", auth=True, summary="按接口地址拉取模型列表")
    async def api_fetch_models(self, payload: dict):
        from fastapi import HTTPException

        data = payload if isinstance(payload, dict) else {}
        if any(data.get(key) is not None and not isinstance(data.get(key), str) for key in ("provider", "base_url", "server_url", "api_key")):
            raise HTTPException(400, "模型目录请求的连接、地址和Key必须是文本")
        provider_id = str(data.get("provider") or "").strip()
        base_url = str(data.get("base_url") or "").strip()
        server_url = str(data.get("server_url") or "").strip()
        root = base_url or server_url
        if not root:
            raise HTTPException(400, "先填好接口地址再获取模型")
        saved = self._saved_provider_for(root, provider_id)
        api_key = str(data.get("api_key") or "").strip()
        try:
            settings_mod._reject_corrupted_key_mask(api_key)
        except ValueError as exc:
            raise HTTPException(400, "凭据掩码编码有误，请刷新设置或填写完整Key") from exc
        # 只有要借用已保存凭据（留空或只给掩码）时才必须对上一条已保存连接；
        # 新连接直接填完整 Key 不必先保存，否则页面上的「获取模型名」永远走不通。
        borrowed = not api_key or settings_mod._KEY_MASK in api_key
        if borrowed:
            if provider_id and saved is None:
                if not api_key:
                    raise HTTPException(400, "先填好API Key再获取模型")
                raise HTTPException(400, "指定的已保存连接不存在，请刷新设置")
            requested_origin = self._model_discovery_origin(root)
            if saved is None:
                raise HTTPException(400, "请明确已保存连接，或为此地址填写完整API Key")
            if not requested_origin or requested_origin not in self._provider_transport_origins(saved):
                raise HTTPException(400, "此地址不是原连接来源，不能恢复它的凭据掩码")
            raw_keys = saved.get("api_keys") or []
            if isinstance(raw_keys, str):
                raw_keys = raw_keys.splitlines()
            stored = list(dict.fromkeys(str(key).strip() for key in raw_keys if isinstance(key, str) and key.strip()))
            if api_key:
                matches = [key for key in stored if settings_mod.mask_key(key) == api_key]
                if len(matches) != 1:
                    raise HTTPException(400, "此连接的Key掩码无法唯一恢复，请明确填写完整Key")
                api_key = matches[0]
            elif stored:
                api_key = stored[0]
        if not api_key:
            raise HTTPException(400, "先填好API Key再获取模型")
        try:
            before_check = models_mod.credential_check_for_config(
                self._current_credential_config(), extra_values=(api_key,),
            )
        except ValueError as exc:
            raise HTTPException(400, "连接配置无法安全生成模型目录，请先修正参数") from exc
        url = root.rstrip("/") + "/models"
        policy = self._fetch_policy()
        draft_origin = origin(root)
        if draft_origin:
            policy = replace(policy, trusted_origins=policy.trusted_origins | frozenset({draft_origin}))
        try:
            await ensure_url_allowed(url, policy)
        except ValueError as exc:
            raise HTTPException(400, "接口地址不允许访问，请检查地址与网络限制") from exc
        headers = {"Authorization": f"Bearer {api_key}"}
        try:
            timeout = aiohttp.ClientTimeout(total=30)
            session = await current_session()
            async with session.get(url, headers=headers, timeout=timeout, allow_redirects=False) as resp:
                if resp.status != 200:
                    raise HTTPException(502, f"接口返回 {resp.status}，检查地址和密钥")
                reader = getattr(getattr(resp, "content", None), "iter_chunked", None)
                if callable(reader):
                    buffer = bytearray()
                    async for chunk in reader(64 * 1024):
                        buffer.extend(chunk)
                        if len(buffer) > 1024 * 1024:
                            raise HTTPException(502, "模型目录响应超过1 MiB")
                    text = buffer.decode(getattr(resp, "charset", None) or "utf-8")
                else:
                    # 测试或服务适配器可能仅提供文本；解析结果仍须限制大小。
                    text = await resp.text()
                    if len(text.encode("utf-8")) > 1024 * 1024:
                        raise HTTPException(502, "模型目录响应超过1 MiB")
                body = json.loads(text)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(502, "获取模型失败，请检查接口地址、网络和凭据") from exc
        try:
            after_check = models_mod.credential_check_for_config(
                self._current_credential_config(), extra_values=(api_key,),
            )
        except ValueError as exc:
            raise HTTPException(400, "连接配置无法安全生成模型目录，请先修正参数") from exc
        models: list[str] = []
        seen: set[str] = set()
        items = body.get("data") or body.get("models") or [] if isinstance(body, dict) else body
        if isinstance(items, list):
            for item in items:
                value = item.get("id") or item.get("name") if isinstance(item, dict) else item
                if isinstance(value, bool) or not isinstance(value, (str, int)):
                    continue
                name = str(value).strip()
                if not name or len(name) > 256 or any(ord(c) < 32 or ord(c) == 127 for c in name):
                    continue
                try:
                    before_check(name)
                    after_check(name)
                except ValueError:
                    continue
                if name not in seen:
                    models.append(name)
                    seen.add(name)
                if len(models) >= 1000:
                    break
        return {"models": models}

    @register.api(method="POST", path="/aiimg/tasks/cancel", auth=True, summary="取消任务")
    async def api_cancel_task(self, payload: dict):
        if not self._queue:
            return {"ok": False, "error": "插件未就绪"}
        data = payload if isinstance(payload, dict) else {}
        ok = await self._queue.cancel(str(data.get("task_id") or ""))
        return {"ok": ok}

    def _update_video_recovery(self, task_id: str, state: str, *, result: dict | None = None, **facts) -> None:
        record = self._store.get(task_id)
        if record is None:
            return
        recovery = dict(record.extra.get("video_recovery") or {})
        recovery.update(facts)
        recovery["state"] = state
        self._store.patch(task_id, extra={"video_recovery": recovery}, result=result)

    def _video_recovery_done(self, task_id: str, task: asyncio.Task) -> None:
        if self._recovery_tasks.get(task_id) is task:
            self._recovery_tasks.pop(task_id, None)
        if not task.cancelled():
            error = task.exception()
            if error is not None:
                logger.error("[aiimg] 任务 %s 补取收尾失败：%s", task_id, type(error).__name__)

    async def _recover_and_send_video(self, task_id: str, job_id: str, backend: Any) -> None:
        path: Path | None = None
        registered = False
        sending = False

        def mark_registered() -> None:
            nonlocal registered
            registered = True

        try:
            record = self._store.get(task_id)
            self._update_video_recovery(task_id, "querying")
            async with self._provider_slot(record.provider):
                video = await backend.recover_video(job_id)
                self._update_video_recovery(task_id, "downloading")
                path = await self._download_video(video.url, record.provider)
            path = await self._gallery.register_video(
                path, provider_id=record.provider, model=video.model, size=record.size,
                sid=record.sid, task_id=record.task_id, prompt=record.prompt,
                on_registered=mark_registered, batch_id=record.task_id,
            )
            registered = True
            try:
                result = json.loads(record.result or "{}")
            except (TypeError, ValueError):
                result = {}
            if not isinstance(result, dict):
                result = {}
            result.update(kind="video", media=[str(path)], size=record.size)
            self._update_video_recovery(task_id, "downloaded", result=result, media=[str(path)])
            try:
                # 记忆登记同步返回引用列表，不把已成功登记误当成异步失败。
                self._remember_media([path], record=record, kind="video", prompt=record.prompt)
            except Exception as exc:
                logger.warning("[aiimg] 任务 %s 补取视频记忆登记失败：%s", task_id, type(exc).__name__)
            self._update_video_recovery(task_id, "sending", send_started_at=int(time.time()))
            sending = True
            report = await self._send_media(record.sid, [Video(file=str(path))], video_url=video.url, task_id=task_id)
            self._record_delivery(record, report)
            state = "unknown" if getattr(report, "unknown", False) else "sent" if bool(report) else "failed"
            self._update_video_recovery(
                task_id, state, finished_at=int(time.time()),
                delivery_attempts=int(getattr(report, "attempts", 0) or 0),
            )
            logger.info("[aiimg] 任务 %s 原视频补取投递：%s", task_id, state)
        except asyncio.CancelledError:
            state = "unknown" if sending else "interrupted"
            if sending:
                self._store.set_delivery(task_id, "unknown")
            self._update_video_recovery(task_id, state, finished_at=int(time.time()))
            raise
        except Exception as exc:
            state = "unknown" if sending else "failed"
            if sending:
                self._store.set_delivery(task_id, "unknown")
            self._update_video_recovery(
                task_id, state, finished_at=int(time.time()),
                error="原视频补取未完成；不会重新生成或自动补发（" + type(exc).__name__ + "）",
            )
        finally:
            if path is not None and not registered:
                path.unlink(missing_ok=True)

    @register.api(method="GET", path="/aiimg/tasks/recover_video", auth=True, summary="原视频补取状态")
    async def api_video_recovery(self, task_id: str = ""):
        record = self._store.get(task_id) if self._store is not None and self._ready else None
        if record is None:
            return {"ok": False, "error": "插件未就绪或任务不存在"}
        recovery = dict(record.extra.get("video_recovery") or {})
        recovery.pop("owner", None)
        return {
            "ok": True, "task_id": task_id, "generation_status": record.status,
            "delivery_state": record.delivery_state, "recovery": recovery,
        }

    @register.api(method="POST", path="/aiimg/tasks/recover_video", auth=True, summary="补取并投递原视频")
    async def api_recover_video(self, payload: dict):
        if not self._ready or self._terminating or self._store is None or self._gallery is None:
            return {"ok": False, "error": "插件未就绪或正在停止"}
        data = payload if isinstance(payload, dict) else {}
        task_id, job_id, request_id = (str(data.get(key) or "") for key in ("task_id", "job_id", "request_id"))
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", task_id) or not re.fullmatch(r"[0-9]{1,32}", job_id):
            return {"ok": False, "error": "请填写有效的原任务 ID"}
        if not re.fullmatch(r"[A-Za-z0-9_-]{8,80}", request_id):
            return {"ok": False, "error": "请提供固定的补取请求 ID"}
        record = self._store.get(task_id)
        if record is None or record.kind != "generate_video" or not record.sid:
            return {"ok": False, "error": "原视频任务或原会话不存在"}
        adapter = record.sid.split(":", 1)[0]
        if not self._can_use(record.user_id, adapter):
            return {"ok": False, "error": "原任务用户当前无权使用插件"}
        recovery = record.extra.get("video_recovery")
        if recovery is not None:
            if recovery.get("job_id") == job_id and recovery.get("request_id") == request_id:
                return await self.api_video_recovery(task_id)
            return {"ok": False, "error": "该任务已有补取记录，不会重复投递"}
        if record.status != "failed" or record.delivery_state in ("sent", "partial", "unknown"):
            return {"ok": False, "error": "仅补取尚未投递且结果明确的失败视频任务"}
        try:
            settings = self._registry.get_settings(record.provider)
            if settings is None or settings.template_key != "tensorart_tams":
                return {"ok": False, "error": "原任务不是 TAMS 视频任务"}
            backend = self._registry.get_backend(record.provider)
            if not callable(getattr(backend, "recover_video", None)):
                return {"ok": False, "error": "原服务商不支持补取"}
        except (KeyError, ValueError):
            return {"ok": False, "error": "原服务商当前不可用"}
        recovery = {
            "request_id": request_id, "job_id": job_id, "state": "queued", "owner": self._owner,
            "started_at": int(time.time()), "generation_requests": 0, "resource_uploads": 0,
        }
        if not self._store.claim_video_recovery(task_id, recovery):
            return {"ok": False, "error": "该任务已有补取记录或投递状态已改变"}
        task = asyncio.create_task(self._recover_and_send_video(task_id, job_id, backend))
        self._recovery_tasks[task_id] = task
        task.add_done_callback(lambda finished: self._video_recovery_done(task_id, finished))
        return await self.api_video_recovery(task_id)

    async def _run_api_io(self, func: Callable[..., Any], /, *args: Any) -> Any:
        """追踪接口线程；请求取消或插件关闭都必须等线程收尾。"""
        worker = asyncio.create_task(run_in_thread_uncancellable(func, *args))
        self._api_io_tasks.add(worker)
        try:
            return await worker
        finally:
            self._api_io_tasks.discard(worker)

    @register.api(method="GET", path="/aiimg/tasks", auth=True, summary="任务列表")
    async def api_tasks(self, state: str = "", limit: int = 50, offset: int = 0):
        store = self._store
        if store is None or self._terminating:
            return {"tasks": [], "total": 0}

        def collect() -> dict[str, Any]:
            records, total = store.search_tasks(
                state=state,
                limit=min(max(1, limit), 200),
                offset=max(0, offset),
            )
            groups = store.list_items_for_tasks(
                record.task_id for record in records if record.kind in BATCH_KINDS
            )
            tasks: list[dict[str, Any]] = []
            for record in records:
                row = record.to_dict()
                items = groups.get(record.task_id)
                if items:
                    done = sum(1 for item in items if item["state"] == "done")
                    row["progress"] = f"{done}/{len(items)}"
                    row["items"] = self._public_item_rows(items)
                tasks.append(row)
            return {"tasks": tasks, "total": total}

        return await self._run_api_io(collect)

    def _export_dir(self) -> Path:
        path = self._data_dir / "exports"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def _remove_export(target: Path) -> None:
        """只删除该已完成响应拥有的归档文件。"""
        try:
            target.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("[aiimg] 清理本次导出失败：%s", exc)

    def _export_file_response(self, target: Path, *, filename: str | None = None):
        """导出响应共用分块传输和收尾，只清理自己拥有的归档。"""
        from fastapi.responses import FileResponse
        from starlette.background import BackgroundTask

        remove_owned = self._remove_export

        class ExportResponse(FileResponse):
            """正常返回和 ASGI 传输中断都释放本次 ZIP，不碰源媒体。"""

            async def __call__(self, scope, receive, send):
                try:
                    await super().__call__(scope, receive, send)
                finally:
                    remove_owned(target)

        return ExportResponse(
            target, media_type="application/zip", filename=filename or target.name,
            background=BackgroundTask(remove_owned, target),
        )

    @register.api(method="GET", path="/aiimg/export", auth=True, summary="导出生成记录")
    async def api_export(self, days: int = 7, limit: int = 500, images: int = 1):
        if self._terminating:
            return {"ok": False, "error": "插件正在停止，暂时不能导出"}
        if not self._store:
            return {"ok": False, "error": "插件未就绪"}
        if self._data_dir is None:
            return {"ok": False, "error": "插件数据目录还没有准备好"}
        wanted_limit = min(max(1, int(limit)), 2000)
        window = max(0, int(days or 0))
        cutoff = int(time.time()) - window * 86400 if window else 0

        def collect() -> tuple[list[dict], int]:
            records, total = self._store.search_tasks(
                state="exportable",
                created_since=cutoff,
                limit=wanted_limit,
                offset=0,
            )
            rows = []
            for record in records:
                row = record.to_dict()
                if record.kind in BATCH_KINDS:
                    row["items"] = self._store.list_items(record.task_id)
                rows.append(row)
            return rows, total

        collecting = asyncio.create_task(asyncio.to_thread(collect))
        self._export_tasks.add(collecting)
        try:
            exportable, total = await asyncio.shield(collecting)
        except asyncio.CancelledError as cancelled:
            # 收集器仍在读取任务存储时，不要关闭它。
            while not collecting.done():
                try:
                    await asyncio.shield(collecting)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            try:
                collecting.result()
            except Exception as exc:
                logger.warning("[aiimg] 导出取消后收集失败：%s", exc)
            raise cancelled
        finally:
            if collecting.done():
                self._export_tasks.discard(collecting)
        if not exportable:
            return {"ok": False, "error": "这段时间没有可导出的记录"}
        notices = []
        # 任务记录按 task_retention_hours 定期清理（默认 24 小时）：导出范围再长，
        # 更早的那部分也已经不在了，先说清楚，别让人以为记录丢了。
        retention = int(
            self._cfg("section_queue", "task_retention_hours", default=24) or 24
        )
        if window and window * 24 > retention:
            notices.append(
                f"任务记录只保留最近 {retention} 小时，更早的记录可能已经清理掉了"
            )
        if total > len(exportable):
            notices.append(f"符合条件的记录共 {total} 条，本次只导出最近 {len(exportable)} 条")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        target = self._export_dir() / f"aiimg-records-{stamp}-{uuid4().hex}.zip"
        exporting = asyncio.create_task(
            asyncio.to_thread(
                export_mod.export_records,
                self._data_dir,
                target,
                task_records=exportable,
                version=_plugin_version(),
                include_images=bool(images),
                warnings=notices,
            )
        )
        archive_created = False
        remove_owned = self._remove_export
        try:
            await asyncio.shield(exporting)
            archive_created = True
            archive_size = target.stat().st_size

            response = self._export_file_response(target)
        except asyncio.CancelledError as cancelled:
            # 等待文件系统工作器结束后，再判断此请求是否拥有文件。
            while not exporting.done():
                try:
                    await asyncio.shield(exporting)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            try:
                exporting.result()
            except Exception as exc:
                logger.warning("[aiimg] 导出取消后打包失败：%s", exc)
            else:
                remove_owned(target)
            raise cancelled
        except Exception as exc:
            if archive_created:
                remove_owned(target)
            logger.warning("[aiimg] 导出记录失败：%s", exc)
            return {"ok": False, "error": f"导出失败：{exc}"}
        logger.info(
            "[aiimg] 导出记录：%d 条任务（近 %s）→ %s（%.1f MB）",
            len(exportable),
            f"{window} 天" if window else "全部",
            target.name,
            archive_size / (1024 * 1024),
        )
        return response

    @staticmethod
    def _gallery_request_filters(
        q: str, kind: str, favorite: int, sort: str,
        date_from: str, date_to: str, batch: str, model: str,
    ) -> dict[str, Any]:
        """保持旧查询参数语义；日期统一交给服务器本地日历转换。"""
        since, before = gallery_query_mod.local_date_bounds(date_from, date_to)
        wanted_kind = str(kind or "").strip().lower()
        if wanted_kind not in ("image", "selfie", "video"):
            wanted_kind = ""
        try:
            flag = int(favorite)
        except (TypeError, ValueError):
            flag = -1
        return {
            "query": q, "kind": wanted_kind,
            "favorite": bool(flag) if flag in (0, 1) else None,
            "sort": "old" if str(sort or "").lower() == "old" else "new",
            "since": since, "before": before,
            "batch_id": str(batch or ""), "model": str(model or ""),
        }

    @staticmethod
    def _gallery_error(message: str, status_code: int = 503):
        from fastapi.responses import JSONResponse

        return JSONResponse({"ok": False, "error": message}, status_code=status_code)

    @staticmethod
    async def _await_gallery_task(task: asyncio.Task) -> Any:
        """保留请求取消；先收齐已开始的线程，反复取消也不会遗弃读取器。"""
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError as cancelled:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not task.cancelled():
                try:
                    task.result()
                except Exception as exc:
                    logger.warning("[aiimg] 取消图库等待后工作器失败（%s）", type(exc).__name__)
            raise cancelled

    async def _run_gallery_worker(self, operation: Callable[..., Any], *args, **kwargs) -> Any:
        """在首次等待前登记工作器，关停后不再启动新读取或打包。"""
        if self._terminating:
            raise RuntimeError("插件正在停止，暂时不能读取或导出图库")
        worker = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
        self._export_tasks.add(worker)
        try:
            return await self._await_gallery_task(worker)
        finally:
            if worker.done():
                self._export_tasks.discard(worker)

    async def _ensure_gallery_history(self) -> None:
        """只在需要目录、批次查询或全库导出时共享一次有证据的历史准备。"""
        if self._gallery_history_ready or self._store is None:
            return
        task = self._gallery_history_task
        if task is None or (task.done() and not self._gallery_history_ready):
            async def prepare() -> None:
                def restore() -> int:
                    return gallery_history_mod.restore_gallery_batch_links(
                        self._gallery, self._store.iter_batch_history(),
                    )

                await self._run_gallery_worker(restore)
                self._gallery_history_ready = True

            task = asyncio.create_task(prepare())
            self._gallery_history_task = task
        await self._await_gallery_task(task)

    @register.api(method="GET", path="/aiimg/gallery", auth=True, summary="画廊")
    async def api_gallery(
        self,
        offset: int = 0,
        limit: int = 0,
        q: str = "",
        kind: str = "",
        favorite: int = -1,
        sort: str = "new",
        date_from: str = "",
        date_to: str = "",
        batch: str = "",
        model: str = "",
    ):
        try:
            filters = self._gallery_request_filters(q, kind, favorite, sort, date_from, date_to, batch, model)
        except ValueError as exc:
            return self._gallery_error(str(exc), 422)
        if not self._gallery:
            return {"items": [], "total": 0}

        def search() -> dict:
            # 新条件全空时不向旧注入接口塞新 kwargs；旧 q 原样转交。
            wanted = {key: value for key, value in filters.items() if key not in ("since", "before", "batch_id", "model")}
            for key in ("since", "before"):
                if filters[key] is not None:
                    wanted[key] = filters[key]
            for key in ("batch_id", "model"):
                if filters[key]:
                    wanted[key] = filters[key]
            search_operation = getattr(self._gallery, "search_gallery_with_batches", None)
            if not callable(search_operation):
                search_operation = self._gallery.search_gallery
            images, total = search_operation(
                offset=max(0, offset), limit=max(0, limit), **wanted,
            )
            out = []
            for image in images:
                item = {key: value for key, value in image.items() if key != "path"}
                filename = Path(image.get("path") or "").name
                item["filename"] = filename
                item["format"] = Path(filename).suffix.lower().lstrip(".")
                out.append(item)
            return {"items": out, "total": total}

        try:
            if filters["batch_id"]:
                await self._ensure_gallery_history()
            return await self._run_gallery_worker(search)
        except Exception as exc:
            logger.warning("[aiimg] 图库查询失败（%s）", type(exc).__name__)
            return self._gallery_error("图库暂时读不出来，请稍后重试")

    @register.api(method="GET", path="/aiimg/gallery/filters", auth=True, summary="全库模型与批次目录")
    async def api_gallery_filters(self):
        if self._gallery is None:
            return self._gallery_error("插件未就绪")
        try:
            await self._ensure_gallery_history()
            options = await self._run_gallery_worker(self._gallery.gallery_filter_options)
        except Exception as exc:
            logger.warning("[aiimg] 图库目录读取失败（%s）", type(exc).__name__)
            return self._gallery_error("图库目录暂时读不出来，请稍后重试")
        return {"ok": True, **options}

    @register.api(method="GET", path="/aiimg/gallery/export", auth=True, summary="按全库筛选导出原文件")
    async def api_gallery_export(
        self, q: str = "", kind: str = "", favorite: int = -1, sort: str = "new",
        date_from: str = "", date_to: str = "", batch: str = "", model: str = "",
    ):
        try:
            filters = self._gallery_request_filters(q, kind, favorite, sort, date_from, date_to, batch, model)
        except ValueError as exc:
            return self._gallery_error(str(exc), 422)
        if self._terminating:
            return {"ok": False, "error": "插件正在停止，暂时不能导出"}
        if self._gallery is None or self._data_dir is None:
            return {"ok": False, "error": "插件未就绪"}
        target: Path | None = None
        archive_owned = False

        def pack() -> None:
            nonlocal archive_owned
            gallery_export_mod.export_gallery(self._gallery, target, **filters)
            # 只有打包成功才把所有权交给响应；碰撞及部分失败由 Core 自行收尾。
            archive_owned = True

        try:
            await self._ensure_gallery_history()
            stamp = time.strftime("%Y%m%d-%H%M%S")
            target = self._export_dir() / f"aiimg-gallery-{stamp}-{uuid4().hex}.zip"
            await self._run_gallery_worker(pack)
            return self._export_file_response(target)
        except BaseException as exc:
            if archive_owned and target is not None:
                self._remove_export(target)
            if isinstance(exc, asyncio.CancelledError):
                raise
            if not isinstance(exc, Exception):
                raise
            logger.warning("[aiimg] 图库导出失败（%s）", type(exc).__name__)
            return {"ok": False, "error": "图库导出失败，请稍后重试"}

    @register.api(method="POST", path="/aiimg/gallery/bulk", auth=True, summary="批量删除/收藏")
    async def api_gallery_bulk(self, payload: dict):
        if not self._gallery:
            return {"ok": False, "error": "插件未就绪"}
        data = payload if isinstance(payload, dict) else {}
        action = str(data.get("action") or "").strip().lower()
        ids = data.get("ids")
        if not isinstance(ids, (list, tuple)):
            return {"ok": False, "error": "ids 必须是数组"}
        if action == "delete":
            result = self._gallery.delete_many(list(ids))
            return {"ok": True, "action": action, **result}
        if action in ("favorite", "unfavorite"):
            changed = self._gallery.favorite_many(
                list(ids), action == "favorite"
            )
            return {"ok": True, "action": action, "updated": changed}
        return {"ok": False, "error": "未知操作"}

    @register.api(method="GET", path="/aiimg/gallery/item/{image_id}", auth=True, summary="图片详情")
    async def api_gallery_item(self, image_id: str):
        record = self._gallery.detail(image_id) if self._gallery else None
        if record is None:
            return {"ok": False, "error": "图片不存在"}
        item = {key: value for key, value in record.items() if key != "path"}
        item["filename"] = Path(str(record.get("path") or "")).name
        item["format"] = Path(item["filename"]).suffix.lower().lstrip(".")
        return {"ok": True, "item": item}

    def _gallery_file(self, image_id: str) -> Path | None:
        if not self._gallery:
            return None
        record = self._gallery.get(image_id)
        if not record:
            return None
        path = Path(record.get("path") or "")
        return path if path.is_file() else None

    @register.api(method="GET", path="/aiimg/gallery/file", auth=True, summary="画廊原图")
    async def api_gallery_file(self, image_id: str):
        from fastapi.responses import FileResponse

        path = self._gallery_file(image_id)
        if path is None:
            return {"ok": False, "error": "图片不存在或已清理"}
        suffix = path.suffix.lower()
        media = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
            ".mp4": "video/mp4",
            ".webm": "video/webm",
        }.get(suffix, "application/octet-stream")
        return FileResponse(
            path,
            media_type=media,
            headers={"Cache-Control": _ORIGINAL_CACHE},
        )

    @register.api(method="GET", path="/aiimg/gallery/thumb", auth=True, summary="画廊缩略图")
    async def api_gallery_thumb(self, image_id: str):
        from fastapi.responses import FileResponse, Response

        record = self._gallery.get(image_id) if self._gallery else None
        if record and str(record.get("kind") or "image") == "video":
            return Response(status_code=404)
        path = self._gallery_file(image_id)
        if path is None:
            return {"ok": False, "error": "图片不存在或已清理"}
        raw = await asyncio.to_thread(path.read_bytes)
        from .core.image_format import guess_image_mime_and_ext

        mime, _ext = guess_image_mime_and_ext(raw)
        if mime == "image/svg+xml":
            return FileResponse(
                path,
                media_type=mime,
                headers={"Cache-Control": _THUMB_CACHE},
            )
        thumb = self._gallery.thumb_path(image_id)
        params = self._gallery.encoding_params()
        if not thumb.is_file():
            from .core.image_format import thumbnail_webp

            data = await asyncio.to_thread(path.read_bytes)
            data = await asyncio.to_thread(
                thumbnail_webp,
                data,
                params["thumb_size"],
                params["thumb_quality"],
                params["thumb_format"],
            )
            thumb.write_bytes(data)
        return FileResponse(
            thumb,
            media_type="image/jpeg" if params["thumb_format"].lower() == "jpeg" else "image/webp",
            headers={"Cache-Control": _THUMB_CACHE},
        )
    @register.api(method="GET", path="/aiimg/gallery/preview", auth=True, summary="画廊预览图")
    async def api_gallery_preview(self, image_id: str, format: str = ""):
        from fastapi.responses import FileResponse, Response

        record = self._gallery.get(image_id) if self._gallery else None
        if record and str(record.get("kind") or "image") == "video":
            return Response(status_code=404)
        path = self._gallery_file(image_id)
        if path is None:
            return {"ok": False, "error": "图片不存在或已清理"}
        raw = await asyncio.to_thread(path.read_bytes)
        from .core.image_format import guess_image_mime_and_ext

        mime, _ext = guess_image_mime_and_ext(raw)
        # 动态 GIF 和 SVG 必须保留原始字节，JPEG 预览会丢失动画
        # 或矢量数据。静态图片仍使用
        # 更小的 2048px 预览。
        if mime == "image/svg+xml":
            return FileResponse(
                path,
                media_type=mime,
                headers={"Cache-Control": _PREVIEW_CACHE},
            )
        if mime == "image/gif":
            from .core.image_store import ImageStore

            if str(format).strip().lower() == "webp":
                webp_preview = self._gallery.gif_webp_preview_path(image_id)
                if not webp_preview.is_file():
                    from .core.image_format import preview_webp

                    data = await asyncio.to_thread(preview_webp, raw)
                    if data.startswith(b"RIFF"):
                        await asyncio.to_thread(
                            ImageStore._atomic_write, webp_preview, data
                        )
                if webp_preview.is_file():
                    return FileResponse(
                        webp_preview,
                        media_type="image/webp",
                        headers={"Cache-Control": _PREVIEW_CACHE},
                    )
                # 很小的 GIF 可能比其 WebP 版本更小，此时回退为 GIF。
            gif_preview = self._gallery.gif_preview_path(image_id)
            if not gif_preview.is_file():
                from .core.image_format import preview_gif

                data = await asyncio.to_thread(preview_gif, raw)
                await asyncio.to_thread(ImageStore._atomic_write, gif_preview, data)
            return FileResponse(
                gif_preview,
                media_type="image/gif",
                headers={"Cache-Control": _PREVIEW_CACHE},
            )
        preview = self._gallery.preview_path(image_id)
        params = self._gallery.encoding_params()
        if not preview.is_file():
            from .core.image_format import preview_jpeg
            from .core.image_store import ImageStore

            data = await asyncio.to_thread(path.read_bytes)
            data = await asyncio.to_thread(
                preview_jpeg,
                data,
                params["preview_size"],
                params["preview_quality"],
                params["preview_format"],
            )
            await asyncio.to_thread(ImageStore._atomic_write, preview, data)
        fmt = str(params["preview_format"] or "jpeg").lower()
        return FileResponse(
            preview,
            media_type="image/webp" if fmt == "webp" else "image/jpeg",
            headers={"Cache-Control": _PREVIEW_CACHE},
        )

    @register.api(method="GET", path="/aiimg/gallery/image", auth=True, summary="画廊图片（data URL）")
    async def api_gallery_image(self, image_id: str):
        gallery = self._gallery
        if not gallery or self._terminating:
            return {"ok": False, "error": "插件未就绪"}

        def collect():
            from .core.image_format import image_data_url

            im = gallery.get(image_id)
            if not im:
                return {"ok": False, "error": "图片不存在"}
            path = Path(im.get("path") or "")
            try:
                data = path.read_bytes()
            except FileNotFoundError:
                return {"ok": False, "error": "文件缺失"}
            return {
                "ok": True,
                "data_url": image_data_url(data),
                "filename": path.name,
                "prompt": str(im.get("prompt") or ""),
            }

        return await self._run_api_io(collect)

    @register.api(method="POST", path="/aiimg/gallery/favorite", auth=True, summary="收藏/取消收藏")
    async def api_gallery_favorite(self, payload: dict):
        if not self._gallery:
            return {"ok": False}
        data = payload if isinstance(payload, dict) else {}
        image_id = str(data.get("image_id") or "")
        return {"ok": self._gallery.set_favorite(image_id, bool(data.get("favorite")))}

    @register.api(method="POST", path="/aiimg/gallery/delete", auth=True, summary="删除图片")
    async def api_gallery_delete(self, payload: dict):
        if not self._gallery:
            return {"ok": False}
        data = payload if isinstance(payload, dict) else {}
        return {"ok": self._gallery.delete(str(data.get("image_id") or ""))}

    # ------------------------------------------------------------------
    # 自拍参考文件
    # ------------------------------------------------------------------

    def _refs_dir(self) -> Path:
        path = self._data_dir / "refs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _ref_entries(self) -> list[dict]:
        """有序索引条目；未入索引的文件按修改时间追加为 subject。"""
        if self._data_dir is None:
            return []
        return refs_mod.list_entries(self._data_dir)

    def _ref_files(self) -> list[str]:
        """参考照片仅存于磁盘，因此上传不会改动配置。

        图片列表不放进配置，因此上传不会改变配置修订号，
        也不会和设置保存互相冲突。
        """
        return [entry["file"] for entry in self._ref_entries()]

    @staticmethod
    def _wanted_reference_roles(raw: Any) -> list[str] | None:
        """验证临时图片角色，不丢失位置或重复项。"""
        if raw is None:
            return None
        if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
            raise ValueError("reference_roles 必须是按临时图片顺序填写的用途列表")
        wanted = [item.strip().lower() for item in raw]
        if any(role not in refs_mod.ROLES for role in wanted):
            raise ValueError(
                "reference_roles 只能是 subject、object、clothing、style、pose、background"
            )
        return wanted

    def _person_library(self) -> people_mod.PersonLibrary:
        """加载完整的具名人物库，包括各人物的权限。"""
        library = people_mod.PersonLibrary()
        if self._data_dir is None:
            return library
        for entry in self._ref_entries():
            name = str(entry.get("name") or "").strip()
            path = self._data_dir / entry["file"]
            if not name or not path.is_file():
                continue
            library.add(
                name,
                path,
                user_id=str(entry.get("user_id") or ""),
                allowed_senders=entry.get("allowed_senders"),
            )
        return library

    @staticmethod
    def _turn_text(event: Any) -> str:
        """只用最新发言者的话来选择出镜人物，不用引用文字。"""
        messages = list(getattr(event, "messages", None) or [])
        if not messages:
            return ""
        parts: list[str] = []
        for element in getattr(messages[-1], "chain", None) or []:
            text = str(getattr(element, "text", "") or "").strip()
            if text:
                parts.append(text)
        return " ".join(parts).strip()

    async def _explicit_cast_request(self, text: str) -> bool:
        """显式身份/人物库短语不用看磁盘；其余图像请求按已登记名字判断。"""
        if people_mod.has_cast_intent(None, text):
            return True
        if self._data_dir is None or not people_mod.has_cast_cue(text):
            return False
        library = await asyncio.to_thread(self._person_library)
        return people_mod.has_cast_intent(library, text)

    async def _people_plan(
        self,
        event: Any,
        requested: Any,
        text: str,
        *,
        force_self: bool = False,
    ) -> tuple[list[tuple[Path, str]], str, list[str], list[tuple[str, str, int]]]:
        """在提交任何任务前，解析并授权所有出镜人物。

        第四项按图片列表的顺序遍历出镜人物，依次给出人物键
        (self / me / name)、提示词中应显示的名称，
        以及该人物提供的图片数量。
        """
        source = str(text or "")
        user_id = self._user_id(event)
        persona = await self._persona_reference()
        try:
            library = self._person_library()
            resolved = people_mod.resolve_people(
                library,
                source,
                self_ref=persona,
                user_id=user_id,
                requested=requested,
            )
            if not resolved and people_mod.has_cast_intent(library, source):
                return [], "没有可用的出镜人物参考图，请确认人物库中的准确名字或绑定本人。", [], []
            if force_self and not any(person.source == "self" for person in resolved):
                if persona is None:
                    raise ValueError("人设还没有参考人像，请先设置机器人 self 的人设参考图")
                if len(resolved) >= people_mod.MAX_PEOPLE:
                    raise ValueError("自拍必须包含 self，people 最多 4 位；请减少人物并明确加入 self")
                resolved.insert(0, people_mod.PersonRef("self", [persona], "self"))
            ok, reason, _available = people_mod.precheck(
                library, source, resolved, self_bound=persona is not None, user_id=user_id
            )
            if not ok:
                return [], reason, [], []
            blocked = [
                person.name for person in resolved
                if person.source != "self"
                and not library.is_allowed(person.name, user_id)
            ]
            if blocked:
                return [], (
                    "没有使用人物「"
                    + "、".join(name[:40] + ("…" if len(name) > 40 else "") for name in blocked)
                    + "」的权限："
                    "请让对方在人物库填写允许使用的用户 ID；名单为空时仅本人可用。"
                    "本次不会跳过这些人物或发起生成。"
                ), [], []
        except ValueError as exc:
            return [], str(exc), [], []
        resolved.sort(key=lambda person: person.source != "self")
        pairs = [
            (Path(photo), "persona" if person.source == "self" else "subject")
            for person in resolved for photo in person.photos
        ]
        keys = [person.source if person.source in {"self", "me"} else person.name for person in resolved]
        # 合照保护提示使用人物显示名：me 是键，不应原样出现在
        # 提示词中；self 对应机器人。
        sizes = [
            (
                key,
                "机器人" if person.source == "self" else person.name,
                len(person.photos),
            )
            for person, key in zip(resolved, keys, strict=True)
        ]
        return pairs, "", keys, sizes

    def _ref_items(self) -> list[dict]:
        items = []
        for entry in self._ref_entries():
            file = self._data_dir / entry["file"]
            try:
                size = file.stat().st_size
                exists = True
            except OSError:
                # 文件在列表和 stat 之间被删掉、或被其它进程占着，不该让整页报 500。
                size = 0
                exists = False
            items.append(
                {
                    "name": entry["file"],
                    "role": entry.get("role") or "",
                    "person": entry.get("name") or "",
                    "user_id": entry.get("user_id") or "",
                    "allowed_senders": list(entry.get("allowed_senders") or []),
                    "size": size,
                    "exists": exists,
                }
            )
        return items

    # -- 摄影棚素材库 ------------------------------------------------------
    def _studio_row(self, item: studio_mod.Fragment) -> dict[str, Any]:
        row = item.to_dict()
        row["category_label"] = studio_mod.category_label(item.category)
        return row

    def _studio_state(self, library: studio_mod.StudioLibrary) -> dict[str, Any]:
        items = library.items()
        counts: dict[str, int] = {}
        for item in items:
            counts[item.category] = counts.get(item.category, 0) + 1
        return {
            "ok": True,
            "random": self._studio_random_state(items),
            "categories": [
                {"key": key, "label": studio_mod.category_label(key), "count": counts.get(key, 0)}
                for key in studio_mod.CATEGORIES
            ],
            "items": [self._studio_row(item) for item in items],
            "total": len(items),
        }

    def _studio_random_state(self, items: Any) -> dict[str, Any]:
        """最近一次抽取结果、各类别概率及随机开关状态。"""
        state: dict[str, Any] = {
            "enabled": self._studio_random_on(),
            "chances": self._studio_chances(),
            "picks": [],
            "ready": False,
            "updated_at": 0,
        }
        try:
            state.update(dice_mod.Dice(self._data_dir).snapshot(items))
        except Exception as exc:
            logger.warning("[aiimg] 随机素材状态读不出来：%s", exc)
        state["enabled"] = self._studio_random_on()
        state["chances"] = self._studio_chances()
        return state

    async def api_studio(self) -> dict[str, Any]:
        library = self._studio_library()
        if library is None:
            return {"ok": False, "error": "插件未就绪"}
        return self._studio_state(library)

    @register.api(method="GET", path="/aiimg/studio", auth=True, summary="摄影棚素材列表")
    async def api_studio_http(self, request: kira_runtime.WebRequest):
        # Python 3.10 会把默认值为 None 的 Request 注解解析为 Optional，导致路由注册失败。
        state = await self.api_studio()
        if not state["ok"]:
            return state
        return kira_runtime.conditional_json_response(state, request)

    async def _run_studio_api(self, operation: Callable[..., Any], /, *args: Any, worker: bool = False):
        # 配图上传与导出不再占用事件循环；写接口仍按原来的完整事务串行。
        async with self._studio_api_lock:
            library = self._studio_library()
            if library is None or self._terminating:
                return {"ok": False, "error": "插件未就绪"}
            if worker:
                # 缓存首次装载留在原线程，避免读接口并发装载后盖掉新保存的快照。
                library.items()
                return await self._run_api_io(operation, library, *args)
            return operation(library, *args)

    @register.api(method="POST", path="/aiimg/studio/save", auth=True, summary="保存摄影棚素材")
    async def api_studio_save(self, payload: dict):
        return await self._run_studio_api(self._studio_save, payload)

    def _studio_save(self, library: studio_mod.StudioLibrary, payload: dict):
        body = payload if isinstance(payload, dict) else {}
        draft = body.get("item") if isinstance(body.get("item"), dict) else body
        item_id = str(draft.get("id") or "").strip()
        current = library.find(item_id) if item_id else None
        if item_id and current is None:
            return {"ok": False, "error": "这条素材已经不在了，刷新页面看看"}
        if current is not None:
            # 两个字段各自处理省略：只改文字或开关不能清掉已存图片。
            # 显式 image="" 才摘图；显式 use_image=False 只关闭随素材带图。
            if "image" not in draft:
                draft = {**draft, "image": current.image}
            if "use_image" not in draft:
                draft = {**draft, "use_image": current.use_image}
        try:
            fragment = studio_mod.build_fragment(draft, item_id=item_id)
            saved = library.update(item_id, fragment) if item_id else library.add(fragment)
        except studio_mod.StudioError as exc:
            return {"ok": False, "error": str(exc)}
        except OSError as exc:
            logger.error("[aiimg] 摄影棚素材写不进去：%s", exc)
            return {"ok": False, "error": "素材库写不进去，稍后再试"}
        logger.info("[aiimg] 摄影棚保存素材 %s（%s）", saved.name, saved.category)
        state = self._studio_state(library)
        state["item"] = self._studio_row(saved)
        return state

    @register.api(method="POST", path="/aiimg/studio/delete", auth=True, summary="删除摄影棚素材")
    async def api_studio_delete(self, payload: dict):
        return await self._run_studio_api(self._studio_delete, payload)

    def _studio_delete(self, library: studio_mod.StudioLibrary, payload: dict):
        body = payload if isinstance(payload, dict) else {}
        item_id = str(body.get("id") or "").strip()
        if not item_id:
            return {"ok": False, "error": "没有指定素材"}
        try:
            removed = library.remove(item_id)
        except OSError as exc:
            logger.error("[aiimg] 摄影棚素材删不掉：%s", exc)
            return {"ok": False, "error": "素材库写不进去，稍后再试"}
        if not removed:
            return {"ok": False, "error": "这条素材已经不在了"}
        logger.info("[aiimg] 摄影棚删除素材 %s", item_id)
        return self._studio_state(library)

    @register.api(
        method="POST",
        path="/aiimg/studio/delete-many",
        auth=True,
        summary="批量删除摄影棚素材",
    )
    async def api_studio_delete_many(self, payload: dict | None = None):
        return await self._run_studio_api(self._studio_delete_many, payload)

    def _studio_delete_many(self, library: studio_mod.StudioLibrary, payload: dict | None):
        body = payload if isinstance(payload, dict) else {}
        raw = body.get("ids")
        if not isinstance(raw, (list, tuple)):
            return {"ok": False, "error": "没有选中素材"}
        wanted: list[str] = []
        for value in raw:
            item_id = str(value or "").strip()
            if item_id and item_id not in wanted:
                wanted.append(item_id)
        if not wanted:
            return {"ok": False, "error": "没有选中素材"}
        try:
            removed = library.remove_many(wanted)
        except OSError as exc:
            logger.error("[aiimg] 摄影棚素材批量删不掉：%s", exc)
            return {"ok": False, "error": "素材库写不进去，稍后再试"}
        if not removed:
            return {"ok": False, "error": "选中的素材已经不在了，刷新一下"}
        logger.info("[aiimg] 摄影棚批量删除 %d 条素材", len(removed))
        state = self._studio_state(library)
        state["deleted"] = len(removed)
        state["missing"] = max(0, len(wanted) - len(removed))
        return state

    @register.api(method="POST", path="/aiimg/studio/image", auth=True, summary="上传摄影棚素材配图")
    async def api_studio_image(self, payload: dict):
        return await self._run_studio_api(self._studio_image, payload, worker=True)

    @register.api(method="POST", path="/aiimg/studio/image/upload", auth=True, summary="上传摄影棚配图原文件")
    async def api_studio_image_upload(self, request: kira_runtime.WebRequest, id: str = "", use_image: bool = True):
        from tempfile import TemporaryDirectory

        from starlette.requests import ClientDisconnect

        from .core.image_format import guess_image_mime_and_ext, looks_like_bitmap

        library = self._studio_library()
        folder = library.image_dir if library is not None else None
        if folder is None or self._terminating:
            return {"ok": False, "error": "插件未就绪"}
        item_id = id.strip()
        if not item_id:
            return {"ok": False, "error": "先保存素材，再给它配图"}
        try:
            folder.mkdir(parents=True, exist_ok=True)
            # 子目录与目标配图同盘；启动孤儿清理只扫配图目录的直接文件。
            with TemporaryDirectory(prefix=".upload-", dir=folder) as tmp:
                staged = Path(tmp) / "image.part"
                header = b""
                with staged.open("xb") as output:
                    async for chunk in request.stream():
                        if not chunk:
                            continue
                        if len(header) < 12:
                            header += chunk[:12 - len(header)]
                            if len(header) == 12 and not looks_like_bitmap(header):
                                return {"ok": False, "error": "只支持 jpg、png、webp、gif"}
                        # 只持有这一块 ASGI 请求体；取消时先等当前写入完成再关文件。
                        await self._run_api_io(output.write, chunk)
                if not header:
                    return {"ok": False, "error": "没有读到图片"}
                if len(header) < 12 and not looks_like_bitmap(header):
                    return {"ok": False, "error": "只支持 jpg、png、webp、gif"}
                _mime, ext = guess_image_mime_and_ext(header)
                # 不在网络接收期间占用写锁；入锁后再核对素材是否仍存在。
                return await self._run_studio_api(
                    self._commit_studio_image, item_id, staged, ext, use_image, worker=True,
                )
        except ClientDisconnect:
            return {"ok": False, "error": "上传中断，旧配图没有更换"}
        except OSError as exc:
            logger.error("[aiimg] 素材配图暂存失败：%s", exc)
            return {"ok": False, "error": "图片写不进去，稍后再试"}

    def _studio_image(self, library: studio_mod.StudioLibrary, payload: dict):
        from .core.image_format import (
            decode_base64_image,
            guess_image_mime_and_ext,
            validate_image_signature,
        )
        body = payload if isinstance(payload, dict) else {}
        item_id = str(body.get("id") or "").strip()
        data_url = str(body.get("data_url") or "")
        item = library.find(item_id) if item_id else None
        if item is None:
            return {"ok": False, "error": "先保存素材，再给它配图"}
        if not data_url.strip():
            # 编辑器里的「删掉这张图」也走这个入口：把配图从素材上摘掉，文件一起收走。
            draft = {
                "name": item.name,
                "category": item.category,
                "prompt": item.prompt,
                "description": item.description,
                "aliases": list(item.aliases),
                "image": "",
                "use_image": False,
                "created_at": item.created_at,
            }
            try:
                saved = library.update(
                    item.id, studio_mod.build_fragment(draft, item_id=item.id)
                )
            except studio_mod.StudioError as exc:
                return {"ok": False, "error": str(exc)}
            except OSError as exc:
                logger.error("[aiimg] 素材配图摘不掉：%s", exc)
                return {"ok": False, "error": "素材库写不进去，稍后再试"}
            new_target = library.resolve_image(saved.image) if saved.image else None
            old_target = library.resolve_image(item.image)
            if old_target is not None and old_target != new_target:
                library.delete_image(item)
            logger.info("[aiimg] 摄影棚素材 %s 的配图已删除", saved.name)
            state = self._studio_state(library)
            state["item"] = self._studio_row(saved)
            return state
        # 素材配图不设字节数或像素上限：几十 MB 的原图也照收。
        try:
            data = decode_base64_image(data_url, validate=False)
        except ValueError as exc:
            return {"ok": False, "error": str(exc) or "只支持 jpg、png、webp、gif"}
        if not data:
            return {"ok": False, "error": "没有读到图片"}
        try:
            validate_image_signature(data)
        except Exception:
            return {"ok": False, "error": "只支持 jpg、png、webp、gif"}
        _mime, ext = guess_image_mime_and_ext(data)
        use_image = body.get("use_image")
        if use_image is not None and not isinstance(use_image, bool):
            return {"ok": False, "error": "use_image 必须是 true 或 false"}
        # 省略时默认使用配图；显式 false 表示只存图、不随素材使用。
        use_image = True if use_image is None else use_image
        return self._commit_studio_image(library, item_id, data, ext, use_image)

    def _commit_studio_image(
        self, library: studio_mod.StudioLibrary, item_id: str, source: bytes | Path, ext: str, use_image: bool,
    ):
        item = library.find(item_id)
        if item is None:
            return {"ok": False, "error": "先保存素材，再给它配图"}
        rel = ""
        try:
            rel = (library.publish_image(item.id, source, ext) if isinstance(source, Path)
                   else library.write_image(item.id, source, ext))
            draft = {
                "name": item.name,
                "category": item.category,
                "prompt": item.prompt,
                "description": item.description,
                "aliases": list(item.aliases),
                "image": rel,
                "use_image": use_image,
                "created_at": item.created_at,
            }
            saved = library.update(
                item.id, studio_mod.build_fragment(draft, item_id=item.id)
            )
        except studio_mod.StudioError as exc:
            if rel:
                library.delete_image(replace(item, image=rel))
            return {"ok": False, "error": str(exc)}
        except OSError as exc:
            if rel:
                library.delete_image(replace(item, image=rel))
            logger.error("[aiimg] 素材配图写不进去：%s", exc)
            return {"ok": False, "error": "图片写不进去，稍后再试"}
        new_target = library.resolve_image(rel)
        old_target = library.resolve_image(item.image)
        if old_target is not None and old_target != new_target:
            library.delete_image(item)
        logger.info("[aiimg] 摄影棚素材 %s 配图 %s", saved.name, rel)
        state = self._studio_state(library)
        state["item"] = self._studio_row(saved)
        return state

    @register.api(method="GET", path="/aiimg/studio/image", auth=True, summary="查看摄影棚素材配图")
    async def api_studio_image_raw(self, id: str = "", thumb: int = 0):
        library = self._studio_library()
        if library is None:
            return {"ok": False, "error": "插件未就绪"}
        item = library.find(str(id or "").strip())
        if item is None or not item.image:
            return {"ok": False, "error": "这条素材没有配图"}
        path = library.resolve_image(item.image)
        if path is None or not path.is_file():
            return {"ok": False, "error": "配图不存在"}
        from .core.image_format import image_data_url, thumbnail_webp
        try:
            data = await asyncio.to_thread(path.read_bytes)
            if int(thumb or 0):
                data = await asyncio.to_thread(thumbnail_webp, data, 320, 80, "jpeg")
        except OSError as exc:
            logger.warning("[aiimg] 素材配图 %s 读不出来：%s", path.name, exc)
            return {"ok": False, "error": "图片读不出来"}
        return {"ok": True, "data_url": image_data_url(data), "name": path.name}

    @staticmethod
    def _read_studio_archive(blob: Any) -> tuple[Any, studio_mod.LazyMedia]:
        """在内存中读取一个导出的 zip，包括文档和全部图片的惰性索引。

        这里不写入磁盘，读取失败的包不会遗留一半图片；
        图片字节只在真正导入某一条时解压，一次一张，避免整包常驻内存。
        文件名按归档内相对路径处理，
        任何试图越出目录的条目都会忽略。
        """
        import base64
        import io
        import zipfile

        text = str(blob or "").strip()
        if text.startswith("data:"):
            text = text.split(",", 1)[-1]
        if not text:
            raise studio_mod.StudioError("没有读到导入包")
        try:
            raw = base64.b64decode(text, validate=False)
        except (ValueError, TypeError) as exc:
            raise studio_mod.StudioError("导入包读不出来，请重新导出一次") from exc
        if not raw:
            raise studio_mod.StudioError("导入包是空的")
        try:
            handle = zipfile.ZipFile(io.BytesIO(raw))
        except zipfile.BadZipFile as exc:
            raise studio_mod.StudioError("这不是导出的压缩包，请选 .zip 文件") from exc
        return AIImagePlugin._index_studio_zip(handle)

    @staticmethod
    def _index_studio_zip(handle: Any) -> tuple[Any, studio_mod.LazyMedia]:
        """登记 ZIP 文档与图片索引；图片仍然只在导入单条时按需解压。"""
        names: list[str] = []
        index: dict[str, int] = {}
        try:
            for info in handle.infolist():
                if info.is_dir():
                    continue
                name = info.filename.replace("\\", "/").lstrip("/")
                if name.startswith("../") or "/../" in name:
                    continue
                if name.lower().endswith(".json"):
                    names.append(name)
                elif name.startswith(("images/", "previews/")):
                    index[name] = info.file_size
            if not names:
                raise studio_mod.StudioError("包里没有 studio.json 或 presets.json")
            # 自己的导出优先用 studio.json；别人的包用 presets.json；再退到
            # 层级最浅的那个，别被缩略图目录里的同名文件带偏。
            names.sort(
                key=lambda value: (
                    value not in ("studio.json", "presets.json"),
                    value != "studio.json",
                    value.count("/"),
                    value,
                )
            )
            try:
                document = json.loads(handle.read(names[0]).decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                raise studio_mod.StudioError(f"包里的 {names[0]} 读不出来") from exc
        except BaseException:
            handle.close()
            raise
        # 图片字节不在这里解压：只登记名字和大小，真正导入某一条时才读那一张，
        # 把常驻内存从「所有图片之和」降到「单张图片」。
        images = studio_mod.LazyMedia(index, handle.read, close=handle.close)
        return document, images

    @staticmethod
    def _read_studio_archive_path(path: Path) -> tuple[Any, studio_mod.LazyMedia]:
        """从已落盘的传输文件读取 ZIP，不再经过 base64 或整包 bytes。"""
        import zipfile

        try:
            handle = zipfile.ZipFile(path)
        except (zipfile.BadZipFile, OSError) as exc:
            raise studio_mod.StudioError("这不是导出的压缩包，请选 .zip 文件") from exc
        return AIImagePlugin._index_studio_zip(handle)

    @staticmethod
    def _read_studio_json_path(path: Path) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            raise studio_mod.StudioError("导入的 JSON 读不出来，请检查文件内容") from exc

    @staticmethod
    def _read_studio_folder(folder: Any) -> tuple[Any, studio_mod.LazyMedia]:
        """读取本机文件夹中的文档及图片（图片惰性索引，按需逐张读）。"""
        text = str(folder or "").strip().strip('"')
        if not text:
            raise studio_mod.StudioError("先填文件夹路径")
        path = Path(text).expanduser()
        if not path.is_absolute():
            raise studio_mod.StudioError("请填写完整的文件夹路径")
        if not path.is_dir():
            raise studio_mod.StudioError("这个路径不是文件夹")
        document_path = next(
            (path / name for name in ("studio.json", "presets.json") if (path / name).is_file()),
            None,
        )
        if document_path is None:
            raise studio_mod.StudioError("文件夹里没有 studio.json 或 presets.json")
        try:
            document = json.loads(document_path.read_text("utf-8"))
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            raise studio_mod.StudioError(f"{document_path.name} 读不出来：{exc}") from exc
        index: dict[str, int] = {}
        entries: dict[str, Path] = {}
        for sub in ("images", "previews"):
            folder_path = path / sub
            if not folder_path.is_dir():
                continue
            for entry in sorted(folder_path.iterdir()):
                if entry.is_dir() or not entry.is_file():
                    continue
                name = f"{sub}/{entry.name}"
                try:
                    index[name] = entry.stat().st_size
                except OSError as exc:
                    raise studio_mod.StudioError(f"{entry.name} 读不出来：{exc}") from exc
                entries[name] = entry

        def _read_entry(name: str) -> bytes:
            return entries[name].read_bytes()

        # 图片字节不在这里读：只登记名字和大小，真正导入某一条时才读那一张。
        images = studio_mod.LazyMedia(index, _read_entry)
        return document, images

    @staticmethod
    def _studio_previews(images: studio_mod.LazyMedia) -> studio_mod.LazyMedia:
        """按 preset studio 的命名方式，用 ID 索引 previews/{id}.png。

        只建名字表不读字节：取图时才解压那一条，避免预览把所有缩略图常驻内存。
        """
        return images.preview_index("previews/")

    async def _studio_import_image(
        self,
        library: studio_mod.StudioLibrary,
        item: studio_mod.Fragment,
        images: studio_mod.LazyMedia,
        previews: studio_mod.LazyMedia,
        source: str = "",
    ) -> tuple[studio_mod.Fragment, bool]:
        """将一个导入片段关联到包内对应的图片。

        支持两种布局：本插件的导出在条目中记录图片路径；
        preset studio 则按条目 ID 为每张图片命名。
        图片在需要时才解压（放进线程，避免大图卡住事件循环）；
        验证不通过的图片会丢弃，但不会因此使整个导入失败，
        因为素材文字仍值得保留。
        """
        from .core.image_format import guess_image_mime_and_ext, validate_image_signature

        blob = await asyncio.to_thread(images.get, str(item.image or "").strip())
        from_preview = False
        if not blob and source:
            blob = await asyncio.to_thread(previews.get, source)
            from_preview = bool(blob)
        if not blob:
            return (replace(item, image="", use_image=False), False) if item.image else (item, False)
        try:
            # 导入只认格式，不再按 24MB / 5000 万像素拦图。
            validate_image_signature(blob)
            _mime, ext = guess_image_mime_and_ext(blob)
        except Exception:
            logger.warning("[aiimg] 导入的配图看不懂，按无图导入：%s", item.name)
            return replace(item, image="", use_image=False), False
        try:
            rel = library.write_image(item.id, blob, ext)
        except (OSError, studio_mod.StudioError) as exc:
            logger.warning("[aiimg] 导入的配图写不进去：%s", exc)
            return replace(item, image="", use_image=False), False
        # 别人的包里预览图就是这条素材自己的图，所以默认启用。
        return replace(item, image=rel, use_image=True if from_preview else item.use_image), True

    async def _apply_studio_import(
        self,
        library: studio_mod.StudioLibrary,
        document: Any,
        images: studio_mod.LazyMedia,
        apply: bool,
        *,
        overwrite: bool = False,
    ) -> dict:
        """预览或提交一次导入，不受来源类型影响。"""
        if not isinstance(document, (dict, list)):
            document = str(document or "").strip()
        if not document:
            return {"ok": False, "error": "没有读到导入内容"}
        try:
            # 配图工作线程提交期间，不读取可能恰好跨版本的快照。
            async with self._studio_api_lock:
                items, revision = library.snapshot()
            plan = studio_mod.plan_import(
                document, items, overwrite=overwrite
            )
        except studio_mod.StudioError as exc:
            return {"ok": False, "error": str(exc)}
        previews = self._studio_previews(images)
        sources = list(plan.sources)
        if len(sources) != len(plan.items):
            sources = ["" for _ in plan.items]
        attached = sum(
            1
            for item, source in zip(plan.items, sources, strict=True)
            if str(item.image or "") in images or (bool(source) and source in previews)
        )
        if not apply:
            return {
                "ok": True,
                "preview": True,
                "will_import": len(plan.items),
                "with_images": attached,
                "skipped": plan.skipped,
                "duplicates": list(plan.duplicates),
                "ignored": plan.ignored,
                "ignored_defaults": plan.ignored,
                "overwrite": overwrite,
                "overwritten": len(plan.overwritten),
                "overwritten_names": list(plan.overwritten[:50]),
                "overwritten_more": max(0, len(plan.overwritten) - 50),
                "names": [item.name for item in plan.items[:20]],
                "message": plan.summary(),
            }
        if not plan.items:
            return {
                **self._studio_state(library),
                "imported": 0,
                "images": 0,
                "overwritten": 0,
                "summary": plan.summary(),
            }
        old_by_id = {item.id: item for item in items}
        # 导入是整库合并：一次可能带入几千条，和手工新增一样不设条数上限。
        prepared: list[studio_mod.Fragment] = []
        written_items: list[studio_mod.Fragment] = []
        packed = 0
        committed = False
        try:
            for item, source in zip(plan.items, sources, strict=True):
                fragment, written = await self._studio_import_image(library, item, images, previews, source)
                if written:
                    written_items.append(fragment)
                old = old_by_id.get(fragment.id)
                if old is not None and not fragment.image and old.has_image:
                    # 只换文字、或新配图无效时，保留快照中原来的配图。
                    fragment = replace(fragment, image=old.image, use_image=old.use_image)
                prepared.append(fragment)
                packed += 1 if written else 0
            replacements = {item.id: item for item in prepared if item.id in old_by_id}
            additions = [item for item in prepared if item.id not in old_by_id]
            merged = [replacements.get(item.id, item) for item in items]
            merged.extend(additions)
            async with self._studio_api_lock:
                if self._terminating:
                    return {"ok": False, "error": "插件未就绪"}
                try:
                    library.replace_all(merged, expected_revision=revision)
                except studio_mod.StudioError as exc:
                    return {"ok": False, "error": str(exc)}
                except OSError as exc:
                    logger.warning("[aiimg] 摄影棚导入提交失败（%s）", type(exc).__name__)
                    return {"ok": False, "error": "素材库写不进去，稍后再试"}
                committed = True
                for old in items:
                    new = replacements.get(old.id)
                    if new is not None and new.image != old.image:
                        old_target = library.resolve_image(old.image)
                        new_target = library.resolve_image(new.image) if new.image else None
                        if old_target is not None and old_target != new_target:
                            library.delete_image(old)
        finally:
            if not committed:
                # 冲突、取消和失败只回收本批唯一新文件，不prune其它批次的目录。
                # delete_image还会按当前库复核引用，不能依据旧快照删用户的图。
                for fragment in written_items:
                    try:
                        library.delete_image(fragment)
                    except Exception as exc:
                        logger.warning("[aiimg] 导入临时图回收失败（%s）", type(exc).__name__)
        logger.info(
            "[aiimg] 摄影棚导入 %d 条素材（覆盖 %d 条）、%d 张配图",
            len(prepared),
            len(plan.overwritten),
            packed,
        )
        state = self._studio_state(library)
        state["imported"] = len(prepared)
        state["images"] = packed
        state["overwritten"] = len(plan.overwritten)
        state["summary"] = plan.summary()
        return state

    @register.api(method="POST", path="/aiimg/studio/import", auth=True, summary="导入摄影棚素材")
    async def api_studio_import(self, payload: dict | None = None):
        library = self._studio_library()
        if library is None:
            return {"ok": False, "error": "插件未就绪"}
        body = payload if isinstance(payload, dict) else {}
        document = body.get("text")
        images: studio_mod.LazyMedia = studio_mod.LazyMedia({}, lambda name: b"")
        upload_id = str(body.get("upload_id") or "").strip()
        if upload_id:
            store = self._transfer_store()
            if store is None:
                return self._transfer_json({"ok": False, "error": "插件未就绪或正在停止"}, 503)
            try:
                meta, path = await self._run_api_io(store.resolve_upload, upload_id)
            except transfers_mod.TransferError as exc:
                return self._transfer_error_response(exc)
            except OSError:
                logger.warning("[aiimg] 读取上传文件失败", exc_info=True)
                return self._transfer_json({"ok": False, "error": "上传文件读不出来，请重新上传"}, 507)
            try:
                if meta.get("kind") == "archive":
                    document, images = await asyncio.to_thread(
                        self._read_studio_archive_path, path
                    )
                elif meta.get("kind") == "json":
                    document = await asyncio.to_thread(self._read_studio_json_path, path)
                else:
                    return self._transfer_json({"ok": False, "error": "只支持 .zip 或 .json 文件"}, 415)
            except studio_mod.StudioError as exc:
                return {"ok": False, "error": str(exc)}
        elif body.get("archive"):
            try:
                document, images = await asyncio.to_thread(
                    self._read_studio_archive, body.get("archive")
                )
            except studio_mod.StudioError as exc:
                return {"ok": False, "error": str(exc)}
        try:
            return await self._apply_studio_import(
                library,
                document,
                images,
                bool(body.get("apply")),
                overwrite=bool(body.get("overwrite")),
            )
        finally:
            images.close()

    @register.api(
        method="POST",
        path="/aiimg/studio/import-folder",
        auth=True,
        summary="从本机文件夹导入摄影棚素材",
    )
    async def api_studio_import_folder(self, payload: dict | None = None):
        library = self._studio_library()
        if library is None:
            return {"ok": False, "error": "插件未就绪"}
        body = payload if isinstance(payload, dict) else {}
        images: studio_mod.LazyMedia | None = None
        try:
            document, images = await asyncio.to_thread(
                self._read_studio_folder, body.get("path")
            )
        except studio_mod.StudioError as exc:
            return {"ok": False, "error": str(exc)}
        try:
            return await self._apply_studio_import(
                library,
                document,
                images,
                bool(body.get("apply")),
                overwrite=bool(body.get("overwrite")),
            )
        finally:
            if images is not None:
                images.close()

    def _studio_export_zip(
        self,
        library: studio_mod.StudioLibrary,
        items: Sequence[studio_mod.Fragment],
        output: BinaryIO,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        """分块将原配图和兼容格式的清单写进本次导出的磁盘 ZIP。"""
        import io
        import zipfile

        cancelled = cancel_check or (lambda: False)
        document = studio_mod.export_document(items)
        by_id = {item.id: item for item in items}
        packed = 0
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            rows = [*document.get("presets", []), *document.get("fragments", [])]
            for row in rows:
                if cancelled():
                    raise transfers_mod.ExportCancelled("导出已取消")
                item = by_id.get(str(row.get("id") or ""))
                if item is None or not item.has_image:
                    continue
                source = library.resolve_image(item.image)
                if source is None or not source.is_file():
                    logger.warning("[aiimg] 导出时找不到这张配图：%s", item.image)
                    continue
                arcname = f"images/{source.name}"
                row["image"] = arcname
                row["use_image"] = bool(item.use_image)
                # 图片本身已经压过；分块流式写盘，弱网取消时不必等整张大图写完。
                entry_info = zipfile.ZipInfo.from_file(source, arcname)
                entry_info.compress_type = zipfile.ZIP_STORED
                with source.open("rb") as reader, archive.open(
                    entry_info, "w", force_zip64=True
                ) as entry:
                    while True:
                        if cancelled():
                            raise transfers_mod.ExportCancelled("导出已取消")
                        chunk = reader.read(1024 * 1024)
                        if not chunk:
                            break
                        entry.write(chunk)
                packed += 1
            if cancelled():
                raise transfers_mod.ExportCancelled("导出已取消")
            with io.TextIOWrapper(
                archive.open("studio.json", "w", force_zip64=True), encoding="utf-8", newline="\n"
            ) as payload:
                json.dump(document, payload, ensure_ascii=False, indent=2)
        logger.info("[aiimg] 摄影棚导出 %d 条素材、%d 张配图", len(items), packed)

    async def _studio_export_response(self, ids: Any = None, *, selected: bool = False):
        target: Path | None = None

        def pack(library: studio_mod.StudioLibrary) -> dict | None:
            nonlocal target
            items = library.items()
            if selected:
                if not isinstance(ids, (list, tuple)):
                    return {"ok": False, "error": "没有选中素材"}
                wanted = {str(value or "").strip() for value in ids} - {""}
                if not wanted:
                    return {"ok": False, "error": "没有选中素材"}
                items = [item for item in items if item.id in wanted]
                if not items:
                    return {"ok": False, "error": "选中的素材已经不在了，刷新一下"}
            path = self._export_dir() / f".aiimg-studio-{uuid4().hex}.zip"
            # 排他创建成功后才拥有此文件；请求取消时受管线程会先完成关闭。
            with path.open("xb") as output:
                target = path
                self._studio_export_zip(library, items, output)
            return None

        try:
            error = await self._run_studio_api(pack, worker=True)
            if error is not None:
                return error
            assert target is not None
            stamp = time.strftime("%Y%m%d-%H%M%S")
            response = self._export_file_response(target, filename=f"studio-{stamp}.zip")
            target = None  # 从这里开始由下载响应在传输完成或断开后收尾。
            return response
        finally:
            if target is not None:
                self._remove_export(target)

    @register.api(method="GET", path="/aiimg/studio/export", auth=True, summary="导出摄影棚素材")
    async def api_studio_export(self):
        return await self._studio_export_response()

    @register.api(
        method="POST",
        path="/aiimg/studio/export-selected",
        auth=True,
        summary="导出选中的摄影棚素材",
    )
    async def api_studio_export_selected(self, payload: dict | None = None):
        ids = payload.get("ids") if isinstance(payload, dict) else None
        return await self._studio_export_response(ids, selected=True)

    # -- 传输：分块上传与可续传导出 ---------------------------------------

    def _transfer_store(self) -> transfers_mod.TransferStore | None:
        if self._terminating or not self._ready:
            return None
        return self._transfers

    @staticmethod
    def _transfer_json(
        payload: dict[str, Any], status_code: int = 200, headers: dict[str, str] | None = None,
    ):
        from fastapi.responses import JSONResponse

        return JSONResponse(payload, status_code=status_code, headers=headers)

    @classmethod
    def _transfer_error_response(cls, exc: transfers_mod.TransferError):
        headers: dict[str, str] = {}
        if exc.offset is not None:
            headers["X-Upload-Offset"] = str(exc.offset)
        return cls._transfer_json(exc.to_dict(), exc.status_code, headers or None)

    @staticmethod
    def _discard_transfer_archive(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    @register.api(method="POST", path="/aiimg/transfers/uploads", auth=True, summary="创建分块上传")
    async def api_transfer_upload_create(self, payload: dict | None = None):
        store = self._transfer_store()
        if store is None:
            return self._transfer_json({"ok": False, "error": "插件未就绪或正在停止"}, 503)
        body = payload if isinstance(payload, dict) else {}
        try:
            info = await self._run_api_io(store.create_upload, body.get("filename"), body.get("size"))
        except transfers_mod.TransferError as exc:
            return self._transfer_error_response(exc)
        except OSError:
            logger.warning("[aiimg] 创建上传会话失败", exc_info=True)
            return self._transfer_json({"ok": False, "error": "创建上传失败，请稍后重试"}, 507)
        self._schedule_transfer_cleanup()
        return self._transfer_json(info, 201, {"X-Upload-Offset": str(info.get("offset", 0))})

    @register.api(method="GET", path="/aiimg/transfers/uploads/{upload_id}", auth=True, summary="查询上传进度")
    async def api_transfer_upload_status(self, upload_id: str):
        store = self._transfer_store()
        if store is None:
            return self._transfer_json({"ok": False, "error": "插件未就绪或正在停止"}, 503)
        try:
            info = await self._run_api_io(store.get_upload, upload_id)
        except transfers_mod.TransferError as exc:
            return self._transfer_error_response(exc)
        except OSError:
            logger.warning("[aiimg] 查询上传进度失败", exc_info=True)
            return self._transfer_json({"ok": False, "error": "上传记录读不出来，请重新上传"}, 507)
        return self._transfer_json(info, 200, {"X-Upload-Offset": str(info.get("offset", 0))})

    @register.api(method="PUT", path="/aiimg/transfers/uploads/{upload_id}", auth=True, summary="上传文件分块")
    async def api_transfer_upload_chunk(self, request: kira_runtime.WebRequest, upload_id: str):
        from starlette.requests import ClientDisconnect

        store = self._transfer_store()
        if store is None:
            return self._transfer_json({"ok": False, "error": "插件未就绪或正在停止"}, 503)
        try:
            lock = store.upload_lock(upload_id)
        except transfers_mod.TransferError as exc:
            return self._transfer_error_response(exc)
        raw_offset = request.headers.get("x-upload-offset")
        try:
            offset = int(str(raw_offset))
        except (TypeError, ValueError):
            return self._transfer_json({"ok": False, "error": "缺少有效的 X-Upload-Offset"}, 400)
        if offset < 0:
            return self._transfer_json({"ok": False, "error": "上传位置无效"}, 400)
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                if int(declared) > transfers_mod.MAX_UPLOAD_CHUNK_BYTES:
                    return self._transfer_json({"ok": False, "error": "单次上传块太大，请减少分块大小"}, 413)
            except ValueError:
                pass
        async with lock:
            if self._terminating:
                return self._transfer_json({"ok": False, "error": "插件正在停止，暂时不能上传"}, 503)
            try:
                await self._run_api_io(store.get_upload, upload_id)
            except transfers_mod.TransferError as exc:
                return self._transfer_error_response(exc)
            except OSError:
                logger.warning("[aiimg] 读取上传进度失败", exc_info=True)
                return self._transfer_json({"ok": False, "error": "上传记录读不出来，请重新上传"}, 507)
            buffer = bytearray()
            try:
                async for piece in request.stream():
                    if not piece:
                        continue
                    if len(buffer) + len(piece) > transfers_mod.MAX_UPLOAD_CHUNK_BYTES:
                        return self._transfer_json({"ok": False, "error": "单次上传块太大，请减少分块大小"}, 413)
                    buffer.extend(piece)
            except ClientDisconnect:
                return self._transfer_json({"ok": False, "error": "上传中断，请从已上传位置继续"}, 499)
            try:
                info = await self._run_api_io(store.append_upload, upload_id, offset, bytes(buffer))
            except transfers_mod.TransferError as exc:
                return self._transfer_error_response(exc)
            except OSError:
                logger.warning("[aiimg] 写入上传分块失败", exc_info=True)
                return self._transfer_json({"ok": False, "error": "上传内容写不进去，请稍后重试"}, 507)
            return self._transfer_json(info, 200, {"X-Upload-Offset": str(info.get("offset", 0))})

    @register.api(method="DELETE", path="/aiimg/transfers/uploads/{upload_id}", auth=True, summary="取消上传")
    async def api_transfer_upload_delete(self, upload_id: str):
        store = self._transfer_store()
        if store is None:
            return self._transfer_json({"ok": False, "error": "插件未就绪或正在停止"}, 503)
        try:
            await self._run_api_io(store.delete_upload, upload_id)
        except transfers_mod.TransferError as exc:
            return self._transfer_error_response(exc)
        except OSError:
            logger.warning("[aiimg] 删除上传会话失败", exc_info=True)
            return self._transfer_json({"ok": False, "error": "上传记录删不掉，请稍后再试"}, 507)
        return self._transfer_json({"ok": True, "upload_id": upload_id, "deleted": True})

    @register.api(method="POST", path="/aiimg/transfers/exports", auth=True, summary="创建可续传导出任务")
    async def api_transfer_export_create(self, payload: dict | None = None):
        store = self._transfer_store()
        if store is None:
            return self._transfer_json({"ok": False, "error": "插件未就绪或正在停止"}, 503)
        body = payload if isinstance(payload, dict) else {}
        kind = str(body.get("kind") or "").strip().lower()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        if kind == "gallery":
            raw = body.get("filters") if isinstance(body.get("filters"), dict) else {}
            try:
                filters = self._gallery_request_filters(
                    str(raw.get("q") or ""), str(raw.get("kind") or ""),
                    raw.get("favorite", -1), str(raw.get("sort") or "new"),
                    str(raw.get("date_from") or ""), str(raw.get("date_to") or ""),
                    str(raw.get("batch") or ""), str(raw.get("model") or ""),
                )
            except ValueError as exc:
                return self._transfer_json({"ok": False, "error": str(exc)}, 422)
            options = {"filters": filters}
            filename = f"aiimg-gallery-{stamp}.zip"
            if self._gallery is None:
                return self._transfer_json({"ok": False, "error": "插件未就绪"}, 503)
        elif kind == "studio":
            if self._studio is None:
                return self._transfer_json({"ok": False, "error": "插件未就绪"}, 503)
            raw_ids = body.get("ids")
            if raw_ids is None:
                ids = None
            elif isinstance(raw_ids, (list, tuple)):
                ids = []
                for value in raw_ids:
                    text = str(value or "").strip()
                    if text and text not in ids:
                        ids.append(text)
                if not ids:
                    return self._transfer_json({"ok": False, "error": "没有选中素材"}, 400)
            else:
                return self._transfer_json({"ok": False, "error": "ids 必须是数组或留空"}, 400)
            options = {"ids": ids}
            filename = f"studio-{stamp}.zip"
        else:
            return self._transfer_json({"ok": False, "error": "不支持的导出类型"}, 400)
        try:
            job = await self._run_api_io(store.create_export, kind, filename)
        except transfers_mod.TransferError as exc:
            return self._transfer_error_response(exc)
        except OSError:
            logger.warning("[aiimg] 创建导出任务失败", exc_info=True)
            return self._transfer_json({"ok": False, "error": "创建导出任务失败，请稍后重试"}, 507)
        export_id = str(job["export_id"])
        store.begin_export_work(export_id)
        try:
            task = asyncio.create_task(self._run_transfer_export_job(export_id, kind, options))
        except Exception:
            store.end_export_work(export_id)
            logger.warning("[aiimg] 启动导出任务失败", exc_info=True)
            try:
                await self._run_api_io(
                    lambda: store.finish_export(
                        export_id, status="failed", error="导出任务没有启动"
                    )
                )
            except Exception:
                logger.warning("[aiimg] 回收未启动的导出任务失败", exc_info=True)
            return self._transfer_json({"ok": False, "error": "导出任务没有启动，请稍后重试"}, 503)
        self._export_tasks.add(task)
        task.add_done_callback(self._export_tasks.discard)
        self._schedule_transfer_cleanup()
        return self._transfer_json(job, 202)

    @register.api(method="GET", path="/aiimg/transfers/exports/{export_id}", auth=True, summary="查询导出任务")
    async def api_transfer_export_status(self, export_id: str):
        store = self._transfer_store()
        if store is None:
            return self._transfer_json({"ok": False, "error": "插件未就绪或正在停止"}, 503)
        try:
            info = await self._run_api_io(store.get_export, export_id)
        except transfers_mod.TransferError as exc:
            return self._transfer_error_response(exc)
        except OSError:
            logger.warning("[aiimg] 查询导出任务失败", exc_info=True)
            return self._transfer_json({"ok": False, "error": "导出记录读不出来，请稍后再试"}, 507)
        return self._transfer_json(info)

    @register.api(
        method="GET", path="/aiimg/transfers/exports/{export_id}/file", auth=True,
        summary="下载导出文件（支持断点续传）",
    )
    async def api_transfer_export_file(self, export_id: str):
        from fastapi.responses import FileResponse

        store = self._transfer_store()
        if store is None:
            return self._transfer_json({"ok": False, "error": "插件未就绪或正在停止"}, 503)
        try:
            info, path = await self._run_api_io(store.prepare_download, export_id)
        except transfers_mod.TransferError as exc:
            return self._transfer_error_response(exc)
        except OSError:
            logger.warning("[aiimg] 读取导出文件失败", exc_info=True)
            return self._transfer_json({"ok": False, "error": "导出文件读不出来，请稍后再试"}, 507)

        class _TransferDownloadResponse(FileResponse):
            async def __call__(self, scope, receive, send):
                async def send_standard_range(message):
                    # Starlette 0.50 的 416 头少了 bytes 前缀，这里补成标准格式。
                    if message.get("type") == "http.response.start" and message.get("status") == 416:
                        headers = []
                        for key, value in message.get("headers", []):
                            if key.lower() == b"content-range" and value.startswith(b"*/"):
                                value = b"bytes " + value
                            headers.append((key, value))
                        message = {**message, "headers": headers}
                    await send(message)

                try:
                    await super().__call__(scope, receive, send_standard_range)
                finally:
                    store.end_download(export_id)

        try:
            return _TransferDownloadResponse(
                path, media_type="application/zip", filename=info["filename"],
                headers={"Cache-Control": "no-store"},
            )
        except Exception:
            store.end_download(export_id)
            logger.warning("[aiimg] 初始化导出文件响应失败", exc_info=True)
            return self._transfer_json({"ok": False, "error": "导出文件暂时打不开，请稍后再试"}, 507)

    @register.api(method="DELETE", path="/aiimg/transfers/exports/{export_id}", auth=True, summary="取消或删除导出")
    async def api_transfer_export_delete(self, export_id: str):
        store = self._transfer_store()
        if store is None:
            return self._transfer_json({"ok": False, "error": "插件未就绪或正在停止"}, 503)
        try:
            result = await self._run_api_io(store.cancel_export, export_id)
        except transfers_mod.TransferError as exc:
            return self._transfer_error_response(exc)
        except OSError:
            logger.warning("[aiimg] 取消导出失败", exc_info=True)
            return self._transfer_json({"ok": False, "error": "导出记录删不掉，请稍后再试"}, 507)
        return self._transfer_json(result)

    def _transfer_studio_export(
        self, library: studio_mod.StudioLibrary, ids: list[str] | None, archive: Path,
        cancel_check: Callable[[], bool],
    ) -> None:
        items = library.items()
        if ids is not None:
            wanted = set(ids)
            items = [item for item in items if item.id in wanted]
            if not items:
                raise studio_mod.StudioError("选中的素材已经不在了，刷新一下")
        with archive.open("xb") as output:
            self._studio_export_zip(library, items, output, cancel_check=cancel_check)

    async def _run_transfer_export_job(self, export_id: str, kind: str, options: dict[str, Any]) -> None:
        store = self._transfers
        if store is None:
            return
        archive = store.export_archive(export_id)
        last_check = [0.0]

        def cancelled() -> bool:
            now = time.monotonic()
            if now - last_check[0] < 0.25:
                return False
            last_check[0] = now
            return store.is_export_cancelled(export_id)

        try:
            if kind == "gallery":
                if self._gallery is None:
                    raise RuntimeError("图库未就绪")
                await self._ensure_gallery_history()
                await self._run_gallery_worker(
                    gallery_export_mod.export_gallery, self._gallery, archive,
                    cancel_check=cancelled, **options["filters"],
                )
            else:
                result = await self._run_studio_api(
                    self._transfer_studio_export, options.get("ids"), archive, cancelled, worker=True,
                )
                if isinstance(result, dict):
                    raise RuntimeError(str(result.get("error") or "摄影棚导出失败"))
            size = archive.stat().st_size
            store.finish_export(export_id, status="ready", size=size)
        except transfers_mod.ExportCancelled:
            self._discard_transfer_archive(archive)
            store.finish_export(export_id, status="failed", error="导出已取消")
        except asyncio.CancelledError:
            self._discard_transfer_archive(archive)
            store.finish_export(export_id, status="failed", error="插件停止，导出已取消")
            raise
        except Exception as exc:
            self._discard_transfer_archive(archive)
            logger.warning("[aiimg] 传输导出失败（%s）", type(exc).__name__)
            store.finish_export(export_id, status="failed", error="导出失败，请稍后重试")
        finally:
            store.end_export_work(export_id)
            self._schedule_transfer_cleanup()

    @register.api(method="GET", path="/aiimg/files", auth=True, summary="合影人物参考图列表")
    async def api_files(self):
        return {"files": self._ref_items(), "mode": "people"}

    async def _run_refs_api(self, operation: Callable[..., Any], payload: dict, *, worker: bool = False):
        # 上传、改角色、绑定和排序都读取再改写同一个索引，不能并行提交。
        async with self._refs_api_lock:
            if self._terminating:
                return {"ok": False, "error": "插件未就绪"}
            if worker:
                return await self._run_api_io(operation, payload)
            return operation(payload)

    @register.api(method="POST", path="/aiimg/files/upload", auth=True, summary="上传自拍参考图")
    async def api_files_upload(self, payload: dict):
        return await self._run_refs_api(self._files_upload, payload, worker=True)

    def _files_upload(self, payload: dict):
        from .core.image_format import (
            decode_base64_image,
            guess_image_mime_and_ext,
            validate_image_bytes,
        )

        body = payload if isinstance(payload, dict) else {}
        name = str(body.get("name") or "")
        data_url = str(body.get("data_url") or "")
        # 先按字符串长度挡一道，超大内容不进入解码。
        if len(data_url) > 14 * 1024 * 1024:
            logger.warning(
                "[aiimg] 上传参考图被挡：内容 %.1f MB，超过 10MB 上限",
                len(data_url) / (1024 * 1024),
            )
            return {"ok": False, "error": "单张参考图不要超过 10MB"}
        try:
            data = decode_base64_image(data_url)
        except ValueError as exc:
            return {"ok": False, "error": str(exc) or "只支持 jpg、png、webp"}
        if not data:
            return {"ok": False, "error": "没有读到图片内容"}
        if len(data) > 10 * 1024 * 1024:
            return {"ok": False, "error": "单张参考图不要超过 10MB"}
        try:
            validate_image_bytes(data)
        except Exception:
            return {"ok": False, "error": "只支持 jpg、png、webp"}
        _mime, ext = guess_image_mime_and_ext(data)
        ext = (ext or "").lstrip(".").lower()
        if ext not in {"jpg", "jpeg", "png", "webp"}:
            return {"ok": False, "error": "只支持 jpg、png、webp"}
        stem = Path(str(name or "reference")).stem[:40] or "reference"
        safe = "".join(ch for ch in stem if ch.isalnum() or ch in "-_") or "reference"
        # 同秒同名或截断同名也必须生成独立文件，绝不替已绑定人物换脸。
        filename = f"refs/{safe[:24]}-{int(time.time())}-{uuid4().hex}.{ext}"
        target = self._data_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        # 参考图扫描跳过隐藏文件，避免其它读取看到尚未写完的图。
        staging = target.with_name(f".{target.name}.upload")
        output = staging.open("xb")
        try:
            with output:
                output.write(data)
            if target.exists() or target.is_symlink():
                raise FileExistsError(target)
            staging.replace(target)
        finally:
            staging.unlink(missing_ok=True)
        try:
            refs_mod.append_entry(self._data_dir, filename)
        except OSError as exc:
            # 索引读不出来时宁可不登记，也不要把别的人物的名字和授权洗掉。
            logger.error("[aiimg] 参考图索引读不出来，%s 没有登记：%s", filename, exc)
            return {"ok": False, "error": _INDEX_BUSY}
        logger.info(
            "[aiimg] 上传参考图 %s（%dB，原始名 %s），现共 %d 张",
            filename,
            len(data),
            clip(name, 60) or "-",
            len(self._ref_items()),
        )
        return {"ok": True, "files": self._ref_items()}

    @register.api(method="POST", path="/aiimg/files/role", auth=True, summary="设置自拍参考图角色")
    async def api_files_role(self, payload: dict):
        return await self._run_refs_api(self._files_role, payload)

    def _files_role(self, payload: dict):
        from fastapi import HTTPException

        body = payload if isinstance(payload, dict) else {}
        name = str(body.get("name") or "").strip()
        role = str(body.get("role") or "").strip().lower()
        if not name:
            return {"ok": False, "error": "没有指定文件"}
        if self._data_dir is None:
            return {"ok": False, "error": "插件数据目录还没有准备好"}
        try:
            refs_mod.set_role(self._data_dir, name, role)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except KeyError:
            return {"ok": False, "error": "文件不存在"}
        except OSError as exc:
            logger.error("[aiimg] 参考图索引读不出来，角色没有改：%s", exc)
            return {"ok": False, "error": _INDEX_BUSY}
        logger.info("[aiimg] 参考图 %s 角色改为 %s", name, role)
        return {"ok": True, "files": self._ref_items()}

    @register.api(method="POST", path="/aiimg/files/person", auth=True, summary="给参考图绑定人物")
    async def api_files_person(self, payload: dict):
        return await self._run_refs_api(self._files_person, payload)

    def _files_person(self, payload: dict):
        from fastapi import HTTPException

        body = payload if isinstance(payload, dict) else {}
        file = str(body.get("name") or "").strip()
        person = str(body.get("person") or "").strip()
        user_id = body.get("user_id") if "user_id" in body else None
        allowed_senders = body.get("allowed_senders") if "allowed_senders" in body else None
        if not file:
            return {"ok": False, "error": "没有指定文件"}
        if self._data_dir is None:
            return {"ok": False, "error": "插件数据目录还没有准备好"}
        try:
            refs_mod.set_person(self._data_dir, file, person, user_id, allowed_senders)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except KeyError:
            return {"ok": False, "error": "文件不存在"}
        except OSError as exc:
            logger.error("[aiimg] 参考图索引读不出来，人物没有绑上：%s", exc)
            return {"ok": False, "error": _INDEX_BUSY}
        logger.info("[aiimg] 参考图 %s 绑定人物「%s」", file, person or "-")
        return {"ok": True, "files": self._ref_items()}

    @register.api(method="POST", path="/aiimg/files/order", auth=True, summary="调整自拍参考图顺序")
    async def api_files_order(self, payload: dict):
        return await self._run_refs_api(self._files_order, payload)

    def _files_order(self, payload: dict):
        from fastapi import HTTPException

        body = payload if isinstance(payload, dict) else {}
        names = body.get("names")
        if not isinstance(names, list) or not names:
            raise HTTPException(400, "排序需要提供全部参考图文件名")
        if self._data_dir is None:
            return {"ok": False, "error": "插件数据目录还没有准备好"}
        try:
            refs_mod.reorder(self._data_dir, list(names))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except OSError as exc:
            logger.error("[aiimg] 参考图索引读不出来，顺序没有改：%s", exc)
            return {"ok": False, "error": _INDEX_BUSY}
        logger.info("[aiimg] 参考图顺序改为：%s", " → ".join(Path(str(n)).name for n in names))
        return {"ok": True, "files": self._ref_items()}

    @register.api(method="POST", path="/aiimg/files/delete", auth=True, summary="删除自拍参考图")
    async def api_files_delete(self, payload: dict):
        return await self._run_refs_api(self._files_delete, payload)

    def _files_delete(self, payload: dict):
        body = payload if isinstance(payload, dict) else {}
        target = str(body.get("name") or "").strip()
        if not target:
            return {"ok": False, "error": "没有指定文件"}
        path = (self._data_dir / target).resolve()
        root = self._refs_dir().resolve()
        if root not in path.parents or refs_mod.is_protected(path.name):
            return {"ok": False, "error": "文件不存在"}
        if path.exists():
            try:
                path.unlink()
            except OSError as exc:
                logger.warning("[aiimg] 删除参考图失败：%s", exc)
        try:
            refs_mod.remove_entry(self._data_dir, target)
        except OSError as exc:
            logger.error("[aiimg] 参考图索引读不出来，%s 还留在索引里：%s", target, exc)
            return {"ok": False, "error": _INDEX_BUSY}
        logger.info("[aiimg] 删除参考图 %s，剩 %d 张", target, len(self._ref_items()))
        return {"ok": True, "files": self._ref_items()}

    @register.api(method="GET", path="/aiimg/files/raw", auth=True, summary="查看自拍参考图")
    async def api_files_raw(self, name: str = "", thumb: int = 0):
        target = str(name or "").strip()
        path = (self._data_dir / target).resolve()
        root = self._refs_dir().resolve()
        if (
            not target
            or root not in path.parents
            or not path.exists()
            or refs_mod.is_protected(path.name)
        ):
            return {"ok": False, "error": "文件不存在"}
        from .core.image_format import image_data_url, thumbnail_webp

        try:
            data = await asyncio.to_thread(path.read_bytes)
            if int(thumb or 0):
                # 人物库网格只画一张小图，把 1254 像素的原图整张塞进 JSON 太浪费。
                data = await asyncio.to_thread(thumbnail_webp, data, 320, 80, "jpeg")
        except OSError as exc:
            logger.warning("[aiimg] 参考图 %s 读不出来：%s", path.name, exc)
            return {"ok": False, "error": "文件读不出来"}
        return {"ok": True, "data_url": image_data_url(data), "name": path.name}

