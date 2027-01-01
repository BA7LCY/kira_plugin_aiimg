"""插件与 WebUI 共用的配置 schema 辅助函数。

框架读取 ``schema.json`` 渲染自带设置页；插件 WebUI
结合相同文件与下方连接模板目录提供更完整的编辑界面，
让每个配置项只维护一份说明。
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any
from collections.abc import Callable

from .chains import FEATURES, parse_chain_item
from .credential_guard import CredentialValueError, credential_text
from . import model_presets as models_mod
from . import upload_queue, upload_transport
from .provider_registry import REQUIRED_FIELDS

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema.json"

IMPORT_FEATURES: tuple[str, ...] = tuple(
    feature for feature in FEATURES if feature != "generate_image_batch"
)

FEATURE_LABELS: dict[str, dict[str, str]] = {
    "generate_image": {
        "label": "文生图",
        "hint": "只给文字时的出图顺序。只用所选服务商，不补其他家；留空时拒绝请求，请先配置链路。",
    },
    "edit_image": {
        "label": "改图",
        "hint": "带参考图改图时的顺序。只在所选服务商中回退，不支持改图的项会跳过；留空时拒绝请求。",
    },
    "generate_selfie": {
        "label": "自拍",
        "hint": "自拍须单独配置支持改图的服务商；留空时拒绝请求，不沿用改图链路。",
    },
    "generate_image_batch": {
        "label": "批量生图",
        "hint": "批量复用文生图链路；文生图链路留空时拒绝请求。",
    },
    "generate_video": {
        "label": "视频",
        "hint": "文生视频、图生视频的顺序。只用所选服务商；留空时拒绝请求，请先配置链路。",
    },
}

TEMPLATE_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "key": "openai_images",
        "label": "OpenAI Images",
        "kind": "image",
        "summary": "标准生图接口：单独的生图、改图地址，最常见的对接方式。",
        "fields": (
            "base_url",
            "api_keys",
            "default_size",
            "generate_request_mode",
            "edit_request_mode",
            "async_mode",
            "poll_interval",
            "async_task",
            "key_cooldown_seconds",
            "extra_body",
            "proxy_url",
            "timeout",
            "max_retries",
            "max_concurrent",
        ),
    },
    {
        "key": "openai_chat",
        "label": "OpenAI Chat",
        "kind": "image",
        "summary": "对话接口出图：把提示词发给对话模型，再从回复里取出图片；Gemini 系和各类网关常用。",
        "fields": (
            "base_url",
            "api_keys",
            "default_size",
            "prompt_template",
            "generate_request_mode",
            "edit_request_mode",
            "key_cooldown_seconds",
            "extra_body",
            "proxy_url",
            "timeout",
            "max_retries",
            "max_concurrent",
        ),
    },
    {
        "key": "openai_full_url_images",
        "label": "完整地址",
        "kind": "image",
        "summary": "生图和改图各填一个完整地址，接口路径不标准时用这个。",
        "fields": (
            "full_generate_url",
            "full_edit_url",
            "api_keys",
            "edit_model",
            "default_size",
            "generate_request_mode",
            "edit_request_mode",
            "key_cooldown_seconds",
            "extra_body",
            "proxy_url",
            "timeout",
            "max_retries",
            "max_concurrent",
        ),
    },
    {
        "key": "gemini_native",
        "label": "Gemini 官方格式",
        "kind": "image",
        "summary": "Gemini 官方 generateContent 接口（也兼容 flow2api 的同组端点）：文字加参考图发过去，图片以 inlineData 返回。尺寸只能用宽高比加分辨率档位近似。",
        "fields": (
            "base_url",
            "api_keys",
            "default_size",
            "thinking_level",
            "key_cooldown_seconds",
            "extra_body",
            "proxy_url",
            "timeout",
            "max_retries",
            "max_concurrent",
        ),
        "field_overrides": {
            "default_size": {
                "hint": "这是本连接的默认画幅。它只在其他来源都没有指定画幅时生效；Gemini 官方格式请填具体像素尺寸，例如 1024x1024（方图、1K 档）、1152x2048（竖版、2K 档）、756x1344（竖版、1K 档）；系统会把它换算成比例和分辨率档位，实际像素由服务商决定。只写 9:16 或 4K，或写 9:16 2K、3:4 4K 这种“比例 + 档位”组合，在这一栏当前不会按预期生效；要按比例和档位设置，请写在功能链路的画幅里，例如 9:16 2K。",
            },
        },
    },
    {
        "key": "gitee_ai",
        "label": "Gitee AI 生图",
        "kind": "image",
        "summary": "调 Gitee AI 接口生图：文生图走 OpenAI 兼容同步接口 /images/generations（默认模型 z-image-turbo），改图走异步接口 /async/images/edits 后轮询结果。",
        "fields": (
            "base_url",
            "api_keys",
            "default_size",
            "num_inference_steps",
            "poll_interval",
            "key_cooldown_seconds",
            "extra_body",
            "proxy_url",
            "timeout",
            "max_retries",
            "max_concurrent",
        ),
    },
    {
        "key": "flow_tools",
        "label": "Flow 图像工具",
        "kind": "image",
        "summary": "flow2api 的 Flow 专用接口：一张图分割出区域、拆成图层、放大，或生成/读取 SVG 矢量图。用 flow_image_tool 工具调用，不走普通生图链。",
        "fields": (
            "base_url",
            "api_keys",
            "key_cooldown_seconds",
            "extra_body",
            "proxy_url",
            "timeout",
            "max_retries",
            "max_concurrent",
        ),
    },
    {
        "key": "agnes_video",
        "label": "Agnes 视频",
        "kind": "video",
        "summary": "提交视频任务后按固定间隔查询结果，支持文生视频和图生视频。",
        "fields": (
            "label",
            "base_url",
            "api_keys",
            "mode",
            "seconds",
            "size",
            "aspect_ratio",
            "request_interval_seconds",
            "timeout_seconds",
            "request_timeout_seconds",
            "poll_interval_seconds",
            "max_retries",
            "max_concurrent",
            "extra_body",
        ),
        "field_overrides": {
            "base_url": {"label": "API 地址"},
            "api_keys": {"label": "API Key"},
            "max_retries": {
                "label": "查询临时错误重试次数",
                "hint": "只重试查询，不重新创建结果不明的任务，默认 3。",
                "minimum": 0,
                "maximum": 5,
            },
            "extra_body": {
                "label": "额外请求体（高级）",
                "hint": "可配置 seed、first_frame、last_frame、images、audios。Flash 最多 5 张图片和 3 段音频，不支持 videos。",
            },
        },
    },
    {
        "key": "flow2api_video",
        "label": "flow2api 视频",
        "kind": "video",
        "summary": "通过 flow2api 生成视频，支持 Gemini 官方与 OpenAI 兼容两种接口，可文生、图生、首尾帧或参考图；画幅仅 16:9/9:16。连接页可留空设置默认时长（3-15 秒）与画幅，generate_video 传入优先，未传且连接留空时由 flow2api/模型决定；不接受音频文件，Omni 的原生音轨随视频返回。",
        "fields": (
            "base_url",
            "api_protocol",
            "api_keys",
            "default_seconds",
            "default_aspect_ratio",
            "generate_request_mode",
            "timeout_seconds",
            "max_concurrent",
        ),
        "field_overrides": {
            "base_url": {
                "label": "API 地址",
                "hint": "OpenAI 兼容协议填到 /v1 这一层（如 http://127.0.0.1:8000/v1）；Gemini 官方协议填站点根、/v1beta 或 /models 均可，插件会拼到对应模型的 generateContent/streamGenerateContent 端点。",
                "example": "http://127.0.0.1:8000/v1",
            },
            "api_protocol": {
                "label": "接口协议",
                "options": ["openai", "gemini"],
                "hint": "openai 走 /v1/chat/completions；gemini 走 Gemini 官方 /v1beta/models/{model}:generateContent 或 streamGenerateContent。1.3.0 的旧连接没有该字段时按 openai 处理。",
            },
            "default_seconds": {
                "label": "视频时长(秒)",
                "hint": "连接级默认时长，可留空；填 3 到 15 的整数（秒）。generate_video 传入 seconds 时以工具参数为准；两者都留空时不发送 durationSeconds，由 flow2api/模型决定。",
                "example": "6",
            },
            "default_aspect_ratio": {
                "label": "画幅",
                "hint": "连接级默认画幅，可留空；只能填 16:9 或 9:16。generate_video 传入 aspect_ratio 时以工具参数为准；两者都留空时不发送 aspectRatio，由 flow2api/模型决定。旧连接没有该项时留空。",
                "example": "9:16",
            },
            "generate_request_mode": {
                "label": "视频请求方式",
                "options": ["stream", "non_stream"],
                "hint": "stream 使用 SSE 流式返回，non_stream 使用普通 JSON 返回；Gemini 对应 streamGenerateContent 与 generateContent。默认 stream。",
            },
            "timeout_seconds": {
                "label": "视频超时秒数",
                "hint": "整次视频生成（含响应读取）最多等待多久，默认 1800 秒。",
            },
        },
    },
    {
        "key": "tensorart_tams",
        "label": "TensorArt TAMS（图片与视频）",
        "kind": "image_video",
        "capabilities": ["image", "video"],
        "summary": "同一连接用于图片和视频；LoRA、工作流模板和节点图写在每个模型行的「参数」里。",
        "fields": (
            "base_url",
            "api_keys",
            "default_size",
            "tams",
            "balance_app_id",
            "balance_login_token",
            "proxy_url",
            "timeout_seconds",
            "request_timeout_seconds",
            "poll_interval_seconds",
            "max_retries",
            "max_concurrent",
            "key_cooldown_seconds",
        ),
        "field_overrides": {
            "base_url": {
                "label": "TAMS API 地址",
                "hint": "填写 TAMS API 根地址，不是 OpenAI 兼容接口地址。",
                "example": "",
            },
            "max_concurrent": {
                "hint": "图片与视频共用这个服务商的并发上限，0 表示不限制。",
            },
            "poll_interval_seconds": {
                "hint": "图片与视频任务查询间隔，默认 5 秒。",
            },
            "max_retries": {
                "hint": "临时错误重试次数；结果不明的创建任务不会自动重复提交。",
            },
        },
    },
)

FIELD_META: dict[str, dict[str, Any]] = {
    "id": {
        "label": "服务商 ID",
        "type": "text",
        "hint": "起个好认的短名字，链路里用它引用。只能用字母、数字、下划线、短横线或中文。",
        "example": "main",
    },
    "label": {
        "label": "显示名称",
        "type": "text",
        "hint": "只用来在页面和日志里显示，可以留空。",
        "example": "主力出图",
    },
    "api_key": {
        "label": "API Key",
        "type": "textarea",
        "hint": "一行一个。填多个时会轮流使用，某个密钥失败会换下一个。",
        "example": "sk-xxxx",
    },
    "mode": {
        "label": "生成模式",
        "type": "select",
        "options": ["auto", "text", "keyframe", "reference"],
        "hint": "auto：没有图片时用文生视频，有图片时用首帧；text：只用文字；keyframe：把图片当首帧；reference：把图片当风格与内容参考。",
    },
    "seconds": {
        "label": "视频时长(秒)",
        "type": "text",
        "hint": "按服务商支持的档位填，Agnes 常见为 5、10、12、15。",
        "example": "12",
    },
    "size": {
        "label": "分辨率",
        "type": "text",
        "hint": "常见为 720P、1080P，按服务商支持的档位填。",
        "example": "720P",
    },
    "aspect_ratio": {
        "label": "画幅",
        "type": "text",
        "hint": "常见为 16:9、9:16、1:1，按服务商支持的档位填。",
        "example": "16:9",
    },
    "default_seconds": {
        "label": "视频时长(秒)",
        "type": "text",
        "hint": "flow2api 视频连接级默认时长，可留空；填 3 到 15 的整数（秒）。工具传入 seconds 时优先，两者都留空时不发送 durationSeconds。",
        "example": "6",
    },
    "default_aspect_ratio": {
        "label": "画幅",
        "type": "text",
        "hint": "flow2api 视频连接级默认画幅，可留空；只能填 16:9 或 9:16。工具传入 aspect_ratio 时优先，两者都留空时不发送 aspectRatio。",
        "example": "9:16",
    },
    "request_interval_seconds": {
        "label": "请求最短间隔(秒)",
        "type": "integer",
        "hint": "创建与查询共用额度，按密钥持久化限速，跨插件重载保持，默认 61。",
        "minimum": 1,
        "maximum": 600,
    },
    "timeout_seconds": {
        "label": "任务总超时(秒)",
        "type": "integer",
        "hint": "一个视频任务最多等多久，默认 1800。",
        "minimum": 120,
        "maximum": 7200,
    },
    "request_timeout_seconds": {
        "label": "单次请求超时(秒)",
        "type": "integer",
        "hint": "创建或查询单次请求最多等多久，默认 120。",
        "minimum": 10,
        "maximum": 300,
    },
    "poll_interval_seconds": {
        "label": "轮询间隔(秒)",
        "type": "integer",
        "hint": "提交后每隔多少秒查一次结果，默认 61。",
        "minimum": 1,
        "maximum": 600,
    },
    "base_url": {
        "label": "接口地址",
        "type": "text",
        "hint": "填到 /v1 这一层就行，后面的生图、改图路径会自动接上。",
        "example": "https://api.example.com/v1",
        "required": True,
    },
    "api_keys": {
        "label": "密钥",
        "type": "textarea",
        "hint": "一行一个。填多个时会轮流使用，某个密钥失败会换下一个。",
        "example": "sk-xxxx\nsk-yyyy",
    },
    "edit_model": {
        "label": "改图模型",
        "type": "text",
        "hint": "改图要换另一个模型时才填，留空就用模型目录里的模型。",
    },
    "default_size": {
        "label": "默认画幅",
        "type": "text",
        "hint": "可写 1024x1024、4K 或 3:4 4K。留空用设置里的默认输出。",
        "example": "1024x1024",
    },
    "extra_body": {
        "label": "额外参数",
        "type": "json",
        "hint": "原样并入请求体，例如 {\"quality\": \"high\"}。不确定就留空。",
    },
    "proxy_url": {
        "label": "代理地址",
        "type": "text",
        "hint": "需要走代理时填，例如 http://127.0.0.1:7890。留空表示直连。",
    },
    "timeout": {
        "label": "超时秒数",
        "type": "integer",
        "hint": "单次请求最多等多久，默认 600。",
        "minimum": 1,
        "maximum": 3600,
    },
    "thinking_level": {
        "label": "思考强度",
        "type": "text",
        "hint": "Gemini 官方接口的思考强度，填 low、medium 或 high；留空不发送。",
    },
    "num_inference_steps": {
        "label": "推理步数",
        "type": "integer",
        "hint": "Gitee AI 生图时的扩散步数，默认 4；填 0 表示不发送、用接口默认。",
        "minimum": 0,
        "maximum": 100,
    },
    "async_mode": {
        "label": "异步任务",
        "type": "select",
        "options": ["auto", "on", "off"],
        "hint": "auto 先按普通方式提交，服务商返回任务号时自动改成轮询取图；on 直接以异步方式提交；off 只等同步结果。",
    },
    "poll_interval": {
        "label": "查询间隔秒数",
        "type": "integer",
        "hint": "查异步任务结果多久问一次，默认 5 秒。",
        "minimum": 1,
        "maximum": 600,
    },
    "async_task": {
        "label": "异步任务格式",
        "type": "json",
        "hint": (
            "服务商的异步任务字段和常见格式不一样时再填。可写 task_id_paths、"
            "poll_url（用 {task_id} 占位）、state_paths、result_paths、"
            "success_states、failure_states、interval、timeout。留空按常见格式自动识别。"
        ),
        "example": '{"poll_url": "https://api.example.com/v1/tasks/{task_id}"}',
    },
    "max_retries": {
        "label": "失败重试次数",
        "type": "integer",
        "hint": "网络抖动或服务商临时出错时重试几次，默认 2。",
        "minimum": 0,
        "maximum": 10,
    },
    "max_concurrent": {
        "label": "并发上限",
        "type": "integer",
        "hint": "这家同时最多跑几个任务，超出的在队列里等；0 表示不限。给会限流的服务商调小一点。",
        "minimum": 0,
        "maximum": 32,
    },
    "full_generate_url": {
        "label": "生图完整地址",
        "type": "text",
        "hint": "直接填完整的生图接口地址，不再自动拼路径。",
        "example": "https://api.example.com/v1/images/generations",
        "required": True,
    },
    "full_edit_url": {
        "label": "改图完整地址",
        "type": "text",
        "hint": "直接填完整的改图接口地址，留空表示这家不改图。",
        "example": "https://api.example.com/v1/images/edits",
    },
    "api_protocol": {
        "label": "接口协议",
        "type": "select",
        "options": ["openai", "gemini"],
        "hint": "OpenAI 兼容接口或 Gemini 官方接口；默认 openai。",
    },
    "generate_request_mode": {
        "label": "文生图请求模式",
        "type": "select",
        "options": ["auto", "stream", "non_stream"],
        "hint": "auto 由当前后端自己决定；stream 强制优先走流式；non_stream 强制直接走非流式。不支持双路径的后端会自动忽略。",
        "row": "request_modes",
    },
    "edit_request_mode": {
        "label": "改图请求模式",
        "type": "select",
        "options": ["auto", "stream", "non_stream"],
        "hint": "auto 由当前后端自己决定；stream 强制优先走流式；non_stream 强制直接走非流式。不支持双路径的后端会自动忽略。",
        "row": "request_modes",
    },
    "prompt_template": {
        "label": "请求模板",
        "type": "textarea",
        "hint": "可用 {{prompt}}、{{size}}、{{resolution}}；默认在提示词后面带一句“只返回一张图”的英文，不需要可以删掉。",
        "example": "{{prompt}}",
    },
    "server_url": {
        "label": "服务地址",
        "type": "text",
        "hint": "视频服务的地址，按服务商文档填写。",
        "example": "https://api.example.com",
    },
    "interval": {
        "label": "查询间隔秒",
        "type": "integer",
        "hint": "提交后每隔多少秒查一次结果，默认 61。",
        "minimum": 1,
        "maximum": 600,
    },
    "tams": {
        "label": "TAMS 专用配置（JSON）",
        "type": "json",
        "hint": "填写 JSON 对象：image/video 是生成参数，image_workflow/video_workflow 是模板或节点图，video_model 是独立视频模型。API Key 只填上方密钥栏；模型/LoRA 访问密钥会遮罩，保存时还原，修改密钥请填新值而不是改掩码。详细示例见接入说明。",
        "example": '{\n  "video_model": ""\n}',
    },
    "balance_app_id": {
        "label": "余额查询应用 ID",
        "type": "text",
        "hint": "可选。填写 TAMS 应用详情网址 /app/ 与 /info 之间的应用 ID；区分大小写，不是账户 ID。不影响生图，保存后查询官方余额。",
    },
    "balance_login_token": {
        "label": "余额查询网页登录 Token",
        "type": "password",
        "hint": "可选。手动填写完整官网登录 Token，不带 Bearer/Cookie，不是生图 Key。仅发送到官方管理接口；页面只显示掩码。Token 过期需手动更新。",
    },
    "key_cooldown_seconds": {
        "label": "密钥冷却(秒)",
        "type": "integer",
        "hint": "密钥被服务商拒绝（401/403）后暂时停用多久，0 不冷却。默认 300。",
        "minimum": 0,
        "maximum": 86400,
    },
}

_LIST_FIELDS = ("allowed_sizes",)
_JSON_FIELDS = ("extra_body", "ratio_default_sizes", "async_task", "tams")
_INT_RANGES = {
    "timeout": (1, 3600),
    "max_retries": (0, 10),
    "max_concurrent": (0, 32),
    "interval": (1, 600),
    "poll_interval": (1, 600),
    "request_interval_seconds": (1, 600),
    "timeout_seconds": (120, 7200),
    "request_timeout_seconds": (10, 300),
    "poll_interval_seconds": (1, 600),
    "key_cooldown_seconds": (0, 86400),
}
_INT_FIELDS = tuple(_INT_RANGES)
_PROVIDER_INT_FIELDS = _INT_FIELDS
# 原连接配置中的整数字段若不由设置表单驱动，
# 仍需经过归一化与校验。
_PROVIDER_INT_EXTRAS: tuple[str, ...] = ()
_PROVIDER_STR_FIELDS = (
    "base_url",
    "model",
    "default_size",
    "proxy_url",
    "full_generate_url",
    "full_edit_url",
    "edit_model",
    "generate_request_mode",
    "edit_request_mode",
    "prompt_template",
    "server_url",
    "label",
    "mode",
    "seconds",
    "size",
    "aspect_ratio",
    "async_mode",
    "balance_app_id",
    "balance_login_token",
)
_ASYNC_MODES = ("auto", "on", "off")
_VIDEO_MODES = ("auto", "text", "keyframe", "reference")

# 对话式出图模型若未说明目标，常会返回文字或媒体链接。
# 默认提示词在连接表单中保持可见、可编辑。
CHAT_PROMPT_TEMPLATE = (
    "{{prompt}}\n\n"
    "Return exactly one image. Do NOT return video/mp4, HTML, or explanations."
)


# 人物库由控制台文本字段展示，框架设置页没有上传控件。
# 它与其余自拍设置同属摄影棚卡片，
# 不会写入已保存的配置。
CONSOLE_ONLY_SECTION = "section_studio"
CONSOLE_ONLY_FIELDS: dict[str, dict[str, Any]] = {
    "selfie_reference_files": {
        "type": "textarea",
        "name": "合影人物参考图",
        "default": "",
        "note": "人设自拍图由Kira人设设置；上传的是人物库。每人最多2张，上传后填写人物姓名并保存。本人ID用于识别「我」；允许用户列表（allowed_senders）决定谁能用，留空默认本人，本人ID也空时仅管理员能用。",
    },
}

# 提示词字段单独放在 `section_prompts` 卡片。
PROMPT_SECTION = "section_prompts"


def schema() -> dict[str, Any]:
    """加载插件根目录的 schema 文件，配置定义以此为准。"""
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def field_default(section: str, key: str, fallback: Any = None) -> Any:
    """返回字段声明的默认值，也包含仅控制台使用的功能。"""
    definitions = schema()
    definition = (definitions.get(section) or {}).get("fields", {}).get(key)
    if isinstance(definition, dict) and "default" in definition:
        return copy.deepcopy(definition.get("default"))
    if section == CONSOLE_ONLY_SECTION and key in CONSOLE_ONLY_FIELDS:
        return copy.deepcopy(CONSOLE_ONLY_FIELDS[key].get("default"))
    return fallback


def sections() -> dict[str, dict[str, Any]]:
    """返回配置卡片定义，将字段说明作为提示提供给控制台。

    框架表单会把 `hint` 同时用于占位文本与说明，
    因此 schema 用 `note` 保存填写提示，控制台仍会显示。
    """
    result: dict[str, dict[str, Any]] = {}
    for key, value in schema().items():
        if not isinstance(value, dict) or value.get("type") != "section":
            continue
        section = copy.deepcopy(value)
        fields = section.get("fields") or {}
        if key == "upload":
            for name in upload_queue.HTTP_EDITABLE:
                if isinstance(fields.get(name), dict):
                    fields[name]["type"] = "string"
        for name, field in fields.items():
            if not isinstance(field, dict) or field.get("hint") or not field.get("note"):
                continue
            if f"{name}_tip" in fields:
                continue
            field["hint"] = field["note"]
        result[key] = section
    studio = result.get(CONSOLE_ONLY_SECTION)
    if studio is not None:
        fields = studio.setdefault("fields", {})
        # 控制台自行安排字段顺序：schema 提供开关
        # 和提示词输入框，框架无法渲染的上传字段
        # 最后追加，用于展示控制台人物库。
        for name, definition in CONSOLE_ONLY_FIELDS.items():
            if name in fields:
                continue
            item = copy.deepcopy(definition)
            item["hint"] = item.get("note") or ""
            fields[name] = item
    return result


def with_defaults(config: dict | None) -> dict[str, Any]:
    """补齐已声明的默认值，保留未知配置项。"""
    result = copy.deepcopy(config or {})
    definitions = schema()
    for key, definition in definitions.items():
        if not isinstance(definition, dict):
            continue
        if definition.get("type") == "info":
            continue
        default = copy.deepcopy(definition.get("default"))
        if definition.get("type") == "section":
            values = result.get(key)
            if not isinstance(values, dict):
                values = {}
            for field, item in (definition.get("fields") or {}).items():
                if isinstance(item, dict) and item.get("type") == "info":
                    continue
                values.setdefault(field, copy.deepcopy(item.get("default")))
            result[key] = values
        else:
            result.setdefault(key, default)
    studio = result.get(CONSOLE_ONLY_SECTION)
    if isinstance(studio, dict):
        for name, definition in CONSOLE_ONLY_FIELDS.items():
            studio.setdefault(name, copy.deepcopy(definition.get("default")))
    if not isinstance(result.get("providers"), list):
        result["providers"] = []
    if not isinstance(result.get("chains"), dict):
        result["chains"] = {}
    return result


def revision(config: dict | None) -> str:
    payload = json.dumps(config or {}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_KEY_MASK = "…"
# CP936 可能将 UTF-8 省略号后的首个字节并入私用区字符。
_CORRUPTED_KEY_MASK = re.compile(r"\u9225[?\ue000-\uf8ff]|\u00e2(?:\u20ac|\u0080)\u00a6|\ufffd")


def _reject_corrupted_key_mask(value: str) -> None:
    if _CORRUPTED_KEY_MASK.search(value):
        raise ValueError("凭据掩码编码有误，请刷新设置后重试，或重新填写完整凭据")


def mask_key(value: str) -> str:
    """把 API Key 转成可展示、不暴露完整值的掩码。"""
    text = str(value or "").strip()
    if not text:
        return ""
    if len(text) >= 20:
        return f"{text[:4]}{_KEY_MASK}{text[-4:]}"
    if len(text) >= 9:
        return f"{text[:2]}{_KEY_MASK}{text[-2:]}"
    return _KEY_MASK


def _tams_secret_field(name: Any) -> bool:
    """与凭据扫描使用同一字段规则，避免headers等已知凭据漏掩码。"""
    return models_mod._secret_name(models_mod._key_name(name))


def _tams_object(value: Any) -> dict | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return None
    return value if isinstance(value, dict) else None


def _tams_entry_identity(value: Any) -> tuple[str, ...] | None:
    if not isinstance(value, dict):
        return None
    if "loraModel" in value or "lora_model" in value:
        return ("lora", str(value.get("loraModel", value.get("lora_model"))))
    if "nodeId" in value and ("fieldName" in value or "field_name" in value):
        return ("field", str(value["nodeId"]), str(value.get("fieldName", value.get("field_name"))))
    return None


def _mask_tams_secrets(
    value: Any, *, secret: bool = False, credential_check: Callable[[Any], None] | None = None,
    json_field: bool = False, numeric_model: bool = False,
) -> Any:
    if json_field and isinstance(value, str):
        try:
            decoded = json.loads(value or "{}")
        except (ValueError, TypeError, RecursionError):
            # 无法证明安全的旧 JSON 不直接返回给页面，原配置仍不变。
            return "{}"
        masked = _mask_tams_secrets(decoded, secret=secret, credential_check=credential_check, numeric_model=numeric_model)
        return value if _same_tams_value(masked, decoded) else json.dumps(masked, ensure_ascii=False)
    if isinstance(value, dict):
        field_secret = _tams_secret_field(value.get("fieldName", value.get("field_name", "")))
        result = {}
        for key, child in value.items():
            masked_key = _mask_tams_secrets(key, credential_check=credential_check)
            if masked_key in result:
                raise ValueError("凭据字段名掩码重复，无法安全公开配置")
            result[masked_key] = _mask_tams_secrets(
                child, secret=secret or _tams_secret_field(key) or (key in {"fieldValue", "field_value"} and field_secret),
                credential_check=credential_check, json_field=key in models_mod._JSON_FIELDS,
                numeric_model=key in {"sdModel", "video_model"},
            )
        return result
    if isinstance(value, list):
        return [_mask_tams_secrets(child, secret=secret, credential_check=credential_check) for child in value]
    if numeric_model and credential_check is not None and isinstance(value, (str, int)) and not isinstance(value, bool):
        text = str(value).strip()
        if re.fullmatch(r"[0-9]+", text):
            projected = text.lstrip("0") or "0"
            try:
                credential_check(projected)
            except CredentialValueError:
                return mask_key(projected)
    if not secret and credential_check is not None:
        try:
            credential_check((value, value.strip() if isinstance(value, str) else value))
        except CredentialValueError:
            secret = True
    text = credential_text(value) if secret else None
    return mask_key(text) if text is not None else value


def _tams_without_model_access_keys(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    return {
        name: child for name, child in value.items()
        if str(name).replace("_", "").lower() != "modelaccesskey"
    }


def _same_tams_value(left: Any, right: Any) -> bool:
    """凭据匹配保留JSON数值类型；9、9.0及True不能因Python相等而混用。"""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_tams_value(value, right[key]) for key, value in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(_same_tams_value(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def _restore_tams_secrets(
    value: Any, current: Any, *, secret: bool = False,
    credential_check: Callable[[Any], None] | None = None, json_field: bool = False,
    numeric_model: bool = False,
) -> Any:
    if json_field and isinstance(value, str):
        try:
            decoded = json.loads(value or "{}")
        except (ValueError, TypeError, RecursionError):
            if _KEY_MASK in value or "�" in value:
                raise ValueError("旧JSON凭据掩码无法恢复，请重新填写") from None
            return value
        previous = current
        if isinstance(current, str):
            try:
                previous = json.loads(current or "{}")
            except (ValueError, TypeError, RecursionError):
                previous = None
        restored = _restore_tams_secrets(decoded, previous, secret=secret, credential_check=credential_check, numeric_model=numeric_model)
        if isinstance(current, str) and _same_tams_value(restored, previous):
            return current
        return value if _same_tams_value(restored, decoded) else json.dumps(restored, ensure_ascii=False)
    if isinstance(value, dict):
        stored = dict(current) if isinstance(current, dict) else {}
        if any(str(value.get(name) or "").strip() != str(stored.get(name) or "").strip()
               for name in ("sdModel", "sd_model")):
            stored = _tams_without_model_access_keys(stored)
        if str(value.get("templateId") or "").strip() != str(stored.get("templateId") or "").strip():
            stored.pop("fields", None)
        if str(value.get("video_model") or "").strip() != str(stored.get("video_model") or "").strip():
            stored["video"] = _tams_without_model_access_keys(stored.get("video"))
        field_secret = _tams_secret_field(value.get("fieldName", value.get("field_name", "")))
        result = {}
        for key, child in value.items():
            original_key = key
            if isinstance(key, str) and _KEY_MASK in key:
                matches = [name for name in stored if _mask_tams_secrets(name, credential_check=credential_check) == key]
                if len(matches) != 1:
                    raise ValueError("凭据字段名掩码无法唯一恢复，请重新填写")
                original_key = matches[0]
            if original_key in result:
                raise ValueError("凭据字段名恢复后重复，请重新填写")
            result[original_key] = _restore_tams_secrets(
                child, stored.get(original_key),
                secret=secret or _tams_secret_field(original_key) or (original_key in {"fieldValue", "field_value"} and field_secret),
                credential_check=credential_check, json_field=original_key in models_mod._JSON_FIELDS,
                numeric_model=original_key in {"sdModel", "video_model"},
            )
        return result
    if isinstance(value, list):
        stored = current if isinstance(current, list) else []
        if not stored:
            return [_restore_tams_secrets(child, None, secret=secret, credential_check=credential_check) for child in value]
        if secret and all(credential_text(child) is not None for child in stored) and value == _mask_tams_secrets(stored, secret=True, credential_check=credential_check):
            return list(stored)
        result = []
        for child in value:
            identity = _tams_entry_identity(child)
            if identity is None:
                matches = [item for item in stored if _same_tams_value(_mask_tams_secrets(item, secret=secret, credential_check=credential_check), child)]
                if not matches:
                    result.append(_restore_tams_secrets(child, None, secret=secret, credential_check=credential_check))
                    continue
            else:
                matches = [item for item in stored if _tams_entry_identity(item) == identity]
                if len(matches) != 1:
                    matches = [item for item in matches if _mask_tams_secrets(item, secret=secret, credential_check=credential_check) == child]
            if matches and not all(_same_tams_value(item, matches[0]) for item in matches):
                raise ValueError("凭据掩码对应多份不同原值，请重新填写")
            original = matches[0] if matches else None
            result.append(_restore_tams_secrets(child, original, secret=secret, credential_check=credential_check))
        return result
    if not secret and credential_check is not None and current is not None:
        try:
            credential_check((current, current.strip() if isinstance(current, str) else current))
            if numeric_model and isinstance(current, (str, int)) and not isinstance(current, bool):
                text = str(current).strip()
                if re.fullmatch(r"[0-9]+", text):
                    credential_check(text.lstrip("0") or "0")
        except CredentialValueError:
            secret = True
    if secret and isinstance(value, str):
        _reject_corrupted_key_mask(value)
        current_text = credential_text(current)
        if current_text is not None and value == _mask_tams_secrets(current, secret=secret, credential_check=credential_check, numeric_model=numeric_model):
            # 只对照掩码，不把原来的整数或浮点密钥改成字符串。
            return current
        if _KEY_MASK in value:
            raise ValueError("TAMS 访问密钥掩码无法恢复，请重新填写密钥")
    return value


# 这些字段不再读取，但页面看到的副本里要藏起来（里面可能有旧密钥），
# 保存时再按原样搬回，做到「不读取也不清理」。
_MASK_ONLY_PROVIDER_FIELDS = ("model_presets",)


def mask_providers(config: dict | None) -> dict[str, Any]:
    """生成独立公开副本；模型过滤先于凭据掩码，不改保存配置。"""
    result = copy.deepcopy(config or {})
    if isinstance(result.get("upload"), dict):
        upload_queue.public_config(result)
    else:
        result.pop("upload", None)
    providers = result.get("providers")
    if not isinstance(providers, list):
        return result
    displayed_models = models_mod.models_for_display(result)
    try:
        check = models_mod.credential_check_for_config(result)
    except ValueError:
        check = None
    for provider in providers:
        if not isinstance(provider, dict):
            continue
        provider["models"] = displayed_models.get(str(provider.get("id") or ""), [])
        for field in _MASK_ONLY_PROVIDER_FIELDS:
            provider.pop(field, None)
        if check is None:
            # 完整范围无法建立时，Root 与命名模型一样安全降级，不降成单连接检查。
            for field in ("model", "edit_model", "default_size"):
                if field in provider:
                    provider[field] = ""
            for field, names in (("extra_body", ("model", "edit_model")), ("tams", ("video_model",))):
                raw = provider.get(field)
                data = _tams_object(raw)
                if data is None:
                    continue
                for name in names:
                    if name in data:
                        data[name] = ""
                if field == "tams":
                    for section in ("image", "video"):
                        item = data.get(section)
                        if isinstance(item, dict) and "sdModel" in item:
                            item["sdModel"] = ""
                provider[field] = json.dumps(data, ensure_ascii=False) if isinstance(raw, str) else data
        # 掩码与扫描共用范围；只豁免连接外层接口标识和已过滤的模型列表。
        for field, value in list(provider.items()):
            if field not in {"api_keys", "balance_login_token", "tams", "template_key", "models"}:
                provider[field] = _mask_tams_secrets(
                    value, secret=_tams_secret_field(field), credential_check=check,
                    json_field=field in models_mod._JSON_FIELDS,
                    numeric_model=field == "model" and provider.get("template_key") == "tensorart_tams",
                )
        if "balance_login_token" in provider:
            provider["balance_login_token"] = mask_key(provider["balance_login_token"])
        keys = provider.get("api_keys")
        if isinstance(keys, list):
            provider["api_keys"] = [mask_key(key) for key in keys]
        elif isinstance(keys, str):
            provider["api_keys"] = "\n".join(mask_key(key) for key in keys.splitlines())
        raw_tams = provider.get("tams")
        tams = _tams_object(raw_tams)
        if tams is not None:
            masked_tams = _mask_tams_secrets(tams, credential_check=check)
            provider["tams"] = (
                json.dumps(masked_tams, ensure_ascii=False)
                if isinstance(raw_tams, str) else masked_tams
            )
        elif isinstance(raw_tams, str):
            provider["tams"] = _mask_tams_secrets(raw_tams, credential_check=check, json_field=True)
    return result


def restore_keys(incoming: dict | None, current: dict | None) -> dict[str, Any]:
    """页面回传未改的掩码时，恢复已保存的原始凭据。

    页面保存时会回传已经显示的密钥掩码；
    匹配原密钥掩码的值保留原密钥；
    新填或修改的值按输入保留，交给后续校验。
    """
    result = copy.deepcopy(incoming or {})
    if "upload" in result:
        if not isinstance(result["upload"], dict):
            raise ValueError("上传配置需为对象")
        old = (current or {}).get("upload") or {}
        if not isinstance(old, dict):
            old = {}
        masked = upload_queue.public_config({"upload": dict(old)})["upload"]
        result["upload"] = {**masked, **result["upload"]}
        result = upload_queue.merge_config(result, {"upload": old})
    stored = {
        str(provider.get("id") or ""): [
            str(key) for key in (provider["api_keys"].splitlines() if isinstance(provider.get("api_keys"), str) else provider.get("api_keys") or [])
        ]
        for provider in (current or {}).get("providers") or []
        if isinstance(provider, dict)
    }
    stored_providers = {
        str(provider.get("id") or ""): provider
        for provider in (current or {}).get("providers") or [] if isinstance(provider, dict)
    }
    try:
        stored_check = models_mod.credential_check_for_config(current or {})
    except ValueError:
        stored_check = None
    stored_tams = {
        str(provider.get("id") or ""): _tams_object(provider.get("tams"))
        for provider in (current or {}).get("providers") or []
        if isinstance(provider, dict) and str(provider.get("id") or "").strip()
    }
    stored_balance_tokens = {
        str(provider.get("id") or ""): provider.get("balance_login_token", "")
        for provider in (current or {}).get("providers") or []
        if isinstance(provider, dict)
    }
    stored_models = {
        str(provider.get("id") or ""): str(provider.get("model") or "").strip()
        for provider in (current or {}).get("providers") or []
        if isinstance(provider, dict) and str(provider.get("id") or "").strip()
    }
    providers = result.get("providers")
    if not isinstance(providers, list):
        return result
    for provider in providers:
        if not isinstance(provider, dict):
            continue
        previous_provider = stored_providers.get(str(provider.get("id") or ""), {})
        for field in _MASK_ONLY_PROVIDER_FIELDS:
            # 掩码副本里藏起来的字段，页面回传时没有，按原值原样搬回。
            if field not in provider and field in previous_provider:
                provider[field] = copy.deepcopy(previous_provider[field])
        for field, value in list(provider.items()):
            if field not in {"api_keys", "balance_login_token", "tams", "template_key", "models", "model_presets"}:
                provider[field] = _restore_tams_secrets(
                    value, previous_provider.get(field), secret=_tams_secret_field(field),
                    credential_check=stored_check, json_field=field in models_mod._JSON_FIELDS,
                    numeric_model=field == "model" and provider.get("template_key") == "tensorart_tams",
                )
        token = provider.get("balance_login_token")
        if isinstance(token, str) and _KEY_MASK in token:
            original_token = stored_balance_tokens.get(str(provider.get("id") or ""), "")
            if not isinstance(original_token, str) or not original_token or token != mask_key(original_token):
                raise ValueError("余额登录 Token 掩码无法恢复，请重新填写完整 Token")
            provider["balance_login_token"] = original_token
        raw_tams = provider.get("tams")
        tams = _tams_object(raw_tams)
        if tams is not None:
            provider_id = str(provider.get("id") or "")
            previous = stored_tams.get(provider_id)
            previous_image = previous.get("image", {}) if isinstance(previous, dict) else {}
            incoming_image = tams.get("image", {})
            previous_model = stored_models.get(provider_id, "") or (str(previous_image.get("sdModel") or "").strip() if isinstance(previous_image, dict) else "")
            incoming_model = str(provider.get("model") or "").strip() or (str(incoming_image.get("sdModel") or "").strip() if isinstance(incoming_image, dict) else "")
            if previous_model != incoming_model and isinstance(previous, dict):
                previous = dict(previous)
                previous["image"] = _tams_without_model_access_keys(previous_image)
            restored_tams = _restore_tams_secrets(tams, previous, credential_check=stored_check)
            provider["tams"] = (
                json.dumps(restored_tams, ensure_ascii=False)
                if isinstance(raw_tams, str) else restored_tams
            )
        raw = provider.get("api_keys")
        raw_is_text = isinstance(raw, str)
        if raw_is_text:
            original_raw = previous_provider.get("api_keys")
            if isinstance(original_raw, str) and raw == "\n".join(mask_key(key) for key in original_raw.splitlines()):
                # 完整掩码回传保留已存字符串的空白、行尾及最后一个换行。
                provider["api_keys"] = original_raw
                continue
            if _KEY_MASK not in raw:
                continue
            raw = raw.splitlines()
        if not isinstance(raw, list):
            continue
        originals = stored.get(str(provider.get("id") or ""), [])
        masked = [mask_key(key) for key in originals]
        restored: list[str] = []
        for index, value in enumerate(raw):
            text = str(value)
            original = None
            if index < len(masked) and text == masked[index]:
                original = originals[index]
            elif text in masked:
                # 两个短密钥可能使用相同的 "…" 掩码，首个匹配项
                # 不一定属于当前槽位；掩码有歧义时优先保留原位置，
                # 避免把多个密钥合并为同一个。
                matches = [pos for pos, mask in enumerate(masked) if mask == text]
                if len(matches) == 1:
                    original = originals[matches[0]]
                elif index < len(originals):
                    original = originals[index]
            if original is None and text == _KEY_MASK:
                # 不能把单纯的掩码占位符当作真实密钥保存。
                original = ""
            restored.append(original if original is not None else text)
        provider["api_keys"] = "\n".join(restored) if raw_is_text else restored
    return result


def unmask_key(value: str, config: dict | None) -> str:
    """单次请求按首个匹配掩码还原密钥，未匹配时返回去空白后的输入。"""
    text = str(value or "").strip()
    if not text:
        return ""
    for provider in (config or {}).get("providers") or []:
        if not isinstance(provider, dict):
            continue
        for key in provider.get("api_keys") or []:
            if mask_key(key) == text:
                return str(key)
    return text


def template_catalog() -> list[dict[str, Any]]:
    return [copy.deepcopy(item) for item in TEMPLATE_CATALOG]


def field_meta() -> dict[str, dict[str, Any]]:
    return copy.deepcopy(FIELD_META)


def provider_defaults(template_key: str) -> dict[str, Any]:
    """新建连接时采用的起始默认值。"""
    template = _template_entry(template_key)
    overrides = template.get("field_overrides") or {}
    values: dict[str, Any] = {
        "id": "", "template_key": template_key, "api_keys": [],
        "models": [],
    }
    if template_key == "tensorart_tams":
        values.update(
            {
                "default_size": "",
                "tams": {},
                "timeout_seconds": 600,
                "request_timeout_seconds": 120,
                "poll_interval_seconds": 5,
                "max_retries": 2,
                "max_concurrent": 0,
                "key_cooldown_seconds": 300,
            }
        )
    elif template["kind"] == "image":
        values.update(
            {
                "default_size": "",
                "timeout": 600,
                "max_retries": 2,
                "max_concurrent": 0,
                "generate_request_mode": "auto",
                "edit_request_mode": "auto",
                "async_mode": "auto",
                "poll_interval": 5,
                "key_cooldown_seconds": 300,
                "prompt_template": (
                    CHAT_PROMPT_TEMPLATE if template_key == "openai_chat" else ""
                ),
                "extra_body": {},
            }
        )
        if template_key == "gitee_ai":
            values["num_inference_steps"] = 4
    else:
        values.update(
            {
                "mode": "auto",
                "seconds": "12",
                "size": "720P",
                "aspect_ratio": "16:9",
                "request_interval_seconds": 61,
                "timeout_seconds": 1800,
                "request_timeout_seconds": 120,
                "poll_interval_seconds": 61,
                "max_retries": 3,
                "max_concurrent": 0,
                "extra_body": {},
            }
        )
    if template_key == "flow2api_video":
        values["generate_request_mode"] = "stream"
        values["api_protocol"] = "openai"
        values["default_seconds"] = ""
        values["default_aspect_ratio"] = ""
    for field in template["fields"]:
        meta = {**FIELD_META.get(field, {}), **(overrides.get(field) or {})}
        values.setdefault(field, _default_for_type(meta.get("type", "text")))
    return values


def model_row_meta() -> dict[str, Any]:
    """公开模型行（模型 ID + 别名）的编辑字段，连接只保留账号与网络设置。"""
    parameter_fields = {}
    for template, fields in models_mod.PARAMETERS_BY_TEMPLATE.items():
        parameter_fields[template] = [
            {"key": key, "label": field_label(key), "kind": FIELD_META.get(key, {}).get("type", "text")}
            for key in fields
        ]
    return {
        "features": [{"key": key, "label": FEATURE_LABELS[key]["label"]} for key in FEATURES],
        "video_modes": [{"key": key, "label": {"text": "文生视频", "image": "首帧图生视频", "keyframe": "首尾帧", "reference": "参考素材"}[key]} for key in models_mod.VIDEO_MODES],
        "parameter_fields": parameter_fields,
        "allowed_parameters": {key: list(value) for key, value in models_mod.PARAMETERS_BY_TEMPLATE.items()},
        "max_per_provider": models_mod.MAX_MODELS_PER_PROVIDER,
        "max_models_per_provider": models_mod.MAX_MODELS_PER_PROVIDER,
        "template_features": models_mod.template_features(),
        "row_keys": ["model", "name", "params"],
        "row_keys_by_template": {
            template: ["model", "name", "params"] + (["lora_trigger_word"] if template == "tensorart_tams" else [])
            for template in models_mod.PARAMETERS_BY_TEMPLATE
        },
        "row_params_hint": "只有 TAMS 连接可以给单个模型写参数；写了就覆盖连接上的同名设置，没写的沿用连接。LoRA 触发词单独按 TAMS 模型行保存，只在该行有效图片参数包含 LoRA 时追加。",
    }


def _default_for_type(kind: str) -> Any:
    if kind == "integer":
        return 0
    if kind == "switch":
        return False
    if kind == "list":
        return []
    if kind == "json":
        return {}
    return ""


def _template_entry(template_key: str) -> dict[str, Any]:
    for item in TEMPLATE_CATALOG:
        if item["key"] == template_key:
            return item
    raise ValueError(f"未知接口类型: {template_key}")


def _section_type_check(field: str, label: str, kind: str, value: Any, item: dict) -> Any:
    if kind == "switch":
        if type(value) is not bool:
            raise ValueError(f"{label} 只能是开或关")
        return value
    if kind == "integer":
        if type(value) is not int:
            raise ValueError(f"{label} 需要填整数")
        minimum = item.get("minimum", item.get("min"))
        maximum = item.get("maximum", item.get("max"))
        if minimum is not None and value < minimum:
            raise ValueError(f"{label} 不能小于 {minimum}")
        if maximum is not None and value > maximum:
            raise ValueError(f"{label} 不能大于 {maximum}")
        return value
    if kind == "float":
        if type(value) not in (int, float):
            raise ValueError(f"{label} 需要填数字")
        return float(value)
    if kind in ("string", "text", "textarea", "sensitive"):
        if not isinstance(value, str):
            raise ValueError(f"{label} 需要填文字")
        if len(value) > 20000:
            raise ValueError(f"{label} 太长了，最多 20000 个字符")
        return value
    if kind == "list":
        if not isinstance(value, list) or any(not isinstance(entry, str) for entry in value):
            raise ValueError(f"{label} 需要一行一项的文字列表")
        if len(value) > 500:
            raise ValueError(f"{label} 最多 500 项")
        return [entry.strip() for entry in value if entry.strip()]
    if kind == "json":
        if isinstance(value, (dict, list)):
            return value
        if isinstance(value, str):
            try:
                return json.loads(value) if value.strip() else {}
            except json.JSONDecodeError as exc:
                raise ValueError(f"{label}的格式不对，检查括号和引号（{exc.msg}）") from exc
        raise ValueError(f"{label}的格式不对")
    return value


def _normalize_provider_transport(raw: Any, index: int) -> dict[str, Any]:
    """只归一化连接参数；模型字段待完整凭据范围建立后再检查。"""
    if not isinstance(raw, dict):
        raise ValueError(f"第 {index + 1} 个服务商格式不对")
    provider_id = str(raw.get("id") or "").strip()
    if not provider_id:
        raise ValueError(f"第 {index + 1} 个服务商还没有填 ID")
    if len(provider_id) > 64 or any(ch.isspace() for ch in provider_id):
        raise ValueError(f"服务商 ID「{provider_id}」不能用空格，也不要超过 64 个字符")
    template_key = str(raw.get("template_key") or "").strip()
    if not template_key:
        raise ValueError(f"服务商「{provider_id}」还没有选接口类型")
    entry = _template_entry(template_key)

    result: dict[str, Any] = {"id": provider_id, "template_key": template_key}
    keys_raw = raw.get("api_keys")
    if isinstance(keys_raw, str):
        keys_raw = [line.strip() for line in keys_raw.splitlines()]
    if keys_raw is None:
        keys_raw = []
    if not isinstance(keys_raw, list) or any(not isinstance(key, str) for key in keys_raw):
        raise ValueError(f"服务商「{provider_id}」的密钥需要一行一个")
    result["api_keys"] = [key.strip() for key in keys_raw if key.strip()]
    for key in result["api_keys"]:
        _reject_corrupted_key_mask(key)
        if _KEY_MASK in key:
            raise ValueError("服务商密钥掩码无法恢复，请刷新设置或重新填写完整密钥")

    for field in _PROVIDER_STR_FIELDS:
        if field.startswith("balance_") and template_key != "tensorart_tams":
            continue
        value = raw.get(field)
        if value is None:
            value = ""
        if not isinstance(value, str):
            raise ValueError(f"服务商「{provider_id}」的{field_label(field)}需要填文字")
        result[field] = value.strip()

    if template_key == "flow2api_video":
        protocol = raw.get("api_protocol")
        if protocol is None:
            protocol = "openai"
        if not isinstance(protocol, str):
            raise ValueError(f"服务商「{provider_id}」的接口协议需要填文字")
        protocol = protocol.strip().lower() or "openai"
        if protocol not in {"openai", "gemini"}:
            raise ValueError(
                f"服务商「{provider_id}」的接口协议只能是 openai 或 gemini"
            )
        result["api_protocol"] = protocol

        # 连接级时长和画幅只对 flow2api 视频生效；留空表示不发送该字段。
        for field in ("default_seconds", "default_aspect_ratio"):
            value = raw.get(field)
            if value is None:
                value = ""
            if not isinstance(value, str):
                raise ValueError(f"服务商「{provider_id}」的{field_label(field)}需要填文字")
            result[field] = value.strip()

        seconds_text = result["default_seconds"]
        if seconds_text:
            if not (seconds_text.isascii() and seconds_text.isdigit()):
                raise ValueError(
                    f"服务商「{provider_id}」的{field_label('default_seconds')}请填 3 到 15 的整数（秒）"
                )
            seconds_value = int(seconds_text)
            if not 3 <= seconds_value <= 15:
                raise ValueError(
                    f"服务商「{provider_id}」的{field_label('default_seconds')}要在 3 到 15 秒之间"
                )
            result["default_seconds"] = str(seconds_value)

        aspect_text = result["default_aspect_ratio"]
        if aspect_text and aspect_text not in {"16:9", "9:16"}:
            raise ValueError(
                f"服务商「{provider_id}」的{field_label('default_aspect_ratio')}只能是 16:9 或 9:16"
            )

    if template_key == "tensorart_tams":
        app_id = result.get("balance_app_id", "")
        token = result.get("balance_login_token", "")
        _reject_corrupted_key_mask(token)
        if app_id and (not app_id.isascii() or not app_id.replace("_", "").replace("-", "").isalnum() or len(app_id) > 128):
            raise ValueError("余额查询应用 ID 请填应用详情网址中的 ID，使用英文字母、数字、下划线或连字符")
        if token and (len(token) > 20000 or any(ch.isspace() or ord(ch) < 32 for ch in token) or _KEY_MASK in token):
            raise ValueError("余额查询登录 Token 无效，请填完整 Token，不带 Bearer/Cookie")

    defaults = provider_defaults(template_key)
    for field in _PROVIDER_INT_FIELDS:
        if field not in defaults:
            continue
        value = raw.get(field)
        if value is None or value == "":
            value = defaults[field]
        if type(value) is not int:
            raise ValueError(f"服务商「{provider_id}」的{field_label(field)}需要填整数")
        minimum, maximum = _INT_RANGES[field]
        if not minimum <= value <= maximum:
            raise ValueError(
                f"服务商「{provider_id}」的{field_label(field)}要在 {minimum} 到 {maximum} 之间"
            )
        result[field] = value

    for field in _PROVIDER_INT_EXTRAS:
        if field not in raw:
            continue
        value = raw.get(field)
        if value is None or value == "":
            continue
        if type(value) is not int or value < 0:
            raise ValueError(f"服务商「{provider_id}」的{field_label(field)}需要填非负整数")
        result[field] = value

    # 能不能改图由接口类型决定：视频连接不能，图片与图片+视频连接都能。
    # 旧版连接上那个「支持改图」开关不再读取，也不再因为它拒绝保存。
    result["supports_edit"] = entry["kind"] != "video"

    mode = str(result.get("mode") or "").strip().lower()
    if entry["kind"] == "video" and mode not in _VIDEO_MODES:
        raise ValueError(
            f"服务商「{provider_id}」的{field_label('mode')}只能是 "
            + "、".join(_VIDEO_MODES)
        )
    result["mode"] = mode

    async_mode = str(result.get("async_mode") or "auto").strip().lower()
    if entry["kind"] == "image" and async_mode not in _ASYNC_MODES:
        raise ValueError(
            f"服务商「{provider_id}」的{field_label('async_mode')}只能是 "
            + "、".join(_ASYNC_MODES)
        )
    result["async_mode"] = async_mode if entry["kind"] == "image" else "off"

    allowed = raw.get("allowed_sizes") or []
    if isinstance(allowed, str):
        allowed = [line.strip() for line in allowed.splitlines()]
    if not isinstance(allowed, list) or any(not isinstance(item, str) for item in allowed):
        raise ValueError(f"服务商「{provider_id}」的可选画幅需要一行一个")
    result["allowed_sizes"] = [item.strip() for item in allowed if item.strip()]

    for field in _JSON_FIELDS:
        value = raw.get(field, {}) if field == "tams" else raw.get(field) or {}
        if isinstance(value, str):
            try:
                value = json.loads(value) if value.strip() else {}
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"服务商「{provider_id}」的{field_label(field)}格式不对，检查括号和引号（{exc.msg}）"
                ) from exc
        if not isinstance(value, dict):
            raise ValueError(f"服务商「{provider_id}」的{field_label(field)}格式不对")
        result[field] = copy.deepcopy(value) if field == "tams" else value

    # 保留未知字段，模型字段随后独立校验，不改变旧参数的保存方式。
    for key, value in raw.items():
        if key not in result:
            result[key] = value
    return result


def _finish_provider_models(
    provider: dict[str, Any], *, credential_check: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    """验证模型行与必填项；模型全部在连接的模型目录行里，允许先保存空目录。"""
    result = models_mod.normalize_provider_model_fields(provider, credential_check=credential_check)
    template_key = str(result.get("template_key") or "")
    provider_id = str(result.get("id") or "")
    for field in REQUIRED_FIELDS.get(template_key, ()):
        value = result.get(field)
        if field == "api_keys":
            if not value:
                raise ValueError(f"服务商「{provider_id}」还缺{field_label(field)}")
        elif not str(value or "").strip():
            raise ValueError(f"服务商「{provider_id}」还缺{field_label(field)}")
    return result


def normalize_provider(
    raw: Any, index: int, *, credential_check: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    """兼容单连接入口；完整配置入口在连接归一化后统一建立检查范围。"""
    return _finish_provider_models(
        _normalize_provider_transport(raw, index), credential_check=credential_check,
    )


def field_label(field: str) -> str:
    return FIELD_META.get(field, {}).get("label", field)


def normalize_chains(raw: Any, *, strict: bool = False) -> dict[str, list[Any]]:
    """功能链只保留「连接 + 模型」；保存时严格校验，只读加载时保留坏项留给修复提示。"""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("功能链路格式不对，应该按功能分组")
    chains: dict[str, list[Any]] = {}
    for feature, items in raw.items():
        key = str(feature or "").strip()
        if key not in FEATURES and key != "default":
            continue
        label = FEATURE_LABELS.get(key, {}).get("label", key)
        if items is None:
            items = []
        if not isinstance(items, list):
            items = [items]
        chain: list[Any] = []
        for index, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                if strict:
                    raise ValueError(f"「{label}」第 {index} 项格式不对，请重新选一个连接和模型")
                continue
            provider_id = str(item.get("provider") or "").strip()
            if not provider_id:
                raise ValueError(f"「{label}」有链条目没有选服务商")
            output = str(item.get("output") or "").strip()
            model = str(item.get("model") or "").strip()
            if not model and strict:
                raise ValueError(f"「{label}」第 {index} 项没有选模型，请先补上")
            entry = copy.deepcopy(item)
            entry.update({"provider": provider_id, "output": output})
            if model:
                entry["model"] = model
            chain.append(entry)
        chains.setdefault(key, []).extend(chain)
    return chains


def normalize(
    config: Any, *, credential_check: Callable[[Any], None] | None = None, strict_chains: bool = False,
) -> dict[str, Any]:
    """归一化全部连接后，联合旧凭据范围检查模型并返回规范配置。"""
    if not isinstance(config, dict):
        raise ValueError("配置格式不对")
    definitions = sections()
    incoming = copy.deepcopy(config)
    result: dict[str, Any] = copy.deepcopy(incoming)
    for key, definition in definitions.items():
        values = incoming.get(key)
        if values is None:
            values = {}
        if not isinstance(values, dict):
            raise ValueError(f"「{definition.get('name', key)}」这一段格式不对")
        fields = definition.get("fields") or {}
        # 未声明值作为不参与业务的原数据保留；已声明字段仍逐项原样校验。
        normalized: dict[str, Any] = {
            field: copy.deepcopy(value) for field, value in values.items() if field not in fields
        }
        for field, item in fields.items():
            if isinstance(item, dict) and item.get("type") == "info":
                continue
            if key == CONSOLE_ONLY_SECTION and field in CONSOLE_ONLY_FIELDS:
                continue
            value = values.get(field, copy.deepcopy(item.get("default")))
            normalized[field] = _section_type_check(
                field, item.get("name", field), item.get("type", "string"), value, item
            )
        if key == "upload":
            for field, item in fields.items():
                if item.get("options") and normalized[field] not in item["options"]:
                    raise ValueError(f"{item['name']} 选项无效")
            upload_transport.validate(normalized)
        result[key] = normalized

    # 人物照片展示字段仍只用于布局，不写入配置或改变图库 revision。
    providers_raw = incoming.get("providers") or []
    if not isinstance(providers_raw, list):
        raise ValueError("服务商配置需要是列表")
    if len(providers_raw) > 50:
        raise ValueError("服务商最多 50 个")
    providers = [_normalize_provider_transport(item, index) for index, item in enumerate(providers_raw)]
    incoming_check = models_mod.credential_check_for_config({"providers": providers})

    def check(value: Any) -> None:
        incoming_check(value)
        if credential_check is not None:
            credential_check(value)

    providers = [_finish_provider_models(item, credential_check=check) for item in providers]
    ids = [item["id"] for item in providers]
    duplicates = {item for item in ids if ids.count(item) > 1}
    if duplicates:
        raise ValueError(f"服务商 ID 重复了：{'、'.join(sorted(duplicates))}")
    result["providers"] = providers
    # 「同名别名」手排顺序：只留真实存在的模型行，顺序按提交的来。
    if models_mod.ALIAS_ORDER_KEY in incoming:
        result[models_mod.ALIAS_ORDER_KEY] = models_mod.normalize_alias_order(
            incoming.get(models_mod.ALIAS_ORDER_KEY), providers)

    chains_raw = incoming.get("chains") or {}
    chains = normalize_chains(chains_raw, strict=strict_chains)
    result["chains"] = {
        feature: copy.deepcopy(items) for feature, items in chains_raw.items()
        if str(feature or "").strip() not in FEATURES and str(feature or "").strip() != "default"
    }
    result["chains"].update(chains)
    # 未知功能仅保存原值，不参加现行路由或模型校验；旧链写法在保存时拒绝，不做自动迁移。
    by_id = {entry["id"]: entry for entry in providers}
    for feature, items in result["chains"].items():
        if feature not in FEATURES and feature != "default":
            continue
        label = FEATURE_LABELS.get(feature, {}).get("label", feature)
        for index, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                continue
            owner = by_id.get(str(item.get("provider") or ""))
            if owner is None:
                if strict_chains:
                    raise ValueError(f"「{label}」第 {index} 项选的连接不存在，请重新选择")
                continue
            reference = str(item.get("model") or "").strip()
            if not reference:
                continue
            row = models_mod.find_model(owner.get("models") or [], reference)
            if row is None:
                if strict_chains:
                    raise ValueError(f"「{label}」第 {index} 项选的模型不在这条连接里，请重新选择")
                continue
            item["model"] = row["model"]

    return result


def _video_test_integer(value: Any, minimum: int = 1, maximum: int = 2**63 - 1) -> bool:
    if isinstance(value, str):
        digits = value.removeprefix("-")
        if not (digits.isascii() and digits.isdecimal() and len(digits) <= 20):
            return False
        value = int(value)
    return type(value) is int and minimum <= value <= maximum


def _video_test_chain(value: Any) -> bool:
    if value is None or value is False or isinstance(value, str):
        return True
    return isinstance(value, list) and len(value) <= 500 and all(
        isinstance(item, str) or (
            isinstance(item, dict) and "provider" in item
            and set(item) <= {"provider", "output", "model"}
            and all(isinstance(field, str) for field in item.values())
            and len(item.get("model", "")) <= 256
        )
        for item in value
    )


_VIDEO_TEST_FIELDS = {
    "provider": {
        "max_retries": lambda value: type(value) is int and _video_test_integer(value, *_INT_RANGES["max_retries"]),
        "tams": {
            "seed": lambda value: _video_test_integer(value, -1, 2**64 - 1),
            "video_model": lambda value: value in (None, "") or _video_test_integer(value, 1, 2**64 - 1),
            "video_dialect": lambda value: value in ("camel", "workspace"),
            "video_frame_step": _video_test_integer,
            "video_sizes": {
                "9:16": lambda value: isinstance(value, list) and len(value) == 2
                and all(_video_test_integer(size) for size in value),
            },
            "video": {name: _video_test_integer for name in ("width", "height", "fps")},
        },
    },
    "chains": {"generate_video": _video_test_chain},
    "section_studio": {"selfie_video_frame_template": lambda value: isinstance(value, str)},
}


def _video_test_projection(values: Any, fields: dict, *, strict: bool = False) -> dict:
    if not isinstance(values, dict) or (strict and values.keys() - fields.keys()):
        raise ValueError("验收配置含有非视频测试字段或字段格式不对")
    result = {}
    for name, rule in fields.items():
        if name not in values:
            continue
        value = values[name]
        if isinstance(rule, dict):
            result[name] = _video_test_projection(value, rule, strict=strict)
        elif rule(value):
            result[name] = copy.deepcopy(value)
        else:
            raise ValueError(f"验收视频参数 {name} 格式不对")
    return result


def _merge_video_test_parameters(stored: dict, parameters: dict, fields: dict) -> dict:
    result = dict(stored)
    for name, rule in fields.items():
        if isinstance(rule, dict):
            merged = _merge_video_test_parameters(stored.get(name, {}), parameters.get(name, {}), rule)
            if merged or name in parameters:
                result[name] = merged
            else:
                result.pop(name, None)
        elif name in parameters:
            result[name] = parameters[name]
        else:
            result.pop(name, None)
    return result


def _video_test_source(config: dict, provider_id: str) -> tuple[int, dict, bool]:
    if not isinstance(provider_id, str) or not provider_id:
        raise ValueError("请选择已保存的 TAMS 服务商")
    stored_providers = config.get("providers") or []
    if not isinstance(stored_providers, list):
        raise ValueError("服务商配置需要是列表")
    matches = [(index, item) for index, item in enumerate(stored_providers)
               if isinstance(item, dict) and item.get("id") == provider_id]
    if len(matches) != 1 or matches[0][1].get("template_key") != "tensorart_tams":
        raise ValueError("请选择已保存的 TAMS 服务商")
    index, raw_provider = matches[0]
    provider = dict(raw_provider)
    tams_is_text = isinstance(provider.get("tams"), str)
    if tams_is_text:
        provider["tams"] = _tams_object(provider["tams"])
    return index, {
        "provider": provider,
        "chains": config.get("chains", {}),
        "section_studio": config.get("section_studio", {}),
    }, tams_is_text


def video_test_parameters(config: dict, provider_id: str) -> dict:
    """从已保存配置中投影视频验收使用的白名单参数。"""
    _, source, _ = _video_test_source(config, provider_id)
    return _video_test_projection(source, _VIDEO_TEST_FIELDS)


def validate_video_test_parameters(parameters: Any) -> dict:
    changes = _video_test_projection(parameters, _VIDEO_TEST_FIELDS, strict=True)
    if changes.keys() != _VIDEO_TEST_FIELDS.keys():
        raise ValueError("验收配置缺少服务商、视频链路或摄影棚参数段")
    return changes


def _validate_video_test_model_lane(source: dict, changes: dict, provider_id: str) -> None:
    """视频验收只改连接上的共用参数；模型行自己写了参数时以行为准，验收接口改不动。"""
    def targets(values: dict) -> list:
        raw = (values.get("chains") or {}).get("generate_video")
        items = raw if isinstance(raw, list) else [] if raw is None or raw is False else [raw]
        result = []
        for item in items:
            try:
                result.append(parse_chain_item(item))
            except ValueError:
                continue
        return result

    selected = [item for item in targets(source) + targets(changes) if item.provider_id == provider_id]
    if not selected:
        return
    rows = source["provider"].get("models") or []
    names = {item.model for item in selected if item.model}
    for row in rows:
        if not isinstance(row, dict):
            continue
        if names and str(row.get("model") or "") not in names:
            continue
        params = row.get("params")
        if isinstance(params, (dict, list)):
            has_params = bool(params)
        else:
            has_params = bool(str(params or "").strip())
        if has_params:
            raise ValueError(
                "这条视频链用的是模型行里的参数，验收接口改不动它；请直接改那个模型的行内参数"
            )


def apply_video_test_parameters(config: dict, provider_id: str, parameters: Any) -> dict:
    """以服务端已保存配置为基准，只替换投影白名单中的参数。"""
    index, source, tams_is_text = _video_test_source(config, provider_id)
    before = _video_test_projection(source, _VIDEO_TEST_FIELDS)
    changes = validate_video_test_parameters(parameters)
    if changes == before:
        return config
    _validate_video_test_model_lane(source, changes, provider_id)
    if any(name not in config for name in ("chains", "section_studio")):
        raise ValueError("完整配置尚未初始化，请先在设置页保存配置后再验收")
    merged = _merge_video_test_parameters(source, changes, _VIDEO_TEST_FIELDS)
    provider = merged["provider"]
    old_tams = source["provider"].get("tams", {})
    new_tams = provider.get("tams", {})
    saved_video = old_tams.get("video", {})
    nested_model = saved_video.get("sdModel")
    if (saved_video != _tams_without_model_access_keys(saved_video)
            and str(old_tams.get("video_model") or nested_model or "")
            != str(new_tams.get("video_model") or nested_model or "")):
        raise ValueError("已保存的视频访问密钥绑定原模型，验收接口不能更换该模型")
    if tams_is_text and "tams" in provider:
        original_text = config["providers"][index]["tams"]
        original_tams = source["provider"]["tams"]
        if provider["tams"] == original_tams:
            provider["tams"] = original_text
        else:
            if original_text != json.dumps(original_tams, ensure_ascii=False):
                raise ValueError("TAMS 参数无法原样还原，请先在设置页保存配置后再验收")
            provider["tams"] = json.dumps(provider["tams"], ensure_ascii=False)
    providers = list(config["providers"])
    providers[index] = provider
    return dict(config, providers=providers, chains=merged["chains"], section_studio=merged["section_studio"])


def warnings(config: dict[str, Any]) -> list[str]:
    """返回适合在 WebUI 提示的非致命配置问题。"""
    notes: list[str] = []
    providers = {
        str(item.get("id") or ""): item
        for item in (config.get("providers") or [])
        if isinstance(item, dict)
    }
    for feature, items in (config.get("chains") or {}).items():
        if feature not in FEATURES and feature != "default":
            continue
        label = FEATURE_LABELS.get(feature, {}).get("label", feature)
        for item in items or []:
            provider_id = (
                item.get("provider") if isinstance(item, dict) else str(item or "")
            )
            if provider_id and provider_id not in providers:
                notes.append(f"「{label}」链路里的 {provider_id} 不存在，会被跳过")
    if not providers:
        notes.append("还没有配置服务商，生图功能暂时用不了")
    return notes
