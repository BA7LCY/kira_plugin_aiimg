"""图片与视频功能的回退链解析。

`chains` 把功能名映射为有序的「连接 + 模型」列表。每项必须是
`{"provider": 连接ID, "model": 模型ID, "output": 可选的画幅覆盖}`。
输出覆盖参与输出意图解析，优先级为：明确要求 > 工具字段 > 链条目覆盖 > 功能默认值。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

# `chains` 可用的功能键与 Kira 工具名一致，便于判断每个工具使用哪条链。
FEATURES = (
    "generate_image",
    "edit_image",
    "generate_selfie",
    "generate_image_batch",
    "generate_video",
)

DEFAULT_CHAIN_KEY = "default"


@dataclass(frozen=True)
class ChainItem:
    provider_id: str
    output: str = ""
    model: str = ""
    model_options_json: str = ""

    @property
    def model_options(self) -> dict | None:
        """把不可变目标快照还原为独立副本。"""
        return json.loads(self.model_options_json) if self.model_options_json else None


def parse_chain_item(item: Any) -> ChainItem:
    """解析链项；每一项都必须同时写清连接和模型。"""
    if not isinstance(item, dict):
        raise ValueError("链条目必须写成包含 provider 和 model 的对象")
    provider_id = str(item.get("provider") or "").strip()
    model = str(item.get("model") or "").strip()
    output = str(item.get("output") or "").strip()
    if not provider_id:
        raise ValueError("链条目缺少 provider")
    if not model:
        raise ValueError("链条目缺少 model")
    return ChainItem(provider_id, output, model)
