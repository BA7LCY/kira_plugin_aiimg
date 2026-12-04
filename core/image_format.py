"""供应商与存储共用的图片格式识别、校验、摘要和预览辅助函数。"""

from __future__ import annotations

import base64
import hashlib
import io
import re
from typing import Any, Iterator


def looks_like_svg(image_bytes: bytes) -> bool:
    """判断内容能否解析为以 svg 为根元素的 XML，不替代安全检查。"""
    data = (image_bytes or b"").lstrip()
    if not data or (b"<svg" not in data[:2048] and not data.startswith(b"<?xml")):
        return False
    try:
        from xml.etree import ElementTree

        root = ElementTree.fromstring(data)
    except Exception:
        return False
    return str(root.tag).rsplit("}", 1)[-1].lower() == "svg"


def validate_svg_bytes(data: bytes, max_bytes: int | None = None) -> None:
    """校验生成 SVG 的非空、大小和根元素，并拒绝现有脚本检查标记。

    生成文件也属于不可信输入；当前检查拦截 script、onload、onclick 和
    javascript: 标记，降低图库打开文件的风险，不等同完整 SVG 安全净化。
    """
    cap = max_bytes if max_bytes else 24 * 1024 * 1024
    if not data:
        raise ValueError("SVG 内容为空")
    if len(data) > cap:
        raise ValueError(f"SVG 超过 {cap // (1024 * 1024)} MB")
    if not looks_like_svg(data):
        raise ValueError("返回内容不是有效的 SVG")
    lowered = data.lower()
    for marker in (b"<script", b"onload=", b"onclick=", b"javascript:"):
        if marker in lowered:
            raise ValueError("SVG 里含有脚本，不能保存")


def looks_like_bitmap(image_bytes: bytes) -> bool:
    """按文件头判断 jpg、png、gif、webp，不解码像素。"""
    data = image_bytes or b""
    return bool(
        data.startswith(b"\xff\xd8\xff")
        or data.startswith(b"\x89PNG\r\n\x1a\n")
        or data.startswith((b"GIF87a", b"GIF89a"))
        or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    )


def validate_image_signature(data: bytes) -> None:
    """只检查非空及位图格式签名；导入素材的字节数与像素数不在此限制。"""
    if not data:
        raise ValueError("图片内容为空")
    if not looks_like_bitmap(data):
        raise ValueError("只支持 jpg、png、webp、gif")


def guess_image_mime_and_ext(image_bytes: bytes) -> tuple[str, str]:
    """从文件头或 SVG 根元素推测 MIME 与扩展名；未知格式回退为 JPEG。"""
    data = image_bytes or b""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", "jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", "png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif", "gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", "webp"
    if looks_like_svg(data):
        return "image/svg+xml", "svg"
    return "image/jpeg", "jpg"


# 解码前先按像素挡一道，避免压缩得很小的图把内存撑爆。
MAX_PIXELS = 50_000_000


def validate_image_bytes(
    data: bytes,
    max_bytes: int | None = None,
    *,
    max_pixels: int = MAX_PIXELS,
    allow_svg: bool = False,
) -> None:
    """校验图片大小与内容，默认上限为 24 MiB 和五千万像素。

    SVG 仅在 allow_svg 开启时走 SVG 检查；位图先检查尺寸，再校验并完整
    解码像素。无效内容或超出上限时抛出 ValueError。
    """
    cap = max_bytes if max_bytes else 24 * 1024 * 1024
    if not data:
        raise ValueError("图片内容为空")
    if len(data) > cap:
        raise ValueError(f"图片超过 {cap // (1024 * 1024)} MB")
    if looks_like_svg(data):
        if not allow_svg:
            raise ValueError("返回内容不是位图图片")
        validate_svg_bytes(data, cap)
        return
    try:
        from PIL import Image as PILImage

        with PILImage.open(io.BytesIO(data)) as image:
            width, height = image.size
        if max_pixels and width * height > max_pixels:
            raise ValueError(f"图片尺寸太大：{width}x{height}")
        with PILImage.open(io.BytesIO(data)) as image:
            image.verify()
        # 仅 verify 不会解码 JPEG/WebP 像素，还需要实际 load。
        with PILImage.open(io.BytesIO(data)) as image:
            image.load()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("返回内容不是有效图片") from exc


def decode_base64_image(
    payload: str, *, validate: bool = True, max_bytes: int | None = None
) -> bytes:
    """去空白并解码 Base64，支持 base64:// 和 data: 前缀；默认再校验图片。

    max_bytes 透传给图片校验，让调用方的配置上限贯穿到内联解码这一层；
    编码长度先按 4/3 比例拦一次，避免超大载荷先被解码进内存再判限。
    """
    text = re.sub(r"\s+", "", str(payload or ""))
    if text.startswith("base64://"):
        text = text.removeprefix("base64://")
    if text.startswith("data:"):
        _, separator, body = text.partition(",")
        if not separator or not body:
            raise ValueError("data:image 内容不完整")
        text = body
    if max_bytes:
        cap = int(max_bytes)
        if len(text) > (cap * 4) // 3 + 8:
            raise ValueError(f"图片超过 {cap // (1024 * 1024)} MB")
    try:
        data = base64.b64decode(text, validate=False)
    except Exception as exc:
        raise ValueError("图片 Base64 解码失败") from exc
    if validate:
        validate_image_bytes(data, max_bytes)
    return data


def image_data_url(data: bytes, mime: str = "") -> str:
    """把图片字节包装成 data: URL；未指定 MIME 时按内容推测。"""
    resolved = str(mime or "").strip() or guess_image_mime_and_ext(data)[0]
    return f"data:{resolved};base64,{base64.b64encode(data).decode('ascii')}"


def content_digest(data: bytes) -> str:
    """返回去重用的 SHA-256 内容摘要；空值按空字节处理。"""
    return hashlib.sha256(data or b"").hexdigest()


def image_dimensions(data: bytes) -> tuple[int, int] | None:
    """读取图片的宽高；打开或读取失败时返回 None。"""
    try:
        from PIL import Image as PILImage

        with PILImage.open(io.BytesIO(data)) as image:
            return image.size
    except Exception:
        return None


def is_placeholder_image(data: bytes) -> bool:
    """识别过小的占位图片，不把它们当作值得保留的结果。

    字节数不超过 128，或任一边不超过 1 像素时判为占位图。
    解码失败本身不在此判为占位，图片有效性由单独的校验流程判断。
    """
    if len(data) <= 128:
        return True
    try:
        from PIL import Image as PILImage

        with PILImage.open(io.BytesIO(data)) as image:
            w, h = image.size
            if w <= 1 or h <= 1:
                return True
    except Exception:
        pass
    return False


def log_size_mismatch(
    logger: object,
    data: bytes,
    *,
    requested_size: str = "",
    source: str = "",
) -> None:
    """实际宽高与请求尺寸不同时记录警告，但不拒绝结果。

    读取尺寸失败或没有请求尺寸时跳过；供应商可能重新解释或忽略尺寸提示。
    """
    dims = image_dimensions(data)
    if dims is None:
        return
    got = f"{dims[0]}x{dims[1]}"
    want = str(requested_size or "").strip()
    if not want:
        return
    # 比较前统一空格和大小写；尺寸文本应形如 1024x1024 或 854x1842。
    want_norm = want.replace(" ", "").lower()
    got_norm = got.replace(" ", "").lower()
    if want_norm == got_norm:
        return
    prefix = f"[{source}] " if source else ""
    logger.warning(
        "%s输出尺寸与请求不一致: requested=%s got=%s",
        prefix,
        want,
        got,
    )


def thumbnail_webp(
    data: bytes, size: int = 480, quality: int = 82, fmt: str = "webp"
) -> bytes:
    """缩小图片生成缩略预览；处理失败时返回原始字节。

    fmt 为 jpeg 时输出 JPEG，其他值输出 WebP；调用方应使用匹配的扩展名。
    """
    try:
        from PIL import Image as PILImage

        with PILImage.open(io.BytesIO(data)) as image:
            image.thumbnail((size, size))
            output = io.BytesIO()
            if str(fmt).lower() == "jpeg":
                image.convert("RGB").save(output, format="JPEG", quality=quality)
            else:
                image.convert("RGB").save(output, format="WEBP", quality=quality)
            return output.getvalue()
    except Exception:
        return data


# 多帧预览的两条预算：帧数上限与累计解码像素上限。
# 图库预览只是聊天里看的小图，不能为超长动画把内存吃满——6000 帧 480×480
# 逐帧转 RGB 常驻约 3.86 GiB，而实际需要的往往只有前几秒画面。
PREVIEW_MAX_FRAMES = 240
PREVIEW_MAX_TOTAL_PIXELS = 16_000_000


def _frame_pixels(frame: Any) -> int:
    """读一帧的像素数；尺寸读不出来时按 0 算，交给帧数预算兜底。"""
    try:
        width, height = frame.size
        return max(0, int(width)) * max(0, int(height))
    except (AttributeError, TypeError, ValueError):
        return 0


def _budgeted_preview_frames(
    frames: Iterator[Any],
    max_frames: int = PREVIEW_MAX_FRAMES,
    max_total_pixels: int = PREVIEW_MAX_TOTAL_PIXELS,
) -> Iterator[Any]:
    """按帧数与累计像素两条预算逐帧放行，超预算就停在上一帧。

    只有帧数限制挡不住单帧巨大的图，只有像素限制也挡不住大量小帧反复
    分配，所以两条同时用。首帧无条件放行，普通动画照旧出预览，只是被
    截断到预算内的长度；这里只判尺寸不做解码转换，超预算的帧连 convert
    都不会走到。
    """
    total_pixels = 0
    limit_frames = max(1, int(max_frames))
    limit_pixels = max(0, int(max_total_pixels))
    for index, frame in enumerate(frames):
        if index >= limit_frames:
            return
        pixels = _frame_pixels(frame)
        if index and total_pixels + pixels > limit_pixels:
            return
        total_pixels += pixels
        yield frame


def preview_gif(
    data: bytes,
    size: int = 360,
    colors: int = 96,
    *,
    max_frames: int = PREVIEW_MAX_FRAMES,
    max_total_pixels: int = PREVIEW_MAX_TOTAL_PIXELS,
) -> bytes:
    """逐帧缩小和减色，生成保留动画的 GIF 图库预览。

    不修改下载用的原图。仅在结果比原图更小时返回预览，处理失败或没有帧时
    返回原始字节，减少慢速网络首次打开预览所需的传输量。帧数与累计像素
    受 max_frames、max_total_pixels 限制，超预算的动画截断成短预览而不是
    让整段帧常驻内存。
    """
    try:
        from PIL import Image as PILImage
        from PIL import ImageSequence

        with PILImage.open(io.BytesIO(data)) as image:
            frames = []
            durations = []
            for frame in _budgeted_preview_frames(
                ImageSequence.Iterator(image), max_frames, max_total_pixels
            ):
                copy = frame.convert("RGB")
                copy.thumbnail((size, size), PILImage.Resampling.LANCZOS)
                paletted = copy.convert(
                    "P", palette=PILImage.Palette.ADAPTIVE, colors=max(8, min(colors, 256))
                )
                frames.append(paletted)
                durations.append(int(frame.info.get("duration", image.info.get("duration", 100))))
            if not frames:
                return data
            output = io.BytesIO()
            frames[0].save(
                output,
                format="GIF",
                save_all=True,
                append_images=frames[1:],
                duration=durations,
                loop=0,
                optimize=True,
                disposal=2,
            )
            result = output.getvalue()
            return result if len(result) < len(data) else data
    except Exception:
        return data


def preview_webp(
    data: bytes,
    size: int = 480,
    quality: int = 60,
    *,
    max_frames: int = PREVIEW_MAX_FRAMES,
    max_total_pixels: int = PREVIEW_MAX_TOTAL_PIXELS,
) -> bytes:
    """为 GIF 等多帧图片生成循环播放的 WebP 图库预览。

    下载仍使用原图；仅在生成结果更小时采用预览，处理失败或没有帧时返回
    原始字节，不保证每张图片转码后都更小。与 GIF 预览共用帧数和累计像素
    预算，超预算时截断成前若干帧的循环动画。
    """
    try:
        from PIL import Image as PILImage
        from PIL import ImageSequence

        with PILImage.open(io.BytesIO(data)) as image:
            frames = []
            durations = []
            for frame in _budgeted_preview_frames(
                ImageSequence.Iterator(image), max_frames, max_total_pixels
            ):
                copy = frame.convert("RGBA")
                copy.thumbnail((size, size), PILImage.Resampling.LANCZOS)
                frames.append(copy.convert("RGB"))
                durations.append(int(frame.info.get("duration", image.info.get("duration", 100))))
            if not frames:
                return data
            output = io.BytesIO()
            frames[0].save(
                output,
                format="WEBP",
                save_all=True,
                append_images=frames[1:],
                duration=durations,
                loop=0,
                quality=quality,
                method=6,
            )
            result = output.getvalue()
            return result if len(result) < len(data) else data
    except Exception:
        return data


def preview_jpeg(
    data: bytes, size: int = 2048, quality: int = 90, fmt: str = "jpeg"
) -> bytes:
    """缩小图片生成查看用预览；处理失败时返回原始字节。

    fmt 为 webp 时输出 WebP，其他值输出 JPEG；调用方应使用匹配的扩展名。
    """
    try:
        from PIL import Image as PILImage

        with PILImage.open(io.BytesIO(data)) as image:
            image.thumbnail((size, size))
            output = io.BytesIO()
            if str(fmt).lower() == "webp":
                image.convert("RGB").save(output, format="WEBP", quality=quality)
            else:
                image.convert("RGB").save(output, format="JPEG", quality=quality)
            return output.getvalue()
    except Exception:
        return data
