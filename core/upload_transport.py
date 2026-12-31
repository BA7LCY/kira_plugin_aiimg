"""独立图床协议；不依赖宿主、画廊或聊天接口。"""

import asyncio
import hashlib
import hmac
import json
import re
from datetime import datetime, timezone
from urllib.parse import quote, urlsplit

import aiohttp
from yarl import URL


class UploadError(ValueError):
    """已明确未受理或本地配置无效。"""


class UnknownUpload(UploadError):
    """请求可能成功，不能换文件名或自动重传。"""


class Retryable(UploadError):
    """尚未建立连接或服务明确要求稍后再试。"""


def valid_url(value, *, base=False):
    if (
        not isinstance(value, str)
        or len(value) > 4096
        or re.search(r'[\s<>"\\\x00-\x1f\x7f]', value)
    ):
        raise UploadError("图片地址无效")
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in ("https", "http")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.fragment
            or parsed.port == 0
            or (base and parsed.query)
        ):
            raise ValueError
        if not URL(value).host:
            raise ValueError
    except (ValueError, UnicodeError) as exc:
        raise UploadError("需要完整的 HTTP(S) 地址，不能包含登录信息") from exc
    return value


def options(cfg, name):
    try:
        data = json.loads(cfg.get(name) or "{}")
    except ValueError as exc:
        raise UploadError("额外请求头和参数须为 JSON 对象") from exc
    if not isinstance(data, dict) or any(not isinstance(v, str) for v in data.values()):
        raise UploadError("额外请求头和参数请使用字符串键值对")
    return data


def headers(cfg):
    values = options(cfg, "headers")
    if cfg.get("auth_value"):
        values[cfg["auth_header"]] = cfg["auth_value"]
    for k, v in values.items():
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+", k)
            or re.search(r"[\x00-\x1f\x7f]", v)
            or k.lower()
            in {"host", "content-length", "transfer-encoding", "content-type", "connection"}
        ):
            raise UploadError("请求头名称或内容无效，不能覆盖传输头")
    return values


def validate(cfg):
    if not cfg.get("enabled"):
        return
    if cfg.get("backend") not in ("s3", "http") or cfg.get("format") not in ("multipart", "post", "put"):
        raise UploadError("上传接口或格式无效")
    for key, low, high in (("timeout", 1, 300), ("concurrency", 1, 8), ("retries", 0, 5)):
        if type(cfg.get(key)) is not int or not low <= cfg[key] <= high:
            raise UploadError("上传超时、并发或重试次数超出范围")
    if cfg["backend"] == "s3":
        valid_url(cfg["endpoint"], base=True)
        valid_url(cfg["public_url"], base=True)
        if (
            not re.fullmatch("[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", cfg["bucket"])
            or not re.fullmatch("[a-z0-9-]+", cfg["region"])
            or not cfg["secret_key"]
            or not re.fullmatch("[a-zA-Z0-9_-]+", cfg["access_key"])
            or any(x in {".", ".."} for x in cfg["prefix"].split("/"))
        ):
            raise UploadError("请检查 S3 存储桶、区域、凭据和路径前缀")
    else:
        valid_url(cfg["url"].replace("{filename}", "image.png"))
        if cfg["link_prefix"]:
            valid_url(cfg["link_prefix"], base=True)
        if not re.fullmatch(r"[\w.\[\]-]+", cfg["file_field"]):
            raise UploadError("文件字段名无效")
        headers(cfg)
        options(cfg, "params")


def parse_link(raw, cfg):
    try:
        text = raw.decode("utf-8").strip()
        if text.startswith(("{", "[", '"')):
            value = json.loads(text)
            if not isinstance(value, str):
                for k in cfg["result_path"].split("."):
                    value = value[int(k)] if isinstance(value, list) else value[k]
        else:
            value = text
        if not isinstance(value, str) or not value:
            raise ValueError
        if cfg["link_prefix"] and not urlsplit(value).scheme:
            value = cfg["link_prefix"].rstrip("/") + "/" + value.lstrip("/")
        return valid_url(value)
    except (KeyError, IndexError, TypeError, ValueError, RecursionError) as exc:
        raise UnknownUpload("服务已响应但没有有效链接，未重复上传") from exc


def signed_put(cfg, key, data, now):
    """按 R2 示例的 SigV4 流程签名；路径式寻址，发送时保留已签名的编码。"""
    endpoint = URL(cfg["endpoint"])
    path = endpoint.raw_path.rstrip("/") + "/" + cfg["bucket"] + "/" + quote(key, safe="/")
    url = URL(str(endpoint.origin()) + path, encoded=True)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    digest = hashlib.sha256(data).hexdigest()
    fields = {"host": url.raw_authority, "x-amz-content-sha256": digest, "x-amz-date": stamp}
    names = ";".join(fields)
    canonical = "".join(f"{k}:{v}\n" for k, v in fields.items())
    request = "\n".join(["PUT", path, "", canonical, names, digest])
    parts = [stamp[:8], cfg["region"], "s3", "aws4_request"]
    scope = "/".join(parts)
    message = "\n".join(
        ["AWS4-HMAC-SHA256", stamp, scope, hashlib.sha256(request.encode()).hexdigest()]
    )
    signing = ("AWS4" + cfg["secret_key"]).encode()
    for part in parts:
        signing = hmac.digest(signing, part.encode(), "sha256")
    signature = hmac.digest(signing, message.encode(), "sha256").hex()
    fields["Authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={cfg['access_key']}/{scope}, "
        f"SignedHeaders={names}, Signature={signature}"
    )
    return url, fields


async def upload(cfg, key, data, mime):
    validate(cfg)
    params = None
    body = data
    s3 = cfg["backend"] == "s3"
    if s3:
        url, fields = await asyncio.to_thread(
            signed_put, cfg, key, data, datetime.now(timezone.utc)
        )
        method = "PUT"
    else:
        filename = key.rsplit("/", 1)[-1]
        url = cfg["url"].replace("{filename}", filename)
        fields = headers(cfg)
        params = options(cfg, "params")
        method = cfg["format"].upper()
        if method == "MULTIPART":
            body = aiohttp.FormData()
            for k, v in params.items():
                body.add_field(k, v)
            body.add_field(cfg["file_field"], data, filename=filename, content_type=mime)
            params, method = None, "POST"
    if body is data:
        fields["Content-Type"] = mime
    timeout = aiohttp.ClientTimeout(total=cfg["timeout"])
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.request(
                method, url, data=body, headers=fields, params=params, allow_redirects=False
            ) as response:
                if response.status == 429:
                    raise Retryable("图床限流")
                if response.status >= 500 or response.status == 408:
                    raise UnknownUpload("图床结果不明，未重复上传")
                if not 200 <= response.status < 300:
                    raise UploadError(f"图床拒绝上传（HTTP {response.status}）")
                if s3:
                    return valid_url(cfg["public_url"].rstrip("/") + "/" + quote(key, safe="/"))
                raw = bytearray()
                async for chunk in response.content.iter_chunked(8192):
                    raw.extend(chunk)
                    if len(raw) > 65536:
                        raise UnknownUpload("图床响应过大，未重复上传")
                return parse_link(raw, cfg)
    except aiohttp.ClientConnectorError as exc:
        raise Retryable("无法连接图床") from exc
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        raise UnknownUpload("上传结果未确认，未重复上传") from exc
