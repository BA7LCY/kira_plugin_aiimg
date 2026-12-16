"""通过 flow2api 的 Flow 图像工具专用 REST 接口处理已有图片。

分割只返回框选区域，拆图层返回每层图片，放大返回结果图片或编码媒体，
SVG 返回矢量文本与图层清单。本后端只负责调用与解析，保存与发送由主流程完成。
"""
from __future__ import annotations

import base64
import binascii
import io
import re
from dataclasses import dataclass, field
from urllib.parse import quote

import aiohttp

from ..http import (
    current_session,
    image_json_response_cap,
    read_capped,
    safe_error_detail,
)
from ..image_format import (
    guess_image_mime_and_ext,
    is_placeholder_image,
    validate_image_bytes,
)
from ..logbook import get_logger
from ..net import URLFetchPolicy, ensure_peer_allowed, ensure_url_allowed
from .base import (
    KEY_RETRY_STATUSES,
    AcceptedThenFailedError,
    FormatMismatchError,
    ImageBackend,
    ImageResult,
    KeyPoolMixin,
    ProviderSettings,
)

logger=get_logger("provider.flow_tools")
_DATA_URI_RE=re.compile(r"^data:(image/[\w.+-]+);base64,(.*)$",re.DOTALL)
_BASE64_TEXT_RE=re.compile(r"^[A-Za-z0-9+/=\s_-]+$")
_FLOW_SUFFIXES=("/flow/images/segments","/flow/images/decompose-layers","/flow/images/upsample","/flow/images/svg","/flow/images")
def normalize_flow_base_url(raw:str)->str:
    url=str(raw or "").strip().rstrip("/")
    if not url: return url
    for suffix in _FLOW_SUFFIXES:
        if url.endswith(suffix): url=url[:-len(suffix)].rstrip("/"); break
    if url.endswith("/v1beta"): url=f"{url[:-7].rstrip('/')}/v1"
    if not url.endswith("/v1"): url=f"{url}/v1"
    return url
def flow_endpoint(base_url:str,path:str)->str:
    return f"{normalize_flow_base_url(base_url).rstrip('/')}/flow/images/{str(path or '').strip().strip('/')}"
def build_flow_payload(action:str,*,image_data_url:str="",media_id:str="",prompt:str="",aspect_ratio:str="",resolution:str="",reference_media_ids=None)->dict:
    payload={}
    if action=="svg_fetch": return payload
    if action=="svg_generate":
        if prompt: payload["prompt"]=prompt
        refs=[str(i).strip() for i in (reference_media_ids or []) if str(i).strip()]
        if refs: payload["referenceMediaIds"]=refs
    else:
        if action in ("segment","decompose") and prompt: payload["prompt"]=prompt
        if action=="upsample": payload["resolution"]=str(resolution or "2k").strip().lower() or "2k"
    if str(media_id or "").strip(): payload["mediaId"]=str(media_id).strip()
    elif str(image_data_url or "").strip(): payload["image"]=str(image_data_url).strip()
    if str(aspect_ratio or "").strip(): payload["aspectRatio"]=str(aspect_ratio).strip()
    return payload
def extract_segments(resp)->list[dict]:
    raw=resp.get("segments") if isinstance(resp,dict) else None; out=[]
    if not isinstance(raw,list): return out
    for item in raw:
        if not isinstance(item,dict): continue
        box=item.get("box") or []; coords=[int(v) if isinstance(v,(int,float)) else v for v in list(box)[:4]]; pri=item.get("priority")
        out.append({"box":coords,"label":str(item.get("label") or ""),"priority":int(pri) if isinstance(pri,(int,float)) else pri})
    return out
def extract_layers(resp)->list[dict]:
    raw=resp.get("layers") if isinstance(resp,dict) else None; out=[]
    if not isinstance(raw,list): return out
    for index,item in enumerate(raw):
        if not isinstance(item,dict): continue
        out.append({"index":item.get("index",index),"name":str(item.get("name") or ""),"mediaId":str(item.get("mediaId") or ""),"url":str(item.get("url") or ""),"mimeType":str(item.get("mimeType") or "")})
    return out
def find_svg_text(value)->str:
    if isinstance(value,str):
        return value if "<svg" in value.strip()[:4096].lower() else ""
    if isinstance(value,dict):
        for item in value.values():
            found=find_svg_text(item)
            if found: return found
    if isinstance(value,list):
        for item in value:
            found=find_svg_text(item)
            if found: return found
    return ""
def sniff_image_ext(raw:bytes)->str:
    if raw[:8]==b"\x89PNG\r\n\x1a\n": return "png"
    if raw[:3]==b"\xff\xd8\xff": return "jpeg"
    if raw[:6] in (b"GIF87a",b"GIF89a"): return "gif"
    if raw[:4]==b"RIFF" and raw[8:12]==b"WEBP": return "webp"
    head=raw[:1024].lstrip()
    if head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in raw[:4096].lower()): return "svg"
    return ""
def try_decode_media_image(text:str):
    value=str(text or "").strip()
    if not value: return None
    if value.startswith("<svg") or (value.startswith("<?xml") and "<svg" in value[:4096].lower()): return value.encode("utf-8")
    match=_DATA_URI_RE.match(value)
    if match:
        try: raw=base64.b64decode(match.group(2),validate=False)
        except (binascii.Error,ValueError): return None
        return raw if sniff_image_ext(raw) else None
    compact="".join(value.split())
    if len(compact)<128 or not _BASE64_TEXT_RE.fullmatch(value): return None
    padded=compact+"="*(-len(compact)%4)
    for altchars in (None,b"-_"):
        try: raw=base64.b64decode(padded,altchars=altchars,validate=False)
        except (binascii.Error,ValueError): continue
        if sniff_image_ext(raw): return raw
    return None
def annotate_segments(image_bytes:bytes,segments:list[dict])->bytes:
    from PIL import Image, ImageDraw
    image=Image.open(io.BytesIO(image_bytes)).convert("RGB"); draw=ImageDraw.Draw(image); width,height=image.size; line_width=max(2,min(width,height)//240)
    colors=[(255,59,48),(0,122,255),(52,199,89),(255,149,0),(191,90,242),(0,199,190)]
    for index,segment in enumerate(segments):
        box=segment.get("box") or []
        if len(box)<4: continue
        try: x1,y1,x2,y2=(float(box[0]),float(box[1]),float(box[2]),float(box[3]))
        except (TypeError,ValueError): continue
        color=colors[index%len(colors)]; draw.rectangle([x1,y1,x2,y2],outline=color,width=line_width); draw.text((x1+2,max(0.0,y1-line_width-12)),str(segment.get("label") or f"#{index+1}"),fill=color)
    buffer=io.BytesIO(); image.save(buffer,format="PNG"); return buffer.getvalue()
def _flow_error_detail(body:bytes,*,secrets)->str:
    import json
    try: parsed=json.loads(body)
    except Exception: return safe_error_detail(body,secrets=secrets)
    if isinstance(parsed,dict):
        error=parsed.get("error")
        if isinstance(error,dict):
            message=str(error.get("message") or "").strip()
            if message: return message
        detail=parsed.get("detail")
        if isinstance(detail,str) and detail.strip(): return detail.strip()
        if detail is not None:
            text=safe_error_detail(str(detail),secrets=secrets)
            if text: return text
    return safe_error_detail(body,secrets=secrets)
@dataclass
class FlowToolResult:
    action:str; media_id:str=""; source_media_id:str=""; resolution:str=""; images:list[ImageResult]=field(default_factory=list); svg_text:str=""; segments:list[dict]=field(default_factory=list); layers:list[dict]=field(default_factory=list); manifest:dict=field(default_factory=dict); unresolved:list[str]=field(default_factory=list)
class FlowToolsBackend(KeyPoolMixin,ImageBackend):
    def __init__(self,settings:ProviderSettings,*,policy:URLFetchPolicy|None=None,image_max_bytes:int|None=None):
        self.settings=settings; self.provider_id=settings.id; self.supports_edit=False; self._image_max_bytes=image_max_bytes; self.base_url=normalize_flow_base_url(settings.base_url); self.api_keys=[str(k).strip() for k in (settings.api_keys or []) if str(k).strip()]; self.timeout=int(settings.timeout or 600); self.max_retries=settings.max_retries; self.extra_body=dict(settings.extra_body or {}); self.proxy_url=str(settings.proxy_url or "").strip() or None; self._policy=policy or URLFetchPolicy(); self._init_key_pool(settings)
    def _request_timeout(self): return aiohttp.ClientTimeout(total=max(1,int(self.timeout)))
    async def _session_get(self): return await current_session()
    async def close(self): logger.debug("Flow 工具接口关闭：共享会话由插件统一管理，此处不关闭")
    def _next_key(self):
        if not self.api_keys: raise RuntimeError("provider has no API key configured")
        return self._pick_key()
    def _key_pool(self): return self.api_keys
    def _key_logger(self): return logger
    def _endpoint(self,path:str): return flow_endpoint(self.base_url,path)
    async def _request_json(self,method:str,path:str,*,payload:dict|None=None)->dict:
        try: return await self._request_json_once(method,path,payload=payload)
        except (aiohttp.ClientError,TimeoutError) as exc:
            detail=safe_error_detail(exc,secrets=self._key_pool()); raise AcceptedThenFailedError(f"创建请求因 {type(exc).__name__} 中断：{detail}；无法确认服务商是否已经受理；为避免同一请求被执行两次，不会自动重发，请到服务商后台核对") from exc
    async def _request_json_once(self,method:str,path:str,*,payload:dict|None=None)->dict:
        import json
        session=await self._session_get(); cap=image_json_response_cap(self._image_max_bytes,1); key=self._next_key(); tried_keys={key}; attempt=0
        while True:
            headers={"Authorization":f"Bearer {key}","Content-Type":"application/json"}; request=session.get if method.upper()=="GET" else session.post; kwargs={"headers":headers,"proxy":self.proxy_url or None,"timeout":self._request_timeout(),"allow_redirects":False}
            if method.upper()!="GET": kwargs["json"]=payload or {}
            async with request(self._endpoint(path),**kwargs) as resp:
                try: body,oversized=await read_capped(resp,cap)
                except Exception as exc:
                    self._handle_key_status(key,resp.status); detail=safe_error_detail(exc,secrets=self._key_pool()); raise AcceptedThenFailedError(f"HTTP {resp.status} 响应正文读取失败：{detail}；无法确认处理结果，不会重发，会继续换下一家（这家可能已计费）") from exc
                if not 200<=resp.status<300:
                    self._handle_key_status(key,resp.status); detail=_flow_error_detail(body,secrets=self._key_pool())
                    if oversized: raise AcceptedThenFailedError(f"HTTP {resp.status}: 错误响应超过 {cap//(1024*1024)} MB，已中止读取；{detail}；不会重发，会继续换下一家（这家可能已计费）")
                    error=RuntimeError(f"HTTP {resp.status}: {detail}")
                    if resp.status in KEY_RETRY_STATUSES and attempt<self.max_retries:
                        candidate=self._rotate_key(key)
                        if candidate!=key and candidate not in tried_keys: key=candidate; tried_keys.add(key); attempt+=1; continue
                    raise error
                if oversized: raise AcceptedThenFailedError(f"Flow 响应超过 {cap//(1024*1024)} MB，已中止读取；服务商已经受理，会继续换下一家（这家可能已计费）")
                try: parsed=json.loads(body) if body else {}
                except Exception as exc:
                    detail=safe_error_detail(exc,secrets=self._key_pool()); raise AcceptedThenFailedError(f"服务商已受理，但 Flow 响应解析失败：{detail}；不会重发，会继续换下一家（这家可能已计费）") from exc
                if isinstance(parsed,list): parsed={"items":parsed}
                if not isinstance(parsed,dict): raise AcceptedThenFailedError("服务商已受理，但 Flow 响应不是 JSON 对象；不会重发，会继续换下一家（这家可能已计费）")
                return parsed
    def _image_cap(self): return int(getattr(self,"_image_max_bytes",0) or 0) or (24*1024*1024)
    async def _download(self,url:str)->bytes:
        await ensure_url_allowed(url,self._policy); session=await self._session_get()
        async with session.get(url,proxy=self.proxy_url or None,allow_redirects=False,timeout=self._request_timeout()) as resp:
            await ensure_peer_allowed(resp,url,self._policy)
            if resp.status!=200: raise RuntimeError(f"image download failed: HTTP {resp.status}")
            data,oversized=await read_capped(resp,self._image_cap())
        cap=self._image_cap()
        if oversized: raise ValueError(f"图片超过 {cap//(1024*1024)} MB")
        validate_image_bytes(data,cap); return data
    def _make_result(self,raw:bytes,*,model:str,size:str="")->ImageResult:
        validate_image_bytes(raw,self._image_max_bytes)
        if is_placeholder_image(raw): raise RuntimeError("Flow 工具返回了占位图，已丢弃")
        mime,ext=guess_image_mime_and_ext(raw); return ImageResult(data=raw,mime=mime,ext=ext,size=size,model=model)
    def _data_url(self,raw:bytes)->str: mime,_=guess_image_mime_and_ext(raw); return f"data:{mime or 'image/png'};base64,{base64.b64encode(raw).decode()}"
    def _input_image_value(self,image:bytes|None,image_url:str)->str: return self._data_url(image) if image else str(image_url or "").strip()
    async def segment(self,*,image:bytes|None=None,image_url:str="",media_id:str="",prompt:str="",aspect_ratio:str="")->FlowToolResult:
        payload=build_flow_payload("segment",image_data_url=self._input_image_value(image,image_url),media_id=media_id,prompt=prompt,aspect_ratio=aspect_ratio)
        if not payload.get("mediaId") and not payload.get("image"): raise ValueError("图片分割需要一张图片或 media_id")
        resp=await self._request_json("POST","segments",payload=payload); segments=extract_segments(resp); images=[]
        if image and segments:
            try: images.append(self._make_result(annotate_segments(image,segments),model="flow-segment"))
            except Exception as exc: logger.warning("[FlowTools] 分割标注图生成失败：%s",exc)
        return FlowToolResult(action="segment",media_id=str(resp.get("mediaId") or media_id or ""),images=images,segments=segments,manifest=resp)
    async def decompose(self,*,image:bytes|None=None,image_url:str="",media_id:str="",prompt:str="",aspect_ratio:str="")->FlowToolResult:
        payload=build_flow_payload("decompose",image_data_url=self._input_image_value(image,image_url),media_id=media_id,prompt=prompt,aspect_ratio=aspect_ratio)
        if not payload.get("mediaId") and not payload.get("image"): raise ValueError("图层拆分需要一张图片或 media_id")
        resp=await self._request_json("POST","decompose-layers",payload=payload); layers=extract_layers(resp); images=[]; unresolved=[]
        for layer in layers:
            url=str(layer.get("url") or "").strip()
            if not url:
                if layer.get("mediaId"): unresolved.append(str(layer["mediaId"]))
                continue
            try: images.append(self._make_result(await self._download(url),model="flow-decompose"))
            except Exception as exc: logger.warning("[FlowTools] 图层图片下载失败：%s",exc); unresolved.append(url)
        return FlowToolResult(action="decompose",media_id=str(resp.get("mediaId") or media_id or ""),images=images,layers=layers,manifest=resp,unresolved=unresolved)
    async def upsample(self,*,image:bytes|None=None,image_url:str="",media_id:str="",resolution:str="2k",aspect_ratio:str="")->FlowToolResult:
        payload=build_flow_payload("upsample",image_data_url=self._input_image_value(image,image_url),media_id=media_id,resolution=resolution,aspect_ratio=aspect_ratio)
        if not payload.get("mediaId") and not payload.get("image"): raise ValueError("图片放大需要一张图片或 media_id")
        resp=await self._request_json("POST","upsample",payload=payload); result_text=str(resp.get("result") or "").strip(); images=[]; svg_text=""; unresolved=[]
        if result_text.startswith(("http://","https://")):
            raw=await self._download(result_text)
            if sniff_image_ext(raw)=="svg": svg_text=raw.decode("utf-8",errors="ignore")
            else: images.append(self._make_result(raw,model="flow-upsample"))
        elif result_text:
            raw=try_decode_media_image(result_text)
            if raw is None: unresolved.append(result_text)
            elif sniff_image_ext(raw)=="svg": svg_text=raw.decode("utf-8",errors="ignore")
            else: images.append(self._make_result(raw,model="flow-upsample"))
        return FlowToolResult(action="upsample",media_id=str(resp.get("mediaId") or media_id or ""),source_media_id=str(resp.get("mediaId") or ""),resolution=str(resp.get("resolution") or resolution or ""),images=images,svg_text=svg_text,manifest=resp,unresolved=unresolved)
    def _svg_result(self,action:str,resp:dict)->FlowToolResult: return FlowToolResult(action=action,media_id=str(resp.get("mediaId") or ""),svg_text=str(resp.get("svg") or "") or find_svg_text(resp),layers=extract_layers(resp),manifest=resp)
    async def svg_generate(self,*,prompt:str="",image:bytes|None=None,image_url:str="",media_id:str="",reference_media_ids=None,aspect_ratio:str="")->FlowToolResult:
        payload=build_flow_payload("svg_generate",image_data_url=self._input_image_value(image,image_url),media_id=media_id,prompt=prompt,aspect_ratio=aspect_ratio,reference_media_ids=reference_media_ids)
        if not payload.get("prompt") and not payload.get("mediaId") and not payload.get("image") and not payload.get("referenceMediaIds"): raise ValueError("SVG 生成需要提示词、图片或参考媒体")
        return self._svg_result("svg_generate",await self._request_json("POST","svg",payload=payload))
    async def svg_fetch(self,media_id:str)->FlowToolResult:
        target=str(media_id or "").strip()
        if not target: raise ValueError("读取 SVG 需要 media_id")
        return self._svg_result("svg_fetch",await self._request_json("GET",f"svg/{quote(target,safe='')}"))
    async def generate(self,*args,**kwargs): raise FormatMismatchError("Flow 图像工具连接不能用于普通生图，请使用 flow_image_tool 工具")
    async def edit(self,*args,**kwargs): raise FormatMismatchError("Flow 图像工具连接不能用于普通改图，请使用 flow_image_tool 工具")
