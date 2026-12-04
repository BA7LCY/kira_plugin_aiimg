"""使用真实注册字段和合成聊天事件验证请求级工具裁剪。"""
import json
import math
from types import SimpleNamespace

from test_plugin_lifecycle import _Ctx, _config, _message_event, plugin_module  # noqa: F401


class _Tool:
    def __init__(self, name, description, parameters, func):
        self.name, self.description, self.parameters, self._func = name, description, parameters, func

    def get_schema(self):
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


class _ToolSet:
    def __init__(self, tools):
        self.tools = list(tools)

    def remove(self, *names):
        self.tools = [tool for tool in self.tools if tool.name not in names]

    def to_list(self):
        return [{"type": "function", "function": tool.get_schema()} for tool in self.tools]


def _registered_tools(plugin, module, tool_type=_Tool):
    result = []
    for method_name, method in vars(type(plugin)).items():
        spec = getattr(method, "_test_tool_spec", None)
        if spec is not None:
            result.append(tool_type(spec["name"], spec["description"], spec["params"], getattr(plugin, method_name)))
    assert set(tool.name for tool in result) == set(module.TOOL_NAMES)
    return result


def _plugin(module, tmp_path):
    config = _config()
    config["providers"] = [{
        "id": "bridge-a", "name": "桥接甲", "template_key": "openai_images",
        "models": [{"name": "安卓", "model": "gpt-image-2.6"}, {"name": "苹果", "model": "gpt-image-2"}],
    }]
    config["section_prompts"].update({
        "draw_presets": "手办: 合成预设正文A\n油画: 无关正文B",
        "edit_presets": "证件照: 合成预设正文C",
        "video_presets": "运镜: 合成预设正文D",
        "presets_prompt": "只有主动浏览才有这段目录说明",
    })
    plugin = module.AIImagePlugin(_Ctx(tmp_path), config)
    plugin._ready = True
    return plugin


def _request(tools, toolset_type=_ToolSet):
    return SimpleNamespace(tool_set=toolset_type(tools), system_prompt=[], user_prompt=[])


def _schemas(req):
    return {tool["function"]["name"]: tool["function"] for tool in req.tool_set.to_list()}


def _properties(req, tool):
    return _schemas(req)[tool]["parameters"]["properties"]


def _json_size(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


def _conservative_tokens(value):
    """按最省 token 的算法估算：汉字 1 字 1 token、ASCII 3 字符 1 token、其它 2 字符 1 token。"""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    total = 0
    for char in text:
        code = ord(char)
        if code < 128:
            total += 1 / 3
        elif 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
            total += 1
        else:
            total += 1 / 2
    return math.ceil(total)


def _prompts(req):
    return "\n".join(prompt.content for prompt in req.system_prompt)


async def test_ordinary_chat_has_nine_fields_without_shared_mutations(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    registered = _registered_tools(plugin, plugin_module)
    original = _request(registered)
    before = _json_size(original.tool_set.to_list())
    for text in ("在吗", "画一张", "来一张", "改成蓝底", "正常自拍一张，随便穿",
                 "摄影棚随机选素材拍张自拍看看", "把上一张改成蓝底看看"):
        req = _request(registered)
        event = _message_event(plugin_module, text=text)
        await plugin._prepare_chat_tools(event, req)
        await plugin._prepare_chat_tools(event, req)
        assert set(_schemas(req)) == {"generate_image", "edit_image"}
        assert tuple(_properties(req, "generate_image")) == (
            "prompt", "model", "aspect_ratio", "count", "prompts")
        assert tuple(_properties(req, "edit_image")) == ("prompt", "model", "image", "aspect_ratio", "selfie")
        assert not _prompts(req)
        # 聊天请求里两个工具合计必须留在 1K token 以内（按最保守的算法估算）。
        assert _conservative_tokens(req.tool_set.to_list()) <= 1000
        for tool in req.tool_set.tools:
            source = next(item for item in registered if item.name == tool.name)
            assert tool is not source and tool._func is source._func
    assert _json_size(original.tool_set.to_list()) == before
    assert len(_properties(original, "generate_image")) == 23
    assert len(_properties(original, "edit_image")) == 22


async def test_named_model_and_preset_are_compact_without_changing_backend(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    req = _request(_registered_tools(plugin, plugin_module))
    event = _message_event(plugin_module, text="只用桥接甲的安卓画一张，套手办预设")
    await plugin._prepare_chat_tools(event, req)
    assert set(_properties(req, "generate_image")) == {
        "prompt", "model", "aspect_ratio", "count", "prompts", "strict", "provider", "preset"}
    assert "安卓" in _prompts(req) and "桥接甲（bridge-a）" in _prompts(req) and "手办" in _prompts(req)
    assert not any(value in _prompts(req) for value in ("苹果", "油画", "证件照", "预设正文", "目录说明"))
    selection = plugin_module.models_mod.resolve_request_selection(plugin._provider_config(), "只用安卓画一张")
    assert selection.model == "安卓" and selection.strict
    assert plugin._apply_preset("橘猫", "手办", "generate") == ("合成预设正文A 橘猫", "手办")


async def test_cast_and_reference_hints_only_expand_the_appropriate_request(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    registered = _registered_tools(plugin, plugin_module)
    for text in ("用人物库里的“小红”和我同框合影", "我在海边拍一张"):
        req = _request(registered)
        await plugin._prepare_chat_tools(_message_event(plugin_module, text=text), req)
        schema = _schemas(req)
        assert "people" not in _properties(req, "generate_image")
        assert "改用 edit_image" in schema["generate_image"]["description"]
        assert "people" in _properties(req, "edit_image")
        assert "selfie 留空" in schema["edit_image"]["description"]
    for text in ("画两只猫的合影", "人物库里有哪些人", "帮我画一只猫"):
        req = _request(registered)
        await plugin._prepare_chat_tools(_message_event(plugin_module, text=text), req)
        assert "people" not in _properties(req, "edit_image")
    req = _request(registered)
    await plugin._prepare_chat_tools(_message_event(plugin_module, text="原图和额外参考图，参考姿势；同一提示词一次请求出三张"), req)
    edit = _properties(req, "edit_image")
    assert "不算原图" in edit["reference_roles"]["description"]
    assert "只有原图时留空" in edit["reference_roles"]["description"]
    assert "同一提示词" in edit["n"]["description"]
    assert "多张不同画面" in _properties(req, "generate_image")["count"]["description"]
    assert "填 n，不填 count" in _schemas(req)["generate_image"]["description"]


async def test_people_name_cues_do_not_depend_on_field_cues(plugin_module):
    """人物库名单注入用独立的触发词，不再去 _CUES 里取一个没注册的字段。"""
    cues = plugin_module.tool_exposure.needs_people_names
    for text in ("我们俩合影一张", "和人物库里的人同框", "带上小红一起拍", "让本人入镜"):
        assert cues(text) is True, text
    for text in ("画一只橘猫", "把背景换成海边", "正常自拍一张", "", None):
        assert cues(text) is False, text


async def test_query_and_advanced_exposure_uses_original_types(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    registered = _registered_tools(plugin, plugin_module)
    original = _request(registered)
    examples = [
        ("有哪些模型可以用", "list_image_models", ()),
        ("查模型", "list_image_models", ()),
        ("摄影棚有啥素材", "studio_list", ()),
        ("列一下素材", "studio_list", ()),
        ("找一下以前的图", "find_image", ()),
        ("把昨天那张自拍发我", "find_image", ()),
        ("看上一张", "find_image", ()),
        ("让这张图片动起来，生成视频", "generate_video", ("image",)),
        ("画 GIF 每帧 200 毫秒，12 帧，透明底，压缩率 90", "generate_image",
         ("output_format", "frame_count", "frame_duration_ms", "background", "output_compression")),
        ("把上一张改一下，重新画两张，画质 high，用 2K 档", "edit_image",
         ("retry_last", "feedback", "n", "quality", "resolution")),
        ("按以下提示词，每条用 1024x1536，审核档位 auto", "generate_image", ("prompts", "size", "moderation")),
        ("和我合影，第二张作服装参考，穿那套", "edit_image", ("people", "reference_roles", "look")),
        ("画一张，全部高级参数", "generate_image", ()),
    ]
    for text, tool, fields in examples:
        req = _request(registered)
        await plugin._prepare_chat_tools(_message_event(plugin_module, text=text), req)
        assert tool in _schemas(req), text
        for field in fields:
            projected = _properties(req, tool)[field]
            previous = _properties(original, tool)[field]
            assert {k: v for k, v in projected.items() if k != "description"} == {
                k: v for k, v in previous.items() if k != "description"
            }, (text, field)
    # 「完整参数」只给键名和类型：字段全在，但未点名的字段不再带枚举和数组结构。
    advanced = _request(registered)
    await plugin._prepare_chat_tools(
        _message_event(plugin_module, text="画一张，全部高级参数"), advanced)
    exposed = _properties(advanced, "generate_image")
    assert set(exposed) == set(_properties(original, "generate_image"))
    for field, projected in exposed.items():
        assert projected["type"] == _properties(original, "generate_image")[field]["type"], field
        if field in ("prompt", "model", "aspect_ratio", "count", "prompts", "image"):
            # 常驻字段和「用哪张图」保留一句话说明；image 的说明在完整参数下也有用。
            assert projected["description"], field
        else:
            assert set(projected) == {"type"}, field
    has_enum = [
        field for field, spec in _properties(original, "generate_image").items()
        if "enum" in spec
    ]
    assert has_enum
    assert not any("enum" in exposed[field] for field in has_enum)
    # 用户点名某个字段时才展开它的完整定义。
    named = _request(registered)
    await plugin._prepare_chat_tools(
        _message_event(plugin_module, text="画一张，全部高级参数，quality 用 high"), named)
    quality = _properties(named, "generate_image")["quality"]
    original_quality = _properties(original, "generate_image")["quality"]
    assert quality["enum"] == original_quality["enum"]
    preset_request = _request(registered)
    await plugin._prepare_chat_tools(_message_event(plugin_module, text="有哪些预设"), preset_request)
    assert all(word in _prompts(preset_request) for word in ("手办", "证件照", "目录说明"))
    assert "预设正文" not in _prompts(preset_request) and "运镜" not in _prompts(preset_request)


async def test_actual_attachment_and_quote_text_are_not_confused(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    registered = _registered_tools(plugin, plugin_module)
    image = tmp_path / "reference.png"
    event = _message_event(plugin_module, image, text="参考这个构图，新画一张")
    req = _request(registered)
    await plugin._prepare_chat_tools(event, req)
    assert "image" in _properties(req, "generate_image") and "reference_roles" in _properties(req, "edit_image")
    event = _message_event(plugin_module, text="来一张")
    event.messages[-1].chain.items.append(SimpleNamespace(text="查模型列表，只用安卓跑视频，套手办预设"))
    req = _request(registered)
    await plugin._prepare_chat_tools(event, req)
    assert set(_schemas(req)) == {"generate_image", "edit_image"}
    assert "strict" not in _properties(req, "generate_image") and not _prompts(req)


async def test_projection_does_not_restore_filtered_tools_or_touch_other_plugins(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    registered = _registered_tools(plugin, plugin_module)
    plugin._can_use = lambda *_: False
    req = _request(registered)
    event = _message_event(plugin_module, text="查模型列表，用桥接甲的安卓生成视频")
    await plugin._hide_unavailable_tools(event, req)
    await plugin._prepare_chat_tools(event, req)
    assert set(_schemas(req)) == {"list_image_models"}
    assert not _prompts(req)

    other = _Tool("generate_image", "别的插件", {"properties": {"keep": {}}}, object())
    req = _request([other])
    await plugin._prepare_chat_tools(_message_event(plugin_module, text="来一张"), req)
    assert req.tool_set.tools == [other] and req.tool_set.tools[0] is other


async def test_video_still_needs_each_gate_and_an_explicit_request(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    registered = _registered_tools(plugin, plugin_module)
    plugin._can_use = lambda *_: True
    for enabled, whitelisted, target, text, expected in (
        (False, True, True, "生成一段视频", False),
        (True, False, True, "生成一段视频", False),
        (True, True, False, "生成一段视频", False),
        (True, True, True, "普通自拍一张", False),
        (True, True, True, "生成一段视频", True),
    ):
        plugin._feature_on = lambda key, default=True: enabled if key == "video_enabled" else True
        plugin._video_allowed = lambda _: whitelisted
        plugin._has_model_targets = lambda kind: target if kind == "generate_video" else True
        req = _request(registered)
        event = _message_event(plugin_module, text=text)
        await plugin._hide_unavailable_tools(event, req)
        await plugin._prepare_chat_tools(event, req)
        assert ("generate_video" in _schemas(req)) is expected


async def test_task_notification_keeps_facts_without_any_aiimg_tools(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    other = _Tool("unrelated", "其他插件", {"properties": {}}, object())
    req = _request([*_registered_tools(plugin, plugin_module), other])
    event = _message_event(plugin_module, text="查摄影棚，用安卓生成视频")
    event.messages[-1].extra = {
        "_aiimg_task": "t7", "_aiimg_facts": {"task_id": "t7", "status": "succeeded"},
    }
    await plugin._inject_task_notification(event, req)
    await plugin._inject_studio_index(event, req)
    await plugin._prepare_chat_tools(event, req)
    assert req.tool_set.tools == [other] and not _prompts(req)
    assert req.user_prompt[0].name == "aiimg_task_notification"
    assert "t7" in req.user_prompt[0].content and "succeeded" in req.user_prompt[0].content


async def test_look_cue_matches_material_number_phrases(plugin_module, tmp_path):
    """摄影棚素材的点名说法必须真的带出 look 字段。

    正则里少写一个反斜杠会静默变成「永不命中」，界面上看不出错，
    所以这里用用户真实的说法锁住，而不是只断言正则源码字符串。
    """
    plugin = _plugin(plugin_module, tmp_path)
    registered = _registered_tools(plugin, plugin_module)
    hits = (
        "自拍一张，穿摄影棚里的服装001",
        "穿摄影棚的服装001",
        "用摄影棚的服装001",
        "服装001",
        "穿那套衣服",
        "摄影棚素材里挑一套",
    )
    for text in hits:
        req = _request(registered)
        event = _message_event(plugin_module, text=text)
        await plugin._prepare_chat_tools(event, req)
        assert "look" in _properties(req, "edit_image"), text

    plain = _request(registered)
    await plugin._prepare_chat_tools(_message_event(plugin_module, text="画一只橘猫，蓝色背景"), plain)
    assert "look" not in _properties(plain, "edit_image")


async def test_complete_parameter_request_stays_within_one_k_tokens(plugin_module, tmp_path):
    """「完整参数」最占地方，也必须留在 1K token 以内，否则就是白省。"""
    plugin = _plugin(plugin_module, tmp_path)
    registered = _registered_tools(plugin, plugin_module)
    for text in ("画一张，全部高级参数", "画一张，用完整参数", "画一张，把所有参数都给我"):
        req = _request(registered)
        await plugin._prepare_chat_tools(_message_event(plugin_module, text=text), req)
        assert "quality" in _properties(req, "generate_image"), text
        assert _conservative_tokens(req.tool_set.to_list()) <= 1000, text
    multi = _request(registered)
    await plugin._prepare_chat_tools(
        _message_event(plugin_module, text="一次画三张不同的猫，正方形"), multi)
    assert _conservative_tokens(multi.tool_set.to_list()) <= 1000


async def test_multiple_pictures_expose_prompts_on_an_ordinary_request(plugin_module, tmp_path):
    """一次画多张不同的图不必先说「这组提示词」，prompts 一直可见。"""
    plugin = _plugin(plugin_module, tmp_path)
    registered = _registered_tools(plugin, plugin_module)
    req = _request(registered)
    await plugin._prepare_chat_tools(
        _message_event(plugin_module, text="画三张：第一张柴犬，第二张哈士奇，第三张金毛"), req)
    prompts = _properties(req, "generate_image")["prompts"]
    assert "一项一个画面" in prompts["description"]
    assert "多张不同画面" in _properties(req, "generate_image")["count"]["description"]
