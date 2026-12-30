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

    def add(self, *tools):
        for tool in tools:
            self.tools = [item for item in self.tools if item.name != tool.name]
            self.tools.append(tool)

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
    """所有注入行：system 与用户消息两处都算，system 里出现任何一行都算回归。"""
    return "\n".join(
        prompt.content for prompt in [*req.system_prompt, *req.user_prompt]
    )


async def test_ordinary_chat_keeps_every_field_without_shared_mutations(plugin_module, tmp_path):
    """普通聊天的工具说明：字段名全给、常用字段带一句说明，整轮压在 1100 token 以内。"""
    plugin = _plugin(plugin_module, tmp_path)
    registered = _registered_tools(plugin, plugin_module)
    original = _request(registered)
    before = _json_size(original.tool_set.to_list())
    basics = {
        "generate_image": (
            "prompt", "model", "aspect_ratio", "count", "prompts", "image",
            "output_format", "frame_count", "frame_duration_ms",
        ),
        "edit_image": ("prompt", "model", "image", "aspect_ratio", "count", "prompts", "selfie"),
    }
    for text in ("在吗", "画一张", "来一张", "改成蓝底", "正常自拍一张，随便穿",
                 "摄影棚随机选素材拍张自拍看看", "把上一张改成蓝底看看"):
        req = _request(registered)
        event = _message_event(plugin_module, text=text)
        await plugin._prepare_chat_tools(event, req)
        await plugin._prepare_chat_tools(event, req)
        assert set(_schemas(req)) == {"generate_image", "edit_image"}
        for tool, fields in basics.items():
            properties = _properties(req, tool)
            assert set(properties) == set(_properties(original, tool)), tool
            for field in fields:
                assert properties[field]["description"], (text, tool, field)
        assert not _prompts(req)
        # 说明层 1K 硬预算已解除，这里只防回退到全量长文案（按最保守的算法估算）。
        assert _conservative_tokens(req.tool_set.to_list()) <= 1100
        for tool in req.tool_set.tools:
            source = next(item for item in registered if item.name == tool.name)
            assert tool is not source and tool._func is source._func
    assert _json_size(original.tool_set.to_list()) == before
    assert len(_properties(original, "generate_image")) == 23
    assert len(_properties(original, "edit_image")) == 25


async def test_named_model_and_preset_are_compact_without_changing_backend(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    req = _request(_registered_tools(plugin, plugin_module))
    event = _message_event(plugin_module, text="只用桥接甲的安卓画一张，套手办预设")
    await plugin._prepare_chat_tools(event, req)
    full = _properties(_request(_registered_tools(plugin, plugin_module)), "generate_image")
    assert set(_properties(req, "generate_image")) == set(full)
    assert _properties(req, "generate_image")["model"]["description"]
    assert "安卓" in _prompts(req) and "桥接甲（bridge-a）" in _prompts(req) and "手办" in _prompts(req)
    assert not any(value in _prompts(req) for value in ("苹果", "油画", "证件照", "预设正文", "目录说明"))
    selection = plugin_module.models_mod.resolve_request_selection(plugin._provider_config(), "只用安卓画一张")
    assert selection.model == "安卓" and selection.strict
    assert plugin._apply_preset("橘猫", "手办", "generate") == ("合成预设正文A 橘猫", "手办")


async def test_per_turn_hints_stay_out_of_the_system_prompt(plugin_module, tmp_path):
    """每轮变化的环境事实只进最新用户消息，system 保持为空，前缀缓存才不会整段失效。"""
    plugin = _plugin(plugin_module, tmp_path)
    req = _request(_registered_tools(plugin, plugin_module))
    user = SimpleNamespace(name="user_text", content="只用桥接甲的安卓画一张，套手办预设")
    req.user_prompt.append(user)
    event = _message_event(plugin_module, text="只用桥接甲的安卓画一张，套手办预设")
    await plugin._inject_studio_index(event, req)
    await plugin._inject_people_index(event, req)
    await plugin._prepare_chat_tools(event, req)
    # 模型目录与预设写在用户原话之前，system 一个字都没加。
    assert req.system_prompt == []
    assert [prompt.name for prompt in req.user_prompt] == [
        "aiimg_models",
        "aiimg_presets",
        "user_text",
    ]


async def test_cast_intent_only_adds_one_sentence_to_the_tool_description(plugin_module, tmp_path):
    """字段不再按触发词显隐，出镜意图只多一句「改用 edit_image 填 people」。"""
    plugin = _plugin(plugin_module, tmp_path)
    registered = _registered_tools(plugin, plugin_module)
    original = _request(registered)
    for text in ("用人物库里的“小红”和我同框合影", "我在海边拍一张"):
        req = _request(registered)
        await plugin._prepare_chat_tools(_message_event(plugin_module, text=text), req)
        schema = _schemas(req)
        assert set(_properties(req, "generate_image")) == set(_properties(original, "generate_image"))
        assert "本轮要求真实人物出镜" in schema["generate_image"]["description"], text
        assert "按原话用 people 指定出镜人物" in schema["edit_image"]["description"], text
    for text in ("画两只猫的合影", "人物库里有哪些人", "帮我画一只猫"):
        req = _request(registered)
        await plugin._prepare_chat_tools(_message_event(plugin_module, text=text), req)
        assert "本轮要求真实人物出镜" not in _schemas(req)["generate_image"]["description"], text
    req = _request(registered)
    await plugin._prepare_chat_tools(_message_event(plugin_module, text="原图和额外参考图，参考姿势；同一提示词一次请求出三张"), req)
    edit = _properties(req, "edit_image")
    assert edit["reference_roles"]["items"]["enum"] == [
        "subject", "object", "clothing", "style", "pose", "background"]
    assert "description" not in edit["reference_roles"]
    assert "1 到上限" in edit["count"]["description"]
    assert "多条画面" in edit["prompts"]["description"]
    assert "要几张" in _properties(req, "generate_image")["count"]["description"]


async def test_people_name_cues_do_not_depend_on_field_cues(plugin_module):
    """人物库名单注入用独立的触发词，不再去 _CUES 里取一个没注册的字段。"""
    cues = plugin_module.tool_exposure.needs_people_names
    for text in ("我们俩合影一张", "和人物库里的人同框", "带上小红一起拍", "让本人入镜"):
        assert cues(text) is True, text
    for text in ("画一只橘猫", "把背景换成海边", "正常自拍一张", "", None):
        assert cues(text) is False, text


async def test_query_tools_appear_only_when_asked_and_fields_stay_typed(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    registered = _registered_tools(plugin, plugin_module)
    original = _request(registered)
    examples = [
        ("有哪些模型可以用", "list_image_models"),
        ("查模型", "list_image_models"),
        ("摄影棚有啥素材", "studio_list"),
        ("列一下素材", "studio_list"),
        ("找一下以前的图", "find_image"),
        ("把昨天那张自拍发我", "find_image"),
        ("看上一张", "find_image"),
        ("让这张图片动起来，生成视频", "generate_video"),
    ]
    for text, tool in examples:
        req = _request(registered)
        await plugin._prepare_chat_tools(_message_event(plugin_module, text=text), req)
        assert tool in _schemas(req), text
    # 查询工具只在点名要查时出现；普通生图轮不能顺手多给三个工具的说明。
    plain = _request(registered)
    await plugin._prepare_chat_tools(_message_event(plugin_module, text="画一只橘猫"), plain)
    assert set(_schemas(plain)) == {"generate_image", "edit_image"}
    # 字段名常驻，但类型/枚举的取舍由投影统一决定。
    advanced = _request(registered)
    await plugin._prepare_chat_tools(
        _message_event(plugin_module, text="画一张，全部高级参数"), advanced)
    basic = {
        "generate_image": (
            "prompt", "model", "aspect_ratio", "count", "prompts", "image",
            "output_format", "frame_count", "frame_duration_ms",
        ),
        "edit_image": ("prompt", "model", "image", "aspect_ratio", "count", "prompts", "selfie"),
    }
    for tool in ("generate_image", "edit_image"):
        exposed = _properties(advanced, tool)
        source = _properties(original, tool)
        assert set(exposed) == set(source)
        for field, projected in exposed.items():
            assert projected["type"] == source[field]["type"], (tool, field)
            if field in ("quality", "background", "output_format"):
                assert projected["enum"] == source[field]["enum"], (tool, field)
            else:
                assert "enum" not in projected, (tool, field)
            if field in basic[tool] or field == "studio_random":
                assert projected["description"], (tool, field)
            else:
                assert "description" not in projected, (tool, field)
    gif = _request(registered)
    await plugin._prepare_chat_tools(
        _message_event(plugin_module, text="画 GIF 每帧 200 毫秒，12 帧，透明底，压缩率 90"), gif)
    gif_image = _properties(gif, "generate_image")
    assert gif_image["output_format"]["enum"] == ["png", "jpeg", "webp", "gif", "svg"]
    assert gif_image["background"]["enum"] == ["transparent", "opaque", "auto"]
    assert "description" not in gif_image["output_compression"]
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
    # 引用的历史文本不能改变本轮说明：既不多出查询工具，也不把预设和名单带出来。
    assert not _prompts(req)
    assert "strict" in _properties(req, "generate_image")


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
    unrelated = _Tool("read_file", "别的插件", {"properties": {}}, object())
    req = _request([other, unrelated])
    await plugin._prepare_chat_tools(_message_event(plugin_module, text="来一张"), req)
    # 同名工具由本插件接管；别的插件的其他工具原样保留。
    assert req.tool_set.tools == [unrelated] and req.tool_set.tools[0] is unrelated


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


async def test_generation_tools_ask_for_one_reply_after_the_tool_returns(request, tmp_path):
    """真实下发的三个生成工具说明都要求先调用工具、返回后再统一回一句。"""
    module = request.getfixturevalue("plugin_module")
    plugin = _plugin(module, tmp_path)
    plugin._can_use = lambda *_: True
    plugin._feature_on = lambda key, default=True: True
    plugin._video_allowed = lambda _: True
    plugin._has_model_targets = lambda kind: True
    req = _request(_registered_tools(plugin, module))
    event = _message_event(module, text="生成一段视频")
    await plugin._hide_unavailable_tools(event, req)
    await plugin._prepare_chat_tools(event, req)
    schemas = _schemas(req)
    assert {"generate_image", "edit_image", "generate_video"} <= set(schemas)
    for name in ("generate_image", "edit_image", "generate_video"):
        assert "别先写接单话术" in schemas[name]["description"], name
        assert "等返回后再统一回复" in schemas[name]["description"], name


async def test_task_notification_keeps_facts_and_current_tools_without_snapshot(plugin_module, tmp_path):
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
    # 无上一轮快照时保留当前工具，不再靠清空声明禁止调用。
    assert "unrelated" in _schemas(req)
    assert req.tool_set.tools
    # 通知轮不注入任何环境事实，只留通知正文与投递说明。
    assert req.system_prompt == []
    assert [prompt.name for prompt in req.user_prompt] == [
        "aiimg_task_notification",
        "aiimg_delivery_hint",
    ]
    assert "t7" in req.user_prompt[0].content and "succeeded" in req.user_prompt[0].content
    hint = req.user_prompt[1]
    assert hint.name == "aiimg_delivery_hint"
    assert "已经由插件直接发到这个会话里" in hint.content
    assert "<file>" in hint.content


async def test_task_notification_never_asks_the_model_to_send_files(plugin_module, tmp_path):
    """失败与部分失败也要说清楚「别再发一遍」，否则模型会拿旧图凑数。"""
    plugin = _plugin(plugin_module, tmp_path)

    def notification(facts):
        event = _message_event(plugin_module, text="画一张")
        event.messages[-1].extra = {"_aiimg_task": facts["task_id"], "_aiimg_facts": facts}
        req = _request(_registered_tools(plugin, plugin_module))
        return event, req

    event, req = notification({"task_id": "t8", "status": "failed", "delivery": "failed"})
    await plugin._inject_task_notification(event, req)
    failed_hint = req.user_prompt[1].content
    assert "没有发出去" in failed_hint and "<file>" in failed_hint
    assert "不要调用任何工具" in failed_hint

    event, req = notification(
        {"task_id": "t9", "status": "partial", "delivery": "partial", "failed_count": "2"})
    await plugin._inject_task_notification(event, req)
    partial_hint = req.user_prompt[1].content
    assert "不要自己找文件补发" in partial_hint and "2 张没有成功" in partial_hint

    event, req = notification({"task_id": "t10", "status": "cancelled"})
    await plugin._inject_task_notification(event, req)
    assert "只说明结果和下一步" in req.user_prompt[1].content


async def test_material_names_are_still_matched_from_the_user_wording(plugin_module, tmp_path):
    """素材点名不再靠字段级正则：look 每轮都在，真正的匹配是服务端按名字扫原话。

    正则里少写一个反斜杠会静默变成「永不命中」，界面上看不出错，
    所以这里用用户真实的说法锁住，而不是只断言正则源码字符串。
    """
    plugin = _plugin(plugin_module, tmp_path)
    registered = _registered_tools(plugin, plugin_module)
    req = _request(registered)
    await plugin._prepare_chat_tools(_message_event(plugin_module, text="画一只橘猫，蓝色背景"), req)
    look = _properties(req, "edit_image")["look"]
    assert look == {"type": "array", "items": {"type": "string"}, "maxItems": 8}

    studio = plugin_module.studio_mod
    items = [
        studio.Fragment("f1", "服装001", "clothing", "红色连衣裙"),
        studio.Fragment("f2", "海边", "scene", "海边"),
    ]
    for text in (
        "自拍一张，穿摄影棚里的服装001",
        "穿摄影棚的服装001",
        "用摄影棚的服装001",
        "服装001",
    ):
        assert [hit.item.name for hit in studio.find_mentions(text, items)] == ["服装001"], text
    assert studio.find_mentions("画一只橘猫，蓝色背景", items) == []


async def test_every_image_request_stays_within_one_k_tokens(plugin_module, tmp_path):
    """字段全给之后，普通生图/改图轮仍要压在 1100 token 以内，防止退回全量长文案。"""
    plugin = _plugin(plugin_module, tmp_path)
    registered = _registered_tools(plugin, plugin_module)
    for text in (
        "在吗",
        "画一张，全部高级参数",
        "画一张，用完整参数",
        "画一张，把所有参数都给我",
        "一次画三张不同的猫，正方形",
        "把这张改成蓝底，重新画两张，画质 high，用 2K 档",
    ):
        req = _request(registered)
        await plugin._prepare_chat_tools(_message_event(plugin_module, text=text), req)
        assert set(_schemas(req)) == {"generate_image", "edit_image"}, text
        assert "quality" in _properties(req, "generate_image"), text
        assert _conservative_tokens(req.tool_set.to_list()) <= 1100, text


async def test_multiple_pictures_expose_prompts_on_an_ordinary_request(plugin_module, tmp_path):
    """一次画多张不同的图不必先说「这组提示词」，prompts 一直可见。"""
    plugin = _plugin(plugin_module, tmp_path)
    registered = _registered_tools(plugin, plugin_module)
    req = _request(registered)
    await plugin._prepare_chat_tools(
        _message_event(plugin_module, text="画三张：第一张柴犬，第二张哈士奇，第三张金毛"), req)
    prompts = _properties(req, "generate_image")["prompts"]
    assert "多条画面" in prompts["description"]
    assert "要几张" in _properties(req, "generate_image")["count"]["description"]
    assert "n" not in _properties(req, "generate_image")


async def test_installing_the_plugin_takes_over_every_same_named_tool(plugin_module, tmp_path):
    """装上本插件就由它独占生图、改图、自拍与视频。

    框架自带的 generate_selfie 不认这里的参数，还走框架自己的默认生图模型，
    留在工具列表里模型按名字选到就直接失败；所以同名工具一律摘掉，
    完成通知轮也摘，不随自拍开关或链路有没有目标而变。
    """

    def foreign(name):
        return _Tool(name, "别人的 " + name, {"properties": {"prompt": {"type": "string"}}}, object())

    plugin = _plugin(plugin_module, tmp_path)
    plugin._has_model_targets = lambda feature: True
    keep = _Tool("read_file", "别的插件", {"properties": {}}, object())
    others = [foreign(name) for name in ("generate_selfie", "generate_image", "edit_image", "generate_video")]
    req = _request([*_registered_tools(plugin, plugin_module), *others, keep])
    await plugin._prepare_chat_tools(_message_event(plugin_module, text="来张自拍看看"), req)
    names = set(_schemas(req))
    assert "generate_selfie" not in names
    assert "read_file" in names
    assert {"generate_image", "edit_image"} <= names
    # 留下的是我们投影过的那一份。
    assert _properties(req, "generate_image")["prompt"]["description"]

    # 没配链路、自拍关掉也照样接管：这时模型不该再看见别人的同名工具。
    for setup in (
        lambda p: setattr(p, "_has_model_targets", lambda feature: False),
        lambda p: setattr(p, "_feature_on", lambda key, default=True: False if key == "selfie_enabled" else True),
    ):
        other = _plugin(plugin_module, tmp_path)
        setup(other)
        req = _request([*_registered_tools(other, plugin_module), foreign("generate_selfie")])
        await other._prepare_chat_tools(_message_event(plugin_module, text="来张自拍看看"), req)
        assert "generate_selfie" not in set(_schemas(req))

    # 完成通知保留自有声明，但别人的同名实现仍不能接管。
    event = _message_event(plugin_module, text="来张自拍看看")
    event.messages[-1].extra = {"_aiimg_task": "t9", "_aiimg_facts": {"task_id": "t9", "status": "succeeded"}}
    req = _request([*_registered_tools(plugin, plugin_module), *others, keep])
    await plugin._inject_task_notification(event, req)
    await plugin._prepare_chat_tools(event, req)
    names = set(_schemas(req))
    assert "generate_selfie" not in names
    assert {"generate_image", "edit_image", "read_file"} <= names
    assert all(tool._func.__self__ is plugin for tool in req.tool_set.tools
               if tool.name in {"generate_image", "edit_image"})


class _ProgressStore:
    """只回答进度钩子真正会用的三个查询。"""

    def __init__(self, active=(), last=None, items=None):
        self.active = list(active)
        self.last = last
        self.items = items or {}

    def list_active_for_session(self, sid):
        return [record for record in self.active if record.sid == sid]

    def last_for_session(self, sid):
        return self.last if self.last is not None and self.last.sid == sid else None

    def list_items_for_tasks(self, task_ids):
        return {str(task_id): list(self.items.get(str(task_id)) or []) for task_id in task_ids}


def _task(**kwargs):
    fields = {
        "task_id": "t1",
        "kind": "generate_selfie_batch",
        "status": "running",
        "sid": "s1",
        "result": "",
        "error": "",
        "delivery_state": "",
    }
    fields.update(kwargs)
    return SimpleNamespace(**fields)


def _progress_hint(req):
    for prompt in req.user_prompt:
        if getattr(prompt, "name", "") == "aiimg_progress":
            return prompt.content
    return ""


def _progress_hint_in_system(req):
    for prompt in req.system_prompt:
        if getattr(prompt, "name", "") == "aiimg_progress":
            return prompt.content
    return ""


def test_progress_cues_cover_real_status_questions(plugin_module):
    """「好了吗 / 出了几张」要命中，普通出图原话不能命中，否则每轮都多一句话。"""
    for text in ("好了吗", "出了几张了", "还要多久", "进度怎么样", "图呢"):
        assert plugin_module.tool_exposure.wants_task_progress(text), text
    for text in ("画一只橘猫，蓝色背景", "来十张自拍", "用安卓画一只猫", "把上一张改成冬天"):
        assert not plugin_module.tool_exposure.wants_task_progress(text), text


async def test_progress_question_reports_running_batch_counts(plugin_module, tmp_path):
    """问进度时给的是子项真实计数，并明确说别去翻框架的后台任务和文件目录。"""
    plugin = _plugin(plugin_module, tmp_path)
    items = [{"index": index, "state": "done"} for index in range(3)]
    items.append({"index": 3, "state": "running"})
    plugin._store = _ProgressStore(
        active=[_task(task_id="0e581648d54349b8")],
        items={"0e581648d54349b8": items},
    )
    req = _request([])
    await plugin._inject_task_progress(_message_event(plugin_module, text="好了吗"), req)
    hint = _progress_hint(req)
    assert "本会话还有 1 个任务在跑" in hint
    assert "自拍批量 0e581648d543" in hint and "已出 3/4" in hint
    assert "manage_background_exec" in hint and "list_files" in hint
    # 进度每轮都变，放进 system 会让前缀缓存从 system 之后整段失效。
    assert _progress_hint_in_system(req) == ""


async def test_progress_question_falls_back_to_the_last_task(plugin_module, tmp_path):
    """没有在途任务时回最近一条结果，避免模型猜「应该已经出图了，你翻翻消息」。"""
    plugin = _plugin(plugin_module, tmp_path)
    last = _task(
        task_id="abc123def456",
        kind="generate_image_batch",
        status="partial",
        result=json.dumps({"media": ["a.png", "b.png"], "partial_errors": ["2: 超时"]}),
        delivery_state="sent",
    )
    plugin._store = _ProgressStore(last=last)
    req = _request([])
    await plugin._inject_task_progress(_message_event(plugin_module, text="好了吗"), req)
    hint = _progress_hint(req)
    assert "本会话最近一条任务" in hint and "部分完成" in hint
    assert "出了 2 张" in hint and "1 张失败" in hint
    assert "已经发到这个会话" in hint
    assert "翻消息" in hint


async def test_progress_hint_stays_out_of_unrelated_turns(plugin_module, tmp_path):
    """普通出图轮、别的会话的任务、完成通知轮都不注入进度。"""
    plugin = _plugin(plugin_module, tmp_path)
    plugin._store = _ProgressStore(active=[_task()])
    req = _request([])
    await plugin._inject_task_progress(_message_event(plugin_module, text="画一只橘猫，蓝色背景"), req)
    assert _progress_hint(req) == ""

    plugin._store = _ProgressStore(active=[_task(sid="s2")])
    req = _request([])
    await plugin._inject_task_progress(_message_event(plugin_module, text="好了吗"), req)
    assert _progress_hint(req) == ""

    plugin._store = _ProgressStore(active=[_task()])
    event = _message_event(plugin_module, text="好了吗")
    event.messages[-1].extra = {"_aiimg_task": "t1", "_aiimg_facts": {"task_id": "t1", "status": "succeeded"}}
    req = _request([])
    await plugin._inject_task_progress(event, req)
    assert _progress_hint(req) == ""
async def test_tool_results_tell_the_model_to_speak_in_its_own_words(plugin_module, tmp_path):
    """Accepted replies use the exact prompt; denied and query replies keep their guidance."""
    plugin = _plugin(plugin_module, tmp_path)
    expected = (
        "任务已受理，无需重复提交，也不要再次调用生成工具。"
        "请根据当前人设和用户的请求，自然地回应一句。"
        "不要提及任务、排队、提交、生成进度等后台信息，不要复述工具返回内容。"
        "只输出一个 <msg>。如果此前已经回应过，则无需再次回复。"
    )
    for kind in ("generate_image", "edit_image", "generate_video"):
        accepted = json.loads(
            plugin._ack_text(_task(kind=kind, status="queued", size="1024x1024"), "已加入生图队列", None)
        )
        assert accepted["status"] == "accepted"
        assert accepted["next_step"] == expected
    denied = json.loads(plugin._denied("generate_image", "白名单"))
    assert denied["status"] == "denied" and "用你自己的话" in denied["next_step"]
    queried = json.loads(
        plugin._query_ok("list_image_models", {"items": []}, next_step="把 items 里的 name 填进 model。")
    )
    assert queried["ok"] is True and "用你自己的话" in queried["next_step"]


async def test_builtin_same_name_tools_are_replaced_by_our_own(plugin_module, tmp_path):
    """宿主内置插件每轮塞同名 generate_image，本插件要换回自己的实现而不是留下空位。"""
    plugin = _plugin(plugin_module, tmp_path)
    ours = _registered_tools(plugin, plugin_module)

    def foreign_call(**_kwargs):
        raise AssertionError("不该调用别的插件的同名实现")

    foreign = [
        _Tool("generate_image", "Generate an image and return its local path.",
              {"type": "object", "properties": {}}, foreign_call),
        _Tool("generate_selfie", "Generate a selfie of the character.",
              {"type": "object", "properties": {}}, foreign_call),
    ]
    copies = [_Tool(tool.name, tool.description, tool.parameters, tool._func) for tool in ours]
    tool_set = _ToolSet(copies)
    # 宿主内置插件在 SYS_HIGH 阶段用同名工具覆盖，ToolSet.add 会先摘掉同名旧项。
    tool_set.add(*foreign)
    assert next(tool for tool in tool_set.tools if tool.name == "generate_image")._func is foreign_call
    req = SimpleNamespace(tool_set=tool_set, system_prompt=[], user_prompt=[])
    plugin.ctx.tool_mgr = SimpleNamespace(tool_set=SimpleNamespace(tools=ours))
    # 可用性另有用例覆盖；这里固定为可用，专测同名覆盖后的取回。
    plugin._tool_available = lambda name, event: name in ("generate_image", "edit_image")

    await plugin._prepare_chat_tools(_message_event(plugin_module, text="画一只橘猫，蓝色背景"), req)

    schemas = _schemas(req)
    assert set(schemas) == {"generate_image", "edit_image"}
    entry = next(tool for tool in req.tool_set.tools if tool.name == "generate_image")
    assert entry._func.__self__ is plugin
    assert "Generate an image" not in schemas["generate_image"]["description"]
    assert "gif" in _properties(req, "generate_image")["output_format"]["enum"]