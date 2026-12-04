"""输入图片来自消息，不由插件自行下载。"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from test_plugin_lifecycle import (  # noqa: F401
    _Ctx, _config, _configured_provider_config, _message_event, _people_entries,
    _people_plugin as _base_people_plugin, _ref_file, _tool_event, plugin_module,
)
from test_image_store import PNG_1PX


def _people_plugin(plugin_module, data_dir, *, persona=None, **features):
    """视频用例补真实首尾帧连接，人物权限和非视频配置仍沿用原夹具。"""
    plugin = _base_people_plugin(plugin_module, data_dir, persona=persona, **features)
    if features.get("video_enabled") is True:
        config = _configured_provider_config(
            images=("p1",), videos=("p1",), source=plugin.plugin_cfg,
        )
        plugin.plugin_cfg.clear()
        plugin.plugin_cfg.update(config)
    return plugin


class _Gallery:
    def __init__(self, paths=None):
        self.paths = list(paths or [])

    def recent_images(self, sid):
        return list(self.paths)

    def latest_image_paths(self, sid="", limit=1):
        return list(self.paths)[: max(1, limit)]


class _Quoted:
    """Stand-in for a Reply element that carries the quoted message's chain."""

    def __init__(self, chain, message_id="m1"):
        self.message_id = str(message_id)
        self.chain = chain


def _plugin(plugin_module, tmp_path, recent=None):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), _config())
    plugin._gallery = _Gallery(recent)
    plugin._ready = True
    return plugin


def _image(plugin_module, path, *, to_path=None):
    element = plugin_module.Image(image=str(path))
    element.to_path = to_path or (lambda: _ready(path))
    return element


async def _ready(path):
    return str(path)


def _message(plugin_module, chain):
    return plugin_module.KiraIMMessage(chain=chain)


def _event(plugin_module, messages):
    event = plugin_module.KiraMessageBatchEvent(messages=messages)
    event.sid = "s1"
    return event


def test_current_message_image_is_used_when_image_is_blank(plugin_module, tmp_path):
    photo = tmp_path / "photo.png"
    photo.write_bytes(b"\x89PNG")
    plugin = _plugin(plugin_module, tmp_path)
    event = _event(plugin_module, [_message(plugin_module, [_image(plugin_module, photo)])])

    assert asyncio.run(plugin._resolve_input_image(event, "")) == photo


def test_quoted_message_image_is_used(plugin_module, tmp_path):
    photo = tmp_path / "quoted.png"
    photo.write_bytes(b"\x89PNG")
    plugin = _plugin(plugin_module, tmp_path)
    event = _event(
        plugin_module,
        [_message(plugin_module, [_Quoted([_image(plugin_module, photo)])])],
    )

    assert asyncio.run(plugin._resolve_input_image(event, "")) == photo


def test_url_arguments_reuse_the_attachment_and_never_fetch(plugin_module, tmp_path):
    photo = tmp_path / "photo.png"
    photo.write_bytes(b"\x89PNG")
    plugin = _plugin(plugin_module, tmp_path)
    event = _event(plugin_module, [_message(plugin_module, [_image(plugin_module, photo)])])

    resolved = asyncio.run(
        plugin._resolve_input_image(event, "https://multimedia.nt.qq.com/x.png")
    )

    assert resolved == photo


def test_url_without_an_attachment_resolves_to_nothing(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    event = _event(plugin_module, [])

    assert asyncio.run(plugin._resolve_input_image(event, "https://example.com/a.png")) is None


def test_latest_still_uses_the_gallery(plugin_module, tmp_path):
    photo = tmp_path / "stored.png"
    photo.write_bytes(b"\x89PNG")
    plugin = _plugin(plugin_module, tmp_path, recent=[str(photo)])
    event = _event(plugin_module, [])

    assert asyncio.run(plugin._resolve_input_image(event, "latest")) == photo
    # 参数为空时优先使用附件，再回退到图库。
    assert asyncio.run(plugin._resolve_input_image(event, "")) == photo


def test_broken_attachment_falls_back_to_the_gallery(plugin_module, tmp_path):
    stored = tmp_path / "stored.png"
    stored.write_bytes(b"\x89PNG")
    plugin = _plugin(plugin_module, tmp_path, recent=[str(stored)])

    async def boom():
        raise RuntimeError("download failed")

    element = _image(plugin_module, "https://example.com/x.png", to_path=boom)
    event = _event(plugin_module, [_message(plugin_module, [element])])

    assert asyncio.run(plugin._resolve_input_image(event, "")) == stored


def test_attached_paths_takes_every_picture_and_caps_them(plugin_module, tmp_path):
    paths = []
    for index in range(12):
        path = tmp_path / f"p{index}.png"
        path.write_bytes(b"\x89PNG")
        paths.append(path)
    plugin = _plugin(plugin_module, tmp_path)
    event = _event(
        plugin_module,
        [_message(plugin_module, [_image(plugin_module, path) for path in paths])],
    )

    resolved = asyncio.run(plugin._attached_paths(event))

    assert resolved == paths[:10]
    assert asyncio.run(plugin._attached_paths(event, limit=4)) == paths[:4]


def test_quoted_picture_comes_before_the_new_one(plugin_module, tmp_path):
    quoted = tmp_path / "quoted.png"
    fresh = tmp_path / "fresh.png"
    quoted.write_bytes(b"\x89PNG")
    fresh.write_bytes(b"\x89PNG")
    plugin = _plugin(plugin_module, tmp_path)
    event = _event(
        plugin_module,
        [
            _message(
                plugin_module,
                [
                    _Quoted([_image(plugin_module, quoted)]),
                    _image(plugin_module, fresh),
                ],
            )
        ],
    )

    resolved = asyncio.run(plugin._attached_paths(event))

    assert resolved == [quoted, fresh]


def test_media_hint_counts_the_attachments(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    plugin._features = lambda key, default=None: True if key == "edit_enabled" else default
    event = _event(
        plugin_module,
        [_message(plugin_module, [_image(plugin_module, "a.png")])],
    )

    hint = plugin._media_hint(event)

    assert "1 张可用图片" in hint
    assert "image 留空" in hint


def test_media_hint_warns_when_the_quote_has_no_media(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    plugin._features = lambda key, default=None: True if key == "edit_enabled" else default
    event = _event(plugin_module, [_message(plugin_module, [_Quoted(None)])])

    hint = plugin._media_hint(event)

    assert "没有提供其中的图片内容" in hint
    assert "重新发" in hint


def test_media_hint_stays_quiet_without_media_or_quotes(plugin_module, tmp_path):
    plugin = _plugin(plugin_module, tmp_path)
    plugin._features = lambda key, default=None: True if key == "edit_enabled" else default
    event = _event(plugin_module, [_message(plugin_module, [])])

    assert plugin._media_hint(event) == ""


class _Forward:
    def __init__(self, chains):
        self.chains = chains
        self.message_id = "forward-id"


class _History:
    def __init__(self, records=(), linked=None):
        self.records = list(records)
        self.linked = linked
        self.calls = []

    async def get_message(self, internal_message_id=None, *, session_id=None,
                          platform_message_id=None, self_id=None, direction=None):
        assert internal_message_id is None
        query = {"session_id": session_id, "platform_message_id": platform_message_id,
                 "self_id": self_id, "direction": direction}
        self.calls.append(query)
        return next((record for record in reversed(self.records) if all(
            value is None or str(getattr(record, key, "")) == str(value)
            for key, value in query.items()
        )), None)

    async def get_linked_memory(self, record):
        return self.linked


def _record(chain, *, sid="s1", self_id="bot-1", identity="m1", direction="incoming"):
    return SimpleNamespace(session_id=sid, self_id=self_id, platform_message_id=identity,
                           direction=direction, chain=chain)


def _reply_event(plugin_module, chain=None, *, self_id="bot-1", raw=None):
    message = _message(plugin_module, [_Quoted(chain)])
    message.self_id = self_id
    message.raw_message = raw
    return _event(plugin_module, [message])


def test_nested_replies_forwards_and_stickers_are_media_but_mentions_are_not(plugin_module, tmp_path):
    paths = [tmp_path / f"nested-{index}.png" for index in range(3)]
    for path in paths:
        path.write_bytes(path.name.encode())
    sticker = plugin_module.Sticker(file=str(paths[1]))
    sticker.to_path = lambda: _ready(paths[1])
    forward = _Forward([[_Quoted([_image(plugin_module, paths[0])])], [sticker]])
    # 畸形的循环转发消息不能导致无限递归。
    forward.chains.append([forward])
    mention = SimpleNamespace(pid="bot-1")
    event = _event(plugin_module, [_message(plugin_module, [forward, mention, _image(plugin_module, paths[2])])])
    plugin = _plugin(plugin_module, tmp_path)

    assert asyncio.run(plugin._attached_paths(event)) == paths


def test_id_only_reply_uses_exact_platform_id_session_and_bot(plugin_module, tmp_path):
    photo = tmp_path / "archived.png"
    photo.write_bytes(b"archived")
    plugin = _plugin(plugin_module, tmp_path)
    history = _History([_record([_image(plugin_module, photo)], identity="42")])
    plugin.ctx.message_history = history
    message = _message(plugin_module, [_Quoted(None, message_id=42)])
    message.self_id = "bot-1"
    event = _event(plugin_module, [message])

    assert asyncio.run(plugin._resolve_input_image(event, "")) == photo
    assert history.calls == [{"session_id": "s1", "platform_message_id": "42",
                              "self_id": "bot-1", "direction": None}]


def test_legacy_outgoing_reply_with_null_bot_has_only_the_scoped_fallback(plugin_module, tmp_path):
    photo = tmp_path / "outgoing.png"
    photo.write_bytes(b"outgoing")
    plugin = _plugin(plugin_module, tmp_path)
    history = _History([_record([_image(plugin_module, photo)], self_id=None, direction="outgoing")])
    plugin.ctx.message_history = history

    assert asyncio.run(plugin._resolve_input_image(_reply_event(plugin_module), "")) == photo
    assert history.calls == [
        {"session_id": "s1", "platform_message_id": "m1", "self_id": "bot-1", "direction": None},
        {"session_id": "s1", "platform_message_id": "m1", "self_id": None, "direction": "outgoing"},
    ]


@pytest.mark.parametrize("overrides", [
    {"sid": "s2"}, {"self_id": "bot-2"}, {"identity": "other-id"},
    {"self_id": None, "direction": "incoming"},
])
def test_history_mismatch_never_substitutes_a_gallery_image(plugin_module, tmp_path, overrides):
    photo = tmp_path / "foreign.png"
    photo.write_bytes(b"foreign")
    stored = tmp_path / "latest.png"
    stored.write_bytes(b"latest")
    plugin = _plugin(plugin_module, tmp_path, recent=[str(stored)])
    plugin.ctx.message_history = _History([_record([_image(plugin_module, photo)], **overrides)])

    assert asyncio.run(plugin._resolve_input_image(_reply_event(plugin_module), "")) is None


def test_history_results_are_validated_even_if_a_service_ignores_filters(plugin_module, tmp_path):
    photo = tmp_path / "unfiltered.png"
    photo.write_bytes(b"unfiltered")
    plugin = _plugin(plugin_module, tmp_path)
    record = _record([_image(plugin_module, photo)], sid="foreign-session")

    async def unfiltered(**kwargs):
        return record

    plugin.ctx.message_history = SimpleNamespace(get_message=unfiltered)
    assert asyncio.run(plugin._resolve_input_image(_reply_event(plugin_module), "")) is None


@pytest.mark.parametrize("missing", ["sid", "self_id"])
def test_history_lookup_requires_both_session_and_bot_identity(plugin_module, tmp_path, missing):
    plugin = _plugin(plugin_module, tmp_path)
    history = _History()
    plugin.ctx.message_history = history
    event = _reply_event(plugin_module)
    if missing == "sid":
        event.sid = ""
    else:
        event.messages[-1].self_id = ""

    assert asyncio.run(plugin._resolve_input_image(event, "")) is None
    assert history.calls == []


def test_raw_onebot_reply_id_survives_a_failed_upstream_quote_fetch(plugin_module, tmp_path):
    photo = tmp_path / "raw-quote.png"
    photo.write_bytes(b"raw")
    plugin = _plugin(plugin_module, tmp_path)
    history = _History([_record([_image(plugin_module, photo)], identity="raw-42")])
    plugin.ctx.message_history = history
    message = _message(plugin_module, [plugin_module.Text("继续画")])
    message.self_id = "bot-1"
    message.raw_message = {"message": [{"type": "reply", "data": {"id": "raw-42"}}]}
    event = _event(plugin_module, [message])

    assert asyncio.run(plugin._resolve_input_image(event, "")) == photo
    assert history.calls[0]["platform_message_id"] == "raw-42"


def test_explicit_quote_does_not_use_a_fresh_attachment_or_the_latest_gallery(plugin_module, tmp_path):
    photo = tmp_path / "fresh.png"
    photo.write_bytes(b"fresh")
    plugin = _plugin(plugin_module, tmp_path, recent=[str(photo)])
    event = _reply_event(plugin_module)
    event.messages[-1].chain.append(_image(plugin_module, photo))
    plugin.ctx.message_history = _History()

    assert asyncio.run(plugin._resolve_input_image(event, "quoted")) is None
    assert asyncio.run(plugin._resolve_input_image(event, "latest")) == photo


def test_missing_exact_reply_is_not_replaced_by_an_older_batch_reply(plugin_module, tmp_path):
    older = tmp_path / "older.png"
    older.write_bytes(b"older")
    plugin = _plugin(plugin_module, tmp_path, recent=[str(older)])
    old_message = _message(plugin_module, [_Quoted([_image(plugin_module, older)], message_id="old")])
    new_message = _message(plugin_module, [_Quoted(None, message_id="new")])
    new_message.self_id = "bot-1"
    event = _event(plugin_module, [old_message, new_message])
    plugin.ctx.message_history = _History()

    assert asyncio.run(plugin._resolve_input_image(event, "")) is None
    assert all(call["platform_message_id"] == "new" for call in plugin.ctx.message_history.calls)


def test_materialization_and_cached_description_are_reused_for_reference_planning(plugin_module, tmp_path, monkeypatch):
    quoted = tmp_path / "quoted-cache.png"
    fresh = tmp_path / "fresh-cache.png"
    quoted.write_bytes(b"quote")
    fresh.write_bytes(b"fresh")
    plugin = _plugin(plugin_module, tmp_path)
    counts = {quoted: 0, fresh: 0, "description": 0}

    def element(path):
        async def materialize():
            counts[path] += 1
            return str(path)
        return _image(plugin_module, path, to_path=materialize)

    async def hash_image(self):
        return self.kw["image"]

    async def description(digest):
        counts["description"] += 1
        return "已有图片描述：" + digest.split("/")[-1]

    async def no_persona():
        return None

    monkeypatch.setattr(plugin_module.Image, "hash_image", hash_image, raising=False)
    plugin.ctx.image_desc_cache = SimpleNamespace(get=description)
    plugin._persona_reference = no_persona
    event = _event(plugin_module, [_message(plugin_module, [_Quoted([element(quoted)]), element(fresh)])])
    captured = {}
    original = plugin_module.refbridge.plan_references

    def plan(pairs, **kwargs):
        captured.update(kwargs)
        return original(pairs, **kwargs)

    monkeypatch.setattr(plugin_module.refbridge, "plan_references", plan)

    async def run():
        assert await plugin._first_attached_image(event) == quoted
        assert await plugin._attached_paths(event) == [quoted, fresh]
        kept, _notes = await plugin._plan_references(event, [(quoted, "base"), (fresh, "style")])
        assert kept == [(quoted, "base"), (fresh, "style")]

    asyncio.run(run())
    assert counts == {quoted: 1, fresh: 1, "description": 2}
    assert captured["quoted"] == [quoted]
    assert captured["attachments"] == [fresh]


def test_linked_history_description_is_reference_data_and_saved_without_paths(plugin_module, tmp_path):
    photo = tmp_path / "described.png"
    photo.write_bytes(b"described")
    image = _image(plugin_module, photo)
    image.caption = "橘猫坐在窗边"
    record = _record([plugin_module.Text("原来的构图"), image])
    plugin = _plugin(plugin_module, tmp_path)
    plugin.ctx.message_history = _History([record], linked={"content": [
        {"type": "text", "text": "历史识图描述：背景有蓝色窗帘"},
    ]})
    event = _reply_event(plugin_module)
    req = SimpleNamespace(user_prompt=[])

    asyncio.run(plugin._inject_media_hint(event, req))
    hint = req.user_prompt[0].content
    assert "不是本次要求" in hint
    assert "橘猫坐在窗边" in hint
    assert "蓝色窗帘" in hint
    assert str(tmp_path) not in hint
    extra = plugin._task_extra(event)
    assert extra["reference_context"]["images"][0]["description"] == "橘猫坐在窗边"
    extra["reference_context"]["images"][0]["description"] = "changed"
    assert event._aiimg_reference_context["descriptions"][0]["description"] == "橘猫坐在窗边"


def test_working_platform_quote_does_not_materialise_its_archived_copy(plugin_module, tmp_path):
    supplied = tmp_path / "platform.png"
    archived = tmp_path / "archived.png"
    supplied.write_bytes(b"same-content")
    archived.write_bytes(b"same-content")
    calls = {"platform": 0, "archive": 0}

    async def platform_path():
        calls["platform"] += 1
        return str(supplied)

    async def archived_path():
        calls["archive"] += 1
        return str(archived)

    plugin = _plugin(plugin_module, tmp_path)
    platform_image = _image(plugin_module, supplied, to_path=platform_path)
    archive_image = _image(plugin_module, archived, to_path=archived_path)
    plugin.ctx.message_history = _History([_record([archive_image])])
    event = _reply_event(plugin_module, [platform_image])

    async def scenario():
        cached = await plugin._reference_elements(event)
        assert len(cached["elements"]) == 1
        assert calls == {"platform": 0, "archive": 0}
        assert await plugin._attached_paths(event) == [supplied]
        assert await plugin._attached_paths(event) == [supplied]
        assert len(cached["resolved_sources"]) == 1
        assert "1 张" in plugin._media_hint(event)

    asyncio.run(scenario())
    assert calls == {"platform": 1, "archive": 0}


def test_failed_platform_quote_recovers_history_without_duplicating_valid_quotes(plugin_module, tmp_path):
    supplied = tmp_path / "valid-platform.png"
    archived_copy = tmp_path / "copy-in-history.png"
    restored = tmp_path / "restored.png"
    fresh = tmp_path / "fresh.png"
    supplied.write_bytes(b"first-image")
    archived_copy.write_bytes(b"first-image")
    restored.write_bytes(b"second-image")
    fresh.write_bytes(b"first-image")
    failures = []

    async def expired_path():
        failures.append(True)
        raise OSError("platform media expired")

    plugin = _plugin(plugin_module, tmp_path)
    plugin.ctx.message_history = _History([_record([
        _image(plugin_module, archived_copy), _image(plugin_module, restored),
    ])])
    event = _reply_event(plugin_module, [
        _image(plugin_module, supplied),
        _image(plugin_module, tmp_path / "expired.png", to_path=expired_path),
    ])
    event.messages[-1].chain.append(_image(plugin_module, fresh))

    async def scenario():
        expected = [supplied, restored, fresh]
        assert await plugin._attached_paths(event) == expected
        assert await plugin._attached_paths(event) == expected
        assert [source for _path, source in await plugin._attached_sources(event)] == [
            plugin_module.refbridge.SOURCE_QUOTED,
            plugin_module.refbridge.SOURCE_QUOTED,
            plugin_module.refbridge.SOURCE_MESSAGE,
        ]
        assert len(event._aiimg_reference_context["resolved_sources"]) == 3

    asyncio.run(scenario())
    assert failures == [True]


def test_each_reply_recovers_only_its_own_failed_media(plugin_module, tmp_path):
    first = tmp_path / "first-quote.png"
    unused = tmp_path / "unused-history.png"
    second = tmp_path / "second-quote.png"
    for path in (first, unused, second):
        path.write_bytes(path.name.encode())
    plugin = _plugin(plugin_module, tmp_path)
    archive_calls = []

    async def unused_path():
        archive_calls.append(True)
        return str(unused)

    plugin.ctx.message_history = _History([
        _record([_image(plugin_module, unused, to_path=unused_path)], identity="first"),
        _record([_image(plugin_module, second)], identity="second"),
    ])
    message = _message(plugin_module, [
        _Quoted([_image(plugin_module, first)], message_id="first"),
        _Quoted(None, message_id="second"),
    ])
    message.self_id = "bot-1"
    event = _event(plugin_module, [message])

    assert asyncio.run(plugin._attached_paths(event)) == [first, second]
    assert archive_calls == []
    assert [call["platform_message_id"] for call in plugin.ctx.message_history.calls] == ["first", "second"]


def test_equal_history_copies_are_not_counted_as_two_references(plugin_module, tmp_path):
    first = tmp_path / "stored-1.png"
    second = tmp_path / "stored-2.png"
    first.write_bytes(b"one-historical-image")
    second.write_bytes(b"one-historical-image")
    plugin = _plugin(plugin_module, tmp_path)
    plugin.ctx.message_history = _History([_record([
        _image(plugin_module, first), _image(plugin_module, second),
    ])])
    event = _reply_event(plugin_module)

    assert asyncio.run(plugin._attached_paths(event)) == [first]
    assert len(event._aiimg_reference_context["resolved_sources"]) == 1


def test_gallery_description_lookup_is_scoped_before_choosing_a_record(plugin_module, tmp_path):
    photo = tmp_path / "described-local.png"
    photo.write_bytes(b"described-local")
    plugin = _plugin(plugin_module, tmp_path)
    calls = []

    def find_by_digest(digest, *, sid=""):
        calls.append((digest, sid))
        return {"sid": sid, "prompt": "本会话的构图"}

    plugin._gallery.find_by_digest = find_by_digest
    event = _event(plugin_module, [])
    result = asyncio.run(plugin._reference_description(event, photo, _image(plugin_module, photo)))

    assert result == ("本会话的构图", "gallery_prompt")
    assert calls == [(plugin_module.refbridge.digest_of(photo), "s1")]



def test_unknown_local_path_is_not_read_or_hashed(plugin_module, tmp_path, monkeypatch):
    photo = _ref_file(tmp_path / "unknown.png")
    plugin = _plugin(plugin_module, tmp_path)
    event = _event(plugin_module, [])

    def unexpected_hash(path, **kwargs):
        raise AssertionError("An unknown local path must not be read for hashing")

    monkeypatch.setattr(plugin_module.refbridge, "digest_of", unexpected_hash)
    assert asyncio.run(plugin._resolve_input_image(event, str(photo))) is None


@pytest.mark.parametrize("owner,allowed,expected", [
    ("qq:u1", [], True), ("qq:other", ["qq:u1"], True),
    ("qq:u1", ["qq:other"], False), ("", [], False),
    ("", ["qq:u1"], True), ("qq:other", [], False),
])
async def test_raw_library_paths_still_require_the_persons_own_permission(
    plugin_module, tmp_path, owner, allowed, expected,
):
    data_dir = tmp_path / "data"
    _people_entries(data_dir, ("小红", "refs/hong.png", owner, allowed))
    photo = data_dir / "refs" / "hong.png"
    plugin = _people_plugin(plugin_module, data_dir)
    plugin.plugin_cfg["section_access"]["whitelist"] = ["u1"]
    await plugin.initialize()
    try:
        event = _message_event(plugin_module, photo)
        assert plugin._can_use(plugin._user_id(event), "qq", "some-group") is True
        if expected:
            assert await plugin._resolve_input_image(event, str(photo)) == photo.resolve()
        else:
            with pytest.raises(ValueError, match="没有使用人物「小红」的权限"):
                await plugin._resolve_input_image(event, str(photo))
    finally:
        await plugin.terminate()


async def test_unbound_library_path_cannot_be_used_as_a_message_reference(plugin_module, tmp_path):
    data_dir = tmp_path / "data"
    photo = _ref_file(data_dir / "refs" / "unbound.png")
    plugin = _people_plugin(plugin_module, data_dir)
    await plugin.initialize()
    try:
        with pytest.raises(ValueError, match="尚未命名和绑定人物"):
            await plugin._resolve_input_image(_message_event(plugin_module, photo), str(photo))
    finally:
        await plugin.terminate()


async def test_raw_gallery_paths_remain_scoped_after_restart(plugin_module, tmp_path):
    data_dir = tmp_path / "data"
    plugin = _people_plugin(plugin_module, data_dir)
    await plugin.initialize()
    try:
        own = await plugin._gallery.save_image(
            PNG_1PX, provider_id="p1", model="m1", size="1x1", sid="s1", task_id="own",
        )
        other = await plugin._gallery.save_image(
            PNG_1PX, provider_id="p1", model="m1", size="1x1", sid="s2", task_id="other",
        )
        unknown = _ref_file(plugin._gallery.gallery_dir / "unregistered.png")
    finally:
        await plugin.terminate()
    restored = _people_plugin(plugin_module, data_dir)
    await restored.initialize()
    try:
        event = _tool_event()
        assert restored._gallery.recent_images("s1") == []
        assert await restored._resolve_input_image(event, str(own)) == own.resolve()
        assert await restored._resolve_input_image(event, str(other)) is None
        assert await restored._resolve_input_image(event, str(unknown)) is None
    finally:
        await restored.terminate()


async def test_completed_task_output_proves_a_recovered_images_scope_after_restart(plugin_module, tmp_path):
    data_dir = tmp_path / "data"
    own = _ref_file(data_dir / "recovered" / "own.png")
    other = _ref_file(data_dir / "recovered" / "other.png")
    unknown = _ref_file(data_dir / "recovered" / "unknown.png")
    plugin = _people_plugin(plugin_module, data_dir)
    await plugin.initialize()
    try:
        for sid, path in [("s1", own), ("s2", other)]:
            record = plugin._store.create(kind="generate_image", sid=sid, user_id="qq:u1")
            plugin._store.set_result(record.task_id, json.dumps({"media": [str(path.resolve())]}))
    finally:
        await plugin.terminate()
    restored = _people_plugin(plugin_module, data_dir)
    await restored.initialize()
    try:
        event = _tool_event()
        assert await restored._resolve_input_image(event, str(own)) == own.resolve()
        kept, notes = await restored._plan_references(event, [(own, "base")], required_paths=[own])
        assert kept == [(own, "base")]
        assert notes == []
        assert await restored._resolve_input_image(event, str(other)) is None
        assert await restored._resolve_input_image(event, str(unknown)) is None
    finally:
        await restored.terminate()


async def test_gallery_dedupe_is_session_scoped_and_keeps_completed_outputs(plugin_module, tmp_path):
    data_dir = tmp_path / "data"
    plugin = _people_plugin(plugin_module, data_dir)
    await plugin.initialize()
    try:
        original = await plugin._gallery.save_image(
            PNG_1PX, provider_id="p1", model="m1", size="1x1", sid="s2", task_id="original", dedupe=True,
        )
        reused = await plugin._gallery.save_image(
            PNG_1PX, provider_id="p1", model="m1", size="1x1", sid="s1", task_id="reused", dedupe=True,
        )
        # 同字节只在同一 SID 内复用；不能把另一会话的图库所有权迁过来。
        assert reused != original
        assert reused.read_bytes() == original.read_bytes() == PNG_1PX
        own = plugin._gallery.find_by_path(reused, sid="s1")
        other = plugin._gallery.find_by_path(original, sid="s2")
        assert own is not None and own["task_id"] == "reused"
        assert other is not None and other["task_id"] == "original"
        assert plugin._gallery.find_by_path(reused, sid="s2") is None
        assert plugin._gallery.find_by_path(original, sid="s1") is None
        same_session = await plugin._gallery.save_image(
            PNG_1PX, provider_id="p1", model="m1", size="1x1", sid="s1", task_id="repeat", dedupe=True,
        )
        assert same_session == reused
        assert plugin._gallery.find_by_path(reused, sid="s1")["task_id"] == "reused"
        record = plugin._store.create(kind="generate_image", sid="s1", user_id="qq:u1")
        plugin._store.set_result(record.task_id, json.dumps({"media": [str(reused.resolve())]}))
    finally:
        await plugin.terminate()
    restored = _people_plugin(plugin_module, data_dir)
    await restored.initialize()
    try:
        event = _tool_event()
        assert restored._gallery.recent_images("s1") == []
        assert await restored._resolve_input_image(event, str(reused)) == reused.resolve()
        assert await restored._resolve_input_image(event, str(original)) is None
        event.sid = "s2"
        assert await restored._resolve_input_image(event, str(original)) == original.resolve()
        assert await restored._resolve_input_image(event, str(reused)) is None
        event.sid = "s3"
        assert await restored._resolve_input_image(event, str(reused)) is None
    finally:
        await restored.terminate()


def test_source_lookup_failure_refuses_the_path_instead_of_skipping_permissions(plugin_module, tmp_path):
    photo = _ref_file(tmp_path / "photo.png")
    plugin = _plugin(plugin_module, tmp_path)

    def broken_lookup(path, *, sid=""):
        raise RuntimeError("gallery lookup unavailable")

    plugin._gallery.find_by_path = broken_lookup
    with pytest.raises(ValueError, match="无法确认输入图片所属的会话"):
        asyncio.run(plugin._resolve_input_image(_event(plugin_module, []), str(photo)))


@pytest.mark.parametrize("entry", ["edit", "batch", "video_first", "video_last"])
async def test_image_entry_points_refuse_an_unauthorized_library_path_without_creating_a_task(
    plugin_module, tmp_path, entry,
):
    data_dir = tmp_path / "data"
    _people_entries(data_dir, ("小红", "refs/hong.png", "qq:other", []))
    photo = data_dir / "refs" / "hong.png"
    plugin = _people_plugin(plugin_module, data_dir, video_enabled=True)
    plugin.plugin_cfg["section_access"]["whitelist"] = ["u1"]
    await plugin.initialize()
    captured = []

    async def fake_submit(record, runner, **kwargs):
        captured.append(record)
        return record.task_id

    plugin._submit = fake_submit
    try:
        event = _tool_event()
        if entry == "edit":
            ack = await plugin.edit_image(event, prompt="换背景", image=str(photo))
        elif entry == "batch":
            ack = await plugin.generate_image(event, prompt="换背景", image=str(photo))
        elif entry == "video_first":
            ack = await plugin.generate_video(event, prompt="海边日落", image=str(photo))
        else:
            ack = await plugin.generate_video(event, prompt="海边日落", mode="text", last_frame=str(photo))
        records = plugin._store.list_recent()
    finally:
        await plugin.terminate()
    payload = json.loads(ack)
    assert payload["status"] == "denied", ack
    assert "没有使用人物「小红」的权限" in payload["reason"]
    assert captured == []
    assert records == []


async def test_video_with_an_explicit_unknown_image_never_falls_back_to_text(plugin_module, tmp_path):
    data_dir = tmp_path / "data"
    photo = _ref_file(data_dir / "unknown.png")
    plugin = _people_plugin(plugin_module, data_dir, video_enabled=True)
    await plugin.initialize()
    try:
        ack = await plugin.generate_video(_tool_event(), prompt="海边日落", image=str(photo), mode="text")
        records = plugin._store.list_recent()
    finally:
        await plugin.terminate()
    payload = json.loads(ack)
    assert payload["status"] == "denied", ack
    assert "本次不会退回纯文生视频" in payload["reason"]
    assert records == []


@pytest.mark.parametrize("owner,allowed,expected", [
    ("qq:u1", [], "accepted"),
    ("qq:other", ["qq:u1"], "accepted"),
    ("qq:other", [], "denied"),
    ("qq:other", ["qq:other"], "denied"),
])
@pytest.mark.parametrize("entry", ["first", "last", "attached", "quoted"])
async def test_video_keyframes_follow_per_person_authorization(
    plugin_module, tmp_path, owner, allowed, expected, entry,
):
    data_dir = tmp_path / "data"
    _people_entries(data_dir, ("小红", "refs/hong.png", owner, allowed))
    photo = data_dir / "refs" / "hong.png"
    plugin = _people_plugin(plugin_module, data_dir, video_enabled=True)
    await plugin.initialize()
    captured = []

    async def fake_submit(record, runner, **kwargs):
        captured.append(record)
        return record.task_id

    plugin._submit = fake_submit
    try:
        event = _tool_event()
        kwargs = {"image": str(photo)}
        if entry == "last":
            kwargs = {"mode": "text", "last_frame": str(photo)}
        elif entry == "attached":
            event = _message_event(plugin_module, photo)
            kwargs = {}
        elif entry == "quoted":
            event = _message_event(plugin_module)
            event.messages[-1].chain = plugin_module.MessageChain([
                _Quoted([_image(plugin_module, photo)]),
            ])
            kwargs = {"image": "reply"}
        ack = await plugin.generate_video(event, prompt="海边日落", **kwargs)
        records = plugin._store.list_recent()
    finally:
        await plugin.terminate()
    assert json.loads(ack)["status"] == expected, ack
    if expected == "accepted":
        assert len(captured) == 1
    else:
        assert captured == []
        assert records == []


@pytest.mark.parametrize("frame", ["first", "last"])
@pytest.mark.parametrize("source", ["message", "quoted"])
async def test_video_keeps_a_temporary_message_copy_without_reading_the_library(
    plugin_module, tmp_path, frame, source,
):
    data_dir = tmp_path / "data"
    _people_entries(data_dir, ("小红", "refs/hong.png", "qq:other", []))
    library_photo = data_dir / "refs" / "hong.png"
    photo = _ref_file(data_dir / "message.png")
    photo.write_bytes(library_photo.read_bytes())
    plugin = _people_plugin(plugin_module, data_dir, video_enabled=True)
    await plugin.initialize()
    captured = []

    async def fake_submit(record, runner, **kwargs):
        captured.append(record)
        return record.task_id

    plugin._submit = fake_submit
    try:
        event = _message_event(plugin_module, photo)
        selector = str(photo)
        if source == "quoted":
            event = _message_event(plugin_module)
            event.messages[-1].chain = plugin_module.MessageChain([
                _Quoted([_image(plugin_module, photo)]),
            ])
            selector = "reply"
        kwargs = {"image": selector} if frame == "first" else {"mode": "text", "last_frame": selector}
        ack = await plugin.generate_video(event, prompt="海边日落", **kwargs)
    finally:
        await plugin.terminate()
    assert json.loads(ack)["status"] == "accepted", ack
    assert len(captured) == 1
    key = "input_image" if frame == "first" else "last_frame"
    assert captured[0].extra[key] == str(photo.resolve())


@pytest.mark.parametrize("frame", ["first", "last"])
@pytest.mark.parametrize("source", ["persona", "gallery"])
async def test_video_keeps_the_existing_persona_and_scoped_result_sources(
    plugin_module, tmp_path, frame, source,
):
    data_dir = tmp_path / "data"
    persona = _ref_file(data_dir / "persona.png")
    plugin = _people_plugin(plugin_module, data_dir, persona=persona, video_enabled=True)
    await plugin.initialize()
    captured = []

    async def fake_submit(record, runner, **kwargs):
        captured.append(record)
        return record.task_id

    plugin._submit = fake_submit
    try:
        photo = persona
        if source == "gallery":
            photo = await plugin._gallery.save_image(
                PNG_1PX, provider_id="p1", model="m1", size="1x1", sid="s1", task_id="result",
            )
        kwargs = {"image": str(photo)} if frame == "first" else {"mode": "text", "last_frame": str(photo)}
        ack = await plugin.generate_video(_tool_event(), prompt="海边日落", **kwargs)
    finally:
        await plugin.terminate()
    assert json.loads(ack)["status"] == "accepted", ack
    assert len(captured) == 1
    key = "input_image" if frame == "first" else "last_frame"
    assert captured[0].extra[key] == str(photo.resolve())
