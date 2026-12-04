"""Q16 实际生成链的持久批次关联专项。

沿用合法的别名包夹具，真实 Main、ImageStore 与 TaskStore 始终参与。
只注入合成 backend、下载、发送和参考规划端口，不访问宿主或业务网络。
媒体均在用例私有目录生成；opaque 视频只测登记所有权，不声称解码验证。
"""
from __future__ import annotations

import asyncio
import copy
import io
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest
import pytest_asyncio
from PIL import Image

from core.delivery import DeliveryResult
from test_plugin_lifecycle import _config, _ready_plugin, plugin_module  # noqa: F401


@pytest.fixture(autouse=True)
def no_business_http(monkeypatch):
    """护栏失败不能被 Main 捕获后伪装成一条正常的失败结果。"""
    attempts = []

    async def refused(*args, **kwargs):
        attempts.append("business-http")
        raise AssertionError("Q16 生成关联专项禁止业务 HTTP")

    monkeypatch.setattr(aiohttp.ClientSession, "_request", refused)
    yield
    assert not attempts, "网络护栏即使被捕获也必须判专项失败"


def _png(color: int) -> bytes:
    """生成本用例自己的有效 PNG，不读取历史媒体。"""
    stream = io.BytesIO()
    with Image.new("RGB", (4, 3), (color, 37, 91)) as image:
        image.save(stream, format="PNG")
    return stream.getvalue()


def _candidate(color: int):
    return SimpleNamespace(data=_png(color), model="合成模型", size="4x3")


@pytest_asyncio.fixture
async def gallery_runtime(plugin_module, tmp_path, monkeypatch):
    config = _config()
    config_before = copy.deepcopy(config)
    runtime_config = copy.deepcopy(config)
    normalized = plugin_module.settings_mod.normalize(copy.deepcopy(runtime_config))
    plugin, data_dir = await _ready_plugin(plugin_module, tmp_path, config=runtime_config)
    assert runtime_config == normalized, "初始化仅允许真实 normalize 的合法补全"
    assert plugin.plugin_cfg == normalized, "初始化运行配置必须与真实 normalize 一致"
    runtime_config_before = copy.deepcopy(runtime_config)
    runtime_before = copy.deepcopy(plugin.plugin_cfg)
    assert type(plugin._gallery) is plugin_module.ImageStore
    assert type(plugin._store) is plugin_module.TaskStore
    signed_url = "https://q16-synthetic.invalid/output.mp4?signature=memory-only"
    video = SimpleNamespace(url=signed_url, model="合成视频模型", size="4x3", duration=1)
    backend = SimpleNamespace(
        settings=SimpleNamespace(template_key="q16_synthetic"),
        supports_edit=True,
        generate=AsyncMock(return_value=[_candidate(11)]),
        edit=AsyncMock(return_value=[_candidate(11)]),
        generate_video=AsyncMock(return_value=video),
        recover_video=AsyncMock(return_value=video),
    )
    settings = SimpleNamespace(
        default_size="1024x1024", max_concurrent=0, template_key="q16_synthetic",
    )
    monkeypatch.setattr(plugin._registry, "get_backend", lambda provider: backend)
    monkeypatch.setattr(plugin._registry, "get_video_backend", lambda provider: backend)
    monkeypatch.setattr(plugin._registry, "get_settings", lambda provider: settings)
    monkeypatch.setattr(plugin, "_remember_media", Mock(return_value=[]))
    downloaded = []

    async def download(url, provider):
        path = plugin._gallery.gallery_dir / f"q16-owned-{len(downloaded)}.mp4"
        path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"q16-owned-opaque" * 20)
        downloaded.append(path)
        return path

    download_port = AsyncMock(side_effect=download)
    send_port = AsyncMock(return_value=DeliveryResult(True, 1, sent=1, total=1))
    monkeypatch.setattr(plugin, "_download_video", download_port)
    monkeypatch.setattr(plugin, "_send_media", send_port)
    env = SimpleNamespace(
        plugin=plugin, module=plugin_module, backend=backend, data_dir=data_dir,
        download=download_port, send=send_port, downloaded=downloaded,
        signed_url=signed_url,
    )
    try:
        yield env
    finally:
        try:
            assert config == config_before, "专项不得修改外部合成配置"
            assert runtime_config == runtime_config_before, "专项过程不得改动配置输入对象"
            assert plugin.plugin_cfg == runtime_before, "专项过程不得修改运行配置"
        finally:
            await plugin.terminate()
        assert config == config_before, "关停后外部合成配置必须保持原样"
        assert runtime_config == runtime_config_before, "关停后配置输入对象必须保持原样"
        assert plugin.plugin_cfg == runtime_before, "关停后运行配置必须保持原样"


def _images(env) -> dict[str, dict]:
    rows = env.plugin._gallery._db.execute("SELECT * FROM images ORDER BY id").fetchall()
    return {str(row["id"]): dict(row) for row in rows}


def _links(env) -> dict[tuple[str, str], float]:
    rows = env.plugin._gallery._db.execute(
        "SELECT image_id, batch_id, linked_at FROM image_batch_links ORDER BY image_id, batch_id"
    ).fetchall()
    return {(str(row[0]), str(row[1])): float(row[2]) for row in rows}


def _task_ids(env) -> set[str]:
    return {str(row[0]) for row in env.plugin._store._db.execute("SELECT task_id FROM tasks")}


def _assert_batch_outputs(env, batch_id: str, paths) -> None:
    """关联表与真实返回路径同场核对，不以 selector 替身充数。"""
    expected = {str(Path(path).resolve()) for path in paths}
    rows = env.plugin._gallery._db.execute(
        "SELECT images.path FROM image_batch_links AS links "
        "JOIN images ON images.id = links.image_id WHERE links.batch_id = ?",
        (batch_id,),
    ).fetchall()
    actual = {str(Path(row[0]).resolve()) for row in rows}
    assert actual == expected
    assert len(rows) == len(expected), "重复候选只能形成幂等多关联"
    database = env.plugin._gallery._db.execute("PRAGMA database_list").fetchone()[2]
    assert database and Path(database).is_file()
    reopened = sqlite3.connect(database)
    try:
        persisted = reopened.execute(
            "SELECT images.path FROM image_batch_links AS links "
            "JOIN images ON images.id = links.image_id WHERE links.batch_id = ?",
            (batch_id,),
        ).fetchall()
    finally:
        reopened.close()
    assert {str(Path(row[0]).resolve()) for row in persisted} == expected
    assert len(persisted) == len(expected), "独立连接必须看到已提交且幂等的关联"


async def _record(env, kind: str, *, sid="q16:sid", extra=None, claimed=True, chain=None):
    fields = copy.deepcopy(extra or {})
    if kind in {"edit_image", "generate_selfie"}:
        reference = env.data_dir / "q16-owned-reference.png"
        reference.write_bytes(_png(201))
        fields.update(reference_images=[str(reference)], reference_roles=["subject"])
    record = env.plugin._store.create(
        kind=kind, sid=sid, user_id="q16-synthetic-user", prompt="合成任务",
        provider="synthetic", chain=chain or ["synthetic"], size="1024x1024", extra=fields,
    )
    if claimed:
        record = await env.plugin._store.claim_record(record.task_id, "q16-holder-a", 120)
        assert record is not None
    return record


async def _dispatch(env, record):
    method = {
        "generate_image": env.plugin._run_generate,
        "edit_image": env.plugin._run_edit_image,
        "generate_selfie": env.plugin._run_selfie,
        "generate_image_batch": env.plugin._run_batch,
        "generate_video": env.plugin._run_video,
    }[record.kind]
    return await method(record)


async def _old_image(env, *, sid: str, batch="historical-batch"):
    path = await env.plugin._gallery.save_image(
        _png(11), provider_id="旧连接", model="旧模型", size="旧尺寸", sid=sid,
        task_id="historical-task", prompt="旧提示词", batch_id=batch,
    )
    row = next(row for row in _images(env).values() if row["path"] == str(path))
    env.plugin._gallery._execute(
        "UPDATE images SET favorite = 1, created_at = ? WHERE id = ?",
        (946684800.0, row["id"]),
    )
    return path, row["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["generate_image", "edit_image", "generate_selfie"])
@pytest.mark.parametrize("sid", ["q16:sid", ""])
async def test_image_routes_link_each_distinct_output_to_own_task(gallery_runtime, kind, sid):
    env = gallery_runtime
    record = await _record(env, kind, sid=sid)
    results = [_candidate(11), _candidate(22), _candidate(11)]
    env.backend.generate.return_value = results
    env.backend.edit.return_value = results
    result = await _dispatch(env, record)
    assert len(result["media"]) == 3
    rows = _images(env)
    assert len(rows) == 2, "实际 Main 必须开启 dedupe=True"
    assert all(row["task_id"] == record.task_id and row["sid"] == sid for row in rows.values())
    assert {row["kind"] for row in rows.values()} == ({"selfie"} if kind == "generate_selfie" else {"image"})
    _assert_batch_outputs(env, record.task_id, result["media"])
    assert {batch for _image, batch in _links(env)} == {record.task_id}
    assert _task_ids(env) == {record.task_id}
    current = env.plugin._store.get(record.task_id)
    assert current.owner == record.owner and current.attempts == record.attempts
    assert current.status == "running"
    assert current.final_prompt
    (env.backend.generate if kind == "generate_image" else env.backend.edit).assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["generate_image", "edit_image", "generate_selfie"])
@pytest.mark.parametrize("sid", ["q16:sid", ""])
async def test_dedupe_adds_batch_without_changing_old_metadata(gallery_runtime, kind, sid):
    env = gallery_runtime
    old_path, old_id = await _old_image(env, sid=sid)
    await _old_image(env, sid="q16:other", batch="other-old-batch")
    before_images, before_links = _images(env), _links(env)
    record = await _record(env, kind, sid=sid)
    result = await _dispatch(env, record)
    assert result["media"] == [str(old_path)]
    assert _images(env) == before_images, "去重不得迁 SID 或覆盖旧字段、收藏、日期"
    after_links = _links(env)
    assert after_links.keys() == before_links.keys() | {(old_id, record.task_id)}
    assert all(after_links[key] == value for key, value in before_links.items())
    _assert_batch_outputs(env, record.task_id, result["media"])
    assert old_path.read_bytes() == _png(11)


@pytest.mark.asyncio
@pytest.mark.parametrize("old_sid,new_sid", [("q16:a", "q16:b"), ("", "q16:b"), ("q16:a", "")])
async def test_identical_bytes_in_another_sid_are_not_migrated(gallery_runtime, old_sid, new_sid):
    env = gallery_runtime
    old_path, old_id = await _old_image(env, sid=old_sid)
    before = _images(env)[old_id]
    record = await _record(env, "generate_image", sid=new_sid)
    result = await _dispatch(env, record)
    assert result["media"] != [str(old_path)]
    assert _images(env)[old_id] == before
    new_rows = [row for key, row in _images(env).items() if key != old_id]
    assert len(new_rows) == 1 and new_rows[0]["sid"] == new_sid
    _assert_batch_outputs(env, record.task_id, result["media"])
    assert (old_id, record.task_id) not in _links(env)


@pytest.mark.asyncio
@pytest.mark.parametrize("claimed", [True, False])
@pytest.mark.parametrize("sid", ["q16:sid", ""])
@pytest.mark.parametrize("editing", [False, True])
async def test_batch_preserves_parent_fence_and_links_all_candidates(gallery_runtime, monkeypatch, claimed, sid, editing):
    env = gallery_runtime
    old_path, old_id = await _old_image(env, sid=sid)
    await _old_image(env, sid="q16:other", batch="other-old-batch")
    before_images, before_links = _images(env), _links(env)
    extra = {"prompts": ["合成子项一", "合成子项二"], "_gallery_parent_task_id": "外来标记"}
    reference = env.data_dir / "q16-owned-batch-reference.png"
    if editing:
        reference.write_bytes(_png(201))
        extra["input_image"] = str(reference)
    record = await _record(env, "generate_image_batch", sid=sid, extra=extra, claimed=claimed)
    parent_before = env.plugin._store.get(record.task_id).to_dict()
    execution = env.plugin._execution_token(record)
    seen = []
    original_chain = env.plugin._run_image_chain

    async def observed_chain(sub, *, kind, images=None, execution=None):
        seen.append((sub.task_id, copy.deepcopy(sub.extra), execution, sub.extra is record.extra, kind))
        return await original_chain(sub, kind=kind, images=images, execution=execution)

    monkeypatch.setattr(env.plugin, "_run_image_chain", observed_chain)

    async def output(prompt, *args, **kwargs):
        color = 22 if prompt == "合成子项一" else 33
        return [_candidate(11), _candidate(color), _candidate(11)]

    env.backend.generate.side_effect = output
    env.backend.edit.side_effect = output
    result = await env.plugin._run_batch(record)
    assert len(result["media"]) == 6 and result["count"] == 6
    _assert_batch_outputs(env, record.task_id, result["media"])
    assert len(_images(env)) == len(before_images) + 2
    assert all(_images(env)[key] == row for key, row in before_images.items())
    assert all(_links(env)[key] == value for key, value in before_links.items())
    assert (old_id, record.task_id) in _links(env)
    assert _task_ids(env) == {record.task_id}, "不能写入 -0/-1 伪造任务行"
    assert env.plugin._store.get(record.task_id).to_dict() == parent_before
    assert {task_id for task_id, *_rest in seen} == {f"{record.task_id}-0", f"{record.task_id}-1"}
    assert all(fields["_gallery_parent_task_id"] == record.task_id and token == execution and not same for _id, fields, token, same, _kind in seen)
    assert {kind for _id, _fields, _token, _same, kind in seen} == ({"edit"} if editing else {"generate"})
    assert all(item["state"] == "done" for item in env.plugin._store.list_items(record.task_id))
    assert not ({f"{record.task_id}-0", f"{record.task_id}-1", "外来标记"} & {batch for _image, batch in _links(env)})
    assert result["media"].count(str(old_path)) == 4
    assert (env.backend.edit if editing else env.backend.generate).await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("frame_route", ["edited-frame", "selfie-frame"])
async def test_video_intermediate_frames_have_no_independent_batch(gallery_runtime, monkeypatch, frame_route):
    env = gallery_runtime
    reference = env.data_dir / "q16-owned-opening-reference.png"
    reference.write_bytes(_png(201))
    chain = [env.module.ChainItem("synthetic")]
    extra = {"mode": "auto"}
    if frame_route == "edited-frame":
        extra["input_image"] = str(reference)
        original_text = env.plugin._studio_text
        monkeypatch.setattr(env.plugin, "_studio_text", lambda key, default="": "开场 {{prompt}}" if key == "selfie_video_frame_template" else original_text(key, default))
        monkeypatch.setattr(env.plugin, "_edit_chain", lambda: chain)
    else:
        monkeypatch.setattr(env.plugin, "_selfie_reference_plan", AsyncMock(return_value=[(reference, "subject")]))
        monkeypatch.setattr(env.plugin, "_selfie_chain", lambda: chain)
    record = await _record(env, "generate_video", extra=extra)
    result = await env.plugin._run_video(record)
    rows = list(_images(env).values())
    assert len(rows) == 2
    frame = next(row for row in rows if row["kind"] != "video")
    final = next(row for row in rows if row["kind"] == "video")
    assert frame["kind"] == ("frame" if frame_route == "edited-frame" else "selfie")
    assert frame["task_id"] == (record.task_id if frame_route == "edited-frame" else f"{record.task_id}-frame")
    assert not any(image == frame["id"] for image, _batch in _links(env))
    assert final["task_id"] == record.task_id
    _assert_batch_outputs(env, record.task_id, result["media"])
    assert {batch for _image, batch in _links(env)} == {record.task_id}
    assert _task_ids(env) == {record.task_id}
    assert env.backend.generate_video.await_args.kwargs["images"] == [Path(frame["path"])]
    env.backend.edit.assert_awaited_once()
    env.backend.generate_video.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("sid", ["q16:sid", ""])
async def test_video_final_output_uses_own_batch_and_in_memory_url(gallery_runtime, sid):
    env = gallery_runtime
    record = await _record(env, "generate_video", sid=sid, extra={"mode": "text"})
    result = await env.plugin._run_video(record)
    rows = list(_images(env).values())
    assert len(rows) == 1 and rows[0]["kind"] == "video" and rows[0]["sid"] == sid
    _assert_batch_outputs(env, record.task_id, result["media"])
    assert result["source_url"] == env.signed_url
    assert env.signed_url not in json.dumps(env.plugin._store.get(record.task_id).to_dict())
    env.backend.generate_video.assert_awaited_once()
    env.backend.generate.assert_not_awaited()
    env.backend.edit.assert_not_awaited()


def _observe_registration(env, monkeypatch):
    """仅观测并转发回调；断言留到真实流程结束，避免人为改变所有权。"""
    observed = {"callback_called": False}
    original = env.plugin._gallery.register_video

    async def register(path, **kwargs):
        callback = kwargs.get("on_registered")
        observed["callback_supplied"] = callable(callback)
        observed["batch_argument"] = kwargs.get("batch_id")
        if callable(callback):
            def mark_registered():
                observed["callback_called"] = True
                observed["images_at_callback"] = _images(env)
                observed["links_at_callback"] = _links(env)
                callback()
            kwargs["on_registered"] = mark_registered
        return await original(path, **kwargs)

    monkeypatch.setattr(env.plugin._gallery, "register_video", register)
    return observed


def _insert_failure(env, monkeypatch):
    original = env.plugin._gallery._execute

    def execute(sql, *args, **kwargs):
        if sql.lstrip().startswith("INSERT INTO images"):
            raise sqlite3.IntegrityError("Q16 合成 INSERT 失败")
        return original(sql, *args, **kwargs)

    monkeypatch.setattr(env.plugin._gallery, "_execute", execute)


async def _recovery_record(env):
    record = await _record(env, "generate_video", extra={"mode": "text"})
    record.result = json.dumps({"historical": "preserved"})
    env.plugin._store.upsert(record)
    assert env.plugin._store.set_error(record.task_id, "合成历史失败", expected_owner=record.owner, expected_attempts=record.attempts)
    payload = {"task_id": record.task_id, "job_id": "123456789", "request_id": "q16-recover-once"}
    assert env.plugin._store.claim_video_recovery(record.task_id, {
        "job_id": payload["job_id"], "request_id": payload["request_id"], "owner": env.plugin._owner,
        "state": "queued", "generation_requests": 0, "resource_uploads": 0,
    })
    return env.plugin._store.get(record.task_id), payload


def _history(record):
    return (record.kind, record.sid, record.prompt, record.status, record.error,
            record.created_at, record.finished_at, record.attempts, record.result)


@pytest.mark.asyncio
@pytest.mark.parametrize("unknown", [False, True])
async def test_recovery_registers_original_batch_and_never_resends_unknown(gallery_runtime, monkeypatch, unknown):
    env = gallery_runtime
    record, payload = await _recovery_record(env)
    history = _history(record)
    observed = _observe_registration(env, monkeypatch)
    env.send.return_value = DeliveryResult(not unknown, 1, sent=0 if unknown else 1, total=1, unknown=unknown)
    await env.plugin._recover_and_send_video(record.task_id, payload["job_id"], env.backend)
    current = env.plugin._store.get(record.task_id)
    assert _history(current)[:8] == history[:8]
    assert json.loads(current.result) == {
        "historical": "preserved", "kind": "video",
        "media": [str(path) for path in env.downloaded], "size": record.size,
    }
    stored = env.plugin._store._db.execute(
        "SELECT result FROM tasks WHERE task_id = ?", (record.task_id,),
    ).fetchone()
    assert stored is not None
    assert stored["result"] == current.result
    assert current.extra["video_recovery"]["state"] == ("unknown" if unknown else "sent")
    _assert_batch_outputs(env, record.task_id, env.downloaded)
    assert observed["callback_supplied"] and observed["callback_called"]
    assert observed["batch_argument"] == record.task_id
    assert len(observed["images_at_callback"]) == len(observed["links_at_callback"]) == 1
    assert env.send.await_args.kwargs["video_url"] == env.signed_url
    assert env.signed_url not in json.dumps(current.to_dict())
    same = await env.plugin.api_recover_video(payload)
    assert same["recovery"]["state"] == ("unknown" if unknown else "sent")
    refused = await env.plugin.api_recover_video({**payload, "request_id": "q16-recover-different"})
    assert refused["ok"] is False
    env.backend.recover_video.assert_awaited_once_with(payload["job_id"])
    env.backend.generate_video.assert_not_awaited()
    env.send.assert_awaited_once()
    assert _task_ids(env) == {record.task_id}


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["generation", "recovery"])
@pytest.mark.parametrize("failure", ["cancel", "insert", "cleanup"])
async def test_video_registration_ownership_survives_cancel_and_cleanup(gallery_runtime, monkeypatch, route, failure):
    env = gallery_runtime
    if route == "recovery":
        record, payload = await _recovery_record(env)
        history = _history(record)
        operation = env.plugin._recover_and_send_video(record.task_id, payload["job_id"], env.backend)
    else:
        record = await _record(env, "generate_video", extra={"mode": "text"}, chain=["synthetic", "synthetic-backup"])
        operation = env.plugin._run_video(record)
    observed = _observe_registration(env, monkeypatch)
    entered, release = asyncio.Event(), asyncio.Event()

    async def cleanup():
        observed["callback_before_cleanup"] = observed["callback_called"]
        entered.set()
        if failure == "cleanup":
            raise RuntimeError("Q16 合成 cleanup 失败")
        await release.wait()

    if failure == "insert":
        _insert_failure(env, monkeypatch)
    else:
        monkeypatch.setattr(env.plugin._gallery, "cleanup", cleanup)
    task = asyncio.create_task(operation)
    try:
        if failure == "cancel":
            await asyncio.wait_for(entered.wait(), timeout=5)
            assert len(_images(env)) == 1
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif route == "generation":
            with pytest.raises(env.module.StopProviderChain):
                await task
        else:
            await task
        assert len(env.downloaded) == 1
        path = env.downloaded[0]
        if failure == "insert":
            assert not _images(env) and not _links(env)
            assert not observed["callback_called"] and not path.exists()
        else:
            assert path.is_file() and len(_images(env)) == 1
            _assert_batch_outputs(env, record.task_id, [path])
            assert observed["callback_supplied"] and observed["callback_before_cleanup"]
            assert len(observed["images_at_callback"]) == len(observed["links_at_callback"]) == 1
            assert observed["batch_argument"] == record.task_id
        if route == "recovery":
            current = env.plugin._store.get(record.task_id)
            assert _history(current) == history
            assert current.extra["video_recovery"]["state"] == ("interrupted" if failure == "cancel" else "failed")
            env.backend.recover_video.assert_awaited_once()
            env.backend.generate_video.assert_not_awaited()
        else:
            env.backend.generate_video.assert_awaited_once()
            env.backend.recover_video.assert_not_awaited()
        env.send.assert_not_awaited()
        assert _task_ids(env) == {record.task_id}
        assert env.signed_url not in json.dumps(env.plugin._store.get(record.task_id).to_dict())
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_video_outside_gallery_cannot_gain_batch_or_trigger_regeneration(gallery_runtime):
    env = gallery_runtime
    outside = env.data_dir / "q16-owned-outside-gallery.mp4"
    outside.write_bytes(b"q16-owned-opaque")
    env.download.side_effect = None
    env.download.return_value = outside
    record = await _record(env, "generate_video", extra={"mode": "text"}, chain=["synthetic", "synthetic-backup"])
    with pytest.raises(env.module.StopProviderChain):
        await env.plugin._run_video(record)
    assert not _images(env) and not _links(env)
    env.backend.generate_video.assert_awaited_once()
    env.download.assert_awaited_once()


def _lose_execution(env, record, mode):
    current = env.plugin._store.get(record.task_id)
    if mode == "owner":
        current.owner = "q16-holder-b"
    elif mode == "attempts":
        current.attempts += 1
    else:
        current.lease_until = time.time() - 1
    current.extra = {"written_by_new_execution": mode}
    env.plugin._store.upsert(current)
    return copy.deepcopy(current.extra)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["generate_image", "generate_image_batch", "generate_video"])
@pytest.mark.parametrize("mode", ["owner", "attempts", "lease", "db-error"])
async def test_stale_execution_cannot_create_batch_members(gallery_runtime, monkeypatch, kind, mode):
    env = gallery_runtime
    record = await _record(env, kind, extra={"mode": "text", "prompts": ["合成子项"]})
    if mode == "db-error":
        original_get = env.plugin._store.get

        def broken_get(task_id):
            raise sqlite3.OperationalError("Q16 合成 execution read 失败")

        monkeypatch.setattr(env.plugin._store, "get", broken_get)
    else:
        _lose_execution(env, record, mode)
    try:
        with pytest.raises(asyncio.CancelledError):
            await _dispatch(env, record)
        assert not _images(env) and not _links(env)
        assert not env.plugin._store.list_items(record.task_id)
        env.backend.generate.assert_not_awaited()
        env.backend.edit.assert_not_awaited()
        env.backend.generate_video.assert_not_awaited()
        env.download.assert_not_awaited()
    finally:
        if mode == "db-error":
            monkeypatch.setattr(env.plugin._store, "get", original_get)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["generate_image", "generate_image_batch", "generate_video"])
@pytest.mark.parametrize("mode", ["owner", "attempts", "lease"])
async def test_late_backend_result_cannot_register_after_fence_loss(gallery_runtime, kind, mode):
    env = gallery_runtime
    record = await _record(env, kind, extra={"mode": "text", "prompts": ["合成子项"]})
    observed = {}

    async def output(*args, **kwargs):
        observed["items"] = copy.deepcopy(env.plugin._store.list_items(record.task_id))
        observed["extra"] = _lose_execution(env, record, mode)
        return [_candidate(11)]

    async def video(*args, **kwargs):
        await output()
        return env.backend.generate_video.return_value

    env.backend.generate.side_effect = output
    env.backend.generate_video.side_effect = video
    with pytest.raises(asyncio.CancelledError):
        await _dispatch(env, record)
    assert not _images(env) and not _links(env)
    assert env.plugin._store.get(record.task_id).extra == observed["extra"]
    assert env.plugin._store.list_items(record.task_id) == observed["items"]
    assert env.backend.generate.await_count + env.backend.generate_video.await_count == 1
    env.download.assert_not_awaited()
    assert _task_ids(env) == {record.task_id}


@pytest.mark.asyncio
async def test_batch_cancel_waits_for_all_child_cleanup(gallery_runtime):
    env = gallery_runtime
    record = await _record(env, "generate_image_batch", extra={"prompts": ["子项一", "子项二"]})
    entered = {prompt: asyncio.Event() for prompt in ("子项一", "子项二")}
    cancelled = {prompt: asyncio.Event() for prompt in entered}
    release = asyncio.Event()
    children = []

    async def output(prompt, **kwargs):
        children.append(asyncio.current_task())
        entered[prompt].set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled[prompt].set()
            await release.wait()
            raise

    env.backend.generate.side_effect = output
    parent = asyncio.create_task(env.plugin._run_batch(record))
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered.values())), timeout=5)
        parent.cancel()
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in cancelled.values())), timeout=5)
        assert not parent.done(), "cancel 必须等子协程的异步收尾"
        assert len(children) == 2 and all(not child.done() for child in children)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await parent
        assert all(child.done() for child in children)
        assert not _images(env) and not _links(env)
        assert _task_ids(env) == {record.task_id}
    finally:
        release.set()
        if not parent.done():
            parent.cancel()
        await asyncio.gather(parent, *children, return_exceptions=True)
