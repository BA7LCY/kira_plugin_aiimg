"""使用空目录验证新装、同版本重启以及对旧格式不做改写。"""

from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import sqlite3

import pytest

from core import model_presets as models
from core import settings
from core.task_store import TaskStore


def _provider(**fields):
    return {
        "id": "fixture", "template_key": "openai_images",
        "base_url": "https://fresh-fixture.invalid/v1",
        "api_keys": ["fixture-only-authentication"], **fields,
    }


@pytest.mark.parametrize("legacy_fields", [
    {"model": "retired-model"},
    {"model_presets": [{"id": "p", "name": "旧模型", "model": "retired-model"}]},
])
def test_old_connections_do_not_create_implicit_model_rows(legacy_fields):
    provider = _provider(**legacy_fields)
    assert models.normalize_models(provider) == []
    assert models.resolve_model_chain({"providers": [provider]}, "generate_image") == []
    assert models.models_for_display({"providers": [provider]}) == {"fixture": []}


def test_only_current_model_rows_are_routable():
    raw = {"providers": [_provider(models=[{"model": "new-image", "name": "现行"}])],
           "chains": {"generate_image": [{"provider": "fixture", "model": "new-image"}]}}
    config = settings.normalize(raw, strict_chains=True)
    rows = models.models_for_display(config)
    assert rows == {"fixture": [{"model": "new-image", "name": "现行"}]}
    chain = models.resolve_model_chain(config, "generate_image", model="现行", strict=True)
    assert [(entry.provider_id, entry.model) for entry in chain] == [("fixture", "new-image")]
    assert config["providers"][0]["api_keys"] == raw["providers"][0]["api_keys"]
    with pytest.raises(ValueError, match="模型 ID 和别名"):
        models.normalize_models(_provider(models=["retired-plain-text"]))


def test_current_config_preserves_unknown_values_without_aliasing_input():
    config = settings.with_defaults({})
    config["providers"] = [_provider(models=[{"model": "new-image", "name": "现行"}])]
    config["chains"] = {
        "generate_image": [{"provider": "fixture", "model": "new-image", "extra": {"keep": [1.0]}}],
        "generate_selfie": [],
        "future_feature": {"opaque": [1, {"model_preset": "不识别的扩展字段"}]},
    }
    config["unknown_root"] = {"values": [False, 0, 1.0, None]}
    config["section_studio"]["unknown_studio"] = {"nested": ["保持"]}
    before = deepcopy(config)
    out = settings.normalize(config)
    assert out["unknown_root"] == before["unknown_root"]
    assert out["section_studio"]["unknown_studio"] == before["section_studio"]["unknown_studio"]
    assert out["chains"]["generate_selfie"] == []
    assert out["chains"]["future_feature"] == before["chains"]["future_feature"]
    assert out["chains"]["generate_image"][0]["extra"] == {"keep": [1.0]}
    out["chains"]["future_feature"]["opaque"].append("独立副本")
    out["chains"]["generate_image"][0]["extra"]["keep"].append(2)
    assert config == before
    config["section_queue"]["max_running"] = "two"
    with pytest.raises(ValueError, match="整数"):
        settings.normalize(config)


def test_current_config_keeps_unknown_chain_groups_and_normalizes_known_names():
    config = {
        "providers": [_provider(models=[{"model": "new-image", "name": "现行"}])],
        "chains": {
            " generate_image ": [{"provider": "fixture", "model": "new-image"}],
            " default ": [],
            " future_feature ": {"opaque": ["原值保持"]},
        },
    }
    before = deepcopy(config)
    once = settings.normalize(config)
    assert once == settings.normalize(once)
    assert len(once["chains"]["generate_image"]) == 1
    assert once["chains"]["default"] == []
    assert " generate_image " not in once["chains"]
    assert " default " not in once["chains"]
    assert once["chains"][" future_feature "] == {"opaque": ["原值保持"]}
    assert config == before


def test_old_task_database_fails_loudly_without_writing_tasks(tmp_path):
    """1.0 只支持全新安装：旧任务库不再被专门识别，缺列时直接报错，旧数据一条不动。"""
    file = tmp_path / "tasks.sqlite3"
    with closing(sqlite3.connect(file)) as connection:
        connection.executescript("CREATE TABLE tasks (task_id TEXT PRIMARY KEY, status TEXT);"
                                 "INSERT INTO tasks VALUES ('old', 'succeeded');")
    with pytest.raises(sqlite3.OperationalError):
        TaskStore(tmp_path)
    with closing(sqlite3.connect(file)) as connection:
        rows = connection.execute("SELECT task_id, status FROM tasks").fetchall()
    assert rows == [("old", "succeeded")]


def test_fresh_task_database_reopens_without_migrations(tmp_path):
    with closing(TaskStore(tmp_path)) as store:
        task = store.create(kind="generate_image", sid="fixture", user_id="local-user", prompt="合成橘猫")
    with closing(TaskStore(tmp_path)) as store:
        saved = store.get(task.task_id)
        assert saved is not None and saved.prompt == "合成橘猫"
        assert saved.status == "queued"
    with closing(sqlite3.connect(tmp_path / "tasks.sqlite3")) as db:
        flags = db.execute("SELECT notified, notify_attempts FROM tasks WHERE task_id = ?", (task.task_id,)).fetchone()
        assert flags == (0, 0)
