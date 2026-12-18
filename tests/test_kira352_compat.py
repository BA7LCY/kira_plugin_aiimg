"""KiraAI v3.5.2 Session compatibility at the plugin host boundary."""

import types
import warnings

import pytest
from test_audit_fix_delivery import _notification_plugin
from test_audit_fix_delivery import delivery_modules as _delivery_fixture  # noqa: F401
from test_compat_ports import runtime_module as _runtime_fixture  # noqa: F401
from test_plugin_lifecycle import _config, _Ctx
from test_plugin_lifecycle import (  # noqa: F401
    plugin_module as _lifecycle_plugin_fixture,
)


@pytest.fixture
def runtime_module(request):
    return request.getfixturevalue("_runtime_fixture")


@pytest.fixture
def delivery_modules(request):
    return request.getfixturevalue("_delivery_fixture")


@pytest.fixture
def plugin_module(request):
    return request.getfixturevalue("_lifecycle_plugin_fixture")


class _CurrentSession:
    """Session face used by KiraAI v3.5.1+: peer_id field and deprecated alias."""

    def __init__(self, adapter_name, session_type, peer_id):
        self.adapter_name = adapter_name
        self.session_type = session_type
        self.peer_id = peer_id

    @property
    def session_id(self):
        warnings.warn(
            "session_id is deprecated; use peer_id instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.peer_id


class _LegacySession:
    """Session face used by KiraAI versions before v3.5.1."""

    def __init__(self, adapter_name, session_type, session_id):
        self.adapter_name = adapter_name
        self.session_type = session_type
        self.session_id = session_id


def test_session_peer_id_uses_peer_id_without_touching_deprecated_alias(runtime_module):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        current = _CurrentSession("qq", "gm", "group-1")
        assert runtime_module.session_peer_id(current) == "group-1"
        empty = types.SimpleNamespace(peer_id="", session_id="must-not-fallback")
        assert runtime_module.session_peer_id(empty) == ""

    legacy = _LegacySession("qq", "dm", "peer-1")
    assert runtime_module.session_peer_id(legacy) == "peer-1"
    assert runtime_module.session_peer_id(types.SimpleNamespace()) == ""


@pytest.mark.parametrize(
    ("session_kind", "attribute"),
    [("current", "peer_id"), ("legacy", "session_id")],
)
def test_build_session_targets_the_hosts_identity_keyword(
    runtime_module, monkeypatch, session_kind, attribute
):
    session_cls = _CurrentSession if session_kind == "current" else _LegacySession
    monkeypatch.setattr(runtime_module, "Session", session_cls)

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        session = runtime_module.build_session(
            adapter_name="qq", session_type="gm", peer_id="group-1"
        )

    assert session.adapter_name == "qq"
    assert session.session_type == "gm"
    assert getattr(session, attribute) == "group-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("session_kind", ["current", "legacy"])
async def test_publish_notification_builds_host_session_for_either_kira_version(
    delivery_modules, monkeypatch, session_kind
):
    modules = delivery_modules
    session_cls = _CurrentSession if session_kind == "current" else _LegacySession
    monkeypatch.setattr(modules.runtime, "Session", session_cls)
    events = []

    async def metadata():
        return types.SimpleNamespace(supported_elements=["text"])

    adapter = types.SimpleNamespace(
        info=types.SimpleNamespace(name="offline"),
        config={"self_id": "bot-1"},
        get_capability=lambda capability: types.SimpleNamespace(
            get_message_metadata=metadata
        ),
    )

    async def publish(event):
        events.append(event)

    plugin = _notification_plugin(modules)
    plugin.ctx = types.SimpleNamespace(
        adapter_mgr=types.SimpleNamespace(get_adapter=lambda name: adapter),
        event_bus=types.SimpleNamespace(publish=publish),
    )
    record = types.SimpleNamespace(
        task_id="task-1",
        extra={"adapter": "offline", "session_type": "gm", "session_id": "group-1"},
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        sent = await plugin._publish_notification(
            record,
            [modules.runtime.Text("done")],
            "{task_id}",
            {"task_id": "task-1"},
            marker="_marker",
        )

    assert sent is True
    assert len(events) == 1
    event = events[0]
    assert event.session.adapter_name == "offline"
    assert event.session.session_type == "gm"
    if session_kind == "current":
        assert event.session.peer_id == "group-1"
    else:
        assert event.session.session_id == "group-1"
    assert event.message.group.group_id == "group-1"
    assert event.message.extra["_marker"] == "task-1"


def test_task_extra_preserves_session_id_key_across_host_shapes(
    plugin_module, tmp_path
):
    plugin = plugin_module.AIImagePlugin(_Ctx(tmp_path / "data"), _config())
    current = types.SimpleNamespace(
        adapter=types.SimpleNamespace(name="qq"),
        session=_CurrentSession("qq", "gm", "group-1"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        current_extra = plugin._task_extra(current)

    legacy = types.SimpleNamespace(
        adapter=types.SimpleNamespace(name="qq"),
        session=_LegacySession("qq", "dm", "peer-1"),
    )
    legacy_extra = plugin._task_extra(legacy)

    assert current_extra["adapter"] == "qq"
    assert current_extra["session_type"] == "gm"
    assert current_extra["session_id"] == "group-1"
    assert legacy_extra["adapter"] == "qq"
    assert legacy_extra["session_type"] == "dm"
    assert legacy_extra["session_id"] == "peer-1"
