"""验证原生暂停首帧封面：真实模块图，确定性媒体和 DOM，无浏览器或真实传输。"""
from __future__ import annotations

from pathlib import Path

import pytest

if __package__:
    from .test_model_presets_web import NODE, _run
else:
    from test_model_presets_web import NODE, _run

pytestmark = pytest.mark.skipif(NODE is None, reason="离线首帧封面检查需要 Node.js")


def test_covers_lazy_attach_metadata_pause_first_frame_and_never_play(tmp_path: Path) -> None:
    result = _run(tmp_path, "cover_lazy")
    assert result["before"] is None and result["source"] == "/authorized/gallery/file?id=fake"
    assert result["ready"] and result["stateBeforeDispose"] == "ready" and result["metadataTime"] == 0
    assert result["paused"] and result["time"] == 0 and result["playCalls"] == 0
    assert result["preload"] == "metadata" and result["muted"] and result["defaultMuted"] and result["inline"]
    assert not result["controls"] and not result["autoplay"] and result["controlsAttr"] is None and result["autoplayAttr"] is None
    assert result["options"] == {"rootMargin": "128px 0px", "threshold": 0.01}
    assert result["after"] is None and result["duplicate"] == [] and result["disconnects"] == 1 and result["listeners"] == 0


def test_offscreen_detached_and_disposed_covers_ignore_late_events(tmp_path: Path) -> None:
    result = _run(tmp_path, "cover_release")
    assert result["released"] and result["detached"] and result["after"] is None
    assert not result["staleReady"] and not result["staleError"] and result["sameLoads"]
    assert result["disconnects"] == 1 and result["mediaListeners"] == result["listeners"] == 0


def test_hidden_tab_releases_and_pagehide_disposes_idempotently(tmp_path: Path) -> None:
    result = _run(tmp_path, "cover_visibility")
    assert result["hidden"] is None and result["visible"] == "/local" and result["after"] is None
    assert result["assignments"] == ["/local", "/local"] and result["disconnects"] == 1
    assert result["listeners"] == result["playCalls"] == 0


def test_native_failure_keeps_placeholder_and_never_reattaches(tmp_path: Path) -> None:
    result = _run(tmp_path, "cover_failure")
    assert result["state"] == "failed" and result["failed"] and not result["ready"] and result["after"] is None
    assert result["assignments"] == ["/local"] and result["playCalls"] == 0


@pytest.mark.parametrize("timer", [False, True])
def test_old_browser_fallback_is_lazy_coalesced_bounded_and_cancelled(tmp_path: Path, timer: bool) -> None:
    result = _run(tmp_path, "cover_fallback", timer=timer)
    assert result["before"] and result["pending"] == result["coalesced"] == 1
    assert result["initial"] == list(range(12)) and result["next"] == list(range(12, 24))
    assert result["allReleased"] and result["pendingAfterDispose"] == result["playCalls"] == result["listeners"] == 0
    assert result["scrollOptions"] == {"passive": True, "capture": True}
    assert all(entry["kind"] == ("timer" if timer else "raf") for entry in result["scheduled"])
    if timer:
        assert all(entry["delay"] == 0 for entry in result["scheduled"])


@pytest.mark.parametrize("image_id", ["v1", "v 1&upstream=not-used"])
def test_gallery_grid_and_existing_native_modal_share_authorized_url(tmp_path: Path, image_id: str) -> None:
    result = _run(tmp_path, "gallery_cover", id=image_id)
    assert result["detailLoaded"]
    assert result["lazy"] is None and result["ready"] and result["badge"] and result["originalSourceUnused"]
    assert result["url"] == result["modal"] and result["url"].startswith("/api/plugin/kira_plugin_aiimg/aiimg/gallery/file?image_id=")
    assert result["url"].endswith("&v=native-test") and result["modalPreload"] == "metadata" and result["modalControls"] == "controls"
    assert not result["gridControls"] and not result["gridAutoplay"] and result["gridPlayCalls"] == 0
    assert result["after"] is None and result["disposed"] and result["disconnects"] == 1
    assert len(result["requests"]) == 2 and result["requests"][0]["path"].startswith("/gallery?") and result["requests"][1]["detail"] == image_id
    if image_id != "v1":
        assert "v%201%26upstream%3Dnot-used" in result["url"]


@pytest.mark.parametrize("holder", [False, True])
@pytest.mark.parametrize("reject", [False, True])
def test_obsolete_gallery_responses_cannot_create_detached_media(tmp_path: Path, holder: bool, reject: bool) -> None:
    result = _run(tmp_path, "gallery_stale", holder=holder, reject=reject)
    assert result["covers"] and result["observers"] == result["videos"] == 0 and not result["errorExposed"]
