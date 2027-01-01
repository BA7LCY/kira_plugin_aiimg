import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_release_version_matches_manifest_and_changelog():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")

    assert manifest["version"] == "1.6.0"
    assert changelog.splitlines()[2] == "## v1.6.0"
