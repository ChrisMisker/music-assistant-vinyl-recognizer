"""Checks of the provider's files that need neither the server nor its packages (run everywhere)."""

import ast
import json
import re
from pathlib import Path
from typing import Any

from tests import DOMAIN, REPOSITORY

PROVIDER = REPOSITORY / DOMAIN


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _keys(texts: Any, prefix: str = "") -> set[str]:
    if not isinstance(texts, dict):
        return {prefix}
    return {key for name, value in texts.items() for key in _keys(value, f"{prefix}{name}.")}


def test_manifest_basics() -> None:
    manifest = _json(PROVIDER / "manifest.json")
    assert manifest["domain"] == DOMAIN
    assert manifest["type"] == "audio_analysis"
    assert manifest["codeowners"]
    # shazamio-core: the same pin as shazamio 0.9.0 (Shazam Now Playing), so both install together
    assert manifest["requirements"] == ["scipy==1.18.1", "shazamio-core==2.0.0"]
    # the manifest must disclose what is sent where (catalog rule: no undisclosed behaviour)
    for disclosed in ("AudD", "Shazam", "unofficial", "Apple", "Discogs"):
        assert disclosed in manifest["description"]
    assert _json(PROVIDER / "strings.json")["manifest"]["description"] == manifest["description"]


def test_every_setting_has_texts() -> None:
    """Each config entry key in provider.py has a label in strings.json and the translations."""
    source = (PROVIDER / "provider.py").read_text(encoding="utf-8")
    keys = set(re.findall(r'^CONF_[A-Z_]+ = "([a-z_]+)"', source, re.MULTILINE))
    assert keys
    english = _json(PROVIDER / "strings.json")["config_entries"]
    assert set(english) == keys
    for path in (PROVIDER / "translations").glob("*.json"):
        translated = _json(path)
        assert _keys(translated) <= _keys(_json(PROVIDER / "strings.json")), path.name
        assert set(translated["config_entries"]) == keys, path.name


def test_icons_are_small_svgs() -> None:
    for name in ("icon.svg", "icon_dark.svg"):
        content = (PROVIDER / name).read_text(encoding="utf-8")
        assert content.lstrip().startswith("<svg")
        assert len(content.encode()) <= 5 * 1024
        assert "<script" not in content
        assert "href" not in content


def test_ci_checks_this_provider() -> None:
    ci = (REPOSITORY / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert f"folder: {DOMAIN}\n" in ci
    assert "server-line: nightly\n" in ci


def test_every_allowed_source_is_recognized_by_default() -> None:
    """User, 2026-12-10: MA's per-source 'Allow analysis' decides; choosing sources is advanced."""
    source = (PROVIDER / "provider.py").read_text(encoding="utf-8")
    entry = re.search(r"key=CONF_AUDIO_SOURCES,(.*?)label=", source, re.DOTALL)
    assert entry is not None
    assert "default_value=[]" in entry.group(1)
    assert "advanced=True" in entry.group(1)
    assert "if not (selected := self._selected_sources()):\n            return True" in source


def test_every_setting_has_a_description() -> None:
    # the "?" help in MA did not show for settings without a description in code (2026-11-25)
    tree = ast.parse((PROVIDER / "provider.py").read_text(encoding="utf-8"))
    entries = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "ConfigEntry"
    ]
    assert entries
    missing = [
        next(ast.unparse(k.value) for k in entry.keywords if k.arg == "key")
        for entry in entries
        if not any(k.arg == "description" for k in entry.keywords)
    ]
    assert missing == []


def test_user_agents_name_the_current_version() -> None:
    # Discogs and MusicBrainz ask clients to identify themselves with their version
    from vinyl_recognizer import discogs, musicbrainz  # noqa: PLC0415 - MA-free modules

    source = (Path(__file__).parents[1] / DOMAIN / "provider.py").read_text(encoding="utf-8")
    found = re.search(r'^VERSION = "(\d+)\.(\d+)\.\d+"', source, re.MULTILINE)
    assert found is not None
    wanted = f"VinylRecognizer/{found[1]}.{found[2]} "
    assert wanted in discogs.USER_AGENT
    assert wanted in musicbrainz.USER_AGENT
