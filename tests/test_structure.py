"""
Guards for the engine's structure: one question, one owner.

The engine is split into parts (vinyl_recognizer/engine/*.py, one module per part). These
tests keep the ownership that the 0.3 rebuild set up from drifting back:

- a part changes only its own state; another part's state changes through the owner's methods;
- a passage's song start and end are written only by the Timeline part;
- Music Assistant is told what plays only by the Play part;
- samples go to the recognition service only from the Service part;
- the name comparisons ("same song?", "same recording?") are defined once, in names.py;
- numeric thresholds live in rules.py.
"""

from __future__ import annotations

import ast
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "vinyl_recognizer" / "engine"
PARTS = ("segment", "song", "timeline", "record", "play", "memory", "service", "speed")
MUTATORS = {
    "add",
    "append",
    "appendleft",
    "clear",
    "discard",
    "extend",
    "insert",
    "pop",
    "popleft",
    "remove",
    "update",
}


def _modules() -> dict[str, ast.Module]:
    return {path.stem: ast.parse(path.read_text()) for path in sorted(ENGINE.glob("*.py"))}


def _is_self(node: ast.expr) -> bool:
    return isinstance(node, ast.Name) and node.id == "self"


def _part_of(node: ast.expr) -> str | None:
    """Return the part name in self.<part> or self.engine.<part>, else None."""
    if not isinstance(node, ast.Attribute) or node.attr not in PARTS:
        return None
    owner = node.value
    if _is_self(owner) or (
        isinstance(owner, ast.Attribute) and owner.attr == "engine" and _is_self(owner.value)
    ):
        return node.attr
    return None


def _written(node: ast.AST) -> ast.Attribute | None:
    """Return the attribute a node writes: an assignment target or a mutating call's object."""
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
        return node
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in MUTATORS
        and isinstance(node.func.value, ast.Attribute)
    ):
        return node.func.value
    return None


def test_parts_change_only_their_own_state() -> None:
    """A part writes another part's state only through that part's methods."""
    offences: list[str] = []
    for name, tree in _modules().items():
        for node in ast.walk(tree):
            target = _written(node)
            if target is None:
                continue
            owner = _part_of(target.value)
            if owner is not None and owner != name:
                offences.append(f"{name}.py:{target.lineno} writes {owner}.{target.attr}")
    assert offences == []


def test_engine_state_is_not_written_by_parts() -> None:
    """The engine's own state (stream clock, tasks, open passage) is written by core and segment."""
    allowed = {"core", "segment"}  # segment opens and closes passages
    shared_by_all = {"stopped"}  # any part stops recognizing when MA declines (via Play.show)
    offences: list[str] = []
    for name, tree in _modules().items():
        if name in allowed:
            continue
        for node in ast.walk(tree):
            target = _written(node)
            if (
                target is not None
                and isinstance(target.value, ast.Attribute)
                and target.value.attr == "engine"
                and _is_self(target.value.value)
                and target.attr not in shared_by_all
            ):
                offences.append(f"{name}.py:{target.lineno} writes engine.{target.attr}")
    assert offences == []


def test_only_timeline_writes_song_start_and_end() -> None:
    """A passage's timing (song start, exactness, expected end) has one writer: Timeline."""
    timing = {"song_start_at", "song_start_exact", "track_end_at", "start_agreed"}
    offences: list[str] = []
    for name, tree in _modules().items():
        if name in {"timeline", "passage"}:
            continue
        for node in ast.walk(tree):
            target = _written(node)
            if target is not None and target.attr in timing and not _is_self(target.value):
                offences.append(f"{name}.py:{target.lineno} writes {target.attr}")
    assert offences == []


def _calls(tree: ast.Module, attr: str) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attr
    ]


def test_only_play_tells_music_assistant() -> None:
    """Metadata reaches Music Assistant only from the Play part."""
    users = {
        name
        for name, tree in _modules().items()
        if _calls(tree, "publish_to_ma") or _calls(tree, "publish")
    }
    assert users == {"play"}  # the others call Play.show, reshow or withdraw_shown_track


def test_only_service_sends_samples() -> None:
    """Samples go to Shazam or AudD only from the Service part (Service.send)."""
    senders = {
        name
        for name, tree in _modules().items()
        if _calls(tree, "ask_service") or _calls(tree, "audd")
    }
    assert senders == {"service"}


def test_name_comparisons_are_defined_once() -> None:
    """'Same song?' and 'same recording?' have one definition each, in names.py."""
    about_names = ("song", "recording", "title", "name", "artist")
    defined = {
        (name, node.name)
        for name, tree in _modules().items()
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name.lstrip("_").startswith("same_")
        and any(word in node.name for word in about_names)
    }
    assert {name for name, _ in defined} == {"names"}
    assert ("names", "same_song") in defined
    assert ("names", "same_recording") in defined


def test_thresholds_live_in_rules() -> None:
    """Module-level numeric constants of the engine are in rules.py (one place to read them)."""
    offences: list[str] = []
    for name, tree in _modules().items():
        if name == "rules":
            continue
        for node in tree.body:
            targets = (
                node.targets
                if isinstance(node, ast.Assign)
                else [node.target]
                if isinstance(node, ast.AnnAssign)
                else []
            )
            value = getattr(node, "value", None)
            numeric = isinstance(value, ast.Constant) and isinstance(value.value, (int, float))
            offences.extend(
                f"{name}.py:{node.lineno} {target.id}"
                for target in targets
                if isinstance(target, ast.Name) and target.id.isupper() and numeric
            )
    assert offences == []


def test_each_passage_field_has_one_writer() -> None:
    """Every field of the shared Passage is written by one module (its owning part)."""
    exceptions = {
        "follows": {"segment", "memory"},  # Segment hands a closed play over, Memory takes it
        "evidence": {"segment", "timeline"},  # Segment frees it, Timeline clears it when done
    }
    writers: dict[str, set[str]] = {}
    for name, tree in _modules().items():
        if name == "passage":
            continue
        for node in ast.walk(tree):
            target = _written(node)
            if (
                target is not None
                and isinstance(target.value, ast.Name)
                and target.value.id in {"passage", "following", "resumed"}
            ):
                writers.setdefault(target.attr, set()).add(name)
    shared = {
        field: modules
        for field, modules in writers.items()
        if len(modules) > 1 and exceptions.get(field) != modules
    }
    assert shared == {}
