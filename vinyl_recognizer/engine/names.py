"""
Names: how the engine compares and shows song names (the Song part's rules, used by every part).

same_song answers "is this answer the same song?" (key or alias, else same artist and a similar
title); same_recording answers "the same recording?" (key or alias), where a length or a position
is taken over.
"""

from __future__ import annotations

from typing import Any

from ..collection import same_artist, similar_title
from ..database import ALIASES, track_key


def nonempty_text(value: Any) -> str | None:
    """Return a non-empty string value, else None."""
    return value if isinstance(value, str) and value else None


def same_recording(hit: dict[str, Any], metadata: dict[str, Any]) -> bool:
    """
    Return whether a service answer names this track's recording: its key or one of its aliases.

    Stricter than same_song: the key ignores only edition suffixes like "(Remastered)", so a
    "(Live)" answer for a studio track does not give the studio track its length or position.
    """
    return track_key(hit) in {track_key(metadata), *metadata.get(ALIASES, [])}


def same_song(hit: dict[str, Any], metadata: dict[str, Any]) -> bool:
    """
    Return whether a service answer names this track: the one "same song?" rule of the checks.

    The same key or one of the track's aliases (names merged by hand), or the same artist with a
    similar title: the record rules' spelling tolerance (collection.similar_title, measured on 321
    tracks in 0.1.1) also covers the service's own variants, e.g. "I'm Your Man (Live)" and
    "I'm Your Man (Live in Paris, 1988)" (Live In Paris 2026-12-23: compared by key, the length
    check never heard the next song twice). Used by every check that asks whether an answer names
    the song (end check, title check, length check, the next song); taking a length, position or
    speed from an answer needs the same recording (same_recording).
    """
    if same_recording(hit, metadata):
        return True
    return same_artist(
        str(hit.get("artist") or ""), str(metadata.get("artist") or "")
    ) and similar_title(str(hit.get("title") or ""), str(metadata.get("title") or ""))


def describe(metadata: dict[str, Any] | None) -> str:
    """Return 'Artist - Title' for logs."""
    if not metadata:
        return "<unknown>"
    return f"{metadata.get('artist')} - {metadata.get('title')}"
