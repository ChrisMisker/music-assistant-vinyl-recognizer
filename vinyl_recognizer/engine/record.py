"""
Record: which record, side and track; what comes next.

Small records the record part keeps between passages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..fingerprints import Fingerprints
from .passage import Passage

if TYPE_CHECKING:
    from ..collection import CollectionTrack


@dataclass(frozen=True)
class AwaitingNeighbour:
    """A closed predicted passage with its windows, learned if the next track confirms it."""

    passage: Passage
    track: CollectionTrack
    kept: tuple[list[tuple[float, Fingerprints]], dict[float, int]]
    song_end: float
    threshold: float


@dataclass(frozen=True)
class RecentPlay:
    """A passage closed by a real gap, kept to be confirmed by the tracks after it."""

    passage: Passage
    kept: tuple[list[tuple[float, Fingerprints]], dict[float, int]] | None  # unidentified only
    song_end: float
    threshold: float


def same_record_track(a: CollectionTrack, b: CollectionTrack) -> bool:
    """Return whether a and b are the same track of the same record."""
    return a.release_id == b.release_id and a.track_index == b.track_index
