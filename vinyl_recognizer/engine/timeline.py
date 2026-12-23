"""
Timeline: where in the song we are, how long it is, when it ends.

One length per track with its source (TrackLength, song_length) and the song start
a local match implies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeGuard

from ..database import DURATION_SOURCE, SONG_STARTS
from .evidence import Coherence

# Where a track length came from (TrackLength.source): the record's own length (Discogs, own
# records), one measured twice at real gaps on this turntable, or the recognition service's /
# Apple's catalogue length (in the recording's time; maybe another edit's).
LENGTH_RECORD = "record"
LENGTH_OBSERVED = "observed"
LENGTH_SERVICE = "service"


@dataclass(frozen=True)
class TrackLength:
    """A track length and its source; chosen in one place (song_length, or the record's)."""

    seconds: float
    source: str

    @property
    def turntable_time(self) -> bool:
        """
        Return whether it is in this turntable's time: measured here or the record's own.

        Such a length gets no speed factor and is trusted for a soft boundary; the service's
        length is scaled and, when the song already ran past it, checked (_check_past_length).
        """
        return self.source != LENGTH_SERVICE


def local_song_start(
    metadata: dict[str, Any], coherence: Coherence | None
) -> tuple[float | None, bool]:
    """
    Return (song start in this passage, exact?) for a local match.

    The time shift maps the reference play onto this passage; where the song started in that
    play is stored for plays learned with an exact start. Without it the reference play is
    assumed to have started with the song (true after a silence gap).
    """
    if coherence is None:
        return None, False
    starts = metadata.get(SONG_STARTS) or {}
    reference_start = starts.get(coherence.reference_passage_id)
    if isinstance(reference_start, int | float) and not isinstance(reference_start, bool):
        return float(reference_start) - coherence.shift_seconds, True
    return -coherence.shift_seconds, False


def song_length(metadata: dict[str, Any], hit: dict[str, Any] | None = None) -> TrackLength | None:
    """
    Return the length to use for a track, with its source; None when none is known.

    The one place that chooses between stored lengths: one measured on this turntable beats the
    service's answer at hand (hit), which beats the stored service or catalogue length. A
    record's own length comes from the collection (_record_length) and beats them all there.
    """
    if length_measured(metadata):
        value, source = metadata.get("duration_seconds"), LENGTH_OBSERVED
    else:
        value = (hit or {}).get("duration_seconds") or metadata.get("duration_seconds")
        source = LENGTH_SERVICE
    return TrackLength(float(value), source) if positive_number(value) else None


def length_measured(metadata: dict[str, Any] | None) -> bool:
    """Return whether the track's stored length was measured on this turntable (seen twice)."""
    return (metadata or {}).get(DURATION_SOURCE) == LENGTH_OBSERVED


def positive_number(value: Any) -> TypeGuard[float]:
    """Return whether value is a usable positive number (a duration)."""
    return not isinstance(value, bool) and isinstance(value, int | float) and value > 0
