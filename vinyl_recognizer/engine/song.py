"""
Song: which song it is, and how sure the engine is.

Accepting a local match (MatchConfirmer) and comparing names (one owner: same_song for
"is this the same song?", same_recording for "is this the same recording?").
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from ..collection import same_artist, similar_title
from ..database import ALIASES, track_key
from ..fingerprints import QueryMatch
from . import rules


class Decision(StrEnum):
    """Outcome of judging a local candidate."""

    ACCEPT_STRONG = "accepted (strong)"
    ACCEPT_CONFIRMED = "accepted (confirmed)"
    ACCEPT_COHERENT = "accepted (time-consistent)"
    PENDING = "pending confirmation"
    REJECT = "rejected"

    @property
    def accepted(self) -> bool:
        """Return whether this decision identifies the track."""
        return self in (
            Decision.ACCEPT_STRONG,
            Decision.ACCEPT_CONFIRMED,
            Decision.ACCEPT_COHERENT,
        )


@dataclass
class MatchConfirmer:
    """
    Judge the best single window of each lookup.

    Two ways to accept: one strong window, or the same track credible on consecutive lookups.
    Evidence spread over many lookups is judged by TimelineEvidence.
    """

    pending_track_id: int | None = None
    pending_count: int = 0
    # (track_id, votes) of the latest lookup's best candidate, None after a miss
    latest: tuple[int, int] | None = None

    def reset(self) -> None:
        """Forget everything (after an identification)."""
        self.pending_track_id = None
        self.pending_count = 0
        self.latest = None

    def record_miss(self) -> None:
        """Register a lookup without any candidate: it breaks a consecutive run."""
        self.pending_track_id = None
        self.pending_count = 0
        self.latest = None

    def consider(self, candidate: QueryMatch) -> Decision:
        """Judge one candidate."""
        self.latest = (candidate.track_id, candidate.best_votes)
        if (
            candidate.best_votes >= rules.STRONG_VOTES
            and candidate.ratio >= rules.STRONG_RATIO
            and (candidate.moments is None or candidate.moments >= rules.STRONG_MIN_MOMENTS)
        ):
            self.reset()
            return Decision.ACCEPT_STRONG
        if candidate.best_votes >= rules.CONFIRM_VOTES and candidate.ratio >= rules.CONFIRM_RATIO:
            if self.pending_track_id == candidate.track_id:
                self.pending_count += 1
            else:
                self.pending_track_id = candidate.track_id
                self.pending_count = 1
            if self.pending_count >= rules.CONFIRMATIONS_REQUIRED:
                self.reset()
                return Decision.ACCEPT_CONFIRMED
            return Decision.PENDING
        self.pending_track_id = None
        self.pending_count = 0
        return Decision.REJECT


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
