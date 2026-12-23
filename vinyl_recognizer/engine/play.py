"""
Play: what the user sees (Now Playing, the Played page).

How a part after a quiet moment or a soft boundary relates to the play before it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Continuation:
    """How a part after a quiet moment relates to the play before it (the same play)."""

    agrees: bool  # its song start is the play's (within CONTINUATION_TOLERANCE_SECONDS)
    as_doubted: bool  # or the one a distrusted timecode gave the play before the gap
    play_exact: bool  # the play's song start was exact (else only assumed)

    @property
    def trusted(self) -> bool:
        """Return whether its song start agrees with what the play already says."""
        return self.agrees or self.as_doubted


@dataclass(frozen=True)
class ClosedPlay:
    """An identified passage that ended at a soft boundary (no gap): corrected later."""

    passage_id: str
    track_id: int
    song_start_at: float | None
    song_start_exact: bool
    closed_at: float  # passage seconds at the soft boundary
