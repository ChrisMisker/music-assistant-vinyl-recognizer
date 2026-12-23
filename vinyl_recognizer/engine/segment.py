"""
Segment: where a piece of music starts and ends.

The gap detector (silence closes a passage, music opens one).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..noise_floor import NoiseFloor


@dataclass(frozen=True)
class GapSettings:
    """Silence detection thresholds (validated on the real Sendspin turntable setup)."""

    silence_dbfs: float = -45.0
    resume_dbfs: float = -35.0
    min_gap_seconds: float = 2.0


class GapEvent(Enum):
    """Transition reported by GapDetector."""

    GAP = "gap"
    RESUME = "resume"


class GapDetector:
    """Hysteresis silence detector over chunk levels."""

    def __init__(self, settings: GapSettings, noise_floor: NoiseFloor | None = None) -> None:
        """Start outside a gap; with noise_floor its thresholds replace the fixed ones."""
        self.settings = settings
        self.noise_floor = noise_floor
        self.in_gap = False
        self.silence_seconds = 0.0
        # in a gap: how long the level has been above silence (but below resume) without
        # dropping back: a quiet intro of the next song (2026-12-10, Percy Sledge Sudden Stop: the
        # passage opened 25 s into the song). Kept after a resume until the next gap.
        self.intro_seconds = 0.0

    @property
    def silence_dbfs(self) -> float:
        """Return the level at or below which audio counts towards a gap."""
        if self.noise_floor is not None:
            return self.noise_floor.silence_dbfs
        return self.settings.silence_dbfs

    @property
    def resume_dbfs(self) -> float:
        """Return the level at or above which audio ends a gap."""
        if self.noise_floor is not None:
            return self.noise_floor.resume_dbfs
        return self.settings.resume_dbfs

    def update(self, level_dbfs: float, chunk_seconds: float) -> GapEvent | None:
        """Feed one chunk level; return a transition if one happened."""
        if level_dbfs <= self.silence_dbfs:
            self.silence_seconds += chunk_seconds
            self.intro_seconds = 0.0
            if not self.in_gap and self.silence_seconds >= self.settings.min_gap_seconds:
                self.in_gap = True
                return GapEvent.GAP
            return None
        if self.in_gap and level_dbfs < self.resume_dbfs:
            self.intro_seconds += chunk_seconds
        if level_dbfs >= self.resume_dbfs:
            self.silence_seconds = 0.0
            if self.in_gap:
                self.in_gap = False
                return GapEvent.RESUME
        elif not self.in_gap:
            # In-between level while playing: a quiet moment, not silence.
            self.silence_seconds = 0.0
        return None
