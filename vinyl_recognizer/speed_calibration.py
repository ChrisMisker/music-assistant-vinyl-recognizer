"""
Automatic speed calibration for AudD samples, per live source (MA-independent).

Why: AudD accepts a sample only within a narrow speed window around the upload it matches
(measured 2026-12-04 on 40 samples x 12 speeds: median width 1.0 %, quartiles 0.5-1.5 %, the
centre differing per record from -3.0 to -0.2 %). A turntable a little off speed therefore loses
most AudD answers at a fixed correction of 0 % (this Lenco: 9 of 40 at 0 %, 29 at -1.5 %).

How (simulated on that matrix for turntables needing -4..+4 % more correction: 78-85 % identified
on all of them, estimate within ~0.3 %):
1. Uncalibrated, the first AudD miss of an unknown track starts a SWEEP: the same sample at the
   estimate -/+ 0.5, -/+ 1.0 ... up to +-SWEEP_REACH_PERCENT (the first direction alternates).
2. The first speed that names a song is refined in 0.25 % steps to the edges of its window; the
   centre becomes the estimate. A window of one speed only (no neighbour names the same song) is
   TENTATIVE until a later identification at the estimate confirms it: lone hits are how AudD's
   rare wrong songs looked (4 in 480 requests, all single-speed).
3. Calibrated, ordinary retries try the estimate and its neighbours (AUTO_SPEED_PATTERN), and every
   AudD identification moves the estimate LEARNING_RATE of the way towards the hit's speed, so it
   averages over records (each is mastered a little differently) without extra requests.
A sweep that names nothing (an unknown record, or a turntable more than ~5 % off) counts as dry;
after MAX_DRY_SWEEPS no new sweep starts until DRY_SWEEP_PAUSE_SECONDS have passed.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

SWEEP_STEP_PERCENT = 0.5
SWEEP_REACH_PERCENT = 5.0
EDGE_STEP_PERCENT = 0.25
EDGE_MAX_STEPS = 2  # per side (0.5 %): later identifications refine the centre (user, 2026-12-04)
LEARNING_RATE = 0.3
MAX_DRY_SWEEPS = 2
DRY_SWEEP_PAUSE_SECONDS = 24 * 3600
TENTATIVE_MISSED_TRACKS = 2  # tracks missed at the estimate before a tentative one is dropped
TENTATIVE_MISSED_ATTEMPTS = 3  # misses of one track (estimate, -0.5, +0.5: ~1.5 min) that count it
# A calibrated source whose estimate stops working (another turntable, a changed speed) looks
# just like an obscure record AudD doesn't know. So after SUSPECT_TRACKS unidentified tracks in a
# row nothing is thrown away: the next track recognized LOCALLY (AudD named it before) is sent
# once at the estimate. A hit clears the doubt; a miss starts a sweep on that known track, in
# which only that song counts. A sweep that finds nothing keeps the estimate.
SUSPECT_TRACKS = 3
# Retries of a calibrated source: the estimate itself every third attempt (AudD is not
# deterministic: an identical sample can hit on a second try), then its neighbours on both sides.
AUTO_SPEED_PATTERN = (0.0, -0.5, 0.5, 0.0, -1.0, 1.0)
SWEEP_INTERVAL_SECONDS = 2.0  # between the requests of one sweep: gentle on AudD, fast for us
CALIBRATION_FILENAME = "speed_calibration.json"

UNCALIBRATED = "uncalibrated"
TENTATIVE = "tentative"
CALIBRATED = "calibrated"


@dataclass
class SpeedCalibration:
    """The learned AudD speed correction of one source."""

    estimate: float = 0.0
    state: str = UNCALIBRATED
    sweeps: int = 0
    dry_sweeps: int = 0
    last_dry_sweep_at: float = 0.0  # wall clock (time.time())
    hits: int = 0  # identifications that moved the estimate
    tentative_misses: int = 0
    suspect_tracks: int = 0  # unidentified tracks in a row at a calibrated estimate
    check_due: bool = False  # check the estimate on the next locally recognized track
    history: list[float] = field(default_factory=list)  # last window centres and hit speeds

    @property
    def calibrated(self) -> bool:
        """Whether the estimate is confirmed (no sweep needed)."""
        return self.state == CALIBRATED

    def sweep_allowed(self, now: float) -> bool:
        """Return whether an AudD miss may start a sweep now."""
        if self.state != UNCALIBRATED:
            return False
        if self.dry_sweeps < MAX_DRY_SWEEPS:
            return True
        if now - self.last_dry_sweep_at >= DRY_SWEEP_PAUSE_SECONDS:
            self.dry_sweeps = 0
            return True
        return False

    def sweep_speeds(self) -> list[float]:
        """Return the speeds of a sweep around the estimate, nearest first, alternating sides."""
        first = -1.0 if self.sweeps % 2 == 0 else 1.0
        steps = round(SWEEP_REACH_PERCENT / SWEEP_STEP_PERCENT)
        return [
            round(self.estimate + side * k * SWEEP_STEP_PERCENT, 2)
            for k in range(1, steps + 1)
            for side in (first, -first)
        ]

    def record_dry_sweep(self, now: float) -> None:
        """Record a sweep that named no song at any speed."""
        self.sweeps += 1
        self.dry_sweeps += 1
        self.last_dry_sweep_at = now

    def record_window(self, low: float, high: float) -> None:
        """
        Record AudD's window [low, high] found by a sweep (one speed only: tentative).

        The first window sets the estimate. A check of an estimate that identifications already
        confirmed counts like one more identification (LEARNING_RATE of the way): on 2026-12-05
        one check on Coldplay's quiet intro found -3.20..-2.95 % and replaced -1.95 % learned from
        ten hits, although 13 Coldplay hits in November came at -1.5 %. A real change of the
        turntable's speed still gets there over the next checks and hits.
        """
        self.sweeps += 1
        self.dry_sweeps = 0
        centre = round((low + high) / 2, 3)
        if self.state == CALIBRATED and self.hits > 0:
            self.estimate = round(self.estimate + LEARNING_RATE * (centre - self.estimate), 3)
            self._remember(centre)
            return
        self.estimate = centre
        self.state = CALIBRATED if high > low else TENTATIVE
        self.tentative_misses = 0
        self._remember(self.estimate)

    def record_hit(self, speed: float) -> None:
        """Learn from an AudD identification at this speed (confirms a tentative estimate)."""
        if self.state == UNCALIBRATED:
            return  # the sweep sets the first estimate
        if self.state == TENTATIVE:
            self.state = CALIBRATED
            self.tentative_misses = 0
        self.hits += 1
        self.suspect_tracks = 0
        self.check_due = False
        self.estimate = round(self.estimate + LEARNING_RATE * (speed - self.estimate), 3)
        self._remember(speed)

    def record_missed_track(self) -> str | None:
        """
        Record a track AudD did not identify at the estimate; return what changed, if anything.

        'dropped': a tentative estimate (a lone sweep hit may have been one of AudD's rare wrong
        songs) missed TENTATIVE_MISSED_TRACKS tracks and the source is uncalibrated again.
        'suspect': a calibrated estimate missed SUSPECT_TRACKS tracks in a row; the next
        locally recognized track checks it (see SUSPECT_TRACKS).
        """
        if self.state == TENTATIVE:
            self.tentative_misses += 1
            if self.tentative_misses < TENTATIVE_MISSED_TRACKS:
                return None
            self.state = UNCALIBRATED
            self.tentative_misses = 0
            return "dropped"
        if self.state != CALIBRATED:
            return None
        self.suspect_tracks += 1
        if self.suspect_tracks < SUSPECT_TRACKS or self.check_due:
            return None
        self.check_due = True
        return "suspect"

    def request_check(self) -> bool:
        """Check the estimate on the next locally recognized track (the settings button)."""
        if self.state != CALIBRATED:
            return False
        self.check_due = True
        return True

    def forget(self) -> bool:
        """
        Forget everything learned (the settings button), in place; return whether anything was.

        Back to uncalibrated at 0 %, also when a manual speed is set: the user asks to learn again
        from scratch. check_due: the next track recognized locally (AudD knows it, so its answer
        can be verified) is swept at once; a track AudD misses before that sweeps too. In place,
        because a running session's engine holds this object.
        """
        fresh = SpeedCalibration()
        learned = replace(self, check_due=False) != fresh
        for item in fields(self):
            setattr(self, item.name, getattr(fresh, item.name))
        self.check_due = True
        return learned

    def check_sweep_allowed(self, now: float) -> bool:
        """Return whether a check that missed may sweep (the same daily limit as a new source)."""
        if self.dry_sweeps < MAX_DRY_SWEEPS:
            return True
        if now - self.last_dry_sweep_at >= DRY_SWEEP_PAUSE_SECONDS:
            self.dry_sweeps = 0
            return True
        return False

    def attempt_speed(self, attempt: int) -> float:
        """Return the speed for the n-th ordinary AudD attempt of a passage (1-based)."""
        offset = AUTO_SPEED_PATTERN[(attempt - 1) % len(AUTO_SPEED_PATTERN)]
        return round(self.estimate + offset, 3)

    def _remember(self, value: float) -> None:
        self.history = [*self.history[-19:], round(value, 3)]

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        return asdict(self)

    @classmethod
    def from_json(cls, data: Any) -> SpeedCalibration:
        """Build from stored JSON; anything unusable gives a fresh, uncalibrated source."""
        if not isinstance(data, dict):
            return cls()
        known = {f: data[f] for f in cls.__dataclass_fields__ if f in data}
        try:
            result = cls(**known)
        except TypeError:
            return cls()
        if result.state not in (UNCALIBRATED, TENTATIVE, CALIBRATED) or not _finite(
            result.estimate
        ):
            return cls()
        return result


def start_from_setting(manual_percent: float) -> SpeedCalibration:
    """
    Return the first calibration of a source, before anything was learned.

    A correction the user set (non-zero) is taken as calibrated: it worked for them, so no sweep
    is spent; learning refines it. Zero (the default) means: find it.
    """
    if manual_percent:
        return SpeedCalibration(estimate=manual_percent, state=CALIBRATED)
    return SpeedCalibration()


def _finite(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def load_calibrations(path: Path) -> dict[str, SpeedCalibration]:
    """Read all sources' calibrations; a missing or damaged file gives none (blocking I/O)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError, ValueError, OSError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(key): SpeedCalibration.from_json(value) for key, value in data.items()}


def save_calibration(path: Path, key: str, calibration: SpeedCalibration) -> None:
    """Store one source's calibration next to the others, atomically (blocking I/O)."""
    data = {k: v.to_json() for k, v in load_calibrations(path).items()}
    data[key] = calibration.to_json()
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def wall_clock() -> float:
    """Return the wall clock (seconds), injectable in tests."""
    return time.time()


def edge_speeds(hit: float, direction: int) -> Iterator[float]:
    """Yield the speeds beyond a hit, outwards in EDGE_STEP_PERCENT steps."""
    for k in range(1, EDGE_MAX_STEPS + 1):
        yield round(hit + direction * k * EDGE_STEP_PERCENT, 3)
