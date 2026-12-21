"""
Automatic silence detection: learn a source's noise floor (MA-independent).

Why: the fixed thresholds (silence <= -45, music again >= -35 dBFS) sit only 3-4 dB above the noise
of the turntable they were tuned on (-48.6 dBFS between tracks). Simulated on 48 h of its
recordings (862 gaps, docs/measurements/2026-12-04-gaps), another setup breaks them: a source 12-20
dB quieter gave 156-260 false gaps, one 6 dB louder found 25 % of the gaps, one with more noise
(-45/-40 dBFS) found 5/3 %. Comparing with the music level instead (as other recognizers do) found
only 57-79 % on the original: fade-outs and quiet records. Thresholds relative to a LEARNED noise
floor (floor + SILENCE_ABOVE_FLOOR_DB / + RESUME_ABOVE_FLOOR_DB) found 97-100 % everywhere, with the
original unchanged (100 %, no false gap); only heavy noise keeps a few false gaps (quiet music sinks
into it). An extra music-relative condition did not help (measured).

What counts as a measurement of the floor: a quiet run BETWEEN music (a gap between tracks, the
run-in groove), at least BELOW_MUSIC_DB below the median of the last MUSIC_HISTORY_CHUNKS music
chunks, MIN_RUN_SECONDS..MAX_RUN_SECONDS long, ended by music and free of digital zeros, whose
SETTLED END is flat: the chunks from the first one within FLAT_DB of the run's minimum (a gap often
starts in the previous track's fade-out) up to the last but one. Longer silences are ignored: a
lifted arm or an idle source can be far quieter than the groove.
The floor is the LOWEST group of measurements that agree within AGREE_DB (at least MIN_RUNS and
AGREE_SHARE of the last MAX_RUNS): a quiet, flat part inside a song is never quieter than the groove
noise under it, so it cannot lift the floor, and a few lifted-arm runs below it cannot pull it down
once enough gaps were measured. Until then the default thresholds apply.
Why the settled end and the lowest group (2026-12-04, after a regression replay): measuring whole
runs, real gaps mostly failed the flatness test (fades) while a flat quiet intro (-31 dBFS under
music at -13) was measured five times in a row, so a new installation's first loud record learned
-34 instead of -48.5 dBFS and cut tracks in the middle. With a fresh learner per recording session
(85 sessions): learned in 51 (was 15), after a median 12 min (was 22), never more than 3 dB off.

A quiet source before the floor is learned (GitHub issue #1, 2026-12-20: music around -40 dBFS): the
defaults took 65 % of its music for silence (at -45 dBFS music: 97 %) and found 38 % of the gaps, so
the first sides showed Silence. Until learned, the floor is therefore no higher than the median of
the music of the last QUIET_MUSIC_CHUNKS chunks minus QUIET_MUSIC_MARGIN_DB, and never below the
quietest chunk of that time (the QUIETEST_RANK-th quietest above QUIETEST_IGNORED_DBFS: in the
regression a single -107.7 dBFS chunk as a stream started made the groove noise "music", the floor
-75 and AudD was asked about the run-in groove). Music there = chunks at least
MUSIC_ABOVE_QUIETEST_DB above the quietest one (at least MIN_QUIET_MUSIC_CHUNKS of them): an idle source before the needle goes down must not
count as music, or its own noise becomes "music" and nothing is silence any more (a first version
took every chunk: with 2 min idle at the start, 65 % of the silence before learning was called music).
Simulated (docs/measurements/2026-12-20-quiet-source/variants_floor.py, mode robust3) on the traces,
before learning, with no / 2 min idle at the start: 20 dB quieter: music taken for silence 65 % ->
11 / 6.3 %, silence taken for music 0 / 1.4 %, gaps found 38 / 40 % -> 90 / 89 %; 10 dB quieter:
gaps 89 / 87 % -> 95 / 92 %; original level: as the defaults (100 %, no silence taken for music)
without idle, 98 % with 2 min idle. After learning nothing changes. (The 5th or 10th quietest
chunk: worse on quiet sources.) A 30 s median followed fade-outs and quiet intros down; a margin of 22 or 28 dB
was worse on one side or the other.
"""

from __future__ import annotations

import bisect
import json
import math
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

DEFAULT_FLOOR_DBFS = -49.0  # gives exactly the old fixed thresholds -45 / -35
SILENCE_ABOVE_FLOOR_DB = 4.0
RESUME_ABOVE_FLOOR_DB = 14.0
MIN_RUN_SECONDS = 2.0
MAX_RUN_SECONDS = 30.0
FLAT_DB = 3.0  # settled end of a run: within this of the run's minimum, and flat within it
BELOW_MUSIC_DB = 15.0
QUIET_CEILING_DBFS = -30.0  # never learn audio louder than this as a floor
MUSIC_HISTORY_CHUNKS = 30
MIN_MUSIC_CHUNKS = 10
MAX_RUNS = 50
MIN_RUNS = 3  # agreeing measurements before the floor is used
AGREE_DB = 3.0
AGREE_SHARE = 0.2  # ... and at least this share of the stored ones
QUIET_MUSIC_CHUNKS = 600  # until learned: the music of the last ~10 min sets the start floor ...
MIN_QUIET_MUSIC_CHUNKS = 30
QUIET_MUSIC_MARGIN_DB = 25.0  # ... this far below its median, never above DEFAULT_FLOOR_DBFS
MUSIC_ABOVE_QUIETEST_DB = 15.0  # music there: this far above the quietest chunk of that time
QUIETEST_RANK = 3  # "quietest" = the 3rd quietest chunk: one odd chunk must not set it
QUIETEST_IGNORED_DBFS = -100.0  # and never a near-digital-silence chunk (a stream starting up)
LOWEST_FLOOR_DBFS = -90.0
DROPOUT_LEVEL_DBFS = -119.0  # digital zeros (pcm_dbfs gives -120): a dropout, not groove noise
NOISE_FLOOR_FILENAME = "noise_floor.json"


@dataclass
class NoiseFloor:
    """The learned noise floor of one source: stored measurements plus the live run state."""

    runs: list[float] = field(default_factory=list)  # median level of each measured quiet run
    _music: list[float] = field(default_factory=list, repr=False)
    _run: list[float] = field(default_factory=list, repr=False)
    _run_seconds: float = field(default=0.0, repr=False)
    # until learned: the levels of the last QUIET_MUSIC_CHUNKS (no dropouts), in arrival order and sorted
    _recent: deque[float] = field(default_factory=deque, repr=False)
    _recent_sorted: list[float] = field(default_factory=list, repr=False)

    @property
    def learned(self) -> float | None:
        """Return the learned floor in dBFS, or None while too few runs agree."""
        runs = sorted(self.runs[-MAX_RUNS:])
        needed = max(MIN_RUNS, AGREE_SHARE * len(runs))
        for i, lowest in enumerate(runs):
            group = [run for run in runs[i:] if run <= lowest + AGREE_DB]
            if len(group) >= needed:
                return round(statistics.median(group), 1)
        return None

    @property
    def start_floor(self) -> float:
        """Return the floor used until learned: the default, lower for quiet music."""
        ordered = self._recent_sorted
        if len(ordered) < QUIETEST_RANK:
            return DEFAULT_FLOOR_DBFS
        quietest = ordered[QUIETEST_RANK - 1]
        first = bisect.bisect_right(ordered, quietest + MUSIC_ABOVE_QUIETEST_DB)
        music = len(ordered) - first
        if music < MIN_QUIET_MUSIC_CHUNKS:
            return DEFAULT_FLOOR_DBFS
        middle = first + music // 2
        median = ordered[middle] if music % 2 else (ordered[middle - 1] + ordered[middle]) / 2
        return min(DEFAULT_FLOOR_DBFS, max(median - QUIET_MUSIC_MARGIN_DB, quietest))

    @property
    def floor(self) -> float:
        """Return the floor the thresholds are based on (the start floor until learned)."""
        learned = self.learned
        return self.start_floor if learned is None else learned

    @property
    def silence_dbfs(self) -> float:
        """Return the level at or below which audio counts towards a gap."""
        return self.floor + SILENCE_ABOVE_FLOOR_DB

    @property
    def resume_dbfs(self) -> float:
        """Return the level at or above which audio ends a gap."""
        return self.floor + RESUME_ABOVE_FLOOR_DB

    def feed(self, level_dbfs: float, chunk_seconds: float) -> bool:
        """Feed one chunk level; return True when it completed a new measurement (cheap)."""
        if level_dbfs <= DROPOUT_LEVEL_DBFS:
            self._reset_run()  # a dropout inside the run: not groove noise
            return False
        if level_dbfs > QUIETEST_IGNORED_DBFS:
            self._remember_level(level_dbfs)
        music = self._music
        if len(music) >= MIN_MUSIC_CHUNKS:
            reference = statistics.median(music)
            if level_dbfs <= min(reference - BELOW_MUSIC_DB, QUIET_CEILING_DBFS):
                self._run.append(level_dbfs)
                self._run_seconds += chunk_seconds
                return False
        measured = self._finish_run()
        music.append(level_dbfs)
        if len(music) > MUSIC_HISTORY_CHUNKS:
            del music[0]
        return measured

    def _remember_level(self, level_dbfs: float) -> None:
        """Keep the recent levels sorted (incremental: no re-sort per chunk)."""
        recent, ordered = self._recent, self._recent_sorted
        recent.append(level_dbfs)
        bisect.insort(ordered, level_dbfs)
        if len(recent) > QUIET_MUSIC_CHUNKS:
            del ordered[bisect.bisect_left(ordered, recent.popleft())]

    def _finish_run(self) -> bool:
        """Music after a quiet run: keep the run's level when it was a flat gap of a sane length."""
        run, seconds = self._run, self._run_seconds
        self._reset_run()
        if not run or not MIN_RUN_SECONDS <= seconds <= MAX_RUN_SECONDS:
            return False
        lowest = min(run)
        start = next(i for i, level in enumerate(run) if level <= lowest + FLAT_DB)
        core = run[start:]
        core = core[:-1] if len(core) > 2 else core  # the last chunk may straddle the music
        if len(core) < 2 or max(core) - min(core) > FLAT_DB:
            return False
        self.runs = [*self.runs[-(MAX_RUNS - 1) :], round(statistics.median(core), 2)]
        return True

    def _reset_run(self) -> None:
        self._run, self._run_seconds = [], 0.0

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-safe dict (only the measurements)."""
        return {"runs": list(self.runs)}

    @classmethod
    def from_json(cls, data: Any) -> NoiseFloor:
        """Build from stored JSON; anything unusable is skipped (worst case: learn again)."""
        if not isinstance(data, dict) or not isinstance(data.get("runs"), list):
            return cls()
        runs = [
            float(run)
            for run in data["runs"]
            if _finite(run) and LOWEST_FLOOR_DBFS <= run <= QUIET_CEILING_DBFS
        ]
        return cls(runs=runs[-MAX_RUNS:])

    def snapshot(self) -> NoiseFloor:
        """Return a copy of the measurements (the engine keeps feeding this one)."""
        return NoiseFloor(runs=list(self.runs))


def _finite(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def load_noise_floors(path: Path) -> dict[str, NoiseFloor]:
    """Read all sources' noise floors; a missing or damaged file gives none (blocking I/O)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError, ValueError, OSError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(key): NoiseFloor.from_json(value) for key, value in data.items()}


def save_noise_floor(path: Path, key: str, noise_floor: NoiseFloor) -> None:
    """Store one source's noise floor next to the others, atomically (blocking I/O)."""
    data = {k: v.to_json() for k, v in load_noise_floors(path).items()}
    data[key] = noise_floor.to_json()
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)
