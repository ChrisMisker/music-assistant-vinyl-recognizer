"""
Score saved regression runs on the recordings whose truth.json is checked by hand: one table.

    uv run python scripts/scorecard.py debug-recordings/regression/<run>.json [<run>.json ...]

A measurement tool for the 0.3 engine work, not part of the provider. Each run must have been made
with --keep-logs (its <run>.logs folder holds one replay log per recording); score.py scores each
log against the recording's truth.json, per question (segment, song, timeline, play). Only checked
truths count (`"checked": true`, set after a hand check), so runs are compared on the same songs; a
run that lacks a checked folder's log is marked with the number of folders it was scored on.

Columns: songs, found (music start found as a passage start), late (found within 30 s), splits
(passages starting inside a song), named, wrong (another name shown), pos ok / pos off (the settled
song start within 5 s of Shazam's, or further), exact (exactly one Played entry), extra (more).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from score import load_truth, score, totals

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = {
    "songs": "songs",
    "segment_found": "found",
    "segment_late": "late",
    "segment_splits": "splits",
    "song_named": "named",
    "song_wrong": "wrong",
    "timeline_ok": "pos ok",
    "timeline_off": "pos off",
    "play_exact": "exact",
    "play_extra": "extra",
}


def checked(recordings: Path, name: str) -> bool:
    """Return whether the recording has a truth.json checked by hand."""
    path = recordings / name / "truth.json"
    return path.exists() and bool(json.loads(path.read_text(encoding="utf-8")).get("checked"))


def score_run(run: Path, recordings: Path) -> tuple[dict[str, int], int, int]:
    """Return (summed totals, folders scored, checked folders of the run) for one saved run."""
    logs = run.with_suffix(".logs")
    folders = json.loads(run.read_text(encoding="utf-8"))["folders"]
    sums = dict.fromkeys(COLUMNS, 0)
    scored = wanted = 0
    for name in folders:
        if not checked(recordings, name):
            continue
        wanted += 1
        log = logs / f"{name}.log"
        if not log.exists():
            continue
        scored += 1
        found: dict[str, Any] = totals(
            score(log.read_text(encoding="utf-8").splitlines(), load_truth(recordings / name))
        )
        for key in COLUMNS:
            sums[key] += int(found.get(key, 0))
    return sums, scored, wanted


def label(run: Path) -> str:
    """Return a short label: the commit and the run's tag (what follows the commit in its name)."""
    parts = run.stem.split("-")[2:]
    for noise in ("discogs", "library", "shazam"):
        if noise in parts:
            parts.remove(noise)
    return "-".join(parts)


def main() -> None:
    """Print one row per run."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "runs", type=Path, nargs="+", help="saved runs (.json) made with --keep-logs"
    )
    parser.add_argument("--recordings", type=Path, default=ROOT / "debug-recordings")
    args = parser.parse_args()
    width = max(len(label(run)) for run in args.runs) + 2
    print(f"{'run':{width}}{'n':>4}" + "".join(f"{title:>8}" for title in COLUMNS.values()))
    for run in args.runs:
        sums, scored, wanted = score_run(run, args.recordings)
        count = f"{scored}" if scored == wanted else f"{scored}/{wanted}"
        print(f"{label(run):{width}}{count:>4}" + "".join(f"{sums[key]:8d}" for key in COLUMNS))


if __name__ == "__main__":
    main()
