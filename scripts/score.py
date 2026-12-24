"""
Score a replay per question against a recording's truth.json (from shazam_truth.py).

    uv run python scripts/replay_recording.py debug-recordings/<ts> --service shazam > replay.log
    uv run python scripts/score.py debug-recordings/<ts> replay.log [--details]

A measurement tool for the 0.3 engine work (docs/measurements/2026-12-21-rule-inventory), not part
of the provider. The regression so far asks one thing per passage: was the name right? The engine
answers more questions, one per part of the planned design, and each gets its own score here:

  segment   every song's music start found as a passage start (within 5 s), found late (the
            song's first passage started up to 30 s into its music: a quiet intro), or missed;
            passages that start in the middle of a song's music (a split)
  song      the song named right (time from its music start), named wrong, or never named
  timeline  the song start the engine settled on (its last "Expected end ... song started at"),
            against Shazam's: within 3 s, further off, or never placed
  play      entries on the Played page per song: exactly one is right (parts of one play that the
            engine joined count once)

The record part (record, side, next track) needs a truth per song that Shazam cannot give; it is
scored once truth.json carries it. A song in truth.json counts only when Shazam named it with at least
two samples ("weak" ones are left out), and its position only when the samples agreed on the song
start; music nobody named is left out of every score.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shazam_truth import base_title
from vote_report import Passage, parse

from vinyl_recognizer.database import track_key

BOUNDARY_SECONDS = 5.0
# a first passage start this far into a song's music is a late start, not a split
LATE_SECONDS = 30.0
# Shazam's song starts lie ~2 s before the measured music start (its offset; 2026-12-21, 5 songs),
# so an engine that assumes the song started with the passage is ~2 s "late": tolerated
POSITION_SECONDS = 5.0
_TIMING = re.compile(
    r"Expected end of .+? at -?\d+s \(song started at (-?\d+)s, duration \d+s\) \(passage (\w{8})\)"
)


@dataclass
class TruthSong:
    """One play from truth.json."""

    title: str
    song_start: datetime
    music_from: datetime
    music_to: datetime
    start_known: bool = True  # False: Shazam's samples disagreed on the song start (another edit)
    # every name that counts as right: Shazam's other names for it and, added by hand, the record's
    # own title (a prediction is named from Discogs: "Three Kisses Of Love" for Shazam's
    # "The Three Kisses of Love / Night and Day")
    aliases: tuple[str, ...] = ()

    def named(self, label: str, same: Any) -> bool:
        """Return whether label names this song."""
        return any(same(label, name) for name in (self.title, *self.aliases))


@dataclass
class SongScore:
    """How the replay did on one song, per question."""

    song: TruthSong
    boundary_found: bool = False
    late_by: float | None = None  # the song's first passage started this many seconds late
    splits: int = 0
    named_after: float | None = None  # seconds from its music start
    wrong_names: list[str] = field(default_factory=list)
    position_error: float | None = None  # engine's song start - truth's, seconds
    entries: int = 0  # Played page entries for this song


def load_truth(folder: Path) -> list[TruthSong]:
    """Return the songs of truth.json, all sessions, in order."""
    truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    return [
        TruthSong(
            title=song["title"],
            song_start=datetime.fromisoformat(song["song_start"]),
            music_from=datetime.fromisoformat(song["music_from"]),
            music_to=datetime.fromisoformat(song["music_to"]),
            start_known=not song.get("start_uncertain", False),
            aliases=tuple(song.get("names", [])) + tuple(song.get("aliases", [])),
        )
        for session in truth["sessions"]
        for song in session.get("songs", [])
        if not song.get("weak", False)  # named by one sample only: not trusted as truth
    ]


def song_starts(lines: list[str]) -> dict[str, float]:
    """Return per passage id the last song start the engine set (seconds from passage start)."""
    starts: dict[str, float] = {}
    for line in lines:
        if found := _TIMING.search(line):
            starts[found.group(2)] = float(found.group(1))
    return starts


def _same(a: str, b: str) -> bool:
    def key(label: str) -> str:
        artist, _, title = label.partition(" - ")
        return track_key({"artist": artist, "title": title or artist})

    return key(a) == key(b) or base_title(a) == base_title(b)


def _overlap(passage: Passage, song: TruthSong) -> float:
    end = passage.started + timedelta(seconds=passage.seconds or 0)
    first = max(passage.started, song.music_from)
    last = min(end, song.music_to)
    return max(0.0, (last - first).total_seconds())


def _close_open(passages: list[Passage]) -> None:
    """
    Give a passage still open when its session ended a length: up to the next passage.

    A replay logs no close when a session stops; the last passage of a recording runs on
    (2026-12-22: Coldplay - Oceans, named after 8 s, counted as not named).
    """
    for passage, after in zip(passages, [*passages[1:], None], strict=True):
        if passage.seconds is None:
            end = after.started if after is not None else passage.started + timedelta(hours=1)
            passage.seconds = int((end - passage.started).total_seconds())


def _score_segment(result: SongScore, passages: list[Passage], quiet_from: datetime) -> None:
    """
    Fill in where the replay opened and split this song's music.

    A passage opening in the quiet before the song counts as found: a soft intro the truth's
    level threshold put after the real start (2026-12-22, Separate Lives).
    """
    song = result.song
    margin = timedelta(seconds=BOUNDARY_SECONDS)
    result.boundary_found = any(
        abs(p.started - song.music_from) <= margin or quiet_from <= p.started <= song.music_from
        for p in passages
    )
    inside = [p for p in passages if song.music_from + margin < p.started < song.music_to - margin]
    late = timedelta(seconds=LATE_SECONDS)
    if not result.boundary_found and inside and inside[0].started < song.music_from + late:
        result.late_by = (inside[0].started - song.music_from).total_seconds()
        inside = inside[1:]  # that passage opened the song (late), it did not split it
    result.splits = len(inside)


def _quiet_from(song: TruthSong, previous_end: datetime | None) -> datetime:
    """Return where the quiet before this song may begin (the previous song's end, max 30 s)."""
    quiet_from = song.music_from - timedelta(seconds=LATE_SECONDS)
    if previous_end is not None and quiet_from < previous_end <= song.music_from:
        return previous_end
    return quiet_from


def score(lines: list[str], songs: list[TruthSong], same: Any = _same) -> list[SongScore]:
    """Score every truth song against the replay's passages."""
    passages, _versions = parse(lines)
    passages = sorted(passages, key=lambda p: p.started)
    _close_open(passages)
    starts = song_starts(lines)
    scores = []
    previous_end: datetime | None = None
    for song in songs:
        result = SongScore(song)
        _score_segment(result, passages, _quiet_from(song, previous_end))
        previous_end = song.music_to
        mine = [p for p in passages if _overlap(p, song) > BOUNDARY_SECONDS]
        for p in mine:
            name = _shown(p)
            if name is None:
                continue
            length = p.seconds or 0
            if not song.named(name, same):
                if _overlap(p, song) * 2 >= length:  # mostly this song's music: a wrong name
                    result.wrong_names.append(name)
                continue
            if p.joins is None:
                result.entries += 1
            named = (p.started - song.music_from).total_seconds() + (p.after or 0)
            if result.named_after is None or named < result.named_after:
                result.named_after = max(0.0, named)
            if p.passage_id in starts and song.start_known:
                engine_start = p.started + timedelta(seconds=starts[p.passage_id])
                result.position_error = (engine_start - song.song_start).total_seconds()
        if not any((name := _shown(p)) and song.named(name, same) for p in mine):
            result.entries += sum(1 for p in mine if p.track is None and p.joins is None)
        scores.append(result)
    return scores


def _shown(passage: Passage) -> str | None:
    """Return the name a passage showed last: the record's names once it was found on a record."""
    return passage.shown or passage.track


def totals(scores: list[SongScore]) -> dict[str, Any]:
    """Return the per-question totals."""
    named = [s.named_after for s in scores if s.named_after is not None]
    placed = [s.position_error for s in scores if s.position_error is not None]
    return {
        "songs": len(scores),
        "segment_found": sum(s.boundary_found for s in scores),
        "segment_late": sum(1 for s in scores if s.late_by is not None),
        "segment_splits": sum(s.splits for s in scores),
        "song_named": len(named),
        "song_wrong": sum(1 for s in scores if s.wrong_names),
        "song_median_s": round(statistics.median(named), 1) if named else None,
        "timeline_ok": sum(1 for e in placed if abs(e) <= POSITION_SECONDS),
        "timeline_off": sum(1 for e in placed if abs(e) > POSITION_SECONDS),
        "play_exact": sum(1 for s in scores if s.entries == 1),
        "play_extra": sum(max(0, s.entries - 1) for s in scores),
    }


def describe(result: SongScore) -> str:
    """Return one line about one song."""
    s = result
    parts = [f"{s.song.music_from:%H:%M:%S} {s.song.title[:45]:45}"]
    if s.boundary_found:
        parts.append("bound ok")
    elif s.late_by is not None:
        parts.append(f"bound LATE {s.late_by:.0f}s")
    else:
        parts.append("bound MISSED")
    if s.splits:
        parts.append(f"{s.splits} split")
    parts.append(f"named @{s.named_after:.0f}s" if s.named_after is not None else "NOT NAMED")
    if s.wrong_names:
        parts.append(f"WRONG {', '.join(n[:30] for n in s.wrong_names)}")
    if s.position_error is not None:
        flag = "" if abs(s.position_error) <= POSITION_SECONDS else " OFF"
        parts.append(f"pos {s.position_error:+.0f}s{flag}")
    parts.append(f"{s.entries} entr{'y' if s.entries == 1 else 'ies'}")
    return " | ".join(parts)


def main() -> None:
    """Print the per-question totals (and per song with --details)."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path, help="recording folder with truth.json")
    parser.add_argument("log", type=Path, help="the replay's output")
    parser.add_argument("--details", action="store_true", help="one line per song")
    args = parser.parse_args()
    lines = args.log.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    scores = score(lines, load_truth(args.folder))
    if args.details:
        for result in scores:
            print(describe(result))
    print(json.dumps(totals(scores)))


if __name__ == "__main__":
    main()
