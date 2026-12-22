"""
Make a truth file for a recording from Shazam and the audio itself, independent of the engine.

    uv run python scripts/shazam_truth.py debug-recordings/<ts> [...] [--every 20] [--plan]

A measurement tool for the 0.3 engine work (docs/measurements/2026-12-21-rule-inventory), not part
of the provider. The regression's usual truth is the live log, i.e. what the engine itself decided
then (its mistakes look like truth, and it says nothing about where a song started or ended).
This script asks Shazam about 12 s samples spread over all the music of a recording and measures
the quiet gaps from the audio level, then writes <folder>/truth.json:

  gaps   every stretch of >= 1.5 s below the recording's own quiet level (the noise floor + 6 dB)
  songs  one entry per play: the song, where it started in the recording (song_start: from
         Shazam's offset, so a needle drop starts before the music does), where its music began
         and ended, how it ended (gap or the next song, gapless), Apple's length, and how many
         samples named it
  music  stretches of music Shazam named nothing in

Samples: one starting 1 s into every stretch of music (Shazam knows the start of a song), then one
every --every seconds; a sample never contains a gap. The answers are cached in
<folder>/shazam_cache.jsonl (shazam_cache.py), so a rerun sends nothing new. --plan only counts.

The file says "checked": false. It is a draft: look at songs with few samples, songs that change
without a gap, and unnamed music, correct them by hand, then set "checked": true. A checked file is
never overwritten (--force does).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from itertools import groupby, pairwise
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from replay_recording import SEGMENT_SUFFIXES, SHAZAM_CACHE, _segment_chunks, _segment_format
from shazam_cache import CachedShazam

from vinyl_recognizer.database import track_key
from vinyl_recognizer.fingerprints import PcmFormat, pcm_to_wav
from vinyl_recognizer.recognition import NoMatch, RecognitionError

FRAME_SECONDS = 0.25  # level resolution
GAP_SECONDS = 1.5  # shorter quiet stretches are part of the music
QUIET_ABOVE_FLOOR_DB = 6.0
QUIET_AT_MOST_DBFS = -40.0  # a recording without any gap: its 5th percentile is music, not quiet
MIN_MUSIC_SECONDS = 8.0  # shorter music between gaps (a click, a cough) is ignored
SAMPLE_SECONDS = 12.0
MIN_SAMPLES = 2  # a song named by one sample only is marked weak (Shazam's lone mistakes)
MAX_FAILURES_IN_A_ROW = 3  # then the rest of the session is left for a rerun
SAME_PLAY_SECONDS = 8.0  # song starts of one play agree within this (speed, Shazam's resolution)


@dataclass
class Session:
    """One recording session: its start, format and mono samples."""

    started: datetime
    rate: int
    mono: np.ndarray  # int16

    @property
    def seconds(self) -> float:
        """Return the session's length in seconds."""
        return len(self.mono) / self.rate

    def at(self, second: float) -> str:
        """Return the wall-clock time of a recording second (ISO, milliseconds)."""
        return (self.started + timedelta(seconds=second)).isoformat(timespec="milliseconds")


@dataclass
class Song:
    """One play as Shazam names it."""

    title: str
    song_start: float  # recording seconds (may lie before music_from: a needle drop)
    music_from: float
    music_to: float
    ended_by: str  # "gap", "next song" (gapless) or "recording end"
    apple_length: float | None
    samples: int
    start_spread: float  # seconds between the earliest and latest song start of its samples
    first_sample: float  # recording seconds where its first naming sample starts
    last_sample: float  # ... and where its last one ends
    span: int  # index of the stretch of music it starts in
    names: list[str] = field(default_factory=list)  # every name Shazam gave (editions)


def load_session(files: list[Path]) -> Session:
    """Read a session's segments as one mono int16 signal."""
    rate, channels = _segment_format(files[0])
    parts = []
    for path in files:
        for chunk in _segment_chunks(path, rate * 60):
            frames = np.frombuffer(chunk, dtype="<i2").reshape(-1, channels)
            parts.append(frames.mean(axis=1).astype(np.int16))
    started = datetime.strptime(files[0].name[:15], "%Y%m%d-%H%M%S")  # noqa: DTZ007
    return Session(started, rate, np.concatenate(parts))


def levels(session: Session) -> np.ndarray:
    """Return the dBFS of every FRAME_SECONDS frame."""
    step = int(session.rate * FRAME_SECONDS)
    usable = len(session.mono) // step * step
    frames = session.mono[:usable].astype(np.float64).reshape(-1, step) / 32768.0
    rms = np.sqrt(np.mean(frames**2, axis=1))
    db: np.ndarray = 20 * np.log10(np.maximum(rms, 1e-7))
    return db


def music_spans(
    db: np.ndarray,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], float]:
    """Return (music spans, gaps, quiet level) in recording seconds."""
    floor = float(np.percentile(db, 5))
    quiet = db < min(floor + QUIET_ABOVE_FLOOR_DB, QUIET_AT_MOST_DBFS)
    gaps = []
    for value, run in groupby(enumerate(quiet), key=lambda item: item[1]):
        frames = [i for i, _ in run]
        if value and len(frames) * FRAME_SECONDS >= GAP_SECONDS:
            gaps.append((frames[0] * FRAME_SECONDS, (frames[-1] + 1) * FRAME_SECONDS))
    edges = [0.0, *[edge for gap in gaps for edge in gap], len(db) * FRAME_SECONDS]
    spans = [
        (edges[i], edges[i + 1])
        for i in range(0, len(edges), 2)
        if edges[i + 1] - edges[i] >= MIN_MUSIC_SECONDS
    ]
    return spans, gaps, min(floor + QUIET_ABOVE_FLOOR_DB, QUIET_AT_MOST_DBFS)


def sample_starts(spans: list[tuple[float, float]], every: float) -> list[float]:
    """Return the recording seconds where samples start: 1 s into each span, then every N s."""
    starts = []
    for begin, end in spans:
        at = begin + 1.0
        while at + SAMPLE_SECONDS <= end:
            starts.append(at)
            at += every
    return starts


async def ask(session: Session, starts: list[float], shazam: CachedShazam) -> list[dict[str, Any]]:
    """Return Shazam's answer per sample start (None for no match)."""
    fmt = PcmFormat(session.rate, 1, 2, "s16le")
    answers: list[dict[str, Any]] = []
    failures = 0
    for start in starts:
        if failures >= MAX_FAILURES_IN_A_ROW:
            answers.append({"start": start, "answer": None, "failed": True})
            continue
        first = int(start * session.rate)
        pcm = session.mono[first : first + int(SAMPLE_SECONDS * session.rate)].tobytes()
        try:
            result = await shazam.recognize(pcm_to_wav(pcm, fmt), at=session.at(start))
        except RecognitionError as err:
            print(f"  {session.at(start)}: {err} (not cached; rerun later)", file=sys.stderr)
            failures += 1
            answers.append({"start": start, "answer": None, "failed": True})
            continue
        failures = 0
        answers.append({"start": start, "answer": None if isinstance(result, NoMatch) else result})
    return answers


def songs_from(
    answers: list[dict[str, Any]], spans: list[tuple[float, float]], end: float
) -> list[Song]:
    """
    Group consecutive samples naming the same song into plays.

    One stretch of music naming one song is one play, even when its samples disagree on the song
    start (Shazam matched another edit: 2026-12-21, Time Passages' samples 11 s apart and 18-29 s
    before the music). Across a gap the same song is one play only when the song starts agree (a
    needle lifted and put back). A single sample naming another song between two that agree is
    dropped as Shazam's mistake, also when a gap lies on one side of it (2026-12-22: one sample
    named a study playlist inside Foreigner Suite and split the suite in two).
    """
    hits = []
    for item in answers:
        answer = item["answer"]
        if answer is None or answer.get("timecode_seconds") is None:
            continue
        label = f"{answer['artist']} - {answer['title']}"
        song_start = item["start"] + SAMPLE_SECONDS - float(answer["timecode_seconds"])
        where = next((i for i, (b, e) in enumerate(spans) if b <= item["start"] < e), -1)
        hits.append((item["start"], label, song_start, answer.get("duration_seconds"), where))
    hits = [
        hit
        for i, hit in enumerate(hits)
        if not (
            0 < i < len(hits) - 1
            and hit[4] in {hits[i - 1][4], hits[i + 1][4]}
            and _same_song(hits[i - 1][1], hits[i + 1][1])
            and not _same_song(hits[i - 1][1], hit[1])
        )
    ]
    plays = _group(hits)
    covered = {
        id(hit) for i, play in enumerate(plays) if _inside_neighbour(plays, i) for hit in play
    }
    plays = _group([hit for hit in hits if id(hit) not in covered])
    songs = []
    for play in plays:
        names = [hit[1] for hit in play]
        starts = [hit[2] for hit in play]
        span = spans[play[0][4]] if play[0][4] >= 0 else (play[0][0], end)
        songs.append(
            Song(
                title=statistics.mode(names),
                song_start=round(statistics.median(starts), 1),
                music_from=span[0],
                music_to=spans[play[-1][4]][1] if play[-1][4] >= 0 else end,
                ended_by="gap" if span[1] < end - 1 else "recording end",
                apple_length=next((hit[3] for hit in play if hit[3]), None),
                samples=len(play),
                start_spread=round(max(starts) - min(starts), 1),
                first_sample=play[0][0],
                last_sample=play[-1][0] + SAMPLE_SECONDS,
                span=play[0][4],
                names=sorted(set(names)),
            )
        )
    for before, after in pairwise(songs):  # gapless: one stretch of music holds both
        # (or they overlap: a song's last sample can sit in the stretch where the next begins,
        # when short dropouts split one song into stretches: 2026-11-20, In The Air Tonight)
        if (before.span == after.span and before.span >= 0) or before.music_to > after.music_from:
            start_known = after.start_spread <= SAME_PLAY_SECONDS
            if start_known and before.first_sample < after.song_start <= after.first_sample:
                boundary = after.song_start
            else:  # between the last sample naming one and the first naming the other
                boundary = (min(before.last_sample, after.first_sample) + after.first_sample) / 2
            before.music_to = after.music_from = round(boundary, 2)
            before.ended_by = "next song"
    return songs


Hit = tuple[float, str, float, Any, int]  # sample start, name, song start, length, span index


def _group(hits: list[Hit]) -> list[list[Hit]]:
    """Group consecutive hits naming the same song (one span, or song starts that agree)."""
    plays: list[list[Hit]] = []
    for hit in hits:
        last = plays[-1][-1] if plays else None
        if (
            last is not None
            and _same_song(last[1], hit[1])
            and (
                last[4] == hit[4]
                or any(abs(other[2] - hit[2]) <= SAME_PLAY_SECONDS for other in plays[-1])
            )
        ):
            plays[-1].append(hit)
        else:
            plays.append([hit])
    return plays


def _inside_neighbour(plays: list[list[Hit]], i: int) -> bool:
    """
    Return whether play i is a short run of samples inside a neighbouring song in its stretch.

    The neighbour's song start (from one of its samples) and length (Apple) place it over the
    run: Shazam named an intro, applause or a passage after something else (2026-12-22: "Careless
    Whisper (Live)" at the start of Everything She Wants, a random track in Father Figure's
    intro, two samples of another song in the middle of Underneath the Tree).
    """
    run = plays[i]
    if len(run) > MIN_SAMPLES:
        return False
    for j in (i - 1, i + 1):
        if not 0 <= j < len(plays) or len(plays[j]) < len(run):
            continue
        for hit in run:
            other = [o for o in plays[j] if o[4] == hit[4] >= 0 and o[3]]
            if not any(o[2] - 2 <= hit[0] < o[2] + float(o[3]) for o in other):
                break
        else:
            return True
    return False


def _same_song(a: str, b: str) -> bool:
    """
    Return whether two Shazam names are one song: the same title without edition suffixes.

    Shazam names one recording in several ways ("Father Figure (Live)", "Father Figure (Live in
    Paris, 1988)", a karaoke "I Write the Songs - (in the Style Of ...)"). The artist alone is
    not enough: a live record by one artist would become one song (2026-12-22, Live In Paris).
    """
    return _key(a) == _key(b) or base_title(a) == base_title(b)


def base_title(label: str) -> str:
    """Return the title's key without brackets, " - ..." or ", Pts. 1 & 2" (editions, parts)."""
    _artist, _, title = label.partition(" - ")
    title = re.sub(r"\s*[(\[].*$", "", title)  # "(Live ...)", "[Remastered]" and what follows
    title = title.split(" - ")[0].rstrip(" -")
    title = re.sub(r",?\s+(pts?|parts?)\b.*$", "", title, flags=re.IGNORECASE)  # "Pts. 1 & 2"
    title = re.sub(r"^(the|a|an)\s+", "", title.strip(), flags=re.IGNORECASE)  # "The Dark End..."
    return track_key({"artist": "", "title": title or label})


def _key(label: str) -> str:
    artist, _, title = label.partition(" - ")
    return track_key({"artist": artist, "title": title or artist})


def truth_entry(session: Session, every: float, shazam: CachedShazam | None) -> dict[str, Any]:
    """Return the truth of one session (None answers when only planning)."""
    db = levels(session)
    spans, gaps, quiet = music_spans(db)
    starts = sample_starts(spans, every)
    entry: dict[str, Any] = {
        "started": session.started.isoformat(),
        "seconds": round(session.seconds, 1),
        "quiet_below_dbfs": round(quiet, 1),
        "samples": len(starts),
        "gaps": [{"from": session.at(a), "seconds": round(b - a, 2)} for a, b in gaps],
    }
    if shazam is None:
        return entry
    answers = asyncio.run(_ask_all(session, starts, shazam))
    songs = songs_from(answers, spans, session.seconds)
    entry["songs"] = [
        {
            **asdict(song),
            "song_start": session.at(song.song_start),
            "music_from": session.at(song.music_from),
            "music_to": session.at(song.music_to),
            "first_sample": session.at(song.first_sample),
            "last_sample": session.at(song.last_sample),
            # Shazam's start is trusted only when its samples agree (else another edit)
            "start_uncertain": song.start_spread > SAME_PLAY_SECONDS,
            "needle_drop": song.start_spread <= SAME_PLAY_SECONDS
            and song.song_start < song.music_from - 3,
            "weak": song.samples < MIN_SAMPLES,
        }
        for song in songs
    ]
    entry["failed_samples"] = sum(1 for item in answers if item.get("failed"))
    named = {item["start"] for item in answers if item["answer"] is not None}
    entry["unnamed_music"] = [
        {"from": session.at(b), "seconds": round(e - b, 1)}
        for b, e in spans
        if not any(b <= start < e for start in named)
    ]
    return entry


async def _ask_all(session: Session, starts: list[float], shazam: CachedShazam) -> Any:
    try:
        return await ask(session, starts, shazam)
    finally:
        await shazam.close()


def _checked(path: Path) -> bool:
    return path.exists() and bool(json.loads(path.read_text(encoding="utf-8")).get("checked"))


def main() -> None:
    """Write truth.json for every folder given."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--every", type=float, default=20.0, help="seconds between samples")
    parser.add_argument("--plan", action="store_true", help="count the samples, send nothing")
    parser.add_argument("--force", action="store_true", help="also overwrite a checked truth.json")
    args = parser.parse_args()
    for folder in args.folders:
        if not args.force and _checked(folder / "truth.json"):
            print(f"{folder.name}: truth.json is checked by hand; left alone (--force overwrites)")
            continue
        files = sorted(p for p in folder.glob("*_[0-9][0-9].*") if p.suffix in SEGMENT_SUFFIXES)
        shazam = None if args.plan else CachedShazam(folder / SHAZAM_CACHE)
        sessions = []
        for _started, group in groupby(files, key=lambda p: p.name[:15]):
            sessions.append(truth_entry(load_session(list(group)), args.every, shazam))
        total = sum(s["samples"] for s in sessions)
        if shazam is None:
            print(f"{folder.name}: {len(sessions)} sessions, {total} samples (plan, nothing sent)")
            continue
        truth = {
            "folder": folder.name,
            "made": datetime.now().astimezone().isoformat(timespec="seconds"),
            "method": f"shazam_truth.py: Shazam every {args.every:g} s + level gaps",
            "checked": False,
            "sessions": sessions,
        }
        (folder / "truth.json").write_text(json.dumps(truth, indent=1) + "\n", encoding="utf-8")
        songs = sum(len(s["songs"]) for s in sessions)
        print(
            f"{folder.name}: {songs} songs from {total} samples "
            f"({shazam.asked} sent, {shazam.hits} from the cache)"
            + (
                f"; {failed} FAILED: rerun later"
                if (failed := sum(x.get("failed_samples", 0) for x in sessions))
                else ""
            )
        )


if __name__ == "__main__":
    main()
