"""
Replay recorded input offline through the recognizer, without AudD and without the turntable.

    uv run python scripts/replay_recording.py debug-recordings/<timestamp> [--report] [--oracle]

Uses the real Panako fingerprints and a *temporary copy* of the database snapshot in that
folder (the snapshot itself is never changed). AudD is never called. Without --oracle this
measures local recognition only: tracks that are not in the database stay unidentified.
With --oracle, a "perfect AudD" answers every AudD attempt with the track that really played at
that moment, taken from each session's own log next to its recording (`<start>.log`, written by
the provider since 0.9; or --oracle MA_LOG for an exported Music Assistant log). It also answers
with the track length and a timecode from the log's `Expected end of ... (song started at Xs,
duration Ns) (passage P)` line: the song position as live AudD saw it (song start = passage start
+ X, converted with the logged speed correction), so the gapless guard and the self-correction
work offline too. Without that line the timecode is the time since the passage started. A
passage that started just before the session log did (the stream start) begins at the log's
first line. The replay then learns a first play just like live, and a second play
shows how many AudD calls local recognition still leaves (ideally none). Segments may be WAV or FLAC
(`scripts/fetch-recordings.sh` stores FLAC). Every segment group (one recording session) is fed as one continuous stream, in 1-second chunks, waiting for each
lookup to finish (ideal timing). Log lines use the recording's own clock, in the same format as
Music Assistant, so `--report` (or piping into scripts/vote_report.py) gives the usual report.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import wave
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import groupby
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import db_copies

from vinyl_recognizer.collection import CollectionStore, RecordLookup
from vinyl_recognizer.database import FingerprintDatabase
from vinyl_recognizer.discogs import DiscogsRelease, DiscogsTrack, parse_duration, side_of
from vinyl_recognizer.engine import GapSettings, Handover, RecognitionEngine
from vinyl_recognizer.fingerprints import PcmFormat, fingerprint_window
from vinyl_recognizer.history import HistoryStore, PlayLog
from vinyl_recognizer.history_records import PlayedRecords
from vinyl_recognizer.noise_floor import MIN_RUNS, NoiseFloor

SEGMENT_SUFFIXES = (".wav", ".flac")
SHAZAM_FIRST_ATTEMPT = 12.0  # provider.SHAZAM_FIRST_ATTEMPT_SECONDS (provider.py needs MA)
SHAZAM_CACHE = "shazam_cache.jsonl"  # next to the recording: Shazam's answers, see shazam_cache.py


def _segment_format(path: Path) -> tuple[int, int]:
    """Return (sample rate, channels) of a WAV or FLAC segment."""
    if path.suffix == ".flac":
        import soundfile  # noqa: PLC0415 - dev dependency, only needed for FLAC

        info = soundfile.info(str(path))
        return int(info.samplerate), int(info.channels)
    with wave.open(str(path), "rb") as reader:
        return reader.getframerate(), reader.getnchannels()


def _segment_chunks(path: Path, frames: int) -> Iterator[bytes]:
    """Yield interleaved s16le chunks of `frames` frames from a WAV or FLAC segment."""
    if path.suffix == ".flac":
        import soundfile  # noqa: PLC0415

        with soundfile.SoundFile(str(path)) as reader:
            while len(block := reader.read(frames, dtype="int16", always_2d=True)):
                yield block.astype("<i2").tobytes()
        return
    with wave.open(str(path), "rb") as reader:
        while chunk := reader.readframes(frames):
            yield chunk


class _RecordingClock(logging.Formatter):
    """Format log times on the recording's clock (start of the file + audio seconds)."""

    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)s (MainThread) [%(name)s] %(message)s")
        self.now = datetime.now()  # noqa: DTZ005 - local time, like the MA log

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:  # noqa: N802
        """Return the recording time with milliseconds."""
        return self.now.strftime("%Y-%m-%d %H:%M:%S.") + f"{self.now.microsecond // 1000:03d}"


_LOG_TIME = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")


class Oracle:
    """What really played when, from the live MA log: "Identified A - T via ... (passage P"."""

    def __init__(self, log: Path) -> None:
        """Parse passage start/end times, song starts and the identified track of each passage."""
        starts: dict[str, datetime] = {}
        ends: dict[str, datetime] = {}
        titles: dict[str, str] = {}
        song_offsets: dict[str, float] = {}
        self.durations: dict[str, float] = {}
        self.speed_factor = 1.0
        first: datetime | None = None
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if not (stamp := _LOG_TIME.match(line)):
                continue
            when = datetime.strptime(stamp.group(1), "%Y-%m-%d %H:%M:%S")  # noqa: DTZ007
            first = first or when
            if speed := re.search(r"speed correction (-?\d+(?:\.\d+)?)%", line):
                self.speed_factor = 1 + float(speed.group(1)) / 100
            if started := re.search(r"Passage (\w{8}) started", line):
                starts[started.group(1)] = when
            elif closed := re.search(r"passage (\w{8}) closed after", line):
                ends[closed.group(1)] = when
            elif found := re.search(r"Identified (.+?) via \w+ after \d+s \(passage (\w{8})", line):
                titles[found.group(2)] = found.group(1)
                if found.group(2) not in starts and first is not None and not starts:
                    starts[found.group(2)] = first  # its start line came before the log began
            elif length := re.search(
                r"Expected end of (.+?) at .*?(?:\(song started at (-?\d+)s, )?"
                r"duration (\d+)s\)(?: \(passage (\w{8})\))?",
                line,
            ):
                self.durations[length.group(1)] = float(length.group(3))
                if length.group(2) is not None and length.group(4) is not None:
                    song_offsets[length.group(4)] = float(length.group(2))
        ordered = sorted(starts.items(), key=lambda item: item[1])
        next_start = {
            passage: ordered[i + 1][1] if i + 1 < len(ordered) else start + timedelta(hours=1)
            for i, (passage, start) in enumerate(ordered)
        }
        self.spans = sorted(
            (starts[p], min(ends.get(p, next_start[p]), next_start[p]), titles[p])
            for p in titles
            if p in starts
        )
        self.song_starts = {
            starts[p]: starts[p] + timedelta(seconds=song_offsets.get(p, 0.0))
            for p in titles
            if p in starts
        }

    def track_at(self, when: datetime) -> str | None:
        """Return "Artist - Title" playing at that moment (a few seconds of slack)."""
        found = self.span_at(when)
        return found[1] if found else None

    def span_at(self, when: datetime) -> tuple[datetime, str] | None:
        """Return (passage start, "Artist - Title") playing at that moment, or None."""
        slack = timedelta(seconds=5)
        for start, end, title in reversed(self.spans):  # the most recent passage wins
            if start - slack <= when <= end + slack:
                return start, title
        return None

    def answer(self, when: datetime) -> dict[str, Any] | None:
        """Return AudD-like metadata for that moment: track, timecode and (if known) length."""
        if (found := self.span_at(when)) is None:
            return None
        start, label = found
        metadata = _metadata(label)
        song_start = self.song_starts.get(start, start)
        position = max(0, round((when - song_start).total_seconds() / self.speed_factor))
        metadata["audd_timecode"] = f"{position // 60:02d}:{position % 60:02d}"
        metadata["duration_seconds"] = self.durations.get(label)
        return metadata


def _metadata(label: str) -> dict[str, Any]:
    artist, _, title = label.partition(" - ")
    return {"artist": artist, "title": title or artist, "album": None, "artwork": None, "uri": None}


class _NoDiscogs:
    """The replay never asks Discogs: the loaded collection is fresh, so nothing is refetched."""

    async def release(self, release_id: int) -> DiscogsRelease:
        msg = f"the replay does not ask Discogs (release {release_id})"
        raise RuntimeError(msg)


class _LazyDiscogs:
    """Discogs for --lazy-tracklists: serves the loaded collection's tracklists, counted."""

    def __init__(self, releases: dict[int, DiscogsRelease]) -> None:
        self.releases = releases
        self.requests: list[int] = []

    async def release(self, release_id: int) -> DiscogsRelease:
        self.requests.append(release_id)
        return self.releases[release_id]


def _strip_tracklists(
    db: FingerprintDatabase, store: CollectionStore, keep: tuple[int, ...] = ()
) -> dict[int, DiscogsRelease]:
    """Take every Discogs tracklist but keep's out (as after a list-only sync); return them to serve."""
    with db.transaction() as conn:
        heads = conn.execute(
            "SELECT release_id, title, artist, year, cover_url FROM discogs_releases"
            " WHERE release_id > 0"
        ).fetchall()
    served = {}
    for release_id, title, artist, year, cover in heads:
        tracks = store.tracklist(int(release_id))
        served[int(release_id)] = DiscogsRelease(
            release_id=int(release_id),
            title=str(title),
            artist=str(artist),
            year=year,
            formats=("Vinyl",),
            cover_url=cover,
            tracks=tuple(
                DiscogsTrack(t.position, t.side, t.artist, t.title, t.duration_seconds)
                for t in tracks
            ),
        )
    marks = ",".join("?" * len(keep))
    kept = f" AND release_id NOT IN ({marks})" if keep else ""
    with db.transaction() as conn:
        conn.execute(f"DELETE FROM discogs_tracks WHERE release_id > 0{kept}", keep)  # noqa: S608 - only marks
        conn.execute(
            f"UPDATE discogs_releases SET tracks_fetched_at=NULL WHERE release_id > 0{kept}",  # noqa: S608 - only marks
            keep,
        )
    return served


def load_collection(db: FingerprintDatabase, path: Path) -> CollectionStore:
    """
    Put a collection into the replay database: JSON {release_id: {title, artists, year, tracks}}.

    tracks: [[position, artist, title, duration "m:ss" or ""], ...] (the private lookup cache's
    format; Discogs' "(n)" suffixes are removed).
    """
    import json  # noqa: PLC0415

    from vinyl_recognizer.discogs import clean_name  # noqa: PLC0415

    store = CollectionStore(db)
    if path.suffix in {".sqlite3", ".db"}:
        _copy_collection(db, path)
        return store
    for release_id, release in json.loads(path.read_text()).items():
        artist = ", ".join(clean_name(a) for a in release.get("artists") or [])
        tracks = tuple(
            DiscogsTrack(
                position, side_of(position), clean_name(name), title, parse_duration(length)
            )
            for position, name, title, length in release["tracks"]
        )
        item_year = int(release["year"]) if release.get("year") else None
        store.save_tracklist_of_new(
            DiscogsRelease(
                int(release_id), release["title"], artist, item_year, ("Vinyl",), None, tracks
            )
        )
    return store


def _copy_collection(db: FingerprintDatabase, source: Path) -> None:
    """Copy the cached Discogs collection (releases and tracklists) of another database."""
    with sqlite3.connect(f"file:{source}?immutable=1", uri=True) as src:
        releases = src.execute("SELECT * FROM discogs_releases").fetchall()
        tracks = src.execute("SELECT * FROM discogs_tracks").fetchall()
    with db.transaction() as conn:
        conn.execute("DELETE FROM discogs_tracks")
        conn.execute("DELETE FROM discogs_releases")
        if releases:
            marks = ",".join("?" * len(releases[0]))
            conn.executemany(f"INSERT INTO discogs_releases VALUES ({marks})", releases)  # noqa: S608
        if tracks:
            marks = ",".join("?" * len(tracks[0]))
            conn.executemany(f"INSERT INTO discogs_tracks VALUES ({marks})", tracks)  # noqa: S608
        # fresh for the replay, whenever it runs: a copy older than 6 h would be refetched before
        # it is shown (Discogs' terms), and the replay never asks Discogs (2026-12-10: a run after
        # the copy turned 6 h old lost every Discogs name)
        conn.execute(
            "UPDATE discogs_releases SET tracks_fetched_at=CURRENT_TIMESTAMP"
            " WHERE tracks_fetched_at IS NOT NULL"
        )


def _empty_collection(db: FingerprintDatabase) -> None:
    """Remove the collection the database copy cached: a replay as if Discogs was never connected."""
    with db.transaction() as conn:
        conn.execute("DELETE FROM discogs_tracks")
        conn.execute("DELETE FROM discogs_releases")
        conn.execute("DELETE FROM discogs_state")


def _remove_releases(db: FingerprintDatabase, release_ids: tuple[int, ...]) -> None:
    """Take records out of the collection: as if they were never added to Discogs."""
    with db.transaction() as conn:
        for release_id in release_ids:
            conn.execute("DELETE FROM discogs_tracks WHERE release_id=?", (release_id,))
            conn.execute("DELETE FROM discogs_releases WHERE release_id=?", (release_id,))


async def _replay(  # noqa: PLR0913 - the replay's whole setup
    files: list[Path],
    db: FingerprintDatabase,
    clock: _RecordingClock,
    oracle: Oracle | None,
    options: dict[str, Any],
    *,
    collection: Path | None = None,
    without: tuple[int, ...] = (),
    history: bool = False,
    lazy: bool = False,
    keep_read: tuple[int, ...] = (),
    service: Any = None,
    previous: tuple[Handover, datetime] | None = None,
    guess: tuple[Any, Any] | None = None,
) -> tuple[Handover, datetime]:
    """Replay one recording session; return what it hands the next one over, and its end."""
    logger = logging.getLogger("music_assistant.Vinyl Recognizer")
    current: dict[str, RecognitionEngine] = {}
    guesser = guess[0] if guess is not None else None
    if collection is not None or guesser is not None or history:
        played = PlayedRecords(db) if history else None
        options = {
            **options,
            **await _record_options(
                db,
                collection,
                guesser,
                current,
                without,
                played=played,
                lazy=lazy,
                keep_read=keep_read,
            ),
        }
    rate, channels = _segment_format(files[0])
    fmt = PcmFormat(rate, channels, 2, "s16le")
    start = datetime.strptime(files[0].name[:15], "%Y%m%d-%H%M%S")  # noqa: DTZ007
    clock.now = start
    if (handover := _handover_at(previous, start)) is not None:
        options = {**options, "handover": handover}

    async def fingerprint(pcm: bytes, divisor: int) -> dict[str, list[int]]:
        return await asyncio.to_thread(fingerprint_window, pcm, fmt, divisor)

    async def perfect_audd(_wav: bytes) -> dict[str, Any] | None:
        assert oracle is not None
        return oracle.answer(clock.now)

    loop = asyncio.get_running_loop()
    # the play history, as the provider writes it: records are chosen by their plays, and
    # later sessions of a folder know the earlier ones
    play_log = PlayLog(HistoryStore(db), asyncio.to_thread, logger)
    engine = RecognitionEngine(
        fmt=fmt,
        gap_settings=GapSettings(),
        fingerprint=fingerprint,
        db=db,
        # never the real AudD; Shazam only with --service shazam
        audd=service.recognize if service is not None else perfect_audd if oracle else None,
        publish=lambda metadata: _check_prediction(metadata, oracle, clock, logger),
        spawn=loop.create_task,
        logger=logger,
        play_log=play_log.report,
        clock=lambda: clock.now.timestamp(),  # noqa: PLW0108 - the recording's time, read late
        **options,
    )
    current["engine"] = engine
    fed = 0
    for path in files:
        for chunk in _segment_chunks(path, fmt.sample_rate):
            engine.feed(chunk)
            fed += 1
            clock.now = start + timedelta(seconds=fed)
            await _settle(engine, guesser)
    await _drain(engine)
    handover = engine.close()
    await play_log.close()
    if service is not None:
        await service.close()  # its HTTP session belongs to this event loop
    if guess is not None:
        await guess[1].close()  # the MusicBrainz client's HTTP session belongs to this loop
    return handover, clock.now


async def _settle(engine: RecognitionEngine, guesser: Any) -> None:
    """
    Wait for the engine's tasks after a chunk (and a record search, as if answered at once).

    Its background bookkeeping too (e.g. preparing the next track's prediction at a gap): live it
    is done within the second; in a silence no lookup awaits anything, so without this it waited
    for the next passage's first lookup (predictions came 4 s late, a side's end ~28 s late).
    """
    for task in (engine.task, engine.side_task, getattr(guesser, "_task", None)):
        if task is not None and not task.done():
            await task
    if pending := [task for task in engine.background if not task.done()]:
        await asyncio.gather(*pending, return_exceptions=True)


async def _record_options(  # noqa: PLR0913 - every record source of the replay
    db: FingerprintDatabase,
    collection: Path | None,
    guesser: Any,
    current: dict[str, RecognitionEngine],
    without: tuple[int, ...] = (),
    *,
    played: PlayedRecords | None = None,
    lazy: bool = False,
    keep_read: tuple[int, ...] = (),
) -> dict[str, Any]:
    """Return the engine options of the record context: a collection and/or guessed records."""
    if collection is None:
        await asyncio.to_thread(_empty_collection, db)  # no Discogs: only guessed records
        store = CollectionStore(db)
    else:
        store = await asyncio.to_thread(load_collection, db, collection)
    if without:
        await asyncio.to_thread(_remove_releases, db, without)
    client: Any = _NoDiscogs()
    if lazy and collection is not None:  # tracklists read just in time (2026-12-25)
        client = _LazyDiscogs(await asyncio.to_thread(_strip_tracklists, db, store, keep_read))
    if guesser is not None:
        # a guess looks the playing passage up again, as the provider's _records_changed
        guesser._on_ready = lambda: current["engine"].records_changed()  # noqa: PLW0108, SLF001
    return {
        "records": RecordLookup(
            store,
            client,
            asyncio.to_thread,
            guesser=guesser,
            played=played,
            logger=logging.getLogger("music_assistant.Vinyl Recognizer"),
        ),
        "check_predictions": True,  # as shipped with Shazam (the default service)
    }


async def _drain(engine: RecognitionEngine) -> None:
    """Let the bookkeeping of the last closed passage (e.g. a record-context check) finish."""
    while engine.background:
        await asyncio.gather(*list(engine.background), return_exceptions=True)
        # a task that just finished leaves the set in a done callback: give the loop a turn, or
        # this spins forever when gather is already done (2026-12-10: a regression hung 45 min)
        await asyncio.sleep(0)


def _handover_at(previous: tuple[Handover, datetime] | None, start: datetime) -> Handover | None:
    """
    Return the previous session's handover as the provider would give it at start, or None.

    The previous session of the folder ended some seconds before this one began; the engine
    runs on the recording's clock, so the handover ends at the previous session's end.
    """
    if previous is None or (start - previous[1]).total_seconds() < 0:
        return None
    return replace(previous[0], ended_wall=previous[1].timestamp())


def _shazam_options(options: dict[str, Any], service: Any) -> dict[str, Any]:
    """Return the engine options with the real Shazam (cached), as the provider sets it up."""
    return {
        **options,
        "service_name": "Shazam",
        "check_predictions": True,
        "catalogue_length": service.apple_length,
        "audd_thorough": True,  # Shazam is asked every 30 s (2026-12-25)
        "vary_speed": False,  # and without the speed pattern
        "first_attempt_seconds": options.get("first_attempt_seconds", SHAZAM_FIRST_ATTEMPT),
    }


def _check_prediction(
    metadata: dict[str, Any], oracle: Oracle | None, clock: _RecordingClock, logger: logging.Logger
) -> bool:
    """Log whether a prediction from the record names what really played (with --oracle)."""
    if metadata.get("predicted") and oracle is not None:
        truth = oracle.answer(clock.now + timedelta(seconds=20))  # well inside the new song
        really = f"{truth.get('artist')} - {truth.get('title')}" if truth else "<unknown>"
        logger.info(
            "REPLAY CHECK: predicted %s - %s; really %s",
            metadata.get("artist"),
            metadata.get("title"),
            really,
        )
    return True


def override_engine_constant(assignment: str) -> None:
    """Apply NAME=VALUE to an existing upper-case engine threshold (for experiments)."""
    from vinyl_recognizer.engine import rules  # noqa: PLC0415

    name, _, value = assignment.partition("=")
    constants = vars(rules)
    if not name.isupper() or name not in constants or not value:
        sys.exit(f"--set {assignment}: not an engine constant (NAME=VALUE)")
    current = constants[name]
    if isinstance(current, bool):
        if value.lower() not in {"true", "false"}:
            sys.exit(f"--set {assignment}: {name} is true or false")
        constants[name] = value.lower() == "true"
        return
    if not isinstance(current, int | float):
        sys.exit(f"--set {assignment}: {name} is not a number")
    constants[name] = type(current)(float(value)) if isinstance(current, int) else float(value)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--report", action="store_true", help="print the vote report")
    parser.add_argument(
        "--oracle",
        nargs="?",
        const="session",
        metavar="MA_LOG",
        help="answer AudD attempts with the track that really played: from each session's own "
        "log (<start>.log next to the recording) when given without a value, else from MA_LOG",
    )
    parser.add_argument(
        "--postpone-audd", action="store_true", help="engine option: postpone AudD for candidates"
    )
    parser.add_argument(
        "--fast-start",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="engine option: denser fingerprints for windows ending within SECONDS (e.g. 30)",
    )
    parser.add_argument(
        "--lookup-phases",
        type=int,
        default=1,
        metavar="N",
        help="engine option: repeat each lookup at N sub-frame offsets (1 = off)",
    )
    parser.add_argument(
        "--density-divisor",
        type=int,
        metavar="N",
        help="experiment: keep 1/N of the fingerprints instead of the shipped density",
    )
    parser.add_argument(
        "--db",
        type=Path,
        metavar="PATH",
        help="experiment: use (and keep) this database instead of a temporary copy of the "
        "folder's; created empty if missing, so several folders can be replayed in a row",
    )
    parser.add_argument(
        "--keep-later-references",
        action="store_true",
        help="keep references learned at/after the recording started (by default they are "
        "removed from the temporary copy: they come from this very audio and would let the "
        "replay recognize itself)",
    )
    parser.add_argument(
        "--noise-floor",
        default="off",
        metavar="off|learn|DBFS",
        help="automatic silence detection: off (the fixed -45/-35 dBFS, default), learn (from "
        "nothing, as a new installation; carried from session to session) or a learned floor "
        "in dBFS to start from (e.g. -48.6)",
    )
    parser.add_argument(
        "--collection",
        type=Path,
        metavar="JSON",
        help="record context: a Discogs collection as JSON {release_id: {title, artists, year, "
        "tracks: [[position, artist, title, duration]]}} (never asks Discogs)",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="record context from the play history: a track on no record predicts the track "
        "played after it last time (history_records.py; the provider with record guessing on)",
    )
    parser.add_argument(
        "--without-release",
        type=int,
        action="append",
        default=[],
        metavar="ID",
        help="take this Discogs release out of the collection (repeatable): a record played "
        "but not in Discogs; the play history still knows it",
    )
    parser.add_argument(
        "--lazy-tracklists",
        action="store_true",
        help="with --collection: start every session with no tracklists read (a list-only sync) "
        "and read them just in time from the loaded collection, as the provider does since "
        "2026-12-25 (the worst case: nothing read in earlier sessions)",
    )
    parser.add_argument(
        "--read-tracklist",
        type=int,
        action="append",
        default=[],
        metavar="ID",
        help="with --lazy-tracklists: this release's tracklist is read already at the start "
        "(repeatable), e.g. a record an earlier session read (2026-12-30, Jim Croce)",
    )
    parser.add_argument(
        "--guess",
        action="store_true",
        help="record context as without Discogs: guess the records from MusicBrainz searches "
        "(guess.py, as the provider with record guessing on); answers cached in "
        "debug-recordings/regression/musicbrainz_cache.jsonl, so a rerun sends nothing new",
    )
    parser.add_argument(
        "--first-attempt",
        type=float,
        default=None,
        metavar="SECONDS",
        help="engine option: passage seconds of the first sample for the service (default 24 = "
        "AudD; the provider uses 12 with Shazam)",
    )
    parser.add_argument(
        "--thorough",
        action="store_true",
        help="engine option: ask the service every 30 s, max 40 (the provider does with Shazam)",
    )
    parser.add_argument(
        "--off",
        action="append",
        default=[],
        metavar="RULE",
        help="experiment: switch one engine rule off (repeatable; --off list shows them; "
        "see rule_switches.py)",
    )
    parser.add_argument(
        "--service",
        choices=["shazam", "truth", "replay"],
        help="answer samples with the REAL Shazam (as the provider does by default), cached in "
        f"<folder>/{SHAZAM_CACHE} so a rerun of the same code sends nothing new; replaces "
        "--oracle for the service (the oracle still checks predictions when given)",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="experiment: override an engine constant, e.g. --set CONFIRM_COHERENT_VOTES=0 "
        "(repeatable; the value gets the constant's own type)",
    )
    return parser.parse_args()


def _engine_options(args: argparse.Namespace, noise_floor: Any, service: Any) -> dict[str, Any]:
    """Return the engine options the command line asks for."""
    options: dict[str, Any] = {
        "postpone_audd": args.postpone_audd,
        "fast_start_seconds": args.fast_start,
        "lookup_phases": args.lookup_phases,
        "noise_floor": noise_floor,
        "audd_thorough": args.thorough,
    }
    if args.first_attempt is not None:
        options["first_attempt_seconds"] = args.first_attempt
    return options if service is None else _shazam_options(options, service)


def main() -> None:
    """Replay every recording session in the folder."""
    args = _parse_args()
    for assignment in args.set:
        override_engine_constant(assignment)
    _switch_off(args.off)
    if args.density_divisor:
        from vinyl_recognizer.engine import core  # noqa: PLC0415

        vars(core)["DENSITY_DIVISOR"] = args.density_divisor  # the engine's own name for it
    files = sorted(
        path for path in args.folder.glob("*_[0-9][0-9].*") if path.suffix in SEGMENT_SUFFIXES
    )
    snapshot = args.folder / "fingerprints.sqlite3"
    if not files:
        sys.exit(f"no recordings in {args.folder}")
    noise_floor = _noise_floor(args.noise_floor)
    clock = _RecordingClock()
    handler = logging.StreamHandler(stream := _Capture())
    handler.setFormatter(clock)
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    began = time.monotonic()
    service = _service(args, clock)
    guess = _guesser(args, clock)
    previous: tuple[Handover, datetime] | None = None
    with tempfile.TemporaryDirectory() as tmp:
        for started, group in groupby(files, key=lambda p: p.name[:15]):
            group_files = list(group)
            db_path = args.db or Path(tmp) / f"{started}.sqlite3"
            at_start = args.folder / f"{started}_db.sqlite3"
            if args.db:
                pass  # the experiment's own database, carried from folder to folder
            elif db_copies.restore(at_start, db_path):  # the database when this recording began
                print(
                    f"{started}: using the database copy from the recording's start",
                    file=sys.stderr,
                )
            elif snapshot.exists():
                shutil.copyfile(snapshot, db_path)
                if not args.keep_later_references:
                    removed = _drop_references_since(db_path, next(iter(group_files)))
                    print(
                        f"{started}: later snapshot; removed {removed} references learned during "
                        "the recording (older plays may already have been pruned)",
                        file=sys.stderr,
                    )
            oracle = _oracle(args.oracle, args.folder, started)
            options = _engine_options(args, noise_floor, service)
            previous = asyncio.run(
                _replay(
                    group_files,
                    FingerprintDatabase(db_path),
                    clock,
                    oracle,
                    options,
                    collection=args.collection,
                    without=tuple(args.without_release),
                    history=args.history,
                    lazy=args.lazy_tracklists,
                    keep_read=tuple(args.read_tracklist),
                    service=service,
                    previous=previous,
                    guess=guess,
                )
            )
    lines = stream.lines
    _report_service(service, guess)
    print(f"Replayed {len(files)} segments in {time.monotonic() - began:.0f}s", file=sys.stderr)
    if args.report:
        from vote_report import parse, report  # noqa: PLC0415

        print(report(*parse(lines)))
    else:
        print("".join(lines), end="")


def _switch_off(names: list[str]) -> None:
    """Switch the --off rules off (or list them and exit)."""
    if not names:
        return
    import rule_switches  # noqa: PLC0415 - only for --off

    if "list" in names:
        sys.exit(rule_switches.listing())
    for line in rule_switches.switch_off(names):
        print(line, file=sys.stderr)


def _service(args: argparse.Namespace, clock: _RecordingClock) -> Any:
    """Return the cached real Shazam for --service shazam (truth: answers from truth.json), else None."""
    if args.service == "truth":
        from truth_service import TruthService  # noqa: PLC0415 - only for --service truth

        return TruthService(args.folder, lambda: clock.now)
    if args.service == "replay":
        from truth_service import ShazamReplayService  # noqa: PLC0415 - only for --service replay

        return ShazamReplayService(args.folder, lambda: clock.now)
    if args.service != "shazam":
        return None
    from shazam_cache import CachedShazam  # noqa: PLC0415 - only for --service shazam

    return CachedShazam(args.folder / SHAZAM_CACHE)


def _guesser(args: argparse.Namespace, clock: _RecordingClock) -> tuple[Any, Any] | None:
    """Return (record guesser, its cached real MusicBrainz) for --guess, else None."""
    if not args.guess:
        return None
    from musicbrainz_cache import CachedMusicBrainz  # noqa: PLC0415 - only for --guess

    from vinyl_recognizer.guess import MusicBrainzFinder, RecordGuesser  # noqa: PLC0415

    client = CachedMusicBrainz(args.folder.parent / "regression" / "musicbrainz_cache.jsonl")
    guesser = RecordGuesser(
        MusicBrainzFinder(client),
        logging.getLogger("music_assistant.Vinyl Recognizer"),
        clock=lambda: clock.now.timestamp(),  # noqa: PLW0108 - the recording's time, read late
    )
    return guesser, client


def _report_service(service: Any, guess: tuple[Any, Any] | None = None) -> None:
    """Say how many Shazam (and MusicBrainz) requests were really sent."""
    if service is not None:
        print(
            f"Shazam: {service.asked} requests sent, {service.hits} answered from the cache",
            file=sys.stderr,
        )
    if guess is not None:
        guesser, client = guess
        print(
            f"MusicBrainz: {client.asked} requests sent, {client.hits} answered from the cache; "
            f"{guesser.searches} record searches",
            file=sys.stderr,
        )


def _noise_floor(option: str) -> NoiseFloor | None:
    """Return the noise floor the replay starts with (None = the fixed thresholds)."""
    if option == "off":
        return None
    if option == "learn":
        return NoiseFloor()
    try:
        return NoiseFloor(runs=[float(option)] * MIN_RUNS)
    except ValueError:
        sys.exit(f"--noise-floor {option}: off, learn or a level in dBFS")


def _oracle(option: str | None, folder: Path, started: str) -> Oracle | None:
    """Return the oracle for one session: none, its own log, or the given MA log."""
    if option is None:
        return None
    if option != "session":
        return Oracle(Path(option))
    session_log = folder / f"{started}.log"
    if not session_log.exists():
        print(f"{started}: no session log ({session_log.name}); no oracle", file=sys.stderr)
        return None
    return Oracle(session_log)


def _drop_references_since(db_path: Path, first_file: Path) -> int:
    """Delete references created at/after the recording's start (created_at is UTC)."""
    import sqlite3  # noqa: PLC0415

    local_start = datetime.strptime(first_file.name[:15], "%Y%m%d-%H%M%S")  # noqa: DTZ007
    utc_start = local_start.astimezone().astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys=ON")
        cur = conn.execute("DELETE FROM reference_windows WHERE created_at >= ?", (utc_start,))
        return cur.rowcount


class _Capture:
    """Collect log output."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def write(self, text: str) -> None:
        self.lines.append(text)

    def flush(self) -> None:
        return


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
