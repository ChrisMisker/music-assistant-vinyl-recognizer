"""
What was played: one row per passage, kept a year, shown on the provider's page.

MA-independent. The engine reports a closed passage as a ``PlayRecord`` and later outcomes (a
Discogs prediction confirmed or not) as a ``PlayUpdate``; ``PlayLog`` writes them in order in
the background, so the engine never waits for SQLite. ``HistoryStore`` holds the blocking
queries behind the page: call them through a thread offload.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, TypeIs

from .collection import is_own, same_artist, title_words
from .database import (
    ALIASES,
    DISCOGS_POSITION,
    DISCOGS_RELEASE_ID,
    DURATION_SOURCE,
    OBSERVED_DURATIONS,
    artist_key,
    title_key,
)
from .musicbrainz import MUSICBRAINZ_ID_BASE
from .name_keys import close_words

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from .database import FingerprintDatabase

KEEP_DAYS = 365  # plays older than this are deleted (user, 2026-12-10)

# A play on a probable record: none of the user's records, and placed there by a guess, which
# stores the record's page and artist with the play (0.3; a MusicBrainz number is always one). A
# play on one of the user's Discogs records stores neither, so with the Discogs token removed (the
# cached collection gone) those plays do not all become probable records (user, 2026-12-30).
_PROBABLE_PLAY = (
    "release_id > 0 AND release_id NOT IN (SELECT release_id FROM discogs_releases)"  # noqa: S608 - a constant
    f" AND (release_id >= {MUSICBRAINZ_ID_BASE}"
    " OR json_extract(details_json, '$.release_link') IS NOT NULL"
    " OR json_extract(details_json, '$.release_artist') IS NOT NULL)"
)

MIN_UNKNOWN_SECONDS = 20.0  # shorter unrecognized passages (a needle set down, noise) are not kept
DAY_SECONDS = 86400.0

# outcomes of a Discogs prediction
OUTCOME_PREDICTED = "predicted"
OUTCOME_CONFIRMED = "confirmed"
OUTCOME_NOT_CONFIRMED = "not confirmed"


@dataclass(frozen=True)
class PlayRecord:
    """One closed passage, as the page shows it."""

    passage_id: str
    started_at: float  # unix time
    seconds: float
    track_id: int | None = None
    artist: str | None = None
    title: str | None = None
    album: str | None = None
    artwork: str | None = None
    release_id: int | None = None
    position: str | None = None
    via: str | None = None  # None = not recognized
    outcome: str | None = None
    identified_after: float | None = None
    requests: int = 0
    source: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PlayUpdate:
    """A later change to a play already reported (only the given fields change)."""

    passage_id: str
    changes: dict[str, Any]


_UPDATABLE = frozenset(
    {
        "track_id",
        "artist",
        "title",
        "album",
        "artwork",
        "release_id",
        "position",
        "via",
        "outcome",
        "seconds",
    }
)
# details_json["parts"]: the passages that continued this play after a quiet moment (engine
# REJOIN_*); a PlayUpdate with "parts" adds to the list, and forgetting the play forgets them too
PARTS = "parts"
# details_json["cut_short"]: the play clearly stopped before its song's end (engine
# TimelinePart.cut_short: a needle lifted or moved); a side of the play history ends after it
CUT_SHORT = "cut_short"
# details_json of a play on a guessed record: its page and artist (Probable records); a PlayUpdate
# with them sets them (a play placed on a record found later, PlayPart.place_earlier)
RELEASE_DETAILS = ("release_link", "release_artist")


class HistoryStore:
    """Blocking access to the play history and the page's views of the database."""

    def __init__(self, db: FingerprintDatabase) -> None:
        """Use the tables of db (schema v4)."""
        self._db = db

    def add(self, play: PlayRecord) -> None:
        """
        Store a play (a passage reported twice keeps its first row).

        A track forgotten while it played (2026-12-26: Forget on the Learned tracks page during the
        song; the insert failed on the foreign key) leaves the play without a track, as forgetting
        does to its earlier plays.
        """
        row = asdict(play)
        row["details_json"] = json.dumps(row.pop("details"), ensure_ascii=False)
        with self._db.transaction() as db:
            if (
                play.track_id is not None
                and db.execute("SELECT 1 FROM tracks WHERE id=?", (play.track_id,)).fetchone()
                is None
            ):
                row["track_id"] = None
            columns = ", ".join(row)
            marks = ", ".join("?" for _ in row)
            db.execute(
                f"INSERT INTO plays({columns}) VALUES({marks}) ON CONFLICT(passage_id) DO NOTHING",
                tuple(row.values()),
            )

    def update(self, update: PlayUpdate) -> None:
        """Apply a later change to a stored play; unknown fields are ignored."""
        changes = {k: v for k, v in update.changes.items() if k in _UPDATABLE}
        parts = [str(p) for p in update.changes.get(PARTS) or []]
        with self._db.transaction() as db:
            linked = {k: update.changes[k] for k in RELEASE_DETAILS if k in update.changes}
            if (parts or CUT_SHORT in update.changes or linked) and (
                row := db.execute(
                    "SELECT details_json FROM plays WHERE passage_id=?", (update.passage_id,)
                ).fetchone()
            ):
                details = json.loads(row[0] or "{}")
                if parts:
                    details[PARTS] = [*details.get(PARTS, []), *parts]
                if CUT_SHORT in update.changes:
                    details[CUT_SHORT] = bool(update.changes[CUT_SHORT])
                details.update(linked)
                changes["details_json"] = json.dumps(details, ensure_ascii=False)
            if not changes:
                return
            assignments = ", ".join(f"{column}=?" for column in changes)
            db.execute(
                f"UPDATE plays SET {assignments} WHERE passage_id=?",  # noqa: S608 - fixed columns
                (*changes.values(), update.passage_id),
            )

    def parts(self, passage_id: str) -> list[str]:
        """Return the passages that continued a play after a quiet moment (see PARTS)."""
        with self._db.transaction() as db:
            row = db.execute(
                "SELECT details_json FROM plays WHERE passage_id=?", (passage_id,)
            ).fetchone()
        if row is None:
            return []
        return [str(p) for p in json.loads(row[0] or "{}").get(PARTS, [])]

    def delete(self, passage_ids: list[str]) -> int:
        """Remove plays from the history (a play the user forgot); return how many."""
        with self._db.transaction() as db:
            return sum(
                db.execute("DELETE FROM plays WHERE passage_id=?", (p,)).rowcount
                for p in passage_ids
            )

    def relabel(
        self, *, track_id: int | None, passage_id: str | None, changes: dict[str, Any]
    ) -> int:
        """Change the names (and record) of all plays of a track, or of one play; return how many."""
        changes = {k: v for k, v in changes.items() if k in _UPDATABLE}
        if not changes or (track_id is None) == (passage_id is None):
            return 0
        assignments = ", ".join(f"{column}=?" for column in changes)
        where, value = (
            ("track_id", track_id) if track_id is not None else ("passage_id", passage_id)
        )
        with self._db.transaction() as db:
            return int(
                db.execute(
                    f"UPDATE plays SET {assignments} WHERE {where}=?",  # noqa: S608 - fixed columns
                    [*changes.values(), value],
                ).rowcount
            )

    def covers(self, release_ids: set[int]) -> dict[int, str]:
        """Return the cover of each of these records that has one."""
        if not release_ids:
            return {}
        marks = ",".join("?" * len(release_ids))
        with self._db.transaction() as db:
            rows = db.execute(
                f"SELECT release_id, cover_url FROM discogs_releases"  # noqa: S608 - only marks
                f" WHERE release_id IN ({marks}) AND cover_url IS NOT NULL AND cover_url <> ''",
                sorted(release_ids),
            ).fetchall()
        return {int(release_id): str(cover) for release_id, cover in rows}

    def play_track(self, passage_id: str) -> int | bool | None:
        """Return a play's learned track id (None: none), False when the play is not there."""
        with self._db.transaction() as db:
            row = db.execute(
                "SELECT track_id FROM plays WHERE passage_id=?", (passage_id,)
            ).fetchone()
        if row is None:
            return False
        return None if row[0] is None else int(row[0])

    def prune(self, now: float, keep_days: float = KEEP_DAYS) -> int:
        """Delete plays older than keep_days; return how many."""
        with self._db.transaction() as db:
            return int(
                db.execute(
                    "DELETE FROM plays WHERE started_at < ?", (now - keep_days * DAY_SECONDS,)
                ).rowcount
            )

    def recent(
        self, limit: int = 50, before: float | None = None, since: float | None = None
    ) -> list[dict[str, Any]]:
        """
        Return the latest plays, newest first.

        before: only plays that started earlier; since: only plays that started then or later
        (a period on the Played page).
        """
        with self._db.transaction() as db:
            db.row_factory = _dict_row
            rows = db.execute(
                "SELECT p.*, EXISTS(SELECT 1 FROM reference_windows r"
                " WHERE r.passage_id = p.passage_id) AS learned FROM plays p"
                " WHERE p.started_at < ? AND p.started_at >= ? ORDER BY p.started_at DESC LIMIT ?",
                (
                    before if before is not None else time.time() + DAY_SECONDS,
                    since if since is not None else 0.0,
                    limit,
                ),
            ).fetchall()
        for row in rows:
            row["details"] = json.loads(row.pop("details_json") or "{}")
            row["learned"] = bool(row["learned"])
        return rows

    def count(self, since: float | None = None) -> int:
        """Return how many plays the history holds (since: started then or later)."""
        with self._db.transaction() as db:
            row = db.execute(
                "SELECT COUNT(*) FROM plays WHERE started_at >= ?",
                (since if since is not None else 0.0,),
            ).fetchone()
        return int(row[0])

    def probable_records(self) -> list[dict[str, Any]]:
        """
        Return the records guessed for plays that are none of the user's records, most played first.

        A play keeps the guessed record it was placed on (release id and position; since 0.3 also
        its page and artist): records the user plays but has not saved or added to Discogs.
        Per record: its plays, the tracks heard (with the service's names, for when the record's
        may not be shown), the last play and the names of its latest play.
        """
        with self._db.transaction() as db:
            rows = db.execute(
                "SELECT release_id, position, artist, title, album, artwork, started_at,"  # noqa: S608 - fixed
                f" details_json FROM plays WHERE {_PROBABLE_PLAY} ORDER BY started_at DESC"
            ).fetchall()
        records: dict[int, dict[str, Any]] = {}
        for release_id, position, artist, title, album, artwork, started, details_json in rows:
            details = json.loads(details_json or "{}")
            service = details.get("service_metadata") or {}
            record = records.setdefault(
                int(release_id),
                {
                    "release_id": int(release_id),
                    "title": album,
                    "artist": details.get("release_artist"),
                    "cover_url": artwork,
                    "link": None,
                    "last_played": float(started),
                    "plays": 0,
                    "tracks": {},
                    # the service's names (stored only where they differ from the shown ones)
                    "service_album": service.get("album") if service else album,
                    "service_artwork": service.get("artwork") if service else artwork,
                },
            )
            record["plays"] += 1
            record["title"] = record["title"] or album
            record["artist"] = record["artist"] or details.get("release_artist")
            record["link"] = record["link"] or details.get("release_link")
            key = str(position or "")
            track = record["tracks"].setdefault(
                key,
                {
                    "position": position,
                    "artist": artist,
                    "title": title,
                    "times_played": 0,
                    "service_artist": service.get("artist") if service else artist,
                    "service_title": service.get("title") if service else title,
                },
            )
            track["times_played"] += 1
        found = []
        for record in records.values():
            tracks = sorted(
                record.pop("tracks").values(), key=lambda t: _position_order(t["position"])
            )
            if not record["artist"]:  # a play from before 0.3: the artist heard most on it
                names = [t["artist"] for t in tracks if t["artist"]]
                record["artist"] = max(set(names), key=names.count) if names else None
            found.append({**record, "tracks": tracks})
        found.sort(key=lambda r: (-r["plays"], -r["last_played"]))
        return found

    def probable_count(self) -> int:
        """Return how many probable records there are (see probable_records)."""
        with self._db.transaction() as db:
            row = db.execute(
                f"SELECT COUNT(DISTINCT release_id) FROM plays WHERE {_PROBABLE_PLAY}"  # noqa: S608 - fixed
            ).fetchone()
        return int(row[0])

    def release_plays(self, release_id: int) -> int:
        """Return how many plays are placed on a record (a probable one: none of the user's)."""
        with self._db.transaction() as db:
            row = db.execute(
                f"SELECT COUNT(*) FROM plays WHERE release_id=? AND {_PROBABLE_PLAY}",  # noqa: S608 - fixed
                (release_id,),
            ).fetchone()
        return int(row[0])

    def release_link(self, release_id: int) -> str | None:
        """Return the page of a guessed record, as its latest play with one keeps it."""
        with self._db.transaction() as db:
            row = db.execute(
                "SELECT json_extract(details_json, '$.release_link') FROM plays"
                " WHERE release_id=? AND json_extract(details_json, '$.release_link') IS NOT NULL"
                " ORDER BY started_at DESC LIMIT 1",
                (release_id,),
            ).fetchone()
        return None if row is None else str(row[0])

    def forget_record(self, release_id: int) -> int:
        """
        Unlink a guessed record from its plays and learned tracks ("not mine"); return the plays.

        The plays keep the service's names (the record's are Discogs or MusicBrainz content,
        shown only with the record).
        """
        with self._db.transaction() as db:
            rows = db.execute(
                "SELECT passage_id, details_json FROM plays WHERE release_id=?", (release_id,)
            ).fetchall()
            for passage_id, details_json in rows:
                details = json.loads(details_json or "{}")
                for key in ("release_link", "release_artist"):
                    details.pop(key, None)
                names = {"album": None, "artwork": None}
                if service := details.get("service_metadata"):
                    names = {k: service.get(k) for k in ("artist", "title", "album", "artwork")}
                assignments = "".join(f", {column}=?" for column in names)
                db.execute(
                    f"UPDATE plays SET release_id=NULL, position=NULL, details_json=?{assignments}"  # noqa: S608 - fixed columns
                    " WHERE passage_id=?",
                    [json.dumps(details, ensure_ascii=False), *names.values(), passage_id],
                )
            linked = db.execute(
                "SELECT id, metadata_json FROM tracks WHERE json_extract(metadata_json, ?) = ?",
                (f"$.{DISCOGS_RELEASE_ID}", release_id),
            ).fetchall()
            for track_id, metadata_json in linked:
                metadata = json.loads(str(metadata_json))
                metadata.pop(DISCOGS_RELEASE_ID, None)
                metadata.pop(DISCOGS_POSITION, None)
                db.execute(
                    "UPDATE tracks SET metadata_json=? WHERE id=?",
                    (json.dumps(metadata, ensure_ascii=False, separators=(",", ":")), track_id),
                )
        return len(rows)

    def tracks(self) -> list[dict[str, Any]]:
        """Return every learned track with its plays, size and last play, newest learned first."""
        with self._db.transaction() as db:
            db.row_factory = _dict_row
            rows = db.execute(
                "SELECT t.id, t.metadata_json, t.created_at,"
                " COUNT(DISTINCT r.passage_id) AS kept_plays, COUNT(r.id) AS references_count,"
                " COALESCE(SUM(r.landmark_count), 0) AS landmarks,"
                " (SELECT COUNT(*) FROM plays p WHERE p.track_id = t.id) AS times_played,"
                " (SELECT MAX(p.started_at) FROM plays p WHERE p.track_id = t.id) AS last_played"
                " FROM tracks t LEFT JOIN reference_windows r ON r.track_id = t.id"
                " GROUP BY t.id ORDER BY t.id DESC"
            ).fetchall()
            on_records = self._on_records(db)
        tracks = []
        for row in rows:
            metadata = json.loads(row.pop("metadata_json"))
            tracks.append(
                {
                    **row,
                    "artist": metadata.get("artist"),
                    "title": metadata.get("title"),
                    "album": metadata.get("album"),
                    "artwork": metadata.get("artwork"),
                    "duration_seconds": metadata.get("duration_seconds"),
                    "aliases": len(metadata.get(ALIASES) or []),
                    "records": on_records.get(int(row["id"]), []),
                }
            )
        return tracks

    @staticmethod
    def _on_records(db: Any) -> dict[int, list[dict[str, Any]]]:
        """Map learned track ids to the collection records they are on (Discogs' copy)."""
        db.row_factory = None
        rows = db.execute(
            "SELECT r.release_id, r.title, r.cover_url, t.position, t.artist, t.title,"
            " r.tracks_fetched_at FROM discogs_tracks t"
            " JOIN discogs_releases r ON r.release_id = t.release_id"
            " ORDER BY r.release_id, t.track_index"
        ).fetchall()
        if not rows:
            return {}
        learned_rows = db.execute("SELECT id, track_key, metadata_json FROM tracks").fetchall()
        learned = _learned_by_title(learned_rows)
        links = _links(learned_rows)
        found: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for release_id, release, cover, position, artist, title, fetched in rows:
            track_id = links.get((int(release_id), str(position)))
            if track_id is None:
                track_id = _find_learned(learned, artist, title)
            if track_id is not None:
                found[track_id].append(
                    {
                        "release_id": int(release_id),
                        "title": release,
                        "cover_url": cover,
                        "position": position,
                        "tracklist_fetched_at": fetched,
                    }
                )
        return found

    def track_plays(self, track_id: int) -> list[dict[str, Any]]:
        """Return the learned plays of one track: passage, references, when learned."""
        with self._db.transaction() as db:
            db.row_factory = _dict_row
            return list(
                db.execute(
                    "SELECT r.passage_id, COUNT(*) AS references_count,"
                    " MIN(r.passage_offset_seconds) AS first_offset,"
                    " MAX(r.passage_offset_seconds) AS last_offset, MIN(r.created_at) AS learned_at,"
                    " (SELECT p.started_at FROM plays p WHERE p.passage_id = r.passage_id)"
                    " AS started_at"
                    " FROM reference_windows r WHERE r.track_id=? GROUP BY r.passage_id"
                    " ORDER BY learned_at DESC",
                    (track_id,),
                ).fetchall()
            )

    def records(self) -> list[dict[str, Any]]:
        """
        Return the collection's records with, per track, whether it has been learned.

        A record track counts as learned when a learned track (or one of its aliases) has the
        same title and a shared artist, or when a play of it on this record was confirmed.
        """
        with self._db.transaction() as db:
            releases = db.execute(
                "SELECT release_id, title, artist, year, cover_url, tracks_fetched_at"
                " FROM discogs_releases ORDER BY artist, title"
            ).fetchall()
            record_tracks = db.execute(
                "SELECT release_id, position, side, artist, title, duration_seconds"
                " FROM discogs_tracks ORDER BY release_id, track_index"
            ).fetchall()
            learned_rows = db.execute("SELECT id, track_key, metadata_json FROM tracks").fetchall()
            played = db.execute(
                "SELECT release_id, position, COUNT(*), MAX(started_at) FROM plays"
                " WHERE release_id IS NOT NULL GROUP BY release_id, position"
            ).fetchall()
        learned = _learned_by_title(learned_rows)
        links = _links(learned_rows)
        lengths = {int(r[0]): _learned_length(json.loads(str(r[2]))) for r in learned_rows}
        plays = {(int(r[0]), str(r[1])): (int(r[2]), float(r[3])) for r in played}
        per_release: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for release_id, position, side, artist, title, duration in record_tracks:
            times, last = plays.get((int(release_id), str(position)), (0, None))
            learned_id = links.get((int(release_id), str(position))) or _find_learned(
                learned, artist, title
            )
            length = (
                (float(duration), "record")
                if duration
                else lengths.get(learned_id)
                if learned_id is not None
                else None
            )
            per_release[int(release_id)].append(
                {
                    "position": position,
                    "side": side,
                    "artist": artist,
                    "title": title,
                    "duration_seconds": duration,  # the record's own (Discogs or entered)
                    # what the page shows: the record's length, else what was learned
                    "length_seconds": length[0] if length else None,
                    "length_source": length[1] if length else None,
                    "learned_track_id": learned_id,
                    "times_played": times,
                    "last_played": last,
                }
            )
        return [
            {
                "release_id": int(release_id),
                "title": title,
                "artist": artist,
                "year": year,
                "cover_url": cover,
                "tracklist_fetched_at": fetched,
                "own": is_own(int(release_id)),
                "tracks": per_release.get(int(release_id), []),
            }
            for release_id, title, artist, year, cover, fetched in releases
        ]


def _learned_length(metadata: dict[str, Any]) -> tuple[float, str] | None:
    """
    Return a learned track's length and where it comes from, for a record without one.

    "measured": seen twice on the turntable (adopted); "measured once": one observation, not
    confirmed; "service": the recognition service's (often another edit, so not confirmed).
    Measured lengths are turntable seconds, ending where the music fell below the threshold.
    """
    value = metadata.get("duration_seconds")
    if metadata.get(DURATION_SOURCE) == "observed" and _is_number(value):
        return float(value), "measured"
    observed = [v for v in metadata.get(OBSERVED_DURATIONS) or [] if _is_number(v)]
    if observed:
        return float(observed[-1]), "measured once"
    if _is_number(value) and float(value) > 0:
        return float(value), "service"
    return None


def _position_order(position: str | None) -> tuple[int, str, int, str]:
    """Sort record positions as on the record: A1, A2, ..., A10, B1, then 1, 2; none last."""
    text = (position or "").upper()
    found = re.match(r"([A-Z]*)(\d*)", text)
    side, number = (found[1], found[2]) if found else ("", "")
    return (0 if text else 1, side, int(number) if number else 0, text)


def _is_number(value: Any) -> TypeIs[float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _dict_row(cursor: Any, row: tuple[Any, ...]) -> dict[str, Any]:
    return {column[0]: value for column, value in zip(cursor.description, row, strict=True)}


@dataclass
class _Learned:
    """Learned tracks by title, aliases included: exact title keys and close-spelling words."""

    by_key: dict[str, list[tuple[str, int]]] = field(default_factory=lambda: defaultdict(list))
    # title_words per word count: only titles with as many words can be close (close_words)
    by_length: dict[int, list[tuple[list[str], str, int]]] = field(
        default_factory=lambda: defaultdict(list)
    )


def _learned_by_title(rows: Any) -> _Learned:
    """Index learned tracks by title, aliases included, as (artist key, track id)."""
    learned = _Learned()
    for track_id, key, metadata_json in rows:
        keys = [str(key), *json.loads(str(metadata_json)).get(ALIASES, [])]
        for one in keys:
            artist, _, title = one.partition("\x1f")
            learned.by_key[title].append((artist, int(track_id)))
            words = title_words(title)
            learned.by_length[len(words)].append((words, artist, int(track_id)))
    return learned


def _links(rows: Any) -> dict[tuple[int, str], int]:
    """Map (release id, position) to the learned track linked to it (page or record context)."""
    links: dict[tuple[int, str], int] = {}
    for track_id, _key, metadata_json in rows:
        metadata = json.loads(str(metadata_json))
        release_id, position = metadata.get(DISCOGS_RELEASE_ID), metadata.get(DISCOGS_POSITION)
        if isinstance(release_id, int) and isinstance(position, str):
            links[release_id, position] = int(track_id)
    return links


def _find_learned(learned: _Learned, artist: str, title: str) -> int | None:
    """
    Return the id of the learned track a record track is, or None.

    The same title (any artist on a various-artists record), else the same act with a title
    spelled differently ("Romeo & Juliet" on Discogs, "Romeo and Juliet" learned; close_words).
    """
    various = artist_key(artist) in {"", "various"}
    for learned_artist, track_id in learned.by_key.get(title_key(title), []):
        if various or same_artist(learned_artist, artist):
            return track_id
    if various:
        return None
    words = title_words(title)
    for learned_words, learned_artist, track_id in learned.by_length.get(len(words), []):
        if close_words(words, learned_words) and same_artist(learned_artist, artist):
            return track_id
    return None


class PlayLog:
    """Write the engine's play reports in order, in the background."""

    def __init__(
        self,
        store: HistoryStore,
        run_blocking: Callable[..., Awaitable[Any]],
        logger: Any,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Write through store, off the event loop with run_blocking."""
        self._store = store
        self._run_blocking = run_blocking
        self._logger = logger
        self._clock = clock
        self._queue: asyncio.Queue[PlayRecord | PlayUpdate] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._pruned_on: int | None = None

    def report(self, event: PlayRecord | PlayUpdate) -> None:
        """Queue a play or an update (called from the engine, returns at once)."""
        self._queue.put_nowait(event)
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._drain())

    async def _drain(self) -> None:
        while not self._queue.empty():
            event = self._queue.get_nowait()
            try:
                if isinstance(event, PlayRecord):
                    await self._run_blocking(self._store.add, event)
                    await self._prune_daily()
                else:
                    await self._run_blocking(self._store.update, event)
            except asyncio.CancelledError:
                raise
            except Exception:
                self._logger.exception("Could not store a play in the history")

    async def _prune_daily(self) -> None:
        day = int(self._clock() // DAY_SECONDS)
        if day != self._pruned_on:
            self._pruned_on = day
            await self._run_blocking(self._store.prune, self._clock())

    async def close(self) -> None:
        """Write what is still queued."""
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
