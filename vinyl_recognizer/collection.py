"""
The user's Discogs collection, cached in the fingerprint database.

MA-independent. ``sync_collection`` reads the collection list at most once a day (a provider
start on a day that was already synced reads nothing). A release's tracklist is fetched once,
just in time: when a song by its act plays (``RecordLookup``) or the record is opened on the
page, never all at once (the catalog's rule against library sweeps). ``CollectionStore`` answers which collection tracks an identified track can be, and what
follows it on the same side. All store methods are blocking: call them through a thread offload.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from .collection_index import CollectionIndex
from .database import DISCOGS_POSITION, DISCOGS_RELEASE_ID, artist_key, title_key
from .discogs import CollectionItem, DiscogsClient, DiscogsError, DiscogsRelease
from .name_keys import (
    artist_keys,
    close_keys,
    core_words,
    loose_words,
    same_act,
    same_main_keys,
    similar_keys,
    title_keys,
)

if TYPE_CHECKING:
    import logging
    from collections.abc import Awaitable, Callable

    from .database import FingerprintDatabase
    from .guess import RecordGuesser
    from .history_records import PlayedRecords

STATE_USERNAME = "username"
STATE_SYNCED_ON = "synced_on"  # local date (YYYY-MM-DD) of the last complete sync
# Discogs API Terms of Use (2025-05-27) 5.: Content may not be displayed when it is more than 6
# hours older than Discogs' own pages. The collection list (used, not shown) is read once a day;
# a release is fetched again right before its names/cover are shown when its copy is older.
DISPLAY_MAX_AGE_HOURS = 6.0
# A predicted play whose length did not fit (and that no recognition service confirmed) is kept
# under this state key prefix until the track plays again: see UnconfirmedPlay.
_UNCONFIRMED_PREFIX = "unconfirmed:"

# Records the user entered on the page (no Discogs needed) live in the same tables with a negative
# release id: Discogs never lists, replaces or deletes them, and no 6-hour rule applies to them.
OWN_FORMAT = "Own"
MAX_OWN_TRACKS = 200
# Another act's track with the same title counts only when its length fits the identified track's
# (both known). User, 2026-12-17: Tom Odell "Hold Me" (189 s) was shown as Fleetwood Mac "Hold Me"
# (225 s, Greatest Hits) while Long Way Down was out of the collection for a guess test.
TITLE_ONLY_LENGTH_TOLERANCE_SECONDS = 15.0
_OWN_LINE = re.compile(
    r"^\s*(?P<pos>[A-Za-z]{1,2}\d{1,3}[a-z]?|\d{1,3})[.):]?\s+(?P<rest>.+?)"
    r"(?:\s+(?P<len>\d{1,2}:\d\d(?::\d\d)?))?\s*$"
)


def is_own(release_id: int) -> bool:
    """Return whether a record was entered by the user (not from Discogs)."""
    return release_id < 0


def parse_tracklist(text: str, record_artist: str) -> list[tuple[str, str, str, float | None]]:
    """
    Parse a tracklist the user typed: one track per line, "A1 Title", "A1 Artist - Title 3:20".

    Returns (position, artist, title, seconds); the record's artist when a line names none.
    Raises ValueError naming the first line that cannot be read.
    """
    from .discogs import parse_duration  # noqa: PLC0415 - small helper, no import cycle

    tracks: list[tuple[str, str, str, float | None]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        found = _OWN_LINE.match(line)
        if found is None:
            msg = f"line {number}: start with a position, e.g. A1 or 1, then the title"
            raise ValueError(msg)
        artist, sep, title = found["rest"].partition(" - ")
        if not sep:
            artist, title = record_artist, found["rest"]
        position = found["pos"].upper() if found["pos"][0].isalpha() else found["pos"]
        if position[-1].isalpha() and position[:-1][-1:].isdigit():
            position = position[:-1] + position[-1].lower()  # "A1a"
        tracks.append(
            (position, artist.strip() or record_artist, title.strip(), parse_duration(found["len"]))
        )
    if not tracks:
        msg = "add at least one track"
        raise ValueError(msg)
    if len(tracks) > MAX_OWN_TRACKS:
        msg = f"at most {MAX_OWN_TRACKS} tracks"
        raise ValueError(msg)
    return tracks


@dataclass(frozen=True)
class CollectionTrack:
    """A track of a release in the user's collection."""

    release_id: int
    release_title: str
    release_artist: str
    year: int | None
    cover_url: str | None
    track_index: int  # tracklist order, from 0
    position: str  # "A1", "B2", ...
    side: str  # "A", "B", ... or "" without sides
    artist: str
    title: str
    duration_seconds: float | None
    # on a record guessed from a Discogs search (guess.py), not in the user's collection, and not
    # trusted yet: its predictions need a recognition, its length alone confirms nothing
    guessed: bool = False
    # on a side of the play history (history_records.py), not a record: never stored as a play's
    # record, never shown as one
    from_history: bool = False
    # the release's page (a guessed record, Discogs or MusicBrainz): kept with its plays, so the
    # page can offer the record later (Probable records)
    release_link: str | None = None


def from_play_history(release_id: int) -> bool:
    """Return whether a release id is a side from the play history (history_records: below 0)."""
    return release_id < 0


@dataclass(frozen=True)
class UnconfirmedPlay:
    """
    A predicted play of a collection track that could not be confirmed (user, 2026-12-10).

    Its length did not fit the record's and no recognition service confirmed it. If the track is
    predicted again at the same place on the record, ends at the same length and sounds the same
    (these fingerprints), the record's name is followed after all. Our own fingerprints of our
    own audio, kept locally.
    """

    played_seconds: float
    threshold: float  # silence threshold of the gap that ended it
    windows: list[tuple[float, dict[str, list[int]]]]  # (window end, 1/16 fingerprints)

    def to_json(self) -> str:
        """Return the play as JSON."""
        return json.dumps(
            {
                "played": self.played_seconds,
                "threshold": self.threshold,
                "windows": [[end, hashes] for end, hashes in self.windows],
            },
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, text: str) -> UnconfirmedPlay | None:
        """Return the play stored as JSON, or None if it cannot be read."""
        try:
            data = json.loads(text)
            return cls(
                float(data["played"]),
                float(data["threshold"]),
                [(float(end), dict(hashes)) for end, hashes in data["windows"]],
            )
        except ValueError, TypeError, KeyError:
            return None


def _unconfirmed_key(track: CollectionTrack) -> str:
    return f"{_UNCONFIRMED_PREFIX}{track.release_id}:{track.track_index}"


@dataclass(frozen=True)
class SyncResult:
    """What one sync did."""

    skipped: bool  # already synced today for this username
    releases: int = 0  # in the collection now
    added: int = 0
    removed: int = 0
    tracklists: int = 0  # fetched in this sync
    error: str | None = None  # the sync stopped early (retried at the next start or day)
    merged: tuple[str, ...] = ()  # own records replaced by the same record on Discogs


def same_artist(a: str, b: str) -> bool:
    """
    Return whether two artist lines name the same act, leniently.

    Services and Discogs credit duets and features differently ("Peabo Bryson & Roberta Flack"
    vs "Peabo Bryson"), so one shared credited artist is enough. Only used after the titles
    already match.
    """
    return same_act(artist_keys(a), artist_keys(b))


def close_title(a: str, b: str) -> bool:
    """
    Return whether two titles are the same apart from spelling.

    Spelling differences between a service and Discogs, measured 2026-12-12 on 321 learned
    tracks against the user's collection: a dropped g (Walkin'/Walking, Lovin/Loving), a
    possessive or plural s (Joe Turner's Blues/Joe Turner Blues, The Sounds/Sound Of Silence),
    "/" with or without spaces, "&" for "and" (Romeo & Juliet, 2026-12-12), and one typo
    (Massachusets, I Started A Hoke, Mamy). The approach follows beets' string_dist (normalize,
    then a small edit distance): the words compared leniently must be equal, except one word
    that may differ by one edit when it has 5+ letters or the title has 3+ words.
    """
    return close_keys(title_keys(a), title_keys(b))


def title_words(title: str) -> list[str]:
    """Return a title's words as close_words compares them (compute once, compare often)."""
    return list(loose_words(title))


def same_main_title(a: str, b: str) -> bool:
    """
    Return whether two titles are one song named with different subtitles.

    Mark Knopfler, 2026-12-15: Shazam's "Going Home: Theme Of The Local Hero" for Discogs' "Going
    Home (Theme From The Local Hero)". Only when at least one of them has a subtitle, and only used
    with the same act and fitting lengths (spelled_tracks).
    """
    return same_main_keys(title_keys(a), title_keys(b))


def similar_title(a: str, b: str) -> bool:
    """
    Return whether two titles name the same song, leniently (only within one record).

    Services name a record's track differently (measured 2026-12-10 on 321 learned tracks: 35
    had no exact match on the user's record): "Father Figure - Live" / "Father Figure", "Dark End
    of the Street" / "The Dark End Of The Street", "(I Love You) For Sentimental Reasons" / "For
    Sentimental Reasons", "Just Out of Reach" / "Just Out Of Reach (Of My Two Empty Arms)".
    Bracketed parts and "the/a/and" are ignored; a title of 3+ words may be the start of the other;
    spelling differences count as the same (close_title), and so do other subtitles ("Going Home:
    Theme Of The Local Hero" / "Going Home (Theme From The Local Hero)", same_main_title).
    Too loose for the whole collection; used for the record that plays. The keys of each title
    are computed once (name_keys).
    """
    return similar_keys(title_keys(a), title_keys(b))


def _move_release(db: Any, old_id: int, new_id: int) -> None:
    """Point learned-track links and plays from one release to another (in a transaction)."""
    positions = {
        str(row[0]).upper()
        for row in db.execute("SELECT position FROM discogs_tracks WHERE release_id=?", (new_id,))
    }
    linked = db.execute(
        "SELECT id, metadata_json FROM tracks WHERE json_extract(metadata_json, ?) = ?",
        (f"$.{DISCOGS_RELEASE_ID}", old_id),
    ).fetchall()
    for track_id, metadata_json in linked:
        metadata = json.loads(str(metadata_json))
        if str(metadata.get(DISCOGS_POSITION) or "").upper() in positions:
            metadata[DISCOGS_RELEASE_ID] = new_id
        else:
            metadata.pop(DISCOGS_RELEASE_ID, None)
            metadata.pop(DISCOGS_POSITION, None)
        db.execute(
            "UPDATE tracks SET metadata_json=? WHERE id=?",
            (json.dumps(metadata, ensure_ascii=False, separators=(",", ":")), track_id),
        )
    for (position,) in db.execute(
        "SELECT DISTINCT position FROM plays WHERE release_id=?", (old_id,)
    ).fetchall():
        moved = str(position or "").upper() in positions
        db.execute(
            "UPDATE plays SET release_id=?, position=? WHERE release_id=? AND position IS ?",
            (new_id if moved else None, position if moved else None, old_id, position),
        )


# per database: how often its collection tables were written (CollectionStore._forget_index)
_GENERATIONS: weakref.WeakKeyDictionary[FingerprintDatabase, int] = weakref.WeakKeyDictionary()
_GENERATION_LOCK = threading.Lock()


class CollectionStore:
    """Blocking access to the cached collection in the fingerprint database."""

    def __init__(self, db: FingerprintDatabase) -> None:
        """Use the tables of db (schema v3)."""
        self._db = db
        # the fallbacks' index (collection_index), built on first use; every write of any store
        # on this database moves the database's collection generation on, which drops it
        self._index: CollectionIndex | None = None
        self._index_generation = -1
        self._index_lock = threading.Lock()

    def _forget_index(self) -> None:
        """Move this database's collection generation on: every store's index is stale now."""
        with _GENERATION_LOCK:
            _GENERATIONS[self._db] = _GENERATIONS.get(self._db, 0) + 1

    def collection_index(self) -> CollectionIndex:
        """Return the fallbacks' index of the whole collection, built once per change (blocking)."""
        with self._index_lock:
            with _GENERATION_LOCK:
                generation = _GENERATIONS.get(self._db, 0)
            if self._index is not None and generation == self._index_generation:
                return self._index
            with self._db.transaction() as db:
                rows = db.execute(
                    "SELECT t.release_id, t.track_index, t.artist, t.title, t.duration_seconds,"
                    " r.artist FROM discogs_tracks t"
                    " JOIN discogs_releases r ON r.release_id = t.release_id"
                    " ORDER BY t.release_id, t.track_index"
                ).fetchall()
                untracked = db.execute(
                    "SELECT release_id, artist FROM discogs_releases"
                    " WHERE release_id > 0 AND tracks_fetched_at IS NULL"
                    " ORDER BY date_added DESC, release_id"
                ).fetchall()
            self._index, self._index_generation = CollectionIndex(rows, untracked), generation
            return self._index

    def _tracks_at(self, places: list[tuple[int, int]]) -> list[CollectionTrack]:
        """Return the collection tracks at these (release id, track index) places, in order."""
        if not places:
            return []
        with self._db.transaction() as db:
            rows = [
                db.execute(
                    f"SELECT {self._TRACK_COLUMNS} FROM discogs_tracks t"  # noqa: S608 - fixed columns
                    " JOIN discogs_releases r ON r.release_id = t.release_id"
                    " WHERE t.release_id=? AND t.track_index=?",
                    place,
                ).fetchone()
                for place in places
            ]
        return [self._track(row) for row in rows if row is not None]

    def state(self) -> dict[str, str]:
        """Return the sync state (username, date of the last complete sync)."""
        with self._db.transaction() as db:
            return {
                str(k): str(v)
                for k, v in db.execute(
                    "SELECT key, value FROM discogs_state WHERE key NOT LIKE ?",
                    (f"{_UNCONFIRMED_PREFIX}%",),
                )
            }

    def set_state(self, **values: str) -> None:
        """Store sync state values."""
        with self._db.transaction() as db:
            db.executemany(
                "INSERT INTO discogs_state(key, value) VALUES(?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                list(values.items()),
            )

    def clear(self) -> None:
        """Forget the cached collection and its sync state (another account, or Discogs off)."""
        with self._db.transaction() as db:  # the user's own records stay
            db.execute("DELETE FROM discogs_tracks WHERE release_id > 0")
            db.execute("DELETE FROM discogs_releases WHERE release_id > 0")
            db.execute("DELETE FROM discogs_state")
        self._forget_index()

    def replace_collection(self, items: list[CollectionItem]) -> tuple[int, int]:
        """
        Make the cached releases equal to items; return (added, removed).

        Known releases keep their tracklist; releases no longer in the collection go, with it.
        The fallbacks' index is dropped only when it changes: a record added or removed, or a
        record's artist (the re-read for a track on none of the records, up to every 10 minutes,
        mostly changes nothing; issue #5: rebuilding cost ~0.5 s of GIL on an HA Green).
        """
        with self._db.transaction() as db:
            known = {
                int(row[0]): str(row[1])
                for row in db.execute(
                    "SELECT release_id, artist FROM discogs_releases WHERE release_id > 0"
                )
            }
            wanted = {item.release_id for item in items}
            index_changed = wanted != set(known) or any(
                known[item.release_id] != item.artist for item in items if item.release_id in known
            )
            for item in items:
                db.execute(
                    "INSERT INTO discogs_releases(release_id, title, artist, year, formats_json,"
                    " cover_url, date_added) VALUES(?, ?, ?, ?, ?, ?, ?)"
                    " ON CONFLICT(release_id) DO UPDATE SET title=excluded.title,"
                    " artist=excluded.artist, year=excluded.year,"
                    " formats_json=excluded.formats_json,"
                    " cover_url=COALESCE(discogs_releases.cover_url, excluded.cover_url),"
                    " date_added=excluded.date_added",
                    (
                        item.release_id,
                        item.title,
                        item.artist,
                        item.year,
                        json.dumps(list(item.formats)),
                        item.cover_url,
                        item.date_added,
                    ),
                )
            gone = set(known) - wanted
            db.executemany(
                "DELETE FROM discogs_releases WHERE release_id=?", [(rid,) for rid in gone]
            )
        if index_changed:
            self._forget_index()
        return len(wanted - set(known)), len(gone)

    def releases_without_tracklist(self) -> list[int]:
        """Return the cached releases whose tracklist was not fetched yet, newest first."""
        with self._db.transaction() as db:
            rows = db.execute(
                "SELECT release_id FROM discogs_releases WHERE tracks_fetched_at IS NULL"
                " ORDER BY date_added DESC, release_id"
            ).fetchall()
        return [int(row[0]) for row in rows]

    def untracked_by_artist(self, artist: str, compilations: bool = True) -> list[int]:  # noqa: FBT001, FBT002 - run_blocking passes positionals
        """
        Return the user's records whose tracklist was not read yet that may hold a song by artist.

        Its act's records (newest first), then the compilations ("Various", newest first): a song
        on a compilation is credited to its own act, never to "Various".
        """
        index = self.collection_index()
        own = index.untracked_by_act(artist_keys(artist))
        return [*own, *index.untracked_compilations] if compilations else own

    def unread_copies(self, release_id: int, artist: str, title: str) -> list[int]:
        """
        Return the user's Discogs records not read yet that are this release or of the same name.

        For a record the guesser found (guess.py): a search reads one pressing per master, often
        not the user's, so the same act and title count too (the user's own pressing first).
        """
        with self._db.transaction() as db:
            rows = db.execute(
                "SELECT release_id, artist, title FROM discogs_releases"
                " WHERE release_id > 0 AND tracks_fetched_at IS NULL"
                " ORDER BY date_added DESC, release_id"
            ).fetchall()
        name = (artist_key(artist), title_key(title))
        same = [int(r) for r, _, _ in rows if int(r) == release_id]
        named = [
            int(r)
            for r, a, t in rows
            if int(r) != release_id and (artist_key(str(a)), title_key(str(t))) == name
        ]
        return [*named, *same]

    def twins_without_tracklist(self) -> list[int]:
        """
        Return Discogs records without a tracklist that have an own record of the same name.

        Their tracklists are read at the sync, so an own record later added to Discogs can be
        merged (own_duplicates compares the tracklists): a handful, the user's own doing.
        """
        with self._db.transaction() as db:
            releases = db.execute(
                "SELECT release_id, artist, title, tracks_fetched_at FROM discogs_releases"
            ).fetchall()
        own = {(artist_key(str(a)), title_key(str(t))) for r, a, t, _ in releases if is_own(int(r))}
        return [
            int(r)
            for r, a, t, fetched in releases
            if not is_own(int(r))
            and fetched is None
            and (artist_key(str(a)), title_key(str(t))) in own
        ]

    def save_tracklist(self, release: DiscogsRelease) -> None:
        """Store (or replace) a release's tracklist; its cover from the release wins."""
        with self._db.transaction() as db:
            db.execute("DELETE FROM discogs_tracks WHERE release_id=?", (release.release_id,))
            db.executemany(
                "INSERT INTO discogs_tracks(release_id, track_index, position, side, artist,"
                " title, duration_seconds, artist_key, title_key)"
                " VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        release.release_id,
                        index,
                        track.position,
                        track.side,
                        track.artist,
                        track.title,
                        track.duration_seconds,
                        artist_key(track.artist),
                        title_key(track.title),
                    )
                    for index, track in enumerate(release.tracks)
                ],
            )
            db.execute(
                "UPDATE discogs_releases SET tracks_fetched_at=CURRENT_TIMESTAMP,"
                " cover_url=COALESCE(?, cover_url) WHERE release_id=?",
                (release.cover_url, release.release_id),
            )
        self._forget_index()

    def tracklist_age_hours(self, release_id: int) -> float | None:
        """Return how old a release's cached tracklist is; None when never fetched or unknown."""
        with self._db.transaction() as db:
            row = db.execute(
                "SELECT (julianday('now') - julianday(tracks_fetched_at)) * 24"
                " FROM discogs_releases WHERE release_id=?",
                (release_id,),
            ).fetchone()
        return None if row is None or row[0] is None else float(row[0])

    def save_tracklist_of_new(self, release: DiscogsRelease) -> None:
        """Add a release with its tracklist (offline replays and tests: no collection listing)."""
        with self._db.transaction() as db:
            db.execute(
                "INSERT OR IGNORE INTO discogs_releases(release_id, title, artist, year,"
                " formats_json) VALUES(?, ?, ?, ?, ?)",
                (
                    release.release_id,
                    release.title,
                    release.artist,
                    release.year,
                    json.dumps(list(release.formats)),
                ),
            )
        self.save_tracklist(release)

    def mark_tracklist_missing(self, release_id: int) -> None:
        """Remember that a release has no readable tracklist (e.g. removed from Discogs)."""
        with self._db.transaction() as db:
            db.execute(
                "UPDATE discogs_releases SET tracks_fetched_at=CURRENT_TIMESTAMP"
                " WHERE release_id=?",
                (release_id,),
            )

    _TRACK_COLUMNS = (
        "t.release_id, r.title, r.artist, r.year, r.cover_url, t.track_index, t.position,"
        " t.side, t.artist, t.title, t.duration_seconds"
    )

    @staticmethod
    def _track(row: Any) -> CollectionTrack:
        return CollectionTrack(
            release_id=int(row[0]),
            release_title=str(row[1]),
            release_artist=str(row[2]),
            year=int(row[3]) if row[3] is not None else None,
            cover_url=row[4],
            track_index=int(row[5]),
            position=str(row[6]),
            side=str(row[7]),
            artist=str(row[8]),
            title=str(row[9]),
            duration_seconds=float(row[10]) if row[10] is not None else None,
        )

    def find_tracks(
        self, artist: str, title: str, length_seconds: float | None = None
    ) -> list[CollectionTrack]:
        """
        Return every collection track an identified track can be (same title, same act).

        Several results mean the track is on more than one record in the collection (an album
        and a compilation, or two pressings); the caller decides which record is playing.

        When no track has this title and act, a track with the same title by another act counts
        (title_only_tracks): the music comes from the user's own records, and services often name
        another release of the song (2026-12-10: "Pocket Songs Karaoke - I Write the Songs (In
        the Style Of: Barry Manilow) [Vocal Demo Karaoke Version]" for "David Johnson - I Write
        The Songs" on a compilation), unless both lengths are known and differ (length_seconds:
        the identified track's, from the service).
        """
        with self._db.transaction() as db:
            rows = db.execute(
                f"SELECT {self._TRACK_COLUMNS} FROM discogs_tracks t"  # noqa: S608 - fixed columns
                " JOIN discogs_releases r ON r.release_id = t.release_id"
                " WHERE t.title_key=? ORDER BY t.release_id, t.track_index",
                (title_key(title),),
            ).fetchall()
        found = [track for track in map(self._track, rows) if same_artist(track.artist, artist)]
        return (
            found
            or self.spelled_tracks(artist, title, length_seconds)
            or self.title_only_tracks(artist, title, length_seconds)
        )

    def spelled_tracks(
        self, artist: str, title: str, length_seconds: float | None = None
    ) -> list[CollectionTrack]:
        """
        Return the collection tracks of this act whose title differs only in spelling.

        "Romeo and Juliet" for Discogs' "Romeo & Juliet", "Walking" for "Walkin'" (close_title).
        Only the same act: the title alone is not enough for the whole collection. A title that
        differs only in its subtitle counts too when both lengths are known and fit
        (same_main_title, within TITLE_ONLY_LENGTH_TOLERANCE_SECONDS).
        """
        wanted = title_keys(title)
        return self._tracks_at(
            [
                (track.release_id, track.track_index)
                for track in self.collection_index().by_act(artist_keys(artist))
                if close_keys(title_keys(track.title), wanted)
                or (
                    length_seconds is not None
                    and track.duration_seconds is not None
                    and abs(track.duration_seconds - length_seconds)
                    <= TITLE_ONLY_LENGTH_TOLERANCE_SECONDS
                    and same_main_keys(title_keys(track.title), wanted)
                )
            ]
        )

    def title_only_tracks(
        self, artist: str, title: str, length_seconds: float | None = None
    ) -> list[CollectionTrack]:
        """
        Return the collection tracks with the same title by another act.

        Not when the collection holds this act elsewhere: then its own record (not listed with
        this title) more likely plays than another act's (on 321 learned tracks, 2026-12-10:
        Roger Whittaker's "Moonshadow" would have shown Cat Stevens' record; the other 16 title-
        only matches were right: Silk Sonic for Bruno Mars, Hall & Oates, a karaoke credit).
        Nor when both lengths are known and differ by more than TITLE_ONLY_LENGTH_TOLERANCE_SECONDS:
        then it is another song by that name.
        """
        index = self.collection_index()
        if index.has_act(artist_keys(artist)):
            return []
        return self._tracks_at(
            [
                (track.release_id, track.track_index)
                for track in index.by_core_words(core_words(title))
                if length_seconds is None
                or track.duration_seconds is None
                or abs(track.duration_seconds - length_seconds)
                <= TITLE_ONLY_LENGTH_TOLERANCE_SECONDS
            ]
        )

    def tracklist(self, release_id: int) -> list[CollectionTrack]:
        """Return a cached release's tracks in order (empty when unknown)."""
        with self._db.transaction() as db:
            rows = db.execute(
                f"SELECT {self._TRACK_COLUMNS} FROM discogs_tracks t"  # noqa: S608 - fixed columns
                " JOIN discogs_releases r ON r.release_id = t.release_id"
                " WHERE t.release_id=? ORDER BY t.track_index",
                (release_id,),
            ).fetchall()
        return [self._track(row) for row in rows]

    def on_record(self, release_id: int, title: str) -> list[CollectionTrack]:
        """Return the tracks of one record with this title: the exact title, else a similar one."""
        tracks = self.tracklist(release_id)
        key = title_key(title)
        if exact := [t for t in tracks if title_key(t.title) == key]:
            return exact
        return [t for t in tracks if similar_title(t.title, title)]

    def next_on_side(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the track after this one on the same side; None at the end of a side."""
        if not track.side:
            return None
        following = [
            t for t in self.tracklist(track.release_id) if t.track_index > track.track_index
        ]
        if following and following[0].side == track.side:
            return following[0]
        return None

    def previous_on_side(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the track before this one on the same side; None at the start of a side."""
        if not track.side:
            return None
        before = [t for t in self.tracklist(track.release_id) if t.track_index < track.track_index]
        if before and before[-1].side == track.side:
            return before[-1]
        return None

    def track_at(self, release_id: int, position: str) -> CollectionTrack | None:
        """Return the track at this position of a cached release, if any."""
        return next((t for t in self.tracklist(release_id) if t.position == position), None)

    def play_counts(self, tracks: list[CollectionTrack]) -> dict[int, int]:
        """Return per release how often one of these record tracks played (the play history)."""
        counts: dict[int, int] = {}
        with self._db.transaction() as db:
            for track in tracks:
                (count,) = db.execute(
                    "SELECT COUNT(*) FROM plays WHERE release_id=? AND position=?",
                    (track.release_id, track.position),
                ).fetchone()
                counts[track.release_id] = counts.get(track.release_id, 0) + int(count)
        return counts

    def unconfirmed_play(self, track: CollectionTrack) -> UnconfirmedPlay | None:
        """Return the kept unconfirmed play of this track, if any."""
        with self._db.transaction() as db:
            row = db.execute(
                "SELECT value FROM discogs_state WHERE key=?", (_unconfirmed_key(track),)
            ).fetchone()
        return None if row is None else UnconfirmedPlay.from_json(str(row[0]))

    def keep_unconfirmed_play(self, track: CollectionTrack, play: UnconfirmedPlay | None) -> None:
        """Keep this unconfirmed play of the track (replacing an older one); None forgets it."""
        with self._db.transaction() as db:
            if play is None:
                db.execute("DELETE FROM discogs_state WHERE key=?", (_unconfirmed_key(track),))
            else:
                db.execute(
                    "INSERT INTO discogs_state(key, value) VALUES(?, ?)"
                    " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (_unconfirmed_key(track), play.to_json()),
                )

    def has_release(self, release_id: int) -> bool:
        """Return whether a record is in the cached collection (or the user's own records)."""
        with self._db.transaction() as db:
            return (
                db.execute(
                    "SELECT 1 FROM discogs_releases WHERE release_id=?", (release_id,)
                ).fetchone()
                is not None
            )

    def discogs_count(self) -> int:
        """Return how many Discogs releases are cached (the user's own records not counted)."""
        with self._db.transaction() as db:
            return int(
                db.execute("SELECT COUNT(*) FROM discogs_releases WHERE release_id > 0").fetchone()[
                    0
                ]
            )

    def save_own_record(  # noqa: PLR0913, PLR0917 - one record's fields
        self,
        release_id: int | None,
        title: str,
        artist: str,
        year: int | None,
        cover_url: str | None,
        tracks: list[tuple[str, str, str, float | None]],
    ) -> int:
        """Store a record the user entered (release_id None: a new one); return its id."""
        from .discogs import DiscogsRelease, DiscogsTrack, side_of  # noqa: PLC0415

        with self._db.transaction() as db:
            if release_id is None:
                lowest = db.execute("SELECT MIN(release_id) FROM discogs_releases").fetchone()[0]
                release_id = min(-1, int(lowest or 0) - 1)
            elif not is_own(release_id):
                msg = "only your own records can be changed"
                raise ValueError(msg)
            db.execute(
                "INSERT INTO discogs_releases(release_id, title, artist, year, formats_json,"
                " cover_url, date_added) VALUES(?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(release_id) DO UPDATE SET title=excluded.title,"
                " artist=excluded.artist, year=excluded.year, cover_url=excluded.cover_url",
                (
                    release_id,
                    title,
                    artist,
                    year,
                    json.dumps([OWN_FORMAT]),
                    cover_url,
                    time.strftime("%Y-%m-%d"),
                ),
            )
        self.save_tracklist(
            DiscogsRelease(
                release_id,
                title,
                artist,
                year,
                (OWN_FORMAT,),
                None,
                tuple(DiscogsTrack(p, side_of(p), a, t, d) for p, a, t, d in tracks),
            )
        )
        with self._db.transaction() as db:  # save_tracklist keeps a cover; this one may clear it
            db.execute(
                "UPDATE discogs_releases SET cover_url=? WHERE release_id=?",
                (cover_url, release_id),
            )
        return release_id

    def delete_own_record(self, release_id: int) -> bool:
        """Delete a record the user entered; False when there is none with this id."""
        if not is_own(release_id):
            return False
        with self._db.transaction() as db:
            db.execute("DELETE FROM discogs_tracks WHERE release_id=?", (release_id,))
            deleted = bool(
                db.execute(
                    "DELETE FROM discogs_releases WHERE release_id=?", (release_id,)
                ).rowcount
            )
        self._forget_index()
        return deleted

    def own_duplicates(self) -> list[tuple[int, int, bool]]:
        """
        Return own records that are also in the Discogs collection: (own id, Discogs id, same).

        Same artist and title (normalized); same = every own track's position has the same
        title on the Discogs record (its tracklist read), so it can be merged without asking.
        """
        with self._db.transaction() as db:
            releases = db.execute(
                "SELECT release_id, artist, title, tracks_fetched_at FROM discogs_releases"
            ).fetchall()
            tracks = db.execute(
                "SELECT release_id, position, title_key FROM discogs_tracks"
            ).fetchall()
        tracklists: dict[int, dict[str, str]] = {}
        for release_id, position, key in tracks:
            tracklists.setdefault(int(release_id), {})[str(position).upper()] = str(key)
        discogs: dict[tuple[str, str], list[tuple[int, bool]]] = {}
        for release_id, artist, title, fetched in releases:
            if not is_own(int(release_id)):
                key = (artist_key(str(artist)), title_key(str(title)))
                discogs.setdefault(key, []).append((int(release_id), fetched is not None))
        found = []
        for release_id, artist, title, _ in releases:
            if not is_own(int(release_id)):
                continue
            own = tracklists.get(int(release_id), {})
            for other, read in discogs.get((artist_key(str(artist)), title_key(str(title))), []):
                theirs = tracklists.get(other, {})
                same = read and bool(own) and all(theirs.get(p) == k for p, k in own.items())
                found.append((int(release_id), other, same))
        # a record that fits one of several Discogs copies merges into that one
        return sorted(found, key=lambda item: (item[0], not item[2], item[1]))

    def merge_own_record(self, own_id: int, discogs_id: int) -> bool:
        """
        Replace an own record by the same record on Discogs; False when either is missing.

        Learned tracks linked to it and its plays move to the Discogs record where that has the
        position; elsewhere the link is dropped (the names stay). 2026-12-11: the user added
        a record to Discogs that they had entered themselves first.
        """
        if not is_own(own_id) or is_own(discogs_id):
            return False
        with self._db.transaction() as db:
            if not db.execute(
                "SELECT COUNT(*) = 2 FROM discogs_releases WHERE release_id IN (?, ?)",
                (own_id, discogs_id),
            ).fetchone()[0]:
                return False
            _move_release(db, own_id, discogs_id)
            db.execute(
                "DELETE FROM discogs_state WHERE key LIKE ?", (f"{_UNCONFIRMED_PREFIX}{own_id}:%",)
            )
            db.execute("DELETE FROM discogs_tracks WHERE release_id=?", (own_id,))
            db.execute("DELETE FROM discogs_releases WHERE release_id=?", (own_id,))
        self._forget_index()
        return True

    def record_named(self, artist: str, title: str) -> int | None:
        """Return a stored record (own or Discogs) with this artist and title, own ones first."""
        wanted = (artist_key(artist), title_key(title))
        with self._db.transaction() as db:
            rows = db.execute("SELECT release_id, artist, title FROM discogs_releases").fetchall()
        matches = [
            int(release_id)
            for release_id, other_artist, other_title in rows
            if (artist_key(str(other_artist)), title_key(str(other_title))) == wanted
        ]
        return min(matches, key=lambda r: (not is_own(r), abs(r)), default=None)

    def adopt_guess(self, guessed_id: int, release_id: int) -> bool:
        """
        Move a guessed record's links and plays to a stored record; False if that is missing.

        The user saved a guessed record as their own, or added a pressing of it to Discogs:
        learned tracks linked to the guess and its plays move to that record where it has the
        same position (elsewhere the link is dropped, the names stay).
        """
        with self._db.transaction() as db:
            if not db.execute(
                "SELECT COUNT(*) FROM discogs_releases WHERE release_id=?", (release_id,)
            ).fetchone()[0]:
                return False
            _move_release(db, guessed_id, release_id)
        return True

    def merge_own_duplicates(self) -> list[str]:
        """Merge every own record whose tracklist matches a Discogs record's; return their names."""
        merged = []
        names = {
            int(r[0]): f"{r[1]} - {r[2]}"
            for r in self._db_rows("SELECT release_id, artist, title FROM discogs_releases")
        }
        done: set[int] = set()
        for own_id, discogs_id, same in self.own_duplicates():
            if same and own_id not in done and self.merge_own_record(own_id, discogs_id):
                done.add(own_id)
                merged.append(names.get(own_id, str(own_id)))
        return merged

    def _db_rows(self, sql: str) -> list[Any]:
        with self._db.transaction() as db:
            return list(db.execute(sql).fetchall())

    def counts(self) -> tuple[int, int]:
        """Return (releases, tracks) cached."""
        with self._db.transaction() as db:
            releases = db.execute("SELECT COUNT(*) FROM discogs_releases").fetchone()[0]
            tracks = db.execute("SELECT COUNT(*) FROM discogs_tracks").fetchone()[0]
        return int(releases), int(tracks)


async def sync_collection(  # noqa: PLR0913 - the sync and its context
    client: DiscogsClient,
    store: CollectionStore,
    username: str | None,
    today: str,
    run_blocking: Callable[..., Awaitable[Any]],
    *,
    force: bool = False,
) -> SyncResult:
    """
    Bring the cached collection up to date, at most once per local day.

    :param username: Whose collection to read; None = the token's own account.
    :param today: The local date as YYYY-MM-DD; a sync that completed today is not repeated.
    :param run_blocking: Runs a blocking store call off the event loop (e.g. asyncio.to_thread).
    :param force: Read it now even when done today (the page's refresh button).
    """
    state = await run_blocking(store.state)
    if force:
        state = {k: v for k, v in state.items() if k != STATE_SYNCED_ON}
    if username is None and state.get(STATE_SYNCED_ON) == today and state.get(STATE_USERNAME):
        # own account, done today: not even an identity request (own records added to Discogs
        # since are merged all the same: at a restart, not only tomorrow)
        return SyncResult(
            skipped=True, merged=tuple(await run_blocking(store.merge_own_duplicates))
        )
    try:
        name = username or await client.username()
        if state.get(STATE_USERNAME) not in {None, name}:
            await run_blocking(store.clear)  # another account: its collection starts over
            state = {}
        if state.get(STATE_SYNCED_ON) == today:
            merged = await run_blocking(store.merge_own_duplicates)
            return SyncResult(skipped=True, merged=tuple(merged))
        items = [item async for item in client.collection(name)]
    except DiscogsError as err:
        return SyncResult(skipped=False, error=str(err))
    added, removed = await run_blocking(store.replace_collection, items)
    await run_blocking(
        store.set_state, **{STATE_USERNAME: name, STATE_LIST_READ_AT: str(time.time())}
    )
    fetched = 0
    error = None
    # No sweep over the collection's tracklists (catalog rule against library sweeps, 2026-12-25):
    # a record's tracklist is read when a song by its act plays (RecordLookup) or when it is
    # opened on the page; here only those of records the user also entered as their own.
    for release_id in await run_blocking(store.twins_without_tracklist):
        try:
            release = await client.release(release_id)
        except DiscogsError as err:
            if err.status == 404:
                await run_blocking(store.mark_tracklist_missing, release_id)
                continue
            error = str(err)
            break
        await run_blocking(store.save_tracklist, release)
        fetched += 1
    if error is None:
        await run_blocking(store.set_state, **{STATE_SYNCED_ON: today})
    merged = await run_blocking(store.merge_own_duplicates)
    return SyncResult(
        skipped=False,
        releases=len(items),
        added=added,
        removed=removed,
        tracklists=fetched,
        error=error,
        merged=tuple(merged),
    )


STATE_LIST_READ_AT = "list_read_at"  # unix time the collection list was last read
# A recognized track on none of the user's records may be on one added to Discogs today: the
# collection is read again (0.1.2; until then only the next day, or with the page's refresh button,
# so "add it on Discogs, put it on" got no record context that day). Not when the list was read
# less than this long ago, so playing a record that is not in the collection costs at most a few
# list requests an hour (1 identity request + 1 per 100 records, plus new records' tracklists).
RESYNC_MIN_AGE_SECONDS = 600.0


async def resync_for_unknown(  # noqa: PLR0913 - the sync and its context
    client: DiscogsClient,
    store: CollectionStore,
    today: str,
    run_blocking: Callable[..., Awaitable[Any]],
    now: float,
    *,
    min_age_seconds: float = RESYNC_MIN_AGE_SECONDS,
) -> SyncResult | None:
    """Read the collection again for a track on none of the records; None when read just now."""
    state = await run_blocking(store.state)
    try:
        read_at = float(state.get(STATE_LIST_READ_AT) or 0.0)
    except ValueError:
        read_at = 0.0
    if now - read_at < min_age_seconds:
        return None
    return await sync_collection(client, store, None, today, run_blocking, force=True)


async def refresh_collection_list(
    client: DiscogsClient,
    store: CollectionStore,
    run_blocking: Callable[..., Awaitable[Any]],
    now: float,
    max_age_hours: float = DISPLAY_MAX_AGE_HOURS,
) -> bool:
    """
    Read the collection list again before it is shown, when the copy is too old (terms, 5.).

    One request per 100 records; tracklists are not fetched here. Returns whether the cached
    list may be shown now (False: too old and Discogs could not be reached).
    """
    state = await run_blocking(store.state)
    try:
        read_at = float(state.get(STATE_LIST_READ_AT) or 0.0)
    except ValueError:
        read_at = 0.0
    if now - read_at < max_age_hours * 3600:
        return True
    try:
        name = state.get(STATE_USERNAME) or await client.username()
        items = [item async for item in client.collection(name)]
    except DiscogsError:
        return False
    await run_blocking(store.replace_collection, items)
    await run_blocking(store.set_state, **{STATE_USERNAME: name, STATE_LIST_READ_AT: str(now)})
    return True


async def refresh_for_display(
    client: DiscogsClient | None,
    store: CollectionStore,
    release_id: int,
    run_blocking: Callable[..., Awaitable[Any]],
    max_age_hours: float = DISPLAY_MAX_AGE_HOURS,
) -> bool:
    """
    Fetch a release again when its cached copy is too old to show (Discogs API terms, 5.).

    Returns whether the cached copy may be shown now: True when it is fresh or was refreshed,
    False when it is too old and Discogs could not be reached (show the service's names then).
    """
    if is_own(release_id):
        return True  # the user's own record: no Discogs content
    if not await run_blocking(store.has_release, release_id):
        # no longer in the collection (removed on Discogs; its copy is gone): never fetch it again,
        # it is not the user's record any more (2026-12-11: the Played page failed on such a play)
        return False
    age = await run_blocking(store.tracklist_age_hours, release_id)
    if age is not None and age < max_age_hours:
        return True
    if client is None:
        return False
    try:
        release = await client.release(release_id)
    except DiscogsError:
        return False
    await run_blocking(store.save_tracklist, release)
    return True


class RecordSource(Protocol):
    """What the engine asks about the user's records (see RecordLookup; fakes in tests)."""

    async def candidates(
        self, artist: str, title: str, length_seconds: float | None = None
    ) -> list[CollectionTrack]:
        """Return the collection tracks an identified track can be."""
        ...

    async def in_collection(
        self, artist: str, title: str, length_seconds: float | None = None
    ) -> list[CollectionTrack]:
        """Return the user's tracks with this name; only looks (a check of an answer not taken)."""
        ...

    async def placed(self, artist: str, title: str) -> list[CollectionTrack]:
        """Return where an earlier play is on the records known now (only looks), likeliest first."""
        ...

    async def following(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the next track on the same side, None at the end of a side."""
        ...

    async def on_record(self, release_id: int, title: str) -> list[CollectionTrack]:
        """Return the tracks of one record with this title, whoever the artist is."""
        ...

    async def preceding(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the track before this one on the same side, None at the start of a side."""
        ...

    async def track_at(self, release_id: int, position: str) -> CollectionTrack | None:
        """Return the track at this position of a record (a remembered link), if any."""
        ...

    async def for_display(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the track as Discogs has it now (refreshed if needed), None if not showable."""
        ...

    async def play_counts(self, tracks: list[CollectionTrack]) -> dict[int, int]:
        """Return per release how often one of these record tracks played."""
        ...

    async def unconfirmed(self, track: CollectionTrack) -> UnconfirmedPlay | None:
        """Return the kept unconfirmed play of this track, if any."""
        ...

    async def keep_unconfirmed(self, track: CollectionTrack, play: UnconfirmedPlay | None) -> None:
        """Keep an unconfirmed play of this track (None: forget it)."""
        ...


# A song by an act whose records' tracklists were not read yet reads at most this many of them per
# lookup (newest first; 1.5 s apart): most acts have one to three records in a collection.
JUST_IN_TIME_MAX_RELEASES = 5
# the user's records a guess may be (its pressing, or another of the same name) read per guess
GUESS_OWN_COPIES_MAX = 2


class RecordLookup:
    """The collection store and the Discogs client behind the engine's record context."""

    def __init__(  # noqa: PLR0913 - the record sources, each optional but the collection
        self,
        store: CollectionStore,
        client: DiscogsClient | None,
        run_blocking: Callable[..., Awaitable[Any]],
        *,
        on_unknown: Callable[[], None] | None = None,
        guesser: RecordGuesser | None = None,
        played: PlayedRecords | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        """
        Answer from store; refresh a release through client before it is shown (None: own only).

        on_unknown is called when a recognized track is on none of the records (resync_for_unknown).
        guesser (guess.py): the records a Discogs search found for tracks on none of the records;
        they are answered like collection records, flagged as guessed. played
        (history_records.py): for a track on none of them either, the side of the play history
        it was played on last time, answered the same way.
        """
        self._store = store
        self._client = client
        self._run_blocking = run_blocking
        self._on_unknown = on_unknown
        self._guesser = guesser
        self._played = played
        self._logger = logger
        self._reading = asyncio.Lock()  # one just-in-time read at a time: no release twice
        if guesser is not None:
            guesser.use_collection(self.read_own_copies)

    async def _read_tracklists_of(self, artist: str, *, compilations: bool = True) -> int:
        """
        Read the tracklists of the user's records by this act not read yet; return how many.

        Just in time, for a song that plays (the catalog's rule against library sweeps: the
        collection list is read page by page, a record's tracklist only when it may play).
        compilations: also the compilations ("Various") not read yet, for a song on none of the
        records read so far.
        """
        if self._client is None:
            return 0
        async with self._reading:
            waiting = await self._run_blocking(
                self._store.untracked_by_artist, artist, compilations
            )
            read = 0
            for release_id in waiting[:JUST_IN_TIME_MAX_RELEASES]:
                try:
                    release = await self._client.release(release_id)
                except DiscogsError as err:
                    if err.status == 404:
                        await self._run_blocking(self._store.mark_tracklist_missing, release_id)
                        continue
                    break  # Discogs asks to wait, or cannot be reached: the next song tries again
                await self._run_blocking(self._store.save_tracklist, release)
                read += 1
        if read and self._logger is not None:
            self._logger.info(
                "Discogs: read the tracklists of %d of your records by %s (%d more waiting)",
                read,
                artist,
                max(0, len(waiting) - read),
            )
        return read

    async def read_own_copies(self, release: DiscogsRelease) -> list[DiscogsRelease]:
        """
        Read the tracklists of the user's records the guesser found but not read yet; return them.

        A record filed under another act than its songs (Love Unlimited Orchestra on Barry
        White's Love's Theme) is not read just in time by artist (_read_tracklists_of); a search
        for the songs heard finds it (2026-12-25, the 0.2.6 port). At most
        GUESS_OWN_COPIES_MAX of them; the found release itself costs no request.
        """
        async with self._reading:
            waiting = await self._run_blocking(
                self._store.unread_copies, release.release_id, release.artist, release.title
            )
            read: list[DiscogsRelease] = []
            for release_id in waiting[:GUESS_OWN_COPIES_MAX]:
                own = release if release_id == release.release_id else None
                if own is None:
                    if self._client is None:
                        continue
                    try:
                        own = await self._client.release(release_id)
                    except DiscogsError as err:
                        if err.status == 404:
                            await self._run_blocking(self._store.mark_tracklist_missing, release_id)
                            continue
                        break
                await self._run_blocking(self._store.save_tracklist, own)
                read.append(own)
        return read

    def _guessed(self, release_id: int) -> bool:
        return self._guesser is not None and self._guesser.has(release_id)

    def guess_agreed(self, track: CollectionTrack) -> bool:
        """Return whether all guessed records predict this track (RecordGuesser.agreed)."""
        return (
            self._guesser is not None
            and self._guessed(track.release_id)
            and self._guesser.agreed(track)
        )

    def _from_history(self, release_id: int) -> bool:
        return self._played is not None and self._played.has(release_id)

    async def candidates(
        self, artist: str, title: str, length_seconds: float | None = None
    ) -> list[CollectionTrack]:
        """Return the collection tracks an identified track can be (length: the service's)."""
        found: list[CollectionTrack] = await self._run_blocking(
            self._store.find_tracks, artist, title, length_seconds
        )
        # A song found on one record still reads its act's other records not read yet, so they
        # compete from its first song (2026-12-30: Operator from The Definitive Croce was placed
        # on Time In A Bottle, the only Croce record read, and its next tracks were predicted
        # from it). Compilations only for a song on none of the records read: reading them for
        # every song would read the whole "Various" shelf, one song at a time.
        if await self._read_tracklists_of(artist, compilations=not found):
            found = await self._run_blocking(self._store.find_tracks, artist, title, length_seconds)
        if found:
            if self._guesser is not None:
                self._guesser.note_known()
            return found
        if self._on_unknown is not None:
            self._on_unknown()
        if self._guesser is not None:
            self._guesser.heard_track(artist, title)
            found = self._guesser.lookup(artist, title)
        if not found and self._played is not None:
            found = await self._run_blocking(self._played.find, artist, title)
        return found

    async def in_collection(
        self, artist: str, title: str, length_seconds: float | None = None
    ) -> list[CollectionTrack]:
        """
        Return the user's tracks with this name, without the side effects of candidates.

        For a check of an answer that may not be taken (Record.contradicts): it is not heard yet
        (no guess, no Discogs re-read for a track on no record).
        """
        found: list[CollectionTrack] = await self._run_blocking(
            self._store.find_tracks, artist, title, length_seconds
        )
        return found

    async def placed(self, artist: str, title: str) -> list[CollectionTrack]:
        """
        Return where an earlier play is on the records known now, likeliest first.

        The user's records first, else the guessed ones; nothing is heard or searched (a play that
        ended before its record was found, PlayPart.place_earlier).
        """
        found = await self.in_collection(artist, title)
        if not found and self._guesser is not None:
            found = self._guesser.lookup(artist, title)
        return found

    async def following(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the next track on the same side, None at the end of a side."""
        if self._played is not None and self._from_history(track.release_id):
            return self._played.following(track)
        if self._guesser is not None and self._guessed(track.release_id):
            return self._guesser.following(track)
        result: CollectionTrack | None = await self._run_blocking(self._store.next_on_side, track)
        return result

    async def preceding(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the track before this one on the same side, None at the start of a side."""
        if self._played is not None and self._from_history(track.release_id):
            return self._played.preceding(track)
        if self._guesser is not None and self._guessed(track.release_id):
            return self._guesser.preceding(track)
        result: CollectionTrack | None = await self._run_blocking(
            self._store.previous_on_side, track
        )
        return result

    async def track_at(self, release_id: int, position: str) -> CollectionTrack | None:
        """Return the track at this position of a record (a remembered link), if any."""
        if self._played is not None and self._from_history(release_id):
            return self._played.track_at(release_id, position)
        if self._guesser is not None and self._guessed(release_id):
            return self._guesser.track_at(release_id, position)
        result: CollectionTrack | None = await self._run_blocking(
            self._store.track_at, release_id, position
        )
        return result

    async def on_record(self, release_id: int, title: str) -> list[CollectionTrack]:
        """
        Return the tracks of one record with this title, whoever the artist is.

        The exact title first; else a similar one (similar_title: services name a record's
        tracks differently).
        """
        if self._played is not None and self._from_history(release_id):
            return self._played.on_record(release_id, title)
        if self._guesser is not None and self._guessed(release_id):
            return self._guesser.on_record(release_id, title)
        found: list[CollectionTrack] = await self._run_blocking(
            self._store.on_record, release_id, title
        )
        return found

    async def play_counts(self, tracks: list[CollectionTrack]) -> dict[int, int]:
        """
        Return per release how often one of these record tracks played.

        Guessed records have no plays: they count how many Discogs users own them, so the most
        owned one is shown while several fit (only shown: no prediction or link from it).
        """
        if played := [t for t in tracks if t.from_history]:
            return {t.release_id: 0 for t in played}  # a side played before: no plays as a record
        guessed = [t for t in tracks if self._guessed(t.release_id)]
        if self._guesser is not None and guessed:
            return self._guesser.have_counts(guessed)
        counts: dict[int, int] = await self._run_blocking(self._store.play_counts, tracks)
        return counts

    async def for_display(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the track as Discogs has it now (refreshed if needed), None if not showable."""
        if self._played is not None and self._from_history(track.release_id):
            return self._played.for_display(track)
        if self._guesser is not None and self._guessed(track.release_id):
            return self._guesser.for_display(track)
        if not await refresh_for_display(
            self._client, self._store, track.release_id, self._run_blocking
        ):
            return None
        tracks: list[CollectionTrack] = await self._run_blocking(
            self._store.tracklist, track.release_id
        )
        return next((t for t in tracks if t.track_index == track.track_index), None)

    async def unconfirmed(self, track: CollectionTrack) -> UnconfirmedPlay | None:
        """Return the kept unconfirmed play of this track, if any."""
        if track.guessed or self._guessed(track.release_id):
            return None  # nothing is kept for a guessed record
        play: UnconfirmedPlay | None = await self._run_blocking(self._store.unconfirmed_play, track)
        return play

    async def keep_unconfirmed(self, track: CollectionTrack, play: UnconfirmedPlay | None) -> None:
        """Keep an unconfirmed play of this track (None: forget it)."""
        if track.guessed or self._guessed(track.release_id):
            return
        await self._run_blocking(self._store.keep_unconfirmed_play, track, play)
