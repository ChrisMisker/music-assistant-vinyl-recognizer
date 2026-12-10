"""
The user's Discogs collection, cached in the fingerprint database.

MA-independent. ``sync_collection`` reads the collection at most once a day (a provider start
on a day that was already synced reads nothing) and fetches the tracklist of each release only
once. ``CollectionStore`` answers which collection tracks an identified track can be, and what
follows it on the same side. All store methods are blocking: call them through a thread offload.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from .database import artist_key, title_key
from .discogs import CollectionItem, DiscogsClient, DiscogsError, DiscogsRelease

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from .database import FingerprintDatabase

STATE_USERNAME = "username"
STATE_SYNCED_ON = "synced_on"  # local date (YYYY-MM-DD) of the last complete sync
# Discogs API Terms of Use (2025-05-27) 5.: Content may not be displayed when it is more than 6
# hours older than Discogs' own pages. The collection list (used, not shown) is read once a day;
# a release is fetched again right before its names/cover are shown when its copy is older.
DISPLAY_MAX_AGE_HOURS = 6.0
# A predicted play whose length did not fit (and that no recognition service confirmed) is kept
# under this state key prefix until the track plays again: see UnconfirmedPlay.
_UNCONFIRMED_PREFIX = "unconfirmed:"

# separators between credited artists: "A & B", "A feat. B", "A, B", "A and B", "A x B"
_ARTIST_SPLIT = re.compile(r"\s*(?:&|,|\+|/|\b(?:and|feat|featuring|ft|with|vs|x)\b\.?)\s*")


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


def _artists(key: str) -> set[str]:
    # "The Love Unlimited Orchestra" and "Love Unlimited Orchestra": one act
    return {part.removeprefix("the ") for part in _ARTIST_SPLIT.split(key) if part}


def same_artist(a: str, b: str) -> bool:
    """
    Return whether two artist lines name the same act, leniently.

    Services and Discogs credit duets and features differently ("Peabo Bryson & Roberta Flack"
    vs "Peabo Bryson"), so one shared credited artist is enough. Only used after the titles
    already match.
    """
    key_a, key_b = artist_key(a), artist_key(b)
    if not key_a or not key_b:
        return False
    return key_a == key_b or bool(_artists(key_a) & _artists(key_b))


_BRACKETED = re.compile(r"\([^()]*\)")
_FILLER_WORDS = frozenset({"the", "a", "an", "and"})
# a title that is the start of the other: "Could It Be" for "Could It Be I'm In Love"
_MIN_PREFIX_WORDS = 3


def _core_words(title: str) -> list[str]:
    key = title_key(title)  # edition suffixes gone, " - Live" turned into "(live)"
    core = _BRACKETED.sub(" ", key)
    words = [w for w in core.replace("&", " and ").split() if w not in _FILLER_WORDS]
    return words or key.split()


def similar_title(a: str, b: str) -> bool:
    """
    Return whether two titles name the same song, leniently (only within one record).

    Services name a record's track differently (measured 2026-12-10 on 321 learned tracks: 35
    had no exact match on the user's record): "Father Figure - Live" / "Father Figure", "Dark End
    of the Street" / "The Dark End Of The Street", "(I Love You) For Sentimental Reasons" / "For
    Sentimental Reasons", "Just Out of Reach" / "Just Out Of Reach (Of My Two Empty Arms)".
    Bracketed parts and "the/a/and" are ignored; a title of 3+ words may be the start of the other.
    Too loose for the whole collection; used for the record that plays.
    """
    if title_key(a) == title_key(b):
        return True
    wa, wb = _core_words(a), _core_words(b)
    if wa == wb:
        return True
    short, long_ = sorted((wa, wb), key=len)
    return len(short) >= _MIN_PREFIX_WORDS and long_[: len(short)] == short


class CollectionStore:
    """Blocking access to the cached collection in the fingerprint database."""

    def __init__(self, db: FingerprintDatabase) -> None:
        """Use the tables of db (schema v3)."""
        self._db = db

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
        with self._db.transaction() as db:
            db.execute("DELETE FROM discogs_tracks")
            db.execute("DELETE FROM discogs_releases")
            db.execute("DELETE FROM discogs_state")

    def replace_collection(self, items: list[CollectionItem]) -> tuple[int, int]:
        """
        Make the cached releases equal to items; return (added, removed).

        Known releases keep their tracklist; releases no longer in the collection go, with it.
        """
        with self._db.transaction() as db:
            known = {int(row[0]) for row in db.execute("SELECT release_id FROM discogs_releases")}
            wanted = {item.release_id for item in items}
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
            gone = known - wanted
            db.executemany(
                "DELETE FROM discogs_releases WHERE release_id=?", [(rid,) for rid in gone]
            )
        return len(wanted - known), len(gone)

    def releases_without_tracklist(self) -> list[int]:
        """Return the cached releases whose tracklist was not fetched yet, newest first."""
        with self._db.transaction() as db:
            rows = db.execute(
                "SELECT release_id FROM discogs_releases WHERE tracks_fetched_at IS NULL"
                " ORDER BY date_added DESC, release_id"
            ).fetchall()
        return [int(row[0]) for row in rows]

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

    def find_tracks(self, artist: str, title: str) -> list[CollectionTrack]:
        """
        Return every collection track an identified track can be (same title, same act).

        Several results mean the track is on more than one record in the collection (an album
        and a compilation, or two pressings); the caller decides which record is playing.

        When no track has this title and act, a track with the same title by another act counts
        (title_only_tracks): the music comes from the user's own records, and services often name
        another release of the song (2026-12-10: "Pocket Songs Karaoke - I Write the Songs (In
        the Style Of: Barry Manilow) [Vocal Demo Karaoke Version]" for "David Johnson - I Write
        The Songs" on a compilation).
        """
        with self._db.transaction() as db:
            rows = db.execute(
                f"SELECT {self._TRACK_COLUMNS} FROM discogs_tracks t"  # noqa: S608 - fixed columns
                " JOIN discogs_releases r ON r.release_id = t.release_id"
                " WHERE t.title_key=? ORDER BY t.release_id, t.track_index",
                (title_key(title),),
            ).fetchall()
        found = [track for track in map(self._track, rows) if same_artist(track.artist, artist)]
        return found or self.title_only_tracks(artist, title)

    def title_only_tracks(self, artist: str, title: str) -> list[CollectionTrack]:
        """
        Return the collection tracks with the same title by another act.

        Not when the collection holds this act elsewhere: then its own record (not listed with
        this title) more likely plays than another act's (on 321 learned tracks, 2026-12-10:
        Roger Whittaker's "Moonshadow" would have shown Cat Stevens' record; the other 16 title-
        only matches were right: Silk Sonic for Bruno Mars, Hall & Oates, a karaoke credit).
        """
        words = _core_words(title)
        with self._db.transaction() as db:
            rows = db.execute(
                f"SELECT {self._TRACK_COLUMNS} FROM discogs_tracks t"  # noqa: S608 - fixed columns
                " JOIN discogs_releases r ON r.release_id = t.release_id"
                " ORDER BY t.release_id, t.track_index"
            ).fetchall()
        tracks = [self._track(row) for row in rows]
        if any(
            same_artist(t.artist, artist) or same_artist(t.release_artist, artist) for t in tracks
        ):
            return []
        return [track for track in tracks if _core_words(track.title) == words]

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

    def counts(self) -> tuple[int, int]:
        """Return (releases, tracks) cached."""
        with self._db.transaction() as db:
            releases = db.execute("SELECT COUNT(*) FROM discogs_releases").fetchone()[0]
            tracks = db.execute("SELECT COUNT(*) FROM discogs_tracks").fetchone()[0]
        return int(releases), int(tracks)


async def sync_collection(
    client: DiscogsClient,
    store: CollectionStore,
    username: str | None,
    today: str,
    run_blocking: Callable[..., Awaitable[Any]],
) -> SyncResult:
    """
    Bring the cached collection up to date, at most once per local day.

    :param username: Whose collection to read; None = the token's own account.
    :param today: The local date as YYYY-MM-DD; a sync that completed today is not repeated.
    :param run_blocking: Runs a blocking store call off the event loop (e.g. asyncio.to_thread).
    """
    state = await run_blocking(store.state)
    if username is None and state.get(STATE_SYNCED_ON) == today and state.get(STATE_USERNAME):
        return SyncResult(skipped=True)  # own account, done today: not even an identity request
    try:
        name = username or await client.username()
        if state.get(STATE_USERNAME) not in {None, name}:
            await run_blocking(store.clear)  # another account: its collection starts over
            state = {}
        if state.get(STATE_SYNCED_ON) == today:
            return SyncResult(skipped=True)
        items = [item async for item in client.collection(name)]
    except DiscogsError as err:
        return SyncResult(skipped=False, error=str(err))
    added, removed = await run_blocking(store.replace_collection, items)
    await run_blocking(
        store.set_state, **{STATE_USERNAME: name, STATE_LIST_READ_AT: str(time.time())}
    )
    fetched = 0
    error = None
    for release_id in await run_blocking(store.releases_without_tracklist):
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
    return SyncResult(
        skipped=False,
        releases=len(items),
        added=added,
        removed=removed,
        tracklists=fetched,
        error=error,
    )


STATE_LIST_READ_AT = "list_read_at"  # unix time the collection list was last read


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
    client: DiscogsClient,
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
    age = await run_blocking(store.tracklist_age_hours, release_id)
    if age is not None and age < max_age_hours:
        return True
    try:
        release = await client.release(release_id)
    except DiscogsError:
        return False
    await run_blocking(store.save_tracklist, release)
    return True


class RecordSource(Protocol):
    """What the engine asks about the user's records (see RecordLookup; fakes in tests)."""

    async def candidates(self, artist: str, title: str) -> list[CollectionTrack]:
        """Return the collection tracks an identified track can be."""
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

    async def unconfirmed(self, track: CollectionTrack) -> UnconfirmedPlay | None:
        """Return the kept unconfirmed play of this track, if any."""
        ...

    async def keep_unconfirmed(self, track: CollectionTrack, play: UnconfirmedPlay | None) -> None:
        """Keep an unconfirmed play of this track (None: forget it)."""
        ...


class RecordLookup:
    """The collection store and the Discogs client behind the engine's record context."""

    def __init__(
        self,
        store: CollectionStore,
        client: DiscogsClient,
        run_blocking: Callable[..., Awaitable[Any]],
    ) -> None:
        """Answer from store; refresh a release through client before it is shown."""
        self._store = store
        self._client = client
        self._run_blocking = run_blocking

    async def candidates(self, artist: str, title: str) -> list[CollectionTrack]:
        """Return the collection tracks an identified track can be."""
        found: list[CollectionTrack] = await self._run_blocking(
            self._store.find_tracks, artist, title
        )
        return found

    async def following(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the next track on the same side, None at the end of a side."""
        result: CollectionTrack | None = await self._run_blocking(self._store.next_on_side, track)
        return result

    async def preceding(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the track before this one on the same side, None at the start of a side."""
        result: CollectionTrack | None = await self._run_blocking(
            self._store.previous_on_side, track
        )
        return result

    async def track_at(self, release_id: int, position: str) -> CollectionTrack | None:
        """Return the track at this position of a record (a remembered link), if any."""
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
        key = title_key(title)
        tracks: list[CollectionTrack] = await self._run_blocking(self._store.tracklist, release_id)
        if exact := [t for t in tracks if title_key(t.title) == key]:
            return exact
        return [t for t in tracks if similar_title(t.title, title)]

    async def for_display(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the track as Discogs has it now (refreshed if needed), None if not showable."""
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
        play: UnconfirmedPlay | None = await self._run_blocking(self._store.unconfirmed_play, track)
        return play

    async def keep_unconfirmed(self, track: CollectionTrack, play: UnconfirmedPlay | None) -> None:
        """Keep an unconfirmed play of this track (None: forget it)."""
        await self._run_blocking(self._store.keep_unconfirmed_play, track, play)
