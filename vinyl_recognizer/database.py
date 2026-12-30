"""
Persistent SQLite store for tracks, passage-tagged reference windows and landmarks.

All methods are blocking; call them through a thread offload from async code.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
import unicodedata
from collections import Counter
from contextlib import AbstractContextManager, closing, contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple, TypeGuard
from urllib.parse import urlparse

from .audd_client import is_placeholder_artwork
from .fingerprints import Fingerprints, QueryMatch, score_reference, voting_moments

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

SCHEMA_VERSION = 4
DB_FILENAME = "fingerprints.sqlite3"
_QUERY_BATCH = 500

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
    id INTEGER PRIMARY KEY,
    track_key TEXT NOT NULL UNIQUE,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
-- One learned 12-second window. passage_id identifies the continuous piece of music
-- (between confirmed gaps) it was learned from: a uuid4 hex, unique across restarts.
CREATE TABLE IF NOT EXISTS reference_windows (
    id INTEGER PRIMARY KEY,
    track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    passage_id TEXT NOT NULL,
    passage_offset_seconds REAL NOT NULL,
    landmark_count INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    stream_holes INTEGER  -- runs of digital zeros in the window (lost audio); NULL = not measured
);
CREATE TABLE IF NOT EXISTS landmarks (
    reference_id INTEGER NOT NULL REFERENCES reference_windows(id) ON DELETE CASCADE,
    fingerprint_hash TEXT NOT NULL,
    position INTEGER NOT NULL,
    PRIMARY KEY(reference_id, fingerprint_hash, position)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_landmarks_hash ON landmarks(fingerprint_hash);
CREATE INDEX IF NOT EXISTS idx_reference_track ON reference_windows(track_id);
CREATE INDEX IF NOT EXISTS idx_reference_passage ON reference_windows(passage_id);
"""

_HISTORY_SCHEMA = """
-- What was played (see history.py), one row per passage, for the provider's page. Kept a year.
CREATE TABLE IF NOT EXISTS plays (
    id INTEGER PRIMARY KEY,
    passage_id TEXT NOT NULL UNIQUE,
    started_at REAL NOT NULL,  -- unix time
    seconds REAL NOT NULL,  -- how long the passage played
    track_id INTEGER REFERENCES tracks(id) ON DELETE SET NULL,
    artist TEXT,
    title TEXT,
    album TEXT,
    artwork TEXT,
    release_id INTEGER,  -- the Discogs release it was matched to, if one
    position TEXT,  -- its position on that release (A1, B6, ...)
    via TEXT,  -- how it was recognized: local, Shazam, AudD, Discogs, ...; NULL = not recognized
    outcome TEXT,  -- a Discogs prediction's outcome: predicted, confirmed, not confirmed
    identified_after REAL,  -- passage seconds until it was recognized
    requests INTEGER NOT NULL DEFAULT 0,  -- samples sent to a recognition service
    source TEXT,  -- the audio source's name
    details_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_plays_started ON plays(started_at);
CREATE INDEX IF NOT EXISTS idx_plays_track ON plays(track_id);
"""

_DISCOGS_SCHEMA = """
-- The user's Discogs collection (see collection.py): releases, their tracklists, sync state.
CREATE TABLE IF NOT EXISTS discogs_releases (
    release_id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    artist TEXT NOT NULL,
    year INTEGER,
    formats_json TEXT NOT NULL,
    cover_url TEXT,
    date_added TEXT,
    tracks_fetched_at TEXT  -- NULL = tracklist not fetched yet
);
CREATE TABLE IF NOT EXISTS discogs_tracks (
    release_id INTEGER NOT NULL REFERENCES discogs_releases(release_id) ON DELETE CASCADE,
    track_index INTEGER NOT NULL,  -- tracklist order, from 0
    position TEXT NOT NULL,
    side TEXT NOT NULL,
    artist TEXT NOT NULL,
    title TEXT NOT NULL,
    duration_seconds REAL,
    artist_key TEXT NOT NULL,
    title_key TEXT NOT NULL,
    PRIMARY KEY(release_id, track_index)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_discogs_title ON discogs_tracks(title_key);
CREATE TABLE IF NOT EXISTS discogs_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class MatchRow(NamedTuple):
    """One stored landmark that shares its hash with a query (raw evidence of a lookup)."""

    fingerprint_hash: str
    position: int
    track_id: int
    passage_id: str
    passage_offset_seconds: float


@dataclass(frozen=True)
class LocalLookup:
    """Result of one local lookup: the best single reference plus every shared-hash row."""

    best: QueryMatch | None
    metadata: dict[str, Any] | None
    rows: list[MatchRow]


def _statements(script: str) -> list[str]:
    """Split a schema script into statements (executescript would commit the transaction)."""
    lines = [line.split("--", 1)[0] for line in script.splitlines()]
    return [part.strip() for part in "\n".join(lines).split(";") if part.strip()]


class SchemaVersionError(RuntimeError):
    """The database file was written by an incompatible schema version."""


def _v1_to_v2(db: sqlite3.Connection) -> None:
    """v2 (0.10): how many stream holes each learned window had; older windows: unknown."""
    db.execute("ALTER TABLE reference_windows ADD COLUMN stream_holes INTEGER")


def _v2_to_v3(db: sqlite3.Connection) -> None:
    """v3 (Vinyl Recognizer 0.1): the user's Discogs collection."""
    for statement in _statements(_DISCOGS_SCHEMA):
        db.execute(statement)


def _v3_to_v4(db: sqlite3.Connection) -> None:
    """v4 (Vinyl Recognizer 0.1): what was played, for the provider's page."""
    for statement in _statements(_HISTORY_SCHEMA):
        db.execute(statement)


# Each entry upgrades a database from that version to the next one. All steps a database needs
# run in one transaction when it is opened: a step that fails leaves the file as it was. Never
# change a released step; add a new one (and raise SCHEMA_VERSION) instead.
MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {
    1: _v1_to_v2,
    2: _v2_to_v3,
    3: _v3_to_v4,
}


@dataclass(frozen=True)
class DatabaseStats:
    """Row counts for logging and diagnostics."""

    tracks: int
    references: int
    landmarks: int


_QUOTES = re.compile(r"[\"'`\u00b4\u2018\u2019\u201a\u201c\u201d\u201e]")
# punctuation inside a name: AudD returns "Never never gonna give ya up" and "Never, Never Gonna
# Give Ya Up" for one recording (2026-11-20); hyphens, brackets and "&" stay (they carry meaning)
_PUNCTUATION = re.compile(r"[,.!?;:\u2026]")
_BRACKETS = str.maketrans("[]", "()")
_SPACES = re.compile(r"\s+")


# metadata field: track keys of tracks merged into this one (see merge_tracks)
ALIASES = "aliases"
# metadata fields for track timing (see set_song_start, record_observed_duration)
SONG_STARTS = "song_starts"
OBSERVED_DURATIONS = "observed_durations"
# The silence threshold each observed length was measured at (0.13), aligned with
# OBSERVED_DURATIONS: a fade-out crosses a higher threshold earlier, so lengths measured at
# -45 dBFS (fixed, before 0.12) and at a learned -44.1 dBFS differed by 2-4 s (15 s for the
# Foreigner Suite's long fade) and were not adopted. Only lengths measured at about the same
# threshold are compared. null = independent of the threshold (the next song's exact start);
# UNKNOWN_THRESHOLD = measured before 0.13.
OBSERVED_THRESHOLDS = "observed_thresholds"
UNKNOWN_THRESHOLD = "?"
OBSERVED_THRESHOLD_MATCH_DB = 0.5
DURATION_SOURCE = "duration_source"
# AudD was asked once where this track is (see engine POSITION_CHECK_*): never ask again
POSITION_CHECKED = "position_checked"
# AudD named this track on a length request but knows no length for it: never ask again
LENGTH_CHECKED = "length_checked"
# AudD lengths that a play of this track ran past (another edit): never stored again
SHORT_DURATIONS = "short_durations"
# the record track a learned track is (a Discogs release id and its position, e.g. "C1")
DISCOGS_RELEASE_ID = "discogs_release_id"
DISCOGS_POSITION = "discogs_position"


def _normalize(text: str) -> str:
    """
    Casefold, drop quote characters and punctuation, and collapse whitespace.

    AudD spells the same artist or title differently between results, e.g. 'Nat "King" Cole'
    and 'Nat King Cole', 'Never never…' and 'Never, Never…'; each pair must map to one track.
    """
    text = _PUNCTUATION.sub(" ", _QUOTES.sub("", unicodedata.normalize("NFKC", text)))
    # "Operator [That's Not The Way It Feels]" and "Operator (That's …)": one track (2026-11-20)
    text = text.translate(_BRACKETS)
    return _SPACES.sub(" ", text).strip().casefold()


# Title suffixes that name an edition of the same recording, not another recording: AudD (via
# Apple/Spotify) returns "You See The Trouble With Me" and "... (Album Version)", "Sussudio" and
# "Sussudio (2016 Remaster)" for one track. Only this fixed list is ignored; "(Live)", "(Remix)",
# "(Radio Edit)" and the like stay part of the title (other recordings or other lengths).
_EDITION = re.compile(
    r"(?:original\s+)?(?:album|single|lp)\s+version"
    r"|(?:\d{4}\s+)?(?:digital(?:ly)?\s+)?remaster(?:ed)?(?:\s+(?:version|\d{4}))*",
    re.IGNORECASE,
)
_TRAILING_PART = re.compile(r"\s*(?:\(([^()]*)\)|\[([^\[\]]*)\]|\s-\s+([^()\[\]]*?))\s*$")


def _strip_editions(title: str) -> str:
    """Remove trailing edition suffixes like '(Album Version)' or ' - 2016 Remaster'."""
    while (match := _TRAILING_PART.search(title)) is not None:
        content = next(part for part in match.groups() if part is not None).strip()
        if not _EDITION.fullmatch(content) or not title[: match.start()].strip():
            break
        title = title[: match.start()]
    return title


# "Father Figure - Live" and "Father Figure (live)": AudD returns both spellings of one recording
# (2026-11-28: the position check of a live track was refused because the names differed).
_TRAILING_DASH = re.compile(r"\s+-\s+([^()\[\]]+?)\s*$")


def _title_key(title: str) -> str:
    key = _normalize(_strip_editions(_normalize(title)))
    return _TRAILING_DASH.sub(lambda match: f" ({match.group(1)})", key)


def track_key(metadata: dict[str, Any]) -> str:
    """Return the normalized identity key of a track (artist + title without edition)."""
    return f"{_normalize(metadata['artist'])}\x1f{_title_key(metadata['title'])}"


def artist_key(artist: str) -> str:
    """Return the normalized artist part of a track key."""
    return _normalize(artist)


def title_key(title: str) -> str:
    """Return the normalized title part of a track key (edition suffixes ignored)."""
    return _title_key(title)


def _rekey(key: str) -> str:
    """Re-apply the current normalization to a stored key (e.g. an alias)."""
    artist, _, title = key.partition("\x1f")
    return f"{_normalize(artist)}\x1f{_title_key(title)}"


def _drop_stale_aliases(db: sqlite3.Connection, track_id: int, key: str) -> None:
    """Re-normalize a track's aliases and drop those that equal its own key now."""
    row = db.execute("SELECT metadata_json FROM tracks WHERE id=?", (track_id,)).fetchone()
    metadata = json.loads(str(row[0]))
    aliases = sorted({_rekey(alias) for alias in metadata.get(ALIASES, [])} - {key})
    if aliases == metadata.get(ALIASES, []):
        return
    if aliases:
        metadata[ALIASES] = aliases
    else:
        metadata.pop(ALIASES, None)
    db.execute("UPDATE tracks SET metadata_json=? WHERE id=?", (_dump(metadata), track_id))


def _merge_rows(db: sqlite3.Connection, keep_id: int, drop_id: int) -> int:
    """
    Merge track drop_id into keep_id inside a transaction; return the references moved.

    The kept track keeps its metadata and only fills empty fields from the dropped one (such
    as the duration); the dropped key becomes an alias of the kept track.
    """
    rows = {
        int(track_id): (str(key), json.loads(str(metadata_json)))
        for track_id, key, metadata_json in db.execute(
            "SELECT id, track_key, metadata_json FROM tracks WHERE id IN (?, ?)",
            (keep_id, drop_id),
        )
    }
    if set(rows) != {keep_id, drop_id}:
        msg = f"unknown track id(s): {sorted({keep_id, drop_id} - set(rows))}"
        raise KeyError(msg)
    keep_key, kept = rows[keep_id]
    drop_key, dropped = rows[drop_id]
    merged = {**kept}
    # another artist: the dropped track's cover and album were of the wrong recording
    stale = {"artwork", "album"} if _other_artist(dropped, str(kept.get("artist") or "")) else set()
    for field_name, value in dropped.items():
        if field_name == ALIASES or field_name in stale:
            continue
        if value not in (None, "") and _is_empty(field_name, merged.get(field_name)):
            merged[field_name] = value
    aliases = {*kept.get(ALIASES, []), drop_key, *dropped.get(ALIASES, [])} - {keep_key}
    if aliases:
        merged[ALIASES] = sorted(aliases)
    moved = db.execute(
        "UPDATE reference_windows SET track_id=? WHERE track_id=?", (keep_id, drop_id)
    ).rowcount
    # the play history follows (else ON DELETE SET NULL would cut its plays loose)
    for key in sorted(stale):  # a play that shows the record's own cover or album keeps it
        if dropped.get(key):
            db.execute(
                f"UPDATE plays SET {key}=? WHERE track_id=? AND {key}=?",  # noqa: S608 - fixed columns
                (kept.get(key), drop_id, dropped[key]),
            )
    db.execute("UPDATE plays SET track_id=? WHERE track_id=?", (keep_id, drop_id))
    db.execute("DELETE FROM tracks WHERE id=?", (drop_id,))
    db.execute(
        "UPDATE tracks SET metadata_json=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
        (_dump(merged), keep_id),
    )
    return int(moved)


def _is_seconds(value: Any) -> TypeGuard[float]:
    """Return whether value is a positive number of seconds."""
    return not isinstance(value, bool) and isinstance(value, int | float) and value > 0


def _same_threshold(a: Any, b: Any) -> bool:
    """Whether two observed lengths were measured at about the same silence threshold."""
    if a is None or b is None:
        return True  # an end that did not depend on the threshold
    if isinstance(a, str) or isinstance(b, str):
        return bool(a == b)
    return abs(float(a) - float(b)) <= OBSERVED_THRESHOLD_MATCH_DB


def _is_short(metadata: dict[str, Any], seconds: Any) -> bool:
    """Return whether a play of this track ran past this length before (within 1 s)."""
    return _is_seconds(seconds) and any(
        abs(seconds - short) <= 1.0 for short in metadata.get(SHORT_DURATIONS, [])
    )


def _is_empty(field_name: str, value: Any) -> bool:
    """Return True for a missing value (artwork: also a "no cover" placeholder)."""
    if field_name == "artwork":
        return is_placeholder_artwork(value)
    return value in (None, "")


def is_discogs_image(url: Any) -> bool:
    """
    Return whether an artwork URL is an image served by Discogs.

    Discogs' API terms: their content is shown only from a copy at most 6 hours old. A learned
    track outlives that copy (and the record may leave the collection), so it never keeps one;
    the page and the record context take the cover from the fresh copy instead (2026-12-11).
    """
    if not isinstance(url, str):
        return False
    host = (urlparse(url.strip()).hostname or "").lower()
    return host == "discogs.com" or host.endswith(".discogs.com")


def _without_discogs_image(metadata: dict[str, Any]) -> dict[str, Any]:
    if is_discogs_image(metadata.get("artwork")):
        return {key: value for key, value in metadata.items() if key != "artwork"}
    return metadata


def _dump(metadata: dict[str, Any]) -> str:
    """Return a track's metadata as stored: never with a Discogs image (see is_discogs_image)."""
    metadata = _without_discogs_image(metadata)
    return json.dumps(metadata, ensure_ascii=False, separators=(",", ":"))


class FingerprintDatabase:
    """SQLite-backed track/reference/landmark store."""

    def __init__(self, path: Path) -> None:
        """Open (and create if needed) the database at path."""
        self.path = path
        self._init_schema()

    def transaction(self) -> AbstractContextManager[sqlite3.Connection]:
        """Return a connection inside a transaction (closed afterwards), for other stores in this file."""
        return self._transaction()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection inside a transaction and always close it."""
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db

    def _init_schema(self) -> None:
        self.migrated_from: int | None = None
        with closing(sqlite3.connect(self.path, timeout=30, isolation_level=None)) as db:
            version = int(db.execute("PRAGMA user_version").fetchone()[0])
            has_tables = db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table'"
            ).fetchone()[0]
            if (version == 0 and has_tables) or version > SCHEMA_VERSION or version < 0:
                msg = (
                    f"{self.path} has schema version {version}, expected {SCHEMA_VERSION}; "
                    "reset the fingerprint database"
                )
                raise SchemaVersionError(msg)
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE")
            try:
                if version == 0:
                    for statement in _statements(_SCHEMA + _DISCOGS_SCHEMA + _HISTORY_SCHEMA):
                        db.execute(statement)
                else:
                    for step in range(version, SCHEMA_VERSION):
                        MIGRATIONS[step](db)
                db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            except sqlite3.DatabaseError as err:
                db.execute("ROLLBACK")
                if "locked" in str(err) or "busy" in str(err):
                    raise  # transient: try again next time, never move the file aside
                msg = f"{self.path}: upgrading schema version {version} failed: {err}"
                raise SchemaVersionError(msg) from err
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")
            if 0 < version < SCHEMA_VERSION:
                self.migrated_from = version
        self._rekey_tracks()

    def _rekey_tracks(self) -> None:
        """
        Re-apply track_key to stored tracks (and aliases), merging tracks that now coincide.

        Keeps the database consistent when the key normalization improves. A merged duplicate
        goes into the oldest track (lowest id), which keeps its metadata (see _merge_rows).
        """
        with self._transaction() as db:
            rows = db.execute("SELECT id FROM tracks ORDER BY id").fetchall()
            for (track_id,) in rows:
                row = db.execute(
                    "SELECT track_key, metadata_json FROM tracks WHERE id=?", (track_id,)
                ).fetchone()
                if row is None:
                    continue  # merged into an older track earlier in this loop
                old_key, metadata = str(row[0]), json.loads(str(row[1]))
                changed = False
                artwork = metadata.get("artwork")
                if artwork and (is_placeholder_artwork(artwork) or is_discogs_image(artwork)):
                    # an older version stored Deezer's empty "no cover" image as artwork, or
                    # (learned from a record before 2026-12-11) Discogs' cover: never kept now
                    metadata["artwork"] = None
                    changed = True
                new_key = track_key(metadata)
                if metadata.get(ALIASES):
                    aliases = sorted({_rekey(alias) for alias in metadata[ALIASES]} - {new_key})
                    if aliases != metadata[ALIASES]:
                        if aliases:
                            metadata[ALIASES] = aliases
                        else:
                            metadata.pop(ALIASES)
                        changed = True
                if changed:
                    db.execute(
                        "UPDATE tracks SET metadata_json=? WHERE id=?", (_dump(metadata), track_id)
                    )
                if new_key == old_key:
                    continue
                existing = db.execute(
                    "SELECT id FROM tracks WHERE track_key=?", (new_key,)
                ).fetchone()
                if existing is not None:
                    keep_id, drop_id = sorted((int(existing[0]), int(track_id)))
                    _merge_rows(db, keep_id, drop_id)
                    track_id = keep_id  # noqa: PLW2901 - the surviving track gets the key
                    _drop_stale_aliases(db, track_id, new_key)
                db.execute("UPDATE tracks SET track_key=? WHERE id=?", (new_key, track_id))

    def upsert_track(self, metadata: dict[str, Any]) -> int:
        """
        Insert a track, or complete an existing one, and return its id.

        Metadata of a known track stays stable: AudD often names a different (compilation)
        album on every hit, so the values stored first are kept and a new result only fills
        fields that are still empty (e.g. artwork or ISRC that an earlier result lacked).
        """
        try:
            return self._upsert_track(metadata)
        except sqlite3.IntegrityError:
            # another session stored the same new track between this one's look and its insert
            # (two inputs, T15 2026-12-30: both named Too Hot Ta Trot within 1 ms): it is there now
            return self._upsert_track(metadata)

    def _upsert_track(self, metadata: dict[str, Any]) -> int:
        metadata = _without_discogs_image(metadata)  # else every hit would "fill" it again
        key = track_key(metadata)
        with self._transaction() as db:
            row = db.execute(
                "SELECT id, metadata_json FROM tracks WHERE track_key=?", (key,)
            ).fetchone()
            if row is None:
                # a track merged into another one by hand answers to its old key as an alias
                row = db.execute(
                    "SELECT id, metadata_json FROM tracks WHERE EXISTS (SELECT 1 FROM "
                    "json_each(tracks.metadata_json, ?) WHERE value=?) ORDER BY id",
                    (f"$.{ALIASES}", key),
                ).fetchone()
            if row is None:
                cur = db.execute(
                    "INSERT INTO tracks(track_key, metadata_json) VALUES(?, ?)",
                    (key, _dump(metadata)),
                )
                return int(cur.lastrowid or 0)
            stored: dict[str, Any] = json.loads(str(row[1]))
            merged = {**stored}
            for field_name, value in metadata.items():
                if value not in (None, "") and _is_empty(field_name, merged.get(field_name)):
                    if field_name == "duration_seconds" and _is_short(merged, value):
                        continue  # a play ran past this length before (see distrust_duration)
                    merged[field_name] = value
            if merged != stored:
                db.execute(
                    "UPDATE tracks SET metadata_json=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                    (_dump(merged), row[0]),
                )
            return int(row[0])

    def merge_tracks(self, keep_id: int, drop_id: int) -> int:
        """
        Merge track drop_id into keep_id and return the number of references moved.

        For one recording that AudD named in two ways (e.g. another artist credit). The dropped
        key becomes an alias, so a later AudD hit with that name lands on the kept track instead
        of creating the duplicate again (see _merge_rows).
        """
        if keep_id == drop_id:
            msg = "cannot merge a track into itself"
            raise ValueError(msg)
        with self._transaction() as db:
            return _merge_rows(db, keep_id, drop_id)

    def track_metadata(self, track_id: int) -> dict[str, Any] | None:
        """Return the stored metadata of a track."""
        with self._transaction() as db:
            row = db.execute("SELECT metadata_json FROM tracks WHERE id=?", (track_id,)).fetchone()
        return None if row is None else dict(json.loads(str(row[0])))

    def add_reference(
        self,
        track_id: int,
        passage_id: str,
        passage_offset_seconds: float,
        hashes: Fingerprints,
        stream_holes: int | None = None,
    ) -> tuple[int, int]:
        """
        Persist one reference window; return (reference_id, landmark_count).

        Returns (0, 0) and stores nothing when the window has no landmarks.
        """
        return self.add_references(
            track_id, passage_id, [(passage_offset_seconds, hashes)], [stream_holes]
        )[0]

    def add_references(
        self,
        track_id: int,
        passage_id: str,
        windows: list[tuple[float, Fingerprints]],
        stream_holes: list[int | None] | None = None,
    ) -> list[tuple[int, int]]:
        """
        Persist several reference windows in one transaction.

        Returns (reference_id, landmark_count) per window, (0, 0) for empty windows.
        stream_holes gives the holes per window (None = not measured).
        """
        holes = stream_holes or [None] * len(windows)
        results: list[tuple[int, int]] = []
        with self._transaction() as db:
            for (passage_offset_seconds, hashes), window_holes in zip(windows, holes, strict=True):
                rows = {(h, int(p)) for h, positions in hashes.items() for p in positions}
                if not rows:
                    results.append((0, 0))
                    continue
                cur = db.execute(
                    """INSERT INTO reference_windows
                       (track_id, passage_id, passage_offset_seconds, landmark_count,
                        stream_holes)
                       VALUES(?, ?, ?, ?, ?)""",
                    (track_id, passage_id, passage_offset_seconds, len(rows), window_holes),
                )
                reference_id = int(cur.lastrowid or 0)
                db.executemany(
                    "INSERT INTO landmarks(reference_id, fingerprint_hash, position) "
                    "VALUES(?, ?, ?)",
                    ((reference_id, h, p) for h, p in rows),
                )
                results.append((reference_id, len(rows)))
        return results

    def find_best_match(
        self,
        query: Fingerprints,
        exclude_passage_id: str | None = None,
    ) -> tuple[QueryMatch, dict[str, Any]] | None:
        """
        Return the strongest reference candidate for a query, or None.

        References learned in exclude_passage_id are ignored, so a passage can never
        recognize itself from windows it learned seconds earlier.
        """
        lookup = self.lookup(query, exclude_passage_id)
        if lookup.best is None or lookup.metadata is None:
            return None
        return lookup.best, lookup.metadata

    def lookup(self, query: Fingerprints, exclude_passage_id: str | None = None) -> LocalLookup:
        """
        Return the best single reference for a query plus every shared-hash row.

        The rows let the engine add evidence up over a passage (time-consistent accumulation).
        References learned in exclude_passage_id are ignored, as in find_best_match.
        """
        if not query:
            return LocalLookup(None, None, [])
        hashes = list(query)
        rows: list[MatchRow] = []
        per_reference: dict[int, tuple[int, str, list[tuple[str, int]]]] = {}
        with self._transaction() as db:
            for start in range(0, len(hashes), _QUERY_BATCH):
                batch = hashes[start : start + _QUERY_BATCH]
                placeholders = ",".join("?" * len(batch))
                for reference_id, track_id, passage_id, offset, fp_hash, position in db.execute(
                    f"""SELECT l.reference_id, r.track_id, r.passage_id, r.passage_offset_seconds,
                               l.fingerprint_hash, l.position
                        FROM landmarks l JOIN reference_windows r ON r.id = l.reference_id
                        WHERE l.fingerprint_hash IN ({placeholders})
                          AND r.passage_id IS NOT ?""",  # noqa: S608 - placeholders only
                    (*batch, exclude_passage_id),
                ):
                    entry = per_reference.setdefault(reference_id, (track_id, passage_id, []))
                    entry[2].append((fp_hash, position))
                    rows.append(MatchRow(fp_hash, position, track_id, passage_id, offset))

            best: QueryMatch | None = None
            for reference_id in sorted(per_reference):
                track_id, passage_id, ref_rows = per_reference[reference_id]
                shared, offset, votes, ratio = score_reference(query, ref_rows)
                candidate = QueryMatch(
                    track_id, reference_id, passage_id, shared, offset, votes, ratio
                )
                if best is None or (votes, ratio) > (best.best_votes, best.ratio):
                    best = candidate
            metadata = None
            if best is not None:
                best = replace(
                    best,
                    moments=voting_moments(
                        query, per_reference[best.reference_id][2], best.best_offset
                    ),
                )
                row = db.execute(
                    "SELECT metadata_json FROM tracks WHERE id=?", (best.track_id,)
                ).fetchone()
                metadata = None if row is None else json.loads(str(row[0]))
        return LocalLookup(best, metadata, rows)

    def prune_track(
        self,
        track_id: int,
        keep_passage_id: str,
        max_plays: int,
        bucket_seconds: float = 6.0,
        min_unique_seconds: float = 0.0,
    ) -> int:
        """
        Keep at most max_plays plays (passages) per part of a track; drop older covered plays.

        Plays are judged from the newest (the play being learned, keep_passage_id, always stays)
        to the oldest, by the song positions their windows cover (passage offset minus the play's
        stored song start; a play without one is assumed to have started with the song), in
        buckets of bucket_seconds. An older play is kept while more than min_unique_seconds of it
        is covered by fewer than max_plays newer kept plays; otherwise it goes, whole. So a needle
        drop mid-song never evicts the play that holds the start, while repeated plays of the same
        part still keep only the newest ones. Returns the number of references removed.
        """
        with self._transaction() as db:
            row = db.execute("SELECT metadata_json FROM tracks WHERE id=?", (track_id,)).fetchone()
            starts = dict(json.loads(str(row[0])).get(SONG_STARTS) or {}) if row else {}
            plays: dict[str, set[int]] = {}
            newest: dict[str, int] = {}
            for passage_id, offset, reference_id in db.execute(
                "SELECT passage_id, passage_offset_seconds, id FROM reference_windows "
                "WHERE track_id=?",
                (track_id,),
            ):
                start = starts.get(passage_id)
                song_start = 0.0 if not isinstance(start, int | float) else float(start)
                plays.setdefault(passage_id, set()).add(
                    round((float(offset) - song_start) / bucket_seconds)
                )
                newest[passage_id] = max(newest.get(passage_id, 0), int(reference_id))
            order = sorted(
                plays, key=lambda pid: (pid != keep_passage_id, -newest[pid])
            )  # the current play first, then the most recently learned
            covered: Counter[int] = Counter()
            min_unique = max(1, math.ceil(min_unique_seconds / bucket_seconds))
            removed = 0
            for passage_id in order:
                buckets = plays[passage_id]
                unique = sum(1 for bucket in buckets if covered[bucket] < max_plays)
                if passage_id == keep_passage_id or unique >= min(min_unique, len(buckets)):
                    covered.update(buckets)
                    continue
                # landmarks go with their reference (ON DELETE CASCADE)
                cur = db.execute(
                    "DELETE FROM reference_windows WHERE track_id=? AND passage_id=?",
                    (track_id, passage_id),
                )
                removed += cur.rowcount
        return removed

    def play_coverage(
        self, track_id: int, exclude_passage_id: str, bucket_seconds: float = 6.0
    ) -> dict[int, int]:
        """
        Return per song-position bucket how many plays with a stored song start cover it.

        Buckets as in prune_track (window offset minus the play's song start, in bucket_seconds);
        plays without a stored song start are left out (where they are in the song is a guess),
        and so is exclude_passage_id (the play being learned).
        """
        with self._transaction() as db:
            row = db.execute("SELECT metadata_json FROM tracks WHERE id=?", (track_id,)).fetchone()
            starts = dict(json.loads(str(row[0])).get(SONG_STARTS) or {}) if row else {}
            plays: dict[str, set[int]] = {}
            for passage_id, offset in db.execute(
                "SELECT passage_id, passage_offset_seconds FROM reference_windows WHERE track_id=?",
                (track_id,),
            ):
                start = starts.get(passage_id)
                if passage_id == exclude_passage_id or isinstance(start, bool):
                    continue
                if isinstance(start, int | float):
                    plays.setdefault(passage_id, set()).add(
                        round((float(offset) - float(start)) / bucket_seconds)
                    )
        return dict(Counter(bucket for buckets in plays.values() for bucket in buckets))

    def plays_from_start(self, metadata: dict[str, Any], seconds: float) -> tuple[int, int] | None:
        """
        Return (track id, plays) for a known song: how many learned plays hold its first seconds.

        Read only: None for a song that is not stored (by its key or an alias). A play counts when
        one of its windows starts within seconds of its song start (the stored one, else the start
        of its passage: a play after a gap starts with the song).
        """
        key = track_key(metadata)
        with self._transaction() as db:
            row = (
                db.execute(
                    "SELECT id, metadata_json FROM tracks WHERE track_key=?", (key,)
                ).fetchone()
                or db.execute(
                    "SELECT id, metadata_json FROM tracks WHERE EXISTS (SELECT 1 FROM "
                    "json_each(tracks.metadata_json, ?) WHERE value=?) ORDER BY id",
                    (f"$.{ALIASES}", key),
                ).fetchone()
            )
            if row is None:
                return None
            starts = dict(json.loads(str(row[1])).get(SONG_STARTS) or {})
            plays = set()
            for passage_id, offset in db.execute(
                "SELECT passage_id, passage_offset_seconds FROM reference_windows WHERE track_id=?",
                (row[0],),
            ):
                start = starts.get(passage_id)
                begin = 0.0
                if isinstance(start, int | float) and not isinstance(start, bool):
                    begin = float(start)
                if 0.0 <= float(offset) - begin <= seconds:
                    plays.add(passage_id)
        return int(row[0]), len(plays)

    def _update_metadata(self, track_id: int, change: Callable[[dict[str, Any]], Any]) -> Any:
        """Apply change(metadata) to a track's metadata JSON in one transaction; return its result."""
        with self._transaction() as db:
            row = db.execute("SELECT metadata_json FROM tracks WHERE id=?", (track_id,)).fetchone()
            if row is None:
                return None
            metadata = json.loads(str(row[0]))
            result = change(metadata)
            db.execute(
                "UPDATE tracks SET metadata_json=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                (_dump(metadata), track_id),
            )
            return result

    def link_record_track(self, track_id: int, release_id: int, position: str) -> None:
        """Remember which track of a record this learned track is (found after it played)."""

        def change(metadata: dict[str, Any]) -> None:
            metadata[DISCOGS_RELEASE_ID] = release_id
            metadata[DISCOGS_POSITION] = position

        self._update_metadata(track_id, change)

    def unlink_record_track(self, track_id: int) -> None:
        """Forget which record track this learned track is (the user unlinked it)."""

        def change(metadata: dict[str, Any]) -> None:
            metadata.pop(DISCOGS_RELEASE_ID, None)
            metadata.pop(DISCOGS_POSITION, None)

        self._update_metadata(track_id, change)

    def mark_position_checked(self, track_id: int) -> None:
        """Remember that AudD was asked once for this track's position (whatever it answered)."""
        self._mark(track_id, POSITION_CHECKED)

    def mark_length_checked(self, track_id: int) -> None:
        """Remember that AudD named this track on a length request but reported no length."""
        self._mark(track_id, LENGTH_CHECKED)

    def set_catalogue_length(self, track_id: int, seconds: float) -> bool:
        """
        Store a length from Apple's catalogue when the track has none; return whether it did.

        A length the track already has (measured or the service's) stays, and a length dropped
        earlier because a play ran past it (another edit) is not stored again. A "the service has
        no length" mark is lifted: until 0.1.2 it could come from asking the wrong storefront.
        """

        def change(metadata: dict[str, Any]) -> bool:
            if _is_seconds(metadata.get("duration_seconds")):
                return False
            if seconds in metadata.get(SHORT_DURATIONS, []):
                return False
            metadata["duration_seconds"] = seconds
            metadata.pop(LENGTH_CHECKED, None)
            return True

        return bool(self._update_metadata(track_id, change))

    def distrust_duration(self, track_id: int, longer: float | None) -> bool:
        """
        Replace the stored AudD length by a longer one, or drop it: a play ran past it.

        AudD's length is often another edit's (Barry White Sheet Music A1, 2026-12-05: the first
        hit gave a 294 s edit of a 7 min LP track, and every later play got a false track boundary
        at 294 s until two real ends were observed). A measured length is never touched. The
        dropped value is remembered so a later hit of that edit does not store it again, and the
        once-per-track length request is not made for it. Returns whether anything changed.
        """

        def change(metadata: dict[str, Any]) -> bool:
            value = metadata.get("duration_seconds")
            if metadata.get(DURATION_SOURCE) == "observed" or not _is_seconds(value):
                return False
            old = float(value)
            if longer is not None and longer <= old:
                return False
            metadata[SHORT_DURATIONS] = sorted({*metadata.get(SHORT_DURATIONS, []), old})
            if longer is None:
                del metadata["duration_seconds"]
                metadata[LENGTH_CHECKED] = True
            else:
                metadata["duration_seconds"] = longer
            return True

        return bool(self._update_metadata(track_id, change))

    def _mark(self, track_id: int, field_name: str) -> None:
        def change(metadata: dict[str, Any]) -> None:
            metadata[field_name] = True

        self._update_metadata(track_id, change)

    def set_song_start(self, track_id: int, passage_id: str, seconds: float) -> None:
        """
        Remember where the song started in a learned passage (passage seconds, may be < 0).

        A local match measures time relative to the reference passage; this offset turns it into
        the song position, also when that passage began mid-song (a soft boundary).
        """
        with self._transaction() as db:
            plays = {
                str(pid)
                for (pid,) in db.execute(
                    "SELECT DISTINCT passage_id FROM reference_windows WHERE track_id=?",
                    (track_id,),
                )
            }

        def change(metadata: dict[str, Any]) -> None:
            starts = {
                pid: start
                for pid, start in dict(metadata.get(SONG_STARTS) or {}).items()
                if pid in plays
            }
            starts[passage_id] = round(seconds, 1)
            metadata[SONG_STARTS] = starts

        self._update_metadata(track_id, change)

    def move_passage_tail(
        self,
        track_id: int,
        passage_id: str,
        end_seconds: float,
        window_seconds: float,
        to: tuple[int, str, float],
    ) -> tuple[int, int]:
        """
        Give the windows of a play that start at/after end_seconds to the song that followed.

        They hold only that song's audio (it had started by then): `to` is (track id, passage
        id, seconds to subtract from the offsets), so they join that play's timeline. Windows
        that straddle end_seconds hold both songs and are deleted. Returns (moved, deleted).
        """
        new_track_id, new_passage_id, shift = to
        with self._transaction() as db:
            moved = db.execute(
                "UPDATE reference_windows SET track_id=?, passage_id=?, "
                "passage_offset_seconds = passage_offset_seconds - ? "
                "WHERE track_id=? AND passage_id=? AND passage_offset_seconds >= ?",
                (new_track_id, new_passage_id, shift, track_id, passage_id, end_seconds - 0.5),
            ).rowcount
            deleted = db.execute(
                "DELETE FROM reference_windows WHERE track_id=? AND passage_id=? "
                "AND passage_offset_seconds + ? > ?",
                (track_id, passage_id, window_seconds, end_seconds + 0.5),
            ).rowcount
            return int(moved), int(deleted)

    def reassign_passage(self, track_id: int, passage_id: str, new_track_id: int) -> int:
        """
        Give every window of one play to another track (AudD named it wrongly the first time).

        The play's stored song start goes too; the old track is deleted when nothing is left of
        it (it then only existed through the wrong name). Returns the number of windows moved.
        """
        with self._transaction() as db:
            moved = db.execute(
                "UPDATE reference_windows SET track_id=? WHERE track_id=? AND passage_id=?",
                (new_track_id, track_id, passage_id),
            ).rowcount
            left = db.execute(
                "SELECT COUNT(*) FROM reference_windows WHERE track_id=?", (track_id,)
            ).fetchone()[0]
            if not left:
                db.execute("DELETE FROM tracks WHERE id=?", (track_id,))
        if left:

            def change(metadata: dict[str, Any]) -> None:
                starts = dict(metadata.get(SONG_STARTS) or {})
                starts.pop(passage_id, None)
                metadata[SONG_STARTS] = starts

            self._update_metadata(track_id, change)
        return int(moved)

    def record_observed_duration(
        self,
        track_id: int,
        seconds: float,
        tolerance: float,
        threshold: float | None = None,
        tail_tolerance: float | None = None,
    ) -> float | None:
        """
        Add an observed track length; adopt it once two recent observations agree.

        Returns the adopted duration (stored as duration_seconds, source "observed") or None.
        AudD's length is often another edit (a live recording, a single), so a length measured
        on this very record wins once it has been seen twice. threshold: the silence threshold
        (dBFS) the end was measured at, None when the end did not depend on it; the new length
        is compared with the latest earlier one measured at about the same threshold.
        tail_tolerance: the tolerance when either length did not depend on a threshold (it ended
        at the next song's exact start, see OBSERVED_TAIL_LENGTH_TOLERANCE_SECONDS in engine/rules.py).
        """

        def change(metadata: dict[str, Any]) -> float | None:
            old = list(metadata.get(OBSERVED_DURATIONS) or [])
            tags = list(metadata.get(OBSERVED_THRESHOLDS) or [])[-len(old) :] if old else []
            tags = [UNKNOWN_THRESHOLD] * (len(old) - len(tags)) + tags  # before 0.13: unknown
            old, tags = old[-3:], tags[-3:]
            observed = [*old, round(seconds, 1)]
            mark = None if threshold is None else round(threshold, 1)
            metadata[OBSERVED_DURATIONS] = observed
            metadata[OBSERVED_THRESHOLDS] = [*tags, mark]
            earlier, earlier_tag = next(
                (
                    (float(value), tag)
                    for value, tag in zip(reversed(old), reversed(tags), strict=True)
                    if _same_threshold(tag, mark)
                ),
                (None, None),
            )
            allowed = tolerance
            if tail_tolerance is not None and (mark is None or earlier_tag is None):
                allowed = max(tolerance, tail_tolerance)
            if earlier is None or abs(observed[-1] - earlier) > allowed:
                return None
            adopted = round((float(observed[-1]) + earlier) / 2, 1)
            metadata["duration_seconds"] = adopted
            metadata[DURATION_SOURCE] = "observed"
            return adopted

        result = self._update_metadata(track_id, change)
        return float(result) if result is not None else None

    def backup_to(self, target: Path, *, pages: int = -1, pause: float = 0.0) -> None:
        """
        Write a consistent copy of the database to target (safe while it is in use).

        With pages > 0 it copies that many pages per step and sleeps pause seconds between
        steps, so a big copy never floods the disk (the HA Blue stalls MA's loop otherwise).
        """
        target.parent.mkdir(parents=True, exist_ok=True)

        def rest(_status: int, remaining: int, _total: int) -> None:
            if remaining and pause > 0:
                time.sleep(pause)

        with (
            closing(sqlite3.connect(self.path, timeout=30)) as src,
            closing(sqlite3.connect(target)) as dst,
        ):
            src.backup(dst, pages=pages, progress=rest)

    def content_stamp(self) -> str:
        """
        Return a short digest of everything that decides recognition (tracks, references).

        Equal stamps mean equal content, so a copy taken at one stamp can stand in for the
        database at a later moment with the same stamp. Landmarks are covered through their
        reference rows (written once with them, deleted with them).
        """
        digest = hashlib.sha256()
        with self._transaction() as db:
            digest.update(repr(db.execute("PRAGMA user_version").fetchone()).encode())
            for row in db.execute("SELECT id, track_key, metadata_json FROM tracks ORDER BY id"):
                digest.update(repr(row).encode())
            for row in db.execute(
                "SELECT id, track_id, passage_id, passage_offset_seconds, landmark_count, "
                "stream_holes FROM reference_windows ORDER BY id"
            ):
                digest.update(repr(row).encode())
        return digest.hexdigest()[:32]

    def rename_track(self, track_id: int, artist: str, title: str) -> int | None:
        """
        Give a track another artist and title; the old name becomes an alias.

        Returns None when renamed, or the id of another track that already has that name (merge
        those instead). Raises KeyError for an unknown track.
        """
        with self._transaction() as db:
            row = db.execute(
                "SELECT track_key, metadata_json FROM tracks WHERE id=?", (track_id,)
            ).fetchone()
            if row is None:
                raise KeyError(track_id)
            old_key, metadata = str(row[0]), json.loads(str(row[1]))
            renamed = {**metadata, "artist": artist, "title": title}
            new_key = track_key(renamed)
            other = db.execute(
                "SELECT id FROM tracks WHERE track_key=? AND id<>?", (new_key, track_id)
            ).fetchone()
            if other is not None:
                return int(other[0])
            stale = _other_artist(metadata, artist)
            if stale:
                # another artist: the service's cover and album were of the wrong recording
                # (2026-12-11: Dice's cover stayed on Percy Sledge after linking)
                for key in ("artwork", "album"):
                    renamed.pop(key, None)
            aliases = set(metadata.get(ALIASES, [])) | ({old_key} - {new_key})
            aliases.discard(new_key)
            if aliases:
                renamed[ALIASES] = sorted(aliases)
            else:
                renamed.pop(ALIASES, None)
            db.execute(
                "UPDATE tracks SET track_key=?, metadata_json=?, updated_at=CURRENT_TIMESTAMP "
                "WHERE id=?",
                (new_key, _dump(renamed), track_id),
            )
            db.execute(
                "UPDATE plays SET artist=?, title=? WHERE track_id=?", (artist, title, track_id)
            )
            if stale:  # a play that shows the record's own cover or album keeps it
                for key in ("artwork", "album"):
                    if metadata.get(key):
                        db.execute(
                            f"UPDATE plays SET {key}=NULL WHERE track_id=? AND {key}=?",  # noqa: S608 - fixed columns
                            (track_id, metadata[key]),
                        )
        return None

    def forget_track(self, track_id: int) -> int:
        """
        Delete a track with all its learned fingerprints; return the references deleted.

        Its plays stay in the history, without the link to the track.
        """
        with self._transaction() as db:
            refs = db.execute(
                "SELECT COUNT(*) FROM reference_windows WHERE track_id=?", (track_id,)
            ).fetchone()[0]
            db.execute("DELETE FROM tracks WHERE id=?", (track_id,))
        return int(refs)

    def forget_passage(self, passage_id: str) -> int:
        """Delete what one play taught (its references and stored song start); return the count."""
        with self._transaction() as db:
            tracks = [
                int(row[0])
                for row in db.execute(
                    "SELECT DISTINCT track_id FROM reference_windows WHERE passage_id=?",
                    (passage_id,),
                )
            ]
            deleted = db.execute(
                "DELETE FROM reference_windows WHERE passage_id=?", (passage_id,)
            ).rowcount
            for track_id in tracks:
                row = db.execute(
                    "SELECT metadata_json FROM tracks WHERE id=?", (track_id,)
                ).fetchone()
                metadata = json.loads(str(row[0]))
                starts = dict(metadata.get(SONG_STARTS) or {})
                if starts.pop(passage_id, None) is not None:
                    metadata[SONG_STARTS] = starts
                    db.execute(
                        "UPDATE tracks SET metadata_json=? WHERE id=?", (_dump(metadata), track_id)
                    )
        return int(deleted)

    def stats(self) -> DatabaseStats:
        """Return row counts."""
        with self._transaction() as db:
            tracks = db.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]
            refs = db.execute("SELECT COUNT(*) FROM reference_windows").fetchone()[0]
            landmarks = db.execute("SELECT COUNT(*) FROM landmarks").fetchone()[0]
        return DatabaseStats(int(tracks), int(refs), int(landmarks))


def open_database(path: Path) -> tuple[FingerprintDatabase, Path | None]:
    """
    Open the database, recreating it when it cannot be used as is.

    Provider updates reach users automatically, so a database written by an incompatible
    schema version (or a damaged file) must never stop the provider. The old file is moved
    aside to ``<name>.incompatible`` (replacing an earlier one) and a new, empty database is
    created. Returns the database and the path of the moved-aside file, if any.

    :param path: The database file.
    """
    try:
        return FingerprintDatabase(path), None
    except SchemaVersionError:
        pass
    except sqlite3.DatabaseError as err:
        # only an unreadable file; never a transient error such as "database is locked"
        if "not a database" not in str(err) and "malformed" not in str(err):
            raise
    backup = path.with_name(f"{path.name}.incompatible")
    for suffix in ("", "-wal", "-shm"):
        source = path.with_name(path.name + suffix)
        if source.exists():
            source.replace(backup.with_name(backup.name + suffix))
    return FingerprintDatabase(path), backup


def _other_artist(metadata: dict[str, Any], artist: str) -> bool:
    """Return whether a rename gives a track another artist (not just another spelling)."""
    old = metadata.get("artist")
    return bool(old) and artist_key(str(old)) != artist_key(artist)
