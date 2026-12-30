"""SQLite persistence, offset matching and passage exclusion."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from typing import TYPE_CHECKING, Any

import pytest

from vinyl_recognizer import database
from vinyl_recognizer.database import (
    SCHEMA_VERSION,
    DatabaseStats,
    FingerprintDatabase,
    SchemaVersionError,
    open_database,
    track_key,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

META = {"artist": "Nat King Cole", "title": "Unforgettable", "album": "20 Greatest Hits"}
OTHER = {"artist": "Phil Collins", "title": "In the Air Tonight", "album": None}


def _landmarks(n: int, shift: int = 0, prefix: str = "h") -> dict[str, list[int]]:
    return {f"{prefix}{i:04d}": [i * 3 + shift] for i in range(n)}


def test_offset_match_100_landmarks_shifted_21(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    track = db.upsert_track(META)
    ref, count = db.add_reference(track, "a" * 32, 0.0, _landmarks(100))
    assert count == 100
    match = db.find_best_match(_landmarks(100, shift=21))
    assert match is not None
    candidate, metadata = match
    assert (candidate.shared_hashes, candidate.best_votes) == (100, 100)
    assert candidate.best_offset == -21
    assert candidate.ratio == 1.0
    assert candidate.reference_id == ref
    assert candidate.reference_passage_id == "a" * 32
    assert metadata == META


def test_current_passage_is_excluded_but_earlier_passages_match(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    track = db.upsert_track(META)
    db.add_reference(track, "passage-a", 0.0, _landmarks(50))
    db.add_reference(track, "passage-c", 0.0, _landmarks(50))
    assert db.find_best_match(_landmarks(50), exclude_passage_id="passage-x") is not None
    match = db.find_best_match(_landmarks(50), exclude_passage_id="passage-c")
    assert match is not None
    assert match[0].reference_passage_id == "passage-a"
    only_c = FingerprintDatabase(db_path.with_name("c.sqlite3"))
    track_c = only_c.upsert_track(META)
    only_c.add_reference(track_c, "passage-c", 0.0, _landmarks(50))
    assert only_c.find_best_match(_landmarks(50), exclude_passage_id="passage-c") is None


def test_best_reference_wins_across_tracks(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    a = db.upsert_track(META)
    b = db.upsert_track(OTHER)
    db.add_reference(a, "p1", 0.0, _landmarks(10))
    db.add_reference(b, "p2", 0.0, _landmarks(40, prefix="x"))
    match = db.find_best_match({**_landmarks(3), **_landmarks(30, prefix="x")})
    assert match is not None
    assert match[1]["title"] == OTHER["title"]


def test_large_query_is_batched(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    track = db.upsert_track(META)
    db.add_reference(track, "p", 0.0, _landmarks(1200))
    match = db.find_best_match(_landmarks(1200, shift=5))
    assert match is not None
    assert match[0].best_votes == 1200


def test_no_match_and_empty_inputs(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    assert db.find_best_match({}) is None
    assert db.find_best_match(_landmarks(10)) is None
    track = db.upsert_track(META)
    assert db.add_reference(track, "p", 0.0, {}) == (0, 0)
    assert db.stats().references == 0


def test_upsert_is_case_insensitive_and_updates_metadata(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    first = db.upsert_track(META)
    second = db.upsert_track({**META, "artist": " nat king cole ", "album": "Other"})
    assert first == second
    assert track_key(META) == track_key({"artist": "NAT KING COLE", "title": "unforgettable"})
    assert db.stats().tracks == 1


def test_upsert_of_a_track_another_session_stores_meanwhile(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # T15 2026-12-30: two inputs named the same new track within 1 ms; the second insert failed
    # with "UNIQUE constraint failed: tracks.track_key" and that session lost 30 s
    db = FingerprintDatabase(db_path)
    real = db._transaction
    raced: list[bool] = []

    class Racing:
        def __init__(self, conn: sqlite3.Connection) -> None:
            self.conn = conn

        def execute(self, sql: str, params: Any = ()) -> sqlite3.Cursor:
            cursor = self.conn.execute(sql, params)
            if sql.startswith("SELECT id, metadata_json FROM tracks WHERE track_key") and not raced:
                raced.append(True)  # the other session inserts right after this one looked
                with closing(sqlite3.connect(db_path)) as other, other:
                    other.execute(
                        "INSERT INTO tracks(track_key, metadata_json) VALUES(?, ?)",
                        (track_key(META), json.dumps(META)),
                    )
            return cursor

    @contextmanager
    def racing() -> Iterator[Any]:
        with real() as conn:
            yield Racing(conn)

    monkeypatch.setattr(db, "_transaction", racing)
    track_id = db.upsert_track(META)
    assert raced
    monkeypatch.undo()
    assert db.upsert_track(META) == track_id
    assert db.stats().tracks == 1


def test_persists_across_reopen(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    db.add_reference(db.upsert_track(META), "p", 0.0, _landmarks(20))
    reopened = FingerprintDatabase(db_path)
    assert reopened.stats().references == 1
    assert reopened.find_best_match(_landmarks(20)) is not None


def test_schema_version_is_set(db_path: Path) -> None:
    FingerprintDatabase(db_path)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_old_v05_schema_is_refused(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE reference_windows (id INTEGER PRIMARY KEY)")
    with pytest.raises(SchemaVersionError):
        FingerprintDatabase(db_path)


def test_track_key_ignores_quote_variants() -> None:
    plain = {"artist": "Nat King Cole", "title": "Unforgettable"}
    quoted = {"artist": 'Nat "King" Cole', "title": "Unforgettable"}
    curly = {"artist": "Nat \u201cKing\u201d  Cole", "title": " unforgettable "}
    assert track_key(plain) == track_key(quoted) == track_key(curly)
    assert track_key({"artist": "A", "title": "Don\u2019t"}) == track_key(
        {"artist": "a", "title": "Don't"}
    )


def test_track_key_ignores_punctuation() -> None:
    """Regression (2026-11-20): 'Never never…' and 'Never, Never…' made two tracks."""
    assert track_key({"artist": "Barry White", "title": "Never never gonna give ya up"}) == (
        track_key({"artist": "Barry White", "title": "Never, Never Gonna Give Ya Up"})
    )
    assert track_key({"artist": "A", "title": "Honey Please, Can't Ya See"}) == track_key(
        {"artist": "A", "title": "Honey, Please, Can't Ya See"}
    )
    assert track_key({"artist": "A", "title": "Pts. 1 & 2"}) == "a\x1fpts 1 & 2"
    assert track_key(
        {"artist": "Jim Croce", "title": "Operator [That's Not The Way It Feels]"}
    ) == (track_key({"artist": "Jim Croce", "title": "Operator (That's Not The Way It Feels)"}))


def test_reopen_merges_tracks_that_now_share_a_key(db_path: Path) -> None:
    import json  # noqa: PLC0415

    db = FingerprintDatabase(db_path)
    plain = db.upsert_track({"artist": "Nat King Cole", "title": "Unforgettable"})
    db.add_reference(plain, "p1", 0.0, _landmarks(5))
    # simulate a row written by the old, quote-sensitive key
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO tracks(track_key, metadata_json) VALUES(?, ?)",
            (
                'nat "king" cole\x1funforgettable',
                json.dumps({"artist": 'Nat "King" Cole', "title": "Unforgettable"}),
            ),
        )
        old = int(cur.lastrowid or 0)
    db.add_reference(old, "p2", 0.0, _landmarks(5, prefix="x"))
    reopened = FingerprintDatabase(db_path)
    stats = reopened.stats()
    assert (stats.tracks, stats.references) == (1, 2)
    match = reopened.find_best_match(_landmarks(5, prefix="x"))
    assert match is not None
    assert match[0].track_id == plain


def test_add_references_batch(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    track = db.upsert_track(META)
    results = db.add_references(
        track, "p", [(0.0, _landmarks(3)), (6.0, {}), (12.0, _landmarks(4, prefix="y"))]
    )
    assert [count for _, count in results] == [3, 0, 4]
    assert results[1] == (0, 0)
    assert db.stats().references == 2


def test_prune_keeps_the_most_recent_plays_whole(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    track = db.upsert_track(META)
    for play in ("old", "middle", "current"):
        db.add_references(
            track, play, [(i * 6.0, _landmarks(3, prefix=f"{play}{i}")) for i in range(5)]
        )
    assert db.prune_track(track, "current", max_plays=2) == 5  # "old" goes
    with sqlite3.connect(db_path) as conn:
        plays = [r[0] for r in conn.execute("SELECT DISTINCT passage_id FROM reference_windows")]
        orphans = conn.execute(
            "SELECT COUNT(*) FROM landmarks WHERE reference_id NOT IN "
            "(SELECT id FROM reference_windows)"
        ).fetchone()[0]
    assert sorted(plays) == ["current", "middle"]
    assert orphans == 0  # landmarks went with their references
    # the current play is never removed
    assert db.prune_track(track, "current", max_plays=1) == 5
    assert db.stats().references == 5


def test_long_tracks_keep_as_many_plays_as_short_ones(db_path: Path) -> None:
    """Regression: a reference cap left a 5-minute track with only its latest play."""
    db = FingerprintDatabase(db_path)
    track = db.upsert_track(META)
    for play in ("previous", "current"):  # 50 windows each, like a 5-minute track
        db.add_references(
            track, play, [(i * 6.0, _landmarks(2, prefix=f"{play}{i}x")) for i in range(50)]
        )
    assert db.prune_track(track, "current", max_plays=2) == 0
    assert db.stats().references == 100


def test_prune_is_per_track(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    a = db.upsert_track(META)
    b = db.upsert_track(OTHER)
    db.add_references(a, "pa", [(0.0, _landmarks(3))])
    db.add_references(b, "pb", [(0.0, _landmarks(3, prefix="b")), (6.0, _landmarks(3, prefix="c"))])
    db.add_references(
        b, "pb2", [(0.0, _landmarks(3, prefix="d")), (6.0, _landmarks(3, prefix="e"))]
    )
    db.add_references(
        b, "now", [(0.0, _landmarks(3, prefix="f")), (6.0, _landmarks(3, prefix="g"))]
    )
    assert db.prune_track(a, "now", max_plays=2) == 0
    assert db.prune_track(b, "now", max_plays=2) == 2  # keeps the newest other play (pb2)
    assert db.stats().references == 5


def _play(
    db: FingerprintDatabase, track: int, play: str, song_seconds: range, start: float
) -> None:
    """Learn a play covering song_seconds (every 6 s) of a song that started at start."""
    db.add_references(
        track,
        play,
        [(second + start, _landmarks(2, prefix=f"{play}{second}x")) for second in song_seconds],
    )
    db.set_song_start(track, play, start)


def _plays(db_path: Path) -> list[str]:
    with sqlite3.connect(db_path) as conn:
        return sorted(
            r[0] for r in conn.execute("SELECT DISTINCT passage_id FROM reference_windows")
        )


def test_a_needle_drop_never_evicts_the_play_that_holds_the_start(db_path: Path) -> None:
    """Regression (Foreigner Suite, 2026-11-19): two drops mid-song removed both full plays."""
    db = FingerprintDatabase(db_path)
    track = db.upsert_track(META)
    _play(db, track, "full1", range(0, 600, 6), 0.0)
    _play(db, track, "full2", range(0, 600, 6), 3.0)
    _play(db, track, "drop1", range(588, 690, 6), -588.0)
    assert db.prune_track(track, "drop1", 2, 6.0, 30) == 0
    _play(db, track, "drop2", range(844, 1050, 6), -844.0)
    assert db.prune_track(track, "drop2", 2, 6.0, 30) == 0
    assert _plays(db_path) == ["drop1", "drop2", "full1", "full2"]
    # a third full play of the same part makes the oldest full play redundant
    _play(db, track, "full3", range(0, 600, 6), 1.0)
    assert db.prune_track(track, "full3", 2, 6.0, 30) == 100
    assert _plays(db_path) == ["drop1", "drop2", "full2", "full3"]


def test_an_older_play_with_little_unique_coverage_goes(db_path: Path) -> None:
    """A few seconds of edge difference do not keep an old play forever."""
    db = FingerprintDatabase(db_path)
    track = db.upsert_track(META)
    _play(db, track, "old", range(0, 180, 6), 0.0)
    _play(db, track, "middle", range(12, 180, 6), 0.0)
    _play(db, track, "current", range(6, 186, 6), 0.0)
    assert db.prune_track(track, "current", 2, 6.0, 30) == 30  # only 0-6 s were its own
    assert _plays(db_path) == ["current", "middle"]


def test_a_play_without_a_stored_start_counts_from_its_passage_start(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    track = db.upsert_track(META)
    for play in ("legacy1", "legacy2", "now"):
        db.add_references(
            track, play, [(i * 6.0, _landmarks(2, prefix=f"{play}{i}x")) for i in range(20)]
        )
    assert db.prune_track(track, "now", 2, 6.0, 30) == 20
    assert _plays(db_path) == ["legacy2", "now"]


def test_open_database_recreates_an_incompatible_file(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE reference_windows (id INTEGER PRIMARY KEY)")
    db, moved = open_database(db_path)
    assert moved is not None
    assert moved.name == "fingerprints.sqlite3.incompatible"
    assert moved.exists()
    assert db.stats().tracks == 0


def test_open_database_recreates_a_damaged_file(db_path: Path) -> None:
    db_path.write_bytes(b"this is not sqlite" * 100)
    db, moved = open_database(db_path)
    assert moved is not None
    assert db.stats().references == 0


def test_open_database_keeps_a_good_file(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    db.upsert_track(META)
    reopened, moved = open_database(db_path)
    assert moved is None
    assert reopened.stats().tracks == 1


def test_metadata_of_a_known_track_stays_stable(db_path: Path) -> None:
    """AudD names another compilation on every hit; the first album stays, gaps are filled."""
    db = FingerprintDatabase(db_path)
    first = {**META, "album": "20 Greatest Hits", "artwork": None, "isrc": None}
    track = db.upsert_track(first)
    later = {**META, "album": "Route 66", "artwork": "https://art/1.jpg", "isrc": "USCA29900001"}
    assert db.upsert_track(later) == track
    stored = db.track_metadata(track)
    assert stored is not None
    assert stored["album"] == "20 Greatest Hits"  # kept
    assert stored["artwork"] == "https://art/1.jpg"  # filled
    assert stored["isrc"] == "USCA29900001"  # filled
    # an emptier result never removes what is stored
    db.upsert_track({**META, "album": None, "artwork": None})
    assert db.track_metadata(track) == stored
    assert db.track_metadata(9999) is None


def test_backup_is_a_consistent_copy(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    db.add_references(db.upsert_track(META), "p", [(0.0, _landmarks(7))])
    copy = db_path.with_name("copy.sqlite3")
    db.backup_to(copy)
    db.add_references(db.upsert_track(OTHER), "q", [(0.0, _landmarks(3, prefix="z"))])
    copied = FingerprintDatabase(copy).stats()
    assert (copied.tracks, copied.references, copied.landmarks) == (1, 1, 7)


EMPTY_DEEZER = (
    "https://cdn-images.dzcdn.net/images/cover/d41d8cd98f00b204e9800998ecf8427e/500x500.jpg"
)


def test_placeholder_artwork_is_replaced_by_real_artwork(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    track = db.upsert_track({**META, "artwork": EMPTY_DEEZER})
    db.upsert_track({**META, "artwork": "https://art/real.jpg"})
    stored = db.track_metadata(track)
    assert stored is not None
    assert stored["artwork"] == "https://art/real.jpg"


def test_reopen_clears_stored_placeholder_artwork(db_path: Path) -> None:
    import json  # noqa: PLC0415

    db = FingerprintDatabase(db_path)
    track = db.upsert_track(META)
    with sqlite3.connect(db_path) as conn:  # as written by an older version
        conn.execute(
            "UPDATE tracks SET metadata_json=? WHERE id=?",
            (json.dumps({**META, "artwork": EMPTY_DEEZER}), track),
        )
    stored = FingerprintDatabase(db_path).track_metadata(track)
    assert stored is not None
    assert stored["artwork"] is None


DISCOGS_COVER = "https://i.discogs.com/abc/R-279.jpeg"


def test_a_discogs_cover_is_never_kept_in_a_learned_track(db_path: Path) -> None:
    """Discogs' content only from a copy at most 6 h old: a learned track outlives it."""
    import json  # noqa: PLC0415

    db = FingerprintDatabase(db_path)
    track = db.upsert_track({**META, "album": "Best Of", "artwork": DISCOGS_COVER})
    stored = db.track_metadata(track) or {}
    assert "artwork" not in stored
    assert stored["album"] == "Best Of"  # text from Discogs is data, kept
    db.upsert_track({**META, "artwork": "https://art/real.jpg"})  # a service's cover is kept
    assert (db.track_metadata(track) or {})["artwork"] == "https://art/real.jpg"
    with sqlite3.connect(db_path) as conn:  # as learned before 2026-12-11
        conn.execute(
            "UPDATE tracks SET metadata_json=? WHERE id=?",
            (json.dumps({**META, "artwork": DISCOGS_COVER}), track),
        )
    assert (FingerprintDatabase(db_path).track_metadata(track) or {}).get("artwork") is None


def test_merge_tracks_moves_references_and_keeps_an_alias(db_path: Path) -> None:
    """One recording named in two ways becomes one track; the other name keeps landing on it."""
    db = FingerprintDatabase(db_path)
    orchestra = {"artist": "The Love Unlimited Orchestra", "title": "Satin Soul", "album": "Gold"}
    barry = {
        "artist": "Barry White",
        "title": "Satin Soul",
        "album": "White Gold",
        "duration_seconds": 255.0,
    }
    keep = db.upsert_track(orchestra)
    drop = db.upsert_track(barry)
    db.add_reference(keep, "p1", 0.0, _landmarks(30))
    db.add_reference(drop, "p2", 0.0, _landmarks(30, shift=5))
    assert db.merge_tracks(keep, drop) == 1
    merged = db.track_metadata(keep)
    assert merged is not None
    assert (merged["artist"], merged["album"]) == ("The Love Unlimited Orchestra", "Gold")
    assert merged["duration_seconds"] == 255.0  # filled from the dropped track
    assert merged["aliases"] == [track_key(barry)]
    assert db.track_metadata(drop) is None
    assert db.stats().references == 2
    # AudD names it "Barry White" again: no duplicate, the kept track answers
    assert db.upsert_track(barry) == keep
    assert db.stats().tracks == 1
    match = db.find_best_match(_landmarks(30, shift=5))
    assert match is not None
    assert match[1]["artist"] == "The Love Unlimited Orchestra"


def test_merge_tracks_rejects_unknown_or_identical_ids(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    track = db.upsert_track(META)
    with pytest.raises(ValueError, match="itself"):
        db.merge_tracks(track, track)
    with pytest.raises(KeyError, match="unknown"):
        db.merge_tracks(track, 999)


@pytest.mark.parametrize(
    ("title", "plain"),
    [
        ("You See The Trouble With Me (Album Version)", "You See The Trouble With Me"),
        (
            "It's Ecstasy When You Lay Down Next To Me (Single Version)",
            "It's Ecstasy When You Lay Down Next To Me",
        ),
        ("Sussudio (2016 Remaster)", "Sussudio"),
        ("Impossible (Digitally Remastered)", "Impossible"),
        ("Two Hearts - 2016 Remaster", "Two Hearts"),
        ("Easy Lover [Remastered 2009]", "Easy Lover"),
        (
            "I'm Gonna Love You Just A Little More Baby (Original Album Version)",
            "I'm Gonna Love You Just A Little More Baby",
        ),
    ],
)
def test_track_key_ignores_edition_suffixes(title: str, plain: str) -> None:
    assert track_key({"artist": "A", "title": title}) == track_key({"artist": "A", "title": plain})


@pytest.mark.parametrize(
    "title",
    [
        "Separate Lives (Love Theme From White Nights)",
        "Against All Odds (Take A Look At Me Now)",
        "Easy Lover (Live)",
        "Easy Lover (Radio Edit)",
        "(I Love You) For Sentimental Reasons",
        "Remastered",
        "(Album Version)",
    ],
)
def test_track_key_keeps_other_parts_of_the_title(title: str) -> None:
    key = track_key({"artist": "A", "title": title})
    assert key == f"a\x1f{title.casefold()}"


def test_reopen_merges_an_edition_into_the_oldest_track(db_path: Path) -> None:
    """Old keys with '(Album Version)' merge with the plain title; the older track survives."""
    import json  # noqa: PLC0415

    db = FingerprintDatabase(db_path)
    old_meta = {"artist": "Barry White", "title": "You See The Trouble With Me (Album Version)"}
    with sqlite3.connect(db_path) as conn:  # written with the old key, before this change
        cur = conn.execute(
            "INSERT INTO tracks(track_key, metadata_json) VALUES(?, ?)",
            ("barry white\x1fyou see the trouble with me (album version)", json.dumps(old_meta)),
        )
        older = int(cur.lastrowid or 0)
    newer = db.upsert_track(
        {"artist": "Barry White", "title": "You See The Trouble With Me", "duration_seconds": 200}
    )
    assert newer != older
    db.add_reference(older, "p1", 0.0, _landmarks(5))
    db.add_reference(newer, "p2", 0.0, _landmarks(5, prefix="x"))
    reopened = FingerprintDatabase(db_path)
    assert reopened.stats().tracks == 1
    kept = reopened.track_metadata(older)
    assert kept is not None
    assert kept["title"] == old_meta["title"]  # the older track keeps its name
    assert kept["duration_seconds"] == 200  # and gets the newer one's length
    assert "aliases" not in kept  # the old key is no alias: the new key covers it
    assert (
        reopened.upsert_track({"artist": "Barry White", "title": "You See The Trouble With Me"})
        == older
    )


_V1_SCHEMA = """
CREATE TABLE tracks (
    id INTEGER PRIMARY KEY,
    track_key TEXT NOT NULL UNIQUE,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE reference_windows (
    id INTEGER PRIMARY KEY,
    track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    passage_id TEXT NOT NULL,
    passage_offset_seconds REAL NOT NULL,
    landmark_count INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE landmarks (
    reference_id INTEGER NOT NULL REFERENCES reference_windows(id) ON DELETE CASCADE,
    fingerprint_hash TEXT NOT NULL,
    position INTEGER NOT NULL,
    PRIMARY KEY(reference_id, fingerprint_hash, position)
) WITHOUT ROWID;
CREATE INDEX idx_landmarks_hash ON landmarks(fingerprint_hash);
CREATE INDEX idx_reference_track ON reference_windows(track_id);
CREATE INDEX idx_reference_passage ON reference_windows(passage_id);
PRAGMA user_version=1;
"""


def _v1_database(db_path: Path) -> None:
    """Write a database as 0.9 did (schema v1) with one track and one reference."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(_V1_SCHEMA)
        with conn:
            conn.execute(
                "INSERT INTO tracks(id, track_key, metadata_json) VALUES(1, ?, ?)",
                (track_key(META), json.dumps(META)),
            )
            conn.execute(
                "INSERT INTO reference_windows(id, track_id, passage_id, passage_offset_seconds,"
                " landmark_count) VALUES(1, 1, 'old', 0.0, 20)"
            )
            conn.executemany(
                "INSERT INTO landmarks VALUES(1, ?, ?)",
                [(h, p[0]) for h, p in _landmarks(20).items()],
            )


def test_a_v1_database_is_upgraded_without_losing_anything(db_path: Path) -> None:
    _v1_database(db_path)
    db, moved = open_database(db_path)
    assert moved is None
    assert db.migrated_from == 1
    assert db.stats() == DatabaseStats(tracks=1, references=1, landmarks=20)
    assert db.find_best_match(_landmarks(20)) is not None
    db.add_reference(1, "new", 6.0, _landmarks(20, prefix="n"), stream_holes=3)
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        holes = conn.execute(
            "SELECT passage_id, stream_holes FROM reference_windows ORDER BY id"
        ).fetchall()
    assert holes == [("old", None), ("new", 3)]
    with closing(sqlite3.connect(db_path)) as conn:
        tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert {"discogs_releases", "discogs_tracks", "discogs_state"} <= tables  # v3
    assert FingerprintDatabase(db_path).migrated_from is None  # once only


def test_a_failed_upgrade_leaves_the_file_as_it_was(db_path: Path, monkeypatch: Any) -> None:
    _v1_database(db_path)

    def broken(conn: sqlite3.Connection) -> None:
        conn.execute("ALTER TABLE reference_windows ADD COLUMN stream_holes INTEGER")
        conn.execute("SELECT no_such_column FROM tracks")

    monkeypatch.setitem(database.MIGRATIONS, 1, broken)
    with pytest.raises(SchemaVersionError, match="upgrading schema version 1 failed"):
        FingerprintDatabase(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
        columns = [row[1] for row in conn.execute("PRAGMA table_info(reference_windows)")]
    assert "stream_holes" not in columns


def test_a_database_from_a_newer_version_is_kept_aside(db_path: Path) -> None:
    FingerprintDatabase(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION + 1}")
    db, moved = open_database(db_path)
    assert moved is not None
    assert moved.exists()
    assert db.stats().tracks == 0


def test_every_version_below_the_current_one_has_a_migration() -> None:
    assert sorted(database.MIGRATIONS) == list(range(1, SCHEMA_VERSION))


def test_play_coverage_counts_positioned_plays_per_song_bucket(db_path: Path) -> None:
    """Counted in song positions, without the current play or plays without a song start."""
    db = FingerprintDatabase(db_path)
    track = db.upsert_track(META)
    _play(db, track, "full", range(0, 60, 6), 0.0)
    _play(db, track, "late", range(30, 60, 6), -30.0)  # a needle drop at song 30 s
    _play(db, track, "now", range(0, 60, 6), 0.0)
    db.add_references(track, "nostart", [(0.0, _landmarks(2, prefix="n"))])
    coverage = db.play_coverage(track, "now", 6.0)
    assert coverage == {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 2, 7: 2, 8: 2, 9: 2}


def test_a_dash_suffix_and_the_same_suffix_in_brackets_are_one_track() -> None:
    """AudD named Father Figure 'Father Figure (live)' where the track was 'Father Figure - Live'."""
    from vinyl_recognizer.database import track_key  # noqa: PLC0415

    dash = track_key({"artist": "George Michael", "title": "Father Figure - Live"})
    brackets = track_key({"artist": "George Michael", "title": "Father Figure (live)"})
    assert dash == brackets
    assert dash != track_key({"artist": "George Michael", "title": "Father Figure"})
    # an edition suffix is still dropped first
    assert track_key({"artist": "A", "title": "Song - 2016 Remaster"}) == track_key(
        {"artist": "A", "title": "Song"}
    )


def test_reopening_rekeys_dash_suffixes_and_merges_their_duplicates(tmp_path: Path) -> None:
    import sqlite3  # noqa: PLC0415

    db = FingerprintDatabase(tmp_path / "f.sqlite3")
    older = db.upsert_track({"artist": "George Michael", "title": "Father Figure - Live"})
    with sqlite3.connect(db.path) as conn:  # a key stored by 0.10, and a duplicate under it
        conn.execute(
            "UPDATE tracks SET track_key=? WHERE id=?",
            ("george michael\x1ffather figure - live", older),
        )
        conn.execute(
            "INSERT INTO tracks (track_key, metadata_json) VALUES (?, ?)",
            (
                "george michael\x1ffather figure (live)",
                '{"artist": "George Michael", "title": "Father Figure (live)"}',
            ),
        )
    FingerprintDatabase(db.path)  # reopening re-applies the key
    with sqlite3.connect(db.path) as conn:
        keys = [row[0] for row in conn.execute("SELECT track_key FROM tracks")]
    assert keys == ["george michael\x1ffather figure (live)"]


def test_observed_lengths_are_compared_at_the_same_silence_threshold(db_path: Path) -> None:
    """A fade-out ends earlier at a higher threshold: only like with like (0.13)."""
    db = FingerprintDatabase(db_path)
    track = db.upsert_track(META)
    assert db.record_observed_duration(track, 197.0, 3.0, -45.0) is None
    assert db.record_observed_duration(track, 193.0, 3.0, -44.1) is None  # 4 s: other threshold
    assert db.record_observed_duration(track, 192.0, 3.0, -44.3) == 192.5  # 0.2 dB apart
    metadata = db.track_metadata(track)
    assert metadata is not None
    assert metadata["observed_thresholds"] == [-45.0, -44.1, -44.3]


def test_old_observed_lengths_pair_only_with_lengths_that_do_not_depend_on_it(
    db_path: Path,
) -> None:
    db = FingerprintDatabase(db_path)
    track = db.upsert_track({**META, "observed_durations": [150.0, 180.0]})
    assert db.record_observed_duration(track, 180.5, 3.0, -44.1) is None  # threshold unknown
    assert db.record_observed_duration(track, 181.0, 3.0, None) == 180.8  # next song's start
    metadata = db.track_metadata(track)
    assert metadata is not None
    assert metadata["observed_thresholds"] == ["?", "?", -44.1, None]


def test_lengths_that_ended_at_the_next_songs_start_pair_within_the_wider_tolerance(
    db_path: Path,
) -> None:
    """George Michael Live In Paris (2026-12-06): One More Try 330.0 and 333.6 s, AudD 396 s."""
    db = FingerprintDatabase(db_path)
    old = db.upsert_track({**META, "observed_durations": [330.0]})  # before 0.13: unknown how
    assert db.record_observed_duration(old, 333.6, 3.0, None, 6.0) == 331.8
    tails = db.upsert_track({**META, "title": "Tails"})
    assert db.record_observed_duration(tails, 330.0, 3.0, None, 6.0) is None
    assert db.record_observed_duration(tails, 335.5, 3.0, None, 6.0) == 332.8
    gaps = db.upsert_track({**META, "title": "Gaps"})  # a lifted needle ends in a gap too
    assert db.record_observed_duration(gaps, 330.0, 3.0, -44.5, 6.0) is None
    assert db.record_observed_duration(gaps, 333.6, 3.0, -44.5, 6.0) is None
    far = db.upsert_track({**META, "title": "Far"})
    assert db.record_observed_duration(far, 330.0, 3.0, None, 6.0) is None
    assert db.record_observed_duration(far, 337.0, 3.0, None, 6.0) is None
