"""The play history: what the engine reports, and the store behind the provider's page."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest

from tests.test_record_context import GAP, RECORD, FakeRecords
from vinyl_recognizer.collection import CollectionStore
from vinyl_recognizer.database import FingerprintDatabase
from vinyl_recognizer.discogs import CollectionItem, DiscogsRelease, DiscogsTrack
from vinyl_recognizer.history import (
    DAY_SECONDS,
    OUTCOME_CONFIRMED,
    OUTCOME_PREDICTED,
    HistoryStore,
    PlayLog,
    PlayRecord,
    PlayUpdate,
)

if TYPE_CHECKING:
    from pathlib import Path


def _records(h: Any) -> list[PlayRecord]:
    return [p for p in h.plays if isinstance(p, PlayRecord)]


async def test_an_identified_play_is_reported_when_its_passage_closes(make_harness: Any) -> None:
    h = make_harness(durations={1: 40.0})
    await h.play(1, 40)
    assert h.plays == []  # still playing
    await h.quiet(GAP)
    (play,) = _records(h)
    assert (play.artist, play.title, play.via) == ("Artist 1", "Song 1", "AudD")
    assert play.requests == 1
    assert play.identified_after == 24.0
    assert play.started_at == h.now
    assert play.track_id is not None
    assert play.seconds >= 40


async def test_an_unrecognized_play_is_kept_unless_it_is_short(make_harness: Any) -> None:
    h = make_harness(audd_known=set())
    await h.play(5, 10)  # a needle set down and lifted: not kept
    await h.quiet(GAP)
    await h.play(6, 45)
    await h.quiet(GAP)
    (play,) = _records(h)
    assert (play.via, play.track_id, play.title) == (None, None, None)
    assert play.requests >= 1


async def test_a_play_still_running_when_the_stream_stops_is_reported(make_harness: Any) -> None:
    h = make_harness()
    await h.play(1, 30)
    h.engine.close()
    assert [p.title for p in _records(h)] == ["Song 1"]


async def test_a_prediction_is_reported_and_its_confirmation_follows(make_harness: Any) -> None:
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 40)
    await h.quiet(GAP)
    first, second = _records(h)
    assert (first.release_id, first.position) == (7, "A1")
    assert first.album == "The Record"  # the record's names, as shown
    assert (second.via, second.outcome, second.position) == ("Discogs", OUTCOME_PREDICTED, "A2")
    assert second.requests == 0
    updates = [p for p in h.plays if isinstance(p, PlayUpdate)]
    assert updates[-1].passage_id == second.passage_id
    assert updates[-1].changes["outcome"] == OUTCOME_CONFIRMED


def _play(passage: str, started: float, **kwargs: Any) -> PlayRecord:
    return PlayRecord(passage_id=passage, started_at=started, seconds=180.0, **kwargs)


def test_the_store_keeps_plays_newest_first_and_prunes_after_a_year(db_path: Path) -> None:
    store = HistoryStore(FingerprintDatabase(db_path))
    now = 2_000_000_000.0
    store.add(_play("old", now - 400 * DAY_SECONDS, title="Old"))
    store.add(_play("a", now - 60, title="A", via="Shazam", details={"passage": "a"}))
    store.add(_play("b", now - 30, title="B", via="Discogs", outcome=OUTCOME_PREDICTED))
    store.add(_play("b", now - 30, title="twice"))  # the first report stays
    store.update(PlayUpdate("b", {"outcome": OUTCOME_CONFIRMED, "passage_id": "x"}))
    assert [p["title"] for p in store.recent(before=now)] == ["B", "A", "Old"]
    assert store.recent(before=now)[0]["outcome"] == OUTCOME_CONFIRMED
    assert store.recent(before=now)[1]["details"] == {"passage": "a"}
    assert store.prune(now) == 1
    assert [p["title"] for p in store.recent(limit=1, before=now)] == ["B"]
    assert [p["title"] for p in store.recent(before=now - 45)] == ["A"]


def test_a_play_continued_after_a_quiet_moment_grows(db_path: Path) -> None:
    store = HistoryStore(FingerprintDatabase(db_path))
    now = 2_000_000_000.0
    store.add(_play("a", now - 300, title="Sense", details={"passage": "a"}))
    store.update(PlayUpdate("a", {"seconds": 190.0, "parts": ["b"]}))
    store.update(PlayUpdate("a", {"seconds": 240.0, "parts": ["c"]}))
    (play,) = store.recent(before=now)
    assert play["seconds"] == 240.0
    assert play["details"] == {"passage": "a", "parts": ["b", "c"]}
    assert store.parts("a") == ["b", "c"]
    assert store.parts("nope") == []


def test_a_play_placed_on_a_record_later_keeps_its_page(db_path: Path) -> None:
    store = HistoryStore(FingerprintDatabase(db_path))
    now = 2_000_000_000.0
    store.add(_play("a", now - 300, title="Open the Door", details={"passage": "a"}))
    link = "https://musicbrainz.org/release/x"
    store.update(
        PlayUpdate(
            "a",
            {"release_id": 5, "position": "A4", "release_link": link, "release_artist": "Otis"},
        )
    )
    (play,) = store.recent(before=now)
    assert (play["release_id"], play["position"]) == (5, "A4")
    assert play["details"] == {"passage": "a", "release_link": link, "release_artist": "Otis"}


def test_rename_keeps_the_old_name_as_an_alias(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    store = HistoryStore(db)
    track = db.upsert_track({"artist": "Nat King Cole", "title": "Memphis Blues"})
    other = db.upsert_track({"artist": "Nat King Cole", "title": "Careless Love"})
    store.add(_play("p", 1.0, track_id=track, artist="Nat King Cole", title="Memphis Blues"))
    assert db.rename_track(track, "Nat King Cole", "Careless Love") == other  # taken
    db.forget_track(other)
    assert db.rename_track(track, "Nat King Cole", "Careless Love") is None
    assert store.recent(before=2.0)[0]["title"] == "Careless Love"
    # the old name still reaches the renamed track
    assert db.upsert_track({"artist": "Nat King Cole", "title": "Memphis Blues"}) == track
    with pytest.raises(KeyError):
        db.rename_track(999, "a", "b")


def test_a_play_of_a_track_forgotten_while_it_played_is_kept_without_it(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    store = HistoryStore(db)
    track = db.upsert_track({"artist": "Bee Gees", "title": "This Is Where I Came In"})
    db.forget_track(track)  # Forget on the page while the song still played
    store.add(_play("p", 1.0, track_id=track, artist="Bee Gees", title="This Is Where I Came In"))
    (play,) = store.recent(before=2.0)
    assert play["title"] == "This Is Where I Came In"
    assert play["track_id"] is None


def test_forgetting_a_track_keeps_its_plays_in_the_history(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    store = HistoryStore(db)
    track = db.upsert_track({"artist": "A", "title": "T"})
    db.add_references(track, "p1", [(0.0, {"aa": [1]}), (6.0, {"bb": [2]})], [None, None])
    db.add_references(track, "p2", [(0.0, {"cc": [1]})], [None])
    db.set_song_start(track, "p1", 0.0)
    store.add(_play("p1", 1.0, track_id=track, title="T"))
    assert store.recent(before=2.0)[0]["learned"] is True
    (listed,) = store.tracks()
    assert (listed["kept_plays"], listed["references_count"], listed["times_played"]) == (2, 3, 1)
    assert {p["passage_id"] for p in store.track_plays(track)} == {"p1", "p2"}
    assert db.forget_passage("p1") == 2
    assert "p1" not in (db.track_metadata(track) or {}).get("song_starts", {})
    assert store.recent(before=2.0)[0]["learned"] is False
    assert db.forget_track(track) == 1
    assert store.tracks() == []
    play = store.recent(before=2.0)[0]
    assert (play["track_id"], play["title"]) == (None, "T")


def test_records_show_which_tracks_were_learned(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    collection = CollectionStore(db)
    collection.replace_collection(
        [CollectionItem(7, "Best Of", "Percy Sledge", 1987, ("Vinyl",), None, "2026-01-01")]
    )
    collection.save_tracklist(
        DiscogsRelease(
            release_id=7,
            title="Best Of",
            artist="Percy Sledge",
            year=1987,
            formats=("Vinyl",),
            cover_url=None,
            tracks=(
                DiscogsTrack("A1", "A", "Percy Sledge", "When A Man Loves A Woman", 172.0),
                DiscogsTrack("A2", "A", "Percy Sledge", "Warm And Tender Love", 160.0),
                DiscogsTrack("A3", "A", "Percy Sledge", "Walkin' In The Sun", 150.0),
                DiscogsTrack("A4", "A", "Percy Sledge", "Romeo & Juliet", 180.0),
            ),
        )
    )
    learned = db.upsert_track(
        {"artist": "Percy Sledge & Friends", "title": "When a Man Loves a Woman (Remastered)"}
    )
    # spelled differently by the service: still this record's track, but only by the same act
    walking = db.upsert_track({"artist": "Percy Sledge", "title": "Walking in the Sun"})
    db.upsert_track({"artist": "Dire Straits", "title": "Romeo and Juliet"})
    store = HistoryStore(db)
    store.add(_play("p", 5.0, track_id=learned, release_id=7, position="A1"))
    (record,) = store.records()
    assert record["title"] == "Best Of"
    first, second, third, fourth = record["tracks"]
    assert (first["learned_track_id"], first["times_played"]) == (learned, 1)
    assert (second["learned_track_id"], second["times_played"]) == (None, 0)
    assert third["learned_track_id"] == walking
    assert fourth["learned_track_id"] is None


def test_records_show_a_learned_length_when_the_record_has_none(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    collection = CollectionStore(db)
    collection.replace_collection(
        [CollectionItem(8, "Lengths", "Act", 1990, ("Vinyl",), None, "2026-01-01")]
    )
    titles = ("Printed", "Measured", "Once", "Service", "Nothing")
    collection.save_tracklist(
        DiscogsRelease(
            release_id=8,
            title="Lengths",
            artist="Act",
            year=1990,
            formats=("Vinyl",),
            cover_url=None,
            tracks=tuple(
                DiscogsTrack(f"A{i}", "A", "Act", t, 200.0 if t == "Printed" else None)
                for i, t in enumerate(titles, 1)
            ),
        )
    )
    db.upsert_track({"artist": "Act", "title": "Printed", "duration_seconds": 999.0})
    db.upsert_track(
        {
            "artist": "Act",
            "title": "Measured",
            "duration_seconds": 181.4,
            "duration_source": "observed",
            "observed_durations": [181.0, 181.8],
        }
    )
    db.upsert_track(
        {"artist": "Act", "title": "Once", "duration_seconds": 240.0, "observed_durations": [233.2]}
    )
    db.upsert_track({"artist": "Act", "title": "Service", "duration_seconds": 205.0})
    db.upsert_track({"artist": "Act", "title": "Nothing"})
    (record,) = HistoryStore(db).records()
    shown = [(t["length_seconds"], t["length_source"]) for t in record["tracks"]]
    assert shown == [
        (200.0, "record"),  # the record's own length wins
        (181.4, "measured"),
        (233.2, "measured once"),
        (205.0, "service"),
        (None, None),
    ]
    # the record's own field stays the record's: the edit dialog's tracklist is built from it
    assert [t["duration_seconds"] for t in record["tracks"]] == [200.0, None, None, None, None]


async def test_the_play_log_writes_in_order(db_path: Path) -> None:
    store = HistoryStore(FingerprintDatabase(db_path))
    log = PlayLog(store, asyncio.to_thread, logger=None, clock=lambda: 10.0)
    log.report(_play("p", 5.0, via="Discogs", outcome=OUTCOME_PREDICTED))
    log.report(PlayUpdate("p", {"outcome": OUTCOME_CONFIRMED}))
    await log.close()
    assert store.recent(before=6.0)[0]["outcome"] == OUTCOME_CONFIRMED
