"""Records from the play history (history_records.py): the order tracks were played in before."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tests.conftest import metadata_for
from vinyl_recognizer.collection import CollectionStore, RecordLookup
from vinyl_recognizer.database import FingerprintDatabase
from vinyl_recognizer.discogs import CollectionItem, DiscogsRelease, DiscogsTrack
from vinyl_recognizer.engine.record import RecordPart
from vinyl_recognizer.engine.rules import PREDICTED
from vinyl_recognizer.history import CUT_SHORT, HistoryStore, PlayRecord, PlayUpdate
from vinyl_recognizer.history_records import HISTORY_RUN_GAP_SECONDS, PlayedRecords

if TYPE_CHECKING:
    from pathlib import Path

GAP = 3
WEEK_AGO = 1_000_000.0 - 7 * 86400.0


def _played(
    db: FingerprintDatabase,
    songs: list[int | None],
    *,
    start: float = WEEK_AGO,
    gap: float = 4.0,
    seconds: float = 60.0,
    source: str | None = None,
    album: str | None = "Some Album",
    cut_short: frozenset[int] = frozenset(),
) -> float:
    """Store plays of these songs in a row (None: an unrecognized passage); return the end."""
    history = HistoryStore(db)
    at = start
    for index, song in enumerate(songs):
        track_id = db.upsert_track(metadata_for(song)) if song is not None else None
        history.add(
            PlayRecord(
                passage_id=f"p{at:.0f}",
                started_at=at,
                seconds=seconds,
                track_id=track_id,
                artist=f"Artist {song}" if song is not None else None,
                title=f"Song {song}" if song is not None else None,
                album=album,
                source=source,
                details={CUT_SHORT: index in cut_short},
            )
        )
        at += seconds + gap
    return at


def _titles(found: list[Any]) -> list[str]:
    return [t.title for t in found]


def test_a_track_is_found_on_the_side_it_was_played_on(tmp_path: Path) -> None:
    db = FingerprintDatabase(tmp_path / "fp.sqlite3")
    _played(db, [1, 2, 3])
    played = PlayedRecords(db)
    (track,) = played.find("Artist 2", "Song 2")
    assert track.guessed  # a prediction from it needs a recognition
    assert track.from_history  # not a record: never stored or shown as one
    assert (track.position, track.release_title) == ("H2", "Some Album")
    assert played.has(track.release_id)
    assert track.release_id < 0  # never a Discogs or MusicBrainz id
    assert played.following(track).title == "Song 3"  # type: ignore[union-attr]
    assert played.preceding(track).title == "Song 1"  # type: ignore[union-attr]
    assert played.track_at(track.release_id, "H3").title == "Song 3"  # type: ignore[union-attr]
    assert played.for_display(track) == track


def test_the_last_time_it_was_played_counts(tmp_path: Path) -> None:
    db = FingerprintDatabase(tmp_path / "fp.sqlite3")
    later = _played(db, [1, 2, 3])
    _played(db, [5, 2, 6], start=later + 86400.0)
    played = PlayedRecords(db)
    (track,) = played.find("Artist 2", "Song 2")
    assert played.following(track).title == "Song 6"  # type: ignore[union-attr]


def test_a_pause_another_source_or_an_unknown_track_ends_the_side(tmp_path: Path) -> None:
    db = FingerprintDatabase(tmp_path / "fp.sqlite3")
    end = _played(db, [1, 2])
    end = _played(db, [3], start=end + HISTORY_RUN_GAP_SECONDS)  # a side change
    end = _played(db, [4], start=end, source="other line-in")
    _played(db, [None, 5], start=end)
    played = PlayedRecords(db)
    (two,) = played.find("Artist 2", "Song 2")
    assert played.following(two) is None
    assert played.preceding(two).title == "Song 1"  # type: ignore[union-attr]
    assert played.find("Artist 3", "Song 3") == []  # alone on its side: nothing to predict
    assert played.find("Artist 5", "Song 5") == []  # after an unknown track
    assert played.find("Artist 9", "Song 9") == []  # never played


def test_a_play_cut_short_ends_the_side_after_it(tmp_path: Path) -> None:
    # Roger Whittaker (2026-12-24): 13 s of A6, the needle moved back to A5; A6 later played
    # in full: A5 is not "the track after A6"
    db = FingerprintDatabase(tmp_path / "fp.sqlite3")
    _played(db, [6, 5, 1, 2], cut_short=frozenset({0, 2}))
    played = PlayedRecords(db)
    assert played.find("Artist 6", "Song 6") == []  # alone on its side
    (five,) = played.find("Artist 5", "Song 5")
    assert played.preceding(five) is None
    assert played.following(five).title == "Song 1"  # type: ignore[union-attr]
    (one,) = played.find("Artist 1", "Song 1")
    assert played.following(one) is None  # cut short: what came next says nothing


def test_a_later_part_decides_whether_a_play_was_cut_short(tmp_path: Path) -> None:
    db = FingerprintDatabase(tmp_path / "fp.sqlite3")
    _played(db, [1, 2], cut_short=frozenset({0}))
    assert PlayedRecords(db).find("Artist 1", "Song 1") == []
    # its second part (after a quiet moment) ran to the song's end
    HistoryStore(db).update(PlayUpdate(f"p{WEEK_AGO:.0f}", {"parts": ["q"], CUT_SHORT: False}))
    played = PlayedRecords(db)
    (one,) = played.find("Artist 1", "Song 1")
    assert played.following(one).title == "Song 2"  # type: ignore[union-attr]


def test_one_song_in_parts_is_one_track(tmp_path: Path) -> None:
    db = FingerprintDatabase(tmp_path / "fp.sqlite3")
    _played(db, [1, 2, 2, 3])  # song 2 split by a quiet moment
    played = PlayedRecords(db)
    (two,) = played.find("Artist 2", "Song 2")
    assert played.following(two).title == "Song 3"  # type: ignore[union-attr]


async def _inline(func: Any, *args: Any) -> Any:
    return func(*args)


async def test_record_lookup_falls_back_on_the_play_history(tmp_path: Path) -> None:
    db = FingerprintDatabase(tmp_path / "fp.sqlite3")
    _played(db, [1, 2, 3])
    lookup = RecordLookup(CollectionStore(db), None, _inline, played=PlayedRecords(db))
    (two,) = await lookup.candidates("Artist 2", "Song 2")
    assert (await lookup.following(two)).title == "Song 3"  # type: ignore[union-attr]
    assert (await lookup.preceding(two)).title == "Song 1"  # type: ignore[union-attr]
    assert [t.title for t in await lookup.on_record(two.release_id, "Song 3")] == ["Song 3"]
    assert await lookup.for_display(two) == two
    assert await lookup.play_counts([two]) == {two.release_id: 0}
    assert await lookup.unconfirmed(two) is None


async def test_a_side_played_before_predicts_the_next_track(
    make_harness: Any, db_path: Path
) -> None:
    db = FingerprintDatabase(db_path)
    _played(db, [1, 2, 3])
    lookup = RecordLookup(CollectionStore(db), None, _inline, played=PlayedRecords(db))
    h = make_harness(
        records=lookup,
        audd_known={1, 2},
        durations={1: 60.0, 2: 40.0},
        check_predictions=True,
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 1)
    assert (h.published[-1]["title"], bool(h.published[-1].get(PREDICTED))) == ("Song 2", True)
    await h.play(2, 39, start=1)
    await h.quiet(GAP)
    # not a record: the play history stores no record for these plays
    assert [p.release_id for p in h.plays if hasattr(p, "release_id")] == [None, None]
    h.engine.close()


def test_a_side_without_an_album_keeps_the_album_shown(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    _played(db, [1, 2], album=None)
    (one,) = PlayedRecords(db).find("Artist 1", "Song 1")
    now = {"artist": "Artist 1", "title": "Song 1", "album": "Shown Now"}
    assert RecordPart._display(now, one)["album"] == "Shown Now"


async def test_a_record_found_beats_the_side_played_before(
    make_harness: Any, db_path: Path
) -> None:
    # song 1 is on no record: the side played before is the record in context; song 2 is on a
    # record of the collection (or a guessed one): that record is shown, not the side
    db = FingerprintDatabase(db_path)
    _played(db, [1, 3, 2])
    store = CollectionStore(db)
    store.replace_collection(
        [CollectionItem(77, "The Record", "Various", 1979, ("Vinyl", "LP"), None, "2026-01-01")]
    )
    store.save_tracklist(
        DiscogsRelease(
            77,
            "The Record",
            "Various",
            1979,
            ("Vinyl", "LP"),
            None,
            (
                DiscogsTrack("A1", "A", "Artist 2", "Song 2", 40.0),
                DiscogsTrack("A2", "A", "Artist 3", "Song 3", 30.0),
            ),
        )
    )
    lookup = RecordLookup(store, None, _inline, played=PlayedRecords(db))
    h = make_harness(
        records=lookup, audd_known={1, 2}, durations={1: 60.0, 2: 40.0}, check_predictions=True
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 40)
    assert h.published[-1]["album"] == "The Record"
    h.engine.close()


async def test_a_play_stopped_before_its_end_is_marked_cut_short(make_harness: Any) -> None:
    h = make_harness(audd_known={1, 2, 3}, durations={1: 60.0, 2: 90.0, 3: 30.0})
    await h.play(1, 60)  # to its end
    await h.quiet(GAP)
    await h.play(2, 50)  # the needle lifted 40 s before the end
    await h.quiet(GAP)
    await h.play(3, 30)
    await h.quiet(GAP)
    marks = {p.title: p.details.get(CUT_SHORT) for p in h.plays if isinstance(p, PlayRecord)}
    assert marks == {"Song 1": False, "Song 2": True, "Song 3": False}
    h.engine.close()
