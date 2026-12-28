"""Guessing a record that is not in the collection from the tracks heard (guess.py)."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from tests.conftest import metadata_for
from vinyl_recognizer.collection import CollectionStore, RecordLookup
from vinyl_recognizer.database import FingerprintDatabase
from vinyl_recognizer.discogs import (
    CollectionItem,
    DiscogsError,
    DiscogsRelease,
    DiscogsTrack,
    SearchHit,
)
from vinyl_recognizer.engine.rules import PREDICTED
from vinyl_recognizer.guess import (
    GUESS_MIN_SEARCH_INTERVAL_SECONDS,
    GUESS_SEQUENCE_GAP_SECONDS,
    DiscogsFinder,
    RecordGuesser,
    search_title,
)

if TYPE_CHECKING:
    import pytest

LOG = logging.getLogger("test.guess")
GAP = 3


def _release(
    release_id: int, title: str, sides: dict[str, list[tuple[int, float]]]
) -> DiscogsRelease:
    """Return a release whose sides hold the fake songs (song number, seconds)."""
    tracks = [
        DiscogsTrack(f"{side}{n}", side, f"Artist {song}", f"Song {song}", seconds)
        for side, songs in sides.items()
        for n, (song, seconds) in enumerate(songs, start=1)
    ]
    return DiscogsRelease(release_id, title, "Various", 1980, ("Vinyl", "LP"), None, tuple(tracks))


THE_GUESS = _release(100, "The Guess", {"A": [(1, 60.0), (2, 40.0), (3, 30.0)], "B": [(4, 50.0)]})
OTHER = _release(200, "Other", {"A": [(1, 60.0), (2, 40.0), (9, 30.0)]})
APART = _release(300, "Apart", {"A": [(5, 30.0), (1, 60.0)], "B": [(2, 40.0)]})


class FakeDiscogs:
    """Search hits and releases; counts the requests."""

    def __init__(self, releases: list[DiscogsRelease], hits: list[SearchHit] | None = None) -> None:
        """Answer every search with hits (default: every release, one master each)."""
        self.releases = {r.release_id: r for r in releases}
        self.hits = (
            hits
            if hits is not None
            else [SearchHit(r.release_id, r.release_id * 10, r.title, 5) for r in releases]
        )
        self.queries: list[str] = []
        self.artist_hits: list[SearchHit] = []  # answered to a search with the artist
        self.fetched: list[int] = []
        self.fail = False
        self.gate: asyncio.Event | None = None

    async def search_vinyl(self, query: str, artist: str | None = None) -> list[SearchHit]:
        """Return the hits (or fail), after the gate; with an artist the artist_hits."""
        self.queries.append(f"{query} [artist={artist}]" if artist else query)
        if artist:
            return self.artist_hits
        if self.gate is not None:
            await self.gate.wait()
        if self.fail:
            msg = "Discogs answered HTTP 500 for /database/search"
            raise DiscogsError(msg, 500)
        return self.hits

    async def release(self, release_id: int) -> DiscogsRelease:
        """Return one release."""
        self.fetched.append(release_id)
        return self.releases[release_id]


class Clock:
    """A monotonic clock the test moves."""

    def __init__(self) -> None:
        """Start at 1000 s."""
        self.now = 1000.0

    def __call__(self) -> float:
        """Return the time."""
        return self.now


def _guesser(client: FakeDiscogs, clock: Clock | None = None) -> tuple[RecordGuesser, list[int]]:
    ready: list[int] = []
    guesser = RecordGuesser(
        DiscogsFinder(client),  # type: ignore[arg-type]
        LOG,
        on_ready=lambda: ready.append(1),
        clock=clock or Clock(),
    )
    return guesser, ready


async def _settle(guesser: RecordGuesser) -> None:
    task = guesser._task
    if task is not None:
        await task


def test_search_titles_lose_edition_words() -> None:
    assert search_title("Brothers In Arms (Remastered 1996)") == "Brothers In Arms"
    assert search_title("Walk Of Life - 2008 Remaster") == "Walk Of Life"
    right_quote = "\N{RIGHT SINGLE QUOTATION MARK}"
    assert search_title(f"Tomorrow{right_quote}s Gonna Be") == "Tomorrow's Gonna Be"
    # a live track stays a live track
    assert search_title("Live And Let Die (Live)") == "Live And Let Die (Live)"


async def test_one_unknown_track_searches_nothing() -> None:
    client = FakeDiscogs([THE_GUESS])
    guesser, _ = _guesser(client)
    guesser.heard_track("Artist 1", "Song 1")
    await _settle(guesser)
    assert client.queries == []


async def test_two_tracks_in_a_row_find_the_record_with_both_titles() -> None:
    client = FakeDiscogs([THE_GUESS, OTHER, APART])
    guesser, ready = _guesser(client)
    guesser.heard_track("Artist 1", "Song 1")
    guesser.heard_track("Artist 2", "Song 2")
    guesser.heard_track("Artist 2", "Song 2")  # the same passage looked up again: no new search
    await _settle(guesser)
    assert client.queries == ["Song 1 Song 2"]
    assert ready == [1]
    found = guesser.lookup("Artist 2", "Song 2")
    # both records have songs 1, 2 consecutively; "Apart" has them on two sides
    assert sorted((t.release_title, t.position) for t in found) == [
        ("Other", "A2"),
        ("The Guess", "A2"),
    ]
    assert all(t.guessed for t in found)
    assert not guesser.has(300)


async def test_one_tracklist_per_master() -> None:
    hits = [SearchHit(100, 7, "The Guess", 5), SearchHit(101, 7, "The Guess (reissue)", 1)]
    client = FakeDiscogs([THE_GUESS], hits)
    guesser, _ = _guesser(client)
    guesser.heard_track("Artist 1", "Song 1")
    guesser.heard_track("Artist 2", "Song 2")
    await _settle(guesser)
    assert client.fetched == [100]


async def test_the_next_track_keeps_the_records_it_follows_on_and_trusts_the_last_one() -> None:
    client = FakeDiscogs([THE_GUESS, OTHER])
    guesser, _ = _guesser(client)
    guesser.heard_track("Artist 1", "Song 1")
    guesser.heard_track("Artist 2", "Song 2")
    await _settle(guesser)
    second = guesser.lookup("Artist 2", "Song 2")
    predicted = {guesser.following(t).title for t in second}  # type: ignore[union-attr]
    assert predicted == {"Song 3", "Song 9"}  # the records disagree: no prediction yet
    guesser.heard_track("Artist 3", "Song 3")
    assert not guesser.has(200)
    [third] = guesser.lookup("Artist 3", "Song 3")
    assert (third.release_title, third.position, third.guessed) == ("The Guess", "A3", False)
    # the side's last track: the next side waits; the record goes on with side B
    assert guesser.following(third) is None
    guesser.heard_track("Artist 4", "Song 4")
    assert guesser.lookup("Artist 4", "Song 4")[0].position == "B1"


async def test_a_track_on_none_of_the_records_searches_again() -> None:
    clock = Clock()
    client = FakeDiscogs([THE_GUESS])
    guesser, _ = _guesser(client, clock)
    guesser.heard_track("Artist 1", "Song 1")
    guesser.heard_track("Artist 2", "Song 2")
    await _settle(guesser)
    clock.now += GUESS_MIN_SEARCH_INTERVAL_SECONDS
    guesser.heard_track("Artist 7", "Song 7")
    await _settle(guesser)
    # no record has song 7 after song 2: the titles are searched with the artist as well, then
    # the newest titles alone (song 1 may be another record's)
    assert client.queries == [
        "Song 1 Song 2",
        "Song 1 Song 2 Song 7",
        "Song 1 Song 2 Song 7 [artist=Artist 7]",
        "Song 2 Song 7",
        "Song 2 Song 7 [artist=Artist 7]",
    ]
    assert guesser.lookup("Artist 7", "Song 7") == []


async def test_searches_are_spaced() -> None:
    clock = Clock()
    client = FakeDiscogs([])
    guesser, _ = _guesser(client, clock)
    guesser.heard_track("Artist 1", "Song 1")
    guesser.heard_track("Artist 2", "Song 2")
    await _settle(guesser)
    guesser.heard_track("Artist 3", "Song 3")  # nothing found, but too soon for another search
    await _settle(guesser)
    assert client.queries == ["Song 1 Song 2", "Song 1 Song 2 [artist=Artist 2]"]  # one search


async def test_a_long_pause_starts_a_new_sequence() -> None:
    clock = Clock()
    client = FakeDiscogs([THE_GUESS])
    guesser, _ = _guesser(client, clock)
    guesser.heard_track("Artist 1", "Song 1")
    clock.now += GUESS_SEQUENCE_GAP_SECONDS + 1
    guesser.heard_track("Artist 2", "Song 2")
    await _settle(guesser)
    assert client.queries == []


async def test_a_collection_record_ends_the_guess() -> None:
    client = FakeDiscogs([THE_GUESS])
    guesser, _ = _guesser(client)
    guesser.heard_track("Artist 1", "Song 1")
    guesser.heard_track("Artist 2", "Song 2")
    await _settle(guesser)
    guesser.note_known()
    assert not guesser.has(100)


async def test_a_closed_guess_goes_on_and_another_record_shows_again() -> None:
    clock = Clock()
    client = FakeDiscogs([THE_GUESS, APART])
    guesser, _ = _guesser(client, clock)
    guesser.heard_track("Artist 1", "Song 1")
    guesser.heard_track("Artist 2", "Song 2")
    await _settle(guesser)
    assert guesser.view() is not None
    guesser.hide()
    assert guesser.view() is None
    assert guesser.has(100)  # the guess itself goes on
    guesser.note_known()  # one of the user's own records played
    clock.now += GUESS_MIN_SEARCH_INTERVAL_SECONDS + 1
    guesser.heard_track("Artist 5", "Song 5")
    guesser.heard_track("Artist 1", "Song 1")
    await _settle(guesser)
    view = guesser.view()
    assert view is not None
    assert [c["release_id"] for c in view["candidates"]] == [300]


async def test_tracks_heard_during_the_search_must_fit_too() -> None:
    client = FakeDiscogs([THE_GUESS, OTHER])
    client.gate = asyncio.Event()
    guesser, _ = _guesser(client)
    guesser.heard_track("Artist 1", "Song 1")
    guesser.heard_track("Artist 2", "Song 2")
    await asyncio.sleep(0)
    guesser.heard_track("Artist 3", "Song 3")
    client.gate.set()
    await _settle(guesser)
    assert guesser.has(100)
    assert not guesser.has(200)


async def test_a_failed_search_guesses_nothing(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    client = FakeDiscogs([THE_GUESS])
    client.fail = True
    guesser, ready = _guesser(client)
    guesser.heard_track("Artist 1", "Song 1")
    guesser.heard_track("Artist 2", "Song 2")
    await _settle(guesser)
    assert ready == []
    assert any("Discogs search failed" in r.getMessage() for r in caplog.records)


async def _inline(func: Any, *args: Any) -> Any:
    return func(*args)


async def test_record_lookup_answers_guessed_records(tmp_path: Any) -> None:
    db = FingerprintDatabase(tmp_path / "fp.sqlite3")
    client = FakeDiscogs([THE_GUESS, OTHER])
    guesser, _ = _guesser(client)
    lookup = RecordLookup(CollectionStore(db), None, _inline, guesser=guesser)
    assert await lookup.candidates("Artist 1", "Song 1") == []
    assert await lookup.candidates("Artist 2", "Song 2") == []  # the search runs now
    await _settle(guesser)
    found = await lookup.candidates("Artist 2", "Song 2")
    assert {t.release_id for t in found} == {100, 200}
    guess = next(t for t in found if t.release_id == 100)
    assert (await lookup.following(guess)).title == "Song 3"  # type: ignore[union-attr]
    assert (await lookup.preceding(guess)).title == "Song 1"  # type: ignore[union-attr]
    assert (await lookup.track_at(100, "B1")).title == "Song 4"  # type: ignore[union-attr]
    assert await lookup.for_display(guess) == guess
    assert await lookup.play_counts(found) == {100: 5, 200: 5}  # Discogs "have"
    assert await lookup.unconfirmed(guess) is None


async def test_a_guess_that_is_in_the_collection_unread_is_the_users_record(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """The 0.2.6 port (2026-12-25): a record filed under another act is not read by artist."""
    caplog.set_level(logging.INFO)
    db = FingerprintDatabase(tmp_path / "fp.sqlite3")
    store = CollectionStore(db)
    # filed under another act than its songs' (Barry White's Love's Theme, credited to the Love
    # Unlimited Orchestra): the user's pressing is in the collection list, its tracklist unread
    found = DiscogsRelease(
        100, "The Guess", "Band Leader", 1979, ("Vinyl",), None, THE_GUESS.tracks
    )
    own = DiscogsRelease(101, "The Guess", "Band Leader", 1979, ("Vinyl",), None, THE_GUESS.tracks)
    store.replace_collection(
        [CollectionItem(101, "The Guess", "Band Leader", 1979, ("Vinyl", "LP"), None, "2026-12-01")]
    )
    client = FakeDiscogs([found, OTHER, own], hits=[SearchHit(100, 1000, "The Guess", 5)])
    guesser, ready = _guesser(client)
    lookup = RecordLookup(store, client, _inline, guesser=guesser)  # type: ignore[arg-type]
    assert await lookup.candidates("Artist 1", "Song 1") == []
    assert await lookup.candidates("Artist 2", "Song 2") == []  # the search runs now
    await _settle(guesser)
    assert ready == [1]
    assert 101 in client.fetched  # the user's own pressing, read once
    (track,) = await lookup.candidates("Artist 2", "Song 2")
    assert (track.release_id, track.position, track.guessed) == (101, "A2", False)
    assert guesser.view() is None  # no guess card for a record the user has
    assert any("is in your collection" in r.getMessage() for r in caplog.records)


async def test_a_guess_whose_titles_are_not_on_the_users_copy_stays_a_guess(
    tmp_path: Any,
) -> None:
    db = FingerprintDatabase(tmp_path / "fp.sqlite3")
    store = CollectionStore(db)
    found = DiscogsRelease(
        100, "The Guess", "Band Leader", 1979, ("Vinyl",), None, THE_GUESS.tracks
    )
    # the user's copy of the same name holds other songs: the heard ones are not on it
    own = DiscogsRelease(101, "The Guess", "Band Leader", 1979, ("Vinyl",), None, OTHER.tracks[2:])
    store.replace_collection(
        [CollectionItem(101, "The Guess", "Band Leader", 1979, ("Vinyl", "LP"), None, "2026-12-01")]
    )
    client = FakeDiscogs([found, own], hits=[SearchHit(100, 1000, "The Guess", 5)])
    guesser, _ = _guesser(client)
    lookup = RecordLookup(store, client, _inline, guesser=guesser)  # type: ignore[arg-type]
    await lookup.candidates("Artist 1", "Song 1")
    await lookup.candidates("Artist 2", "Song 2")
    await _settle(guesser)
    tracks = await lookup.candidates("Artist 2", "Song 2")
    assert [(t.release_id, t.guessed) for t in tracks] == [(100, True)]


# ------------------------------------------------------------------------- with the engine


def _engine_with_guess(make_harness: Any, tmp_path: Any, **kwargs: Any) -> tuple[Any, FakeDiscogs]:
    # "The Guess" is owned by more Discogs users than "Other"
    client = FakeDiscogs(
        [THE_GUESS, OTHER], [SearchHit(100, 1000, "The Guess", 9), SearchHit(200, 2000, "Other", 2)]
    )
    guesser = RecordGuesser(DiscogsFinder(client), LOG)  # type: ignore[arg-type]
    db = FingerprintDatabase(tmp_path / "records.sqlite3")
    lookup = RecordLookup(CollectionStore(db), None, _inline, guesser=guesser)
    h = make_harness(records=lookup, **kwargs)
    guesser._on_ready = h.engine.records_changed
    return h, client


def _titles(h: Any) -> list[tuple[str, bool]]:
    return [(m["title"], bool(m.get(PREDICTED))) for m in h.published]


async def test_a_guessed_record_shows_its_names_and_predicts_the_next_track(
    make_harness: Any, tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h, client = _engine_with_guess(
        make_harness, tmp_path, audd_known={1, 2, 3}, durations={1: 60.0, 2: 40.0, 3: 30.0}
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 40)
    assert client.queries == ["Song 1 Song 2"]
    # two records fit after songs 1 and 2: the one most owned on Discogs is shown
    assert h.published[-1]["album"] == "The Guess"
    assert any("the most common guess" in r.getMessage() for r in caplog.records)
    await h.quiet(GAP)
    await h.play(3, 1)
    # the records disagree on what follows song 2: no prediction, song 3 is recognized
    assert ("Song 3", True) not in _titles(h)
    await h.play(3, 29, start=1)
    assert h.published[-1]["album"] == "The Guess"
    assert any("dropped 1 other record" in r.getMessage() for r in caplog.records)
    await h.quiet(GAP)
    await h.play(4, 1)
    # song 3 was the side's last track: side B waits for a recognition
    assert ("Song 4", True) not in _titles(h)
    h.engine.close()


async def test_a_prediction_from_a_guessed_record_needs_a_recognition(
    make_harness: Any, tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    client = FakeDiscogs([THE_GUESS])
    guesser = RecordGuesser(DiscogsFinder(client), LOG)  # type: ignore[arg-type]
    db = FingerprintDatabase(tmp_path / "records.sqlite3")
    lookup = RecordLookup(CollectionStore(db), None, _inline, guesser=guesser)
    # AudD knows songs 1 and 2 only: song 3 plays exactly its length, but nobody names it
    h = make_harness(records=lookup, audd_known={1, 2}, durations={1: 60.0, 2: 40.0})
    guesser._on_ready = h.engine.records_changed
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 40)
    assert h.published[-1]["album"] == "The Guess"
    await h.quiet(GAP)
    await h.play(3, 1)
    assert _titles(h)[-1] == ("Song 3", True)  # predicted from the guessed record
    third = h.engine.passage.id
    await h.play(3, 29, start=1)
    await h.quiet(GAP)
    assert third not in [p for _, p in h.references()]  # its length alone confirmed nothing
    assert any("confirmed only by a recognition" in r.getMessage() for r in caplog.records)
    h.engine.close()


async def test_a_confirmed_guessed_prediction_is_learned(
    make_harness: Any, tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    client = FakeDiscogs([THE_GUESS])
    guesser = RecordGuesser(DiscogsFinder(client), LOG)  # type: ignore[arg-type]
    db = FingerprintDatabase(tmp_path / "records.sqlite3")
    lookup = RecordLookup(CollectionStore(db), None, _inline, guesser=guesser)
    h = make_harness(records=lookup, audd_known={1, 2, 3}, durations={1: 60.0, 2: 40.0})
    guesser._on_ready = h.engine.records_changed
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 40)
    await h.quiet(GAP)
    await h.play(3, 30)
    third = h.engine.passage.id
    await h.quiet(GAP)
    assert third in [p for _, p in h.references()]  # AudD named it once: learned
    assert 3 in {c // 1000 for call in h.audd_calls for c in call if c}
    h.engine.close()


def test_metadata_helper_names_match_the_fake_records() -> None:
    assert metadata_for(2)["title"] == THE_GUESS.tracks[1].title


async def test_titles_that_find_no_record_in_order_are_searched_with_the_artist() -> None:
    # Tom Odell, 2026-12-17: "Another Love I Know" found 100 records, none of them Long Way Down
    client = FakeDiscogs([APART, THE_GUESS], hits=[SearchHit(300, 3000, "Apart", 900)])
    client.artist_hits = [SearchHit(300, 3000, "Apart", 900), SearchHit(100, 1000, "Guess", 5)]
    found = await DiscogsFinder(client).find([("Artist 1", "Song 1"), ("Artist 1", "Song 2")])  # type: ignore[arg-type]
    assert client.queries == ["Song 1 Song 2", "Song 1 Song 2 [artist=Artist 1]"]
    assert [f.release.release_id for f in found] == [300, 100]
    assert client.fetched == [300, 100]  # a master read once
    # titles that find the record in order: no second search (compilations: "Various")
    client = FakeDiscogs([THE_GUESS])
    await DiscogsFinder(client).find([("Artist 1", "Song 1"), ("Artist 2", "Song 2")])  # type: ignore[arg-type]
    assert client.queries == ["Song 1 Song 2"]


BOX = _release(400, "The Box", {"A": [(1, 60.0), (2, 40.0), (3, 30.0)], "B": [(8, 50.0)]})


async def test_the_newest_titles_find_the_record_after_a_record_change() -> None:
    clock = Clock()
    client = FakeDiscogs([THE_GUESS])
    guesser, ready = _guesser(client, clock)
    guesser.heard_track("Artist 8", "Song 8")  # the last track of the record before
    guesser.heard_track("Artist 1", "Song 1")
    await _settle(guesser)
    clock.now += GUESS_MIN_SEARCH_INTERVAL_SECONDS
    guesser.heard_track("Artist 2", "Song 2")
    await _settle(guesser)
    assert client.queries[-1] == "Song 1 Song 2"  # all three found nothing; the newest two did
    assert [(t.release_title, t.position) for t in guesser.lookup("Artist 2", "Song 2")] == [
        ("The Guess", "A2")
    ]
    assert ready


async def test_agreed_only_when_every_guessed_record_has_the_track_next() -> None:
    client = FakeDiscogs([THE_GUESS, BOX])
    guesser, _ = _guesser(client)
    guesser.heard_track("Artist 1", "Song 1")
    guesser.heard_track("Artist 2", "Song 2")
    await _settle(guesser)
    following = [guesser.following(t) for t in guesser.lookup("Artist 2", "Song 2")]
    assert {t.title for t in following if t is not None} == {"Song 3"}
    assert all(guesser.agreed(t) for t in following if t is not None)

    client = FakeDiscogs([THE_GUESS, OTHER])
    guesser, _ = _guesser(client)
    guesser.heard_track("Artist 1", "Song 1")
    guesser.heard_track("Artist 2", "Song 2")
    await _settle(guesser)
    following = [guesser.following(t) for t in guesser.lookup("Artist 2", "Song 2")]
    assert not any(guesser.agreed(t) for t in following if t is not None)  # Song 3 vs Song 9


async def test_the_likeliest_record_comes_first() -> None:
    # the album over box sets numbered per disc, then the most common, then the fewest tracks
    boxed = DiscogsRelease(
        500,
        "The Box",
        "Various",
        1990,
        ("CD",),
        None,
        tuple(
            DiscogsTrack(f"1-{n}", "1", f"Artist {song}", f"Song {song}", 30.0)
            for n, song in enumerate([1, 2, 3], start=1)
        ),
    )
    long_one = _release(
        600, "Long One", {"A": [(1, 60.0), (2, 40.0), (3, 30.0), (5, 1.0), (6, 1.0)]}
    )
    hits = [
        SearchHit(500, 5000, "The Box", 50),  # the most common, but numbered per disc
        SearchHit(600, 6000, "Long One", 3),
        SearchHit(100, 1000, "The Guess", 3),  # as common as Long One, fewer tracks
        SearchHit(200, 2000, "Other", 9),
    ]
    client = FakeDiscogs([boxed, long_one, THE_GUESS, OTHER], hits)
    guesser, _ = _guesser(client)
    guesser.heard_track("Artist 1", "Song 1")
    guesser.heard_track("Artist 2", "Song 2")
    await _settle(guesser)
    view = guesser.view()
    assert view is not None
    assert [c["release_id"] for c in view["candidates"]] == [200, 100, 600, 500]
    assert [t.release_id for t in guesser.lookup("Artist 2", "Song 2")] == [200, 100, 600, 500]
