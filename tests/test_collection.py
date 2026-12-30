"""The cached Discogs collection: daily sync, matching identified tracks, next track on a side."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING, Any

from vinyl_recognizer.collection import (
    RESYNC_MIN_AGE_SECONDS,
    CollectionStore,
    RecordLookup,
    UnconfirmedPlay,
    close_title,
    refresh_for_display,
    resync_for_unknown,
    same_artist,
    same_main_title,
    similar_title,
    sync_collection,
)
from vinyl_recognizer.database import FingerprintDatabase
from vinyl_recognizer.discogs import CollectionItem, DiscogsError, DiscogsRelease, DiscogsTrack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


def _item(release_id: int, title: str = "LP", added: str = "2026-01-01") -> CollectionItem:
    return CollectionItem(release_id, title, "Various", 1979, ("Vinyl", "LP"), None, added)


def _release(release_id: int, *tracks: tuple[str, str, str, float | None]) -> DiscogsRelease:
    return DiscogsRelease(
        release_id=release_id,
        title=f"Release {release_id}",
        artist="Various",
        year=1979,
        formats=("Vinyl", "LP"),
        cover_url=f"https://example.invalid/{release_id}.jpg",
        tracks=tuple(
            DiscogsTrack(position, position[:1] if position[:1].isalpha() else "", a, t, d)
            for position, a, t, d in tracks
        ),
    )


RELEASES = {
    1: _release(
        1,
        ("A1", "Richard Kerr", "Somewhere In The Night", 215.0),
        ("A2", "Peabo Bryson & Roberta Flack", "Tonight, I Celebrate My Love", 212.0),
        ("B1", "Peter Sarstedt", "Love Among The Ruins", 200.0),
    ),
    2: _release(2, ("A1", "Barry White", "You See The Trouble With Me", 300.0)),
    3: _release(3, ("A1", "Barry White", "You See The Trouble With Me (Single Version)", 200.0)),
    4: _release(
        4,
        ("A3", "Dire Straits", "Romeo & Juliet", 360.0),
        ("C2", "Nat King Cole", "Walking My Baby Back Home", None),
        ("D1", "Mark Knopfler", "Going Home (Theme From The Local Hero)", 301.0),
    ),
}


class FakeClient:
    """A Discogs client that counts requests and can fail on chosen releases."""

    def __init__(self, items: list[CollectionItem], fail: dict[int, int] | None = None) -> None:
        """Serve items as the collection; fail maps a release id to an HTTP status."""
        self.items = items
        self.fail = fail or {}
        self.requests: list[str] = []

    async def username(self) -> str:
        """Return the token's account."""
        self.requests.append("identity")
        return "me"

    async def collection(self, username: str) -> AsyncIterator[CollectionItem]:
        """Yield the collection."""
        self.requests.append(f"collection {username}")
        for item in self.items:
            yield item

    async def release(self, release_id: int) -> DiscogsRelease:
        """Return a release, or fail as configured."""
        self.requests.append(f"release {release_id}")
        if release_id in self.fail:
            msg = "Discogs answered HTTP"
            raise DiscogsError(msg, self.fail[release_id])
        return RELEASES[release_id]


async def _inline(func: Any, *args: Any, **kwargs: Any) -> Any:
    return func(*args, **kwargs)


def _sync(client: FakeClient, store: CollectionStore, today: str, user: str | None = None) -> Any:
    return asyncio.run(sync_collection(client, store, user, today, _inline))  # type: ignore[arg-type]


def _sync_all(
    client: FakeClient, store: CollectionStore, today: str, user: str | None = None
) -> Any:
    """Sync, then read every tracklist (as the songs of every record would, one by one)."""
    result = _sync(client, store, today, user)
    for release_id in store.releases_without_tracklist():
        store.save_tracklist(asyncio.run(client.release(release_id)))
    return result


def test_sync_once_a_day_reads_the_list_only(db_path: Path) -> None:
    # no tracklist sweep (the catalog's rule against library sweeps, 2026-12-25)
    store = CollectionStore(FingerprintDatabase(db_path))
    client = FakeClient([_item(1), _item(2)])
    result = _sync(client, store, "2026-12-10")
    assert (result.releases, result.added, result.tracklists, result.error) == (2, 2, 0, None)
    assert client.requests == ["identity", "collection me"]
    assert store.counts() == (2, 0)

    client.requests.clear()
    assert _sync(client, store, "2026-12-10").skipped
    assert client.requests == []  # a restart on the same day asks Discogs nothing

    client.items = [_item(2), _item(3)]  # 1 sold, 3 bought
    client.requests.clear()
    result = _sync(client, store, "2026-12-11")
    assert (result.added, result.removed, result.tracklists) == (1, 1, 0)
    assert client.requests == ["identity", "collection me"]


def _lookup(client: FakeClient, store: CollectionStore) -> RecordLookup:
    return RecordLookup(store, client, _inline)  # type: ignore[arg-type]


def _artist_item(release_id: int, artist: str, added: str = "2026-01-01") -> CollectionItem:
    return CollectionItem(release_id, "LP", artist, 1979, ("Vinyl", "LP"), None, added)


def test_a_song_reads_its_acts_tracklists_just_in_time(db_path: Path) -> None:
    store = CollectionStore(FingerprintDatabase(db_path))
    client = FakeClient(
        [
            _artist_item(1, "Richard Kerr"),
            _artist_item(2, "Barry White"),
            _artist_item(3, "Barry White"),
        ]
    )
    _sync(client, store, "2026-12-10")
    client.requests.clear()
    lookup = _lookup(client, store)
    found = asyncio.run(lookup.candidates("Barry White", "You See The Trouble With Me"))
    assert {t.release_id for t in found} == {2, 3}
    assert sorted(client.requests) == ["release 2", "release 3"]  # only Barry White's records
    client.requests.clear()
    asyncio.run(lookup.candidates("Barry White", "You See The Trouble With Me"))
    assert client.requests == []  # each tracklist once
    asyncio.run(lookup.candidates("Someone Else", "Unknown Song"))
    assert client.requests == []  # no record by that act, no compilation: nothing to read


def test_a_song_found_on_one_record_reads_its_acts_other_records(db_path: Path) -> None:
    # Jim Croce 2026-12-30: Operator was on Time In A Bottle (read) and The Definitive Croce (not
    # read); placed on the first only, its next tracks were predicted from the wrong record
    store = CollectionStore(FingerprintDatabase(db_path))
    client = FakeClient([_item(1), _artist_item(2, "Barry White"), _artist_item(3, "Barry White")])
    _sync(client, store, "2026-12-10")
    store.save_tracklist(RELEASES[2])  # read earlier, by another song
    client.requests.clear()
    lookup = _lookup(client, store)
    found = asyncio.run(lookup.candidates("Barry White", "You See The Trouble With Me"))
    assert {t.release_id for t in found} == {2, 3}
    assert client.requests == ["release 3"]  # the act's other record, not the compilation
    client.requests.clear()
    asyncio.run(lookup.candidates("Barry White", "You See The Trouble With Me"))
    assert client.requests == []  # each tracklist once


def test_a_song_on_no_record_of_its_act_reads_compilations(db_path: Path) -> None:
    store = CollectionStore(FingerprintDatabase(db_path))
    client = FakeClient([_item(1), _artist_item(2, "Barry White")])  # 1: "Various"
    _sync(client, store, "2026-12-10")
    client.requests.clear()
    found = asyncio.run(_lookup(client, store).candidates("Peter Sarstedt", "Love Among The Ruins"))
    assert [(t.release_id, t.position) for t in found] == [(1, "B1")]
    assert client.requests == ["release 1"]


def test_a_failed_tracklist_is_read_at_the_next_song(db_path: Path) -> None:
    store = CollectionStore(FingerprintDatabase(db_path))
    client = FakeClient([_artist_item(2, "Barry White")], fail={2: 500})
    _sync(client, store, "2026-12-10")
    lookup = _lookup(client, store)
    assert asyncio.run(lookup.candidates("Barry White", "You See The Trouble With Me")) == []
    client.fail = {}
    assert asyncio.run(lookup.candidates("Barry White", "You See The Trouble With Me"))


def test_a_release_gone_from_discogs_is_not_asked_again(db_path: Path) -> None:
    store = CollectionStore(FingerprintDatabase(db_path))
    client = FakeClient([_artist_item(2, "Barry White")], fail={2: 404})
    _sync(client, store, "2026-12-10")
    asyncio.run(_lookup(client, store).candidates("Barry White", "Anything"))
    assert store.releases_without_tracklist() == []


def test_another_account_starts_over(db_path: Path) -> None:
    store = CollectionStore(FingerprintDatabase(db_path))
    _sync_all(FakeClient([_item(1)]), store, "2026-12-10")
    other = FakeClient([_item(2)])
    result = _sync(other, store, "2026-12-10", user="friend")
    assert not result.skipped
    assert other.requests == ["collection friend"]
    assert store.counts() == (1, 0)


def test_find_tracks_by_title_and_any_credited_artist(db_path: Path) -> None:
    store = CollectionStore(FingerprintDatabase(db_path))
    _sync_all(FakeClient([_item(1), _item(2), _item(3)]), store, "2026-12-10")
    found = store.find_tracks("Peabo Bryson", "Tonight I Celebrate My Love")
    assert [(t.release_id, t.position) for t in found] == [(1, "A2")]
    # another act with the same title: the user's record still counts (a cover, karaoke)
    found = store.find_tracks("Someone Else", "Tonight, I Celebrate My Love (Karaoke Version)")
    assert [(t.release_id, t.position) for t in found] == [(1, "A2")]
    assert store.find_tracks("Peabo Bryson", "Another Song") == []
    # ... unless the lengths say it is another song by that name (Tom Odell's "Hold Me", 189 s,
    # is not Fleetwood Mac's, 225 s); a length within 15 s, or none known, still counts
    karaoke = "Tonight, I Celebrate My Love (Karaoke Version)"
    assert store.find_tracks("Someone Else", karaoke, 212.0 - 40) == []
    assert len(store.find_tracks("Someone Else", karaoke, 212.0 + 10)) == 1
    assert len(store.find_tracks("Someone Else", karaoke, None)) == 1
    # the same act is never judged by length (another edit, a live version)
    assert len(store.find_tracks("Peabo Bryson", "Tonight I Celebrate My Love", 100.0)) == 1
    # not when this act has a record of its own in the collection (its own record plays)
    assert store.find_tracks("Barry White", "Tonight I Celebrate My Love") == []
    assert same_artist("The Love Unlimited Orchestra", "Love Unlimited Orchestra")
    # an edition suffix is ignored: the album and the single both match (two records)
    found = store.find_tracks("Barry White", "You See The Trouble With Me")
    assert {(t.release_id, t.duration_seconds) for t in found} == {(2, 300.0), (3, 200.0)}


def test_next_on_side_stops_at_the_end_of_a_side(db_path: Path) -> None:
    store = CollectionStore(FingerprintDatabase(db_path))
    _sync_all(FakeClient([_item(1)]), store, "2026-12-10")
    first, second, b1 = store.tracklist(1)
    following = store.next_on_side(first)
    assert following is not None
    assert following.title == second.title
    assert store.next_on_side(second) is None  # B1 is on the other side
    assert store.next_on_side(b1) is None
    assert b1.cover_url == "https://example.invalid/1.jpg"


def test_same_artist_is_lenient_about_credits() -> None:
    assert same_artist("Peabo Bryson & Roberta Flack", "Roberta Flack")
    assert same_artist("Simon & Garfunkel", "simon and garfunkel")
    assert same_artist('Nat "King" Cole', "Nat King Cole")
    assert not same_artist("Barry White", "Barry Manilow")
    # Discogs credits with commas (Now That's What I Call Christmas, 2026-12-17)
    assert same_artist("Bing Crosby & David Bowie", "Bing Crosby, David Bowie")
    assert same_artist(
        "John Lennon, The Harlem Community Choir, The Plastic Ono Band & Yoko Ono",
        "John Lennon, The Plastic Ono Band, Yoko Ono & The Harlem Community Choir",
    )
    assert not same_artist("", "Barry White")


def test_a_leaders_band_is_the_leader() -> None:
    # Shazam's "Nat King Cole" for Discogs' "The Nat King Cole Trio" (2026-12-29: a needle drop in
    # B3 found the track on none of the records, and a guessed record was shown instead)
    assert same_artist('Nat "King" Cole', "The Nat King Cole Trio")
    assert same_artist("Nat King Cole Quartet", "Nat King Cole")
    assert same_artist("The Love Unlimited Orchestra", "Love Unlimited")
    assert same_artist("Nat 'King' Cole And His Trio", "Nat King Cole")
    # "... And His Orchestra" is no act of its own
    assert not same_artist("Mantovani And His Orchestra", "Leon Young And His Orchestra")
    assert not same_artist("Nat King Cole Trio", "Oscar Peterson Trio")
    assert not same_artist("Roger Whittaker", "Cat Stevens")


def test_refresh_for_display_after_six_hours(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    store = CollectionStore(db)
    client = FakeClient([_item(1)])
    _sync_all(client, store, "2026-12-10")
    client.requests.clear()
    assert asyncio.run(refresh_for_display(client, store, 1, _inline))  # type: ignore[arg-type]
    assert client.requests == []  # fresh
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("UPDATE discogs_releases SET tracks_fetched_at=datetime('now', '-7 hours')")
    assert asyncio.run(refresh_for_display(client, store, 1, _inline))  # type: ignore[arg-type]
    assert client.requests == ["release 1"]
    assert (store.tracklist_age_hours(1) or 99) < 1
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("UPDATE discogs_releases SET tracks_fetched_at=datetime('now', '-7 hours')")
    client.fail = {1: 503}
    assert not asyncio.run(refresh_for_display(client, store, 1, _inline))  # type: ignore[arg-type]


def test_a_record_removed_from_the_collection_is_never_fetched_again(db_path: Path) -> None:
    # a play of it is still in the history (2026-12-11: the Played page failed on a foreign key)
    store = CollectionStore(FingerprintDatabase(db_path))
    client = FakeClient([_item(1)])
    _sync_all(client, store, "2026-12-10")
    client.items = []
    _sync_all(client, store, "2026-12-11")
    client.requests.clear()
    assert not asyncio.run(refresh_for_display(client, store, 1, _inline))  # type: ignore[arg-type]
    assert client.requests == []


def test_clear_forgets_everything(db_path: Path) -> None:
    store = CollectionStore(FingerprintDatabase(db_path))
    _sync_all(FakeClient([_item(1)]), store, "2026-12-10")
    store.clear()
    assert store.counts() == (0, 0)
    assert store.state() == {}


def test_an_unconfirmed_play_is_kept_apart_from_the_sync_state(db_path: Path) -> None:
    store = CollectionStore(FingerprintDatabase(db_path))
    _sync_all(FakeClient([_item(1)]), store, "2026-12-10")
    track = store.tracklist(1)[2]
    assert store.unconfirmed_play(track) is None
    play = UnconfirmedPlay(170.0, -45.0, [(24.0, {"0123456789abcdef0000": [3, 9]})])
    store.keep_unconfirmed_play(track, play)
    assert store.unconfirmed_play(track) == play
    assert store.unconfirmed_play(store.tracklist(1)[1]) is None
    assert set(store.state()) == {"username", "synced_on", "list_read_at"}  # not read by the sync
    store.keep_unconfirmed_play(track, None)
    assert store.unconfirmed_play(track) is None


def test_similar_titles_within_a_record() -> None:
    for service, record in [
        ("Father Figure - Live", "Father Figure"),
        ("Dark End of the Street", "The Dark End Of The Street"),
        ("(I Love You) For Sentimental Reasons", "For Sentimental Reasons"),
        ("Just Out of Reach", "Just Out Of Reach (Of My Two Empty Arms)"),
        ("The Battle of the Blue and the Grey (2012 Remaster)", "The Battle Of Blue And Grey"),
        ("Could It Be", "Could It Be I'm In Love"),
        ("Bye Bye Love - The Everly Brothers", "Bye Bye Love"),
    ]:
        assert similar_title(service, record), (service, record)
    for a, b in [
        ("Faith", "Father Figure"),
        ("Love Me", "Love Me Tender"),
        ("Moonshadow", "Mammy Blue"),
    ]:
        assert not similar_title(a, b), (a, b)


def test_spelling_differences_count_as_the_same_title() -> None:
    # the near misses measured 2026-12-12 (321 learned tracks against the collection)
    for service, record in [
        ("Walkin' My Baby Back Home", "Walking My Baby Back Home"),
        ("Cryin' in the Rain", "Crying In The Rain"),
        ("You Make Loving Fun", "You Make Lovin Fun"),  # Discogs without the apostrophe
        ("Joe Turner's Blues", "Joe Turner Blues"),
        ("The Sounds Of Silence", "The Sound Of Silence"),
        ("Scarborough Fair/Canticle", "Scarborough Fair / Canticle"),
        ("Romeo and Juliet", "Romeo & Juliet"),
        ("Massachusetts", "Massachusets"),  # typos on Discogs
        ("I Started a Joke", "I Started A Hoke"),
        ("Mammy Blue", "Mamy Blue"),
        ("Oh What A Night For Dancing - Edit", "Oh, What A Night For Dancing"),
        ("Wipe Out", "Wipeout"),  # words joined or split (2026-12-29)
        ("Moonshadow", "Moon Shadow"),
    ]:
        assert close_title(service, record), (service, record)
        assert similar_title(service, record), (service, record)
    for a, b in [
        ("Faith", "Fate"),  # one edit, but a short one-word title
        ("Sing", "Song"),
        ("Early One Morning", "Early In The Morning"),
        ("First Goodbye", "Last Goodbye"),
        ("I've Gotta Get a Message to You", "I've Got A Message"),
        ("Could It Be", "Could It Be I'm In Love"),  # a start of a title is record-local only
        ("Love Me", "Love Me Tender"),
        ("", ""),
    ]:
        assert not close_title(a, b), (a, b)


def test_find_tracks_by_the_same_act_despite_spelling(db_path: Path) -> None:
    # 2026-12-12: "Romeo and Juliet" found no record without A1/A2 in context (Discogs: "&")
    store = CollectionStore(FingerprintDatabase(db_path))
    _sync_all(FakeClient([_item(4)]), store, "2026-12-13")
    assert [t.position for t in store.find_tracks("Dire Straits", "Romeo and Juliet")] == ["A3"]
    assert [
        t.position for t in store.find_tracks('Nat "King" Cole', "Walkin' My Baby Back Home")
    ] == ["C2"]
    # a spelling difference by another act: not across the whole collection (the same title by
    # another act still counts, see title_only_tracks)
    assert store.find_tracks("Roger Whittaker", "Romeo and Juliett") == []


def test_a_title_with_another_subtitle_needs_fitting_lengths(db_path: Path) -> None:
    # 2026-12-15: Shazam's "Going Home: Theme Of The Local Hero" (299 s) stayed without its
    # place on Private Investigations, where Discogs has "Going Home (Theme From ...)" (301 s)
    store = CollectionStore(FingerprintDatabase(db_path))
    _sync_all(FakeClient([_item(4)]), store, "2026-12-13")
    shazam = "Going Home: Theme Of The Local Hero"
    assert [t.position for t in store.find_tracks("Mark Knopfler", shazam, 298.7)] == ["D1"]
    # not without both lengths, nor when they differ (another song with that main title)
    assert store.find_tracks("Mark Knopfler", shazam, None) == []
    assert store.find_tracks("Mark Knopfler", shazam, 240.0) == []
    # nor for another act
    assert store.find_tracks("Someone Else", "Going Home: Live", 301.0) == []
    assert same_main_title(shazam, "Going Home (Theme From The Local Hero)")
    assert same_main_title("Going Home", "Going Home - Live")
    assert not same_main_title("Going Home", "Going Home")  # no subtitle: close_title decides
    assert not same_main_title("Going Home: Theme", "Coming Home (Theme)")
    assert similar_title(shazam, "Going Home (Theme From The Local Hero)")  # on the record playing


def _percy(release_id: int, *titles: str) -> DiscogsRelease:
    return DiscogsRelease(
        release_id=release_id,
        title="The Best Of Percy Sledge",
        artist="Percy Sledge",
        year=1969,
        formats=("Vinyl", "LP"),
        cover_url=None,
        tracks=tuple(
            DiscogsTrack(f"A{n}", "A", "Percy Sledge", title, None)
            for n, title in enumerate(titles, 1)
        ),
    )


def test_an_own_record_added_to_discogs_later_is_merged_into_it(db_path: Path) -> None:
    # 2026-12-11: the user entered Percy Sledge, then added the same LP to Discogs
    from vinyl_recognizer.history import HistoryStore, PlayRecord  # noqa: PLC0415

    db = FingerprintDatabase(db_path)
    store = CollectionStore(db)
    own = store.save_own_record(
        None,
        "The Best of Percy Sledge",
        "Percy Sledge",
        None,
        None,
        [
            ("A1", "Percy Sledge", "When A Man Loves A Woman", None),
            ("A2", "Percy Sledge", "Out Of Left Field", None),
        ],
    )
    track = db.upsert_track({"artist": "Percy Sledge", "title": "When A Man Loves A Woman"})
    db.link_record_track(track, own, "A1")
    HistoryStore(db).add(
        PlayRecord(
            passage_id="p",
            started_at=1.0,
            seconds=160.0,
            track_id=track,
            release_id=own,
            position="A1",
        )
    )
    store.save_tracklist_of_new(
        _percy(27922848, "When A Man Loves A Woman", "Out Of Left Field", "Warm And Tender Love")
    )
    assert store.own_duplicates() == [(own, 27922848, True)]
    assert store.merge_own_duplicates() == ["Percy Sledge - The Best of Percy Sledge"]
    assert store.own_duplicates() == []
    assert (db.track_metadata(track) or {})["discogs_release_id"] == 27922848
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT release_id, position FROM plays").fetchall() == [
            (27922848, "A1")
        ]
        assert conn.execute(
            "SELECT COUNT(*) FROM discogs_releases WHERE release_id < 0"
        ).fetchone() == (0,)


def test_an_own_record_with_another_tracklist_is_merged_only_by_hand(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    store = CollectionStore(db)
    own = store.save_own_record(
        None,
        "The Best Of Percy Sledge",
        "Percy Sledge",
        None,
        None,
        [
            ("A1", "Percy Sledge", "When A Man Loves A Woman", None),
            ("B9", "Percy Sledge", "Bonus", None),
        ],
    )
    bonus = db.upsert_track({"artist": "Percy Sledge", "title": "Bonus"})
    db.link_record_track(bonus, own, "B9")
    store.save_tracklist_of_new(_percy(5, "When A Man Loves A Woman"))
    assert store.own_duplicates() == [(own, 5, False)]
    assert store.merge_own_duplicates() == []
    assert store.merge_own_record(own, 5)
    assert "discogs_release_id" not in (db.track_metadata(bonus) or {})  # no B9 on Discogs
    assert not store.merge_own_record(own, 5)  # gone


def test_play_counts_per_record(db_path: Path) -> None:
    store = CollectionStore(FingerprintDatabase(db_path))
    _sync_all(FakeClient([_item(2), _item(3)]), store, "2026-12-13")
    album, single = store.tracklist(2)[0], store.tracklist(3)[0]
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executemany(
            "INSERT INTO plays(passage_id, started_at, seconds, release_id, position)"
            " VALUES(?, 0, 1, ?, ?)",
            [("p1", 2, "A1"), ("p2", 2, "A1"), ("p3", 3, "A1"), ("p4", 3, "B9")],
        )
    assert store.play_counts([album, single]) == {2: 2, 3: 1}


def test_a_track_on_no_record_reads_the_collection_again(db_path: Path) -> None:
    """0.1.2: a record added to Discogs today is used today, not tomorrow."""
    store = CollectionStore(FingerprintDatabase(db_path))
    client = FakeClient([_item(1)])
    assert not _sync_all(client, store, "2026-12-10").skipped
    client.items = [_item(1), _item(2)]  # added on Discogs just now
    client.requests.clear()

    def run(now: float) -> Any:
        return asyncio.run(
            resync_for_unknown(client, store, "2026-12-10", _inline, now)  # type: ignore[arg-type]
        )

    read_at = float(store.state()["list_read_at"])
    assert run(read_at + 60) is None  # read a minute ago: not again
    assert client.requests == []
    result = run(read_at + RESYNC_MIN_AGE_SECONDS + 1)
    assert result is not None
    assert (result.added, result.tracklists) == (1, 0)
    assert client.requests == ["identity", "collection me"]  # its tracklist when a song plays


def test_the_lookup_reports_a_track_on_no_record(db_path: Path) -> None:
    store = CollectionStore(FingerprintDatabase(db_path))
    assert not _sync_all(FakeClient([_item(1)]), store, "2026-12-10").skipped
    misses: list[None] = []
    lookup = RecordLookup(store, None, _inline, on_unknown=lambda: misses.append(None))
    asyncio.run(lookup.candidates("Nobody", "Not On Any Record"))
    assert len(misses) == 1
    track = RELEASES[1].tracks[0]
    asyncio.run(lookup.candidates(track.artist, track.title))
    assert len(misses) == 1  # found: nothing to report


def test_the_sync_reads_the_tracklist_of_an_own_records_twin_only(db_path: Path) -> None:
    # no sweep (2026-12-25), but an own record added to Discogs later must still be merged
    store = CollectionStore(FingerprintDatabase(db_path))
    store.save_own_record(
        None,
        "The Best of Percy Sledge",
        "Percy Sledge",
        None,
        None,
        [("A1", "Percy Sledge", "When A Man Loves A Woman", None)],
    )
    twin = CollectionItem(
        27922848, "The Best Of Percy Sledge", "Percy Sledge", 1969, ("Vinyl",), None, "2026-01-02"
    )
    client = FakeClient([twin, _artist_item(2, "Barry White")])
    RELEASES[27922848] = _percy(27922848, "When A Man Loves A Woman")
    try:
        result = _sync(client, store, "2026-12-10")
    finally:
        del RELEASES[27922848]
    assert client.requests == ["identity", "collection me", "release 27922848"]
    assert result.merged == ("Percy Sledge - The Best of Percy Sledge",)
