"""The provider's page: its requests, answered without Music Assistant."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from vinyl_recognizer import page as page_module
from vinyl_recognizer.collection import (
    STATE_LIST_READ_AT,
    STATE_USERNAME,
    CollectionStore,
    parse_tracklist,
)
from vinyl_recognizer.database import FingerprintDatabase
from vinyl_recognizer.discogs import (
    CollectionItem,
    DiscogsError,
    DiscogsRelease,
    DiscogsTrack,
    Pressing,
)
from vinyl_recognizer.guess import Found, RecordGuesser
from vinyl_recognizer.history import HistoryStore, PlayRecord, PlayUpdate
from vinyl_recognizer.musicbrainz import Edition, MusicBrainzError, release_number
from vinyl_recognizer.page import PageApi

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import pytest

NOW = 2_000_000_000.0


class FakeDiscogs:
    """A Discogs client with one record; counts requests; can be unreachable."""

    def __init__(self, *, reachable: bool = True) -> None:
        """Answer (or fail) every request."""
        self.reachable = reachable
        self.requests: list[str] = []

    async def username(self) -> str:
        """Return the account."""
        self.requests.append("identity")
        return "me"

    async def collection(self, username: str) -> AsyncIterator[CollectionItem]:
        """Yield the one record."""
        self.requests.append(f"collection {username}")
        if not self.reachable:
            raise DiscogsError("down")
        yield CollectionItem(7, "Best Of", "Percy Sledge", 1987, ("Vinyl",), None, "2026-01-01")

    async def release(self, release_id: int) -> DiscogsRelease:
        """Return the record with two tracks."""
        self.requests.append(f"release {release_id}")
        if not self.reachable:
            raise DiscogsError("down")
        return DiscogsRelease(
            release_id=release_id,
            title="Best Of",
            artist="Percy Sledge",
            year=1987,
            formats=("Vinyl",),
            cover_url="https://example.invalid/7.jpg",
            tracks=(
                DiscogsTrack("A1", "A", "Percy Sledge", "When A Man Loves A Woman", 172.0),
                DiscogsTrack("A2", "A", "Percy Sledge", "Warm And Tender Love", 160.0),
            ),
        )


def _api(db_path: Path, discogs: FakeDiscogs | None = None) -> tuple[PageApi, FingerprintDatabase]:
    db = FingerprintDatabase(db_path)
    collection = CollectionStore(db)
    api = PageApi(
        db,
        HistoryStore(db),
        collection,  # the provider always passes one (own records need no Discogs)
        discogs,  # type: ignore[arg-type]
        asyncio.to_thread,
        lambda: [{"source": "Sendspin: Lenco", "artist": None, "title": None}],
        clock=lambda: NOW,
    )
    return api, db


async def _get(api: PageApi, path: str, *, can_edit: bool = True, **query: str) -> Any:
    answer = await api.handle("GET", path, query, b"", can_edit=can_edit)
    assert answer.status == 200, answer.payload
    return answer.payload


async def test_the_page_and_an_empty_history(db_path: Path) -> None:
    api, _ = _api(db_path)
    page = await api.handle("GET", "", {}, b"", can_edit=False)
    assert page.html is not None
    assert "<title>Vinyl Recognizer</title>" in page.html
    data = await _get(api, "api/history", can_edit=False)
    assert data == {
        "plays": [],
        "count": 0,
        "keep_days": 365,
        "now_playing": [{"source": "Sendspin: Lenco", "artist": None, "title": None}],
        "can_edit": False,
        "discogs": False,
        "guess": None,
        "probable": 0,
    }
    missing = await api.handle("GET", "api/nothing", {}, b"", can_edit=True)
    assert missing.status == 404


async def test_rename_and_forget_need_the_right_to_edit(db_path: Path) -> None:
    api, db = _api(db_path)
    track = db.upsert_track({"artist": "Nat King Cole", "title": "Memphis Blues"})
    db.add_references(track, "a" * 32, [(0.0, {"aa": [1]})], [None])
    body = json.dumps({"artist": "Nat King Cole", "title": "Careless Love"}).encode()
    refused = await api.handle("POST", f"api/tracks/{track}/rename", {}, body, can_edit=False)
    assert refused.status == 403
    renamed = await api.handle("POST", f"api/tracks/{track}/rename", {}, body, can_edit=True)
    assert renamed.status == 200
    tracks = (await _get(api, "api/tracks"))["tracks"]
    assert [(t["title"], t["aliases"]) for t in tracks] == [("Careless Love", 1)]
    empty = await api.handle("POST", f"api/tracks/{track}/rename", {}, b"{}", can_edit=True)
    assert empty.status == 400
    other = db.upsert_track({"artist": "Nat King Cole", "title": "Memphis Blues Two"})
    body = json.dumps({"artist": "Nat King Cole", "title": "Memphis Blues Two"}).encode()
    taken = await api.handle("POST", f"api/tracks/{track}/rename", {}, body, can_edit=True)
    assert (taken.status, taken.payload["id"]) == (409, other)
    # a play continued after a quiet moment: its parts are forgotten with it
    db.add_references(track, "b" * 32, [(0.0, {"bb": [1]})], [None])
    history = HistoryStore(db)
    history.add(PlayRecord(passage_id="a" * 32, started_at=NOW - 300, seconds=60.0))
    history.update(PlayUpdate("a" * 32, {"seconds": 130.0, "parts": ["b" * 32]}))
    forgot = await api.handle("POST", f"api/plays/{'a' * 32}/forget", {}, b"", can_edit=True)
    assert forgot.payload["references"] == 2
    assert history.recent() == []  # gone from Played too
    # a play that taught nothing can be removed from Played as well (2026-12-18)
    history.add(PlayRecord(passage_id="c" * 32, started_at=NOW - 200, seconds=18.0))
    removed = await api.handle("POST", f"api/plays/{'c' * 32}/forget", {}, b"", can_edit=True)
    assert (removed.status, removed.payload["references"]) == (200, 0)
    assert history.recent() == []
    gone = await api.handle("POST", f"api/tracks/{track}/forget", {}, b"", can_edit=True)
    assert gone.status == 200
    assert [t["id"] for t in (await _get(api, "api/tracks"))["tracks"]] == [other]


async def test_learned_tracks_come_a_part_at_a_time(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # inside the Music Assistant app an answer may be at most 1 MiB (2026-12-25)
    monkeypatch.setattr(page_module, "LIST_PAGE_SIZE", 2)
    api, db = _api(db_path)
    ids = {db.upsert_track({"artist": "Artist", "title": f"Song {n}"}) for n in range(5)}
    parts = [await _get(api, "api/tracks", offset=str(offset)) for offset in (0, 2, 4)]
    assert [len(p["tracks"]) for p in parts] == [2, 2, 1]
    assert {p["total"] for p in parts} == {5}
    assert {t["id"] for p in parts for t in p["tracks"]} == ids
    assert (await _get(api, "api/tracks", offset="nonsense"))["offset"] == 0


async def test_records_are_read_again_when_their_copy_is_older_than_six_hours(
    db_path: Path,
) -> None:
    discogs = FakeDiscogs()
    api, db = _api(db_path, discogs)
    store = CollectionStore(db)
    store.set_state(**{STATE_USERNAME: "me", STATE_LIST_READ_AT: str(NOW - 7 * 3600)})
    data = await _get(api, "api/records")
    assert discogs.requests == ["collection me"]  # the list only, no tracklists
    (record,) = data["records"]
    assert (record["title"], record["track_count"]) == ("Best Of", 0)
    await _get(api, "api/records")
    assert discogs.requests == ["collection me"]  # fresh now
    full = await _get(api, "api/records/7")
    assert discogs.requests[-1] == "release 7"
    assert [t["position"] for t in full["tracks"]] == ["A1", "A2"]


async def test_without_discogs_a_stale_record_shows_the_service_names(db_path: Path) -> None:
    discogs = FakeDiscogs(reachable=False)
    api, db = _api(db_path, discogs)
    HistoryStore(db).add(
        PlayRecord(
            passage_id="p",
            started_at=NOW - 60,
            seconds=170.0,
            artist="Percy Sledge",
            title="When A Man Loves A Woman",
            album="Best Of",
            artwork="https://example.invalid/7.jpg",
            release_id=7,
            position="A1",
            via="Shazam",
            details={"service_metadata": {"artist": "Percy Sledge", "title": "When a Man…"}},
        )
    )
    (play,) = (await _get(api, "api/history", before=str(NOW)))["plays"]
    assert (play["title"], play["album"], play["position"]) == ("When a Man…", None, None)
    unavailable = await _get(api, "api/records")
    assert unavailable["unavailable"] is True


async def test_learned_tracks_show_the_record_they_are_on(db_path: Path) -> None:
    discogs = FakeDiscogs()
    api, db = _api(db_path, discogs)
    track = db.upsert_track(
        {
            "artist": "Percy Sledge",
            "title": "When a Man Loves a Woman",
            "album": "When a Man Loves a Woman",  # the service's album (a single)
            "artwork": "https://example.invalid/single.jpg",
        }
    )
    other = db.upsert_track({"artist": "Barry White", "title": "Lady, Sweet Lady"})
    store = CollectionStore(db)
    store.set_state(**{STATE_USERNAME: "me", STATE_LIST_READ_AT: str(NOW)})
    store.replace_collection([await anext(discogs.collection("me"))])
    store.save_tracklist(await discogs.release(7))
    data = await _get(api, "api/tracks")
    tracks = {t["id"]: t for t in data["tracks"]}
    (record,) = tracks[track]["records"]
    assert record["release_id"] == 7
    assert data["records"]["7"]["title"] == "Best Of"  # each record once per answer
    assert tracks[track]["artwork"] == "https://example.invalid/single.jpg"
    assert tracks[other]["records"] == []
    # the test clock is years ahead of the tracklist's CURRENT_TIMESTAMP: too old for a position
    assert record["position"] is None


async def _post(api: PageApi, path: str, data: dict[str, Any] | None = None) -> Any:
    return await api.handle("POST", path, {}, json.dumps(data or {}).encode(), can_edit=True)


OWN = {
    "title": "Live At Home",
    "artist": "The Band Next Door",
    "year": "1983",
    "cover_url": "https://example.invalid/own.jpg",
    "tracklist": "A1 Opening 3:10\nA2 Guest Singer - Second Song\nB1 Last One 4:02",
}


def test_a_typed_tracklist() -> None:
    tracks = parse_tracklist("a1. Intro 1:05\n\nA2 Guest - Song\n3 Plain", "The Band")
    assert tracks == [
        ("A1", "The Band", "Intro", 65.0),
        ("A2", "Guest", "Song", None),
        ("3", "The Band", "Plain", None),
    ]
    for bad in ("", "Intro without a position"):
        try:
            parse_tracklist(bad, "x")
        except ValueError:
            continue
        raise AssertionError(bad)


async def test_own_records_without_discogs(db_path: Path) -> None:
    api, _db = _api(db_path)
    made = await _post(api, "api/records/own", OWN)
    assert made.status == 200, made.payload
    release_id = made.payload["release_id"]
    assert release_id < 0
    (record,) = (await _get(api, "api/records"))["records"]
    assert (record["title"], record["own"], record["track_count"]) == ("Live At Home", True, 3)
    full = await _get(api, f"api/records/{release_id}")
    assert [(t["position"], t["artist"]) for t in full["tracks"]] == [
        ("A1", "The Band Next Door"),
        ("A2", "Guest Singer"),
        ("B1", "The Band Next Door"),
    ]
    edited = await _post(api, f"api/records/{release_id}/edit", {**OWN, "title": "Live At Home!"})
    assert edited.payload["release_id"] == release_id
    assert (await _get(api, "api/records"))["records"][0]["title"] == "Live At Home!"
    bad = await _post(api, "api/records/own", {**OWN, "tracklist": "no position here"})
    assert bad.status == 400
    assert (await _post(api, "api/records/7/delete")).status == 404  # a Discogs record: never
    assert (await _post(api, f"api/records/{release_id}/delete")).status == 200
    assert (await _get(api, "api/records"))["records"] == []


async def test_discogs_never_removes_own_records(db_path: Path) -> None:
    discogs = FakeDiscogs()
    api, db = _api(db_path, discogs)
    own = (await _post(api, "api/records/own", OWN)).payload["release_id"]
    refreshed = await _post(api, "api/records/refresh")
    assert refreshed.status == 200, refreshed.payload
    assert (refreshed.payload["records"], refreshed.payload["tracklists"]) == (1, 0)
    ids = {r["release_id"] for r in (await _get(api, "api/records"))["records"]}
    assert ids == {7, own}
    again = await _post(api, "api/records/7/refresh")
    assert again.status == 200
    assert (
        discogs.requests.count("release 7") == 1
    )  # read when opened or refreshed, not at the sync
    store = CollectionStore(db)
    store.clear()  # the Discogs token removed
    assert store.discogs_count() == 0
    assert [t.title for t in store.tracklist(own)] == ["Opening", "Second Song", "Last One"]
    assert (await _post(api, "api/records/7/refresh")).status == 404


async def test_link_a_learned_track_and_one_play_to_a_record_track(db_path: Path) -> None:
    api, db = _api(db_path)
    no_cover = {key: value for key, value in OWN.items() if key != "cover_url"}
    release_id = (await _post(api, "api/records/own", no_cover)).payload["release_id"]
    cover = "https://example.invalid/karaoke.jpg"
    track = db.upsert_track(
        {"artist": "Karaoke Inc", "title": "Openin'", "album": "Hits", "artwork": cover}
    )
    history = HistoryStore(db)
    for passage, track_id in (("a" * 32, track), ("b" * 32, None)):
        history.add(
            PlayRecord(
                passage_id=passage,
                started_at=NOW - 60,
                seconds=170.0,
                track_id=track_id,
                artist="Karaoke Inc",
                title="Openin'",
                album="Hits",
                artwork=cover,
                via="Shazam",
            )
        )
    linked = await _post(
        api, f"api/tracks/{track}/link", {"release_id": release_id, "position": "A1"}
    )
    assert linked.status == 200, linked.payload
    plays = {p["passage_id"]: p for p in (await _get(api, "api/history", before=str(NOW)))["plays"]}
    assert (plays["a" * 32]["title"], plays["a" * 32]["position"]) == ("Opening", "A1")
    assert plays["b" * 32]["title"] == "Openin'"  # another play, not of this learned track
    assert (db.track_metadata(track) or {}).get("discogs_position") == "A1"
    # the learned track takes the record's names (a misnamed track, 2026-12-11)
    renamed = db.track_metadata(track) or {}
    assert (renamed["artist"], renamed["title"]) == ("The Band Next Door", "Opening")
    # another artist: the service's cover was of the wrong recording (Dice on Percy, 2026-12-11)
    assert "artwork" not in renamed
    assert "album" not in renamed
    assert (plays["a" * 32]["artwork"], plays["a" * 32]["album"]) == (None, "Live At Home")
    (record,) = (await _get(api, "api/records"))["records"]
    assert record["learned_count"] == 1
    one = await _post(
        api, f"api/plays/{'b' * 32}/link", {"release_id": release_id, "position": "B1"}
    )
    assert one.status == 200
    plays = {p["passage_id"]: p for p in (await _get(api, "api/history", before=str(NOW)))["plays"]}
    assert (plays["b" * 32]["title"], plays["b" * 32]["album"]) == ("Last One", "Live At Home")
    # one play of a learned track: only that play moves, the track stays linked to A1 (a song on
    # two of the user's records, Jim Croce 2026-12-30; user: Link on Played = this play only)
    history.add(
        PlayRecord(
            passage_id="d" * 32,
            started_at=NOW - 30,
            seconds=170.0,
            track_id=track,
            artist="The Band Next Door",
            title="Opening",
            album="Live At Home",
            via="local",
        )
    )
    moved = await _post(
        api, f"api/plays/{'d' * 32}/link", {"release_id": release_id, "position": "A2"}
    )
    assert moved.status == 200, moved.payload
    assert moved.payload["plays"] == 1
    plays = {p["passage_id"]: p for p in (await _get(api, "api/history", before=str(NOW)))["plays"]}
    assert (plays["d" * 32]["title"], plays["d" * 32]["position"]) == ("Second Song", "A2")
    assert (plays["a" * 32]["title"], plays["a" * 32]["position"]) == ("Opening", "A1")
    assert (db.track_metadata(track) or {}).get("discogs_position") == "A1"
    assert (await _post(api, f"api/plays/{'d' * 32}/link", {"release_id": None})).status == 400
    missing = await _post(
        api, f"api/tracks/{track}/link", {"release_id": release_id, "position": "Z9"}
    )
    assert missing.status == 404
    assert (await _post(api, f"api/tracks/{track}/link", {"release_id": None})).status == 200
    assert "discogs_position" not in (db.track_metadata(track) or {})


async def test_a_name_that_is_learned_already_can_be_merged(db_path: Path) -> None:
    # Shazam named A1 "Dice - Sauvez nos âmes"; it is already learned as Percy Sledge (2026-12-11)
    api, db = _api(db_path)
    release_id = (await _post(api, "api/records/own", OWN)).payload["release_id"]
    right = db.upsert_track({"artist": "The Band Next Door", "title": "Opening"})
    dice = "https://example.invalid/dice.jpg"
    wrong = db.upsert_track({"artist": "Dice", "title": "Sauvez nos âmes", "artwork": dice})
    history = HistoryStore(db)
    history.add(
        PlayRecord(
            passage_id="c" * 32,
            started_at=NOW - 60,
            seconds=170.0,
            track_id=wrong,
            artist="Dice",
            title="Sauvez nos âmes",
            artwork=dice,
            via="Shazam",
        )
    )
    renamed = await _post(
        api, f"api/tracks/{wrong}/rename", {"artist": "The Band Next Door", "title": "Opening"}
    )
    assert renamed.status == 409
    assert renamed.payload["id"] == right
    linked = await _post(
        api, f"api/tracks/{wrong}/link", {"release_id": release_id, "position": "A1"}
    )
    assert linked.payload["merge_with"] == right
    merged = await _post(api, f"api/tracks/{wrong}/merge", {"into": right})
    assert merged.status == 200, merged.payload
    assert db.track_metadata(wrong) is None
    assert "dice\x1fsauvez nos âmes" in (db.track_metadata(right) or {}).get("aliases", [])
    assert "artwork" not in (db.track_metadata(right) or {})  # never Dice's cover
    (play,) = (await _get(api, "api/history", before=str(NOW)))["plays"]
    assert play["artwork"] == OWN["cover_url"]  # the record's own cover
    assert (play["track_id"], play["artist"], play["title"]) == (
        right,
        "The Band Next Door",
        "Opening",
    )
    assert (await _post(api, f"api/tracks/{right}/merge", {"into": right})).status == 400


async def test_without_discogs_my_records_connects_discogs_on_the_page(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    saved: list[str] = []
    answers: list[Exception | None] = []

    async def connect(token: str) -> str:
        if answers and (error := answers.pop(0)) is not None:
            raise error
        saved.append(token)
        return "vinylfan"

    def page_api(connector: Any) -> PageApi:
        return PageApi(
            db,
            HistoryStore(db),
            CollectionStore(db),
            None,
            asyncio.to_thread,
            list,
            connect_discogs=connector,
        )

    assert (await _get(page_api(None), "api/records"))["can_connect"] is False
    api = page_api(connect)
    data = await _get(api, "api/records")
    assert (data["discogs"], data["can_connect"]) == (False, True)

    token = "a" * 40
    answer = await _post(api, "api/discogs/connect", {"token": f"  {token}\n"})
    assert (answer.status, answer.payload) == (200, {"username": "vinylfan"})
    assert saved == [token]
    # the token is never echoed, also not in an error
    for bad in ["", "two words", "x" * 201]:
        answer = await _post(api, "api/discogs/connect", {"token": bad})
        assert (answer.status, answer.payload) == (
            400,
            {"error": "Paste the whole token: one word, no spaces."},
        )
    answers.extend(
        [DiscogsError("HTTP 401", 401), DiscogsError("network"), ValueError("not saved")]
    )
    statuses = [
        (await _post(api, "api/discogs/connect", {"token": token})).status for _ in range(3)
    ]
    assert statuses == [400, 502, 400]
    assert saved == [token]
    # only a user who may change the provider's settings
    refused = await api.handle(
        "POST", "api/discogs/connect", {}, json.dumps({"token": token}).encode(), can_edit=False
    )
    assert refused.status == 403
    assert saved == [token]


async def test_a_played_record_track_shows_the_record_cover_as_it_is_now(db_path: Path) -> None:
    # Percy Sledge, 2026-12-11: A1 had a service cover, A2 the Discogs cover it was learned with
    api, db = _api(db_path)
    no_cover = {key: value for key, value in OWN.items() if key != "cover_url"}
    release_id = (await _post(api, "api/records/own", no_cover)).payload["release_id"]
    history = HistoryStore(db)
    for passage, position, artwork in (
        ("a" * 32, "A1", "https://example.invalid/service.jpg"),
        ("b" * 32, "A2", "https://i.discogs.com/x/R-1.jpeg"),
        ("c" * 32, None, "https://i.discogs.com/x/R-2.jpeg"),
        ("d" * 32, None, "https://i.discogs.com/x/R-3.jpeg"),
    ):
        history.add(
            PlayRecord(
                passage_id=passage,
                started_at=NOW - 60,
                seconds=170.0,
                artist="The Band Next Door",
                title=position or "Elsewhere",
                artwork=artwork,
                release_id=release_id if position else None,
                position=position,
                via="local",
                # d: shown from a record without keeping it (on several records): its service cover
                details={"service_metadata": {"artwork": "https://example.invalid/d.jpg"}}
                if passage[0] == "d"
                else {},
            )
        )

    async def artworks() -> dict[str, str | None]:
        plays = (await _get(api, "api/history", before=str(NOW)))["plays"]
        return {p["passage_id"][0]: p["artwork"] for p in plays}

    # no cover on the record: the service's cover stays, a Discogs image is never shown
    assert await artworks() == {
        "a": "https://example.invalid/service.jpg",
        "b": None,
        "c": None,
        "d": "https://example.invalid/d.jpg",
    }
    edited = await _post(api, f"api/records/{release_id}/edit", OWN)  # the user adds a cover
    assert edited.status == 200, edited.payload
    assert await artworks() == {
        "a": OWN["cover_url"],
        "b": OWN["cover_url"],
        "c": None,
        "d": "https://example.invalid/d.jpg",
    }


async def test_an_own_record_on_discogs_too_is_merged_or_offered(db_path: Path) -> None:
    api, _ = _api(db_path, FakeDiscogs())
    same = {
        "title": "Best Of",
        "artist": "Percy Sledge",
        "tracklist": "A1 When A Man Loves A Woman",
    }
    assert (await _post(api, "api/records/own", same)).status == 200
    refreshed = await _post(api, "api/records/refresh")
    assert refreshed.payload["merged"] == ["Percy Sledge - Best Of"]
    assert [r["release_id"] for r in (await _get(api, "api/records"))["records"]] == [7]
    other = (await _post(api, "api/records/own", {**same, "tracklist": "A1 Another Song"})).payload
    records = {r["release_id"]: r for r in (await _get(api, "api/records"))["records"]}
    assert records[other["release_id"]]["also_on_discogs"] == 7
    merged = await _post(api, f"api/records/{other['release_id']}/merge", {"into": 7})
    assert merged.status == 200, merged.payload
    assert [r["release_id"] for r in (await _get(api, "api/records"))["records"]] == [7]
    assert (await _post(api, "api/records/7/merge", {"into": 7})).status == 404


class FakeReader(FakeDiscogs):
    """A public Discogs reader: a compilation release, a master pointing at it, 404 otherwise."""

    async def main_release(self, master_id: int) -> int:
        """Return the master's main release."""
        self.requests.append(f"master {master_id}")
        if master_id != 45:
            raise DiscogsError("no such master", 404)
        return 123

    async def release(self, release_id: int) -> DiscogsRelease:
        """Return a compilation (track artists, one track without a length)."""
        self.requests.append(f"release {release_id}")
        if release_id != 123:
            raise DiscogsError("no such release", 404)
        return DiscogsRelease(
            release_id=123,
            title="Hits",
            artist="Various",
            year=1975,
            formats=("Vinyl",),
            cover_url=None,
            tracks=(
                DiscogsTrack("A1", "A", "Paul Williams", "I Won't Last A Day Without You", 270.0),
                DiscogsTrack("A2", "A", "Various", "Medley", None),
            ),
        )


class FakeMusicBrainz:
    """A MusicBrainz client that knows one album."""

    MBID = "a1b2c3d4-0000-4000-8000-000000000001"

    def __init__(self) -> None:
        """Count requests."""
        self.requests: list[str] = []

    OTHER_EDITION = "a1b2c3d4-0000-4000-8000-000000000002"

    def _editions(self) -> list[Edition]:
        return [
            Edition(
                self.MBID,
                "Jim Croce",
                "Life And Times",
                1973,
                "US",
                '12" Vinyl',
                "ABC ABCX-769",
                11,
                vinyl=True,
                score=100,
            ),
            Edition(
                self.OTHER_EDITION,
                "Jim Croce",
                "Life And Times",
                1990,
                "DE",
                "CD",
                "",
                11,
                vinyl=False,
                score=100,
            ),
        ]

    async def find_editions(self, artist: str, title: str) -> list[Edition]:
        """Find the one album, in two editions."""
        self.requests.append(f"find {artist} - {title}")
        return self._editions() if title.casefold() == "life and times" else []

    async def find_by_barcode(self, barcode: str) -> list[Edition]:
        """Find the vinyl edition by its barcode."""
        self.requests.append(f"barcode {barcode}")
        return self._editions()[:1] if barcode == "076732076925" else []

    async def release(self, release: int | str) -> DiscogsRelease:
        """Return the album, or fail like MusicBrainz for another id."""
        self.requests.append(f"release {release}")
        if release not in {self.MBID, self.OTHER_EDITION}:
            raise MusicBrainzError("not found", 404)
        return DiscogsRelease(
            release_id=release_number(self.MBID),
            title="Life And Times",
            artist="Jim Croce",
            year=1973,
            formats=('12" Vinyl',),
            cover_url="https://coverartarchive.org/release/x/front-500",
            tracks=(DiscogsTrack("A1", "A", "Jim Croce", "One Less Set Of Footsteps", 140.0),),
        )


def _fill_api(
    db: FingerprintDatabase, reader: FakeReader | None
) -> tuple[PageApi, FakeMusicBrainz]:
    musicbrainz = FakeMusicBrainz()
    api = PageApi(
        db,
        HistoryStore(db),
        CollectionStore(db),
        None,
        asyncio.to_thread,
        list,
        clock=lambda: NOW,
        discogs_reader=reader,  # type: ignore[arg-type]
        musicbrainz=musicbrainz,  # type: ignore[arg-type]
    )
    return api, musicbrainz


async def _fill(api: PageApi, **data: str) -> Any:
    return await api.handle(
        "POST", "api/records/fill-in", {}, json.dumps(data).encode(), can_edit=True
    )


async def test_a_discogs_link_fills_in_an_own_record(db_path: Path) -> None:
    reader = FakeReader()
    db = FingerprintDatabase(db_path)
    api, _ = _fill_api(db, reader)
    answer = await _fill(api, url="https://www.discogs.com/nl/release/123-Various-Hits")
    assert answer.status == 200, answer.payload
    filled = answer.payload
    assert (filled["artist"], filled["title"], filled["year"]) == ("Various", "Hits", 1975)
    assert filled["cover_url"] is None  # Discogs' images may not be kept
    assert filled["source"] == "Discogs"
    assert filled["link"] == "https://www.discogs.com/release/123"
    assert (
        filled["tracklist"] == "A1 Paul Williams - I Won't Last A Day Without You 4:30\nA2 Medley"
    )
    # the form's tracklist reads back as the same tracks
    assert parse_tracklist(filled["tracklist"], "Various") == [
        ("A1", "Paul Williams", "I Won't Last A Day Without You", 270.0),
        ("A2", "Various", "Medley", None),
    ]
    # nothing is stored until the user saves the form
    assert not any(r["title"] == "Hits" for r in HistoryStore(db).records())
    assert (await _fill(api, url="https://www.discogs.com/master/45-Various-Hits")).status == 200
    assert reader.requests[-2:] == ["master 45", "release 123"]
    assert (await _fill(api, url="https://www.discogs.com/release/999-Nope")).status == 404
    assert (await _fill(api, url="https://example.com/release/123")).status == 400
    assert (await _fill(api)).status == 400
    # without a Discogs token a Discogs address cannot be read: the answer says what to do
    no_token, _ = _fill_api(db, None)
    answer = await _fill(no_token, url="https://www.discogs.com/release/123")
    assert answer.status == 400
    assert "token" in answer.payload["error"]


async def test_musicbrainz_fills_in_an_own_record_without_an_account(db_path: Path) -> None:
    api, musicbrainz = _fill_api(FingerprintDatabase(db_path), None)
    answer = await _fill(api, artist="Jim Croce", title="Life and Times")
    assert answer.status == 200, answer.payload
    filled = answer.payload
    assert filled["source"] == "MusicBrainz"
    assert filled["title"] == "Life And Times"
    assert filled["cover_url"] == "https://coverartarchive.org/release/x/front-500"
    assert filled["tracklist"] == "A1 One Less Set Of Footsteps 2:20"
    assert filled["found"] == 'Jim Croce - Life And Times (1973), 12" Vinyl'
    assert filled["link"] == f"https://musicbrainz.org/release/{FakeMusicBrainz.MBID}"
    by_address = await _fill(api, url=f"https://musicbrainz.org/release/{FakeMusicBrainz.MBID}")
    assert by_address.status == 200
    assert musicbrainz.requests == [
        "find Jim Croce - Life and Times",
        f"release {FakeMusicBrainz.MBID}",
        f"release {FakeMusicBrainz.MBID}",
    ]
    assert (await _fill(api, artist="Jim Croce", title="Nothing Like It")).status == 404
    other = "https://musicbrainz.org/release/a1b2c3d4-0000-4000-8000-00000000ffff"
    assert (await _fill(api, url=other)).status == 404


async def test_fill_in_offers_the_other_editions_and_takes_a_barcode(db_path: Path) -> None:
    api, musicbrainz = _fill_api(FingerprintDatabase(db_path), None)
    found = (await _fill(api, artist="Jim Croce", title="Life and Times")).payload
    assert [e["link"] for e in found["editions"]] == [
        f"https://musicbrainz.org/release/{FakeMusicBrainz.MBID}",
        f"https://musicbrainz.org/release/{FakeMusicBrainz.OTHER_EDITION}",
    ]
    assert found["editions"][0]["text"] == (
        'Jim Croce - Life And Times: 1973 · US · 12" Vinyl · ABC ABCX-769 · 11 tracks'
    )
    # picking another edition fills in from its address: no list again
    picked = (await _fill(api, url=found["editions"][1]["link"])).payload
    assert "editions" not in picked
    # a barcode from the sleeve (spaces allowed); one edition: no list
    by_barcode = await _fill(api, url="0 76732 07692 5")
    assert by_barcode.status == 200
    assert "editions" not in by_barcode.payload
    assert musicbrainz.requests[-2:] == ["barcode 076732076925", f"release {FakeMusicBrainz.MBID}"]
    unknown = await _fill(api, url="12345678")
    assert unknown.status == 404
    assert "barcode 12345678" in unknown.payload["error"]
    assert (await _fill(api, url="1234")).status == 400  # too short for a barcode


GUESSED = DiscogsRelease(
    release_id=555,
    title="Guessed Album",
    artist="Act",
    year=1980,
    formats=("Vinyl",),
    cover_url=None,
    tracks=(
        DiscogsTrack("A1", "A", "Act", "Song One", 180.0),
        DiscogsTrack("A2", "A", "Act", "Song Two", 190.0),
        DiscogsTrack("A3", "A", "Act", "Song Three", 200.0),
    ),
)


class StubFinder:
    """A finder that knows the guessed album and one other record with the same start."""

    source = "Discogs"
    popularity = "have"

    async def find(self, heard: list[tuple[str, str]]) -> list[Found]:
        """Return both records."""
        other = DiscogsRelease(666, "Other", "Act", 1990, ("Vinyl",), None, GUESSED.tracks[:2])
        return [Found(GUESSED, 50, master_id=77), Found(other, 10, master_id=88)]


class AddingDiscogs(FakeDiscogs):
    """A Discogs account that gets the guessed pressing added to its collection."""

    def __init__(self) -> None:
        """Start without the pressing."""
        super().__init__()
        self.owned: list[int] = []

    async def vinyl_versions(self, master_id: int) -> list[Pressing]:
        """Return two pressings of master 77."""
        self.requests.append(f"versions {master_id}")
        return [
            Pressing(556, "Guessed Album", "Label", "LB 1", "NL", "1980", "LP, Album", 30),
            Pressing(555, "Guessed Album", "Label", "LB 1", "UK", "1980", "LP, Album", 20),
        ]

    async def add_to_collection(self, username: str, release_id: int) -> None:
        """Add it."""
        self.requests.append(f"add {username} {release_id}")
        self.owned.append(release_id)

    async def collection(self, username: str) -> AsyncIterator[CollectionItem]:
        """Yield what was added."""
        self.requests.append(f"collection {username}")
        for release_id in self.owned:
            yield CollectionItem(release_id, "Guessed Album", "Act", 1980, ("Vinyl",), None, None)

    async def release(self, release_id: int) -> DiscogsRelease:
        """Return the pressing (the same tracks)."""
        self.requests.append(f"release {release_id}")
        return replace(GUESSED, release_id=release_id)


async def _guessing_api(
    db_path: Path, discogs: FakeDiscogs | None = None
) -> tuple[PageApi, FingerprintDatabase, RecordGuesser]:
    db = FingerprintDatabase(db_path)
    guesser = RecordGuesser(StubFinder(), logging.getLogger("test.page.guess"))
    guesser.heard_track("Act", "Song One")
    guesser.heard_track("Act", "Song Two")
    assert guesser._task is not None
    await guesser._task
    api = PageApi(
        db,
        HistoryStore(db),
        CollectionStore(db),
        discogs,  # type: ignore[arg-type]
        asyncio.to_thread,
        list,
        clock=lambda: NOW,
        guesser=guesser,
    )
    return api, db, guesser


async def _send(api: PageApi, path: str, data: dict[str, Any]) -> Any:
    return await api.handle("POST", path, {}, json.dumps(data).encode(), can_edit=True)


async def test_the_played_page_shows_the_guess_and_the_user_picks_one(db_path: Path) -> None:
    api, _, guesser = await _guessing_api(db_path)
    data = await _get(api, "api/history")
    guess = data["guess"]
    assert guess["source"] == "Discogs"
    assert [c["release_id"] for c in guess["candidates"]] == [555, 666]  # most owned first
    first = guess["candidates"][0]
    assert (first["position"], first["next_title"], first["can_add_to_discogs"]) == (
        "A2",
        "Song Three",
        True,
    )
    assert first["link"] is None  # StubFinder gives none
    assert not guess["decided"]
    picked = await _send(api, "api/guess/pick", {"release_id": 555})
    assert picked.status == 200
    after = (await _get(api, "api/history"))["guess"]
    assert [c["release_id"] for c in after["candidates"]] == [555]
    assert after["decided"]
    (track,) = guesser.lookup("Act", "Song Two")
    assert not track.guessed  # trusted: learned and placed like a record of the user's
    assert (await _send(api, "api/guess/pick", {"release_id": 666})).status == 404


async def test_the_guess_card_can_be_closed_and_the_guess_goes_on(db_path: Path) -> None:
    # user, 2026-12-17: the card stayed after the side ended, with no way to close it
    api, _, guesser = await _guessing_api(db_path)
    assert (await _get(api, "api/history"))["guess"] is not None
    assert (await _send(api, "api/guess/hide", {})).status == 200
    assert (await _get(api, "api/history"))["guess"] is None
    assert guesser.lookup("Act", "Song Two")  # still placed on the guessed records
    guesser.pick(555)  # fewer candidates of the closed ones: still closed
    assert (await _get(api, "api/history"))["guess"] is None


async def test_a_guessed_record_saved_as_an_own_record_keeps_its_plays(db_path: Path) -> None:
    api, db, guesser = await _guessing_api(db_path)
    history = HistoryStore(db)
    history.add(PlayRecord("p1", NOW - 400, 180.0, title="Song One", release_id=555, position="A1"))
    saved = await _send(api, "api/guess/save", {"release_id": 555})
    assert saved.status == 200, saved.payload
    own_id = saved.payload["release_id"]
    assert own_id < 0
    (record,) = [r for r in history.records() if r["release_id"] == own_id]
    assert [t["title"] for t in record["tracks"]] == ["Song One", "Song Two", "Song Three"]
    assert record["tracks"][0]["times_played"] == 1  # the play moved to the own record
    assert guesser.view() is not None  # the other record is still a guess
    assert [c["release_id"] for c in guesser.view()["candidates"]] == [666]  # type: ignore[index]


async def test_a_guessed_pressing_is_added_to_the_discogs_collection(db_path: Path) -> None:
    discogs = AddingDiscogs()
    api, db, guesser = await _guessing_api(db_path, discogs)
    history = HistoryStore(db)
    history.add(PlayRecord("p1", NOW - 400, 180.0, title="Song Two", release_id=555, position="A2"))
    pressings = await _get(api, "api/guess/pressings", release_id="555")
    assert [p["release_id"] for p in pressings["pressings"]] == [556, 555]
    assert pressings["pressings"][0]["country"] == "NL"
    assert (await _send(api, "api/guess/add", {"release_id": 555})).status == 400  # no pressing
    added = await _send(api, "api/guess/add", {"release_id": 555, "pressing_id": 556})
    assert added.status == 200, added.payload
    assert added.payload == {"added": 556, "synced": True}
    assert "add me 556" in discogs.requests
    (record,) = [r for r in history.records() if r["release_id"] == 556]
    assert record["tracks"][1]["times_played"] == 1  # the play moved to the pressing added
    assert 555 not in [
        c["release_id"] for c in (guesser.view() or {"candidates": []})["candidates"]
    ]


async def test_plays_stay_put_when_the_added_pressing_cannot_be_read(db_path: Path) -> None:
    # moved by position: without the pressing's tracklist their links would be dropped
    class Unreadable(AddingDiscogs):
        async def release(self, release_id: int) -> DiscogsRelease:
            raise DiscogsError("down")

    api, db, _ = await _guessing_api(db_path, Unreadable())
    history = HistoryStore(db)
    history.add(PlayRecord("p1", NOW - 400, 180.0, title="Song Two", release_id=555, position="A2"))
    added = await _send(api, "api/guess/add", {"release_id": 555, "pressing_id": 556})
    assert added.payload == {"added": 556, "synced": False}
    (play,) = history.recent(10, NOW)
    assert (play["release_id"], play["position"]) == (555, "A2")


async def test_saving_a_guessed_record_twice_makes_no_second_copy(db_path: Path) -> None:
    api, db, guesser = await _guessing_api(db_path)
    first = await _send(api, "api/guess/save", {"release_id": 555})
    assert first.payload["existing"] is False
    # the same record guessed again later (another play of it before the next track placed it)
    guesser._searches.clear()  # later than the minimum time between searches
    guesser.heard_track("Act", "Song One")
    guesser.heard_track("Act", "Song Two")
    assert guesser._task is not None
    await guesser._task
    HistoryStore(db).add(
        PlayRecord("p2", NOW - 100, 180.0, title="Song Two", release_id=555, position="A2")
    )
    second = await _send(api, "api/guess/save", {"release_id": 555})
    assert second.status == 200
    assert second.payload == {"release_id": first.payload["release_id"], "existing": True}
    records = [r for r in HistoryStore(db).records() if r["title"] == "Guessed Album"]
    assert len(records) == 1
    assert records[0]["tracks"][1]["times_played"] == 1  # the new play went to the saved record


class SlowFinder(StubFinder):
    """A finder whose search waits until the test lets it go."""

    def __init__(self) -> None:
        """Hold the search."""
        self.go = asyncio.Event()

    async def find(self, heard: list[tuple[str, str]]) -> list[Found]:
        """Wait, then answer."""
        await self.go.wait()
        return await super().find(heard)


async def test_the_page_says_while_the_first_search_runs(db_path: Path) -> None:
    db = FingerprintDatabase(db_path)
    finder = SlowFinder()
    guesser = RecordGuesser(finder, logging.getLogger("test.page.guess"))
    api = PageApi(
        db, HistoryStore(db), CollectionStore(db), None, asyncio.to_thread, list, guesser=guesser
    )
    assert (await _get(api, "api/history"))["guess"] is None
    guesser.heard_track("Act", "Song One")
    guesser.heard_track("Act", "Song Two")
    guess = (await _get(api, "api/history"))["guess"]
    assert guess["searching"] is True
    assert guess["heard"] == ["Song One", "Song Two"]
    assert guess["candidates"] == []
    finder.go.set()
    assert guesser._task is not None
    await guesser._task
    done = (await _get(api, "api/history"))["guess"]
    assert done["searching"] is False
    assert len(done["candidates"]) == 2


async def test_played_shows_a_period_with_its_count(db_path: Path) -> None:
    # Silther's wish (discussion #4): Played by day, week or month; the browser sends the start
    api, db = _api(db_path)
    history = HistoryStore(db)
    for index, hours_ago in enumerate([1, 30, 24 * 10, 24 * 40]):
        history.add(
            PlayRecord(passage_id=f"{index}" * 32, started_at=NOW - hours_ago * 3600, seconds=60.0)
        )
    data = await _get(api, "api/history", before=str(NOW), since=str(NOW - 2 * 86400))
    assert [p["passage_id"][0] for p in data["plays"]] == ["0", "1"]
    assert data["count"] == 2
    everything = await _get(api, "api/history", before=str(NOW))
    assert (len(everything["plays"]), everything["count"]) == (4, 4)


# --- probable records: guessed records the user played, not saved or added yet ---------------

PROBABLE_LINK = "https://www.discogs.com/release/555"


class MasteredDiscogs(AddingDiscogs):
    """The guessed pressing with its master (all its pressings); can be unreachable."""

    def __init__(self, *, reachable: bool = True) -> None:
        """Answer (or fail) reading a release."""
        super().__init__()
        self.reachable = reachable

    async def release(self, release_id: int) -> DiscogsRelease:
        """Return the pressing, with master 77."""
        self.requests.append(f"release {release_id}")
        if not self.reachable:
            raise DiscogsError("down")
        return replace(GUESSED, release_id=release_id, master_id=77)


def _probable_api(
    db_path: Path, discogs: FakeDiscogs | None, musicbrainz: FakeMusicBrainz | None = None
) -> tuple[PageApi, HistoryStore]:
    db = FingerprintDatabase(db_path)
    history = HistoryStore(db)
    api = PageApi(
        db,
        history,
        CollectionStore(db),
        discogs,  # type: ignore[arg-type]
        asyncio.to_thread,
        list,
        clock=lambda: NOW,
        musicbrainz=musicbrainz,  # type: ignore[arg-type]
    )
    # the service's names, where they differ from the record's (A2: only the album)
    services = {
        "A1": {"artist": "Act", "title": "Song 1 (Remaster)", "album": "Hits", "artwork": None},
        "A2": {"artist": "Act", "title": "Song Two", "album": "Hits", "artwork": None},
    }
    for passage, position, title, ago in (
        ("p1", "A1", "Song One", 900),
        ("p2", "A2", "Song Two", 600),
    ):
        history.add(
            PlayRecord(
                passage,
                NOW - ago,
                180.0,
                artist="Act",
                title=title,
                album="Guessed Album",
                artwork="https://i.discogs.com/555.jpg",
                release_id=555,
                position=position,
                via="shazam",
                details={
                    "release_link": PROBABLE_LINK,
                    "release_artist": "Act",
                    "service_metadata": services[position],
                },
            )
        )
    history.add(
        PlayRecord("p3", NOW - 300, 180.0, artist="Other", title="Not Guessed", via="shazam")
    )
    return api, history


async def test_probable_records_are_the_guessed_records_played(db_path: Path) -> None:
    discogs = MasteredDiscogs()
    api, history = _probable_api(db_path, discogs)
    assert (await _get(api, "api/history"))["probable"] == 1
    data = await _get(api, "api/probable")
    (record,) = data["records"]
    assert (record["release_id"], record["title"], record["artist"], record["plays"]) == (
        555,
        "Guessed Album",
        "Act",
        2,
    )
    assert (record["source"], record["link"]) == ("Discogs", PROBABLE_LINK)
    assert [(t["position"], t["title"]) for t in record["tracks"]] == [
        ("A1", "Song One"),
        ("A2", "Song Two"),
    ]
    assert "service_album" not in record
    await _get(api, "api/probable")
    assert discogs.requests.count("release 555") == 1  # a fresh copy is kept 6 hours
    pressings = await _get(api, "api/probable/555/pressings")
    assert [p["release_id"] for p in pressings["pressings"]] == [556, 555]  # via its master
    added = await _send(api, "api/probable/555/add", {"pressing_id": 556})
    assert added.status == 200, added.payload
    assert "add me 556" in discogs.requests
    assert (await _get(api, "api/probable"))["records"] == []
    (owned,) = [r for r in history.records() if r["release_id"] == 556]
    assert [t["times_played"] for t in owned["tracks"]] == [1, 1, 0]


async def test_a_guess_whose_songs_are_on_your_record_is_not_probable(db_path: Path) -> None:
    # NKC 2026-12-30: plays stored on the guessed After Midnight before the user's "The Nat King
    # Cole Trio" record was found stayed under Probable records
    api, _ = _probable_api(db_path, MasteredDiscogs())
    store = CollectionStore(FingerprintDatabase(db_path))
    mine = CollectionItem(777, "My Album", "Act", 1980, ("Vinyl",), None, "2026-01-01")
    store.replace_collection([mine])
    one_song = replace(GUESSED, release_id=777, title="My Album", tracks=GUESSED.tracks[:1])
    store.save_tracklist(one_song)
    assert (await _get(api, "api/history"))["probable"] == 1  # Song Two is on none of mine
    store.save_tracklist(replace(GUESSED, release_id=777, title="My Album"))
    assert (await _get(api, "api/history"))["probable"] == 0
    assert (await _get(api, "api/probable"))["records"] == []


async def test_plays_of_your_discogs_records_are_not_probable_without_the_token(
    db_path: Path,
) -> None:
    # user 2026-12-30: with the Discogs token removed, every play on a former Discogs record of the
    # user's showed up under Probable records (14 of them, Jim Croce 44 plays, ...)
    api, history = _probable_api(db_path, None)
    history.add(
        PlayRecord(
            "c1",
            NOW - 100,
            180.0,
            artist="Jim Croce",
            title="Operator",
            album="Time In A Bottle",
            release_id=4900779,  # was in the collection; the token removal forgot it
            position="A2",
            via="local",
        )
    )
    data = await _get(api, "api/probable")
    assert [r["release_id"] for r in data["records"]] == [555]  # only the guessed one
    assert (await _get(api, "api/history"))["probable"] == 1
    assert (await _send(api, "api/probable/4900779/save", {})).status == 404


async def test_a_probable_record_without_discogs_shows_the_services_names(db_path: Path) -> None:
    api, _ = _probable_api(db_path, MasteredDiscogs(reachable=False))
    (record,) = (await _get(api, "api/probable"))["records"]
    assert record["names_from_service"]
    assert (record["title"], record["cover_url"]) == ("Hits", None)  # never Discogs' cover
    assert [t["title"] for t in record["tracks"]] == ["Song 1 (Remaster)", "Song Two"]


async def test_a_probable_record_saved_or_not_mine(db_path: Path) -> None:
    api, history = _probable_api(db_path, MasteredDiscogs())
    saved = await _send(api, "api/probable/555/save", {})
    assert saved.status == 200, saved.payload
    own_id = saved.payload["release_id"]
    (own,) = [r for r in history.records() if r["release_id"] == own_id]
    assert [t["times_played"] for t in own["tracks"]] == [1, 1, 0]
    assert history.probable_count() == 0
    assert (await _send(api, "api/probable/555/save", {})).status == 404  # not probable now

    other_api, other = _probable_api(db_path.with_name("other.sqlite3"), MasteredDiscogs())
    forgotten = await _send(other_api, "api/probable/555/forget", {})
    assert forgotten.payload == {"forgotten": 555, "plays": 2}
    plays = {p["passage_id"]: p for p in other.recent(before=NOW)}
    assert (plays["p1"]["release_id"], plays["p1"]["title"], plays["p1"]["album"]) == (
        None,
        "Song 1 (Remaster)",  # the service's names, not the record's
        "Hits",
    )
    assert (plays["p2"]["album"], plays["p2"]["artwork"]) == ("Hits", None)
    assert "release_link" not in plays["p1"]["details"]
    assert other.probable_count() == 0


async def test_a_probable_musicbrainz_record_is_read_again_to_save_it(db_path: Path) -> None:
    musicbrainz = FakeMusicBrainz()
    api, history = _probable_api(db_path, None, musicbrainz)
    number = release_number(FakeMusicBrainz.MBID)
    history.add(
        PlayRecord(
            "p4",
            NOW - 100,
            180.0,
            artist="Jim Croce",
            title="One Less Set Of Footsteps",
            album="Life And Times",
            release_id=number,
            position="A1",
            details={"release_link": f"https://musicbrainz.org/release/{FakeMusicBrainz.MBID}"},
        )
    )
    records = {r["release_id"]: r for r in (await _get(api, "api/probable"))["records"]}
    assert records[number]["source"] == "MusicBrainz"
    assert records[number]["artist"] == "Jim Croce"  # the artist heard (a play before 0.3)
    assert records[555]["names_from_service"]  # no Discogs: the service's names
    assert (await _send(api, f"api/probable/{number}/add", {"pressing_id": 1})).status == 400
    saved = await _send(api, f"api/probable/{number}/save", {})
    assert saved.status == 200, saved.payload
    assert f"release {FakeMusicBrainz.MBID}" in musicbrainz.requests
    assert history.probable_count() == 1  # the Discogs one is left
