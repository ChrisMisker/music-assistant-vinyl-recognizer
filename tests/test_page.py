"""The provider's page: its requests, answered without Music Assistant."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

from vinyl_recognizer.collection import STATE_LIST_READ_AT, STATE_USERNAME, CollectionStore
from vinyl_recognizer.database import FingerprintDatabase
from vinyl_recognizer.discogs import CollectionItem, DiscogsError, DiscogsRelease, DiscogsTrack
from vinyl_recognizer.history import HistoryStore, PlayRecord
from vinyl_recognizer.page import PageApi

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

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
        collection if discogs else None,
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
        "now_playing": [{"source": "Sendspin: Lenco", "artist": None, "title": None}],
        "can_edit": False,
        "discogs": False,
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
    forgot = await api.handle("POST", f"api/plays/{'a' * 32}/forget", {}, b"", can_edit=True)
    assert forgot.payload["references"] == 1
    gone = await api.handle("POST", f"api/tracks/{track}/forget", {}, b"", can_edit=True)
    assert gone.status == 200
    assert [t["id"] for t in (await _get(api, "api/tracks"))["tracks"]] == [other]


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
    tracks = {t["id"]: t for t in (await _get(api, "api/tracks"))["tracks"]}
    (record,) = tracks[track]["records"]
    assert (record["title"], record["release_id"]) == ("Best Of", 7)
    assert tracks[track]["artwork"] == "https://example.invalid/single.jpg"
    assert tracks[other]["records"] == []
    # the test clock is years ahead of the tracklist's CURRENT_TIMESTAMP: too old for a position
    assert record["position"] is None
