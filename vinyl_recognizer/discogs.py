"""
Discogs client: the user's record collection, the tracklists of its releases and a release search.

MA-independent (aiohttp only). Discogs requires a token for every request (checked 2026-12-10);
a personal token can also read another user's public collection. Requests are paced well
below Discogs' limit of 60 a minute, and a 429 pauses the client instead of retrying quickly.
The token is never logged or put in an error message.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import aiohttp

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

API = "https://api.discogs.com"
USER_AGENT = "VinylRecognizer/0.3 +https://github.com/ChrisMisker/music-assistant-vinyl-recognizer"
MIN_INTERVAL_SECONDS = 1.5  # ~40 requests a minute at most, well below Discogs' 60
RATE_LIMIT_PAUSE_SECONDS = 60.0  # after a 429, or when Discogs says no requests remain
TIMEOUT_SECONDS = 20
PAGE_SIZE = 100
SEARCH_PAGE_SIZE = (
    100  # the right record was beyond the first 50 hits in 12 of 151 cases (2026-12-15)
)

_DISAMBIGUATION = re.compile(r"\s+\(\d+\)$")  # "Nirvana (2)" -> "Nirvana"
_POSITION = re.compile(r"^(?P<side>[A-Za-z]+)?(?P<number>\d+)?(?P<rest>.*)$")
_DURATION = re.compile(r"^(?:(?P<h>\d+):)?(?P<m>\d+):(?P<s>\d{2})$")


class DiscogsError(Exception):
    """A Discogs request failed (status or network); never contains the token."""

    def __init__(self, message: str, status: int | None = None) -> None:
        """Keep the HTTP status (None for a network failure)."""
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class DiscogsTrack:
    """One track of a release, in tracklist order."""

    position: str  # as Discogs writes it: "A1", "B2", "1", "C3a"
    side: str  # "A", "B", ... or "" when the release has no sides
    artist: str  # the track's own artist, else the release artist
    title: str
    duration_seconds: float | None


@dataclass(frozen=True)
class DiscogsRelease:
    """A release with its tracklist."""

    release_id: int
    title: str
    artist: str
    year: int | None
    formats: tuple[str, ...]
    cover_url: str | None
    tracks: tuple[DiscogsTrack, ...] = field(default=())
    master_id: int | None = None  # its master (all its pressings), None without one


@dataclass(frozen=True)
class SearchHit:
    """One release a database search found (no tracklist)."""

    release_id: int
    master_id: int | None  # None for a release without a master
    title: str  # "Artist - Title", as the search writes it
    have: int  # how many Discogs users own it (community "have")


@dataclass(frozen=True)
class CollectionItem:
    """A release in the user's collection, as the collection listing gives it (no tracklist)."""

    release_id: int
    title: str
    artist: str
    year: int | None
    formats: tuple[str, ...]
    cover_url: str | None
    date_added: str | None


def clean_name(name: str) -> str:
    """Return a Discogs artist name without its "(2)" disambiguation suffix."""
    return _DISAMBIGUATION.sub("", name.strip())


def join_artists(artists: list[dict[str, Any]] | None) -> str:
    """Return the credited artist line ("A & B", "A, B", "A Feat. B") from Discogs artist entries."""
    text = ""
    joiner = ""
    for artist in artists or []:
        name = clean_name(str(artist.get("anv") or artist.get("name") or ""))
        if not name:
            continue
        if text:
            text += ", " if joiner in {"", ","} else f" {joiner} "
        text += name
        joiner = str(artist.get("join") or "").strip()
    return text


def parse_duration(text: str | None) -> float | None:
    """Return seconds from a Discogs duration ("3:45", "1:02:03"), None when empty or odd."""
    found = _DURATION.match((text or "").strip())
    if not found:
        return None
    hours = int(found.group("h") or 0)
    return float(hours * 3600 + int(found.group("m")) * 60 + int(found.group("s")))


def side_of(position: str) -> str:
    """Return the side of a vinyl position ("A1" -> "A", "C3a" -> "C"); "" for "4" or "CD1-3"."""
    found = _POSITION.match(position.strip())
    if not found or not found.group("side"):
        return ""
    rest = found.group("rest")
    # a vinyl position is letters, a number and at most a sub-track letter or ".n": "B1a", "A2.1"
    if rest and not re.fullmatch(r"[a-z]|\.\d+", rest):
        return ""
    side = found.group("side")
    return side.upper() if len(side) <= 2 else ""


def parse_tracks(tracklist: list[dict[str, Any]], release_artist: str) -> tuple[DiscogsTrack, ...]:
    """Return the playable tracks in order; headings are skipped, index tracks give their sub tracks."""
    tracks: list[DiscogsTrack] = []

    def add(entry: dict[str, Any], fallback_artist: str) -> None:
        position = str(entry.get("position") or "").strip()
        title = str(entry.get("title") or "").strip()
        if not title:
            return
        artist = join_artists(entry.get("artists")) or fallback_artist
        tracks.append(
            DiscogsTrack(
                position=position,
                side=side_of(position),
                artist=artist,
                title=title,
                duration_seconds=parse_duration(entry.get("duration")),
            )
        )

    for entry in tracklist:
        kind = entry.get("type_", "track")
        if kind == "heading":
            continue
        if kind == "index" and entry.get("sub_tracks"):
            index_artist = join_artists(entry.get("artists")) or release_artist
            for sub in entry["sub_tracks"]:
                add(sub, index_artist)
            continue
        add(entry, release_artist)
    return tuple(tracks)


def _formats(entries: list[dict[str, Any]] | None) -> tuple[str, ...]:
    names: list[str] = []
    for entry in entries or []:
        for value in (entry.get("name"), *(entry.get("descriptions") or [])):
            if value and str(value) not in names:
                names.append(str(value))
    return tuple(names)


_LINK = re.compile(
    r"discogs\.com/(?:[^\s?#]*/)?(?P<kind>release|master)s?/(?P<id>\d+)"
    r"|^\s*\[?(?P<short>[rm])(?P<short_id>\d+)\]?\s*$",
    re.IGNORECASE,
)


def parse_discogs_link(text: str) -> tuple[str, int] | None:
    """
    Return ("release" or "master", id) from a pasted Discogs address, or None.

    Accepts https://www.discogs.com/release/123-Artist-Title, language paths (/nl/release/...),
    the older .../Artist-Title/release/123 form, master addresses and the short [r123] / [m45].
    """
    found = _LINK.search(text.strip())
    if found is None:
        return None
    if found["kind"]:
        return found["kind"].lower(), int(found["id"])
    return ("release" if found["short"].lower() == "r" else "master"), int(found["short_id"])


def parse_release(data: dict[str, Any]) -> DiscogsRelease:
    """Return a release from the JSON of /releases/{id}."""
    artist = join_artists(data.get("artists")) or clean_name(str(data.get("artists_sort") or ""))
    images = data.get("images") or []
    primary = next((i for i in images if i.get("type") == "primary"), images[0] if images else None)
    return DiscogsRelease(
        release_id=int(data["id"]),
        title=str(data.get("title") or "").strip(),
        artist=artist,
        year=int(data["year"]) if data.get("year") else None,
        formats=_formats(data.get("formats")),
        cover_url=(primary or {}).get("uri") or None,
        tracks=parse_tracks(data.get("tracklist") or [], artist),
        master_id=int(data["master_id"]) if data.get("master_id") else None,
    )


@dataclass(frozen=True)
class Pressing:
    """One vinyl version of a master, for the user to pick theirs."""

    release_id: int
    title: str
    label: str
    catno: str
    country: str
    year: str
    format: str
    have: int


def parse_versions(data: dict[str, Any]) -> list[Pressing]:
    """Return the versions of one /masters/{id}/versions page."""
    return [
        Pressing(
            release_id=int(v["id"]),
            title=str(v.get("title") or "").strip(),
            label=str(v.get("label") or "").strip(),
            catno=str(v.get("catno") or "").strip(),
            country=str(v.get("country") or "").strip(),
            year=str(v.get("released") or "").strip()[:4],
            format=str(v.get("format") or "").strip(),
            have=int(((v.get("stats") or {}).get("community") or {}).get("in_collection") or 0),
        )
        for v in data.get("versions") or []
        if v.get("id")
    ]


def parse_search_hits(data: dict[str, Any]) -> list[SearchHit]:
    """Return the release hits of one /database/search page, in Discogs' order."""
    hits = []
    for entry in data.get("results") or []:
        if entry.get("type", "release") != "release" or not entry.get("id"):
            continue
        hits.append(
            SearchHit(
                release_id=int(entry["id"]),
                master_id=int(entry["master_id"]) if entry.get("master_id") else None,
                title=str(entry.get("title") or "").strip(),
                have=int((entry.get("community") or {}).get("have") or 0),
            )
        )
    return hits


def parse_collection_item(entry: dict[str, Any]) -> CollectionItem:
    """Return a collection entry from one item of the collection listing."""
    info = entry.get("basic_information") or {}
    return CollectionItem(
        release_id=int(entry.get("id") or info["id"]),
        title=str(info.get("title") or "").strip(),
        artist=join_artists(info.get("artists")),
        year=int(info["year"]) if info.get("year") else None,
        formats=_formats(info.get("formats")),
        cover_url=info.get("cover_image") or None,
        date_added=entry.get("date_added"),
    )


class DiscogsClient:
    """A paced Discogs API client for one token."""

    def __init__(self, session: aiohttp.ClientSession, token: str) -> None:
        """
        Remember the session and token; nothing is requested yet.

        Every API request needs the token: since about 2026 Discogs answers 401 without one,
        even for a public release (checked 2026-12-16).
        """
        self._session = session
        self._token = token
        self._lock = asyncio.Lock()
        self._next_request = 0.0

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """GET one API path, paced; raise DiscogsError on anything but a JSON 200."""
        return await self._request("GET", path, params)

    async def _request(
        self, method: str, path: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Send one request, paced; raise DiscogsError on anything but a JSON 200/201."""
        async with self._lock:
            await asyncio.sleep(max(0.0, self._next_request - time.monotonic()))
            self._next_request = time.monotonic() + MIN_INTERVAL_SECONDS
            headers = {
                "User-Agent": USER_AGENT,
                "Authorization": f"Discogs token={self._token}",
                "Accept": "application/json",
            }
            try:
                async with self._session.request(
                    method,
                    f"{API}{path}",
                    params=params,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=TIMEOUT_SECONDS),
                ) as response:
                    remaining = response.headers.get("X-Discogs-Ratelimit-Remaining")
                    if response.status == 429 or remaining == "0":
                        self._next_request = time.monotonic() + RATE_LIMIT_PAUSE_SECONDS
                    if response.status not in {200, 201}:
                        msg = f"Discogs answered HTTP {response.status} for {path.split('?', maxsplit=1)[0]}"
                        raise DiscogsError(msg, response.status)
                    data: dict[str, Any] = await response.json()
                    return data
            except (aiohttp.ClientError, TimeoutError) as err:
                msg = f"Discogs request failed ({type(err).__name__}) for {path.split('?', maxsplit=1)[0]}"
                raise DiscogsError(msg) from None

    async def username(self) -> str:
        """Return the username the token belongs to."""
        data = await self._get("/oauth/identity")
        return str(data["username"])

    async def collection(self, username: str) -> AsyncIterator[CollectionItem]:
        """Yield every release in the user's collection (folder 0 = all), newest first."""
        page = 1
        while True:
            data = await self._get(
                f"/users/{username}/collection/folders/0/releases",
                {"page": page, "per_page": PAGE_SIZE, "sort": "added", "sort_order": "desc"},
            )
            for entry in data.get("releases") or []:
                yield parse_collection_item(entry)
            pages = int((data.get("pagination") or {}).get("pages") or 1)
            if page >= pages:
                return
            page += 1

    async def release(self, release_id: int) -> DiscogsRelease:
        """Return a release with its tracklist."""
        return parse_release(await self._get(f"/releases/{int(release_id)}"))

    async def main_release(self, master_id: int) -> int:
        """Return the main release of a master."""
        data = await self._get(f"/masters/{int(master_id)}")
        if not data.get("main_release"):
            msg = f"Discogs master {int(master_id)} has no main release"
            raise DiscogsError(msg)
        return int(data["main_release"])

    async def vinyl_versions(self, master_id: int) -> list[Pressing]:
        """Return the vinyl versions of a master (first 100), most owned first."""
        data = await self._get(
            f"/masters/{int(master_id)}/versions",
            {"format": "Vinyl", "per_page": SEARCH_PAGE_SIZE, "sort": "released"},
        )
        return sorted(parse_versions(data), key=lambda v: v.have, reverse=True)

    async def add_to_collection(self, username: str, release_id: int) -> None:
        """
        Add a release to the user's collection (folder 1, "Uncategorized").

        Writes to the user's Discogs account: only when the user asks for it on the page.
        """
        await self._request(
            "POST", f"/users/{username}/collection/folders/1/releases/{int(release_id)}"
        )

    async def search_vinyl(self, query: str, artist: str | None = None) -> list[SearchHit]:
        """
        Return the vinyl releases a free-text database search finds (first page, Discogs' order).

        Used to guess a record that is not in the collection from the titles of the tracks heard
        (guess.py): the titles, and only when they find no record with the tracks in a row, the
        artist too. The search needs a token (checked 2026-12-15).
        """
        params: dict[str, Any] = {
            "q": query,
            "type": "release",
            "format": "Vinyl",
            "per_page": SEARCH_PAGE_SIZE,
        }
        if artist:
            params["artist"] = artist
        data = await self._get("/database/search", params)
        return parse_search_hits(data)
