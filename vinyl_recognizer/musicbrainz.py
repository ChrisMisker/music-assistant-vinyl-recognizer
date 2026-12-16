"""
MusicBrainz client: find the records a run of heard tracks is on, without an account.

Used by the record guesser (guess.py) when the user has no Discogs token, and to fill in an
own record on the page. MusicBrainz needs no account or key; its rules are a meaningful
User-Agent and at most one request a second (https://musicbrainz.org/doc/MusicBrainz_API/
Rate_Limiting). Its data is CC0 (core data); covers come from the Cover Art Archive.

A release is returned as a DiscogsRelease (the record shape the rest of the provider knows) with
a synthetic integer id (MUSICBRAINZ_ID_BASE + 52 bits of the MBID), so it never collides with a
Discogs release id (positive, < 10^9) or an own record (negative). Ids are only used in memory
and in plays' release_id, where an id the collection does not hold shows no record.

Measured 2026-12-15 on 182 played sequences (docs/measurements/2026-12-15-discogs-guess): the
right album after 2 tracks in 51 % with any format (41 % vinyl only), against 68 % for the
Discogs search with a token.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import aiohttp

from .discogs import DiscogsRelease, DiscogsTrack

if TYPE_CHECKING:
    from collections.abc import Callable

API = "https://musicbrainz.org/ws/2"
COVER_ART = "https://coverartarchive.org/release/{mbid}/front-500"
USER_AGENT = (
    "VinylRecognizer/0.2 ( https://github.com/ChrisMisker/music-assistant-vinyl-recognizer )"
)
MIN_INTERVAL_SECONDS = 1.1  # MusicBrainz: at most one request a second per client
BUSY_PAUSE_SECONDS = 5.0  # after a 503 (rate limited or busy)
BUSY_TRIES = 4
TIMEOUT_SECONDS = 20.0
SEARCH_LIMIT = 100
MUSICBRAINZ_ID_BASE = 10**12
_MBID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)
_SIDE = re.compile(r"^([A-Za-z]+)\d")


class MusicBrainzError(Exception):
    """A MusicBrainz request failed (status or network)."""

    def __init__(self, message: str, status: int | None = None) -> None:
        """Keep the HTTP status (None for a network failure)."""
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Placement:
    """Where a recording is on a release, from a recording search."""

    release: str  # MBID
    group: str | None  # release group MBID (the album across its editions)
    medium: int
    offset: int  # 0-based index of the track on its medium
    number: str  # as printed: "A1", "3"
    format: str  # "12\" Vinyl", "CD", ...


def release_number(mbid: str) -> int:
    """Return the integer id a MusicBrainz release gets in the provider."""
    return MUSICBRAINZ_ID_BASE + int(mbid.replace("-", ""), 16) % 2**52  # < 2**53: exact in JS


def is_musicbrainz_number(release_id: int) -> bool:
    """Return whether a release id stands for a MusicBrainz release."""
    return release_id >= MUSICBRAINZ_ID_BASE


def side_of_number(number: str) -> str:
    """Return the side letter of a printed vinyl position ("A1" -> "A"), else ""."""
    found = _SIDE.match(number or "")
    return found.group(1).upper() if found else ""


def is_vinyl(format_name: str | None) -> bool:
    """Return whether a medium format is vinyl (12-inch, 7-inch or plain "Vinyl")."""
    return "vinyl" in (format_name or "").lower()


def _quote(text: str) -> str:
    """Return text as a quoted Lucene phrase."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _credit(names: list[dict[str, Any]] | None) -> str:
    return "".join(
        f"{c.get('name') or (c.get('artist') or {}).get('name') or ''}{c.get('joinphrase') or ''}"
        for c in names or []
    ).strip()


def parse_placements(data: dict[str, Any]) -> list[Placement]:
    """Return every place the recordings of one recording search are on."""
    found = []
    for recording in data.get("recordings") or []:
        for release in recording.get("releases") or []:
            group = (release.get("release-group") or {}).get("id")
            for medium in release.get("media") or []:
                offset = medium.get("track-offset")
                tracks = medium.get("track") or []
                if offset is None or not tracks or not release.get("id"):
                    continue
                found.append(
                    Placement(
                        release=str(release["id"]),
                        group=str(group) if group else None,
                        medium=int(medium.get("position") or 1),
                        offset=int(offset),
                        number=str(tracks[0].get("number") or ""),
                        format=str(medium.get("format") or ""),
                    )
                )
    return found


def parse_release(data: dict[str, Any]) -> DiscogsRelease:
    """Return a release from the JSON of /release/{mbid}?inc=recordings+artist-credits."""
    mbid = str(data["id"])
    artist = _credit(data.get("artist-credit"))
    media = data.get("media") or []
    several = len(media) > 1
    tracks = []
    for medium in media:
        position = int(medium.get("position") or 1)
        for track in medium.get("tracks") or []:
            number = str(track.get("number") or track.get("position") or "")
            side = side_of_number(number)
            if not side and several:
                side = str(position)  # a CD set: each disc on its own, like a side
            length = track.get("length")
            tracks.append(
                DiscogsTrack(
                    position=number
                    if side_of_number(number) or not several
                    else f"{position}-{number}",
                    side=side,
                    artist=_credit(track.get("artist-credit")) or artist,
                    title=str(track.get("title") or "").strip(),
                    duration_seconds=round(float(length) / 1000, 1) if length else None,
                )
            )
    date = str(data.get("date") or "")
    formats = tuple(dict.fromkeys(str(m.get("format")) for m in media if m.get("format")))
    front = bool((data.get("cover-art-archive") or {}).get("front"))
    return DiscogsRelease(
        release_id=release_number(mbid),
        title=str(data.get("title") or "").strip(),
        artist=artist,
        year=int(date[:4]) if date[:4].isdigit() else None,
        formats=formats,
        cover_url=COVER_ART.format(mbid=mbid) if front else None,
        tracks=tuple(tracks),
    )


def best_release(data: dict[str, Any]) -> str | None:
    """
    Return the MBID of the best hit of a release search: the best score, vinyl first.

    Among equal scores a vinyl edition wins; a non-vinyl hit wins only with a clearly better
    score (an album that was never on vinyl, or a misspelled vinyl entry).
    """
    best: tuple[int, int, str] | None = None
    for release in data.get("releases") or []:
        if not release.get("id"):
            continue
        vinyl = any(is_vinyl(m.get("format")) for m in release.get("media") or [])
        score = int(release.get("score") or 0)
        key = (score + (10 if vinyl else 0), int(vinyl), str(release["id"]))
        if best is None or key[:2] > best[:2]:
            best = key
    return best[2] if best else None


def parse_mbid(text: str) -> str | None:
    """Return the release MBID in a pasted musicbrainz.org/release/... address, or None."""
    if "musicbrainz.org/release/" not in text.lower():
        return None
    found = _MBID.search(text)
    return found.group(0).lower() if found else None


class MusicBrainzClient:
    """A paced MusicBrainz client (no account)."""

    def __init__(
        self, session: aiohttp.ClientSession, clock: Callable[[], float] = time.monotonic
    ) -> None:
        """Remember the session; nothing is requested yet."""
        self._session = session
        self._clock = clock
        self._lock = asyncio.Lock()
        self._next_request = 0.0
        self._mbids: dict[int, str] = {}  # release_number -> MBID, for releases seen

    async def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        """
        GET one API path as JSON, paced; raise MusicBrainzError on anything but a 200.

        A 503 (MusicBrainz busy or our rate exceeded, common: seen on about 1 in 10 requests on
        2026-12-15) is tried again after a pause, up to BUSY_TRIES times.
        """
        for attempt in range(1, BUSY_TRIES + 1):
            try:
                return await self._get_once(path, params)
            except MusicBrainzError as err:
                if err.status != 503 or attempt == BUSY_TRIES:
                    raise
        msg = "unreachable"
        raise AssertionError(msg)

    async def _get_once(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            await asyncio.sleep(max(0.0, self._next_request - self._clock()))
            self._next_request = self._clock() + MIN_INTERVAL_SECONDS
            try:
                async with self._session.get(
                    f"{API}{path}",
                    params={**params, "fmt": "json"},
                    headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                    timeout=aiohttp.ClientTimeout(total=TIMEOUT_SECONDS),
                ) as response:
                    if response.status == 503:
                        self._next_request = self._clock() + BUSY_PAUSE_SECONDS
                    if response.status != 200:
                        msg = f"MusicBrainz answered HTTP {response.status} for {path}"
                        raise MusicBrainzError(msg, response.status)
                    data: dict[str, Any] = await response.json()
                    return data
            except (aiohttp.ClientError, TimeoutError) as err:
                msg = f"MusicBrainz request failed ({type(err).__name__}) for {path}"
                raise MusicBrainzError(msg) from None

    async def placements(self, artist: str, title: str) -> list[Placement]:
        """Return where a recording is on releases (by artist and title; title alone if none)."""
        query = f"recording:{_quote(title)}"
        found = parse_placements(
            await self._get(
                "/recording",
                {"query": f"{query} AND artist:{_quote(artist)}", "limit": SEARCH_LIMIT},
            )
            if artist
            else {}
        )
        if not found:  # compilations credit the track artist differently: the title alone
            found = parse_placements(
                await self._get("/recording", {"query": query, "limit": SEARCH_LIMIT})
            )
        for place in found:
            self._mbids[release_number(place.release)] = place.release
        return found

    async def find_release(self, artist: str, title: str) -> str | None:
        """Return the MBID of the release that best fits an artist and album title, or None."""
        query = f"release:{_quote(title)}" + (f" AND artist:{_quote(artist)}" if artist else "")
        return best_release(await self._get("/release", {"query": query, "limit": 25}))

    async def release(self, release: int | str) -> DiscogsRelease:
        """Return a release with its tracklist, by MBID or by the provider's id for it."""
        mbid = release if isinstance(release, str) else self._mbids.get(release)
        if mbid is None:
            msg = f"unknown MusicBrainz release {release}"
            raise MusicBrainzError(msg)
        record = parse_release(
            await self._get(f"/release/{mbid}", {"inc": "recordings+artist-credits"})
        )
        self._mbids[record.release_id] = mbid
        return record
