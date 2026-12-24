"""
MusicBrainz client: find the records a run of heard tracks is on, without an account.

Used by the record guesser (guess.py) when the user has no Discogs token, and to fill in an
own record on the page. MusicBrainz needs no account or key. Its data is CC0 (core data); covers
come from the Cover Art Archive.

Every request goes through Music Assistant's own MusicBrainz provider when it is there
(`mass.metadata.musicbrainz`, as the server's metadata README says a provider should; its
`_api_client.get_data`, OK'd by the MA maintainer on 2026-12-16): MA's mirror, throttler and
30-day cache. When that is missing (an older MA) or fails, the request goes to musicbrainz.org
itself: a meaningful User-Agent and at most one request a second
(https://musicbrainz.org/doc/MusicBrainz_API/Rate_Limiting).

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
    import logging
    from collections.abc import Awaitable, Callable

    # MA's MusicBrainzAPIClient.get_data(endpoint, **params): JSON, or None for 400/401/404
    MaFetch = Callable[..., Awaitable[Any]]

API = "https://musicbrainz.org/ws/2"
COVER_ART = "https://coverartarchive.org/release/{mbid}/front-500"
# the album's cover across its editions: for an edition without one of its own (Long Way Down: only
# the vinyl edition has none, 2026-12-17); 404 when no edition has one
GROUP_COVER_ART = "https://coverartarchive.org/release-group/{mbid}/front-500"
USER_AGENT = (
    "VinylRecognizer/0.3 ( https://github.com/ChrisMisker/music-assistant-vinyl-recognizer )"
)
MIN_INTERVAL_SECONDS = 1.1  # MusicBrainz: at most one request a second per client
BUSY_PAUSE_SECONDS = 5.0  # after a 503 (rate limited or busy)
BUSY_TRIES = 4
TIMEOUT_SECONDS = 20.0
SEARCH_LIMIT = 100
EDITION_LIMIT = 10  # editions offered when filling in a record
VIA_MA = "Music Assistant's MusicBrainz"
DIRECT = "musicbrainz.org"
MUSICBRAINZ_ID_BASE = 10**12
_MBID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)
_SIDE = re.compile(r"^([A-Za-z]+)\d")
_BARCODE = re.compile(r"^\d{8,14}$")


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


@dataclass(frozen=True)
class Edition:
    """One edition of an album, from a release search: to pick from when filling in a record."""

    mbid: str
    artist: str
    title: str
    year: int | None
    country: str
    formats: str  # "2x12\" Vinyl", "CD"
    label: str  # "Vertigo 6360 700"
    tracks: int
    vinyl: bool
    score: int

    def describe(self) -> str:
        """Return one line to tell the editions apart."""
        parts = [str(self.year) if self.year else "", self.country, self.formats, self.label]
        if self.tracks:
            parts.append(f"{self.tracks} tracks")
        return " · ".join(p for p in parts if p)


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


# where a service's credit of several acts splits: "Bruno Mars, Anderson .Paak & Silk Sonic"
_CREDIT_SPLIT = re.compile(
    r"\s*(?:&|,|\+|/|\b(?:and|feat|featuring|ft|with|vs|x)\b\.?)\s*", re.IGNORECASE
)


def artist_query(artist: str) -> str:
    """
    Return the artist part of a recording search: the credit, or any of its acts.

    A service credits a collaboration as one line ("Bruno Mars, Anderson .Paak & Silk Sonic")
    where MusicBrainz credits the album to one act ("Silk Sonic"), and the line alone found only
    compilations (2026-12-24): the album never came in. A single act gives the phrase alone.
    """
    acts = [artist]
    for part in _CREDIT_SPLIT.split(artist):
        if len(part := part.strip()) > 1 and part.casefold() not in {a.casefold() for a in acts}:
            acts.append(part)
    if len(acts) == 1:
        return f"artist:{_quote(artist)}"
    return "artist:(" + " OR ".join(_quote(a) for a in acts) + ")"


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
    """Return a release from /release/{mbid}?inc=recordings+artist-credits+release-groups."""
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
    group = (data.get("release-group") or {}).get("id")
    # an edition without a scan of its own (often the vinyl) shows the album's cover
    cover = (
        COVER_ART.format(mbid=mbid)
        if front
        else GROUP_COVER_ART.format(mbid=group)
        if group
        else None
    )
    return DiscogsRelease(
        release_id=release_number(mbid),
        title=str(data.get("title") or "").strip(),
        artist=artist,
        year=int(date[:4]) if date[:4].isdigit() else None,
        formats=formats,
        cover_url=cover,
        tracks=tuple(tracks),
    )


def _formats(media: list[dict[str, Any]]) -> str:
    counts: dict[str, int] = {}
    for medium in media:
        name = str(medium.get("format") or "")
        if name:
            counts[name] = counts.get(name, 0) + 1
    return ", ".join(f"{n}x{name}" if n > 1 else name for name, n in counts.items())


def _label(label_info: list[dict[str, Any]] | None) -> str:
    for info in label_info or []:
        name = str((info.get("label") or {}).get("name") or "")
        number = str(info.get("catalog-number") or "")
        if number.casefold() == "[none]":
            number = ""
        if name or number:
            return f"{name} {number}".strip()
    return ""


def parse_editions(data: dict[str, Any]) -> list[Edition]:
    """
    Return the editions of a release search, the best first: the best score, vinyl first.

    Among equal scores a vinyl edition wins; a non-vinyl hit wins only with a clearly better
    score (an album that was never on vinyl, or a misspelled vinyl entry).
    """
    editions = []
    for release in data.get("releases") or []:
        if not release.get("id"):
            continue
        media = release.get("media") or []
        date = str(release.get("date") or "")
        editions.append(
            Edition(
                mbid=str(release["id"]),
                artist=_credit(release.get("artist-credit")),
                title=str(release.get("title") or ""),
                year=int(date[:4]) if date[:4].isdigit() else None,
                country=str(release.get("country") or ""),
                formats=_formats(media),
                label=_label(release.get("label-info")),
                tracks=int(release.get("track-count") or 0)
                or sum(int(m.get("track-count") or 0) for m in media),
                vinyl=any(is_vinyl(m.get("format")) for m in media),
                score=int(release.get("score") or 0),
            )
        )
    # stable: equal keys keep MusicBrainz's own order
    editions.sort(key=lambda e: (e.score + (10 if e.vinyl else 0), e.vinyl), reverse=True)
    return editions


def parse_barcode(text: str) -> str | None:
    """Return the digits of a typed barcode (EAN/UPC, 8 to 14 digits; spaces, dashes allowed)."""
    digits = re.sub(r"[\s-]", "", text)
    return digits if _BARCODE.match(digits) else None


def parse_mbid(text: str) -> str | None:
    """Return the release MBID in a pasted musicbrainz.org/release/... address, or None."""
    if "musicbrainz.org/release/" not in text.lower():
        return None
    found = _MBID.search(text)
    return found.group(0).lower() if found else None


class MusicBrainzClient:
    """A MusicBrainz client (no account): through MA's MusicBrainz, else paced to musicbrainz.org."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        clock: Callable[[], float] = time.monotonic,
        *,
        via_music_assistant: Callable[[], MaFetch | None] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        """
        Remember the session; nothing is requested yet.

        via_music_assistant returns MA's MusicBrainz fetch (get_data) at the time of a request,
        or None while MA has none.
        """
        self._session = session
        self._clock = clock
        self._via_ma = via_music_assistant
        self._logger = logger
        self._lock = asyncio.Lock()
        self._next_request = 0.0
        self._mbids: dict[int, str] = {}  # release_number -> MBID, for releases seen
        self.route: str | None = None  # where the last answer came from (VIA_MA or DIRECT)

    def _ma_fetch(self) -> MaFetch | None:
        if self._via_ma is None:
            return None
        try:
            return self._via_ma()
        except Exception:  # noqa: BLE001 - MA's internals may change: then ask MusicBrainz itself
            return None

    def _note_route(self, route: str, reason: str = "") -> None:
        if route != self.route and self._logger is not None:
            self._logger.info("MusicBrainz: asking %s%s", route, reason)
        self.route = route

    async def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        """
        GET one API path as JSON; raise MusicBrainzError when there is no answer.

        Through MA's MusicBrainz when it is there (its throttler, retries and cache; None, its
        answer for 400/401/404, becomes a 404). Anything else it raises sends the request to
        musicbrainz.org itself, paced; a 503 there (busy or our rate exceeded, common: about
        1 in 10 requests on 2026-12-15) is tried again after a pause, up to BUSY_TRIES times.
        """
        if (fetch := self._ma_fetch()) is not None:
            if (data := await self._get_via_ma(fetch, path, params)) is not None:
                return data
        elif self.route != DIRECT:
            self._note_route(DIRECT)
        for attempt in range(1, BUSY_TRIES + 1):
            try:
                return await self._get_once(path, params)
            except MusicBrainzError as err:
                if err.status != 503 or attempt == BUSY_TRIES:
                    raise
        msg = "unreachable"
        raise AssertionError(msg)

    async def _get_via_ma(
        self, fetch: MaFetch, path: str, params: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Return MA's answer; None to ask musicbrainz.org itself; a 404 MusicBrainzError."""
        try:
            data = await fetch(path.lstrip("/"), **{k: str(v) for k, v in params.items()})
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001 - MA's internals: fall back, never fail
            self._note_route(DIRECT, f" (Music Assistant's failed: {type(err).__name__})")
            return None
        if data is None:  # MA's answer to a 400/401/404
            self._note_route(VIA_MA)
            msg = f"MusicBrainz has no answer for {path}"
            raise MusicBrainzError(msg, 404)
        if not isinstance(data, dict):
            self._note_route(DIRECT, " (Music Assistant's answer was not JSON)")
            return None
        self._note_route(VIA_MA)
        return data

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
                {"query": f"{query} AND {artist_query(artist)}", "limit": SEARCH_LIMIT},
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
        editions = await self.find_editions(artist, title)
        return editions[0].mbid if editions else None

    async def find_editions(self, artist: str, title: str) -> list[Edition]:
        """Return the editions that fit an artist and album title, the best first (at most 10)."""
        query = f"release:{_quote(title)}" + (f" AND artist:{_quote(artist)}" if artist else "")
        found = parse_editions(await self._get("/release", {"query": query, "limit": 25}))
        return found[:EDITION_LIMIT]

    async def find_by_barcode(self, barcode: str) -> list[Edition]:
        """Return the editions with a barcode (digits only), the best first."""
        found = parse_editions(await self._get("/release", {"query": f"barcode:{barcode}"}))
        return found[:EDITION_LIMIT]

    async def release(self, release: int | str) -> DiscogsRelease:
        """Return a release with its tracklist, by MBID or by the provider's id for it."""
        mbid = release if isinstance(release, str) else self._mbids.get(release)
        if mbid is None:
            msg = f"unknown MusicBrainz release {release}"
            raise MusicBrainzError(msg)
        record = parse_release(
            await self._get(f"/release/{mbid}", {"inc": "recordings+artist-credits+release-groups"})
        )
        self._mbids[record.release_id] = mbid
        return record
