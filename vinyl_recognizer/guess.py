"""
Guess the record that plays from the tracks heard, when it is not in the user's collection.

After two recognized tracks in a row that are on none of the user's records, a finder looks for
records with them: with the user's Discogs token one Discogs search with their titles together
(no artist: compilations are credited to "Various") finds vinyl releases and the tracklists of
the top masters are read (DiscogsFinder); when none of them has the tracks in a row, one more
search adds the artist (short, common titles drown in other records: Tom Odell's "Another Love"
and "I Know", 2026-12-17); without a token MusicBrainz is searched per track
(MusicBrainzFinder, no account). Every record that has the heard tracks consecutively on one side
becomes a candidate. Each later recognized track keeps the candidates
where it comes next (or opens the next side) and drops the others; when it drops all of them,
the last three titles are searched again. The candidates reach the engine through RecordLookup
exactly like collection records, so the engine's record context (play order between records,
predictions, confirmation at the gap) works on them unchanged.

A guessed record is not trusted at once (CollectionTrack.guessed): its predictions are confirmed
by a recognition (a local hit, or one service check at the gap), never by their length alone, and
nothing is renamed backwards from it. It becomes trusted once GUESS_TRUST_TRACKS heard tracks in a
row fit it and no other candidate is left. Measured offline on 182 played sequences (2026-12-15,
docs/measurements/2026-12-15-discogs-guess): after 2 tracks the candidates agreed on the right 3rd
track in 69 %, after 3 tracks one record was left and right in 60 %, wrong in 7 % (mostly a box
set whose sides are a studio album's: the names were right, the record cannot be told apart).
MusicBrainz found the right album after 2 tracks in 51 % (any format), Discogs in 68 %.

Candidates are kept in memory only, for at most GUESS_MAX_AGE_SECONDS (Discogs API terms: content
shown at most 6 hours old). MA-independent (the Discogs and MusicBrainz clients only).
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol

from .collection import CollectionTrack, same_artist, similar_title
from .discogs import DiscogsError, DiscogsRelease
from .musicbrainz import GROUP_COVER_ART, MusicBrainzError, is_vinyl, side_of_number

if TYPE_CHECKING:
    import logging
    from collections.abc import Awaitable, Callable, Hashable

    from .discogs import DiscogsClient, SearchHit
    from .musicbrainz import MusicBrainzClient, Placement

GUESS_MIN_TRACKS = 2  # heard tracks in a row before the first search
GUESS_SEARCH_TITLES = 3  # at most this many of the last titles in one search
GUESS_MAX_MASTERS = 8  # tracklists read per search (the right one was in the top 8 in 133/140)
GUESS_TRUST_TRACKS = 3  # heard tracks in a row on one record, the only candidate left: trusted
GUESS_SEQUENCE_GAP_SECONDS = 20 * 60.0  # recognitions further apart start a new sequence
GUESS_MAX_AGE_SECONDS = 6 * 3600.0  # Discogs terms: nothing shown from a copy older than 6 h
GUESS_MIN_SEARCH_INTERVAL_SECONDS = 60.0  # between two searches
GUESS_MAX_SEARCHES_PER_HOUR = 12
# a position numbered per disc ("1-2", "8-3"): a box set or a multi-disc compilation
_DISC_POSITION = re.compile(r"^\d+-\d+$")

# edition words a service adds to a title that a record's tracklist does not have
_EDITION = re.compile(
    r"\s*[\(\[][^)\]]*\b(remaster(ed)?|version|edit|mono|stereo|mix|hidden track)\b[^)\]]*[\)\]]",
    re.IGNORECASE,
)
_EDITION_SUFFIX = re.compile(
    r"\s+-\s+.*\b(remaster(ed)?|version|edit|mono|stereo)\b.*$", re.IGNORECASE
)


_RIGHT_QUOTE = "\N{RIGHT SINGLE QUOTATION MARK}"
_LEFT_QUOTE = "\N{LEFT SINGLE QUOTATION MARK}"


def search_title(title: str) -> str:
    """Return a title as searched: without edition words, typographic quotes made plain."""
    title = _EDITION_SUFFIX.sub("", _EDITION.sub("", title))
    return title.replace(_RIGHT_QUOTE, "'").replace(_LEFT_QUOTE, "'").strip()


@dataclass
class _Heard:
    artist: str
    title: str
    at: float


@dataclass
class _Candidate:
    """One record the heard tracks can be on."""

    release: DiscogsRelease
    have: int  # how common it is: Discogs users owning it, or MusicBrainz editions of it
    master_id: int | None  # Discogs: the master (its pressings can be added to the collection)
    link: str | None  # the release's page, for the user
    tracks: list[CollectionTrack]
    last_index: int  # tracklist index of the last heard track on this record
    chain: int  # heard tracks in a row that fit this record
    found_at: float = field(default=0.0)


def _likeliest_first(candidate: _Candidate) -> tuple[bool, int, int]:
    """
    Order the candidates of a guess: the record most likely played first.

    Box sets and collections hold an album in the same order, so the heard tracks often leave
    several records (Doors L.A. Woman 2026-12-27: 8). Measured on the 15 guesses with several
    records of 2026-12-26/27 (debug-recordings/regression/guess-likeliest-20261228.txt): first the
    records not numbered per disc (box sets, multi-disc compilations), then the most common, then
    the fewest tracks (an album over a collection) picked the played record 15 times; the most
    common alone 10 times.
    """
    position = candidate.tracks[candidate.last_index].position
    return (bool(_DISC_POSITION.match(position)), -candidate.have, len(candidate.tracks))


def _record_tracks(release: DiscogsRelease, link: str | None = None) -> list[CollectionTrack]:
    return [
        CollectionTrack(
            release_id=release.release_id,
            release_title=release.title,
            release_artist=release.artist,
            year=release.year,
            cover_url=release.cover_url,
            track_index=index,
            position=track.position,
            side=track.side,
            artist=track.artist,
            title=track.title,
            duration_seconds=track.duration_seconds,
            guessed=True,
            release_link=link,
        )
        for index, track in enumerate(release.tracks)
    ]


def placements(tracks: list[CollectionTrack], titles: list[str]) -> list[int]:
    """Return the indices of the last title wherever the titles are consecutive on one side."""
    found = []
    for start in range(len(tracks) - len(titles) + 1):
        window = tracks[start : start + len(titles)]
        if len({track.side for track in window}) == 1 and all(
            similar_title(title, track.title) for title, track in zip(titles, window, strict=True)
        ):
            found.append(start + len(titles) - 1)
    return found


def _fits_next(tracks: list[CollectionTrack], last: int, title: str) -> int | None:
    """Return the index of the track after `last` if it has this title (next side too), else None."""
    following = last + 1
    if following >= len(tracks) or not similar_title(title, tracks[following].title):
        return None
    if tracks[following].side != tracks[last].side and not tracks[following].side:
        return None
    return following


@dataclass(frozen=True)
class Found:
    """A record a finder found for the heard tracks (the guesser checks their order on it)."""

    release: DiscogsRelease
    popularity: int  # larger = more common (picks the one to show among several)
    master_id: int | None = None  # Discogs only
    link: str | None = None  # the release's page


class RecordFinder(Protocol):
    """Where records are searched: Discogs with the user's token, else MusicBrainz."""

    source: str  # for logs: "Discogs", "MusicBrainz"
    popularity: str  # what Found.popularity counts, for logs

    async def find(self, heard: list[tuple[str, str]]) -> list[Found]:
        """Return records that may hold the heard (artist, title) tracks, best first."""
        ...


class DiscogsFinder:
    """One free-text search with the titles together, then one release of each top master."""

    source = "Discogs"
    popularity = "have"

    def __init__(self, client: DiscogsClient) -> None:
        """Search through this client (it holds the user's token)."""
        self._client = client

    async def find(self, heard: list[tuple[str, str]]) -> list[Found]:
        """
        Return one release of each of the top masters for the titles.

        First the titles alone (compilations are credited to "Various", so an artist would miss
        them); when no release read has the heard titles in a row on one side, the titles with
        the artist heard most (the last one on a tie) once more.
        """
        query = " ".join(search_title(title) for _, title in heard)
        seen: set[int] = set()
        found = await self._read(await self._client.search_vinyl(query), seen)
        titles = [title for _, title in heard]
        if any(placements(_record_tracks(f.release), titles) for f in found):
            return found
        artists = [artist for artist, _ in heard if artist]
        if not artists:
            return found
        counts = Counter(artists)
        artist = max(reversed(artists), key=lambda a: counts[a])
        return found + await self._read(await self._client.search_vinyl(query, artist), seen)

    async def _read(self, hits: list[SearchHit], seen: set[int]) -> list[Found]:
        """Read one release of each of the top masters not read yet."""
        picked = []
        for hit in hits:
            key = hit.master_id if hit.master_id is not None else -hit.release_id
            if key in seen:
                continue
            seen.add(key)
            picked.append(hit)
            if len(picked) >= GUESS_MAX_MASTERS:
                break
        return [
            Found(
                await self._client.release(h.release_id),
                h.have,
                master_id=h.master_id,
                link=f"https://www.discogs.com/release/{h.release_id}",
            )
            for h in picked
        ]


class MusicBrainzFinder:
    """
    Per heard track one recording search (artist and title), cached; no account needed.

    A release counts when the heard tracks are consecutive on one of its media (and one side);
    releases are grouped by release group (an album across its editions), the groups ranked by
    how many editions have the order, and one edition of each top group read (vinyl first).
    """

    source = "MusicBrainz"
    popularity = "editions"
    CACHE_SIZE = 30

    def __init__(self, client: MusicBrainzClient) -> None:
        """Search through this client."""
        self._client = client
        self._cache: dict[tuple[str, str], list[Placement]] = {}

    async def _placements(self, artist: str, title: str) -> list[Placement]:
        key = (artist, search_title(title))
        if key not in self._cache:
            self._cache[key] = await self._client.placements(artist, key[1])
            while len(self._cache) > self.CACHE_SIZE:
                del self._cache[next(iter(self._cache))]
        return self._cache[key]

    async def find(self, heard: list[tuple[str, str]]) -> list[Found]:
        """Return one edition of each top release group with the heard tracks in order."""
        places = [await self._placements(artist, title) for artist, title in heard]
        later = [
            {(p.release, p.medium, p.offset, side_of_number(p.number)) for p in found}
            for found in places[1:]
        ]
        groups: dict[Hashable, list[Placement]] = defaultdict(list)
        for first in places[0]:
            side = side_of_number(first.number)
            if all(
                (first.release, first.medium, first.offset + step, side) in seen
                for step, seen in enumerate(later, start=1)
            ):
                editions = groups[first.group or first.release]
                if all(e.release != first.release for e in editions):
                    editions.append(first)
        ranked = sorted(groups.values(), key=len, reverse=True)[:GUESS_MAX_MASTERS]
        found = []
        for editions in ranked:
            edition = next((e for e in editions if is_vinyl(e.format)), editions[0])
            release = await self._client.release(edition.release)
            if release.cover_url is None and edition.group:
                # the vinyl edition often has no scan; the album's cover then
                release = replace(release, cover_url=GROUP_COVER_ART.format(mbid=edition.group))
            found.append(
                Found(
                    release,
                    len(editions),
                    link=f"https://musicbrainz.org/release/{edition.release}",
                )
            )
        return found


class RecordGuesser:
    """The records the tracks heard can be on, found by a search (see module doc)."""

    def __init__(
        self,
        finder: RecordFinder,
        logger: logging.Logger,
        on_ready: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        run_blocking: Callable[..., Awaitable[Any]] = asyncio.to_thread,
    ) -> None:
        """
        Search through finder; on_ready is called when new candidates are known.

        run_blocking runs the matching of the found records' tracklists off the event loop.
        """
        self._finder = finder
        self._run_blocking = run_blocking
        self._logger = logger
        self._on_ready = on_ready
        self._clock = clock
        self._heard: list[_Heard] = []
        self._candidates: list[_Candidate] = []
        self._task: asyncio.Task[None] | None = None
        self._searches: list[float] = []
        self._hidden: frozenset[int] = frozenset()  # records the user closed the card for
        self.searches = 0  # for tests and logs
        # reads the user's own records a guess may be (RecordLookup.read_own_copies)
        self._own_copies: Callable[[DiscogsRelease], Awaitable[list[DiscogsRelease]]] | None = None

    def use_collection(
        self, own_copies: Callable[[DiscogsRelease], Awaitable[list[DiscogsRelease]]]
    ) -> None:
        """Check found records against the user's collection: own_copies reads the user's copies."""
        self._own_copies = own_copies

    # --- what the engine heard -------------------------------------------------------------

    def note_known(self) -> None:
        """Forget the guess: a recognized track is on one of the user's records."""
        self._heard.clear()
        self._candidates.clear()

    def heard_track(self, artist: str, title: str) -> None:
        """Note a recognized track that is on none of the user's records (in playing order)."""
        now = self._clock()
        if self._heard:
            last = self._heard[-1]
            if similar_title(last.title, title) and same_artist(last.artist, artist):
                return  # the same passage asked again (the engine looks a track up more than once)
            if now - last.at > GUESS_SEQUENCE_GAP_SECONDS:
                self._heard.clear()
        self._heard.append(_Heard(artist, title, now))
        del self._heard[:-GUESS_SEARCH_TITLES]
        self._expire(now)
        if self._candidates:
            self._advance(title)
        if not self._candidates and len(self._heard) >= GUESS_MIN_TRACKS:
            self._search_soon()

    def _advance(self, title: str) -> None:
        kept = []
        for candidate in self._candidates:
            following = _fits_next(candidate.tracks, candidate.last_index, title)
            if following is not None:
                candidate.last_index = following
                candidate.chain += 1
                kept.append(candidate)
        if kept:
            if len(kept) < len(self._candidates):
                self._logger.info(
                    "RECORD GUESS: %s follows on %s; dropped %d other record(s)",
                    title,
                    ", ".join(f"{c.release.title} [{c.release.release_id}]" for c in kept),
                    len(self._candidates) - len(kept),
                )
            self._candidates = kept
            return
        self._logger.info(
            "RECORD GUESS: %s is not next on any guessed record (%s): searching again",
            title,
            ", ".join(c.release.title for c in self._candidates),
        )
        self._candidates = []

    def _expire(self, now: float) -> None:
        self._candidates = [c for c in self._candidates if now - c.found_at < GUESS_MAX_AGE_SECONDS]

    # --- the search ---------------------------------------------------------------------------

    def _search_soon(self) -> None:
        if self._task is not None and not self._task.done():
            return
        now = self._clock()
        self._searches = [at for at in self._searches if now - at < 3600.0]
        if self._searches and now - self._searches[-1] < GUESS_MIN_SEARCH_INTERVAL_SECONDS:
            return
        if len(self._searches) >= GUESS_MAX_SEARCHES_PER_HOUR:
            return
        self._searches.append(now)
        heard = list(self._heard)
        self._task = asyncio.get_running_loop().create_task(self._search(heard))

    @property
    def source(self) -> str:
        """Where records are searched ("Discogs" or "MusicBrainz")."""
        return self._finder.source

    async def _search(self, heard: list[_Heard]) -> None:
        self.searches += 1
        result = await self._find(heard)
        if result is None:
            return
        candidates, titles = result
        if await self._in_collection(candidates, titles):
            self._candidates = []
            if self._on_ready is not None:
                self._on_ready()  # the engine looks the tracks up again and finds the user's record
            return
        # tracks heard while the search ran must fit too
        later = self._heard[len(heard) :] if self._heard[: len(heard)] == heard else []
        self._candidates = sorted(candidates, key=_likeliest_first)
        for track in later:
            if self._candidates:
                self._advance(track.title)
        if not self._candidates:
            self._logger.info(
                "RECORD GUESS: %s knows no record with %s in this order",
                self._finder.source,
                " / ".join(titles),
            )
            return
        self._logger.info(
            "RECORD GUESS (%s): %s -> %s",
            self._finder.source,
            " / ".join(titles),
            "; ".join(
                f"{c.tracks[c.last_index].position} on {c.release.artist} - {c.release.title} "
                f"[{c.release.release_id}, {c.have} {self._finder.popularity}]"
                for c in self._candidates
            ),
        )
        if self._on_ready is not None:
            self._on_ready()

    async def _find(self, heard: list[_Heard]) -> tuple[list[_Candidate], list[str]] | None:
        """
        Return the records with the heard titles in this order, and the titles searched.

        The oldest titles can be another record's (a record change within the sequence gap):
        without a record for all of them, the newest ones alone are searched (MusicBrainz: no new
        request). None when a search failed.
        """
        for start in range(len(heard) - GUESS_MIN_TRACKS + 1):
            searched = heard[start:]
            titles = [h.title for h in searched]
            try:
                found = await self._finder.find([(h.artist, h.title) for h in searched])
            except (DiscogsError, MusicBrainzError) as err:
                self._logger.info(
                    "RECORD GUESS: %s search failed (%s): no guess", self._finder.source, err
                )
                return None
            except asyncio.CancelledError:
                raise
            except Exception:
                self._logger.exception("RECORD GUESS: search failed")
                return None
            candidates: list[_Candidate] = await self._run_blocking(
                self._read_candidates, found, titles
            )
            if candidates:
                return candidates, titles
        return [], [h.title for h in heard]

    async def _in_collection(self, candidates: list[_Candidate], titles: list[str]) -> bool:
        """
        Return True when a found record is the user's own, read now: no guess then.

        The user's copy (this pressing, or one of the same name) holds the heard titles in this
        order (placements); otherwise it stays an ordinary guess.
        """
        if self._own_copies is None:
            return False
        for candidate in candidates:
            for own in await self._own_copies(candidate.release):
                if await self._run_blocking(placements, _record_tracks(own), titles):
                    self._logger.info(
                        "RECORD GUESS: %s - %s [%d] is in your collection: its tracklist read, "
                        "used as your record (%s)",
                        own.artist,
                        own.title,
                        own.release_id,
                        " / ".join(titles),
                    )
                    return True
        return False

    def _read_candidates(self, found: list[Found], titles: list[str]) -> list[_Candidate]:
        candidates = []
        now = self._clock()
        for one in found:
            tracks = _record_tracks(one.release, one.link)
            if places := placements(tracks, titles):
                candidates.append(
                    _Candidate(
                        one.release,
                        one.popularity,
                        one.master_id,
                        one.link,
                        tracks,
                        places[0],
                        len(titles),
                        now,
                    )
                )
        return candidates

    # --- what the engine asks (RecordLookup) --------------------------------------------------

    def _trusted(self, candidate: _Candidate) -> bool:
        return candidate.chain >= GUESS_TRUST_TRACKS and len(self._candidates) == 1

    def _mark(self, candidate: _Candidate, track: CollectionTrack) -> CollectionTrack:
        return replace(track, guessed=not self._trusted(candidate))

    def _candidate(self, release_id: int) -> _Candidate | None:
        return next((c for c in self._candidates if c.release.release_id == release_id), None)

    def agreed(self, track: CollectionTrack) -> bool:
        """
        Return whether every guessed record has this track next, after >= 2 heard tracks in a row.

        Box sets and series hold the album in the same order, so the candidates of a right guess
        often stay several (Otis Redding 2026-12-26: The Dock of the Bay + 3 collections); when they
        all predict the same next track, one service answer against it is held back as against a
        record of the collection (EPMD's "Let the Funk Flow" for B5 Nobody Knows You).
        """
        if not self._candidates:
            return False
        for candidate in self._candidates:
            following = candidate.last_index + 1
            if (
                candidate.chain < GUESS_MIN_TRACKS
                or following >= len(candidate.tracks)
                or not similar_title(candidate.tracks[following].title, track.title)
            ):
                return False
        return True

    def has(self, release_id: int) -> bool:
        """Return whether a release is one of the guessed records."""
        return self._candidate(release_id) is not None

    def lookup(self, artist: str, title: str) -> list[CollectionTrack]:
        """Return where a heard track is on the guessed records, the likeliest record first."""
        found = []
        for candidate in self._candidates:
            current = candidate.tracks[candidate.last_index]
            if similar_title(title, current.title):
                found.append(self._mark(candidate, current))
                continue
            found.extend(
                self._mark(candidate, track)
                for track in candidate.tracks
                if similar_title(title, track.title)
            )
        return found

    def following(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the next track on the same side of a guessed record."""
        candidate = self._candidate(track.release_id)
        if candidate is None or track.track_index + 1 >= len(candidate.tracks):
            return None
        after = candidate.tracks[track.track_index + 1]
        return self._mark(candidate, after) if after.side == track.side else None

    def preceding(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the track before on the same side of a guessed record."""
        candidate = self._candidate(track.release_id)
        if candidate is None or track.track_index < 1:
            return None
        before = candidate.tracks[track.track_index - 1]
        return self._mark(candidate, before) if before.side == track.side else None

    def track_at(self, release_id: int, position: str) -> CollectionTrack | None:
        """Return the track at a position of a guessed record."""
        candidate = self._candidate(release_id)
        if candidate is None:
            return None
        track = next((t for t in candidate.tracks if t.position == position), None)
        return None if track is None else self._mark(candidate, track)

    def on_record(self, release_id: int, title: str) -> list[CollectionTrack]:
        """Return the tracks of a guessed record with a similar title."""
        candidate = self._candidate(release_id)
        if candidate is None:
            return []
        return [self._mark(candidate, t) for t in candidate.tracks if similar_title(t.title, title)]

    def for_display(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the track as read for this guess (at most 6 h old: Discogs' rule)."""
        candidate = self._candidate(track.release_id)
        if candidate is None or self._clock() - candidate.found_at >= GUESS_MAX_AGE_SECONDS:
            return None
        return self._mark(candidate, candidate.tracks[track.track_index])

    def have_counts(self, tracks: list[CollectionTrack]) -> dict[int, int]:
        """Return per guessed release how common it is (Found.popularity; picks one to show)."""
        counts = {}
        for track in tracks:
            if (candidate := self._candidate(track.release_id)) is not None:
                counts[track.release_id] = candidate.have
        return counts

    # --- what the page shows and the user decides ---------------------------------------------

    def view(self) -> dict[str, Any] | None:
        """Return the current guess for the page, or None when there is none."""
        self._expire(self._clock())
        if not self._candidates:
            if self._task is not None and not self._task.done():
                # the first search runs (a few seconds; MusicBrainz ~1 s per request)
                return {
                    "source": self._finder.source,
                    "heard": [h.title for h in self._heard],
                    "searching": True,
                    "decided": False,
                    "candidates": [],
                }
            return None
        if {c.release.release_id for c in self._candidates} <= self._hidden:
            return None  # closed by the user; it keeps working, and a new guess shows again
        ranked = self._candidates  # the likeliest first (_likeliest_first)
        return {
            "source": self._finder.source,
            "heard": [h.title for h in self._heard],
            "searching": False,
            "decided": len(ranked) == 1 and self._trusted(ranked[0]),
            "candidates": [
                {
                    "release_id": c.release.release_id,
                    "artist": c.release.artist,
                    "title": c.release.title,
                    "year": c.release.year,
                    "formats": list(c.release.formats),
                    "cover_url": c.release.cover_url,
                    "link": c.link,
                    "popularity": c.have,
                    "popularity_label": self._finder.popularity,
                    "position": c.tracks[c.last_index].position,
                    "next_title": (
                        c.tracks[c.last_index + 1].title
                        if c.last_index + 1 < len(c.tracks)
                        and c.tracks[c.last_index + 1].side == c.tracks[c.last_index].side
                        else None
                    ),
                    "can_add_to_discogs": self._finder.source == "Discogs",
                }
                for c in ranked
            ],
        }

    def pick(self, release_id: int) -> bool:
        """Keep only this guessed record and trust it (the user said it is the one)."""
        candidate = self._candidate(release_id)
        if candidate is None:
            return False
        candidate.chain = max(candidate.chain, GUESS_TRUST_TRACKS)
        self._candidates = [candidate]
        self._logger.info(
            "RECORD GUESS: the user picked %s - %s [%d]",
            candidate.release.artist,
            candidate.release.title,
            release_id,
        )
        if self._on_ready is not None:
            self._on_ready()  # the playing track shows this record's names at once
        return True

    def hide(self) -> None:
        """
        Stop showing the current guess on the page (the user closed it, 2026-12-17).

        The guess itself goes on: the playing record's tracks are still placed on it. Another
        record guessed later is shown again.
        """
        self._hidden = frozenset(c.release.release_id for c in self._candidates)
        self._logger.info("RECORD GUESS: the user closed the card")

    def guessed_release(self, release_id: int) -> DiscogsRelease | None:
        """Return a guessed record as read (to save it as the user's own record)."""
        candidate = self._candidate(release_id)
        return None if candidate is None else candidate.release

    def master_of(self, release_id: int) -> int | None:
        """Return the Discogs master of a guessed record (its pressings), if any."""
        candidate = self._candidate(release_id)
        return None if candidate is None else candidate.master_id

    def forget(self, release_id: int) -> None:
        """Drop a guessed record that became the user's own (saved or added to Discogs)."""
        self._candidates = [c for c in self._candidates if c.release.release_id != release_id]
        self._heard.clear()

    def close(self) -> None:
        """Stop a running search."""
        if self._task is not None:
            self._task.cancel()
