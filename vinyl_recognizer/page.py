"""
The provider's own page (Music Assistant provider pages): history, learned tracks, records.

MA-independent: ``PageApi.handle`` answers one request with a status and a JSON payload (or
the page's HTML), so it is tested without a server; provider.py turns that into an aiohttp
response. The page runs sandboxed in its own origin and calls these sub-paths of its address:

- ``""``: the page (page.html)
- ``api/history?before=<unix time>``: the latest plays, and what plays now
- ``api/tracks?offset=<n>``, ``api/tracks/<id>``: learned tracks, a part at a time (each record
  once per answer, in ``records``); one track's learned plays
- ``api/records?offset=<n>``, ``api/records/<id>``: the collection, a part at a time; one
  record's tracks
- POST ``api/tracks/<id>/rename`` (JSON ``{artist, title}``), ``api/tracks/<id>/forget``,
  ``api/plays/<passage id>/forget``: only for a user who may change provider settings
- POST ``api/tracks/<id>/link``, ``api/plays/<passage id>/link`` (JSON ``{release_id,
  position}``, ``release_id`` null = unlink a track): which record track a learned track is (all
  its plays, also next time), or one play only
- POST ``api/records/refresh`` (the Discogs collection list now; tracklists are read when a record
  plays or is opened),
  ``api/records/<id>/refresh`` (one tracklist again)
- POST ``api/discogs/connect`` (JSON ``{token}``): check a Discogs token and save it in the
  provider's settings (Music Assistant then reloads the provider)
- POST ``api/records/own`` (a new own record: JSON ``{title, artist, year, cover_url,
  tracklist}``), ``api/records/<id>/edit``, ``api/records/<id>/delete`` (own records only)
- ``api/probable``: records guessed for plays that are none of the user's records;
  ``api/probable/<id>/pressings``; POST ``api/probable/<id>/save`` (as an own record),
  ``.../add`` (JSON ``{pressing_id}``: to the Discogs collection), ``.../forget`` (not mine)

Discogs content is shown only when its copy is at most 6 hours old (API terms, 5.): a stale
release is fetched again first, and without Discogs the service's names are shown instead.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .collection import (
    DISPLAY_MAX_AGE_HOURS,
    STATE_USERNAME,
    is_own,
    parse_tracklist,
    refresh_collection_list,
    refresh_for_display,
    same_artist,
    sync_collection,
)
from .database import is_discogs_image
from .discogs import DiscogsError, parse_discogs_link
from .history import KEEP_DAYS
from .musicbrainz import (
    Edition,
    MusicBrainzError,
    is_musicbrainz_number,
    parse_barcode,
    parse_mbid,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from .collection import CollectionStore
    from .database import FingerprintDatabase
    from .discogs import DiscogsClient, DiscogsRelease
    from .guess import RecordGuesser
    from .history import HistoryStore
    from .musicbrainz import MusicBrainzClient

PAGE_FILE = Path(__file__).with_name("page.html")
HISTORY_PAGE_SIZE = 50
# Learned tracks and records go to the page a part at a time: inside the Music Assistant app the
# page's requests are relayed with at most 1 MiB per answer (frontend #3764, 2026-12-25). Measured
# on 212 tracks / 35 records: ~450 bytes per track once each record is sent once, ~364 per record.
LIST_PAGE_SIZE = 400
MAX_HISTORY_PAGE_SIZE = 200
# releases refreshed for one history page at most (Discogs allows 60 requests a minute)
MAX_REFRESHES_PER_PAGE = 10
MAX_NAME_LENGTH = 300
MAX_TOKEN_LENGTH = 200  # a Discogs personal access token has 40 characters

_TRACK = re.compile(r"api/tracks/(\d+)")
_TRACK_ACTION = re.compile(r"api/tracks/(\d+)/(rename|forget|merge)")
_RECORD = re.compile(r"api/records/(-?\d+)")
_RECORD_ACTION = re.compile(r"api/records/(-?\d+)/(refresh|edit|delete|merge)")
_PLAY_FORGET = re.compile(r"api/plays/([0-9a-f]{32})/forget")
_LINK = re.compile(r"api/(tracks|plays)/(\d+|[0-9a-f]{32})/link")
_GUESS_ACTION = re.compile(r"api/guess/(pick|save|add|hide)")
_PROBABLE_PRESSINGS = re.compile(r"api/probable/(\d+)/pressings")
_PROBABLE_ACTION = re.compile(r"api/probable/(\d+)/(save|add|forget)")
DISCOGS_SHOW_SECONDS = 6 * 3600  # Discogs content only from a copy at most this old (API terms)
MAX_URL_LENGTH = 2000


@dataclass(frozen=True)
class PageResponse:
    """What to answer: a status with JSON, or the page's HTML."""

    status: int
    payload: Any = None
    html: str | None = None


class PageApi:
    """Answer the page's requests from the database (and Discogs, for fresh names)."""

    def __init__(  # noqa: PLR0913, PLR0917 - the page's view of the provider, all injected
        self,
        db: FingerprintDatabase,
        history: HistoryStore,
        collection: CollectionStore | None,
        discogs: DiscogsClient | None,
        run_blocking: Callable[..., Awaitable[Any]],
        now_playing: Callable[[], list[dict[str, Any]]],
        clock: Callable[[], float] = time.time,
        connect_discogs: Callable[[str], Awaitable[str]] | None = None,
        discogs_reader: DiscogsClient | None = None,
        musicbrainz: MusicBrainzClient | None = None,
        guesser: RecordGuesser | None = None,
    ) -> None:
        """
        Serve from these stores; Discogs (client and collection) is optional.

        discogs_reader: reads the release of a pasted link; defaults to the collection's
        client (Discogs answers only requests with a token).
        connect_discogs: checks a token with Discogs, saves it in the provider's settings and
        returns the Discogs username; raises DiscogsError (Discogs) or ValueError (saving).
        """
        self._db = db
        self._history = history
        self._collection = collection
        self._discogs = discogs
        self._run_blocking = run_blocking
        self._now_playing = now_playing
        self._clock = clock
        self._connect_discogs = connect_discogs
        self._discogs_reader = discogs_reader or discogs
        self._musicbrainz = musicbrainz  # fills in an own record without an account
        self._guesser = guesser  # records guessed for tracks on none of the user's records
        self._html: str | None = None
        # probable records read from Discogs for the page: (when, release), kept DISCOGS_SHOW_SECONDS
        self._probable_releases: dict[int, tuple[float, DiscogsRelease]] = {}

    async def handle(
        self, method: str, path: str, query: dict[str, str], body: bytes, *, can_edit: bool
    ) -> PageResponse:
        """Answer one request to the page (path: after the page's root)."""
        path = path.strip("/")
        if method == "GET":
            return await self._get(path, query, can_edit=can_edit)
        if method == "POST":
            if not can_edit:
                return PageResponse(403, {"error": "You may not change this provider's data."})
            return await self._post(path, body)
        return PageResponse(405, {"error": "Method not allowed"})

    async def _get(  # noqa: C901, PLR0911 - one return per route
        self, path: str, query: dict[str, str], *, can_edit: bool
    ) -> PageResponse:
        if path in {"", "index.html"}:
            if self._html is None:
                self._html = await self._run_blocking(PAGE_FILE.read_text, "utf-8")
            return PageResponse(200, html=self._html)
        if path == "api/history":
            return PageResponse(200, await self._history_page(query, can_edit=can_edit))
        if path == "api/tracks":
            return PageResponse(200, {**await self._tracks(_offset(query)), "can_edit": can_edit})
        if found := _TRACK.fullmatch(path):
            track_id = int(found[1])
            plays = await self._run_blocking(self._history.track_plays, track_id)
            return PageResponse(200, {"track_id": track_id, "plays": plays})
        if path == "api/records":
            return PageResponse(200, {**await self._records(_offset(query)), "can_edit": can_edit})
        if found := _RECORD.fullmatch(path):
            return await self._record(int(found[1]))
        if path == "api/guess/pressings":
            return await self._pressings(query.get("release_id", ""))
        if path == "api/probable":
            return PageResponse(200, {**await self._probable(), "can_edit": can_edit})
        if found := _PROBABLE_PRESSINGS.fullmatch(path):
            return await self._probable_pressings(int(found[1]))
        return PageResponse(404, {"error": "Not found"})

    def _forget_play(self, passage_id: str) -> int:
        """
        Forget a play: what it taught and its entry in Played, with its parts (blocking).

        Also a play that taught nothing (a service's wrong name for a crowd intro, 2026-12-18:
        the entry could not be removed).
        """
        passages = [passage_id, *self._history.parts(passage_id)]
        deleted = sum(self._db.forget_passage(p) for p in passages)
        self._history.delete(passages)
        return deleted

    async def _post(self, path: str, body: bytes) -> PageResponse:  # noqa: C901, PLR0911 - per route
        if found := _TRACK_ACTION.fullmatch(path):
            return await self._track_action(int(found[1]), found[2], body)
        if found := _PLAY_FORGET.fullmatch(path):
            deleted = await self._run_blocking(self._forget_play, found[1])
            return PageResponse(200, {"forgotten": found[1], "references": deleted})
        data = _json(body)
        if data is None:
            return PageResponse(400, {"error": "Send JSON."})
        if found := _LINK.fullmatch(path):
            return await self._link(found[1], found[2], data)
        if path == "api/records/refresh":
            return await self._refresh_collection()
        if path == "api/discogs/connect":
            return await self._connect(data)
        if path == "api/records/own":
            return await self._save_own(None, data)
        if path == "api/records/fill-in":
            return await self._fill_in(data)
        if found := _GUESS_ACTION.fullmatch(path):
            return await self._guess_action(found[1], data)
        if found := _PROBABLE_ACTION.fullmatch(path):
            return await self._probable_action(int(found[1]), found[2], data)
        if found := _RECORD_ACTION.fullmatch(path):
            return await self._record_action(int(found[1]), found[2], data)
        return PageResponse(404, {"error": "Not found"})

    async def _connect(self, data: dict[str, Any]) -> PageResponse:
        """Check a Discogs token and have the provider save it (never logged, never echoed)."""
        if self._connect_discogs is None:
            return PageResponse(404, {"error": "Not found"})
        token = str(data.get("token") or "").strip()
        if not token or len(token) > MAX_TOKEN_LENGTH or any(c.isspace() for c in token):
            return PageResponse(400, {"error": "Paste the whole token: one word, no spaces."})
        try:
            username = await self._connect_discogs(token)
        except DiscogsError as err:
            if err.status in {401, 403}:
                return PageResponse(
                    400,
                    {
                        "error": "Discogs does not accept this token: check that you copied all of it."
                    },
                )
            return PageResponse(502, {"error": "Discogs could not be reached. Try again later."})
        except ValueError as err:
            return PageResponse(400, {"error": str(err)})
        return PageResponse(200, {"username": username})

    async def _track_action(self, track_id: int, action: str, body: bytes) -> PageResponse:
        if action == "forget":
            deleted = await self._run_blocking(self._db.forget_track, track_id)
            return PageResponse(200, {"forgotten": track_id, "references": deleted})
        data = _json(body)
        if data is None:
            return PageResponse(400, {"error": "Send JSON with artist and title."})
        if action == "merge":
            return await self._merge(track_id, data.get("into"))
        return await self._rename(track_id, data)

    async def _rename(self, track_id: int, data: dict[str, Any]) -> PageResponse:
        artist = str(data.get("artist") or "").strip()[:MAX_NAME_LENGTH]
        title = str(data.get("title") or "").strip()[:MAX_NAME_LENGTH]
        if not artist or not title:
            return PageResponse(400, {"error": "Artist and title are both needed."})
        try:
            taken = await self._run_blocking(self._db.rename_track, track_id, artist, title)
        except KeyError:
            return PageResponse(404, {"error": "That track no longer exists."})
        if taken is not None:
            return PageResponse(
                409, {"error": "Another learned track already has that name.", "id": taken}
            )
        return PageResponse(200, {"renamed": track_id, "artist": artist, "title": title})

    async def _take_record_names(self, track_id: int, names: dict[str, Any]) -> int | None:
        """
        Give a linked track the record's names; return another track that has them already.

        2026-12-11: a track Shazam had misnamed kept its wrong name after linking. The old name
        stays an alias.
        """
        if not names.get("artist"):
            return None  # a various-artists record without a track artist: keep the name
        taken: int | None = await self._run_blocking(
            self._db.rename_track, track_id, names["artist"], names["title"]
        )
        return taken

    async def _merge(self, track_id: int, into: Any) -> PageResponse:
        """Merge a learned track into another (the same recording learned under two names)."""
        if not isinstance(into, int) or into == track_id:
            return PageResponse(400, {"error": "Choose another learned track to merge into."})
        try:
            moved = await self._run_blocking(self._db.merge_tracks, into, track_id)
        except KeyError:
            return PageResponse(404, {"error": "That track no longer exists."})
        kept = await self._run_blocking(self._db.track_metadata, into) or {}
        names = {key: kept[key] for key in ("artist", "title") if kept.get(key)}
        await self._run_blocking(
            lambda: self._history.relabel(track_id=into, passage_id=None, changes=names)
        )
        return PageResponse(200, {"merged": track_id, "into": into, "references": moved})

    async def _record_action(
        self, release_id: int, action: str, data: dict[str, Any]
    ) -> PageResponse:
        if action == "refresh":
            return await self._refresh_record(release_id)
        if action == "edit":
            return await self._save_own(release_id, data)
        if action == "merge":  # an own record replaced by the same record on Discogs
            into = data.get("into")
            if not isinstance(into, int) or not await self._run_blocking(
                self._collection_store().merge_own_record, release_id, into
            ):
                return PageResponse(404, {"error": "Choose your own record and a Discogs one."})
            return PageResponse(200, {"merged": release_id, "into": into})
        if await self._run_blocking(self._collection_store().delete_own_record, release_id):
            return PageResponse(200, {"deleted": release_id})
        return PageResponse(404, {"error": "Only your own records can be deleted."})

    def _collection_store(self) -> CollectionStore:
        assert self._collection is not None  # the provider always passes one
        return self._collection

    async def _link(  # noqa: C901, PLR0911 - one guard per wrong request
        self, kind: str, key: str, data: dict[str, Any]
    ) -> PageResponse:
        """
        Link a learned track (all its plays, also next time), or one play, to a record track.

        One play (Played, user 2026-12-30): only that play moves to the record track; its learned
        track and the other plays stay as they are (a song on two of the user's records: Jim
        Croce's Time In A Bottle). A track is linked, or unlinked, on Learned tracks.
        """
        store = self._collection_store()
        track_id: int | None = int(key) if kind == "tracks" else None
        passage_id = key if kind == "plays" else None
        if (
            passage_id is not None
            and await self._run_blocking(self._history.play_track, passage_id) is False
        ):
            return PageResponse(404, {"error": "That play is no longer in the history."})
        release_id, position = data.get("release_id"), str(data.get("position") or "")
        if release_id is None:
            if track_id is None:
                return PageResponse(400, {"error": "Choose a record and a track."})
            await self._run_blocking(self._db.unlink_record_track, track_id)
            return PageResponse(200, {"unlinked": track_id})
        if not isinstance(release_id, int) or not position:
            return PageResponse(400, {"error": "Choose a record and a track."})
        if not await refresh_for_display(self._discogs, store, release_id, self._run_blocking):
            return PageResponse(503, {"error": "Discogs could not be reached; try again later."})
        track = await self._run_blocking(store.track_at, release_id, position)
        if track is None:
            return PageResponse(404, {"error": "That track is not on the record."})
        names = {
            "release_id": release_id,
            "position": position,
            "title": track.title,
            "album": track.release_title,
        }
        if track.artist and track.artist.casefold() != "various":
            names["artist"] = track.artist
        if track.cover_url:
            names["artwork"] = track.cover_url
        if track_id is not None:
            if await self._run_blocking(self._db.track_metadata, track_id) is None:
                return PageResponse(404, {"error": "That track no longer exists."})
            await self._run_blocking(self._db.link_record_track, track_id, release_id, position)
            changed = await self._run_blocking(
                lambda: self._history.relabel(track_id=track_id, passage_id=None, changes=names)
            )
            if (taken := await self._take_record_names(track_id, names)) is not None:
                # that name is learned already: the page offers to merge the two
                return PageResponse(
                    200, {"linked": track_id, "plays": changed, "merge_with": taken, **names}
                )
        else:
            changed = await self._run_blocking(
                lambda: self._history.relabel(track_id=None, passage_id=passage_id, changes=names)
            )
        return PageResponse(200, {"linked": track_id, "plays": changed, **names})

    async def _refresh_collection(self) -> PageResponse:
        if self._discogs is None:
            return PageResponse(404, {"error": "Discogs is not set up."})
        result = await sync_collection(
            self._discogs,
            self._collection_store(),
            None,
            time.strftime("%Y-%m-%d"),
            self._run_blocking,
            force=True,
        )
        if result.error is not None:
            return PageResponse(503, {"error": f"Discogs: {result.error}"})
        return PageResponse(
            200,
            {
                "records": result.releases,
                "added": result.added,
                "removed": result.removed,
                "tracklists": result.tracklists,
                "merged": list(result.merged),
            },
        )

    async def _refresh_record(self, release_id: int) -> PageResponse:
        if is_own(release_id):
            return PageResponse(400, {"error": "Your own records are not on Discogs."})
        if self._discogs is None:
            return PageResponse(404, {"error": "Discogs is not set up."})
        if not await self._run_blocking(self._collection_store().has_release, release_id):
            return PageResponse(404, {"error": "That record is not in your collection."})
        try:
            release = await self._discogs.release(release_id)
        except DiscogsError as err:
            return PageResponse(503, {"error": f"Discogs: {err}"})
        await self._run_blocking(self._collection_store().save_tracklist, release)
        return PageResponse(200, {"refreshed": release_id, "tracks": len(release.tracks)})

    async def _save_own(self, release_id: int | None, data: dict[str, Any]) -> PageResponse:
        title = str(data.get("title") or "").strip()[:MAX_NAME_LENGTH]
        artist = str(data.get("artist") or "").strip()[:MAX_NAME_LENGTH]
        if not title or not artist:
            return PageResponse(400, {"error": "The record needs an artist and a title."})
        year_text = str(data.get("year") or "").strip()
        if year_text and not (year_text.isdigit() and 1800 < int(year_text) < 2200):
            return PageResponse(400, {"error": "The year should be like 1979."})
        cover = str(data.get("cover_url") or "").strip()
        if cover and (len(cover) > MAX_URL_LENGTH or not cover.startswith(("https://", "http://"))):
            return PageResponse(400, {"error": "The cover should be a web address (https://...)."})
        try:
            tracks = parse_tracklist(str(data.get("tracklist") or ""), artist)
        except ValueError as err:
            return PageResponse(400, {"error": f"Tracklist: {err}"})
        tracks = [(p, a[:MAX_NAME_LENGTH], t[:MAX_NAME_LENGTH], d) for p, a, t, d in tracks]
        try:
            saved = await self._run_blocking(
                self._collection_store().save_own_record,
                release_id,
                title,
                artist,
                int(year_text) if year_text else None,
                cover or None,
                tracks,
            )
        except ValueError as err:
            return PageResponse(400, {"error": str(err)})
        return PageResponse(200, {"release_id": saved, "tracks": len(tracks)})

    async def _fill_in(self, data: dict[str, Any]) -> PageResponse:
        """
        Find a release for the Add a record form and return it filled in; nothing is stored.

        From a pasted Discogs address (needs the token: Discogs answers nothing without one), a
        pasted MusicBrainz address, a typed barcode, or else the artist and title typed in the
        form (a MusicBrainz release search, vinyl editions first; no account). A search or a
        barcode also returns the other editions it found, to pick another one. The user checks
        the form and saves it as an own record. No cover from Discogs (its images may not be
        kept); one from the Cover Art Archive for a MusicBrainz release that has one.
        """
        url = str(data.get("url") or "").strip()[:MAX_URL_LENGTH]
        artist = str(data.get("artist") or "").strip()[:MAX_NAME_LENGTH]
        title = str(data.get("title") or "").strip()[:MAX_NAME_LENGTH]
        if url and (link := parse_discogs_link(url)) is not None:
            return await self._fill_in_from_discogs(*link)
        mbid = parse_mbid(url) if url else None
        barcode = parse_barcode(url) if url and mbid is None else None
        if url and mbid is None and barcode is None:
            return PageResponse(
                400,
                {
                    "error": "Paste a Discogs or MusicBrainz release address or type the "
                    "barcode, or leave it empty and type the artist and album title."
                },
            )
        if not url and not title:
            return PageResponse(
                400, {"error": "Type the artist and the album title first, or paste an address."}
            )
        return await self._fill_in_from_musicbrainz(mbid, barcode, artist, title)

    async def _fill_in_from_musicbrainz(
        self, mbid: str | None, barcode: str | None, artist: str, title: str
    ) -> PageResponse:
        if self._musicbrainz is None:
            return PageResponse(503, {"error": "MusicBrainz cannot be reached from here."})
        editions: list[Edition] = []
        try:
            if barcode is not None:
                editions = await self._musicbrainz.find_by_barcode(barcode)
                if not editions:
                    return PageResponse(
                        404, {"error": f"MusicBrainz knows no record with barcode {barcode}."}
                    )
            elif mbid is None:
                editions = await self._musicbrainz.find_editions(artist, title)
                if not editions:
                    return PageResponse(
                        404, {"error": f"MusicBrainz knows no album “{title}” by “{artist}”."}
                    )
            mbid = mbid or editions[0].mbid
            release = await self._musicbrainz.release(mbid)
        except MusicBrainzError as err:
            if err.status in {400, 404}:
                return PageResponse(404, {"error": "MusicBrainz has no such release."})
            return PageResponse(
                502, {"error": "MusicBrainz could not be reached; try again later."}
            )
        answer = self._filled(release, "MusicBrainz", f"https://musicbrainz.org/release/{mbid}")
        if answer.status == 200 and len(editions) > 1:
            answer.payload["editions"] = [
                {
                    "link": f"https://musicbrainz.org/release/{e.mbid}",
                    "text": f"{e.artist} - {e.title}: {e.describe()}",
                }
                for e in editions
            ]
        return answer

    async def _fill_in_from_discogs(self, kind: str, number: int) -> PageResponse:
        if self._discogs_reader is None:
            return PageResponse(
                400,
                {
                    "error": "Discogs reads a release only with a token: enter your Discogs token "
                    "in the provider's settings, or type the artist and album title and press "
                    "Fill in (MusicBrainz, no account)."
                },
            )
        try:
            release_id = (
                number if kind == "release" else await self._discogs_reader.main_release(number)
            )
            release = await self._discogs_reader.release(release_id)
        except DiscogsError as err:
            if err.status == 404:
                return PageResponse(404, {"error": f"Discogs has no {kind} {number}."})
            return PageResponse(502, {"error": "Discogs could not be reached; try again later."})
        release = replace(release, cover_url=None)  # Discogs' images may not be kept
        return self._filled(release, "Discogs", f"https://www.discogs.com/release/{release_id}")

    @staticmethod
    def _filled(release: DiscogsRelease, source: str, link: str) -> PageResponse:
        if not release.tracks:
            return PageResponse(400, {"error": f"That release has no tracklist on {source}."})
        formats = ", ".join(release.formats)
        return PageResponse(
            200,
            {
                "artist": release.artist[:MAX_NAME_LENGTH],
                "title": release.title[:MAX_NAME_LENGTH],
                "year": release.year,
                "cover_url": release.cover_url,
                "tracklist": _tracklist_text(release),
                "source": source,
                "found": f"{release.artist} - {release.title}"
                + (f" ({release.year})" if release.year else "")
                + (f", {formats}" if formats else ""),
                "link": link,
            },
        )

    # --- a guessed record: the user's pick, saving it, adding it to Discogs ---------------------

    def _guessed(self, value: Any) -> tuple[int, DiscogsRelease] | None:
        """Return a release id the page sent and the guessed record it names, if it is one."""
        if self._guesser is None or not isinstance(value, int) or isinstance(value, bool):
            return None
        release = self._guesser.guessed_release(value)
        return None if release is None else (value, release)

    async def _guess_action(self, action: str, data: dict[str, Any]) -> PageResponse:
        if action == "hide" and self._guesser is not None:
            self._guesser.hide()
            return PageResponse(200, {"hidden": True})
        guessed = self._guessed(data.get("release_id"))
        if guessed is None or self._guesser is None:
            return PageResponse(
                404, {"error": "That record is no longer guessed (the guess changed or expired)."}
            )
        release_id, release = guessed
        if action == "pick":
            self._guesser.pick(release_id)
            return PageResponse(200, {"picked": release_id})
        if action == "save":
            return await self._save_guess(release_id, release)
        return await self._add_guess(release_id, data.get("pressing_id"))

    def _forget_guess(self, release_id: int) -> None:
        """Drop a record from the guess once it is the user's (only if it is guessed now)."""
        if self._guesser is not None and self._guesser.guessed_release(release_id) is not None:
            self._guesser.forget(release_id)

    async def _save_guess(self, release_id: int, release: DiscogsRelease) -> PageResponse:
        """Store a guessed record as the user's own record; its plays and links move to it."""
        cover = release.cover_url if not is_discogs_image(release.cover_url) else None
        positions = _form_positions(release)
        tracks = [
            (position, t.artist[:MAX_NAME_LENGTH], t.title[:MAX_NAME_LENGTH], t.duration_seconds)
            for position, t in zip(positions, release.tracks, strict=True)
        ]
        store = self._collection_store()
        existing = await self._run_blocking(store.record_named, release.artist, release.title)
        if existing is not None:
            # already among the user's records (saved before, or in the Discogs collection):
            # no second copy; the guess's plays move to it where the positions agree
            await self._run_blocking(store.adopt_guess, release_id, existing)
            self._forget_guess(release_id)
            return PageResponse(200, {"release_id": existing, "existing": True})
        own_id = await self._run_blocking(
            store.save_own_record,
            None,
            release.title[:MAX_NAME_LENGTH],
            release.artist[:MAX_NAME_LENGTH],
            release.year,
            cover,
            tracks,
        )
        if positions == [t.position for t in release.tracks]:
            await self._run_blocking(store.adopt_guess, release_id, own_id)
        self._forget_guess(release_id)
        return PageResponse(200, {"release_id": own_id, "tracks": len(tracks), "existing": False})

    async def _pressings(self, value: str) -> PageResponse:
        """Return the vinyl pressings of a guessed Discogs record, for the user to pick theirs."""
        guessed = self._guessed(int(value)) if value.lstrip("-").isdigit() else None
        if guessed is None or self._guesser is None:
            return PageResponse(404, {"error": "That record is no longer guessed."})
        master = self._guesser.master_of(guessed[0])
        return await self._pressings_of(guessed[0], guessed[1], master)

    async def _pressings_of(
        self, release_id: int, release: DiscogsRelease, master: int | None
    ) -> PageResponse:
        if self._discogs is None:
            return PageResponse(400, {"error": "Adding to Discogs needs your Discogs token."})
        try:
            versions = await self._discogs.vinyl_versions(master) if master is not None else []
        except DiscogsError:
            return PageResponse(502, {"error": "Discogs could not be reached; try again later."})
        pressings = [asdict(v) for v in versions]
        if not any(v["release_id"] == release_id for v in pressings):
            pressings.insert(  # a release without a master, or beyond the first page
                0,
                {
                    "release_id": release_id,
                    "title": release.title,
                    "label": "",
                    "catno": "",
                    "country": "",
                    "year": str(release.year or ""),
                    "format": ", ".join(release.formats),
                    "have": 0,
                },
            )
        return PageResponse(200, {"guessed": release_id, "pressings": pressings})

    async def _add_guess(self, release_id: int, pressing: Any) -> PageResponse:
        """Add the pressing the user picked to their Discogs collection; the guess moves to it."""
        if self._discogs is None or self._collection is None:
            return PageResponse(400, {"error": "Adding to Discogs needs your Discogs token."})
        if not isinstance(pressing, int) or isinstance(pressing, bool) or pressing <= 0:
            return PageResponse(400, {"error": "Choose your pressing first."})
        store = self._collection_store()
        try:
            username = (await self._run_blocking(store.state)).get(STATE_USERNAME)
            username = username or await self._discogs.username()
            await self._discogs.add_to_collection(username, pressing)
        except DiscogsError as err:
            return PageResponse(502, {"error": f"Discogs did not add it ({err})."})
        result = await sync_collection(
            self._discogs, store, None, time.strftime("%Y-%m-%d"), self._run_blocking, force=True
        )
        # the sync reads only the list: this record's tracklist now, as the plays move to it by
        # position (without it their links would be dropped; found by the 0.2.6 port, 2026-12-25)
        synced = result.error is None and await refresh_for_display(
            self._discogs, store, pressing, self._run_blocking
        )
        if synced:
            await self._run_blocking(store.adopt_guess, release_id, pressing)
        self._forget_guess(release_id)
        return PageResponse(200, {"added": pressing, "synced": synced})

    # --- probable records: guessed records the user plays, not saved or added yet -------------

    def _shown_probable(self) -> list[dict[str, Any]]:
        """
        Return the probable records but those whose every song heard is on one record of the user's.

        Blocking. Plays keep the guessed record they were placed on; when the user's own record
        is found later (a fix, a record added to Discogs, a tracklist read), that guess is not
        offered any more (NKC 2026-12-30: After Midnight, guessed before "Nat King Cole" found
        the user's "The Nat King Cole Trio", stayed under Probable records).
        """
        records = self._history.probable_records()
        if self._collection is None:
            return records
        return [record for record in records if not self._on_one_own_record(record)]

    def _on_one_own_record(self, record: dict[str, Any]) -> bool:
        """Return whether every song heard of a probable record is on one record of the user's."""
        store = self._collection_store()
        common: set[int] | None = None
        for track in record["tracks"]:
            here: set[int] = set()
            for artist, title in {
                (track["service_artist"], track["service_title"]),
                (track["artist"], track["title"]),
            }:
                if artist and title:
                    here |= {
                        found.release_id
                        for found in store.find_tracks(artist, title)
                        if same_artist(found.artist, artist)  # not a title by another act
                    }
            common = here if common is None else common & here
            if not common:
                return False
        return bool(common)

    def _shown_probable_count(self) -> int:
        """Return how many probable records the page shows (blocking)."""
        return len(self._shown_probable()) if self._history.probable_count() else 0

    async def _probable(self) -> dict[str, Any]:
        """Return the probable records, with Discogs' names only from a fresh copy."""
        records = await self._run_blocking(self._shown_probable)
        fetched = 0
        for record in records:
            release_id = record["release_id"]
            if is_musicbrainz_number(release_id):  # MusicBrainz' data is free to show (CC0)
                record["source"] = "MusicBrainz"
            else:
                record["source"] = "Discogs"
                record["link"] = record["link"] or f"https://www.discogs.com/release/{release_id}"
                release = self._fresh_probable(release_id)
                if release is None and fetched < MAX_REFRESHES_PER_PAGE:
                    fetched += 1
                    release = await self._read_discogs_release(release_id)
                _show_probable_names(record, release)
            for key in ("service_album", "service_artwork"):
                record.pop(key)
            for track in record["tracks"]:
                track.pop("service_artist")
                track.pop("service_title")
        return {
            "records": records,
            "discogs": self._discogs is not None,
            "can_save": self._collection is not None,
        }

    def _fresh_probable(self, release_id: int) -> DiscogsRelease | None:
        kept = self._probable_releases.get(release_id)
        if kept is None or self._clock() - kept[0] > DISCOGS_SHOW_SECONDS:
            return None
        return kept[1]

    async def _read_discogs_release(self, release_id: int) -> DiscogsRelease | None:
        """Read a release from Discogs and keep it for the page (None if it cannot be read)."""
        if self._discogs_reader is None:
            return None
        try:
            release = await self._discogs_reader.release(release_id)
        except DiscogsError:
            return None
        now = self._clock()
        self._probable_releases = {  # the stale ones go
            k: v for k, v in self._probable_releases.items() if now - v[0] <= DISCOGS_SHOW_SECONDS
        }
        self._probable_releases[release_id] = (now, release)
        return release

    async def _probable_release(self, release_id: int) -> DiscogsRelease | PageResponse:
        """Return a probable record as read now (the guess, Discogs or MusicBrainz)."""
        if self._guesser is not None and (found := self._guesser.guessed_release(release_id)):
            return found
        if not is_musicbrainz_number(release_id):
            release = self._fresh_probable(release_id) or await self._read_discogs_release(
                release_id
            )
            if release is None:
                return PageResponse(
                    502, {"error": "Discogs could not be reached; try again later."}
                )
            return release
        link = await self._run_blocking(self._history.release_link, release_id)
        mbid = parse_mbid(link) if link else None
        if mbid is None or self._musicbrainz is None:
            return PageResponse(
                404,
                {"error": "This record's MusicBrainz page is not known: it cannot be read again."},
            )
        try:
            return await self._musicbrainz.release(mbid)
        except MusicBrainzError:
            return PageResponse(
                502, {"error": "MusicBrainz could not be reached; try again later."}
            )

    async def _probable_action(  # noqa: PLR0911 - one return per action and wrong request
        self, release_id: int, action: str, data: dict[str, Any]
    ) -> PageResponse:
        if not await self._run_blocking(self._history.release_plays, release_id):
            return PageResponse(404, {"error": "That record is no longer among the probable ones."})
        if action == "forget":
            plays = await self._run_blocking(self._history.forget_record, release_id)
            self._forget_guess(release_id)
            return PageResponse(200, {"forgotten": release_id, "plays": plays})
        if action == "add":
            if is_musicbrainz_number(release_id):
                return PageResponse(400, {"error": "Only a record found on Discogs can be added."})
            return await self._add_guess(release_id, data.get("pressing_id"))
        if self._collection is None:
            return PageResponse(503, {"error": "The record store is not available."})
        release = await self._probable_release(release_id)
        if isinstance(release, PageResponse):
            return release
        return await self._save_guess(release_id, release)

    async def _probable_pressings(self, release_id: int) -> PageResponse:
        if is_musicbrainz_number(release_id) or not await self._run_blocking(
            self._history.release_plays, release_id
        ):
            return PageResponse(404, {"error": "That record is no longer among the probable ones."})
        release = await self._probable_release(release_id)
        if isinstance(release, PageResponse):
            return release
        master = self._guesser.master_of(release_id) if self._guesser is not None else None
        return await self._pressings_of(release_id, release, master or release.master_id)

    async def _history_page(self, query: dict[str, str], *, can_edit: bool) -> dict[str, Any]:
        try:
            before = float(query["before"]) if query.get("before") else None
            since = float(query["since"]) if query.get("since") else None
            limit = int(query.get("limit") or HISTORY_PAGE_SIZE)
        except ValueError:
            before, since, limit = None, None, HISTORY_PAGE_SIZE
        limit = max(1, min(limit, MAX_HISTORY_PAGE_SIZE))
        plays = await self._run_blocking(self._history.recent, limit, before, since)
        # the plays of the period shown (the browser sends its start in local time), at most
        # the last year: older plays are deleted (KEEP_DAYS)
        count = await self._run_blocking(self._history.count, since)
        fresh = await self._fresh_releases({p["release_id"] for p in plays if p["release_id"]})
        covers = await self._run_blocking(self._history.covers, fresh)
        for play in plays:
            if play["release_id"] and play["release_id"] not in fresh:
                _show_service_names(play)
            elif play["release_id"] in covers:
                # the record's cover as it is now: one cover for all its tracks, also when the
                # user gives an own record a cover later (2026-12-11)
                play["artwork"] = covers[play["release_id"]]
            if is_discogs_image(play["artwork"]) and (
                play["release_id"] not in fresh or is_own(play["release_id"])
            ):
                # Discogs' content only from a fresh copy of that record; the service's cover
                # instead (a track on several records shown from the one played most: the play
                # keeps no record, Jim Croce 2026-12-17)
                service = (play["details"].get("service_metadata") or {}).get("artwork")
                play["artwork"] = None if is_discogs_image(service) else service
        return {
            "plays": plays,
            "count": count,
            "keep_days": KEEP_DAYS,
            "now_playing": self._now_playing(),
            "can_edit": can_edit,
            "discogs": self._discogs is not None,
            "guess": self._guesser.view() if self._guesser is not None else None,
            "probable": await self._run_blocking(self._shown_probable_count),
        }

    async def _fresh_releases(self, release_ids: set[int]) -> set[int]:
        """Return the releases whose content may be shown (Discogs ones refreshed if needed)."""
        fresh = {release_id for release_id in release_ids if is_own(release_id)}
        if self._discogs is None or self._collection is None:
            return fresh
        for count, release_id in enumerate(sorted(release_ids - fresh)):
            if count >= MAX_REFRESHES_PER_PAGE:
                break
            if await refresh_for_display(
                self._discogs, self._collection, release_id, self._run_blocking
            ):
                fresh.add(release_id)
        return fresh

    async def _tracks(self, offset: int = 0) -> dict[str, Any]:
        tracks = await self._run_blocking(self._history.tracks)
        # the records a track is on: Discogs content, shown only from a copy at most 6 h old
        showable = (
            self._discogs is not None
            and self._collection is not None
            and any(t["records"] for t in tracks)
            and await refresh_collection_list(
                self._discogs, self._collection, self._run_blocking, self._clock()
            )
        )
        now = self._clock()
        for track in tracks:
            if is_discogs_image(track["artwork"]):
                track["artwork"] = None  # never stored since 2026-12-11; an old copy is not shown
            records = track.pop("records") if showable else []
            for record in records:
                fetched = _unix(record.pop("tracklist_fetched_at"))
                if fetched is None or now - fetched > DISPLAY_MAX_AGE_HOURS * 3600:
                    record["position"] = None  # the tracklist's copy is older: no position
            track["records"] = records
        size = await self._run_blocking(_file_size, self._db.path)
        landmarks = sum(t["landmarks"] for t in tracks) or 1
        part = tracks[offset : offset + LIST_PAGE_SIZE]
        shown: dict[str, dict[str, Any]] = {}
        for track in part:
            track["bytes"] = round(size * track["landmarks"] / landmarks)
            # each record once per answer: per track only which one and where (the size limit)
            refs = []
            for record in track["records"]:
                shown[str(record["release_id"])] = {
                    "title": record["title"],
                    "cover_url": record["cover_url"],
                }
                refs.append({"release_id": record["release_id"], "position": record["position"]})
            track["records"] = refs
        return {
            "tracks": part,
            "records": shown,
            "offset": offset,
            "total": len(tracks),
            "database_bytes": size,
        }

    async def _records(self, offset: int = 0) -> dict[str, Any]:
        discogs = self._discogs is not None and self._collection is not None
        showable = discogs and await refresh_collection_list(
            self._discogs,  # type: ignore[arg-type]
            self._collection,  # type: ignore[arg-type]
            self._run_blocking,
            self._clock(),
        )
        records = [
            r
            for r in await self._run_blocking(self._history.records)
            if r["own"] or showable  # Discogs content only from a fresh list
        ]
        # an own record also on Discogs whose tracklist differs (an equal one is merged at sync)
        also = {
            own: other
            for own, other, _ in reversed(
                await self._run_blocking(self._collection_store().own_duplicates)
            )
        }
        total = len(records)
        records = records[offset : offset + LIST_PAGE_SIZE]
        for record in records:
            if showable and record["release_id"] in also:
                record["also_on_discogs"] = also[record["release_id"]]
            tracks = record.pop("tracks")
            record["track_count"] = len(tracks)
            record["learned_count"] = sum(1 for t in tracks if t["learned_track_id"])
            record["times_played"] = sum(t["times_played"] for t in tracks)
            record["last_played"] = max(
                (t["last_played"] for t in tracks if t["last_played"]), default=None
            )
        return {
            "discogs": discogs,
            "unavailable": discogs and not showable,
            "records": records,
            "offset": offset,
            "total": total,
            "can_connect": self._connect_discogs is not None,
        }

    async def _record(self, release_id: int) -> PageResponse:
        if self._collection is None:
            return PageResponse(404, {"error": "Not found"})
        if not await refresh_for_display(
            self._discogs, self._collection, release_id, self._run_blocking
        ):
            return PageResponse(503, {"error": "Discogs could not be reached; try again later."})
        records = await self._run_blocking(self._history.records)
        record = next((r for r in records if r["release_id"] == release_id), None)
        if record is None:
            return PageResponse(404, {"error": "That record is not in your collection."})
        return PageResponse(200, record)


_FORM_POSITION = re.compile(r"[A-Za-z]{1,2}\d{1,3}[a-z]?|\d{1,3}")


def _form_positions(release: DiscogsRelease) -> list[str]:
    """
    Return the positions as an own record keeps them: as printed when they all fit the form.

    A set of discs ("1-2", "CD2-3") is numbered through instead: the form reads only "A1"/"3".
    """
    positions = [t.position for t in release.tracks]
    if all(_FORM_POSITION.fullmatch(p) for p in positions) and len(set(positions)) == len(
        positions
    ):
        return positions
    return [str(n) for n in range(1, len(positions) + 1)]


def _tracklist_text(release: DiscogsRelease) -> str:
    """Return a release's tracklist in the Add a record form's format (see parse_tracklist)."""
    lines = []
    for position, track in zip(_form_positions(release), release.tracks, strict=True):
        name = (
            track.title
            if track.artist in {"", release.artist}
            else f"{track.artist} - {track.title}"
        )
        length = ""
        if track.duration_seconds:
            seconds = round(track.duration_seconds)
            length = f" {seconds // 60}:{seconds % 60:02d}"
        lines.append(f"{position} {name}{length}")
    return "\n".join(lines)


def _json(body: bytes) -> dict[str, Any] | None:
    """Return a JSON object body ({} when empty), None when it is not one."""
    try:
        data = json.loads(body or b"{}")
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _show_service_names(play: dict[str, Any]) -> None:
    """Replace the record's names by the service's (the Discogs copy may not be shown)."""
    if service := play["details"].get("service_metadata"):
        for key in ("artist", "title", "album", "artwork"):
            play[key] = service.get(key)
    else:  # shown from the record alone: keep the track's name, not the record's album or cover
        play["album"] = play["artwork"] = None
    play["position"] = None


def _show_probable_names(record: dict[str, Any], release: DiscogsRelease | None) -> None:
    """Name a probable Discogs record from a fresh copy, else by the service's names."""
    if release is not None:
        names = {t.position.upper(): t for t in release.tracks}
        record.update(
            title=release.title,
            artist=release.artist,
            cover_url=release.cover_url,
            year=release.year,
        )
        for track in record["tracks"]:
            if found := names.get(str(track["position"] or "").upper()):
                track["artist"], track["title"] = found.artist, found.title
            else:
                track["artist"], track["title"] = track["service_artist"], track["service_title"]
        return
    # the plays' names are the record's (Discogs content): the service's instead
    artwork = record["service_artwork"]
    artists = [t["service_artist"] for t in record["tracks"] if t["service_artist"]]
    record.update(
        title=record["service_album"],
        artist=max(set(artists), key=artists.count) if artists else None,
        cover_url=None if is_discogs_image(artwork) else artwork,
        names_from_service=True,
    )
    for track in record["tracks"]:
        track["artist"], track["title"] = track["service_artist"], track["service_title"]


def _unix(text: str | None) -> float | None:
    """Return an SQLite CURRENT_TIMESTAMP text (UTC) as unix time, None if absent."""
    if not text:
        return None
    try:
        return datetime.fromisoformat(f"{text}+00:00").timestamp()
    except ValueError:
        return None


def _offset(query: dict[str, str]) -> int:
    """Return the first item a list request asks for (api/tracks, api/records); 0 when unclear."""
    try:
        return max(0, int(query.get("offset") or 0))
    except ValueError:
        return 0


def _file_size(path: Path) -> int:
    """Return the size of the database file and its write-ahead log."""
    return sum(
        candidate.stat().st_size
        for candidate in (path, path.with_name(path.name + "-wal"))
        if candidate.exists()
    )
