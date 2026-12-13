"""
Shazam recognition through its unofficial API (the one the Shazam apps use; no account or key).

Only a Shazam signature leaves the server: ``shazamio_core`` (Rust, the signature part of
shazamio) computes it locally from the 12 s sample; no audio is sent. The request is made here,
not by shazamio's client, so that its retries are ours: Shazam answers HTTP 429 to a request it
considers too soon, and the SAME request (same URL, same body) sent again a little later is
answered (measured 2026-12-10, 72 + 40 samples from a home IP: a hit after 1-6 tries, 0.2-82 s;
in some periods every try was refused). After RETRY_DELAYS_SECONDS the attempt counts as a
failure (RecognitionError) and the engine's own cadence goes on.

Shazam answers with title, artist, album, cover, the position of the sample in the song
(``matches[0].offset``, the sample's START, ms precision) and an Apple Music id; never a length.
With ``apple_lengths`` on, the length comes from Apple's public catalogue
(``itunes.apple.com/lookup?id=&country=``, no key, Shazam's storefront), once per Apple id;
also for a track recognized locally that has no length yet (0.1.2).

Unofficial: using this API is contrary to Shazam's terms; Shazam may throttle or break it at any
time. The provider says so in its settings and documentation.
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from typing import Any

import aiohttp

from .recognition import NoMatch, RecognitionError

# Shazam answers with Apple Music ids of this storefront; Apple's lookup must use the same one
# (without a country it searches the US store, where 18 of 18 such ids were missing, 2026-12-13)
STOREFRONT = "GB"
SHAZAM_URL = (
    "https://amp.shazam.com/discovery/v5/en-US/" + STOREFRONT + "/iphone/-/tag/{u1}/{u2}"
    "?sync=true&webv3=true&sampling=true&connected=&shazamapiversion=v3&sharehub=true"
    "&hubv5minorversion=v5.1&hidelb=true&video=v3"
)
SHAZAM_HEADERS = {
    "X-Shazam-Platform": "IPHONE",
    "X-Shazam-AppVersion": "14.1.0",
    "Accept": "*/*",
    "Accept-Language": "en-US",
    "Accept-Encoding": "gzip, deflate",
    "User-Agent": "Dalvik/2.1.0 (Linux; U; Android 5.0.2; VS980 4G Build/LRX22G)",
}
SHAZAM_TIMEOUT_SECONDS = 20
SAMPLE_SECONDS = 12  # Shazam's own clients send 12 s and answer nothing from 15 s up
# a 429 repeats the same request after these pauses (then the attempt is a failure)
RETRY_DELAYS_SECONDS = (5.0, 10.0, 15.0, 20.0, 30.0)
APPLE_LOOKUP_URL = "https://itunes.apple.com/lookup"
APPLE_TIMEOUT_SECONDS = 10
ARTWORK_SIZE = 600
_MZSTATIC_SIZE = re.compile(r"/(\d+)x(\d+)(\w*)\.(jpg|png|webp)$")


def _str(value: Any) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _artwork(track: dict[str, Any]) -> str | None:
    """Return the cover at ARTWORK_SIZE (Apple's mzstatic URLs carry the size in the name)."""
    images = track.get("images")
    if not isinstance(images, dict):
        return None
    url = _str(images.get("coverarthq")) or _str(images.get("coverart"))
    if url is None:
        return None
    return _MZSTATIC_SIZE.sub(rf"/{ARTWORK_SIZE}x{ARTWORK_SIZE}\3.\4", url)


def _album(track: dict[str, Any]) -> str | None:
    for section in track.get("sections") or []:
        if not isinstance(section, dict):
            continue
        for item in section.get("metadata") or []:
            if isinstance(item, dict) and item.get("title") == "Album":
                return _str(item.get("text"))
    return None


def apple_music_id(track: dict[str, Any]) -> str | None:
    """Return the Apple Music id of the recording Shazam matched, if it has one."""
    hub = track.get("hub")
    actions = hub.get("actions") if isinstance(hub, dict) else None
    for action in actions or []:
        if (
            isinstance(action, dict)
            and action.get("type") == "applemusicplay"
            and (apple_id := _str(str(action.get("id") or "")))
            and apple_id.isdigit()
        ):
            return apple_id
    return None


def parse_response(payload: Any, sample_seconds: float) -> dict[str, Any] | NoMatch:
    """Turn Shazam's answer into our metadata, or NoMatch."""
    if not isinstance(payload, dict):
        msg = "Shazam returned a non-object response"
        raise RecognitionError(msg)
    track = payload.get("track")
    matches = payload.get("matches")
    if not isinstance(track, dict) or not matches:
        return NoMatch("no match")
    artist = _str(track.get("subtitle"))
    title = _str(track.get("title"))
    if artist is None or title is None:
        return NoMatch("match without artist or title")
    first = matches[0] if isinstance(matches[0], dict) else {}
    offset = _number(first.get("offset"))
    share = track.get("share")
    return {
        "artist": artist,
        "title": title,
        "album": _album(track),
        "artwork": _artwork(track),
        "uri": _str(track.get("url"))
        or (_str(share.get("href")) if isinstance(share, dict) else None),
        "isrc": _str(track.get("isrc")),
        # Shazam's offset is where the sample STARTS in the song; the engine wants its end
        "timecode_seconds": None if offset is None else max(0.0, offset) + sample_seconds,
        "duration_seconds": None,
        "apple_music_id": apple_music_id(track),
        "service": "Shazam",
    }


def parse_apple_length(payload: Any) -> float | None:
    """Return the track length (s) from an iTunes lookup answer, or None."""
    if not isinstance(payload, dict):
        return None
    for result in payload.get("results") or []:
        if isinstance(result, dict) and (millis := _number(result.get("trackTimeMillis"))):
            return millis / 1000 if millis > 0 else None
    return None


class ShazamClient:
    """Recognize 12 s WAV samples with Shazam; optionally ask Apple for the length."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        *,
        apple_lengths: bool = True,
        sleep: Any = asyncio.sleep,
        logger: logging.Logger | None = None,
    ) -> None:
        """Use a shared aiohttp session; sleep is injectable for tests."""
        self._session = session
        # each 429 is logged: Shazam limits per IP, and a slowed-down home shows here
        self._logger = logger or logging.getLogger(__name__)
        self._apple_lengths = apple_lengths
        self._sleep = sleep
        self._lengths: dict[str, float | None] = {}  # Apple id -> length (None: Apple has none)
        self._recognizer: Any = None

    async def _signature(self, wav_bytes: bytes) -> tuple[dict[str, Any], float]:
        """Return the request body and the seconds of audio it covers (computed locally)."""
        from shazamio_core import Recognizer, SearchParams  # noqa: PLC0415 - Rust, load lazily

        if self._recognizer is None:
            self._recognizer = Recognizer(segment_duration_seconds=SAMPLE_SECONDS)
        try:
            signature = await self._recognizer.recognize_bytes(
                wav_bytes, SearchParams(segment_duration_seconds=SAMPLE_SECONDS)
            )
        except Exception as err:
            msg = f"Shazam signature failed: {type(err).__name__}"
            raise RecognitionError(msg) from err
        body = {
            "timezone": signature.timezone,
            "signature": {
                "uri": signature.signature.uri,
                "samplems": signature.signature.samples,
            },
            "timestamp": signature.timestamp,
            "context": {},
            "geolocation": {},
        }
        return body, signature.signature.samples / 1000

    async def recognize(self, wav_bytes: bytes) -> dict[str, Any] | NoMatch:
        """Recognize a WAV sample. NoMatch: no match; RecognitionError: failure or refused."""
        body, seconds = await self._signature(wav_bytes)
        url = SHAZAM_URL.format(u1=str(uuid.uuid4()).upper(), u2=str(uuid.uuid4()).upper())
        payload = await self._post(url, body)
        result = parse_response(payload, seconds)
        if isinstance(result, dict) and self._apple_lengths:
            result["duration_seconds"] = await self.apple_length(result.get("apple_music_id"))
        return result

    async def _post(self, url: str, body: dict[str, Any]) -> Any:
        """Send the request; repeat the SAME request on 429 (see RETRY_DELAYS_SECONDS)."""
        tries = 0
        while True:
            tries += 1
            try:
                async with self._session.post(
                    url,
                    json=body,
                    headers=SHAZAM_HEADERS,
                    timeout=aiohttp.ClientTimeout(total=SHAZAM_TIMEOUT_SECONDS),
                ) as response:
                    status = response.status
                    if status == 200:
                        if tries > 1:
                            self._logger.info("Shazam answered after %d tries", tries)
                        try:
                            return await response.json(content_type=None)
                        except ValueError as err:
                            msg = "Shazam returned invalid JSON"
                            raise RecognitionError(msg) from err
            except (aiohttp.ClientError, TimeoutError) as err:
                msg = f"Shazam request failed: {type(err).__name__}"
                raise RecognitionError(msg) from err
            if status != 429 or tries > len(RETRY_DELAYS_SECONDS):
                msg = (
                    f"Shazam refused the request ({tries} tries, HTTP 429)"
                    if status == 429
                    else f"Shazam HTTP {status}"
                )
                raise RecognitionError(msg)
            pause = RETRY_DELAYS_SECONDS[tries - 1]
            self._logger.info(
                "Shazam asked us to wait (HTTP 429, try %d of %d): same request again in %.0fs",
                tries,
                len(RETRY_DELAYS_SECONDS) + 1,
                pause,
            )
            await self._sleep(pause)

    async def apple_length(self, apple_id: Any) -> float | None:
        """Return a recording's length from Apple's public catalogue (once per id), or None."""
        if not isinstance(apple_id, str) or not apple_id.isdigit():
            return None
        if apple_id in self._lengths:
            return self._lengths[apple_id]
        try:
            async with self._session.get(
                APPLE_LOOKUP_URL,
                params={"id": apple_id, "country": STOREFRONT},
                timeout=aiohttp.ClientTimeout(total=APPLE_TIMEOUT_SECONDS),
            ) as response:
                if response.status != 200:
                    return None  # not cached: Apple may answer next time
                length = parse_apple_length(await response.json(content_type=None))
        except aiohttp.ClientError, TimeoutError, ValueError:
            return None
        self._lengths[apple_id] = length
        return length
