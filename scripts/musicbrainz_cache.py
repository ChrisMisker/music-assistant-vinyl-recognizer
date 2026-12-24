"""
Real MusicBrainz answers for offline measurements (record guessing), cached on disk.

The replays guess records as the provider does without Discogs (guess.py's MusicBrainzFinder).
Every answer is kept in one JSON-lines file shared by all recordings (the same searches recur
across sessions), so a rerun asks nothing new. Requests really sent keep MusicBrainz's rule of at
most one a second across all replay processes running at once (a lock file holds the time of the
last request).
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import time
from pathlib import Path
from typing import Any

import aiohttp

from vinyl_recognizer.musicbrainz import MusicBrainzClient, MusicBrainzError

MIN_INTERVAL_SECONDS = 1.1  # between two requests of all replay processes together


class CachedMusicBrainz(MusicBrainzClient):
    """MusicBrainzClient with a JSON-lines cache in front of musicbrainz.org (never MA's)."""

    def __init__(self, cache: Path) -> None:
        """Read the cache; nothing is sent until an answer is not in it."""
        super().__init__(None)  # type: ignore[arg-type]  # a session per event loop: _ensure_session
        self.cache = cache
        self.lock = cache.with_suffix(".lock")
        self.answers: dict[str, Any] = {}
        self.asked = 0
        self.hits = 0
        if cache.exists():
            for line in cache.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.answers[entry["key"]] = entry["answer"]

    async def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        key = json.dumps([path, sorted((k, str(v)) for k, v in params.items())])
        if key not in self.answers:
            await asyncio.to_thread(self._wait_turn)
            self.asked += 1
            self._ensure_session()
            try:
                answer: Any = await super()._get(path, params)
            except MusicBrainzError as err:
                if err.status != 404:
                    raise  # busy or unreachable: not cached, asked again next run
                answer = {"__error__": 404, "message": str(err)}
            self._store(key, answer)
        else:
            self.hits += 1
        answer = self.answers[key]
        if isinstance(answer, dict) and answer.get("__error__"):
            raise MusicBrainzError(str(answer.get("message")), int(answer["__error__"]))
        return dict(answer)

    def _wait_turn(self) -> None:
        """Block until this process may send (one request a second across processes)."""
        self.lock.parent.mkdir(parents=True, exist_ok=True)
        with self.lock.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.seek(0)
            text = handle.read().strip()
            last = float(text) if text else 0.0
            if (wait := last + MIN_INTERVAL_SECONDS - time.time()) > 0:
                time.sleep(wait)
            handle.seek(0)
            handle.truncate()
            handle.write(f"{time.time():.3f}")
            handle.flush()
            fcntl.flock(handle, fcntl.LOCK_UN)

    def _ensure_session(self) -> None:
        loop = asyncio.get_running_loop()
        if self._session is None or self._session.closed or self._session_loop is not loop:
            self._session = aiohttp.ClientSession()
            self._session_loop = loop
            self._lock = asyncio.Lock()  # the pacing lock belongs to one loop too

    _session_loop: asyncio.AbstractEventLoop | None = None

    def _store(self, key: str, answer: Any) -> None:
        self.answers[key] = answer
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        with self.cache.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"key": key, "answer": answer}) + "\n")

    async def close(self) -> None:
        """Close this event loop's HTTP session (the replay runs one loop per session)."""
        if self._session is not None and not self._session.closed:
            await self._session.close()
