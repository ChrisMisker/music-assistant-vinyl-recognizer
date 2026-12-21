"""
Real Shazam answers for offline measurements, cached on disk so a rerun asks nothing new.

Used by replay_recording.py (--service shazam) and shazam_truth.py. The cache is a JSON-lines
file: one line per sample, keyed by the SHA-256 of the WAV bytes sent (a replay cuts the same
samples from the same audio, so a rerun of the same code hits the cache), plus one line per Apple
length lookup. Only answers are cached (a match or a no-match); a failure (HTTP error, refused
after Shazam's own 429 retries) is raised and asked again next time.

Shazam is asked the way the provider asks it (shazam_client.ShazamClient: signature computed
locally, only the signature is sent; Apple's public catalogue for the length).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vinyl_recognizer.recognition import NoMatch
from vinyl_recognizer.shazam_client import ShazamClient


class CachedShazam:
    """ShazamClient.recognize / apple_length with a JSON-lines cache in front of it."""

    def __init__(self, cache: Path, min_interval: float = 4.0) -> None:
        """
        Read the cache; nothing is sent until a sample is not in it.

        min_interval: seconds between two requests really sent (2026-12-21: ten requests in a row
        without a pause and Shazam refused connections for minutes).
        """
        self.cache = cache
        self.min_interval = min_interval
        self._last_sent = 0.0
        self.answers: dict[str, Any] = {}
        self.asked = 0  # requests really sent in this run
        self.hits = 0
        if cache.exists():
            for line in cache.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.answers[entry["key"]] = entry["answer"]
        self._session: aiohttp.ClientSession | None = None
        self._client: ShazamClient | None = None

    def _shazam(self) -> ShazamClient:
        if self._client is None:
            self._session = aiohttp.ClientSession()
            # lengths are looked up (and cached) separately, see apple_length
            self._client = ShazamClient(self._session, apple_lengths=False)
        return self._client

    def _store(self, key: str, answer: Any, **extra: Any) -> None:
        self.answers[key] = answer
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        with self.cache.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"key": key, "answer": answer, **extra}) + "\n")

    async def recognize(self, wav: bytes, **extra: Any) -> dict[str, Any] | NoMatch:
        """Return Shazam's answer for this WAV sample (from the cache when it was asked before)."""
        key = "sample:" + hashlib.sha256(wav).hexdigest()
        if key in self.answers:
            self.hits += 1
            answer = self.answers[key]
        else:
            if (wait := self._last_sent + self.min_interval - time.monotonic()) > 0:
                await asyncio.sleep(wait)
            self._last_sent = time.monotonic()
            self.asked += 1
            result = await self._shazam().recognize(wav)
            answer = {"no_match": result.reason} if isinstance(result, NoMatch) else result
            self._store(key, answer, **extra)
        if "no_match" in answer:
            return NoMatch(answer["no_match"])
        answer = dict(answer)
        if answer.get("duration_seconds") is None:
            answer["duration_seconds"] = await self.apple_length(answer.get("apple_music_id"))
        return answer

    async def apple_length(self, apple_id: Any) -> float | None:
        """Return the length from Apple's catalogue (cached; None when Apple has none)."""
        if not isinstance(apple_id, str) or not apple_id.isdigit():
            return None
        key = f"apple:{apple_id}"
        if key not in self.answers:
            self._store(key, await self._shazam().apple_length(apple_id))
        length = self.answers[key]
        return float(length) if length is not None else None

    async def close(self) -> None:
        """Close the HTTP session (if one was opened)."""
        if self._session is not None:
            await self._session.close()
        self._session = self._client = None  # a next event loop opens its own
