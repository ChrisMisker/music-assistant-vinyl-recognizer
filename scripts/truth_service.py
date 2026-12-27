"""
A service that answers from checked truth.json files instead of Shazam (offline measurements).

Each sample is answered with the truth song playing 6 s before the sample ended (its middle), with
the timecode at the sample's end and Apple's length from the truth (None when Shazam had none);
music no truth song covers, and gaps, get no match. Shazam's majority name is used (names[0]),
as Shazam would answer. Nothing is sent anywhere.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from vinyl_recognizer.recognition import NoMatch


class TruthService:
    """Answers like CachedShazam, from the truth of the folders the recordings come from."""

    def __init__(self, folder: Path, now: Any) -> None:
        """Load the truth.json of every folder a recording in folder comes from (symlinks too)."""
        self.now = now  # callable: the recording's current time
        self.songs: list[dict[str, Any]] = []
        seen = set()
        for path in folder.glob("*_[0-9][0-9].*"):
            truth = path.resolve().parent / "truth.json"
            if truth in seen or not truth.exists():
                continue
            seen.add(truth)
            for session in json.loads(truth.read_text())["sessions"]:
                for song in session["songs"]:
                    if not song.get("weak"):
                        self.songs.append(song)
        self.asked = 0
        self.hits = 0

    def _song_at(self, when: datetime) -> dict[str, Any] | None:
        for song in self.songs:
            if datetime.fromisoformat(song["music_from"]) <= when <= datetime.fromisoformat(
                song["music_to"]
            ):
                return song
        return None

    async def recognize(self, wav: bytes, **extra: Any) -> dict[str, Any] | NoMatch:  # noqa: ARG002
        """Return the truth's answer for the sample that ends now."""
        self.asked += 1
        end = self.now()
        song = self._song_at(end - timedelta(seconds=6))
        if song is None:
            return NoMatch("no match")
        name = (song.get("names") or [song["title"]])[0]
        artist, _, title = name.partition(" - ")
        timecode = (end - datetime.fromisoformat(song["song_start"])).total_seconds()
        return {
            "artist": artist,
            "title": title or artist,
            "album": None,
            "artwork": None,
            "uri": None,
            "timecode_seconds": max(0.0, round(timecode)),
            "duration_seconds": song.get("apple_length"),
            "service": "Shazam",
        }

    async def apple_length(self, apple_id: Any) -> float | None:  # noqa: ARG002
        """No catalogue: the truth carries the lengths."""
        return None

    async def close(self) -> None:
        """Nothing to close."""
