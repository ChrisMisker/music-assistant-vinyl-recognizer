"""
What every recognition service (Shazam, AudD) gives the engine.

A service is an async callable: WAV sample -> metadata dict, or NoMatch (a normal miss, with
the reason), raising RecognitionError on a real failure (HTTP, network, refused). The metadata
dict has at least artist and title; optionally album, artwork, uri, isrc, duration_seconds and
the position in the song at the END of the sample: ``timecode_seconds`` (Shazam, ms precision)
or AudD's ``audd_timecode`` ("mm:ss"). ``service`` names who answered (logs).
"""

from __future__ import annotations

from typing import Any


class RecognitionError(Exception):
    """A real failure of a recognition service. Messages never contain a token."""


class NoMatch:
    """A normal no-match, with the reason (for logs and debugging)."""

    def __init__(self, reason: str) -> None:
        """Keep the reason, e.g. "no result" or "error 300 (no fingerprint)"."""
        self.reason = reason

    def __repr__(self) -> str:
        """Return a readable representation."""
        return f"NoMatch({self.reason!r})"


def parse_timecode(value: Any) -> float | None:
    """Turn AudD's "mm:ss" (or "hh:mm:ss") timecode into seconds; None if unusable."""
    if not isinstance(value, str):
        return None
    try:
        parts = [int(part) for part in value.strip().split(":")]
    except ValueError:
        return None
    if len(parts) not in {2, 3} or any(part < 0 for part in parts):
        return None
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + part
    return float(seconds)


def hit_timecode(hit: dict[str, Any]) -> float | None:
    """Return the song position at the end of the sample of a hit, from any service."""
    value = hit.get("timecode_seconds")
    if isinstance(value, int | float) and not isinstance(value, bool) and value >= 0:
        return float(value)
    return parse_timecode(hit.get("audd_timecode"))
