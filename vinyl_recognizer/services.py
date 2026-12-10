"""
Shazam first, AudD as the backup (user's choice, 2026-12-10).

With Shazam on and an AudD token, a sample goes to Shazam; only when Shazam has no match or
refuses (after its own retries) does AudD get it, and at most once per FALLBACK_INTERVAL_SECONDS
per stream, like AudD's own slow cadence: a track neither service knows costs about one AudD
request per 90 s, a track Shazam knows costs none.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from .recognition import NoMatch, RecognitionError

if TYPE_CHECKING:
    import logging
    from collections.abc import Awaitable, Callable

    Service = Callable[[bytes], Awaitable[dict[str, Any] | NoMatch | None]]

FALLBACK_INTERVAL_SECONDS = 90.0


class FallbackRecognizer:
    """Ask the primary service; on a miss or failure the fallback, now and then."""

    def __init__(  # noqa: PLR0913 - names, interval and clock are keyword-only
        self,
        primary: Service,
        fallback: Service,
        logger: logging.Logger,
        *,
        names: tuple[str, str] = ("Shazam", "AudD"),
        interval: float = FALLBACK_INTERVAL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Primary and fallback: async WAV -> metadata | NoMatch, raising RecognitionError."""
        self._primary = primary
        self._fallback = fallback
        self._logger = logger
        self._names = names
        self._interval = interval
        self._clock = clock
        self._last_fallback: float | None = None

    async def __call__(self, wav_bytes: bytes) -> dict[str, Any] | NoMatch | None:
        """Recognize a sample: the primary's answer, or the fallback's when it is due."""
        failure: RecognitionError | None = None
        try:
            result = await self._primary(wav_bytes)
        except RecognitionError as err:
            failure, result = err, None
        if isinstance(result, dict):
            return result
        why = str(failure) if failure is not None else getattr(result, "reason", "no match")
        now = self._clock()
        if self._last_fallback is not None and now - self._last_fallback < self._interval:
            if failure is not None:
                raise failure
            return result
        self._last_fallback = now
        self._logger.info("%s: %s; asking %s", self._names[0], why, self._names[1])
        return await self._fallback(wav_bytes)
