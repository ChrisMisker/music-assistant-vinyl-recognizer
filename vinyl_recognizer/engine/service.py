"""
Service: the one place that asks Shazam or AudD.

send is the only sender: it encodes the sample at its speed, keeps the stream-wide clock,
backs off after a real failure and keeps the debug sample. try_audd is an identification
attempt: the per-passage cadence and attempt limit (audd_wait_reason), a clean sample first
(wait_for_clean_sample), the speed per attempt (attempt_speed).
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from ..fingerprints import pcm_to_wav, sample_stats
from ..recognition import NoMatch, RecognitionError
from . import rules
from .base import Part
from .names import describe

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from .core import RecognitionEngine
    from .passage import Passage


class ServiceFailed:
    """A request that failed (network, HTTP or API error): the service backs off."""

    def __init__(self, reason: str) -> None:
        """Fail for reason (the error's text or type, never its payload)."""
        self.reason = reason


class ServicePart(Part):
    """
    Service part: asking Shazam or AudD (see the module docstring).

    Rule switch: clean-sample-wait.
    """

    def __init__(  # noqa: PLR0913 - the service's own settings, keyword-only
        self,
        engine: RecognitionEngine,
        *,
        audd: Callable[[bytes], Awaitable[dict[str, Any] | NoMatch | None]] | None,
        save_sample: Callable[[bytes, dict[str, Any]], Awaitable[None]] | None,
        audd_thorough: bool,
        service_name: str,
        vary_speed: bool = True,
    ) -> None:
        """Belong to engine; hold this part's own state."""
        super().__init__(engine)
        self.audd = audd
        self.save_sample = save_sample
        self.audd_thorough = audd_thorough
        # retries go through AUDD_SPEED_PATTERN; off for Shazam, which matches across speeds
        self.vary_speed = vary_speed
        self.service_name = service_name  # who answers samples, for the logs: Shazam, AudD, ...
        self.service_waiting: Passage | None = None  # an unidentified passage's request in flight
        self.service_busy = False  # any request in flight: no second one meanwhile
        self.last_audd_at: float | None = None  # stream clock
        self.audd_backoff_seconds = 0
        self.audd_blocked_until = 0.0
        self.warned_no_token = False

    def audd_wait_reason(self, passage: Passage) -> str | None:
        """Return why AudD may not be called now, or None if it may."""
        if self.service_busy:
            return "a request is still waiting for its answer"
        if passage.audd_attempts >= self._audd_max_attempts:
            return f"attempt limit ({self._audd_max_attempts}) reached for this passage"
        if passage.seconds < passage.next_audd_at:
            return f"next passage attempt at {passage.next_audd_at:.0f}s"
        if self.engine.stream_seconds < self.audd_blocked_until:
            return f"error backoff ({self.audd_backoff_seconds}s)"
        if (
            self.last_audd_at is not None
            and self.engine.stream_seconds - self.last_audd_at < self._min_interval()
        ):
            return "stream-wide minimum interval"
        return None

    def _min_interval(self) -> float:
        """Return the stream-wide seconds between two requests (a free service: its own)."""
        if self.engine.record.check_predictions:
            return float(rules.FREE_SERVICE_MIN_INTERVAL_SECONDS)
        return float(rules.AUDD_MIN_INTERVAL_SECONDS)

    async def try_audd(
        self,
        passage: Passage,
        pcm: bytes,
        window_end: float,
        speed: float | None = None,
        *,
        holes_checked: bool = False,
    ) -> dict[str, Any] | None:
        """Ask the service about the sample when allowed; return its hit, or None (refused or no match)."""
        if self.audd is None:
            if not self.warned_no_token:
                self.warned_no_token = True
                self.logger.warning(
                    "No recognition service (Shazam off, no AudD API token): unknown tracks "
                    "cannot be identified or learned; only previously learned tracks are "
                    "recognized"
                )
            return None
        if (reason := self.audd_wait_reason(passage)) is not None:
            self.logger.debug("AudD skipped (passage %s): %s", passage.short_id, reason)
            return None
        if not holes_checked and await self.wait_for_clean_sample(passage, pcm):
            return None
        self.count_attempt(passage)
        fast = self.audd_thorough or passage.audd_attempts < rules.AUDD_FAST_ATTEMPTS
        passage.next_audd_at = passage.seconds + (
            rules.AUDD_FAST_INTERVAL_SECONDS if fast else rules.AUDD_SLOW_INTERVAL_SECONDS
        )
        if speed is None:
            speed = self.attempt_speed(passage.audd_attempts)
        passage.audd_last_speed = speed
        passage.audd_last_miss = None
        self.logger.info(
            "%s attempt %d/%d on %ds sample at %+.1f%% (passage %s)",
            self.service_name,
            passage.audd_attempts,
            self._audd_max_attempts,
            rules.SAMPLE_SECONDS,
            speed,
            passage.short_id,
        )
        answer = await self.send(passage, pcm, window_end, speed)
        if isinstance(answer, ServiceFailed):
            return None
        if isinstance(answer, NoMatch):
            self.logger.info(
                "%s: no match: %s (passage %s); retrying later",
                self.service_name,
                answer.reason,
                passage.short_id,
            )
            passage.audd_last_miss = answer.reason
            await self.speed.note_tentative_miss(passage)
            return None
        self.speed.note_hit_speed(passage, speed)
        return answer

    async def send(
        self, passage: Passage, pcm: bytes, window_end: float, speed: float, *, kind: str = ""
    ) -> dict[str, Any] | NoMatch | ServiceFailed:
        """
        Send one sample to the service (the one sender): its hit, a NoMatch, or ServiceFailed.

        Whoever asks (an identification, a check, the record context, the speed sweep) has
        decided that a request is due; this keeps the stream-wide clock, backs off after a real
        failure, and hands the sample to the debug sink (outcome labels start with kind).
        """
        self.last_audd_at = self.engine.stream_seconds
        # off the event loop: resampling 12 s for the speed correction is real CPU work
        wav = await self.run_blocking(pcm_to_wav, pcm, self.engine.fmt, speed)
        try:
            result = await self.ask_service(passage, wav)
        except asyncio.CancelledError:
            raise
        except RecognitionError as err:
            self.register_audd_failure(str(err))
            await self.keep_sample(
                wav, pcm, passage, window_end, f"{kind}error: {err}", speed=speed
            )
            return ServiceFailed(str(err))
        except Exception as err:  # noqa: BLE001 - any failure is an AudD failure, never fatal
            self.register_audd_failure(f"{type(err).__name__}: {err}")
            await self.keep_sample(
                wav, pcm, passage, window_end, f"{kind}error: {type(err).__name__}", speed=speed
            )
            return ServiceFailed(type(err).__name__)
        self.audd_backoff_seconds = 0
        self.audd_blocked_until = 0.0
        if result is None or isinstance(result, NoMatch):
            miss = result if isinstance(result, NoMatch) else NoMatch("no result")
            await self.keep_sample(
                wav, pcm, passage, window_end, f"{kind}no match: {miss.reason}", speed=speed
            )
            return miss
        await self.keep_sample(
            wav, pcm, passage, window_end, f"{kind}hit: {describe(result)}", speed=speed
        )
        return result

    @staticmethod
    def count_attempt(passage: Passage) -> None:
        """Count a request about the passage (the attempt limit and the speed pattern use it)."""
        passage.audd_attempts += 1

    def ask_by(self, passage: Passage, seconds: float) -> None:
        """Let the passage's next attempt come no later than seconds (passage time)."""
        passage.next_audd_at = min(passage.next_audd_at, seconds)

    @property
    def backing_off(self) -> bool:
        """Return whether the service is in error backoff (after a real failure)."""
        return self.engine.stream_seconds < self.audd_blocked_until

    async def ask_service(self, passage: Passage, wav: bytes) -> dict[str, Any] | NoMatch | None:
        """Send one request; while it waits, an unknown passage goes on being looked up."""
        assert self.audd is not None  # checked by the caller
        self.service_busy = True
        if not passage.identified:
            self.service_waiting = passage
        try:
            return await self.audd(wav)
        finally:
            self.service_busy = False
            self.service_waiting = None

    async def wait_for_clean_sample(self, passage: Passage, pcm: bytes) -> bool:
        """
        Return True if this AudD sample has many stream holes and a cleaner window should be awaited.

        Call only when AudD would be asked now. Waits at most AUDD_MAX_HOLE_SKIPS windows in a
        row; after that the sample goes anyway.
        """
        holes, longest = await self.memory.hole_stats(pcm)
        if (
            holes >= rules.AUDD_HOLES_TO_WAIT
            and passage.audd_hole_skips < rules.AUDD_MAX_HOLE_SKIPS
        ):
            passage.audd_hole_skips += 1
            self.logger.info(
                "AudD sample has %d stream hole(s) (longest %d ms): waiting for a clean window "
                "(%d/%d, passage %s)",
                holes,
                round(longest * 1000),
                passage.audd_hole_skips,
                rules.AUDD_MAX_HOLE_SKIPS,
                passage.short_id,
            )
            return True
        if holes >= rules.AUDD_HOLES_TO_WAIT:
            self.logger.info(
                "AudD sample has %d stream hole(s) (longest %d ms): no cleaner window, "
                "sending it anyway (passage %s)",
                holes,
                round(longest * 1000),
                passage.short_id,
            )
        passage.audd_hole_skips = 0
        return False

    def attempt_speed(self, attempt: int) -> float:
        """Return the speed correction (%) for the n-th AudD attempt of a passage (1-based)."""
        if self.speed.calibration is not None:
            return self.speed.calibration.attempt_speed(attempt)
        if not self.vary_speed:
            return self.speed.audd_speed_percent
        offset = rules.AUDD_SPEED_PATTERN[(attempt - 1) % len(rules.AUDD_SPEED_PATTERN)]
        return self.speed.audd_speed_percent + offset * rules.AUDD_SPEED_STEP_PERCENT

    async def keep_sample(  # noqa: PLR0913 - the speed is the sample's own
        self,
        wav: bytes,
        pcm: bytes,
        passage: Passage,
        window_end: float,
        outcome: str,
        *,
        speed: float,
    ) -> None:
        """Hand an AudD sample to the debug sink (if enabled). Never raises."""
        if self.save_sample is None:
            return
        try:
            info: dict[str, Any] = {
                "passage": passage.id,
                "attempt": passage.audd_attempts,
                "window_seconds": [
                    round(max(0.0, window_end - rules.SAMPLE_SECONDS), 1),
                    window_end,
                ],
                "outcome": outcome,
                "speed_correction_percent": speed,
                "source_format": f"{self.engine.fmt.sample_rate}Hz/{self.engine.fmt.channels}ch/"
                f"{self.engine.fmt.content_type}",
                **(await self.run_blocking(sample_stats, pcm, self.engine.fmt)),
                "stream_holes": await self.memory.holes(pcm),
            }
            await self.save_sample(wav, info)
        except Exception:
            self.logger.exception("Could not save the AudD debug sample")

    def register_audd_failure(self, reason: str) -> None:
        """Back off after a real service failure (doubling, up to the maximum)."""
        self.audd_backoff_seconds = (
            rules.AUDD_INITIAL_BACKOFF_SECONDS
            if self.audd_backoff_seconds <= 0
            else min(self.audd_backoff_seconds * 2, rules.AUDD_MAX_BACKOFF_SECONDS)
        )
        self.audd_blocked_until = self.engine.stream_seconds + self.audd_backoff_seconds
        self.logger.warning(
            "%s failed: %s; backing off %ds",
            self.service_name,
            reason,
            self.audd_backoff_seconds,
        )

    @property
    def _audd_max_attempts(self) -> int:
        return (
            rules.AUDD_THOROUGH_MAX_ATTEMPTS
            if self.audd_thorough
            else rules.AUDD_MAX_ATTEMPTS_PER_PASSAGE
        )
