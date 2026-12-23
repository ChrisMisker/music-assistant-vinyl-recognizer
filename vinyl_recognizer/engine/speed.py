"""
Speed: the turntable's playback speed and the source's noise floor.

The speed at which the service finds this turntable's records (AudD) and the learned noise floor.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from .. import speed_calibration as calibration_rules
from ..database import ALIASES, track_key
from ..fingerprints import pcm_to_wav
from ..noise_floor import DEFAULT_FLOOR_DBFS, NoiseFloor
from ..recognition import NoMatch
from ..speed_calibration import edge_speeds
from . import rules
from .base import Part
from .names import describe

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from ..speed_calibration import SpeedCalibration
    from .core import RecognitionEngine
    from .passage import Passage


class SpeedPart(Part):
    """
    Calibration: playback speed and noise floor.

    The speed at which the service finds this turntable's records (AudD) and the learned
    noise floor of the source. Rule switches: speed-check, learn-speed-on-known.
    """

    def __init__(  # noqa: PLR0913 - injected like the engine's own dependencies
        self,
        engine: RecognitionEngine,
        *,
        noise_floor: NoiseFloor | None,
        save_noise_floor: Callable[[NoiseFloor], Awaitable[None]] | None,
        audd_speed_percent: float,
        speed_calibration: SpeedCalibration | None,
        save_calibration: Callable[[SpeedCalibration], Awaitable[None]] | None,
    ) -> None:
        """Belong to engine; hold this part's own state."""
        super().__init__(engine)
        self.noise_floor = noise_floor
        self.save_noise_floor = save_noise_floor
        self.reported_floor = noise_floor.learned if noise_floor is not None else None
        self.quiet_start_logged = False  # the start floor for quiet music is logged once
        self.audd_speed_percent = audd_speed_percent
        self.calibration = speed_calibration
        self.save_calibration = save_calibration

    def sweep_due(self, passage: Passage) -> bool:
        """Return whether this AudD miss should start a speed-calibration sweep."""
        cal = self.calibration
        return (
            cal is not None
            and not passage.speed_swept
            and passage.audd_last_miss == "no result"  # not error 300 (near-silence), not an error
            and self.is_current(passage)
            and cal.sweep_allowed(self.engine.clock())
        )

    async def speed_sweep(
        self,
        passage: Passage,
        pcm: bytes,
        window_end: float,
        *,
        expect: set[str] | None = None,
        first: float | None = None,
    ) -> dict[str, Any] | None:
        """
        Send the sample that just missed at other speeds; on a hit, measure AudD's window.

        Returns AudD's result (the passage is identified by it) or None. Stops without a verdict
        when the passage ends or AudD fails (the next unknown track sweeps again). With expect
        (checking a known track) only those song keys count as a hit.
        """
        cal = self.calibration
        assert cal is not None
        passage.speed_swept = True
        tried = {passage.audd_last_speed}
        speeds = [s for s in cal.sweep_speeds() if s not in tried]
        if first is not None:
            speeds = [first, *(s for s in speeds if s != first)]
            self.logger.info(
                "Speed calibration: trying a sample at up to %d speeds (%+.1f%% .. %+.1f%%) "
                "(passage %s)",
                len(speeds),
                min(speeds),
                max(speeds),
                passage.short_id,
            )
        else:
            self.logger.info(
                "Speed calibration: AudD missed at %+.2f%%; trying the same sample at up to %d "
                "other speeds (%+.1f%% .. %+.1f%%) (passage %s)",
                passage.audd_last_speed or 0.0,
                len(speeds),
                min(speeds),
                max(speeds),
                passage.short_id,
            )
        found: tuple[float, dict[str, Any]] | None = None
        for speed in speeds:
            outcome = await self.sweep_request(passage, pcm, window_end, speed)
            if outcome is False:
                return None  # passage ended or AudD failed: no verdict
            if isinstance(outcome, dict) and (expect is None or track_key(outcome) in expect):
                found = (speed, outcome)
                break
        if found is None:
            cal.record_dry_sweep(self.engine.clock())
            self.logger.info(
                "Speed calibration: no song at any speed (an unknown record, or a turntable far "
                "off speed); dry sweep %d/%d (passage %s)",
                cal.dry_sweeps,
                calibration_rules.MAX_DRY_SWEEPS,
                passage.short_id,
            )
            await self._store_calibration()
            return None
        speed, hit = found
        low, high = await self._measure_window(passage, pcm, window_end, speed, track_key(hit))
        was = cal.estimate
        cal.record_window(low, high)
        cal.check_due = False
        cal.suspect_tracks = 0
        self.logger.info(
            "Speed calibration: AudD named %s from %+.2f%% to %+.2f%%: estimate %+.2f%% (was "
            "%+.2f%%; %s) (passage %s)",
            describe(hit),
            low,
            high,
            cal.estimate,
            was,
            "confirmed by its neighbours"
            if cal.calibrated
            else "one speed only: tentative until the next identification",
            passage.short_id,
        )
        await self._store_calibration()
        if not self.is_current(passage):
            return None
        passage.audd_hit_speed_percent = round((low + high) / 2, 3)
        return hit

    async def _measure_window(
        self, passage: Passage, pcm: bytes, window_end: float, speed: float, song: str
    ) -> tuple[float, float]:
        """Return the speeds around a sweep hit at which AudD names the same song."""
        low = high = speed
        for direction in (-1, 1):
            for edge in edge_speeds(speed, direction):
                outcome = await self.sweep_request(passage, pcm, window_end, edge)
                if outcome is False:
                    return low, high  # keep what was found: at worst a tentative estimate
                if not isinstance(outcome, dict) or track_key(outcome) != song:
                    break
                low, high = min(low, edge), max(high, edge)
        return low, high

    async def sweep_request(
        self, passage: Passage, pcm: bytes, window_end: float, speed: float
    ) -> dict[str, Any] | bool:
        """One sweep request: AudD's result, True for a no-match, False to stop the sweep."""
        await asyncio.sleep(calibration_rules.SWEEP_INTERVAL_SECONDS)
        if self.engine.stopped or not self.is_current(passage) or self.service.audd is None:
            return False
        wav = await self.run_blocking(pcm_to_wav, pcm, self.engine.fmt, speed)
        self.service.last_audd_at = self.engine.stream_seconds
        passage.calibration_requests += 1
        try:
            result = await self.service.ask_service(passage, wav)
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001 - an AudD failure ends the sweep, never fatal
            self.service.register_audd_failure(f"{type(err).__name__}: {err}")
            return False
        if result is None or isinstance(result, NoMatch):
            self.logger.debug("Speed calibration: no match at %+.2f%%", speed)
            await self.service.keep_sample(
                wav, pcm, passage, window_end, "sweep: no match", speed=speed
            )
            return True
        self.logger.info(
            "Speed calibration: %s at %+.2f%% (passage %s)",
            describe(result),
            speed,
            passage.short_id,
        )
        await self.service.keep_sample(
            wav, pcm, passage, window_end, f"sweep hit: {describe(result)}", speed=speed
        )
        return result

    async def learn_speed(self, speed: float) -> None:
        """Confirm or refine the estimate after an AudD identification at this speed."""
        cal = self.calibration
        if cal is None or cal.state == calibration_rules.UNCALIBRATED:
            return
        was = cal.estimate
        confirmed = cal.state == calibration_rules.TENTATIVE
        cal.record_hit(speed)
        self.logger.info(
            "Speed calibration: AudD hit at %+.2f%%: estimate %+.2f%% -> %+.2f%%%s",
            speed,
            was,
            cal.estimate,
            " (tentative estimate confirmed)" if confirmed else "",
        )
        await self._store_calibration()

    async def note_tentative_miss(self, passage: Passage) -> None:
        """Count an unknown track AudD keeps missing at the estimate (see record_missed_track)."""
        cal = self.calibration
        if (
            cal is None
            or passage.identified
            or passage.tentative_checked
            or passage.audd_attempts < calibration_rules.TENTATIVE_MISSED_ATTEMPTS
        ):
            return
        passage.tentative_checked = True
        change = cal.record_missed_track()
        if change == "dropped":
            self.logger.info(
                "Speed calibration: the tentative estimate found nothing on %d tracks; "
                "calibrating again (passage %s)",
                calibration_rules.TENTATIVE_MISSED_TRACKS,
                passage.short_id,
            )
        elif change == "suspect":
            self.logger.info(
                "Speed calibration: AudD identified none of the last %d tracks at %+.2f%%: an "
                "unknown record, or the speed changed; checking on the next track recognized "
                "locally (passage %s)",
                calibration_rules.SUSPECT_TRACKS,
                cal.estimate,
                passage.short_id,
            )
        await self._store_calibration()

    def speed_check_due(self, passage: Passage, window_end: float) -> bool:
        """Return whether to check the learned speed on this locally recognized track now."""
        cal = self.calibration
        return (
            cal is not None
            and cal.state != calibration_rules.TENTATIVE  # uncalibrated: forgotten (forget())
            and cal.check_due
            and passage.identified_locally
            and not passage.speed_checked
            and passage.metadata is not None
            and window_end >= rules.AUDD_FIRST_ATTEMPT_SECONDS  # past most intros
            and passage.seconds >= passage.identified_at + rules.SAMPLE_SECONDS
            and self.is_current(passage)
            and self.service.audd_wait_reason(passage) is None
        )

    async def check_speed(self, passage: Passage, pcm: bytes, window_end: float) -> None:
        """Send a track AudD knows once at the estimate; on a miss, sweep for that song."""
        cal = self.calibration
        assert cal is not None
        assert passage.metadata is not None
        passage.speed_checked = True
        known = {track_key(passage.metadata), *passage.metadata.get(ALIASES, [])}
        if not cal.calibrated:
            await self._learn_speed_on_known(passage, pcm, window_end, known)
            return
        self.logger.info(
            "Speed calibration: checking %+.2f%% on %s, a track AudD knows (passage %s)",
            cal.estimate,
            describe(passage.metadata),
            passage.short_id,
        )
        hit = await self.service.try_audd(passage, pcm, window_end, speed=cal.estimate)
        if hit is not None:
            if track_key(hit) in known:
                cal.record_hit(cal.estimate)
                self.logger.info(
                    "Speed calibration: AudD still names it at %+.2f%%: the speed is fine, the "
                    "tracks AudD missed were unknown to it (passage %s)",
                    cal.estimate,
                    passage.short_id,
                )
            else:
                self.logger.info(
                    "Speed calibration: AudD named %s instead: no verdict, checking on the next "
                    "known track (passage %s)",
                    describe(hit),
                    passage.short_id,
                )
            await self._store_calibration()
            return
        if passage.audd_last_miss != "no result" or not cal.check_sweep_allowed(
            self.engine.clock()
        ):
            return  # no verdict now: the check stays due for the next known track
        found = await self.speed_sweep(passage, pcm, window_end, expect=known)
        if found is None and self.is_current(passage):
            self.logger.info(
                "Speed calibration: %s not found at any speed (AudD may not know this part of "
                "it): keeping %+.2f%% (passage %s)",
                describe(passage.metadata),
                cal.estimate,
                passage.short_id,
            )

    async def _learn_speed_on_known(
        self, passage: Passage, pcm: bytes, window_end: float, known: set[str]
    ) -> None:
        """
        Learn a forgotten speed on a track AudD knows: sweep at once, only that song counts.

        After 'Forget the learned speed' there is no reason to wait for a track AudD misses: on a
        track recognized locally the right answer is known, so a wrong song at some speed (AudD's
        compilations) cannot set the speed (user's idea, 2026-12-05).
        """
        cal = self.calibration
        assert cal is not None
        assert passage.metadata is not None
        if not cal.check_sweep_allowed(self.engine.clock()):
            return  # the daily limit: stays due for a later known track
        self.logger.info(
            "Speed calibration: learning the speed from scratch on %s, a track AudD knows "
            "(passage %s)",
            describe(passage.metadata),
            passage.short_id,
        )
        found = await self.speed_sweep(passage, pcm, window_end, expect=known, first=cal.estimate)
        if found is None and self.is_current(passage):
            self.logger.info(
                "Speed calibration: %s not found at any speed (AudD may not know this part of "
                "it): trying again on the next known track (passage %s)",
                describe(passage.metadata),
                passage.short_id,
            )

    def _noise_floor_measured(self) -> None:
        """Store a new measurement of the noise floor; log when the learned floor moved."""
        noise_floor = self.noise_floor
        assert noise_floor is not None  # only called with one
        learned, previous = noise_floor.learned, self.reported_floor
        if learned is not None and (previous is None or abs(learned - previous) >= 1.0):
            self.reported_floor = learned
            self.logger.info(
                "Noise floor %s: %.1f dBFS from %d quiet runs between music; "
                "silence <= %.1f dBFS, music again >= %.1f dBFS",
                "learned" if previous is None else f"moved from {previous:.1f}",
                learned,
                len(noise_floor.runs),
                noise_floor.silence_dbfs,
                noise_floor.resume_dbfs,
            )
        if self.save_noise_floor is not None:
            self.in_background(self._store_noise_floor(noise_floor.snapshot()))

    def feed_noise_floor(
        self, noise_floor: NoiseFloor, level_dbfs: float, chunk_seconds: float
    ) -> None:
        """Feed the noise floor learner one chunk level (cheap)."""
        if noise_floor.feed(level_dbfs, chunk_seconds):
            self._noise_floor_measured()
        if not self.quiet_start_logged:
            self._log_quiet_start(noise_floor)

    def _log_quiet_start(self, noise_floor: NoiseFloor) -> None:
        """Log once when quiet music lowers the thresholds before the floor is learned."""
        quiet = noise_floor.start_floor <= DEFAULT_FLOOR_DBFS - rules.QUIET_START_LOG_DB
        if not quiet or noise_floor.learned is not None:
            return
        self.quiet_start_logged = True
        self.logger.info(
            "Noise floor not learned yet and the music is quiet: silence <= %.1f dBFS, "
            "music again >= %.1f dBFS until it is (follows the music level)",
            noise_floor.silence_dbfs,
            noise_floor.resume_dbfs,
        )

    async def _store_noise_floor(self, snapshot: NoiseFloor) -> None:
        if self.save_noise_floor is None:
            return
        try:
            await self.save_noise_floor(snapshot)
        except Exception:
            self.logger.exception("Could not store the noise floor")

    async def _store_calibration(self) -> None:
        if self.calibration is None or self.save_calibration is None:
            return
        try:
            await self.save_calibration(self.calibration)
        except Exception:
            self.logger.exception("Could not store the speed calibration")

    @property
    def base_speed_percent(self) -> float:
        """Return the current AudD speed correction: the learned estimate or the setting."""
        if self.calibration is not None:
            return self.calibration.estimate
        return self.audd_speed_percent

    @property
    def _speed_factor(self) -> float:
        """Real (turntable) seconds per second of the original recording, from the correction."""
        return 1.0 + self.base_speed_percent / 100.0

    def passage_factor(self, passage: Passage) -> float:
        """Return the speed factor for AudD's timecode and length here (the hit's sample)."""
        if passage.audd_hit_speed_percent is None:
            return self._speed_factor
        return 1.0 + passage.audd_hit_speed_percent / 100.0
