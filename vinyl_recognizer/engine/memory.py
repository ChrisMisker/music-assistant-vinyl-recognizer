"""
Memory: what is learned and stored.

Learn windows only for an identified song inside its timeline (learn, learn_guard,
learn_limit), and the lookups made before it was known once it is (store_early_windows);
store its song start and length (settle); prune to two plays per part of a song (_prune).
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from ..fingerprints import Fingerprints, stream_holes
from . import rules
from .base import Part
from .names import describe
from .timeline import length_measured, song_length

if TYPE_CHECKING:
    from .core import RecognitionEngine
    from .passage import Passage


class MemoryPart(Part):
    """
    Memory part: learning and storing (see the module docstring).

    Rule switch: early-windows.
    """

    def __init__(self, engine: RecognitionEngine) -> None:
        """Belong to engine; hold this part's own state."""
        super().__init__(engine)
        self.hole_cache: tuple[bytes, tuple[int, float]] | None = None

    async def settle(self, passage: Passage) -> None:
        """
        Store where the song started in this play and correct the play it followed.

        Only with an exact song start (AudD timecode or a stored start of the matched play).
        On a gapless record the previous track ended where this song started: its windows
        past that moment are trimmed and its length is observed.
        """
        if (
            passage.settled
            or passage.track_id is None
            or passage.song_start_at is None
            or not passage.song_start_exact
        ):
            return
        passage.settled = True
        try:
            await self.run_blocking(
                self.db.set_song_start, passage.track_id, passage.id, passage.song_start_at
            )
            previous = passage.follows
            if previous is None:
                return
            passage.follows = None
            real_end = previous.closed_at + passage.song_start_at
            if passage.song_start_at < 0:
                # The previous play's windows past its real end hold this song: move them here.
                moved, removed = await self.run_blocking(
                    self.db.move_passage_tail,
                    previous.track_id,
                    previous.passage_id,
                    real_end,
                    float(rules.SAMPLE_SECONDS),
                    (passage.track_id, passage.id, previous.closed_at),
                )
                self.logger.info(
                    "%s started %.0fs before the boundary: of the previous track's windows "
                    "past its real end, moved %d to this song and removed %d that held both "
                    "(passage %s)",
                    describe(passage.metadata),
                    -passage.song_start_at,
                    moved,
                    removed,
                    previous.passage_id[:8],
                )
            if previous.song_start_at is not None and previous.song_start_exact:
                length = real_end - previous.song_start_at
                expected = song_length(passage.metadata or {})
                if (
                    previous.track_id == passage.track_id
                    and abs(length) <= rules.CONTINUED_PLAY_SECONDS
                    and passage.identified_locally
                ):
                    # the same play went on through the end its stored length implied: that
                    # length was another edit's (an AudD hit replaces it in _ran_past_length)
                    if await self.run_blocking(self.db.distrust_duration, passage.track_id, None):
                        self.logger.info(
                            "%s played on past its stored length: that AudD length is no longer "
                            "used; a length measured at its real end will be (passage %s)",
                            describe(passage.metadata),
                            previous.passage_id[:8],
                        )
                elif previous.track_id == passage.track_id and not (
                    expected is not None and length >= expected.seconds - rules.END_REACHED_SECONDS
                ):
                    # the same song again without a gap: the needle was moved back or ahead
                    # quickly (2026-12-05, When I Fall In Love: 101 s noted for a 185 s song)
                    self.logger.info(
                        "%s went on from another position at %.0fs of it: no length observed "
                        "(passage %s)",
                        describe(passage.metadata),
                        length,
                        previous.passage_id[:8],
                    )
                else:
                    await self.timeline.observe_length(previous.track_id, length)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("Could not correct track timing (passage %s)", passage.short_id)

    def _within_song(self, passage: Passage, window_end: float) -> bool:
        """Return whether a window lies within the identified song (with the tolerances)."""
        if (
            passage.song_start_at is not None
            and window_end - rules.SAMPLE_SECONDS
            < passage.song_start_at - rules.SONG_START_TOLERANCE_SECONDS
        ):
            return False
        return (
            passage.track_end_at is None
            or passage.length_unknown  # the end is only when to ask, not an expected end
            or window_end <= passage.track_end_at - self.learn_guard(passage)
        )

    @staticmethod
    def learn_limit(passage: Passage) -> int:
        """Seconds of a passage to learn at most: longer when the end guard knows the end."""
        if passage.track_end_at is not None and passage.song_start_exact:
            return rules.MAX_LEARN_SECONDS_KNOWN_END
        return rules.MAX_LEARN_SECONDS_PER_PASSAGE

    def learn_guard(self, passage: Passage) -> int:
        """Seconds before the expected end at which learning stops."""
        if self.segment.soft_boundaries and not length_measured(passage.metadata):
            return rules.UNCERTAIN_END_GUARD_SECONDS
        return rules.TRACK_END_GUARD_SECONDS

    async def learn(self, passage: Passage, pcm: bytes, window_end: float) -> None:
        """Learn one window of an identified passage, then run the follow-up check that is due."""
        try:
            if not await self._learned_enough(passage, window_end):
                hashes = await self.song.fingerprint(pcm, self.song.divisor(window_end))
                await self._store_reference(passage, hashes, window_end, await self.holes(pcm))
                if passage.position_lookups_left > 0 and self.is_current(passage):
                    await self.timeline.decide_position(passage, hashes, window_end)
                if self.segment.local_end_check_due(
                    passage, window_end
                ) and await self.segment.check_end_locally(passage, hashes, window_end):
                    return
            if self.timeline.duration_check_due(passage, window_end):
                await self.timeline.check_duration(passage, pcm, window_end)
            elif self.speed.speed_check_due(passage, window_end):
                await self.speed.check_speed(passage, pcm, window_end)
            elif self.song.title_check_due(passage):
                await self.song.check_title(passage, pcm, window_end)
            elif self.segment.end_check_due(passage, window_end):
                await self.segment.check_end(passage, pcm, window_end)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("Could not learn window (passage %s)", passage.short_id)

    async def _learned_enough(self, passage: Passage, window_end: float) -> bool:
        """
        Return whether this window's part of the song is learned enough (see SKIP_LEARNED_PARTS).

        The part is the 6 s bucket of the window start's song position, as prune_track judges it.
        """
        track_id = passage.track_id
        if (
            not rules.SKIP_LEARNED_PARTS
            or track_id is None
            or not passage.identified_locally
            or not passage.song_start_exact
            or passage.song_start_at is None
            or passage.position_lookups_left > 0  # deciding the position needs the fingerprints
        ):
            return False
        if passage.coverage is None or passage.coverage[0] != track_id:
            coverage = await self.run_blocking(
                self.db.play_coverage, track_id, passage.id, float(rules.LEARN_INTERVAL_SECONDS)
            )
            if not self.is_current(passage) or passage.track_id != track_id:
                return False
            passage.coverage = (track_id, coverage)
        start = max(0.0, window_end - rules.SAMPLE_SECONDS)
        bucket = round((start - passage.song_start_at) / rules.LEARN_INTERVAL_SECONDS)
        if passage.coverage[1].get(bucket, 0) < rules.MAX_PLAYS_PER_TRACK:
            return False
        passage.skipped_windows += 1
        if passage.skipped_windows == 1:
            self.logger.info(
                "Passage %s: not learning the parts of %s that %d earlier plays already cover",
                passage.short_id,
                describe(passage.metadata),
                rules.MAX_PLAYS_PER_TRACK,
            )
        return True

    def storable(self, passage: Passage, hashes: Fingerprints) -> bool:
        """Return False (and log) for a window too dense to be real music."""
        landmarks = sum(len(positions) for positions in hashes.values())
        if landmarks <= rules.MAX_LANDMARKS_PER_REFERENCE:
            return True
        self.logger.warning(
            "Not learning a window with %d landmarks (max %d; abnormal input?) (passage %s)",
            landmarks,
            rules.MAX_LANDMARKS_PER_REFERENCE,
            passage.short_id,
        )
        return False

    async def keep_window(
        self, passage: Passage, window_end: float, query: Fingerprints, pcm: bytes
    ) -> None:
        """Keep a lookup window and its stream holes, to learn once the passage is identified."""
        passage.early_windows.append((window_end, query))
        passage.early_holes[window_end] = await self.holes(pcm)

    @staticmethod
    def take_early_windows(
        passage: Passage,
    ) -> tuple[list[tuple[float, Fingerprints]], dict[float, int]]:
        """Take the passage's kept lookup windows and their stream holes (the passage keeps none)."""
        windows, passage.early_windows = passage.early_windows, []
        holes, passage.early_holes = passage.early_holes, {}
        return windows, holes

    def learn_due(self, passage: Passage) -> bool:
        """
        Return whether an identified passage learns a window now (every LEARN_INTERVAL_SECONDS).

        Learning stops for good before the expected end (learn_guard: the next song may already
        play there) and after learn_limit seconds; learn_on lifts the stop.
        """
        if passage.seconds < passage.next_learn_at or passage.learning_capped:
            return False
        if (
            passage.track_end_at is not None
            and not passage.length_unknown  # its end is only the moment to ask
            and passage.seconds > passage.track_end_at - self.learn_guard(passage)
        ):
            passage.learning_capped = True
            self.logger.info(
                "Passage %s: stopped learning %ds before the expected end of %s (%.0fs)",
                passage.short_id,
                self.learn_guard(passage),
                describe(passage.metadata),
                passage.track_end_at,
            )
            return False
        limit = self.learn_limit(passage)
        if passage.seconds > limit:
            passage.learning_capped = True
            self.logger.info("Passage %s: stopped learning after %ds", passage.short_id, limit)
            return False
        passage.next_learn_at = passage.seconds + rules.LEARN_INTERVAL_SECONDS
        return True

    @staticmethod
    def start_learning(passage: Passage) -> None:
        """Start learning a just-identified passage: its first window after one interval."""
        passage.next_learn_at = passage.seconds + rules.LEARN_INTERVAL_SECONDS

    @staticmethod
    def learn_on(passage: Passage) -> None:
        """Lift a stop of learning: the song goes on past the end it was expected to have."""
        passage.learning_capped = False

    @staticmethod
    def settle_again(passage: Passage) -> None:
        """Let the next settle store the play's start and length again (its timing changed)."""
        passage.settled = False

    async def store_early_windows(self, passage: Passage) -> None:
        """Store the lookup windows of a just-identified passage as references."""
        if passage.title_doubted:
            return  # kept until the title check answers (_end_title_doubt)
        windows, holes = self.take_early_windows(passage)
        within = [(end, hashes) for end, hashes in windows if self._within_song(passage, end)]
        if len(within) < len(windows):
            self.logger.info(
                "Not learning %d early windows outside %s (passage %s)",
                len(windows) - len(within),
                describe(passage.metadata),
                passage.short_id,
            )
        windows = [(end, hashes) for end, hashes in within if self.storable(passage, hashes)]
        windows = [
            (end, hashes) for end, hashes in windows if not await self._learned_enough(passage, end)
        ]
        if not windows or not self.is_current(passage) or passage.track_id is None:
            return
        results = await self.run_blocking(
            self.db.add_references,
            passage.track_id,
            passage.id,
            [(max(0.0, end - rules.SAMPLE_SECONDS), hashes) for end, hashes in windows],
            [holes.get(end) for end, _ in windows],
        )
        stored = [(ref, count) for ref, count in results if ref]
        if stored:
            self.logger.info(
                "Learned %d early references: %s passage=%s refs=%d-%d landmarks=%d "
                "covering %.0f-%.0fs",
                len(stored),
                describe(passage.metadata),
                passage.short_id,
                stored[0][0],
                stored[-1][0],
                sum(count for _, count in stored),
                max(0.0, windows[0][0] - rules.SAMPLE_SECONDS),
                windows[-1][0],
            )
        await self._prune(passage)

    async def holes(self, pcm: bytes) -> int:
        """Return the number of stream holes in a window (see stream_holes)."""
        return (await self.hole_stats(pcm))[0]

    async def hole_stats(self, pcm: bytes) -> tuple[int, float]:
        """
        Count a window's stream holes in a worker thread (12 s of PCM: real work on the HA Blue).

        The same window is often asked about twice (AudD check, then learning): the last answer
        is kept for the same PCM object.
        """
        if self.hole_cache is not None and self.hole_cache[0] is pcm:
            return self.hole_cache[1]
        stats: tuple[int, float] = await self.run_blocking(
            stream_holes, pcm, self.engine.fmt, rules.AUDD_HOLE_MIN_SECONDS
        )
        self.hole_cache = (pcm, stats)
        return stats

    async def _store_reference(
        self, passage: Passage, hashes: Fingerprints, window_end: float, holes: int | None = None
    ) -> None:
        if not self.is_current(passage) or passage.track_id is None:
            return
        if not self.storable(passage, hashes):
            return
        if passage.title_doubted:
            if len(passage.early_windows) < rules.MAX_EARLY_WINDOWS:
                passage.early_windows.append((window_end, hashes))
                if holes is not None:
                    passage.early_holes[window_end] = holes
            return
        reference_id, count = await self.run_blocking(
            self.db.add_reference,
            passage.track_id,
            passage.id,
            max(0.0, window_end - rules.SAMPLE_SECONDS),
            hashes,
            holes,
        )
        if reference_id:
            self.logger.info(
                "Learned local reference: %s passage=%s ref=%d landmarks=%d at=%.0fs",
                describe(passage.metadata),
                passage.short_id,
                reference_id,
                count,
                window_end - rules.SAMPLE_SECONDS,
            )
            await self._prune(passage)

    async def _prune(self, passage: Passage) -> None:
        """Keep MAX_PLAYS_PER_TRACK plays per part of the track, dropping covered older plays."""
        if not self.is_current(passage) or passage.track_id is None:
            return
        removed = await self.run_blocking(
            self.db.prune_track,
            passage.track_id,
            passage.id,
            rules.MAX_PLAYS_PER_TRACK,
            float(rules.LEARN_INTERVAL_SECONDS),
            rules.MIN_UNIQUE_COVERAGE_SECONDS,
        )
        if removed:
            self.logger.info(
                "Removed %d references of older plays of %s (keeping %d plays per part of it)",
                removed,
                describe(passage.metadata),
                rules.MAX_PLAYS_PER_TRACK,
            )
