"""
Song: which song it is, and how sure the engine is.

Ladder (recognize, every lookup of an unidentified passage):
1. local match: a strong window, a credible one twice (MatchConfirmer), or a time-consistent
   cluster across lookups (TimelineEvidence, judge_timeline).
2. a predicted track confirmed by the service (the Record part asks, check_prediction).
3. the service (recognize_with_audd via Service.try_audd), postponed one lookup while a local
   candidate is close (postpones_service). An answer that contradicts what is expected is held
   until a second answer names the same song (holds_back): the song before a quiet moment going
   on (expect_same_song, until its expected end), the record's prediction (an answer not on
   the side playing), or a side's first track (a mid-side track of the record in context as a
   side starts) (Record.contradicts).
identify then makes it the passage's song: timing from the Timeline part, the report from the
Play part, the record from the Record part.

Expected: after a quiet moment (a gap of at most REJOIN_MAX_SILENCE_SECONDS) with at least
EXPECT_SAME_SONG_MIN_LEFT_SECONDS of the song left, the song before it stays shown while the new
passage is not identified (keeps_expected_shown) and one contradicting answer is held.

Doubt: a name that came with an implausible position is checked once more (check_title); no
answer keeps the doubt and asks again a few times (_title_check_unanswered); until it is
settled the early windows are not learned (_end_title_doubt).

Names are compared only with names.same_song ("the same song?") and names.same_recording
("the same recording?").
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from ..fingerprints import DENSITY_DIVISOR, Fingerprints, QueryMatch
from ..recognition import hit_timecode
from . import rules
from .base import Part
from .evidence import coherent_votes_required, evidence_add, evidence_best
from .names import describe, same_song
from .timeline import TrackLength, song_length

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from ..database import LocalLookup
    from .core import RecognitionEngine
    from .passage import Passage
    from .play import HeardPlay


class Decision(StrEnum):
    """Outcome of judging a local candidate."""

    ACCEPT_STRONG = "accepted (strong)"
    ACCEPT_CONFIRMED = "accepted (confirmed)"
    ACCEPT_COHERENT = "accepted (time-consistent)"
    PENDING = "pending confirmation"
    REJECT = "rejected"

    @property
    def accepted(self) -> bool:
        """Return whether this decision identifies the track."""
        return self in (
            Decision.ACCEPT_STRONG,
            Decision.ACCEPT_CONFIRMED,
            Decision.ACCEPT_COHERENT,
        )


@dataclass
class MatchConfirmer:
    """
    Judge the best single window of each lookup.

    Two ways to accept: one strong window, or the same track credible on consecutive lookups.
    Evidence spread over many lookups is judged by TimelineEvidence.
    """

    pending_track_id: int | None = None
    pending_count: int = 0
    # (track_id, votes) of the latest lookup's best candidate, None after a miss
    latest: tuple[int, int] | None = None

    def reset(self) -> None:
        """Forget everything (after an identification)."""
        self.pending_track_id = None
        self.pending_count = 0
        self.latest = None

    def record_miss(self) -> None:
        """Register a lookup without any candidate: it breaks a consecutive run."""
        self.pending_track_id = None
        self.pending_count = 0
        self.latest = None

    def consider(self, candidate: QueryMatch) -> Decision:
        """Judge one candidate."""
        self.latest = (candidate.track_id, candidate.best_votes)
        if (
            candidate.best_votes >= rules.STRONG_VOTES
            and candidate.ratio >= rules.STRONG_RATIO
            and (candidate.moments is None or candidate.moments >= rules.STRONG_MIN_MOMENTS)
        ):
            self.reset()
            return Decision.ACCEPT_STRONG
        if candidate.best_votes >= rules.CONFIRM_VOTES and candidate.ratio >= rules.CONFIRM_RATIO:
            if self.pending_track_id == candidate.track_id:
                self.pending_count += 1
            else:
                self.pending_track_id = candidate.track_id
                self.pending_count = 1
            if self.pending_count >= rules.CONFIRMATIONS_REQUIRED:
                self.reset()
                return Decision.ACCEPT_CONFIRMED
            return Decision.PENDING
        self.pending_track_id = None
        self.pending_count = 0
        return Decision.REJECT


class SongPart(Part):
    """
    Song part: identifying the passage's song (see the module docstring).

    Rule switches: postpone-service, title-check, title-unanswered, expected-needs-two,
    expected-stays-shown.
    """

    def __init__(
        self,
        engine: RecognitionEngine,
        *,
        fingerprint: Callable[[bytes, int], Awaitable[Fingerprints]],
        postpone_audd: bool,
        fast_start_seconds: float,
        lookup_phases: int,
    ) -> None:
        """Belong to engine; hold this part's own state."""
        super().__init__(engine)
        self.fingerprint = fingerprint
        self.postpone_audd = postpone_audd
        self.fast_start_seconds = fast_start_seconds
        self.lookup_phases = max(1, lookup_phases)

    async def recognize(  # noqa: C901 - one recognition step, guarded after each await
        self, passage: Passage, pcm: bytes, window_end: float
    ) -> None:
        """Look the window up locally and judge it; ask the service when the local lookup misses."""
        try:
            query = await self.fingerprint(pcm, self.divisor(window_end))
            if not self.is_current(passage):
                return
            full = len(pcm) >= self.engine.window_bytes  # an early lookup has less audio
            window_start = window_end - len(pcm) / self.engine.fmt.bytes_per_second
            kept = rules.MAX_PREDICTED_WINDOWS if passage.prediction else rules.MAX_EARLY_WINDOWS
            self.record.keep_verify_sample(passage, pcm, window_end, full=full)
            if full and len(passage.early_windows) < kept:
                await self.memory.keep_window(passage, window_end, query, pcm)
            local = await self.run_blocking(self.db.lookup, query, passage.id)
            if not self.is_current(passage):
                return
            dense = self.divisor(window_end) < DENSITY_DIVISOR
            await self.run_blocking(
                evidence_add,
                passage.evidence,
                query,
                local.rows,
                window_start,
                True,  # noqa: FBT003 - a new lookup
                dense,
            )
            if not self.is_current(passage):
                return
            local = await self._other_phases(passage, pcm, window_end, local)
            if local is None:
                return
            if await self._judge_local(passage, local):
                await self.memory.store_early_windows(passage)
                return
            if not full:
                return  # AudD and the placeholder wait for the first full window
            if passage.prediction is not None:
                await self.record.check_prediction(passage, pcm, query, window_end)
            elif not await self.postpones_service(passage):
                await self.recognize_with_audd(passage, pcm, query, window_end)
            if self.is_current(passage) and not passage.identified:
                self._clear_stale_track(passage)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("Recognition failed (passage %s)", passage.short_id)

    async def _other_phases(
        self, passage: Passage, pcm: bytes, window_end: float, local: LocalLookup
    ) -> LocalLookup | None:
        """
        Look up the same window at other sub-frame offsets; return the strongest result.

        Panako hashes depend on where the audio falls on the 2048-sample frame grid: half a
        frame of offset keeps ~1 % of the hashes of identical audio. Two plays of a record land
        at random offsets, so a lookup is repeated with the window shifted by k/phases of a frame
        (k = 1..phases-1). All phases count as one lookup for the evidence; references are learned
        from phase 0 only. Returns None if the passage changed meanwhile.
        """
        frame_bytes = self.engine.fmt.channels * self.engine.fmt.sample_width
        hop_frames = self.engine.frame_seconds * self.engine.fmt.sample_rate
        best = local
        for k in range(1, self.lookup_phases):
            skip = round(hop_frames * k / self.lookup_phases)
            query = await self.fingerprint(pcm[skip * frame_bytes :], self.divisor(window_end))
            if not self.is_current(passage):
                return None
            found = await self.run_blocking(self.db.lookup, query, passage.id)
            if not self.is_current(passage):
                return None
            start = (
                window_end
                - len(pcm) / self.engine.fmt.bytes_per_second
                + skip / self.engine.fmt.sample_rate
            )
            dense = self.divisor(window_end) < DENSITY_DIVISOR
            await self.run_blocking(
                evidence_add,
                passage.evidence,
                query,
                found.rows,
                start,
                False,  # noqa: FBT003 - another phase of the same lookup
                dense,
            )
            if not self.is_current(passage):
                return None
            if found.best is not None and (
                best.best is None or found.best.best_votes > best.best.best_votes
            ):
                best = found
        return best

    async def recognize_with_audd(
        self, passage: Passage, pcm: bytes, query: Fingerprints, window_end: float
    ) -> None:
        """Ask AudD (if allowed); on a hit identify the passage and learn its windows."""
        hit = await self._service_answer(passage, pcm, window_end)
        if hit is None:
            return
        track_id = await self.run_blocking(self.db.upsert_track, hit)
        # show what is stored: a known track keeps its first metadata (see upsert_track)
        metadata = await self.run_blocking(self.db.track_metadata, track_id) or hit
        if not self.is_current(passage):
            return
        answered_by = str(hit.get("service") or self.service.service_name)
        self.logger.info(
            "%s HIT: %s (passage %s, attempt %d)",
            answered_by,
            describe(metadata),
            passage.short_id,
            passage.audd_attempts,
        )
        # Timing comes from this hit: the timecode is where this sample ended in the song.
        duration = song_length(metadata, hit)
        timecode = hit_timecode(hit)
        song_start_at, exact = self.timeline.audd_song_start(
            passage, track_id, metadata, window_end, timecode, duration=duration
        )
        if exact and timecode is not None:
            metadata = await self.timeline.ran_past_length(
                passage, track_id, metadata, timecode, hit
            )
            if not self.is_current(passage):
                return
        self.identify(
            passage,
            track_id,
            metadata,
            via=answered_by,
            song_start_at=song_start_at,
            song_start_exact=exact,
            duration=duration,
        )
        await self.memory.settle(passage)
        # Learn every lookup window of this passage, including the one AudD identified.
        if not passage.early_windows or passage.early_windows[-1][0] != window_end:
            await self.memory.keep_window(passage, window_end, query, pcm)
        await self.memory.store_early_windows(passage)

    async def _service_answer(
        self, passage: Passage, pcm: bytes, window_end: float
    ) -> dict[str, Any] | None:
        """Return the service's answer for an unknown passage, or None (none, or not taken)."""
        hit = await self.service.try_audd(passage, pcm, window_end)
        if passage.identified:
            if hit is not None:
                self.logger.info(
                    "%s answered %s after the passage was recognized locally: kept the local "
                    "recognition (passage %s)",
                    self.service.service_name,
                    describe(hit),
                    passage.short_id,
                )
            return None
        if hit is None and self.speed.sweep_due(passage):
            hit = await self.speed.speed_sweep(passage, pcm, window_end)
        elif hit is not None and passage.audd_hit_speed_percent is not None:
            await self.speed.learn_speed(passage.audd_hit_speed_percent)
        if hit is None or not self.is_current(passage):
            return None
        if await self.holds_back(passage, hit) or not self.is_current(passage):
            return None  # one answer against what is expected: it stays shown
        return hit

    def expect_same_song(self, passage: Passage) -> None:
        """
        Expect the song before a quiet moment to go on in passage (opened after a gap).

        Only after at most REJOIN_MAX_SILENCE_SECONDS of silence and with at least
        EXPECT_SAME_SONG_MIN_LEFT_SECONDS of its length left (every quiet moment in the recordings
        had >= 35 s left; so had 6-7 % of the real ends, another edit's length: hence only one
        answer is held, two answers or local evidence decide). Not when the record predicts a
        track for the passage: the prediction is the expectation then.
        """
        heard = self.play.last_heard
        if (
            passage.prediction is not None
            or heard is None
            or heard.ends_at is None
            or passage.opened_at - self.segment.last_close_at > rules.REJOIN_MAX_SILENCE_SECONDS
            or heard.ends_at - passage.opened_at < rules.EXPECT_SAME_SONG_MIN_LEFT_SECONDS
        ):
            return
        passage.expected = heard
        self.logger.info(
            "Passage %s: expecting %s to go on after a quiet moment (%.0fs of it left)",
            passage.short_id,
            describe(heard.metadata),
            heard.ends_at - passage.opened_at,
        )

    def expects(self, passage: Passage) -> HeardPlay | None:
        """Return the song expected to go on in passage, until its expected end."""
        heard = passage.expected
        if heard is None or heard.ends_at is None or self.engine.stream_seconds >= heard.ends_at:
            return None
        return heard

    def contradicts_expected(self, passage: Passage, hit: dict[str, Any]) -> bool:
        """Return whether a service answer names another song than the one expected to go on."""
        heard = self.expects(passage)
        if heard is None or same_song(hit, heard.metadata):
            return False
        self.logger.info(
            "%s names %s while %s was expected to go on after a quiet moment: one answer does "
            "not replace it; asking again (passage %s)",
            self.service.service_name,
            describe(hit),
            describe(heard.metadata),
            passage.short_id,
        )
        return True

    def keeps_expected_shown(self, passage: Passage) -> bool:
        """Return whether the song before the quiet moment stays shown (it is still expected)."""
        heard = self.expects(passage)
        return heard is not None and self.play.shown_passage_id == heard.passage_id

    async def holds_back(self, passage: Passage, hit: dict[str, Any]) -> bool:
        """
        Return True when one service answer is not enough to name the passage: it contradicts.

        It contradicts the song expected to go on after a quiet moment (contradicts_expected), or
        the record's prediction (Record.contradicts: not on the side playing). A second answer
        naming the same song is taken. A wrong answer from one sample is not rare (2026-12-23: a
        bossa cover of Watermelon Sugar for Richard Kerr's Somewhere In The Night, a song no
        service knows; Careless Whisper, B4, while side A of Live In Paris played).
        """
        held = passage.contradiction
        if held is not None and same_song(hit, held):
            self.logger.info(
                "%s names %s a second time: taken (passage %s)",
                self.service.service_name,
                describe(hit),
                passage.short_id,
            )
            return False
        if not (
            self.contradicts_expected(passage, hit) or await self.record.contradicts(passage, hit)
        ):
            return False
        if self.is_current(passage):
            passage.contradiction = hit
        return True

    async def _judge_local(self, passage: Passage, local: LocalLookup) -> bool:
        """Apply the acceptance rules; return True if the passage got identified."""
        candidate, metadata = local.best, local.metadata
        decision = Decision.REJECT
        if candidate is None or metadata is None:
            passage.confirmer.record_miss()
            self.logger.debug("LOCAL MISS: no candidate (passage %s)", passage.short_id)
        else:
            decision = passage.confirmer.consider(candidate)
            coherence = await self.run_blocking(
                evidence_best, passage.evidence, candidate.track_id, 0, None
            )
            if (
                decision is Decision.ACCEPT_CONFIRMED
                and rules.CONFIRM_COHERENT_VOTES > 0  # 0 switches the rule off (experiments)
            ) and (
                coherence is None
                or coherence.votes < rules.CONFIRM_COHERENT_VOTES
                or coherence.lookups < rules.CONFIRMATIONS_REQUIRED
            ):
                # The windows agree on the track but not on the time shift: not yet one recording.
                decision = Decision.PENDING
                passage.confirmer.pending_track_id = candidate.track_id
                passage.confirmer.pending_count = rules.CONFIRMATIONS_REQUIRED - 1
            self.logger.info(
                "LOCAL %s: %s votes=%d moments=%s acc=%d ratio=%.3f shared=%d ref=%d offset=%+d "
                "ref_passage=%s at=%.0fs -> %s (passage %s)",
                "HIT" if decision.accepted else "CANDIDATE",
                describe(metadata),
                candidate.best_votes,
                "-" if candidate.moments is None else candidate.moments,
                coherence.votes if coherence else 0,
                candidate.ratio,
                candidate.shared_hashes,
                candidate.reference_id,
                candidate.best_offset,
                candidate.reference_passage_id[:8],
                passage.seconds,
                decision.value,
                passage.short_id,
            )
            if decision.accepted:
                start, exact = self.timeline.place_local_hit(passage, metadata, coherence)
                self.identify(
                    passage,
                    candidate.track_id,
                    metadata,
                    via="local",
                    song_start_at=start,
                    song_start_exact=exact,
                    duration=song_length(metadata),
                )
                await self.memory.settle(passage)
                return True
        return await self.judge_timeline(passage)

    async def judge_timeline(self, passage: Passage) -> bool:
        """Accept the strongest time-consistent cluster once it has enough evidence."""
        coherence = await self.run_blocking(
            evidence_best,
            passage.evidence,
            None,
            rules.COHERENT_ORDINARY_VOTES,
            rules.COHERENT_LARGE_VOTES,
        )
        if coherence is None or coherence.votes < coherent_votes_required(passage.evidence.lookups):
            return False
        if coherence.lookups < rules.COHERENT_LOOKUPS and not (
            coherence.votes >= rules.COHERENT_SINGLE_LOOKUP_VOTES
            and coherence.ordinary_votes >= rules.COHERENT_ORDINARY_VOTES
        ):
            return False
        metadata = await self.run_blocking(self.db.track_metadata, coherence.track_id)
        if metadata is None or not self.is_current(passage):
            return False
        passage.confirmer.reset()
        self.logger.info(
            "LOCAL HIT: %s votes=%d acc=%d ratio=1.000 lookups=%d shift=%+.2fs "
            "ref_passage=%s at=%.0fs -> %s (passage %s)",
            describe(metadata),
            coherence.latest_votes,
            coherence.votes,
            coherence.lookups,
            coherence.shift_seconds,
            coherence.reference_passage_id[:8],
            passage.seconds,
            Decision.ACCEPT_COHERENT.value,
            passage.short_id,
        )
        start, exact = self.timeline.place_local_hit(passage, metadata, coherence)
        self.identify(
            passage,
            coherence.track_id,
            metadata,
            via="local",
            song_start_at=start,
            song_start_exact=exact,
            duration=song_length(metadata),
        )
        await self.memory.settle(passage)
        return True

    def divisor(self, window_end: float) -> int:
        """Fingerprint density for a window: denser at the start of a passage when enabled."""
        if self.fast_start_seconds and window_end <= self.fast_start_seconds:
            return rules.FAST_START_DENSITY_DIVISOR
        return DENSITY_DIVISOR

    async def postpones_service(self, passage: Passage) -> bool:
        """Return True (and log) when AudD is due but a local candidate looks promising."""
        if not self.postpone_audd or self.service.audd is None:
            return False
        if passage.audd_postponed >= rules.MAX_AUDD_POSTPONES:
            return False
        latest = passage.confirmer.latest
        track_id = latest[0] if latest and latest[1] >= rules.POSTPONE_MIN_VOTES else None
        coherence = await self.run_blocking(evidence_best, passage.evidence, track_id, 0, None)
        if track_id is None:
            # or a cluster that would be accepted but for its ordinary votes (a genuine one mostly
            # gets them a lookup later: regression 2026-11-22, 5 of 170 local hits went to AudD)
            if (
                coherence is None
                or coherence.votes < coherent_votes_required(passage.evidence.lookups)
                or coherence.lookups < rules.COHERENT_LOOKUPS
            ):
                return False  # no promising candidate
            track_id = coherence.track_id
        if self.service.audd_wait_reason(passage) is not None:
            return False  # AudD isn't due anyway
        passage.audd_postponed += 1
        self.logger.info(
            "AudD postponed (%d/%d): local candidate track %d has %d votes so far (passage %s)",
            passage.audd_postponed,
            rules.MAX_AUDD_POSTPONES,
            track_id,
            coherence.votes if coherence else (latest[1] if latest else 0),
            passage.short_id,
        )
        return True

    def identify(  # noqa: PLR0913 - timing is optional and keyword-only
        self,
        passage: Passage,
        track_id: int,
        metadata: dict[str, Any],
        *,
        via: str,
        song_start_at: float | None = None,
        song_start_exact: bool = False,
        duration: TrackLength | None = None,
    ) -> None:
        """Mark the passage identified, report metadata and start learning."""
        self.logger.info(
            "Identified %s via %s after %.0fs (passage %s, AudD calls %d%s)",
            describe(metadata),
            via,
            passage.seconds,
            passage.short_id,
            passage.audd_attempts,
            f", calibration requests {passage.calibration_requests}"
            if passage.calibration_requests
            else "",
        )
        if self.timeline.pending_length is not None:
            pending_track, pending_seconds, _ = self.timeline.pending_length
            expected = song_length(metadata)
            if (
                pending_track == track_id
                and passage.after_gap
                and not (
                    expected is not None
                    and pending_seconds >= expected.seconds - rules.END_REACHED_SECONDS
                )
            ):
                self.logger.info(
                    "The gap before passage %s was not the end of %s (the same song came back "
                    "after %.0fs of it): no length observed",
                    passage.short_id,
                    describe(metadata),
                    pending_seconds,
                )
                self.timeline.drop_pending_length()
            else:
                self.timeline.commit_pending_length()
        predicted = self.record.prediction_contradicted(passage, via, metadata)
        passage.track_id = track_id
        passage.metadata = metadata
        previous = self.play.join_after_soft_boundary(passage, track_id)
        if (
            previous is not None
            and previous.song_start_at is not None
            and previous.song_start_exact
            and via == "local"
        ):
            # the same play went on. Its length is measured from the play's song start, not from
            # this part's own local position (a repeating chorus put Boney M. 34 s off, and its
            # length was then measured 37 s short). The timing keeps the local position: a live
            # medley goes on into the next song without a gap, and the end it predicts splits
            # them (Bee Gees live, 2026-11-25: How Deep Is Your Love into You Should Be Dancing).
            passage.play_song_start_at = previous.song_start_at - previous.closed_at
        passage.identified_locally = via == "local"
        self.play.note_how(passage, via, None)
        passage.confirmer.reset()
        self.memory.start_learning(passage)
        passage.identified_at = passage.seconds
        if via == "local" and duration is None:
            self.timeline.ask_length(passage, metadata)
        self.timeline.set_track_timing(passage, song_start_at, duration)
        self.timeline.set_start_exact(passage, song_start_exact and song_start_at is not None)
        self.timeline.plan_position_checks(passage, metadata, via)
        if self.play.show(passage, self.play.report(passage, metadata)):
            self.logger.info("Reported stream metadata: %s", describe(metadata))
            if self.record.collection is not None:
                self.in_background(self.record.attach_record(passage, predicted))

    def _clear_stale_track(self, passage: Passage) -> None:
        """Stop showing an earlier passage's track once this passage is clearly something else."""
        if self.play.shown_passage_id is None or self.play.shown_passage_id == passage.id:
            return
        if self.keeps_expected_shown(passage):
            return  # the song before the quiet moment is expected to go on
        self.play.withdraw_shown_track(f"passage {passage.short_id} is not identified yet")

    def title_check_due(self, passage: Passage) -> bool:
        """Return whether a doubted title is to be checked and the service may be asked."""
        return (
            passage.title_checks_left > 0
            and self.is_current(passage)
            and self.service.audd_wait_reason(passage) is None
        )

    async def check_title(  # noqa: PLR0911 - every outcome returns early
        self, passage: Passage, pcm: bytes, window_end: float
    ) -> None:
        """Ask AudD once more about a title that came with an implausible timecode."""
        if await self.service.wait_for_clean_sample(passage, pcm):
            return  # the check stays due for a cleaner window
        passage.title_checks_left -= 1
        old_id, old_metadata = passage.track_id, passage.metadata
        if old_id is None or old_metadata is None:
            return
        self.logger.info(
            "Checking the title %s with AudD once more (passage %s)",
            describe(old_metadata),
            passage.short_id,
        )
        hit = await self.service.try_audd(
            passage, pcm, window_end, speed=passage.audd_hit_speed_percent, holes_checked=True
        )
        if not self.is_current(passage) or passage.track_id != old_id:
            return
        if hit is None:
            self._title_check_unanswered(passage, old_metadata)
            return
        if same_song(hit, old_metadata):
            self.logger.info(
                "AudD confirms %s (passage %s)", describe(old_metadata), passage.short_id
            )
            agreed = self.timeline.agreeing_start(passage, hit, window_end)
            await self._end_title_doubt(passage)
            if agreed and self.is_current(passage) and passage.metadata is not None:
                self.play.reshow(passage, passage.metadata)
            return
        start = self.timeline.start_from_timecode(passage, window_end, hit_timecode(hit))
        if start is None or start < -rules.LOCAL_START_PRIOR_SECONDS:
            self.logger.info(
                "AudD now names it %s, but not at a plausible position either: keeping %s "
                "(passage %s)",
                describe(hit),
                describe(old_metadata),
                passage.short_id,
            )
            await self._end_title_doubt(passage)
            return
        if (named := await self.adopt_named_song(passage, old_id, hit)) is None:
            return
        new_id, metadata = named
        moved = await self.run_blocking(self.db.reassign_passage, old_id, passage.id, new_id)
        self.logger.info(
            "AudD names it %s with a plausible position (song started at %.0fs): not %s; "
            "moved %d learned windows (passage %s)",
            describe(metadata),
            start,
            describe(old_metadata),
            moved,
            passage.short_id,
        )
        self.timeline.forget_end(passage)
        self.memory.settle_again(passage)
        self.memory.learn_on(passage)
        self.identify(
            passage,
            new_id,
            metadata,
            via=f"{self.service.service_name} (title checked)",
            song_start_at=start,
            song_start_exact=True,
            duration=song_length(metadata, hit),
        )
        await self.memory.settle(passage)
        await self._end_title_doubt(passage)

    async def adopt_named_song(
        self, passage: Passage, old_id: int, hit: dict[str, Any]
    ) -> tuple[int, dict[str, Any]] | None:
        """
        Store the song a check named instead of old_id; return (track id, stored metadata).

        None when the passage moved on meanwhile, or the name is the same track after all.
        """
        new_id = await self.run_blocking(self.db.upsert_track, hit)
        metadata = await self.run_blocking(self.db.track_metadata, new_id) or hit
        if not self.is_current(passage) or passage.track_id != old_id or new_id == old_id:
            return None
        return new_id, metadata

    @staticmethod
    def refresh_metadata(passage: Passage, metadata: dict[str, Any]) -> None:
        """Use the stored metadata of the passage's track (a check filled in a field)."""
        passage.metadata = metadata

    @staticmethod
    def doubt_title(passage: Passage) -> None:
        """Doubt the passage's name: check it with the service, learn nothing early meanwhile."""
        passage.title_checks_left = rules.MAX_TITLE_CHECKS_PER_PASSAGE
        passage.title_doubted = True

    @staticmethod
    def title_not_doubted(passage: Passage) -> None:
        """Take the doubt away without a title check (another check confirmed the name)."""
        passage.title_checks_left = 0
        passage.title_doubted = False

    def _title_check_unanswered(self, passage: Passage, metadata: dict[str, Any]) -> None:
        """No answer is no confirmation: keep the doubt and ask again later (a few times)."""
        passage.title_checks_unanswered += 1
        if passage.title_checks_unanswered < rules.MAX_UNANSWERED_TITLE_CHECKS:
            passage.title_checks_left = 1
        self.logger.info(
            "No answer about the title %s (%d/%d): still in doubt, not learned yet (passage %s)",
            describe(metadata),
            passage.title_checks_unanswered,
            rules.MAX_UNANSWERED_TITLE_CHECKS,
            passage.short_id,
        )

    async def _end_title_doubt(self, passage: Passage) -> None:
        """Learn the windows kept while the title was in doubt (the check answered)."""
        if not passage.title_doubted or not self.is_current(passage):
            return
        passage.title_doubted = False
        await self.memory.store_early_windows(passage)
