"""
Song: which song it is, and how sure the engine is.

Ladder (recognize, every lookup of an unidentified passage):
1. local match: a strong window, a credible one twice (MatchConfirmer), or a time-consistent
   cluster across lookups (TimelineEvidence, judge_timeline). A credible-twice match that
   contradicts the record's prediction (Record.contradicts) waits for the service instead, when
   the service checks predictions.
2. a predicted track confirmed by the service (the Record part asks, check_prediction).
3. the service (recognize_with_audd via Service.try_audd), postponed one lookup while a local
   candidate is close (postpones_service). An answer that contradicts the record's prediction
   (not on the side playing, Record.contradicts) is held until a second answer names the same
   song (holds_back).
identify then makes it the passage's song: timing from the Timeline part, the report from the
Play part, the record from the Record part.

Doubt: a name that came with an implausible position is checked once more (check_title); so is,
with a free service, a service's name the record does not back (ask_second_opinion: the record
playing decides what another answer means: its same track agrees, two answers for another of its
tracks rename, any other song only keeps the doubt). No answer keeps the doubt and asks again a few times
(_title_check_unanswered); until it is settled the early windows are not learned
(_end_title_doubt).

Names are compared only with names.same_song ("the same song?") and names.same_recording
("the same recording?").
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from ..collection import similar_title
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

    Rule switches: postpone-service, title-check, title-unanswered.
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
        # with a prediction the record backs the answer: the predicted track, or a track of the side
        # playing (a skipped one); one on no side was held for a second answer (holds_back)
        backed = passage.prediction is not None
        self.identify(
            passage,
            track_id,
            metadata,
            via=answered_by,
            song_start_at=song_start_at,
            song_start_exact=exact,
            duration=duration,
        )
        if not backed:
            self.ask_second_opinion(passage, metadata)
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
            return None  # one answer against the record: asked again
        hit = await self.record.spanned_prediction(passage, hit, window_end)
        return hit if self.is_current(passage) else None

    async def holds_back(self, passage: Passage, hit: dict[str, Any]) -> bool:
        """
        Return True when one service answer is not enough to name the passage: it contradicts.

        It contradicts the record's prediction (Record.contradicts: not on the side playing).
        A second answer naming the same song is taken. A wrong answer from one sample is not rare (2026-12-23: a
        bossa cover of Watermelon Sugar for Richard Kerr's Somewhere In The Night, a song no
        service knows; Careless Whisper, B4, while side A of Live In Paris played).

        Without a prediction, an answer whose timecode lies past the song's length on the user's
        records, and past the service's own length, cannot be that song: not taken, asked again (2026-12-25, Live In
        Paris A1 Everything She Wants: Careless Whisper at 450 s of it, 427 s on the record, at the
        first song of a session). A second answer is taken only with a possible timecode too. An
        answer the prediction backs is taken whatever its timecode (an extended mix's position).
        """
        held = passage.contradiction
        if (
            held is not None
            and same_song(hit, held)
            and not await self._past_record_length(passage, hit)
        ):
            self.logger.info(
                "%s names %s a second time: taken (passage %s)",
                self.service.service_name,
                describe(hit),
                passage.short_id,
            )
            return False
        if await self._tail_of_previous(passage, hit):
            return True  # not even a second such answer is taken: asked again
        if await self.record.contradicts(passage, hit):
            if self.is_current(passage):
                passage.contradiction = hit
            return True
        if await self._unheard_locally(passage, hit):
            return True  # another track of the side playing, which the stored plays never heard
        return passage.prediction is None and await self._past_record_length(passage, hit)

    async def _tail_of_previous(self, passage: Passage, hit: dict[str, Any]) -> bool:
        """
        Return True (and say so) when a prediction check heard the previous song's last seconds.

        After a soft boundary the first sample can still hold the song before it: an answer
        naming that song at a timecode within PREVIOUS_TAIL_SECONDS of its length on the user's
        records (Discogs is the truth; a longer edit of the service does not count) ends there,
        so it is not what this passage plays. The prediction stays; the service is asked again.
        """
        follows, timecode = passage.follows, hit_timecode(hit)
        if passage.prediction is None or follows is None or timecode is None:
            return False
        previous = await self.run_blocking(self.db.track_metadata, follows.track_id)
        if previous is None or not same_song(hit, previous):
            return False
        length = await self.record.length_on_records(hit)
        if length is None or not self.is_current(passage):
            return False
        position = timecode * self.speed.passage_factor(passage)
        if position < length - rules.PREVIOUS_TAIL_SECONDS:
            return False
        self.logger.info(
            "%s names %s at %.0fs of its %.0fs on your records: the previous song's last "
            "seconds; keeping the predicted %s %s, asking again (passage %s)",
            self.service.service_name,
            describe(hit),
            position,
            length,
            passage.prediction.position,
            passage.prediction.title,
            passage.short_id,
        )
        return True

    async def _unheard_locally(self, passage: Passage, hit: dict[str, Any]) -> bool:
        """
        Return True (and say so) when the stored plays say a service answer against a prediction is wrong.

        Only for what Record.contradicts lets through: another track of the side playing (an answer
        off the side already waits for a second one; the predicted track itself, under any
        spelling, is never doubted). The answer names a known song whose learned plays hold its
        start, yet this passage's lookups from its start (after a gap) found it no more than
        UNHEARD_MAX_VOTES times: a replay of a learned song is heard within a few seconds. So it is
        not taken (a service's mislabelled entry: Bee Gees D5 2026-12-26, Shazam named D3 three
        times); the prediction stays and the service is asked again. Measured 2026-12-29: an
        answer off the side from another recording of the song (a long album version) has 0-1
        votes too, which is why those are left to Record.contradicts.
        """
        predicted = passage.prediction
        if (
            predicted is None
            or not passage.after_gap
            or passage.evidence.lookups < rules.UNHEARD_MIN_LOOKUPS
            or similar_title(str(hit.get("title") or ""), predicted.title)
        ):
            return False
        known = await self.run_blocking(
            self.db.plays_from_start, hit, float(rules.UNHEARD_START_SECONDS)
        )
        if known is None or known[1] == 0 or not self.is_current(passage):
            return False
        track_id, plays = known
        best = await self.run_blocking(evidence_best, passage.evidence, track_id, 0, None)
        votes = best.votes if best is not None else 0
        if votes > rules.UNHEARD_MAX_VOTES or not self.is_current(passage):
            return False
        self.logger.info(
            "LOCAL EVIDENCE: %s names %s, but %d lookups of this passage found it %d times "
            "(%d learned plays hold its start): keeping the predicted %s %s, asking again "
            "(passage %s)",
            self.service.service_name,
            describe(hit),
            passage.evidence.lookups,
            votes,
            plays,
            predicted.position,
            predicted.title,
            passage.short_id,
        )
        return True

    async def _past_record_length(self, passage: Passage, hit: dict[str, Any]) -> bool:
        """Return True (and say so) when an answer's timecode lies past its length on the records."""
        length = await self.record.length_on_records(hit)
        if length is None or not self.is_current(passage):
            return False
        position = self.timeline.past_record_length(
            passage, hit_timecode(hit), length, hit.get("duration_seconds")
        )
        if position is None:
            return False
        self.logger.info(
            "%s names %s at %.0fs of the song, past its length on your records (%.0fs): not "
            "taken, asking again (passage %s)",
            self.service.service_name,
            describe(hit),
            position,
            length,
            passage.short_id,
        )
        return True

    async def _against_record(self, passage: Passage, metadata: dict[str, Any]) -> bool:
        """
        Return True when a credible-twice local match contradicts the record's prediction.

        Two weak windows against the record playing: the service, which checks the prediction
        anyway, decides (2026-12-25: Olivia Dean's Loud, predicted, named Jim Croce live on
        2026-11-24, 3 then 5 votes). The match counts as a first answer: a service answer naming
        the same song is taken (holds_back). Without prediction checks nothing would decide.
        """
        if not self.record.check_predictions or not await self.record.contradicts(
            passage, metadata, by="A local match"
        ):
            return False
        if self.is_current(passage):
            passage.contradiction = metadata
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
            if decision is Decision.ACCEPT_CONFIRMED and (
                (
                    rules.CONFIRM_COHERENT_VOTES > 0  # 0 switches the rule off (experiments)
                    and (
                        coherence is None
                        or coherence.votes < rules.CONFIRM_COHERENT_VOTES
                        or coherence.lookups < rules.CONFIRMATIONS_REQUIRED
                    )
                )
                # The windows agree on the track but not on the time shift: not yet one recording.
                or await self._against_record(passage, metadata)
            ):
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
        if passage.second_opinion:
            await self._second_opinion_against(passage, hit, old_metadata, window_end)
            return
        start = self._plausible_start(passage, hit, window_end)
        if start is None:
            self.logger.info(
                "AudD now names it %s, but not at a plausible position either: keeping %s "
                "(passage %s)",
                describe(hit),
                describe(old_metadata),
                passage.short_id,
            )
            await self._end_title_doubt(passage)
            return
        await self._rename(passage, old_id, old_metadata, hit, start)

    def _plausible_start(
        self, passage: Passage, hit: dict[str, Any], window_end: float
    ) -> float | None:
        """Return the song start an answer's timecode gives, or None when it is implausible."""
        start = self.timeline.start_from_timecode(passage, window_end, hit_timecode(hit))
        if start is None or start < -rules.LOCAL_START_PRIOR_SECONDS:
            return None
        return start

    async def _rename(
        self,
        passage: Passage,
        old_id: int,
        old_metadata: dict[str, Any],
        hit: dict[str, Any],
        start: float,
    ) -> None:
        """Make a check's answer the passage's song: its learned windows move along."""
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

    def ask_second_opinion(self, passage: Passage, metadata: dict[str, Any]) -> None:
        """
        Doubt a service's name that no record prediction backs: one more answer a little later.

        A free service only (Shazam: requests are not counted; AudD's are paid). Measured on the
        case library (2026-12-24, docs/measurements/2026-12-24-second-check): a second answer ~45 s
        later caught Careless Whisper for I'm Your Man and Freemasons for For Emily, but also said
        Dice for Percy Sledge twice in a row: so it only doubts (nothing learned until an answer
        agrees), it never renames. A part of a play named before, or a name already in doubt, has
        its own checks.
        """
        if (
            not self.record.check_predictions
            or passage.continues is not None
            or passage.title_doubted
            or not self.is_current(passage)
        ):
            return
        self.doubt_title(passage)
        passage.second_opinion = True
        self.logger.info(
            "Asking %s once more about %s a little later: the record does not back it; not "
            "learned until then (passage %s)",
            self.service.service_name,
            describe(metadata),
            passage.short_id,
        )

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

    async def _second_opinion_against(
        self, passage: Passage, hit: dict[str, Any], metadata: dict[str, Any], window_end: float
    ) -> None:
        """
        Another name in the second opinion: the record playing decides what it means.

        The same track of the record playing under another name (a cover act, a karaoke edition of
        a compilation track) agrees. Otherwise ask once more; a second answer for the same track of
        the record playing replaces the name with it, any other keeps the doubt for the play.
        """
        named = await self.record.on_playing_record(hit)
        if not self.is_current(passage) or passage.metadata is not metadata:
            return
        if named is not None and any(
            (track.release_id, track.track_index) == (named.release_id, named.track_index)
            for track in passage.record_tracks
        ):
            self.logger.info(
                "AudD names it %s: %s %s on %s, as %s is: agreed (passage %s)",
                describe(hit),
                named.position,
                named.title,
                named.release_title,
                describe(metadata),
                passage.short_id,
            )
            await self._end_title_doubt(passage)
            return
        passage.second_opinion_against += 1
        first = passage.second_opinion_other
        if passage.second_opinion_against < rules.SECOND_OPINION_ANSWERS_AGAINST:
            passage.second_opinion_other = hit
            passage.title_checks_left = 1
            self.logger.info(
                "AudD names it %s, not %s: asking once more, not learned meanwhile (passage %s)",
                describe(hit),
                describe(metadata),
                passage.short_id,
            )
            return
        if (
            named is not None
            and first is not None
            and same_song(first, hit)
            and passage.track_id is not None
            and (start := self._plausible_start(passage, hit, window_end)) is not None
        ):
            self.logger.info(
                "AudD names it %s again, %s %s on %s playing: not %s (passage %s)",
                describe(hit),
                named.position,
                named.title,
                named.release_title,
                describe(metadata),
                passage.short_id,
            )
            await self._rename(passage, passage.track_id, metadata, hit, start)
            return
        self.logger.info(
            "AudD names it %s, not %s, again: %s stays shown but is not learned (passage %s)",
            describe(hit),
            describe(metadata),
            describe(metadata),
            passage.short_id,
        )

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
