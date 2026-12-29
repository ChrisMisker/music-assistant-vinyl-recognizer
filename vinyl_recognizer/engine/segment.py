"""
Segment: where a piece of music starts and ends.

A passage is one continuous piece of music; this part opens and closes passages. Every other
part works inside the open passage (engine.passage) and never across two of them.

Start (feed -> gap_event):
1. audio resumes after a confirmed gap (GapDetector, thresholds from the learned noise floor)
   -> resume opens a new passage (the record part may hand it a prediction).
2. digital zeros shorter than DROPOUT_MAX_SECONDS (RECONNECT_MAX_SECONDS while identified) are
   a dropout, not a gap: the passage and its clock go on.

End at a gap: close_passage settles the passage (record context, play history, held length,
start confirmed by the gap) and forgets its audio.

End without a gap (at_track_end, the expected end comes from the Timeline part):
1. a check hears the next song: check_end (a needle drop's distrusted timecode was right),
   _check_length_end (a song identified past its catalogue length, or with no length at all:
   two answers naming the same next song), check_end_locally (local evidence of the next song) -> the play ends where the
   next song started (_open_next_song).
2. the expected end is reached -> soft boundary (_end_at_track_end), unless a length check is
   due first (_length_check_first).
3. a predicted track runs past its length on the record -> the prediction is dropped and the
   passage is recognized as unknown.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from ..collection import similar_title
from ..fingerprints import DENSITY_DIVISOR, Fingerprints
from ..recognition import hit_timecode
from . import rules
from .base import Part
from .evidence import (
    Coherence,
    TimelineEvidence,
    evidence_add,
    evidence_best,
    evidence_release,
    other_tracks,
)
from .names import describe, same_song
from .passage import Passage
from .play import ClosedPlay
from .timeline import TrackLength, local_song_start, song_length

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractContextManager

    from ..database import LocalLookup
    from ..noise_floor import NoiseFloor
    from .core import RecognitionEngine


@dataclass(frozen=True)
class GapSettings:
    """Silence detection thresholds (validated on the real Sendspin turntable setup)."""

    silence_dbfs: float = -45.0
    resume_dbfs: float = -35.0
    min_gap_seconds: float = 2.0


class GapEvent(Enum):
    """Transition reported by GapDetector."""

    GAP = "gap"
    RESUME = "resume"


class GapDetector:
    """Hysteresis silence detector over chunk levels."""

    def __init__(self, settings: GapSettings, noise_floor: NoiseFloor | None = None) -> None:
        """Start outside a gap; with noise_floor its thresholds replace the fixed ones."""
        self.settings = settings
        self.noise_floor = noise_floor
        self.in_gap = False
        self.silence_seconds = 0.0
        # in a gap: how long the level has been above silence (but below resume) without
        # dropping back: a quiet intro of the next song (2026-12-10, Percy Sledge Sudden Stop: the
        # passage opened 25 s into the song). Kept after a resume until the next gap.
        self.intro_seconds = 0.0

    @property
    def silence_dbfs(self) -> float:
        """Return the level at or below which audio counts towards a gap."""
        if self.noise_floor is not None:
            return self.noise_floor.silence_dbfs
        return self.settings.silence_dbfs

    @property
    def resume_dbfs(self) -> float:
        """Return the level at or above which audio ends a gap."""
        if self.noise_floor is not None:
            return self.noise_floor.resume_dbfs
        return self.settings.resume_dbfs

    def update(
        self, level_dbfs: float, chunk_seconds: float, parts: Sequence[float] = ()
    ) -> GapEvent | None:
        """
        Feed one chunk level; return a transition if one happened.

        parts: the levels of equal parts of the chunk (GAP_PARTS_PER_CHUNK). Outside a gap the
        silence is counted in parts, across chunk boundaries (a 2.25 s silence is a gap); audio
        resumes only with a whole chunk at the resume level.
        """
        if parts and not self.in_gap and level_dbfs > self.silence_dbfs:
            return self._update_parts(parts, chunk_seconds / len(parts))
        if level_dbfs <= self.silence_dbfs:
            self.silence_seconds += chunk_seconds
            self.intro_seconds = 0.0
            if not self.in_gap and self.silence_seconds >= self.settings.min_gap_seconds:
                self.in_gap = True
                return GapEvent.GAP
            return None
        if self.in_gap and level_dbfs < self.resume_dbfs:
            self.intro_seconds += chunk_seconds
        if level_dbfs >= self.resume_dbfs:
            self.silence_seconds = 0.0
            if self.in_gap:
                self.in_gap = False
                return GapEvent.RESUME
        elif not self.in_gap:
            # In-between level while playing: a quiet moment, not silence.
            self.silence_seconds = 0.0
        return None

    def _update_parts(self, parts: Sequence[float], part_seconds: float) -> GapEvent | None:
        """Count the silence in a chunk that is not silent as a whole: its quiet parts in a row."""
        for level in parts:
            if level <= rules.DROPOUT_DBFS:
                continue  # digital zeros: a dropout pauses the count (gap_event)
            if level > self.silence_dbfs:
                self.silence_seconds = 0.0
                continue
            self.silence_seconds += part_seconds
            self.intro_seconds = 0.0
            if self.silence_seconds >= self.settings.min_gap_seconds:
                self.in_gap = True
                return GapEvent.GAP
        return None


class SegmentPart(Part):
    """
    Segment part: opening and closing passages (see the module docstring).

    Rule switches: soft-boundary, length-check, end-check, local-end-check.
    """

    def __init__(
        self,
        engine: RecognitionEngine,
        *,
        gap_settings: GapSettings,
        noise_floor: NoiseFloor | None,
        first_attempt_seconds: float,
        timed: Callable[[str], AbstractContextManager[None]] | None,
    ) -> None:
        """Belong to engine; hold this part's own state."""
        super().__init__(engine)
        self.gap = GapDetector(gap_settings, noise_floor)
        # passage seconds of the first sample (its window ends there; at least one full window)
        self.first_attempt_seconds = max(float(rules.SAMPLE_SECONDS), first_attempt_seconds)
        self.soft_boundaries = 0
        self.last_close_at = 0.0  # stream seconds when the last passage closed
        # the last closed passage opened a side and was too short to be looked up (a crackle or
        # a bump as the needle goes down): the next passage opens the side instead
        self.side_still_opening = False
        self.dropout_seconds = 0.0  # digital zeros so far (a dropout, until it is long enough)
        self.timed = timed

    def start_stream(self, silent_for: float | None) -> None:
        """
        Open the stream's first passage; the stream starts inside it.

        silent_for: how long ago the source's previous session ended (and was silent before
        that), if it handed over. Within REJOIN_MAX_SILENCE_SECONDS the passage opens as after a
        quiet moment (a player switch mid-song); otherwise it opens a side, as any stream start.
        """
        if silent_for is None or silent_for > rules.REJOIN_MAX_SILENCE_SECONDS:
            self.open_passage("stream started").opens_side = True
            return
        self.last_close_at = self.engine.stream_seconds - silent_for
        self.resume(reason=f"stream started {silent_for:.0f}s after the source's previous session")

    def resume(self, level: float = 0.0, *, reason: str | None = None) -> None:
        """Open a passage after a real gap: the record's predicted track, or the same song going on."""
        resumed = self.open_passage(reason or f"audio resumed at {level:.1f} dBFS")
        resumed.after_gap = True
        resumed.opens_side = self.side_still_opening or (
            resumed.opened_at - self.last_close_at
            >= rules.RECORD_SIDE_END_SILENCE_SECONDS + self.gap.settings.min_gap_seconds
        )
        resumed.intro_seconds = self.gap.intro_seconds
        if resumed.intro_seconds:
            self.logger.info(
                "Passage %s: %.0fs of quiet audio before it (a quiet intro?)",
                resumed.short_id,
                resumed.intro_seconds,
            )
        self.record.apply_waiting_prediction(resumed)

    def end_stream(self) -> float:
        """Note the stream's end; return how long it was silent before (0 inside a passage)."""
        if self.engine.passage is not None:
            self.last_close_at = self.engine.stream_seconds
        return self.engine.stream_seconds - self.last_close_at

    def gap_event(
        self, level: float, chunk_seconds: float, parts: Sequence[float] = ()
    ) -> GapEvent | None:
        """Update the gap detector, treating a short run of digital zeros as a dropout."""
        if level <= rules.DROPOUT_DBFS and not self.gap.in_gap:
            self.dropout_seconds += chunk_seconds
            identified = self.engine.passage is not None and self.engine.passage.identified
            if self.dropout_seconds < (
                rules.RECONNECT_MAX_SECONDS if identified else rules.DROPOUT_MAX_SECONDS
            ):
                return None  # keep the passage (and its clock) running through the dropout
            # the source stopped sending audio: a real gap, counted from the first zero
            event = self.gap.update(level, self.dropout_seconds)
            self.dropout_seconds = 0.0
            return event
        if self.dropout_seconds:
            self.logger.info(
                "Stream dropout: %.1fs of digital silence ignored; passage %s continues",
                self.dropout_seconds,
                self.engine.passage.short_id if self.engine.passage else "-",
            )
            self.dropout_seconds = 0.0
        return self.gap.update(level, chunk_seconds, parts)

    def open_passage(self, reason: str) -> Passage:
        """Open a new passage at the current stream time and make it the engine's open passage."""
        passage = Passage(
            window_bytes=self.engine.window_bytes,
            evidence=TimelineEvidence(self.engine.frame_seconds, self.timed),
            opened_at=self.engine.stream_seconds,
            next_local_at=min(rules.EARLY_LOOKUP_FIRST_SECONDS, float(rules.SAMPLE_SECONDS)),
            next_audd_at=self.first_attempt_seconds,
            record_epoch=self.record.record_epoch,
            started_wall=self.engine.clock(),
        )
        self.engine.passage = passage
        self.logger.info(
            "Passage %s started (%s); first lookup after %gs of fresh audio",
            passage.short_id,
            reason,
            passage.next_local_at,
        )
        return passage

    def _release(self, passage: Passage) -> None:
        """Free a closed passage's heavy state in a worker thread, not on the event loop."""
        evidence = passage.evidence
        passage.evidence = TimelineEvidence(self.engine.frame_seconds, self.timed)
        windows, _ = self.memory.take_early_windows(passage)
        self.in_background(self._free(evidence, windows))
        if passage.end_evidence is not None:
            end_evidence, passage.end_evidence = passage.end_evidence, None
            self.in_background(self._free(end_evidence, []))

    async def _free(
        self, evidence: TimelineEvidence, windows: list[tuple[float, Fingerprints]]
    ) -> None:
        await self.run_blocking(evidence_release, evidence, windows)

    def close_passage(self, level: float, chunk_seconds: float = 0.0) -> None:
        """Close the open passage at a confirmed gap: settle what it heard, then forget it."""
        passage = self.engine.passage
        self.engine.passage = None  # in-flight tasks for it now discard their results
        if passage is None:
            return
        self.record.close_at_gap(passage, level, chunk_seconds)
        self.play.log_play(passage)
        self._release(passage)
        self.record.merge_into_record_name(passage)
        self.timeline.commit_pending_length()
        self.last_close_at = self.engine.stream_seconds
        # 2026-11-19, Live In Paris: two 1 s bumps and 17 s of silence came before side A's music
        self.side_still_opening = (
            passage.opens_side and not passage.identified and passage.seconds < rules.SAMPLE_SECONDS
        )
        start_from_gap = self.timeline.confirm_start_by_gap(passage, level, chunk_seconds)
        self.play.note_closed(passage, at_gap=True)
        self.logger.info(
            "Track boundary: %.1f dBFS for %.1fs; passage %s closed after %.0fs (%s)",
            level,
            self.gap.silence_seconds,
            passage.short_id,
            passage.seconds,
            describe(passage.metadata)
            if passage.identified
            else f"predicted {passage.prediction.position} {passage.prediction.title}"
            if passage.prediction is not None
            else "unidentified",
        )
        play_start = (
            passage.play_song_start_at
            if passage.play_song_start_at is not None
            else passage.song_start_at
            if passage.song_start_exact
            else None
        )
        if (
            passage.track_id is not None
            and play_start is not None
            and level > rules.DROPOUT_DBFS
            and not start_from_gap
        ):
            # the chunk that confirmed the gap is not part of the passage
            song_end = passage.seconds - (self.gap.silence_seconds - chunk_seconds)
            self.timeline.hold_length(
                passage.track_id, song_end - play_start, self.gap.silence_dbfs
            )
        elif (tail_of := self._soft_boundary_tail(passage, level)) is not None:
            # the previous track went on past its expected end and stopped here
            previous = tail_of
            assert previous.song_start_at is not None  # checked by _soft_boundary_tail
            tail_end = passage.seconds - (self.gap.silence_seconds - chunk_seconds)
            length = previous.closed_at + tail_end - previous.song_start_at
            self.logger.info(
                "Passage %s was the last %.0fs of track %d after the soft boundary: "
                "its length on this record is about %.0fs",
                passage.short_id,
                tail_end,
                previous.track_id,
                length,
            )
            self.timeline.hold_length(previous.track_id, length, self.gap.silence_dbfs)

    @staticmethod
    def _soft_boundary_tail(passage: Passage, level: float) -> ClosedPlay | None:
        """
        Return the play this passage most likely finished, or None.

        AudD's length is often another edit's: a soft boundary then cuts a track early (Magic,
        2026-11-22/23: AudD 258 s, the record ~278 s) and its last seconds become a short passage
        that nothing identifies, closed by the real gap at the end of the track. That gap gives
        the track's length on this record. Not when the tail looks like another track: a
        candidate for a different track, or longer than SOFT_TAIL_MAX_SECONDS.
        """
        previous = passage.follows
        if (
            previous is None
            or passage.identified
            or previous.song_start_at is None
            or not previous.song_start_exact
            or level <= rules.DROPOUT_DBFS
            or passage.seconds > rules.SOFT_TAIL_MAX_SECONDS
        ):
            return None
        other = passage.evidence.best()
        if (
            other is not None
            and other.track_id != previous.track_id
            and other.votes >= rules.POSTPONE_MIN_VOTES
        ):
            return None
        return previous

    @staticmethod
    def past_track_end(passage: Passage) -> bool:
        """Return whether the passage ran past its expected end plus the end guard."""
        return (
            passage.track_end_at is not None
            and passage.seconds >= passage.track_end_at + rules.TRACK_END_GUARD_SECONDS
        )

    def at_track_end(self, passage: Passage) -> None:
        """
        Close an identified passage at its track's end (soft boundary); not a predicted one.

        A predicted passage's end comes from the record's nominal length, which can be wrong
        (2026-12-10): a soft boundary there would predict, and learn, the next track inside this
        one. It plays on instead; well past that length the prediction is dropped and the
        passage is recognized as any unknown one (AudD allowed).
        """
        if passage.prediction is None or passage.identified:
            if self._length_check_first(passage):
                return
            self._end_at_track_end(passage)
            return
        self.record.past_record_length(passage)

    def _length_check_first(self, passage: Passage) -> bool:
        """
        Return True when the soft boundary waits for a check of a song past its known length.

        Only a song identified when it already played longer than its catalogue length is checked
        (_check_past_length): its length is another edit's, or its name is wrong. An ordinary soft
        boundary is not asked about (measured 2026-12-22: no gain, more calls). A song with no
        length at all (Timeline._check_unknown_length) is asked about the same way; its end is only
        the moment to ask, so it never gets a soft boundary there.
        """
        if passage.length_unknown:
            # never a soft boundary at the moment to ask: without checks left, no end at all
            if self.service.audd is None or passage.length_checks >= rules.LENGTH_CHECK_ATTEMPTS:
                self.timeline.forget_end(passage)
                return True
            if not passage.window_ready:
                return True
        elif (
            not passage.past_length
            or passage.length_trusted
            or passage.track_end_at is None
            or self.service.audd is None
            or passage.length_checks >= rules.LENGTH_CHECK_ATTEMPTS
            or not passage.window_ready
        ):
            return False
        if not self.engine.slot_free(passage):
            return True  # wait for the running step; the check starts on a later chunk
        self.service.ask_by(passage, 0.0)  # a check, not an identification: not the cadence
        if self.service.audd_wait_reason(passage) is not None:
            return True  # busy, spacing or backoff: try again on a later chunk
        passage.length_checks += 1
        self.timeline.postpone_end(passage, rules.LENGTH_CHECK_AGAIN_SECONDS)
        self.engine.start(self._check_length_end(passage, bytes(passage.pcm), passage.seconds))
        return True

    def _still_plays(
        self, passage: Passage, hit: dict[str, Any], old_metadata: dict[str, Any]
    ) -> None:
        """Handle a length check that heard the same song again."""
        passage.next_heard = None
        if passage.length_unknown:
            self.timeline.check_end_again_in(passage, rules.LENGTH_CHECK_AGAIN_SECONDS)
            self.logger.info(
                "%s still plays (no length known): asking again in %.0fs (passage %s)",
                describe(old_metadata),
                rules.LENGTH_CHECK_AGAIN_SECONDS,
                passage.short_id,
            )
            return
        timecode = hit_timecode(hit)
        start = passage.song_start_at
        end = passage.track_end_at
        known_end = (end or 0.0) - rules.LENGTH_CHECK_AGAIN_SECONDS
        if (
            timecode is not None
            and start is not None
            and end is not None
            and start + timecode * self.speed.passage_factor(passage) <= known_end + 3
        ):
            # the sample still held this song's own last seconds (a gapless crossfade)
            self.timeline.check_end_again_in(passage, rules.LENGTH_CHECK_TAIL_SECONDS)
            self.logger.info(
                "%s heard at %.0fs, within its length: its tail; asking again in %.0fs "
                "(passage %s)",
                describe(old_metadata),
                timecode,
                rules.LENGTH_CHECK_TAIL_SECONDS,
                passage.short_id,
            )
            return
        self.logger.info(
            "%s still plays: its catalogue length was another edit's; no boundary there "
            "(passage %s)",
            describe(old_metadata),
            passage.short_id,
        )
        self.memory.learn_on(passage)  # learn the rest of the longer edit
        if self.record.check_predictions:
            # a free service: its length is unusable now, so ask on as for a song with no
            # length (Moody Blues Tuesday Afternoon 2026-12-27 named 16 min through the side)
            self.timeline.length_now_unknown(passage)
            return
        # the service confirmed the song: a longer edit; no end guard and no more checks (AudD
        # is spared: asking every 30 s cost Sheet Music 2026-12-05 three calls)
        passage.length_checks = rules.LENGTH_CHECK_ATTEMPTS
        self.timeline.forget_end(passage)
        return

    async def _record_backs_next(self, passage: Passage, hit: dict[str, Any]) -> bool:
        """Return True (and say so) when a length check named the record's next track."""
        if not await self.record.names_next_track(passage, hit) or not self.is_current(passage):
            return False
        self.logger.info(
            "%s names %s, the next track on the record: one answer is enough (passage %s)",
            self.service.service_name,
            describe(hit),
            passage.short_id,
        )
        return True

    async def _check_length_end(self, passage: Passage, pcm: bytes, window_end: float) -> None:
        """Ask the service whether the song past its known length has ended."""
        old_id, old_metadata = passage.track_id, passage.metadata
        if old_id is None or old_metadata is None:
            return
        self.logger.info(
            "Asking %s whether %s has ended: %s (passage %s, check %d)",
            self.service.service_name,
            describe(old_metadata),
            "no length known" if passage.length_unknown else "it plays past its known length",
            passage.short_id,
            passage.length_checks,
        )
        hit = await self.service.try_audd(passage, pcm, window_end, holes_checked=True)
        if not self.is_current(passage) or passage.track_id != old_id:
            return
        if hit is None:
            self.logger.info(
                "No answer about %s: still checking (passage %s)",
                describe(old_metadata),
                passage.short_id,
            )
            return
        if same_song(hit, old_metadata) or similar_title(
            str(hit.get("title") or ""), str(old_metadata.get("title") or "")
        ):
            # the same title under another credit is this song, not the next (Ertha/Eartha Kitt,
            # Nat King Cole / Trio, a karaoke edit of it: measured 2026-12-26)
            self._still_plays(passage, hit, old_metadata)
            return
        timecode = hit_timecode(hit)
        new_start = self.timeline.start_from_timecode(passage, window_end, timecode)
        if new_start is None or not 0 < new_start < window_end:
            new_start = window_end - rules.SAMPLE_SECONDS
        if (
            passage.next_heard is None or not same_song(hit, passage.next_heard)
        ) and not await self._record_backs_next(passage, hit):
            # one answer is not enough for a boundary without a gap (applause on a live record
            # sounds like another track: Live In Paris 2026-12-22): the same song twice, under
            # any of its names (Shazam alternates "I'm Your Man (Live)" and "... (Live in Paris,
            # 1988)": Live In Paris 2026-12-23, compared exactly the check never ended)
            passage.next_heard = hit
            self.timeline.check_end_again_in(passage, rules.LENGTH_CHECK_TAIL_SECONDS)
            self.logger.info(
                "%s names %s once: asking again in %.0fs before ending %s (passage %s)",
                self.service.service_name,
                describe(hit),
                rules.LENGTH_CHECK_TAIL_SECONDS,
                describe(old_metadata),
                passage.short_id,
            )
            return
        if (named := await self.song.adopt_named_song(passage, old_id, hit)) is None:
            return
        new_id, metadata = named
        self.logger.info(
            "%s names %s from %.0fs: %s ended there (passage %s)",
            self.service.service_name,
            describe(metadata),
            new_start,
            describe(old_metadata),
            passage.short_id,
        )
        self.timeline.end_at(passage, new_start)
        await self._open_next_song(
            passage,
            new_id,
            metadata,
            new_start,
            via=f"{self.service.service_name} (length check)",
            duration=song_length(metadata, hit),
            exact=timecode is not None,
        )

    def _end_at_track_end(self, passage: Passage) -> None:
        """Soft boundary: the track should have ended, but no gap came (a gapless record)."""
        self.engine.passage = None  # in-flight tasks for it now discard their results
        self.record.close_without_gap(passage)  # first, as close_at_gap: it may keep the windows
        # in the play history too (until 0.2 a play closed here was missing: Grow Old With Me
        # into Hold Me, 2026-12-17)
        self.play.log_play(passage)
        self._release(passage)
        self.record.merge_into_record_name(passage)
        self.play.note_closed(passage, at_gap=False)
        self.logger.info(
            "Track boundary (no gap): %s should have ended at %.0fs; passage %s closed after %.0fs",
            describe(passage.metadata),
            passage.track_end_at,
            passage.short_id,
            passage.seconds,
        )
        self.soft_boundaries += 1
        following = self.open_passage("no gap after the expected end of the previous track")
        self.record.predict_after_track_end(passage)
        if passage.track_id is not None:
            following.follows = ClosedPlay(
                passage.id,
                passage.track_id,
                passage.song_start_at,
                passage.song_start_exact,
                passage.seconds,
            )

    @staticmethod
    def plan_end_check(passage: Passage, at: float) -> None:
        """Ask whether the song has ended once the passage reaches at (a needle drop?)."""
        passage.end_check_at = at

    @staticmethod
    def cancel_end_check(passage: Passage) -> None:
        """No (further) end check for this passage."""
        passage.end_check_at = None

    def end_check_due(self, passage: Passage, window_end: float) -> bool:
        """Return whether the end check of a needle drop is due and the service may be asked."""
        return (
            passage.end_check_at is not None
            and window_end >= passage.end_check_at
            and self.is_current(passage)
            and self.service.audd_wait_reason(passage) is None
        )

    async def check_end_safely(self, passage: Passage, pcm: bytes, window_end: float) -> None:
        """Run the end check; log, never raise, when it fails."""
        try:
            await self.check_end(passage, pcm, window_end)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("Could not check the end (passage %s)", passage.short_id)

    async def check_end(  # noqa: PLR0911 - one return per outcome
        self, passage: Passage, pcm: bytes, window_end: float
    ) -> None:
        """
        Ask AudD whether the song ended where its first, distrusted timecode said.

        Another title that started after the passage began: the first timecode was right (a
        needle drop). The old play gets that song start, the passage closes at the new song's
        start (a soft boundary) and the new passage starts identified; its windows learned
        under the old name move to the new song, as after any soft boundary.
        """
        if await self.service.wait_for_clean_sample(passage, pcm):
            return  # the check stays due for a cleaner window
        self.cancel_end_check(passage)
        passage.end_check_attempts += 1
        old_id, old_metadata, doubted = passage.track_id, passage.metadata, passage.doubted_start
        if old_id is None or old_metadata is None or doubted is None:
            return
        self.logger.info(
            "Asking AudD whether %s has ended (passage %s)",
            describe(old_metadata),
            passage.short_id,
        )
        hit = await self.service.try_audd(
            passage, pcm, window_end, speed=passage.audd_hit_speed_percent, holes_checked=True
        )
        if not self.is_current(passage) or passage.track_id != old_id:
            return
        if hit is None:
            if passage.end_check_attempts < rules.END_CHECK_ATTEMPTS:
                # again once AudD may be asked: 30 s apart, not the slower cadence of attempts
                self.plan_end_check(passage, window_end)
                self.service.ask_by(passage, passage.seconds + rules.AUDD_MIN_INTERVAL_SECONDS)
            return
        if same_song(hit, old_metadata):
            self.logger.info(
                "AudD still names %s: its first timecode was another edit's (passage %s)",
                describe(old_metadata),
                passage.short_id,
            )
            if passage.start_agreed:  # timed by two answers of another edit: back to start 0
                self.timeline.distrust_agreed_start(passage, old_metadata)
                self.play.reshow(passage, old_metadata)
            return
        # another song at the implied end: close the needle-drop play there
        timecode = hit_timecode(hit)
        new_start = self.timeline.start_from_timecode(passage, window_end, timecode)
        if new_start is None or not 0 < new_start < window_end:
            self.logger.info(
                "AudD now names %s, but not at a plausible position: keeping %s (passage %s)",
                describe(hit),
                describe(old_metadata),
                passage.short_id,
            )
            return
        if (named := await self.song.adopt_named_song(passage, old_id, hit)) is None:
            return
        new_id, metadata = named
        self.logger.info(
            "AudD names %s from %.0fs: %s was a needle drop and ended there (passage %s)",
            describe(metadata),
            new_start,
            describe(old_metadata),
            passage.short_id,
        )
        await self._close_needle_drop(
            passage,
            new_id,
            metadata,
            new_start,
            f"{self.service.service_name} (end check)",
            song_length(metadata, hit),
        )

    async def _close_needle_drop(  # noqa: PLR0913, PLR0917 - one step of two end checks
        self,
        passage: Passage,
        new_id: int,
        metadata: dict[str, Any],
        new_start: float,
        via: str,
        duration: TrackLength | None,
    ) -> None:
        """Close this play at new_start, the next song's start: the doubted timecode was right."""
        doubted = passage.doubted_start
        if doubted is None:
            return
        # the first timecode was right: this play started there
        self.timeline.start_known(passage, doubted)
        self.timeline.end_at(passage, new_start)
        await self.memory.settle(passage)
        if not self.is_current(passage):
            return
        await self._open_next_song(
            passage, new_id, metadata, new_start, via=via, duration=duration, exact=True
        )

    async def _open_next_song(  # noqa: PLR0913 - the next song and how it was found
        self,
        passage: Passage,
        new_id: int,
        metadata: dict[str, Any],
        new_start: float,
        *,
        via: str,
        duration: TrackLength | None,
        exact: bool,
    ) -> None:
        """
        Close the play at its track_end_at and open the next passage as the song found there.

        The one step every "is the next song there?" check ends with: the end check of a needle
        drop (by the service or the stored plays) and the length check of a song past its length.
        """
        closed_at = passage.seconds
        self._end_at_track_end(passage)
        following = self.engine.passage
        if following is None:
            return
        self.song.identify(
            following,
            new_id,
            metadata,
            via=via,
            song_start_at=new_start - closed_at,
            song_start_exact=exact,
            duration=duration,
        )
        await self.memory.settle(following)

    def local_end_check_due(self, passage: Passage, window_end: float) -> bool:
        """Return whether the local end check of a needle drop is due (around its implied end)."""
        implied = passage.implied_end_at
        return (
            rules.LOCAL_END_CHECK
            and implied is not None
            and passage.doubted_start is not None
            and not passage.song_start_exact
            and implied + rules.LOCAL_END_CHECK_FROM_SECONDS
            <= window_end
            <= implied + rules.LOCAL_END_CHECK_UNTIL_SECONDS
            and self.is_current(passage)
        )

    async def _next_song_evidence(
        self, evidence: TimelineEvidence, local: LocalLookup, old_id: int
    ) -> tuple[Coherence | None, dict[str, Any] | None]:
        """
        Return the accepted evidence of another track than old_id, with its metadata.

        This track's own plays may hold the next song's start too (a play whose end came late),
        so the best single reference can be this track itself: the strongest other track counts.
        """
        candidate, metadata = local.best, local.metadata
        if (
            candidate is not None
            and candidate.track_id != old_id
            and candidate.best_votes >= rules.STRONG_VOTES
            and candidate.ratio >= rules.STRONG_RATIO
            and (candidate.moments is None or candidate.moments >= rules.STRONG_MIN_MOMENTS)
        ):
            found = await self.run_blocking(evidence_best, evidence, candidate.track_id, 0, None)
            return found, metadata
        coherence: Coherence | None = None
        for track_id in await self.run_blocking(
            other_tracks, local.rows, old_id, rules.LOCAL_END_CHECK_CANDIDATES
        ):
            found = await self.run_blocking(
                evidence_best,
                evidence,
                track_id,
                rules.COHERENT_ORDINARY_VOTES,
                rules.COHERENT_LARGE_VOTES,
            )
            if found is not None and (coherence is None or found.votes > coherence.votes):
                coherence = found
        if coherence is None or coherence.votes < rules.COHERENT_VOTES:
            return None, None
        if coherence.lookups < rules.COHERENT_LOOKUPS:
            return None, None
        return coherence, await self.run_blocking(self.db.track_metadata, coherence.track_id)

    async def check_end_locally(
        self, passage: Passage, query: Fingerprints, window_end: float
    ) -> bool:
        """
        Look for the next song where a distrusted AudD timecode said this one would end.

        Two independent witnesses agree then: AudD's first timecode plus its length, and the
        stored plays of the next song (its start in this passage). Return True if the play was
        closed there; no AudD request is needed.
        """
        old_id, old_metadata, implied = passage.track_id, passage.metadata, passage.implied_end_at
        if old_id is None or old_metadata is None or implied is None:
            return False
        if passage.end_evidence is None:
            passage.end_evidence = TimelineEvidence(self.engine.frame_seconds, self.timed)
        evidence = passage.end_evidence
        local = await self.run_blocking(self.db.lookup, query, passage.id)
        if not self.is_current(passage) or passage.track_id != old_id:
            return False
        await self.run_blocking(
            evidence_add,
            evidence,
            query,
            local.rows,
            window_end - rules.SAMPLE_SECONDS,
            True,  # noqa: FBT003 - a new lookup
            self.song.divisor(window_end) < DENSITY_DIVISOR,
        )
        if not self.is_current(passage) or passage.track_id != old_id:
            return False
        coherence, metadata = await self._next_song_evidence(evidence, local, old_id)
        if (
            not self.is_current(passage)
            or passage.track_id != old_id
            or coherence is None
            or metadata is None
        ):
            return False
        new_start, _ = local_song_start(metadata, coherence)
        if (
            new_start is None
            or not 0 < new_start < window_end
            or abs(new_start - implied) > rules.NEEDLE_DROP_END_TOLERANCE_SECONDS
        ):
            self.logger.info(
                "Local end check: %s plays here, but from %s, not near the end AudD's first "
                "timecode implied (%.0fs) (passage %s)",
                describe(metadata),
                "?" if new_start is None else f"{new_start:.0f}s",
                implied,
                passage.short_id,
            )
            return False
        self.logger.info(
            "Recognized %s locally from %.0fs (%d votes), where AudD's first timecode said %s "
            "would end (%.0fs): a needle drop, no AudD needed (passage %s)",
            describe(metadata),
            new_start,
            coherence.votes,
            describe(old_metadata),
            implied,
            passage.short_id,
        )
        await self._close_needle_drop(
            passage,
            coherence.track_id,
            metadata,
            new_start,
            "local (end check)",
            song_length(metadata),
        )
        return True
