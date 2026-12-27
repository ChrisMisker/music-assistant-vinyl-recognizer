"""
Timeline: where in the song we are, how long it is, when it ends.

The only writer of a passage's song start (song_start_at, song_start_exact, start_agreed) and
expected end (track_end_at); set_track_timing turns a start and a length into the end guard.

Song start, first rung that answers:
1. exact by two witnesses: two service timecodes that agree (agreeing_start), a service timecode
   and the local position (check_duration), or the gap at the end where a distrusted timecode
   said (confirm_start_by_gap).
2. a service timecode (audd_song_start), distrusted when it puts the start far before a passage
   that began after a gap (another edit?): then start 0 and an end check (_plan_end_check).
3. a local match's position (place_local_hit), with the same distrust for weak far positions.
4. decided later from the lookups of positioned plays (decide_position).
5. a play that continues across a quiet moment keeps its start (_continuation_start).
6. default: the song started with the passage.

Length (TrackLength keeps its source; song_length picks one): the record's (Discogs / own)
> observed twice at gaps > the service's > the Apple catalogue's (ask_length). A length
measured at a gap is held until the next passage shows the gap was a real end (hold_length,
commit_pending_length, observe_length). A song already past its length is checked
(_check_past_length, check_duration).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeGuard

from ..database import DURATION_SOURCE, LENGTH_CHECKED, POSITION_CHECKED, SONG_STARTS
from ..recognition import hit_timecode
from . import rules
from .base import Part
from .evidence import Coherence, SongPosition, evidence_add, evidence_position
from .names import describe, same_recording

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from ..fingerprints import Fingerprints
    from .core import RecognitionEngine
    from .passage import Passage


# Where a track length came from (TrackLength.source): the record's own length (Discogs, own
# records), one measured twice at real gaps on this turntable, or the recognition service's /
# Apple's catalogue length (in the recording's time; maybe another edit's).
LENGTH_RECORD = "record"
LENGTH_OBSERVED = "observed"
LENGTH_SERVICE = "service"


@dataclass(frozen=True)
class TrackLength:
    """A track length and its source; chosen in one place (song_length, or the record's)."""

    seconds: float
    source: str

    @property
    def turntable_time(self) -> bool:
        """
        Return whether it is in this turntable's time: measured here or the record's own.

        Such a length gets no speed factor and is trusted for a soft boundary; the service's
        length is scaled and, when the song already ran past it, checked (_check_past_length).
        """
        return self.source != LENGTH_SERVICE


def local_song_start(
    metadata: dict[str, Any], coherence: Coherence | None
) -> tuple[float | None, bool]:
    """
    Return (song start in this passage, exact?) for a local match.

    The time shift maps the reference play onto this passage; where the song started in that
    play is stored for plays learned with an exact start. Without it the reference play is
    assumed to have started with the song (true after a silence gap).
    """
    if coherence is None:
        return None, False
    starts = metadata.get(SONG_STARTS) or {}
    reference_start = starts.get(coherence.reference_passage_id)
    if isinstance(reference_start, int | float) and not isinstance(reference_start, bool):
        return float(reference_start) - coherence.shift_seconds, True
    return -coherence.shift_seconds, False


def song_length(metadata: dict[str, Any], hit: dict[str, Any] | None = None) -> TrackLength | None:
    """
    Return the length to use for a track, with its source; None when none is known.

    The one place that chooses between stored lengths: one measured on this turntable beats the
    service's answer at hand (hit), which beats the stored service or catalogue length. A
    record's own length comes from the collection (_record_length) and beats them all there.
    """
    if length_measured(metadata):
        value, source = metadata.get("duration_seconds"), LENGTH_OBSERVED
    else:
        value = (hit or {}).get("duration_seconds") or metadata.get("duration_seconds")
        source = LENGTH_SERVICE
    return TrackLength(float(value), source) if positive_number(value) else None


def length_measured(metadata: dict[str, Any] | None) -> bool:
    """Return whether the track's stored length was measured on this turntable (seen twice)."""
    return (metadata or {}).get(DURATION_SOURCE) == LENGTH_OBSERVED


def positive_number(value: Any) -> TypeGuard[float]:
    """Return whether value is a usable positive number (a duration)."""
    return not isinstance(value, bool) and isinstance(value, int | float) and value > 0


class TimelinePart(Part):
    """
    Timeline part: song start, length and expected end (see the module docstring).

    Rule switches: agreeing-start, decide-position, start-by-gap, duration-check, catalogue-length,
    observe-length.
    """

    def __init__(
        self,
        engine: RecognitionEngine,
        *,
        catalogue_length: Callable[[str], Awaitable[float | None]] | None,
    ) -> None:
        """Belong to engine; hold this part's own state."""
        super().__init__(engine)
        self.catalogue_length = catalogue_length
        # a length measured at a gap, kept until the next passage shows the gap was not a quiet
        # moment inside the same song (Hard Day's 0:25 noted 22.6 and 18.8 s, 2026-11-21)
        # (track id, length, silence threshold it was measured at) of the last gap
        self.pending_length: tuple[int, float, float] | None = None

    def confirm_start_by_gap(self, passage: Passage, level: float, chunk_seconds: float) -> bool:
        """
        Trust a distrusted song start after all when a real gap comes where it implied the end.

        Two kinds of distrusted start, far before a passage that began after a gap: the service's
        timecode (doubted_start; Tom Odell 2026-11-24: 97 s implied, the gap at 93 s) and a weak
        local position (uncertain_local_start; 2026-12-05: 10 of 31 fitted their gap). The
        service's is judged first. Return True when the local one was trusted: its play length
        is then not observed at this gap (as since 2026-12-05).
        """
        if passage.track_id is None or passage.song_start_exact or level <= rules.DROPOUT_DBFS:
            return False
        song_end = passage.seconds - (self.segment.gap.silence_seconds - chunk_seconds)
        if (
            passage.doubted_start is not None
            and passage.implied_end_at is not None
            and abs(song_end - passage.implied_end_at) <= rules.NEEDLE_DROP_END_TOLERANCE_SECONDS
        ):
            self._trust_doubted_start(passage, song_end)
            return False
        local = passage.uncertain_local_start
        if local is None or passage.song_start_at is None or passage.track_end_at is None:
            return False
        implied_end = local + passage.track_end_at - passage.song_start_at
        if not (
            -rules.LOCAL_START_END_EARLY_SECONDS
            <= song_end - implied_end
            <= rules.LOCAL_START_END_LATE_SECONDS
        ):
            return False
        self.logger.info(
            "The gap at %.0fs fits the end the local position implied (%.0fs): %s started %.0fs "
            "before passage %s after all",
            song_end,
            implied_end,
            describe(passage.metadata),
            -local,
            passage.short_id,
        )
        passage.song_start_at, passage.song_start_exact = local, True
        self.in_background(self.memory.settle(passage))
        return True

    def _trust_doubted_start(self, passage: Passage, song_end: float) -> None:
        """Trust the service's distrusted timecode: the gap came where it said (a needle drop)."""
        assert passage.doubted_start is not None  # checked by the caller
        assert passage.implied_end_at is not None  # checked by the caller
        self.logger.info(
            "The gap at %.0fs fits the end AudD's timecode implied (%.0fs): %s was a needle drop "
            "(song started %.0fs before passage %s)",
            song_end,
            passage.implied_end_at,
            describe(passage.metadata),
            -passage.doubted_start,
            passage.short_id,
        )
        self.start_known(passage, passage.doubted_start)
        self.segment.cancel_end_check(passage)
        self.in_background(self.memory.settle(passage))

    async def ran_past_length(
        self,
        passage: Passage,
        track_id: int,
        metadata: dict[str, Any],
        timecode: float,
        hit: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Replace the stored AudD length when this hit's song position is already past it.

        Another edit's length (Barry White Sheet Music A1, 2026-12-05: 294 s stored, the LP plays
        7 min) gave every later play a false track boundary until two real ends were observed.
        Returns the track's metadata as stored now.
        """
        stored_value, longer_value = metadata.get("duration_seconds"), hit.get("duration_seconds")
        if (
            length_measured(metadata)
            or not positive_number(stored_value)
            or not positive_number(longer_value)
        ):
            return metadata
        stored, longer = float(stored_value), float(longer_value)  # int or float
        if timecode <= stored + rules.SONG_START_TOLERANCE_SECONDS or longer <= timecode:
            return metadata
        if not await self.run_blocking(self.db.distrust_duration, track_id, longer):
            return metadata
        self.logger.info(
            "%s is at %.0fs of the song, past its stored length (%.0fs): stored AudD's %.0fs "
            "instead (passage %s)",
            describe(metadata),
            timecode,
            stored,
            longer,
            passage.short_id,
        )
        return await self.run_blocking(self.db.track_metadata, track_id) or metadata

    def _continuation_start(
        self,
        passage: Passage,
        track_id: int | None,
        max_resume: float = rules.CONTINUATION_MAX_RESUME_SECONDS,
    ) -> float | None:
        """Return the song start if this passage (after a gap) continues the same song, or None."""
        if (
            not passage.after_gap
            or self.play.last_play is None
            or self.play.last_play[0] != track_id
        ):
            return None
        if passage.opened_at - self.segment.last_close_at > max_resume:
            return None  # a longer silence: the needle was lifted, not a quiet moment
        start = self.play.last_play[1] - passage.opened_at
        return start if start < 0 else None

    def audd_song_start(  # noqa: PLR0913 - the length is optional and keyword-only
        self,
        passage: Passage,
        track_id: int | None,
        metadata: dict[str, Any],
        window_end: float,
        timecode: float | None,
        *,
        duration: TrackLength | None = None,
    ) -> tuple[float | None, bool]:
        """
        Return (song start, exact?) from an AudD timecode, distrusting another edit's timecode.

        AudD often matches another edit of the recording (In The Air Tonight: a 7:18 upload for
        a 5:13 single, 2026-11-20); its timecode then puts the song start minutes before a
        passage that began after a real gap, which ended the passage mid-song and, stored as
        exact, misled every later local hit. Like a weak local position (LOCAL_START_PRIOR_*):
        assume the song started with the passage, not exact; deciding the position later from
        positioned plays can still correct it. Not when the gap split this same song (a quiet
        moment, Hard Day 2026-11-19): the play before the gap then puts the song start at the
        same moment, within CONTINUATION_TOLERANCE_SECONDS.
        """
        start = self.start_from_timecode(passage, window_end, timecode)
        if start is None:
            return None, False
        if passage.after_gap and start < -rules.LOCAL_START_PRIOR_SECONDS:
            found = self.play.continues_play(passage, track_id, start)
            # trusted after a play without an exact start too (Sense, 2026-12-20: Shazam placed
            # the third part right, 26 s before where the first part's assumed start put it)
            if found is not None and (found.trusted or not found.play_exact):
                self.play.log_continues(passage, metadata, start, found)
                return start, True
            if (
                passage.intro_seconds >= rules.QUIET_INTRO_MIN_SECONDS
                and -start <= passage.intro_seconds + rules.QUIET_INTRO_START_SLACK_SECONDS
            ):
                self.logger.info(
                    "AudD places %s %.0fs before this passage began, within its %.0fs of quiet "
                    "audio before it: a quiet intro, start trusted (passage %s)",
                    describe(metadata),
                    -start,
                    passage.intro_seconds,
                    passage.short_id,
                )
                return start, True
            self.logger.info(
                "AudD places %s %.0fs before this passage began, which began after a gap: "
                "probably another edit's timecode; assuming the song started with it (passage %s)",
                describe(metadata),
                -start,
                passage.short_id,
            )
            self.song.doubt_title(passage)
            self._plan_end_check(passage, metadata, start, duration, window_end)
            return 0.0, False
        return start, True

    def start_from_timecode(
        self, passage: Passage, window_end: float, timecode: float | None
    ) -> float | None:
        """
        Return where a named song started (passage seconds) by a service's timecode, or None.

        The timecode is the song position at the end of the sample (window_end), in the
        catalogue's seconds; the passage factor turns it into seconds on this turntable.
        """
        return (
            None if timecode is None else window_end - timecode * self.speed.passage_factor(passage)
        )

    def past_record_length(
        self,
        passage: Passage,
        timecode: float | None,
        length: float,
        service_length: float | None = None,
    ) -> float | None:
        """
        Return the song position (turntable seconds) a timecode gives past a record length, or None.

        None when the position fits the length. A play ends at most at the record's nominal
        length (RECORD_LENGTH_TOLERANCE_SECONDS: measured ends median 3 s before it, p95 at it),
        so a timecode beyond it plus the tolerance is not this song as the record has it. Unless
        it fits the service's own length: a longer edit of the recording, the position in it
        (2026-12-25, Live In Paris A1 Everything She Wants: 506 s on the record, Shazam's 557 s
        edit named it at 534 s).
        """
        if timecode is None:
            return None
        if positive_number(service_length) and (
            timecode <= service_length + rules.RECORD_LENGTH_TOLERANCE_SECONDS
        ):
            return None
        position = timecode * self.speed.passage_factor(passage)
        return position if position > length + rules.RECORD_LENGTH_TOLERANCE_SECONDS else None

    def turntable_seconds(self, passage: Passage, length: TrackLength) -> float:
        """
        Return a song length in this turntable's seconds.

        The service's length is in the recording's time (the passage factor converts it); a
        length measured here, or the record's own (see _played_length), is turntable time already.
        """
        if length.turntable_time:
            return length.seconds
        return length.seconds * self.speed.passage_factor(passage)

    def _plan_end_check(
        self,
        passage: Passage,
        metadata: dict[str, Any],
        start: float,
        duration: TrackLength | None,
        window_end: float,
    ) -> None:
        """Ask AudD again just after the end its own timecode implies (a needle drop?)."""
        if duration is None:
            return
        implied_end = start + self.turntable_seconds(passage, duration)
        if implied_end <= window_end:
            return  # by AudD's timecode the song has ended already: it cannot be right
        passage.doubted_start = start
        passage.implied_end_at = implied_end
        self.segment.plan_end_check(passage, implied_end + rules.END_CHECK_DELAY_SECONDS)
        self.logger.info(
            "If it was a needle drop, %s ends at %.0fs: asking AudD again at %.0fs (passage %s)",
            describe(metadata),
            implied_end,
            passage.end_check_at,
            passage.short_id,
        )

    def plan_position_checks(self, passage: Passage, metadata: dict[str, Any], via: str) -> None:
        """
        After an identification without an exact start: plan how the position is found later.

        A local hit asks the service for its position (once per track, POSITION_CHECKED) and
        every identification keeps its lookups' evidence to decide the position later
        (decide_position); with an exact start the evidence is no longer needed.
        """
        if (
            via == "local"
            and not passage.song_start_exact
            and self.service.audd is not None
            and not metadata.get(POSITION_CHECKED)  # once per track, whatever AudD answered
        ):
            passage.position_checks_left = rules.MAX_POSITION_CHECKS_PER_PASSAGE
        if not passage.song_start_exact:
            passage.position_lookups_left = rules.LATER_POSITION_LOOKUPS  # keep the evidence
        else:
            passage.evidence.clear()  # not needed once identified

    def place_local_hit(
        self, passage: Passage, metadata: dict[str, Any], coherence: Coherence | None
    ) -> tuple[float | None, bool]:
        """Return (song start, exact?) for a local match, distrusting weak far positions."""
        start, exact = local_song_start(metadata, coherence)
        track_id = coherence.track_id if coherence is not None else None
        continuation = self._continuation_start(passage, track_id)
        found = self.play.continues_play(passage, track_id, start)
        if found is not None and (found.trusted or (exact and not found.play_exact)):
            assert start is not None  # _continues_play needs it
            self.play.log_continues(passage, metadata, start, found)
            # exact with evidence of its own, or by agreeing with a play whose start was exact (an
            # assumed start stays assumed: Sense, 2026-12-18 18:18)
            return start, exact or found.as_doubted or (found.agrees and found.play_exact)
        if (
            start is not None
            and coherence is not None
            and passage.after_gap
            and start < -rules.LOCAL_START_PRIOR_SECONDS
            and coherence.votes < rules.RELIABLE_POSITION_VOTES
        ):
            if continuation is not None:
                # the gap split this song (a quiet moment): it goes on, whatever a loop says
                passage.continuation_start = continuation
                self.logger.info(
                    "Position of %s uncertain (song start %.0fs from %d votes) in a passage that "
                    "began after a gap; it probably continues the play before the gap (song start "
                    "%.0fs): to be confirmed (passage %s)",
                    describe(metadata),
                    start,
                    coherence.votes,
                    continuation,
                    passage.short_id,
                )
                return continuation, False
            self.logger.info(
                "Position of %s uncertain (song start %.0fs from %d votes) in a passage that "
                "began after a gap: assuming the song started with it (passage %s)",
                describe(metadata),
                start,
                coherence.votes,
                passage.short_id,
            )
            passage.uncertain_local_start = start
            return 0.0, False
        return start, exact

    def ask_length(self, passage: Passage, metadata: dict[str, Any]) -> None:
        """Find the length of a locally recognized track: Apple's catalogue first, else the service."""
        apple_id = metadata.get("apple_music_id")
        if self.catalogue_length is not None and isinstance(apple_id, str) and apple_id:
            self.in_background(self._learn_catalogue_length(passage, apple_id))
        elif self.service.audd is not None and not metadata.get(LENGTH_CHECKED):
            # once per track: the service named it but knew no length
            passage.duration_checks_left = rules.MAX_DURATION_CHECKS_PER_PASSAGE

    async def _learn_catalogue_length(self, passage: Passage, apple_id: str) -> None:
        """Store a locally recognized track's length from Apple's catalogue; else ask the service."""
        if self.catalogue_length is None:
            return
        length = await self.catalogue_length(apple_id)
        metadata = passage.metadata
        track_id = passage.track_id
        if not self.is_current(passage) or metadata is None or track_id is None:
            return
        if not positive_number(length):
            self.logger.info(
                "Apple's catalogue has no length for %s (Apple id %s)", describe(metadata), apple_id
            )
            if self.service.audd is not None and not metadata.get(LENGTH_CHECKED):
                passage.duration_checks_left = rules.MAX_DURATION_CHECKS_PER_PASSAGE
            return
        # an earlier "the service has no length" mark came from the wrong storefront: lift it
        stored = await self.run_blocking(self.db.set_catalogue_length, track_id, float(length))
        if not stored or not self.is_current(passage) or passage.metadata is not metadata:
            return
        metadata["duration_seconds"] = float(
            length
        )  # same object: a record lookup in flight stays valid
        metadata.pop(LENGTH_CHECKED, None)
        passage.duration_checks_left = 0
        self.logger.info(
            "Learned the length of %s from Apple's catalogue: %.0fs (passage %s)",
            describe(metadata),
            length,
            passage.short_id,
        )
        if passage.track_end_at is None and passage.song_start_at is not None:
            self.set_track_timing(passage, passage.song_start_at, song_length(metadata))
            self.play.reshow(passage, metadata)

    def hold_length(self, track_id: int, seconds: float, threshold: float) -> None:
        """
        Hold a length measured at a gap until the next passage shows it was a real end.

        A length held before is recorded first (it was a real end: another gap came).
        """
        self.commit_pending_length()
        self.pending_length = (track_id, seconds, threshold)

    def drop_pending_length(self) -> None:
        """Forget the length held at the last gap: it was a quiet moment inside the same song."""
        self.pending_length = None

    def commit_pending_length(self) -> None:
        """Record the length measured at the last gap (it was a real end, not a quiet moment)."""
        if self.pending_length is not None:
            track_id, seconds, threshold = self.pending_length
            self.pending_length = None
            self.in_background(self.observe_length(track_id, seconds, threshold))

    async def observe_length(
        self, track_id: int, played_seconds: float, threshold: float | None = None
    ) -> None:
        """
        Record a length measured on this record, in turntable seconds as measured.

        threshold: the silence threshold of the gap that ended it (None: the next song's exact
        start ended it); only lengths measured at about the same threshold are compared.

        Not scaled by the AudD speed correction (until 2026-11-20 it was divided by it, so one
        track measured at -3 % and at -2 % gave lengths ~1 % apart that were never adopted).
        """
        seconds = played_seconds
        if seconds <= rules.SAMPLE_SECONDS:
            return
        try:
            adopted = await self.run_blocking(
                self.db.record_observed_duration,
                track_id,
                seconds,
                rules.OBSERVED_LENGTH_TOLERANCE_SECONDS,
                threshold,
                rules.OBSERVED_TAIL_LENGTH_TOLERANCE_SECONDS,
            )
        except Exception:
            self.logger.exception("Could not record an observed length (track %d)", track_id)
            return
        if adopted is not None:
            self.logger.info("Track %d: observed length %.0fs adopted", track_id, adopted)
        else:
            self.logger.info("Track %d: observed length %.0fs noted", track_id, seconds)

    def cut_short(self, passage: Passage, seconds: float | None = None) -> bool:
        """
        Return whether a closed play clearly stopped before its song's end (a needle lifted).

        Judged as the record context judges a play (RecordPart.played_its_length): against the
        expected end, a measured length may end RECORD_LENGTH_TOLERANCE_SECONDS early, any other
        RECORD_NOMINAL_EARLY_SECONDS; without a start and a length, a play (seconds: of all its
        parts) shorter than NEIGHBOUR_MIN_SECONDS is a fragment. The play history's sides do not
        run on past such a play (history_records; Roger Whittaker, 2026-12-24: a 13 s needle drop
        in A6 right before A5 made A5 "the next track" of A6).
        """
        if passage.song_start_at is not None and passage.track_end_at is not None:
            early = (
                rules.RECORD_LENGTH_TOLERANCE_SECONDS
                if length_measured(passage.metadata)
                else rules.RECORD_NOMINAL_EARLY_SECONDS
            )
            return passage.seconds < passage.track_end_at - early
        played = passage.seconds if seconds is None else seconds
        return played < rules.NEIGHBOUR_MIN_SECONDS

    def end_at(self, passage: Passage, seconds: float) -> None:
        """Let the play end at seconds (passage time): the gapless guard ends it there."""
        passage.track_end_at = seconds

    def forget_end(self, passage: Passage) -> None:
        """Drop the expected end: no end guard until a new length sets one."""
        passage.track_end_at = None

    def length_now_unknown(self, passage: Passage) -> None:
        """Treat a song whose catalogue length proved another edit's as one with no length."""
        passage.past_length, passage.length_unknown = False, True
        self.check_end_again_in(passage, rules.LENGTH_CHECK_AGAIN_SECONDS)

    def check_end_again_in(self, passage: Passage, seconds: float) -> None:
        """Move the expected end so the end guard asks again after seconds."""
        passage.track_end_at = passage.seconds + seconds - rules.TRACK_END_GUARD_SECONDS

    def postpone_end(self, passage: Passage, seconds: float) -> None:
        """Move the expected end seconds later (a check of the end is under way)."""
        assert passage.track_end_at is not None  # checked by the caller
        passage.track_end_at += seconds

    def start_known(self, passage: Passage, song_start_at: float) -> None:
        """Trust a song start (passage time) as exact: a needle drop confirmed."""
        passage.song_start_at, passage.song_start_exact = song_start_at, True

    def set_start_exact(self, passage: Passage, exact: bool) -> None:  # noqa: FBT001 - a fact
        """Mark whether the passage's song start is exact (an identification decided it)."""
        passage.song_start_exact = exact

    def distrust_agreed_start(self, passage: Passage, metadata: dict[str, Any]) -> None:
        """Back to song start 0: the two answers that agreed came from another edit."""
        passage.start_agreed = False
        passage.track_end_at = None
        self.set_track_timing(passage, 0.0, song_length(metadata))

    def set_track_timing(
        self, passage: Passage, song_start_at: float | None, length: TrackLength | None
    ) -> None:
        """
        Remember where the song started and should end in passage time (the gapless guard).

        A local match's time shift is relative to the reference passage, which is assumed to
        start with the song (true for records with gaps; a few seconds off otherwise).
        """
        if song_start_at is None:
            if length is None and not passage.length_unknown:
                self._check_unknown_length(passage, None)  # no timecode either (an AudD answer)
            return
        passage.song_start_at = song_start_at
        passage.length_unknown = False
        if length is None:
            if not self._check_unknown_length(passage, song_start_at):
                self.logger.debug(
                    "No track duration known: no end guard (passage %s)", passage.short_id
                )
            return
        duration = length.seconds
        end_at = song_start_at + self.turntable_seconds(passage, length)
        passage.length_trusted = length.turntable_time
        if passage.seconds > end_at + rules.TRACK_END_GUARD_SECONDS:
            # The track already played longer than its duration says (another version or edit).
            if self._check_past_length(passage, duration):
                return
            self.logger.info(
                "%s is already playing longer than its known duration (%.0fs): "
                "no end guard for passage %s",
                describe(passage.metadata),
                duration,
                passage.short_id,
            )
            return
        passage.track_end_at = end_at
        self.logger.info(
            "Expected end of %s at %.0fs (song started at %.0fs, duration %.0fs) (passage %s)",
            describe(passage.metadata),
            end_at,
            song_start_at,
            duration,
            passage.short_id,
        )

    def _check_past_length(self, passage: Passage, duration: float) -> bool:
        """
        Return True when a song identified past its known length will be asked about.

        Its length is another edit's, or its name is wrong (Live In Paris 2026-12-22: "Careless
        Whisper" on side A locked in and named side A's songs for minutes): instead of learning on
        without an end guard, the service is asked whether it still plays (_length_check_first).
        """
        if self.service.audd is None:
            return False
        passage.past_length, passage.length_trusted = True, False
        passage.track_end_at = (
            passage.seconds + rules.LENGTH_CHECK_AGAIN_SECONDS - rules.TRACK_END_GUARD_SECONDS
        )
        self.logger.info(
            "%s is already playing longer than its known duration (%.0fs): asking "
            "every %.0fs whether it still plays (passage %s)",
            describe(passage.metadata),
            duration,
            rules.LENGTH_CHECK_AGAIN_SECONDS,
            passage.short_id,
        )
        return True

    def _check_unknown_length(self, passage: Passage, song_start_at: float | None) -> bool:
        """
        Return True when a song with no length from any source will be asked about.

        Without a length there is no end guard, and a song that runs into the next without a gap
        (a live record: Bee Gees *The Many Faces Of*, 2026-12-26) keeps its name through the next
        songs, which are learned under it. With a free service (its requests are not counted) the
        service is asked whether it still plays, as for a song past its length (_length_check_first).
        """
        if self.service.audd is None or not self.record.check_predictions:
            return False
        passage.length_unknown = True
        first = max(
            (song_start_at or 0.0) + rules.UNKNOWN_LENGTH_FIRST_CHECK_SECONDS,
            passage.seconds + rules.LENGTH_CHECK_AGAIN_SECONDS,
        )
        passage.track_end_at = first - rules.TRACK_END_GUARD_SECONDS
        self.logger.info(
            "No length known for %s: asking %s from %.0fs whether it still plays (passage %s)",
            describe(passage.metadata),
            self.service.service_name,
            first,
            passage.short_id,
        )
        return True

    async def decide_position(  # noqa: C901 - guarded after each await
        self, passage: Passage, query: Fingerprints, window_end: float
    ) -> None:
        """Add a learned window to the position evidence; adopt the song start once decisive."""
        passage.position_lookups_left -= 1
        local = await self.run_blocking(self.db.lookup, query, passage.id)
        if not self.is_current(passage) or passage.track_id is None:
            return
        await self.run_blocking(
            evidence_add,
            passage.evidence,
            query,
            local.rows,
            window_end - rules.SAMPLE_SECONDS,
            True,  # noqa: FBT003 - a new lookup
            False,  # noqa: FBT003 - not dense
        )
        if not self.is_current(passage) or passage.track_id is None:
            return
        metadata = passage.metadata or {}
        starts = metadata.get(SONG_STARTS) or {}
        position, support = await self.run_blocking(
            evidence_position,
            passage.evidence,
            passage.track_id,
            starts,
            passage.continuation_start,
            rules.CONTINUATION_TOLERANCE_SECONDS,
        )
        if not self.is_current(passage) or passage.track_id is None:
            return
        if passage.continuation_start is not None:
            if support >= rules.CONTINUATION_CONFIRM_VOTES:
                position = SongPosition(passage.continuation_start, support, 0, 0)
                self.logger.info(
                    "Position of %s confirmed as the continuation of the play before the gap "
                    "(%d votes) (passage %s)",
                    describe(metadata),
                    support,
                    passage.short_id,
                )
            elif support > 0 or passage.evidence.lookups < rules.CONTINUATION_PATIENCE_LOOKUPS:
                position = None  # wait: a loop elsewhere in the song must not win this early
        if position is None or (not position.decisive and position.lookups):
            if passage.position_lookups_left == 0:
                passage.evidence.clear()
                self.logger.info(
                    "Position of %s still undecided after %d lookups%s (passage %s)",
                    describe(metadata),
                    rules.LATER_POSITION_LOOKUPS,
                    ""
                    if position is None
                    else f" (best {position.votes} votes, runner-up {position.rival_votes})",
                    passage.short_id,
                )
            return
        passage.position_lookups_left = 0
        passage.evidence.clear()
        if position.lookups:  # a confirmed continuation was logged above
            self.logger.info(
                "Position of %s decided later: song started at %.0fs (%d votes from %d lookups, "
                "runner-up %d) (passage %s)",
                describe(metadata),
                position.start_seconds,
                position.votes,
                position.lookups,
                position.rival_votes,
                passage.short_id,
            )
        passage.track_end_at = None
        self.set_track_timing(passage, position.start_seconds, song_length(metadata))
        passage.song_start_exact = True
        self.memory.settle_again(passage)
        await self.memory.settle(passage)
        if not self.is_current(passage):
            return
        self.play.reshow(passage, metadata)

    def duration_check_due(self, passage: Passage, window_end: float) -> bool:
        """Return whether to ask AudD about a local hit now: its length or its position."""
        position_due = (
            passage.position_checks_left > 0
            and not passage.song_start_exact
            and passage.doubted_start is None  # an end check is planned already
            and passage.seconds >= passage.identified_at + rules.POSITION_CHECK_DELAY_SECONDS
        )
        return (
            (passage.duration_checks_left > 0 or position_due)
            and window_end >= rules.AUDD_FIRST_ATTEMPT_SECONDS
            and self.is_current(passage)
            and self.service.audd_wait_reason(passage) is None
        )

    def agreeing_start(self, passage: Passage, hit: dict[str, Any], window_end: float) -> bool:
        """
        Trust the doubted song start when a second answer puts the song start at the same moment.

        A needle drop gives a start far before the passage; one timecode is distrusted (another
        edit?), two that agree are most likely a needle drop (0.3, 2026-12-23: Olivia Dean, Bing &
        Bowie: positions were left at 0 although the title check heard the same start).
        """
        doubted, timecode = passage.doubted_start, hit_timecode(hit)
        if (
            doubted is None
            or timecode is None
            or passage.song_start_exact
            or passage.metadata is None
        ):
            return False
        start = self.start_from_timecode(passage, window_end, timecode)
        if start is None or abs(start - doubted) > rules.POSITION_AGREEMENT_SECONDS:
            return False
        # Two answers from one catalogue entry also agree when it is another edit (In The Air
        # Tonight 2026-11-20: AudD's 7:18 edit for the 5:13 single): the start sets the position
        # shown, but is stored only once a gap (_confirm_start_by_gap) or an end check
        # (_close_needle_drop) confirms it; those, not an end guard, end the play.
        self.logger.info(
            "Two answers put the start of %s %.0fs before this passage: showing it as a needle "
            "drop until the end check (passage %s)",
            describe(passage.metadata),
            -doubted,
            passage.short_id,
        )
        passage.track_end_at = None
        self.set_track_timing(passage, doubted, song_length(passage.metadata))
        passage.track_end_at = None  # no end guard: the end checks and a gap decide, as before
        passage.start_agreed = True
        return True

    async def check_duration(  # noqa: C901, PLR0911, PLR0912, PLR0915 - each reason to stop returns early
        self, passage: Passage, pcm: bytes, window_end: float
    ) -> None:
        """Ask AudD once about a locally recognized track: its length, or where the song started."""
        if await self.service.wait_for_clean_sample(passage, pcm):
            return  # the check stays due for a cleaner window
        for_length = passage.duration_checks_left > 0
        if for_length:
            passage.duration_checks_left -= 1
        else:
            passage.position_checks_left -= 1
        self.logger.info(
            "Asking AudD for the %s of %s (recognized locally) (passage %s)",
            "length" if for_length else "position",
            describe(passage.metadata),
            passage.short_id,
        )
        hit = await self.service.try_audd(passage, pcm, window_end, holes_checked=True)
        if hit is None:
            # The track is known already: retry soon, not at the slow cadence of later attempts
            # to identify an unknown passage (the stream-wide minimum interval still applies).
            self.service.ask_by(passage, passage.seconds + rules.AUDD_FAST_INTERVAL_SECONDS)
            return
        if not self.is_current(passage) or passage.metadata is None:
            return
        passage.duration_checks_left = 0  # AudD answered: no further checks this passage
        passage.position_checks_left = 0
        duration = hit.get("duration_seconds")
        if not same_recording(hit, passage.metadata):
            self.logger.info(
                "AudD names it %s, not %s: keeping the local recognition, %s not stored "
                "(passage %s)",
                describe(hit),
                describe(passage.metadata),
                "length" if for_length else "position",
                passage.short_id,
            )
            return
        track_id = passage.track_id
        if for_length and not positive_number(duration):
            self.logger.info(
                "AudD reports no length for %s; not asked again", describe(passage.metadata)
            )
            if track_id is not None:
                await self.run_blocking(self.db.mark_length_checked, track_id)
            return
        if track_id is None:
            return
        if for_length:
            await self.run_blocking(self.db.upsert_track, hit)  # fills only empty fields
        else:
            # asked once per track: an answer that cannot be used (another edit) is not asked again
            await self.run_blocking(self.db.mark_position_checked, track_id)
        metadata = await self.run_blocking(self.db.track_metadata, track_id)
        if metadata is None or not self.is_current(passage):
            return
        self.song.refresh_metadata(passage, metadata)
        if for_length:
            self.logger.info(
                "Learned the length of %s via AudD: %.0fs (passage %s)",
                describe(metadata),
                duration,
                passage.short_id,
            )
        timecode = hit_timecode(hit)
        local = passage.uncertain_local_start
        raw = self.start_from_timecode(passage, window_end, timecode)
        hit_start: float | None
        if (
            raw is not None
            and local is not None
            and abs(raw - local) <= rules.POSITION_AGREEMENT_SECONDS
        ):
            # two independent witnesses put the song start at the same moment: a needle drop
            hit_start, exact = raw, True
            self.logger.info(
                "AudD and the local evidence agree: %s started %.0fs before this passage "
                "(passage %s)",
                describe(metadata),
                -raw,
                passage.short_id,
            )
        else:
            hit_start, exact = self.audd_song_start(
                passage,
                track_id,
                metadata,
                window_end,
                timecode,
                duration=song_length(metadata, hit),
            )
        if not for_length:
            self.song.title_not_doubted(passage)  # recognized locally: the title is not in doubt
        # a position answer that is not trusted is probably another edit: keep the stored length
        length_hit = hit if for_length or exact else None
        song_start_at = hit_start if exact else passage.song_start_at
        passage.track_end_at = None
        self.set_track_timing(passage, song_start_at, song_length(metadata, length_hit))
        if exact:
            passage.song_start_exact = True
            passage.position_lookups_left = 0
            self.memory.settle_again(passage)
            await self.memory.settle(passage)
        self.play.reshow(
            passage, metadata
        )  # the record's names stay (a length hit is the service's)
