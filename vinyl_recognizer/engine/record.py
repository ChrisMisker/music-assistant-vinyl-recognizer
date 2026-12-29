"""
Record: which record, side and track, and what comes next.

Only with a collection (Discogs or own records).

1. place an identified song on a record (attach_record): play order, side start, recent plays.
2. predict the next track during the gap (prepare_prediction; a silent stretch on the tracklist is
   skipped, _next_music) and show it as not confirmed yet when the next passage opens
   (apply_prediction).
3. confirm the prediction, first rung that answers: the service names it (check_prediction; an
   answer spanning it up to a later track of its side names it too, spanned_prediction) >
   it ended at its length on the record (record_context_at_gap) > the next track follows it
   (_confirm_by_neighbour) > the side ended after it (_confirm_at_side_end).
4. drop the prediction: it runs past its record length (past_record_length), another song is
   identified (Song; an answer naming a song not on the side playing needs a second agreeing
   answer first: contradicts, Song.holds_back), the side ended (at_side_end).
6. a new session of the same source carries on the record in context (hand_over, take_over).
5. correct names afterwards: a misnamed track before a recognized one (_misnamed_before), a
   second play compared with the last (_compare_with_last_play).
"""

from __future__ import annotations

import asyncio
import re
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..collection import UnconfirmedPlay, from_play_history, same_artist, similar_title
from ..database import (
    ALIASES,
    DISCOGS_POSITION,
    DISCOGS_RELEASE_ID,
    artist_key,
    title_key,
    track_key,
)
from ..fingerprints import Fingerprints, density_subset
from ..history import OUTCOME_CONFIRMED, OUTCOME_NOT_CONFIRMED, OUTCOME_PREDICTED
from ..musicbrainz import is_musicbrainz_number
from ..recognition import NoMatch, hit_timecode
from . import rules
from .base import Part
from .evidence import same_audio_votes
from .names import describe, same_song
from .service import ServiceFailed
from .timeline import LENGTH_RECORD, TrackLength, length_measured, positive_number

if TYPE_CHECKING:
    from ..collection import CollectionTrack, RecordSource
    from .core import RecognitionEngine
    from .passage import Passage


# a "track" that is only a silent stretch (Discogs: "(Silence)", "[silence]", "Silence")
SILENCE_TITLE = re.compile(r"\W*silence\W*", re.IGNORECASE)


@dataclass(frozen=True)
class RecordHandover:
    """The record in context at the end of a session, for the next session of the source."""

    release_id: int
    side_tracks: tuple[CollectionTrack, ...]  # what the last passage could be (play order)


@dataclass(frozen=True)
class AwaitingNeighbour:
    """A closed predicted passage with its windows, learned if the next track confirms it."""

    passage: Passage
    track: CollectionTrack
    kept: tuple[list[tuple[float, Fingerprints]], dict[float, int]]
    song_end: float
    threshold: float


@dataclass(frozen=True)
class RecentPlay:
    """A passage closed by a real gap, kept to be confirmed by the tracks after it."""

    passage: Passage
    kept: tuple[list[tuple[float, Fingerprints]], dict[float, int]] | None  # unidentified only
    song_end: float
    threshold: float


def same_record_track(a: CollectionTrack, b: CollectionTrack) -> bool:
    """Return whether a and b are the same track of the same record."""
    return a.release_id == b.release_id and a.track_index == b.track_index


class RecordPart(Part):
    """
    Record part: record, side, track and prediction (see the module docstring).

    Rule switches: check-prediction, record-context-at-gap, side-end, compare-last-play, neighbour-confirm,
    misnamed-before, contradiction-needs-two, past-record-length.
    """

    def __init__(
        self,
        engine: RecognitionEngine,
        *,
        check_predictions: bool,
        records: RecordSource | None,
    ) -> None:
        """Belong to engine; hold this part's own state."""
        super().__init__(engine)
        # ask the service about every predicted track (a free service: Shazam), up to
        # PREDICTION_CHECKS times while it does not answer
        self.check_predictions = check_predictions
        self.collection = records
        # bumped at every passage close and side end: a late prediction for an older moment is
        # discarded; the prediction prepared during the current gap waits here
        self.record_epoch = 0
        self.next_prediction: CollectionTrack | None = None
        # a track that ended before its length on the record, perhaps in a quiet ending: (epoch,
        # the track that follows it, the seconds left of it); applied when the music resumes
        # about that much later (apply_waiting_prediction)
        self.quiet_ending: tuple[int, CollectionTrack, float] | None = None
        # shown during a long silence instead of the placeholder (a quiet intro), until the side
        # ends or the music resumes
        self.shown_in_silence: CollectionTrack | None = None
        # the record_epoch whose gap followed the side's last track (a long silence is expected)
        self.side_end_epoch: int | None = None
        self.record_release: int | None = None  # the record identified last (a tie breaker)
        # the record tracks the passage before the current one could be (an order tie breaker)
        self.previous_record_tracks: tuple[CollectionTrack, ...] = ()
        # a predicted passage without a length, waiting for its neighbour (see NEIGHBOUR_*)
        self.awaiting_neighbour: AwaitingNeighbour | None = None
        self.last_track_checked: AwaitingNeighbour | None = None  # checked at the shorter silence
        self.recent_plays: deque[RecentPlay] = deque(maxlen=rules.RECENT_PLAYS_LOOKED_BACK)

    def hand_over(self) -> RecordHandover | None:
        """Return the record in context for the next session of the same source, if any."""
        if self.record_release is None:
            return None
        return RecordHandover(self.record_release, self.previous_record_tracks)

    def take_over(self, handed: RecordHandover, silent_for: float) -> None:
        """
        Carry on the record of the source's previous session, silent_for seconds later.

        As within a session: the record stays in context (RECORD_HANDOVER_MAX_SECONDS at most),
        the play order only while the side has not ended (RECORD_SIDE_END_SILENCE_SECONDS).
        """
        if silent_for > rules.RECORD_HANDOVER_MAX_SECONDS:
            return
        self.record_release = handed.release_id
        if silent_for < rules.RECORD_SIDE_END_SILENCE_SECONDS:
            self.previous_record_tracks = handed.side_tracks
        self.logger.info(
            "RECORD CONTEXT: record %s of the previous session is in context (%.0fs ago)",
            handed.release_id,
            silent_for,
        )

    def _side_ended(self) -> bool:
        """Return whether the silence so far is long enough to end the side."""
        return (
            self.segment.gap.in_gap
            and self.segment.gap.silence_seconds >= rules.RECORD_SIDE_END_SILENCE_SECONDS
        )

    def at_side_end(self) -> None:
        """
        Act on a long silence: the side has ended (the one "record side" rung).

        The next side waits for a recognition (no prediction, no recent plays or record tracks
        carried over), and a predicted track still waiting for its confirmation is confirmed when
        it is the side's last track (_confirm_at_side_end).
        """
        if self.recent_plays and self.segment.gap.in_gap and self._side_ended():
            self.recent_plays.clear()  # the next side does not confirm this one
        if self.previous_record_tracks and self.segment.gap.in_gap and self._side_ended():
            self.previous_record_tracks = ()  # the next side does not follow this one
        if (
            (waiting := self.awaiting_neighbour) is not None
            and waiting is not self.last_track_checked
            and self.segment.gap.in_gap
            and self.segment.gap.silence_seconds >= rules.RECORD_LAST_TRACK_SILENCE_SECONDS
        ):
            self.last_track_checked = waiting  # once: if it is the side's last track, confirm
            self.in_background(self._confirm_at_side_end(waiting, only_if_last=True))
        if self.awaiting_neighbour is not None and self.segment.gap.in_gap and self._side_ended():
            waiting, self.awaiting_neighbour = self.awaiting_neighbour, None
            self.in_background(self._confirm_at_side_end(waiting))
        if self.next_prediction is not None and self.segment.gap.in_gap and self._side_ended():
            self.record_epoch += 1
            self.logger.info(
                "RECORD CONTEXT: %.0fs of silence, the side ended: no prediction of %s %s",
                self.segment.gap.silence_seconds,
                self.next_prediction.position,
                self.next_prediction.title,
            )
            self.next_prediction = None
            if self.shown_in_silence is not None:
                self.shown_in_silence = None
                self.play.withdraw_shown_track("the side ended")

    def full_collection_silence(self) -> float:
        """
        Return how long the current silence must last for a full garbage collection (quiet_gc.py).

        Short after the side's last track (the side has ended), else the side's end, with or
        without a record: a gap of 12-25 s within a side, a needle move or a record change would
        get the pause at the next track's start (issue #5, 2026-12-29: 12 s without a record).
        """
        if self.side_end_epoch == self.record_epoch and self.engine.passage is None:
            return rules.FULL_GC_AFTER_LAST_TRACK_SECONDS
        return rules.RECORD_SIDE_END_SILENCE_SECONDS

    def show_waiting_prediction(self) -> bool:
        """
        After WITHDRAW_AFTER_SILENCE_SECONDS: show the track predicted to follow, if any.

        A soft intro can count as silence for 20 s or more (Roger Whittaker's Dirty Old Town):
        the track that follows on the record is then a better guess than the source's
        placeholder. Only shown: no passage, nothing on the Played page, nothing learned; the
        music resuming applies the prediction as usual, the side's end withdraws it.
        """
        if (track := self.next_prediction) is None:
            return False
        report = self._display({"artist": track.artist, "title": track.title, "uri": None}, track)
        report[rules.PREDICTED] = True
        report["elapsed_seconds"] = 0.0
        if (played := self.played_length(track)) is not None:
            report["playback_duration_seconds"] = played
        if self.play.show_between_passages(report):
            self.shown_in_silence = track
            self.logger.info(
                "RECORD CONTEXT: %.0fs of silence: showing the next track %s %s - %s until the "
                "music resumes or the side ends",
                self.segment.gap.silence_seconds,
                track.position,
                report.get("artist"),
                track.title,
            )
        return True

    async def check_prediction(
        self, passage: Passage, pcm: bytes, query: Fingerprints, window_end: float
    ) -> None:
        """
        Ask the service whether a predicted track plays (check_predictions, e.g. Shazam).

        A play confirmed by its length alone is learned under the record's name, and later local
        hits only show it is the same audio again: a wrong first prediction (a skipped track,
        another pressing's order) would stay (user, 2026-12-10). So with a free service every
        prediction is heard, asked again up to PREDICTION_CHECKS times while there is no answer.
        A hit identifies the passage as usual; an answer that is not on the side playing needs a
        second agreeing answer first (Song.holds_back, contradicts). No answer leaves the length
        rule at the gap. A local candidate still postpones the check, as for any unknown track.
        """
        if (
            not self.check_predictions
            or passage.prediction_checks >= rules.PREDICTION_CHECKS
            or self.service.audd_wait_reason(passage) is not None
        ):
            self.logger.debug(
                "AudD skipped (passage %s): predicted from the record", passage.short_id
            )
            return
        if await self.song.postpones_service(passage):
            return
        passage.prediction_checked = True
        passage.prediction_checks += 1
        predicted = passage.prediction
        assert predicted is not None  # checked by the caller
        self.logger.info(
            "RECORD CONTEXT: checking predicted %s %s with AudD (check %d/%d, passage %s)",
            predicted.position,
            predicted.title,
            passage.prediction_checks,
            rules.PREDICTION_CHECKS,
            passage.short_id,
        )
        await self.song.recognize_with_audd(passage, pcm, query, window_end)
        if self.is_current(passage) and passage.prediction is not None:
            self.logger.info(
                "RECORD CONTEXT: AudD did not name %s %s; its length decides at the gap "
                "(passage %s)",
                predicted.position,
                predicted.title,
                passage.short_id,
            )

    @staticmethod
    def keep_verify_sample(passage: Passage, pcm: bytes, window_end: float, *, full: bool) -> None:
        """Keep a predicted passage's first full window past the intro, for a misfit length."""
        if (
            full
            and passage.prediction is not None
            and passage.verify_sample is None
            and window_end >= rules.AUDD_FIRST_ATTEMPT_SECONDS
        ):
            passage.verify_sample = (window_end, bytes(pcm))

    @staticmethod
    def played_length(track: CollectionTrack) -> float | None:
        """
        Return a collection track's length on the record (Discogs' nominal length, unscaled).

        Not scaled by the AudD speed calibration: that is the speed at which AudD finds an upload
        of a song, not the turntable's (2026-12-10: +1.1 % learned on a fresh provider, -1.6 % the
        day before, while the same tracks played exactly as long as on 21 Nov). A turntable's
        real deviation is ~1-2 %, a few seconds of a song, within the tolerances.
        """
        if not positive_number(track.duration_seconds):
            return None
        return float(track.duration_seconds)

    def played_its_length(
        self, track: CollectionTrack, played: float, known: tuple[float, bool] | None
    ) -> bool:
        """
        Return whether a play reached the track's end: measured > Discogs > service length.

        The service's length is often another edit's (2026-12-10, Al Stewart "Time Passages":
        264 s played on the compilation, Shazam's version shorter): a longer play counts. With no
        length at all, a play of NEIGHBOUR_MIN_SECONDS counts (the karaoke C1 had none): the next
        track is then shown, and learned only once a second sign confirms it.
        """
        if known is not None and known[1]:
            return self._ended_at(played, known[0], measured=True)
        if (nominal := self.played_length(track)) is not None:
            return self._ended_at(played, nominal, measured=False)
        if known is None:
            return played >= rules.NEIGHBOUR_MIN_SECONDS
        # a compilation's edits often fade sooner (2026-12-10 side C: 184 s played of Shazam's
        # 203 s, 215 of 224, 291 of 313): up to SERVICE_LENGTH_SHORTER_FRACTION shorter counts
        early = max(
            rules.RECORD_NOMINAL_EARLY_SECONDS, known[0] * rules.SERVICE_LENGTH_SHORTER_FRACTION
        )
        return played - known[0] >= -early

    @staticmethod
    def _ended_at(played: float, expected: float, *, measured: bool) -> bool:
        """Return whether a play of this length reached the end of a track of that length."""
        early = (
            rules.RECORD_LENGTH_TOLERANCE_SECONDS
            if measured
            else rules.RECORD_NOMINAL_EARLY_SECONDS
        )
        return -early <= played - expected <= rules.RECORD_LENGTH_TOLERANCE_SECONDS

    @staticmethod
    def _display(metadata: dict[str, Any], track: CollectionTrack) -> dict[str, Any]:
        """
        Return metadata with the names, album and cover of the user's record (user, 2026-12-10).

        Discogs writes names as they are printed on the record. A compilation track without its
        own artist on Discogs gets the release artist ("Various"): then the known artist stays.
        A side from the play history whose play had no album keeps the current album.
        """
        shown = dict(metadata)
        if artist_key(track.artist) not in {"", "various"}:
            shown["artist"] = track.artist
        shown["title"] = track.title
        if track.release_title:
            shown["album"] = track.release_title
        if track.cover_url:
            shown["artwork"] = track.cover_url
        return shown

    async def contradicts(
        self, passage: Passage, hit: dict[str, Any], by: str | None = None
    ) -> bool:
        """
        Return whether a service answer (or a weak local match, `by` names it) contradicts the prediction.

        An answer that names a song not on the side being played (not on the record, or on
        another side) contradicts the record: Song.holds_back then waits for a second answer
        naming the same song, while the prediction stays shown and the service is asked again
        (check_prediction). The predicted track itself, or another track of its side (a skipped
        track), does not; nor does any answer while the record was only guessed.
        """
        predicted, records = passage.prediction, self.collection
        if predicted is None or records is None:
            return False
        if predicted.guessed:
            # a guessed record may be the wrong one: the answer may be right, unless every
            # guessed record predicts this track (box sets hold the album in the same order)
            agreed = getattr(records, "guess_agreed", None)
            if agreed is None or not agreed(predicted):
                return False
        # found on the record as attach_record finds it: by name, else by a similar title
        title, length = str(hit.get("title") or ""), hit.get("duration_seconds")
        found = [
            track
            for track in await records.in_collection(
                str(hit.get("artist") or ""),
                title,
                float(length) if isinstance(length, int | float) and length > 0 else None,
            )
            if track.release_id == predicted.release_id
        ] or await records.on_record(predicted.release_id, title)
        if not self.is_current(passage):
            return True  # moved on: the answer is for nothing now
        if any(track.side == predicted.side for track in found):
            return False  # the predicted track, or another track of the side playing
        self.logger.info(
            "RECORD CONTEXT: %s names %s, which is not on side %s of %s: one answer does not "
            "replace the predicted %s %s; asking again (passage %s)",
            by or self.service.service_name,
            describe(hit),
            predicted.side or "-",
            predicted.release_title,
            predicted.position,
            predicted.title,
            passage.short_id,
        )
        return True

    async def names_next_track(self, passage: Passage, hit: dict[str, Any]) -> bool:
        """
        Return whether an answer names the track that follows the passage's track on its record.

        A length check's answer for the next song needs a second one (applause sounds like
        another track); the record's own next track is backed by the record: one is enough
        (Live In Paris B3 -> B4 2026-12-23: Careless Whisper named once, then a junk answer for
        the transition, cost a minute). Not for a guessed record.
        """
        records = self.collection
        if records is None:
            return False
        title = str(hit.get("title") or "")
        for track in passage.record_tracks:
            if track.guessed:
                continue
            following = await records.following(track)
            if following is not None and similar_title(title, following.title):
                return True
        return False

    async def length_on_records(self, hit: dict[str, Any]) -> float | None:
        """
        Return the longest length on the user's records of the song an answer names, or None.

        None when it is on none of them, or one of its tracks there has no length (unknown).
        Only the user's own records count, whose Discogs lengths are the truth (not a guessed
        record, not a side of the play history). Unscaled, as played_length.
        """
        records = self.collection
        if records is None:
            return None
        title, length = str(hit.get("title") or ""), hit.get("duration_seconds")
        found = [
            track
            for track in await records.in_collection(
                str(hit.get("artist") or ""),
                title,
                float(length) if isinstance(length, int | float) and length > 0 else None,
            )
            if not track.guessed and not track.from_history
        ]
        lengths = [self.played_length(track) for track in found]
        if not lengths or any(value is None for value in lengths):
            return None
        return max(value for value in lengths if value is not None)

    async def on_playing_record(self, hit: dict[str, Any]) -> CollectionTrack | None:
        """
        Return the track of the record playing that a service answer names, or None.

        The record playing is the one identified last (record_release); found as attach_record
        finds a track, by name or else by a similar title on that record. A guessed record does
        not count: it was found from the services' own names.
        """
        records, release = self.collection, self.record_release
        if records is None or release is None:
            return None
        title, length = str(hit.get("title") or ""), hit.get("duration_seconds")
        found = [
            track
            for track in await records.in_collection(
                str(hit.get("artist") or ""),
                title,
                float(length) if isinstance(length, int | float) and length > 0 else None,
            )
            if track.release_id == release
        ] or await records.on_record(release, title)
        return next((track for track in found if not track.guessed), None)

    async def spanned_prediction(
        self, passage: Passage, hit: dict[str, Any], window_end: float
    ) -> dict[str, Any]:
        """
        Return the answer, or the predicted track when the answer spans it (a hidden track).

        A service sometimes knows a side's last tracks as one: Shazam's "O (Hidden Track)", 467 s
        = B4.1 Fly On 227 s + B4.2 silence 151 s + B4.3 O 84 s (Coldplay, Ghost Stories,
        2026-12-11; Fly On was shown and learned as O). An answer naming a later track of the
        predicted track's side, whose song starts with the passage and whose length is the
        record's from the predicted track up to that track, names the predicted track.
        """
        predicted, records = passage.prediction, self.collection
        length, timecode = hit.get("duration_seconds"), hit_timecode(hit)
        if (
            predicted is None
            or records is None
            or predicted.guessed
            or not positive_number(length)
            or timecode is None
            or same_song(hit, {"artist": predicted.artist, "title": predicted.title})
            or abs(window_end - timecode + passage.intro_seconds)
            > rules.CONTINUATION_TOLERANCE_SECONDS
        ):
            return hit
        named = [
            track
            for track in await records.on_record(predicted.release_id, str(hit.get("title") or ""))
            if track.side == predicted.side and track.track_index > predicted.track_index
        ]
        if not named:
            return hit
        total = 0.0
        track: CollectionTrack | None = predicted
        while track is not None and track.track_index <= named[0].track_index:
            if (played := self.played_length(track)) is None:
                return hit
            total += played
            track = await records.following(track)
        if abs(total - float(length)) > rules.RECORD_LENGTH_TOLERANCE_SECONDS:
            return hit
        self.logger.info(
            "RECORD CONTEXT: %s names %s (%.0fs), which spans %s %s up to %s %s on %s: "
            "taken as %s %s (passage %s)",
            self.service.service_name,
            describe(hit),
            float(length),
            predicted.position,
            predicted.title,
            named[0].position,
            named[0].title,
            predicted.release_title,
            predicted.position,
            predicted.title,
            passage.short_id,
        )
        taken = {
            key: value
            for key, value in hit.items()
            if key not in {"isrc", "apple_music_id", "spotify_id", "deezer_id", "uri", "song_link"}
        }
        taken.update(
            artist=predicted.artist or hit.get("artist"),
            title=predicted.title,
            duration_seconds=self.played_length(predicted),
        )
        return taken

    def past_record_length(self, passage: Passage) -> None:
        """
        Drop a prediction that plays well past its length on the record: recognize it instead.

        A predicted passage gets no soft boundary at the record's nominal length (it can be
        wrong, 2026-12-10); past it by RECORD_LENGTH_TOLERANCE_SECONDS the prediction goes and
        the passage is recognized as any unknown one (the service is asked at once).
        """
        assert passage.track_end_at is not None  # checked by Segment.past_track_end
        if passage.seconds < passage.track_end_at + rules.RECORD_LENGTH_TOLERANCE_SECONDS:
            return
        predicted, passage.prediction = passage.prediction, None
        assert predicted is not None  # checked by Segment.at_track_end
        passage.record_tracks = ()
        passage.verify_sample = None
        self.timeline.forget_end(passage)
        self.service.ask_by(passage, passage.seconds)
        self.logger.info(
            "RECORD CONTEXT: predicted %s %s - %s is still playing after %.0fs, longer than on "
            "the record: prediction dropped, recognizing it (passage %s)",
            predicted.position,
            predicted.artist,
            predicted.title,
            passage.seconds,
            passage.short_id,
        )

    def prediction_contradicted(
        self, passage: Passage, via: str, metadata: dict[str, Any]
    ) -> CollectionTrack | None:
        """
        Drop the passage's prediction: another song was identified; return the prediction.

        The predicted track is kept as contradicted (attach_record weighs it) and its end,
        which came from the record, goes.
        """
        if (predicted := passage.prediction) is None:
            return None
        passage.prediction = None
        passage.contradicted = predicted
        passage.verify_sample = None
        self.timeline.forget_end(passage)  # the predicted track's end, not this one's
        self.logger.info(
            "RECORD CONTEXT: %s %s - %s was predicted; %s identified %s (passage %s)",
            predicted.position,
            predicted.artist,
            predicted.title,
            via,
            describe(metadata),
            passage.short_id,
        )
        return predicted

    def close_at_gap(self, passage: Passage, level: float, chunk_seconds: float) -> None:
        """
        Start a new moment after a gap closed passage, and judge the record context at the gap.

        A late prediction for an older moment is discarded (record_epoch); a predicted track
        that waited for its neighbour and got another passage instead stays unconfirmed.
        """
        self.record_epoch += 1
        self.next_prediction = None
        self.quiet_ending = None
        if (waiting := self.awaiting_neighbour) is not None and waiting.passage is not passage:
            self.awaiting_neighbour = None
            self.play.play_outcome(waiting.passage.id, outcome=OUTCOME_NOT_CONFIRMED)
            self.logger.info(
                "RECORD CONTEXT: %s %s not confirmed: the next passage was not recognized as the "
                "track after it; nothing learned (passage %s)",
                waiting.track.position,
                waiting.track.title,
                waiting.passage.short_id,
            )
        self.record_context_at_gap(passage, level, chunk_seconds)

    def close_without_gap(self, passage: Passage) -> None:
        """
        Start a new moment after a soft boundary (no gap): recent plays are not looked back across.

        Only the play that just ended is kept when its name is in doubt and on a record: the next
        track on that record confirms it (_confirm_backwards), as after a real gap (2026-12-25,
        Live In Paris A1: Everything She Wants named once, its checks unanswered, I'm Your Man
        followed without a gap).
        """
        self.record_epoch += 1
        self.recent_plays.clear()  # no real gap: not looked back across
        self.next_prediction = None
        self.quiet_ending = None
        if (
            self.collection is not None
            and passage.identified
            and passage.title_doubted
            and passage.record_tracks
        ):
            self._remember_recent(passage, passage.seconds)

    def predict_after_track_end(self, passage: Passage) -> None:
        """After a soft boundary: the previous track ran its length, so what follows it comes next."""
        if self.collection is not None and (passage.prediction or passage.record_tracks):
            tracks = (passage.prediction,) if passage.prediction else passage.record_tracks
            self.in_background(
                self.prepare_prediction(tracks, None, self.record_epoch, passage.short_id)
            )

    def apply_waiting_prediction(self, passage: Passage) -> None:
        """
        Apply the prediction prepared during the gap to the passage that just opened.

        Or, after a track that ended before its length on the record, the track that follows it
        when the silence lasted about as long as what was left of it: its ending was only quiet
        (2026-12-26, Love Over Gold: 346 s of 376 s, silence until 375 s; in the recordings since
        2026-12-10, within RECORD_LENGTH_TOLERANCE_SECONDS: 8 such tracks predicted right, none
        wrong; at 15 s one needle lift followed by a restarted side would have been predicted).
        """
        self.shown_in_silence = None
        ending, self.quiet_ending = self.quiet_ending, None
        if (prediction := self.next_prediction) is not None:
            self.next_prediction = None
            self.apply_prediction(passage, prediction)
            return
        if ending is None or ending[0] != self.record_epoch:
            return
        _, track, left = ending
        silence = passage.opened_at - self.segment.last_close_at
        silence += self.segment.gap.settings.min_gap_seconds  # the passage closed that late
        if abs(silence - left) > rules.RECORD_LENGTH_TOLERANCE_SECONDS:
            self.logger.info(
                "RECORD CONTEXT: the music resumed after %.0fs of silence, %.0fs were left of the "
                "previous track: not a quiet ending, no prediction (passage %s)",
                silence,
                left,
                passage.short_id,
            )
            return
        self.logger.info(
            "RECORD CONTEXT: the music resumed after %.0fs of silence, %.0fs were left of the "
            "previous track: a quiet ending, so %s %s follows (passage %s)",
            silence,
            left,
            track.position,
            track.title,
            passage.short_id,
        )
        self.apply_prediction(passage, track)

    def record_context_at_gap(self, passage: Passage, level: float, chunk_seconds: float) -> None:
        """At a real gap: confirm a predicted passage, or predict what follows an identified one."""
        if self.collection is None or level <= rules.DROPOUT_DBFS:
            self.recent_plays.clear()
            self.previous_record_tracks = ()
            return  # digital zeros: the source stopped, not the end of a track
        self.previous_record_tracks = passage.record_tracks
        song_end = passage.seconds - (self.segment.gap.silence_seconds - chunk_seconds)
        self._remember_recent(passage, song_end + passage.intro_seconds)
        if (predicted := passage.prediction) is not None and not passage.identified:
            song_end += passage.intro_seconds  # the song began in the quiet before the passage
            expected = self.played_length(predicted)
            if predicted.guessed:
                # a record guessed from a search (guess.py): its length alone confirms nothing;
                # one recognition decides, as for a prediction that ended at another length
                self.logger.info(
                    "RECORD GUESS: predicted %s %s - %s on the guessed record %s ended after "
                    "%.0fs: confirmed only by a recognition (passage %s)",
                    predicted.position,
                    predicted.artist,
                    predicted.title,
                    predicted.release_title,
                    song_end,
                    passage.short_id,
                )
                expected = -1.0  # never "ended at its length" below
            elif expected is None and song_end >= rules.NEIGHBOUR_MIN_SECONDS:
                windows, holes = self.memory.take_early_windows(passage)
                self.awaiting_neighbour = AwaitingNeighbour(
                    passage, predicted, (windows, holes), song_end, self.segment.gap.silence_dbfs
                )
                self.logger.info(
                    "RECORD CONTEXT: %s %s has no length on the record: learned once the next "
                    "passage is recognized as the track after it (passage %s)",
                    predicted.position,
                    predicted.title,
                    passage.short_id,
                )
                return
            if (
                expected is not None
                and expected >= 0
                and self._ended_at(song_end, expected, measured=False)
            ):
                windows, holes = self.memory.take_early_windows(passage)
                self.in_background(
                    self._learn_prediction(
                        passage,
                        predicted,
                        kept=(windows, holes),
                        song_end=song_end,
                        threshold=self.segment.gap.silence_dbfs,
                        epoch=self.record_epoch,
                    )
                )
            else:
                if not predicted.guessed:
                    self.logger.info(
                        "RECORD CONTEXT: predicted %s %s - %s ended after %.0fs, its length on "
                        "the record is %s: not confirmed by its length (passage %s)",
                        predicted.position,
                        predicted.artist,
                        predicted.title,
                        song_end,
                        f"{expected:.0f}s" if expected is not None else "unknown",
                        passage.short_id,
                    )
                windows, holes = self.memory.take_early_windows(passage)
                sample, passage.verify_sample = passage.verify_sample, None
                if predicted.guessed and passage.prediction_checked:
                    sample = None  # the service was asked during the passage: not twice
                self.in_background(
                    self._confirm_otherwise(
                        passage,
                        predicted,
                        kept=(windows, holes),
                        song_end=song_end,
                        threshold=self.segment.gap.silence_dbfs,
                        epoch=self.record_epoch,
                        sample=sample,
                    )
                )
            return
        if not passage.identified or not passage.record_tracks or passage.song_start_at is None:
            return
        length = song_end - passage.song_start_at
        known = None
        if passage.track_end_at is not None:
            known = (
                passage.track_end_at - passage.song_start_at,
                length_measured(passage.metadata),
            )
        self.in_background(
            self.prepare_prediction(
                passage.record_tracks, (length, known), self.record_epoch, passage.short_id
            )
        )

    async def prepare_prediction(
        self,
        tracks: tuple[CollectionTrack, ...],
        ended: tuple[float, tuple[float, bool] | None] | None,
        epoch: int,
        source_id: str,
    ) -> None:
        """
        Find what follows these tracks on the record and show it when the next passage starts.

        ended: (played length, length known otherwise) of a passage that ended in a real gap;
        only tracks that played their length on the record count. None: no length check (a
        soft boundary or a confirmed prediction, both at the track's length already).
        """
        records = self.collection
        if records is None:
            return
        try:
            following = await self._following(records, tracks, ended, source_id, epoch)
            shown = None if following is None else await records.for_display(following)
            if following is not None and shown is None:
                self.logger.info(
                    "RECORD CONTEXT: Discogs could not be reached to show %s: no prediction",
                    following.title,
                )
            if shown is None or epoch != self.record_epoch or self.engine.stopped:
                return  # nothing to show, or a later boundary (or the side's end) came first
            passage = self.engine.passage
            if passage is None:
                if self._side_ended():
                    return
                self.next_prediction = shown
                self.logger.info(
                    "RECORD CONTEXT: next on the record is %s %s - %s (shown when the music "
                    "resumes)",
                    shown.position,
                    shown.artist,
                    shown.title,
                )
            elif (
                passage.record_epoch == epoch
                and not passage.identified
                and passage.prediction is None
            ):
                self.apply_prediction(passage, shown)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("Record context failed (passage %s)", source_id)

    async def _following(
        self,
        records: RecordSource,
        tracks: tuple[CollectionTrack, ...],
        ended: tuple[float, tuple[float, bool] | None] | None,
        source_id: str,
        epoch: int,
    ) -> CollectionTrack | None:
        """Return the one track that follows these on the record, or None (logged why)."""
        fitting = list(tracks)
        if ended is not None:
            length, known = ended
            fitting = [track for track in tracks if self.played_its_length(track, length, known)]
            if not fitting:
                self.logger.info(
                    "RECORD CONTEXT: %s ended after %.0fs, not at its length on the record: "
                    "no prediction (passage %s)",
                    tracks[0].title,
                    length,
                    source_id,
                )
                await self._wait_for_quiet_ending(records, tracks, ended, source_id, epoch)
                return None
        following = [await self._next_music(records, track) for track in fitting]
        nexts = [track for track in following if track is not None]
        if len(nexts) < len(following):
            if epoch == self.record_epoch:
                self.side_end_epoch = epoch  # the side's end: a long silence follows
            self.logger.info(
                "RECORD CONTEXT: %s %s was the last track of the side: the next side waits "
                "for a recognition (passage %s)",
                fitting[0].position,
                fitting[0].title,
                source_id,
            )
            return None
        if len({title_key(track.title) for track in nexts}) != 1:
            self.logger.info(
                "RECORD CONTEXT: the records in the collection disagree on what follows %s: "
                "no prediction (passage %s)",
                fitting[0].title,
                source_id,
            )
            return None
        return nexts[0]

    async def _wait_for_quiet_ending(
        self,
        records: RecordSource,
        tracks: tuple[CollectionTrack, ...],
        ended: tuple[float, tuple[float, bool] | None],
        source_id: str,
        epoch: int,
    ) -> None:
        """
        Keep what follows a track that ended before its length, in case its ending was quiet.

        Only with a length from the record or measured here (a service's length is often another
        edit's), only before that length, and only when the records agree on what follows.
        """
        played, known = ended
        waits: list[tuple[CollectionTrack, float]] = []
        for track in tracks:
            expected = known[0] if known is not None and known[1] else self.played_length(track)
            if expected is None or played >= expected:
                return
            if (following := await self._next_music(records, track)) is None:
                return  # the side's last track, or what follows is not known
            waits.append((following, expected - played))
        if not waits or len({title_key(track.title) for track, _ in waits}) != 1:
            return
        following, left = waits[0]
        shown = await records.for_display(following)
        if shown is None or epoch != self.record_epoch:
            return
        self.quiet_ending = (epoch, shown, left)
        self.logger.info(
            "RECORD CONTEXT: %.0fs of %s were left on the record: if the music resumes about "
            "that much later (a quiet ending), %s %s follows (passage %s)",
            left,
            tracks[0].title,
            shown.position,
            shown.title,
            source_id,
        )

    @staticmethod
    async def _next_music(records: RecordSource, track: CollectionTrack) -> CollectionTrack | None:
        """
        Return the next track on the side that is music: Discogs lists a silent stretch as a track.

        Ghost Stories B4.2 "(silence)" (151 s before the hidden B4.3, 2026-12-11) would have been
        shown as the next track.
        """
        following = await records.following(track)
        while following is not None and SILENCE_TITLE.fullmatch(following.title):
            following = await records.following(following)
        return following

    def apply_prediction(self, passage: Passage, track: CollectionTrack) -> None:
        """Show the predicted track for a passage that has just started (not identified yet)."""
        passage.prediction = track
        passage.record_tracks = (track,)
        # after a gap the song starts with the passage; a soft boundary opens it a guard late
        song_start = (
            -passage.intro_seconds if passage.after_gap else -float(rules.TRACK_END_GUARD_SECONDS)
        )
        played = self.played_length(track)
        report = self._display({"artist": track.artist, "title": track.title, "uri": None}, track)
        report[rules.PREDICTED] = True
        report["elapsed_seconds"] = max(0.0, passage.seconds - song_start)
        if played is not None:
            self.timeline.end_at(passage, song_start + played)
            report["playback_duration_seconds"] = played
        if not self.play.show(passage, report):
            return
        self.play.note_how(passage, "Discogs", OUTCOME_PREDICTED)
        self.logger.info(
            "RECORD CONTEXT: predicted %s %s - %s on %s (passage %s; not confirmed yet, no AudD)",
            track.position,
            report.get("artist"),
            track.title,
            track.release_title,
            passage.short_id,
        )

    async def attach_record(  # noqa: C901, PLR0911, PLR0912, PLR0915 - guarded after each await
        self, passage: Passage, predicted: CollectionTrack | None
    ) -> None:
        """Find an identified passage's track in the collection; show the record's names."""
        records = self.collection
        metadata = passage.metadata
        if records is None or metadata is None:
            return
        try:
            linked = metadata.get(DISCOGS_RELEASE_ID), metadata.get(DISCOGS_POSITION)
            track = None
            if isinstance(linked[0], int) and isinstance(linked[1], str):
                # linked on the page, or found on the record after an earlier play (see below)
                track = await records.track_at(linked[0], linked[1])
            length = metadata.get("duration_seconds")
            candidates = await records.candidates(
                str(metadata.get("artist") or ""),
                str(metadata.get("title") or ""),
                float(length) if isinstance(length, int | float) and length > 0 else None,
            )
            if track is not None:
                # a link decides alone only for a track on one record: a track that is also on
                # another record keeps both, and the play order decides (2026-12-12, Jim Croce:
                # every shared track was placed on the linked record while the other one played)
                candidates = [track] + [t for t in candidates if t.release_id != track.release_id]
            if not self.is_current(passage):
                return
            preferred = [predicted.release_id] if predicted is not None else []
            if self.record_release is not None and self.record_release not in preferred:
                preferred.append(self.record_release)
            if any(not t.from_history for t in candidates):
                # a record found beats a side from the play history in context (only a fallback)
                preferred = [r for r in preferred if not from_play_history(r)]
            if same := [track for track in candidates if track.release_id in preferred]:
                candidates = same  # the record in context decides between records
            else:
                # the record that plays, by a similar title ("Father Figure - Live") or another
                # act's name for the same title (a cover on a compilation)
                for release_id in preferred:
                    if on_record := await records.on_record(
                        release_id, str(metadata.get("title") or "")
                    ):
                        candidates = on_record
                        break
                else:
                    if any(not from_play_history(r) for r in preferred):
                        # a record plays (predicted, or in context): a side from the play
                        # history is only the fallback without one. The name stays off any
                        # record: it may be this record's track under another name, placed
                        # afterwards (Roger Whittaker A6 "Early In The Morning" named "Early
                        # One Morning", 2026-12-24: a needle drop's side predicted A5 in A7)
                        candidates = [t for t in candidates if not t.from_history]
                if not self.is_current(passage):
                    return
            candidates = await self._in_play_order(records, candidates, passage.short_id)
            if len(candidates) > 1 and len({t.release_id for t in candidates}) == 1:
                # one record holds the song twice (a reprise): the side start picks the place
                candidates = await self._side_openers(records, candidates, passage)
            if not self.is_current(passage):
                return
            passage.record_tracks = tuple(candidates)
            self._confirm_by_neighbour(candidates)
            if not candidates:
                self.logger.debug("RECORD CONTEXT: %s is not in the collection", describe(metadata))
                return
            self.logger.info(
                "RECORD CONTEXT: %s is %s (passage %s)",
                describe(metadata),
                ", ".join(
                    f"{t.position} on {t.release_title} [{t.release_id}]" for t in candidates
                ),
                passage.short_id,
            )
            decided = len({track.release_id for track in candidates}) == 1
            if decided:
                chosen: CollectionTrack | None = candidates[0]
                self.record_release = candidates[0].release_id
                await self._take_record_name(passage, candidates[0])
                if not self.is_current(passage):
                    return
                if not candidates[0].guessed:  # nothing renamed backwards from a guess
                    await self._confirm_backwards(records, candidates[0], passage.short_id)
            else:
                # only shown: the records stay open for the play order and the length at the end
                # (no prediction, no link, nothing in the play history from a guess)
                chosen = await self._shown_of_several(records, candidates, track, passage)
            if chosen is None or not self.is_current(passage):
                return
            shown = await records.for_display(chosen)
            if (
                shown is None
                or not self.is_current(passage)
                or self.play.shown_passage_id != passage.id
                or passage.metadata is not metadata
            ):
                return
            if (
                decided
                # no end yet, or only the moment to ask about a song with no length at all
                # (Timeline._check_unknown_length runs at the identification, before this)
                and (passage.track_end_at is None or passage.length_unknown)
                and passage.song_start_at is not None
                and positive_number(shown.duration_seconds)
            ):
                self.timeline.set_track_timing(
                    passage,
                    passage.song_start_at,
                    TrackLength(float(shown.duration_seconds), LENGTH_RECORD),
                )
            if not self.play.show(
                passage, self.play.report(passage, self._display(metadata, shown))
            ):
                return
            self.logger.info(
                "Reported the record's names: %s %s - %s (%s)",
                shown.position,
                shown.artist,
                shown.title,
                shown.release_title,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("Record context failed (passage %s)", passage.short_id)

    async def _take_record_name(self, passage: Passage, track: CollectionTrack) -> None:
        """
        Learn a track under its name on the record when the service added a version to it.

        2026-12-17, Long Way Down A3: Shazam named the piano intro of "Another Love" "Another Love
        (Instrumental Version)"; it was placed right, but learned under that name. Only the same
        act with a title that differs from the record's in its brackets, subtitle or spelling
        (similar_title, as the placing itself); the service's name stays an alias, so it still
        finds the track. A track already learned under the record's name gets this one merged into
        it when the passage closes (not while it still learns).
        """
        metadata = passage.metadata
        old_id = passage.track_id
        if (
            metadata is None
            or old_id is None
            or passage.merge_into is not None
            or not same_artist(track.artist, str(metadata.get("artist") or ""))
        ):
            return
        title = str(metadata.get("title") or "")
        if title_key(title) == title_key(track.title) or not similar_title(title, track.title):
            return
        other = await self.run_blocking(
            self.db.rename_track, old_id, str(metadata.get("artist") or ""), track.title
        )
        if not self.is_current(passage):
            return
        if other is not None:
            passage.merge_into = other
        # the passage knows the stored name too (checks compare later hits with it), in place:
        # the stale-result guards compare this dict by identity
        old_key = track_key(metadata)
        old_name = describe(metadata)
        metadata["title"] = track.title
        metadata[ALIASES] = sorted({*metadata.get(ALIASES, []), old_key} - {track_key(metadata)})
        self.logger.info(
            "RECORD CONTEXT: %s learned as the record names it: %s%s (passage %s)",
            old_name,
            track.title,
            "" if other is None else " (merged into that track when this play ends)",
            passage.short_id,
        )

    def merge_into_record_name(self, passage: Passage) -> None:
        """Merge a closed passage's track into the one learned under the record's name."""
        keep, drop = passage.merge_into, passage.track_id
        if keep is None or drop is None or keep == drop:
            return
        passage.merge_into = None

        async def merge() -> None:
            moved = await self.run_blocking(self.db.merge_tracks, keep, drop)
            self.logger.info(
                "RECORD CONTEXT: merged %d learned windows of %s into the track named as on the "
                "record (passage %s)",
                moved,
                describe(passage.metadata),
                passage.short_id,
            )

        self.in_background(merge())

    async def _in_play_order(
        self, records: RecordSource, candidates: list[CollectionTrack], source_id: str
    ) -> list[CollectionTrack]:
        """
        Of a track in several places, keep those where it follows the previous passage's track.

        2026-12-11, Jim Croce: B1, B2, B3 of one record are also F1, E2, F3 of another; the
        order played tells them apart, so the next track can be predicted. Also on one record
        (2026-12-29, More Dirty Dancing: the same instrumental as A1 and B8; B8 follows B7).
        """
        previous = self.previous_record_tracks
        if not previous or len(candidates) < 2:
            return candidates
        nexts = set()
        for track in previous:
            if (following := await records.following(track)) is not None:
                nexts.add((following.release_id, following.position))
        in_order = [t for t in candidates if (t.release_id, t.position) in nexts]
        if not in_order or len(in_order) == len(candidates):
            return candidates
        self.logger.info(
            "RECORD CONTEXT: %s follows %s only as %s: that record plays (passage %s)",
            in_order[0].title,
            previous[0].title,
            ", ".join(f"{t.position} on {t.release_title} [{t.release_id}]" for t in in_order),
            source_id,
        )
        return in_order

    async def _side_openers(
        self, records: RecordSource, candidates: list[CollectionTrack], passage: Passage
    ) -> list[CollectionTrack]:
        """
        Of a track in several places, keep those that open a side when the side just started.

        SIDE_START_MAX_INTO_SONG_SECONDS: the song started at most that far before the passage.
        """
        if (
            passage.opens_side
            and passage.song_start_at is not None
            and passage.song_start_at >= -rules.SIDE_START_MAX_INTO_SONG_SECONDS
        ):
            firsts = [track for track in candidates if await records.preceding(track) is None]
            if firsts and len(firsts) < len(candidates):
                return firsts
        return candidates

    async def _shown_of_several(
        self,
        records: RecordSource,
        candidates: list[CollectionTrack],
        linked: CollectionTrack | None,
        passage: Passage,
    ) -> CollectionTrack | None:
        """
        Of a track still on several records, return the one to show, or None.

        Used when neither the play order nor the record in context decided. A track that opens a
        side: the record where it is the first track of a side (SIDE_START_MAX_INTO_SONG_SECONDS).
        Else the record played most (user, 2026-12-12: most likely the one on the turntable); on a
        tie (or without plays) the linked record; else None: nothing is shown from a record.
        """
        reason = ""
        if len(firsts := await self._side_openers(records, candidates, passage)) < len(candidates):
            candidates, reason = firsts, "the first track of a side, the side just started"
        counts = await records.play_counts(candidates)
        most = max(counts.values(), default=0)
        top = {release for release, count in counts.items() if count == most}
        if len({track.release_id for track in candidates}) == 1:
            pass  # the side start decided
        elif most and len(top) == 1:
            # guessed records (guess.py) count how common they are (Discogs owners, MusicBrainz
            # editions), not plays
            most_text = (
                f"the most common guess, {most}x"
                if candidates[0].guessed
                else f"played most, {most}x"
            )
            reason = f"{reason}, {most_text}" if reason else most_text
        elif linked is not None and linked.release_id in top:
            top = {linked.release_id}
            reason = f"{reason}, linked" if reason else "linked"
        else:
            return None
        chosen = next(track for track in candidates if track.release_id in top)
        self.logger.info(
            "RECORD CONTEXT: %s is on %d records; shown from %s [%s] (%s); the order played or "
            "the length decides later (passage %s)",
            chosen.title,
            len({track.release_id for track in passage.record_tracks}),
            chosen.release_title,
            chosen.release_id,
            reason,
            passage.short_id,
        )
        return chosen

    async def _confirm_otherwise(  # noqa: PLR0913 - one closed passage's whole state
        self,
        passage: Passage,
        predicted: CollectionTrack,
        *,
        kept: tuple[list[tuple[float, Fingerprints]], dict[float, int]],
        song_end: float,
        threshold: float,
        epoch: int,
        sample: tuple[float, bytes] | None,
    ) -> None:
        """
        Confirm a predicted play that ended at another length: ask once, else compare plays.

        See UNCONFIRMED_SAME_AUDIO_VOTES for the rules (user, 2026-12-10).
        """
        records = self.collection
        if records is None:
            return
        try:
            hit = await self._ask_once(passage, predicted, sample)
            if hit is not None:
                await self._learn_what_was_heard(
                    passage,
                    predicted,
                    hit,
                    kept=kept,
                    song_end=song_end,
                    threshold=threshold,
                    epoch=epoch,
                )
                return
            await self._compare_with_last_play(
                passage, predicted, kept=kept, song_end=song_end, threshold=threshold, epoch=epoch
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception(
                "Could not confirm the predicted track (passage %s)", passage.short_id
            )

    async def _ask_once(
        self, passage: Passage, predicted: CollectionTrack, sample: tuple[float, bytes] | None
    ) -> dict[str, Any] | None:
        """Send a closed predicted passage's sample to AudD once; return a hit or None."""
        if self.service.audd is None or sample is None:
            return None
        if self.service.backing_off:
            self.logger.info(
                "RECORD CONTEXT: AudD is in error backoff: %s %s not asked (passage %s)",
                predicted.position,
                predicted.title,
                passage.short_id,
            )
            return None
        window_end, pcm = sample
        speed = self.service.attempt_speed(1)
        self.service.count_attempt(passage)
        self.logger.info(
            "RECORD CONTEXT: asking AudD once whether %s %s played (sample %.0f-%.0fs at "
            "%+.1f%%, passage %s)",
            predicted.position,
            predicted.title,
            window_end - rules.SAMPLE_SECONDS,
            window_end,
            speed,
            passage.short_id,
        )
        answer = await self.service.send(passage, pcm, window_end, speed)
        if isinstance(answer, ServiceFailed):
            return None
        if isinstance(answer, NoMatch):
            self.logger.info(
                "RECORD CONTEXT: AudD: no match (%s) for %s %s (passage %s)",
                answer.reason,
                predicted.position,
                predicted.title,
                passage.short_id,
            )
            return None
        return answer

    async def _learn_what_was_heard(  # noqa: PLR0913 - one closed passage's whole state
        self,
        passage: Passage,
        predicted: CollectionTrack,
        hit: dict[str, Any],
        *,
        kept: tuple[list[tuple[float, Fingerprints]], dict[float, int]],
        song_end: float,
        threshold: float,
        epoch: int,
    ) -> None:
        """Learn a closed predicted passage as what AudD heard: the predicted track or another."""
        records = self.collection
        assert records is not None  # checked by the caller
        title = str(hit.get("title") or "")
        on_record = [
            track
            for track in await records.candidates(str(hit.get("artist") or ""), title)
            if track.release_id == predicted.release_id
        ] or await records.on_record(predicted.release_id, title)
        heard = next(
            (t for t in on_record if t.track_index == predicted.track_index),
            on_record[0] if on_record else None,
        )
        if heard is not None:
            self.logger.info(
                "RECORD CONTEXT: AudD heard %s; %s %s - %s on the record (passage %s)",
                describe(hit),
                heard.position,
                heard.artist,
                heard.title,
                passage.short_id,
            )
            await records.keep_unconfirmed(predicted, None)
            await self._learn_prediction(
                passage, heard, kept=kept, song_end=song_end, threshold=threshold, epoch=epoch
            )
            return
        # not on this record: the prediction was wrong; learn it under AudD's name
        self.logger.info(
            "RECORD CONTEXT: AudD heard %s, not %s %s on this record (passage %s)",
            describe(hit),
            predicted.position,
            predicted.title,
            passage.short_id,
        )
        windows, holes = kept
        track_id = await self.run_blocking(self.db.upsert_track, hit)
        self.play.play_outcome(
            passage.id,
            outcome=OUTCOME_NOT_CONFIRMED,
            via=str(hit.get("service") or self.service.service_name),
            track_id=track_id,
            artist=hit.get("artist"),
            title=hit.get("title"),
            album=hit.get("album"),
            artwork=hit.get("artwork"),
            release_id=None,
            position=None,
        )
        windows = [
            (end, hashes) for end, hashes in windows if self.memory.storable(passage, hashes)
        ]
        results = []
        if windows:
            results = await self.run_blocking(
                self.db.add_references,
                track_id,
                passage.id,
                [(max(0.0, end - rules.SAMPLE_SECONDS), hashes) for end, hashes in windows],
                [holes.get(end) for end, _ in windows],
            )
        await self.run_blocking(
            self.db.prune_track,
            track_id,
            passage.id,
            rules.MAX_PLAYS_PER_TRACK,
            float(rules.LEARN_INTERVAL_SECONDS),
            rules.MIN_UNIQUE_COVERAGE_SECONDS,
        )
        self.logger.info(
            "Learned %d references of %s as track %d (passage %s)",
            sum(1 for ref, _ in results if ref),
            describe(hit),
            track_id,
            passage.short_id,
        )

    async def _compare_with_last_play(  # noqa: PLR0913 - one closed passage's whole state
        self,
        passage: Passage,
        predicted: CollectionTrack,
        *,
        kept: tuple[list[tuple[float, Fingerprints]], dict[float, int]],
        song_end: float,
        threshold: float,
        epoch: int,
    ) -> None:
        """Follow the record's name when this play matches the last unconfirmed one; else keep it."""
        records = self.collection
        assert records is not None  # checked by the caller
        windows = [
            (end, density_subset(hashes, rules.UNCONFIRMED_DENSITY_DIVISOR))
            for end, hashes in kept[0][: rules.UNCONFIRMED_KEPT_WINDOWS]
        ]
        last = await records.unconfirmed(predicted)
        if last is not None and abs(last.played_seconds - song_end) <= (
            rules.OBSERVED_LENGTH_TOLERANCE_SECONDS
        ):
            votes = await self.run_blocking(
                same_audio_votes,
                last.windows,
                windows,
                float(rules.SAMPLE_SECONDS),
                self.engine.frame_seconds,
            )
            if votes >= rules.UNCONFIRMED_SAME_AUDIO_VOTES:
                self.logger.info(
                    "RECORD CONTEXT: %s %s played again at the same place, length (%.0fs, last "
                    "time %.0fs) and music (%d shared hashes): following the record (passage %s)",
                    predicted.position,
                    predicted.title,
                    song_end,
                    last.played_seconds,
                    votes,
                    passage.short_id,
                )
                await records.keep_unconfirmed(predicted, None)
                await self._learn_prediction(
                    passage,
                    predicted,
                    kept=kept,
                    song_end=song_end,
                    threshold=threshold,
                    epoch=epoch,
                    earlier_length=(last.played_seconds, last.threshold),
                )
                return
            self.logger.info(
                "RECORD CONTEXT: %s %s ended at the same length as last time but shares only %d "
                "hashes with it (passage %s)",
                predicted.position,
                predicted.title,
                votes,
                passage.short_id,
            )
        if not windows:
            return
        await records.keep_unconfirmed(predicted, UnconfirmedPlay(song_end, threshold, windows))
        self.play.play_outcome(passage.id, outcome=OUTCOME_NOT_CONFIRMED)
        self.logger.info(
            "RECORD CONTEXT: %s %s not confirmed; nothing learned. This play (%.0fs) is kept: the "
            "record's name is followed if it plays again like this (passage %s)",
            predicted.position,
            predicted.title,
            song_end,
            passage.short_id,
        )

    def _remember_recent(self, passage: Passage, song_end: float) -> None:
        """Keep a passage closed by a real gap for _confirm_backwards (an unknown one's windows)."""
        kept = None
        if (
            passage.prediction is None
            and (not passage.identified or passage.title_doubted)
            and passage.early_windows
            and song_end >= rules.NEIGHBOUR_MIN_SECONDS
        ):
            kept = self.memory.take_early_windows(passage)
        self.recent_plays.append(RecentPlay(passage, kept, song_end, self.segment.gap.silence_dbfs))

    async def _confirm_backwards(
        self, records: RecordSource, track: CollectionTrack, source_id: str
    ) -> None:
        """
        Find the passages before this record track on the record, afterwards (RECENT_PLAYS_...).

        Walks back over the kept plays, newest first; each must be the track before the last.
        """
        recent, expected = list(self.recent_plays), track
        self.recent_plays.clear()
        unknown: tuple[RecentPlay, CollectionTrack] | None = None
        for play in reversed(recent):
            previous = await records.preceding(expected)
            if previous is None:
                return
            passage = play.passage
            if passage.prediction is not None:
                if same_record_track(passage.prediction, previous) and unknown is not None:
                    await self._learn_between(*unknown, source_id)
                return  # a prediction is confirmed (or not) by its own rules
            if passage.identified:
                if not await self._placed_afterwards(records, play, previous, source_id):
                    return
                if unknown is not None:
                    await self._learn_between(*unknown, source_id)
                    unknown = None
            elif play.kept is not None and unknown is None:
                unknown = (play, previous)
            else:
                return
            expected = previous
        if (
            unknown is not None
            and unknown[0].passage.opens_side
            and await records.preceding(unknown[1]) is None
        ):
            # nothing played before it on this side: it opened the side, as its first track
            await self._learn_between(*unknown, source_id)

    async def _attach_afterwards(
        self,
        records: RecordSource,
        passage: Passage,
        previous: CollectionTrack,
        source_id: str,
    ) -> bool:
        """Match an identified closed passage to the record track before the next; True if so."""
        metadata = passage.metadata or {}
        tracks = passage.record_tracks
        if any(same_record_track(t, previous) for t in tracks):
            if len({t.release_id for t in tracks}) == 1:
                return True  # already on this record
        elif tracks or not similar_title(str(metadata.get("title") or ""), previous.title):
            return False
        passage.record_tracks = (previous,)
        if passage.track_id is not None:
            await self.run_blocking(
                self.db.link_record_track, passage.track_id, previous.release_id, previous.position
            )
        changes: dict[str, Any] = {"release_id": previous.release_id, "position": previous.position}
        if (shown := await records.for_display(previous)) is not None:
            names = self._display(metadata, shown)
            changes.update({key: names.get(key) for key in ("artist", "title", "album", "artwork")})
        self.play.play_outcome(passage.id, **changes)
        self.logger.info(
            "RECORD CONTEXT: %s was %s %s on %s after all: the next track is the one after it "
            "(passage %s, found from passage %s)",
            describe(metadata),
            previous.position,
            previous.title,
            previous.release_title,
            passage.short_id,
            source_id,
        )
        return True

    async def _placed_afterwards(
        self, records: RecordSource, play: RecentPlay, previous: CollectionTrack, source_id: str
    ) -> bool:
        """Match an identified closed passage to the track before the next one; True if so."""
        if not play.passage.record_tracks and await self._misnamed_before(
            records, play, previous, source_id
        ):
            return True
        if (
            play.passage.title_doubted
            and play.kept is not None
            and any(same_record_track(t, previous) for t in play.passage.record_tracks)
        ):
            await self._confirmed_by_order(play, previous, source_id)
            return True
        return await self._attach_afterwards(records, play.passage, previous, source_id)

    async def _confirmed_by_order(
        self, play: RecentPlay, previous: CollectionTrack, source_id: str
    ) -> None:
        """
        Learn a doubted play that the next track on its record confirms: the record's order.

        Its name is the record's track before the one identified next, as in 114 of 114 placed
        plays (see _misnamed_before); its windows were kept while its checks went unanswered. Its
        start and length stay as they were (its end may be only the service's estimate).
        """
        passage = play.passage
        assert play.kept is not None  # checked by the caller
        windows, holes = play.kept
        windows = [
            (end, hashes) for end, hashes in windows if self.memory.storable(passage, hashes)
        ]
        if passage.track_id is None or not windows:
            return
        results = await self.run_blocking(
            self.db.add_references,
            passage.track_id,
            passage.id,
            [(max(0.0, end - rules.SAMPLE_SECONDS), hashes) for end, hashes in windows],
            [holes.get(end) for end, _ in windows],
        )
        await self.run_blocking(
            self.db.prune_track,
            passage.track_id,
            passage.id,
            rules.MAX_PLAYS_PER_TRACK,
            float(rules.LEARN_INTERVAL_SECONDS),
            rules.MIN_UNIQUE_COVERAGE_SECONDS,
        )
        self.logger.info(
            "RECORD CONTEXT: %s, in doubt, is confirmed by the record's order: %s %s comes "
            "before the track identified next; learned %d references (passage %s, found from "
            "passage %s)",
            describe(passage.metadata),
            previous.position,
            previous.title,
            sum(1 for ref, _ in results if ref),
            passage.short_id,
            source_id,
        )

    def _record_track_metadata(self, track: CollectionTrack) -> dict[str, Any]:
        """Return the metadata a track learned under a record's name is stored with."""
        metadata = self._display({"artist": track.artist, "title": track.title}, track)
        metadata.update(
            uri=None,
            duration_seconds=track.duration_seconds,
            source="musicbrainz" if is_musicbrainz_number(track.release_id) else "discogs",
            discogs_release_id=track.release_id,
            discogs_position=track.position,
        )
        return metadata

    async def _misnamed_before(
        self, records: RecordSource, play: RecentPlay, previous: CollectionTrack, source_id: str
    ) -> bool:
        """
        Rename a doubted passage before a record track to the track before it; True if done.

        The service's name is on none of the user's records, and it was in doubt: its position made
        no sense and no check answered (its windows are kept, not learned), or it contradicted the
        prediction of exactly this track. In 114 of 114 consecutive placed plays (2026-12-10..13)
        the play before position k was k-1 (Kurt Vile D1 named after a mix, Nat King Cole D4
        "Answer Me" for "Answer My Love", 2026-12-12).
        """
        passage = play.passage
        contradicted = passage.contradicted
        doubted = passage.title_doubted
        if not doubted and (contradicted is None or not same_record_track(contradicted, previous)):
            return False
        old_id, old = passage.track_id, describe(passage.metadata)
        if doubted:
            if play.kept is None:
                return False  # too short to be learned
            await self._learn_between(play, previous, source_id)
        elif old_id is not None:
            new_id = await self.run_blocking(
                self.db.upsert_track, self._record_track_metadata(previous)
            )
            moved = await self.run_blocking(self.db.reassign_passage, old_id, passage.id, new_id)
            await self.run_blocking(
                self.db.link_record_track, new_id, previous.release_id, previous.position
            )
            self.play.play_outcome(passage.id, track_id=new_id)
            self.logger.info("RECORD CONTEXT: moved %d learned windows of %s", moved, old)
        passage.record_tracks = (previous,)
        changes: dict[str, Any] = {"release_id": previous.release_id, "position": previous.position}
        if (shown := await records.for_display(previous)) is not None:
            names = self._display(passage.metadata or {}, shown)
            changes.update({key: names.get(key) for key in ("artist", "title", "album", "artwork")})
        self.play.play_outcome(passage.id, **changes)
        self.logger.info(
            "RECORD CONTEXT: %s was %s %s on %s after all (the service's name was in doubt and is "
            "on none of your records; the next track is the one after it) (passage %s, found from "
            "passage %s)",
            old,
            previous.position,
            previous.title,
            previous.release_title,
            passage.short_id,
            source_id,
        )
        return True

    async def _learn_between(
        self, play: RecentPlay, track: CollectionTrack, source_id: str
    ) -> None:
        """Learn an unidentified passage between the tracks before and after it on the record."""
        assert play.kept is not None  # only unidentified plays with windows wait here
        self.logger.info(
            "RECORD CONTEXT: unidentified passage %s lies between the track before it and the track "
            "after it: it is %s %s - %s (found from passage %s)",
            play.passage.short_id,
            track.position,
            track.artist,
            track.title,
            source_id,
        )
        await self._learn_prediction(
            play.passage,
            track,
            kept=play.kept,
            song_end=play.song_end,
            threshold=play.threshold,
            epoch=None,
        )
        changes: dict[str, Any] = {"release_id": track.release_id, "position": track.position}
        if self.collection is not None and (shown := await self.collection.for_display(track)):
            names = self._display({}, shown)
            changes.update({key: names.get(key) for key in ("artist", "title", "album", "artwork")})
            changes["via"] = "Discogs"
        self.play.play_outcome(play.passage.id, **changes)

    async def _confirm_at_side_end(
        self, waiting: AwaitingNeighbour, *, only_if_last: bool = False
    ) -> None:
        """
        Learn a predicted track without a length when the side ends after it, as the record does.

        Two signs agree (user, 2026-12-10): the track before it on the record played to its end,
        and the side ends where the record's side ends (it is the last track there). A side end
        after any other track (the needle lifted) leaves it unconfirmed.

        only_if_last: the shorter silence after a side's last track; any other track keeps waiting
        for the next passage or the full side end.
        """
        track = waiting.track
        try:
            last = self.collection is not None and await self.collection.following(track) is None
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("Record context failed (passage %s)", waiting.passage.short_id)
            last = False
        if only_if_last:
            if not last or self.awaiting_neighbour is not waiting:
                return  # not the last track, or the next passage has decided meanwhile
            self.awaiting_neighbour = None
        if not last:
            self.play.play_outcome(waiting.passage.id, outcome=OUTCOME_NOT_CONFIRMED)
            self.logger.info(
                "RECORD CONTEXT: the side ended after %s %s: it stays unconfirmed; nothing learned",
                track.position,
                track.title,
            )
            return
        self.logger.info(
            "RECORD CONTEXT: the side ended after %s %s, the last track of the side on the record "
            "(passage %s)",
            track.position,
            track.title,
            waiting.passage.short_id,
        )
        await self._learn_prediction(
            waiting.passage,
            track,
            kept=waiting.kept,
            song_end=waiting.song_end,
            threshold=waiting.threshold,
            epoch=None,
        )

    def _confirm_by_neighbour(self, candidates: list[CollectionTrack]) -> None:
        """Learn the waiting predicted passage if this track is the one after it on the record."""
        waiting = self.awaiting_neighbour
        if waiting is None:
            return
        self.awaiting_neighbour = None
        track = waiting.track
        if not any(
            c.release_id == track.release_id
            and c.track_index == track.track_index + 1
            and c.side == track.side
            for c in candidates
        ):
            self.play.play_outcome(waiting.passage.id, outcome=OUTCOME_NOT_CONFIRMED)
            self.logger.info(
                "RECORD CONTEXT: %s %s not confirmed: the next track is not the one after it on "
                "the record; nothing learned (passage %s)",
                track.position,
                track.title,
                waiting.passage.short_id,
            )
            return
        self.in_background(
            self._learn_prediction(
                waiting.passage,
                track,
                kept=waiting.kept,
                song_end=waiting.song_end,
                threshold=waiting.threshold,
                epoch=None,
            )
        )

    async def _learn_prediction(  # noqa: PLR0913 - one closed passage's whole state
        self,
        passage: Passage,
        track: CollectionTrack,
        *,
        kept: tuple[list[tuple[float, Fingerprints]], dict[float, int]],
        song_end: float,
        threshold: float,
        epoch: int | None,
        earlier_length: tuple[float, float] | None = None,
    ) -> None:
        """
        Learn a predicted passage under its name: confirmed by its end or by its neighbour.

        epoch: predict what follows it (its end confirmed it just now); None: its neighbour
        confirmed it, which is already playing. earlier_length: (seconds, threshold) of an
        earlier unconfirmed play of it, observed too.
        """
        windows, holes = kept
        try:
            metadata = self._record_track_metadata(track)
            track_id = await self.run_blocking(self.db.upsert_track, metadata)
            windows = [
                (end, hashes) for end, hashes in windows if self.memory.storable(passage, hashes)
            ]
            results = []
            if windows:
                results = await self.run_blocking(
                    self.db.add_references,
                    track_id,
                    passage.id,
                    [(max(0.0, end - rules.SAMPLE_SECONDS), hashes) for end, hashes in windows],
                    [holes.get(end) for end, _ in windows],
                )
            # the song began after a real gap, with the passage or in its quiet intro just before
            await self.run_blocking(
                self.db.set_song_start, track_id, passage.id, -passage.intro_seconds
            )
            if earlier_length is not None:
                await self.timeline.observe_length(track_id, *earlier_length)
            await self.timeline.observe_length(track_id, song_end, threshold)
            await self.run_blocking(
                self.db.prune_track,
                track_id,
                passage.id,
                rules.MAX_PLAYS_PER_TRACK,
                float(rules.LEARN_INTERVAL_SECONDS),
                rules.MIN_UNIQUE_COVERAGE_SECONDS,
            )
            self.play.play_outcome(passage.id, outcome=OUTCOME_CONFIRMED, track_id=track_id)
            self.logger.info(
                "RECORD CONTEXT: confirmed %s %s - %s (ended at %.0fs); learned %d "
                "references as track %d (passage %s)",
                track.position,
                metadata.get("artist"),
                track.title,
                song_end,
                sum(1 for ref, _ in results if ref),
                track_id,
                passage.short_id,
            )
            self.record_release = track.release_id
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception(
                "Could not learn the predicted track (passage %s)", passage.short_id
            )
            return
        if epoch is not None:
            await self.prepare_prediction((track,), None, epoch, passage.short_id)
