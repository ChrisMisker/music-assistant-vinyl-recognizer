"""
Play: what the user sees.

Now Playing: show reports a passage to Music Assistant (the only publisher), reshow re-reports
it keeping the record's names, withdraw_shown_track puts the source's placeholder back. A
refusal by Music Assistant stops recognizing (the source has metadata of its own).

The Played page: one entry per song play (log_play, play_outcome); parts join it, first rung
that answers:
1. the same song going on across a soft boundary (join_after_soft_boundary).
2. the same song after a quiet moment (silence only: quiet audio below the resume level is the
   song's), at the same song position (continues_play, _join_last_entry).
note_closed remembers the closed play that the next passage is judged against; hand_over/take_over
carry it to the next session of the same source (a player switch restarts the session mid-song:
Lover's Cross, 2026-12-21).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..history import CUT_SHORT, MIN_UNKNOWN_SECONDS, PARTS, PlayRecord, PlayUpdate
from . import rules
from .base import Part
from .names import describe, nonempty_text

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..collection import CollectionTrack
    from .core import RecognitionEngine
    from .passage import Passage


@dataclass(frozen=True)
class Continuation:
    """How a part after a quiet moment relates to the play before it (the same play)."""

    agrees: bool  # its song start is the play's (within CONTINUATION_TOLERANCE_SECONDS)
    as_doubted: bool  # or the one a distrusted timecode gave the play before the gap
    play_exact: bool  # the play's song start was exact (else only assumed)

    @property
    def trusted(self) -> bool:
        """Return whether its song start agrees with what the play already says."""
        return self.agrees or self.as_doubted


@dataclass(frozen=True)
class ClosedPlay:
    """An identified passage that ended at a soft boundary (no gap): corrected later."""

    passage_id: str
    track_id: int
    song_start_at: float | None
    song_start_exact: bool
    closed_at: float  # passage seconds at the soft boundary


@dataclass(frozen=True)
class PlayHandover:
    """The last play at the end of a session; stream times are seconds before that end (<= 0)."""

    last_play: tuple[int, float] | None
    last_entry: tuple[str, float, int] | None
    last_doubted: tuple[int, float] | None
    last_chain: tuple[int, float, bool] | None


class PlayPart(Part):
    """
    Play part: Now Playing and the Played page (see the module docstring).

    Rule switches: join-soft-boundary, continues-play.
    """

    def __init__(
        self,
        engine: RecognitionEngine,
        *,
        publish: Callable[[dict[str, Any]], bool],
        play_log: Callable[[PlayRecord | PlayUpdate], None] | None,
    ) -> None:
        """Belong to engine; hold this part's own state."""
        super().__init__(engine)
        # the last identified play that closed: (track id, song start in stream seconds)
        self.last_play: tuple[int, float] | None = None
        # the history entry the last identified play belongs to: (passage id, wall start, track)
        self.last_entry: tuple[str, float, int] | None = None
        # the last play's distrusted AudD song start (track id, stream seconds): a part after a
        # quiet moment that agrees with it shows that it was right (Sense's quiet intro)
        self.last_doubted: tuple[int, float] | None = None
        # the last play: (track id, stream seconds its first part opened, song start exact?);
        # a part after a quiet moment is judged against it (_continues_play)
        self.last_chain: tuple[int, float, bool] | None = None
        self.shown_passage_id: str | None = None  # passage whose track MA shows
        self.publish_to_ma = publish
        self.last_report: dict[str, Any] | None = None
        self.play_log = play_log
        # recent identified plays that ended on no record: (passage id, artist, title, wall
        # start, the record placed on later or None); see place_earlier
        self.unplaced: list[tuple[str, str, str, float, int | None]] = []

    def _join_last_entry(self, passage: Passage, track_id: int | None) -> None:
        """Make this passage a part of the last play's history entry (one entry)."""
        entry = self.last_entry
        if entry is None or entry[2] != track_id:
            return
        passage.continues = entry
        self.logger.info(
            "Passage %s is part of the same play as passage %s: one history entry",
            passage.short_id,
            entry[0][:8],
        )

    def join_after_soft_boundary(self, passage: Passage, track_id: int) -> ClosedPlay | None:
        """
        Make the same song, heard right after a soft boundary, part of that play's entry.

        Without a gap the needle stayed down: the song simply ran past a length that was too
        short (Boney M.'s Mary's Boy Child on a compilation, 2026-12-17: Shazam's 310 s, a
        repeating chorus put the local position 34 s off, and the play showed twice).
        """
        previous, entry = passage.follows, self.last_entry
        if (
            previous is None
            or previous.track_id != track_id
            or passage.continues is not None
            or entry is None
            or entry[2] != track_id
        ):
            return None
        passage.continues = entry
        self.logger.info(
            "Passage %s is part of the same play as passage %s (no gap between them): one "
            "history entry",
            passage.short_id,
            entry[0][:8],
        )
        return previous

    def continues_play(
        self, passage: Passage, track_id: int | None, start: float | None
    ) -> Continuation | None:
        """
        Return how a part after a quiet moment relates to the play before it, or None.

        The same play: the same song after at most REJOIN_MAX_SILENCE_SECONDS of silence, its
        song start no later than the play's (not played again from the start) and at most
        QUIET_INTRO_MAX_SECONDS before its first part (a quiet intro below the silence threshold:
        Sense, 2026-12-17/20). Such a part joins the play's history entry (one entry, whether or
        not its own position is trusted: that is the caller's, see Continuation).
        """
        last, chain = self.last_play, self.last_chain
        if (
            start is None
            or last is None
            or chain is None
            or last[0] != track_id
            or chain[0] != track_id
            or not passage.after_gap
            # silence only: quiet audio before the passage (an ambient outro below the resume
            # level, Coldplay Oceans 2026-12-11) is music of the same song, not a pause
            or passage.opened_at - passage.intro_seconds - self.segment.last_close_at
            > rules.REJOIN_MAX_SILENCE_SECONDS
        ):
            return None
        began = passage.opened_at + start  # where this part puts the song start
        doubted = self.last_doubted
        as_doubted = (
            doubted is not None
            and doubted[0] == track_id
            and abs(began - doubted[1]) <= rules.CONTINUATION_TOLERANCE_SECONDS
        )
        # also after an "exact" start: a service's edit without the quiet intro puts it there
        # (Sense, 2026-12-17: Shazam placed the first part 32 s late). A needle moved on within
        # the song (Foreigner Suite, 2026-11-20: 40 s on after 13 s) is then the same play too.
        earliest = min(last[1], chain[1]) - rules.QUIET_INTRO_MAX_SECONDS
        if (
            not as_doubted
            and not earliest <= began <= last[1] + rules.CONTINUATION_TOLERANCE_SECONDS
        ):
            return None
        self._join_last_entry(passage, track_id)
        return Continuation(
            agrees=abs(began - last[1]) <= rules.CONTINUATION_TOLERANCE_SECONDS,
            as_doubted=as_doubted,
            play_exact=chain[2],
        )

    def log_continues(
        self, passage: Passage, metadata: dict[str, Any], start: float, found: Continuation
    ) -> None:
        """Log that this passage continues the play before the gap, and how its start agrees."""
        self.logger.info(
            "%s continues the play before the gap (song started %.0fs before this passage%s) "
            "(passage %s)",
            describe(metadata),
            -start,
            ", as the timecode before the gap said"
            if found.as_doubted
            else ""
            if found.agrees
            else ", so the play before the gap began in its quiet intro",
            passage.short_id,
        )

    def note_closed(self, passage: Passage, *, at_gap: bool) -> None:
        """
        Remember the play a closed passage belonged to: the next passage is judged against it.

        At a gap the next part may continue the play across a quiet moment (last_doubted,
        last_chain). At a soft boundary (no gap) nothing continues it across a quiet moment, but
        the same song going on past a length that was too short does (_join_after_soft_boundary).
        """
        if at_gap and passage.track_id is not None and passage.song_start_at is not None:
            self.last_play = (passage.track_id, passage.opened_at + passage.song_start_at)
        self.last_entry = (
            None
            if passage.track_id is None
            else passage.continues
            if passage.continues is not None and passage.continues[2] == passage.track_id
            else (passage.id, passage.started_wall, passage.track_id)
        )
        if not at_gap:
            self.last_doubted = None
            self.last_chain = None
            return
        self.last_doubted = (
            (passage.track_id, passage.opened_at + passage.doubted_start)
            if passage.track_id is not None
            and passage.doubted_start is not None
            and not passage.song_start_exact
            else None
        )
        # a play of several parts keeps where its first part began (a quiet intro is before it);
        # an unidentified part in between (a quiet stretch) keeps it too, as last_play (Going Home,
        # 2026-12-16: a 14 s unidentified passage inside the song)
        chain = self.last_chain
        self.last_chain = (
            chain
            if passage.track_id is None
            else (passage.track_id, chain[1], passage.song_start_exact)
            if passage.continues is not None and chain is not None and chain[0] == passage.track_id
            else (passage.track_id, passage.opened_at, passage.song_start_exact)
        )

    def hand_over(self) -> PlayHandover:
        """Return the last play for the next session of the source (stream times made relative)."""
        end = self.engine.stream_seconds
        return PlayHandover(
            None if self.last_play is None else (self.last_play[0], self.last_play[1] - end),
            self.last_entry,
            None
            if self.last_doubted is None
            else (self.last_doubted[0], self.last_doubted[1] - end),
            None
            if self.last_chain is None
            else (self.last_chain[0], self.last_chain[1] - end, self.last_chain[2]),
        )

    def take_over(self, handed: PlayHandover, age: float) -> None:
        """
        Carry on the source's previous session's last play, which ended age seconds ago.

        The new stream starts at 0: its times move age seconds back. Whether a passage continues
        that play is judged as after a gap (continues_play).
        """
        self.last_play = (
            None if handed.last_play is None else (handed.last_play[0], handed.last_play[1] - age)
        )
        self.last_entry = handed.last_entry
        self.last_doubted = (
            None
            if handed.last_doubted is None
            else (handed.last_doubted[0], handed.last_doubted[1] - age)
        )
        self.last_chain = (
            None
            if handed.last_chain is None
            else (handed.last_chain[0], handed.last_chain[1] - age, handed.last_chain[2])
        )

    @staticmethod
    def note_how(passage: Passage, via: str, outcome: str | None) -> None:
        """Remember how the passage got its name, for the play history (via, outcome)."""
        passage.via, passage.outcome = via, outcome

    def reshow(self, passage: Passage, metadata: dict[str, Any]) -> None:
        """Report the passage again (new timing), keeping the names shown (the record's, if any)."""
        if self.shown_passage_id != passage.id:
            return
        base = dict(metadata)
        for field_name in ("artist", "title", "album", "artwork"):
            if passage.shown is not None and field_name in passage.shown:
                base[field_name] = passage.shown[field_name]
        self.show(passage, self.report(passage, base))

    def show(self, passage: Passage, report: dict[str, Any]) -> bool:
        """
        Report what Music Assistant shows for passage; return whether MA took it.

        On a refusal recognition stops: the source has metadata of its own, or the session is
        gone (MA withdraws reported metadata only when the session ends).
        """
        if not self.publish(report):
            self.logger.info("Music Assistant declined our metadata; recognition stopped")
            self.engine.stopped = True
            return False
        self.shown_passage_id = passage.id
        passage.shown = self.last_report
        return True

    def publish(self, report: dict[str, Any]) -> bool:
        """Report metadata to MA; remember it for the play history."""
        self.last_report = report
        return self.publish_to_ma(report)

    def log_play(self, passage: Passage) -> None:
        """Report a closed passage to the play history (short unrecognized ones are left out)."""
        if self.play_log is None:
            return
        if passage.via is None and passage.seconds < MIN_UNKNOWN_SECONDS:
            return
        if (part_of := passage.continues) is not None and part_of[2] == passage.track_id:
            # a part of an earlier play: that entry grows (from its start to this part's end)
            seconds = passage.started_wall + passage.seconds - part_of[1]
            self.play_log(
                PlayUpdate(
                    part_of[0],
                    {
                        "seconds": round(seconds, 1),
                        PARTS: [passage.id],
                        CUT_SHORT: self.timeline.cut_short(passage, seconds),
                    },
                )
            )
            return
        shown = passage.shown or passage.metadata or {}
        record = self._play_record(passage)
        if record is None:
            self._remember_unplaced(passage)
        details: dict[str, Any] = {
            "passage": passage.short_id,
            "service": self.service.service_name,
            "song_start_exact": passage.song_start_exact,
            "after_gap": passage.after_gap,
            CUT_SHORT: passage.track_id is not None and self.timeline.cut_short(passage),
        }
        if passage.song_start_at is not None and passage.track_end_at is not None:
            details["length_seconds"] = round(passage.track_end_at - passage.song_start_at, 1)
        names = ("artist", "title", "album", "artwork")
        if passage.metadata and any(passage.metadata.get(k) != shown.get(k) for k in names):
            # the names the service gave, shown on the page when the record's may not be
            details["service_metadata"] = {key: passage.metadata.get(key) for key in names}
        if record is not None and record.release_link:
            # a guessed record: its page and artist stay with the play (Probable records)
            details["release_link"] = record.release_link
            details["release_artist"] = record.release_artist
        if len(passage.record_tracks) > 1:
            details["records"] = [f"{t.position} {t.release_title}" for t in passage.record_tracks]
        self.play_log(
            PlayRecord(
                passage_id=passage.id,
                started_at=passage.started_wall,
                seconds=round(passage.seconds, 1),
                track_id=passage.track_id,
                artist=nonempty_text(shown.get("artist")),
                title=nonempty_text(shown.get("title")),
                album=nonempty_text(shown.get("album")),
                artwork=nonempty_text(shown.get("artwork")),
                release_id=record.release_id if record is not None else None,
                position=record.position if record is not None else None,
                via=passage.via,
                outcome=passage.outcome,
                identified_after=round(passage.identified_at, 1)
                if passage.track_id is not None
                else None,
                requests=passage.audd_attempts,
                details=details,
            )
        )

    @staticmethod
    def _play_record(passage: Passage) -> CollectionTrack | None:
        """Return the record track a closed play is kept under, if any."""
        tracks = passage.record_tracks
        # several guessed records (an album and the box sets holding it): the likeliest, which the
        # guesser lists first, so the play reaches Probable records (user 2026-12-28)
        record = (
            tracks[0] if len(tracks) == 1 or (tracks and all(t.guessed for t in tracks)) else None
        )
        if passage.prediction is not None:
            record = passage.prediction
        if record is not None and record.from_history:
            record = None  # a side played before, not a record: the page shows no record for it
        return record

    def _remember_unplaced(self, passage: Passage) -> None:
        """Keep an identified play on no record, for a record found later (place_earlier)."""
        if passage.metadata is None or passage.track_id is None:
            return
        self.unplaced = [
            *self.unplaced[-(rules.PLACE_EARLIER_PLAYS - 1) :],
            (
                passage.id,
                str(passage.metadata.get("artist") or ""),
                str(passage.metadata.get("title") or ""),
                passage.started_wall,
                None,
            ),
        ]

    async def place_earlier(self) -> None:
        """
        Place recent plays that ended on no record on the record found now.

        A guess, or a record of the user's that a guess read: the tracks the guess was found with
        stayed on no record (user 2026-12-28). A play placed so moves when a later guess makes
        another record likelier (a first guess on one track is often a live album or a
        compilation: Moody Blues, Scott Joplin 2026-12-26/27); a record that does not hold it
        leaves it where it is.
        """
        records = self.record.collection
        if records is None or self.play_log is None or not self.unplaced:
            return
        since = self.engine.clock() - rules.PLACE_EARLIER_WITHIN_SECONDS
        waiting = [entry for entry in self.unplaced if entry[3] >= since]
        self.unplaced = []
        for passage_id, artist, title, started, placed_on in waiting:
            found = [t for t in await records.placed(artist, title) if not t.from_history]
            track = found[0] if found else None  # the likeliest record first
            self.unplaced.append(
                (passage_id, artist, title, started, track.release_id if track else placed_on)
            )
            if track is None or track.release_id == placed_on:
                continue
            changes: dict[str, Any] = {
                "release_id": track.release_id,
                "position": track.position,
                "album": track.release_title,
            }
            if track.release_link:
                changes |= {
                    "release_link": track.release_link,
                    "release_artist": track.release_artist,
                }
            self.play_log(PlayUpdate(passage_id, changes))
            self.logger.info(
                "Played: the earlier play of %s - %s (passage %s) is %s on %s [%d]%s",
                artist,
                title,
                passage_id[:8],
                track.position,
                track.release_title,
                track.release_id,
                "" if placed_on is None else f" (moved from [{placed_on}])",
            )

    def play_outcome(self, passage_id: str, **changes: Any) -> None:
        """Report a later change to a play in the history (e.g. a prediction's outcome)."""
        if self.play_log is not None:
            self.play_log(PlayUpdate(passage_id, changes))

    def show_between_passages(self, report: dict[str, Any]) -> bool:
        """Report a track while no passage is open (a predicted one in a long silence)."""
        self.shown_passage_id = None  # no passage of ours is shown: nothing to withdraw at 12 s
        if self.publish(report):
            return True
        self.logger.info("Music Assistant declined our metadata; recognition stopped")
        self.engine.stopped = True
        return False

    def withdraw_shown_track(self, reason: str) -> None:
        """Report the source placeholder instead of the track shown so far."""
        self.shown_passage_id = None
        if self.publish({rules.PLACEHOLDER: True}):
            self.logger.info("No longer showing the previous track: %s", reason)
        else:
            self.logger.info("Music Assistant declined our metadata; recognition stopped")
            self.engine.stopped = True

    @staticmethod
    def report(passage: Passage, metadata: dict[str, Any]) -> dict[str, Any]:
        """
        Return what to show in MA: the track's metadata plus, when known, the playback position.

        ``elapsed_seconds`` is the position in the song now (passage time since the song
        started), ``playback_duration_seconds`` the track length as it plays on this turntable
        (scaled by the speed correction, like the end guard). The stored metadata is not changed.
        """
        report = dict(metadata)
        if passage.song_start_at is not None:
            report["elapsed_seconds"] = max(0.0, passage.seconds - passage.song_start_at)
            if passage.track_end_at is not None:
                report["playback_duration_seconds"] = passage.track_end_at - passage.song_start_at
        return report
