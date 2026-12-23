"""
Play: what the user sees (Now Playing, the Played page).

How a part after a quiet moment or a soft boundary relates to the play before it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..history import MIN_UNKNOWN_SECONDS, PlayRecord, PlayUpdate
from . import rules
from .base import Part
from .names import describe, nonempty_text

if TYPE_CHECKING:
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


class PlayPart(Part):
    """
    Play: what does the user see?.

    Now Playing (reports to Music Assistant, withdrawing a stale name) and the Played page
    (one entry per song play: parts across a soft boundary or a quiet moment join it). Rule
    switches: join-soft-boundary, continues-play.
    """

    def _join_last_entry(self, passage: Passage, track_id: int | None) -> None:
        """Make this passage a part of the last play's history entry (one entry)."""
        entry = self.engine.last_entry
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
        previous, entry = passage.follows, self.engine.last_entry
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
        last, chain = self.engine.last_play, self.engine.last_chain
        if (
            start is None
            or last is None
            or chain is None
            or last[0] != track_id
            or chain[0] != track_id
            or not passage.after_gap
            or passage.opened_at - self.engine.last_close_at > rules.REJOIN_MAX_SILENCE_SECONDS
        ):
            return None
        began = passage.opened_at + start  # where this part puts the song start
        doubted = self.engine.last_doubted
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

    def reshow(self, passage: Passage, metadata: dict[str, Any]) -> None:
        """Report the passage again (new timing), keeping the names shown (the record's, if any)."""
        if self.engine.shown_passage_id != passage.id:
            return
        base = dict(metadata)
        for field_name in ("artist", "title", "album", "artwork"):
            if passage.shown is not None and field_name in passage.shown:
                base[field_name] = passage.shown[field_name]
        if not self.publish(self.report(passage, base)):
            self.logger.info("Music Assistant declined our metadata; recognition stopped")
            self.engine.stopped = True
            return
        passage.shown = self.engine.last_report

    def publish(self, report: dict[str, Any]) -> bool:
        """Report metadata to MA; remember it for the play history."""
        self.engine.last_report = report
        return self.engine.publish_to_ma(report)

    def log_play(self, passage: Passage) -> None:
        """Report a closed passage to the play history (short unrecognized ones are left out)."""
        if self.engine.play_log is None:
            return
        if passage.via is None and passage.seconds < MIN_UNKNOWN_SECONDS:
            return
        if (part_of := passage.continues) is not None and part_of[2] == passage.track_id:
            # a part of an earlier play: that entry grows (from its start to this part's end)
            self.engine.play_log(
                PlayUpdate(
                    part_of[0],
                    {
                        "seconds": round(passage.started_wall + passage.seconds - part_of[1], 1),
                        "parts": [passage.id],
                    },
                )
            )
            return
        shown = passage.shown or passage.metadata or {}
        record = passage.record_tracks[0] if len(passage.record_tracks) == 1 else None
        if passage.prediction is not None:
            record = passage.prediction
        details: dict[str, Any] = {
            "passage": passage.short_id,
            "service": self.engine.service_name,
            "song_start_exact": passage.song_start_exact,
            "after_gap": passage.after_gap,
        }
        if passage.song_start_at is not None and passage.track_end_at is not None:
            details["length_seconds"] = round(passage.track_end_at - passage.song_start_at, 1)
        names = ("artist", "title", "album", "artwork")
        if passage.metadata and any(passage.metadata.get(k) != shown.get(k) for k in names):
            # the names the service gave, shown on the page when the record's may not be
            details["service_metadata"] = {key: passage.metadata.get(key) for key in names}
        if len(passage.record_tracks) > 1:
            details["records"] = [f"{t.position} {t.release_title}" for t in passage.record_tracks]
        self.engine.play_log(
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

    def play_outcome(self, passage_id: str, **changes: Any) -> None:
        """Report a later change to a play in the history (e.g. a prediction's outcome)."""
        if self.engine.play_log is not None:
            self.engine.play_log(PlayUpdate(passage_id, changes))

    def withdraw_shown_track(self, reason: str) -> None:
        """Report the source placeholder instead of the track shown so far."""
        self.engine.shown_passage_id = None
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
