"""
Passage: one continuous piece of music between confirmed gaps.

The shared record every part reads. Each field has one writer, its owning part (grouped below;
tests/test_structure.py keeps it so): another part asks the owner through its methods.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from . import rules
from .evidence import TimelineEvidence
from .song import MatchConfirmer

if TYPE_CHECKING:
    from ..collection import CollectionTrack
    from ..fingerprints import Fingerprints
    from .play import ClosedPlay


@dataclass(eq=False)
class Passage:
    """Active state of one continuous piece of music. Discarded at the next gap."""

    # -- set when Segment opens the passage; the audio it holds --
    window_bytes: int
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    pcm: bytearray = field(default_factory=bytearray)
    seconds: float = 0.0  # fresh audio received in this passage
    confirmer: MatchConfirmer = field(default_factory=MatchConfirmer)
    opened_at: float = 0.0  # stream seconds when the passage opened
    record_epoch: int = 0  # the engine's record epoch when the passage opened
    started_wall: float = 0.0  # wall clock when it opened (its play history entry's start)
    # -- Segment: how it opened, its end checks, its boundaries --
    evidence: TimelineEvidence = field(default_factory=TimelineEvidence)
    follows: ClosedPlay | None = None  # the identified play this passage followed without a gap
    after_gap: bool = False  # opened by audio resuming after a real gap
    opens_side: bool = False  # opened by the stream starting or after a side end's silence
    end_check_at: float | None = None
    end_check_attempts: int = 0
    length_checks: int = 0
    next_heard: dict[str, Any] | None = None  # the next song, heard once by a length check
    end_evidence: TimelineEvidence | None = None  # lookups after the implied end (local check)
    intro_seconds: float = 0.0  # quiet audio just before it opened after a gap (a quiet intro)
    # -- Song: its name and how sure --
    track_id: int | None = None
    metadata: dict[str, Any] | None = None
    audd_postponed: int = 0
    identified_at: float = 0.0  # passage seconds at identification
    title_checks_left: int = 0  # AudD's title came with an implausible timecode: ask again
    title_doubted: bool = False  # until a title check answers: windows kept, not learned
    title_checks_unanswered: int = 0
    # doubted because the record does not back a service's name (Song.ask_second_opinion): an
    # answer naming another song keeps the doubt and asks once more; replaced only by a track of
    # the record playing that two answers named
    second_opinion: bool = False
    second_opinion_against: int = 0  # answers that named another song
    second_opinion_other: dict[str, Any] | None = None  # the first answer that named another song
    # the exact song start (passage time) of the play this passage continues without a gap: a
    # gap's length is measured from it, not from this part's own local position
    play_song_start_at: float | None = None
    identified_locally: bool = False  # by the stored plays, not by AudD
    # a service answer against the record (its prediction, a side's start), held until a second answer
    # names the same song
    contradiction: dict[str, Any] | None = None
    # -- Timeline: song start, length, expected end --
    # passage time at which the identified song started (may be negative) and should end
    song_start_at: float | None = None
    track_end_at: float | None = None
    duration_checks_left: int = 0
    position_checks_left: int = 0  # AudD asked for the position of a local hit (see above)
    uncertain_local_start: float | None = None  # the far local start that was not trusted
    song_start_exact: bool = False  # song_start_at from an AudD timecode or a stored song start
    position_lookups_left: int = 0  # deciding the song start later (see LATER_POSITION_*)
    continuation_start: float | None = None  # song start if it goes on from before the gap
    # a distrusted service timecode: the song start it gave and the end that start implies
    doubted_start: float | None = None
    implied_end_at: float | None = None
    start_agreed: bool = False  # timed by two agreeing service answers (shown, not stored)
    length_trusted: bool = False  # the expected end comes from the record or a measured length
    past_length: bool = False  # identified when already past its known length: check it
    length_unknown: bool = False  # no length from any source: ask whether it still plays
    # -- Record: the record track it can be, the prediction --
    contradicted: CollectionTrack | None = None  # the predicted track the service named otherwise
    # a track already learned under the record's name: merged into it once the passage closes
    merge_into: int | None = None
    # record context: the collection tracks this passage can be, and the predicted one (if any)
    record_tracks: tuple[CollectionTrack, ...] = ()
    prediction: CollectionTrack | None = None
    # a predicted passage's sample for the recognition service, sent only if its length misfits
    verify_sample: tuple[float, bytes] | None = None
    prediction_checked: bool = False  # the service was asked once about the prediction
    prediction_checks: int = 0  # how often (no answer: ask again, Shazam is free)
    # -- Play: what Music Assistant shows, the play history --
    # a part of an earlier play (the same song after a quiet moment): that play's passage id,
    # start (wall clock) and track; its history entry grows instead of a new one (REJOIN_*)
    continues: tuple[str, float, int] | None = None
    via: str | None = None  # how it got its name, for the play history
    outcome: str | None = None  # predicted, confirmed, not confirmed (history.py OUTCOME_*)
    shown: dict[str, Any] | None = None
    # -- Memory: learning and storing --
    next_learn_at: float = 0.0
    learning_capped: bool = False
    early_windows: list[tuple[float, Fingerprints]] = field(default_factory=list)
    early_holes: dict[float, int] = field(default_factory=dict)  # stream holes per window end
    settled: bool = False  # song start stored and the previous play corrected
    # (track id, plays per song-position bucket) of the other plays, read once per track
    coverage: tuple[int, dict[int, int]] | None = None
    skipped_windows: int = 0  # windows not learned: their part of the song was learned enough
    # -- Service: requests about this passage --
    audd_attempts: int = 0
    next_audd_at: float = float(rules.AUDD_FIRST_ATTEMPT_SECONDS)
    audd_hole_skips: int = 0  # AudD samples skipped in a row for stream holes
    audd_last_speed: float | None = None  # speed of the latest AudD sample of this passage
    audd_last_miss: str | None = None  # reason of the latest AudD no-match of this passage
    # -- Speed: the speed of its samples --
    audd_hit_speed_percent: float | None = None  # correction of the sample AudD identified
    speed_swept: bool = False  # a speed-calibration sweep ran on this passage
    calibration_requests: int = 0  # AudD requests of that sweep (not counted as attempts)
    tentative_checked: bool = False  # counted once as a track missed at the estimate
    speed_checked: bool = False  # the learned speed was checked on this (known) track
    # -- the engine's lookup schedule --
    next_local_at: float = float(rules.SAMPLE_SECONDS)

    @property
    def short_id(self) -> str:
        """Return a log-friendly prefix of the id."""
        return self.id[:8]

    @property
    def identified(self) -> bool:
        """Return whether this passage has been identified."""
        return self.track_id is not None

    @property
    def window_ready(self) -> bool:
        """Return whether a full window of this passage's own audio is buffered."""
        return len(self.pcm) >= self.window_bytes

    def append(self, chunk: bytes, chunk_seconds: float) -> None:
        """Append audio, keeping only the newest window."""
        self.seconds += chunk_seconds
        self.pcm.extend(chunk)
        if (excess := len(self.pcm) - self.window_bytes) > 0:
            del self.pcm[:excess]
