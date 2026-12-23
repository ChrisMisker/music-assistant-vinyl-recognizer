"""
Recognition state machine for one live stream, independent of Music Assistant.

Model
-----
A *stream* (one MA analysis session) is a sequence of *passages*: continuous pieces of
music between confirmed silence gaps. An MA session is NOT a track; a whole record side
(or several) can play in one session.

    GAP  --audio resumes-->  PASSAGE(unidentified) --local hit / AudD hit--> PASSAGE(identified)
     ^                                  |                                          |
     +---------- confirmed gap ---------+------------------------------------------+

Invariants
----------
* A confirmed gap is a hard PCM boundary: no window ever mixes audio from two passages.
* A passage never matches references it learned itself (exclude_passage_id), but references
  from every earlier passage, including earlier in the same session, are eligible.
* An identified passage only learns; it does not keep matching. The lookup windows it
  computed while still unknown are stored too, so a track's start is learned as well.
* Every async task captures its Passage object and re-checks `self.passage is passage`
  before any state change, metadata report or DB write, so a late result from passage N
  can never touch passage N+1.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from typing import TYPE_CHECKING, Any

from ..fingerprints import PANAKO_FRAME_SECONDS, Fingerprints, PcmFormat, pcm_dbfs
from ..speed_calibration import SpeedCalibration, wall_clock
from . import rules
from .memory import MemoryPart
from .names import describe
from .play import PlayPart
from .record import AwaitingNeighbour, RecentPlay, RecordPart
from .segment import GapDetector, GapEvent, GapSettings, SegmentPart
from .service import ServicePart
from .song import SongPart
from .speed import SpeedPart
from .timeline import TimelinePart

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine
    from contextlib import AbstractContextManager

    from ..collection import CollectionTrack, RecordSource
    from ..database import FingerprintDatabase
    from ..history import PlayRecord, PlayUpdate
    from ..noise_floor import NoiseFloor
    from ..recognition import NoMatch
    from .passage import Passage


class _ServiceNamed(logging.LoggerAdapter):  # type: ignore[type-arg]
    """
    Name the recognition service in log messages.

    "AudD" in a message becomes the engine's service_name ("Shazam", "Shazam + AudD"). The
    messages were written when AudD was the only service; the speed-calibration ones only run
    with AudD alone, so they stay right.
    """

    def __init__(self, logger: logging.Logger, engine: RecognitionEngine) -> None:
        """Log through logger, naming engine.service_name."""
        super().__init__(logger, {})
        self._engine = engine

    def process(self, msg: Any, kwargs: Any) -> tuple[Any, Any]:
        """Put the service's name in the message."""
        name = self._engine.service_name
        if isinstance(msg, str) and name != "AudD":
            msg = msg.replace("AudD", name)
        return msg, kwargs


class RecognitionEngine:
    """
    Gap/passage state machine plus recognition and learning for one stream.

    Dependencies are injected so the engine can be tested without Music Assistant:
    - fingerprint: async PCM window -> density-reduced hashes (CPU work offloaded)
    - db: FingerprintDatabase (called through run_blocking)
    - audd: async WAV -> metadata | None, raising RecognitionError on failure; None if no service
    - publish: report metadata to MA; False means stop recognizing this stream
    - spawn: start a background task
    """

    def __init__(  # noqa: PLR0913, PLR0915 - injected dependencies keep the engine testable
        self,
        *,
        fmt: PcmFormat,
        gap_settings: GapSettings,
        fingerprint: Callable[[bytes, int], Awaitable[Fingerprints]],
        db: FingerprintDatabase,
        audd: Callable[[bytes], Awaitable[dict[str, Any] | NoMatch | None]] | None,
        publish: Callable[[dict[str, Any]], bool],
        spawn: Callable[[Coroutine[Any, Any, None]], asyncio.Task[None]],
        logger: logging.Logger,
        run_blocking: Callable[..., Awaitable[Any]] = asyncio.to_thread,
        save_sample: Callable[[bytes, dict[str, Any]], Awaitable[None]] | None = None,
        audd_speed_percent: float = 0.0,
        postpone_audd: bool = True,
        fast_start_seconds: float = 0.0,
        frame_seconds: float = PANAKO_FRAME_SECONDS,
        lookup_phases: int = 1,
        audd_thorough: bool = False,
        service_name: str = "AudD",
        first_attempt_seconds: float = rules.AUDD_FIRST_ATTEMPT_SECONDS,
        timed: Callable[[str], AbstractContextManager[None]] | None = None,
        speed_calibration: SpeedCalibration | None = None,
        save_calibration: Callable[[SpeedCalibration], Awaitable[None]] | None = None,
        clock: Callable[[], float] = wall_clock,
        noise_floor: NoiseFloor | None = None,
        save_noise_floor: Callable[[NoiseFloor], Awaitable[None]] | None = None,
        records: RecordSource | None = None,
        play_log: Callable[[PlayRecord | PlayUpdate], None] | None = None,
        check_predictions: bool = False,
        catalogue_length: Callable[[str], Awaitable[float | None]] | None = None,
    ) -> None:
        """
        Create the engine; the stream starts inside a passage.

        With speed_calibration the AudD speed is learned (see speed_calibration.py) and
        audd_speed_percent is ignored; without it audd_speed_percent is the fixed correction.
        With noise_floor the gap thresholds follow the learned noise floor (see noise_floor.py)
        instead of gap_settings' levels; min_gap_seconds still applies.
        """
        self.fmt = fmt
        self.gap = GapDetector(gap_settings, noise_floor)
        self.noise_floor = noise_floor
        self.save_noise_floor = save_noise_floor
        self.reported_floor = noise_floor.learned if noise_floor is not None else None
        self.quiet_start_logged = False  # the start floor for quiet music is logged once
        self.fingerprint = fingerprint
        self.db = db
        self.audd = audd
        self.catalogue_length = catalogue_length
        self.save_sample = save_sample
        self.audd_speed_percent = audd_speed_percent
        self.calibration = speed_calibration
        self.save_calibration = save_calibration
        self.clock = clock
        self.postpone_audd = postpone_audd
        self.fast_start_seconds = fast_start_seconds
        self.lookup_phases = max(1, lookup_phases)
        self.audd_thorough = audd_thorough
        self.service_name = service_name  # who answers samples, for the logs: Shazam, AudD, ...
        # passage seconds of the first sample (its window ends there; at least one full window)
        self.first_attempt_seconds = max(float(rules.SAMPLE_SECONDS), first_attempt_seconds)
        self.soft_boundaries = 0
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
        self.last_close_at = 0.0  # stream seconds when the last passage closed
        # a length measured at a gap, kept until the next passage shows the gap was not a quiet
        # moment inside the same song (Hard Day's 0:25 noted 22.6 and 18.8 s, 2026-11-21)
        # (track id, length, silence threshold it was measured at) of the last gap
        self.pending_length: tuple[int, float, float] | None = None
        self.dropout_seconds = 0.0
        self.shown_passage_id: str | None = None  # passage whose track MA shows
        self.background: set[asyncio.Task[None]] = set()
        self.frame_seconds = frame_seconds
        self.timed = timed
        self.publish_to_ma = publish
        self.last_report: dict[str, Any] | None = None
        self.play_log = play_log
        # ask the service once about every predicted track (a free service: Shazam)
        self.check_predictions = check_predictions
        self._spawn = spawn
        self.run_blocking = run_blocking
        self.hole_cache: tuple[bytes, tuple[int, float]] | None = None
        self.logger = _ServiceNamed(logger, self)
        self.window_bytes = fmt.bytes_per_second * rules.SAMPLE_SECONDS
        self.stream_seconds = 0.0
        self.stopped = False
        self.task: asyncio.Task[None] | None = None
        # While a service request waits for its answer (Shazam's 429 retries: up to 80 s), lookups
        # and learning go on in a second task (0.1.2; before, the windows of that time were never
        # fingerprinted: Kurt Vile B2 2026-12-12 learned nothing between 12 and 89 s).
        self.side_task: asyncio.Task[None] | None = None
        self.service_waiting: Passage | None = None  # an unidentified passage's request in flight
        self.service_busy = False  # any request in flight: no second one meanwhile
        self._side = False  # the step _schedule starts goes to the side task
        self.last_audd_at: float | None = None  # stream clock
        self.audd_backoff_seconds = 0
        self.audd_blocked_until = 0.0
        self.warned_no_token = False
        self.collection = records
        # bumped at every passage close and side end: a late prediction for an older moment is
        # discarded; the prediction prepared during the current gap waits here
        self.record_epoch = 0
        self.next_prediction: CollectionTrack | None = None
        self.record_release: int | None = None  # the record identified last (a tie breaker)
        # the record tracks the passage before the current one could be (an order tie breaker)
        self.previous_record_tracks: tuple[CollectionTrack, ...] = ()
        # a predicted passage without a length, waiting for its neighbour (see NEIGHBOUR_*)
        self.awaiting_neighbour: AwaitingNeighbour | None = None
        self.last_track_checked: AwaitingNeighbour | None = None  # checked at the shorter silence
        self.recent_plays: deque[RecentPlay] = deque(maxlen=rules.RECENT_PLAYS_LOOKED_BACK)
        # the parts, one per question (see each module's docstring)
        self.segment = SegmentPart(self)
        self.song = SongPart(self)
        self.timeline = TimelinePart(self)
        self.record = RecordPart(self)
        self.play = PlayPart(self)
        self.memory = MemoryPart(self)
        self.service = ServicePart(self)
        self.speed = SpeedPart(self)
        self.passage: Passage | None = None
        # Start inside a passage so music already playing is recognized; an idle
        # source simply closes it after min_gap_seconds without ever fingerprinting.
        self.segment.open_passage("stream started").opens_side = True

    def feed(self, chunk: bytes) -> None:
        """Process one PCM chunk. Never blocks; heavy work runs in a task."""
        if self.stopped or not chunk:
            return
        chunk_seconds = len(chunk) / self.fmt.bytes_per_second
        self.stream_seconds += chunk_seconds
        # Classify the chunk BEFORE it is buffered: a gap must be a hard boundary.
        level = pcm_dbfs(chunk, self.fmt)
        if self.noise_floor is not None:
            self.speed.feed_noise_floor(self.noise_floor, level, chunk_seconds)
        event = self._gap_event(level, chunk_seconds)
        if event is GapEvent.GAP:
            self.segment.close_passage(level, chunk_seconds)
        elif event is GapEvent.RESUME:
            self.segment.resume(level)
        elif (passage := self.passage) is not None and self.segment.past_track_end(passage):
            self.segment.at_track_end(passage)
        if self.passage is None:
            if (
                self.pending_length is not None
                and self.stream_seconds - self.last_close_at
                > rules.PENDING_LENGTH_MAX_SILENCE_SECONDS
            ):
                self.timeline.commit_pending_length()  # a long silence: the song had ended
            if (
                self.shown_passage_id is not None
                and self.gap.in_gap
                and self.gap.silence_seconds >= rules.WITHDRAW_AFTER_SILENCE_SECONDS
            ):
                self.play.withdraw_shown_track(
                    f"{rules.WITHDRAW_AFTER_SILENCE_SECONDS:.0f}s of silence"
                )
            self.record.at_side_end()
            return  # inside a gap: no buffering, fingerprinting, matching or AudD
        self.passage.append(chunk, chunk_seconds)
        self._schedule(self.passage)

    def _gap_event(self, level: float, chunk_seconds: float) -> GapEvent | None:
        """Update the gap detector, treating a short run of digital zeros as a dropout."""
        if level <= rules.DROPOUT_DBFS and not self.gap.in_gap:
            self.dropout_seconds += chunk_seconds
            identified = self.passage is not None and self.passage.identified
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
                self.passage.short_id if self.passage else "-",
            )
            self.dropout_seconds = 0.0
        return self.gap.update(level, chunk_seconds)

    def close(self) -> None:
        """Stop the stream and cancel in-flight work."""
        if self.passage is not None:
            self.play.log_play(self.passage)
            self.record.merge_into_record_name(self.passage)
        self.timeline.commit_pending_length()
        self.stopped = True
        self.passage = None
        for task in (self.task, self.side_task):
            if task is not None and not task.done():
                task.cancel()

    def records_changed(self) -> None:
        """
        Look the playing passage up again: new records can be asked about (guess.py).

        The identified passage that plays now was looked up before they were known: look it up
        again, so the record's names show and the next track can be predicted at the gap.
        """
        passage = self.passage
        if (
            self.collection is None
            or self.stopped
            or passage is None
            or not passage.identified
            or passage.record_tracks
            or passage.metadata is None
        ):
            return
        self.in_background(self.record.attach_record(passage, None))

    @property
    def base_speed_percent(self) -> float:
        """Return the AudD speed correction in use (the Speed part's), for the provider's log."""
        return self.speed.base_speed_percent

    def is_current(self, passage: Passage) -> bool:
        """Return whether passage is still the open one: the guard every task checks after an await."""
        return not self.stopped and self.passage is passage

    def _schedule(self, passage: Passage) -> None:  # noqa: PLR0911 - one return per case
        if not self.slot_free(passage):
            return
        if not passage.window_ready:
            if not passage.identified and passage.seconds >= passage.next_local_at:
                passage.next_local_at = min(
                    passage.seconds + rules.EARLY_LOOKUP_INTERVAL_SECONDS,
                    float(rules.SAMPLE_SECONDS),
                )
                self.start(self.song.recognize(passage, bytes(passage.pcm), passage.seconds))
            return
        if passage.identified:
            if passage.learning_capped and self.segment.end_check_due(passage, passage.seconds):
                # learning stopped before the (distrusted) end, but the check is still due
                self.start(
                    self.segment.check_end_safely(passage, bytes(passage.pcm), passage.seconds)
                )
                return
            if passage.seconds < passage.next_learn_at or passage.learning_capped:
                return
            if (
                passage.track_end_at is not None
                and passage.seconds > passage.track_end_at - self.memory.learn_guard(passage)
            ):
                passage.learning_capped = True
                self.logger.info(
                    "Passage %s: stopped learning %ds before the expected end of %s (%.0fs)",
                    passage.short_id,
                    self.memory.learn_guard(passage),
                    describe(passage.metadata),
                    passage.track_end_at,
                )
                return
            limit = self.memory.learn_limit(passage)
            if passage.seconds > limit:
                passage.learning_capped = True
                self.logger.info("Passage %s: stopped learning after %ds", passage.short_id, limit)
                return
            passage.next_learn_at = passage.seconds + rules.LEARN_INTERVAL_SECONDS
            self.start(self.memory.learn(passage, bytes(passage.pcm), passage.seconds))
            return
        if passage.seconds >= passage.next_local_at:
            passage.next_local_at = passage.seconds + rules.LOCAL_INTERVAL_SECONDS
            self.start(self.song.recognize(passage, bytes(passage.pcm), passage.seconds))

    def slot_free(self, passage: Passage) -> bool:
        """Return whether a step may start now; set whether it goes to the side task."""
        self._side = False
        if self.task is None or self.task.done():
            return True
        if self.service_waiting is not passage or (
            self.side_task is not None and not self.side_task.done()
        ):
            return False
        self._side = True  # the service keeps the task waiting: look up and learn beside it
        return True

    def start(self, coro: Coroutine[Any, Any, None]) -> None:
        """Run a scheduled step: in the main task, or beside a request that waits (_schedule)."""
        if self._side:
            self.side_task = self._spawn(coro)
        else:
            self.task = self._spawn(coro)

    def in_background(self, coro: Coroutine[Any, Any, None]) -> None:
        """Run DB bookkeeping for an already closed passage without blocking the stream."""
        task = self._spawn(coro)
        self.background.add(task)
        task.add_done_callback(self.background.discard)
