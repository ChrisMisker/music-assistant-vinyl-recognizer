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
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..fingerprints import PANAKO_FRAME_SECONDS, Fingerprints, PcmFormat, pcm_levels
from ..speed_calibration import SpeedCalibration, wall_clock
from . import rules
from .memory import MemoryPart
from .play import PlayPart
from .record import RecordPart
from .segment import GapEvent, GapSettings, SegmentPart
from .service import ServicePart
from .song import SongPart
from .speed import SpeedPart
from .timeline import TimelinePart

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine
    from contextlib import AbstractContextManager

    from ..collection import RecordSource
    from ..database import FingerprintDatabase
    from ..history import PlayRecord, PlayUpdate
    from ..noise_floor import NoiseFloor
    from ..recognition import NoMatch
    from .passage import Passage
    from .play import PlayHandover
    from .record import RecordHandover


@dataclass(frozen=True)
class Handover:
    """
    What a session's engine leaves for the next session of the same source.

    A player switch restarts Music Assistant's analysis session, mid-song (Lover's Cross,
    2026-12-21); a source going idle and back starts a new one between sides (Live In Paris,
    2026-11-19). Each part hands over its own state and takes it back (hand_over, take_over).
    """

    ended_wall: float  # wall clock when the session ended
    silent_for: float  # seconds of silence before it ended (0: inside a passage)
    record: RecordHandover | None
    play: PlayHandover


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
        name = self._engine.service.service_name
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

    def __init__(  # noqa: PLR0913 - injected dependencies keep the engine testable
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
        vary_speed: bool = True,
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
        handover: Handover | None = None,
    ) -> None:
        """
        Create the engine; the stream starts inside a passage.

        With handover (from the source's previous session, Handover) the record in context and
        the last play are carried on.

        With speed_calibration the AudD speed is learned (see speed_calibration.py) and
        audd_speed_percent is ignored; without it audd_speed_percent is the fixed correction.
        vary_speed=False sends every sample at that correction (Shazam: no speed pattern).
        With noise_floor the gap thresholds follow the learned noise floor (see noise_floor.py)
        instead of gap_settings' levels; min_gap_seconds still applies.
        """
        self.fmt = fmt
        self.db = db
        self.clock = clock
        self.background: set[asyncio.Task[None]] = set()
        self.frame_seconds = frame_seconds
        self._spawn = spawn
        self.run_blocking = run_blocking
        self.logger = _ServiceNamed(logger, self)
        self.window_bytes = fmt.bytes_per_second * rules.SAMPLE_SECONDS
        self.stream_seconds = 0.0
        self.stopped = False
        self.task: asyncio.Task[None] | None = None
        # While a service request waits for its answer (Shazam's 429 retries: up to 80 s), lookups
        # and learning go on in a second task (0.1.2; before, the windows of that time were never
        # fingerprinted: Kurt Vile B2 2026-12-12 learned nothing between 12 and 89 s).
        self.side_task: asyncio.Task[None] | None = None
        self._side = False  # the step _schedule starts goes to the side task
        # the parts, one per question (see each module's docstring)
        self.segment = SegmentPart(
            self,
            gap_settings=gap_settings,
            noise_floor=noise_floor,
            first_attempt_seconds=first_attempt_seconds,
            timed=timed,
        )
        self.song = SongPart(
            self,
            fingerprint=fingerprint,
            postpone_audd=postpone_audd,
            fast_start_seconds=fast_start_seconds,
            lookup_phases=lookup_phases,
        )
        self.timeline = TimelinePart(self, catalogue_length=catalogue_length)
        self.record = RecordPart(self, check_predictions=check_predictions, records=records)
        self.play = PlayPart(self, publish=publish, play_log=play_log)
        self.memory = MemoryPart(self)
        self.service = ServicePart(
            self,
            audd=audd,
            save_sample=save_sample,
            audd_thorough=audd_thorough,
            vary_speed=vary_speed,
            service_name=service_name,
        )
        self.speed = SpeedPart(
            self,
            noise_floor=noise_floor,
            save_noise_floor=save_noise_floor,
            audd_speed_percent=audd_speed_percent,
            speed_calibration=speed_calibration,
            save_calibration=save_calibration,
        )
        self.passage: Passage | None = None
        silent_for = None
        if handover is not None:
            age = max(0.0, clock() - handover.ended_wall)
            silent_for = handover.silent_for + age
            if handover.record is not None:
                self.record.take_over(handover.record, silent_for)
            self.play.take_over(handover.play, age)
        # Start inside a passage so music already playing is recognized; an idle
        # source simply closes it after min_gap_seconds without ever fingerprinting.
        self.segment.start_stream(silent_for)

    def feed(self, chunk: bytes) -> None:
        """Process one PCM chunk. Never blocks; heavy work runs in a task."""
        if self.stopped or not chunk:
            return
        chunk_seconds = len(chunk) / self.fmt.bytes_per_second
        self.stream_seconds += chunk_seconds
        # Classify the chunk BEFORE it is buffered: a gap must be a hard boundary.
        level, parts = pcm_levels(chunk, self.fmt, rules.GAP_PARTS_PER_CHUNK)
        if self.speed.noise_floor is not None:
            self.speed.feed_noise_floor(self.speed.noise_floor, level, chunk_seconds)
        event = self.segment.gap_event(level, chunk_seconds, parts)
        if event is GapEvent.GAP:
            self.segment.close_passage(level, chunk_seconds)
        elif event is GapEvent.RESUME:
            self.segment.resume(level)
        elif (passage := self.passage) is not None and self.segment.past_track_end(passage):
            self.segment.at_track_end(passage)
        if self.passage is None:
            if (
                self.timeline.pending_length is not None
                and self.stream_seconds - self.segment.last_close_at
                > rules.PENDING_LENGTH_MAX_SILENCE_SECONDS
            ):
                self.timeline.commit_pending_length()  # a long silence: the song had ended
            if (
                self.play.shown_passage_id is not None
                and self.segment.gap.in_gap
                and self.segment.gap.silence_seconds >= rules.WITHDRAW_AFTER_SILENCE_SECONDS
                and not self.record.show_waiting_prediction()  # the next track of the record
            ):
                self.play.withdraw_shown_track(
                    f"{rules.WITHDRAW_AFTER_SILENCE_SECONDS:.0f}s of silence"
                )
            self.record.at_side_end()
            return  # inside a gap: no buffering, fingerprinting, matching or AudD
        self.passage.append(chunk, chunk_seconds)
        self._schedule(self.passage)

    def close(self) -> Handover:
        """Stop the stream and cancel in-flight work; return what the next session carries on."""
        silent_for = self.segment.end_stream()
        if self.passage is not None:
            self.play.log_play(self.passage)
            self.record.merge_into_record_name(self.passage)
            self.play.note_closed(self.passage, at_gap=True)  # as if a gap closed it now
        self.timeline.commit_pending_length()
        self.stopped = True
        self.passage = None
        for task in (self.task, self.side_task):
            if task is not None and not task.done():
                task.cancel()
        return Handover(self.clock(), silent_for, self.record.hand_over(), self.play.hand_over())

    def records_changed(self) -> None:
        """
        Look the playing passage up again: new records can be asked about (guess.py).

        The identified passage that plays now was looked up before they were known: look it up
        again, so the record's names show and the next track can be predicted at the gap.
        """
        if self.record.collection is not None and not self.stopped:
            self.in_background(self.play.place_earlier())  # plays that ended on no record
        passage = self.passage
        if (
            self.record.collection is None
            or self.stopped
            or passage is None
            or not passage.identified
            or any(not t.from_history for t in passage.record_tracks)  # a side played before: again
            or passage.metadata is None
        ):
            return
        self.in_background(self.record.attach_record(passage, None))

    def full_collection_silence(self) -> float:
        """Return how long the current silence must last for a full garbage collection."""
        return self.record.full_collection_silence()

    @property
    def base_speed_percent(self) -> float:
        """Return the AudD speed correction in use (the Speed part's), for the provider's log."""
        return self.speed.base_speed_percent

    def is_current(self, passage: Passage) -> bool:
        """Return whether passage is still the open one: the guard every task checks after an await."""
        return not self.stopped and self.passage is passage

    def _schedule(self, passage: Passage) -> None:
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
            if self.memory.learn_due(passage):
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
        if self.service.service_waiting is not passage or (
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
