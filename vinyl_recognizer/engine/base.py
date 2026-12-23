"""
What every part of the engine shares: the engine it belongs to, and the other parts.

A part answers one question about the stream (see each module's docstring) and owns its answer;
it reaches the engine's shared state as ``self.engine.<name>`` and the other parts by name
(``self.timeline``, ``self.song`` ...), so a call across parts reads as what it is.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import logging
    from collections.abc import Awaitable, Callable, Coroutine

    from ..database import FingerprintDatabase
    from .core import RecognitionEngine
    from .memory import MemoryPart
    from .passage import Passage
    from .play import PlayPart
    from .record import RecordPart
    from .segment import SegmentPart
    from .service import ServicePart
    from .song import SongPart
    from .speed import SpeedPart
    from .timeline import TimelinePart


class Part:
    """One part of the engine (Segment, Song, Timeline, Record, Play, Memory, Service, Speed)."""

    def __init__(self, engine: RecognitionEngine) -> None:
        """Belong to engine."""
        self.engine = engine

    # the shared context, used by every part
    @property
    def logger(self) -> logging.Logger | logging.LoggerAdapter[logging.Logger]:
        """Return the engine's logger (it names the recognition service)."""
        return self.engine.logger

    @property
    def db(self) -> FingerprintDatabase:
        """Return the fingerprint database (call it through run_blocking)."""
        return self.engine.db

    @property
    def run_blocking(self) -> Callable[..., Awaitable[Any]]:
        """Return the engine's way to run blocking work off the event loop."""
        return self.engine.run_blocking

    def is_current(self, passage: Passage) -> bool:
        """Return whether passage is still the open one (the stale-task guard)."""
        return self.engine.is_current(passage)

    def in_background(self, coro: Coroutine[Any, Any, None]) -> None:
        """Run DB bookkeeping for an already closed passage without blocking the stream."""
        self.engine.in_background(coro)

    # the other parts
    @property
    def segment(self) -> SegmentPart:
        """Return the Segment part."""
        return self.engine.segment

    @property
    def song(self) -> SongPart:
        """Return the Song part."""
        return self.engine.song

    @property
    def timeline(self) -> TimelinePart:
        """Return the Timeline part."""
        return self.engine.timeline

    @property
    def record(self) -> RecordPart:
        """Return the Record part."""
        return self.engine.record

    @property
    def play(self) -> PlayPart:
        """Return the Play part."""
        return self.engine.play

    @property
    def memory(self) -> MemoryPart:
        """Return the Memory part."""
        return self.engine.memory

    @property
    def service(self) -> ServicePart:
        """Return the Service part (the one place that asks Shazam or AudD)."""
        return self.engine.service

    @property
    def speed(self) -> SpeedPart:
        """Return the Speed part (playback speed and noise floor calibration)."""
        return self.engine.speed
