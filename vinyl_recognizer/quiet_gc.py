"""
Run Python's garbage collection in a silence, so it does not come in the music.

A full collection pauses every thread of Music Assistant, its event loop too (it holds the GIL,
also in a worker thread): ~0.3 s on the HA Blue (2026-11-25), 0.75-1 s on an HA Green (GitHub
issue #5, 2026-12-23: ~344k tracked objects). Then Sendspin pads the live source with silence.
Python starts one by itself after a fixed number of smaller collections, wherever the music is;
collecting when all our sources are between tracks (or a session ends) starts that count again,
so the automatic one rarely falls in the music. MA-independent.

That was not enough (0.12 tests, 2026-12-05): automatic full collections still came in the music
after an MA restart (before the first silence) and during long unknown passages (many new
objects). So while one of our sessions runs, the heap is frozen (`gc.freeze`): Python's own
collections then walk only the objects made since the last freeze (2.5 ms instead of 67 ms for a
305k-object test heap on the HA Blue). Freezing costs nothing (a list splice); objects freed by
reference counting are freed as usual; only cyclic garbage among frozen objects waits for the
next full collection. When the last session ends the heap is thawed, so Music Assistant runs with
Python's normal collector again.

Two kinds of collection since 0.2.5 (issue #5: on a Green the full walk in every gap was longer
than the players' ~1 s buffer, and a vinyl gap of 3-5 s let it run into the next track):

- LIGHT, in every gap of at least LIGHT_SILENCE_SECONDS: collect with the heap still frozen, so
  only what was made since the last freeze is walked (0.7 ms on the Mac for a track's worth of new
  objects, against 98 ms for the full walk of the same heap), then freeze again. That keeps the
  unfrozen part small, which the full walk in every gap did before.
- FULL, thawed, only in a long silence and at most once per MIN_INTERVAL_SECONDS: frees the cyclic
  garbage among frozen objects too (on the Green ~300-1,000 objects per collection). How long the
  silence must be, the engine says (0.3, RecognitionEngine.full_collection_silence): 3 s after a
  side's last track, the side's end (30 s) while a record plays, else the withdraw time (12 s). At the end of
  a session only when it ended in such a silence: a player switch or a reconnect ends a session in
  the middle of the music, and the next one starts seconds later (0.3 session, 2026-12-24).
"""

from __future__ import annotations

import gc
import math
import time
from typing import Literal

# a full collection at most once per this many seconds
MIN_INTERVAL_SECONDS = 120.0
# a light collection once a gap has lasted this long (the passage is closed, the track has ended)
LIGHT_SILENCE_SECONDS = 3.0

Kind = Literal["light", "full"]
LIGHT: Kind = "light"
FULL: Kind = "full"


class QuietCollector:
    """Decide when and which collection may run, and run it (blocking: call in a worker thread)."""

    def __init__(
        self, full_silence_seconds: float, min_interval: float = MIN_INTERVAL_SECONDS
    ) -> None:
        """Start with no collection done; full ones need a silence of full_silence_seconds."""
        self.full_silence_seconds = full_silence_seconds
        self.min_interval = min_interval
        self._last_full = -math.inf
        self.running = False
        self.holding = False  # a session runs: keep the heap frozen between collections

    def hold(self) -> None:
        """Freeze the heap while a session runs (event loop thread; costs nothing)."""
        self.holding = True
        if not self.running:  # a collection in flight freezes again when it is done
            gc.freeze()

    def release(self) -> None:
        """Thaw the heap: the last session ended (event loop thread)."""
        self.holding = False
        if not self.running:  # a collection in flight thaws it when it is done
            gc.unfreeze()

    def collected(self) -> None:
        """Call on the event loop thread after `collect` returned: freeze again, or thaw."""
        self.running = False
        if self.holding:
            gc.freeze()
        else:  # the last session ended during a light collection (heap still frozen)
            gc.unfreeze()

    def wants_full(
        self, silence_seconds: float, now: float | None = None, full_after: float | None = None
    ) -> bool:
        """Return whether a silence this long may have the full collection now."""
        now = time.monotonic() if now is None else now
        needed = self.full_silence_seconds if full_after is None else full_after
        return silence_seconds >= needed and now - self._last_full >= self.min_interval

    def choose(  # noqa: PLR0913 - the facts of the silence, all keyword-only but the length
        self,
        silence_seconds: float,
        *,
        quiet: bool,
        done: Kind | None = None,
        at_session_end: bool = False,
        full_after: float | None = None,
        now: float | None = None,
    ) -> Kind | None:
        """
        Return which collection to run now, or None.

        silence_seconds: the shortest silence of our sources (or of the session that ended);
        quiet: no source of ours is in the music; done: what already ran in this silence;
        full_after: the silence a full collection needs now (the engines'), None: the default.
        """
        if self.running or not quiet or done == FULL:
            return None
        if self.wants_full(silence_seconds, now, full_after):
            return FULL
        # a light collection only with the heap frozen (thawed, it would walk everything)
        if done is None and not at_session_end and self.holding:
            return LIGHT if silence_seconds >= LIGHT_SILENCE_SECONDS else None
        return None

    def collect(self, kind: Kind, now: float | None = None) -> int:
        """Run a collection; return the number of unreachable objects."""
        if kind == FULL:
            self._last_full = time.monotonic() if now is None else now
            gc.unfreeze()
        return gc.collect()


def tracked_objects() -> int:
    """
    Return how many objects the collector tracks in the whole process (blocking, ~1 list).

    A full collection walks all of them: ~1 ms per 1,000 on the HA Blue (2026-12-04). Logged
    at debug level after each full collection, to see whether Music Assistant's heap grows
    during a session (the pause grew from 334 to 539 ms on 2026-12-04). Not after a light one:
    listing ~344k objects stalled the loop ~194 ms on an HA Green (issue #5).
    """
    return len(gc.get_objects())
