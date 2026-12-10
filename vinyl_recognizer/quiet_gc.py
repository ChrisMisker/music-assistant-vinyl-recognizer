"""
Run Python's full garbage collection in a silence, so it does not come in the music.

A full collection pauses every thread of Music Assistant, its event loop too: ~0.3 s on the HA
Blue (2026-11-25). Then Sendspin pads the live source with 100 ms of silence. Python starts one
by itself after a fixed number of smaller collections, wherever the music is; collecting when
all our sources are between tracks (or a session ends) starts that count again, so the automatic
one rarely falls in the music. In a silence the padding is inaudible. MA-independent.

That was not enough (0.12 tests, 2026-12-05): automatic full collections still came in the music
after an MA restart (before the first silence) and during long unknown passages (many new
objects). So while one of our sessions runs, the heap is frozen (`gc.freeze`): Python's own
collections then walk only the objects made since the last freeze (2.5 ms instead of 67 ms for a
305k-object test heap on the HA Blue), and the full walk of everything runs only here, in a
silence, with the heap thawed for it and frozen again afterwards. Freezing costs nothing (a list
splice); objects freed by reference counting are freed as usual; only cyclic garbage among frozen
objects waits for the next quiet collection. When the last session ends the heap is thawed, so
Music Assistant runs with Python's normal collector again.
"""

from __future__ import annotations

import gc
import math
import time

# at most one forced collection per this many seconds (short gaps follow each other on a side)
MIN_INTERVAL_SECONDS = 120.0
# collect once a gap has lasted this long (the passage is closed, the track has really ended)
SILENCE_SECONDS = 3.0


class QuietCollector:
    """Decide when a full collection may run, and run it (blocking: call in a worker thread)."""

    def __init__(self, min_interval: float = MIN_INTERVAL_SECONDS) -> None:
        """Start with no collection done yet."""
        self.min_interval = min_interval
        self._last = -math.inf
        self.running = False
        self.holding = False  # a session runs: keep the heap frozen between quiet collections

    def hold(self) -> None:
        """Freeze the heap while a session runs (event loop thread; costs nothing)."""
        self.holding = True
        if not self.running:  # a quiet collection in flight freezes again when it is done
            gc.freeze()

    def release(self) -> None:
        """Thaw the heap: the last session ended (event loop thread)."""
        self.holding = False
        if not self.running:  # a quiet collection in flight has thawed it already
            gc.unfreeze()

    def collected(self) -> None:
        """Call on the event loop thread after `collect` returned: freeze again if holding."""
        self.running = False
        if self.holding:
            gc.freeze()

    def due(self, *, quiet: bool, now: float | None = None) -> bool:
        """Return whether to collect now; quiet = no source of ours is in the music."""
        now = time.monotonic() if now is None else now
        return quiet and not self.running and now - self._last >= self.min_interval

    def collect(self, now: float | None = None) -> int:
        """Run a full collection of the whole heap; return the number of unreachable objects."""
        self._last = time.monotonic() if now is None else now
        gc.unfreeze()
        return gc.collect()


def tracked_objects() -> int:
    """
    Return how many objects the collector tracks in the whole process (blocking, ~1 list).

    A full collection walks all of them: ~1 ms per 1,000 on the HA Blue (2026-12-04). Logged
    at debug level after each quiet collection, to see whether Music Assistant's heap grows
    during a session (the pause grew from 334 to 539 ms on 2026-12-04).
    """
    return len(gc.get_objects())
