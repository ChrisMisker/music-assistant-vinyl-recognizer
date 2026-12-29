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
  side's last track, else the side's end (30 s), with or without a record (12 s without one until
  2026-12-29: issue #5, a needle move or record change takes 10-30 s). At the end of
  a session only when it ended in such a silence: a player switch or a reconnect ends a session in
  the middle of the music, and the next one starts seconds later (0.3 session, 2026-12-24).

Since 0.3 (2026-12-25) the full walk also waits until the frozen heap has grown by FULL_AFTER_GROWTH
since the last one: Python's own rule for its full collections (it skips them until the long-lived
objects grew by 25 %). Cyclic garbage among frozen objects stays frozen, so it counts in that growth:
what waits is bounded as in Music Assistant without us. Each light collection counts the objects it
is about to freeze (its survivors, a short list); the whole frozen heap is counted once per session
and after a full walk, by the next light collection. Nothing lists the whole heap just for a log line:
listing all ~344k objects (gc.get_objects without a generation) stalled an HA Green 164-206 ms after each full walk (issue #5,
2026-12-29); the debug line after a full walk says the frozen heap is counted next.
Why: on the HA Blue the heap stayed flat (277.5k -> 280.2k tracked objects in 45 min), each full
walk freed only ~300-6,000 objects, yet paused everything 0.3-0.4 s (~1 s on a Green), and Music
Assistant's loop watchdog named Vinyl Recognizer for it (a provider holding the loop >= ~0.35 s).
Without growth, a session ends with the heap thawed and Python's own collector takes over.
Music Assistant itself freezes the objects of its start since server #8957 (2026-12-13: a full
collection over them took ~180 ms on an N355) and thaws them when it unloads a provider loaded at
startup. So (2026-12-29): when the heap was frozen before our first session, the end of the last
session leaves it frozen (thawing would undo the server's freeze until its next restart), and when
the server thaws it during a session (a provider reloaded), `refreeze` freezes it again at once.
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
# a full collection only once the frozen heap grew by this share since the last one (Python's rule)
FULL_AFTER_GROWTH = 0.25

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
        # the frozen heap after the last full walk (None: not counted yet) and what froze since
        self.frozen_base: int | None = None
        self.frozen_since = 0
        self._recount = True  # a session started: count the whole frozen heap once
        self.running = False
        self.holding = False  # a session runs: keep the heap frozen between collections
        # Music Assistant froze its own startup objects (server #8957): leave the heap frozen
        # when the last session ends instead of thawing it (see the module docstring)
        self.server_freezes = False

    def hold(self) -> None:
        """Freeze the heap while a session runs (event loop thread; costs nothing)."""
        if not self.holding and not self.running and not self.server_freezes:
            # objects frozen before our first session: the server's own (one list walk, once)
            self.server_freezes = gc.get_freeze_count() > 0
        self.holding = True
        self._recount = True  # what Music Assistant made between sessions is frozen now too
        if not self.running:  # a collection in flight freezes again when it is done
            gc.freeze()

    def refreeze(self) -> None:
        """
        Freeze again after Music Assistant thawed the heap (event loop thread; costs nothing).

        The server gives its frozen startup objects back when it unloads a provider loaded at
        startup (`gc.unfreeze`, server #8957): that thaws what our session froze too, and the next
        collection, ours or Python's, walks the whole heap (2026-12-29: a light one took 535 ms
        while Music Assistant reloaded its Home Assistant provider).
        """
        if self.holding and not self.running:  # a collection in flight freezes when it is done
            gc.freeze()
            self._recount = True

    def release(self) -> None:
        """Thaw the heap, unless the server keeps its own frozen: the last session ended."""
        self.holding = False
        if not self.running:  # a collection in flight thaws it when it is done
            self._thaw()

    def collected(self) -> None:
        """Call on the event loop thread after `collect` returned: freeze again, or thaw."""
        self.running = False
        if self.holding:
            gc.freeze()
        else:  # the last session ended during a light collection (heap still frozen)
            self._thaw()

    def _thaw(self) -> None:
        if self.server_freezes:
            gc.freeze()  # as the server leaves it: its next provider unload gives everything back
        else:
            gc.unfreeze()

    def wants_full(
        self, silence_seconds: float, now: float | None = None, full_after: float | None = None
    ) -> bool:
        """Return whether a silence this long may have the full collection now."""
        now = time.monotonic() if now is None else now
        needed = self.full_silence_seconds if full_after is None else full_after
        return (
            silence_seconds >= needed
            and now - self._last_full >= self.min_interval
            and self.grown()
        )

    def grown(self) -> bool:
        """Return whether the frozen heap grew enough since the last full walk to need another."""
        if self.frozen_base is None:
            return False
        return self.frozen_since >= self.frozen_base * FULL_AFTER_GROWTH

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
            found = gc.collect()
            self.frozen_base = None  # counted at the next light collection, after the freeze
            self.frozen_since = 0
            return found
        found = gc.collect()
        if self.frozen_base is None or self._recount:
            # once per session and full walk: the whole frozen list (~15 ms on the HA Blue)
            frozen = gc.get_freeze_count()
            if self.frozen_base is None or frozen < self.frozen_base:  # Python collected meanwhile
                self.frozen_base = frozen
            self.frozen_since = frozen - self.frozen_base
            self._recount = False
        # the survivors, frozen when this returns (a short list: only what is not frozen yet)
        self.frozen_since += sum(len(gc.get_objects(generation)) for generation in range(3))
        return found
