"""
Hand the GIL back to the event loop sooner while one of our sessions runs.

Every time the event loop thread releases the GIL (numpy on a 1 s chunk does, several times per
chunk; so does every socket call), a busy worker thread takes it and keeps it until Python's
switch interval forces it back: 5 ms by default. A chunk's few numpy calls then cost ~110 ms
instead of ~3 ms on the HA Blue whenever any thread runs pure Python (our evidence, row building
or Music Assistant's own work): measured 2026-12-05, the cause of the 70-110 ms event loop stalls
with only worker-thread work "in flight". At 1 ms the same chunk took 26 ms and the busy worker
~4 % longer. Process-wide, so it is set only while a session runs and restored after the last
one (unless something else changed it in between). MA-independent.
"""

from __future__ import annotations

import sys

SESSION_SWITCH_INTERVAL_SECONDS = 0.001


class SwitchInterval:
    """Shorten sys.setswitchinterval while held, restore the previous value on release."""

    def __init__(self, seconds: float = SESSION_SWITCH_INTERVAL_SECONDS) -> None:
        """Remember nothing yet; seconds is the interval while held."""
        self.seconds = seconds
        self._previous: float | None = None

    def hold(self) -> None:
        """Set the short interval (a session started); idempotent."""
        if self._previous is None:
            self._previous = sys.getswitchinterval()
            if self._previous > self.seconds:
                sys.setswitchinterval(self.seconds)

    def release(self) -> None:
        """Restore the previous interval (the last session ended), if it is still ours."""
        if self._previous is None:
            return
        if sys.getswitchinterval() == self.seconds:
            sys.setswitchinterval(self._previous)
        self._previous = None
