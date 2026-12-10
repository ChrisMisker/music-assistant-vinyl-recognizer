"""Tests for the shorter GIL switch interval while a session runs (MA-independent)."""

from __future__ import annotations

import sys

from vinyl_recognizer.switch_interval import SwitchInterval


def test_short_while_held_and_restored_after() -> None:
    before = sys.getswitchinterval()
    interval = SwitchInterval(0.001)
    try:
        interval.hold()
        interval.hold()  # a second session: still the original to restore
        assert sys.getswitchinterval() == 0.001
        interval.release()
        assert sys.getswitchinterval() == before
        interval.release()  # nothing held: no change
        assert sys.getswitchinterval() == before
    finally:
        sys.setswitchinterval(before)


def test_someone_elses_change_is_left_alone() -> None:
    before = sys.getswitchinterval()
    interval = SwitchInterval(0.001)
    try:
        interval.hold()
        sys.setswitchinterval(0.002)  # changed by other code meanwhile
        interval.release()
        assert sys.getswitchinterval() == 0.002
    finally:
        sys.setswitchinterval(before)
