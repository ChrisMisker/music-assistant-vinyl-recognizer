"""Tests for running the full garbage collection in a silence (MA-independent)."""

from __future__ import annotations

import gc

from vinyl_recognizer.quiet_gc import QuietCollector


def test_collects_only_when_quiet_and_not_too_often() -> None:
    collector = QuietCollector(min_interval=120.0)
    assert not collector.due(quiet=False, now=1000.0)  # a source is in the music
    assert collector.due(quiet=True, now=1000.0)
    collector.collect(now=1000.0)
    assert not collector.due(quiet=True, now=1060.0)  # too soon after the last one
    assert collector.due(quiet=True, now=1120.0)
    collector.running = True
    assert not collector.due(quiet=True, now=2000.0)  # one at a time


def test_tracked_objects_counts_the_process_heap() -> None:
    from vinyl_recognizer.quiet_gc import tracked_objects  # noqa: PLC0415

    gc.collect()  # garbage from earlier tests would vanish in between
    before = tracked_objects()
    keep = [[i] for i in range(5000)]  # lists are tracked
    gc.collect()
    assert tracked_objects() >= before + 5000
    assert keep


def test_the_heap_stays_frozen_while_a_session_runs() -> None:
    collector = QuietCollector(min_interval=0.0)
    try:
        collector.hold()  # a session started: Python's own collections skip what exists now
        assert gc.get_freeze_count() > 0
        collector.running = True
        collector.collect()  # the quiet collection walks everything, thawed
        assert gc.get_freeze_count() == 0
        collector.collected()  # and freezes again afterwards
        assert gc.get_freeze_count() > 0
        assert not collector.running
        collector.release()  # the last session ended: the normal collector again
        assert gc.get_freeze_count() == 0
    finally:
        gc.unfreeze()


def test_hold_and_release_wait_for_a_collection_in_flight() -> None:
    collector = QuietCollector(min_interval=0.0)
    try:
        collector.running = True  # a quiet collection runs in a worker thread
        collector.hold()
        assert gc.get_freeze_count() == 0  # not frozen under it
        collector.collected()
        assert gc.get_freeze_count() > 0  # frozen once it is done
        collector.running = True
        collector.collect()
        collector.release()  # thawing under it is left to it
        collector.collected()
        assert gc.get_freeze_count() == 0
    finally:
        gc.unfreeze()
