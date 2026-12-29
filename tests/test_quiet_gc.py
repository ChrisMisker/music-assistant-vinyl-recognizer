"""Tests for running the garbage collection in a silence (MA-independent)."""

from __future__ import annotations

import gc
from collections.abc import Iterator
from pathlib import Path

import pytest

from vinyl_recognizer.quiet_gc import FULL, LIGHT, QuietCollector

FULL_SILENCE = 12.0  # the provider passes the engine's WITHDRAW_AFTER_SILENCE_SECONDS


@pytest.fixture(autouse=True)
def _thawed() -> Iterator[None]:
    """Never leave the pytest process frozen for later tests."""
    yield
    gc.unfreeze()


def _holding(*, grown: bool = True) -> QuietCollector:
    collector = QuietCollector(full_silence_seconds=FULL_SILENCE, min_interval=120.0)
    collector.hold()  # a session runs
    if grown:
        _grow(collector)
    return collector


def _counts(collector: QuietCollector) -> tuple[int | None, int]:
    return collector.frozen_base, collector.frozen_since


def _grow(collector: QuietCollector) -> None:
    """Pretend the frozen heap grew by a quarter since the last full walk."""
    collector.frozen_base = 1000
    collector.frozen_since = 250


def test_a_short_gap_gets_a_light_collection() -> None:
    collector = _holding()
    assert collector.choose(2.0, quiet=True, now=1000.0) is None  # not yet a gap of 3 s
    assert collector.choose(3.0, quiet=True, now=1000.0) == LIGHT
    assert collector.choose(5.0, quiet=True, done=LIGHT, now=1000.0) is None  # once per silence


def test_a_long_silence_gets_the_full_collection_at_most_every_two_minutes() -> None:
    collector = _holding()
    assert collector.choose(12.0, quiet=True, done=LIGHT, now=1000.0) == FULL
    collector.running = True
    collector.collect(FULL, now=1000.0)
    collector.collected()
    assert collector.choose(30.0, quiet=True, done=FULL, now=1001.0) is None  # done in this one
    _grow(collector)
    # the next silence: too soon for another full one, so a light one
    assert collector.choose(12.0, quiet=True, now=1060.0) == LIGHT
    assert collector.choose(12.0, quiet=True, done=LIGHT, now=1060.0) is None
    assert collector.choose(12.0, quiet=True, done=LIGHT, now=1120.0) == FULL


def test_no_collection_in_the_music_or_while_one_runs() -> None:
    collector = _holding()
    assert collector.choose(30.0, quiet=False, now=1000.0) is None  # a passage is open
    collector.running = True
    assert collector.choose(30.0, quiet=True, now=1000.0) is None  # one at a time


def test_a_session_end_gets_the_full_collection_only_in_a_long_silence() -> None:
    collector = _holding()
    collector.release()  # the last session ended: the heap is thawed
    # a player switch or a reconnect in the music: nothing (the next session starts at once)
    assert collector.choose(0.0, quiet=True, at_session_end=True, now=1000.0) is None
    # in a short gap: nothing either (a light one would walk the thawed heap whole)
    assert collector.choose(4.0, quiet=True, at_session_end=True, now=1000.0) is None
    assert collector.choose(12.0, quiet=True, at_session_end=True, now=1000.0) == FULL
    assert collector.choose(12.0, quiet=True, done=FULL, at_session_end=True, now=1200.0) is None


def test_no_light_collection_without_a_session() -> None:
    collector = QuietCollector(full_silence_seconds=FULL_SILENCE)
    assert collector.choose(5.0, quiet=True, now=1000.0) is None  # not holding: heap thawed


def test_a_light_collection_keeps_the_heap_frozen() -> None:
    collector = _holding()
    frozen = gc.get_freeze_count()
    assert frozen > 0
    keep = [[i] for i in range(1000)]  # made after the freeze
    collector.running = True
    collector.collect(LIGHT)
    assert gc.get_freeze_count() == frozen  # the frozen heap was not thawed or walked
    collector.collected()
    assert gc.get_freeze_count() >= frozen + len(keep)  # and the new objects are frozen too
    assert not collector.running


def test_a_full_collection_thaws_and_freezes_again() -> None:
    collector = _holding()
    collector.running = True
    collector.collect(FULL)  # walks everything, thawed
    assert gc.get_freeze_count() == 0
    collector.collected()  # and freezes again afterwards
    assert gc.get_freeze_count() > 0
    collector.release()  # the last session ended: the normal collector again
    assert gc.get_freeze_count() == 0


def test_hold_and_release_wait_for_a_collection_in_flight() -> None:
    collector = QuietCollector(full_silence_seconds=FULL_SILENCE, min_interval=0.0)
    collector.running = True  # a collection runs in a worker thread
    collector.hold()
    assert gc.get_freeze_count() == 0  # not frozen under it
    collector.collected()
    assert gc.get_freeze_count() > 0  # frozen once it is done
    collector.running = True
    collector.collect(FULL)
    collector.release()  # thawing under it is left to it
    collector.collected()
    assert gc.get_freeze_count() == 0


def test_the_last_session_ending_during_a_light_collection_thaws_the_heap() -> None:
    collector = _holding()
    collector.running = True
    collector.collect(LIGHT)  # the heap stays frozen while it runs
    collector.release()  # the session ends under it
    assert gc.get_freeze_count() > 0
    collector.collected()
    assert gc.get_freeze_count() == 0  # not left frozen without a session


def test_the_engine_decides_how_long_the_silence_must_be_for_the_full_collection() -> None:
    collector = _holding()
    # after a side's last track: at once (3 s), instead of the light one
    assert collector.choose(3.0, quiet=True, full_after=3.0, now=1000.0) == FULL
    collector = _holding()
    # a record plays and its side has not ended: 12 s is not enough, 30 s is
    assert collector.choose(3.0, quiet=True, full_after=30.0, now=1000.0) == LIGHT
    assert collector.choose(12.0, quiet=True, done=LIGHT, full_after=30.0, now=1000.0) is None
    assert collector.choose(30.0, quiet=True, done=LIGHT, full_after=30.0, now=1000.0) == FULL


def test_no_full_walk_until_the_frozen_heap_grew_by_a_quarter() -> None:
    collector = _holding(grown=False)
    # not counted yet: a light collection first, in any silence
    assert collector.choose(30.0, quiet=True, now=1000.0) == LIGHT
    collector.frozen_base, collector.frozen_since = 1000, 249
    assert collector.choose(30.0, quiet=True, done=LIGHT, now=1000.0) is None
    collector.frozen_since = 250  # Python's own rule: a full walk at 25 % growth
    assert collector.choose(30.0, quiet=True, done=LIGHT, now=1000.0) == FULL


def test_a_session_end_without_growth_leaves_the_heap_to_python() -> None:
    collector = _holding(grown=False)
    collector.frozen_base, collector.frozen_since = 1000, 10
    collector.release()
    assert collector.choose(30.0, quiet=True, at_session_end=True, now=1000.0) is None


def test_a_light_collection_counts_what_it_freezes() -> None:
    collector = _holding(grown=False)
    collector.running = True
    collector.collect(LIGHT)  # the first one of a session counts the whole frozen heap
    collector.collected()
    base = collector.frozen_base
    assert base is not None
    assert base > 0
    since = collector.frozen_since
    keep = [[i] for i in range(1000)]  # made after the freeze, alive at the next collection
    collector.running = True
    collector.collect(LIGHT)
    collector.collected()
    assert collector.frozen_base == base
    assert collector.frozen_since >= since + len(keep)
    assert collector.frozen_since - since < len(keep) + 500  # the survivors, not the heap


def test_a_new_session_recounts_and_a_full_walk_starts_again() -> None:
    collector = _holding(grown=False)
    collector.running = True
    collector.collect(LIGHT)
    collector.collected()
    base = collector.frozen_base
    assert base is not None
    collector.release()
    keep = [[i] for i in range(2000)]  # Music Assistant's objects between two sessions
    collector.hold()  # frozen with the rest: counted at the next light collection
    collector.running = True
    collector.collect(LIGHT)
    collector.collected()
    assert collector.frozen_base == base
    assert collector.frozen_since >= len(keep)
    collector.running = True
    collector.collect(FULL, now=1000.0)
    collector.collected()
    assert _counts(collector) == (None, 0)  # counted again at the next light collection
    assert not collector.grown()


def test_nothing_lists_the_whole_heap() -> None:
    """Issue #5: gc.get_objects() over the whole heap stalled an HA Green 164-206 ms for a log line."""
    package = Path(__file__).resolve().parents[1] / "vinyl_recognizer"
    for source in package.rglob("*.py"):
        assert "gc.get_objects()" not in source.read_text(encoding="utf-8"), source.name


def test_a_heap_the_server_froze_stays_frozen_when_the_last_session_ends() -> None:
    # server #8957 freezes its startup objects: thawing at our release would undo that
    gc.freeze()  # Music Assistant, at its start
    collector = QuietCollector(full_silence_seconds=FULL_SILENCE, min_interval=120.0)
    collector.hold()
    assert collector.server_freezes
    collector.release()
    assert gc.get_freeze_count() > 0
    # also when the last session ends during a light collection
    collector.hold()
    collector.running = True
    collector.release()
    collector.collected()
    assert gc.get_freeze_count() > 0


def test_a_heap_nobody_froze_before_is_thawed_when_the_last_session_ends() -> None:
    collector = QuietCollector(full_silence_seconds=FULL_SILENCE, min_interval=120.0)
    collector.hold()
    assert not collector.server_freezes
    collector.release()
    assert gc.get_freeze_count() == 0


def test_a_heap_the_server_thawed_during_a_session_is_frozen_again() -> None:
    # 2026-12-29: Music Assistant reloaded its Home Assistant provider mid-session (gc.unfreeze)
    collector = _holding()
    gc.unfreeze()
    collector.refreeze()
    assert gc.get_freeze_count() > 0
    collector.release()
    gc.unfreeze()
    collector.refreeze()  # no session: nothing to keep frozen
    assert gc.get_freeze_count() == 0
