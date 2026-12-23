"""Automatic silence detection: the learned noise floor and the gap thresholds on top of it."""

from __future__ import annotations

import logging
import random
import statistics
from typing import TYPE_CHECKING, Any

import pytest

from vinyl_recognizer.engine import GapDetector, GapEvent, GapSettings
from vinyl_recognizer.noise_floor import (
    DEFAULT_FLOOR_DBFS,
    MAX_RUNS,
    MIN_QUIET_MUSIC_CHUNKS,
    MIN_RUNS,
    MUSIC_ABOVE_QUIETEST_DB,
    QUIET_MUSIC_CHUNKS,
    QUIET_MUSIC_MARGIN_DB,
    QUIETEST_RANK,
    NoiseFloor,
    load_noise_floors,
    save_noise_floor,
)

if TYPE_CHECKING:
    from pathlib import Path

MUSIC = -20.0


def feed(floor: NoiseFloor, levels: list[float]) -> int:
    """Feed 1 s chunk levels; return how many measurements they completed."""
    return sum(floor.feed(level, 1.0) for level in levels)


def side(floor: NoiseFloor, gaps: list[list[float]], music_seconds: int = 30) -> int:
    """Music, then each gap followed by music again (one record side)."""
    measured = feed(floor, [MUSIC] * music_seconds)
    for gap in gaps:
        measured += feed(floor, [*gap, *[MUSIC] * music_seconds])
    return measured


def test_defaults_are_the_old_fixed_thresholds() -> None:
    floor = NoiseFloor()
    assert floor.learned is None
    assert floor.floor == DEFAULT_FLOOR_DBFS
    assert (floor.silence_dbfs, floor.resume_dbfs) == (-45.0, -35.0)


def test_one_side_of_gaps_learns_the_floor() -> None:
    floor = NoiseFloor()
    gaps = [[-60.0, -62.0, -61.5, -62.0, -61.0, -58.0]] * MIN_RUNS
    assert side(floor, gaps[:-1]) == MIN_RUNS - 1
    assert floor.floor == DEFAULT_FLOOR_DBFS  # not enough runs yet: the defaults still apply
    assert side(floor, gaps[-1:]) == 1
    learned = floor.learned
    assert learned is not None
    assert learned == pytest.approx(-61.5)
    assert floor.silence_dbfs == pytest.approx(learned + 4)
    assert floor.resume_dbfs == pytest.approx(learned + 14)


@pytest.mark.parametrize(
    ("gap", "why"),
    [
        ([-60.0], "shorter than 2 s"),
        ([-60.0] * 31, "longer than 30 s: a lifted arm or an idle source"),
        ([-60.0, -60.0, -52.0, -60.0, -60.0], "not flat: a fade-out going on"),
        ([-30.0, -30.5, -30.0], "not 15 dB below the music: a quiet passage"),
        ([-60.0, -120.0, -60.0], "a dropout (digital zeros) in it"),
    ],
)
def test_runs_that_are_no_measurement(gap: list[float], why: str) -> None:
    floor = NoiseFloor()
    assert side(floor, [gap]) == 0, why
    assert floor.runs == []


def test_a_gap_that_starts_in_a_fade_out_is_measured_at_its_settled_end() -> None:
    floor = NoiseFloor()
    assert side(floor, [[-36.0, -40.0, -44.0, -47.0, -48.5, -48.0, -48.6, -48.4, -45.0]]) == 1
    assert floor.runs == [pytest.approx(-48.4)]  # from -47 on: the fade is skipped


def test_quiet_flat_song_parts_cannot_lift_the_floor() -> None:
    # a loud record whose intro is flat and quiet (In The Air Tonight: -31 dBFS under -13)
    floor = NoiseFloor(runs=[-31.0, -32.5, -31.4, -30.8, -31.7, -48.6, -48.4, -48.5])
    assert floor.learned == pytest.approx(-48.5)


def test_a_few_lifted_arm_runs_cannot_pull_the_floor_down() -> None:
    floor = NoiseFloor(runs=[-48.5] * 41 + [-70.0] * 9)
    assert floor.learned == pytest.approx(-48.5)


def test_no_measurement_before_enough_music() -> None:
    floor = NoiseFloor()
    assert feed(floor, [MUSIC] * 5 + [-60.0] * 4 + [MUSIC]) == 0


def test_disagreeing_runs_are_not_used() -> None:
    floor = NoiseFloor(runs=[-50.0, -56.0, -62.0, -68.0, -74.0])
    assert floor.learned is None
    assert floor.floor == DEFAULT_FLOOR_DBFS


def test_only_the_latest_runs_count() -> None:
    floor = NoiseFloor(runs=[-70.0] * MAX_RUNS)
    side(floor, [[-50.0] * 4] * MAX_RUNS)  # another turntable
    assert len(floor.runs) == MAX_RUNS
    assert floor.learned == pytest.approx(-50.0)


def test_storage_roundtrip_per_source(tmp_path: Path) -> None:
    path = tmp_path / "noise_floor.json"
    save_noise_floor(path, "lenco", NoiseFloor(runs=[-48.6] * 6))
    save_noise_floor(path, "other", NoiseFloor(runs=[-70.0] * 6))
    stored = load_noise_floors(path)
    assert stored["lenco"].learned == pytest.approx(-48.6)
    assert stored["other"].learned == pytest.approx(-70.0)


@pytest.mark.parametrize("content", ["", "not json", "[1, 2]", '{"x": 5}', '{"x": {"runs": "no"}}'])
def test_damaged_storage_starts_learning_again(tmp_path: Path, content: str) -> None:
    path = tmp_path / "noise_floor.json"
    path.write_text(content, encoding="utf-8")
    assert all(floor.runs == [] for floor in load_noise_floors(path).values())


def test_stored_junk_values_are_skipped() -> None:
    data: Any = {"runs": [-50.0, "x", True, None, float("nan"), -10.0, -200.0, -51.0]}
    assert NoiseFloor.from_json(data).runs == [-50.0, -51.0]


def test_gap_detector_follows_the_floor() -> None:
    floor = NoiseFloor(runs=[-40.0] * MIN_RUNS)  # a noisy setup: -40 dBFS between tracks
    detector = GapDetector(GapSettings(), floor)
    assert detector.update(MUSIC, 1.0) is None
    assert detector.update(-39.0, 1.0) is None
    assert detector.update(-39.0, 1.0) is GapEvent.GAP  # the fixed -45 would never see it
    assert detector.update(-30.0, 1.0) is None  # still below floor + 14
    assert detector.update(MUSIC, 1.0) is GapEvent.RESUME


async def test_engine_finds_gaps_on_a_noisy_source(make_harness: Any) -> None:
    # hiss at 400 (-38.3 dBFS): above the fixed -45 dBFS, so without learning no gap is seen
    h = make_harness(noise_floor=NoiseFloor(runs=[-38.3] * MIN_RUNS))
    await h.play(3, 30)
    first = h.engine.passage
    await h.quiet(4, level=400)
    assert h.engine.passage is None
    await h.play(4, 30)
    assert h.engine.passage is not first


async def test_engine_learns_and_stores_the_floor(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(noise_floor=NoiseFloor())
    for song in range(2, MIN_RUNS + 3):
        await h.play(song, 20)
        await h.quiet(4)  # hiss at -81 dBFS
    await h.play(2, 20)  # (song 1, at -30.3 dBFS, would itself count as quiet after these)
    assert h.engine.speed.noise_floor is not None
    assert h.engine.speed.noise_floor.learned == pytest.approx(-80.8)
    assert len(h.noise_floor_saves) == MIN_RUNS + 1
    assert h.noise_floor_saves[-1] == h.engine.speed.noise_floor.runs
    learned = [r.getMessage() for r in caplog.records if "Noise floor" in r.getMessage()]
    assert len(learned) == 1, learned  # logged once, not at every gap
    assert "learned: -80.8 dBFS" in learned[0]


async def test_fixed_thresholds_without_automatic_detection(make_harness: Any) -> None:
    h = make_harness()  # noise_floor None: the setting is off
    await h.play(3, 30)
    await h.quiet(4, level=400)  # -38.3 dBFS is above the fixed silence threshold
    assert h.engine.passage is not None
    assert h.noise_floor_saves == []


QUIET_MUSIC = -40.0  # GitHub issue #1: a quiet turntable, music around -40 dBFS
RUN_IN = [-68.0] * 5  # its run-in groove before the first track


def test_quiet_music_lowers_the_floor_before_it_is_learned() -> None:
    floor = NoiseFloor()
    feed(floor, [*RUN_IN, *[QUIET_MUSIC] * (MIN_QUIET_MUSIC_CHUNKS - 1)])
    assert floor.floor == DEFAULT_FLOOR_DBFS  # not enough music heard yet
    feed(floor, [QUIET_MUSIC])
    assert floor.learned is None
    assert floor.floor == QUIET_MUSIC - QUIET_MUSIC_MARGIN_DB
    assert (floor.silence_dbfs, floor.resume_dbfs) == (-61.0, -51.0)  # was -45 / -35


def test_an_idle_source_stays_silence() -> None:
    floor = NoiseFloor()
    feed(floor, [-75.0] * 120)  # MA plays the source, the needle is not down yet
    assert floor.floor == DEFAULT_FLOOR_DBFS  # its noise is no music: still silence
    feed(floor, [-76.0, -74.0] * 10)
    assert floor.floor == DEFAULT_FLOOR_DBFS


def test_the_start_floor_never_goes_below_the_quietest_level() -> None:
    floor = NoiseFloor()
    feed(floor, [-60.0] * 5 + [-30.0, -44.0] * 20)  # median -37: -62 would be below the quietest
    assert floor.floor == -60.0


def test_level_without_a_quiet_moment_keeps_the_default() -> None:
    floor = NoiseFloor()
    feed(floor, [QUIET_MUSIC] * 100)  # no quieter level heard: nothing to tell music from noise
    assert floor.floor == DEFAULT_FLOOR_DBFS


def test_loud_music_keeps_the_default_floor() -> None:
    floor = NoiseFloor()
    feed(floor, [*RUN_IN, *[MUSIC] * 100])
    assert floor.floor == DEFAULT_FLOOR_DBFS  # never raised above the default


def test_a_learned_floor_beats_the_start_floor() -> None:
    floor = NoiseFloor(runs=[-55.0] * MIN_RUNS)
    feed(floor, [*RUN_IN, *[QUIET_MUSIC] * 100])
    assert floor.floor == -55.0


def test_the_start_floor_follows_the_recent_music_median() -> None:
    rng = random.Random(1)  # noqa: S311 (test levels, not crypto)
    floor = NoiseFloor()
    levels = [rng.uniform(-75.0, -30.0) for _ in range(QUIET_MUSIC_CHUNKS * 2 + 7)]
    for i, level in enumerate(levels):
        floor.feed(level, 1.0)
        if i % 97 == 0 or i == len(levels) - 1:
            recent = levels[max(0, i + 1 - QUIET_MUSIC_CHUNKS) : i + 1]
            quietest = sorted(recent)[QUIETEST_RANK - 1] if len(recent) >= QUIETEST_RANK else 0.0
            music = [x for x in recent if x > quietest + MUSIC_ABOVE_QUIETEST_DB]
            expected = DEFAULT_FLOOR_DBFS
            if len(recent) >= QUIETEST_RANK and len(music) >= MIN_QUIET_MUSIC_CHUNKS:
                median = statistics.median(music)
                expected = min(expected, max(median - QUIET_MUSIC_MARGIN_DB, quietest))
            assert floor.start_floor == pytest.approx(expected)
    assert floor.snapshot().start_floor == DEFAULT_FLOOR_DBFS  # only measurements are stored


def test_gap_detector_on_a_quiet_source_before_learning() -> None:
    floor = NoiseFloor()
    detector = GapDetector(GapSettings(), floor)

    def update(level: float) -> GapEvent | None:
        floor.feed(level, 1.0)
        return detector.update(level, 1.0)

    for level in RUN_IN:
        update(level)
    song = [QUIET_MUSIC, -48.0, QUIET_MUSIC, -50.0] * 15  # quiet parts at -48..-50 dBFS
    events = [update(level) for level in song]
    assert events[MIN_QUIET_MUSIC_CHUNKS:].count(GapEvent.GAP) == 0  # the defaults saw silence
    events = [update(level) for level in [-68.0] * 3 + [QUIET_MUSIC]]
    assert events == [None, GapEvent.GAP, None, GapEvent.RESUME]


async def test_engine_logs_the_quiet_start_floor_once(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    floor = NoiseFloor()
    feed(floor, [-90.0] * 3 + [-60.0] * MIN_QUIET_MUSIC_CHUNKS)  # heard before this session
    h = make_harness(noise_floor=floor)
    await h.play(3, 20)
    await h.quiet(4)
    await h.play(4, 20)
    lines = [r.getMessage() for r in caplog.records if "music is quiet" in r.getMessage()]
    assert len(lines) == 1, lines
    assert "silence <= -81.0 dBFS" in lines[0]


def test_one_odd_quiet_chunk_does_not_set_the_quietest_level() -> None:
    floor = NoiseFloor()
    # a stream starting up (-107.7 dBFS), one deep chunk, then groove noise and music
    feed(floor, [-107.7, -85.0, *[-55.0] * 40, *[-22.0] * 30])
    assert floor.floor == DEFAULT_FLOOR_DBFS  # the groove noise is not taken for music
