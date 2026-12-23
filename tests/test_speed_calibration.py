"""Automatic speed calibration (0.12): the rules, the storage and the engine's sweep."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from vinyl_recognizer import speed_calibration as sc
from vinyl_recognizer.audd_client import AudDNoMatch
from vinyl_recognizer.speed_calibration import (
    CALIBRATED,
    TENTATIVE,
    UNCALIBRATED,
    SpeedCalibration,
    load_calibrations,
    save_calibration,
    start_from_setting,
)

if TYPE_CHECKING:
    from pathlib import Path

# ----------------------------------------------------------------------------- the rules


def test_a_sweep_goes_outwards_from_the_estimate_and_alternates_its_first_side() -> None:
    cal = SpeedCalibration()
    speeds = cal.sweep_speeds()
    assert speeds[:4] == [-0.5, 0.5, -1.0, 1.0]
    assert len(speeds) == 20
    assert min(speeds) == -5.0
    assert max(speeds) == 5.0
    cal.record_dry_sweep(now=0.0)
    assert cal.sweep_speeds()[:2] == [0.5, -0.5]  # no side is preferred


def test_a_window_of_two_or_more_speeds_calibrates_at_its_centre() -> None:
    cal = SpeedCalibration()
    cal.record_window(-2.0, -1.0)
    assert cal.state == CALIBRATED
    assert cal.estimate == -1.5


def test_a_lone_speed_is_tentative_until_an_identification_confirms_it() -> None:
    cal = SpeedCalibration()
    cal.record_window(-1.5, -1.5)
    assert cal.state == TENTATIVE
    assert not cal.sweep_allowed(now=0.0)
    cal.record_hit(-1.5)
    assert cal.state == CALIBRATED


def test_a_tentative_estimate_that_keeps_missing_is_dropped() -> None:
    cal = SpeedCalibration()
    cal.record_window(2.0, 2.0)  # e.g. one of AudD's rare wrong songs
    assert not cal.record_missed_track()
    assert cal.record_missed_track()
    assert cal.state == UNCALIBRATED
    assert cal.sweep_allowed(now=0.0)


def test_identifications_move_the_estimate_towards_their_speed() -> None:
    cal = SpeedCalibration(estimate=-1.5, state=CALIBRATED)
    cal.record_hit(-0.5)
    assert cal.estimate == pytest.approx(-1.2)
    cal.record_hit(-0.5)
    assert cal.estimate == pytest.approx(-0.99)
    assert cal.hits == 2


def test_an_uncalibrated_source_learns_nothing_from_a_hit() -> None:
    cal = SpeedCalibration()
    cal.record_hit(-3.0)
    assert cal.estimate == 0.0
    assert cal.state == UNCALIBRATED


def test_dry_sweeps_pause_the_calibration_for_a_day() -> None:
    cal = SpeedCalibration()
    cal.record_dry_sweep(now=100.0)
    assert cal.sweep_allowed(now=101.0)
    cal.record_dry_sweep(now=200.0)
    assert not cal.sweep_allowed(now=201.0)
    assert cal.sweep_allowed(now=200.0 + sc.DRY_SWEEP_PAUSE_SECONDS)
    assert cal.dry_sweeps == 0


def test_retries_try_the_estimate_and_its_neighbours_on_both_sides() -> None:
    cal = SpeedCalibration(estimate=-1.5, state=CALIBRATED)
    assert [cal.attempt_speed(n) for n in range(1, 8)] == [-1.5, -2.0, -1.0, -1.5, -2.5, -0.5, -1.5]


def test_a_correction_the_user_set_counts_as_calibrated() -> None:
    assert start_from_setting(-1.5) == SpeedCalibration(estimate=-1.5, state=CALIBRATED)
    assert start_from_setting(0.0).state == UNCALIBRATED


def test_calibrations_are_stored_per_source(tmp_path: Path) -> None:
    path = tmp_path / sc.CALIBRATION_FILENAME
    assert load_calibrations(path) == {}
    save_calibration(path, "turntable", SpeedCalibration(estimate=-1.5, state=CALIBRATED))
    save_calibration(path, "tape", SpeedCalibration(estimate=0.75, state=TENTATIVE))
    loaded = load_calibrations(path)
    assert loaded["turntable"].estimate == -1.5
    assert loaded["tape"].state == TENTATIVE


@pytest.mark.parametrize(
    "content",
    ["not json", "[]", json.dumps({"x": {"state": "weird"}}), json.dumps({"x": {"estimate": "a"}})],
)
def test_a_damaged_calibration_starts_over(tmp_path: Path, content: str) -> None:
    path = tmp_path / sc.CALIBRATION_FILENAME
    path.write_text(content)
    assert all(c == SpeedCalibration() for c in load_calibrations(path).values())


# ----------------------------------------------------------------------------- the engine


async def test_the_first_miss_sweeps_and_calibrates_at_the_window_centre(make_harness: Any) -> None:
    """A turntable that needs -1.5 % (AudD accepts -2.0..-1.0 %), on a fresh install."""
    h = make_harness(audd_window=(-2.0, -1.0), speed_calibration=SpeedCalibration(), samples=[])
    await h.play(1, 30)
    cal = h.engine.speed.calibration
    assert cal.state == CALIBRATED
    # 0 % missed; sweep -0.5, +0.5, -1.0 (hit); edges -1.25, -1.5 (hit, 2 steps at most) and
    # -0.75 (miss): the centre of what was measured; later identifications refine it
    assert cal.estimate == pytest.approx(-1.25)
    assert h.wav_speeds == [0.0, -0.5, 0.5, -1.0, -1.25, -1.5, -0.75]
    assert h.published[-1]["title"] == "Song 1"
    assert h.calibration_saves[-1]["state"] == CALIBRATED
    # the next unknown track asks AudD at the estimate, and is identified at once
    await h.quiet(3)
    calls = len(h.wav_speeds)
    await h.play(2, 30)
    assert h.wav_speeds[calls:] == [-1.25]
    assert h.published[-1]["title"] == "Song 2"


async def test_a_lone_sweep_hit_is_confirmed_by_the_next_track(make_harness: Any) -> None:
    h = make_harness(audd_window=(-1.6, -1.4), speed_calibration=SpeedCalibration())
    await h.play(1, 30)
    assert h.engine.speed.calibration.state == TENTATIVE
    assert h.engine.speed.calibration.estimate == -1.5
    await h.quiet(3)
    await h.play(2, 30)
    assert h.engine.speed.calibration.state == CALIBRATED


async def test_an_unknown_record_costs_at_most_two_sweeps_a_day(make_harness: Any) -> None:
    h = make_harness(audd_known=set(), speed_calibration=SpeedCalibration())
    for song in (1, 2, 3):
        await h.play(song, 30)
        await h.quiet(3)
    cal = h.engine.speed.calibration
    assert cal.dry_sweeps == 2
    assert len(h.wav_speeds) == 3 + 2 * 20  # one attempt per track + two full sweeps
    h.now += sc.DRY_SWEEP_PAUSE_SECONDS
    await h.play(4, 30)
    assert len(h.wav_speeds) == 4 + 3 * 20


async def test_no_sweep_after_a_no_fingerprint_answer(make_harness: Any) -> None:
    """AudD error 300 (near-silence) says nothing about the speed."""
    h = make_harness(
        audd_script=[AudDNoMatch("error 300 (no fingerprint from the sample)")],
        speed_calibration=SpeedCalibration(),
    )
    await h.play(1, 30)
    assert h.wav_speeds == [0.0]
    assert h.engine.speed.calibration.state == UNCALIBRATED


async def test_a_calibrated_source_does_not_sweep_and_keeps_learning(make_harness: Any) -> None:
    h = make_harness(
        audd_window=(-1.25, -0.75),
        speed_calibration=SpeedCalibration(estimate=-1.5, state=CALIBRATED),
    )
    await h.play(1, 90)  # attempts at 24, 54 and 84 s
    # -1.5 missed, -2.0 missed, -1.0 hit (the retry pattern), no sweep
    assert h.wav_speeds == [-1.5, -2.0, -1.0]
    assert h.engine.speed.calibration.estimate == pytest.approx(-1.35)


async def test_without_calibration_the_setting_is_a_fixed_correction(make_harness: Any) -> None:
    h = make_harness(audd_known=set(), audd_speed_percent=-1.5)
    await h.play(1, 60)
    assert h.engine.speed.calibration is None
    assert h.wav_speeds == [-1.5, -2.5]


async def test_a_sweep_hit_is_kept_when_the_track_ends_while_measuring(make_harness: Any) -> None:
    """The passage ends during the edge requests: the speed found is still learned (tentative)."""
    h = make_harness(audd_window=(-2.0, -1.0), speed_calibration=SpeedCalibration())
    engine = h.engine
    original = engine.speed.sweep_request
    calls = 0

    async def ending(*args: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 4:  # the first edge request: the track has ended meanwhile
            return False
        return await original(*args)

    engine.speed.sweep_request = ending
    await h.play(1, 30)
    assert engine.speed.calibration.state == TENTATIVE
    assert engine.speed.calibration.estimate == -1.0


# ------------------------------------------------- checking a calibrated speed (0.12)


def test_three_unidentified_tracks_make_a_calibrated_speed_suspect() -> None:
    cal = SpeedCalibration(estimate=-1.5, state=CALIBRATED)
    assert cal.record_missed_track() is None
    assert cal.record_missed_track() is None
    assert cal.record_missed_track() == "suspect"
    assert cal.check_due
    assert cal.estimate == -1.5  # nothing is thrown away
    cal.record_hit(-1.5)
    assert (cal.check_due, cal.suspect_tracks) == (False, 0)


def test_the_settings_button_asks_for_a_check_of_a_calibrated_speed_only() -> None:
    assert SpeedCalibration(estimate=-1.5, state=CALIBRATED).request_check()
    assert not SpeedCalibration().request_check()


def test_the_forget_button_starts_from_scratch_in_place() -> None:
    cal = SpeedCalibration(estimate=-2.29, state=CALIBRATED, sweeps=1, hits=12, history=[-2.0])
    cal.check_due = True
    held = cal  # a running engine holds the same object
    assert cal.forget()
    assert held == SpeedCalibration(check_due=True)  # the next known track is swept at once
    assert held.sweep_allowed(0.0)
    assert not SpeedCalibration().forget()
    assert not held.forget()


async def _learn_then_doubt(h: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Learn song 1 via AudD, then play 3 songs AudD doesn't know: the speed becomes suspect."""
    monkeypatch.setattr(sc, "TENTATIVE_MISSED_ATTEMPTS", 1)  # a track counts after one miss
    await h.play(1, 40)
    await h.quiet(3)
    for song in (5, 6, 7):
        await h.play(song, 30)
        await h.quiet(3)
    assert h.engine.speed.calibration.check_due


async def test_an_obscure_record_does_not_throw_the_speed_away(
    make_harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next known track is sent once at the estimate; AudD names it: the speed was fine."""
    h = make_harness(
        audd_window=(-1.75, -1.25),
        speed_calibration=SpeedCalibration(estimate=-1.5, state=CALIBRATED),
        durations={1: 300},  # a stored length: no one-off length request competes with the check
    )
    await _learn_then_doubt(h, monkeypatch)
    calls = len(h.wav_speeds)
    await h.play(1, 40)  # recognized locally, then checked once
    assert h.wav_speeds[calls:] == [-1.5]
    cal = h.engine.speed.calibration
    assert not cal.check_due
    assert cal.estimate == -1.5


async def test_a_new_turntable_is_found_on_a_known_track(
    make_harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The known track misses at the estimate: a sweep for that song finds the new speed."""
    h = make_harness(
        audd_window=(-1.75, -1.25),
        speed_calibration=SpeedCalibration(estimate=-1.5, state=CALIBRATED),
        durations={1: 300},  # a stored length: no one-off length request competes with the check
    )
    await _learn_then_doubt(h, monkeypatch)
    h.audd_window = (-3.25, -2.75)  # another turntable: AudD needs about -3 % now
    calls = len(h.wav_speeds)
    await h.play(1, 40)
    # the check at the estimate, then the sweep up to the first hit, then both edges
    assert h.wav_speeds[calls:] == [-1.5, -2.0, -1.0, -2.5, -0.5, -3.0, -3.25, -3.5, -2.75, -2.5]
    cal = h.engine.speed.calibration
    assert cal.state == CALIBRATED
    # one check counts like one identification (2026-12-05): -1.5 + 0.3 * (-3.0 + 1.5)
    assert cal.estimate == pytest.approx(-1.95, abs=0.001)
    assert not cal.check_due
    # the retries around the estimate reach the new speed; each hit moves it further
    await h.quiet(3)  # a gap: the next track
    await h.play(2, 280)
    assert cal.estimate < -2.2


async def test_a_forgotten_speed_is_learned_again_on_the_next_known_track(
    make_harness: Any,
) -> None:
    """After 'Forget the learned speed' a known track is swept at once, from 0 % outwards."""
    h = make_harness(
        audd_window=(-1.75, -1.25),
        speed_calibration=SpeedCalibration(estimate=-1.5, state=CALIBRATED),
        durations={1: 300},  # a stored length: no one-off length request competes with the sweep
    )
    await h.play(1, 40)  # learned via AudD
    await h.quiet(3)
    cal = h.engine.speed.calibration
    assert cal.forget()
    calls = len(h.wav_speeds)
    await h.play(1, 40)  # recognized locally, then swept for that song
    assert h.wav_speeds[calls : calls + 6] == [0.0, -0.5, 0.5, -1.0, 1.0, -1.5]
    assert cal.state == CALIBRATED
    assert cal.estimate == pytest.approx(-1.5, abs=0.13)
    assert not cal.check_due


async def test_a_check_that_finds_nothing_keeps_the_speed(
    make_harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AudD may not know this part of the known track: no verdict, the estimate stays."""
    h = make_harness(
        audd_window=(-1.75, -1.25),
        speed_calibration=SpeedCalibration(estimate=-1.5, state=CALIBRATED),
        durations={1: 300},  # a stored length: no one-off length request competes with the check
    )
    await _learn_then_doubt(h, monkeypatch)
    h.audd_known = set()
    await h.play(1, 40)
    cal = h.engine.speed.calibration
    assert cal.estimate == -1.5
    assert cal.state == CALIBRATED
    assert cal.check_due  # checked again on the next known track
    assert cal.dry_sweeps == 1


async def test_another_song_in_a_check_sweep_does_not_count(
    make_harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checking a known track, only that song may set the speed (AudD's rare wrong songs)."""
    h = make_harness(
        audd_window=(-1.75, -1.25),
        speed_calibration=SpeedCalibration(estimate=-1.5, state=CALIBRATED),
        durations={1: 300},  # a stored length: no one-off length request competes with the check
    )
    await _learn_then_doubt(h, monkeypatch)
    h.audd_window = (-3.25, -2.75)
    # the check at -1.5 misses, then the sweep's first speed names another song
    h.audd_script = [None, {"artist": "Someone", "title": "Else"}]
    await h.play(1, 40)
    assert h.engine.speed.calibration.estimate == pytest.approx(
        -1.95, abs=0.001
    )  # song 1's window, partly


def test_a_check_of_a_confirmed_estimate_moves_it_like_one_identification() -> None:
    """Regression (Coldplay intro, 2026-12-05): one check replaced ten hits' -1.95 % by -3.08 %."""
    cal = SpeedCalibration(estimate=-1.95, state=CALIBRATED, hits=10)
    cal.record_window(-3.2, -2.95)
    assert cal.state == CALIBRATED
    assert cal.estimate == pytest.approx(-1.95 + 0.3 * (-3.075 + 1.95), abs=0.001)
    assert cal.history[-1] == pytest.approx(-3.075)


def test_a_check_before_any_identification_sets_the_estimate() -> None:
    """A calibrated estimate no hit has confirmed yet (just swept) is replaced as before."""
    cal = SpeedCalibration(estimate=-1.5, state=CALIBRATED, hits=0)
    cal.record_window(-3.0, -2.5)
    assert cal.estimate == pytest.approx(-2.75)
