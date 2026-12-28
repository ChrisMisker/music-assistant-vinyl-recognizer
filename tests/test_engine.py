"""State-machine tests for RecognitionEngine (simulated acceptance tests A-H and more)."""

from __future__ import annotations

import asyncio
import io
import itertools
import logging
import wave
from typing import Any

import pytest

from tests.conftest import PLAYING, metadata_for, music, silence
from vinyl_recognizer import engine as eng
from vinyl_recognizer.audd_client import AudDError, AudDNoMatch
from vinyl_recognizer.database import MatchRow
from vinyl_recognizer.engine import (
    Decision,
    GapDetector,
    GapEvent,
    GapSettings,
    MatchConfirmer,
    Passage,
    TimelineEvidence,
    rules,
)
from vinyl_recognizer.fingerprints import QueryMatch
from vinyl_recognizer.history import PlayRecord, PlayUpdate

GAP = 3  # seconds of silence between tracks (min gap is 2 s)
LIFT = 6  # seconds without music when the needle is lifted and put down again
QUIET_MOMENT = 2  # a quiet moment inside a song: the gap is confirmed and the music is back
LONG_QUIET_MOMENT = 18  # a longer one, still within REJOIN_MAX_SILENCE_SECONDS
SIDE_END = 24  # a silence long enough to settle a measured length as an end (no song follows)


def current_passage_id(h: Any) -> str:
    """Return the id of the open passage (a call, so type narrowing from earlier asserts ends)."""
    passage = h.engine.passage
    assert passage is not None
    return str(passage.id)


def songs_in(window: list[int]) -> set[int]:
    return {c // 1000 for c in window if c}


def local_hits(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("LOCAL HIT")]


# ---------------------------------------------------------------- pure pieces


def test_gap_detector_hysteresis() -> None:
    gap = GapDetector(GapSettings(silence_dbfs=-45, resume_dbfs=-35, min_gap_seconds=2))
    assert gap.update(-60, 1) is None
    assert gap.update(-60, 1) is GapEvent.GAP
    assert gap.update(-60, 1) is None  # already in gap
    assert gap.update(-40, 1) is None  # between thresholds: still a gap
    assert gap.in_gap
    assert gap.update(-30, 1) is GapEvent.RESUME
    # a short dip below the threshold is not a gap
    assert gap.update(-60, 1) is None
    assert gap.update(-40, 1) is None  # quiet moment resets the silence counter
    assert gap.update(-60, 1) is None
    assert not gap.in_gap


def test_gap_detector_measures_a_quiet_intro() -> None:
    gap = GapDetector(GapSettings(silence_dbfs=-45, resume_dbfs=-35, min_gap_seconds=2))
    gap.update(-60, 1)
    assert gap.update(-60, 1) is GapEvent.GAP
    gap.update(-40, 1)
    gap.update(-60, 1)  # back to silence: crackle, not an intro
    assert gap.intro_seconds == 0
    for _ in range(5):
        assert gap.update(-40, 1) is None  # quiet music, still the gap
    assert gap.update(-30, 1) is GapEvent.RESUME
    assert gap.intro_seconds == 5


def test_gap_detector_counts_a_silence_in_parts_of_chunks() -> None:
    # Roger Whittaker (2026-12-24): a needle moved with 2.25 s of silence, spread over three
    # chunks; only one of them was quiet as a whole, so no gap was seen
    gap = GapDetector(GapSettings(silence_dbfs=-45, resume_dbfs=-35, min_gap_seconds=2))
    music, quiet = -20.0, -60.0
    assert gap.update(-26, 1, (music, music, music, quiet)) is None  # 0.25 s
    assert gap.update(-60, 1, (quiet,) * 4) is None  # 1.25 s
    assert gap.update(-26, 1, (quiet, quiet, quiet, music)) is GapEvent.GAP  # 2.0 s
    assert gap.silence_seconds == 2.0
    # resuming is judged per whole chunk: a crackle in one part does not end the gap
    assert gap.update(-40, 1, (quiet, -20.0, quiet, quiet)) is None
    assert gap.in_gap
    assert gap.update(-30, 1, (music,) * 4) is GapEvent.RESUME


def test_gap_detector_parts_reset_on_music_and_pause_on_zeros() -> None:
    gap = GapDetector(GapSettings(silence_dbfs=-45, resume_dbfs=-35, min_gap_seconds=2))
    music, quiet, zeros = -20.0, -60.0, -120.0
    gap.update(-26, 1, (music, quiet, quiet, quiet))
    assert gap.update(-26, 1, (quiet, music, quiet, quiet)) is None  # music in between
    assert gap.silence_seconds == 0.5
    # digital zeros (a dropout) neither count nor reset
    assert gap.update(-30, 1, (zeros, zeros, quiet, quiet)) is None
    assert gap.silence_seconds == 1.0
    assert gap.update(-26, 1, (quiet, quiet, quiet, quiet)) is GapEvent.GAP


def _candidate(track: int, votes: int, ratio: float) -> QueryMatch:
    return QueryMatch(track, 1, "p" * 32, votes, 0, votes, ratio)


def test_match_confirmer_rules() -> None:
    # 5 votes in one window is not enough at once (a wrong track reached 5 live, 2026-11-21)
    assert MatchConfirmer().consider(_candidate(1, 5, 0.9)) is Decision.PENDING
    confirmer = MatchConfirmer()
    assert confirmer.consider(_candidate(1, 6, 0.6)) is Decision.ACCEPT_STRONG
    assert confirmer.consider(_candidate(1, 3, 0.6)) is Decision.PENDING
    assert confirmer.consider(_candidate(1, 3, 0.6)) is Decision.ACCEPT_CONFIRMED
    # a different track restarts the consecutive run
    assert confirmer.consider(_candidate(1, 3, 0.6)) is Decision.PENDING
    assert confirmer.consider(_candidate(2, 3, 0.6)) is Decision.PENDING
    # random collisions (0-1 votes) never identify
    assert confirmer.consider(_candidate(2, 1, 1.0)) is Decision.REJECT
    # low ratio is rejected even with many votes
    assert confirmer.consider(_candidate(3, 50, 0.3)) is Decision.REJECT


def _rows(track: int, passage: str, shifts: list[tuple[str, float]]) -> list[MatchRow]:
    """Return stored rows for hashes that each sit at a given shift (query position 0)."""
    return [MatchRow(h, round(shift), track, passage, 0.0) for h, shift in shifts]


def test_time_consistent_evidence_adds_up_across_lookups() -> None:
    """The real replay pattern 2, 2, 2: three weak windows at one shift make 6 votes."""
    evidence = TimelineEvidence(frame_seconds=1.0)
    for lookup in range(3):
        hashes = {f"h{lookup}a": [0], f"h{lookup}b": [0]}
        evidence.add(hashes, _rows(1, "ref", [(h, 30.0) for h in hashes]), 0.0)
    best = evidence.best()
    assert best is not None
    assert (best.track_id, best.reference_passage_id, best.votes, best.lookups) == (1, "ref", 6, 3)
    assert best.latest_votes == 2
    assert best.shift_seconds == pytest.approx(30.0)


def test_the_time_consistent_bar_rises_with_the_number_of_lookups() -> None:
    """Every lookup is another chance for an accidental cluster (measured 2026-11-19)."""
    assert eng.coherent_votes_required(2) == 6
    assert eng.coherent_votes_required(6) == 6  # the first minute: as before
    # the false "Easy Lover": 6 accidental votes after 30 lookups is no longer enough
    assert eng.coherent_votes_required(30) == 10
    assert eng.coherent_votes_required(27) < 10  # a genuine live-LP hit: 10 votes at 27 lookups


def _ordinary(n: int) -> str:
    """Return a hash an ordinary (1/16) window holds."""
    return f"{16 * n:016x}"


def _dense_only(n: int) -> str:
    """Return a hash only a dense (1/4, fast start) window holds."""
    return f"{16 * n + 4:016x}"


def _evidence_of(hashes: list[str], *, dense: bool) -> TimelineEvidence:
    """Spread the hashes over two lookups at one time shift."""
    evidence = TimelineEvidence(frame_seconds=1.0)
    for half in (hashes[: len(hashes) // 2], hashes[len(hashes) // 2 :]):
        evidence.add(
            {h: [0] for h in half},
            _rows(1, "ref", [(h, 30.0) for h in half]),
            0.0,
            dense=dense,
        )
    return evidence


def test_dense_votes_alone_do_not_make_a_time_consistent_match() -> None:
    """Of 7 votes in fast-start windows, 3 ordinary ones are not enough evidence; 4 are."""
    few = [_ordinary(n) for n in range(1, 4)] + [_dense_only(n) for n in range(4)]
    evidence = _evidence_of(few, dense=True)
    best = evidence.best()
    assert best is not None
    assert (best.votes, best.ordinary_votes) == (7, 3)
    assert evidence.best(min_ordinary=rules.COHERENT_ORDINARY_VOTES) is None
    enough = [_ordinary(n) for n in range(1, 5)] + [_dense_only(n) for n in range(3)]
    accepted = _evidence_of(enough, dense=True).best(min_ordinary=rules.COHERENT_ORDINARY_VOTES)
    assert accepted is not None
    assert accepted.ordinary_votes == 4


def test_a_large_dense_cluster_needs_no_ordinary_votes() -> None:
    """A genuine replay of a densely learned start: 11 votes, none ordinary, is accepted."""
    evidence = _evidence_of([_dense_only(n) for n in range(11)], dense=True)
    rule = {"min_ordinary": rules.COHERENT_ORDINARY_VOTES, "large": rules.COHERENT_LARGE_VOTES}
    assert evidence.best(**rule) is not None
    small = _evidence_of(
        [_dense_only(n) for n in range(rules.COHERENT_LARGE_VOTES - 1)], dense=True
    )
    assert small.best(**rule) is None


def test_without_fast_start_every_vote_is_ordinary() -> None:
    best = _evidence_of([_dense_only(n) for n in range(6)], dense=False).best(min_ordinary=4)
    assert best is not None
    assert (best.votes, best.ordinary_votes) == (6, 6)


async def test_a_dense_cluster_is_not_identified_until_it_has_ordinary_votes(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """The live false hits of 2026-11-22 (6-7 dense votes): no identification."""
    caplog.set_level(logging.INFO)
    h = make_harness(fast_start_seconds=30)
    await h.play(1, 60)  # track 1 exists now
    await h.quiet(GAP)
    await h.play(9, 1)
    passage = h.engine.passage
    passage.evidence = _evidence_of([_dense_only(n) for n in range(7)], dense=True)
    passage.evidence.lookups = 3
    assert not await h.engine.song.judge_timeline(passage)
    for n in range(1, 5):
        passage.evidence.add({_ordinary(n): [0]}, _rows(1, "ref", [(_ordinary(n), 30.0)]), 0.0)
    assert await h.engine.song.judge_timeline(passage)


def test_evidence_at_random_shifts_never_adds_up() -> None:
    """Accidental 2-vote windows over a whole long passage stay at 2 coherent votes."""
    evidence = TimelineEvidence(frame_seconds=1.0)
    for lookup in range(50):
        shift = 7.0 * lookup  # every lookup at another shift
        hashes = {f"x{lookup}a": [0], f"x{lookup}b": [0]}
        evidence.add(hashes, _rows(2, "ref", [(h, shift) for h in hashes]), 0.0)
    best = evidence.best()
    assert best is not None
    assert best.votes == 2


def test_a_hash_counts_once_per_cluster() -> None:
    """
    Overlapping windows (and overlapping references) see the same hash again: one vote.

    And the second lookup found nothing new, so it does not count as a confirming lookup.
    """
    evidence = TimelineEvidence(frame_seconds=1.0)
    for query_start in (0.0, 6.0):  # the hash at passage time 8 s is in both windows
        position = int(8 - query_start)
        rows = [MatchRow("same", 8, 1, "ref", 0.0), MatchRow("same", 2, 1, "ref", 6.0)]
        evidence.add({"same": [position]}, rows, query_start)
    best = evidence.best()
    assert best is not None
    assert (best.votes, best.lookups) == (1, 1)


def test_a_window_that_holds_an_earlier_one_confirms_nothing() -> None:
    """Early lookups at 4 and 8 s: the 8 s window finds the 4 s window's hashes again."""
    evidence = TimelineEvidence(frame_seconds=1.0)
    rows = [MatchRow(f"h{t}", t + 50, 1, "ref", 0.0) for t in range(3)]
    evidence.add({f"h{t}": [t] for t in range(3)}, rows, 0.0)  # 0-4 s
    evidence.add({f"h{t}": [t] for t in range(3)}, rows, 0.0)  # 0-8 s: the same three again
    best = evidence.best()
    assert best is not None
    assert (best.votes, best.lookups) == (3, 1)
    rows.append(MatchRow("h6", 56, 1, "ref", 0.0))  # a hash from the new audio
    evidence.add({**{f"h{t}": [t] for t in range(3)}, "h6": [6]}, rows, 0.0)
    best = evidence.best()
    assert best is not None
    assert (best.votes, best.lookups) == (4, 2)


def test_evidence_is_kept_apart_per_reference_passage_and_track() -> None:
    evidence = TimelineEvidence(frame_seconds=1.0)
    evidence.add({"a": [0], "b": [0]}, _rows(1, "play-1", [("a", 5.0), ("b", 5.0)]), 0.0)
    evidence.add({"c": [0], "d": [0]}, _rows(1, "play-2", [("c", 5.0), ("d", 5.0)]), 0.0)
    evidence.add({"e": [0]}, _rows(2, "play-1", [("e", 5.0)]), 0.0)
    best = evidence.best()
    assert best is not None
    assert best.votes == 2
    track_2 = evidence.best(track_id=2)
    assert track_2 is not None
    assert track_2.votes == 1
    evidence.clear()
    assert evidence.best() is None


def test_shift_tolerance_is_about_015_seconds() -> None:
    evidence = TimelineEvidence(frame_seconds=0.01)
    # positions in 10 ms steps: 0.10 s apart still agree, 0.40 s apart do not
    evidence.add({"a": [0]}, [MatchRow("a", 1000, 1, "ref", 0.0)], 0.0)
    evidence.add({"b": [0]}, [MatchRow("b", 1010, 1, "ref", 0.0)], 0.0)
    evidence.add({"c": [0]}, [MatchRow("c", 1040, 1, "ref", 0.0)], 0.0)
    best = evidence.best()
    assert best is not None
    assert best.votes == 2


# ---------------------------------------------------------------- acceptance A-H


async def test_a_first_unknown_track_learns_without_self_recognition(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness()
    await h.play(1, 60)
    assert len(h.audd_calls) == 1
    assert [m["title"] for m in h.published] == ["Song 1"]
    refs = h.references()
    assert len(refs) >= 8  # early lookup windows + one every 6 s
    assert {p for _, p in refs} == {h.engine.passage.id}
    assert local_hits(caplog) == []
    # identified passages only learn: one lookup window, every other window was learned
    assert len(h.windows) == len(refs)


async def test_b_track_transition_is_a_hard_boundary(make_harness: Any) -> None:
    h = make_harness()
    await h.play(1, 30)
    first_passage = h.engine.passage
    await h.quiet(GAP)
    assert h.engine.passage is None
    await h.play(2, 30)
    assert h.engine.passage is not first_passage
    assert [m["title"] for m in h.published] == ["Song 1", "Song 2"]
    for window in h.windows:
        assert len(songs_in(window)) == 1, window  # never two songs in one window
    for window in h.windows:
        if songs_in(window) == {2}:
            assert 0 not in window  # no pre-boundary silence either
    # the AudD sample for song 2 is pure song 2
    assert songs_in(h.audd_calls[-1]) == {2}
    # song 2 is learned under its own track, in its own passage
    refs = h.references()
    assert {t for t, p in refs if p == current_passage_id(h)} == {2}


async def test_c_audd_miss_then_retry_in_same_passage(make_harness: Any) -> None:
    h = make_harness(audd_script=[None, None])
    await h.play(1, 90)
    # attempts at 24 s, 54 s (both scripted misses) and 84 s (hit)
    assert len(h.audd_calls) == 3
    assert [m["title"] for m in h.published] == ["Song 1"]


async def test_c_previous_identity_never_blocks_next_track(make_harness: Any) -> None:
    """Regression: an identified track A must not suppress AudD for track B (stale last_key)."""
    h = make_harness()
    await h.play(1, 40)
    await h.quiet(GAP)
    h.audd_script = [None]
    await h.play(2, 80)
    assert [m["title"] for m in h.published] == ["Song 1", "Song 2"]
    assert len(h.audd_calls) == 3  # A, B miss, B hit


# lengths AudD reports in tests that are not about the gapless guard (longer than any play)
LONG = {1: 600, 2: 600, 3: 600}


async def test_d_replay_in_same_stream_matches_earlier_passage(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(durations=LONG)  # AudD reports lengths, so a replay needs no AudD at all
    await h.play(1, 60)
    passage_a = h.engine.passage.id
    await h.quiet(GAP)
    await h.play(2, 40)
    await h.quiet(GAP)
    await h.play(1, 40)
    assert len(h.audd_calls) == 2  # song 1 and song 2 once each; the replay is local
    assert [m["title"] for m in h.published] == ["Song 1", "Song 2", "Song 1"]
    hits = local_hits(caplog)
    assert len(hits) == 1
    assert f"ref_passage={passage_a[:8]}" in hits[0]


async def test_e_persistence_across_restart(make_harness: Any) -> None:
    first = make_harness(durations=LONG)
    await first.play(1, 60)
    first.engine.close()
    # new engine + new database object on the same file = MA restart
    second = make_harness(durations=LONG)
    await second.play(1, 30)
    assert second.audd_calls == []
    assert [m["title"] for m in second.published] == ["Song 1"]


async def test_f_idle_source_does_nothing(make_harness: Any) -> None:
    h = make_harness()
    await h.quiet(120)
    assert h.windows == []
    assert h.audd_calls == []
    assert h.published == []
    assert h.engine.passage is None


async def test_g_late_fingerprint_result_is_discarded(make_harness: Any) -> None:
    gate = asyncio.Event()
    h = make_harness(fingerprint_gate=gate)
    for second in range(12):
        h.engine.feed(music(1, second))
    late = h.engine.task
    assert late is not None
    assert not late.done()
    for _ in range(GAP):
        h.engine.feed(silence())
    for second in range(5):
        h.engine.feed(music(2, second))
    new_passage = h.engine.passage
    gate.set()
    await asyncio.wait_for(late, 5)
    assert h.audd_calls == []
    assert h.published == []
    assert h.references() == []
    assert h.engine.passage is new_passage
    assert not new_passage.identified


async def test_g_late_audd_result_is_discarded(make_harness: Any) -> None:
    gate = asyncio.Event()
    h = make_harness(audd_gate=gate)
    await h.play(1, 23)  # local-only lookups at 12 s and 18 s
    h.engine.feed(music(1, 23))  # 24 s: first AudD attempt, held at the gate
    late = h.engine.task
    for _ in range(3):
        await asyncio.sleep(0)
    assert len(h.audd_calls) == 1  # waiting on AudD
    for _ in range(GAP):
        h.engine.feed(silence())
    h.engine.feed(music(2, 0))
    gate.set()
    await asyncio.wait_for(late, 5)
    assert h.published == []
    assert h.references() == []
    assert h.db.stats().tracks == 0
    assert not h.engine.passage.identified


async def test_lookups_and_learning_go_on_while_the_service_keeps_us_waiting(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Shazam's 429 retries held the task for up to 80 s: that audio was never learned (0.1.2)."""
    caplog.set_level(logging.INFO)
    gate = asyncio.Event()
    h = make_harness(audd_gate=gate)
    await h.play(1, 24)  # the first attempt at 24 s waits at the gate
    assert len(h.audd_calls) == 1
    waiting = h.engine.task
    await h.play(1, 66, start=24)  # 66 s more while the request waits
    assert len(h.audd_calls) == 1  # no second request meanwhile
    assert not waiting.done()
    gate.set()
    await asyncio.wait_for(waiting, 5)
    await h.play(1, 6, start=90)
    assert h.engine.passage.identified
    import sqlite3  # noqa: PLC0415

    with sqlite3.connect(h.db.path) as conn:
        offsets = sorted(
            o for (o,) in conn.execute("SELECT passage_offset_seconds FROM reference_windows")
        )
    # the windows looked up while waiting were learned with the passage (before: none 24-90 s)
    assert sum(1 for o in offsets if 30 <= o <= 84) >= 8


async def test_h_different_track_is_not_a_false_local_hit(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness()
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(3, 30)
    assert local_hits(caplog) == []
    assert [m["title"] for m in h.published] == ["Song 1", "Song 3"]
    assert len(h.audd_calls) == 2


# ---------------------------------------------------------------- AudD scheduling


async def test_audd_cadence_and_cap_for_unknown_passage(
    make_harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rules, "AUDD_MAX_ATTEMPTS_PER_PASSAGE", 6)
    monkeypatch.setattr(rules, "AUDD_SPEED_STEP_PERCENT", 0.0)  # exact sample codes
    h = make_harness(audd_known=set())
    await h.play(9, 900)
    # 24, 54, 84 (30 s apart), then every 90 s to spare AudD requests, capped per passage
    assert len(h.audd_calls) == 6
    window_starts = [c[0] % 1000 for c in h.audd_calls]
    assert window_starts == [12, 42, 72, 162, 252, 342]  # never the 0-12 s intro


async def test_a_long_unidentified_passage_keeps_a_chance(make_harness: Any) -> None:
    """On a live record one passage holds several tracks: past the old cap of 8, AudD goes on."""
    h = make_harness(audd_known=set())
    await h.play(9, 990)
    assert len(h.audd_calls) == 13  # 24, 54, 84, 174, ... 984 s


async def test_thorough_audd_asks_every_30s(make_harness: Any) -> None:
    h = make_harness(audd_known=set(), audd_thorough=True)
    await h.play(9, 300)
    assert len(h.audd_calls) == 10  # 24 s … 294 s


async def test_audd_cadence_resets_for_new_passage(make_harness: Any) -> None:
    h = make_harness(audd_known=set())
    await h.play(9, 200)  # several attempts in a long unknown passage
    await h.quiet(GAP)
    h.audd_known = {2}
    calls_before = len(h.audd_calls)
    await h.play(2, 30)
    assert len(h.audd_calls) == calls_before + 1
    assert h.published[-1]["title"] == "Song 2"


async def test_error_300_style_no_match_does_not_back_off(make_harness: Any) -> None:
    h = make_harness(audd_known=set())
    await h.play(9, 60)
    assert len(h.audd_calls) == 2
    assert h.engine.service.audd_backoff_seconds == 0


async def test_real_audd_failure_backs_off(make_harness: Any) -> None:
    h = make_harness(audd_script=[AudDError("AudD HTTP 500")] * 3)
    await h.play(1, 100)
    # 24 s fails -> blocked 60 s; 84 s fails -> blocked 120 s
    assert len(h.audd_calls) == 2
    assert h.engine.service.audd_backoff_seconds == 120
    assert h.published == []


async def test_no_token_recognizes_known_tracks_only(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    learner = make_harness()
    await learner.play(1, 60)
    learner.engine.close()
    caplog.set_level(logging.WARNING)
    h = make_harness(has_token=False)
    await h.play(3, 30)  # unknown: cannot be identified, warned once
    await h.quiet(GAP)
    await h.play(1, 20)  # known: recognized locally
    assert h.audd_calls == []
    assert [m["title"] for m in h.published] == ["Song 1"]
    assert sum("No recognition service" in r.getMessage() for r in caplog.records) == 1


async def test_declined_metadata_stops_recognition(make_harness: Any) -> None:
    h = make_harness(publish_result=False)
    await h.play(1, 60)
    assert h.engine.stopped
    assert len(h.published) == 1
    assert h.references() == []


async def test_learning_stops_after_cap(make_harness: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(rules, "MAX_LEARN_SECONDS_PER_PASSAGE", 40)
    h = make_harness()
    await h.play(1, 120)
    # early lookup windows (ending 12, 18, 24 s) + learns at 30, 36 s; none after 40 s
    assert len(h.references()) == 5


async def test_a_known_end_lifts_the_learning_cap(make_harness: Any, monkeypatch: Any) -> None:
    """A long track with an exact start and a known length is learned until its end guard."""
    monkeypatch.setattr(rules, "MAX_LEARN_SECONDS_PER_PASSAGE", 40)
    h = make_harness(durations={1: 100})
    await h.play(1, 120)
    seconds = {second for song, second in learned(h)[1]}
    assert max(seconds) > 60  # past the 40 s cap
    assert max(seconds) <= 95  # stops before the end guard (100 - 5 s)


async def test_close_cancels_running_task(make_harness: Any) -> None:
    h = make_harness(fingerprint_gate=asyncio.Event())
    for second in range(12):
        h.engine.feed(music(1, second))
    task = h.engine.task
    h.engine.close()
    with pytest.raises(asyncio.CancelledError):
        await task
    h.engine.feed(music(1, 12))  # ignored after close
    assert h.engine.passage is None


# ---------------------------------------------------------------- early windows


def _offsets(h: Any) -> list[float]:
    import sqlite3  # noqa: PLC0415

    with sqlite3.connect(h.db.path) as conn:
        return [
            float(o)
            for (o,) in conn.execute(
                "SELECT passage_offset_seconds FROM reference_windows ORDER BY id"
            )
        ]


async def test_early_lookup_windows_are_learned_after_identification(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(audd_script=[None])  # AudD misses at 24 s, hits at 54 s
    await h.play(1, 60)
    offsets = _offsets(h)
    # every lookup window from the very start (0-12 s) up to the AudD window (42-54 s)
    assert offsets[:8] == [0, 6, 12, 18, 24, 30, 36, 42]
    assert any("Learned 8 early references" in r.getMessage() for r in caplog.records)


async def test_replay_matches_locally_from_the_start(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(audd_script=[None])  # identified late (54 s) on first play
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(1, 12)  # replay: identified at the very first lookup
    assert len(h.audd_calls) == 2
    assert h.engine.passage.identified
    assert len(local_hits(caplog)) == 1


async def test_local_hit_also_stores_early_windows(make_harness: Any) -> None:
    h = make_harness()
    await h.play(1, 40)
    await h.quiet(GAP)
    await h.play(1, 13)
    replay = h.engine.passage.id
    assert [p for _, p in h.references()].count(replay) >= 1


async def test_early_windows_are_capped(make_harness: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(rules, "MAX_EARLY_WINDOWS", 3)
    h = make_harness(audd_script=[None, None])  # hit at 84 s after 13 lookups
    await h.play(1, 85)
    # 3 kept early windows + the AudD window itself
    assert _offsets(h)[:4] == [0, 6, 12, 72]


async def test_early_windows_of_a_closed_passage_are_never_stored(make_harness: Any) -> None:
    h = make_harness(audd_known=set())
    await h.play(9, 30)
    await h.quiet(GAP)
    h.audd_known = {2}
    await h.play(2, 30)
    assert {t for t, _ in h.references()} == {1}  # only song 2's track (id 1)
    assert all(songs_in(w) for w in h.windows)


# ---------------------------------------------------------------- time-consistent evidence, cap


async def test_sparse_replay_is_identified_by_time_consistent_evidence(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A replay whose windows each repeat only 2 landmarks is still recognized locally."""
    caplog.set_level(logging.INFO)
    h = make_harness()
    await h.play(1, 60)
    await h.quiet(GAP)
    h.engine.close()
    # a new stream without AudD: every 12 s window shares exactly 2 landmarks (every 6th second)
    # with the first play, and overlapping windows share one of them, so distinct votes grow
    # 2, 3, 4, 5, 6: identified at the 5th lookup (36 s)
    replay = make_harness(has_token=False, sparse_every=6)
    await replay.play(1, 40)
    hits = local_hits(caplog)
    assert len(hits) == 1
    assert "accepted (time-consistent)" in hits[0]
    assert "acc=6" in hits[0]
    assert "lookups=5" in hits[0]
    assert "shift=+0.00s" in hits[0]
    assert any("Identified Artist 1 - Song 1 via local" in r.getMessage() for r in caplog.records)


async def test_plays_per_track_are_capped(make_harness: Any) -> None:
    h = make_harness()
    passages = []
    for _ in range(3):
        await h.play(1, 60)
        assert h.engine.passage is not None
        passages.append(h.engine.passage.id)
        await h.quiet(GAP)
    plays = {p for _, p in h.references()}
    # the two most recent plays stay complete; the oldest went whole
    assert plays == {passages[1], passages[2]}


async def test_audd_hit_on_a_known_track_shows_the_stored_metadata(make_harness: Any) -> None:
    """What MA shows equals what is stored, so the album does not jump between plays."""
    h = make_harness()
    await h.play(1, 30)
    first_album = h.db.track_metadata(1)
    await h.quiet(GAP)
    h.db.prune_track(1, "none", 0)  # forget the fingerprints, keep the track: AudD again
    await h.play(1, 30)
    assert len(h.audd_calls) == 2
    assert h.published[-1] == first_album


async def test_abnormally_dense_windows_are_not_stored(
    make_harness: Any, monkeypatch: Any, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(rules, "MAX_LANDMARKS_PER_REFERENCE", 5)  # the fake windows hold ~12
    caplog.set_level(logging.WARNING)
    h = make_harness()
    await h.play(1, 60)
    assert [m["title"] for m in h.published] == ["Song 1"]  # recognition itself is unaffected
    assert h.references() == []
    assert any("Not learning a window" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------- stale work, more stages


async def test_g_late_database_lookup_is_discarded(make_harness: Any) -> None:
    """A lookup of passage N that returns a strong hit after N closed changes nothing in N+1."""
    learner = make_harness()
    await learner.play(1, 60)  # song 1 is known: the late lookup would be a strong local hit
    learner.engine.close()
    gate = asyncio.Event()
    h = make_harness(lookup_gate=gate)
    for second in range(12):
        h.engine.feed(music(1, second))
        await asyncio.sleep(0)
    late = h.engine.task
    assert late is not None
    assert not late.done()  # waiting on the database
    for _ in range(GAP):
        h.engine.feed(silence())
    for second in range(5):
        h.engine.feed(music(2, second))
    new_passage = h.engine.passage
    assert new_passage is not None
    references_before = h.references()
    gate.set()
    await asyncio.wait_for(late, 5)
    assert h.published == []  # no stale metadata
    assert not new_passage.identified  # no track activated in N+1
    assert h.references() == references_before  # nothing written for N or N+1
    assert new_passage.confirmer.pending_track_id is None  # pending state untouched
    assert new_passage.confirmer.latest is None
    assert new_passage.evidence.lookups == 0
    assert new_passage.early_windows == []


async def test_g_late_result_leaves_pending_evidence_of_new_passage_alone(
    make_harness: Any,
) -> None:
    """Evidence collected by passage N+1 survives a stale task of N finishing."""
    learner = make_harness()
    await learner.play(1, 60)
    await learner.quiet(GAP)
    await learner.play(2, 60)
    learner.engine.close()
    gate = asyncio.Event()
    h = make_harness(lookup_gate=gate, sparse_every=6)
    for second in range(12):
        h.engine.feed(music(1, second))
        await asyncio.sleep(0)
    late = h.engine.task
    assert late is not None
    for _ in range(GAP):
        h.engine.feed(silence())
    h.engine.feed(music(2, 0))  # audio resumes: passage N+1 opens
    new_passage = h.engine.passage
    assert new_passage is not None
    new_passage.confirmer.consider(_candidate(2, 2, 1.0))  # N+1 already holds evidence
    new_passage.evidence.add({"h": [0]}, [MatchRow("h", 3, 2, "ref", 0.0)], 0.0)
    gate.set()
    await asyncio.wait_for(late, 5)
    assert new_passage.confirmer.latest == (2, 2)
    assert new_passage.evidence.lookups == 1
    assert h.published == []


# ---------------------------------------------------------------- debug samples


async def test_audd_samples_are_kept_with_outcome_and_measurements(make_harness: Any) -> None:
    h = make_harness(samples=[], audd_script=[None, AudDError("AudD HTTP 500")])
    await h.play(1, 140)  # 24 s no match, 54 s error -> backoff, 114 s hit
    assert h.samples is not None
    outcomes = [info["outcome"] for _, info in h.samples]
    assert outcomes[0] == "no match: no result"
    assert outcomes[1].startswith("error: AudD HTTP 500")
    assert outcomes[-1] == "hit: Artist 1 - Song 1"
    wav, info = h.samples[0]
    assert wav.startswith(b"RIFF")
    assert info["attempt"] == 1
    assert info["window_seconds"] == [12.0, 24.0]
    assert {"rms_dbfs", "peak_dbfs", "clipped_ratio", "lr_correlation"} <= set(info)


async def test_no_samples_kept_when_the_option_is_off(make_harness: Any) -> None:
    h = make_harness()
    await h.play(1, 30)
    assert h.samples is None
    assert h.engine.service.save_sample is None


async def test_no_match_reason_is_logged(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(audd_script=[AudDNoMatch("error 300 (no fingerprint from the sample)")])
    await h.play(1, 30)
    assert any(
        "AudD: no match: error 300 (no fingerprint from the sample)" in r.getMessage()
        for r in caplog.records
    )


async def test_audd_sample_uses_the_speed_correction(make_harness: Any) -> None:
    h = make_harness(samples=[], audd_speed_percent=-2.0)
    await h.play(1, 30)
    assert h.samples is not None
    wav, info = h.samples[0]
    assert info["speed_correction_percent"] == -2.0
    with wave.open(io.BytesIO(wav)) as reader:
        assert reader.getnframes() > 12 * 100  # 12 s at 100 Hz, made ~2 % longer
    assert h.published  # the fake AudD still identifies the (slightly slower) sample


async def test_audd_retries_alternate_the_speed_correction(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """AudD's uploads differ in speed: retries try 1 % slower and faster, the setting in between."""
    caplog.set_level(logging.INFO)
    h = make_harness(samples=[], audd_speed_percent=-3.0, audd_known=set(), audd_thorough=True)
    await h.play(9, 200)
    assert h.samples is not None
    speeds = [info["speed_correction_percent"] for _, info in h.samples]
    assert speeds[:6] == [-3.0, -4.0, -3.0, -2.0, -3.0, -4.0]
    assert messages(caplog, "AudD attempt 2/40 on 12s sample at -4.0%")


async def test_without_the_speed_pattern_every_attempt_uses_the_setting(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Shazam matches across speeds: its retries all go at the setting, every 30 s (2026-12-25)."""
    caplog.set_level(logging.INFO)
    h = make_harness(samples=[], audd_known=set(), audd_thorough=True, vary_speed=False)
    await h.play(9, 200)
    assert h.samples is not None
    assert [info["speed_correction_percent"] for _, info in h.samples][:6] == [0.0] * 6
    assert messages(caplog, "AudD attempt 2/40 on 12s sample at +0.0%")


async def test_the_timecode_uses_the_speed_of_the_identified_sample(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A hit on a retry at another speed converts AudD's timecode and length with that speed."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 1000}, audd_speed_percent=-2.0)
    h.audd_script = [None]  # the first attempt (at -2 %) misses; the retry is at -3 %
    await h.play(1, 70)
    # the hit's window ends at 54 s with timecode ~54-55: the song started at ~1 s and ends at
    # ~1 + 1000 * 0.97 = ~971 s (with the setting's 0.98 it would be ~981 s)
    assert messages(caplog, "AudD attempt 2/20 on 12s sample at -3.0%")
    assert messages(caplog, "Expected end of Artist 1 - Song 1 at 97")


async def test_fast_start_fingerprints_the_start_of_a_passage_densely(make_harness: Any) -> None:
    h = make_harness(fast_start_seconds=30)
    await h.play(1, 60)
    # lookups/learns whose window ends at <= 30 s use 1/4, later ones 1/16
    assert h.divisors[:4] == [4, 4, 4, 4]
    assert h.divisors[-1] == 16
    plain = make_harness()
    await plain.play(2, 30)
    assert set(plain.divisors) == {16}


def _due_passage(h: Any) -> Any:
    """Return the open passage with AudD due (24 s of audio, no attempts yet)."""
    passage = h.engine.passage
    assert passage is not None
    passage.seconds = 24.0
    return passage


async def test_audd_is_postponed_only_for_a_promising_candidate(make_harness: Any) -> None:
    h = make_harness()
    h.engine.feed(music(1, 0))
    passage = _due_passage(h)
    assert not await h.engine.song.postpones_service(passage)  # option off
    h.engine.song.postpone_audd = True
    assert not await h.engine.song.postpones_service(passage)  # no candidate yet
    passage.confirmer.consider(_candidate(7, 1, 1.0))  # an accidental 1-vote candidate
    assert not await h.engine.song.postpones_service(passage)
    passage.confirmer.consider(_candidate(7, 2, 1.0))  # 2 votes: accidental ones reach that
    assert not await h.engine.song.postpones_service(passage)
    passage.confirmer.consider(_candidate(7, 3, 1.0))  # 3: rarely paid off live (2026-11-27)
    assert not await h.engine.song.postpones_service(passage)
    passage.confirmer = MatchConfirmer()  # (a second credible one would identify the passage)
    passage.confirmer.consider(_candidate(7, 4, 1.0))  # a promising candidate
    assert await h.engine.song.postpones_service(passage)
    assert await h.engine.song.postpones_service(passage)
    # at most MAX_AUDD_POSTPONES per passage
    assert not await h.engine.song.postpones_service(passage)
    assert passage.audd_postponed == rules.MAX_AUDD_POSTPONES


async def test_audd_waits_for_the_ordinary_votes_of_a_cluster(make_harness: Any) -> None:
    """A cluster with the votes but not yet the ordinary ones gets one more lookup (max 2)."""
    h = make_harness()
    h.engine.song.postpone_audd = True
    h.engine.feed(music(1, 0))
    passage = _due_passage(h)
    passage.evidence = _evidence_of([_dense_only(n) for n in range(5)], dense=True)
    assert not await h.engine.song.postpones_service(passage)  # 5 votes: not enough
    passage.evidence = _evidence_of([_dense_only(n) for n in range(6)], dense=True)
    assert await h.engine.song.postpones_service(passage)
    assert await h.engine.song.postpones_service(passage)
    assert not await h.engine.song.postpones_service(passage)


async def test_audd_is_not_postponed_when_it_is_not_due(make_harness: Any) -> None:
    h = make_harness()
    h.engine.song.postpone_audd = True
    h.engine.feed(music(1, 0))
    passage = _due_passage(h)
    passage.seconds = 18.0  # before the first AudD attempt
    passage.confirmer.consider(_candidate(7, 3, 1.0))
    assert not await h.engine.song.postpones_service(passage)
    assert passage.audd_postponed == 0


async def test_without_token_nothing_is_postponed(make_harness: Any) -> None:
    h = make_harness(has_token=False)
    h.engine.song.postpone_audd = True
    h.engine.feed(music(1, 0))
    passage = _due_passage(h)
    passage.confirmer.consider(_candidate(7, 3, 1.0))
    assert not await h.engine.song.postpones_service(passage)


# ---------------------------------------------------------------- gapless guard


def learned(h: Any) -> dict[int, set[tuple[int, int]]]:
    """Return per track id the (song, second) of every stored landmark."""
    import sqlite3  # noqa: PLC0415

    with sqlite3.connect(h.db.path) as conn:
        rows = conn.execute(
            "SELECT r.track_id, l.fingerprint_hash FROM landmarks l "
            "JOIN reference_windows r ON r.id = l.reference_id"
        ).fetchall()
    result: dict[int, set[tuple[int, int]]] = {}
    for track_id, fp_hash in rows:
        song, second = str(fp_hash)[1:].split("t")
        result.setdefault(int(track_id), set()).add((int(song), int(second)))
    return result


def messages(caplog: pytest.LogCaptureFixture, text: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if text in r.getMessage()]


async def test_gapless_next_track_is_not_learned_under_the_previous_one(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 60, 2: 50})
    await h.play(1, 60)
    await h.play(2, 60)  # no silence in between
    assert [m["title"] for m in h.published] == ["Song 1", "Song 2"]
    songs = {track: {song for song, _ in seconds} for track, seconds in learned(h).items()}
    assert songs == {1: {1}, 2: {2}}
    # learning of song 1 stopped TRACK_END_GUARD_SECONDS before its end
    assert max(second for _, second in learned(h)[1]) < 60 - rules.TRACK_END_GUARD_SECONDS
    assert len(messages(caplog, "Track boundary (no gap)")) == 2  # after song 1 and song 2
    assert messages(caplog, "Expected end of Artist 1 - Song 1 at 60s")
    # both plays are in the history (2026-12-17: one closed by a soft boundary was missing)
    played = [p.passage_id for p in h.plays if isinstance(p, PlayRecord)]
    assert len(played) == 2
    assert len(set(played)) == 2


async def test_without_a_duration_there_is_no_soft_boundary(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness()  # AudD reports no timecode or duration
    await h.play(1, 60)
    await h.play(2, 30)
    assert messages(caplog, "Track boundary (no gap)") == []
    assert [m["title"] for m in h.published] == ["Song 1"]


async def test_a_song_without_any_length_is_asked_whether_it_still_plays(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Bee Gees *The Many Faces Of* (2026-12-26): no length anywhere, no gap: B1's name stayed."""
    caplog.set_level(logging.INFO)
    # a free service; song 1 has no length, song 2's answer carries a timecode (it has one)
    h = make_harness(check_predictions=True, audd_known={1, 2}, durations={2: 200})
    await h.play(1, 150)
    await h.play(2, 90)  # the next song without a gap
    assert messages(caplog, "No length known for Artist 1 - Song 1")
    assert messages(caplog, "Artist 1 - Song 1 still plays (no length known)")
    assert len(messages(caplog, "Track boundary (no gap)")) == 1
    assert [m["title"] for m in h.published][-1] == "Song 2"
    # what was learned under song 1 after song 2 began moved to song 2 (or was dropped)
    assert all(song == 1 for song, _ in learned(h)[1])


async def test_a_long_song_without_length_learns_on_while_it_is_asked_about(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(check_predictions=True, audd_known={1})
    await h.play(1, 300)
    assert messages(caplog, "Track boundary (no gap)") == []
    assert len(messages(caplog, "still plays (no length known)")) >= 5
    seconds = sorted(second for _, second in learned(h)[1])
    assert seconds[-1] >= 280
    # no holes around the moments it asked: every 6 s window is learned
    assert all(b - a <= 6 for a, b in itertools.pairwise(seconds))


async def test_a_free_service_asks_on_when_the_catalogue_length_proves_another_edits(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Moody Blues Tuesday Afternoon (2026-12-27): the name stayed 16 min through the side."""
    caplog.set_level(logging.INFO)
    h = make_harness(check_predictions=True, audd_known={1, 2}, durations={1: 40, 2: 200})
    await h.play(1, 130)  # the record's edit is much longer than the catalogue's
    await h.play(2, 90)  # the next song without a gap
    assert messages(caplog, "still plays: its catalogue length was another edit's")
    # asked on as a song with no length, so the next song ends it
    assert messages(caplog, "still plays (no length known)")
    assert [m["title"] for m in h.published][-1] == "Song 2"


async def test_the_same_title_under_another_credit_is_the_same_song(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Eartha Kitt / Ertha Kitt (2026-12-26): another credit of the same song is no next track."""
    caplog.set_level(logging.INFO)
    other_credit = metadata_for(1) | {"artist": "Another Credit"}
    h = make_harness(check_predictions=True, audd_known={1})  # no length anywhere: asked on
    h.audd_script = [PLAYING, PLAYING, *[other_credit] * 30]
    await h.play(1, 200)
    assert len(messages(caplog, "still plays (no length known)")) >= 2
    assert messages(caplog, "Track boundary (no gap)") == []
    assert {m["title"] for m in h.published} == {"Song 1"}


async def test_a_service_start_inside_the_quiet_intro_is_trusted(make_harness: Any) -> None:
    h = make_harness()
    timeline = h.engine.timeline
    quiet = Passage(window_bytes=2400, after_gap=True, intro_seconds=10.0)
    # the sample ends 24 s into the passage, 50 s into the song: it began 26 s before the passage
    start, exact = timeline.audd_song_start(quiet, None, metadata_for(1), 24.0, 50.0)
    assert (round(start or 0), exact) == (-26, True)
    plain = Passage(window_bytes=2400, after_gap=True)
    start, exact = timeline.audd_song_start(plain, None, metadata_for(1), 24.0, 50.0)
    assert exact is False  # no quiet audio before it: another edit's timecode
    far = Passage(window_bytes=2400, after_gap=True, intro_seconds=10.0)
    start, exact = timeline.audd_song_start(far, None, metadata_for(1), 24.0, 90.0)
    assert exact is False  # 66 s before the passage: more than the quiet intro explains


async def test_early_windows_from_before_the_song_are_not_learned(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(durations={2: 120}, audd_known={2})
    await h.play(1, 10, start=170)  # the stream starts on the tail of another track
    await h.play(2, 40)  # without a gap
    assert [m["title"] for m in h.published] == ["Song 2"]
    assert {song for seconds in learned(h).values() for song, _ in seconds} == {2}
    assert messages(caplog, "Not learning 2 early windows outside Artist 2 - Song 2")


async def test_a_longer_version_than_the_duration_is_relearned_without_a_guard(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 40})  # AudD knows a shorter edit than the record plays
    await h.play(1, 130)
    assert len(messages(caplog, "Track boundary (no gap)")) == 1
    assert messages(caplog, "already playing longer than its known duration")
    # EXPERIMENT (candidates 1h/1i): asked once whether it still plays, then no more checks
    assert len(messages(caplog, "still plays: its catalogue length was another edit's")) == 1
    assert [m["title"] for m in h.published] == ["Song 1", "Song 1"]
    assert set(learned(h)) == {1}
    # the second passage keeps learning to the end of the record's (longer) version
    assert max(second for _, second in learned(h)[1]) >= 110


async def test_a_local_hit_uses_the_stored_duration(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 60, 2: 50})
    await h.play(1, 60)
    await h.play(2, 50)
    await h.quiet(GAP)
    calls = len(h.audd_calls)
    await h.play(1, 60)
    await h.play(2, 20)
    assert len(h.audd_calls) == calls  # the replay of song 1 was recognized locally
    assert messages(caplog, "Identified Artist 1 - Song 1 via local")
    assert len(messages(caplog, "Expected end of Artist 1 - Song 1 at 60s")) == 2
    songs = {track: {song for song, _ in seconds} for track, seconds in learned(h).items()}
    assert songs == {1: {1}, 2: {2}}


async def test_the_guard_scales_with_the_speed_correction(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    # a turntable 2 % fast: 100 s of the recording takes 98 s
    h = make_harness(durations={1: 100}, audd_speed_percent=-2.0)
    await h.play(1, 30)
    # timecode 24 at 24 s: song started at 24 - 24 * 0.98 = 0.48 s; ends at 0.48 + 98 = 98.5 s
    assert messages(caplog, "Expected end of Artist 1 - Song 1 at 98s")


async def test_the_report_carries_position_and_length(make_harness: Any) -> None:
    """MA gets the position in the song and the track length, so it can show a progress bar."""
    h = make_harness(durations={1: 60})
    await h.play(1, 30)
    report = h.published[0]
    # identified by AudD at 24 s with timecode 00:24: the song started with the passage
    assert report["elapsed_seconds"] == pytest.approx(24, abs=1)
    assert report["playback_duration_seconds"] == pytest.approx(60)
    # the position belongs to this play only: it is not stored with the track
    assert "elapsed_seconds" not in h.db.track_metadata(1)


async def test_a_local_hit_reports_the_position_too(make_harness: Any) -> None:
    h = make_harness(durations={1: 60})
    await h.play(1, 60)
    await h.quiet(GAP)
    calls = len(h.audd_calls)
    await h.play(1, 40)
    assert len(h.audd_calls) == calls
    report = h.published[-1]
    assert 0 < report["elapsed_seconds"] <= 40
    assert report["playback_duration_seconds"] == pytest.approx(60, abs=1)


async def test_without_timing_the_report_has_no_position(make_harness: Any) -> None:
    h = make_harness()  # AudD reports no timecode or duration
    await h.play(1, 30)
    assert "elapsed_seconds" not in h.published[0]
    assert "playback_duration_seconds" not in h.published[0]


async def test_the_reported_length_follows_the_speed_correction(make_harness: Any) -> None:
    h = make_harness(durations={1: 100}, audd_speed_percent=-2.0)
    await h.play(1, 30)
    assert h.published[0]["playback_duration_seconds"] == pytest.approx(98)


async def test_a_local_hit_without_length_asks_audd_once_for_it(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A track learned before lengths were stored gets its length from one extra AudD call."""
    caplog.set_level(logging.INFO)
    h = make_harness()  # first play: AudD reports no length
    await h.play(1, 60)
    await h.quiet(GAP)
    assert "duration_seconds" not in (h.db.track_metadata(1) or {})
    h.durations[1] = 100  # from now on AudD knows the length
    calls = len(h.audd_calls)
    await h.play(1, 60)
    assert messages(caplog, "Identified Artist 1 - Song 1 via local")
    assert len(h.audd_calls) == calls + 1  # exactly one length request
    assert messages(caplog, "Learned the length of Artist 1 - Song 1 via AudD: 100s")
    assert (h.db.track_metadata(1) or {})["duration_seconds"] == 100
    # MA got the metadata again, now with the length
    assert h.published[-1]["title"] == "Song 1"
    assert h.published[-1]["playback_duration_seconds"] == pytest.approx(100, abs=1)
    # a later replay knows the length: no AudD at all
    await h.quiet(GAP)
    calls = len(h.audd_calls)
    await h.play(1, 40)
    assert len(h.audd_calls) == calls


async def test_a_known_track_without_length_asks_apple_not_the_service(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A learned track with an Apple Music id gets its length from Apple's catalogue (0.1.2)."""
    caplog.set_level(logging.INFO)
    h = make_harness(apple_ids={1: "738560943"}, catalogue={"738560943": 100.0})
    await h.play(1, 60)  # learned via the service, which reports no length
    assert "duration_seconds" not in (h.db.track_metadata(1) or {})
    await h.quiet(GAP)
    await h.play(1, 60)
    assert not messages(caplog, "Asking AudD for the length")  # no service request for it
    assert h.catalogue_calls == ["738560943"]
    assert messages(caplog, "Learned the length of Artist 1 - Song 1 from Apple's catalogue: 100s")
    assert (h.db.track_metadata(1) or {})["duration_seconds"] == 100
    assert h.published[-1]["playback_duration_seconds"] == pytest.approx(100, abs=1)
    await h.quiet(GAP)
    await h.play(1, 40)
    assert h.catalogue_calls == ["738560943"]  # known now: not asked again


async def test_the_catalogue_length_lifts_a_wrong_no_length_mark(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Until 0.1.2 a wrong storefront left "no length" marks: the catalogue still fills them."""
    caplog.set_level(logging.INFO)
    h = make_harness(apple_ids={1: "1"}, catalogue={"1": 100.0})
    await h.play(1, 60)
    h.db.mark_length_checked(1)
    await h.quiet(GAP)
    await h.play(1, 60)
    metadata = h.db.track_metadata(1) or {}
    assert metadata["duration_seconds"] == 100
    assert "length_checked" not in metadata


async def test_no_catalogue_length_falls_back_to_the_service(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Apple has no length for the id: the service is asked once, as before."""
    caplog.set_level(logging.INFO)
    h = make_harness(apple_ids={1: "1"}, catalogue={}, durations={1: 100})
    h.durations.clear()  # learned without a length ...
    await h.play(1, 60)
    await h.quiet(GAP)
    h.durations[1] = 100  # ... the service knows it now
    await h.play(1, 60)
    assert messages(caplog, "Apple's catalogue has no length for Artist 1 - Song 1 (Apple id 1)")
    assert len(messages(caplog, "Asking AudD for the length")) == 1
    assert messages(caplog, "Learned the length of Artist 1 - Song 1 via AudD: 100s")


async def test_the_length_check_ignores_another_name(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """If AudD names another track, the local recognition stands and nothing is stored."""
    caplog.set_level(logging.INFO)
    h = make_harness()
    await h.play(1, 60)
    await h.quiet(GAP)
    calls = len(h.audd_calls)
    h.audd_script = [{"artist": "Someone", "title": "Else", "duration_seconds": 99}] * 2
    await h.play(1, 60)
    assert len(h.audd_calls) == calls + 1  # AudD answered: no second check
    assert messages(caplog, "AudD names it Someone - Else, not Artist 1 - Song 1")
    assert "duration_seconds" not in (h.db.track_metadata(1) or {})
    assert [m["title"] for m in h.published] == ["Song 1", "Song 1"]


async def test_the_position_is_asked_up_to_five_times_when_audd_misses(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """AudD often misses live recordings: the position check keeps trying (0.13: 5, was 2)."""
    caplog.set_level(logging.INFO)
    h = make_harness(sparse_every=3)
    await _weak_position_after_a_gap(h)  # an uncertain local position: the check is due
    h.audd_script = [None] * 5 + [PLAYING]  # five misses, then AudD would answer
    await h.play(1, 200, start=190)
    assert len(messages(caplog, "Asking AudD for the position")) == 5


async def test_a_track_audd_knows_no_length_for_is_asked_only_once(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """AudD names the track but has no length: later plays do not ask again."""
    caplog.set_level(logging.INFO)
    h = make_harness()  # AudD never reports a length for song 1
    await h.play(1, 60)
    await h.quiet(GAP)
    calls = len(h.audd_calls)
    await h.play(1, 60)
    assert len(h.audd_calls) == calls + 1  # the one length request
    assert messages(caplog, "AudD reports no length for Artist 1 - Song 1; not asked again")
    assert (h.db.track_metadata(1) or {}).get("length_checked") is True
    for _ in range(2):  # the one position request (its own rule, once per track), then nothing
        await h.quiet(GAP)
        await h.play(1, 60)
    assert len(messages(caplog, "Asking AudD for the length")) == 1
    assert len(messages(caplog, "Asking AudD for the position")) == 1
    await h.quiet(GAP)
    calls = len(h.audd_calls)
    await h.play(1, 60)
    assert len(h.audd_calls) == calls  # recognized locally, no AudD at all


async def test_a_missed_length_request_is_retried_after_30s(make_harness: Any) -> None:
    """A length request that AudD misses is tried again 30 s later."""
    h = make_harness()
    await h.play(1, 60)
    await h.quiet(GAP)
    h.durations[1] = 300
    h.audd_script = [None]  # the first length request misses
    calls = len(h.audd_calls)
    await h.play(1, 80)
    assert len(h.audd_calls) == calls + 2  # the miss and a retry ~30 s later
    assert (h.db.track_metadata(1) or {})["duration_seconds"] == 300


# ---------------------------------------------------------------- self-correcting track ends


async def test_the_next_track_trims_the_previous_one_to_its_real_end(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """AudD's length is too long (another edit): the next track's start corrects the learning."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 80, 2: 600})  # song 1 really lasts 60 s on this record
    await h.play(1, 60)
    await h.play(2, 60)  # no gap: song 2 starts at 60 s, the soft boundary comes at 85 s
    assert messages(caplog, "Track boundary (no gap)")
    assert messages(caplog, "Artist 2 - Song 2 started 25s before the boundary")
    songs = {track: {song for song, _ in seconds} for track, seconds in learned(h).items()}
    assert songs[1] == {1}  # nothing of song 2 is left under song 1
    assert messages(caplog, "Track 1: observed length 60s noted")


async def test_an_observed_length_seen_twice_replaces_audds(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 80, 2: 600})
    for _ in range(2):
        await h.play(1, 60)
        await h.play(2, 60)
        await h.quiet(GAP, level=3)
    assert messages(caplog, "Track 1: observed length 60s adopted")
    metadata = h.db.track_metadata(1) or {}
    assert metadata["duration_seconds"] == pytest.approx(60, abs=1)
    assert metadata["duration_source"] == "observed"


async def test_a_real_gap_gives_an_observed_length_but_a_dropout_does_not(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(1, 30)
    await h.quiet(2, level=0)  # 2 s of digital zeros mid-song: a stream dropout
    await h.play(1, 28, start=32)
    assert messages(caplog, "Stream dropout: 2.0s of digital silence ignored")
    assert messages(caplog, "Track boundary") == []
    await h.quiet(SIDE_END)  # quiet hiss: a real gap after 60 s of song, nothing follows
    assert messages(caplog, "Track 1: observed length 60s noted")


async def test_a_lifted_needle_is_only_noted(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A gap mid-song gives one observation; it takes two that agree to change the length."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(1, 60)
    await h.quiet(SIDE_END)  # the needle is lifted 240 s before the end (and the record changed)
    assert messages(caplog, "Track 1: observed length 60s noted")
    assert (h.db.track_metadata(1) or {})["duration_seconds"] == 300


async def test_a_long_digital_silence_is_a_gap(make_harness: Any) -> None:
    """The source stopped sending audio: after the dropout limit the passage closes."""
    h = make_harness()
    await h.play(1, 30)  # identified at 24 s
    await h.quiet(int(rules.RECONNECT_MAX_SECONDS) + 1, level=0)
    assert h.engine.passage is None


async def test_digital_silence_closes_an_unidentified_passage_sooner(make_harness: Any) -> None:
    h = make_harness(audd_known=set())
    await h.play(1, 30)
    await h.quiet(int(rules.DROPOUT_MAX_SECONDS) + 1, level=0)
    assert h.engine.passage is None


async def test_a_source_reconnect_does_not_split_an_identified_track(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Wi-Fi, 2026-11-21): 10-26 s of zeros per reconnect split Spaceman in 4."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 120})
    await h.play(1, 40)
    passage = h.engine.passage
    await h.quiet(20, level=0)  # MA fills the reconnect with digital zeros
    await h.play(1, 40, start=60)  # the song went on meanwhile
    assert h.engine.passage is passage
    assert messages(caplog, "Stream dropout: 20.0s of digital silence ignored")
    assert messages(caplog, "Track boundary") == []
    assert len(h.audd_calls) == 1


async def test_a_local_hit_uses_the_stored_song_start_of_its_reference(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A reference play that began mid-song no longer shifts the expected end of a replay."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 40, 2: 100})
    await h.play(1, 40)
    await h.play(2, 60)  # gapless: the passage of song 2 begins 5 s into it (soft boundary)
    assert messages(caplog, "Expected end of Artist 2 - Song 2 at 95s (song started at -5s")
    await h.quiet(GAP, level=3)
    await h.play(2, 40)  # replay of song 2 from its start: recognized locally
    assert messages(caplog, "Identified Artist 2 - Song 2 via local")
    # without the stored start of the reference play this would say "song started at 5s"
    assert messages(caplog, "Expected end of Artist 2 - Song 2 at 100s (song started at 0s")


# ---------------------------------------------------------------- withdrawing the shown track


async def test_an_unknown_next_track_withdraws_the_shown_one(make_harness: Any) -> None:
    """After a track, an unidentified passage replaces it with the source placeholder."""
    h = make_harness(audd_known={1})
    await h.play(1, 40)
    await h.quiet(GAP)
    assert h.cleared == 0  # during the gap the last track stays
    await h.play(9, 30)  # unknown: the first lookup at 12 s does not identify it
    assert h.cleared == 1
    assert [m["title"] for m in h.published] == ["Song 1"]


async def test_a_quickly_recognized_next_track_switches_directly(make_harness: Any) -> None:
    h = make_harness(durations={1: 600, 2: 600})
    await h.play(1, 40)
    await h.quiet(GAP)
    await h.play(2, 40)
    await h.quiet(GAP)
    await h.play(1, 30)  # known: recognized at the first lookup, no placeholder in between
    assert h.cleared == 1  # only once: when song 2 was still unknown (first play)
    assert [m["title"] for m in h.published] == ["Song 1", "Song 2", "Song 1"]


async def test_a_long_silence_withdraws_the_shown_track(make_harness: Any) -> None:
    """The record has ended: after 12 s of silence MA shows the source again."""
    h = make_harness()
    await h.play(1, 40)
    await h.quiet(GAP)
    assert h.cleared == 0  # a short gap between tracks keeps the title
    await h.quiet(int(rules.WITHDRAW_AFTER_SILENCE_SECONDS))
    assert h.cleared == 1
    await h.quiet(60)
    assert h.cleared == 1  # withdrawn once


# ---------------------------------------------------------------- trusting a local position


async def test_the_previous_plays_tail_moves_to_the_song_that_followed(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A misnamed or too-long play gives its windows of the next song to that song, not the bin."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 80, 2: 600})  # song 1 really lasts 60 s on this record
    await h.play(1, 60)
    await h.play(2, 60)  # no gap: song 2 starts at 60 s, the soft boundary comes at 85 s
    assert messages(caplog, "Artist 2 - Song 2 started 25s before the boundary")
    moved = messages(caplog, "moved ")
    assert moved
    assert "moved 0 " not in moved[0]
    songs = {track: {song for song, _ in seconds} for track, seconds in learned(h).items()}
    assert songs[1] == {1}
    # song 2's first seconds were only heard before the soft boundary: they came with the move
    assert min(second for song, second in learned(h)[2] if song == 2) < 25


async def test_confirmed_needs_time_consistent_evidence(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Two lookups with the same three hashes of a track are not yet one recording."""
    caplog.set_level(logging.INFO)
    h = make_harness()
    await h.play(1, 60)
    await h.quiet(GAP)
    calls = len(h.audd_calls)
    await h.play(9, 6)  # unknown audio...
    await h.play(1, 3, start=10)  # ...with three seconds of song 1 inside both lookups
    await h.play(9, 9, start=6)
    await h.quiet(GAP)
    assert messages(caplog, "LOCAL CANDIDATE: Artist 1 - Song 1 votes=3")
    assert not [m for m in messages(caplog, "accepted (confirmed)") if "Song 1" in m]
    assert len(h.audd_calls) == calls  # the passage ended before AudD was due


async def test_a_weak_far_position_after_a_gap_is_not_trusted(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A passage after a gap starts with its song unless a strong match says otherwise."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300}, sparse_every=3)  # a new play: few votes per window
    await h.play(1, 60, start=100)  # the stream starts mid-song: AudD puts the start at -100 s
    assert messages(caplog, "Expected end of Artist 1 - Song 1 at 200s (song started at -100s")
    await h.quiet(LIFT)
    await h.play(1, 30, start=100)  # the same stretch after a gap: a weak local position
    assert messages(caplog, "Position of Artist 1 - Song 1 uncertain")
    assert messages(caplog, "Expected end of Artist 1 - Song 1 at 300s (song started at 0s")


async def _weak_position_after_a_gap(h: Any) -> None:
    """Learn song 1 from 100 s on without a song start, then play it from 160 s after a gap."""
    await h.play(1, 120, start=100)  # no timecode: the stored play is assumed to start the song
    await h.quiet(GAP)
    h.db.upsert_track({**metadata_for(1), "duration_seconds": 300})  # a known length
    await h.quiet(LIFT)
    await h.play(1, 30, start=160)  # 60 s later in the song than that play: start -60 s, weak


async def test_a_gap_where_the_weak_position_said_confirms_it(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """The distrusted local start predicted the song's end; the gap came there: keep it."""
    caplog.set_level(logging.INFO)
    h = make_harness(sparse_every=3)
    await _weak_position_after_a_gap(h)
    assert messages(caplog, "Position of Artist 1 - Song 1 uncertain (song start -60s")
    await h.play(1, 208, start=190)  # on to 240 s of the passage: -60 + 300
    await h.quiet(GAP)
    assert messages(caplog, "The gap at 238s fits the end the local position implied (240s)")
    starts = (h.db.track_metadata(1) or {})["song_starts"]
    assert -60.0 in starts.values()
    assert not messages(caplog, "observed length")  # the length decided the fit


async def test_a_lifted_needle_does_not_confirm_a_weak_position(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(sparse_every=3)
    await _weak_position_after_a_gap(h)
    await h.play(1, 120, start=190)  # lifted at 150 s of the passage, 90 s before that end
    await h.quiet(GAP)
    assert not messages(caplog, "fits the end the local position implied")
    assert "song_starts" not in (h.db.track_metadata(1) or {})


async def test_a_weak_position_is_decided_later(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Needle drop: the position is too weak at the hit, but adds up while the record plays."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300}, sparse_every=3)
    await h.play(1, 90, start=100)  # first play from mid-song: AudD stores the song start
    await h.quiet(GAP)
    published = len(h.published)
    await h.play(1, 80, start=100)  # the same stretch again after a gap
    assert messages(caplog, "Position of Artist 1 - Song 1 uncertain")
    assert messages(caplog, "Position of Artist 1 - Song 1 decided later: song started at -100s")
    assert messages(caplog, "Expected end of Artist 1 - Song 1 at 200s (song started at -100s")
    report = h.published[-1]
    assert len(h.published) > published + 1  # the hit, then the corrected position
    assert report["elapsed_seconds"] > 100  # the progress bar now shows the song position
    starts = (h.db.track_metadata(1) or {})["song_starts"]
    assert sorted(starts.values()) == [-100.0, -100.0]  # this play is positioned now too


def test_a_song_start_with_an_equal_rival_is_not_decisive() -> None:
    """A song that repeats itself: two song starts with the same evidence decide nothing."""
    evidence = eng.TimelineEvidence(frame_seconds=1.0)
    rows = []
    query: dict[str, list[int]] = {}
    for i in range(15):
        for start, prefix in ((0.0, "a"), (60.0, "b")):  # the same audio at two places
            fp_hash = f"{prefix}{i}"
            query[fp_hash] = [i]
            rows.append(MatchRow(fp_hash, i, 1, "ref", start))
    evidence.add(query, rows, 0.0)
    evidence.add(query, rows, 0.0)
    position = evidence.song_start(1, {"ref": 0.0})
    assert position is not None
    assert position.votes == 15
    assert position.rival_votes == 15
    assert not position.decisive
    rows = [r for r in rows if r.fingerprint_hash.startswith("a")]
    evidence = eng.TimelineEvidence(frame_seconds=1.0)
    evidence.add(query, rows, 0.0)
    evidence.add(query, rows, 0.0)
    position = evidence.song_start(1, {"ref": 0.0})
    assert position is not None
    assert position.decisive
    assert evidence.song_start(1, {}) is None  # a play without a stored start says nothing


async def test_an_audd_timecode_far_before_a_passage_after_a_gap_is_not_trusted(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (In The Air Tonight, 2026-11-20): another edit's timecode ended the passage."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(2, 30)
    await h.quiet(GAP)
    # after the gap the passage holds song 1 from 100 s on: AudD's timecode says -100 s
    await h.play(1, 80, start=100)
    assert messages(caplog, "probably another edit's timecode")
    assert messages(caplog, "Expected end of Artist 1 - Song 1 at 300s (song started at 0s")
    assert messages(caplog, "Track boundary (no gap)") == []
    assert "song_starts" not in (h.db.track_metadata(1) or {})  # nothing stored as exact


async def test_a_wrong_title_with_a_far_timecode_is_corrected_by_a_second_check(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Coldplay, 2026-11-22/23): Always In My Head named "O" at 6:16, twice."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 210})
    await h.play(2, 30)
    await h.quiet(GAP)
    wrong = {**metadata_for(5), "audd_timecode": "06:16", "duration_seconds": 466}
    h.audd_script = [wrong]  # the first answer after the gap; later ones are the real song
    calls = len(h.audd_calls)
    await h.play(1, 90)
    assert messages(caplog, "AudD places Artist 5 - Song 5 352s before this passage")
    assert messages(caplog, "Checking the title Artist 5 - Song 5 with AudD once more")
    assert messages(caplog, "AudD names it Artist 1 - Song 1 with a plausible position")
    assert len(h.audd_calls) == calls + 2  # one extra request
    assert h.published[-1]["title"] == "Song 1"
    tracks = {(h.db.track_metadata(t) or {}).get("title"): t for t in learned(h)}
    assert set(tracks) == {"Song 1", "Song 2"}  # the wrong track is gone
    assert {song for song, _ in learned(h)[tracks["Song 1"]]} == {1}


async def test_a_needle_drop_title_is_confirmed_by_the_check(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A real needle drop mid-song: the second answer names the same track, nothing changes."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(2, 30)
    await h.quiet(GAP)
    calls = len(h.audd_calls)
    await h.play(1, 90, start=100)
    assert messages(caplog, "AudD confirms Artist 1 - Song 1")
    assert messages(caplog, "AudD names it") == []
    assert len(h.audd_calls) == calls + 2


async def test_a_doubted_title_is_not_learned_while_its_check_gets_no_answer(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Kurt Vile D1, 2026-12-12): an unanswered check left a mix's name learned."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 210})
    await h.play(2, 30)
    await h.quiet(GAP)
    wrong = {**metadata_for(5), "audd_timecode": "11:06", "duration_seconds": 838}
    h.audd_script = [wrong, None, None, None, None]  # the checks get no answer
    await h.play(1, 200)  # the third check comes at the slow cadence (90 s)
    assert len(messages(caplog, "No answer about the title Artist 5 - Song 5")) == 3
    assert len(messages(caplog, "Checking the title")) == 3  # MAX_UNANSWERED_TITLE_CHECKS
    tracks = {(h.db.track_metadata(t) or {}).get("title") for t in learned(h)}
    assert "Song 5" not in tracks  # nothing learned under the doubted title
    await h.quiet(GAP)
    assert "Song 5" not in {(h.db.track_metadata(t) or {}).get("title") for t in learned(h)}


async def test_a_doubted_title_is_learned_once_a_later_check_confirms_it(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """No answer first, then the check confirms: the windows kept meanwhile are learned."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(2, 30)
    await h.quiet(GAP)
    h.audd_script = [PLAYING, None]  # the needle drop's hit, then one unanswered check
    await h.play(1, 110, start=100)
    assert messages(caplog, "No answer about the title Artist 1 - Song 1 (1/3)")
    assert messages(caplog, "AudD confirms Artist 1 - Song 1")
    tracks = {(h.db.track_metadata(t) or {}).get("title"): t for t in learned(h)}
    assert "Song 1" in tracks
    windows = learned(h)[tracks["Song 1"]]
    assert min(second for _, second in windows) < 112  # the first windows were kept, then learned


async def test_a_needle_drop_ending_without_a_gap_is_caught_at_audds_implied_end(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Olivia Dean, 2026-11-24): the next track played 2.5 min under the old name."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 200, 3: 200})
    await h.play(2, 30)
    await h.quiet(GAP)
    await h.play(1, 100, start=100)  # the needle drop: the last 100 s of song 1
    await h.play(3, 60)  # the next song follows without a gap
    assert messages(caplog, "probably another edit's timecode")
    assert messages(caplog, "If it was a needle drop, Artist 1 - Song 1 ends at 100s")
    # EXPERIMENT (candidate 3): the title check heard the same start: shown, not yet stored
    assert messages(caplog, "Two answers put the start of Artist 1 - Song 1 100s before")
    assert messages(caplog, "AudD names Artist 3 - Song 3 from 100s")
    assert messages(caplog, "Track boundary (no gap): Artist 1 - Song 1")
    assert h.published[-1]["title"] == "Song 3"
    windows = learned(h)
    tracks = {(h.db.track_metadata(t) or {}).get("title"): t for t in windows}
    assert {song for song, _ in windows[tracks["Song 1"]]} == {1}  # no song 3 under song 1
    assert {song for song, _ in windows[tracks["Song 3"]]} == {3}
    starts = (h.db.track_metadata(tracks["Song 1"]) or {})["song_starts"]
    assert sorted(starts.values()) == [-100.0]  # the needle drop's start, now stored


async def test_the_end_check_tries_again_when_audd_misses(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Olivia Dean (2026-11-24): the one end check got no match from AudD."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 200, 3: 200})
    await h.play(2, 30)
    await h.quiet(GAP)
    calls = len(h.audd_calls)
    h.audd_script = [PLAYING, PLAYING, None]  # the hit, the title check, a missed end check
    await h.play(1, 100, start=100)
    await h.play(3, 90)
    assert len(messages(caplog, "Asking AudD whether Artist 1 - Song 1 has ended")) == 2
    assert messages(caplog, "AudD names Artist 3 - Song 3 from 100s")
    assert h.published[-1]["title"] == "Song 3"
    assert len(h.audd_calls) == calls + 4


async def test_a_known_next_song_at_audds_implied_end_confirms_the_needle_drop_locally(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """George Michael Live In Paris (2026-12-06): the end check missed, the next title came late."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 200, 3: 200})
    await h.play(3, 90)  # the next song is known locally, with its start
    await h.quiet(GAP)
    await h.settle()
    calls = len(h.audd_calls)
    h.audd_script = [PLAYING, PLAYING, None, None, None]  # the hit, the title check, misses
    await h.play(1, 100, start=100)  # the needle drop: the last 100 s of song 1
    await h.play(3, 60)  # the next song follows without a gap
    await h.settle()
    assert messages(caplog, "If it was a needle drop, Artist 1 - Song 1 ends at 100s")
    assert messages(caplog, "Recognized Artist 3 - Song 3 locally from 100s")
    assert messages(caplog, "Asking AudD whether") == []  # no request needed
    assert len(h.audd_calls) == calls + 2  # the hit and the title check
    assert messages(caplog, "Track boundary (no gap): Artist 1 - Song 1")
    assert h.published[-1]["title"] == "Song 3"
    starts = (h.db.track_metadata(2) or {}).get("song_starts", {})
    assert sorted(starts.values()) == [-100.0]  # the needle drop's start, now stored


async def test_a_known_song_elsewhere_does_not_end_the_needle_drop(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Another known song whose start is far from AudD's implied end proves nothing."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 200, 3: 200})
    await h.play(3, 90)
    await h.quiet(GAP)
    await h.settle()
    h.audd_script = [PLAYING, PLAYING, None, None, None]
    await h.play(1, 100, start=100)
    await h.play(3, 60, start=30)  # song 3 from 30 s in: its start would be 70 s, not 100 s
    await h.settle()
    assert messages(caplog, "Local end check: Artist 3 - Song 3 plays here, but from 70s")
    assert messages(caplog, "locally from") == []


async def test_a_gap_at_audds_implied_end_confirms_the_needle_drop(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Tom Odell (2026-11-24): AudD's end 97 s, the gap at 93 s. Store the start, observe the length."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 200})
    await h.play(2, 30)
    await h.quiet(GAP)
    calls = len(h.audd_calls)
    await h.play(1, 100, start=100)  # the needle drop: the last 100 s of song 1, then a gap
    await h.quiet(GAP)
    await h.settle()
    assert messages(caplog, "The gap at 100s fits the end AudD's timecode implied (100s)")
    assert messages(caplog, "Asking AudD whether") == []  # no request needed
    assert len(h.audd_calls) == calls + 2  # the hit and the title check
    starts = (h.db.track_metadata(2) or {}).get("song_starts", {})
    assert sorted(starts.values()) == [-100.0]


async def test_another_edits_timecode_is_kept_distrusted_after_the_end_check(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """In The Air Tonight: at AudD's implied end the same song still plays."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(2, 30)
    await h.quiet(GAP)
    wrong = {**metadata_for(1), "audd_timecode": "02:04", "duration_seconds": 200}
    h.audd_script = [wrong]  # AudD's first answer puts the song start 100 s before the passage
    await h.play(1, 160)
    assert messages(caplog, "If it was a needle drop, Artist 1 - Song 1 ends at 100s")
    assert messages(caplog, "AudD still names Artist 1 - Song 1")
    assert messages(caplog, "Track boundary (no gap)") == []
    assert h.published[-1]["title"] == "Song 1"
    assert "song_starts" not in (h.db.track_metadata(1) or {})


async def test_the_next_song_counts_twice_under_two_of_its_names(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Live In Paris 2026-12-23: Shazam alternated two names of the next song; the check ended never."""
    caplog.set_level(logging.INFO)
    h = make_harness()
    wrong = {**metadata_for(1), "audd_timecode": "07:00", "duration_seconds": 60}  # past its length
    first = {**metadata_for(2), "title": "Song 2 (Live)", "audd_timecode": "00:50"}
    second = {**metadata_for(2), "title": "Song 2 (Live in Paris, 1988)", "audd_timecode": "01:20"}
    h.audd_script = [wrong, first, second]
    await h.play(2, 120)
    assert messages(caplog, "already playing longer than its known duration")
    assert messages(caplog, "names Artist 2 - Song 2 (Live) once")
    assert messages(caplog, "Artist 1 - Song 1 ended there")
    assert h.published[-1]["title"].startswith("Song 2")


async def test_two_agreeing_timecodes_of_another_edit_are_shown_until_the_end_check(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """EXPERIMENT (candidate 3): In The Air Tonight, the title check repeats the other edit's start."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(2, 30)
    await h.quiet(GAP)
    wrong = {**metadata_for(1), "audd_timecode": "02:04", "duration_seconds": 200}
    again = {**wrong, "audd_timecode": "02:34"}  # the title check, 30 s later: the same start
    h.audd_script = [wrong, again]
    await h.play(1, 160)
    assert messages(caplog, "Two answers put the start of Artist 1 - Song 1 100s before")
    assert messages(caplog, "AudD still names Artist 1 - Song 1")
    assert messages(caplog, "Expected end of Artist 1 - Song 1 at 200s (song started at 0s")
    assert messages(caplog, "Track boundary (no gap)") == []
    assert h.published[-1]["title"] == "Song 1"
    assert "song_starts" not in (h.db.track_metadata(1) or {})


async def test_a_plausible_timecode_needs_no_title_check(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(2, 30)
    await h.quiet(GAP)
    calls = len(h.audd_calls)
    await h.play(1, 90)
    assert messages(caplog, "Checking the title") == []
    assert len(h.audd_calls) == calls + 1


async def test_a_gap_inside_a_song_keeps_audds_position(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Hard Day, offline 2026-11-20): a quiet moment split the song after 25 s."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(1, 30)  # identified by AudD at 24 s: the song started with the passage
    await h.quiet(QUIET_MOMENT)
    await h.play(1, 80, start=30 + QUIET_MOMENT)  # the same song goes on after the quiet moment
    assert messages(caplog, "probably another edit's timecode") == []
    assert messages(caplog, "continues the play before the gap")
    assert messages(caplog, "Expected end of Artist 1 - Song 1 at 268s (song started at -32s")


async def test_a_quiet_moment_inside_a_song_continues_its_position(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Hard Day live, 2026-11-21): a loop put the continued song at 3:43, not 0:25."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300}, sparse_every=3)
    await h.play(1, 60, start=100)  # learned with an exact start (AudD timecode)
    await h.quiet(LIFT)
    await h.play(2, 40)
    await h.quiet(LIFT)
    await h.play(1, 30)  # a new play from the start: exact, stored
    await h.quiet(
        QUIET_MOMENT
    )  # a quiet moment (the music resumes right after the gap is confirmed)
    await h.play(1, 80, start=30 + QUIET_MOMENT)
    found = messages(caplog, "continues the play before the gap") + messages(
        caplog, "confirmed as the continuation"
    )
    assert found
    assert messages(caplog, "Expected end of Artist 1 - Song 1 at 268s (song started at -32s")


async def test_a_quiet_moment_inside_a_song_is_not_its_length(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Hard Day, 2026-11-21): the quiet moment at 0:25 noted lengths of 19-23 s."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(1, 30)
    await h.quiet(QUIET_MOMENT)  # the music resumes right after the gap is confirmed
    await h.play(1, 60, start=30 + QUIET_MOMENT)
    assert messages(
        caplog, "was not the end of Artist 1 - Song 1 (the same song came back after 30s of it)"
    )
    assert messages(caplog, "Track 1: observed length") == []


async def test_a_stream_that_starts_mid_song_keeps_audds_position(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Without a gap before it (the stream started mid-song) AudD's timecode is trusted."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(1, 60, start=100)
    assert messages(caplog, "probably another edit's timecode") == []
    assert messages(caplog, "Expected end of Artist 1 - Song 1 at 200s (song started at -100s")


async def test_a_measured_length_is_not_scaled_by_the_speed_correction(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Sussudio 260 vs 255 s, 2026-11-20): lengths depended on the AudD setting."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 80, 2: 600}, audd_speed_percent=-2.0)
    for _ in range(2):
        await h.play(1, 60)
        await h.quiet(SIDE_END, level=3)
    assert messages(caplog, "Track 1: observed length 60s adopted")
    metadata = h.db.track_metadata(1) or {}
    assert metadata["duration_seconds"] == pytest.approx(60, abs=1)  # as measured, not 61.2
    calls = len(h.audd_calls)
    await h.play(1, 30)
    assert len(h.audd_calls) == calls  # local
    # the measured 60 s is turntable time already: the end is not scaled by 0.98 again
    import re  # noqa: PLC0415

    last = messages(caplog, "Expected end of Artist 1 - Song 1")[-1]
    found = re.search(r"at (-?\d+)s \(song started at (-?\d+)s, duration 60s\)", last)
    assert found is not None, last
    assert int(found.group(1)) - int(found.group(2)) == pytest.approx(60, abs=1)


async def test_a_strong_far_position_after_a_gap_is_trusted(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A needle dropped mid-track: a strong local match keeps its position."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(1, 60, start=100)
    await h.quiet(GAP)
    await h.play(1, 30, start=100)
    assert not messages(caplog, "uncertain")
    assert (
        len(messages(caplog, "Expected end of Artist 1 - Song 1 at 200s (song started at -100s"))
        == 2
    )


async def play_with_holes(h: Any, song: int, seconds: int, holes: set[int], start: int = 0) -> None:
    """Play a song where the stream lost the given song seconds (digital zeros instead)."""
    for second in range(start, start + seconds):
        h.engine.feed(silence(0) if second in holes else music(song, second))
        await h.settle()


async def test_a_few_stream_holes_do_not_delay_audd(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """In real samples AudD hit as often with 1-4 holes as without (2026-11-23)."""
    caplog.set_level(logging.INFO)
    h = make_harness()
    await play_with_holes(h, 1, 30, holes={14, 18})
    assert messages(caplog, "stream hole") == []
    assert h.published[-1]["title"] == "Song 1"
    assert len(h.audd_calls) == 1


async def test_audd_waits_for_a_window_without_stream_holes(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (side D, 2026-11-22): holes every ~6 s made AudD miss audio it knows."""
    caplog.set_level(logging.INFO)
    h = make_harness()
    # 5 holes in the first AudD sample (12-24 s), 2 in the next one (18-30 s)
    await play_with_holes(h, 1, 40, holes={13, 15, 17, 19, 21})
    assert messages(caplog, "waiting for a clean window (1/1")
    assert len(h.audd_calls) == 1
    assert h.audd_calls[0].count(0) == 2  # the sample AudD got was the cleaner one
    assert h.engine.passage is not None
    assert h.engine.passage.audd_attempts == 1  # a skipped sample is not an attempt
    assert h.published[-1]["title"] == "Song 1"


async def test_audd_sends_a_sample_with_holes_when_no_window_is_clean(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness()
    await play_with_holes(h, 1, 40, holes=set(range(2, 40, 2)))
    assert len(messages(caplog, "waiting for a clean window")) == rules.AUDD_MAX_HOLE_SKIPS
    assert messages(caplog, "no cleaner window, sending it anyway")
    assert len(h.audd_calls) == 1
    assert h.published[-1]["title"] == "Song 1"


async def test_a_title_check_keeps_its_chance_while_the_stream_has_holes(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 210})
    await h.play(2, 30)
    await h.quiet(GAP)
    wrong = {**metadata_for(5), "audd_timecode": "06:16", "duration_seconds": 466}
    h.audd_script = [wrong]
    calls = len(h.audd_calls)
    await play_with_holes(h, 1, 100, holes={43, 45, 47, 49, 51})  # check due at 54 s
    assert messages(caplog, "waiting for a clean window")
    assert messages(caplog, "AudD names it Artist 1 - Song 1 with a plausible position")
    assert len(h.audd_calls) == calls + 2
    assert h.published[-1]["title"] == "Song 1"


async def test_the_tail_after_a_soft_boundary_gives_the_records_length(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Magic, 2026-11-22/23): AudD's length 258 s, the record ~278 s, cut early."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 30})  # AudD's edit is 30 s; this record plays 45 s
    for _ in range(2):
        await h.play(1, 45)  # soft boundary at 35 s, the last 10 s an unidentified passage
        await h.quiet(SIDE_END)
    assert len(messages(caplog, "was the last 10s of track 1 after the soft boundary")) == 2
    assert messages(caplog, "Track 1: observed length 45s adopted")
    caplog.clear()
    await h.play(1, 45)
    assert messages(caplog, "Track boundary (no gap)") == []  # no early cut any more


async def test_a_short_new_track_after_a_soft_boundary_is_not_a_tail(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 30}, audd_known={1})  # AudD can't name song 2
    await h.play(1, 35)  # the soft boundary comes at 35 s
    await h.play(2, 40)  # then another, longer track without a gap: unidentified
    await h.quiet(LIFT)
    assert messages(caplog, "after the soft boundary") == []


@pytest.mark.parametrize(("single", "at"), [(10, 12), (1000, 18)])
async def test_a_big_cluster_needs_only_one_lookup(
    make_harness: Any, caplog: pytest.LogCaptureFixture, monkeypatch: Any, single: int, at: int
) -> None:
    """Regression (Ink, 2026-11-22): 58 time-consistent votes waited a lookup for a low ratio."""
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(rules, "STRONG_VOTES", 1000)  # the single-window rule never fires here
    monkeypatch.setattr(rules, "COHERENT_SINGLE_LOOKUP_VOTES", single)
    h = make_harness()
    await h.play(1, 60)
    await h.quiet(GAP)
    h.engine.close()
    replay = make_harness(has_token=False)
    await replay.play(1, 30)  # each 12 s window shares 12 votes with the first play
    assert messages(caplog, f"Identified Artist 1 - Song 1 via local after {at}s")


async def test_learned_windows_record_their_stream_holes(make_harness: Any, db_path: Any) -> None:
    import sqlite3  # noqa: PLC0415
    from contextlib import closing  # noqa: PLC0415

    h = make_harness()
    await play_with_holes(h, 1, 50, holes={40})
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT passage_offset_seconds, stream_holes FROM reference_windows ORDER BY 1"
        ).fetchall()
    holes = dict(rows)
    assert holes[0.0] == 0  # an early (lookup) window, stored after the AudD hit
    assert holes[max(holes)] == 1  # the newest learned window holds the lost second


# ---------------------------------------------------------------- not re-learning known parts


async def _three_plays(h: Any) -> list[str]:
    """Play song 1 three times with gaps; return the passage ids."""
    passages = []
    for _ in range(3):
        await h.play(1, 60)
        passages.append(current_passage_id(h))
        await h.quiet(GAP)
    return passages


async def test_a_third_local_play_does_not_relearn_what_two_plays_cover(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Two plays with a stored song start cover the song: the third only looks it up."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 120})  # AudD's timecode gives the first play its song start
    first, second, third = await _three_plays(h)
    assert messages(caplog, "Identified Artist 1 - Song 1 via local")
    plays = [p for _, p in h.references()]
    assert plays.count(first) > 0
    assert plays.count(second) > 0  # one earlier play is not enough: learned
    assert plays.count(third) == 0
    assert messages(caplog, f"Passage {third[:8]}: not learning the parts of Artist 1 - Song 1")
    assert len(h.audd_calls) == 1


async def test_plays_without_a_stored_song_start_keep_learning(make_harness: Any) -> None:
    """Without a known position the parts cannot be compared: learn as before."""
    h = make_harness()  # no durations: no AudD timecode, so no stored song start
    _, _, third = await _three_plays(h)
    assert [p for _, p in h.references()].count(third) > 0


async def test_learning_known_parts_can_be_switched_back_on(
    make_harness: Any, monkeypatch: Any
) -> None:
    monkeypatch.setattr(rules, "SKIP_LEARNED_PARTS", False)
    h = make_harness(durations={1: 120})
    _, _, third = await _three_plays(h)
    assert [p for _, p in h.references()].count(third) > 0


# ---------------------------------------------------------------- faster than 12 s (0.11)


def _early_lookups(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rules, "EARLY_LOOKUP_FIRST_SECONDS", 4.0)
    monkeypatch.setattr(rules, "EARLY_LOOKUP_INTERVAL_SECONDS", 4.0)


async def test_early_lookups_recognize_a_known_track_before_12_seconds(
    make_harness: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    _early_lookups(monkeypatch)
    h = make_harness(durations=LONG)
    await h.play(1, 60)
    await h.quiet(GAP)
    windows_before = len(h.windows)
    await h.play(1, 10)
    assert [m["title"] for m in h.published] == ["Song 1", "Song 1"]
    assert len(h.audd_calls) == 1  # the first play only
    # looked up on all its audio so far: 4 s (3 votes: pending), then 8 s (strong)
    assert [len(w) for w in h.windows[windows_before:]] == [4, 8]
    hits = local_hits(caplog)
    assert len(hits) == 1
    assert "at=8s" in hits[0]


async def test_early_lookups_store_no_short_windows_and_wait_for_audd(
    make_harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3  # noqa: PLC0415

    _early_lookups(monkeypatch)
    h = make_harness(durations=LONG)
    await h.play(1, 30)
    await h.quiet(GAP)
    await h.play(2, 11)
    # early lookups of the unknown song 2 neither ask AudD nor withdraw the shown track
    assert len(h.audd_calls) == 1
    assert h.cleared == 0
    await h.play(2, 1, start=11)  # the first full window: no hit -> placeholder as before
    assert h.cleared == 1
    await h.play(2, 20, start=12)
    assert len(h.audd_calls) == 2  # still first asked at 24 s
    assert h.audd_calls[1] == [2000 + s for s in range(12, 24)]
    with sqlite3.connect(h.db.path) as conn:
        counts = {int(n) for (n,) in conn.execute("SELECT landmark_count FROM reference_windows")}
    assert counts == {12}  # only full 12 s windows became references


def test_early_lookups_are_on_by_default() -> None:
    import ast  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    # read the shipped values from the source: the harness switches them off for the other tests
    tree = ast.parse(Path(rules.__file__).read_text(encoding="utf-8"))
    shipped = {
        target.id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
        and target.id.startswith(("EARLY_LOOKUP_", "POSITION_CHECK_DELAY"))
    }
    assert shipped == {
        "EARLY_LOOKUP_FIRST_SECONDS": 4.0,
        "EARLY_LOOKUP_INTERVAL_SECONDS": 4.0,
        "POSITION_CHECK_DELAY_SECONDS": 24.0,
    }


async def test_early_lookups_can_be_switched_off(
    make_harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rules, "EARLY_LOOKUP_FIRST_SECONDS", float(rules.SAMPLE_SECONDS))
    h = make_harness()
    await h.play(1, 11)
    assert h.windows == []


def test_a_strong_window_needs_votes_from_several_moments(monkeypatch: pytest.MonkeyPatch) -> None:
    """7 votes from one 46 ms moment were one accidental resemblance (2026-11-27, Jim Croce)."""
    monkeypatch.setattr(rules, "STRONG_MIN_MOMENTS", 2)
    one_moment = QueryMatch(1, 1, "p" * 32, 7, 0, 7, 1.0, moments=1)
    assert MatchConfirmer().consider(one_moment) is Decision.PENDING  # still a candidate
    spread = QueryMatch(1, 1, "p" * 32, 7, 0, 7, 1.0, moments=4)
    assert MatchConfirmer().consider(spread) is Decision.ACCEPT_STRONG
    unknown = QueryMatch(1, 1, "p" * 32, 7, 0, 7, 1.0)  # not counted: judged by votes alone
    assert MatchConfirmer().consider(unknown) is Decision.ACCEPT_STRONG


# ---------------------------------------------------------------- position of a local hit (0.11)


async def test_a_needle_drop_into_a_known_track_without_a_stored_start_asks_audd_its_position(
    make_harness: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Live 2026-11-28: Father Figure after a needle drop, its end expected minutes late."""
    from vinyl_recognizer.database import SONG_STARTS  # noqa: PLC0415

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(rules, "POSITION_CHECK_DELAY_SECONDS", 24.0)
    first = make_harness(durations=LONG)
    await first.play(1, 200)  # learned from the start via AudD
    first.engine.close()
    track_id = first.db.find_best_match({"s1t50": [0]})
    assert track_id is not None
    # an old play: no stored song start (as plays learned before 0.9, or always locally)
    first.db._update_metadata(track_id[0].track_id, lambda m: m.update({SONG_STARTS: {}}))

    second = make_harness(durations=LONG, sparse_every=2)
    await second.quiet(GAP)
    await second.play(1, 60, start=100)  # needle dropped 100 s into the song
    passage = second.engine.passage
    assert passage is not None
    assert passage.identified_locally
    assert len(second.audd_calls) == 1  # the one position request
    assert passage.song_start_exact
    assert passage.song_start_at == pytest.approx(-100, abs=2)
    assert any("AudD and the local evidence agree" in r.getMessage() for r in caplog.records)


async def test_the_position_is_asked_once_then_stored_for_later_plays(
    make_harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vinyl_recognizer.database import SONG_STARTS  # noqa: PLC0415

    monkeypatch.setattr(rules, "POSITION_CHECK_DELAY_SECONDS", 24.0)
    first = make_harness(durations=LONG)
    await first.play(1, 200)
    first.engine.close()
    match = first.db.find_best_match({"s1t50": [0]})
    assert match is not None
    first.db._update_metadata(match[0].track_id, lambda m: m.update({SONG_STARTS: {}}))

    second = make_harness(durations=LONG)
    await second.quiet(GAP)
    await second.play(1, 90)  # from the start, but no play has a stored start yet
    assert len(second.audd_calls) == 1  # asked once for the position
    passage = second.engine.passage
    assert passage is not None
    assert passage.song_start_exact
    second.engine.close()

    third = make_harness(durations=LONG)
    await third.quiet(GAP)
    await third.play(1, 90)
    assert third.audd_calls == []  # positioned by the stored start now


async def test_an_untrusted_position_answer_is_not_asked_again(make_harness: Any) -> None:
    """Live 2026-11-28 on the beta: Just The Way You Are asked AudD twice on every play."""
    from vinyl_recognizer.database import SONG_STARTS  # noqa: PLC0415

    first = make_harness(durations=LONG)
    await first.play(1, 200)
    first.engine.close()
    match = first.db.find_best_match({"s1t50": [0]})
    assert match is not None
    first.db._update_metadata(match[0].track_id, lambda m: m.update({SONG_STARTS: {}}))

    # AudD answers with another edit's timecode: 2:00 into the song 30 s into this play
    other_edit = {**metadata_for(1), "audd_timecode": "02:00", "duration_seconds": 900.0}
    second = make_harness(durations=LONG, audd_script=[other_edit])
    await second.quiet(GAP)
    await second.play(1, 120)
    assert len(second.audd_calls) == 1  # the position request only: no title check after it
    passage = second.engine.passage
    assert passage is not None
    assert not passage.song_start_exact
    assert passage.track_end_at is not None
    assert passage.track_end_at < 700  # the stored length, not the other edit's 900 s
    second.engine.close()

    third = make_harness(durations=LONG)
    await third.quiet(GAP)
    await third.play(1, 120)
    assert third.audd_calls == []  # asked once per track


async def test_a_longer_quiet_moment_inside_a_song_is_not_its_length(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Foreigner Suite, 2026-12-05): the music came back ~2 s after the gap closed."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(1, 30)
    await h.quiet(QUIET_MOMENT + 3)  # a longer quiet moment
    await h.play(1, 60, start=30 + QUIET_MOMENT + 3)
    assert messages(caplog, "was not the end of Artist 1 - Song 1")
    assert messages(caplog, "Track 1: observed length") == []


async def test_a_needle_put_back_earlier_in_the_same_song_is_not_its_length(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """The user's case (2026-12-05): two minutes, lift the needle, put it back near the start."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(1, 120)
    await h.quiet(LIFT)
    await h.play(1, 60, start=5)  # the same song again, from 0:05
    assert messages(
        caplog, "was not the end of Artist 1 - Song 1 (the same song came back after 120s"
    )
    assert messages(caplog, "Track 1: observed length") == []


async def test_a_full_play_replayed_at_once_still_gives_its_length(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A song played to its end and started again right away: that end was real."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 60})
    await h.play(1, 60)
    await h.quiet(LIFT)
    await h.play(1, 30)
    assert messages(caplog, "Track 1: observed length 60s noted")


async def test_a_long_silence_settles_the_length(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """No music after the gap (a side ends): the length counts after the silence limit."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(1, 60)
    await h.quiet(LIFT)
    assert messages(caplog, "Track 1: observed length") == []  # not yet: the song may come back
    await h.quiet(SIDE_END - LIFT)
    assert messages(caplog, "Track 1: observed length 60s noted")


async def test_a_needle_moved_back_without_a_gap_is_not_a_length(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Regression (When I Fall In Love, 2026-12-05): a quick needle move left no gap.

    Since 2026-12-18 the same song right after a soft boundary counts as the play going on (far
    more common: a service's length of another edit; Boney M.'s repeating chorus looked like a
    move back). A needle moved back without any gap is then one long play; no length is
    observed here, as no gap ended it.
    """
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 150})
    await h.play(1, 50)
    await h.play(1, 130)  # put back at the start at once: no gap, the soft boundary comes mid-song
    assert messages(caplog, "Track boundary (no gap)")
    assert messages(caplog, "(no gap between them): one history entry")
    assert messages(caplog, "Track 1: observed length") == []


async def test_an_audd_position_past_the_stored_length_replaces_it(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Barry White Sheet Music A1, 2026-12-05): a 294 s edit of a 7 min LP track."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 60})  # the first hit names a 60 s edit
    await h.play(1, 60)
    h.durations[1] = 120  # the hit after the false soft boundary names the LP version
    await h.play(1, 55, start=60)
    assert messages(caplog, "Track boundary (no gap)")
    assert messages(caplog, "past its stored length (60s): stored AudD's 120s instead")
    await h.quiet(SIDE_END)
    caplog.clear()
    h.durations[1] = 60  # the short edit again: not stored again
    await h.play(1, 115)
    assert messages(caplog, "Track boundary (no gap)") == []


async def test_a_local_play_running_past_the_stored_length_drops_it(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 120})
    await h.play(1, 115)  # learned whole, with its song start
    await h.quiet(SIDE_END)
    track_id = 1  # the first track of an empty database

    def short(metadata: dict[str, Any]) -> None:
        metadata["duration_seconds"] = 60  # as if AudD had named a 60 s edit

    h.db._update_metadata(track_id, short)
    await h.play(1, 115)  # local: soft boundary at 65 s, then the same play goes on
    assert messages(caplog, "Track boundary (no gap)")
    assert messages(caplog, "played on past its stored length")
    # one history entry for the play that went on (Boney M., 2026-12-17)
    assert messages(caplog, "(no gap between them): one history entry")
    metadata = h.db.track_metadata(track_id)
    assert "duration_seconds" not in metadata
    assert metadata["short_durations"] == [60]
    await h.quiet(SIDE_END)
    caplog.clear()
    await h.play(1, 115)
    assert messages(caplog, "Track boundary (no gap)") == []


async def test_a_song_past_its_length_at_another_position_is_still_one_play(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Boney M. live, 2026-12-17): a repeating chorus put it 34 s off; one entry."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 60})  # the service's length is too short
    await h.play(1, 30, start=100)  # learned: the end of the song, positions 100-130
    await h.quiet(SIDE_END)
    h.plays.clear()
    await h.play(1, 64)  # from the start: identified, soft boundary at 60 s
    await h.play(1, 20, start=100)  # no gap; matches the learned positions 100-120
    await h.quiet(SIDE_END)
    assert messages(caplog, "Track boundary (no gap)")
    # measured from the play's own start (84 s), not from this part's position (120 s)
    assert messages(caplog, "Track 1: observed length 84s")
    records = [p for p in h.plays if isinstance(p, PlayRecord)]
    assert len(records) == 1  # one history entry
    parts = [p for p in h.plays if isinstance(p, PlayUpdate) and "parts" in p.changes]
    assert {p.passage_id for p in parts} == {records[0].passage_id}


async def test_a_live_medley_past_its_length_still_splits_at_the_next_song(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Bee Gees live, 2026-11-25): How Deep Is Your Love into the next song."""
    caplog.set_level(logging.INFO)
    # the service's length is the studio edit's; the earlier play got no timecode, so its
    # positions are its own (a live play from another evening, positioned differently)
    h = make_harness(durations={1: 60}, audd_script=[metadata_for(1)])
    await h.play(1, 40, start=50)  # an earlier play learned the live ending, positions 50-90
    await h.quiet(SIDE_END)
    h.plays.clear()
    await h.play(1, 64)  # from the start: identified, soft boundary at 60 s
    await h.play(1, 26, start=64)  # no gap: the live song goes on to 90 s...
    await h.play(2, 80)  # ...and into the next song, still without a gap
    await h.quiet(SIDE_END)
    assert messages(caplog, "is part of the same play")
    # the joined part's own position predicted an end, and the next song got its own entry
    records = [p for p in h.plays if isinstance(p, PlayRecord)]
    assert [r.title for r in records] == ["Song 1", "Song 2"]


async def test_a_shazam_hit_gives_an_exact_start_and_names_the_service(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    shazam = {
        "artist": "Artist 1",
        "title": "Song 1",
        "timecode_seconds": 24.0,  # Shazam's offset 12.0 (the sample's start) + 12 s
        "duration_seconds": 60.0,
        "service": "Shazam",
    }
    h = make_harness(audd_script=[shazam])
    h.engine.service.service_name = "Shazam"
    await h.play(1, 30)
    passage = h.engine.passage
    assert passage.identified
    assert passage.song_start_exact
    assert passage.song_start_at == pytest.approx(0.0)
    assert passage.track_end_at == pytest.approx(60.0)
    assert messages(caplog, "Shazam attempt 1/")
    assert messages(caplog, "Shazam HIT: Artist 1 - Song 1")
    assert not [r.getMessage() for r in caplog.records if "AudD" in r.getMessage()]


async def test_a_quiet_moment_inside_a_song_is_one_play(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """User, 2026-12-17 (Sense in three entries): a part after a quiet moment joins the play."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(1, 30)
    await h.quiet(QUIET_MOMENT)
    h.now += 40.0  # wall clock: the second part starts 40 s after the first
    await h.play(1, 80, start=30 + QUIET_MOMENT)
    await h.quiet(GAP)
    records = [p for p in h.plays if isinstance(p, PlayRecord)]
    updates = [p for p in h.plays if isinstance(p, PlayUpdate) and "parts" in p.changes]
    assert len(records) == 1  # one history entry
    (update,) = updates
    assert update.passage_id == records[0].passage_id
    assert update.changes["seconds"] == pytest.approx(40.0 + 80, abs=2)
    assert messages(caplog, "is part of the same play as passage")


async def test_a_known_song_after_a_longer_quiet_moment_is_one_play(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Sense live, 2026-12-17): a local hit after a 13 s quiet moment joins the play."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(1, 100)  # learned
    await h.quiet(GAP)
    await h.play(1, 60)  # played again: recognized locally
    await h.quiet(13)  # a long quiet moment: longer than a quick resume
    await h.play(1, 60, start=73)
    await h.quiet(GAP)
    assert messages(caplog, "continues the play before the gap")
    records = [p for p in h.plays if isinstance(p, PlayRecord)]
    assert len(records) == 2  # the first play, and the second play once
    parts = [p for p in h.plays if isinstance(p, PlayUpdate) and "parts" in p.changes]
    assert {p.passage_id for p in parts} == {records[1].passage_id}


async def test_a_quiet_intro_and_a_quiet_moment_are_one_play(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """
    A quiet intro and a quiet moment in one song make one play (Sense, 2026-12-17).

    The passage opened 20 s into the song, so the first timecode was distrusted; the part after
    a quiet moment agrees with it: one play, and the song start the first timecode gave is used.
    """
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(2, 40)
    await h.quiet(GAP)
    await h.play(1, 50, start=20)  # the first 20 s were too quiet to open the passage
    assert messages(caplog, "probably another edit's timecode")
    await h.quiet(QUIET_MOMENT)
    await h.play(1, 60, start=70 + QUIET_MOMENT)
    await h.quiet(QUIET_MOMENT)  # live there was a second quiet moment: three parts
    await h.play(1, 40, start=130 + 2 * QUIET_MOMENT)
    await h.quiet(GAP)
    assert messages(caplog, "as the timecode before the gap said")
    records = [p for p in h.plays if isinstance(p, PlayRecord)]
    assert len(records) == 2  # the song before, and Sense once
    parts = [p for p in h.plays if isinstance(p, PlayUpdate) and "parts" in p.changes]
    assert len(parts) == 2
    assert {p.passage_id for p in parts} == {records[1].passage_id}


async def test_a_local_hit_after_a_quiet_intro_and_a_quiet_moment_is_one_play(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Sense live, 2026-12-18): the part after the quiet moment was recognized locally."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(1, 70, start=60)  # learned earlier: the middle of the song, exact start
    await h.quiet(SIDE_END)
    await h.play(2, 40)
    await h.quiet(GAP)
    h.plays.clear()
    await h.play(1, 30, start=20)  # a quiet intro: the passage opened 20 s into the song
    assert messages(caplog, "probably another edit's timecode")
    await h.quiet(QUIET_MOMENT)
    await h.play(1, 50, start=50 + QUIET_MOMENT)  # recognized locally from the learned middle
    await h.quiet(GAP)
    assert messages(caplog, "continues the play before the gap")
    records = [p for p in h.plays if isinstance(p, PlayRecord) and p.track_id == 1]
    assert len(records) == 1  # one history entry


async def test_a_local_part_in_a_quiet_intro_then_a_quiet_moment_is_one_play(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Sense live, 2026-12-18 08:33): both parts were local hits; the first inexact."""
    caplog.set_level(logging.INFO)
    # the second answer has no timecode: that play of the intro part is learned without a start
    h = make_harness(durations={1: 300}, audd_script=[PLAYING, PLAYING, metadata_for(1)])
    await h.play(1, 70, start=60)  # learned earlier: the middle of the song, exact start
    await h.quiet(SIDE_END)
    await h.play(2, 40)
    await h.quiet(GAP)
    await h.play(1, 30, start=20)  # learned earlier: the part after the quiet intro, no start
    await h.quiet(SIDE_END)
    await h.play(2, 40)
    await h.quiet(GAP)
    h.plays.clear()
    await h.play(1, 30, start=20)  # local, assumed to start with the passage (not exact)
    await h.quiet(QUIET_MOMENT)
    await h.play(1, 50, start=50 + QUIET_MOMENT)  # local from the positioned middle
    await h.quiet(GAP)
    assert messages(caplog, "the play before the gap began in its quiet intro")
    records = [p for p in h.plays if isinstance(p, PlayRecord) and p.track_id == 1]
    assert len(records) == 1  # one history entry


async def test_a_quiet_intro_song_with_two_quiet_moments_is_one_play(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Sense live, 2026-12-18 18:17): part 2 joined part 1 on its assumed start."""
    caplog.set_level(logging.INFO)
    # the third answer has no timecode: that play of the first minute is learned without a start
    h = make_harness(durations={1: 300}, audd_script=[PLAYING, PLAYING, metadata_for(1)])
    await h.play(1, 70, start=100)  # learned earlier: the middle of the song, exact start
    await h.quiet(SIDE_END)
    await h.play(2, 40)
    await h.quiet(GAP)
    await h.play(1, 70, start=20)  # learned earlier: the first minute after the intro, no start
    await h.quiet(SIDE_END)
    await h.play(2, 40)
    await h.quiet(GAP)
    h.plays.clear()
    await h.play(1, 30, start=20)  # local, assumed to start with the passage
    await h.quiet(QUIET_MOMENT)
    await h.play(1, 30, start=50 + QUIET_MOMENT)  # local, agrees with that assumed start
    await h.quiet(LONG_QUIET_MOMENT)
    # local from the positioned middle: the song started 20 s before the first part
    await h.play(1, 50, start=80 + QUIET_MOMENT + LONG_QUIET_MOMENT)
    await h.quiet(GAP)
    assert messages(caplog, "the play before the gap began in its quiet intro")
    records = [p for p in h.plays if isinstance(p, PlayRecord) and p.track_id == 1]
    assert len(records) == 1  # one history entry


async def test_a_service_part_placed_in_a_quiet_intro_song_joins_the_play(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Sense live, 2026-12-20 08:30): Shazam placed part 3; its timecode was doubted."""
    caplog.set_level(logging.INFO)
    # the first answer has no timecode: the play of the first minute is learned without a start;
    # the position check on today's first part finds nothing (live it had been asked before)
    h = make_harness(durations={1: 300}, audd_script=[metadata_for(1), PLAYING, None])
    await h.play(1, 70, start=20)
    await h.quiet(SIDE_END)
    await h.play(2, 40)
    await h.quiet(GAP)
    h.plays.clear()
    await h.play(1, 30, start=20)  # local, assumed to start with the passage
    await h.quiet(QUIET_MOMENT)
    await h.play(1, 30, start=50 + QUIET_MOMENT)  # local, agrees with that assumed start
    await h.quiet(LONG_QUIET_MOMENT)
    # never learned: the service names it, its timecode 20 s before the first part
    await h.play(1, 50, start=80 + QUIET_MOMENT + LONG_QUIET_MOMENT)
    await h.quiet(GAP)
    assert messages(caplog, "the play before the gap began in its quiet intro")
    assert not messages(caplog, "probably another edit's timecode")
    records = [p for p in h.plays if isinstance(p, PlayRecord) and p.track_id == 1]
    assert len(records) == 1  # one history entry


async def test_the_same_song_from_the_start_again_is_a_new_play(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(1, 60)
    await h.quiet(LIFT)
    await h.play(1, 40)  # the needle put back at the start of the song
    await h.quiet(GAP)
    assert len([p for p in h.plays if isinstance(p, PlayRecord) and p.track_id == 1]) == 2
    assert messages(caplog, "is part of the same play") == []


async def test_a_player_switch_mid_song_continues_the_play(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Lover's Cross, 2026-12-21: a player switch restarts the session mid-song: still one play."""
    caplog.set_level(logging.INFO)
    first = make_harness(durations={1: 300})
    await first.play(1, 30)
    handover = first.engine.close()
    (record,) = [p for p in first.plays if isinstance(p, PlayRecord)]
    second = make_harness(durations={1: 300}, handover=handover, now=first.now + 2.0)
    await second.play(1, 60, start=32)
    await second.quiet(GAP)
    assert messages(caplog, "stream started 2s after the source's previous session")
    assert messages(caplog, "continues the play before the gap")
    assert not [p for p in second.plays if isinstance(p, PlayRecord)]  # no second entry
    parts = [p for p in second.plays if isinstance(p, PlayUpdate) and "parts" in p.changes]
    assert {p.passage_id for p in parts} == {record.passage_id}


async def test_a_session_long_after_the_previous_one_starts_a_side(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Past REJOIN_MAX_SILENCE_SECONDS a new session's stream start opens a side, as before."""
    caplog.set_level(logging.INFO)
    first = make_harness(durations={1: 300})
    await first.play(1, 30)
    handover = first.engine.close()
    second = make_harness(durations={1: 300}, handover=handover, now=first.now + 60.0)
    assert second.engine.passage.opens_side
    assert not second.engine.passage.after_gap
    await second.play(1, 60, start=90)
    await second.quiet(GAP)
    assert len([p for p in second.plays if isinstance(p, PlayRecord)]) == 1  # a new play


async def test_quiet_audio_after_a_quiet_moment_is_not_counted_as_silence(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Coldplay Oceans, 2026-12-11): an ambient tail below the resume level."""
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 300})
    await h.play(1, 30)
    await h.quiet(QUIET_MOMENT)
    await h.quiet(30, level=300)  # quiet music of the same song, below the resume level
    h.now += 30.0 + QUIET_MOMENT + 30.0
    await h.play(1, 80, start=30 + QUIET_MOMENT + 30)
    await h.quiet(GAP)
    records = [p for p in h.plays if isinstance(p, PlayRecord)]
    assert len(records) == 1  # one history entry, though the gap lasted longer than 20 s
    assert messages(caplog, "is part of the same play as passage")


def _learned_for(h: Any, passage_id: str) -> int:
    return sum(1 for _, p in h.references() if p == passage_id)


async def test_a_free_service_name_is_learned_once_a_second_answer_agrees(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 120}, check_predictions=True)
    await h.play(1, 30)
    passage = h.engine.passage
    assert passage.identified
    assert passage.title_doubted
    assert _learned_for(h, passage.id) == 0  # nothing learned before the second answer
    await h.play(1, 60, start=30)
    assert messages(caplog, "once more about Artist 1 - Song 1")
    assert not passage.title_doubted
    assert _learned_for(h, passage.id) > 0


async def test_two_answers_against_a_free_service_name_keep_it_unlearned(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Percy Sledge named Dice twice: the shown name stays, nothing is learned, nothing renamed."""
    caplog.set_level(logging.INFO)
    h = make_harness(
        durations={1: 150},
        check_predictions=True,
        audd_script=[PLAYING, metadata_for(8), metadata_for(8)],
    )
    await h.play(1, 120)
    passage = h.engine.passage
    assert passage.metadata["title"] == "Song 1"
    assert h.published[-1]["title"] == "Song 1"
    assert passage.title_doubted
    assert _learned_for(h, passage.id) == 0
    assert messages(caplog, "again: Artist 1 - Song 1 stays shown but is not learned")


async def test_a_tie_breaker_for_the_first_name_lets_it_be_learned(make_harness: Any) -> None:
    # Sleigh Ride: one sample named a cover, the next one the Ronettes again
    h = make_harness(
        durations={1: 150}, check_predictions=True, audd_script=[PLAYING, metadata_for(8), PLAYING]
    )
    await h.play(1, 120)
    passage = h.engine.passage
    assert not passage.title_doubted
    assert _learned_for(h, passage.id) > 0


async def test_a_paid_service_name_gets_no_second_opinion(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(durations={1: 120})  # AudD: no free prediction checks
    await h.play(1, 40)
    assert not h.engine.passage.title_doubted
    assert not messages(caplog, "once more about")
