"""Record context: the next track on the record follows from the user's Discogs collection."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from tests.conftest import PLAYING, Harness, metadata_for
from vinyl_recognizer.collection import (
    CollectionStore,
    CollectionTrack,
    RecordLookup,
    UnconfirmedPlay,
    similar_title,
)
from vinyl_recognizer.database import FingerprintDatabase
from vinyl_recognizer.engine import rules, same_audio_votes
from vinyl_recognizer.engine import song as song_module
from vinyl_recognizer.engine.evidence import Coherence, evidence_best
from vinyl_recognizer.engine.rules import PREDICTED
from vinyl_recognizer.history import PlayRecord, PlayUpdate

if TYPE_CHECKING:
    from pathlib import Path

GAP = 3
SIDE_END = 33


def _track(index: int, position: str, song: int, seconds: float | None) -> CollectionTrack:
    return CollectionTrack(
        release_id=7,
        release_title="The Record",
        release_artist="Various",
        year=1979,
        cover_url="https://example.invalid/7.jpg",
        track_index=index,
        position=position,
        side=position[0],
        artist=f"Artist {song}",
        title=f"Song {song}",
        duration_seconds=seconds,
    )


# side A: songs 1 (60 s), 2 (40 s), 3 (30 s); side B: song 4
SIDE_A = [_track(0, "A1", 1, 60.0), _track(1, "A2", 2, 40.0), _track(2, "A3", 3, 30.0)]
RECORD = [*SIDE_A, _track(3, "B1", 4, 50.0)]


class FakeRecords:
    """A collection with one record; counts what was shown from it."""

    def __init__(self, tracks: list[CollectionTrack], *, showable: bool = True) -> None:
        """Hold the record's tracks; showable=False: Discogs cannot be reached."""
        self.tracks = tracks
        self.showable = showable
        self.shown: list[str] = []
        self.kept: dict[tuple[int, int], UnconfirmedPlay] = {}
        self.plays: dict[int, int] = {}  # plays per release in the play history

    async def candidates(
        self, artist: str, title: str, length_seconds: float | None = None
    ) -> list[CollectionTrack]:
        """Match on the exact title and artist (the fake names are unique)."""
        del length_seconds  # only for another act's title (CollectionStore.title_only_tracks)
        return [t for t in self.tracks if t.title == title and t.artist == artist]

    async def in_collection(
        self, artist: str, title: str, length_seconds: float | None = None
    ) -> list[CollectionTrack]:
        """Look up as candidates does (the fake has no side effects)."""
        return await FakeRecords.candidates(self, artist, title, length_seconds)

    async def placed(self, artist: str, title: str) -> list[CollectionTrack]:
        """Look up as candidates does (the guessed records are in tracks too)."""
        return await FakeRecords.candidates(self, artist, title)

    async def on_record(self, release_id: int, title: str) -> list[CollectionTrack]:
        """Match one record's tracks on the title only: exact first, else similar (as real)."""
        tracks = [t for t in self.tracks if t.release_id == release_id]
        if exact := [t for t in tracks if t.title == title]:
            return exact
        return [t for t in tracks if similar_title(t.title, title)]

    async def preceding(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the track before on the same side."""
        before = [
            t
            for t in self.tracks
            if t.release_id == track.release_id and t.track_index == track.track_index - 1
        ]
        return before[0] if before and before[0].side == track.side else None

    async def track_at(self, release_id: int, position: str) -> CollectionTrack | None:
        """Return the track at a position."""
        return next(
            (t for t in self.tracks if t.release_id == release_id and t.position == position),
            None,
        )

    async def following(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the next track on the same side."""
        after = [
            t
            for t in self.tracks
            if t.release_id == track.release_id and t.track_index == track.track_index + 1
        ]
        return after[0] if after and after[0].side == track.side else None

    async def for_display(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the track, or None when Discogs is unreachable."""
        self.shown.append(track.title)
        return track if self.showable else None

    async def play_counts(self, tracks: list[CollectionTrack]) -> dict[int, int]:
        """Return the plays per release of these tracks' records."""
        return {t.release_id: self.plays.get(t.release_id, 0) for t in tracks}

    async def unconfirmed(self, track: CollectionTrack) -> UnconfirmedPlay | None:
        """Return the kept unconfirmed play."""
        return self.kept.get((track.release_id, track.track_index))

    async def keep_unconfirmed(self, track: CollectionTrack, play: UnconfirmedPlay | None) -> None:
        """Keep (or forget) an unconfirmed play."""
        if play is None:
            self.kept.pop((track.release_id, track.track_index), None)
        else:
            self.kept[track.release_id, track.track_index] = play


def _titles(h: Any) -> list[tuple[str, bool]]:
    return [(m["title"], bool(m.get(PREDICTED))) for m in h.published]


def _songs_sent_to_audd(h: Any) -> set[int]:
    return {c // 1000 for call in h.audd_calls for c in call if c}


async def test_the_next_track_is_shown_at_once_and_learned_when_the_gap_confirms_it(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 60)
    # AudD's names first, then the record's (album and cover of the user's pressing)
    assert h.published[-1]["album"] == "The Record"
    assert h.published[-1]["artwork"] == "https://example.invalid/7.jpg"
    await h.quiet(GAP)
    await h.play(2, 1)
    assert _titles(h)[-1] == ("Song 2", True)  # at once, flagged internally only
    second = h.engine.passage.id
    await h.play(2, 39, start=1)
    await h.quiet(GAP)
    assert _songs_sent_to_audd(h) == {1}  # song 2 never went to AudD
    stored = [p for _, p in h.references()]
    assert stored.count(second) >= 4  # learned under the predicted name once confirmed
    assert any("RECORD CONTEXT: confirmed A2" in r.getMessage() for r in caplog.records)
    await h.play(3, 1)
    assert _titles(h)[-1] == ("Song 3", True)  # the chain goes on
    h.engine.close()

    # the learned prediction is now recognized locally, under the record's names
    replay = make_harness(audd_known=set(), records=FakeRecords(RECORD))
    await replay.play(2, 20)
    assert ("Song 2", False) in _titles(replay)


async def test_no_prediction_when_the_track_did_not_play_its_length(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(audd_known={1, 2}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 40)  # the needle was lifted 20 s early
    await h.quiet(GAP)
    await h.play(2, 30)
    assert not any(predicted for _, predicted in _titles(h))
    assert 2 in _songs_sent_to_audd(h)
    assert any("not at its length on the record" in r.getMessage() for r in caplog.records)


async def test_a_quiet_ending_still_predicts_the_next_track(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Love Over Gold, 2026-12-26: its quiet ending counted as silence 30 s before its length."""
    caplog.set_level(logging.INFO)
    h = make_harness(audd_known={1, 2}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 40)  # 20 s before its length on the record the ending is too quiet to hear
    await h.quiet(20)  # ... and the music resumes when the record says the next track starts
    await h.play(2, 30)
    assert ("Song 2", True) in _titles(h)
    assert any("a quiet ending, so A2 Song 2 follows" in r.getMessage() for r in caplog.records)


async def test_a_silence_much_longer_than_what_was_left_is_not_a_quiet_ending(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(audd_known={1, 2}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 40)  # lifted 20 s early, then a long wait (another track put on, say)
    await h.quiet(int(20 + rules.RECORD_LENGTH_TOLERANCE_SECONDS + 5))
    await h.play(2, 30)
    assert not any(predicted for _, predicted in _titles(h))
    assert any("not a quiet ending" in r.getMessage() for r in caplog.records)


async def test_after_the_side_ends_the_next_side_waits_for_a_recognition(
    make_harness: Any,
) -> None:
    h = make_harness(audd_known={1, 2}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 60)
    await h.quiet(SIDE_END)
    shown_before = len(h.published)
    await h.play(2, 30)
    assert not any(predicted for _, predicted in _titles(h)[shown_before:])
    assert 2 in _songs_sent_to_audd(h)


async def test_a_long_silence_shows_the_next_track_until_the_side_ends(
    make_harness: Any,
) -> None:
    # a soft intro counts as silence: the next track of the record beats the placeholder
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 60)
    await h.quiet(int(rules.WITHDRAW_AFTER_SILENCE_SECONDS))
    assert _titles(h)[-1] == ("Song 2", True)
    assert h.cleared == 0
    await h.quiet(int(rules.RECORD_SIDE_END_SILENCE_SECONDS - rules.WITHDRAW_AFTER_SILENCE_SECONDS))
    assert h.cleared == 1  # the side ended: the source's placeholder
    await h.quiet(30)
    assert h.cleared == 1
    assert [p.title for p in h.plays if isinstance(p, PlayRecord)] == ["Song 1"]


async def test_a_quiet_intro_shown_early_then_plays_as_the_predicted_track(
    make_harness: Any,
) -> None:
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 60)
    await h.quiet(int(rules.WITHDRAW_AFTER_SILENCE_SECONDS) + 6)  # the soft intro
    assert _titles(h)[-1] == ("Song 2", True)
    await h.play(2, 40)
    await h.quiet(GAP)
    assert h.cleared == 0  # never the placeholder in between
    assert [p.title for p in h.plays if isinstance(p, PlayRecord)] == ["Song 1", "Song 2"]
    assert _songs_sent_to_audd(h) == {1}


async def test_the_full_garbage_collection_waits_for_the_sides_end(make_harness: Any) -> None:
    # quiet_gc: a gap within a side may last 12-25 s; after the side's last track one is expected
    h = make_harness(audd_known={1, 3}, durations={1: 60.0, 3: 30.0}, records=FakeRecords(RECORD))
    # without a record too: a needle move or a record change takes 10-30 s (issue #5)
    assert h.engine.full_collection_silence() == rules.RECORD_SIDE_END_SILENCE_SECONDS  # no record
    await h.play(1, 60)
    await h.quiet(GAP)
    assert h.engine.full_collection_silence() == rules.RECORD_SIDE_END_SILENCE_SECONDS
    await h.quiet(SIDE_END)
    assert h.engine.full_collection_silence() == rules.RECORD_SIDE_END_SILENCE_SECONDS  # side ended
    await h.play(3, 30)  # side A's last track
    await h.quiet(GAP)
    assert h.engine.full_collection_silence() == rules.FULL_GC_AFTER_LAST_TRACK_SECONDS
    await h.play(4, 5)  # the next side starts: no longer expected
    assert h.engine.full_collection_silence() != rules.FULL_GC_AFTER_LAST_TRACK_SECONDS


async def test_a_long_silence_without_a_prediction_shows_the_placeholder(
    make_harness: Any,
) -> None:
    h = make_harness(audd_known={3}, durations={3: 30.0}, records=FakeRecords(RECORD))
    await h.play(3, 30)  # the side's last track: nothing follows
    await h.quiet(int(rules.WITHDRAW_AFTER_SILENCE_SECONDS))
    assert h.cleared == 1
    assert _titles(h)[-1] == ("Song 3", False)


async def test_the_last_track_of_a_side_predicts_nothing(make_harness: Any) -> None:
    h = make_harness(audd_known={3, 4}, durations={3: 30.0}, records=FakeRecords(RECORD))
    await h.play(3, 30)
    await h.quiet(GAP)
    await h.play(4, 30)
    assert not any(predicted for _, predicted in _titles(h))


async def test_an_unconfirmed_prediction_is_not_learned(make_harness: Any) -> None:
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 20)  # 20 s short of song 2's 40 s: something else, or a lifted needle
    passage = h.engine.passage.id
    await h.quiet(GAP)
    assert passage not in [p for _, p in h.references()]


async def test_a_local_hit_on_another_track_wins(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    first = make_harness(audd_known={3})
    await first.play(3, 30)  # song 3 is known locally
    first.engine.close()
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(3, 20)  # predicted song 2, but song 3 plays (a track skipped)
    assert _titles(h)[-1] == ("Song 3", False)
    assert any("A2 Artist 2 - Song 2 was predicted" in r.getMessage() for r in caplog.records)


async def test_a_weak_local_match_against_the_prediction_waits_for_the_service(
    make_harness: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Olivia Dean's Loud (B3, predicted) named Jim Croce live, 2026-11-24: 3 then 5 votes
    caplog.set_level(logging.INFO)
    for weak in ("STRONG_VOTES", "COHERENT_LOOKUPS", "COHERENT_SINGLE_LOOKUP_VOTES"):
        monkeypatch.setattr(rules, weak, 1000)  # every local hit is credible twice at best
    first = make_harness(audd_known={5})
    await first.play(5, 30)  # song 5, on no record, is known locally
    first.engine.close()
    h = make_harness(
        audd_known={1, 5},
        durations={1: 60.0},
        records=FakeRecords(RECORD),
        check_predictions=True,
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(5, 30)  # predicted song 2; song 5 matches weakly
    logged = [r.getMessage() for r in caplog.records]
    assert not [m for m in logged if "accepted (confirmed)" in m and "Song 5" in m]
    assert [
        m for m in logged if "A local match names Artist 5 - Song 5, which is not on side A" in m
    ]
    assert 5 in _songs_sent_to_audd(h)  # the service decides: it names song 5 too
    assert h.published[-1]["title"] == "Song 5"


async def test_nothing_is_predicted_when_discogs_cannot_be_reached(make_harness: Any) -> None:
    records = FakeRecords(RECORD, showable=False)
    h = make_harness(audd_known={1, 2}, durations={1: 60.0}, records=records)
    await h.play(1, 60)
    assert h.published[-1]["album"] is None  # AudD's names stay
    await h.quiet(GAP)
    await h.play(2, 30)
    assert not any(predicted for _, predicted in _titles(h))


async def test_a_gapless_record_predicts_at_the_soft_boundary(make_harness: Any) -> None:
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 60)
    await h.play(2, 10)  # no gap: the soft boundary comes 5 s after song 1's end
    assert _titles(h)[-1] == ("Song 2", True)
    assert _songs_sent_to_audd(h) == {1}


# the same side without lengths on Discogs (like many old compilations)
NO_LENGTHS = [_track(0, "A1", 1, None), _track(1, "A2", 2, None), _track(2, "A3", 3, None)]


async def test_a_prediction_without_a_length_is_confirmed_by_its_neighbour(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(audd_known={1, 3}, durations={1: 60.0}, records=FakeRecords(NO_LENGTHS))
    await h.play(1, 60)  # AudD's length shows it really ended
    await h.quiet(GAP)
    await h.play(2, 1)
    assert _titles(h)[-1] == ("Song 2", True)
    second = h.engine.passage.id
    await h.play(2, 69, start=1)
    await h.quiet(GAP)
    assert second not in [p for _, p in h.references()]  # not yet: no length to confirm it
    await h.play(3, 40)  # recognized independently (no prediction): the track after song 2
    assert ("Song 3", True) not in _titles(h)
    assert 3 in _songs_sent_to_audd(h)
    assert second in [p for _, p in h.references()]
    assert any("RECORD CONTEXT: confirmed A2" in r.getMessage() for r in caplog.records)


async def test_a_wrong_neighbour_leaves_the_prediction_unlearned(make_harness: Any) -> None:
    h = make_harness(audd_known={1, 5}, durations={1: 60.0}, records=FakeRecords(NO_LENGTHS))
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 70)  # predicted song 2
    second = h.engine.passage.id
    await h.quiet(GAP)
    await h.play(5, 40)  # not the track after song 2 on this record
    assert second not in [p for _, p in h.references()]


async def test_a_cover_on_the_record_in_context_matches_on_its_title(make_harness: Any) -> None:
    cover = CollectionTrack(**{**vars(SIDE_A[1]), "artist": "David Johnson"})
    records = FakeRecords([SIDE_A[0], cover, SIDE_A[2]])
    h = make_harness(audd_known={1, 2}, durations={1: 60.0}, records=records)
    await h.play(1, 40)  # lifted early: no prediction, song 2 goes to AudD
    await h.quiet(GAP)
    await h.play(2, 40)  # AudD: "Artist 2 - Song 2"; the record: "David Johnson - Song 2"
    assert h.published[-1]["artist"] == "David Johnson"
    assert h.published[-1]["album"] == "The Record"


async def test_a_fade_out_may_end_a_nominal_length_early(make_harness: Any) -> None:
    """The end is where the fade drops below the silence threshold: up to 15 s early is an end."""
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 47)  # 13 s before AudD's (nominal) length
    await h.quiet(GAP)
    await h.play(2, 5)
    assert _titles(h)[-1] == ("Song 2", True)


def test_lengths_measured_here_are_held_to_ten_seconds(make_harness: Any) -> None:
    engine = make_harness(records=FakeRecords(RECORD)).engine
    a1 = RECORD[0]  # 60 s on Discogs
    assert engine.record.played_its_length(a1, 47.0, None)
    assert not engine.record.played_its_length(a1, 44.0, None)
    assert not engine.record.played_its_length(a1, 71.0, None)
    # a length measured on this record wins over Discogs' and is held to +-10 s
    assert engine.record.played_its_length(a1, 51.0, (60.0, True))
    assert not engine.record.played_its_length(a1, 47.0, (60.0, True))
    # without a Discogs length AudD's counts as nominal
    no_length = NO_LENGTHS[0]
    assert engine.record.played_its_length(no_length, 47.0, (60.0, False))
    assert not engine.record.played_its_length(no_length, 47.0, None)


async def test_a_quiet_intro_counts_as_the_start_of_a_predicted_song(make_harness: Any) -> None:
    """The level sat between the thresholds for 20 s before the passage opened (Sudden Stop)."""
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.quiet(20, level=300)  # -40.8 dBFS: above silence (-45), below resume (-35)
    await h.play(2, 20)  # the loud rest of song 2 (40 s on the record)
    second = h.engine.passage.id
    assert h.engine.passage.intro_seconds == 20
    assert h.published[-1]["elapsed_seconds"] >= 20  # the song is already 20 s in
    await h.quiet(GAP)
    assert second in [p for _, p in h.references()]  # 20 + 20 s: confirmed at its length


def test_discogs_lengths_ignore_the_audd_speed_calibration(make_harness: Any) -> None:
    engine = make_harness(audd_speed_percent=-3.0, records=FakeRecords(RECORD)).engine
    assert engine.record.played_length(RECORD[0]) == 60.0  # not 60 x 0.97


def _messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records]


async def test_a_misfit_length_is_confirmed_by_one_audd_request(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Percy Sledge B6 (2026-12-10): 170 s played, 186 s on Discogs. AudD settles it once."""
    caplog.set_level(logging.INFO)
    h = make_harness(audd_known={1, 2}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 24)  # 16 s shorter than its 40 s on the record
    second = h.engine.passage.id
    assert 2 not in _songs_sent_to_audd(h)  # not while it plays: it was predicted
    await h.quiet(GAP)
    assert len(h.audd_calls) == 2  # song 1, then the one check of song 2
    assert {c // 1000 for c in h.audd_calls[-1] if c} == {2}
    assert second in [p for _, p in h.references()]
    assert any("RECORD CONTEXT: confirmed A2" in m for m in _messages(caplog))
    await h.play(3, 1)
    assert _titles(h)[-1] == ("Song 3", True)  # the chain goes on


async def test_audd_hearing_another_track_learns_that_one(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(audd_known={1, 5}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(5, 24)  # predicted song 2, but song 5 (not on this record) plays
    passage = h.engine.passage.id
    await h.quiet(GAP)
    learned = {track for track, p in h.references() if p == passage}
    assert len(learned) == 1
    assert h.db.track_metadata(learned.pop())["title"] == "Song 5"
    assert not any("RECORD CONTEXT: confirmed A2" in m for m in _messages(caplog))


async def test_without_an_answer_a_second_play_alike_follows_the_record(
    make_harness: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No recognition answer: the same place, length and music twice follows Discogs' name."""
    monkeypatch.setattr(rules, "UNCONFIRMED_DENSITY_DIVISOR", 1)  # one fake hash per second
    caplog.set_level(logging.INFO)
    records = FakeRecords(RECORD)
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=records)
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 22)
    first = h.engine.passage.id
    await h.quiet(GAP)
    assert first not in [p for _, p in h.references()]
    assert (7, 1) in records.kept
    await h.quiet(SIDE_END)
    await h.play(1, 60)  # known locally now
    await h.quiet(GAP)
    await h.play(2, 23)  # predicted again, ends 1 s later
    second = h.engine.passage.id
    await h.quiet(GAP)
    assert second in [p for _, p in h.references()]
    assert first not in [p for _, p in h.references()]  # the first play was never stored
    assert not records.kept
    assert any("following the record" in m for m in _messages(caplog))
    assert any("observed length" in m and "adopted" in m for m in _messages(caplog))


async def test_a_second_play_of_another_length_is_not_followed(
    make_harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rules, "UNCONFIRMED_DENSITY_DIVISOR", 1)
    records = FakeRecords(RECORD)
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=records)
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 24)
    await h.quiet(GAP + SIDE_END)
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 18)  # 6 s shorter than last time: not the same play
    second = h.engine.passage.id
    await h.quiet(GAP)
    assert second not in [p for _, p in h.references()]
    assert records.kept[7, 1].played_seconds == 18  # the newest play is kept instead


async def test_a_second_play_of_other_music_is_not_followed(
    make_harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rules, "UNCONFIRMED_DENSITY_DIVISOR", 1)
    records = FakeRecords(RECORD)
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=records)
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 22)
    await h.quiet(GAP + SIDE_END)
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(6, 22)  # same length, other music
    second = h.engine.passage.id
    await h.quiet(GAP)
    assert second not in [p for _, p in h.references()]


async def test_a_prediction_playing_well_past_its_length_is_recognized_instead(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """No soft boundary at a nominal length: the next track must not be learned inside this one."""
    caplog.set_level(logging.INFO)
    h = make_harness(audd_known={1, 2}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 70)  # 30 s longer than its 40 s on the record
    passage = h.engine.passage.id
    assert 2 in _songs_sent_to_audd(h)  # asked once the prediction was dropped
    assert ("Song 3", True) not in _titles(h)
    assert h.engine.passage.identified
    await h.quiet(GAP)
    assert {p for _, p in h.references()} >= {passage}
    assert not any("confirmed A3" in m for m in _messages(caplog))


def test_same_audio_votes_counts_one_shift() -> None:
    first = [(24.0, {"a": [0], "b": [3], "c": [6]}), (30.0, {"c": [0], "d": [5]})]
    # the same music 2 s later in the second play; "x" is unrelated
    second = [(26.0, {"a": [0], "b": [3], "c": [6], "x": [1]}), (32.0, {"d": [5]})]
    assert same_audio_votes(first, second, 12.0, 1.0) == 4
    assert same_audio_votes(first, [(26.0, {"x": [0]})], 12.0, 1.0) == 0


async def test_with_check_predictions_the_service_hears_a_prediction_once(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(
        audd_known={1, 2}, durations={1: 60.0}, records=FakeRecords(RECORD), check_predictions=True
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 40)
    titles = _titles(h)
    assert titles.index(("Song 2", True)) < titles.index(("Song 2", False))  # shown, then heard
    assert sum(1 for call in h.audd_calls if {c // 1000 for c in call if c} == {2}) == 1
    assert any("checking predicted A2" in r.getMessage() for r in caplog.records)
    assert any(
        "A2 Artist 2 - Song 2 was predicted; AudD identified" in r.getMessage()
        for r in caplog.records
    )


async def test_a_wrong_prediction_is_corrected_by_the_check(make_harness: Any) -> None:
    h = make_harness(
        audd_known={1, 3}, durations={1: 60.0}, records=FakeRecords(RECORD), check_predictions=True
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(3, 30)  # the needle skipped A2: A3 plays, A2 is predicted
    passage = h.engine.passage.id
    assert ("Song 2", True) in _titles(h)
    assert _titles(h)[-1][0] == "Song 3"  # corrected while it plays
    await h.quiet(GAP)
    learned = {track for track, p in h.references() if p == passage}
    assert len(learned) == 1
    (track,) = learned
    assert (h.db.track_metadata(track) or {}).get("title") == "Song 3"


async def test_without_an_answer_the_length_still_confirms_a_checked_prediction(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(
        audd_known={1}, durations={1: 60.0}, records=FakeRecords(RECORD), check_predictions=True
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 40)
    await h.quiet(GAP)
    assert sum(1 for call in h.audd_calls if {c // 1000 for c in call if c} == {2}) == 1
    assert any("its length decides at the gap" in r.getMessage() for r in caplog.records)
    assert any("RECORD CONTEXT: confirmed A2" in r.getMessage() for r in caplog.records)


async def test_a_service_naming_the_prediction_differently_confirms_it(make_harness: Any) -> None:
    # Discogs: "The Song 2 (Live)"; the service says "Song 2": the record's names stay shown and
    # the record goes on (A3 predicted next), not the service's names with the chain broken
    record = [SIDE_A[0], replace(SIDE_A[1], title="The Song 2 (Live)"), *SIDE_A[2:]]
    h = make_harness(
        audd_known={1, 2},
        durations={1: 60.0, 2: 40.0},
        records=FakeRecords(record),
        check_predictions=True,
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 40)
    titles = _titles(h)
    assert ("The Song 2 (Live)", False) in titles  # heard by the service, shown as on the record
    # the service's names first (as for every hit), then the record's
    assert titles[-1] == ("The Song 2 (Live)", False)
    await h.quiet(GAP)
    await h.play(3, 10)
    assert ("Song 3", True) in _titles(h)


def _instrumental_song_2(monkeypatch: pytest.MonkeyPatch) -> None:
    # Shazam, 2026-12-17: the piano intro of "Another Love" is "Another Love (Instrumental Version)"
    def named(song: int) -> dict[str, Any]:
        metadata = metadata_for(song)
        if song == 2:
            metadata["title"] = "Song 2 (Instrumental Version)"
        return metadata

    monkeypatch.setattr("tests.conftest.metadata_for", named)


def _tracks_named(h: Any) -> dict[str, list[str]]:
    with sqlite3.connect(h.db.path) as conn:
        rows = conn.execute("SELECT metadata_json FROM tracks").fetchall()
    found = [json.loads(row[0]) for row in rows]
    return {m["title"]: m.get("aliases", []) for m in found}


async def test_a_track_is_learned_under_its_name_on_the_record(
    make_harness: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    _instrumental_song_2(monkeypatch)
    h = make_harness(
        audd_known={1, 2},
        durations={1: 60.0, 2: 40.0},
        records=FakeRecords(RECORD),
        check_predictions=True,
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 40)
    await h.quiet(GAP)
    names = _tracks_named(h)
    assert "Song 2 (Instrumental Version)" not in names
    # the service's name stays an alias: its next hit still finds this track
    assert names["Song 2"] == ["artist 2\x1fsong 2 (instrumental version)"]
    assert any("learned as the record names it: Song 2" in r.getMessage() for r in caplog.records)


async def test_a_track_already_learned_under_the_records_name_gets_the_play(
    make_harness: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(
        audd_known={1, 2},
        durations={1: 60.0, 2: 40.0},
        records=FakeRecords(RECORD),
        check_predictions=True,
    )
    # learned as "Song 2" before (here without fingerprints, so the service names it again)
    kept = h.db.upsert_track(metadata_for(2))
    _instrumental_song_2(monkeypatch)
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 40)
    await h.quiet(GAP)
    await asyncio.gather(*h.engine.background)
    assert [m for _, m in _ids_and_titles(h) if m.startswith("Song 2")] == ["Song 2"]
    with sqlite3.connect(h.db.path) as conn:
        tracks = {row[0] for row in conn.execute("SELECT DISTINCT track_id FROM reference_windows")}
    assert kept in tracks
    assert _tracks_named(h)["Song 2"] == ["artist 2\x1fsong 2 (instrumental version)"]
    assert any("into the track named as on the record" in r.getMessage() for r in caplog.records)


def _ids_and_titles(h: Any) -> list[tuple[int, str]]:
    with sqlite3.connect(h.db.path) as conn:
        rows = conn.execute("SELECT id, metadata_json FROM tracks ORDER BY id").fetchall()
    return [(int(row[0]), json.loads(row[1])["title"]) for row in rows]


def _updates(h: Any, passage_id: str) -> dict[str, Any]:
    from vinyl_recognizer.history import PlayUpdate  # noqa: PLC0415 - only these tests

    changes: dict[str, Any] = {}
    for event in h.plays:
        if isinstance(event, PlayUpdate) and event.passage_id == passage_id:
            changes.update(event.changes)
    return changes


async def test_the_next_track_places_the_one_before_it_afterwards(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    # the service's "Song 1" is not found by name (another act on the record), so no record
    # is known while it plays; A2 then shows that it was A1
    record = [replace(SIDE_A[0], artist="Other Act", title="The Song 1 (Live)"), *SIDE_A[1:]]
    h = make_harness(audd_known={1, 2}, durations={1: 60.0, 2: 40.0}, records=FakeRecords(record))
    await h.play(1, 60)
    first = h.engine.passage.id
    await h.quiet(GAP)
    await h.play(2, 40)
    changes = _updates(h, first)
    assert (changes.get("release_id"), changes.get("position")) == (7, "A1")
    assert changes.get("title") == "The Song 1 (Live)"
    track_id = next(t for t, p in h.references() if p == first)
    assert (h.db.track_metadata(track_id) or {}).get("discogs_position") == "A1"
    assert any(
        "was A1 The Song 1 (Live) on The Record after all" in r.getMessage() for r in caplog.records
    )


async def test_an_unknown_track_between_two_known_ones_is_learned(make_harness: Any) -> None:
    # side C of "I Write The Songs" (2026-12-10): C1 named as a karaoke version (not matched),
    # C2 unknown to the service, C3 recognized: C1 is placed and C2 learned, afterwards
    record = [
        replace(SIDE_A[0], artist="Other Act", title="The Song 1 (Live)"),
        replace(SIDE_A[1], duration_seconds=None),
        SIDE_A[2],
    ]
    h = make_harness(audd_known={1, 3}, durations={1: 60.0, 3: 30.0}, records=FakeRecords(record))
    await h.play(1, 60)
    first = h.engine.passage.id
    await h.quiet(GAP)
    await h.play(2, 70)
    unknown = h.engine.passage.id
    await h.quiet(GAP)
    await h.play(3, 30)
    assert _updates(h, first).get("position") == "A1"
    changes = _updates(h, unknown)
    assert (changes.get("position"), changes.get("title"), changes.get("via")) == (
        "A2",
        "Song 2",
        "Discogs",
    )
    learned = {track for track, p in h.references() if p == unknown}
    assert len(learned) == 1
    assert (h.db.track_metadata(learned.pop()) or {}).get("title") == "Song 2"


async def test_an_unknown_track_that_opened_the_side_is_learned_from_the_second(
    make_harness: Any,
) -> None:
    # 0.1.2: nothing played before it on the side, so the track after it places it as A1
    h = make_harness(audd_known={2}, durations={2: 40.0}, records=FakeRecords(RECORD))
    await h.play(1, 70)  # the stream starts with it: it opened the side
    unknown = h.engine.passage.id
    await h.quiet(GAP)
    await h.play(2, 40)
    assert _updates(h, unknown).get("position") == "A1"
    learned = {track for track, p in h.references() if p == unknown}
    assert [(h.db.track_metadata(t) or {}).get("title") for t in learned] == ["Song 1"]


async def test_a_doubted_name_before_a_record_track_becomes_the_track_before_it(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # Kurt Vile D1 (2026-12-12): Shazam named a 14-minute mix at 11:06, no check answered
    caplog.set_level(logging.INFO)
    h = make_harness(audd_known={2, 4}, durations={4: 50.0}, records=FakeRecords(RECORD))
    await h.play(4, 50)  # side B
    await h.quiet(SIDE_END)
    mix = {**metadata_for(9), "audd_timecode": "11:06", "duration_seconds": 838}
    h.audd_script = [mix, None, None]  # two checks in 90 s, both unanswered
    await h.play(1, 90)  # side A starts: named after the mix, in doubt
    doubted = h.engine.passage.id
    await h.quiet(GAP)
    await h.play(2, 40)
    assert any("was A1 Song 1 on The Record after all" in r.getMessage() for r in caplog.records)
    changes = _updates(h, doubted)
    assert (changes.get("position"), changes.get("title")) == ("A1", "Song 1")
    learned = {track for track, p in h.references() if p == doubted}
    assert [(h.db.track_metadata(t) or {}).get("title") for t in learned] == ["Song 1"]


async def test_a_name_that_contradicted_the_prediction_is_moved_to_the_predicted_track(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # Nat King Cole D4 (2026-12-12): predicted "Answer My Love", Shazam said "Answer Me"
    caplog.set_level(logging.INFO)
    record = [SIDE_A[0], replace(SIDE_A[1], duration_seconds=70.0), *SIDE_A[2:], RECORD[3]]
    h = make_harness(
        audd_known={1, 3},
        durations={1: 60.0, 3: 30.0},
        records=FakeRecords(record),
        check_predictions=True,
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    # the prediction's checks: the service names another title twice (one answer is held)
    h.audd_script = [{**metadata_for(8), "title": "Song 2 Short"}] * 2
    await h.play(2, 70)  # predicted A2; the service names another title (two checks)
    named = h.engine.passage.id
    assert h.published[-1]["title"] == "Song 2 Short"
    await h.quiet(GAP)
    await h.play(3, 30)
    assert any(
        "moved" in r.getMessage() and "learned windows" in r.getMessage() for r in caplog.records
    )
    assert _updates(h, named).get("position") == "A2"
    learned = {track for track, p in h.references() if p == named}
    assert [(h.db.track_metadata(t) or {}).get("title") for t in learned] == ["Song 2"]


class _HistoryFallback(FakeRecords):
    """As RecordLookup: the sides of the play history only for a track on no record."""

    async def candidates(
        self, artist: str, title: str, length_seconds: float | None = None
    ) -> list[CollectionTrack]:
        """Return the record's tracks, else the play history's."""
        found = await super().candidates(artist, title, length_seconds)
        return [t for t in found if not t.from_history] or found


async def test_a_name_off_the_record_playing_takes_no_side_from_the_play_history(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # Roger Whittaker A6 (2026-12-24, an empty database): predicted "Early In The Morning",
    # Shazam named "Early One Morning" twice; that name was on a side of tonight's play history
    # (a 13 s needle drop before A5), which then predicted A5 again during A7. The record that
    # plays decides: the name stays off any record and is placed afterwards
    caplog.set_level(logging.INFO)
    record = [SIDE_A[0], replace(SIDE_A[1], duration_seconds=70.0), *SIDE_A[2:], RECORD[3]]
    history = [
        replace(
            _track(index, f"H{index + 1}", song, None),
            release_id=-17,
            release_title="",
            title=title,
            guessed=True,
            from_history=True,
        )
        for index, (song, title) in enumerate([(8, "Song 2 Short"), (1, "Song 1")])
    ]
    h = make_harness(
        audd_known={1, 3},
        durations={1: 60.0, 3: 30.0},
        records=_HistoryFallback([*record, *history]),
        check_predictions=True,
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    h.audd_script = [{**metadata_for(8), "title": "Song 2 Short"}] * 2
    await h.play(2, 70)  # predicted A2; the service names another title (two checks)
    named = h.engine.passage.id
    assert h.published[-1]["title"] == "Song 2 Short"
    assert not h.engine.passage.record_tracks  # not H1 of the side played before
    await h.quiet(GAP)
    await h.play(3, 30)
    assert ("Song 1", True) not in _titles(h)  # H2 of that side was never predicted
    assert _updates(h, named).get("position") == "A2"
    assert any("after all" in r.getMessage() for r in caplog.records)


async def test_one_answer_against_the_prediction_is_held_until_a_second_agrees(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # Richard Kerr D6 (2026-12-10 replayed 12-23): the 4th check got a bossa cover of another
    # song, on no side of the record; the prediction (a song no service knows) stays shown
    caplog.set_level(logging.INFO)
    h = make_harness(
        audd_known={1, 3},
        durations={1: 60.0, 3: 30.0},
        records=FakeRecords(RECORD),
        check_predictions=True,
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    h.audd_script = [{**metadata_for(8), "title": "Song 2 Short"}]  # one answer only
    await h.play(2, 40)
    assert h.published[-1]["title"] == "Song 2"
    assert h.engine.passage.prediction is not None
    assert any("one answer does not replace" in r.getMessage() for r in caplog.records)


async def test_an_unknown_track_after_an_unplaced_one_is_not_learned(make_harness: Any) -> None:
    # the track before the unknown one is not the record's: nothing is learned between them
    record = [replace(SIDE_A[0], title="Something Else"), *SIDE_A[1:]]
    h = make_harness(audd_known={1, 3}, durations={1: 90.0, 3: 30.0}, records=FakeRecords(record))
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 70)
    unknown = h.engine.passage.id
    await h.quiet(GAP)
    await h.play(3, 30)
    assert _updates(h, unknown) == {}
    assert not any(p == unknown for _, p in h.references())


async def test_the_last_track_of_a_side_without_a_length_is_confirmed_by_the_side_end(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(
        audd_known={1, 2}, durations={1: 60.0, 2: 40.0}, records=FakeRecords(NO_LENGTHS)
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 40)
    await h.quiet(GAP)
    await h.play(3, 70)  # predicted A3, the last track of side A; unknown to the service
    last = h.engine.passage.id
    # 14 s of silence is enough after the side's last track (the turntable may stop soon after)
    await h.quiet(14)
    assert last in [p for _, p in h.references()]
    assert any("the last track of the side on the record" in r.getMessage() for r in caplog.records)


async def test_a_side_end_after_another_track_leaves_it_unconfirmed(make_harness: Any) -> None:
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=FakeRecords(NO_LENGTHS))
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 70)  # predicted A2, then the needle is lifted: A3 would follow
    second = h.engine.passage.id
    await h.quiet(SIDE_END + 2)
    assert second not in [p for _, p in h.references()]


async def test_without_any_length_a_full_play_still_predicts_the_next(make_harness: Any) -> None:
    # neither the record nor the service knows the length (the karaoke C1, 2026-12-10)
    # (a length of 0 in the fake: a timecode, but no length)
    h = make_harness(audd_known={1}, durations={1: 0.0}, records=FakeRecords(NO_LENGTHS))
    await h.play(1, 70)
    await h.quiet(GAP)
    await h.play(2, 5)
    assert _titles(h)[-1] == ("Song 2", True)


async def test_a_play_longer_than_the_services_edit_still_predicts_the_next(
    make_harness: Any,
) -> None:
    # the service knows a shorter edit (Al Stewart "Time Passages" on the compilation)
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=FakeRecords(NO_LENGTHS))
    await h.play(1, 100)
    await h.quiet(GAP)
    await h.play(2, 5)
    assert _titles(h)[-1] == ("Song 2", True)


async def test_a_play_a_little_shorter_than_the_services_length_predicts_the_next(
    make_harness: Any,
) -> None:
    # a compilation's edit fades sooner: 184 s of the service's 203 s (Gallagher & Lyle, side C)
    h = make_harness(audd_known={1}, durations={1: 100.0}, records=FakeRecords(NO_LENGTHS))
    await h.play(1, 88)
    await h.quiet(GAP)
    await h.play(2, 5)
    assert _titles(h)[-1] == ("Song 2", True)


async def test_a_long_pause_between_two_tracks_does_not_end_the_side(make_harness: Any) -> None:
    # 14 s of silence, then 7 s of a quiet intro (Paul Williams after Gallagher & Lyle, side C of
    # I Write The Songs, 2026-12-10): a long pause between two tracks, not the end of the side
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=FakeRecords(RECORD))
    await h.play(1, 60)
    await h.quiet(14)
    await h.quiet(7, level=300)
    await h.play(2, 5)
    assert ("Song 2", True) in _titles(h)


async def test_an_empty_collection_behaves_like_no_collection(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # since the page can add records by hand, the provider always has a RecordLookup; without
    # Discogs and without own records it must change nothing
    async def run(records: Any, name: str) -> tuple[list[Any], list[Any]]:
        db = FingerprintDatabase(tmp_path / f"{name}.sqlite3")
        h = Harness(db=db, audd_known={1, 2}, durations={1: 60.0, 2: 50.0}, records=records)
        h.build(logging.getLogger(name))
        await h.play(1, 60)
        await h.quiet(GAP)
        await h.play(2, 50)
        await h.quiet(SIDE_END)
        await h.play(1, 30)
        await h.quiet(GAP)
        await h.play(3, 40)
        return _titles(h), h.audd_calls

    caplog.set_level(logging.INFO)
    store = CollectionStore(FingerprintDatabase(tmp_path / "empty.sqlite3"))
    lookup = RecordLookup(store, None, asyncio.to_thread)
    with_lookup = await run(lookup, "empty")
    assert with_lookup[0]  # something was shown
    assert with_lookup == await run(None, "none")


async def test_a_long_pause_after_a_track_that_is_not_the_last_keeps_waiting_for_its_neighbour(
    make_harness: Any,
) -> None:
    # 14 s between A2 and A3 (longer than the last-track silence): A2 is not the side's last
    # track, so A3 still confirms it
    h = make_harness(audd_known={1, 3}, durations={1: 60.0}, records=FakeRecords(NO_LENGTHS))
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 70)
    second = h.engine.passage.id
    await h.quiet(14)
    assert second not in [p for _, p in h.references()]
    await h.play(3, 40)
    assert second in [p for _, p in h.references()]


async def test_the_order_played_tells_two_records_with_the_same_tracks_apart(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # Jim Croce, 2026-12-11: B1, B2, B3 of one record are F1, E2, F3 of another
    caplog.set_level(logging.INFO)
    other = [
        replace(_track(0, "C1", 1, 60.0), release_id=8, release_title="The Best Of"),
        replace(_track(1, "C2", 6, 45.0), release_id=8, release_title="The Best Of"),
        replace(_track(2, "D1", 2, 40.0), release_id=8, release_title="The Best Of"),
        replace(_track(3, "D2", 7, 35.0), release_id=8, release_title="The Best Of"),
    ]
    h = make_harness(
        audd_known={1, 2}, durations={1: 60.0, 2: 40.0}, records=FakeRecords([*RECORD, *other])
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 40)  # on both records; after song 1 only on record 7
    assert any("follows Song 1 only as A2 on The Record" in r.getMessage() for r in caplog.records)
    await h.quiet(GAP)
    await h.play(3, 1)
    assert _titles(h)[-1] == ("Song 3", True)  # predicted from record 7


# Jim Croce, 2026-12-12: songs 2 and 1 are A2 and A1 of record 7 (linked on earlier plays) and B1
# and B2 of record 8, followed there by song 6
DEFINITIVE = [
    replace(_track(0, "B1", 2, 40.0), release_id=8, release_title="Definitive"),
    replace(_track(1, "B2", 1, 60.0), release_id=8, release_title="Definitive"),
    replace(_track(2, "B3", 6, 45.0), release_id=8, release_title="Definitive"),
]


async def _linked_to_record_7(make_harness: Any) -> None:
    h = make_harness(
        audd_known={1, 2}, durations={1: 60.0, 2: 40.0}, records=FakeRecords([*RECORD, *DEFINITIVE])
    )
    passages = {}
    for song, seconds in ((1, 60), (2, 40)):
        await h.play(song, seconds)
        passages[song] = h.engine.passage.id
        await h.quiet(GAP)
    for song, position in ((1, "A1"), (2, "A2")):
        track_id = next(t for t, p in h.references() if p == passages[song])
        h.db.link_record_track(track_id, 7, position)


async def test_a_link_does_not_decide_for_a_track_on_two_records(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    await _linked_to_record_7(make_harness)
    caplog.set_level(logging.INFO)
    records = FakeRecords([*RECORD, *DEFINITIVE])
    h = make_harness(audd_known={6}, durations={6: 45.0}, records=records)  # a restart
    # a needle drop: known locally; on both records: shown from the linked one, no more
    await h.play(2, 20, start=20)
    assert h.published[-1]["album"] == "The Record"
    assert any("shown from The Record [7] (linked)" in r.getMessage() for r in caplog.records)
    await h.quiet(GAP)
    await h.play(1, 60)  # after song 2 only on Definitive (until 0.1.0: A1 of the linked record)
    assert any(
        "follows Song 2 only as " in m and " on Definitive [" in m
        for m in (r.getMessage() for r in caplog.records)
    )
    assert h.published[-1]["album"] == "Definitive"
    await h.quiet(GAP)
    await h.play(6, 1)
    assert _titles(h)[-1] == ("Song 6", True)  # predicted from Definitive


async def test_a_track_on_two_records_is_shown_from_the_one_played_most(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    await _linked_to_record_7(make_harness)
    caplog.set_level(logging.INFO)
    records = FakeRecords([*RECORD, *DEFINITIVE])
    records.plays = {7: 1, 8: 3}
    h = make_harness(audd_known=set(), records=records)
    await h.play(2, 20, start=20)  # a needle drop: not the start of a side
    assert h.published[-1]["album"] == "Definitive"
    assert any("(played most, 3x)" in r.getMessage() for r in caplog.records)


async def test_a_track_that_opens_a_side_is_shown_from_the_record_it_opens(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    await _linked_to_record_7(make_harness)
    caplog.set_level(logging.INFO)
    records = FakeRecords([*RECORD, *DEFINITIVE])
    records.plays = {7: 3, 8: 1}
    h = make_harness(audd_known=set(), records=records)
    await h.play(2, 40)  # from its start as the stream starts: B1 on Definitive, A2 on record 7
    assert h.published[-1]["album"] == "Definitive"
    assert any(
        "(the first track of a side, the side just started)" in r.getMessage()
        for r in caplog.records
    )
    caplog.clear()
    await h.quiet(SIDE_END)  # the record is turned over: the next side opens with song 2 again
    await h.play(2, 20)
    assert h.published[-1]["album"] == "Definitive"
    assert any("the first track of a side" in r.getMessage() for r in caplog.records)


async def test_a_track_after_a_short_gap_does_not_open_a_side(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    await _linked_to_record_7(make_harness)
    caplog.set_level(logging.INFO)
    records = FakeRecords([*RECORD, *DEFINITIVE])
    records.plays = {7: 3, 8: 1}
    h = make_harness(audd_known={9}, durations={9: 30.0}, records=records)
    await h.play(9, 30)  # a song not in the collection, then song 2 after a gap between tracks
    await h.quiet(GAP)
    await h.play(2, 20)
    assert h.published[-1]["album"] == "The Record"
    assert any("(played most, 3x)" in r.getMessage() for r in caplog.records)
    assert not any("the first track of a side" in r.getMessage() for r in caplog.records)


async def test_a_length_from_apple_keeps_the_records_names(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """The length arrives after the record's names are shown: the names stay (0.1.2)."""
    caplog.set_level(logging.INFO)
    record = [_track(0, "A1", 1, None)]  # Discogs has no length for it either
    h = make_harness(
        audd_known={1}, records=FakeRecords(record), apple_ids={1: "1"}, catalogue={"1": 60.0}
    )
    await h.play(1, 60)
    await h.quiet(SIDE_END)
    await h.play(1, 40)  # recognized locally, without a length
    assert any("from Apple's catalogue: 60s" in r.getMessage() for r in caplog.records)
    assert h.published[-1]["album"] == "The Record"
    assert h.published[-1]["playback_duration_seconds"] == pytest.approx(60, abs=1)
    # the other order (the length after the record's names): a new report keeps them
    engine = h.engine
    engine.play.reshow(engine.passage, {**engine.passage.metadata, "album": "Some Compilation"})
    assert h.published[-1]["album"] == "The Record"


async def test_a_new_session_carries_on_the_record_in_context(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Live In Paris, 2026-11-19: the source's next session minutes later plays the same record."""
    await _linked_to_record_7(make_harness)
    caplog.set_level(logging.INFO)
    records = FakeRecords([*RECORD, *DEFINITIVE])
    records.plays = {7: 1, 8: 3}
    first = make_harness(audd_known={3}, durations={3: 30.0}, records=records)
    await first.play(3, 30)  # A3: only on record 7, which is now in context
    await first.quiet(GAP)
    handover = first.engine.close()
    second = make_harness(audd_known=set(), records=records, handover=handover, now=first.now + 90)
    await second.play(2, 20, start=20)  # a needle drop into song 2: on record 7 and on Definitive
    assert any("of the previous session is in context" in r.getMessage() for r in caplog.records)
    assert second.published[-1]["album"] == "The Record"  # not Definitive, played most


async def test_a_new_session_long_after_the_previous_one_has_no_record_in_context(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    await _linked_to_record_7(make_harness)
    caplog.set_level(logging.INFO)
    records = FakeRecords([*RECORD, *DEFINITIVE])
    records.plays = {7: 1, 8: 3}
    first = make_harness(audd_known={3}, durations={3: 30.0}, records=records)
    await first.play(3, 30)
    await first.quiet(GAP)
    handover = first.engine.close()
    later = first.now + rules.RECORD_HANDOVER_MAX_SECONDS + 60
    second = make_harness(audd_known=set(), records=records, handover=handover, now=later)
    await second.play(2, 20, start=20)
    assert not any("of the previous session" in r.getMessage() for r in caplog.records)
    assert second.published[-1]["album"] == "Definitive"


async def test_a_short_bump_as_the_needle_goes_down_hands_the_side_start_on(
    make_harness: Any,
) -> None:
    """Live In Paris, 2026-11-19: two 1 s bumps and 17 s of silence before side A's music."""
    h = make_harness(records=FakeRecords(RECORD))
    await h.play(9, 1)
    await h.quiet(GAP)
    await h.play(9, 1)
    await h.quiet(17)
    await h.play(1, 5)
    assert h.engine.passage.opens_side


async def test_an_answer_spanning_the_predicted_track_names_it(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Coldplay Ghost Stories, 2026-12-11): Shazam knew B4.1-B4.3 as one track."""
    caplog.set_level(logging.INFO)
    h = make_harness(
        audd_known={1}, durations={1: 60.0}, records=FakeRecords(RECORD), check_predictions=True
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    # Song 3 (A3) from the start of the passage, as long as A2 + A3 on the record (40 + 30 s)
    spanning = {**metadata_for(3), "audd_timecode": "00:24", "duration_seconds": 70.0}
    h.audd_script = [spanning]
    await h.play(2, 30)
    passage = h.engine.passage
    assert passage.identified
    assert passage.metadata["title"] == "Song 2"
    assert h.published[-1]["title"] == "Song 2"
    assert any("which spans A2 Song 2 up to A3 Song 3" in m for m in _messages(caplog))


async def test_an_answer_for_a_later_track_of_another_length_is_that_track(
    make_harness: Any,
) -> None:
    # a skipped track: the answer's length is its own, not the predicted track's and more
    h = make_harness(
        audd_known={1}, durations={1: 60.0}, records=FakeRecords(RECORD), check_predictions=True
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    h.audd_script = [{**metadata_for(3), "audd_timecode": "00:24", "duration_seconds": 30.0}]
    await h.play(3, 30)
    assert h.engine.passage.metadata["title"] == "Song 3"


async def test_a_silent_stretch_on_the_tracklist_is_not_predicted(make_harness: Any) -> None:
    # Ghost Stories B4.2 "(silence)" between Fly On and the hidden O
    record = [
        SIDE_A[0],
        replace(SIDE_A[1], title="(Silence)", artist=""),
        SIDE_A[2],
    ]
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=FakeRecords(record))
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(3, 1)
    assert _titles(h)[-1] == ("Song 3", True)


async def test_another_act_for_the_same_track_of_the_record_agrees(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # I Write The Songs: Shazam named Paco, then a karaoke edition; Discogs: C1 David Johnson
    caplog.set_level(logging.INFO)
    h = make_harness(
        durations={1: 60.0},
        records=FakeRecords(RECORD),
        check_predictions=True,
        audd_script=[PLAYING, {**metadata_for(1), "artist": "Karaoke Act"}],
    )
    await h.play(1, 55)
    passage = h.engine.passage
    assert passage.second_opinion
    assert not passage.title_doubted
    assert any(p == passage.id for _, p in h.references())
    assert any("as Artist 1 - Song 1 is: agreed" in m for m in _messages(caplog))


async def test_two_answers_for_another_track_of_the_record_playing_rename(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # Freemasons' Discopolis for S&G's For Emily: Discogs has For Emily, the services' lone
    # first name is not on the record
    caplog.set_level(logging.INFO)
    h = make_harness(
        audd_known={1}, durations={1: 60.0}, records=FakeRecords(RECORD), check_predictions=True
    )
    await h.play(1, 60)
    await h.quiet(SIDE_END)
    later = {**metadata_for(4), "audd_timecode": "00:40", "duration_seconds": 50.0}
    h.audd_script = [metadata_for(8), later, later]
    await h.play(4, 90)
    passage = h.engine.passage
    assert passage.metadata["title"] == "Song 4"
    assert h.published[-1]["title"] == "Song 4"
    assert any("again, B1 Song 4 on The Record playing" in m for m in _messages(caplog))


async def test_two_answers_for_a_song_on_no_record_keep_the_name_unlearned(
    make_harness: Any,
) -> None:
    # Percy Sledge named Dice twice: Dice is on none of the records
    h = make_harness(
        durations={1: 60.0},
        records=FakeRecords(RECORD),
        check_predictions=True,
        audd_script=[PLAYING, metadata_for(8), metadata_for(8)],
    )
    await h.play(1, 58)
    passage = h.engine.passage
    assert passage.metadata["title"] == "Song 1"
    assert passage.title_doubted


async def test_a_play_on_a_guessed_record_keeps_its_page_and_artist(make_harness: Any) -> None:
    # Probable records (0.3): the page offers a guessed record later, from its plays
    link = "https://www.discogs.com/release/7"
    guessed = [replace(t, guessed=True, release_link=link) for t in RECORD]
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=FakeRecords(guessed))
    await h.play(1, 60)
    await h.quiet(GAP)
    (play,) = [p for p in h.plays if isinstance(p, PlayRecord)]
    assert (play.release_id, play.position) == (7, "A1")
    assert play.details["release_link"] == link
    assert play.details["release_artist"] == "Various"


async def test_a_play_on_several_guessed_records_goes_on_the_likeliest(make_harness: Any) -> None:
    # Doors L.A. Woman (2026-12-27): the album and 7 box sets; the play reaches Probable records
    album = [replace(t, guessed=True, release_link="https://example.invalid/7") for t in RECORD]
    box = [
        replace(t, release_id=8, release_title="The Box", position=f"3-{t.track_index + 1}")
        for t in album
    ]
    h = make_harness(audd_known={1}, durations={1: 60.0}, records=FakeRecords([*album, *box]))
    await h.play(1, 60)
    await h.quiet(GAP)
    (play,) = [p for p in h.plays if isinstance(p, PlayRecord)]
    assert (play.release_id, play.position) == (7, "A1")  # the guesser lists the likeliest first


async def test_plays_before_the_record_was_found_are_placed_on_it(make_harness: Any) -> None:
    # Otis Redding (2026-12-26): the tracks the guess was found with stayed on no record
    records = FakeRecords([])
    h = make_harness(audd_known={1, 2, 9}, durations={1: 60.0, 2: 40.0, 9: 30.0}, records=records)
    await h.play(9, 30)  # a song on no record, before this one
    await h.quiet(GAP)
    await h.play(1, 60)
    await h.quiet(GAP)
    await h.play(2, 40)
    link = "https://example.invalid/7"
    records.tracks = [replace(t, guessed=True, release_link=link) for t in RECORD]  # found now
    h.engine.records_changed()
    await h.settle()
    await h.quiet(GAP)
    updates = {p.passage_id: p.changes for p in h.plays if isinstance(p, PlayUpdate)}
    placed = [c for c in updates.values() if "release_id" in c]
    assert [(c["release_id"], c["position"]) for c in placed] == [(7, "A1")]
    assert placed[0]["release_link"] == link
    # the song playing when the record was found is placed as it closes
    last = [p for p in h.plays if isinstance(p, PlayRecord)][-1]
    assert (last.release_id, last.position) == (7, "A2")
    # a later guess makes another record likelier: the earlier play moves there
    album = [
        replace(t, release_id=8, release_title="The Album", position=f"B{t.track_index + 1}")
        for t in records.tracks
    ]
    records.tracks = [*album, *records.tracks]
    h.engine.records_changed()
    await h.settle()
    moved = [p.changes for p in h.plays if isinstance(p, PlayUpdate) and "release_id" in p.changes]
    assert [(c["release_id"], c["position"]) for c in moved] == [(7, "A1"), (8, "B1")]
    records.tracks = []  # a record that does not hold it leaves it where it is
    h.engine.records_changed()
    await h.settle()
    assert len([p for p in h.plays if isinstance(p, PlayUpdate) and "release_id" in p.changes]) == 2


async def test_an_answer_past_its_length_on_the_record_is_not_taken(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Live In Paris A1, 2026-12-25): Careless Whisper at 450 s, 427 s on the record."""
    caplog.set_level(logging.INFO)
    # B1 Song 4 is 50 s on the record: a position of 120 s in it is not this record's song 4
    late = {**metadata_for(4), "audd_timecode": "02:00"}  # no length from the service
    h = make_harness(durations={1: 60.0}, records=FakeRecords(RECORD), audd_script=[late, PLAYING])
    await h.play(1, 60)
    assert "Song 4" not in [m["title"] for m in h.published]
    assert h.engine.passage.metadata["title"] == "Song 1"
    assert any("past its length on your records (50s)" in m for m in _messages(caplog))


async def test_an_answer_within_its_length_on_the_record_is_taken(make_harness: Any) -> None:
    within = {**metadata_for(4), "audd_timecode": "00:40", "duration_seconds": 130.0}
    h = make_harness(durations={1: 60.0}, records=FakeRecords(RECORD), audd_script=[within])
    await h.play(4, 30)
    assert h.engine.passage.metadata["title"] == "Song 4"


async def test_an_answer_past_the_record_length_within_the_services_edit_is_taken(
    make_harness: Any,
) -> None:
    # Everything She Wants: 506 s on the record, Shazam's 557 s edit named it at 534 s
    longer = {**metadata_for(4), "audd_timecode": "02:00", "duration_seconds": 130.0}
    h = make_harness(durations={1: 60.0}, records=FakeRecords(RECORD), audd_script=[longer])
    await h.play(4, 30)
    assert h.engine.passage.metadata["title"] == "Song 4"


async def test_a_doubted_name_is_confirmed_by_the_next_track_without_a_gap(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression (Live In Paris A1, 2026-12-25): named once, checks unanswered, A2 followed."""
    caplog.set_level(logging.INFO)
    h = make_harness(
        durations={1: 60.0, 2: 40.0},
        records=FakeRecords(RECORD),
        check_predictions=True,
        audd_script=[PLAYING, None, PLAYING, PLAYING],  # one check fits song 1's 60 s
    )
    await h.play(1, 60)
    first = h.engine.passage
    assert first.title_doubted
    assert not any(p == first.id for _, p in h.references())  # not learned while in doubt
    await h.play(2, 40)  # no gap: a soft boundary at song 1's end
    assert h.engine.passage is not first
    assert h.engine.passage.metadata["title"] == "Song 2"
    assert any(p == first.id for _, p in h.references())
    assert any("is confirmed by the record's order" in m for m in _messages(caplog))


async def test_an_answer_the_stored_plays_never_heard_does_not_replace_the_prediction(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # Bee Gees D5 2026-12-26: Shazam named D3 (learned minutes before) three times; the lookups of
    # this passage found D3 0 times: the predicted D5 stays shown
    caplog.set_level(logging.INFO)
    h = make_harness(
        audd_known={1, 3},
        durations={1: 60.0, 3: 30.0},
        records=FakeRecords(RECORD),
        check_predictions=True,
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    h.audd_script = [metadata_for(1)] * 4  # another track of the side, learned, never heard here
    await h.play(2, 40)
    assert any("LOCAL EVIDENCE" in r.getMessage() for r in caplog.records)
    assert h.published[-1]["title"] == "Song 2"
    assert h.engine.passage is not None
    assert h.engine.passage.prediction is not None


async def test_a_few_accidental_votes_do_not_make_an_answer_heard(
    make_harness: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # NKC Sings With The Trio B2 2026-12-29: Shazam named B1 Lonely One (one recording of B1+B2);
    # the lookups of B2 gave B1's start 1 accidental vote after 5 lookups, 2 after 10-15, 3 after
    # 30: at the second check the answer was taken and B2 joined to B1
    caplog.set_level(logging.INFO)

    def with_accidental_votes(evidence: Any, track_id: int | None, *args: Any) -> Any:
        best = evidence_best(evidence, track_id, *args)
        if track_id != 1 or (best is not None and best.votes >= 3):
            return best
        return Coherence(1, "elsewhere", 3, 3, 1, 0.0, 1)  # 3 accidental votes, as live

    monkeypatch.setattr(song_module, "evidence_best", with_accidental_votes)
    h = make_harness(
        audd_known={1, 3},
        durations={1: 60.0, 3: 30.0},
        records=FakeRecords(RECORD),
        check_predictions=True,
    )
    await h.play(1, 60)
    await h.quiet(GAP)
    h.audd_script = [metadata_for(1)] * 4
    await h.play(2, 40)
    assert any("LOCAL EVIDENCE" in r.getMessage() for r in caplog.records)
    assert h.published[-1]["title"] == "Song 2"


async def test_a_length_check_naming_the_records_next_track_once_ends_the_song(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # Live In Paris side A: a length check that names the record's next track once is enough (a
    # second agreeing answer came a minute later, the next song's start learned under the old name)
    caplog.set_level(logging.INFO)
    no_length = [SIDE_A[0], replace(SIDE_A[1], duration_seconds=None), SIDE_A[2]]
    h = make_harness(records=FakeRecords(no_length), check_predictions=True)
    following = {**metadata_for(3), "audd_timecode": "00:10"}  # A3 follows A2 on the record
    named = {**metadata_for(2), "audd_timecode": "00:24"}
    h.audd_script = [named, {**named, "audd_timecode": "00:54"}, following, *[None] * 10]
    await h.play(2, 95)
    await h.play(3, 60)
    assert any("No length known for Artist 2 - Song 2" in r.getMessage() for r in caplog.records)
    assert any("one answer is enough" in r.getMessage() for r in caplog.records)
    assert h.published[-1]["title"] == "Song 3"


async def test_a_prediction_check_hearing_the_previous_songs_tail_keeps_the_prediction(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # Live In Paris B4 2026-12-23: after the soft boundary the first sample held Lady Marmalade's
    # last seconds, at its length on the record; it re-opened that song for a minute
    caplog.set_level(logging.INFO)
    h = make_harness(
        audd_known={1, 2},
        durations={1: 60.0, 2: 40.0},
        records=FakeRecords(RECORD),
        check_predictions=True,
    )
    await h.play(1, 30)
    tail = {**metadata_for(1), "audd_timecode": "01:00"}  # 60 s: A1's length on the record
    h.audd_script = [PLAYING, tail, PLAYING, PLAYING]  # the title check of A1, then A2's check
    await h.play(1, 30, start=30)
    await h.play(2, 40)  # no gap: a soft boundary at A1's end
    assert any("previous song's last seconds" in r.getMessage() for r in caplog.records)
    assert h.published[-1]["title"] == "Song 2"


async def test_the_records_length_replaces_the_check_for_a_song_with_no_length(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # More Dirty Dancing 2026-12-29: Shazam gave no length for B5 Trot The Fox, so a check was set
    # up at its identification; the record's 2:04 that came a moment later was not taken, and B6
    # (no gap) played two minutes under B5's name
    caplog.set_level(logging.INFO)
    h = make_harness(records=FakeRecords(RECORD), check_predictions=True)
    h.audd_script = [{**metadata_for(1), "audd_timecode": "00:24"}, PLAYING, *[PLAYING] * 6]
    await h.play(1, 60)
    await h.play(2, 40)  # no gap
    assert any("No length known for Artist 1 - Song 1" in r.getMessage() for r in caplog.records)
    assert any("Expected end of Artist 1 - Song 1 at 60s" in r.getMessage() for r in caplog.records)
    assert any("Track boundary (no gap)" in r.getMessage() for r in caplog.records)
    assert h.published[-1]["title"] == "Song 2"


# one record holds song 1 twice (a reprise): A2 after A1, and B1 opening side B
REPRISE = [
    _track(0, "A1", 3, 30.0),
    _track(1, "A2", 1, 60.0),
    _track(2, "B1", 1, 60.0),
    _track(3, "B2", 4, 50.0),
]


def _positions(h: Harness) -> list[str | None]:
    return [p.position for p in h.plays if isinstance(p, PlayRecord)]


async def test_a_song_twice_on_one_record_is_placed_by_the_play_order(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # More Dirty Dancing 2026-12-29: the instrumental is A1 and B8; B8 after B7 was shown as A1
    # and kept on Played without a place (two places: none chosen)
    caplog.set_level(logging.INFO)
    h = make_harness(audd_known={1, 3}, records=FakeRecords(REPRISE))
    await h.play(3, 30)
    await h.quiet(GAP)
    await h.play(1, 40)
    await h.quiet(GAP)
    assert any("Reported the record's names: A2" in r.getMessage() for r in caplog.records)
    assert _positions(h) == ["A1", "A2"]


async def test_a_song_twice_on_one_record_opening_a_side_is_that_sides_first_track(
    make_harness: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    h = make_harness(audd_known={1}, records=FakeRecords(REPRISE))
    h.audd_script = [{**metadata_for(1), "audd_timecode": "00:24"}]  # from the song's start
    await h.play(1, 40)  # the stream starts with it: a side just started
    await h.quiet(GAP)
    assert any("Reported the record's names: B1" in r.getMessage() for r in caplog.records)
    assert _positions(h) == ["B1"]
