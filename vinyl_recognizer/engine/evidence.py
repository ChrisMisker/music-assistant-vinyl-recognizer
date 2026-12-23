"""
Evidence: facts from fingerprints, no decisions.

Votes per (track, reference play) and per song position across a passage's lookups
(TimelineEvidence), and the votes one lookup gives.
"""

from __future__ import annotations

import threading
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from ..fingerprints import DENSITY_DIVISOR, PANAKO_FRAME_SECONDS, Fingerprints, density_subset
from . import rules

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from contextlib import AbstractContextManager

    from ..database import MatchRow


@dataclass(frozen=True)
class Coherence:
    """The strongest time-consistent cluster of evidence in a passage."""

    track_id: int
    reference_passage_id: str
    votes: int  # distinct hashes at (about) one time shift
    lookups: int  # lookups that contributed to them
    latest_votes: int  # of which found by the newest lookup
    shift_seconds: float  # reference passage time minus this passage's time
    ordinary_votes: int = 0  # of the votes, those from ordinary (not only dense) fingerprints


@dataclass(frozen=True)
class SongPosition:
    """Where the song started in this passage, from evidence against positioned plays."""

    start_seconds: float  # passage time of the song start
    votes: int  # distinct (play, hash) pairs at (about) this song start
    lookups: int
    rival_votes: int  # the strongest cluster more than POSITION_RIVAL_SECONDS away

    @property
    def decisive(self) -> bool:
        """Return whether this position is strong and clearly ahead of any other."""
        return (
            self.votes >= rules.RELIABLE_POSITION_VOTES
            and self.lookups >= rules.CONFIRMATIONS_REQUIRED
            and self.votes >= rules.POSITION_LEAD_FACTOR * self.rival_votes
        )


# Evidence work the engine runs in a worker thread (named functions: the loop watcher times them
# by name, and tests/conftest.py checks that they never run on the event loop).
def evidence_add(  # noqa: PLR0913, PLR0917 - positional for run_blocking
    evidence: TimelineEvidence,
    query: Fingerprints,
    rows: list[MatchRow],
    start: float,
    new_lookup: bool,  # noqa: FBT001 - positional for run_blocking
    dense: bool,  # noqa: FBT001
) -> None:
    """Add one lookup to the evidence (see TimelineEvidence.add)."""
    evidence.add(query, rows, start, new_lookup=new_lookup, dense=dense)


def evidence_best(
    evidence: TimelineEvidence, track_id: int | None, min_ordinary: int, large: int | None
) -> Coherence | None:
    """Return the strongest cluster (see TimelineEvidence.best)."""
    return evidence.best(track_id, min_ordinary, large)


def other_tracks(rows: list[MatchRow], exclude: int, limit: int) -> list[int]:
    """Return the tracks with the most shared-hash rows in a lookup, apart from exclude."""
    counts = Counter(row.track_id for row in rows if row.track_id != exclude)
    return [track_id for track_id, _ in counts.most_common(limit)]


def same_audio_votes(
    first: list[tuple[float, Fingerprints]],
    second: list[tuple[float, Fingerprints]],
    window_seconds: float,
    frame_seconds: float,
) -> int:
    """
    Return how many distinct hashes two plays share at one time shift (the same music).

    Each list holds (window end, fingerprints) in its own passage's time. A hash's time is its
    window's start plus its position; overlapping windows repeat a hash at the same time, so a
    hash counts once per shift. Shifts are binned (UNCONFIRMED_SHIFT_BIN_SECONDS) and the best
    two adjacent bins count together.
    """
    times: dict[str, set[float]] = {}
    for end, hashes in first:
        for fingerprint_hash, positions in hashes.items():
            times.setdefault(fingerprint_hash, set()).update(
                end - window_seconds + position * frame_seconds for position in positions
            )
    bins: dict[int, set[str]] = {}
    for end, hashes in second:
        for fingerprint_hash, positions in hashes.items():
            for earlier in times.get(fingerprint_hash, ()):
                for position in positions:
                    shift = earlier - (end - window_seconds + position * frame_seconds)
                    bins.setdefault(round(shift / rules.UNCONFIRMED_SHIFT_BIN_SECONDS), set()).add(
                        fingerprint_hash
                    )
    return max(
        (len(hashes | bins.get(index + 1, set())) for index, hashes in bins.items()), default=0
    )


def evidence_release(evidence: TimelineEvidence, windows: list[tuple[float, Fingerprints]]) -> None:
    """Free a closed passage's evidence and lookup fingerprints (see TimelineEvidence.release)."""
    evidence.release()
    while windows:
        windows.pop()


def evidence_position(
    evidence: TimelineEvidence,
    track_id: int,
    song_starts: dict[str, Any],
    near: float | None,
    tolerance: float,
) -> tuple[SongPosition | None, int]:
    """Return the strongest song start and, with near, the votes of the one near it."""
    position = evidence.song_start(track_id, song_starts)
    support = evidence.votes_near(track_id, song_starts, near, tolerance) if near is not None else 0
    return position, support


# One shift bin of one play: its hashes, each followed by the lookups that saw it there as a bit
# mask (bit n = lookup n): (hash, mask, hash, mask, ...). A tuple of strings and ints, not a dict:
# Python's garbage collector stops tracking such a tuple, while it walks every dict on every full
# collection. A long unknown passage holds ~1 bin per shared hash (57,000 after 53 lookups of the
# Bee Gees live side, 2026-11-26): as dicts they made a full collection ~2x as slow (0.39 s
# stall on the HA Blue, 2026-11-25). Nearly every bin holds a single hash, so a scan is cheap.
Bin = tuple[str | int, ...]


def _with_lookup(seen: Bin | None, fp_hash: str, bit: int) -> Bin:
    """Return the bin with fp_hash marked as seen by the lookup of bit."""
    if seen is None:
        return (fp_hash, bit)
    for index in range(0, len(seen), 2):
        if seen[index] == fp_hash:
            return (*seen[: index + 1], cast("int", seen[index + 1]) | bit, *seen[index + 2 :])
    return (*seen, fp_hash, bit)


def _bin_pairs(seen: Bin) -> Iterator[tuple[str, int]]:
    """Yield (hash, lookups mask) of one bin."""
    return zip(
        cast("tuple[str, ...]", seen[0::2]), cast("tuple[int, ...]", seen[1::2]), strict=True
    )


def _passes(entry: tuple[int, int, int, int, int], min_ordinary: int, large: int | None) -> bool:
    """Return whether a counted cluster passes the filter (enough ordinary votes, or large)."""
    return entry[3] >= min_ordinary or (large is not None and entry[0] >= large)


def _strongest_center(
    counted: dict[int, tuple[int, int, int, int, int]],
    min_ordinary: int,
    large: int | None,
    centers: Iterable[int] | None = None,
    current: int | None = None,
) -> int | None:
    """
    Return the strongest cluster's center that passes the filter, the lowest center on a tie.

    With centers, only those and the current best are compared: enough when only those centers
    were recounted, because a cluster's counts only grow (see TimelineEvidence._count).
    """
    best = current
    best_rank = (*counted[current][:2], -current) if current is not None else (-1, -1, 0)
    for center in counted if centers is None else centers:
        entry = counted[center]
        if not _passes(entry, min_ordinary, large):
            continue
        rank = (entry[0], entry[1], -center)
        if rank > best_rank:
            best, best_rank = center, rank
    return best


class TimelineEvidence:
    """
    Add the shared hashes of every lookup of a passage up by (track, reference passage, shift).

    The shift of one shared hash is its time in the reference passage (window offset + stored
    position) minus its time in this passage (window start + query position). A real replay of
    the same audio keeps one shift; accidental collisions scatter.
    """

    def __init__(
        self,
        frame_seconds: float = PANAKO_FRAME_SECONDS,
        timed: Callable[[str], AbstractContextManager[None]] | None = None,
    ) -> None:
        """Start empty; frame_seconds is the duration of one fingerprint position step."""
        self.frame_seconds = frame_seconds
        # optional timing of this pure-Python work, which runs on the event loop
        self._timed = timed or (lambda _label: nullcontext())
        # the engine runs this work in a worker thread (it took up to ~90 ms on the HA Blue on
        # the event loop, 2026-11-25); the lock keeps two calls from interleaving
        self._lock = threading.Lock()
        self.lookups = 0
        # (track_id, reference passage) -> shift bin -> its hashes and the lookups that saw them
        # (see Bin): plain ints and tuples, not small sets or dicts that Python's garbage
        # collector must walk (full collections of ~0.5-0.9 s on the HA Blue, 2026-11-25)
        self._bins: dict[tuple[int, str], dict[int, Bin]] = {}
        # hashes only a dense (fast start) window holds, not an ordinary one
        self._dense_only: set[str] = set()
        # hashes of ordinary (not dense) lookups: one of them turning dense-only later would
        # change clusters counted before (never with real fingerprints: a safety net)
        self._ordinary_seen: set[str] = set()
        # Counted clusters per play and center: (votes, lookups, latest votes, ordinary votes,
        # lookup counted at), and the bins changed since. best() runs on the event loop after
        # every lookup; recounting every cluster each time grew to ~1 s on the HA Blue for a long
        # unknown passage (2026-11-24). A changed bin only changes the clusters around it.
        self._counted: dict[tuple[int, str], dict[int, tuple[int, int, int, int, int]]] = {}
        self._changed: dict[tuple[int, str], set[int]] = {}
        # per play and filter (min_ordinary, large): the center of its strongest cluster (None:
        # none passes), valid until the play is recounted; and the plays in a stable order
        self._play_best: dict[tuple[int, str], dict[tuple[int, int | None], int | None]] = {}
        self._order: list[tuple[int, str]] | None = None

    def add(
        self,
        query: Fingerprints,
        rows: list[MatchRow],
        query_start_seconds: float,
        *,
        new_lookup: bool = True,
        dense: bool = False,
    ) -> None:
        """Add one lookup (or, with new_lookup=False, another phase of the same lookup)."""
        with self._lock, self._timed("evidence add"):
            self._add(query, rows, query_start_seconds, new_lookup=new_lookup, dense=dense)

    def _add(
        self,
        query: Fingerprints,
        rows: list[MatchRow],
        query_start_seconds: float,
        *,
        new_lookup: bool = True,
        dense: bool = False,
    ) -> None:
        """
        Add one lookup (or, with new_lookup=False, another phase of the same lookup).

        dense tells that the query was fingerprinted at fast start's higher density.
        """
        if new_lookup or self.lookups == 0:
            self.lookups += 1
        if dense:
            new_dense = (
                query.keys() - density_subset(query, DENSITY_DIVISOR).keys() - self._dense_only
            )
            self._dense_only.update(new_dense)
            if not new_dense.isdisjoint(self._ordinary_seen):
                self._forget_counts()  # ordinary votes counted before may have changed
            # otherwise a new dense-only hash occurs only in this lookup's rows, whose bins are
            # marked changed below: no need to recount every play (it was, every fast-start
            # lookup, the biggest cost of best() on the event loop, 2026-11-25)
        else:
            self._ordinary_seen.update(query.keys())
        bit = 1 << self.lookups
        for row in rows:
            for query_position in query.get(row.fingerprint_hash, ()):
                shift = (
                    row.passage_offset_seconds
                    + (row.position - query_position) * self.frame_seconds
                    - query_start_seconds
                )
                key = (row.track_id, row.passage_id)
                bins = self._bins.get(key)
                if bins is None:
                    bins = self._bins[key] = {}
                    self._order = None
                shift_bin = round(shift / rules.COHERENCE_BIN_SECONDS)
                self._changed.setdefault(key, set()).add(shift_bin)
                bins[shift_bin] = _with_lookup(bins.get(shift_bin), row.fingerprint_hash, bit)

    def release(self) -> None:
        """
        Drop everything, one play or hash at a time (call in a worker thread).

        Freeing the evidence of a long unknown passage in one go took 160-195 ms on the HA Blue,
        on the event loop when the passage closed (2026-12-05: the A3 boundary, 462 s unknown):
        harmless in a gap, audible after a soft boundary. One dict or set freed as a whole is
        one C call that keeps the GIL; popping items lets the event loop in between.
        """
        with self._lock:
            self._order = None
            for plays in (self._bins, self._counted, self._play_best, self._changed):
                while plays:
                    plays.popitem()
            for hashes in (self._dense_only, self._ordinary_seen):
                while hashes:
                    hashes.pop()

    def _forget_counts(self) -> None:
        self._counted.clear()
        self._play_best.clear()

    def best(
        self, track_id: int | None = None, min_ordinary: int = 0, large: int | None = None
    ) -> Coherence | None:
        """Return the strongest cluster (of one track if given), or None (see _best)."""
        with self._lock, self._timed("evidence best"):
            return self._best(track_id, min_ordinary, large)

    def _best(
        self, track_id: int | None = None, min_ordinary: int = 0, large: int | None = None
    ) -> Coherence | None:
        """
        Return the strongest cluster (of one track if given), or None.

        With min_ordinary, a cluster needs that many ordinary votes, unless it has at least
        large votes in total.
        """
        if self._order is None:
            self._order = sorted(self._bins)
        found: tuple[tuple[int, str], int, tuple[int, int, int, int, int]] | None = None
        for key in self._order:
            if track_id is not None and key[0] != track_id:
                continue
            counted = self._count(key[0], key[1], self._bins[key])
            choices = self._play_best.setdefault(key, {})
            if (min_ordinary, large) not in choices:
                choices[min_ordinary, large] = _strongest_center(counted, min_ordinary, large)
            center = choices[min_ordinary, large]
            if center is None:
                continue
            entry = counted[center]
            # the first strongest in (play, center) order wins, as when all were compared at once
            if found is None or entry[:2] > found[2][:2]:
                found = (key, center, entry)
        if found is None:
            return None
        (track, passage_id), center, (votes, lookups, latest, ordinary, counted_at) = found
        return Coherence(
            track,
            passage_id,
            votes,
            lookups,
            latest if counted_at == self.lookups else 0,
            center * rules.COHERENCE_BIN_SECONDS,
            ordinary,
        )

    def _count(
        self, track: int, passage_id: str, bins: dict[int, Bin]
    ) -> dict[int, tuple[int, int, int, int, int]]:
        """Return the clusters of one play per center, recounting only around changed bins."""
        key = (track, passage_id)
        counted = self._counted.get(key)
        if counted is None:
            counted, centers = {}, set(bins)
        else:
            changed = self._changed.get(key, set())
            centers = {
                center
                for shift_bin in changed
                for center in range(
                    shift_bin - rules.COHERENCE_BINS, shift_bin + rules.COHERENCE_BINS + 1
                )
                if center in bins
            }
        self._changed.pop(key, None)
        latest_bit = 1 << self.lookups
        dense_only = self._dense_only
        for center in centers:
            hashes: dict[str, int] = {}
            for index in range(center - rules.COHERENCE_BINS, center + rules.COHERENCE_BINS + 1):
                if (seen_bin := bins.get(index)) is not None:
                    for fp_hash, seen in _bin_pairs(seen_bin):
                        hashes[fp_hash] = hashes.get(fp_hash, 0) | seen
            union = 0
            latest = 0
            new_only = rules.COUNT_NEW_HASHES_ONLY
            for seen in hashes.values():
                union |= seen & -seen if new_only else seen  # the lookup that found it first
                if seen & latest_bit:
                    latest += 1
            counted[center] = (
                len(hashes),
                union.bit_count(),
                latest,
                sum(1 for fp_hash in hashes if fp_hash not in dense_only),
                self.lookups,
            )
        self._counted[key] = counted
        # Keep each filter's strongest center up to date from the recounted centers alone: a
        # cluster's votes, lookups and ordinary votes only grow (bins only gain hashes and later
        # lookup bits; a hash is dense-only by its value, and a change of that recounts all), so
        # no other center can overtake. Re-sorting every play's clusters after each lookup grew
        # with the passage: ~90 ms per lookup on the HA Blue after 5 min unknown (2026-12-05).
        if centers and (choices := self._play_best.get(key)):
            for (min_ordinary, large), current in choices.items():
                choices[min_ordinary, large] = _strongest_center(
                    counted, min_ordinary, large, centers, current
                )
        return counted

    def _song_start_clusters(
        self, track_id: int, song_starts: dict[str, Any]
    ) -> list[tuple[int, int, int]]:
        """Return (votes, lookups, song start bin) per song start of a track (positioned plays)."""
        merged: dict[int, dict[tuple[str, str], int]] = {}
        for (track, passage_id), bins in self._bins.items():
            start = song_starts.get(passage_id)
            if track != track_id or isinstance(start, bool) or not isinstance(start, int | float):
                continue
            offset = round(float(start) / rules.COHERENCE_BIN_SECONDS)
            for shift_bin, seen_bin in bins.items():
                target = merged.setdefault(offset - shift_bin, {})
                for fp_hash, seen in _bin_pairs(seen_bin):
                    target[passage_id, fp_hash] = target.get((passage_id, fp_hash), 0) | seen
        clusters: list[tuple[int, int, int]] = []
        for center in sorted(merged):
            votes: dict[tuple[str, str], int] = {}
            for index in range(center - rules.COHERENCE_BINS, center + rules.COHERENCE_BINS + 1):
                for key, seen in merged.get(index, {}).items():
                    votes[key] = votes.get(key, 0) | seen
            union = 0
            for seen in votes.values():
                union |= seen
            clusters.append((len(votes), union.bit_count(), center))
        return clusters

    def song_start(self, track_id: int, song_starts: dict[str, Any]) -> SongPosition | None:
        """Return the strongest song start of a track (see _song_start)."""
        with self._lock, self._timed("evidence position"):
            return self._song_start(track_id, song_starts)

    def _song_start(self, track_id: int, song_starts: dict[str, Any]) -> SongPosition | None:
        """
        Return the strongest song start of a track, from the plays with a stored song start.

        A shift maps a reference play onto this passage, so the song started at the reference
        play's song start minus the shift; plays without a stored start cannot say where the song
        is and are left out (their passage start is not the song start after a needle drop).
        """
        clusters = self._song_start_clusters(track_id, song_starts)
        if not clusters:
            return None
        votes_best, lookups, center = max(clusters)
        rival = max(
            (
                v
                for v, _, c in clusters
                if abs(c - center) * rules.COHERENCE_BIN_SECONDS > rules.POSITION_RIVAL_SECONDS
            ),
            default=0,
        )
        return SongPosition(center * rules.COHERENCE_BIN_SECONDS, votes_best, lookups, rival)

    def votes_near(
        self, track_id: int, song_starts: dict[str, Any], start_seconds: float, tolerance: float
    ) -> int:
        """Return the votes of the strongest song start within tolerance of start_seconds."""
        with self._lock, self._timed("evidence position"):
            return self._votes_near(track_id, song_starts, start_seconds, tolerance)

    def _votes_near(
        self, track_id: int, song_starts: dict[str, Any], start_seconds: float, tolerance: float
    ) -> int:
        return max(
            (
                v
                for v, _, c in self._song_start_clusters(track_id, song_starts)
                if abs(c * rules.COHERENCE_BIN_SECONDS - start_seconds) <= tolerance
            ),
            default=0,
        )

    def clear(self) -> None:
        """Drop all evidence (after an identification)."""
        with self._lock:
            self._clear()

    def _clear(self) -> None:
        self._bins.clear()
        self._dense_only.clear()
        self._ordinary_seen.clear()
        self._counted.clear()
        self._changed.clear()
        self._play_best.clear()
        self._order = None


def coherent_votes_required(lookups: int) -> float:
    """Return the votes a time-consistent cluster needs after this many lookups."""
    return max(
        rules.COHERENT_VOTES,
        rules.COHERENT_VOTES_BASE + lookups / rules.COHERENT_LOOKUPS_PER_EXTRA_VOTE,
    )
