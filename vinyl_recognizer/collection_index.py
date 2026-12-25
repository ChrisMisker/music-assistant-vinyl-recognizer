"""
CollectionIndex: the collection's tracks by act and by title words, for the lenient fallbacks.

MA-independent. A recognized track on none of the records by its exact title (the usual case
when the guesser runs) was looked up twice more over the whole collection, in Python, row by row
(CollectionStore.spelled_tracks, title_only_tracks): 15k tracks took ~280 ms on the Mac, seconds
on an HA Green, holding the GIL against the event loop and allocating enough to start
collections. The index is built once (from one read of the tables, in a worker thread) and
answers with dictionary lookups; the store drops it when the collection changes.

It keeps per track only what the fallbacks compare: its act (key and credited parts, shared
between the tracks of one artist line), its core title words, its title and its length. It also
keeps the records whose tracklist was not read yet, by their act: a tracklist is read when a song
by that act plays (CollectionStore.untracked_by_artist, catalog rule against library sweeps).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .name_keys import ArtistKeys, core_words, make_artist_keys, same_act

if TYPE_CHECKING:
    from collections.abc import Iterable


# the record artist Discogs gives a compilation of several acts
COMPILATION_KEYS = frozenset({"various", "various artists"})


@dataclass(frozen=True, slots=True)
class IndexedTrack:
    """One collection track as the index keeps it."""

    release_id: int
    track_index: int
    title: str
    duration_seconds: float | None
    act: ArtistKeys


def _act_keys(act: ArtistKeys) -> list[str]:
    """Return the index entries of an act: its key and each credited part (same_act's rules)."""
    if not act.key:
        return []  # an empty artist line is the same act as nothing
    return [f"k:{act.key}", *(f"p:{part}" for part in act.parts)]


class CollectionIndex:
    """The collection's tracks by act and by core title words (see the module docstring)."""

    def __init__(
        self,
        rows: Iterable[tuple[int, int, str, str, float | None, str]],
        untracked: Iterable[tuple[int, str]] = (),
    ) -> None:
        """
        Index rows of (release id, track index, track artist, title, length, record artist).

        The rows come in collection order (release id, track index): answers keep it. untracked:
        (release id, record artist) of the records without a tracklist yet, newest first.
        """
        acts: dict[str, ArtistKeys] = {}
        self.tracks: list[IndexedTrack] = []
        self._by_act: dict[str, list[int]] = defaultdict(list)  # track artist only
        self._by_core: dict[tuple[str, ...], list[int]] = defaultdict(list)
        self._acts: set[str] = set()  # every act credited on a track or a record
        for release_id, track_index, artist, title, length, record_artist in rows:
            act = acts.get(artist)
            if act is None:
                act = acts[artist] = make_artist_keys(artist)
            number = len(self.tracks)
            self.tracks.append(
                IndexedTrack(
                    int(release_id),
                    int(track_index),
                    str(title),
                    float(length) if length is not None else None,
                    act,
                )
            )
            for key in _act_keys(act):
                self._by_act[key].append(number)
                self._acts.add(key)
            record_act = acts.get(record_artist)
            if record_act is None:
                record_act = acts[record_artist] = make_artist_keys(record_artist)
            self._acts.update(_act_keys(record_act))
            self._by_core[core_words(str(title))].append(number)
        self._untracked: list[tuple[int, ArtistKeys]] = []
        self._untracked_by_act: dict[str, list[int]] = defaultdict(list)
        self.untracked_compilations: list[int] = []  # Discogs credits them to "Various"
        for release_id, record_artist in untracked:
            act = acts.get(record_artist)
            if act is None:
                act = acts[record_artist] = make_artist_keys(record_artist)
            if act.key in COMPILATION_KEYS:
                self.untracked_compilations.append(int(release_id))
                continue
            for key in _act_keys(act):
                self._untracked_by_act[key].append(len(self._untracked))
                self._acts.add(key)
            self._untracked.append((int(release_id), act))

    def by_act(self, act: ArtistKeys) -> list[IndexedTrack]:
        """Return the tracks credited to this act (same_artist), in collection order."""
        numbers = {number for key in _act_keys(act) for number in self._by_act.get(key, ())}
        found = [self.tracks[number] for number in sorted(numbers)]
        return [track for track in found if same_act(track.act, act)]

    def untracked_by_act(self, act: ArtistKeys) -> list[int]:
        """Return the records by this act (same_artist) whose tracklist is not read, newest first."""
        numbers = {n for key in _act_keys(act) for n in self._untracked_by_act.get(key, ())}
        return [
            self._untracked[n][0] for n in sorted(numbers) if same_act(self._untracked[n][1], act)
        ]

    def has_act(self, act: ArtistKeys) -> bool:
        """Return whether any track or record in the collection credits this act."""
        return any(key in self._acts for key in _act_keys(act))

    def by_core_words(self, words: tuple[str, ...]) -> list[IndexedTrack]:
        """Return the tracks whose title has these core words, in collection order."""
        return [self.tracks[number] for number in self._by_core.get(words, ())]
