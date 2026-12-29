"""The collection's index for the lenient fallbacks, and the name keys behind it (0.3)."""

from __future__ import annotations

import ast
import asyncio
import inspect
import textwrap
from typing import TYPE_CHECKING

from vinyl_recognizer import collection as collection_module
from vinyl_recognizer.collection import CollectionStore, RecordLookup
from vinyl_recognizer.collection_index import CollectionIndex
from vinyl_recognizer.database import FingerprintDatabase
from vinyl_recognizer.discogs import CollectionItem, DiscogsRelease, DiscogsTrack
from vinyl_recognizer.name_keys import artist_keys, make_title_keys, similar_keys, title_keys

if TYPE_CHECKING:
    from pathlib import Path


def _release(
    release_id: int, artist: str, *tracks: tuple[str, str, str, float | None]
) -> DiscogsRelease:
    return DiscogsRelease(
        release_id=release_id,
        title=f"Release {release_id}",
        artist=artist,
        year=1980,
        formats=("Vinyl", "LP"),
        cover_url=None,
        tracks=tuple(DiscogsTrack(p, p[:1], a, t, d) for p, a, t, d in tracks),
    )


def _store(db_path: Path) -> CollectionStore:
    store = CollectionStore(FingerprintDatabase(db_path))
    store.save_tracklist_of_new(
        _release(
            1,
            "Dire Straits",
            ("A1", "Dire Straits", "Romeo & Juliet", 360.0),
            ("A2", "Dire Straits", "Private Investigations", 405.0),
        )
    )
    store.save_tracklist_of_new(
        _release(2, "Various", ("A1", "David Johnson", "I Write The Songs", 230.0))
    )
    return store


def test_the_fallbacks_answer_from_the_index(db_path: Path) -> None:
    store = _store(db_path)
    assert [t.title for t in store.find_tracks("Dire Straits", "Romeo and Juliet")] == [
        "Romeo & Juliet"
    ]
    karaoke = store.find_tracks("Pocket Songs Karaoke", "I Write the Songs", 228.0)
    assert [(t.release_id, t.position) for t in karaoke] == [(2, "A1")]
    # another act's track with the same title: not when the act is in the collection elsewhere
    assert store.find_tracks("Dire Straits", "I Write The Songs") == []


def test_a_track_credited_to_the_leaders_band_is_found_by_the_leader(db_path: Path) -> None:
    store = CollectionStore(FingerprintDatabase(db_path))
    store.save_tracklist_of_new(
        _release(
            3,
            "The Nat King Cole Trio",
            ("B3", "The Nat King Cole Trio", "I Know That You Know", 144.0),
        )
    )
    # the leader has a record of his own too, so the fallback for an act on no record stays shut
    store.save_tracklist_of_new(
        _release(4, "Nat King Cole", ("A1", "Nat King Cole", "Pretend", 160.0))
    )
    found = store.find_tracks('Nat "King" Cole', "I Know That You Know")
    assert [(t.release_id, t.position) for t in found] == [(3, "B3")]
    # nor when both lengths are known and differ
    assert store.find_tracks("Someone", "I Write The Songs", 300.0) == []


def test_the_index_follows_every_change_of_the_collection(db_path: Path) -> None:
    store = _store(db_path)
    other = CollectionStore(store._db)
    assert other.find_tracks("Mark Knopfler", "Going Home") == []
    first = other.collection_index()
    assert other.collection_index() is first  # kept while nothing changes
    store.save_tracklist_of_new(
        _release(3, "Mark Knopfler", ("B1", "Mark Knopfler", "Going Home (Theme)", 301.0))
    )
    assert [t.position for t in other.find_tracks("Mark Knopfler", "Going Home: Theme", 300.0)] == [
        "B1"
    ]
    assert other.collection_index() is not first


# writes that leave what the index keeps (tracks, their artists, titles, lengths, record artists)
_NOT_INDEXED_WRITES = {"mark_tracklist_missing": "only the time a tracklist was read"}


def test_every_write_of_the_collection_drops_the_index() -> None:
    """A CollectionStore method that writes discogs_tracks/discogs_releases drops the index."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(CollectionStore)))
    writers = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name in _NOT_INDEXED_WRITES:
            continue
        source = ast.unparse(node)
        upper = source.upper()
        if any(
            f"{verb} {table}" in upper
            for verb in ("INTO", "DELETE FROM", "UPDATE")
            for table in ("DISCOGS_TRACKS", "DISCOGS_RELEASES")
        ):
            writers.append(node.name)
            assert "_forget_index()" in source or "self.save_tracklist(" in source, node.name
    assert {"save_tracklist", "replace_collection", "clear", "merge_own_record"} <= set(writers)


def test_a_record_lookup_filters_a_tracklist_off_the_event_loop(db_path: Path) -> None:
    store = _store(db_path)
    lookup = RecordLookup(store, None, asyncio.to_thread)
    found = asyncio.run(lookup.on_record(1, "Romeo and Juliet"))
    assert [t.position for t in found] == ["A1"]


def test_name_keys_are_shared_and_compare_as_the_strings() -> None:
    assert title_keys("Romeo & Juliet") is title_keys("Romeo & Juliet")
    assert make_title_keys("Romeo & Juliet") == title_keys("Romeo & Juliet")
    assert similar_keys(title_keys("Father Figure - Live"), title_keys("Father Figure"))
    assert collection_module.same_artist("The Love Unlimited Orchestra", "Love Unlimited Orchestra")
    assert artist_keys("") == artist_keys("")
    assert not collection_module.same_artist("", "")


def test_an_index_of_an_empty_collection_answers_nothing() -> None:
    index = CollectionIndex([])
    assert index.by_act(artist_keys("Anyone")) == []
    assert not index.has_act(artist_keys("Anyone"))
    assert index.by_core_words(("song",)) == []


def test_a_collection_read_that_changes_nothing_keeps_the_index(db_path: Path) -> None:
    """Issue #5: the re-read for a track on none of the records mostly changes nothing."""
    store = _store(db_path)

    def item(release_id: int, artist: str) -> CollectionItem:
        return CollectionItem(release_id, f"Release {release_id}", artist, 1980, (), None, None)

    items = [item(1, "Dire Straits"), item(2, "Various")]
    first = store.collection_index()
    store.replace_collection(items)
    assert store.collection_index() is first  # same records, same artists
    store.replace_collection([item(1, "Mark Knopfler"), item(2, "Various")])
    second = store.collection_index()
    assert second is not first  # an artist changed
    store.replace_collection([item(1, "Mark Knopfler")])
    assert store.collection_index() is not second  # a record removed
