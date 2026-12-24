"""
Records from the play history: the order a track was played in before.

When a recognized track is on none of the user's records (no Discogs, or a record that is not in
it) and on no guessed record either, the side it was played on last time becomes a record of its
own: the plays of one source in a row, each recognized, at most HISTORY_RUN_GAP_SECONDS apart (a
side change or a pause ends it), and none cut short before them (a needle lifted or moved:
history.CUT_SHORT; 0.3, 2026-12-24). The engine's record context then predicts the next track from
it exactly as from a guessed record (guess.py): CollectionTrack.guessed, so a prediction is
confirmed by a recognition (a local hit, or a service check), never by its length alone, and
nothing is renamed backwards from it. It is not a record: nothing of it is stored as a play's
record or shown as one (CollectionTrack.from_history).

Measured 2026-12-24 on the plays of 12-10..12-23 (479 plays, replayed in order): the track that
followed last time came next again in 149 of 158 predictions; the wrong ones were mostly one song
in two parts (a quiet moment, joined since) and a track on two records. Record guessing via
MusicBrainz found about a third of the records Discogs knew (docs/measurements/
2026-12-24-discogs-truth): records it does not know (compilations, budget pressings) are the
point of this.

MA-independent. find() queries SQLite (call it through a thread offload); the other methods
answer from the records found, in memory.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING

from .collection import CollectionTrack, similar_title
from .database import track_key
from .history import CUT_SHORT

if TYPE_CHECKING:
    from .database import FingerprintDatabase

HISTORY_RUN_GAP_SECONDS = 30.0  # plays further apart are not one side
HISTORY_WINDOW_SECONDS = 3 * 3600.0  # plays read around the one found: one side is shorter
HISTORY_RECORDS_KEPT = 8  # records found, kept for the engine's later questions about them
HISTORY_SIDE = "H"  # the one side of a record from the play history


class PlayedRecords:
    """The sides of the play history that a track was played on (see module doc)."""

    def __init__(self, db: FingerprintDatabase) -> None:
        """Read the plays from db."""
        self._db = db
        self._records: OrderedDict[int, tuple[CollectionTrack, ...]] = OrderedDict()

    # --- blocking: call through a thread offload --------------------------------------------

    def find(self, artist: str, title: str) -> list[CollectionTrack]:
        """
        Return the track on the side it was played on last time, or nothing.

        Nothing when it was never played, or played alone (no track before or after it).
        """
        key = track_key({"artist": artist, "title": title})
        with self._db.transaction() as conn:
            anchor = conn.execute(
                "SELECT p.id, p.started_at, p.track_id FROM plays p JOIN tracks t ON t.id = "
                "p.track_id WHERE t.track_key=? ORDER BY p.started_at DESC LIMIT 1",
                (key,),
            ).fetchone()
            if anchor is None:
                return []
            rows = conn.execute(
                "SELECT p.id, p.started_at, p.seconds, p.track_id, p.artist, p.title, p.album, "
                "p.artwork, p.source, json_extract(t.metadata_json, ?), "
                "json_extract(p.details_json, ?) FROM plays p LEFT JOIN "
                "tracks t ON t.id = p.track_id WHERE p.started_at BETWEEN ? AND ? "
                "ORDER BY p.started_at",
                (
                    "$.duration_seconds",  # the learned length (a measured one once adopted)
                    f"$.{CUT_SHORT}",  # stopped before the song's end: the side ends after it
                    anchor[1] - HISTORY_WINDOW_SECONDS,
                    anchor[1] + HISTORY_WINDOW_SECONDS,
                ),
            ).fetchall()
        side = _side(rows, anchor[0])
        if len(side) < 2:
            return []
        release_id = -int(side[0][0])  # never a Discogs or MusicBrainz id
        tracks = tuple(_track(release_id, index, row) for index, row in enumerate(side))
        self._records[release_id] = tracks
        self._records.move_to_end(release_id)
        while len(self._records) > HISTORY_RECORDS_KEPT:
            self._records.popitem(last=False)
        # its last play up to the one found (a song in parts is one track, its first part)
        anchor_index = max(
            i for i, row in enumerate(side) if row[3] == anchor[2] and row[1] <= anchor[1]
        )
        return [tracks[anchor_index]]

    # --- in memory: what the engine asks about a record found (RecordLookup) -----------------

    def has(self, release_id: int) -> bool:
        """Return whether a release is a side of the play history found here."""
        return release_id in self._records

    def following(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the track played after it on that side."""
        tracks = self._records.get(track.release_id, ())
        return tracks[track.track_index + 1] if track.track_index + 1 < len(tracks) else None

    def preceding(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the track played before it on that side."""
        tracks = self._records.get(track.release_id, ())
        return tracks[track.track_index - 1] if 0 < track.track_index < len(tracks) else None

    def track_at(self, release_id: int, position: str) -> CollectionTrack | None:
        """Return the track at a position of that side."""
        return next((t for t in self._records.get(release_id, ()) if t.position == position), None)

    def on_record(self, release_id: int, title: str) -> list[CollectionTrack]:
        """Return the tracks of that side with a similar title."""
        return [t for t in self._records.get(release_id, ()) if similar_title(t.title, title)]

    def for_display(self, track: CollectionTrack) -> CollectionTrack | None:
        """Return the track as played then."""
        tracks = self._records.get(track.release_id, ())
        return tracks[track.track_index] if track.track_index < len(tracks) else None


Row = tuple[
    int,
    float,
    float,
    int | None,
    str | None,
    str | None,
    str | None,
    str | None,
    str | None,
    object,
    object,
]


def _side(rows: list[Row], anchor_id: int) -> list[Row]:
    """Return the plays in a row around the anchor: one source, recognized, close together."""
    at = next(i for i, row in enumerate(rows) if row[0] == anchor_id)
    source = rows[at][8]
    same = [row for row in rows if row[8] == source]
    at = next(i for i, row in enumerate(same) if row[0] == anchor_id)

    def close(earlier: Row, later: Row) -> bool:
        # a play cut short (a needle lifted or moved) says nothing about what came next
        return not earlier[10] and later[1] - (earlier[1] + earlier[2]) <= HISTORY_RUN_GAP_SECONDS

    first = at
    while first > 0 and same[first - 1][3] is not None and close(same[first - 1], same[first]):
        first -= 1
    last = at
    while (
        last + 1 < len(same) and same[last + 1][3] is not None and close(same[last], same[last + 1])
    ):
        last += 1
    side: list[Row] = []
    for row in same[first : last + 1]:
        if side and side[-1][3] == row[3]:
            continue  # one song in parts (a quiet moment): one track
        side.append(row)
    return side


def _track(release_id: int, index: int, row: Row) -> CollectionTrack:
    length = row[9]
    return CollectionTrack(
        release_id=release_id,
        release_title=row[6] or "",
        release_artist="",
        year=None,
        cover_url=row[7],
        track_index=index,
        position=f"{HISTORY_SIDE}{index + 1}",
        side=HISTORY_SIDE,
        artist=row[4] or "",
        title=row[5] or "",
        duration_seconds=float(length) if isinstance(length, int | float) and length > 0 else None,
        guessed=True,
        from_history=True,
    )
