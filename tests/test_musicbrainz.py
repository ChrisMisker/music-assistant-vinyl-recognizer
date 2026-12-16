"""MusicBrainz: parsing its answers, and finding records for a run of heard tracks."""

from __future__ import annotations

import logging
from typing import Any

from vinyl_recognizer.discogs import DiscogsRelease, DiscogsTrack
from vinyl_recognizer.guess import MusicBrainzFinder, RecordGuesser
from vinyl_recognizer.musicbrainz import (
    MUSICBRAINZ_ID_BASE,
    Placement,
    is_musicbrainz_number,
    parse_mbid,
    parse_placements,
    parse_release,
    release_number,
)

LOG = logging.getLogger("test.musicbrainz")
VINYL_LP = "a1b2c3d4-0000-4000-8000-000000000001"
CD_LP = "a1b2c3d4-0000-4000-8000-000000000002"
OTHER = "a1b2c3d4-0000-4000-8000-000000000003"


def test_release_numbers_stay_apart_from_discogs_and_own_records() -> None:
    number = release_number(VINYL_LP)
    assert number >= MUSICBRAINZ_ID_BASE
    assert number < 2**53  # exact in JavaScript (the page)
    assert is_musicbrainz_number(number)
    assert not is_musicbrainz_number(40_000_000)  # a Discogs release
    assert release_number(VINYL_LP) != release_number(CD_LP)


def test_parse_placements_of_a_recording_search() -> None:
    data = {
        "recordings": [
            {
                "title": "Operator",
                "releases": [
                    {
                        "id": VINYL_LP,
                        "release-group": {"id": "g1"},
                        "media": [
                            {
                                "position": 1,
                                "format": '12" Vinyl',
                                "track-offset": 1,
                                "track": [{"number": "A2"}],
                            },
                        ],
                    },
                    {"id": OTHER, "media": [{"position": 2, "format": "CD", "track": []}]},
                ],
            }
        ]
    }
    assert parse_placements(data) == [Placement(VINYL_LP, "g1", 1, 1, "A2", '12" Vinyl')]


def _medium(position: int, fmt: str, numbers: list[str], first_length: int | None = 200_000) -> Any:
    return {
        "position": position,
        "format": fmt,
        "tracks": [
            {"number": n, "title": f"Song {n}", "length": first_length if i == 0 else None}
            for i, n in enumerate(numbers)
        ],
    }


def test_parse_a_vinyl_release() -> None:
    record = parse_release(
        {
            "id": VINYL_LP,
            "title": "Life And Times",
            "date": "1973-01",
            "artist-credit": [{"name": "Jim Croce", "joinphrase": ""}],
            "cover-art-archive": {"front": True},
            "media": [_medium(1, '12" Vinyl', ["A1", "A2", "B1"])],
        }
    )
    assert record.release_id == release_number(VINYL_LP)
    assert (record.artist, record.title, record.year) == ("Jim Croce", "Life And Times", 1973)
    assert record.cover_url == f"https://coverartarchive.org/release/{VINYL_LP}/front-500"
    assert [(t.position, t.side) for t in record.tracks] == [("A1", "A"), ("A2", "A"), ("B1", "B")]
    assert record.tracks[0].duration_seconds == 200.0
    assert record.tracks[1].duration_seconds is None
    assert record.tracks[0].artist == "Jim Croce"


def test_parse_a_two_cd_release_keeps_each_disc_apart() -> None:
    record = parse_release(
        {
            "id": CD_LP,
            "title": "Hits",
            "artist-credit": [{"name": "A", "joinphrase": " & "}, {"name": "B"}],
            "media": [_medium(1, "CD", ["1", "2"]), _medium(2, "CD", ["1"])],
        }
    )
    assert record.artist == "A & B"
    assert record.cover_url is None
    assert record.year is None
    assert [(t.position, t.side) for t in record.tracks] == [
        ("1-1", "1"),
        ("1-2", "1"),
        ("2-1", "2"),
    ]


def test_parse_mbid_from_an_address() -> None:
    assert parse_mbid(f"https://musicbrainz.org/release/{VINYL_LP}") == VINYL_LP
    assert parse_mbid(f"musicbrainz.org/release/{VINYL_LP.upper()}/discids") == VINYL_LP
    assert parse_mbid(f"https://musicbrainz.org/release-group/{VINYL_LP}") is None
    assert parse_mbid("https://www.discogs.com/release/123") is None


class FakeMusicBrainz:
    """Recording places and releases for three songs; counts requests."""

    def __init__(self) -> None:
        """Two editions of one album have songs 1 and 2 in a row; another record has them apart."""
        self.requests: list[str] = []
        both = [(VINYL_LP, '12" Vinyl'), (CD_LP, "CD")]
        self.places = {
            "Song One": [
                Placement(r, "album", 1, 0, "A1" if "Vinyl" in f else "1", f) for r, f in both
            ]
            + [Placement(OTHER, "best", 1, 0, "A1", '12" Vinyl')],
            "Song Two": [
                Placement(r, "album", 1, 1, "A2" if "Vinyl" in f else "2", f) for r, f in both
            ]
            + [Placement(OTHER, "best", 1, 4, "B1", '12" Vinyl')],
        }

    async def placements(self, artist: str, title: str) -> list[Placement]:
        """Return where the song is."""
        self.requests.append(f"search {artist} - {title}")
        return self.places.get(title, [])

    async def release(self, release: int | str) -> DiscogsRelease:
        """Return the vinyl album (songs one, two, three on side A)."""
        self.requests.append(f"release {release}")
        return DiscogsRelease(
            release_id=release_number(str(release)),
            title="The Album",
            artist="Act",
            year=1970,
            formats=('12" Vinyl',),
            cover_url=None,
            tracks=tuple(
                DiscogsTrack(f"A{i}", "A", "Act", t, 180.0)
                for i, t in enumerate(("Song One", "Song Two", "Song Three"), 1)
            ),
        )


async def test_musicbrainz_finds_the_album_with_the_tracks_in_a_row() -> None:
    client = FakeMusicBrainz()
    finder = MusicBrainzFinder(client)  # type: ignore[arg-type]
    found = await finder.find([("Act", "Song One"), ("Act", "Song Two")])
    # one album (two editions: the vinyl one is read), not the record with the songs apart
    assert [(f.release.release_id, f.popularity) for f in found] == [(release_number(VINYL_LP), 2)]
    assert client.requests == [
        "search Act - Song One",
        "search Act - Song Two",
        f"release {VINYL_LP}",
    ]
    # a later search reuses the searches of tracks already heard
    await finder.find([("Act", "Song One"), ("Act", "Song Two")])
    assert client.requests[3:] == [f"release {VINYL_LP}"]


async def test_the_guesser_works_with_musicbrainz() -> None:
    client = FakeMusicBrainz()
    ready: list[int] = []
    guesser = RecordGuesser(MusicBrainzFinder(client), LOG, on_ready=lambda: ready.append(1))  # type: ignore[arg-type]
    assert guesser.source == "MusicBrainz"
    guesser.heard_track("Act", "Song One")
    guesser.heard_track("Act", "Song Two")
    assert guesser._task is not None
    await guesser._task
    assert ready == [1]
    (current,) = guesser.lookup("Act", "Song Two")
    assert (current.position, current.guessed) == ("A2", True)
    following = guesser.following(current)
    assert following is not None
    assert following.title == "Song Three"
