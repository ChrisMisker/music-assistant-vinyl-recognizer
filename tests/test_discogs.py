"""Discogs parsing tests on synthetic JSON (no network)."""

from __future__ import annotations

import pytest

from vinyl_recognizer.discogs import (
    clean_name,
    join_artists,
    parse_collection_item,
    parse_discogs_link,
    parse_duration,
    parse_release,
    side_of,
)

RELEASE = {
    "id": 123,
    "title": "Songs For A Rainy Day",
    "year": 1979,
    "artists": [{"name": "Various", "anv": "", "join": ""}],
    "formats": [{"name": "Vinyl", "qty": "2", "descriptions": ["LP", "Compilation"]}],
    "images": [
        {"type": "secondary", "uri": "https://example.invalid/back.jpg"},
        {"type": "primary", "uri": "https://example.invalid/front.jpg"},
    ],
    "tracklist": [
        {"type_": "heading", "position": "", "title": "Side One", "duration": ""},
        {
            "type_": "track",
            "position": "A1",
            "title": "First Song",
            "duration": "3:45",
            "artists": [
                {"name": "Singer (2)", "anv": "", "join": "&"},
                {"name": "Band", "anv": "", "join": ""},
            ],
        },
        {"type_": "track", "position": "A2", "title": "Second Song", "duration": ""},
        {
            "type_": "index",
            "position": "B1",
            "title": "Suite",
            "duration": "",
            "sub_tracks": [
                {"type_": "track", "position": "B1a", "title": "Part One", "duration": "2:00"},
                {"type_": "track", "position": "B1b", "title": "Part Two", "duration": "1:02:03"},
            ],
        },
    ],
}


def test_names_and_durations() -> None:
    """Disambiguation suffixes go; durations parse; odd ones are None."""
    assert clean_name("Nirvana (2)") == "Nirvana"
    assert clean_name("Blink-182") == "Blink-182"
    assert parse_duration("3:45") == 225
    assert parse_duration("1:02:03") == 3723
    assert parse_duration("") is None
    assert parse_duration("3'45") is None


def test_sides() -> None:
    """Vinyl positions give their side; numbered and CD-style positions give none."""
    assert side_of("A1") == "A"
    assert side_of("c3a") == "C"
    assert side_of("4") == ""
    assert side_of("CD1-3") == ""


def test_join_artists() -> None:
    """Join words between credited artists are kept, commas stay commas, ANV wins."""
    assert join_artists([{"name": "A", "join": "&"}, {"name": "B (3)", "join": ""}]) == "A & B"
    assert join_artists(
        [{"name": "A", "join": ","}, {"name": "B", "join": "Feat."}, {"name": "C"}]
    ) == ("A, B Feat. C")
    assert join_artists([{"name": "Prince", "anv": "The Artist"}]) == "The Artist"
    assert join_artists(None) == ""


def test_parse_release() -> None:
    """Headings are skipped, index tracks give their sub tracks, track artists override."""
    release = parse_release(RELEASE)
    assert release.release_id == 123
    assert release.artist == "Various"
    assert release.formats == ("Vinyl", "LP", "Compilation")
    assert release.cover_url == "https://example.invalid/front.jpg"
    assert [t.position for t in release.tracks] == ["A1", "A2", "B1a", "B1b"]
    first, second, part_one, _ = release.tracks
    assert (first.artist, first.title, first.side, first.duration_seconds) == (
        "Singer & Band",
        "First Song",
        "A",
        225,
    )
    assert (second.artist, second.duration_seconds) == ("Various", None)
    assert (part_one.side, part_one.title) == ("B", "Part One")


def test_parse_collection_item() -> None:
    """A collection entry has no tracklist, only the basics and when it was added."""
    item = parse_collection_item(
        {
            "id": 9,
            "date_added": "2026-11-01T10:00:00-08:00",
            "basic_information": {
                "id": 9,
                "title": "Album",
                "year": 0,
                "artists": [{"name": "Artist (4)", "join": ""}],
                "formats": [{"name": "Vinyl", "descriptions": ["LP", "Album"]}],
                "cover_image": "https://example.invalid/c.jpg",
            },
        }
    )
    assert (item.release_id, item.artist, item.year, item.formats) == (
        9,
        "Artist",
        None,
        ("Vinyl", "LP", "Album"),
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "https://www.discogs.com/release/1806468-Nat-King-Cole-The-Greatest-Of",
            ("release", 1806468),
        ),
        ("https://www.discogs.com/nl/release/123-Various-Hits?srsltid=x", ("release", 123)),
        ("www.discogs.com/master/45-Various-Hits", ("master", 45)),
        ("https://www.discogs.com/Percy-Sledge-Best-Of/release/7", ("release", 7)),
        ("https://www.discogs.com/sell/release/88", ("release", 88)),
        ("  [r123] ", ("release", 123)),
        ("m45", ("master", 45)),
        ("https://example.com/release/123", None),
        ("https://www.discogs.com/artist/1-Someone", None),
        ("123", None),
        ("", None),
    ],
)
def test_parse_discogs_link(text: str, expected: tuple[str, int] | None) -> None:
    assert parse_discogs_link(text) == expected
