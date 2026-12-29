"""
Name keys: how a title or an artist line is compared, computed once per name.

MA-independent. Comparing two names leniently (collection.similar_title, same_artist) needs
several normalized forms of each: its title key, its words compared leniently, its core words and
the words of its main title. Computing them took ~8 normalizations per comparison (43 us on the
Mac, about 0.5 ms on an HA Green), and a record's tracklist was compared track by track. Here
each form is computed once per name: title_keys and artist_keys keep the names seen recently
(a bounded cache), and a collection index (collection.CollectionIndex) keeps its own keys.
The comparisons on keys (similar_keys, close_keys, same_main_keys, same_act) give exactly the
answers of the comparisons on strings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from .database import artist_key, title_key

if TYPE_CHECKING:
    from collections.abc import Sequence

# names kept per cache: a record's tracklists, the guessed records and the names heard lately fit;
# a whole collection does not need to (its index keeps its own keys)
_CACHED_NAMES = 2048

_ARTIST_SPLIT = re.compile(r"\s*(?:&|,|\+|/|\b(?:and|feat|featuring|ft|with|vs|x)\b\.?)\s*")
_BRACKETED = re.compile(r"\([^()]*\)")
_FILLER_WORDS = frozenset({"the", "a", "an", "and"})
# a title that is the start of the other: "Could It Be" for "Could It Be I'm In Love"
_MIN_PREFIX_WORDS = 3
_WORD = re.compile(r"\w+")
# a word this long, or a title of this many words, may differ by one typo (see close_words)
_TYPO_MIN_LETTERS = 5
_TYPO_MIN_WORDS = 3
# where a subtitle starts: "Going Home: Theme Of The Local Hero", "Going Home (Theme From ...)"
_SUBTITLE = re.compile(r"\s*(?::|\(|\[|\s-\s)")
# a band named after its leader: "The Nat King Cole Trio", "Love Unlimited Orchestra" (2026-12-29)
_ENSEMBLE = r"(?:big band|trio|quartet|quintet|sextet|septet|octet|orchestra|band|singers|combo|group|ensemble)"
_LEADERS_BAND = re.compile(rf"\s+{_ENSEMBLE}$")
# "... And His Orchestra" credits no act of its own: Mantovani's is not Leon Young's
_ACCOMPANIMENT = re.compile(rf"^(?:his|her|their)\s+(?:\w+\s+)?{_ENSEMBLE}$")


def artist_parts(name: str) -> frozenset[str]:
    """Return the acts an artist line credits, normalized ("The" dropped, a leader's band also as the leader)."""
    # split before normalizing, which drops the commas ("Bing Crosby, David Bowie", 2026-12-17);
    # "The Love Unlimited Orchestra" and "Love Unlimited Orchestra": one act
    parts = (artist_key(part).removeprefix("the ") for part in _ARTIST_SPLIT.split(name.casefold()))
    acts = set()
    for part in parts:
        if not part or _ACCOMPANIMENT.match(part):
            continue
        acts.add(part)
        # the band also stands for its leader: Shazam's "Nat King Cole" is Discogs' "The Nat King
        # Cole Trio" (measured 2026-12-29: 10 learned names joined, all right; no cover joined)
        if leader := _LEADERS_BAND.sub("", part):
            acts.add(leader)
    return frozenset(acts)


def core_words(title: str) -> tuple[str, ...]:
    """Return a title's words without bracketed parts and "the/a/an/and"."""
    key = title_key(title)  # edition suffixes gone, " - Live" turned into "(live)"
    core = _BRACKETED.sub(" ", key)
    words = [w for w in core.replace("&", " and ").split() if w not in _FILLER_WORDS]
    return tuple(words or key.split())


def _loose_word(word: str) -> str:
    # a possessive or plural s ("Joe Turner's Blues", "The Sounds Of Silence"), then a dropped g
    # ("Walkin'", Discogs' "Lovin"): both sides lose them, so they compare equal
    if len(word) >= 4 and word.endswith("s"):  # "is", "us", "was" stay
        word = word[:-1]
    if len(word) >= 4 and word.endswith("ing"):  # "sing", "king" stay
        word = word[:-1]
    return word


def loose_words(title: str) -> tuple[str, ...]:
    """Return the core words compared leniently, any punctuation a word break ("Fair/Canticle")."""
    return tuple(_loose_word(w) for w in _WORD.findall(" ".join(core_words(title))))


def main_title(title: str) -> str:
    """Return a title without its subtitle (the part from ':', '(', '[' or ' - ' on)."""
    return _SUBTITLE.split(title.strip(), maxsplit=1)[0]


def _one_edit(a: str, b: str) -> bool:
    """Return whether a and b differ by one letter added, dropped, changed or swapped."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        return len(diff) == 1 or (
            len(diff) == 2  # two neighbours swapped
            and diff[1] == diff[0] + 1
            and a[diff[0]] == b[diff[1]]
            and a[diff[1]] == b[diff[0]]
        )
    short, long_ = sorted((a, b), key=len)
    return any(long_[:i] + long_[i + 1 :] == short for i in range(len(long_)))


def close_words(wa: Sequence[str], wb: Sequence[str]) -> bool:
    """
    Return whether two titles' loose words are the same apart from spelling.

    The words must be equal (or the same letters with other word breaks), except one word that
    may differ by one edit when it has 5+ letters or the title has 3+ words (collection.close_title).
    """
    if wa == wb:
        return bool(wa)
    if "".join(wa) == "".join(wb):
        # words joined or split: Shazam's "Wipe Out" is Discogs' "Wipeout", "Moonshadow" a
        # record's "Moon Shadow" (2026-12-29; no two different songs in the collection or in 491
        # service names collide this way)
        return True
    if len(wa) != len(wb):
        return False
    diff = [(x, y) for x, y in zip(wa, wb, strict=True) if x != y]
    if len(diff) != 1:
        return False
    x, y = diff[0]
    return (max(len(x), len(y)) >= _TYPO_MIN_LETTERS or len(wa) >= _TYPO_MIN_WORDS) and _one_edit(
        x, y
    )


@dataclass(frozen=True, slots=True)
class TitleKeys:
    """The forms of one title the lenient comparisons use."""

    key: str  # title_key: the exact identity, edition suffixes ignored
    words: tuple[str, ...]  # loose_words: spelling-tolerant comparison and title prefixes
    core: tuple[str, ...]  # core_words: another act's track with the same title
    main_words: tuple[str, ...]  # loose_words of the main title (= words without a subtitle)
    has_subtitle: bool


def make_title_keys(title: str) -> TitleKeys:
    """Return a title's keys, computed (not cached: for an index that keeps its own)."""
    words = loose_words(title)
    main = main_title(title)
    has_subtitle = main != title.strip()
    return TitleKeys(
        title_key(title),
        words,
        core_words(title),
        loose_words(main) if has_subtitle else words,
        has_subtitle,
    )


@lru_cache(maxsize=_CACHED_NAMES)
def title_keys(title: str) -> TitleKeys:
    """Return a title's keys (the names seen recently are kept)."""
    return make_title_keys(title)


def close_keys(a: TitleKeys, b: TitleKeys) -> bool:
    """Return whether two titles are the same apart from spelling (collection.close_title)."""
    return close_words(a.words, b.words)


def same_main_keys(a: TitleKeys, b: TitleKeys) -> bool:
    """Return whether two titles are one song with other subtitles (collection.same_main_title)."""
    return (a.has_subtitle or b.has_subtitle) and close_words(a.main_words, b.main_words)


def similar_keys(a: TitleKeys, b: TitleKeys) -> bool:
    """Return whether two titles name the same song, leniently (collection.similar_title)."""
    if a.key == b.key or close_keys(a, b) or same_main_keys(a, b):
        return True
    short, long_ = sorted((a.words, b.words), key=len)
    return len(short) >= _MIN_PREFIX_WORDS and long_[: len(short)] == short


@dataclass(frozen=True, slots=True)
class ArtistKeys:
    """The forms of one artist line the lenient comparison uses."""

    key: str  # artist_key
    parts: frozenset[str]  # artist_parts: the acts it credits


def make_artist_keys(name: str) -> ArtistKeys:
    """Return an artist line's keys, computed (not cached)."""
    return ArtistKeys(artist_key(name), artist_parts(name))


@lru_cache(maxsize=_CACHED_NAMES)
def artist_keys(name: str) -> ArtistKeys:
    """Return an artist line's keys (the names seen recently are kept)."""
    return make_artist_keys(name)


def same_act(a: ArtistKeys, b: ArtistKeys) -> bool:
    """Return whether two artist lines name the same act, leniently (collection.same_artist)."""
    if not a.key or not b.key:
        return False
    return a.key == b.key or not a.parts.isdisjoint(b.parts)
