"""
List the recordings per record: which record (and side) each recording holds, newest first.

Reads every recording folder in debug-recordings/: the tracks its session logs identified (or its
checked truth.json), placed on the records of a collection snapshot (default: the newest
fingerprints.sqlite3 fetched with the recordings), else on the record a guess found, else under the
artist heard most. Writes a markdown overview (default debug-recordings/regression/
recordings-by-record.md) and prints the newest recording per record, so a test can cover every
record we have, and shows which records have only old recordings (before --recent).

    uv run python scripts/recordings_by_record.py [--db PATH] [--recent 2026-12-10] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vinyl_recognizer.collection import CollectionStore, CollectionTrack
from vinyl_recognizer.database import FingerprintDatabase

ROOT = Path(__file__).resolve().parent.parent / "debug-recordings"
IDENTIFIED = re.compile(r"\] Identified (.+?) via \w+ after")
SESSION = re.compile(r"Recording the input of session (\S+)")
GUESS = re.compile(r"RECORD GUESS \(\w+\): .*? -> \S+ on (.+?) \[\d+")
NAMES: dict[str, str] = {}  # one spelling per artist (Nat "King" Cole / Nat King Cole)
SOURCES = {"0DoATiHt": "CAST_PRO-1 line-in", "zoJ9W_mY": "Lenco", "vban": "VBAN"}


@dataclass
class Folder:
    """One recording folder and what it holds."""

    name: str
    source: str = "?"
    titles: list[str] = field(default_factory=list)
    checked: bool = False
    records: dict[str, set[str]] = field(default_factory=dict)  # record -> sides


def _source(session: str) -> str:
    for key, name in SOURCES.items():
        if key in session:
            return name
    return session.split("://", 1)[0]


def _read(folder: Path) -> Folder:
    found = Folder(folder.name)
    guesses: Counter[str] = Counter()
    for log in sorted(folder.glob("*.log")):
        text = log.read_text(errors="replace")
        if match := SESSION.search(text):
            found.source = _source(match.group(1))
        found.titles += IDENTIFIED.findall(text)
        guesses.update(GUESS.findall(text))
    truth = folder / "truth.json"
    if truth.exists():
        data = json.loads(truth.read_text())
        if data.get("checked"):
            found.checked = True
            found.titles = [s["title"] for se in data["sessions"] for s in se["songs"]]
    if guesses:
        found.records["guess: " + guesses.most_common(1)[0][0]] = set()
    return found


def _release(track: CollectionTrack) -> str:
    return f"{track.release_artist} - {track.release_title}"


def _found(store: CollectionStore, name: str) -> list[CollectionTrack]:
    artist, _, title = name.partition(" - ")
    return store.find_tracks(artist, title)


def _place(folder: Folder, store: CollectionStore) -> None:
    per_release: dict[str, set[str]] = defaultdict(set)
    hits: Counter[str] = Counter()
    artists: Counter[str] = Counter()
    for name in folder.titles:
        artist, _, title = name.partition(" - ")
        artists[artist] += 1
        for track in store.find_tracks(artist, title):
            record = f"{track.release_artist} - {track.release_title}"
            hits[record] += 1
            per_release[record].add(re.sub(r"\d.*", "", track.position) or "?")
    own = {r: per_release[r] for r, n in hits.items() if n >= 2 or len(hits) == 1}
    # a record whose heard tracks another record with more of them holds too is not this one
    # (Faith's Father Figure and One More Try on a side of Live In Paris)
    tracks = {
        r: {n for n in folder.titles if any(_release(t) == r for t in _found(store, n))}
        for r in own
    }
    own = {
        r: sides
        for r, sides in own.items()
        if not any(o != r and tracks[r] < tracks[o] for o in own)
    }
    if own:
        folder.records = own  # the user's records beat a guess
    elif not folder.records and artists:
        artist = artists.most_common(1)[0][0]
        key = re.sub(r"^the |[\"'“”]", "", artist.casefold()).strip()
        folder.records[f"not in the collection: {NAMES.setdefault(key, artist)}"] = set()


def main() -> None:
    """Write the overview and print the newest recording per record."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(_measure_env()["MEASURE_COLLECTION"]),
        help="a database with the collection and its tracklists (default: measure.sh's; since "
        "0.2.6 a fresh copy holds only the tracklists read so far)",
    )
    parser.add_argument("--recent", default="2026-12-10", help="older recordings count as old")
    parser.add_argument("--out", type=Path, default=ROOT / "regression" / "recordings-by-record.md")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "db.sqlite3"
        shutil.copy(args.db, copy)  # read-only use of a copy: the snapshot stays as fetched
        store = CollectionStore(FingerprintDatabase(copy))
        folders = [_read(f) for f in sorted(ROOT.glob("2026*")) if any(f.glob("*.log"))]
        for folder in folders:
            _place(folder, store)
    recent = args.recent.replace("-", "")
    by_record: dict[str, list[Folder]] = defaultdict(list)
    for folder in folders:
        for record in folder.records:
            by_record[record].append(folder)
    lines = [
        "# Recordings per record",
        "",
        (
            f"Made by scripts/recordings_by_record.py from {len(folders)} folders; collection "
            f"{args.db.parent.name}. Old = newest recording before {args.recent}. The newest "
            "recording per record: latest-per-record.txt (a --library list for the replays)."
        ),
        "",
    ]
    rows = []
    for record, items in by_record.items():
        items.sort(key=lambda f: f.name, reverse=True)
        newest = items[0]
        sides = sorted(set().union(*(f.records[record] for f in items)) - {"?"})
        rows.append((newest.name < recent, record, newest, sides, items))
    rows.sort(key=lambda r: (r[0], r[1].startswith(("guess", "not in")), r[1].casefold()))
    for old, record, newest, sides, items in rows:
        tag = "OLD" if old else "ok "
        truth = "truth" if newest.checked else "no truth"
        print(f"{tag} {newest.name:22} {newest.source:18} {truth:8} {record} {' '.join(sides)}")
        lines.append(f"## {record}{'  (OLD)' if old else ''}")
        lines.append("")
        for f in items:
            side = " ".join(sorted(f.records[record] - {"?"}))
            check = "checked truth" if f.checked else "no truth"
            lines.append(f"- {f.name}  {f.source}  sides {side or '?'}  {check}")
        lines.append("")
    lines += _problem_cases({f.name: f for f in folders})
    args.out.write_text("\n".join(lines))
    latest = args.out.with_name("latest-per-record.txt")
    latest.write_text("".join(f"{ROOT / r[2].name}\n" for r in rows if not r[0]))
    print(f"\n{len(rows)} records; written to {args.out} and {latest.name}")


def _measure_env() -> dict[str, str]:
    lines = (ROOT.parent / ".measure.env").read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line)


def _problem_cases(folders: dict[str, Folder]) -> list[str]:
    """Return the overview of the measure.sh case sets: the recordings of known problems."""
    env = _measure_env()
    cards = Path(env["MEASURE_LIBRARY_CASES"]).with_name("RULE-CARDS.md")
    rules: dict[str, list[str]] = defaultdict(list)
    for row in cards.read_text().splitlines() if cards.exists() else []:
        cells = [c.strip() for c in row.split("|")]
        for name in re.findall(r"2026\d{4}-\d{6}", row) if len(cells) > 2 else []:
            rules[name].append(cells[1])
    lines = ["# Problem recordings (measure.sh case sets)", ""]
    for key, title in (
        ("MEASURE_LIBRARY_CASES", "Case library: the incident that made a rule"),
        ("MEASURE_RECORD_CASES", "Record cases: record context (Discogs)"),
    ):
        lines += [f"## {title}", ""]
        for name in Path(env[key]).read_text().split():
            folder = folders.get(Path(name).name)
            record = ", ".join(folder.records) if folder else "?"
            why = ", ".join(dict.fromkeys(rules.get(Path(name).name, [])))
            lines.append(f"- {Path(name).name}  {record}" + (f"  (rules: {why})" if why else ""))
        lines.append("")
    return lines


if __name__ == "__main__":
    main()
