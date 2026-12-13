"""
Store old database copies of the recordings compactly, and restore them for a replay.

A recording's start copy ``<start>_db.sqlite3`` (~430 MB) becomes ``<start>_db.sqlite3.zst`` plus
``<start>_db.sqlite3.zst.json`` ({"base": path or null, "sha256", "size"}). Per day the first copy is
compressed whole (the base, ~190 MB); the day's other copies are zstd patches against it
(``--patch-from``): 46 KB to ~35 MB each, measured 2026-12-13. Nothing is lost: an original is
deleted only after its compact form restored to the same sha256.

Usage:
    uv run python scripts/db_copies.py compact [--before YYYYmmdd] [--dry-run]
    uv run python scripts/db_copies.py restore <path/to/x_db.sqlite3> <dest>

Replays call ``restore`` (replay_recording.py, midtrack_test.py). Needs the ``zstd`` command.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

DEFAULT_RECORDINGS = Path(__file__).resolve().parent.parent / "debug-recordings"
ZSTD = ["zstd", "-q", "-3", "-T0", "--long=31", "-f"]
SUFFIX = ".zst"


def packed_path(db: Path) -> Path:
    """Return where the compact form of a database copy lives."""
    return db.with_name(db.name + SUFFIX)


def _meta_path(packed: Path) -> Path:
    return packed.with_name(packed.name + ".json")


def exists(db: Path) -> bool:
    """Return whether a database copy exists, whole or compact."""
    return db.exists() or packed_path(db).exists()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _root(packed: Path) -> Path:
    return packed.parent.parent  # <recordings>/<folder>/<file>


def _decode(packed: Path, dest: Path, base_original: Path | None) -> None:
    patch = [f"--patch-from={base_original}"] if base_original is not None else []
    subprocess.run([*ZSTD, "-d", *patch, str(packed), "-o", str(dest)], check=True)  # noqa: S603 - own paths


def restore(db: Path, dest: Path) -> bool:
    """Copy a database copy (whole or compact) to dest; False when there is none."""
    if db.exists():
        shutil.copyfile(db, dest)
        return True
    packed = packed_path(db)
    if not packed.exists():
        return False
    meta = json.loads(_meta_path(packed).read_text())
    if meta["base"] is None:
        _decode(packed, dest, None)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.sqlite3"
            if not restore(_root(packed) / meta["base"], base):
                msg = f"base {meta['base']} of {db} is missing"
                raise FileNotFoundError(msg)
            _decode(packed, dest, base)
    if _sha256(dest) != meta["sha256"]:
        msg = f"restored {db} does not match its sha256"
        raise ValueError(msg)
    return True


def _pack(db: Path, base: Path | None, base_rel: str | None) -> int:
    """Write db's compact form (a patch against base when given), verify it; return its size."""
    packed = packed_path(db)
    patch = [f"--patch-from={base}"] if base is not None else []
    subprocess.run([*ZSTD, *patch, str(db), "-o", str(packed)], check=True)  # noqa: S603 - own paths
    sha = _sha256(db)
    with tempfile.TemporaryDirectory() as tmp:
        check = Path(tmp) / "check.sqlite3"
        _decode(packed, check, base)
        if _sha256(check) != sha:
            packed.unlink()
            msg = f"{db}: the compact form does not restore it; original kept"
            raise ValueError(msg)
    _meta_path(packed).write_text(
        json.dumps({"base": base_rel, "sha256": sha, "size": db.stat().st_size}) + "\n"
    )
    return packed.stat().st_size


def _wal_in_use(db: Path) -> bool:
    wal = db.with_name(db.name + "-wal")
    return wal.exists() and wal.stat().st_size > 0


def compact(recordings: Path, before: str, *, dry_run: bool) -> None:
    """Compact every start copy of a recording that started before the given day."""
    days: dict[str, list[Path]] = defaultdict(list)
    for db in sorted(recordings.glob("[0-9]*-[0-9]*/*_db.sqlite3")):
        if db.name[:8] < before:
            days[db.name[:8]].append(db)
    total_before = total_after = 0
    for day, copies in sorted(days.items()):
        copies.sort(key=lambda p: (p.name, str(p)))
        usable = [db for db in copies if not _wal_in_use(db)]
        for db in sorted(set(copies) - set(usable)):
            print(f"  skipped {db.relative_to(recordings)}: its -wal file is not empty")
        if not usable:
            continue
        base_db = usable[0]
        base_rel = str(base_db.relative_to(recordings))
        print(f"{day}: {len(usable)} copies, base {base_rel}")
        if dry_run:
            continue
        sizes = []
        sizes.append(_pack(base_db, None, None))
        sizes.extend(_pack(db, base_db, base_rel) for db in usable[1:])
        day_before = sum(db.stat().st_size for db in usable)
        for db in [*usable[1:], base_db]:  # every form verified: drop the originals
            for side in (db.with_name(db.name + "-shm"), db.with_name(db.name + "-wal")):
                side.unlink(missing_ok=True)
            db.unlink()
        total_before += day_before
        total_after += sum(sizes)
        print(f"   {day_before / 1e9:.1f} GB -> {sum(sizes) / 1e9:.2f} GB")
    if not dry_run:
        print(
            f"done: {total_before / 1e9:.1f} GB of copies now take {total_after / 1e9:.1f} GB "
            "(clones counted once per file before; check the free space with df)"
        )


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("compact")
    c.add_argument("--recordings", type=Path, default=DEFAULT_RECORDINGS)
    week_ago = (datetime.now() - timedelta(days=7)).strftime("%Y%m%d")  # noqa: DTZ005
    c.add_argument("--before", default=week_ago, help="YYYYmmdd (default: a week ago)")
    c.add_argument("--dry-run", action="store_true")
    r = sub.add_parser("restore")
    r.add_argument("db", type=Path)
    r.add_argument("dest", type=Path)
    args = parser.parse_args()
    if shutil.which("zstd") is None:
        sys.exit("needs the zstd command (brew install zstd)")
    if args.command == "compact":
        compact(args.recordings, args.before, dry_run=args.dry_run)
    elif not restore(args.db, args.dest):
        sys.exit(f"no copy of {args.db}")


if __name__ == "__main__":
    main()
