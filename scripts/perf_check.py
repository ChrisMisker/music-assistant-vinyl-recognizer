"""
Time the provider's heavy work where it runs: inside the Music Assistant container.

    python3 perf_check.py [--db PATH] [--json]

Runs with the container's own Python against the installed provider (deploy-to-ma.sh does
this after installing). Measures, on 12 s of synthetic music in the real Sendspin format
(48 kHz, 2 ch, f32le):

- fingerprint 1/16 (lookups after 30 s, learning) and 1/4 (fast start), resampling included;
- the same 1/16 fingerprint and the AudD sample of a 96 kHz 24-bit line-in (the heaviest format
  MA may send since 2.11), and the level of one 1 s block in both formats: that runs on MA's
  event loop for every block;
- the AudD sample (WAV encoding with a speed correction);
- the Shazam signature of that sample (shazamio_core, computed locally; skipped if not installed);
- the longest time a 1 ms ticker thread waited for the GIL during that work (automatic garbage
  collection off): MA's event loop shares the GIL, and a wait > ~75 ms lets Sendspin put 100 ms
  of silence into the source;
- with --db: lookups of stored reference windows against the real database, READ-ONLY
  (sqlite mode=ro; nothing is written, no schema check or migration runs);
- a synthetic collection of COLLECTION_TRACKS tracks in a temporary database (never the real
  one): building the index of its lenient fallbacks, looking up a track on none of the records
  (the guesser's case) and matching a heard title against 16 found tracklists.

Prints one line per measurement and a WARN line for every budget it exceeds. Exits 0 either
way (a warning, not a failed deploy). Synthetic audio gives timing, never recognition results.
Runs at low priority (nice 15) and takes ~20-40 s on the HA Blue; deploy only when nothing plays.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import importlib
import json
import os
import sqlite3
import statistics
import sys
import tempfile
import threading
import time
from contextlib import closing, contextmanager
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

RATE = 48000
WINDOW_SECONDS = 12
RUNS = 5
LOOKUPS = 8
# Budgets for the HA Blue (ODROID-N2+), about 1.5x what it measured on 2026-11-26 (fingerprint
# 1/16 max 579 ms, 1/4 489 ms, AudD sample 65 ms, warm lookup 123 ms, GIL wait 6 ms). The GIL
# budget is absolute: MA's loop must never wait anywhere near Sendspin's ~75 ms. Lighter hardware
# (0.3, user 2026-12-23: an HA Green is ~1.5-2x slower than the Blue) must stay within it too, so
# what runs on or against the event loop has half that room here: GIL wait 35 ms, a level 20 ms.
# The collection budgets are provisional (Mac x 10) until the Blue has measured them.
COLLECTION_TRACKS = 15000  # a large Discogs collection: ~1250 records
BUDGETS_MS = {
    "fingerprint 1/16": 900.0,
    "fingerprint 1/4": 900.0,
    "audd sample": 150.0,
    # 96 kHz 24-bit line-in, HA Blue 2026-12-20: 591 / 219 ms, level 3.7 / 9.7 ms per block
    "fp 1/16 96k s24": 900.0,
    "audd 96k s24": 330.0,
    "level 1 s": 20.0,  # on MA's event loop, per block
    "level 1 s 96k s24": 20.0,
    "shazam signature": 500.0,  # async (Rust): it must not hold the GIL, see "gil wait"
    "lookup": 300.0,  # median
    "collection index": 2500.0,  # off the loop, once per collection change
    "track on no record": 30.0,  # median; worker thread
    "16 tracklists": 30.0,  # the guesser's matching, worker thread
    "gil wait": 35.0,
}


def _package() -> tuple[Any, Any, Any]:
    """Import the installed provider (in MA) or the local package (on the Mac)."""
    repo = Path(__file__).resolve().parent.parent if "__file__" in globals() else None
    if repo is not None and (repo / "vinyl_recognizer").is_dir():
        sys.path.append(str(repo))
    for base in ("music_assistant.providers.vinyl_recognizer", "vinyl_recognizer"):
        try:
            fingerprints = importlib.import_module(f"{base}.fingerprints")
            database = importlib.import_module(f"{base}.database")
            provider_version = _version(base)
        except ModuleNotFoundError:
            continue
        return fingerprints, database, provider_version
    msg = "vinyl_recognizer not found (run inside the MA container or the repo)"
    raise SystemExit(msg)


def _version(base: str) -> str:
    try:
        return str(importlib.import_module(f"{base}.provider").VERSION)
    except Exception:  # noqa: BLE001 - provider.py needs MA; the version is only informative
        return "?"


def synthetic_music(seconds: float, seed: int = 0, rate: int = RATE) -> np.ndarray:
    """
    Return deterministic music-like audio as stereo floats (frames x 2) at ``rate``.

    Chords that change every 0.5 s with harmonics, a decaying envelope per note and a little
    noise, so Panako finds about as many peaks as in real music (pure noise gives more).
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * rate)
    t = np.arange(n) / rate
    out = np.zeros(n)
    step = rate // 2
    for start in range(0, n, step):
        seg = slice(start, min(n, start + step))
        local = t[seg] - t[start]
        envelope = np.exp(-3.0 * local)
        for _ in range(3):
            f0 = 110.0 * 2 ** (rng.integers(0, 36) / 12)
            for harmonic in range(1, 6):
                out[seg] += envelope * np.sin(2 * np.pi * f0 * harmonic * local) / harmonic
    out += rng.normal(0, 0.02, n)
    out *= 0.25 / np.max(np.abs(out))
    return np.repeat(out[:, None], 2, axis=1)


def as_s24le(stereo: np.ndarray) -> bytes:
    """Encode floats as packed little-endian 24-bit PCM (3 bytes a sample)."""
    ints = np.rint(stereo.reshape(-1) * 8388607).astype("<i4")
    packed: bytes = ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    return packed


class GilTicker:
    """A thread that sleeps 1 ms in a loop and records its longest extra wait."""

    def __init__(self) -> None:
        """Prepare the thread (started by running())."""
        self.worst = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        last = time.perf_counter()
        while not self._stop.is_set():
            time.sleep(0.001)
            now = time.perf_counter()
            self.worst = max(self.worst, now - last - 0.001)
            last = now

    @contextmanager
    def running(self) -> Iterator[GilTicker]:
        """
        Tick while the block runs, without Python's automatic garbage collection.

        A full collection of this test process (~150k objects, ~140 ms on the HA Blue) stops every
        thread and would be counted as our work; when it comes depends on the process's history,
        not on the code under test (2026-12-04: it appeared once audalign's 48k objects were gone).
        In MA the full collection runs in a silence (quiet_gc.py), and it is timed apart there.
        """
        gc.collect()
        gc.disable()
        self._thread.start()
        try:
            yield self
        finally:
            self._stop.set()
            self._thread.join()
            gc.enable()


def timed(func: Callable[[], Any], runs: int) -> list[float]:
    """Return the duration in ms of each run."""
    durations = []
    for _ in range(runs):
        start = time.perf_counter()
        func()
        durations.append((time.perf_counter() - start) * 1000)
    return durations


def read_only_database(database: Any, path: Path) -> Any:
    """Return a FingerprintDatabase on path that can only read (no schema init, no writes)."""

    class ReadOnly(database.FingerprintDatabase):  # type: ignore[misc]
        def __init__(self, db_path: Path) -> None:
            self.path = db_path

        @contextmanager
        def _transaction(self) -> Iterator[sqlite3.Connection]:
            uri = f"file:{self.path}?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=30)) as db:
                yield db

    return ReadOnly(path)


def stored_windows(path: Path, count: int) -> list[dict[str, list[int]]]:
    """Return `count` stored reference windows spread over the database, as lookup queries."""
    uri = f"file:{path}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=30)) as db:
        ids = [int(r[0]) for r in db.execute("SELECT id FROM reference_windows ORDER BY id")]
        if not ids:
            return []
        picks = [ids[i * len(ids) // count] for i in range(count)]
        queries = []
        for ref in picks:
            query: dict[str, list[int]] = {}
            for fp_hash, position in db.execute(
                "SELECT fingerprint_hash, position FROM landmarks WHERE reference_id=?", (ref,)
            ):
                query.setdefault(str(fp_hash), []).append(int(position))
            queries.append(query)
        return queries


def _synthetic_release(discogs: Any, release_id: int, artist: str, titles: list[str]) -> Any:
    return discogs.DiscogsRelease(
        release_id,
        f"Record {release_id}",
        artist,
        1980,
        ("LP",),
        None,
        tuple(
            discogs.DiscogsTrack(
                f"{'AB'[i * 2 // len(titles)]}{i + 1}",
                "AB"[i * 2 // len(titles)],
                artist,
                t,
                180.0 + i,
            )
            for i, t in enumerate(titles)
        ),
    )


def collection_work(database: Any, folder: Path) -> dict[str, tuple[Callable[[], Any], int]]:
    """
    Fill a temporary database with a synthetic collection; return the work to time.

    Made before the GIL ticker starts (filling it is test setup): the timed work is building the
    fallbacks' index, a track on none of the records, and the guesser's matching of 16 tracklists.
    """
    base = database.__name__.rsplit(".", 1)[0]
    collection = importlib.import_module(f"{base}.collection")
    discogs = importlib.import_module(f"{base}.discogs")
    guess = importlib.import_module(f"{base}.guess")
    words = [f"word{n}" for n in range(400)]
    store = collection.CollectionStore(database.FingerprintDatabase(folder / "collection.sqlite3"))
    per_record = 12
    for record in range(COLLECTION_TRACKS // per_record):
        titles = [
            " ".join(words[(record * 7 + i * 13 + k) % len(words)] for k in range(3))
            for i in range(per_record)
        ]
        store.save_tracklist_of_new(
            _synthetic_release(discogs, record + 1, f"Artist {record % 700}", titles)
        )
    found = [
        guess._record_tracks(  # noqa: SLF001 - the guesser's own conversion
            _synthetic_release(
                discogs, 90000 + n, "Found", [f"Found Title {n} {i} Of Sixteen" for i in range(15)]
            )
        )
        for n in range(16)
    ]
    unknown = iter(range(10**6))

    def build() -> None:
        store._forget_index()  # noqa: SLF001 - time a fresh build
        store.collection_index()

    def track_on_no_record() -> None:
        n = next(unknown)
        store.find_tracks(f"Somebody {n}", f"Not On Any Record {n}", 200.0)

    def match() -> None:
        for tracks in found:
            guess.placements(tracks, ["Found Title 3 4 Of Sixteen"])

    return {
        "collection index": (build, 3),
        "track on no record": (track_on_no_record, 20),
        "16 tracklists": (match, 3),
    }


def measure_lookups(database: Any, path: Path, results: dict[str, Any]) -> None:
    """Time read-only lookups of stored reference windows in the real database."""
    db = read_only_database(database, path)
    queries = stored_windows(path, LOOKUPS)
    if queries:  # the first lookup reads cold pages from disk (~0.5 s): no budget
        begin = time.perf_counter()
        db.lookup(queries[-1])
        results["lookup cold ms"] = round((time.perf_counter() - begin) * 1000)
    rows: list[int] = []
    durations = []
    for query in queries:
        begin = time.perf_counter()
        rows.append(len(db.lookup(query).rows))
        durations.append((time.perf_counter() - begin) * 1000)
    results["lookup"] = durations
    results["lookup rows"] = rows


def measure_line_in(
    fingerprints: Any,
    results: dict[str, Any],
    hashes: dict[str, int],
    pcm: bytes,
    hi_pcm: bytes,
) -> None:
    """Time a 96 kHz 24-bit line-in window (hi_pcm) and the per-block level in both formats."""
    fmt = fingerprints.PcmFormat(sample_rate=RATE, channels=2, sample_width=4, content_type="f32le")
    hi_fmt = fingerprints.PcmFormat(
        sample_rate=96000, channels=2, sample_width=3, content_type="s24le"
    )
    results["fp 1/16 96k s24"] = timed(
        partial(fingerprints.fingerprint_window, hi_pcm, hi_fmt, 16), RUNS
    )
    hashes["fp 1/16 96k s24"] = len(fingerprints.fingerprint_window(hi_pcm, hi_fmt, 16))
    results["audd 96k s24"] = timed(lambda: fingerprints.pcm_to_wav(hi_pcm, hi_fmt, -1.5), RUNS)
    block, hi_block = pcm[: fmt.bytes_per_second], hi_pcm[: hi_fmt.bytes_per_second]
    results["level 1 s"] = timed(partial(fingerprints.pcm_dbfs, block, fmt), RUNS * 4)
    results["level 1 s 96k s24"] = timed(partial(fingerprints.pcm_dbfs, hi_block, hi_fmt), RUNS * 4)


def main() -> int:
    """Run the measurements and print them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", type=Path, help="fingerprint database to look up in (read-only)")
    parser.add_argument("--json", action="store_true", help="also print the results as JSON")
    args = parser.parse_args()
    os.nice(15)

    fingerprints, database, version = _package()
    fmt = fingerprints.PcmFormat(sample_rate=RATE, channels=2, sample_width=4, content_type="f32le")
    pcm = synthetic_music(WINDOW_SECONDS).astype("<f4").tobytes()
    # Made before the GIL ticker starts: packing it holds the GIL ~80 ms on the HA Blue (test
    # setup only; the provider only reads 24-bit audio).
    hi_pcm = as_s24le(synthetic_music(WINDOW_SECONDS, rate=96000))
    results: dict[str, Any] = {"provider": version, "python": sys.version.split()[0]}

    start = time.perf_counter()
    try:
        fingerprints.warm_up()  # the imports (scipy ~2 s on the HA Blue), as the provider does
    except ModuleNotFoundError as err:
        # A new container (add-on update) has no scipy until MA loads the provider and
        # installs the manifest requirements.
        print(f"perf check skipped: {err.name} is not installed yet (MA installs it when the")
        print("provider loads; run the check again after the restart)")
        return 0
    results["warm up ms"] = round((time.perf_counter() - start) * 1000)

    hashes = {}
    scratch = tempfile.TemporaryDirectory()
    collection = collection_work(database, Path(scratch.name))
    with GilTicker().running() as ticker:
        for divisor, name in ((16, "fingerprint 1/16"), (4, "fingerprint 1/4")):
            results[name] = timed(partial(fingerprints.fingerprint_window, pcm, fmt, divisor), RUNS)
            hashes[name] = len(fingerprints.fingerprint_window(pcm, fmt, divisor))
        results["audd sample"] = timed(lambda: fingerprints.pcm_to_wav(pcm, fmt, -1.5), RUNS)
        measure_line_in(fingerprints, results, hashes, pcm, hi_pcm)
        wav = fingerprints.pcm_to_wav(pcm, fmt, 0.0)
        try:
            from shazamio_core import Recognizer, SearchParams  # noqa: PLC0415
        except ModuleNotFoundError:
            print("shazam signature skipped: shazamio_core is not installed yet")
        else:
            recognizer = Recognizer(segment_duration_seconds=12)

            async def signature() -> Any:
                return await recognizer.recognize_bytes(
                    wav, SearchParams(segment_duration_seconds=12)
                )

            def sign() -> Any:
                return asyncio.run(signature())

            results["shazam signature"] = timed(sign, RUNS)
        if args.db is not None:
            measure_lookups(database, args.db, results)
        for name, (work, runs) in collection.items():
            results[name] = timed(work, runs)
    scratch.cleanup()
    results["gil wait"] = [ticker.worst * 1000]
    results["hashes"] = hashes
    return report(results, json_too=args.json)


def report(results: dict[str, Any], *, json_too: bool) -> int:
    """Print the results and a WARN line per budget overrun; return the exit code (always 0)."""
    hashes = results["hashes"]
    version = results["provider"]
    cold = results.get("lookup cold ms")
    print(
        f"provider v{version}, Python {results['python']}, warm-up {results['warm up ms']} ms"
        + ("" if cold is None else f", first (cold) lookup {cold} ms")
    )
    warnings = 0
    for name, budget in BUDGETS_MS.items():
        values = results.get(name)
        if not values:
            continue
        median, worst = statistics.median(values), max(values)
        extra = f" ({hashes[name]} hashes)" if name in hashes else ""
        if name == "lookup":
            extra = f" (rows per lookup: median {statistics.median(results['lookup rows']):.0f})"
        print(
            f"  {name:17} median {median:7.1f} ms  max {worst:7.1f} ms  budget {budget:.0f}{extra}"
        )
        # A lookup reads index pages no earlier lookup touched, cold ones take ~0.5 s now and then
        # (sqlite waits on the disk without the GIL): judge lookups by their median.
        judged, label = (median, "median") if name == "lookup" else (worst, "max")
        if judged > budget:
            warnings += 1
            print(f"WARN: {name} {label} {judged:.0f} ms, over its budget of {budget:.0f} ms")
    if json_too:
        print(json.dumps(results))
    print("perf check: OK" if not warnings else f"perf check: {warnings} over budget")
    return 0


if __name__ == "__main__":
    sys.exit(main())
