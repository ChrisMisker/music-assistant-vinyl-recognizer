"""
Measure Shazam (unofficial, via shazamio) on our own vinyl recordings, against what played.

    uv run --with shazamio==0.9.0 python scripts/shazam_experiment.py --plan
    uv run --with shazamio==0.9.0 python scripts/shazam_experiment.py --run [--known 30] [--unknown 8]

An experiment for Vinyl Recognizer, not part of the provider. Truth comes from each session's own
log (<start>.log): the track identified live in a passage (via AudD or local). From recent
recordings it takes one passage per distinct track that started with its song (known), plus long
passages nobody identified (unknown), and sends these 12 s samples (mono 16-bit WAV):

  known   early     passage 12-24 s, as recorded            (AudD's first attempt uses this window)
  known   early-2   passage 12-24 s, played 1.5 % slower    (does Shazam need speed correction?)
  known   mid       passage 60-72 s, as recorded            (a needle drop later in the song)
  unknown early     passage 12-24 s
  unknown mid       passage 60-72 s

shazamio computes Shazam's signature locally; only the signature is sent. Its default client
retries up to 20 times (also on 429): here every sample is ONE request, never retried, at least
--gap seconds apart, and the run stops at the first HTTP error. --plan sends nothing.
Results: debug-recordings/shazam-experiment/<now>/results.jsonl + a summary on stdout.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from regression import RECENT_SINCE, recording_folders

from audd_local_recognizer.database import track_key
from audd_local_recognizer.fingerprints import PcmFormat, pcm_to_wav

ROOT = Path(__file__).resolve().parents[1] / "debug-recordings"
SAMPLE_SECONDS = 12
SLOWER_PERCENT = -1.5
_TIME = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3})")


@dataclass
class Passage:
    """One passage of a live session, as its log tells it."""

    folder: str
    session: str  # <start> of the recording group
    passage: str
    started: datetime
    seconds: float | None = None
    track: str | None = None
    how: str | None = None  # "local" or "AudD"
    after: int | None = None  # seconds to identification
    audd_attempts: int = 0
    song_start: float | None = None  # song start relative to the passage start (s)


@dataclass
class Sample:
    """One request to send."""

    kind: str  # known/unknown
    window: str  # early, early-2, mid
    start: float  # seconds into the passage
    speed: float
    passage: Passage


def _when(line: str) -> datetime | None:
    found = _TIME.match(line)
    return datetime.strptime(found.group(1), "%Y-%m-%d %H:%M:%S.%f") if found else None  # noqa: DTZ007


def parse_session(folder: Path, log: Path) -> list[Passage]:
    """Return the passages of one session log."""
    passages: dict[str, Passage] = {}
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if (when := _when(line)) is None:
            continue
        if m := re.search(r"Passage (\w{8}) started", line):
            passages[m.group(1)] = Passage(folder.name, log.stem, m.group(1), when)
        elif (m := re.search(r"passage (\w{8}) closed after (\d+)s", line)) and m.group(
            1
        ) in passages:
            passages[m.group(1)].seconds = float(m.group(2))
        elif (
            m := re.search(r"Identified (.+?) via (\w+) after (\d+)s \(passage (\w{8})", line)
        ) and m.group(4) in passages:
            p = passages[m.group(4)]
            p.track, p.how, p.after = m.group(1), m.group(2), int(m.group(3))
        elif (m := re.search(r"AudD attempt (\d+)/\d+ .*\(passage (\w{8})\)", line)) and m.group(
            2
        ) in passages:
            passages[m.group(2)].audd_attempts = int(m.group(1))
        elif (m := re.search(r"song started at (-?\d+)s.*\(passage (\w{8})\)", line)) and m.group(
            2
        ) in passages:
            passages[m.group(2)].song_start = float(m.group(1))
    return list(passages.values())


def collect(since: str) -> list[Passage]:
    """Return all passages of recent sessions that have audio, newest first."""
    found: list[Passage] = []
    for folder in recording_folders(ROOT, None):
        if folder.name < since:
            continue
        for log in sorted(folder.glob("[0-9]*-[0-9]*.log")):
            if any(folder.glob(f"{log.stem}_[0-9][0-9].flac")):
                found.extend(parse_session(folder, log))
    return sorted(found, key=lambda p: p.started, reverse=True)


def _current_keys() -> set[str]:
    """Return the track keys and aliases in the newest DB snapshot (deleted wrong names drop out)."""
    import sqlite3  # noqa: PLC0415

    from audd_local_recognizer.database import ALIASES  # noqa: PLC0415

    snapshot = max(ROOT.glob("[0-9]*-[0-9]*/fingerprints.sqlite3"))
    keys: set[str] = set()
    with sqlite3.connect(f"file:{snapshot}?immutable=1", uri=True) as db:
        for (meta,) in db.execute("SELECT metadata_json FROM tracks"):
            metadata = json.loads(meta)
            keys.add(track_key(metadata))
            keys.update(metadata.get(ALIASES, []))
    return keys


def plan(passages: list[Passage], known: int, unknown: int, per_session: int = 2) -> list[Sample]:
    """
    Pick one passage per track (song started with the passage) and long unknown passages.

    At most per_session tracks per fetched folder and one per artist, so many records take part.
    """
    samples: list[Sample] = []
    seen: set[str] = set()
    current = _current_keys()
    per: dict[str, int] = {}
    artists: set[str] = set()
    for p in passages:
        if len(seen) >= known:
            break
        if p.track is None or (p.seconds or 0) < 80:
            continue
        if p.song_start is not None and abs(p.song_start) > 3:
            continue
        artist, _, title = p.track.partition(" - ")
        key = track_key({"artist": artist, "title": title or artist})
        artist_key = key.split("\x1f")[0]
        if (
            key in seen
            or key not in current
            or artist_key in artists
            or per.get(p.folder, 0) >= per_session
        ):
            continue
        seen.add(key)
        artists.add(artist_key)
        per[p.folder] = per.get(p.folder, 0) + 1
        samples += [
            Sample("known", "early", 12, 0.0, p),
            Sample("known", "early-2", 12, SLOWER_PERCENT, p),
            Sample("known", "mid", 60, 0.0, p),
        ]
    taken = 0
    for p in passages:
        if taken >= unknown:
            break
        if p.track is None and (p.seconds or 0) >= 120:
            taken += 1
            samples += [
                Sample("unknown", "early", 12, 0.0, p),
                Sample("unknown", "mid", 60, 0.0, p),
            ]
    return samples


def cut(sample: Sample) -> bytes:
    """Return the sample as a mono 16-bit WAV, read from the recording's FLAC segments."""
    import soundfile  # noqa: PLC0415 - dev dependency

    p = sample.passage
    folder = ROOT / p.folder
    segments = sorted(folder.glob(f"{p.session}_[0-9][0-9].flac"))
    begin = datetime.strptime(p.session, "%Y%m%d-%H%M%S")  # noqa: DTZ007 - log clock
    offset = (p.started + timedelta(seconds=sample.start) - begin).total_seconds()
    rate = soundfile.info(str(segments[0])).samplerate
    first = round(offset * rate)
    want = SAMPLE_SECONDS * rate
    blocks = []
    position = 0
    for segment in segments:
        frames = soundfile.info(str(segment)).frames
        if position + frames > first and want > 0:
            start = max(0, first - position)
            block, _ = soundfile.read(
                str(segment), start=start, frames=min(want, frames - start), dtype="int16"
            )
            blocks.append(block)
            want -= len(block)
            first = position + frames
        position += frames
    import numpy as np  # noqa: PLC0415

    audio = np.concatenate(blocks)
    channels = audio.shape[1] if audio.ndim == 2 else 1
    fmt = PcmFormat(rate, channels, 2, "s16le")
    return pcm_to_wav(audio.astype("<i2").tobytes(), fmt, sample.speed)


def _label(answer: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    track = answer.get("track") or {}
    matches = answer.get("matches") or []
    first = matches[0] if matches else {}
    if not track:
        return None, {}
    details = {
        "offset": first.get("offset"),
        "timeskew": first.get("timeskew"),
        "frequencyskew": first.get("frequencyskew"),
        "matches": len(matches),
        "album": next(
            (
                m.get("text")
                for s in track.get("sections", [])
                for m in s.get("metadata", []) or []
                if m.get("title") == "Album"
            ),
            None,
        ),
    }
    return f"{track.get('subtitle')} - {track.get('title')}", details


def _same(a: str, b: str) -> bool:
    def key(label: str) -> str:
        artist, _, title = label.partition(" - ")
        return track_key({"artist": artist, "title": title or artist})

    return key(a) == key(b)


async def run(samples: list[Sample], gap: float, out: Path) -> None:
    """Send each sample once, gap seconds apart; stop at the first HTTP error."""
    from aiohttp_retry import ExponentialRetry  # noqa: PLC0415
    from shazamio import HTTPClient, Shazam  # noqa: PLC0415

    client = HTTPClient(retry_options=ExponentialRetry(attempts=1))
    shazam = Shazam(http_client=client)
    out.parent.mkdir(parents=True, exist_ok=True)
    last = 0.0
    with out.open("w", encoding="utf-8") as results:
        for n, sample in enumerate(samples, 1):
            wav = cut(sample)
            await asyncio.sleep(max(0.0, last + gap - time.monotonic()))
            last = time.monotonic()
            try:
                answer = await asyncio.wait_for(shazam.recognize(wav), timeout=30)
            except Exception as err:  # noqa: BLE001 - stop on anything: no retries
                print(f"{n}/{len(samples)} stopped: {type(err).__name__}: {err}", file=sys.stderr)
                break
            took = time.monotonic() - last
            label, details = _label(answer)
            truth = sample.passage.track
            verdict = (
                "miss"
                if label is None
                else "unknown-answered"
                if truth is None
                else "right"
                if _same(label, truth)
                else "WRONG"
            )
            row = {
                "kind": sample.kind,
                "window": sample.window,
                "speed": sample.speed,
                "truth": truth,
                "shazam": label,
                "verdict": verdict,
                "seconds": round(took, 2),
                **details,
                "passage": {k: v for k, v in asdict(sample.passage).items() if k != "started"},
                "passage_started": f"{sample.passage.started:%Y-%m-%d %H:%M:%S}",
            }
            results.write(json.dumps(row) + "\n")
            results.flush()
            print(
                f"{n}/{len(samples)} {sample.kind:7} {sample.window:7} {verdict:16} {truth} | {label}"
            )
    await client.close()


def summary(path: Path) -> None:
    """Print hit rates per kind and window, and the skews of right answers."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["kind"], row["window"]), []).append(row)
    for (kind, window), group in sorted(groups.items()):
        counts: dict[str, int] = {}
        for row in group:
            counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
        print(
            f"{kind:7} {window:7} n={len(group):3} "
            + " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        )
    skews = [r["frequencyskew"] for r in rows if r["verdict"] == "right" and r["speed"] == 0]
    if skews:
        skews.sort()
        print(
            f"frequency skew of right answers (as recorded): median {skews[len(skews) // 2]:+.4f}, "
            f"range {skews[0]:+.4f}..{skews[-1]:+.4f}"
        )
    audd = [r for r in rows if r["kind"] == "known" and r["window"] == "early"]
    for how in ("AudD", "local"):
        live = [r for r in audd if r["passage"]["how"] == how]
        if live:
            right = sum(r["verdict"] == "right" for r in live)
            print(f"known early, identified live via {how}: Shazam right {right}/{len(live)}")


def main() -> None:
    """Plan or run the experiment."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="list the samples, send nothing")
    mode.add_argument("--run", action="store_true", help="send the samples to Shazam")
    mode.add_argument("--summary", type=Path, help="summarize an earlier results.jsonl")
    parser.add_argument("--known", type=int, default=20)
    parser.add_argument("--unknown", type=int, default=6)
    parser.add_argument("--since", default=RECENT_SINCE)
    parser.add_argument(
        "--gap", type=float, default=60.0, help="seconds between requests (at most one a minute)"
    )
    args = parser.parse_args()
    if args.summary:
        summary(args.summary)
        return
    samples = plan(collect(args.since), args.known, args.unknown)
    if args.plan:
        for s in samples:
            p = s.passage
            print(
                f"{s.kind:7} {s.window:7} {p.folder}/{p.session} {p.started:%H:%M:%S} "
                f"{p.seconds or 0:4.0f}s via={p.how} audd={p.audd_attempts} {p.track}"
            )
        minutes = len(samples) * args.gap / 60
        print(f"{len(samples)} requests, about {minutes:.0f} minutes at one per {args.gap:.0f} s")
        return
    out = ROOT / "shazam-experiment" / datetime.now().strftime("%Y%m%d-%H%M%S") / "results.jsonl"  # noqa: DTZ005
    asyncio.run(run(samples, args.gap, out))
    print(f"results: {out}")
    summary(out)


if __name__ == "__main__":
    main()
