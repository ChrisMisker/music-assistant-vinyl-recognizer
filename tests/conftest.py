"""
Shared test harness: a deterministic fake stream for the RecognitionEngine.

Audio is 100 Hz mono s16le. Every second of "music" is a constant sample value
code = 1000 * song + second (always loud enough to count as music), silence is zeros.
The fake fingerprinter decodes those codes, so tests know exactly which audio each
window contained, and produces one landmark per music second ("s<song>t<sec>" at its
position in the window), which gives exact offset votes in the real database.
"""

from __future__ import annotations

import asyncio
import contextvars
import importlib
import importlib.util
import io
import logging
import pkgutil
import sys
import wave
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from vinyl_recognizer import engine as eng
from vinyl_recognizer import speed_calibration as calibration_module
from vinyl_recognizer.database import FingerprintDatabase
from vinyl_recognizer.engine import GapSettings, Handover, RecognitionEngine, rules
from vinyl_recognizer.fingerprints import Fingerprints, PcmFormat
from vinyl_recognizer.noise_floor import NoiseFloor
from vinyl_recognizer.speed_calibration import SpeedCalibration

if TYPE_CHECKING:
    from pathlib import Path

# The server's `mass` fixture (a started server with this repository as its provider folder) is
# only available where Music Assistant is installed: in CI (`uv sync --all-groups`). Locally the
# tests that need it skip.
if importlib.util.find_spec("music_assistant") is not None:
    pytest_plugins = ["music_assistant.testing"]

RATE = 100
FMT = PcmFormat(sample_rate=RATE, channels=1, sample_width=2, content_type="s16le")
PLAYING = "playing"  # an audd_script entry: answer that call with what is playing

# Work on a whole window (seconds of PCM) must never run on the event loop: on the HA Blue it
# stalled MA's loop and Sendspin then put 100 ms of silence into the live source (2026-11-24).
# The harness runs offloaded work inline but marks it, and these engine functions refuse to run
# unmarked. Add every new window-sized helper the engine calls to WINDOW_SIZED_WORK.
OFFLOADED: contextvars.ContextVar[bool] = contextvars.ContextVar("offloaded", default=False)
WINDOW_SIZED_WORK = (
    "pcm_to_wav",
    "stream_holes",
    "sample_stats",
    "evidence_add",
    "evidence_best",
    "evidence_position",
    "evidence_release",
    "other_tracks",
    "same_audio_votes",
)


@pytest.fixture(autouse=True)
def _window_work_stays_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail a test when the engine runs window-sized work on the event loop."""
    modules = [
        importlib.import_module(f"{eng.__name__}.{info.name}")
        for info in pkgutil.iter_modules(eng.__path__)
    ]
    for name in WINDOW_SIZED_WORK:
        users = [module for module in modules if hasattr(module, name)]
        assert users, f"{name} is no longer used by the engine: remove it from WINDOW_SIZED_WORK"
        original = getattr(users[0], name)

        def guarded(*args: Any, _original: Any = original, _name: str = name) -> Any:
            assert OFFLOADED.get(), f"{_name} ran on the event loop: use run_blocking"
            return _original(*args)

        guarded.__name__ = name
        for module in users:  # every engine module that calls it by its own binding
            monkeypatch.setattr(module, name, guarded)


# Work as large as the collection or a record's tracklist (0.3, lighter hardware): every
# CollectionStore method (blocking SQLite, and the fallbacks scan the whole collection), building
# its index and the guesser's matching of found tracklists. Called by provider code on the event
# loop's thread (unless through the harness' run_blocking) it fails a test; tests may call the
# store directly for their setup.
COLLECTION_SIZED_WORK = (
    ("vinyl_recognizer.collection", "CollectionStore", None),
    ("vinyl_recognizer.collection_index", "CollectionIndex", ("__init__",)),
    ("vinyl_recognizer.guess", "RecordGuesser", ("_read_candidates",)),
    ("vinyl_recognizer.history_records", "PlayedRecords", ("find",)),  # reads the play history
)


INSIDE_COLLECTION_WORK: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "inside_collection_work", default=False
)


def _on_the_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return not OFFLOADED.get()


@pytest.fixture(autouse=True)
def _collection_work_stays_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail a test when provider code runs collection-sized work on the event loop."""
    for module_name, class_name, names in COLLECTION_SIZED_WORK:
        cls = getattr(importlib.import_module(module_name), class_name)
        methods = names or [
            name
            for name, value in vars(cls).items()
            if callable(value) and not name.startswith("__") and name != "_track"
        ]
        for name in methods:
            original = getattr(cls, name)
            assert callable(original), f"{class_name}.{name} is gone: update COLLECTION_SIZED_WORK"

            def guarded(
                *args: Any,
                _original: Any = original,
                _name: str = f"{class_name}.{name}",
                **kwargs: Any,
            ) -> Any:
                if INSIDE_COLLECTION_WORK.get():  # called by guarded work: its caller was checked
                    return _original(*args, **kwargs)
                caller = sys._getframe(1).f_globals.get("__name__", "")
                if caller.startswith("vinyl_recognizer") and _on_the_event_loop():
                    msg = f"{_name} ran on the event loop: use run_blocking"
                    raise AssertionError(msg)
                token = INSIDE_COLLECTION_WORK.set(True)
                try:
                    return _original(*args, **kwargs)
                finally:
                    INSIDE_COLLECTION_WORK.reset(token)

            monkeypatch.setattr(cls, name, guarded)


@pytest.fixture(autouse=True)
def _no_pause_between_sweep_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Send a sweep's requests back to back in tests."""
    monkeypatch.setattr(calibration_module, "SWEEP_INTERVAL_SECONDS", 0.0)


@pytest.fixture(autouse=True)
def _first_lookup_at_12_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Most tests time their steps from the first full window: early lookups (0.11) stay off."""
    monkeypatch.setattr(rules, "EARLY_LOOKUP_FIRST_SECONDS", float(rules.SAMPLE_SECONDS))


def music(song: int, second: int) -> bytes:
    """One second of 'music' for a song, identifiable by the fake fingerprinter."""
    return np.full(RATE, 1000 * song + second, dtype="<i2").tobytes()


def silence(level: int = 3) -> bytes:
    """One second of silence: quiet hiss like a turntable (3 = -81 dBFS); 0 = a digital dropout."""
    return np.full(RATE, level, dtype="<i2").tobytes()


def decode_codes(pcm: bytes) -> list[int]:
    """Return the per-second codes (0 = silence) of an s16 mono 100 Hz buffer."""
    samples = np.frombuffer(pcm, dtype="<i2")
    return [int(samples[i]) for i in range(0, len(samples), RATE)]


def metadata_for(song: int) -> dict[str, Any]:
    """Return fake AudD metadata for a song."""
    return {
        "artist": f"Artist {song}",
        "title": f"Song {song}",
        "album": None,
        "artwork": None,
        "uri": None,
    }


@dataclass
class Harness:
    """A RecognitionEngine wired to fakes, plus everything it did."""

    db: FingerprintDatabase
    windows: list[list[int]] = field(default_factory=list)
    audd_calls: list[list[int]] = field(default_factory=list)
    published: list[dict[str, Any]] = field(default_factory=list)
    cleared: int = 0  # placeholder reports (the shown track was withdrawn)
    # songs AudD knows; None entries in audd_script force a no-match for that call, PLAYING
    # answers that call normally
    audd_known: set[int] = field(default_factory=lambda: {1, 2, 3, 4})
    # track durations (seconds) AudD reports; a song listed here also gets a timecode: the song
    # second at the end of the sample, as real AudD answers
    durations: dict[int, float] = field(default_factory=dict)
    audd_script: list[Any] = field(default_factory=list)
    has_token: bool = True
    publish_result: bool = True
    fingerprint_gate: asyncio.Event | None = None
    # simulate a new play of vinyl: only every n-th second's landmark repeats (None = all)
    sparse_every: int | None = None
    audd_gate: asyncio.Event | None = None
    # holds the database lookup until set: a slow database
    lookup_gate: asyncio.Event | None = None
    # collect AudD debug samples (None = the option is off)
    samples: list[tuple[bytes, dict[str, Any]]] | None = None
    audd_speed_percent: float = 0.0
    fast_start_seconds: float = 0.0
    audd_thorough: bool = False
    vary_speed: bool = True
    divisors: list[int] = field(default_factory=list)
    # speed calibration: AudD answers only for samples whose speed is in this window (None = any)
    audd_window: tuple[float, float] | None = None
    speed_calibration: SpeedCalibration | None = None
    calibration_saves: list[dict[str, Any]] = field(default_factory=list)
    wav_speeds: list[float] = field(default_factory=list)  # the speed of every AudD sample made
    now: float = 1_000_000.0  # the wall clock the engine sees
    # automatic silence detection (None = the fixed thresholds of GapSettings)
    noise_floor: NoiseFloor | None = None
    noise_floor_saves: list[list[float]] = field(default_factory=list)
    records: Any = None  # a RecordSource (record context), see test_record_context.py
    plays: list[Any] = field(default_factory=list)  # play history reports (history.py)
    check_predictions: bool = False  # ask the service once about predicted tracks
    # Apple Music ids the service reports per song, and Apple's catalogue (id -> length; None =
    # no catalogue lookups at all, as with Shazam off)
    apple_ids: dict[int, str] = field(default_factory=dict)
    catalogue: dict[str, float | None] | None = None
    catalogue_calls: list[str] = field(default_factory=list)
    handover: Handover | None = None  # from the source's previous session (engine.close())
    engine: RecognitionEngine = field(init=False)

    def build(self, logger: logging.Logger) -> Harness:
        """Create the engine."""
        self.engine = RecognitionEngine(
            fmt=FMT,
            gap_settings=GapSettings(),
            fingerprint=self._fingerprint,
            db=self.db,
            audd=self._audd if self.has_token else None,
            publish=self._publish,
            spawn=lambda coro: asyncio.get_running_loop().create_task(coro),
            logger=logger,
            run_blocking=self._run_blocking,
            save_sample=self._save_sample if self.samples is not None else None,
            audd_speed_percent=self.audd_speed_percent,
            fast_start_seconds=self.fast_start_seconds,
            audd_thorough=self.audd_thorough,
            vary_speed=self.vary_speed,
            frame_seconds=1.0,  # the fake fingerprinter's positions are seconds
            speed_calibration=self.speed_calibration,
            save_calibration=self._save_calibration,
            clock=lambda: self.now,
            noise_floor=self.noise_floor,
            save_noise_floor=self._save_noise_floor,
            records=self.records,
            play_log=self.plays.append,
            check_predictions=self.check_predictions,
            catalogue_length=self._catalogue_length if self.catalogue is not None else None,
            handover=self.handover,
        )
        return self

    async def _catalogue_length(self, apple_id: str) -> float | None:
        assert self.catalogue is not None
        self.catalogue_calls.append(apple_id)
        return self.catalogue.get(apple_id)

    async def _save_noise_floor(self, noise_floor: NoiseFloor) -> None:
        self.noise_floor_saves.append(list(noise_floor.runs))

    async def _save_calibration(self, calibration: SpeedCalibration) -> None:
        self.calibration_saves.append(calibration.to_json())

    async def _save_sample(self, wav: bytes, info: dict[str, Any]) -> None:
        assert self.samples is not None
        self.samples.append((wav, info))

    async def _run_blocking(self, func: Any, *args: Any) -> Any:
        if self.lookup_gate is not None and getattr(func, "__name__", "") == "lookup":
            await self.lookup_gate.wait()
        if getattr(func, "__name__", "") == "pcm_to_wav":
            self.wav_speeds.append(float(args[2]))  # pcm_to_wav(pcm, fmt, speed)
        token = OFFLOADED.set(True)
        try:
            return func(*args)
        finally:
            OFFLOADED.reset(token)

    async def _fingerprint(self, pcm: bytes, divisor: int = 16) -> Fingerprints:
        self.divisors.append(divisor)
        codes = decode_codes(pcm)
        self.windows.append(codes)
        if self.fingerprint_gate is not None:
            await self.fingerprint_gate.wait()
        keep = self.sparse_every
        return {
            f"s{c // 1000}t{c % 1000}": [i]
            for i, c in enumerate(codes)
            if c and (keep is None or (c % 1000) % keep == 0)
        }

    async def _audd(self, wav: bytes) -> Any:
        with wave.open(io.BytesIO(wav)) as reader:
            frames = reader.readframes(reader.getnframes())
        codes = decode_codes(frames)  # s16 -> WAV round-trips exactly (rounded conversion)
        self.audd_calls.append(codes)
        if self.audd_gate is not None:
            await self.audd_gate.wait()
        if self.audd_script:
            scripted = self.audd_script.pop(0)
            if scripted == PLAYING:
                return self._answer(codes)
            if isinstance(scripted, Exception):
                raise scripted
            if scripted is None:
                return None
            if isinstance(scripted, dict):
                return dict(scripted)  # a scripted hit, e.g. another track than played
            return scripted  # e.g. an AudDNoMatch with a reason
        return self._answer(codes)

    def _answer(self, codes: list[int]) -> Any:
        """Answer like AudD: the song that fills most of the sample, if AudD knows it."""
        if self.audd_window is not None and self.wav_speeds:
            low, high = self.audd_window
            if not low <= self.wav_speeds[-1] <= high:
                return None
        songs = {c // 1000 for c in codes if c}
        song = max(songs, key=lambda s: sum(1 for c in codes if c // 1000 == s), default=0)
        if song not in self.audd_known:
            return None
        metadata = metadata_for(song)
        if song in self.durations:
            end = max(c % 1000 for c in codes if c // 1000 == song) + 1
            metadata["audd_timecode"] = f"{end // 60:02d}:{end % 60:02d}"
            metadata["duration_seconds"] = self.durations[song]
        if song in self.apple_ids:
            metadata["apple_music_id"] = self.apple_ids[song]
        return metadata

    def _publish(self, metadata: dict[str, Any]) -> bool:
        if metadata.get("placeholder"):
            self.cleared += 1
        else:
            self.published.append(metadata)
        return self.publish_result

    async def settle(self) -> None:
        """Let the current task (if any) finish."""
        for _ in range(3):
            await asyncio.sleep(0)
        held = self.audd_gate is not None and not self.audd_gate.is_set()
        for task in (self.engine.task, self.engine.side_task):
            if task is None or task.done():
                continue
            if held and task is self.engine.task and self.engine.service.service_busy:
                continue  # waits at the AudD gate (a slow answer): the stream goes on
            await asyncio.wait_for(task, timeout=5)
        for background in list(self.engine.background):
            await asyncio.wait_for(background, timeout=5)

    async def play(self, song: int, seconds: int, start: int = 0) -> None:
        """Feed `seconds` of a song, letting each spawned task finish."""
        for second in range(start, start + seconds):
            self.engine.feed(music(song, second))
            await self.settle()

    async def quiet(self, seconds: int, level: int = 3) -> None:
        """Feed silence: quiet hiss (3 = -81 dBFS, like a turntable) or, with 0, digital zeros."""
        for _ in range(seconds):
            self.engine.feed(silence(level))
            await self.settle()

    def references(self) -> list[tuple[int, str]]:
        """Return (track_id, passage_id) of every stored reference."""
        import sqlite3  # noqa: PLC0415

        with sqlite3.connect(self.db.path) as conn:
            return [
                (int(t), str(p))
                for t, p in conn.execute(
                    "SELECT track_id, passage_id FROM reference_windows ORDER BY id"
                )
            ]


async def _run_inline(func: Any, *args: Any) -> Any:
    return func(*args)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """Return a fresh database path."""
    return tmp_path / "fingerprints.sqlite3"


@pytest.fixture
def logger() -> logging.Logger:
    """Return the test logger (captured by caplog)."""
    return logging.getLogger("test.vinyl_recognizer")


@pytest.fixture
def make_harness(db_path: Path, logger: logging.Logger) -> Any:
    """Return a factory for harnesses sharing one database file."""

    def _make(**kwargs: Any) -> Harness:
        return Harness(db=FingerprintDatabase(db_path), **kwargs).build(logger)

    return _make
