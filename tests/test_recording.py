"""Input recording: conversion, segments and the cap on the total recorded time."""

from __future__ import annotations

import logging
import re
import wave
from logging.handlers import QueueHandler
from typing import TYPE_CHECKING

import numpy as np
import pytest

from vinyl_recognizer.fingerprints import PcmFormat
from vinyl_recognizer.recording import (
    InputRecorder,
    SessionLog,
    pcm_to_s16_interleaved,
    recorded_seconds,
    split_action,
)

if TYPE_CHECKING:
    from pathlib import Path

RATE = 1000  # small rate keeps the tests fast
F32 = PcmFormat(RATE, 2, 4, "f32le")


def _seconds_of_f32(seconds: float, value: float = 0.5) -> bytes:
    return np.full(int(seconds * RATE) * 2, value, dtype="<f4").tobytes()


def _durations(folder: Path) -> list[float]:
    out = []
    for path in sorted(folder.glob("*.wav")):
        with wave.open(str(path), "rb") as reader:
            assert reader.getnchannels() == 2
            assert reader.getsampwidth() == 2
            assert reader.getframerate() == RATE
            out.append(reader.getnframes() / RATE)
    return out


def test_conversion_keeps_channels_and_scales() -> None:
    f32 = np.array([0.5, -0.5, 1.5, -1.5], dtype="<f4").tobytes()
    assert np.frombuffer(pcm_to_s16_interleaved(f32, F32), dtype="<i2").tolist() == [
        16384,
        -16384,
        32767,
        -32768,
    ]
    s16 = np.array([1, 2, 3, 4], dtype="<i2").tobytes()
    assert pcm_to_s16_interleaved(s16, PcmFormat(RATE, 2, 2, "s16le")) == s16
    s32 = np.array([2**30, -(2**30)], dtype="<i4").tobytes()
    assert np.frombuffer(
        pcm_to_s16_interleaved(s32, PcmFormat(RATE, 2, 4, "s32le")), dtype="<i2"
    ).tolist() == [16384, -16384]
    s24 = b"".join(
        v.to_bytes(3, "little", signed=True) for v in (2**22, -(2**22), 2**23 - 1, -(2**23))
    )
    assert np.frombuffer(
        pcm_to_s16_interleaved(s24 + b"\x01", PcmFormat(RATE, 2, 3, "s24le")), dtype="<i2"
    ).tolist() == [16384, -16384, 32767, -32768]
    with pytest.raises(ValueError, match="Unsupported"):
        pcm_to_s16_interleaved(b"\0" * 8, PcmFormat(RATE, 2, 4, "unknown"))


def test_segments_and_valid_wav_files(tmp_path: Path) -> None:
    recorder = InputRecorder(tmp_path, F32, max_seconds=100, segment_seconds=10)
    for _ in range(25):
        recorder.add(_seconds_of_f32(1))
    recorder.flush()
    recorder.close()
    assert _durations(tmp_path) == [10.0, 10.0, 5.0]
    assert recorded_seconds(tmp_path) == 25.0


def test_recording_stops_at_the_cap_also_across_sessions(tmp_path: Path) -> None:
    first = InputRecorder(tmp_path, F32, max_seconds=30, segment_seconds=10)
    first.add(_seconds_of_f32(20))
    first.flush()
    first.close()
    second = InputRecorder(tmp_path, F32, max_seconds=30, segment_seconds=10)
    assert second.budget == 10.0
    second.add(_seconds_of_f32(25))
    second.flush()
    second.add(_seconds_of_f32(5))
    second.flush()
    second.close()
    assert second.full
    assert recorded_seconds(tmp_path) == 30.0
    third = InputRecorder(tmp_path, F32, max_seconds=30, segment_seconds=10)
    assert third.budget == 0.0


def test_nothing_is_written_before_the_first_flush(tmp_path: Path) -> None:
    recorder = InputRecorder(tmp_path / "rec", F32)
    recorder.add(_seconds_of_f32(2))
    assert recorder.buffered_seconds == pytest.approx(2.0)
    assert not (tmp_path / "rec").exists()


def test_session_log_copies_info_lines_in_the_ma_format(tmp_path: Path) -> None:
    logger = logging.getLogger("test.session_log")
    logger.setLevel(logging.DEBUG)
    path = tmp_path / "20261118-121907.log"
    session_log = SessionLog(logger, path)
    logger.debug("not copied")
    logger.info("Passage %s started (stream started)", "abcdef12")
    session_log.close()
    logger.info("after close: not copied")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert re.match(
        r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} INFO \(\w+\) \[test\.session_log\] "
        r"Passage abcdef12 started \(stream started\)$",
        lines[0],
    )
    assert not any(isinstance(h, QueueHandler) for h in logger.handlers)


def test_session_log_also_copies_the_startup_logger(tmp_path: Path) -> None:
    # Music Assistant renames the provider's logger after loading; parts made at startup keep
    # the old one (the loop watch's stall lines, the record guesser)
    renamed = logging.getLogger("test.session_log.Vinyl Recognizer")
    startup = logging.getLogger("test.session_log.vinyl_recognizer")
    for each in (renamed, startup):
        each.setLevel(logging.INFO)
    path = tmp_path / "20261216-080000.log"
    session_log = SessionLog(renamed, path, also=startup)
    renamed.info("LOCAL HIT")
    startup.info("Event loop stalled 120 ms")
    session_log.close()
    startup.info("after close: not copied")
    text = path.read_text(encoding="utf-8")
    assert "LOCAL HIT" in text
    assert "Event loop stalled 120 ms" in text
    assert "after close" not in text
    assert not any(isinstance(h, QueueHandler) for h in startup.handlers)


@pytest.mark.parametrize(
    ("recording", "waiting", "in_gap", "silence", "expected"),
    [
        (True, False, True, 31.0, "split"),  # turning the record over
        (True, False, True, 5.0, None),  # an ordinary gap between tracks
        (True, False, False, 0.0, None),  # music
        (False, True, True, 60.0, None),  # still silent: wait
        (False, True, False, 0.0, "resume"),  # music again: new recording
        (False, False, False, 0.0, None),  # recording off
    ],
)
def test_split_action(
    *, recording: bool, waiting: bool, in_gap: bool, silence: float, expected: str | None
) -> None:
    assert (
        split_action(recording=recording, waiting=waiting, in_gap=in_gap, silence_seconds=silence)
        == expected
    )


def test_recordings_older_than_the_keep_period_are_deleted(tmp_path: Path) -> None:
    """Recordings are temporary: a whole expired session goes, a recent one stays."""
    from datetime import datetime  # noqa: PLC0415

    from vinyl_recognizer.recording import remove_expired_recordings  # noqa: PLC0415

    old, recent = "20261110-120000", "20261119-120000"
    for stamp in (old, recent):
        for suffix in ("_01.wav", "_02.wav", ".log", "_db.sqlite3"):
            (tmp_path / f"{stamp}{suffix}").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("not a recording")
    now = datetime(2026, 11, 19, 18, 0).timestamp()  # noqa: DTZ001 - local clock, like the names
    assert remove_expired_recordings(tmp_path, keep_days=3, now=now) == 1
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == sorted(
        ["notes.txt", *(f"{recent}{s}" for s in ("_01.wav", "_02.wav", ".log", "_db.sqlite3"))]
    )
    assert remove_expired_recordings(tmp_path / "missing") == 0
