"""
PCM helpers, Panako fingerprinting, density reduction and offset scoring.

Nothing in this module depends on Music Assistant, so it can be unit-tested on its own.
"""

from __future__ import annotations

import hashlib
import io
import math
import wave
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from . import panako

if TYPE_CHECKING:
    from collections.abc import Iterable

# Keep 1/16 (6.25%) of Panako hashes. Chosen after real vinyl replay tests: still dozens of
# coherent votes on a replay, ~0-1 accidental votes on unrelated audio. Do not retune without
# evidence from real recordings.
DENSITY_DIVISOR = 16

# Panako works in samples (FFT window, hop), so hashes and positions depend on the sample
# rate. Live sources change rate with the output device (48 kHz for one player, 44.1 kHz for
# AirPlay), so every window is resampled to this fixed rate before fingerprinting. 44.1 kHz
# is the rate the density and thresholds were validated at.
FINGERPRINT_SAMPLE_RATE = panako.SAMPLE_RATE

# Duration of one Panako time step (the "position" of a hash): the FFT window is 4096
# samples with 50% overlap, so the hop is 2048 samples at FINGERPRINT_SAMPLE_RATE (~46 ms).
PANAKO_FRAME_SECONDS = panako.HOP / FINGERPRINT_SAMPLE_RATE

SILENCE_FLOOR_DBFS = -120.0

Fingerprints = dict[str, list[int]]


MAX_SERVICE_SAMPLE_RATE = 48000  # the recognition-service sample is never sent above this


@dataclass(frozen=True)
class PcmFormat:
    """Explicit little-endian PCM format of a live stream."""

    sample_rate: int
    channels: int
    sample_width: int  # bytes per sample
    content_type: str  # e.g. "f32le", "s16le", "s24le" (packed, 3 bytes), "s32le"

    @property
    def bytes_per_second(self) -> int:
        """Return the byte rate of this format."""
        return self.sample_rate * self.channels * self.sample_width


@dataclass(frozen=True)
class QueryMatch:
    """Best local fingerprint candidate."""

    track_id: int
    reference_id: int
    reference_passage_id: str
    shared_hashes: int
    best_offset: int
    best_votes: int
    ratio: float
    # distinct query positions (frames) of the hashes that agree on best_offset, None = not counted
    moments: int | None = None


def s24le_to_float(pcm: bytes) -> np.ndarray:
    """
    Decode packed little-endian signed 24-bit PCM (3 bytes a sample) to floats in [-1, 1).

    Since Music Assistant 2.11 a line-in reaches analysis in its own format; a Sendspin source
    sends 24-bit by default (as Music Assistant's own analysis providers decode it).
    """
    raw = np.frombuffer(pcm, dtype=np.uint8, count=len(pcm) - len(pcm) % 3).reshape(-1, 3)
    value = (
        raw[:, 0].astype(np.int32)
        | (raw[:, 1].astype(np.int32) << 8)
        | (raw[:, 2].astype(np.int32) << 16)
    )
    value = np.where(value & 0x800000, value - 0x1000000, value)
    decoded: np.ndarray = value.astype(np.float32) / 8388608.0
    return decoded


def pcm_to_mono_s16(pcm: bytes, fmt: PcmFormat) -> np.ndarray:
    """
    Convert explicit little-endian PCM to mono int16 samples.

    32-bit audio is never guessed: the content type decides float vs integer.
    """
    content_type = fmt.content_type.removeprefix("pcm_")
    if fmt.sample_width == 2 and content_type == "s16le":
        data = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    elif fmt.sample_width == 4 and content_type == "f32le":
        data = np.nan_to_num(
            np.frombuffer(pcm, dtype="<f4"), nan=0.0, posinf=0.0, neginf=0.0
        ).astype(np.float32)
    elif fmt.sample_width == 4 and content_type == "s32le":
        data = np.frombuffer(pcm, dtype="<i4").astype(np.float32) / 2147483648.0
    elif fmt.sample_width == 3 and content_type == "s24le":
        data = s24le_to_float(pcm)
    else:
        msg = f"Unsupported PCM format: {fmt.content_type} / {fmt.sample_width * 8}-bit"
        raise ValueError(msg)

    if fmt.channels == 2:
        data = data[: data.size - data.size % 2].reshape(-1, 2).mean(axis=1)
    elif fmt.channels != 1:
        msg = f"Unsupported channel count: {fmt.channels}"
        raise ValueError(msg)

    mono: np.ndarray = np.clip(np.rint(data * 32767.0), -32768, 32767).astype(np.int16)
    return mono


def pcm_levels(pcm: bytes, fmt: PcmFormat, parts: int) -> tuple[float, tuple[float, ...]]:
    """Return the RMS level of a PCM chunk and of `parts` equal parts of it, in dBFS."""
    if not pcm:
        return SILENCE_FLOOR_DBFS, ()
    samples = pcm_to_mono_s16(pcm, fmt).astype(np.float32)
    if not samples.size:
        return SILENCE_FLOOR_DBFS, ()
    squares = np.square(samples)
    usable = samples.size // parts * parts
    means = squares[:usable].reshape(parts, -1).mean(axis=1) if usable else np.empty(0)
    return _dbfs(float(np.mean(squares))), tuple(_dbfs(float(m)) for m in means)


def _dbfs(mean_square: float) -> float:
    if mean_square <= 0:
        return SILENCE_FLOOR_DBFS
    return max(SILENCE_FLOOR_DBFS, 20.0 * math.log10(math.sqrt(mean_square) / 32767.0))


def pcm_dbfs(pcm: bytes, fmt: PcmFormat) -> float:
    """Return the RMS level of a PCM chunk in dBFS."""
    if not pcm:
        return SILENCE_FLOOR_DBFS
    samples = pcm_to_mono_s16(pcm, fmt).astype(np.float32)
    if not samples.size:
        return SILENCE_FLOOR_DBFS
    rms = float(np.sqrt(np.mean(np.square(samples))))
    if rms <= 0:
        return SILENCE_FLOOR_DBFS
    return max(SILENCE_FLOOR_DBFS, 20.0 * math.log10(rms / 32767.0))


def sample_stats(pcm: bytes, fmt: PcmFormat) -> dict[str, float | None]:
    """
    Measure a sample for debugging: level, clipping and left/right correlation.

    lr_correlation near 1 is normal; near 0 or negative means the channels differ or are out of
    phase, so the mono sum (what AudD gets) loses content.
    """
    mono = pcm_to_mono_s16(pcm, fmt).astype(np.float64)
    stats: dict[str, float | None] = {
        "rms_dbfs": round(pcm_dbfs(pcm, fmt), 1),
        "peak_dbfs": None,
        "clipped_ratio": None,
        "lr_correlation": None,
    }
    if mono.size:
        peak = float(np.max(np.abs(mono)))
        stats["peak_dbfs"] = round(20 * math.log10(peak / 32767.0), 1) if peak else None
        stats["clipped_ratio"] = round(float(np.mean(np.abs(mono) >= 32766)), 5)
    if fmt.channels == 2:
        single = replace(fmt, channels=1)
        left = pcm_to_mono_s16(_channel(pcm, fmt, 0), single).astype(np.float64)
        right = pcm_to_mono_s16(_channel(pcm, fmt, 1), single).astype(np.float64)
        if left.size > 1 and np.std(left) > 0 and np.std(right) > 0:
            stats["lr_correlation"] = round(float(np.corrcoef(left, right)[0, 1]), 3)
    return stats


def stream_holes(pcm: bytes, fmt: PcmFormat, min_seconds: float = 0.002) -> tuple[int, float]:
    """
    Count runs of exact digital zeros (all channels) of at least min_seconds in raw PCM.

    A turntable never produces exact zeros: such runs are audio the stream lost on its way
    (Wi-Fi, a busy server). Returns (number of holes, longest hole in seconds).
    """
    frame = fmt.sample_width * fmt.channels
    frames = len(pcm) // frame
    if frames == 0:
        return 0, 0.0
    raw = np.frombuffer(pcm, dtype=np.uint8, count=frames * frame).reshape(frames, frame)
    zero = ~raw.any(axis=1)
    if not zero.any():
        return 0, 0.0
    edges = np.flatnonzero(np.diff(np.concatenate(([0], zero.astype(np.int8), [0]))))
    lengths = edges[1::2] - edges[::2]
    lengths = lengths[lengths >= max(1, round(min_seconds * fmt.sample_rate))]
    if not lengths.size:
        return 0, 0.0
    return int(lengths.size), float(lengths.max()) / fmt.sample_rate


def _channel(pcm: bytes, fmt: PcmFormat, index: int) -> bytes:
    """Return the raw bytes of one channel of interleaved stereo PCM."""
    frame = fmt.sample_width * fmt.channels
    usable = len(pcm) - len(pcm) % frame
    raw = np.frombuffer(pcm[:usable], dtype=np.uint8).reshape(-1, frame)
    start = index * fmt.sample_width
    return raw[:, start : start + fmt.sample_width].tobytes()


def change_speed(samples: np.ndarray, percent: float) -> np.ndarray:
    """
    Play mono int16 audio ``percent`` % faster (negative: slower), like a turntable speed change.

    Tempo and pitch change together; the sample rate stays the same.
    """
    if not percent or not samples.size:
        return samples
    from scipy.signal import resample_poly  # noqa: PLC0415 - heavy, imported in warm_up

    ratio = Fraction(1 / (1 + percent / 100)).limit_denominator(1000)  # samples out / in
    resampled = resample_poly(samples.astype(np.float32), ratio.numerator, ratio.denominator)
    result: np.ndarray = np.clip(np.rint(resampled), -32768, 32767).astype(np.int16)
    return result


def pcm_to_wav(pcm: bytes, fmt: PcmFormat, speed_percent: float = 0.0) -> bytes:
    """
    Encode PCM as a mono 16-bit WAV file (the payload sent to AudD).

    speed_percent corrects a turntable's speed for AudD, e.g. -2.0 plays the sample 2 % slower
    (AudD's fingerprints are sensitive to speed; the local fingerprints are not).
    A line-in above 48 kHz (e.g. 96 kHz) is sent at 48 kHz: the services need no more, and the
    upload stays the size it is for a 48 kHz source.
    """
    rate = min(fmt.sample_rate, MAX_SERVICE_SAMPLE_RATE)
    mono = resample_s16(pcm_to_mono_s16(pcm, fmt), fmt.sample_rate, rate)
    mono = change_speed(mono, speed_percent)
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(mono.tobytes())
    return out.getvalue()


def resample_s16(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Resample mono int16 audio with a polyphase filter (no-op when rates match)."""
    if source_rate == target_rate or not samples.size:
        return samples
    from scipy.signal import resample_poly  # noqa: PLC0415 - heavy, imported in warm_up

    divisor = math.gcd(source_rate, target_rate)
    resampled = resample_poly(
        samples.astype(np.float32), target_rate // divisor, source_rate // divisor
    )
    result: np.ndarray = np.clip(np.rint(resampled), -32768, 32767).astype(np.int16)
    return result


def warm_up() -> None:
    """
    Import scipy and fingerprint one second of noise (call in a worker thread).

    The first fingerprint of a session took 6.8 s on the HA Blue, mostly imports, which hold the
    GIL: MA's event loop stalled 557 ms and Sendspin put 100 ms of silence into the source
    (2026-11-24). Done once when the provider loads, nothing is playing yet.
    """
    rate = FINGERPRINT_SAMPLE_RATE
    noise = np.random.default_rng(0).normal(0, 3000, rate).astype("<i2").tobytes()
    fmt = PcmFormat(sample_rate=48000, channels=1, sample_width=2, content_type="s16le")
    fingerprint_window(noise, fmt)
    change_speed(np.frombuffer(noise, dtype="<i2"), -1.0)


def resampled_mono(pcm: bytes, fmt: PcmFormat) -> np.ndarray:
    """Return the window as the mono int16 audio at FINGERPRINT_SAMPLE_RATE that is fingerprinted."""
    return resample_s16(pcm_to_mono_s16(pcm, fmt), fmt.sample_rate, FINGERPRINT_SAMPLE_RATE)


def panako_fingerprint(pcm: bytes, fmt: PcmFormat, divisor: int = 1) -> Fingerprints:
    """
    Return the Panako hashes of one PCM window, only the 1/divisor subset (CPU heavy: offload).

    Exactly audalign 1.3.2's hashes and positions (see panako.py, a copy of the code it uses).
    """
    spectrum = panako.spectrogram(resampled_mono(pcm, fmt))
    frequencies, times = panako.peaks(spectrum)
    if divisor <= 1:
        return panako.hashes(frequencies, times)
    return panako.hashes(frequencies, times, lambda key: _stable_bucket(key) % divisor == 0)


def fingerprint_window(pcm: bytes, fmt: PcmFormat, divisor: int = DENSITY_DIVISOR) -> Fingerprints:
    """
    Fingerprint one window and keep a deterministic density subset (1/divisor).

    A divisor that divides DENSITY_DIVISOR (e.g. 4) keeps a superset of the normal subset, so
    denser and normal references and queries still match on the normal hashes.
    """
    return panako_fingerprint(pcm, fmt, divisor)


def _stable_bucket(value: str) -> int:
    """Return a stable integer bucket for a Panako hash string (hex)."""
    try:
        return int(value[:16], 16)
    except ValueError:
        return int.from_bytes(hashlib.blake2b(value.encode(), digest_size=8).digest(), "big")


def density_subset(hashes: Fingerprints, divisor: int = DENSITY_DIVISOR) -> Fingerprints:
    """Select a deterministic 1/divisor subset of fingerprint hashes (never random)."""
    if divisor <= 1:
        return hashes
    return {key: pos for key, pos in hashes.items() if _stable_bucket(key) % divisor == 0}


def voting_moments(query: Fingerprints, stored_rows: Iterable[tuple[str, int]], offset: int) -> int:
    """
    Return how many distinct query positions (frames) the hashes agreeing on offset come from.

    Panako makes several hashes per anchor peak, so votes can all come from one 46 ms moment: one
    accidental resemblance then looks like several (2026-11-27: Crying In The Rain shown as Jim
    Croce after 4 s, 7 votes from one frame). A genuine match spreads its votes over the window.
    """
    stored: dict[str, set[int]] = {}
    for fingerprint_hash, position in stored_rows:
        stored.setdefault(fingerprint_hash, set()).add(position)
    return len(
        {
            query_position
            for fingerprint_hash, positions in stored.items()
            for query_position in query.get(fingerprint_hash, ())
            if query_position + offset in positions
        }
    )


def score_reference(
    query: Fingerprints,
    stored_rows: Iterable[tuple[str, int]],
) -> tuple[int, int, int, float]:
    """
    Score one stored reference against a query by coherent time offset.

    Returns (shared_hashes, best_offset, best_votes, ratio) where best_votes is the number of
    *distinct* shared hashes that agree on best_offset and ratio = best_votes / shared_hashes
    (so 0..1). Only rows whose hash occurs in the query matter.

    A hash counts once per offset, however often it repeats: in repetitive audio (a drum
    machine, a held note) one hash can occur at several positions, and counting every
    position pair let a single accidental hash look like several votes (seen on real vinyl,
    2026-11-18: "votes=3 ratio=3.000").
    """
    stored: dict[str, list[int]] = {}
    for fingerprint_hash, position in stored_rows:
        stored.setdefault(fingerprint_hash, []).append(position)
    shared = query.keys() & stored.keys()
    offsets: Counter[int] = Counter()
    for fingerprint_hash in shared:
        hash_offsets = {
            stored_position - query_position
            for query_position in query[fingerprint_hash]
            for stored_position in stored[fingerprint_hash]
        }
        offsets.update(hash_offsets)
    if not offsets:
        return len(shared), 0, 0, 0.0
    # Deterministic tie-break: most votes, then smallest offset.
    best_offset, best_votes = min(offsets.items(), key=lambda item: (-item[1], item[0]))
    return len(shared), best_offset, best_votes, best_votes / len(shared)
