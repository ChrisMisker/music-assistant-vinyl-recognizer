"""Our copy of audalign's Panako fingerprints gives exactly audalign 1.3.2's hashes (dev dependency)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

from vinyl_recognizer import panako
from vinyl_recognizer.fingerprints import (
    PcmFormat,
    density_subset,
    panako_fingerprint,
    resampled_mono,
)


def audalign_panako(samples: np.ndarray) -> dict[str, list[int]]:
    """Return audalign's own full Panako hashes, computed by audalign itself."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pydub's invalid escapes on Python 3.14
        from audalign.config.fingerprint import FingerprintConfig  # noqa: PLC0415
        from audalign.recognizers.fingerprint import fingerprinter  # noqa: PLC0415
    config = FingerprintConfig()
    config.set_hash_style("panako")
    config.sample_rate = panako.SAMPLE_RATE
    with np.errstate(divide="ignore", invalid="ignore"):
        hashes: Any = fingerprinter.fingerprint(samples, config)
    assert isinstance(hashes, dict)
    return hashes


def audalign_spectrogram(samples: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from audalign.config.fingerprint import FingerprintConfig  # noqa: PLC0415
        from audalign.recognizers.fingerprint import fingerprinter  # noqa: PLC0415
    config = FingerprintConfig()
    config.sample_rate = panako.SAMPLE_RATE
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "Only one segment" for a window shorter than one FFT
        spectrum: np.ndarray = fingerprinter.fingerprint(samples, config, retspec=True)
    return spectrum


def _window(seed: int, rate: int = 48000, seconds: float = 12) -> tuple[bytes, PcmFormat]:
    rng = np.random.default_rng(seed)
    t = np.arange(int(rate * seconds)) / rate
    tones = rng.uniform(100, 4000, 8)
    signal = sum(np.sin(2 * np.pi * f * t) * (t % rng.uniform(0.3, 2.0) < 0.4) for f in tones)
    signal = 0.05 * signal + rng.normal(0, 0.01, t.size)
    return np.repeat(signal.astype("<f4"), 2).tobytes(), PcmFormat(rate, 2, 4, "f32le")


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_our_panako_is_exactly_audaligns(seed: int) -> None:
    """Same hashes and positions as audalign's own code, full and as density subsets."""
    pcm, fmt = _window(seed)
    reference = audalign_panako(resampled_mono(pcm, fmt))
    assert len(reference) > 100
    assert panako_fingerprint(pcm, fmt) == reference
    for divisor in (4, 16):
        assert panako_fingerprint(pcm, fmt, divisor) == density_subset(reference, divisor)


@pytest.mark.parametrize("seconds", [0.05, 1, 4, 12.3])
def test_the_spectrogram_is_bit_identical(seconds: float) -> None:
    """Every float of the spectrogram, also for a window shorter than one FFT (zero padded)."""
    pcm, fmt = _window(5, seconds=seconds)
    samples = resampled_mono(pcm, fmt)
    ours, theirs = panako.spectrogram(samples), audalign_spectrogram(samples)
    assert ours.shape == theirs.shape
    assert np.array_equal(ours, theirs)


def test_silence_and_quiet_windows_match_too() -> None:
    """Empty bins (log of 0) and near-silence give the same (few or no) hashes."""
    fmt = PcmFormat(44100, 1, 2, "s16le")
    silence = np.zeros(44100 * 4, dtype="<i2")
    hiss = np.random.default_rng(9).normal(0, 2, 44100 * 4).astype("<i2")
    for samples in (silence, hiss):
        pcm = samples.tobytes()
        assert panako_fingerprint(pcm, fmt) == audalign_panako(resampled_mono(pcm, fmt))


def test_the_cross_filters_equal_the_diamond() -> None:
    """The peak search's repeated cross filters give exactly scipy's diamond filters."""
    from scipy import ndimage  # noqa: PLC0415

    rng = np.random.default_rng(7)
    spectrum = rng.normal(40, 15, size=(300, 120))
    spectrum[rng.random(spectrum.shape) < 0.05] = 0  # some empty bins, as real ones have
    cross = ndimage.generate_binary_structure(2, 1)
    diamond = ndimage.iterate_structure(cross, panako.PEAK_NEIGHBORHOOD)
    maximum = spectrum
    for _ in range(panako.PEAK_NEIGHBORHOOD):
        maximum = ndimage.maximum_filter(maximum, footprint=cross)
    assert np.array_equal(maximum, ndimage.maximum_filter(spectrum, footprint=diamond))
    background = spectrum == 0
    assert np.array_equal(
        ndimage.binary_erosion(
            background, structure=cross, iterations=panako.PEAK_NEIGHBORHOOD, border_value=1
        ),
        ndimage.binary_erosion(background, structure=diamond, border_value=1),
    )


def test_importing_the_fingerprints_loads_no_plotting_or_audio_packages() -> None:
    """The point of the copy: no matplotlib, PIL, pydub or audalign in Music Assistant's process."""
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    code = (
        "import sys\n"
        "from vinyl_recognizer import fingerprints\n"
        "fingerprints.warm_up()\n"
        "bad = sorted({m.split('.')[0] for m in sys.modules} & "
        "{'audalign', 'matplotlib', 'PIL', 'pydub', 'tqdm', 'fontTools'})\n"
        "print(','.join(bad))\n"
    )
    out = subprocess.run(  # noqa: S603 - our own interpreter and code
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == ""
