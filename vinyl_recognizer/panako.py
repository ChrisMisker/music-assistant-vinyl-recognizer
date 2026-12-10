"""
Panako-style audio fingerprints: spectrogram, peaks and hashes (MA-independent).

Taken from audalign 1.3.2 (Ben Miller, MIT; audalign/recognizers/fingerprint/fingerprinter.py:
fingerprint, get_2D_peaks, panako) with its FingerprintConfig defaults for hash style "panako",
and the part of matplotlib 3.11.2's mlab.specgram that audalign uses (_spectral_helper for a real
signal, Hann window, no detrending, one-sided PSD scaled by frequency). Both licences are below.

Why a copy instead of the package (2026-12-04): importing audalign imports its whole package,
which loads matplotlib, PIL, fontTools, pydub, tqdm and multiprocessing (188 modules) to compute
one spectrogram: ~48,000 objects that Python's full garbage collection walks on every run (~50 ms
per run on the HA Blue, which pauses all of Music Assistant) and ~27 MB of memory. These
fingerprints must never change anyway (every stored reference depends on them), so audalign was
pinned to one version; this copy makes that explicit.

Changes from the originals: only the code paths used here (fixed parameters instead of a config
object); peaks stay numpy arrays until they become plain ints, and only kept hashes get a list
(fewer Python objects); the peak search runs the diamond neighbourhood as repeated cross filters
(identical result, ~14x faster); hashes can be thinned to a deterministic subset while they are
made. The hashes and their positions are identical to audalign 1.3.2's (tests/test_panako.py
compares them with audalign itself, which stays a development dependency for that).

audalign licence:

    MIT License

    Copyright (c) 2020 Ben Miller

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

matplotlib licence (for the spectrogram code; summary of changes: see above):

    Copyright (c) 2012- Matplotlib Development Team; All Rights Reserved

    License agreement for matplotlib versions 1.3.0 and later
    =========================================================

    1. This LICENSE AGREEMENT is between the Matplotlib Development Team
    ("MDT"), and the Individual or Organization ("Licensee") accessing and
    otherwise using matplotlib software in source or binary form and its
    associated documentation.

    2. Subject to the terms and conditions of this License Agreement, MDT
    hereby grants Licensee a nonexclusive, royalty-free, world-wide license
    to reproduce, analyze, test, perform and/or display publicly, prepare
    derivative works, distribute, and otherwise use matplotlib
    alone or in any derivative version, provided, however, that MDT's
    License Agreement and MDT's notice of copyright, i.e., "Copyright (c)
    2012- Matplotlib Development Team; All Rights Reserved" are retained in
    matplotlib  alone or in any derivative version prepared by
    Licensee.

    3. In the event Licensee prepares a derivative work that is based on or
    incorporates matplotlib or any part thereof, and wants to
    make the derivative work available to others as provided herein, then
    Licensee hereby agrees to include in any such work a brief summary of
    the changes made to matplotlib .

    4. MDT is making matplotlib available to Licensee on an "AS
    IS" basis.  MDT MAKES NO REPRESENTATIONS OR WARRANTIES, EXPRESS OR
    IMPLIED.  BY WAY OF EXAMPLE, BUT NOT LIMITATION, MDT MAKES NO AND
    DISCLAIMS ANY REPRESENTATION OR WARRANTY OF MERCHANTABILITY OR FITNESS
    FOR ANY PARTICULAR PURPOSE OR THAT THE USE OF MATPLOTLIB
    WILL NOT INFRINGE ANY THIRD PARTY RIGHTS.

    5. MDT SHALL NOT BE LIABLE TO LICENSEE OR ANY OTHER USERS OF MATPLOTLIB
     FOR ANY INCIDENTAL, SPECIAL, OR CONSEQUENTIAL DAMAGES OR
    LOSS AS A RESULT OF MODIFYING, DISTRIBUTING, OR OTHERWISE USING
    MATPLOTLIB , OR ANY DERIVATIVE THEREOF, EVEN IF ADVISED OF
    THE POSSIBILITY THEREOF.

    6. This License Agreement will automatically terminate upon a material
    breach of its terms and conditions.

    7. Nothing in this License Agreement shall be deemed to create any
    relationship of agency, partnership, or joint venture between MDT and
    Licensee.  This License Agreement does not grant permission to use MDT
    trademarks or trade name in a trademark sense to endorse or promote
    products or services of Licensee, or any third party.

    8. By copying, installing or otherwise using matplotlib ,
    Licensee agrees to be bound by the terms and conditions of this License
    Agreement.
"""

from __future__ import annotations

import hashlib
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

# audalign 1.3.2 FingerprintConfig, hash style "panako", accuracy 2 (its defaults)
SAMPLE_RATE = 44100
FFT_WINDOW = 4096
HOP = FFT_WINDOW - int(FFT_WINDOW * 0.5)  # 50 % overlap: one time step = 2048 samples
FREQ_THRESHOLD_HZ = 200  # bins below this are zeroed (BaseConfig.freq_threshold)
FAN_VALUE = 15
AMP_MIN = 65
PEAK_NEIGHBORHOOD = 20  # radius of the diamond neighbourhood a peak must dominate
MIN_HASH_TIME_DELTA = 10
MAX_HASH_TIME_DELTA = 200
HASH_LENGTH = 20  # hex characters kept of each sha1 (FINGERPRINT_REDUCTION)

Fingerprints = dict[str, list[int]]


def spectrogram(samples: np.ndarray) -> np.ndarray:
    """
    Return audalign's log spectrogram (frequency x time) of mono audio at SAMPLE_RATE.

    matplotlib's mlab.specgram (one-sided PSD, Hann window, scaled by the sample rate and the
    window's energy), then audalign's 10 * log2, empty bins as 0 and the bins below
    FREQ_THRESHOLD_HZ zeroed. Every operation in the originals' order, so the floats are identical.
    """
    x = np.asarray(samples)
    if len(x) < FFT_WINDOW:  # zero padding as in _spectral_helper
        n = len(x)
        x = np.resize(x, FFT_WINDOW)
        x[n:] = 0
    window = np.hanning(FFT_WINDOW) * np.ones(FFT_WINDOW, x.dtype)  # mlab.window_hanning
    bins = FFT_WINDOW // 2 + 1
    frames = np.lib.stride_tricks.sliding_window_view(x, FFT_WINDOW, axis=0)[::HOP].T
    result = frames * window.reshape((-1, 1))
    result = np.fft.fft(result, n=FFT_WINDOW, axis=0)[:bins, :]
    result = np.conj(result) * result
    result[1:-1] *= 2.0  # one-sided: all but DC and the Nyquist bin
    result /= SAMPLE_RATE
    result /= (window**2).sum()
    with np.errstate(divide="ignore", invalid="ignore"):  # log of an empty bin: -inf, set to 0
        spectrum: np.ndarray = 10 * np.log2(result.real)
    spectrum[spectrum == -np.inf] = 0
    spectrum[0 : _threshold_bin()] = 0
    return spectrum


@cache
def _threshold_bin() -> int:
    """Return the first bin above FREQ_THRESHOLD_HZ, computed as audalign does."""
    frequencies = np.fft.fftfreq(FFT_WINDOW, 1 / SAMPLE_RATE)[: FFT_WINDOW // 2 + 1]
    frequencies[-1] *= -1
    for i, frequency in enumerate(frequencies):
        if frequency > FREQ_THRESHOLD_HZ - 0.0001:
            return i
    return len(frequencies)


@cache
def _cross() -> Any:
    from scipy import ndimage  # noqa: PLC0415 - heavy, imported in a worker thread (warm_up)

    return ndimage.generate_binary_structure(2, 1)


def peaks(spectrum: np.ndarray) -> tuple[list[int], list[int]]:
    """
    Return audalign's spectrogram peaks as (frequencies, times), sorted by time, as plain ints.

    A peak is the maximum of its diamond neighbourhood (radius PEAK_NEIGHBORHOOD) outside the
    eroded empty background, louder than AMP_MIN. audalign uses scipy's filters with the whole
    diamond (841 points, 84 % of a fingerprint's time on the HA Blue); a diamond of radius n is
    the cross applied n times, so n cross filters give exactly the same result ~14x faster
    (tests/test_panako.py checks this against the diamond).
    """
    from scipy import ndimage  # noqa: PLC0415 - heavy, imported in a worker thread (warm_up)

    cross = _cross()
    maximum = spectrum
    for _ in range(PEAK_NEIGHBORHOOD):
        maximum = ndimage.maximum_filter(maximum, footprint=cross)
    local_max = maximum == spectrum
    eroded_background = ndimage.binary_erosion(
        spectrum == 0, structure=cross, iterations=PEAK_NEIGHBORHOOD, border_value=1
    )
    detected = local_max ^ eroded_background
    amplitudes = spectrum[detected].flatten()
    rows, columns = np.where(detected)  # audalign: j (frequency), i (time)
    keep = amplitudes > AMP_MIN
    frequencies, times = rows[keep], columns[keep]
    order = np.argsort(times, kind="stable")  # audalign's sorted() by time is stable too
    return frequencies[order].tolist(), times[order].tolist()


def hashes(
    frequencies: list[int], times: list[int], keep: Callable[[str], bool] | None = None
) -> Fingerprints:
    """
    Return audalign's panako hashes {hash: [time step, ...]} of three peaks within the fan.

    ``keep`` (optional) selects which hashes to store, e.g. a deterministic density subset.
    """
    result: Fingerprints = {}
    count = len(frequencies)
    low, high = MIN_HASH_TIME_DELTA, MAX_HASH_TIME_DELTA
    for i in range(count):
        freq1, t1 = frequencies[i], times[i]
        for j in range(1, FAN_VALUE - 1):
            if i + j >= count:
                break
            freq2, t2 = frequencies[i + j], times[i + j]
            t_delta2 = t2 - t1
            for k in range(j + 1, FAN_VALUE):
                if i + k >= count:
                    break
                freq3, t3 = frequencies[i + k], times[i + k]
                t_delta1 = t3 - t1
                if not (low <= t_delta1 <= high and low <= t_delta2 <= high):
                    continue
                key = hashlib.sha1(  # noqa: S324 - audalign's hash recipe, not security
                    f"{freq1 - freq2}|{freq2 - freq3}|{freq1 // 400}|{freq3 // 400}|"
                    f"{t_delta2 / t_delta1:.8f}".encode()
                ).hexdigest()[0:HASH_LENGTH]
                if keep is not None and not keep(key):
                    continue
                if key in result:
                    result[key].append(t1)
                else:
                    result[key] = [t1]
    return result
