"""Stationary (undecimated, "a trous") wavelet transform.

At level j the filters are dilated by inserting 2^(j−1) − 1 zeros between taps
and nothing is downsampled, so every band keeps N samples.  The transform is
shift equivariant: circularly shifting the input shifts every band by the same
amount, the property that removes the pseudo Gibbs artefacts of decimated
denoising.

With both filters scaled by 1/sqrt(2), one level maps a -> (a', d) with
||a'||^2 + ||d||^2 = ||a||^2 for an orthonormal pair: it is a Parseval tight
frame, so the inverse is simply the adjoint and no synthesis filters are
needed.  Coefficients equal PyWavelets' ``swt(..., norm=True)`` up to a
circular alignment shift.
"""
from __future__ import annotations

import numpy as np

from .filters import get_wavelet

__all__ = ["swt", "iswt"]


def _circ_filter(x: np.ndarray, f: np.ndarray, step: int) -> np.ndarray:
    """y[n] = sum_k f[k] x[(n − step*k) mod N]  (circular, dilated)."""
    y = np.zeros_like(x)
    for k, fk in enumerate(f):
        y += fk * np.roll(x, step * k)
    return y


def _circ_filter_adjoint(y: np.ndarray, f: np.ndarray, step: int) -> np.ndarray:
    x = np.zeros_like(y)
    for k, fk in enumerate(f):
        x += fk * np.roll(y, -step * k)
    return x


def swt(x, wavelet="db2", level=1):
    """Returns [(cA_J, cD_J), ..., (cA_1, cD_1)], every array of length N.

    N must be divisible by 2^level (same restriction as PyWavelets)."""
    w = get_wavelet(wavelet)
    if not w.orthogonal:
        raise ValueError("swt here supports orthogonal wavelets")
    x = np.asarray(x, dtype=float)
    if len(x) % (2 ** level):
        raise ValueError("signal length must be a multiple of 2**level")
    out = []
    a = x
    for j in range(level):
        step = 2 ** j
        d = _circ_filter(a, w.dec_hi, step) / np.sqrt(2)
        a = _circ_filter(a, w.dec_lo, step) / np.sqrt(2)
        out.append((a, d))
    return out[::-1]


def iswt(coeffs, wavelet="db2"):
    """Inverse of :func:`swt` (uses only the deepest approximation)."""
    w = get_wavelet(wavelet)
    level = len(coeffs)
    a = np.asarray(coeffs[0][0], dtype=float)
    for idx, (_, d) in enumerate(coeffs):
        step = 2 ** (level - 1 - idx)
        d = np.asarray(d, dtype=float)
        a = (_circ_filter_adjoint(a, w.dec_lo, step) + _circ_filter_adjoint(d, w.dec_hi, step)) / np.sqrt(2)
    return a
