"""Lifting scheme implementations of the CDF biorthogonal wavelets.

* CDF 5/3 (LeGall): integer to integer and *exactly* reversible; this is the
  lossless transform of JPEG 2000.
* CDF 9/7: the lossy JPEG 2000 filter pair, factored into four lifting steps
  plus a scaling (Daubechies & Sweldens, 1998).

Boundaries use whole sample symmetric extension (x[-1] = x[1]), which keeps a
symmetric filter's output free of edge jumps and lets any length N >= 2 work
without padding.

:func:`cdf97_filters` derives the 9/7 convolution filters independently by
splitting the Daubechies polynomial P_4, the tests check that the lifting
factorisation reproduces exactly those filters.
"""
from __future__ import annotations

from math import sqrt

import numpy as np

__all__ = [
    "cdf53_forward", "cdf53_inverse", "cdf97_forward", "cdf97_inverse",
    "cdf97_filters", "lifting_wavedec", "lifting_waverec", "CDF97",
]

# Lifting coefficients of CDF 9/7 (Daubechies & Sweldens, table in sec. 7.8).
CDF97 = dict(
    alpha=-1.586134342059924,
    beta=-0.052980118572961,
    gamma=0.882911075530934,
    delta=0.443506852043971,
    K=1.230174104914001,
)


# Normalise so the analysis lowpass sums to sqrt(2) (PyWavelets "bior4.4" scale).
SCALE_LO = sqrt(2) / CDF97["K"]
SCALE_HI = CDF97["K"] / sqrt(2)


def _split(x: np.ndarray):
    x = np.asarray(x)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("lifting needs a 1D signal with at least 2 samples")
    return x[0::2].copy(), x[1::2].copy()


def _s_right_for_d(s: np.ndarray, nd: int) -> np.ndarray:
    # neighbour x[2i+2] of d[i]; if 2i+2 == N it mirrors to x[N-2] = s[i]
    out = np.empty(nd, dtype=s.dtype)
    for_i = np.arange(nd)
    nxt = for_i + 1
    ok = nxt < len(s)
    out[ok] = s[nxt[ok]]
    out[~ok] = s[for_i[~ok]]
    return out


def _d_neighbours_for_s(d: np.ndarray, ns: int):
    # neighbours x[2i-1], x[2i+1] of s[i]; x[-1] -> x[1] = d[0], x[N] -> x[N-2] = d[-1]
    i = np.arange(ns)
    left = d[np.clip(i - 1, 0, len(d) - 1)]
    left[0] = d[0]
    right = d[np.minimum(i, len(d) - 1)]
    return left, right


def _predict(s, d, coef):
    return d + coef * (s[: len(d)] + _s_right_for_d(s, len(d)))


def _update(s, d, coef):
    left, right = _d_neighbours_for_s(d, len(s))
    return s + coef * (left + right)


# ------------------------------------------------------------- CDF 5/3 -----

def cdf53_forward(x):
    """Reversible integer 5/3 transform.  Returns (low, high) int64 arrays."""
    s, d = _split(np.asarray(x, dtype=np.int64))
    d = d - ((s[: len(d)] + _s_right_for_d(s, len(d))) >> 1)
    left, right = _d_neighbours_for_s(d, len(s))
    s = s + ((left + right + 2) >> 2)
    return s, d


def cdf53_inverse(s, d):
    s = np.asarray(s, dtype=np.int64)
    d = np.asarray(d, dtype=np.int64)
    left, right = _d_neighbours_for_s(d, len(s))
    s = s - ((left + right + 2) >> 2)
    d = d + ((s[: len(d)] + _s_right_for_d(s, len(d))) >> 1)
    out = np.empty(len(s) + len(d), dtype=np.int64)
    out[0::2], out[1::2] = s, d
    return out


# ------------------------------------------------------------- CDF 9/7 -----

def cdf97_forward(x, c=CDF97):
    s, d = _split(np.asarray(x, dtype=float))
    d = _predict(s, d, c["alpha"])
    s = _update(s, d, c["beta"])
    d = _predict(s, d, c["gamma"])
    s = _update(s, d, c["delta"])
    return s * SCALE_LO, d * SCALE_HI


def cdf97_inverse(s, d, c=CDF97):
    s = np.asarray(s, dtype=float) / SCALE_LO
    d = np.asarray(d, dtype=float) / SCALE_HI
    s = _update(s, d, -c["delta"])
    d = _predict(s, d, -c["gamma"])
    s = _update(s, d, -c["beta"])
    d = _predict(s, d, -c["alpha"])
    out = np.empty(len(s) + len(d))
    out[0::2], out[1::2] = s, d
    return out


def cdf97_filters():
    """CDF 9/7 analysis lowpass (9 taps) and synthesis lowpass (7 taps),
    derived from scratch.

    The product of the two lowpass responses must equal the Daubechies
    halfband cos^8(w/2) P_4(sin^2(w/2)) with P_4(y) = 1 + 4y + 10y^2 + 20y^3.
    CDF 9/7 gives the complex conjugate root pair of P_4 (plus four zeros at
    pi) to the 9 tap filter and the real root (plus four zeros at pi) to the
    7 tap filter, which makes both linear phase and nearly orthogonal.
    Both are normalised to sum to sqrt(2).
    """
    roots = np.roots([20.0, 10.0, 4.0, 1.0])
    real = [r.real for r in roots if abs(r.imag) < 1e-12]
    cplx = [r for r in roots if abs(r.imag) >= 1e-12]
    y = np.array([-0.25, 0.5, -0.25])       # sin^2(w/2) as a symmetric z polynomial
    c2 = np.array([0.25, 0.5, 0.25])         # cos^2(w/2)

    def build(factors):
        h = np.array([1.0])
        for _ in range(2):
            h = np.convolve(h, c2)
        for r in factors:
            h = np.convolve(h, y - r * np.array([0.0, 1.0, 0.0]))
        h = np.real(h)
        return h * (sqrt(2) / h.sum())

    return build(cplx), build(real)


# --------------------------------------------------------- multilevel -----

def lifting_wavedec(x, level, kind="97"):
    """Multilevel lifting transform, PyWavelets style list [cA_J, cD_J, ..., cD_1]."""
    fwd = cdf97_forward if kind == "97" else cdf53_forward
    a = np.asarray(x)
    dets = []
    for _ in range(level):
        if len(a) < 2:
            raise ValueError("too many levels for this signal length")
        a, d = fwd(a)
        dets.append(d)
    return [a] + dets[::-1]


def lifting_waverec(coeffs, kind="97"):
    inv = cdf97_inverse if kind == "97" else cdf53_inverse
    a = coeffs[0]
    for d in coeffs[1:]:
        a = inv(a, d)
    return a
