"""Decimated discrete wavelet transform (Mallat's pyramid algorithm).

Two boundary modes are supported:

* ``"periodization"``, circular convolution, output length ceil(N/2).  For an
  orthogonal wavelet and even N this is an orthogonal change of basis, so
  energy is preserved exactly (Parseval).  Odd N is handled by repeating the
  last sample, as PyWavelets does.
* ``"symmetric"``, half sample symmetric extension (x[-1] = x[0]),
  output length floor((N + L − 1)/2).  Redundant but avoids the wrap around
  edge artefacts of periodization on non periodic signals.

Both modes reproduce PyWavelets coefficient for coefficient (see tests), which
is a strong check on the indexing conventions below.
"""
from __future__ import annotations

import numpy as np

from .filters import Wavelet, get_wavelet

__all__ = ["dwt", "idwt", "wavedec", "waverec", "dwt_max_level", "dwt2", "idwt2", "wavedec2", "waverec2"]

MODES = ("periodization", "symmetric")


def _check_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def _circ_analysis(x: np.ndarray, f: np.ndarray) -> np.ndarray:
    """c[i] = sum_j f[j] x[(2i + L/2 − j) mod M]."""
    m, L = len(x), len(f)
    i = np.arange(m // 2)[:, None]
    j = np.arange(L)[None, :]
    idx = (2 * i + L // 2 - j) % m
    return x[idx] @ f


def _circ_synthesis(c: np.ndarray, f_rec: np.ndarray, m: int) -> np.ndarray:
    """Transpose of _circ_analysis for the dual filter f~ = reverse(f_rec)."""
    L = len(f_rec)
    out = np.zeros(m)
    i = np.arange(len(c))[:, None]
    j = np.arange(L)[None, :]
    idx = (2 * i + L // 2 - j) % m
    np.add.at(out, idx.ravel(), (c[:, None] * f_rec[::-1][None, :]).ravel())
    return out


def dwt(x, wavelet="db2", mode="symmetric"):
    """One analysis step: returns (approximation, detail)."""
    _check_mode(mode)
    w = get_wavelet(wavelet)
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("dwt expects a 1D signal with at least 2 samples")
    L = w.length
    if mode == "periodization":
        xp = x if len(x) % 2 == 0 else np.append(x, x[-1])
        return _circ_analysis(xp, w.dec_lo), _circ_analysis(xp, w.dec_hi)
    n_out = (len(x) + L - 1) // 2
    xe = np.pad(x, L - 1, mode="symmetric") if len(x) >= L - 1 else _sym_pad_long(x, L - 1)
    lo = np.convolve(xe, w.dec_lo)[L::2][:n_out]
    hi = np.convolve(xe, w.dec_hi)[L::2][:n_out]
    return lo, hi


def _sym_pad_long(x: np.ndarray, p: int) -> np.ndarray:
    """Half sample symmetric padding that also works when p > len(x)
    (numpy's pad already reflects repeatedly, but we keep it explicit)."""
    n = len(x)
    period = np.concatenate([x, x[::-1]])
    idx = np.arange(-p, n + p)
    return period[idx % (2 * n)]


def idwt(cA, cD, wavelet="db2", mode="symmetric"):
    """Inverse of :func:`dwt`.  For symmetric mode the output has length
    2*len(cA) − L + 2, which is N or N + 1 (trim with the original length)."""
    _check_mode(mode)
    w = get_wavelet(wavelet)
    cA = np.asarray(cA, dtype=float)
    cD = np.asarray(cD, dtype=float)
    if cA.shape != cD.shape:
        raise ValueError("approximation and detail must have equal length")
    L = w.length
    if mode == "periodization":
        m = 2 * len(cA)
        return _circ_synthesis(cA, w.rec_lo, m) + _circ_synthesis(cD, w.rec_hi, m)
    up_a = np.zeros(2 * len(cA))
    up_a[::2] = cA
    up_d = np.zeros(2 * len(cD))
    up_d[::2] = cD
    z = np.convolve(up_a, w.rec_lo) + np.convolve(up_d, w.rec_hi)
    n_out = 2 * len(cA) - L + 2
    return z[L - 2:L - 2 + n_out]


def dwt_max_level(n: int, filter_len: int) -> int:
    """Deepest level at which the last approximation still has >= L-1 samples."""
    if filter_len < 2 or n < filter_len - 1:
        return 0
    return int(np.floor(np.log2(n / (filter_len - 1))))


def wavedec(x, wavelet="db2", mode="symmetric", level=None):
    """Multilevel decomposition: [cA_J, cD_J, cD_{J-1}, ..., cD_1]."""
    w = get_wavelet(wavelet)
    x = np.asarray(x, dtype=float)
    if level is None:
        level = dwt_max_level(len(x), w.length)
    if level < 0:
        raise ValueError("level must be non negative")
    details = []
    a = x
    for _ in range(level):
        a, d = dwt(a, w, mode)
        details.append(d)
    return [a] + details[::-1]


def waverec(coeffs, wavelet="db2", mode="symmetric"):
    """Inverse of :func:`wavedec`.  Lengths are reconciled level by level the
    same way PyWavelets does: a reconstructed approximation that is one sample
    too long is trimmed to match the next detail band."""
    w = get_wavelet(wavelet)
    a = np.asarray(coeffs[0], dtype=float)
    for d in coeffs[1:]:
        d = np.asarray(d, dtype=float)
        if len(a) == len(d) + 1:
            a = a[:-1]
        a = idwt(a, d, w, mode)
    return a


# ----------------------------------------------------------------- 2D -----

def _apply_axis(fn, arr, axis):
    moved = np.moveaxis(arr, axis, -1)
    rows = [fn(r) for r in moved.reshape(-1, moved.shape[-1])]
    out = np.array(rows).reshape(moved.shape[:-1] + (len(rows[0]),))
    return np.moveaxis(out, -1, axis)


def dwt2(img, wavelet="haar", mode="symmetric"):
    """Separable 2D step: returns cA, (cH, cV, cD) like PyWavelets.

    Axis 0 is filtered first, then axis 1; the two 1D operators commute, so
    the order only matters for naming, which follows PyWavelets: cH is the
    detail along axis 0 (horizontal edges), cV the detail along axis 1."""
    w = get_wavelet(wavelet)
    img = np.asarray(img, dtype=float)
    lo = _apply_axis(lambda r: dwt(r, w, mode)[0], img, 0)
    hi = _apply_axis(lambda r: dwt(r, w, mode)[1], img, 0)
    cA = _apply_axis(lambda r: dwt(r, w, mode)[0], lo, 1)
    cV = _apply_axis(lambda r: dwt(r, w, mode)[1], lo, 1)
    cH = _apply_axis(lambda r: dwt(r, w, mode)[0], hi, 1)
    cD = _apply_axis(lambda r: dwt(r, w, mode)[1], hi, 1)
    return cA, (cH, cV, cD)


def _idwt_pair_axis(a, d, w, mode, axis):
    ma = np.moveaxis(a, axis, -1)
    md = np.moveaxis(d, axis, -1)
    shp = ma.shape[:-1]
    rows = [idwt(x, y, w, mode) for x, y in zip(ma.reshape(-1, ma.shape[-1]), md.reshape(-1, md.shape[-1]))]
    out = np.array(rows).reshape(shp + (len(rows[0]),))
    return np.moveaxis(out, -1, axis)


def idwt2(coeffs, wavelet="haar", mode="symmetric"):
    w = get_wavelet(wavelet)
    cA, (cH, cV, cD) = coeffs
    lo = _idwt_pair_axis(np.asarray(cA, float), np.asarray(cV, float), w, mode, 1)
    hi = _idwt_pair_axis(np.asarray(cH, float), np.asarray(cD, float), w, mode, 1)
    return _idwt_pair_axis(lo, hi, w, mode, 0)


def wavedec2(img, wavelet="haar", mode="symmetric", level=None):
    w = get_wavelet(wavelet)
    img = np.asarray(img, dtype=float)
    if level is None:
        level = dwt_max_level(min(img.shape), w.length)
    out = []
    a = img
    for _ in range(level):
        a, det = dwt2(a, w, mode)
        out.append(det)
    return [a] + out[::-1]


def waverec2(coeffs, wavelet="haar", mode="symmetric"):
    w = get_wavelet(wavelet)
    a = np.asarray(coeffs[0], float)
    for det in coeffs[1:]:
        target = det[0].shape
        a = a[:target[0], :target[1]]
        a = idwt2((a, det), w, mode)
    return a
