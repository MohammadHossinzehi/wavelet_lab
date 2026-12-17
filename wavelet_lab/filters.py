"""Orthogonal wavelet filters derived from first principles.

Daubechies' construction: an orthonormal lowpass filter with N vanishing
moments has frequency response

    |H(w)|^2 = 2 cos^(2N)(w/2) P(sin^2(w/2)),
    P(y) = sum_{k=0}^{N−1} binom(N−1+k, k) y^k.

Every root y_r of P maps to a reciprocal pair of z plane roots through
y = (2 − z − 1/z)/4.  Taking one root of each pair is a *spectral
factorisation* of |H|^2.  Picking the root inside the unit circle every time
gives the minimum phase Daubechies filter (dbN).  Searching all choices for
the one whose phase is closest to linear gives the symlets (symN).

No coefficient table is stored anywhere in this module.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from math import comb, sqrt

import numpy as np

__all__ = ["Wavelet", "daubechies", "symlet", "haar", "qmf", "phase_nonlinearity", "get_wavelet"]

SQRT2 = sqrt(2.0)


def qmf(h: np.ndarray) -> np.ndarray:
    """Quadrature mirror highpass: g[k] = (−1)^k h[L−1−k]."""
    h = np.asarray(h, dtype=float)
    signs = np.where(np.arange(len(h)) % 2 == 0, 1.0, -1.0)
    return signs * h[::-1]


def _p_roots(n: int) -> np.ndarray:
    """Roots (in y) of the Daubechies polynomial P_N(y)."""
    coeffs = [comb(n - 1 + k, k) for k in range(n)]
    if n == 1:
        return np.array([], dtype=complex)
    return np.roots(coeffs[::-1]).astype(complex)  # np.roots wants highest power first


def _polish_y_root(y: complex, n: int, steps: int = 4) -> complex:
    """A few Newton steps on P_N to recover accuracy lost by np.roots."""
    ks = np.arange(n)
    c = np.array([comb(n - 1 + k, k) for k in ks], dtype=float)
    for _ in range(steps):
        p = np.sum(c * y ** ks)
        dp = np.sum(c[1:] * ks[1:] * y ** (ks[1:] - 1))
        if dp == 0:
            break
        y = y - p / dp
    return y


def _z_pair(y: complex) -> tuple[complex, complex]:
    """Solve z^2 − (2 − 4y) z + 1 = 0; returns (inside, outside) the unit circle."""
    b = 2.0 - 4.0 * y
    disc = np.sqrt(b * b - 4.0 + 0j)
    z1, z2 = (b + disc) / 2.0, (b - disc) / 2.0
    return (z1, z2) if abs(z1) < abs(z2) else (z2, z1)


def _groups(n: int) -> list[list[complex]]:
    """Group y roots so each group yields real filter coefficients
    (a real root alone, a complex root together with its conjugate)."""
    ys = [_polish_y_root(y, n) for y in _p_roots(n)]
    groups: list[list[complex]] = []
    used = [False] * len(ys)
    for i, y in enumerate(ys):
        if used[i]:
            continue
        used[i] = True
        if abs(y.imag) < 1e-9 * max(1.0, abs(y)):
            groups.append([complex(y.real, 0.0)])
            continue
        j = min((k for k in range(len(ys)) if not used[k]), key=lambda k: abs(ys[k] - np.conj(y)))
        used[j] = True
        groups.append([y, np.conj(y)])
    return groups


def _filter_from_roots(n: int, zroots: list[complex]) -> np.ndarray:
    roots = [-1.0 + 0j] * n + list(zroots)
    h = np.real(np.poly(roots))
    return h * (SQRT2 / h.sum())


def daubechies(n: int) -> np.ndarray:
    """Minimum phase Daubechies lowpass (length 2n), first tap largest energy side."""
    if n < 1:
        raise ValueError("need at least one vanishing moment")
    zs = [_z_pair(y)[0] for g in _groups(n) for y in g]
    return _filter_from_roots(n, zs)


def phase_nonlinearity(h: np.ndarray, samples: int = 512) -> float:
    """RMS deviation of the unwrapped phase of H(e^{iw}) on (0, pi) from its
    least squares straight line.  Zero exactly for linear phase filters."""
    h = np.asarray(h, dtype=float)
    w = np.linspace(1e-3, np.pi - 1e-3, samples)
    H = np.exp(-1j * np.outer(w, np.arange(len(h)))) @ h
    phase = np.unwrap(np.angle(H))
    A = np.vstack([w, np.ones_like(w)]).T
    coef, *_ = np.linalg.lstsq(A, phase, rcond=None)
    return float(np.sqrt(np.mean((phase - A @ coef) ** 2)))


def symlet(n: int) -> np.ndarray:
    """Least asymmetric orthonormal filter with n vanishing moments.

    Exhaustive search over the 2^(groups) spectral factorisations; a choice and
    its mirror image give time reversed filters, so only half are scored.
    Ties are broken toward the filter whose energy centre is right of middle,
    matching the usual published convention.
    """
    groups = _groups(n)
    if not groups:
        return daubechies(n)
    best = None
    for choice in itertools.product((0, 1), repeat=len(groups)):
        if choice[0] == 1:
            continue  # mirror of a choice already scored
        zs = [_z_pair(y)[c] for g, c in zip(groups, choice) for y in g]
        h = _filter_from_roots(n, zs)
        score = phase_nonlinearity(h)
        if best is None or score < best[0] - 1e-12:
            best = (score, h)
    h = best[1]
    k = np.arange(len(h))
    centre = np.sum(k * h ** 2)
    if centre < (len(h) - 1) / 2:
        h = h[::-1].copy()
    return h


def haar() -> np.ndarray:
    return np.array([1.0, 1.0]) / SQRT2


@dataclass(frozen=True)
class Wavelet:
    """Two channel filter bank in *reconstruction* (synthesis) orientation.

    ``rec_lo``/``rec_hi`` are the synthesis filters; analysis filters are their
    time reverses for orthogonal wavelets, or come from the dual pair for
    biorthogonal ones.
    """

    name: str
    rec_lo: np.ndarray
    rec_hi: np.ndarray
    dec_lo: np.ndarray
    dec_hi: np.ndarray
    orthogonal: bool = True
    vanishing_moments: int = 0
    extra: dict = field(default_factory=dict, compare=False)

    @property
    def length(self) -> int:
        return len(self.dec_lo)

    @classmethod
    def from_lowpass(cls, name: str, h: np.ndarray, moments: int) -> "Wavelet":
        h = np.asarray(h, dtype=float)
        g = qmf(h)
        return cls(name, h.copy(), g, h[::-1].copy(), g[::-1].copy(), True, moments)


def get_wavelet(name: str | Wavelet) -> Wavelet:
    """'haar', 'dbN' or 'symN' (N >= 1)."""
    if isinstance(name, Wavelet):
        return name
    key = name.lower()
    if key == "haar":
        return Wavelet.from_lowpass("haar", haar(), 1)
    for prefix, fn in (("db", daubechies), ("sym", symlet)):
        if key.startswith(prefix) and key[len(prefix):].isdigit():
            n = int(key[len(prefix):])
            if not 1 <= n <= 20:
                raise ValueError(f"{prefix}N supports 1 <= N <= 20, got {n}")
            if prefix == "sym" and n > 14:
                raise ValueError("symlet search is exponential; N <= 14 supported")
            return Wavelet.from_lowpass(key, fn(n), n)
    raise ValueError(f"unknown wavelet {name!r}")
