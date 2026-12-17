"""Donoho Johnstone test signals (Donoho & Johnstone, 1994): the standard
benchmark for wavelet shrinkage.  Each is rescaled to standard deviation
``snr`` so that adding N(0, 1) noise gives the requested signal to noise ratio."""
from __future__ import annotations

import numpy as np

__all__ = ["blocks", "bumps", "heavisine", "doppler", "SIGNALS", "make"]

_T = np.array([.1, .13, .15, .23, .25, .40, .44, .65, .76, .78, .81])


def _grid(n):
    return np.arange(1, n + 1) / n


def blocks(n):
    h = np.array([4, -5, 3, -4, 5, -4.2, 2.1, 4.3, -3.1, 2.1, -4.2])
    t = _grid(n)
    return np.sum(h[:, None] * (1 + np.sign(t[None, :] - _T[:, None])) / 2, axis=0)


def bumps(n):
    h = np.array([4, 5, 3, 4, 5, 4.2, 2.1, 4.3, 3.1, 5.1, 4.2])
    w = np.array([.005, .005, .006, .01, .01, .03, .01, .01, .005, .008, .005])
    t = _grid(n)
    return np.sum(h[:, None] * (1 + np.abs((t[None, :] - _T[:, None]) / w[:, None])) ** -4, axis=0)


def heavisine(n):
    t = _grid(n)
    return 4 * np.sin(4 * np.pi * t) - np.sign(t - .3) - np.sign(.72 - t)


def doppler(n):
    t = _grid(n)
    return np.sqrt(t * (1 - t)) * np.sin(2 * np.pi * 1.05 / (t + .05))


SIGNALS = {"blocks": blocks, "bumps": bumps, "heavisine": heavisine, "doppler": doppler}


def make(name, n=2048, snr=7.0, sigma=1.0, seed=0):
    """Return (clean, noisy) with clean scaled to std ``snr`` and noise std ``sigma``."""
    f = SIGNALS[name](n)
    f = f / f.std() * snr
    rng = np.random.default_rng(seed)
    return f, f + sigma * rng.standard_normal(n)
