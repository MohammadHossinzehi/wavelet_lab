"""Wavelet shrinkage denoising.

Model: y = f + sigma * z, z ~ N(0, I).  An orthogonal DWT maps white noise to
white noise, while a piecewise smooth f becomes *sparse*: a few large
coefficients near edges, the rest tiny.  Shrinking small coefficients
therefore removes mostly noise.

Implemented rules (all per detail level, approximation left untouched):

* VisuShrink: universal threshold sigma*sqrt(2 log n); near minimax,
  visually smooth, but over smooths.
* SureShrink: per level, minimise Stein's Unbiased Risk Estimate of soft
  thresholding (exact O(n log n) search over the candidate thresholds),
  falling back to the universal threshold when the level looks too sparse
  for SURE to be reliable (the hybrid rule of Donoho & Johnstone 1995).
* BayesShrink: t = sigma^2 / sigma_x from a Laplacian prior fit per level
  (Chang, Yu & Vetterli 2000).

sigma is estimated robustly by MAD of the finest detail coefficients.
``translation_invariant=True`` thresholds the stationary transform instead
(Coifman Donoho cycle spinning over all shifts at once).
"""
from __future__ import annotations

import numpy as np

from .filters import get_wavelet
from .swt import iswt, swt
from .transform import dwt_max_level, wavedec, waverec

__all__ = [
    "soft", "hard", "mad_sigma", "universal_threshold", "sure_risk", "sure_threshold",
    "sure_threshold_bruteforce", "sureshrink_threshold", "bayes_threshold", "denoise", "snr_db",
]

MAD_TO_SIGMA = 0.6744897501960817  # Phi^{-1}(3/4)


def soft(x, t):
    x = np.asarray(x, float)
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


def hard(x, t):
    x = np.asarray(x, float)
    return np.where(np.abs(x) > t, x, 0.0)


def mad_sigma(d):
    d = np.asarray(d, float)
    return float(np.median(np.abs(d)) / MAD_TO_SIGMA)


def universal_threshold(n, sigma=1.0):
    return float(sigma * np.sqrt(2.0 * np.log(n)))


def sure_risk(x, t):
    """Stein's unbiased estimate of E||soft(x, t) − mu||^2 for x ~ N(mu, I)."""
    x = np.asarray(x, float)
    a = np.abs(x)
    return float(len(x) - 2 * np.sum(a <= t) + np.sum(np.minimum(a, t) ** 2))


def sure_threshold(x):
    """argmin_t SURE(t) over t in {0} U {|x_i|}, in O(n log n).

    For t = a_(k) (k th smallest |x|, 0 based) and distinct values:
        SURE = n − 2(k+1) + sum_{i<=k} a_(i)^2 + (n − k − 1) a_(k)^2.
    """
    a = np.sort(np.abs(np.asarray(x, float)))
    n = len(a)
    if n == 0:
        return 0.0
    cs = np.cumsum(a ** 2)
    k = np.arange(n)
    risks = n - 2 * (k + 1) + cs + (n - k - 1) * a ** 2
    i = int(np.argmin(risks))
    zero_risk = float(n - 2 * np.sum(a == 0))
    return 0.0 if zero_risk < risks[i] else float(a[i])


def sure_threshold_bruteforce(x):
    """O(n^2) oracle: evaluate SURE at every candidate threshold directly."""
    cands = np.concatenate([[0.0], np.abs(np.asarray(x, float))])
    risks = [sure_risk(x, t) for t in cands]
    return float(cands[int(np.argmin(risks))])


def sureshrink_threshold(x):
    """Hybrid SureShrink threshold for unit variance coefficients."""
    x = np.asarray(x, float)
    n = len(x)
    tu = universal_threshold(n)
    eta = (np.sum(x ** 2) - n) / n
    crit = np.log2(n) ** 1.5 / np.sqrt(n)
    if eta <= crit:
        return tu
    return min(sure_threshold(x), tu)


def bayes_threshold(x, sigma):
    x = np.asarray(x, float)
    var_x = max(np.mean(x ** 2) - sigma ** 2, 0.0)
    if var_x == 0.0:
        return float(np.max(np.abs(x))) if len(x) else 0.0
    return float(sigma ** 2 / np.sqrt(var_x))


def _threshold_for(d, sigma, method, n_total):
    if method == "visu":
        return universal_threshold(n_total, sigma)
    if method == "sure":
        return sigma * sureshrink_threshold(d / sigma) if sigma > 0 else 0.0
    if method == "bayes":
        return bayes_threshold(d, sigma)
    raise ValueError(f"unknown method {method!r}")


def denoise(y, wavelet="sym8", method="sure", level=None, rule="soft", sigma=None,
            translation_invariant=False, mode="periodization", return_info=False):
    """Denoise a 1D signal.  Returns the estimate (and a dict of thresholds/
    sigma if ``return_info``)."""
    w = get_wavelet(wavelet)
    y = np.asarray(y, float)
    n = len(y)
    shrink = soft if rule == "soft" else hard
    if level is None:
        level = max(1, min(dwt_max_level(n, w.length), int(np.log2(n)) - 4))
    info = {"level": level, "thresholds": []}

    if translation_invariant:
        level = min(level, int(np.log2(n & -n)))  # swt needs n divisible by 2^level
        info["level"] = level
        coeffs = swt(y, w, level)
        s = sigma if sigma is not None else mad_sigma(coeffs[-1][1])  # finest SWT detail
        info["sigma"] = s * np.sqrt(2) if sigma is None else s
        out = []
        for idx, (a, d) in enumerate(coeffs):
            j = level - idx                    # 1 = finest
            sj = s / 2 ** ((j - 1) / 2) if sigma is None else sigma / 2 ** (j / 2)
            t = _threshold_for(d, sj, method, n)
            info["thresholds"].append(t)
            out.append((a, shrink(d, t)))
        est = iswt(out, w)
    else:
        coeffs = wavedec(y, w, mode, level)
        s = sigma if sigma is not None else mad_sigma(coeffs[-1])
        info["sigma"] = s
        new = [coeffs[0]]
        for d in coeffs[1:]:
            t = _threshold_for(d, s, method, n)
            info["thresholds"].append(t)
            new.append(shrink(d, t))
        est = waverec(new, w, mode)[:n]
    return (est, info) if return_info else est


def snr_db(clean, estimate):
    clean = np.asarray(clean, float)
    err = clean - np.asarray(estimate, float)
    return float(10 * np.log10(np.sum(clean ** 2) / np.sum(err ** 2)))
