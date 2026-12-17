import numpy as np
import pytest

from wavelet_lab.lifting import (cdf53_forward, cdf53_inverse, cdf97_filters, cdf97_forward,
                                 cdf97_inverse, lifting_wavedec, lifting_waverec)


@pytest.mark.parametrize("n", range(2, 50))
def test_cdf53_lossless(n):
    x = np.random.default_rng(n).integers(-2 ** 20, 2 ** 20, n)
    s, d = cdf53_forward(x)
    assert s.dtype == np.int64 and d.dtype == np.int64
    assert np.array_equal(cdf53_inverse(s, d), x)


def test_cdf53_multilevel_lossless_on_image_row():
    x = np.random.default_rng(0).integers(0, 256, 1000)
    c = lifting_wavedec(x, 5, kind="53")
    assert np.array_equal(lifting_waverec(c, kind="53"), x)


@pytest.mark.parametrize("n", range(2, 50))
def test_cdf97_perfect_reconstruction(n):
    x = np.random.default_rng(n).standard_normal(n)
    s, d = cdf97_forward(x)
    np.testing.assert_allclose(cdf97_inverse(s, d), x, atol=1e-12)


def _impulse_rows(fwd, n=64, i=16):
    rows = [fwd(np.eye(n)[k]) for k in range(n)]
    lo = np.array([r[0][i] for r in rows])
    hi = np.array([r[1][i] for r in rows])
    return lo, hi


def test_lifting_equals_spectral_factorisation():
    """The four lifting steps are a factorisation of exactly the 9/7 pair
    obtained by splitting the roots of P_4."""
    h9, h7 = cdf97_filters()
    lo, hi = _impulse_rows(cdf97_forward)
    np.testing.assert_allclose(lo[28:37], h9, atol=1e-12)
    assert np.abs(lo).sum() == pytest.approx(np.abs(h9).sum())
    modulated = h7 * np.array([(-1) ** (k + 1) for k in range(7)])
    np.testing.assert_allclose(hi[30:37], modulated, atol=1e-12)


def test_cdf97_filters_symmetric_and_vanishing_moments():
    h9, h7 = cdf97_filters()
    np.testing.assert_allclose(h9, h9[::-1], atol=1e-15)
    np.testing.assert_allclose(h7, h7[::-1], atol=1e-15)
    # four zeros at z = -1 each: alternating moments vanish up to order 3
    for h in (h9, h7):
        k = np.arange(len(h)) - (len(h) - 1) / 2
        alt = (-1.0) ** np.arange(len(h))
        for p in range(4):
            assert abs(np.sum(alt * k ** p * h)) < 1e-12


def test_cdf97_matches_pywavelets_bior44():
    pywt = pytest.importorskip("pywt")
    h9, h7 = cdf97_filters()
    w = pywt.Wavelet("bior4.4")
    np.testing.assert_allclose(np.trim_zeros(np.round(w.dec_lo, 15)), h9, atol=1e-12)
    np.testing.assert_allclose(np.trim_zeros(np.round(w.rec_lo, 15)), h7, atol=1e-12)


def test_cdf97_kills_cubics_in_interior():
    t = np.arange(200, dtype=float) / 200
    _, d = cdf97_forward(1 + 2 * t - 5 * t ** 2 + 3 * t ** 3)
    np.testing.assert_allclose(d[3:-3], 0, atol=1e-12)


def test_energy_compaction_on_smooth_signal():
    t = np.linspace(0, 1, 512)
    x = np.sin(2 * np.pi * 3 * t) + 0.5 * t
    c = lifting_wavedec(x, 4)
    detail_energy = sum(np.sum(v ** 2) for v in c[1:])
    assert detail_energy < 1e-2 * np.sum(c[0] ** 2)

