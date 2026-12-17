import numpy as np
import pytest

import wavelet_lab as wl

WAVELETS = ["haar", "db2", "db5", "sym4", "db10"]
MODES = ["periodization", "symmetric"]


@pytest.mark.parametrize("name", WAVELETS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n", [2, 3, 7, 16, 31, 64, 101])
def test_perfect_reconstruction(name, mode, n):
    x = np.random.default_rng(n).standard_normal(n)
    a, d = wl.dwt(x, name, mode)
    np.testing.assert_allclose(wl.idwt(a, d, name, mode)[:n], x, atol=1e-10)
    c = wl.wavedec(x, name, mode)
    np.testing.assert_allclose(wl.waverec(c, name, mode)[:n], x, atol=1e-10)


@pytest.mark.parametrize("name", WAVELETS)
def test_parseval_periodization(name):
    x = np.random.default_rng(1).standard_normal(256)
    c = wl.wavedec(x, name, "periodization", level=4)
    assert sum(np.sum(v ** 2) for v in c) == pytest.approx(np.sum(x ** 2), rel=1e-12)


def test_output_lengths():
    w = wl.get_wavelet("db3")
    a, d = wl.dwt(np.zeros(17), w, "symmetric")
    assert len(a) == (17 + 6 - 1) // 2
    a, d = wl.dwt(np.zeros(17), w, "periodization")
    assert len(a) == 9


def test_polynomials_are_annihilated():
    # dbN detail coefficients vanish on polynomials of degree < N (away from boundaries)
    t = np.arange(128, dtype=float)
    x = 0.5 * t ** 2 - 3 * t + 7
    _, d = wl.dwt(x, "db3", "symmetric")
    np.testing.assert_allclose(d[5:-5], 0, atol=1e-8)


@pytest.mark.parametrize("name", WAVELETS)
@pytest.mark.parametrize("mode", MODES)
def test_matches_pywavelets(name, mode):
    pywt = pytest.importorskip("pywt")
    rng = np.random.default_rng(7)
    for n in (5, 16, 33, 100):
        x = rng.standard_normal(n)
        for mine, ref in zip(wl.dwt(x, name, mode), pywt.dwt(x, name, mode=mode)):
            np.testing.assert_allclose(mine, ref, atol=1e-10)
        level = wl.dwt_max_level(n, wl.get_wavelet(name).length)
        for mine, ref in zip(wl.wavedec(x, name, mode), pywt.wavedec(x, name, mode=mode, level=level)):
            np.testing.assert_allclose(mine, ref, atol=1e-10)
        a, d = pywt.dwt(x, name, mode=mode)
        np.testing.assert_allclose(wl.idwt(a, d, name, mode), pywt.idwt(a, d, name, mode=mode), atol=1e-10)


@pytest.mark.parametrize("mode", MODES)
def test_2d_reconstruction_and_pywavelets(mode):
    img = np.random.default_rng(3).standard_normal((19, 24))
    c = wl.wavedec2(img, "db2", mode, level=2)
    np.testing.assert_allclose(wl.waverec2(c, "db2", mode)[:19, :24], img, atol=1e-10)
    pywt = pytest.importorskip("pywt")
    a, det = wl.dwt2(img, "db2", mode)
    A, DET = pywt.dwt2(img, "db2", mode=mode)
    np.testing.assert_allclose(a, A, atol=1e-10)
    for p, q in zip(det, DET):
        np.testing.assert_allclose(p, q, atol=1e-10)


def test_bad_mode():
    with pytest.raises(ValueError):
        wl.dwt(np.zeros(8), "db2", "zero")
