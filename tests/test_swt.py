import numpy as np
import pytest

from wavelet_lab.swt import iswt, swt


@pytest.mark.parametrize("name", ["haar", "db3", "sym5"])
def test_swt_reconstruction_energy_and_shift(name):
    x = np.random.default_rng(0).standard_normal(128)
    c = swt(x, name, 4)
    np.testing.assert_allclose(iswt(c, name), x, atol=1e-12)
    # Parseval tight frame level by level
    prev = np.sum(x ** 2)
    for a, d in reversed(c):
        assert np.sum(a ** 2) + np.sum(d ** 2) == pytest.approx(prev, rel=1e-12)
        prev = np.sum(a ** 2)
    # shift equivariance for *every* shift, unlike the decimated DWT
    for s in (1, 3, 17):
        cs = swt(np.roll(x, s), name, 4)
        for (a, d), (as_, ds) in zip(c, cs):
            np.testing.assert_allclose(np.roll(a, s), as_, atol=1e-12)
            np.testing.assert_allclose(np.roll(d, s), ds, atol=1e-12)


def test_swt_matches_pywavelets_up_to_alignment():
    pywt = pytest.importorskip("pywt")
    x = np.random.default_rng(1).standard_normal(64)
    for (a, d), (A, D) in zip(swt(x, "db2", 3), pywt.swt(x, "db2", 3, norm=True)):
        shifts = [s for s in range(64) if np.allclose(np.roll(a, s), A, atol=1e-10)]
        assert shifts, "no circular alignment reproduces PyWavelets"
        np.testing.assert_allclose(np.roll(d, shifts[0]), D, atol=1e-10)


def test_swt_length_check():
    with pytest.raises(ValueError):
        swt(np.zeros(100), "db2", 3)
