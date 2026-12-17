import numpy as np
import pytest

from wavelet_lab.filters import daubechies, get_wavelet, phase_nonlinearity, qmf, symlet


def moments(h, p):
    g = qmf(h)
    k = np.arange(len(g), dtype=float)
    k = k - k.mean()  # centred to keep high moments well conditioned
    return np.sum(k ** p * g)


@pytest.mark.parametrize("n", range(1, 21))
def test_daubechies_properties(n):
    h = daubechies(n)
    assert len(h) == 2 * n
    assert h.sum() == pytest.approx(np.sqrt(2), abs=1e-12)
    for m in range(n):  # double shift orthonormality
        assert np.dot(h[2 * m:], h[: len(h) - 2 * m]) == pytest.approx(1.0 if m == 0 else 0.0, abs=1e-11)
    scale = np.sum(np.abs(np.arange(len(h)) - (len(h) - 1) / 2) ** (n - 1)) + 1
    for p in range(n):
        assert abs(moments(h, p)) < 1e-9 * scale


def test_db2_closed_form():
    s3 = np.sqrt(3)
    expected = np.array([1 + s3, 3 + s3, 3 - s3, 1 - s3]) / (4 * np.sqrt(2))
    np.testing.assert_allclose(daubechies(2), expected, atol=1e-15)


def test_db1_is_haar():
    np.testing.assert_allclose(daubechies(1), [2 ** -0.5, 2 ** -0.5])


def test_daubechies_is_minimum_phase():
    # all non trivial zeros strictly inside the unit circle
    for n in (2, 4, 7):
        zeros = np.roots(daubechies(n))
        # np.roots splits the n fold zero at -1 into a small cluster; skip it
        nontrivial = zeros[np.abs(zeros + 1) > 0.05]
        assert np.all(np.abs(nontrivial) < 1)


@pytest.mark.parametrize("n", range(2, 15))
def test_symlet_properties(n):
    h = symlet(n)
    assert h.sum() == pytest.approx(np.sqrt(2), abs=1e-12)
    for m in range(1, n):
        assert abs(np.dot(h[2 * m:], h[: len(h) - 2 * m])) < 1e-10
    g = qmf(h)
    k = np.arange(len(g)) - (len(g) - 1) / 2
    for p in range(n):
        assert abs(moments(h, p)) < 1e-9 * np.sum(np.abs(k ** p * g))
    # never more asymmetric than the minimum phase filter it was searched against
    assert phase_nonlinearity(h) <= phase_nonlinearity(daubechies(n)) + 1e-9


def test_symlets_much_more_linear_than_daubechies():
    for n in (8, 13, 14):
        assert phase_nonlinearity(symlet(n)) < 0.4 * phase_nonlinearity(daubechies(n))


@pytest.mark.parametrize("n", range(1, 21))
def test_daubechies_matches_pywavelets(n):
    pywt = pytest.importorskip("pywt")
    np.testing.assert_allclose(daubechies(n), pywt.Wavelet(f"db{n}").rec_lo, atol=1e-11)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 8, 9, 11])
def test_symlets_match_published_tables(n):
    # Published symlets (Daubechies, Ten Lectures) up to time reversal.  Other
    # orders use a slightly different asymmetry measure in the book; ours are
    # still valid least asymmetric filters (see test_symlet_properties).
    pywt = pytest.importorskip("pywt")
    ref = np.array(pywt.Wavelet(f"sym{n}").rec_lo)
    h = symlet(n)
    assert min(np.abs(h - ref).max(), np.abs(h[::-1] - ref).max()) < 1e-9


def test_get_wavelet_validation():
    with pytest.raises(ValueError):
        get_wavelet("coif3")
    with pytest.raises(ValueError):
        get_wavelet("db0")
    w = get_wavelet("db3")
    np.testing.assert_allclose(w.dec_lo, w.rec_lo[::-1])
    assert get_wavelet(w) is w
