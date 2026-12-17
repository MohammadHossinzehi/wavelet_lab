import numpy as np
import pytest

from wavelet_lab.packets import WaveletPacket, enumerate_bases
from wavelet_lab.signals import make


def test_number_of_admissible_bases():
    # A(d) = A(d-1)^2 + 1
    assert [len(enumerate_bases(d)) for d in range(5)] == [1, 2, 5, 26, 677]


@pytest.mark.parametrize("cost", ["shannon", "log_energy", "l1", "threshold"])
@pytest.mark.parametrize("signal", ["doppler", "bumps", "noise"])
def test_best_basis_equals_bruteforce(cost, signal):
    if signal == "noise":
        x = np.random.default_rng(2).standard_normal(256)
    else:
        x, _ = make(signal, 256)
    wp = WaveletPacket(x, "db2", maxlevel=4)
    best = wp.best_basis(cost)
    brute = min(wp.basis_cost(b, cost) for b in enumerate_bases(4))
    assert wp.basis_cost(best, cost) == pytest.approx(brute, rel=1e-12, abs=1e-12)


def test_every_admissible_basis_reconstructs_and_preserves_energy():
    x = np.random.default_rng(5).standard_normal(64)
    wp = WaveletPacket(x, "sym4", maxlevel=3)
    for basis in enumerate_bases(3):
        np.testing.assert_allclose(wp.reconstruct(basis), x, atol=1e-11)
        assert sum(np.sum(wp.nodes[p] ** 2) for p in basis) == pytest.approx(np.sum(x ** 2), rel=1e-12)


def test_reconstruct_rejects_non_basis():
    wp = WaveletPacket(np.arange(32.0), "haar", maxlevel=2)
    with pytest.raises(ValueError):
        wp.reconstruct(["aa", "d"])  # 'ad' missing


def test_best_basis_beats_dwt_on_chirp():
    t = np.linspace(0, 1, 1024, endpoint=False)
    x = np.sin(2 * np.pi * (50 * t + 150 * t ** 2))  # oscillatory: packets should win
    wp = WaveletPacket(x, "db8", maxlevel=5)
    dwt_basis = ["aaaaa"] + ["a" * j + "d" for j in range(4, -1, -1)]
    assert wp.basis_cost(wp.best_basis()) < 0.8 * wp.basis_cost(dwt_basis)
