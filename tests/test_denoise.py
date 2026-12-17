import numpy as np
import pytest

from wavelet_lab.denoise import (bayes_threshold, denoise, hard, mad_sigma, snr_db, soft, sure_risk,
                                 sure_threshold, sure_threshold_bruteforce, sureshrink_threshold,
                                 universal_threshold)
from wavelet_lab.signals import SIGNALS, make


def test_soft_hard():
    x = np.array([-3.0, -1.0, 0.5, 2.0])
    np.testing.assert_allclose(soft(x, 1.0), [-2, 0, 0, 1])
    np.testing.assert_allclose(hard(x, 1.0), [-3, 0, 0, 2])


@pytest.mark.parametrize("seed", range(30))
def test_fast_sure_matches_bruteforce(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 300)
    mu = np.where(rng.random(n) < 0.1, rng.normal(0, 5, n), 0)
    x = mu + rng.standard_normal(n)
    t_fast, t_slow = sure_threshold(x), sure_threshold_bruteforce(x)
    assert sure_risk(x, t_fast) == pytest.approx(sure_risk(x, t_slow), abs=1e-9)


def test_sure_is_unbiased():
    """Monte Carlo: mean SURE == mean true loss of soft thresholding."""
    rng = np.random.default_rng(0)
    mu = np.concatenate([np.zeros(150), rng.normal(0, 4, 50)])
    t = 1.3
    est, true = [], []
    for _ in range(3000):
        x = mu + rng.standard_normal(len(mu))
        est.append(sure_risk(x, t))
        true.append(np.sum((soft(x, t) - mu) ** 2))
    assert np.mean(est) == pytest.approx(np.mean(true), rel=0.02)


def test_sparse_level_falls_back_to_universal():
    x = np.random.default_rng(1).standard_normal(1024)  # pure noise is maximally sparse
    assert sureshrink_threshold(x) == pytest.approx(universal_threshold(1024))


def test_mad_sigma_is_robust():
    rng = np.random.default_rng(2)
    d = 2.0 * rng.standard_normal(20000)
    d[:500] += 50  # 2.5% huge outliers (edges) barely move the MAD
    assert mad_sigma(d) == pytest.approx(2.0, rel=0.05)


def test_bayes_threshold_edge_cases():
    assert bayes_threshold(np.zeros(4) + 0.1, sigma=1.0) == pytest.approx(0.1)
    x = np.random.default_rng(3).normal(0, 3, 10000)
    assert bayes_threshold(x, 1.0) == pytest.approx(1 / np.sqrt(8), rel=0.05)


@pytest.mark.parametrize("name", sorted(SIGNALS))
@pytest.mark.parametrize("method", ["visu", "sure", "bayes"])
@pytest.mark.parametrize("ti", [False, True])
def test_denoising_beats_noisy_input(name, method, ti):
    f, y = make(name, 2048, snr=7, seed=11)
    est, info = denoise(y, "sym8", method, translation_invariant=ti, return_info=True)
    assert info["sigma"] == pytest.approx(1.0, rel=0.1)
    if method == "visu" and name in ("blocks", "bumps") and not ti:
        # VisuShrink is known to over smooth jumps and narrow spikes
        assert snr_db(f, est) > snr_db(f, y) - 2
    else:
        assert snr_db(f, est) > snr_db(f, y) + 0.5


def test_sure_beats_visu_on_doppler_and_ti_helps():
    f, y = make("doppler", 2048, seed=4)
    visu = snr_db(f, denoise(y, "sym8", "visu"))
    sure = snr_db(f, denoise(y, "sym8", "sure"))
    sure_ti = snr_db(f, denoise(y, "sym8", "sure", translation_invariant=True))
    assert sure > visu + 2
    assert sure_ti > sure


def test_known_sigma_and_hard_rule():
    f, y = make("heavisine", 1024, seed=9)
    est = denoise(y, "db4", "visu", rule="hard", sigma=1.0)
    assert snr_db(f, est) > snr_db(f, y) + 5
