"""Command line interface:  python -m wavelet_lab <command> ...

  filters  NAME                 print a derived filter and check its properties
  denoise  --signal doppler     denoise a Donoho Johnstone test signal
  bench                         SNR table: every signal x every shrinkage rule
  basis    --signal bumps       wavelet packet best basis vs the DWT basis
  lossless --signal heavisine   reversible integer CDF 5/3: entropy before and after
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from .denoise import denoise, snr_db
from .filters import get_wavelet, phase_nonlinearity
from .lifting import lifting_wavedec, lifting_waverec
from .packets import WaveletPacket
from .signals import SIGNALS, make


def cmd_filters(a):
    w = get_wavelet(a.name)
    h = w.rec_lo
    k = np.arange(len(h))
    print(f"{w.name}: length {len(h)}, {w.vanishing_moments} vanishing moment(s)")
    for i, c in enumerate(h):
        print(f"  h[{i:2d}] = {c: .16f}")
    print(f"sum h            = {h.sum():.3e} (sqrt 2 = 1.414e+00)")
    ortho = max(abs(np.dot(h[2 * m:], h[:len(h) - 2 * m]) - (m == 0)) for m in range(len(h) // 2))
    print(f"orthonormality   max |<h, h shifted by 2m> - delta| = {ortho:.2e}")
    g = w.rec_hi
    for p in range(w.vanishing_moments):
        print(f"moment {p}: sum k^{p} g[k] = {np.sum(k ** p * g): .2e}")
    print(f"phase nonlinearity (rad RMS) = {phase_nonlinearity(h):.4f}")


def cmd_denoise(a):
    f, y = make(a.signal, a.n, a.snr, seed=a.seed)
    est, info = denoise(y, a.wavelet, a.method, rule=a.rule, translation_invariant=a.ti, return_info=True)
    print(f"signal={a.signal} n={a.n} wavelet={a.wavelet} method={a.method} rule={a.rule} TI={a.ti}")
    print(f"estimated sigma  {info['sigma']:.4f}  (true 1.0)")
    print("thresholds (coarse -> fine): " + " ".join(f"{t:.3f}" for t in info["thresholds"]))
    print(f"SNR in  {snr_db(f, y):6.2f} dB")
    print(f"SNR out {snr_db(f, est):6.2f} dB")
    if a.csv:
        np.savetxt(a.csv, np.column_stack([f, y, est]), delimiter=",", header="clean,noisy,denoised", comments="")
        print(f"wrote {a.csv}")


def cmd_bench(a):
    methods = [(m, ti) for m in ("visu", "sure", "bayes") for ti in (False, True)]
    head = "signal      noisy " + " ".join(f"{m + ('+TI' if ti else ''):>9}" for m, ti in methods)
    print(f"n={a.n}, SNR={a.snr}, wavelet={a.wavelet}, soft thresholding, {a.trials} trial(s); output SNR in dB")
    print(head)
    for name in SIGNALS:
        res = np.zeros(len(methods) + 1)
        for s in range(a.trials):
            f, y = make(name, a.n, a.snr, seed=s)
            res[0] += snr_db(f, y)
            for i, (m, ti) in enumerate(methods):
                res[i + 1] += snr_db(f, denoise(y, a.wavelet, m, translation_invariant=ti))
        res /= a.trials
        print(f"{name:<10} {res[0]:6.2f} " + " ".join(f"{v:9.2f}" for v in res[1:]))


def cmd_basis(a):
    f, _ = make(a.signal, a.n, 1.0, seed=0)
    wp = WaveletPacket(f, a.wavelet, maxlevel=a.depth)
    leaves = wp.best_basis(a.cost)
    dwt_basis = ["a" * wp.maxlevel] + ["a" * j + "d" for j in range(wp.maxlevel - 1, -1, -1)]
    print(f"{a.signal}, n={a.n}, depth {wp.maxlevel}, cost={a.cost}")
    print(f"best basis ({len(leaves)} nodes): {' '.join(leaves)}")
    print(f"  cost {wp.basis_cost(leaves, a.cost):.4f}")
    print(f"DWT basis cost       {wp.basis_cost(dwt_basis, a.cost):.4f}")
    print(f"original (root) cost {wp.cost('', a.cost):.4f}")
    for lvl in range(1, wp.maxlevel + 1):
        print(f"uniform level {lvl} cost {wp.basis_cost(wp.level_paths(lvl), a.cost):.4f}")
    err = np.max(np.abs(wp.reconstruct(leaves) - f))
    print(f"reconstruction error from best basis: {err:.2e}")


def _entropy_bits(v):
    _, counts = np.unique(v, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def cmd_lossless(a):
    f, _ = make(a.signal, a.n, 1.0, seed=0)
    x = np.round(f * a.scale).astype(np.int64)
    c = lifting_wavedec(x, a.levels, kind="53")
    exact = np.array_equal(lifting_waverec(c, kind="53"), x)
    raw = _entropy_bits(x)
    sub = sum(_entropy_bits(v) * len(v) for v in c) / len(x)
    print(f"{a.signal}, n={a.n}, quantised to integers (scale {a.scale}), {a.levels} levels of CDF 5/3")
    print(f"first order entropy, raw samples : {raw:6.3f} bits/sample")
    print(f"first order entropy, subbands    : {sub:6.3f} bits/sample")
    print(f"bit exact reconstruction         : {exact}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="wavelet_lab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("filters")
    s.add_argument("name")
    s.set_defaults(fn=cmd_filters)

    s = sub.add_parser("denoise")
    s.add_argument("--signal", choices=sorted(SIGNALS), default="doppler")
    s.add_argument("--n", type=int, default=2048)
    s.add_argument("--snr", type=float, default=7.0)
    s.add_argument("--wavelet", default="sym8")
    s.add_argument("--method", choices=["visu", "sure", "bayes"], default="sure")
    s.add_argument("--rule", choices=["soft", "hard"], default="soft")
    s.add_argument("--ti", action="store_true", help="translation invariant (stationary) transform")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--csv")
    s.set_defaults(fn=cmd_denoise)

    s = sub.add_parser("bench")
    s.add_argument("--n", type=int, default=2048)
    s.add_argument("--snr", type=float, default=7.0)
    s.add_argument("--wavelet", default="sym8")
    s.add_argument("--trials", type=int, default=5)
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("basis")
    s.add_argument("--signal", choices=sorted(SIGNALS), default="doppler")
    s.add_argument("--n", type=int, default=1024)
    s.add_argument("--wavelet", default="db4")
    s.add_argument("--depth", type=int, default=5)
    s.add_argument("--cost", choices=["shannon", "log_energy", "l1", "threshold"], default="shannon")
    s.set_defaults(fn=cmd_basis)

    s = sub.add_parser("lossless")
    s.add_argument("--signal", choices=sorted(SIGNALS), default="heavisine")
    s.add_argument("--n", type=int, default=1024)
    s.add_argument("--scale", type=float, default=20.0)
    s.add_argument("--levels", type=int, default=5)
    s.set_defaults(fn=cmd_lossless)

    a = p.parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
