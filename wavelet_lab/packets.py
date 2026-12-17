"""Wavelet packets and Coifman Wickerhauser best basis selection.

The plain DWT only ever splits the lowpass band.  A wavelet packet tree splits
*every* band, giving a binary tree of depth D whose admissible subtrees are
all orthonormal bases (when the transform is orthogonal, i.e. periodization
with an orthogonal wavelet on a length divisible by 2^D).  There are
A(D) = A(D-1)^2 + 1 such bases, 677 at depth 4, ~4.6e5 at depth 5, yet the
one minimising an *additive* cost is found bottom up in O(N D) by comparing
each parent's cost with the best cost of its two children.

Node paths are strings over {"a", "d"}: "" is the root, "ad" is the detail of
the approximation of the root.  Children are kept in *natural* (filter bank)
order, not frequency order.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np

from .filters import get_wavelet
from .transform import dwt, idwt

__all__ = ["WaveletPacket", "COSTS", "shannon_cost", "log_energy_cost", "lp_cost", "threshold_cost", "enumerate_bases"]


def shannon_cost(c: np.ndarray, total_energy: float = 1.0) -> float:
    """Additive Shannon cost  -sum p log p  with p = c^2 / E (E fixed for the
    whole tree, so the cost stays additive across nodes)."""
    p = np.asarray(c, float) ** 2 / total_energy
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def log_energy_cost(c: np.ndarray, total_energy: float = 1.0) -> float:
    c2 = np.asarray(c, float) ** 2
    c2 = c2[c2 > 0]
    return float(np.sum(np.log(c2)))


def lp_cost(c: np.ndarray, total_energy: float = 1.0, p: float = 1.0) -> float:
    return float(np.sum(np.abs(np.asarray(c, float)) ** p))


def threshold_cost(c: np.ndarray, total_energy: float = 1.0, t: float = 1e-3) -> float:
    """Number of coefficients above t*sqrt(E): a direct compression measure."""
    return float(np.sum(np.abs(c) > t * np.sqrt(total_energy)))


COSTS: Dict[str, Callable] = {
    "shannon": shannon_cost,
    "log_energy": log_energy_cost,
    "l1": lp_cost,
    "threshold": threshold_cost,
}


class WaveletPacket:
    def __init__(self, x, wavelet="db4", mode="periodization", maxlevel=None):
        self.wavelet = get_wavelet(wavelet)
        self.mode = mode
        self.data = np.asarray(x, dtype=float)
        n = len(self.data)
        if maxlevel is None:
            maxlevel = 0
            while n % (2 ** (maxlevel + 1)) == 0 and n // 2 ** (maxlevel + 1) >= self.wavelet.length:
                maxlevel += 1
        if mode == "periodization" and n % (2 ** maxlevel):
            raise ValueError("periodization packets need length divisible by 2**maxlevel")
        self.maxlevel = maxlevel
        self.nodes: Dict[str, np.ndarray] = {"": self.data}
        frontier = [""]
        for _ in range(maxlevel):
            nxt = []
            for path in frontier:
                a, d = dwt(self.nodes[path], self.wavelet, mode)
                self.nodes[path + "a"], self.nodes[path + "d"] = a, d
                nxt += [path + "a", path + "d"]
            frontier = nxt
        self.energy = float(np.sum(self.data ** 2)) or 1.0

    # ------------------------------------------------------------------
    def level_paths(self, level: int) -> List[str]:
        return sorted((p for p in self.nodes if len(p) == level), key=lambda s: s.replace("a", "0").replace("d", "1"))

    def cost(self, path: str, cost="shannon") -> float:
        fn = COSTS[cost] if isinstance(cost, str) else cost
        return fn(self.nodes[path], self.energy)

    def best_basis(self, cost="shannon") -> List[str]:
        """Bottom up dynamic programme; returns the leaves of the optimal subtree."""
        best_cost: Dict[str, float] = {}
        best_leaves: Dict[str, List[str]] = {}
        for level in range(self.maxlevel, -1, -1):
            for path in self.level_paths(level):
                own = self.cost(path, cost)
                if level == self.maxlevel:
                    best_cost[path], best_leaves[path] = own, [path]
                    continue
                kids = best_cost[path + "a"] + best_cost[path + "d"]
                if own <= kids:
                    best_cost[path], best_leaves[path] = own, [path]
                else:
                    best_cost[path] = kids
                    best_leaves[path] = best_leaves[path + "a"] + best_leaves[path + "d"]
        self._best_cost = best_cost[""]
        return best_leaves[""]

    def basis_cost(self, leaves: List[str], cost="shannon") -> float:
        return sum(self.cost(p, cost) for p in leaves)

    def reconstruct(self, leaves: List[str], values: Dict[str, np.ndarray] | None = None) -> np.ndarray:
        """Rebuild the signal from any admissible set of leaves (optionally with
        modified coefficients, e.g. after thresholding)."""
        store = {p: (values[p] if values and p in values else self.nodes[p]) for p in leaves}
        while set(store) != {""}:
            deepest = max(len(p) for p in store)
            for p in [p for p in store if len(p) == deepest]:
                if p not in store:
                    continue
                parent = p[:-1]
                sib_a, sib_d = parent + "a", parent + "d"
                if sib_a not in store or sib_d not in store:
                    raise ValueError(f"leaves are not an admissible basis (missing sibling of {p!r})")
                store[parent] = idwt(store.pop(sib_a), store.pop(sib_d), self.wavelet, self.mode)
        return store[""][: len(self.data)]


def enumerate_bases(maxlevel: int, path: str = "") -> List[List[str]]:
    """All admissible bases (as leaf lists) of a tree of the given depth -
    the brute force oracle for :meth:`WaveletPacket.best_basis`."""
    if len(path) == maxlevel:
        return [[path]]
    out = [[path]]
    for left in enumerate_bases(maxlevel, path + "a"):
        for right in enumerate_bases(maxlevel, path + "d"):
            out.append(left + right)
    return out
