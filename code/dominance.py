"""First- and second-order stochastic dominance tests
following Davidson & Duclos (2000).

Strategy A first-order dominates strategy B if F_A(u) <= F_B(u) for all u
with strict inequality somewhere.
Strategy A second-order dominates B if D2_A(u) <= D2_B(u) for all u
where D2_a(u) = integral_{-inf}^u F_a(t) dt.
"""

from __future__ import annotations

import numpy as np


def cdf(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    samples = np.sort(samples)
    return np.searchsorted(samples, grid, side="right") / samples.size


def fsd_test(samples_A: np.ndarray, samples_B: np.ndarray, n_grid: int = 200) -> dict:
    lo = float(min(samples_A.min(), samples_B.min()))
    hi = float(max(samples_A.max(), samples_B.max()))
    grid = np.linspace(lo, hi, n_grid)
    F_A = cdf(samples_A, grid)
    F_B = cdf(samples_B, grid)
    diff = F_A - F_B  # < 0 favours A
    fsd_A = bool(np.all(diff <= 1e-9) and np.any(diff < -1e-9))
    fsd_B = bool(np.all(diff >= -1e-9) and np.any(diff > 1e-9))
    return dict(fsd_A_dominates_B=fsd_A, fsd_B_dominates_A=fsd_B,
                sup_diff=float(np.max(np.abs(diff))),
                grid_min=lo, grid_max=hi)


def ssd_test(samples_A: np.ndarray, samples_B: np.ndarray, n_grid: int = 200) -> dict:
    lo = float(min(samples_A.min(), samples_B.min()))
    hi = float(max(samples_A.max(), samples_B.max()))
    grid = np.linspace(lo, hi, n_grid)
    F_A = cdf(samples_A, grid)
    F_B = cdf(samples_B, grid)
    dx = grid[1] - grid[0]
    D2_A = np.cumsum(F_A) * dx
    D2_B = np.cumsum(F_B) * dx
    diff = D2_A - D2_B  # < 0 favours A
    ssd_A = bool(np.all(diff <= 1e-9) and np.any(diff < -1e-9))
    ssd_B = bool(np.all(diff >= -1e-9) and np.any(diff > 1e-9))
    return dict(ssd_A_dominates_B=ssd_A, ssd_B_dominates_A=ssd_B,
                sup_diff=float(np.max(np.abs(diff))))
