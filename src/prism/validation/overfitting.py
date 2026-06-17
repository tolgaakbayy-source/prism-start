"""
Probability of Backtest Overfitting (PBO).

Implements the Combinatorially Symmetric Cross-Validation (CSCV) test
from Bailey, Borwein, López de Prado & Zhu (2014).

Idea: if you try N strategies and pick the best, how often does it
underperform out-of-sample?
    - PBO < 0.2  → strong evidence the result is robust
    - PBO ~ 0.5  → indistinguishable from overfitting random noise
    - PBO > 0.5  → likely overfitted; best in-sample is below median OOS
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class PBOResult:
    pbo: float
    n_trials: int
    n_splits: int
    median_logit_oos: float
    interpretation: str


def probability_of_backtest_overfitting(
    returns_matrix: np.ndarray,
    s: int = 16,
) -> PBOResult:
    """
    Compute PBO via CSCV.

    Args:
        returns_matrix: (T, N) array. T time periods, N strategy variants.
                        Each column is one strategy's return series.
        s: number of submatrices (must be even). Recommended 16.

    Returns:
        PBOResult with `pbo` in [0, 1]. Lower is better.

    Raises:
        ValueError on bad inputs.
    """
    returns_matrix = np.asarray(returns_matrix, dtype=float)

    if returns_matrix.ndim != 2:
        raise ValueError(
            f"returns_matrix must be 2D, got shape {returns_matrix.shape}"
        )
    if s % 2 != 0:
        raise ValueError(f"s must be even, got {s}")

    T, N = returns_matrix.shape
    if T < s * 2:
        raise ValueError(
            f"Need at least {2*s} rows for stable CSCV, got {T}"
        )
    if N < 2:
        raise ValueError(f"Need at least 2 strategies, got {N}")

    chunk_size = T // s
    submatrices = [
        returns_matrix[i * chunk_size : (i + 1) * chunk_size]
        for i in range(s)
    ]

    logits: list[float] = []
    for is_indices in combinations(range(s), s // 2):
        oos_indices = tuple(i for i in range(s) if i not in is_indices)
        is_data = np.vstack([submatrices[i] for i in is_indices])
        oos_data = np.vstack([submatrices[i] for i in oos_indices])

        is_std = is_data.std(axis=0)
        oos_std = oos_data.std(axis=0)
        valid = (is_std > 1e-12) & (oos_std > 1e-12)
        if not valid.any():
            continue

        is_sharpe = np.where(
            valid, is_data.mean(axis=0) / (is_std + 1e-12), -np.inf
        )
        oos_sharpe = np.where(
            valid, oos_data.mean(axis=0) / (oos_std + 1e-12), 0.0
        )

        best_is = int(np.argmax(is_sharpe))
        rank = float((oos_sharpe < oos_sharpe[best_is]).sum() / N)
        rank = float(np.clip(rank, 1e-9, 1 - 1e-9))
        logits.append(float(np.log(rank / (1 - rank))))

    if not logits:
        raise RuntimeError("No valid CSCV splits produced.")

    logits_arr = np.array(logits)
    pbo = float((logits_arr < 0).mean())

    if pbo < 0.2:
        verdict = "STRONG_EVIDENCE_AGAINST_OVERFITTING"
    elif pbo < 0.5:
        verdict = "ACCEPTABLE"
    elif pbo < 0.7:
        verdict = "LIKELY_OVERFITTED"
    else:
        verdict = "ALMOST_CERTAINLY_OVERFITTED"

    return PBOResult(
        pbo=pbo,
        n_trials=N,
        n_splits=s,
        median_logit_oos=float(np.median(logits_arr)),
        interpretation=verdict,
    )
