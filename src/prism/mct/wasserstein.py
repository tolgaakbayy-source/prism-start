"""
Wasserstein-2 velocity indicator (MCT component 2).

Mathematical foundation:
    The 2-Wasserstein distance W_2(μ, ν) between two probability distributions
    is the optimal-transport cost — how much "mass" must be moved to transform
    one distribution into the other. For 1D distributions it has a closed form
    based on quantile functions:

        W_2(μ, ν)² = ∫₀¹ (F_μ⁻¹(q) - F_ν⁻¹(q))² dq

    For empirical distributions with equal sample sizes, this reduces to:

        W_2² ≈ mean((sort(x) - sort(y))²)

    O(n log n) — fast and exact for 1D.

Why W_2 (not just volatility):
    σ tells you the spread. W_2 tells you how much the distribution
    SHAPE changed — including drift, skewness, and tail-mass shifts.
    A pre-crisis distribution can shift its mass without changing σ much.

Reference:
    Villani (2008). Optimal Transport: Old and New.
    Panaretos & Zemel (2019). Statistical Aspects of Wasserstein Distances.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WassersteinConfig:
    window: int = 500            # Bars per distribution sample
    step: int = 50               # Bars between the two distributions
    lookback_for_median: int = 200


@dataclass
class WassersteinOutput:
    w2_raw: float
    w2_normalized: float  # Robust z-score against rolling median/MAD


class WassersteinVelocity:
    """
    Streaming 2-Wasserstein velocity indicator.

    Usage:
        >>> w = WassersteinVelocity()
        >>> for window in rolling_windows(returns, size=550):
        ...     out = w.compute(window)
        ...     print(out.w2_normalized)
    """

    def __init__(self, config: WassersteinConfig | None = None):
        self.config = config or WassersteinConfig()
        self._history: deque[float] = deque(maxlen=self.config.lookback_for_median)

    def compute(self, returns: np.ndarray) -> WassersteinOutput:
        n_needed = self.config.window + self.config.step
        if len(returns) < n_needed:
            raise ValueError(
                f"Need at least {n_needed} returns, got {len(returns)}"
            )

        x = np.asarray(returns, dtype=float)
        recent = x[-self.config.window:]
        previous = x[-(self.config.window + self.config.step):-self.config.step]

        # 1D Wasserstein-2 closed form
        w2 = float(
            np.sqrt(np.mean((np.sort(recent) - np.sort(previous)) ** 2))
        )

        self._history.append(w2)

        if len(self._history) < 20:
            z = 0.0
        else:
            hist = np.array(self._history)
            median = np.median(hist)
            mad = np.median(np.abs(hist - median)) + 1e-12
            z = (w2 - median) / mad

        return WassersteinOutput(w2_raw=w2, w2_normalized=float(z))

    def reset(self) -> None:
        self._history.clear()
