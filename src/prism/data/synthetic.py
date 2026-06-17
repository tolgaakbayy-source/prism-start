"""
Synthetic data generator with embedded regime changes.

Why this exists:
    Before we connect to Binance and consume rate limits,
    we validate our math on data where we KNOW the answer.

    If Fisher-Rao curvature can't detect a regime change in
    synthetic data where we explicitly built one in, it can't
    detect one in real markets either.

    This is the first validation gate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RegimeSpec:
    """One regime in a synthetic returns series."""

    duration_bars: int
    drift: float  # Mean return per bar
    vol: float  # Std dev per bar
    df: float = 30.0  # Student's t degrees of freedom (lower = fatter tails)
    skew: float = 0.0  # Skewness via skew-normal


def generate_regime_switching_returns(
    regimes: list[RegimeSpec],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a returns series with sharp regime changes at specified boundaries.

    Returns:
        (returns, regime_labels) where regime_labels[t] is the regime index at bar t.
    """
    rng = np.random.default_rng(seed)
    all_returns = []
    all_labels = []

    for idx, spec in enumerate(regimes):
        n = spec.duration_bars
        # Student's t for fat tails
        base = rng.standard_t(df=spec.df, size=n)
        # Add skewness (simple skew-normal approximation)
        if spec.skew != 0:
            base = base + spec.skew * np.abs(rng.standard_normal(n))
        # Scale + shift
        returns = spec.drift + spec.vol * base
        all_returns.append(returns)
        all_labels.append(np.full(n, idx))

    return np.concatenate(all_returns), np.concatenate(all_labels)


def synthetic_btc_like_series(seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    A realistic synthetic series mimicking BTC-like behavior:

        Regime 0: Calm bull (~10 days) — low vol, slight positive drift
        Regime 1: Building tension (~3 days) — vol rising, tail fattening
        Regime 2: Crisis (~2 days) — high vol, fat tails, negative skew (the dump)
        Regime 3: Recovery (~5 days) — vol decaying, mean reversion

    All in 1-minute bars (so 1440 bars/day).

    Returns:
        (returns, regime_labels, metadata)
    """
    regimes = [
        RegimeSpec(duration_bars=1440 * 10, drift=0.00002, vol=0.0008, df=20),
        RegimeSpec(duration_bars=1440 * 3, drift=0.00000, vol=0.0015, df=8),
        RegimeSpec(duration_bars=1440 * 2, drift=-0.0001, vol=0.0040, df=3, skew=-0.5),
        RegimeSpec(duration_bars=1440 * 5, drift=0.00003, vol=0.0020, df=10),
    ]
    returns, labels = generate_regime_switching_returns(regimes, seed=seed)

    metadata = {
        "regime_boundaries_bars": [
            sum(r.duration_bars for r in regimes[: i + 1]) for i in range(len(regimes))
        ],
        "regime_names": ["calm_bull", "tension_building", "crisis", "recovery"],
        "total_bars": len(returns),
        "bars_per_day": 1440,
    }
    return returns, labels, metadata
