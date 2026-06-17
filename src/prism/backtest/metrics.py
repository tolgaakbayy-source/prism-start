"""Performance metrics for backtests."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np


@dataclass
class PerformanceMetrics:
    total_return: float
    annualized_return: float
    annualized_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    win_rate: float


def compute_metrics(
    returns: np.ndarray,
    annualization: float = 365.0 * 24.0,  # for 1h bars
) -> PerformanceMetrics:
    returns = np.asarray(returns, dtype=float)
    if len(returns) == 0:
        raise ValueError("empty returns array")

    total_ret = float(np.exp(returns.sum()) - 1.0)  # log returns sum
    mean = float(returns.mean())
    std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    ann_ret = mean * annualization
    ann_vol = std * sqrt(annualization) if std > 0 else 0.0
    sharpe = (mean / std * sqrt(annualization)) if std > 1e-12 else 0.0

    downside = returns[returns < 0]
    downside_std = downside.std(ddof=1) if len(downside) > 1 else 0.0
    sortino = (
        mean / downside_std * sqrt(annualization) if downside_std > 1e-12 else 0.0
    )

    cum = np.cumsum(returns)
    peak = np.maximum.accumulate(cum)
    drawdown = cum - peak
    max_dd = float(drawdown.min())  # log-space drawdown (negative number)
    # Convert to %: drawdown_pct = exp(max_dd) - 1
    max_dd_pct = float(np.exp(max_dd) - 1.0)

    calmar = (ann_ret / abs(max_dd_pct)) if abs(max_dd_pct) > 1e-9 else 0.0
    win_rate = float((returns > 0).mean())

    return PerformanceMetrics(
        total_return=total_ret,
        annualized_return=float(ann_ret),
        annualized_vol=float(ann_vol),
        sharpe=float(sharpe),
        sortino=float(sortino),
        max_drawdown=max_dd_pct,
        calmar=float(calmar),
        win_rate=win_rate,
    )
