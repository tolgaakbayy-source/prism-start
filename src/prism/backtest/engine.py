"""
Minimal backtest engine.

Strategy: long-only with MCT-based de-risking.
    - position = +1 (long BTC) when MCT < threshold
    - position =  0 (flat / cash, zero return) when MCT >= threshold

Transaction cost applied on every position CHANGE (round-trip = 2 * tc).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BacktestResult:
    strategy_returns: np.ndarray  # Period-by-period strategy returns
    positions: np.ndarray         # 0 or 1 at each time step
    trade_count: int              # Number of position changes
    total_costs: float


def run_risk_off_strategy(
    asset_returns: np.ndarray,
    mct_scores: np.ndarray,
    threshold: float,
    transaction_cost_bps: float = 10.0,
) -> BacktestResult:
    """
    Long when MCT < threshold, flat otherwise.

    Args:
        asset_returns: (T,) raw asset returns (e.g. log returns of BTC).
        mct_scores:    (T,) MCT score aligned with asset_returns.
                       Must be the same length as asset_returns.
        threshold:     De-risk threshold. Above this, go flat.
        transaction_cost_bps: cost per trade in basis points (default 10 bps).
    """
    asset_returns = np.asarray(asset_returns, dtype=float)
    mct_scores = np.asarray(mct_scores, dtype=float)

    if asset_returns.shape != mct_scores.shape:
        raise ValueError(
            f"shape mismatch: returns {asset_returns.shape} "
            f"vs mct {mct_scores.shape}"
        )

    # Positions: 1 if signal says calm, 0 if elevated/critical
    positions = (mct_scores < threshold).astype(float)
    # Trade when position changes
    trades = np.abs(np.diff(positions, prepend=0.0))
    trade_count = int(trades.sum())
    cost_per_trade = transaction_cost_bps / 10000.0
    costs = trades * cost_per_trade

    strategy_returns = positions * asset_returns - costs
    total_costs = float(costs.sum())

    return BacktestResult(
        strategy_returns=strategy_returns,
        positions=positions,
        trade_count=trade_count,
        total_costs=total_costs,
    )


def mct_to_long_short_position(
    mct_score: float, calm_threshold: float, critical_threshold: float
) -> float:
    """
    Convert MCT score → position size in [-1, +1].

        mct ≤ calm_threshold       → +1.0  (full long)
        calm < mct < critical      → linear interpolation
        mct ≥ critical_threshold   → -1.0  (full short)
    """
    if mct_score <= calm_threshold:
        return 1.0
    if mct_score >= critical_threshold:
        return -1.0
    spread = critical_threshold - calm_threshold
    return 1.0 - 2.0 * (mct_score - calm_threshold) / spread


def run_long_short_strategy(
    asset_returns: np.ndarray,
    mct_scores: np.ndarray,
    calm_threshold: float,
    critical_threshold: float,
    transaction_cost_bps: float = 10.0,
    min_hold_bars: int = 0,
) -> BacktestResult:
    """
    Long-short strategy with smooth MCT-driven sizing.

    Position scales continuously between +1 and -1 based on MCT score.
    Transaction cost applies to position CHANGES (round-trip = 2 * tc).

    Args:
        asset_returns:       (T,) per-bar returns
        mct_scores:          (T,) MCT score aligned to returns
        calm_threshold:      mct ≤ this → full long (+1)
        critical_threshold:  mct ≥ this → full short (-1)
        transaction_cost_bps: cost per unit traded, in bps
        min_hold_bars:       hysteresis — don't re-trade for N bars after a flip
    """
    asset_returns = np.asarray(asset_returns, dtype=float)
    mct_scores = np.asarray(mct_scores, dtype=float)
    if asset_returns.shape != mct_scores.shape:
        raise ValueError("shape mismatch")
    if critical_threshold <= calm_threshold:
        raise ValueError("critical_threshold must exceed calm_threshold")

    desired = np.array([
        mct_to_long_short_position(m, calm_threshold, critical_threshold)
        for m in mct_scores
    ], dtype=float)

    if min_hold_bars > 0:
        positions = desired.copy()
        last_change = -min_hold_bars
        for t in range(1, len(positions)):
            if abs(positions[t] - positions[t - 1]) > 0.01:
                if t - last_change < min_hold_bars:
                    positions[t] = positions[t - 1]
                else:
                    last_change = t
    else:
        positions = desired

    trades_size = np.abs(np.diff(positions, prepend=0.0))
    trade_count = int((trades_size > 0.01).sum())
    cost_per_unit = transaction_cost_bps / 10000.0
    costs = trades_size * cost_per_unit

    strategy_returns = positions * asset_returns - costs

    return BacktestResult(
        strategy_returns=strategy_returns,
        positions=positions,
        trade_count=trade_count,
        total_costs=float(costs.sum()),
    )


def mct_to_volatility_target_position(
    mct_score: float,
    max_position: float = 1.0,
    alpha: float = 0.1,
    min_position: float = 0.05,
) -> float:
    """
    Exponential-decay volatility targeting.

        position(t) = max_position * exp(-alpha * MCT(t))

    Floored at min_position so we don't fully exit (catches early recoveries).
    Never negative — no short bias.
    """
    if mct_score < 0:
        mct_score = 0.0
    raw = max_position * float(np.exp(-alpha * mct_score))
    return float(max(raw, min_position))


def run_volatility_target_strategy(
    asset_returns: np.ndarray,
    mct_scores: np.ndarray,
    alpha: float,
    max_position: float = 1.0,
    min_position: float = 0.05,
    transaction_cost_bps: float = 10.0,
    min_change_threshold: float = 0.02,
) -> BacktestResult:
    """
    Long-only smooth de-risking via exponential MCT decay.

    Args:
        alpha:                 decay rate. Higher → faster de-risk.
        max_position:          ceiling (e.g. 1.0 long-only, or > 1 for leverage)
        min_position:          floor — never fully flat
        transaction_cost_bps:  cost per unit of position changed
        min_change_threshold:  ignore tiny rebalances (reduces churn cost)
    """
    asset_returns = np.asarray(asset_returns, dtype=float)
    mct_scores = np.asarray(mct_scores, dtype=float)
    if asset_returns.shape != mct_scores.shape:
        raise ValueError("shape mismatch")

    desired = np.array([
        mct_to_volatility_target_position(m, max_position, alpha, min_position)
        for m in mct_scores
    ], dtype=float)

    # Suppress micro-rebalances
    positions = desired.copy()
    for t in range(1, len(positions)):
        if abs(positions[t] - positions[t - 1]) < min_change_threshold:
            positions[t] = positions[t - 1]

    trades_size = np.abs(np.diff(positions, prepend=0.0))
    trade_count = int((trades_size > min_change_threshold).sum())
    cost_per_unit = transaction_cost_bps / 10000.0
    costs = trades_size * cost_per_unit

    strategy_returns = positions * asset_returns - costs

    return BacktestResult(
        strategy_returns=strategy_returns,
        positions=positions,
        trade_count=trade_count,
        total_costs=float(costs.sum()),
    )


def run_buy_and_hold(asset_returns: np.ndarray) -> BacktestResult:
    asset_returns = np.asarray(asset_returns, dtype=float)
    positions = np.ones_like(asset_returns)
    return BacktestResult(
        strategy_returns=asset_returns,
        positions=positions,
        trade_count=1,
        total_costs=0.0,
    )
