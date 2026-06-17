"""
Day 7 — Cross-Sectional Multi-Asset Strategy.

Hypothesis: in a basket of crypto assets, the one with LOWEST MCT score
is the most stable/calmest → expected to outperform.
The one with HIGHEST MCT is most stressed → expected to underperform.

Strategy: long lowest-MCT asset, short highest-MCT asset (market-neutral).
This decouples from the BTC uptrend bias that killed previous strategies.

Tests across:
    - Rebalance frequency: {1 day, 3 days, 7 days}
    - Number of long/short pairs: {1, 2}
    - Hold style: {pure ranking, threshold-based}

Cache: MCT scores stored per-symbol in data/mct_<symbol>.npz.

Requires: scripts/backfill_multi.py first (downloads ETH, SOL, BNB).
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from prism.backtest import compute_metrics, run_buy_and_hold  # noqa: E402
from prism.data.storage import OHLCVStorage  # noqa: E402
from prism.mct.fisher_rao import FisherRaoConfig, FisherRaoCurvature  # noqa: E402
from prism.mct.tensor import MCTTensor  # noqa: E402
from prism.mct.wasserstein import (  # noqa: E402
    WassersteinConfig, WassersteinVelocity,
)
from prism.validation import (  # noqa: E402
    deflated_sharpe_ratio, probability_of_backtest_overfitting,
)


SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]


def compute_or_load_mct_for_symbol(
    symbol: str, returns: np.ndarray, cache_path: Path, step: int = 12,
):
    """Per-symbol MCT cache."""
    if cache_path.exists():
        cache = np.load(cache_path)
        if (cache.get("n_returns", np.array([0])).item() == len(returns)
                and len(cache["indices"]) > 0):
            print(f"  [{symbol}] loaded MCT cache ({len(cache['scores'])} scores)")
            return cache["indices"], cache["scores"]

    print(f"  [{symbol}] computing MCT (~3-5 min)...")
    fisher = FisherRaoCurvature(
        FisherRaoConfig(window=500, lookback_for_median=200))
    wasser = WassersteinVelocity(
        WassersteinConfig(window=500, step=50, lookback_for_median=200))
    tensor = MCTTensor(n_components=2, winsorize_clip_for_covariance=8.0)

    mct_scores, score_indices = [], []
    t0 = time.time()
    n_total = (len(returns) - 550) // step
    log_every = max(1, n_total // 10)

    for i, end in enumerate(range(550, len(returns) + 1, step)):
        try:
            fr_out = fisher.compute(returns[end - 500:end])
            ws_out = wasser.compute(returns[end - 550:end])
        except Exception:
            continue
        ts_out = tensor.add_and_score(
            np.array([fr_out.kappa_fr, ws_out.w2_normalized]))
        mct_scores.append(ts_out.score)
        score_indices.append(end)
        if (i + 1) % log_every == 0:
            print(f"    {i + 1}/{n_total}  elapsed {time.time() - t0:.0f}s")

    score_indices = np.array(score_indices)
    mct_scores = np.array(mct_scores)
    np.savez(cache_path, indices=score_indices, scores=mct_scores,
             n_returns=np.array([len(returns)]))
    return score_indices, mct_scores


def align_mct_to_bars(returns, score_indices, mct_scores):
    """Forward-fill MCT scores."""
    aligned = np.full_like(returns, np.nan)
    if len(score_indices) == 0:
        return aligned
    last = np.nan
    it = iter(zip(score_indices, mct_scores))
    nxt_idx, nxt_val = next(it, (len(returns) + 1, np.nan))
    for t in range(len(returns)):
        while t >= nxt_idx:
            last = float(nxt_val)
            nxt_idx, nxt_val = next(it, (len(returns) + 1, np.nan))
        aligned[t] = last
    return aligned


def safe_symbol_filename(symbol: str) -> str:
    return symbol.replace("/", "_")


def run_cross_sectional_strategy(
    panel_returns: np.ndarray,    # (T, N) returns per asset
    panel_mct: np.ndarray,        # (T, N) aligned MCT per asset
    rebalance_period_bars: int,
    n_long: int,
    n_short: int,
    transaction_cost_bps: float = 15.0,  # Higher for cross-sectional (multi-trade)
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Long N_long lowest-MCT assets, short N_short highest-MCT.
    Equal-weight within each leg. Market-neutral.

    Returns: (strategy_returns, positions_history, trade_count)
    """
    T, N = panel_returns.shape
    if n_long + n_short > N:
        raise ValueError("n_long + n_short cannot exceed N assets")

    positions = np.zeros((T, N))
    target = np.zeros(N)
    last_rebalance = -rebalance_period_bars
    trade_count = 0
    cum_costs = np.zeros(T)

    for t in range(T):
        if t - last_rebalance >= rebalance_period_bars:
            current_mct = panel_mct[t]
            # If any asset has NaN MCT (not yet warmed up), skip
            if np.any(np.isnan(current_mct)):
                positions[t] = positions[t - 1] if t > 0 else target
                continue

            # Rank assets
            order = np.argsort(current_mct)
            new_target = np.zeros(N)
            # Long N_long lowest MCT
            for k in range(n_long):
                new_target[order[k]] = +1.0 / n_long
            # Short N_short highest MCT
            for k in range(n_short):
                new_target[order[-(k + 1)]] = -1.0 / n_short

            # Trade cost = sum of position changes * cost
            position_change = np.abs(new_target - target).sum()
            cum_costs[t] = position_change * transaction_cost_bps / 10000.0
            if position_change > 0.01:
                trade_count += 1

            target = new_target
            last_rebalance = t

        positions[t] = target

    # Strategy returns
    asset_pnl = (positions * panel_returns).sum(axis=1)
    strategy_returns = asset_pnl - cum_costs
    return strategy_returns, positions, trade_count


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    db_path = root / "data" / "prism.duckdb"
    cache_dir = root / "data"
    out_dir = root / "outputs"
    out_dir.mkdir(exist_ok=True)

    storage = OHLCVStorage(db_path)
    print(f"Database: {db_path}")
    print(f"\nChecking data for {len(SYMBOLS)} symbols...")

    symbol_data = {}
    for sym in SYMBOLS:
        count = storage.count(sym, "binance", "1h")
        if count < 1000:
            print(f"  [{sym}] NOT ENOUGH DATA ({count} bars). Run backfill_multi.py first.")
            storage.close()
            return 1
        ts_ms, closes = storage.fetch_closes(sym, "binance", "1h")
        symbol_data[sym] = {"ts_ms": ts_ms, "closes": closes}
        print(f"  [{sym}] {count:,} bars")
    storage.close()

    # === Align all assets to common timestamps ===
    print("\nAligning panels to common timeline...")
    # Use intersection: timestamps present in ALL symbols
    common_ts_sets = [set(map(int, symbol_data[s]["ts_ms"])) for s in SYMBOLS]
    common_ts = sorted(set.intersection(*common_ts_sets))
    if len(common_ts) < 5000:
        print(f"Common timeline too short: {len(common_ts)} bars")
        return 1
    print(f"  common bars: {len(common_ts):,}")
    common_ts = np.array(common_ts)

    # Build aligned closes (T_common, N_assets)
    aligned_closes = np.zeros((len(common_ts), len(SYMBOLS)))
    for i, sym in enumerate(SYMBOLS):
        ts_to_close = dict(zip(symbol_data[sym]["ts_ms"], symbol_data[sym]["closes"]))
        for t_idx, ts in enumerate(common_ts):
            aligned_closes[t_idx, i] = ts_to_close[int(ts)]

    # Returns (T-1, N)
    panel_returns = np.diff(np.log(aligned_closes), axis=0)
    T, N = panel_returns.shape
    print(f"  panel returns: {panel_returns.shape}")

    # Dates aligned to returns
    dates = np.array([datetime.fromtimestamp(t / 1000, timezone.utc)
                      for t in common_ts[1:]])

    # === Compute MCT for each asset ===
    print("\nComputing MCT for each asset...")
    panel_mct = np.full((T, N), np.nan)
    for i, sym in enumerate(SYMBOLS):
        cache_path = cache_dir / f"mct_{safe_symbol_filename(sym)}.npz"
        score_indices, mct_scores = compute_or_load_mct_for_symbol(
            sym, panel_returns[:, i], cache_path
        )
        panel_mct[:, i] = align_mct_to_bars(
            panel_returns[:, i], score_indices, mct_scores
        )

    # Drop initial warmup period (where MCT is NaN)
    first_valid = np.where(~np.any(np.isnan(panel_mct), axis=1))[0]
    if len(first_valid) == 0:
        print("No valid MCT data.")
        return 1
    warmup = first_valid[0]
    print(f"\nWarmup: {warmup} bars dropped. Active samples: {T - warmup}")

    panel_returns_active = panel_returns[warmup:]
    panel_mct_active = panel_mct[warmup:]
    dates_active = dates[warmup:]

    # === Strategy grid ===
    rebalance_periods_hours = [24, 72, 168, 336]  # 1d, 3d, 7d, 14d
    long_short_configs = [(1, 1), (2, 2), (2, 1), (1, 2)]
    configs = [(rp, ns_l, ns_s) for rp in rebalance_periods_hours
               for (ns_l, ns_s) in long_short_configs]
    print(f"\nRunning {len(configs)} cross-sectional variants...")

    strategy_returns_matrix = np.zeros((len(panel_returns_active), len(configs)))
    strategy_metrics = []
    trade_counts = []

    for i, (rp, n_l, n_s) in enumerate(configs):
        strat_ret, _, n_trades = run_cross_sectional_strategy(
            panel_returns_active, panel_mct_active,
            rebalance_period_bars=rp,
            n_long=n_l, n_short=n_s,
            transaction_cost_bps=15.0,
        )
        strategy_returns_matrix[:, i] = strat_ret
        m = compute_metrics(strat_ret, annualization=365 * 24)
        strategy_metrics.append(m)
        trade_counts.append(n_trades)

    # Buy-and-hold reference: equal-weight basket
    eq_basket_returns = panel_returns_active.mean(axis=1)
    bh_metrics = compute_metrics(eq_basket_returns, annualization=365 * 24)
    btc_bh = compute_metrics(panel_returns_active[:, 0], annualization=365 * 24)

    sharpes = np.array([m.sharpe for m in strategy_metrics])
    best_idx = int(np.argmax(sharpes))
    best_config = configs[best_idx]
    best_metrics = strategy_metrics[best_idx]
    best_returns = strategy_returns_matrix[:, best_idx]

    # === Stats ===
    print("\n" + "=" * 72)
    print("Statistical validation")
    print("=" * 72)
    bars_per_day = 24
    n_days = len(panel_returns_active) // bars_per_day
    truncate_to = n_days * bars_per_day
    daily_matrix = strategy_returns_matrix[:truncate_to].reshape(
        n_days, bars_per_day, -1).sum(axis=1)
    print(f"Daily matrix: {daily_matrix.shape}")

    print("\n--- PBO ---")
    pbo = probability_of_backtest_overfitting(daily_matrix, s=16)
    print(f"  PBO: {pbo.pbo:.3f}  ({pbo.interpretation})")

    print("\n--- DSR (best) ---")
    best_daily = best_returns[:truncate_to].reshape(n_days, bars_per_day).sum(axis=1)
    dsr = deflated_sharpe_ratio(best_daily, n_trials=len(configs), annualization=365.0)
    rp, n_l, n_s = best_config
    print(f"  Best config: rebalance={rp}h, long={n_l}, short={n_s}")
    print(f"  Sharpe (annual):     {dsr.sharpe_annualized:+.3f}")
    print(f"  Expected max (luck): {dsr.expected_max_sharpe:+.3f}")
    print(f"  DSR z-stat:          {dsr.deflated_sharpe_statistic:+.2f}")
    print(f"  p-value:             {dsr.p_value:.4f}")
    print(f"  Significant:         {dsr.is_significant}")
    print(f"  Skewness:            {dsr.skewness:+.2f}")
    print(f"  Excess kurtosis:     {dsr.excess_kurtosis:+.2f}")

    # === Comparison ===
    print("\n" + "=" * 72)
    print("Best cross-sectional vs reference")
    print("=" * 72)
    print(f"  {'Metric':<22s} {'CS Best':>12s} {'EqW Basket':>12s} {'BTC HODL':>12s}")
    print(f"  {'-' * 22} {'-' * 12} {'-' * 12} {'-' * 12}")
    print(f"  {'Total return':<22s} {best_metrics.total_return * 100:>11.1f}% {bh_metrics.total_return * 100:>11.1f}% {btc_bh.total_return * 100:>11.1f}%")
    print(f"  {'Ann. return':<22s} {best_metrics.annualized_return * 100:>11.1f}% {bh_metrics.annualized_return * 100:>11.1f}% {btc_bh.annualized_return * 100:>11.1f}%")
    print(f"  {'Ann. volatility':<22s} {best_metrics.annualized_vol * 100:>11.1f}% {bh_metrics.annualized_vol * 100:>11.1f}% {btc_bh.annualized_vol * 100:>11.1f}%")
    print(f"  {'Sharpe':<22s} {best_metrics.sharpe:>12.2f} {bh_metrics.sharpe:>12.2f} {btc_bh.sharpe:>12.2f}")
    print(f"  {'Sortino':<22s} {best_metrics.sortino:>12.2f} {bh_metrics.sortino:>12.2f} {btc_bh.sortino:>12.2f}")
    print(f"  {'Max drawdown':<22s} {best_metrics.max_drawdown * 100:>11.1f}% {bh_metrics.max_drawdown * 100:>11.1f}% {btc_bh.max_drawdown * 100:>11.1f}%")
    print(f"  {'Calmar':<22s} {best_metrics.calmar:>12.2f} {bh_metrics.calmar:>12.2f} {btc_bh.calmar:>12.2f}")
    print(f"  {'Rebalances':<22s} {trade_counts[best_idx]:>12d} {'1':>12s} {'1':>12s}")

    # === Plot ===
    fig, axes = plt.subplots(3, 1, figsize=(16, 11), sharex=True)

    bh_equity = np.exp(np.cumsum(eq_basket_returns))
    btc_equity = np.exp(np.cumsum(panel_returns_active[:, 0]))
    axes[0].plot(dates_active, btc_equity, color="black", lw=0.7, label="BTC HODL")
    axes[0].plot(dates_active, bh_equity, color="gray", lw=0.7, label="EqW Basket")

    for i in range(len(configs)):
        eq = np.exp(np.cumsum(strategy_returns_matrix[:, i]))
        axes[0].plot(dates_active, eq, color="#cc8888", lw=0.3, alpha=0.4)

    best_equity = np.exp(np.cumsum(best_returns))
    axes[0].plot(
        dates_active, best_equity, color="#cc0033", lw=1.2,
        label=f"Best CS (rb={best_config[0]}h, L={best_config[1]}, S={best_config[2]})",
    )
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Equity (log)")
    axes[0].set_title(
        f"PRISM Cross-Sectional — {len(configs)} variants, 4 assets\n"
        f"PBO = {pbo.pbo:.3f}  |  DSR p = {dsr.p_value:.3f}  |  "
        f"Sharpe {dsr.sharpe_annualized:+.2f} vs BTC {btc_bh.sharpe:+.2f}"
    )
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].grid(alpha=0.3)

    # MCT scores over time
    for i, sym in enumerate(SYMBOLS):
        axes[1].plot(dates_active, panel_mct_active[:, i], lw=0.5, alpha=0.6,
                     label=sym.split("/")[0])
    axes[1].set_ylabel("MCT score")
    axes[1].set_ylim(0, 20)
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(alpha=0.3)

    # Sharpe by rebalance period
    for k, (n_l, n_s) in enumerate(long_short_configs):
        sharpes_k = [
            strategy_metrics[i].sharpe for i in range(len(configs))
            if configs[i][1] == n_l and configs[i][2] == n_s
        ]
        rbs_k = [configs[i][0] for i in range(len(configs))
                 if configs[i][1] == n_l and configs[i][2] == n_s]
        axes[2].plot(rbs_k, sharpes_k, marker="o", label=f"L={n_l}, S={n_s}")
    axes[2].axhline(btc_bh.sharpe, color="black", ls="--", lw=1,
                    label=f"BTC HODL = {btc_bh.sharpe:.2f}")
    axes[2].set_xlabel("Rebalance period (hours)")
    axes[2].set_ylabel("Sharpe")
    axes[2].legend(loc="best", fontsize=8)
    axes[2].grid(alpha=0.3)
    axes[2].xaxis.set_major_locator(mdates.YearLocator())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    out_path = out_dir / "validation_cross_sectional.png"
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nChart saved: {out_path}")

    # === Verdict ===
    print()
    print("=" * 72)
    print("FINAL VERDICT")
    print("=" * 72)
    benchmark_sharpe = max(btc_bh.sharpe, bh_metrics.sharpe)

    if pbo.pbo < 0.5 and dsr.is_significant and best_metrics.sharpe > benchmark_sharpe:
        verdict = "✓✓ ALPHA CONFIRMED"
        explanation = ("PBO + DSR + outperformance. Cross-sectional MCT alpha found.\n"
                       "  This is the strategy to productize.")
    elif pbo.pbo < 0.5 and best_metrics.sharpe > benchmark_sharpe:
        verdict = "✓ OUTPERFORMS, NOT YET SIGNIFICANT"
        explanation = ("Beats benchmark, PBO stable, but DSR not yet significant.\n"
                       "  Real edge — needs more data or stronger effect.")
    elif pbo.pbo < 0.5:
        verdict = "? STABLE BUT NO OUTPERFORMANCE"
        explanation = "PBO acceptable but Sharpe ≤ benchmark. Cross-sectional doesn't help."
    else:
        verdict = "✗ FAILS PBO"
        explanation = ("Cross-sectional doesn't generalize. Need different signal\n"
                       "  (3rd component) or accept risk-indicator framing.")

    print(f"\n  {verdict}")
    print(f"\n  {explanation}")
    print()
    print("  KEY NUMBERS:")
    print(f"    PBO:                 {pbo.pbo:.3f}")
    print(f"    DSR p-value:         {dsr.p_value:.4f}")
    print(f"    Sharpe (CS):         {dsr.sharpe_annualized:+.2f}")
    print(f"    Sharpe (BTC HODL):   {btc_bh.sharpe:+.2f}")
    print(f"    Sharpe (EqW Basket): {bh_metrics.sharpe:+.2f}")
    print(f"    Max DD (CS):         {best_metrics.max_drawdown * 100:.1f}%")

    return 0


if __name__ == "__main__":
    sys.exit(main())
