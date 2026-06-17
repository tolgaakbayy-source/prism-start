"""
Day 6A — Volatility Targeting validation.

Strategy: smooth exponential decay sizing — no short, no full exit.

    position(t) = max_position * exp(-alpha * MCT(t)),  floored at min_position

Tests 24 parameter combinations:
    alpha in {0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0}
    min_position in {0.0, 0.1, 0.2}
    max_position = 1.0 (long-only, no leverage in first pass)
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

from prism.backtest import (  # noqa: E402
    compute_metrics, run_buy_and_hold, run_volatility_target_strategy,
)
from prism.data.storage import OHLCVStorage  # noqa: E402
from prism.mct.fisher_rao import FisherRaoConfig, FisherRaoCurvature  # noqa: E402
from prism.mct.tensor import MCTTensor  # noqa: E402
from prism.mct.wasserstein import (  # noqa: E402
    WassersteinConfig, WassersteinVelocity,
)
from prism.validation import (  # noqa: E402
    deflated_sharpe_ratio, probability_of_backtest_overfitting,
)


def compute_or_load_mct(returns, cache_path, step=12):
    if cache_path.exists():
        cache = np.load(cache_path)
        if (cache.get("n_returns", np.array([0])).item() == len(returns)
                and len(cache["indices"]) > 0):
            print(f"Loaded MCT cache from {cache_path}")
            return cache["indices"], cache["scores"]

    print("Computing MCT (~4-6 min)...")
    fisher = FisherRaoCurvature(
        FisherRaoConfig(window=500, lookback_for_median=200))
    wasser = WassersteinVelocity(
        WassersteinConfig(window=500, step=50, lookback_for_median=200))
    tensor = MCTTensor(n_components=2, winsorize_clip_for_covariance=8.0)

    mct_scores, score_indices = [], []
    t0 = time.time()
    n_total = (len(returns) - 550) // step
    log_every = max(1, n_total // 20)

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
            print(f"  {i + 1}/{n_total} elapsed {time.time() - t0:.0f}s")

    score_indices = np.array(score_indices)
    mct_scores = np.array(mct_scores)
    np.savez(cache_path, indices=score_indices, scores=mct_scores,
             n_returns=np.array([len(returns)]))
    return score_indices, mct_scores


def align_mct_to_returns(returns, score_indices, mct_scores):
    aligned = np.zeros_like(returns)
    last = 0.0
    it = iter(zip(score_indices, mct_scores))
    nxt_idx, nxt_val = next(it, (len(returns) + 1, 0.0))
    for t in range(len(returns)):
        while t >= nxt_idx:
            last = float(nxt_val)
            nxt_idx, nxt_val = next(it, (len(returns) + 1, 0.0))
        aligned[t] = last
    return aligned


def main():
    root = Path(__file__).resolve().parent.parent
    db_path = root / "data" / "prism.duckdb"
    cache_path = root / "data" / "mct_scores_cache.npz"
    out_dir = root / "outputs"
    out_dir.mkdir(exist_ok=True)

    storage = OHLCVStorage(db_path)
    print("Loading BTC/USDT 1h...")
    ts_ms, closes = storage.fetch_closes("BTC/USDT", "binance", "1h")
    storage.close()
    print(f"Loaded {len(closes):,} bars")

    returns = np.diff(np.log(closes))
    dates = np.array([datetime.fromtimestamp(t / 1000, timezone.utc)
                      for t in ts_ms])

    score_indices, mct_scores = compute_or_load_mct(returns, cache_path)
    aligned_mct = align_mct_to_returns(returns, score_indices, mct_scores)

    # === Strategy grid ===
    alphas = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]
    min_positions = [0.0, 0.1, 0.2]
    configs = [(a, mp) for a in alphas for mp in min_positions]

    print(f"\nRunning {len(configs)} volatility-target variants...")

    strategy_returns_matrix = np.zeros((len(returns), len(configs)))
    strategy_metrics = []
    trade_counts = []
    avg_positions = []

    for i, (alpha, min_pos) in enumerate(configs):
        result = run_volatility_target_strategy(
            returns, aligned_mct,
            alpha=alpha, max_position=1.0, min_position=min_pos,
            transaction_cost_bps=10.0, min_change_threshold=0.02,
        )
        strategy_returns_matrix[:, i] = result.strategy_returns
        m = compute_metrics(result.strategy_returns, annualization=365 * 24)
        strategy_metrics.append(m)
        trade_counts.append(result.trade_count)
        avg_positions.append(float(result.positions.mean()))

    bh_result = run_buy_and_hold(returns)
    bh_metrics = compute_metrics(bh_result.strategy_returns, annualization=365 * 24)

    sharpes = np.array([m.sharpe for m in strategy_metrics])
    best_idx = int(np.argmax(sharpes))
    best_alpha, best_min = configs[best_idx]
    best_metrics = strategy_metrics[best_idx]
    best_returns = strategy_returns_matrix[:, best_idx]

    # === Stats ===
    print("\n" + "=" * 72)
    print("Statistical validation")
    print("=" * 72)

    bars_per_day = 24
    n_days = len(returns) // bars_per_day
    truncate_to = n_days * bars_per_day
    daily_matrix = strategy_returns_matrix[:truncate_to].reshape(
        n_days, bars_per_day, -1).sum(axis=1)
    print(f"Daily matrix: {daily_matrix.shape}")

    print("\n--- PBO ---")
    pbo = probability_of_backtest_overfitting(daily_matrix, s=16)
    print(f"  PBO:           {pbo.pbo:.3f}  ({pbo.interpretation})")

    print("\n--- DSR (best strategy) ---")
    best_daily = best_returns[:truncate_to].reshape(n_days, bars_per_day).sum(axis=1)
    dsr = deflated_sharpe_ratio(best_daily, n_trials=len(configs), annualization=365.0)
    print(f"  Best (alpha, min_pos): {best_alpha:.2f}, {best_min:.2f}")
    print(f"  Sharpe (annualized):   {dsr.sharpe_annualized:+.3f}")
    print(f"  Expected max (luck):   {dsr.expected_max_sharpe:+.3f}")
    print(f"  DSR z-statistic:       {dsr.deflated_sharpe_statistic:+.2f}")
    print(f"  p-value:               {dsr.p_value:.4f}")
    print(f"  Significant (p<0.05):  {dsr.is_significant}")
    print(f"  Skewness:              {dsr.skewness:+.2f}")
    print(f"  Excess kurtosis:       {dsr.excess_kurtosis:+.2f}")

    # === Comparison ===
    print("\n" + "=" * 72)
    print("Best PRISM volatility-target vs buy-and-hold")
    print("=" * 72)
    print(f"  {'Metric':<22s} {'PRISM-VT':>12s} {'Buy & Hold':>12s}")
    print(f"  {'-' * 22} {'-' * 12} {'-' * 12}")
    print(f"  {'Total return':<22s} {best_metrics.total_return * 100:>11.1f}% {bh_metrics.total_return * 100:>11.1f}%")
    print(f"  {'Ann. return':<22s} {best_metrics.annualized_return * 100:>11.1f}% {bh_metrics.annualized_return * 100:>11.1f}%")
    print(f"  {'Ann. volatility':<22s} {best_metrics.annualized_vol * 100:>11.1f}% {bh_metrics.annualized_vol * 100:>11.1f}%")
    print(f"  {'Sharpe':<22s} {best_metrics.sharpe:>12.2f} {bh_metrics.sharpe:>12.2f}")
    print(f"  {'Sortino':<22s} {best_metrics.sortino:>12.2f} {bh_metrics.sortino:>12.2f}")
    print(f"  {'Max drawdown':<22s} {best_metrics.max_drawdown * 100:>11.1f}% {bh_metrics.max_drawdown * 100:>11.1f}%")
    print(f"  {'Calmar':<22s} {best_metrics.calmar:>12.2f} {bh_metrics.calmar:>12.2f}")
    print(f"  {'Avg position':<22s} {avg_positions[best_idx]:>12.2f} {'1.00':>12s}")
    print(f"  {'Trades':<22s} {trade_counts[best_idx]:>12d} {'1':>12s}")

    # === Plot ===
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

    bh_equity = np.exp(np.cumsum(bh_result.strategy_returns))
    axes[0].plot(dates[1:], bh_equity, color="black", lw=0.8, label="Buy & Hold")
    for i in range(len(configs)):
        eq = np.exp(np.cumsum(strategy_returns_matrix[:, i]))
        axes[0].plot(dates[1:], eq, color="gray", lw=0.3, alpha=0.3)
    best_equity = np.exp(np.cumsum(best_returns))
    axes[0].plot(dates[1:], best_equity, color="#cc0033", lw=1.2,
                 label=f"Best VT (α={best_alpha}, min={best_min})")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Equity (log)")
    axes[0].set_title(
        f"PRISM Volatility Target — {len(configs)} variants\n"
        f"PBO = {pbo.pbo:.3f}  |  DSR p = {dsr.p_value:.3f}  |  "
        f"Sharpe {dsr.sharpe_annualized:+.2f} vs B&H {bh_metrics.sharpe:+.2f}")
    axes[0].legend(loc="upper left", fontsize=9)
    axes[0].grid(alpha=0.3)

    # Sharpe by alpha, for each min_position
    alpha_arr = np.array(alphas)
    for j, mp in enumerate(min_positions):
        sharpes_mp = np.array([
            strategy_metrics[i].sharpe for i in range(len(configs))
            if configs[i][1] == mp
        ])
        axes[1].plot(alpha_arr, sharpes_mp, marker="o", label=f"min_pos = {mp}")
    axes[1].axhline(bh_metrics.sharpe, color="black", ls="--", lw=1,
                    label=f"B&H Sharpe = {bh_metrics.sharpe:.2f}")
    axes[1].set_xlabel("alpha (decay rate)")
    axes[1].set_ylabel("Annualized Sharpe")
    axes[1].set_xscale("log")
    axes[1].legend(loc="best", fontsize=9)
    axes[1].grid(alpha=0.3)

    # Position over time (best)
    best_positions = run_volatility_target_strategy(
        returns, aligned_mct, alpha=best_alpha, max_position=1.0,
        min_position=best_min, transaction_cost_bps=10.0,
        min_change_threshold=0.02).positions
    axes[2].plot(dates[1:], best_positions, color="#0066cc", lw=0.6)
    axes[2].axhline(1.0, color="black", lw=0.4, alpha=0.3)
    axes[2].set_ylabel("Position\n(0=flat, 1=full long)")
    axes[2].set_xlabel("Date")
    axes[2].set_ylim(0, 1.1)
    axes[2].grid(alpha=0.3)
    axes[2].xaxis.set_major_locator(mdates.YearLocator())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    out_path = out_dir / "validation_volatility_target.png"
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nChart saved: {out_path}")

    # === Verdict ===
    print()
    print("=" * 72)
    print("FINAL VERDICT")
    print("=" * 72)

    if pbo.pbo < 0.5 and dsr.is_significant and best_metrics.sharpe > bh_metrics.sharpe:
        verdict = "✓✓ ALPHA CONFIRMED"
        explanation = ("PBO acceptable + DSR significant + outperforms buy-and-hold.\n"
                       "  Volatility targeting found a defensible alpha.")
    elif pbo.pbo < 0.5 and best_metrics.sharpe > bh_metrics.sharpe:
        verdict = "✓ OUTPERFORMS BUT NOT YET SIGNIFICANT"
        explanation = ("Better Sharpe than B&H, robust across CSCV.\n"
                       "  Real edge but needs more data to clear the DSR bar.")
    elif pbo.pbo < 0.5:
        verdict = "? STABLE BUT NO EDGE OVER B&H"
        explanation = ("PBO OK but Sharpe ≤ buy-and-hold.\n"
                       "  De-risking exists but doesn't add return.")
    else:
        verdict = "✗ FAILS BOTH TESTS"
        explanation = ("Volatility targeting alone insufficient. Try multi-asset\n"
                       "  or add components (persistent entropy, etc).")

    print(f"\n  {verdict}")
    print(f"\n  {explanation}")
    print()
    print("  KEY NUMBERS:")
    print(f"    PBO:         {pbo.pbo:.3f}")
    print(f"    DSR p-value: {dsr.p_value:.4f}")
    print(f"    Sharpe:      {dsr.sharpe_annualized:+.2f} (vs B&H {bh_metrics.sharpe:+.2f})")
    print(f"    Max DD:      {best_metrics.max_drawdown * 100:.1f}%"
          f" (vs B&H {bh_metrics.max_drawdown * 100:.1f}%)")
    print(f"    Avg pos:     {avg_positions[best_idx]:.2f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
