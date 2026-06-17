"""
Day 4 — End-to-end validation of MCT-based strategy.

What this does:
    1. Loads real BTC/USDT 1h data
    2. Computes MCT scores (Fisher-Rao + Wasserstein-2 combiner)
    3. Tests 20 different threshold configurations
    4. For each, simulates a "risk-off" strategy:
       long when MCT < threshold, flat otherwise
    5. Runs PBO (Probability of Backtest Overfitting) on all strategies
    6. Runs DSR (Deflated Sharpe Ratio) on best strategy
    7. Compares against buy-and-hold

Output:
    - Statistical verdict: overfitted or real?
    - Equity curves chart
    - Lead-time and risk metric table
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
    compute_metrics, run_buy_and_hold, run_risk_off_strategy,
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


def compute_mct_series(returns: np.ndarray, step: int = 12):
    """Compute MCT scores for the full return series. Slow (4-5 min)."""
    fisher = FisherRaoCurvature(
        FisherRaoConfig(window=500, lookback_for_median=200)
    )
    wasser = WassersteinVelocity(
        WassersteinConfig(window=500, step=50, lookback_for_median=200)
    )
    tensor = MCTTensor(n_components=2, winsorize_clip_for_covariance=8.0)

    mct_scores: list[float] = []
    score_indices: list[int] = []

    print("Computing MCT scores (4-6 minutes)...")
    t0 = time.time()
    n_total = (len(returns) - 550) // step
    log_every = max(1, n_total // 20)

    for i, end in enumerate(range(550, len(returns) + 1, step)):
        try:
            fr_out = fisher.compute(returns[end - 500:end])
            ws_out = wasser.compute(returns[end - 550:end])
        except Exception:
            continue
        components = np.array([fr_out.kappa_fr, ws_out.w2_normalized])
        ts_out = tensor.add_and_score(components)
        mct_scores.append(ts_out.score)
        score_indices.append(end)
        if (i + 1) % log_every == 0:
            elapsed = time.time() - t0
            pct = (i + 1) / n_total * 100
            print(f"  {i + 1:5d}/{n_total} ({pct:4.0f}%)  elapsed {elapsed:5.0f}s")

    print(f"Done in {time.time() - t0:.0f}s")
    return np.array(score_indices), np.array(mct_scores)


def align_mct_to_returns(
    returns: np.ndarray, score_indices: np.ndarray, mct_scores: np.ndarray
):
    """
    Align MCT (computed every `step` bars) to per-bar returns.
    Forward-fill: each bar uses the most recent MCT score available.
    """
    aligned = np.zeros_like(returns)
    last_score = 0.0
    score_iter = iter(zip(score_indices, mct_scores))
    next_idx, next_score = next(score_iter, (len(returns) + 1, 0.0))

    for t in range(len(returns)):
        while t >= next_idx:
            last_score = float(next_score)
            next_idx, next_score = next(score_iter, (len(returns) + 1, 0.0))
        aligned[t] = last_score

    return aligned


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    db_path = project_root / "data" / "prism.duckdb"
    out_dir = project_root / "outputs"
    out_dir.mkdir(exist_ok=True)
    cache_path = project_root / "data" / "mct_scores_cache.npz"

    if not db_path.exists():
        print(f"Database not found: {db_path}")
        return 1

    storage = OHLCVStorage(db_path)
    print("Loading BTC/USDT 1h data...")
    ts_ms, closes = storage.fetch_closes("BTC/USDT", "binance", "1h")
    storage.close()

    if len(closes) < 1000:
        print("Not enough data.")
        return 1

    print(f"Loaded {len(closes):,} bars")
    returns = np.diff(np.log(closes))
    dates = np.array(
        [datetime.fromtimestamp(t / 1000, timezone.utc) for t in ts_ms]
    )

    # === Compute MCT (or load from cache) ===
    if cache_path.exists():
        print(f"\nLoading cached MCT scores from {cache_path}")
        cache = np.load(cache_path)
        score_indices = cache["indices"]
        mct_scores = cache["scores"]
        # Validate cache matches current data length
        if (len(score_indices) == 0 or
            score_indices[-1] > len(returns) or
            cache.get("n_returns", np.array([0])).item() != len(returns)):
            print("Cache stale, recomputing...")
            score_indices, mct_scores = compute_mct_series(returns)
            np.savez(
                cache_path,
                indices=score_indices, scores=mct_scores,
                n_returns=np.array([len(returns)]),
            )
    else:
        score_indices, mct_scores = compute_mct_series(returns)
        np.savez(
            cache_path,
            indices=score_indices, scores=mct_scores,
            n_returns=np.array([len(returns)]),
        )
        print(f"Cached MCT scores to {cache_path}")

    print(f"\nMCT score summary:")
    print(f"  n = {len(mct_scores)}, range [{mct_scores.min():.2f}, {mct_scores.max():.2f}]")
    print(f"  median = {np.median(mct_scores):.2f}")
    print(f"  p95 = {np.percentile(mct_scores, 95):.2f}")
    print(f"  p99 = {np.percentile(mct_scores, 99):.2f}")

    # Forward-fill MCT to per-bar
    aligned_mct = align_mct_to_returns(returns, score_indices, mct_scores)

    # === Test multiple threshold configurations ===
    # 20 thresholds from 1.5 to 6.0
    thresholds = np.linspace(1.5, 6.0, 20)
    print(f"\nRunning {len(thresholds)} threshold configurations...")

    strategy_returns_matrix = np.zeros((len(returns), len(thresholds)))
    strategy_metrics = []
    trade_counts = []

    for i, thr in enumerate(thresholds):
        result = run_risk_off_strategy(
            returns, aligned_mct, threshold=float(thr),
            transaction_cost_bps=10.0,
        )
        strategy_returns_matrix[:, i] = result.strategy_returns
        m = compute_metrics(result.strategy_returns, annualization=365 * 24)
        strategy_metrics.append(m)
        trade_counts.append(result.trade_count)

    bh_result = run_buy_and_hold(returns)
    bh_metrics = compute_metrics(bh_result.strategy_returns, annualization=365 * 24)

    # Find best strategy by Sharpe
    sharpes = np.array([m.sharpe for m in strategy_metrics])
    best_idx = int(np.argmax(sharpes))
    best_thr = thresholds[best_idx]
    best_metrics = strategy_metrics[best_idx]
    best_returns = strategy_returns_matrix[:, best_idx]

    # === Statistical tests ===
    print("\n" + "=" * 70)
    print("Statistical validation")
    print("=" * 70)

    # Downsample to daily returns for PBO/DSR stability
    bars_per_day = 24
    n_days = len(returns) // bars_per_day
    truncate_to = n_days * bars_per_day
    daily_matrix = strategy_returns_matrix[:truncate_to].reshape(
        n_days, bars_per_day, -1
    ).sum(axis=1)

    print(f"\nDaily returns matrix shape: {daily_matrix.shape}  (T_days × N_strategies)")

    print("\n--- PBO (Probability of Backtest Overfitting) ---")
    pbo_result = probability_of_backtest_overfitting(daily_matrix, s=16)
    print(f"  PBO:           {pbo_result.pbo:.3f}")
    print(f"  Interpretation: {pbo_result.interpretation}")
    print(f"  n strategies tested: {pbo_result.n_trials}")
    print(f"  CSCV splits:         {pbo_result.n_splits}")

    print("\n--- DSR (Deflated Sharpe Ratio) on best strategy ---")
    # Use daily strategy returns of best config
    best_daily = best_returns[:truncate_to].reshape(n_days, bars_per_day).sum(axis=1)
    dsr_result = deflated_sharpe_ratio(
        best_daily,
        n_trials=len(thresholds),
        annualization=365.0,
    )
    print(f"  Best threshold:        {best_thr:.2f}")
    print(f"  Annualized Sharpe:     {dsr_result.sharpe_annualized:+.2f}")
    print(f"  Expected max (luck):   {dsr_result.expected_max_sharpe:+.2f}")
    print(f"  Skewness:              {dsr_result.skewness:+.2f}")
    print(f"  Excess kurtosis:       {dsr_result.excess_kurtosis:+.2f}")
    print(f"  DSR z-statistic:       {dsr_result.deflated_sharpe_statistic:+.2f}")
    print(f"  p-value:               {dsr_result.p_value:.4f}")
    print(f"  Significant (p<0.05):  {dsr_result.is_significant}")

    # === Performance comparison ===
    print("\n" + "=" * 70)
    print("Best PRISM strategy vs buy-and-hold")
    print("=" * 70)
    print(f"  {'Metric':<22s} {'PRISM':>12s} {'Buy & Hold':>12s}")
    print(f"  {'-'*22} {'-'*12} {'-'*12}")
    print(f"  {'Total return':<22s} {best_metrics.total_return*100:>11.1f}% {bh_metrics.total_return*100:>11.1f}%")
    print(f"  {'Ann. return':<22s} {best_metrics.annualized_return*100:>11.1f}% {bh_metrics.annualized_return*100:>11.1f}%")
    print(f"  {'Ann. volatility':<22s} {best_metrics.annualized_vol*100:>11.1f}% {bh_metrics.annualized_vol*100:>11.1f}%")
    print(f"  {'Sharpe':<22s} {best_metrics.sharpe:>12.2f} {bh_metrics.sharpe:>12.2f}")
    print(f"  {'Sortino':<22s} {best_metrics.sortino:>12.2f} {bh_metrics.sortino:>12.2f}")
    print(f"  {'Max drawdown':<22s} {best_metrics.max_drawdown*100:>11.1f}% {bh_metrics.max_drawdown*100:>11.1f}%")
    print(f"  {'Calmar':<22s} {best_metrics.calmar:>12.2f} {bh_metrics.calmar:>12.2f}")
    print(f"  {'Trades':<22s} {trade_counts[best_idx]:>12d} {'1':>12s}")

    # === Plot ===
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

    # Panel 1: equity curves
    bh_equity = np.exp(np.cumsum(bh_result.strategy_returns))
    axes[0].plot(dates[1:], bh_equity, color="black", lw=0.8, label="Buy & Hold")

    # All strategy variants in light gray
    for i in range(len(thresholds)):
        eq = np.exp(np.cumsum(strategy_returns_matrix[:, i]))
        axes[0].plot(dates[1:], eq, color="gray", lw=0.3, alpha=0.4)

    # Best strategy in red
    best_equity = np.exp(np.cumsum(best_returns))
    axes[0].plot(
        dates[1:], best_equity, color="#cc0033", lw=1.2,
        label=f"Best PRISM (thr={best_thr:.2f})",
    )

    axes[0].set_yscale("log")
    axes[0].set_ylabel("Equity (log)")
    axes[0].set_title(
        f"PRISM validation — {len(thresholds)} threshold variants\n"
        f"PBO = {pbo_result.pbo:.3f} ({pbo_result.interpretation})  |  "
        f"DSR p = {dsr_result.p_value:.3f}"
    )
    axes[0].legend(loc="upper left", fontsize=9)
    axes[0].grid(alpha=0.3)

    # Panel 2: Sharpe vs threshold
    axes[1].plot(thresholds, sharpes, marker="o", color="#0066cc")
    axes[1].axhline(bh_metrics.sharpe, color="black", ls="--", lw=1,
                    label=f"Buy & Hold Sharpe = {bh_metrics.sharpe:.2f}")
    axes[1].axvline(best_thr, color="#cc0033", ls=":", lw=1,
                    label=f"Best thr = {best_thr:.2f}")
    axes[1].set_xlabel("MCT threshold")
    axes[1].set_ylabel("Annualized Sharpe")
    axes[1].legend(loc="best", fontsize=9)
    axes[1].grid(alpha=0.3)

    # Panel 3: MCT score series
    aligned_dates_mct = dates[1:]
    axes[2].plot(aligned_dates_mct, aligned_mct, color="#660066", lw=0.5)
    axes[2].axhline(best_thr, color="#cc0033", ls=":", lw=1, label=f"Best thr = {best_thr:.2f}")
    axes[2].set_ylabel("MCT score")
    axes[2].set_xlabel("Date")
    axes[2].set_ylim(0, 15)
    axes[2].legend(loc="upper left", fontsize=9)
    axes[2].grid(alpha=0.3)
    axes[2].xaxis.set_major_locator(mdates.YearLocator())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    out_path = out_dir / "validation_day4.png"
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nChart saved: {out_path}")

    # === Final verdict ===
    print()
    print("=" * 70)
    print("FINAL VERDICT")
    print("=" * 70)

    if pbo_result.pbo < 0.5 and dsr_result.is_significant:
        verdict = "✓ STATISTICALLY DEFENSIBLE"
        explanation = (
            "PBO < 0.5: optimizing the threshold IS likely to generalize.\n"
            "  DSR significant: Sharpe is unlikely from multiple-testing luck."
        )
    elif pbo_result.pbo < 0.5 and not dsr_result.is_significant:
        verdict = "? PROMISING BUT UNDERPOWERED"
        explanation = (
            "PBO is OK but DSR didn't clear significance — likely the\n"
            "  improvement over buy-and-hold is too small or the sample\n"
            "  is too short. Needs more data or larger effect."
        )
    elif pbo_result.pbo >= 0.5 and dsr_result.is_significant:
        verdict = "⚠ LIKELY OVERFITTED DESPITE SIGNIFICANT SHARPE"
        explanation = (
            "DSR clears, but PBO says best-IS won't generalize OOS.\n"
            "  Don't trust the chosen threshold."
        )
    else:
        verdict = "✗ FAILS BOTH TESTS"
        explanation = (
            "PBO high AND DSR not significant: this strategy is consistent\n"
            "  with random noise. The signal isn't there."
        )

    print(f"\n  {verdict}")
    print(f"\n  {explanation}")
    print()
    print("  KEY NUMBERS:")
    print(f"    PBO:         {pbo_result.pbo:.3f}  (lower is better)")
    print(f"    DSR p-value: {dsr_result.p_value:.4f}  (lower is better)")
    print(f"    Sharpe:      {dsr_result.sharpe_annualized:+.2f} (vs buy-and-hold {bh_metrics.sharpe:+.2f})")
    print(f"    Max DD:      {best_metrics.max_drawdown*100:.1f}%"
          f"  (vs buy-and-hold {bh_metrics.max_drawdown*100:.1f}%)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
