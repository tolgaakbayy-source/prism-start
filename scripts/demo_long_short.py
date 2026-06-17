"""
Day 5 — Long-short strategy validation.

Strategy: position scales smoothly from +1 (long) when MCT < calm_threshold
          to -1 (short) when MCT > critical_threshold.

Tests 64 combinations: 8 × 8 grid over (calm, critical) thresholds.

Uses cached MCT scores from data/mct_scores_cache.npz if available;
otherwise computes from scratch.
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
    compute_metrics, run_buy_and_hold, run_long_short_strategy,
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


def compute_or_load_mct(returns: np.ndarray, cache_path: Path, step: int = 12):
    """Compute MCT scores or load from cache if compatible."""
    if cache_path.exists():
        cache = np.load(cache_path)
        if (cache.get("n_returns", np.array([0])).item() == len(returns)
                and len(cache["indices"]) > 0):
            print(f"Loaded MCT cache from {cache_path}")
            return cache["indices"], cache["scores"]

    print("Computing MCT scores from scratch (~4-6 min)...")
    fisher = FisherRaoCurvature(
        FisherRaoConfig(window=500, lookback_for_median=200)
    )
    wasser = WassersteinVelocity(
        WassersteinConfig(window=500, step=50, lookback_for_median=200)
    )
    tensor = MCTTensor(n_components=2, winsorize_clip_for_covariance=8.0)

    mct_scores: list[float] = []
    score_indices: list[int] = []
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
            np.array([fr_out.kappa_fr, ws_out.w2_normalized])
        )
        mct_scores.append(ts_out.score)
        score_indices.append(end)
        if (i + 1) % log_every == 0:
            print(f"  {i + 1}/{n_total}  elapsed {time.time() - t0:.0f}s")

    score_indices = np.array(score_indices)
    mct_scores = np.array(mct_scores)
    np.savez(
        cache_path, indices=score_indices, scores=mct_scores,
        n_returns=np.array([len(returns)]),
    )
    print(f"Cached to {cache_path}")
    return score_indices, mct_scores


def align_mct_to_returns(returns, score_indices, mct_scores):
    """Forward-fill MCT scores to align with per-bar returns."""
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
    cache_path = project_root / "data" / "mct_scores_cache.npz"
    out_dir = project_root / "outputs"
    out_dir.mkdir(exist_ok=True)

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

    score_indices, mct_scores = compute_or_load_mct(returns, cache_path)
    aligned_mct = align_mct_to_returns(returns, score_indices, mct_scores)

    # === Strategy grid: 8 × 8 = 64 combinations ===
    calm_grid = np.linspace(1.5, 5.0, 8)
    critical_grid = np.linspace(3.0, 12.0, 8)

    configs = []
    for c in calm_grid:
        for cr in critical_grid:
            if cr > c:  # critical must exceed calm
                configs.append((float(c), float(cr)))

    print(f"\nRunning {len(configs)} long-short strategy variants...")

    strategy_returns_matrix = np.zeros((len(returns), len(configs)))
    strategy_metrics = []
    trade_counts = []

    for i, (calm_thr, crit_thr) in enumerate(configs):
        result = run_long_short_strategy(
            returns, aligned_mct,
            calm_threshold=calm_thr, critical_threshold=crit_thr,
            transaction_cost_bps=10.0,
            min_hold_bars=12,  # 12-hour minimum hold
        )
        strategy_returns_matrix[:, i] = result.strategy_returns
        m = compute_metrics(result.strategy_returns, annualization=365 * 24)
        strategy_metrics.append(m)
        trade_counts.append(result.trade_count)

    bh_result = run_buy_and_hold(returns)
    bh_metrics = compute_metrics(bh_result.strategy_returns, annualization=365 * 24)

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
    n_days = len(returns) // bars_per_day
    truncate_to = n_days * bars_per_day
    daily_matrix = strategy_returns_matrix[:truncate_to].reshape(
        n_days, bars_per_day, -1
    ).sum(axis=1)
    print(f"Daily returns matrix: {daily_matrix.shape}")

    print("\n--- PBO ---")
    pbo = probability_of_backtest_overfitting(daily_matrix, s=16)
    print(f"  PBO:           {pbo.pbo:.3f}")
    print(f"  Interpretation: {pbo.interpretation}")
    print(f"  n strategies: {pbo.n_trials}")

    print("\n--- DSR (best strategy) ---")
    best_daily = best_returns[:truncate_to].reshape(n_days, bars_per_day).sum(axis=1)
    dsr = deflated_sharpe_ratio(
        best_daily, n_trials=len(configs), annualization=365.0,
    )
    print(f"  Best config (calm, critical): {best_config[0]:.2f}, {best_config[1]:.2f}")
    print(f"  Annualized Sharpe:     {dsr.sharpe_annualized:+.2f}")
    print(f"  Expected max (luck):   {dsr.expected_max_sharpe:+.2f}")
    print(f"  Skewness:              {dsr.skewness:+.2f}")
    print(f"  Excess kurtosis:       {dsr.excess_kurtosis:+.2f}")
    print(f"  DSR z-statistic:       {dsr.deflated_sharpe_statistic:+.2f}")
    print(f"  p-value:               {dsr.p_value:.4f}")
    print(f"  Significant:           {dsr.is_significant}")

    # === Performance ===
    print("\n" + "=" * 72)
    print("Best long-short PRISM vs buy-and-hold")
    print("=" * 72)
    print(f"  {'Metric':<22s} {'PRISM L/S':>12s} {'Buy & Hold':>12s}")
    print(f"  {'-' * 22} {'-' * 12} {'-' * 12}")
    print(f"  {'Total return':<22s} {best_metrics.total_return * 100:>11.1f}% {bh_metrics.total_return * 100:>11.1f}%")
    print(f"  {'Ann. return':<22s} {best_metrics.annualized_return * 100:>11.1f}% {bh_metrics.annualized_return * 100:>11.1f}%")
    print(f"  {'Ann. volatility':<22s} {best_metrics.annualized_vol * 100:>11.1f}% {bh_metrics.annualized_vol * 100:>11.1f}%")
    print(f"  {'Sharpe':<22s} {best_metrics.sharpe:>12.2f} {bh_metrics.sharpe:>12.2f}")
    print(f"  {'Sortino':<22s} {best_metrics.sortino:>12.2f} {bh_metrics.sortino:>12.2f}")
    print(f"  {'Max drawdown':<22s} {best_metrics.max_drawdown * 100:>11.1f}% {bh_metrics.max_drawdown * 100:>11.1f}%")
    print(f"  {'Calmar':<22s} {best_metrics.calmar:>12.2f} {bh_metrics.calmar:>12.2f}")
    print(f"  {'Trades':<22s} {trade_counts[best_idx]:>12d} {'1':>12s}")

    # === Plot ===
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

    bh_equity = np.exp(np.cumsum(bh_result.strategy_returns))
    axes[0].plot(dates[1:], bh_equity, color="black", lw=0.8, label="Buy & Hold")

    for i in range(len(configs)):
        eq = np.exp(np.cumsum(strategy_returns_matrix[:, i]))
        axes[0].plot(dates[1:], eq, color="gray", lw=0.3, alpha=0.3)

    best_equity = np.exp(np.cumsum(best_returns))
    axes[0].plot(
        dates[1:], best_equity, color="#cc0033", lw=1.2,
        label=f"Best L/S (calm={best_config[0]:.2f}, crit={best_config[1]:.2f})",
    )

    axes[0].set_yscale("log")
    axes[0].set_ylabel("Equity (log)")
    axes[0].set_title(
        f"PRISM Long-Short — {len(configs)} variants\n"
        f"PBO = {pbo.pbo:.3f}  |  DSR p = {dsr.p_value:.3f}"
    )
    axes[0].legend(loc="upper left", fontsize=9)
    axes[0].grid(alpha=0.3)

    # Sharpe heatmap (calm vs critical)
    n_calm = len(calm_grid)
    n_crit = len(critical_grid)
    heatmap = np.full((n_calm, n_crit), np.nan)
    for i, (c, cr) in enumerate(configs):
        ci = int(np.where(calm_grid == c)[0][0])
        cri = int(np.where(critical_grid == cr)[0][0])
        heatmap[ci, cri] = sharpes[i]

    im = axes[1].imshow(
        heatmap, aspect="auto", origin="lower", cmap="RdYlGn",
        extent=[critical_grid[0], critical_grid[-1], calm_grid[0], calm_grid[-1]],
    )
    axes[1].set_xlabel("critical_threshold")
    axes[1].set_ylabel("calm_threshold")
    axes[1].set_title("Annualized Sharpe heatmap")
    plt.colorbar(im, ax=axes[1], label="Sharpe")

    # Position over time
    best_positions = run_long_short_strategy(
        returns, aligned_mct,
        calm_threshold=best_config[0], critical_threshold=best_config[1],
        transaction_cost_bps=10.0, min_hold_bars=12,
    ).positions

    axes[2].plot(dates[1:], best_positions, color="#0066cc", lw=0.6)
    axes[2].axhline(0, color="black", lw=0.4, alpha=0.4)
    axes[2].set_ylabel("Position\n(+1 long, -1 short)")
    axes[2].set_xlabel("Date")
    axes[2].set_ylim(-1.2, 1.2)
    axes[2].grid(alpha=0.3)
    axes[2].xaxis.set_major_locator(mdates.YearLocator())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    out_path = out_dir / "validation_long_short.png"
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
        explanation = (
            "PBO acceptable + DSR significant + outperforms buy-and-hold.\n"
            "  This is a statistically defensible long-short alpha strategy."
        )
    elif pbo.pbo < 0.5 and dsr.is_significant:
        verdict = "✓ STATISTICALLY SIGNIFICANT (vs random)"
        explanation = (
            "Sharpe beats the multiple-testing bar but is similar to buy-and-hold.\n"
            "  Real risk-adjusted signal but absolute performance modest."
        )
    elif pbo.pbo < 0.5:
        verdict = "? PROMISING BUT UNDERPOWERED"
        explanation = (
            "Stable across CSCV splits but Sharpe doesn't clear luck threshold.\n"
            "  Try: more components, different sizing, or shift to risk overlay framing."
        )
    else:
        verdict = "✗ INSUFFICIENT EDGE"
        explanation = (
            "Both tests fail. Long-only with smoothing is the better product framing."
        )

    print(f"\n  {verdict}")
    print(f"\n  {explanation}")
    print()
    print("  KEY NUMBERS:")
    print(f"    PBO:         {pbo.pbo:.3f}")
    print(f"    DSR p-value: {dsr.p_value:.4f}")
    print(f"    Sharpe:      {dsr.sharpe_annualized:+.2f} (vs B&H {bh_metrics.sharpe:+.2f})")
    print(f"    Max DD:      {best_metrics.max_drawdown * 100:.1f}% (vs B&H {bh_metrics.max_drawdown * 100:.1f}%)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
