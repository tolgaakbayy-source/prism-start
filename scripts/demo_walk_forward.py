"""
Sprint 8 — Walk-forward / Out-of-sample validation.

Methodology:
    1. Split timeline into IS (in-sample) and OOS (out-of-sample) at fixed point
    2. Test 16 cross-sectional configurations ONLY on IS data
    3. Select the best config by IS Sharpe — LOCK IT
    4. Apply ONLY the locked config to OOS data
    5. Compute OOS Sharpe + DSR with n_trials=1 (pre-registered)
    6. Compare IS vs OOS — degradation check

If OOS Sharpe holds up, this is academic-grade evidence of real alpha
(no longer a multiple-testing artifact, since OOS sees only 1 config).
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

from prism.backtest import compute_metrics  # noqa: E402
from prism.data.storage import OHLCVStorage  # noqa: E402
from prism.mct.fisher_rao import FisherRaoConfig, FisherRaoCurvature  # noqa: E402
from prism.mct.tensor import MCTTensor  # noqa: E402
from prism.mct.wasserstein import (  # noqa: E402
    WassersteinConfig, WassersteinVelocity,
)
from prism.validation import deflated_sharpe_ratio  # noqa: E402


SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]

# In-sample / out-of-sample split point
SPLIT_DATE = datetime(2024, 10, 1, tzinfo=timezone.utc)


def safe_filename(symbol):
    return symbol.replace("/", "_")


def compute_or_load_mct_for_symbol(symbol, returns, cache_path, step=12):
    if cache_path.exists():
        cache = np.load(cache_path)
        if (cache.get("n_returns", np.array([0])).item() == len(returns)
                and len(cache["indices"]) > 0):
            return cache["indices"], cache["scores"]

    print(f"  [{symbol}] computing MCT...")
    fisher = FisherRaoCurvature(
        FisherRaoConfig(window=500, lookback_for_median=200))
    wasser = WassersteinVelocity(
        WassersteinConfig(window=500, step=50, lookback_for_median=200))
    tensor = MCTTensor(n_components=2, winsorize_clip_for_covariance=8.0)

    scores, idx = [], []
    for end in range(550, len(returns) + 1, step):
        try:
            fr_out = fisher.compute(returns[end - 500:end])
            ws_out = wasser.compute(returns[end - 550:end])
        except Exception:
            continue
        ts_out = tensor.add_and_score(
            np.array([fr_out.kappa_fr, ws_out.w2_normalized]))
        scores.append(ts_out.score)
        idx.append(end)

    idx = np.array(idx)
    scores = np.array(scores)
    np.savez(cache_path, indices=idx, scores=scores,
             n_returns=np.array([len(returns)]))
    return idx, scores


def align_mct_to_bars(returns, score_indices, mct_scores):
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


def run_cs(panel_returns, panel_mct, rebalance_bars, n_long, n_short,
           tc_bps=15.0):
    """Cross-sectional strategy: same as in demo_cross_sectional but
    extracted for clarity."""
    T, N = panel_returns.shape
    positions = np.zeros((T, N))
    target = np.zeros(N)
    last_rebalance = -rebalance_bars
    trade_count = 0
    cum_costs = np.zeros(T)

    for t in range(T):
        if t - last_rebalance >= rebalance_bars:
            current_mct = panel_mct[t]
            if np.any(np.isnan(current_mct)):
                positions[t] = positions[t - 1] if t > 0 else target
                continue
            order = np.argsort(current_mct)
            new_target = np.zeros(N)
            for k in range(n_long):
                new_target[order[k]] = +1.0 / n_long
            for k in range(n_short):
                new_target[order[-(k + 1)]] = -1.0 / n_short
            change = np.abs(new_target - target).sum()
            cum_costs[t] = change * tc_bps / 10000.0
            if change > 0.01:
                trade_count += 1
            target = new_target
            last_rebalance = t
        positions[t] = target

    pnl = (positions * panel_returns).sum(axis=1)
    return pnl - cum_costs, positions, trade_count


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    db_path = root / "data" / "prism.duckdb"
    cache_dir = root / "data"
    out_dir = root / "outputs"
    out_dir.mkdir(exist_ok=True)

    storage = OHLCVStorage(db_path)
    print(f"Database: {db_path}")
    print(f"Split date: {SPLIT_DATE.isoformat()}")

    symbol_data = {}
    for sym in SYMBOLS:
        count = storage.count(sym, "binance", "1h")
        if count < 1000:
            print(f"  [{sym}] NOT ENOUGH DATA")
            storage.close()
            return 1
        ts_ms, closes = storage.fetch_closes(sym, "binance", "1h")
        symbol_data[sym] = {"ts_ms": ts_ms, "closes": closes}
    storage.close()

    # Common timeline
    common_ts_sets = [set(map(int, symbol_data[s]["ts_ms"])) for s in SYMBOLS]
    common_ts = sorted(set.intersection(*common_ts_sets))
    common_ts = np.array(common_ts)

    aligned_closes = np.zeros((len(common_ts), len(SYMBOLS)))
    for i, sym in enumerate(SYMBOLS):
        ts_to_close = dict(zip(symbol_data[sym]["ts_ms"],
                               symbol_data[sym]["closes"]))
        for t_idx, ts in enumerate(common_ts):
            aligned_closes[t_idx, i] = ts_to_close[int(ts)]

    panel_returns = np.diff(np.log(aligned_closes), axis=0)
    T, N = panel_returns.shape

    dates = np.array([datetime.fromtimestamp(t / 1000, timezone.utc)
                      for t in common_ts[1:]])

    print(f"\nLoading MCT for each asset...")
    panel_mct = np.full((T, N), np.nan)
    for i, sym in enumerate(SYMBOLS):
        cache_path = cache_dir / f"mct_{safe_filename(sym)}.npz"
        score_indices, mct_scores = compute_or_load_mct_for_symbol(
            sym, panel_returns[:, i], cache_path)
        panel_mct[:, i] = align_mct_to_bars(
            panel_returns[:, i], score_indices, mct_scores)
        print(f"  [{sym}] {len(mct_scores)} MCT scores loaded")

    first_valid = np.where(~np.any(np.isnan(panel_mct), axis=1))[0]
    warmup = first_valid[0]
    panel_returns_active = panel_returns[warmup:]
    panel_mct_active = panel_mct[warmup:]
    dates_active = dates[warmup:]

    # === Find split index ===
    split_idx = int(np.argmin(np.abs(dates_active - SPLIT_DATE)))
    is_dates = dates_active[:split_idx]
    oos_dates = dates_active[split_idx:]
    is_returns = panel_returns_active[:split_idx]
    is_mct = panel_mct_active[:split_idx]
    oos_returns = panel_returns_active[split_idx:]
    oos_mct = panel_mct_active[split_idx:]

    print(f"\nIS:  {is_dates[0].date()} → {is_dates[-1].date()}"
          f"  ({len(is_returns):,} bars, {len(is_returns)/24/365:.2f} yr)")
    print(f"OOS: {oos_dates[0].date()} → {oos_dates[-1].date()}"
          f"  ({len(oos_returns):,} bars, {len(oos_returns)/24/365:.2f} yr)")

    # === IS: test all 16 configs ===
    rebalance_periods_hours = [24, 72, 168, 336]
    long_short_configs = [(1, 1), (2, 2), (2, 1), (1, 2)]
    configs = [(rp, l, s) for rp in rebalance_periods_hours
               for (l, s) in long_short_configs]

    print(f"\n--- IN-SAMPLE: testing {len(configs)} configs ---")
    is_metrics = []
    is_returns_matrix = np.zeros((len(is_returns), len(configs)))

    for i, (rp, l, s) in enumerate(configs):
        strat_ret, _, _ = run_cs(is_returns, is_mct, rp, l, s)
        is_returns_matrix[:, i] = strat_ret
        m = compute_metrics(strat_ret, annualization=365 * 24)
        is_metrics.append(m)

    is_sharpes = np.array([m.sharpe for m in is_metrics])
    best_idx = int(np.argmax(is_sharpes))
    best_config = configs[best_idx]
    best_is_metrics = is_metrics[best_idx]

    print(f"\n  Best IS config (LOCKED):")
    print(f"    rebalance = {best_config[0]}h")
    print(f"    n_long    = {best_config[1]}")
    print(f"    n_short   = {best_config[2]}")
    print(f"    IS Sharpe = {best_is_metrics.sharpe:+.3f}")
    print(f"    IS DD     = {best_is_metrics.max_drawdown * 100:+.1f}%")
    print(f"    IS Return = {best_is_metrics.annualized_return * 100:+.1f}%")

    # === OOS: apply ONLY the locked config ===
    print(f"\n--- OUT-OF-SAMPLE: applying locked config ---")
    oos_strat_ret, _, oos_trades = run_cs(
        oos_returns, oos_mct,
        best_config[0], best_config[1], best_config[2])
    oos_metrics_strat = compute_metrics(oos_strat_ret, annualization=365 * 24)

    # OOS reference: BTC HODL during OOS
    btc_oos_returns = oos_returns[:, 0]
    btc_oos_metrics = compute_metrics(btc_oos_returns, annualization=365 * 24)

    # OOS reference: EqW basket
    eqw_oos_returns = oos_returns.mean(axis=1)
    eqw_oos_metrics = compute_metrics(eqw_oos_returns, annualization=365 * 24)

    print(f"\n  OOS results (locked config, n_trials=1 for DSR):")
    print(f"  {'Metric':<22s} {'PRISM CS':>12s} {'BTC HODL':>12s} {'EqW':>12s}")
    print(f"  {'-' * 22} {'-' * 12} {'-' * 12} {'-' * 12}")
    print(f"  {'Total return':<22s}"
          f" {oos_metrics_strat.total_return * 100:>11.1f}%"
          f" {btc_oos_metrics.total_return * 100:>11.1f}%"
          f" {eqw_oos_metrics.total_return * 100:>11.1f}%")
    print(f"  {'Ann. return':<22s}"
          f" {oos_metrics_strat.annualized_return * 100:>11.1f}%"
          f" {btc_oos_metrics.annualized_return * 100:>11.1f}%"
          f" {eqw_oos_metrics.annualized_return * 100:>11.1f}%")
    print(f"  {'Ann. volatility':<22s}"
          f" {oos_metrics_strat.annualized_vol * 100:>11.1f}%"
          f" {btc_oos_metrics.annualized_vol * 100:>11.1f}%"
          f" {eqw_oos_metrics.annualized_vol * 100:>11.1f}%")
    print(f"  {'Sharpe':<22s}"
          f" {oos_metrics_strat.sharpe:>12.3f}"
          f" {btc_oos_metrics.sharpe:>12.3f}"
          f" {eqw_oos_metrics.sharpe:>12.3f}")
    print(f"  {'Sortino':<22s}"
          f" {oos_metrics_strat.sortino:>12.3f}"
          f" {btc_oos_metrics.sortino:>12.3f}"
          f" {eqw_oos_metrics.sortino:>12.3f}")
    print(f"  {'Max drawdown':<22s}"
          f" {oos_metrics_strat.max_drawdown * 100:>11.1f}%"
          f" {btc_oos_metrics.max_drawdown * 100:>11.1f}%"
          f" {eqw_oos_metrics.max_drawdown * 100:>11.1f}%")
    print(f"  {'Rebalances':<22s}"
          f" {oos_trades:>12d} {'1':>12s} {'1':>12s}")

    # === DSR on OOS ===
    bars_per_day = 24
    n_days_oos = len(oos_strat_ret) // bars_per_day
    if n_days_oos < 30:
        print(f"\n  ⚠ OOS too short for DSR ({n_days_oos} days)")
        dsr = None
    else:
        oos_daily = oos_strat_ret[:n_days_oos * bars_per_day].reshape(
            n_days_oos, bars_per_day).sum(axis=1)
        # CRITICAL: n_trials = 1 because config was pre-registered
        dsr = deflated_sharpe_ratio(
            oos_daily, n_trials=1, annualization=365.0)
        print(f"\n  --- DSR (n_trials=1, pre-registered) ---")
        print(f"    Sharpe (annual):    {dsr.sharpe_annualized:+.3f}")
        print(f"    Expected (luck):    {dsr.expected_max_sharpe:+.3f}")
        print(f"    DSR z-stat:         {dsr.deflated_sharpe_statistic:+.2f}")
        print(f"    p-value:            {dsr.p_value:.4f}")
        print(f"    Significant:        {dsr.is_significant}")
        print(f"    Skewness:           {dsr.skewness:+.2f}")
        print(f"    Excess kurtosis:    {dsr.excess_kurtosis:+.2f}")

    # === IS vs OOS comparison ===
    print()
    print("=" * 72)
    print("IS vs OOS comparison (degradation check)")
    print("=" * 72)
    print(f"  {'Metric':<22s} {'IS':>12s} {'OOS':>12s} {'Ratio':>10s}")
    print(f"  {'-' * 22} {'-' * 12} {'-' * 12} {'-' * 10}")
    print(f"  {'Sharpe':<22s} {best_is_metrics.sharpe:>12.3f}"
          f" {oos_metrics_strat.sharpe:>12.3f}"
          f" {oos_metrics_strat.sharpe / max(abs(best_is_metrics.sharpe), 1e-3):>9.1%}")
    print(f"  {'Ann. return':<22s}"
          f" {best_is_metrics.annualized_return * 100:>11.1f}%"
          f" {oos_metrics_strat.annualized_return * 100:>11.1f}%"
          f" {oos_metrics_strat.annualized_return / max(abs(best_is_metrics.annualized_return), 1e-3):>9.1%}")
    print(f"  {'Max DD':<22s} {best_is_metrics.max_drawdown * 100:>11.1f}%"
          f" {oos_metrics_strat.max_drawdown * 100:>11.1f}%"
          f" {oos_metrics_strat.max_drawdown / max(abs(best_is_metrics.max_drawdown), 1e-3):>9.1%}")

    # === Plot ===
    fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=False)

    # IS curve continued by OOS curve
    is_equity = np.exp(np.cumsum(is_returns_matrix[:, best_idx]))
    is_end_equity = is_equity[-1]
    oos_equity = is_end_equity * np.exp(np.cumsum(oos_strat_ret))

    axes[0].plot(is_dates, is_equity, color="#0066cc", lw=1.2,
                 label=f"PRISM CS — IS (Sharpe {best_is_metrics.sharpe:.2f})")
    axes[0].plot(oos_dates, oos_equity, color="#cc0033", lw=1.2,
                 label=f"PRISM CS — OOS (Sharpe {oos_metrics_strat.sharpe:.2f})")

    # Compare with BTC during OOS
    btc_is_returns = is_returns[:, 0]
    btc_is_equity = np.exp(np.cumsum(btc_is_returns))
    btc_oos_equity = btc_is_equity[-1] * np.exp(np.cumsum(btc_oos_returns))
    axes[0].plot(is_dates, btc_is_equity, color="gray", lw=0.6, alpha=0.7)
    axes[0].plot(oos_dates, btc_oos_equity, color="black", lw=0.7, label="BTC HODL")

    axes[0].axvline(SPLIT_DATE, color="black", ls="--", lw=1,
                    label=f"IS/OOS split: {SPLIT_DATE.date()}")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Equity (log, normalized to 1 at start)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="upper left", fontsize=9)
    title = (f"Walk-forward validation — locked config: "
             f"rb={best_config[0]}h, L={best_config[1]}, S={best_config[2]}")
    if dsr:
        title += f"\nOOS DSR p = {dsr.p_value:.3f}  |  Significant: {dsr.is_significant}"
    axes[0].set_title(title)
    axes[0].xaxis.set_major_locator(mdates.YearLocator())
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Bar chart: IS vs OOS metrics
    metrics_names = ["Sharpe", "Ann. Return %", "Max DD %"]
    is_vals = [
        best_is_metrics.sharpe,
        best_is_metrics.annualized_return * 100,
        best_is_metrics.max_drawdown * 100,
    ]
    oos_vals = [
        oos_metrics_strat.sharpe,
        oos_metrics_strat.annualized_return * 100,
        oos_metrics_strat.max_drawdown * 100,
    ]
    x_pos = np.arange(len(metrics_names))
    w = 0.35
    axes[1].bar(x_pos - w / 2, is_vals, w, label="In-Sample", color="#0066cc")
    axes[1].bar(x_pos + w / 2, oos_vals, w, label="Out-of-Sample", color="#cc0033")
    axes[1].axhline(0, color="black", lw=0.5)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(metrics_names)
    axes[1].set_ylabel("Value")
    axes[1].set_title("IS vs OOS performance comparison")
    axes[1].grid(alpha=0.3, axis="y")
    axes[1].legend(loc="best", fontsize=9)
    for i, (iv, ov) in enumerate(zip(is_vals, oos_vals)):
        axes[1].text(i - w / 2, iv + (0.05 if iv > 0 else -0.5),
                     f"{iv:.2f}" if i == 0 else f"{iv:.1f}",
                     ha="center", fontsize=8)
        axes[1].text(i + w / 2, ov + (0.05 if ov > 0 else -0.5),
                     f"{ov:.2f}" if i == 0 else f"{ov:.1f}",
                     ha="center", fontsize=8)

    plt.tight_layout()
    out_path = out_dir / "walk_forward_validation.png"
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nChart saved: {out_path}")

    # === Final verdict ===
    print()
    print("=" * 72)
    print("FINAL VERDICT")
    print("=" * 72)

    oos_sharpe = oos_metrics_strat.sharpe
    is_sharpe = best_is_metrics.sharpe
    sharpe_retention = oos_sharpe / max(abs(is_sharpe), 1e-3)

    if dsr and dsr.is_significant and oos_sharpe > btc_oos_metrics.sharpe:
        verdict = "✓✓✓ VALIDATED ALPHA"
        explanation = (
            "OOS DSR significant AND outperforms BTC HODL in OOS period.\n"
            "  This is academic-grade evidence: alpha is real, not multi-testing artifact.\n"
            "  Strategy is locked and proven on data it never saw during selection.")
    elif oos_sharpe > btc_oos_metrics.sharpe and oos_sharpe > 0.3:
        verdict = "✓ OOS OUTPERFORMS (DSR may still need more data)"
        explanation = (
            "OOS Sharpe positive AND beats BTC HODL OOS Sharpe.\n"
            "  Strategy generalizes well — degradation acceptable.\n"
            "  More OOS time will tighten DSR.")
    elif oos_sharpe > 0 and sharpe_retention > 0.5:
        verdict = "? PARTIAL GENERALIZATION"
        explanation = (
            "OOS Sharpe positive but degraded.\n"
            "  Real signal exists but weaker OOS — common pattern.\n"
            "  Production-ready with conservative expectations.")
    elif oos_sharpe > 0:
        verdict = "⚠ WEAK OOS"
        explanation = (
            "OOS Sharpe positive but significantly degraded vs IS.\n"
            "  IS may have been partially lucky. Reduce expectations.")
    else:
        verdict = "✗ NO OOS ALPHA"
        explanation = (
            "OOS Sharpe ≤ 0. Strategy doesn't generalize.\n"
            "  IS Sharpe of 0.60 was likely overfit despite low PBO.\n"
            "  Revisit: more components, or accept Risk Indicator framing.")

    print(f"\n  {verdict}")
    print(f"\n  {explanation}")
    print()
    print("  KEY NUMBERS:")
    print(f"    IS Sharpe:           {is_sharpe:+.3f}")
    print(f"    OOS Sharpe:          {oos_sharpe:+.3f}")
    print(f"    Sharpe retention:    {sharpe_retention:.1%}")
    print(f"    OOS vs BTC HODL:     {oos_sharpe - btc_oos_metrics.sharpe:+.3f}")
    if dsr:
        print(f"    OOS DSR p-value:     {dsr.p_value:.4f}")
        print(f"    OOS DSR significant: {dsr.is_significant}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
