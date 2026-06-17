"""
Demo: Fisher-Rao curvature on synthetic regime-switching data.

Run:
    cd prism-start
    python -m pip install -e .
    python scripts/demo_fisher_rao.py

Expected output:
    A chart saved to outputs/fisher_rao_demo.png showing:
        - Top: cumulative log returns (price-like) with regime backgrounds
        - Middle: rolling volatility (for comparison — this is the lagging signal)
        - Bottom: Fisher-Rao curvature (kappa_fr) — should SPIKE BEFORE the crisis regime

    The whole point of PRISM:
        Volatility tells you the crisis is happening.
        Fisher-Rao tells you the crisis is coming.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Make src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from prism.data.synthetic import synthetic_btc_like_series  # noqa: E402
from prism.mct.fisher_rao import FisherRaoCurvature, FisherRaoConfig  # noqa: E402


def rolling_apply(
    returns: np.ndarray,
    window: int,
    step: int,
    indicator: FisherRaoCurvature,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the indicator in a sliding window over the returns series."""
    indices = []
    values = []
    for end in range(window, len(returns) + 1, step):
        out = indicator.compute(returns[end - window : end])
        indices.append(end)
        values.append(out.kappa_fr)
    return np.array(indices), np.array(values)


def main() -> int:
    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    print("Generating synthetic regime-switching returns ...")
    returns, labels, meta = synthetic_btc_like_series(seed=42)
    print(f"  total bars: {meta['total_bars']:,}")
    print(f"  regime boundaries (bar idx): {meta['regime_boundaries_bars']}")
    print(f"  regimes: {meta['regime_names']}")

    print("\nRunning Fisher-Rao curvature in rolling windows ...")
    indicator = FisherRaoCurvature(FisherRaoConfig(window=500, lookback_for_median=200))
    t0 = time.time()
    # Step = 60 bars (1 hour) to keep demo fast
    idx, kappa = rolling_apply(returns, window=500, step=60, indicator=indicator)
    elapsed = time.time() - t0
    print(f"  computed {len(kappa)} curvature points in {elapsed:.1f}s")
    print(f"  kappa stats: min={kappa.min():.2f}  max={kappa.max():.2f}  mean={kappa.mean():.2f}")

    # Rolling volatility for comparison (the LAGGING benchmark)
    vol_window = 500
    vol = np.array(
        [returns[i - vol_window : i].std() for i in range(vol_window, len(returns), 60)]
    )
    vol_idx = np.arange(vol_window, len(returns), 60)

    # Cumulative log-return for the "price" panel
    price = np.cumsum(returns)

    # --- Plot ---
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    regime_colors = ["#e6f3ff", "#fff4cc", "#ffd6d6", "#d6f0d6"]
    regime_boundaries = [0] + meta["regime_boundaries_bars"]
    regime_names = meta["regime_names"]

    def shade_regimes(ax: plt.Axes) -> None:
        for i in range(len(regime_names)):
            ax.axvspan(
                regime_boundaries[i],
                regime_boundaries[i + 1],
                alpha=0.35,
                color=regime_colors[i],
                label=regime_names[i] if ax is axes[0] else None,
                zorder=0,
            )
        # Crisis onset line
        crisis_start = regime_boundaries[2]
        ax.axvline(crisis_start, color="red", lw=1.0, ls="--", alpha=0.7, zorder=1)

    # Panel 1: price
    axes[0].plot(price, color="#222", lw=0.8)
    axes[0].set_ylabel("Cumulative log-return\n(price proxy)")
    axes[0].set_title("PRISM — Fisher-Rao Curvature on Synthetic Regime-Switching Returns")
    shade_regimes(axes[0])
    axes[0].legend(loc="upper left", fontsize=9, framealpha=0.9)
    axes[0].grid(alpha=0.3)

    # Panel 2: rolling volatility (the lagging benchmark)
    axes[1].plot(vol_idx, vol * np.sqrt(1440), color="#0066cc", lw=1.0, label="Realized vol (lagging)")
    axes[1].set_ylabel("Rolling volatility\n(daily-scaled)")
    shade_regimes(axes[1])
    axes[1].legend(loc="upper left", fontsize=9, framealpha=0.9)
    axes[1].grid(alpha=0.3)

    # Panel 3: Fisher-Rao curvature kappa
    axes[2].plot(idx, kappa, color="#cc0033", lw=1.2, label="κ_FR (Fisher-Rao curvature)")
    axes[2].axhline(0, color="black", lw=0.5, alpha=0.4)
    axes[2].axhline(2.0, color="orange", lw=0.7, ls=":", alpha=0.7, label="elevated threshold (2.0)")
    axes[2].axhline(3.5, color="red", lw=0.7, ls=":", alpha=0.7, label="critical threshold (3.5)")
    axes[2].set_ylabel("κ_FR\n(robust z-score)")
    axes[2].set_xlabel("Bar index (1-minute)")
    shade_regimes(axes[2])
    axes[2].legend(loc="upper left", fontsize=9, framealpha=0.9)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    out_path = out_dir / "fisher_rao_demo.png"
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  chart saved: {out_path}")

    # --- Validation summary ---
    print("\n=== Validation ===")
    crisis_start_bar = regime_boundaries[2]
    # Find max kappa in 1-day window before crisis onset (lead-time test)
    pre_crisis_mask = (idx >= crisis_start_bar - 1440) & (idx < crisis_start_bar)
    if pre_crisis_mask.any():
        max_pre_crisis = kappa[pre_crisis_mask].max()
        print(f"  Max κ_FR in 24h BEFORE crisis onset:  {max_pre_crisis:+.2f}")
    in_crisis_mask = (idx >= crisis_start_bar) & (idx < regime_boundaries[3])
    if in_crisis_mask.any():
        max_in_crisis = kappa[in_crisis_mask].max()
        print(f"  Max κ_FR during crisis:               {max_in_crisis:+.2f}")
    calm_mask = idx < regime_boundaries[1]
    if calm_mask.any():
        max_calm = kappa[calm_mask].max()
        print(f"  Max κ_FR during calm baseline:        {max_calm:+.2f}")

    # Pass/fail criterion: pre-crisis kappa should exceed calm baseline noticeably
    if pre_crisis_mask.any() and calm_mask.any():
        margin = kappa[pre_crisis_mask].max() - kappa[calm_mask].max()
        verdict = "PASS" if margin > 1.0 else "INVESTIGATE"
        print(f"\n  Pre-crisis vs calm margin: {margin:+.2f}  →  {verdict}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
