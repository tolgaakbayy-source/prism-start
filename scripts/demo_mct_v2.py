"""
Run combined MCT v2 (Fisher-Rao + Wasserstein-2) on real BTC/USDT data.

Question this answers:
    Does combining two mathematical lenses catch crises that
    Fisher-Rao alone missed?
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from prism.data.storage import OHLCVStorage  # noqa: E402
from prism.mct.fisher_rao import FisherRaoConfig, FisherRaoCurvature  # noqa: E402
from prism.mct.tensor import MCTTensor  # noqa: E402
from prism.mct.wasserstein import WassersteinConfig, WassersteinVelocity  # noqa: E402


KNOWN_CRISES = [
    ("2021-05-19", "May 2021 dump",        "#ff6600"),
    ("2022-05-09", "LUNA / Terra",         "#cc0033"),
    ("2022-06-13", "Celsius / 3AC",        "#cc0033"),
    ("2022-11-08", "FTX collapse",         "#cc0033"),
    ("2023-03-10", "SVB / Banking",        "#ff6600"),
    ("2024-08-05", "Yen carry unwind",     "#ff6600"),
]


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    db_path = project_root / "data" / "prism.duckdb"
    out_dir = project_root / "outputs"
    out_dir.mkdir(exist_ok=True)

    if not db_path.exists():
        print(f"Database not found: {db_path}")
        print("Run: python scripts/backfill.py")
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

    print()
    print("Initializing MCT v2 (Fisher-Rao + Wasserstein-2)...")
    fisher = FisherRaoCurvature(
        FisherRaoConfig(window=500, lookback_for_median=200)
    )
    wasser = WassersteinVelocity(
        WassersteinConfig(window=500, step=50, lookback_for_median=200)
    )
    tensor = MCTTensor(n_components=2)

    step = 12  # 12 hours
    kappa_vals: list[float] = []
    w2_vals: list[float] = []
    mct_vals: list[float] = []
    indicator_dates: list[datetime] = []

    print("Computing (4-6 minutes — Fisher-Rao is the slow part)...")
    t0 = time.time()
    # Need 550 bars (W₂ needs window+step = 500+50)
    n_total = (len(returns) - 550) // step
    log_every = max(1, n_total // 20)

    for i, end in enumerate(range(550, len(returns) + 1, step)):
        try:
            fr_out = fisher.compute(returns[end - 500:end])
            ws_out = wasser.compute(returns[end - 550:end])
        except Exception as e:
            print(f"  Skipping bar {end}: {e}")
            continue

        components = np.array([fr_out.kappa_fr, ws_out.w2_normalized])
        ts_out = tensor.add_and_score(components)

        kappa_vals.append(fr_out.kappa_fr)
        w2_vals.append(ws_out.w2_normalized)
        mct_vals.append(ts_out.score)
        indicator_dates.append(dates[1 + end])

        if (i + 1) % log_every == 0:
            elapsed = time.time() - t0
            pct = (i + 1) / n_total * 100
            print(f"  {i + 1:5d}/{n_total} ({pct:4.0f}%)  elapsed {elapsed:5.0f}s")

    kappa = np.array(kappa_vals)
    w2 = np.array(w2_vals)
    mct = np.array(mct_vals)
    elapsed_total = time.time() - t0

    print()
    print(f"Done in {elapsed_total:.0f}s. {len(mct)} points computed.")
    print(f"  κ_FR:  min={kappa.min():+8.2f}  max={kappa.max():+8.2f}  mean={kappa.mean():+6.2f}")
    print(f"  W_2 :  min={w2.min():+8.2f}  max={w2.max():+8.2f}  mean={w2.mean():+6.2f}")
    print(f"  MCT :  min={mct.min():+8.2f}  max={mct.max():+8.2f}  mean={mct.mean():+6.2f}")

    # === Plot 4 panels ===
    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)

    # Panel 1: price (log scale)
    axes[0].plot(dates[1:], closes[1:], color="black", lw=0.5)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("BTC/USDT\n(log)")
    axes[0].set_title(
        "PRISM MCT v2 — Fisher-Rao + Wasserstein-2 on real Binance BTC/USDT 1h"
    )

    # Mark crises on all panels
    y_top = axes[0].get_ylim()[1]
    for date_str, label, color in KNOWN_CRISES:
        crisis_dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
        if crisis_dt < dates[0] or crisis_dt > dates[-1]:
            continue
        for ax in axes:
            ax.axvline(crisis_dt, color=color, ls="--", lw=0.8, alpha=0.55)
        axes[0].text(
            crisis_dt, y_top * 0.75, label,
            rotation=90, va="top", fontsize=8, color=color, alpha=0.9,
        )

    for ax in axes:
        ax.grid(alpha=0.3)

    # Panel 2: κ_FR
    axes[1].plot(indicator_dates, kappa, color="#cc0033", lw=0.7)
    axes[1].axhline(0, color="black", lw=0.4, alpha=0.4)
    axes[1].axhline(2.0, color="orange", ls=":", lw=0.7, alpha=0.7, label="2.0")
    axes[1].axhline(3.5, color="red", ls=":", lw=0.7, alpha=0.7, label="3.5")
    axes[1].set_ylabel("κ_FR\n(Fisher-Rao)")
    axes[1].legend(loc="upper left", fontsize=8)

    # Panel 3: W_2
    axes[2].plot(indicator_dates, w2, color="#0066cc", lw=0.7)
    axes[2].axhline(0, color="black", lw=0.4, alpha=0.4)
    axes[2].axhline(2.0, color="orange", ls=":", lw=0.7, alpha=0.7, label="2.0")
    axes[2].axhline(3.5, color="red", ls=":", lw=0.7, alpha=0.7, label="3.5")
    axes[2].set_ylabel("W_2\n(Wasserstein)")
    axes[2].legend(loc="upper left", fontsize=8)

    # Panel 4: combined MCT
    axes[3].plot(indicator_dates, mct, color="#660066", lw=1.0)
    axes[3].axhline(2.0, color="orange", ls=":", lw=0.7, alpha=0.7,
                    label="Elevated (2.0)")
    axes[3].axhline(3.5, color="red", ls=":", lw=0.7, alpha=0.7,
                    label="Critical (3.5)")
    axes[3].set_ylabel("MCT score\n(Mahalanobis)")
    axes[3].set_xlabel("Date")
    axes[3].legend(loc="upper left", fontsize=8)
    axes[3].xaxis.set_major_locator(mdates.YearLocator())
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    out_path = out_dir / "mct_v2_real_btc.png"
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nChart saved: {out_path}")

    # === Lead-time analysis: side-by-side comparison ===
    print()
    print("=" * 80)
    print("Lead-time comparison (max signal in 3 days before each crisis)")
    print("=" * 80)
    print(
        f"  {'Date':12s} {'Crisis':25s} {'κ_FR':>8s} {'W_2':>8s} {'MCT':>8s}"
        f"  Verdict"
    )
    print(f"  {'-' * 12} {'-' * 25} {'-' * 8} {'-' * 8} {'-' * 8}  {'-' * 7}")

    ind_dates_arr = np.array(indicator_dates)
    for date_str, label, _ in KNOWN_CRISES:
        crisis_dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
        if crisis_dt < dates[0] or crisis_dt > dates[-1]:
            continue
        window_start = crisis_dt - timedelta(days=3)
        mask = (ind_dates_arr >= window_start) & (ind_dates_arr < crisis_dt)
        if not mask.any():
            continue
        max_k = float(kappa[mask].max())
        max_w = float(w2[mask].max())
        max_m = float(mct[mask].max())

        # Combined verdict
        if max_m > 3.5:
            verdict = "✓ CRITICAL"
        elif max_m > 2.0:
            verdict = "✓ ELEVATED"
        elif max_k > 2.0 or max_w > 2.0:
            verdict = "  one-only"
        else:
            verdict = "  weak"

        print(
            f"  {date_str} {label:25s} {max_k:+8.2f} {max_w:+8.2f} {max_m:+8.2f}"
            f"  {verdict}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
