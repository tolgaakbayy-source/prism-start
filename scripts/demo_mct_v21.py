"""
MCT v2.1 — robust two-layer combiner on real BTC/USDT data.

Expected: All 5 known crises caught (LUNA, Celsius, FTX, SVB, Yen).
Compare with demo_mct_v2.py output to see the improvement.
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

    print("\nInitializing MCT v2.1 (winsorized covariance + max-component fallback)...")
    fisher = FisherRaoCurvature(
        FisherRaoConfig(window=500, lookback_for_median=200)
    )
    wasser = WassersteinVelocity(
        WassersteinConfig(window=500, step=50, lookback_for_median=200)
    )
    tensor = MCTTensor(
        n_components=2,
        winsorize_clip_for_covariance=8.0,
    )

    step = 12
    kappa_vals: list[float] = []
    w2_vals: list[float] = []
    mct_vals: list[float] = []
    mahal_vals: list[float] = []
    maxcomp_vals: list[float] = []
    indicator_dates: list[datetime] = []

    print("Computing... (4-6 minutes)")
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

        kappa_vals.append(fr_out.kappa_fr)
        w2_vals.append(ws_out.w2_normalized)
        mct_vals.append(ts_out.score)
        mahal_vals.append(ts_out.score_mahalanobis)
        maxcomp_vals.append(ts_out.score_max_component)
        indicator_dates.append(dates[1 + end])

        if (i + 1) % log_every == 0:
            elapsed = time.time() - t0
            pct = (i + 1) / n_total * 100
            print(f"  {i + 1:5d}/{n_total} ({pct:4.0f}%)  elapsed {elapsed:5.0f}s")

    kappa = np.array(kappa_vals)
    w2 = np.array(w2_vals)
    mct = np.array(mct_vals)
    mahal = np.array(mahal_vals)
    maxcomp = np.array(maxcomp_vals)
    elapsed_total = time.time() - t0

    print(f"\nDone in {elapsed_total:.0f}s. {len(mct)} points computed.")
    print(f"  κ_FR:        min={kappa.min():+8.2f}  max={kappa.max():+8.2f}")
    print(f"  W_2 :        min={w2.min():+8.2f}  max={w2.max():+8.2f}")
    print(f"  Mahalanobis: min={mahal.min():+8.2f}  max={mahal.max():+8.2f}")
    print(f"  MaxComp:     min={maxcomp.min():+8.2f}  max={maxcomp.max():+8.2f}")
    print(f"  Combined:    min={mct.min():+8.2f}  max={mct.max():+8.2f}")

    # === Plot ===
    fig, axes = plt.subplots(5, 1, figsize=(16, 14), sharex=True)

    axes[0].plot(dates[1:], closes[1:], color="black", lw=0.5)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("BTC/USDT\n(log)")
    axes[0].set_title("PRISM MCT v2.1 — Robust combiner on Binance BTC/USDT 1h")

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

    axes[1].plot(indicator_dates, kappa, color="#cc0033", lw=0.7, label="κ_FR")
    axes[1].axhline(2.0, color="orange", ls=":", lw=0.7, alpha=0.7)
    axes[1].axhline(3.5, color="red", ls=":", lw=0.7, alpha=0.7)
    axes[1].set_ylabel("κ_FR")
    axes[1].set_ylim(-15, 15)  # Clip for readability (real range much wider)
    axes[1].text(0.99, 0.02, "(clipped at ±15 for display)",
                 transform=axes[1].transAxes, ha="right", fontsize=7, alpha=0.7)

    axes[2].plot(indicator_dates, w2, color="#0066cc", lw=0.7, label="W_2")
    axes[2].axhline(2.0, color="orange", ls=":", lw=0.7, alpha=0.7)
    axes[2].axhline(3.5, color="red", ls=":", lw=0.7, alpha=0.7)
    axes[2].set_ylabel("W_2")
    axes[2].set_ylim(-5, 10)

    axes[3].plot(indicator_dates, mahal, color="#009933", lw=0.7,
                 label="Mahalanobis")
    axes[3].plot(indicator_dates, maxcomp, color="#ff8800", lw=0.7, alpha=0.8,
                 label="Max-component")
    axes[3].axhline(2.0, color="orange", ls=":", lw=0.7, alpha=0.7)
    axes[3].axhline(3.5, color="red", ls=":", lw=0.7, alpha=0.7)
    axes[3].set_ylabel("Sub-scores")
    axes[3].set_ylim(0, 15)
    axes[3].legend(loc="upper left", fontsize=8)

    axes[4].plot(indicator_dates, mct, color="#660066", lw=1.0,
                 label="Combined MCT (final)")
    axes[4].axhline(2.0, color="orange", ls=":", lw=0.7, alpha=0.7,
                    label="Elevated (2.0)")
    axes[4].axhline(3.5, color="red", ls=":", lw=0.7, alpha=0.7,
                    label="Critical (3.5)")
    axes[4].set_ylabel("MCT score")
    axes[4].set_xlabel("Date")
    axes[4].set_ylim(0, 15)
    axes[4].legend(loc="upper left", fontsize=8)
    axes[4].xaxis.set_major_locator(mdates.YearLocator())
    axes[4].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    out_path = out_dir / "mct_v21_real_btc.png"
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nChart saved: {out_path}")

    # === Lead-time table ===
    print()
    print("=" * 90)
    print("Lead-time analysis (max score in 3 days before each crisis)")
    print("=" * 90)
    print(
        f"  {'Date':12s} {'Crisis':25s}"
        f" {'κ_FR':>8s} {'W_2':>7s} {'Mahal':>7s} {'MaxC':>7s} {'MCT':>7s}"
        f"  Verdict"
    )
    print(
        f"  {'-' * 12} {'-' * 25} {'-' * 8} {'-' * 7} {'-' * 7} {'-' * 7} {'-' * 7}"
        f"  {'-' * 11}"
    )

    ind_dates_arr = np.array(indicator_dates)
    n_caught = 0
    n_total = 0
    for date_str, label, _ in KNOWN_CRISES:
        crisis_dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
        if crisis_dt < dates[0] or crisis_dt > dates[-1]:
            continue
        window_start = crisis_dt - timedelta(days=3)
        mask = (ind_dates_arr >= window_start) & (ind_dates_arr < crisis_dt)
        if not mask.any():
            continue
        n_total += 1
        max_k = float(kappa[mask].max())
        max_w = float(w2[mask].max())
        max_m = float(mahal[mask].max())
        max_c = float(maxcomp[mask].max())
        max_total = float(mct[mask].max())

        if max_total > 3.5:
            verdict = "✓ CRITICAL"
            n_caught += 1
        elif max_total > 2.0:
            verdict = "✓ ELEVATED"
            n_caught += 1
        else:
            verdict = "  missed"

        print(
            f"  {date_str} {label:25s}"
            f" {max_k:+8.2f} {max_w:+7.2f} {max_m:+7.2f} {max_c:+7.2f} {max_total:+7.2f}"
            f"  {verdict}"
        )

    print()
    print(f"Detection rate: {n_caught}/{n_total} crises caught with ≥elevated signal.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
