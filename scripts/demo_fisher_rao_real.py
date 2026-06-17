"""
Run Fisher-Rao curvature on REAL BTC/USDT historical data.

Marks known crisis dates so you can visually check:
    "Did κ_FR spike BEFORE the crisis hit?"

Prerequisite:
    python scripts/backfill.py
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


# Known crisis dates to mark on chart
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
        print("Run first:  python scripts/backfill.py")
        return 1

    storage = OHLCVStorage(db_path)

    print("Loading BTC/USDT 1h data from DuckDB...")
    ts_ms, closes = storage.fetch_closes("BTC/USDT", "binance", "1h")
    storage.close()

    if len(closes) < 1000:
        print(f"Only {len(closes)} bars found — need at least 1000.")
        print("Make sure backfill.py completed successfully.")
        return 1

    print(f"Loaded {len(closes):,} bars")
    print(
        f"Range: {datetime.fromtimestamp(ts_ms[0]/1000, timezone.utc).date()}"
        f" → {datetime.fromtimestamp(ts_ms[-1]/1000, timezone.utc).date()}"
    )

    # Log returns
    returns = np.diff(np.log(closes))
    # Convert ms timestamps to matplotlib datetime
    dates = np.array(
        [datetime.fromtimestamp(t / 1000, timezone.utc) for t in ts_ms]
    )

    # Run Fisher-Rao every 12 hours (step=12 in 1h bars)
    print()
    print("Running Fisher-Rao curvature (this takes 1-3 minutes)...")
    indicator = FisherRaoCurvature(
        FisherRaoConfig(window=500, lookback_for_median=200)
    )

    step = 12
    kappa_values: list[float] = []
    kappa_dates: list[datetime] = []

    t0 = time.time()
    n_total = (len(returns) - 500) // step
    log_every = max(1, n_total // 20)

    for i, end in enumerate(range(500, len(returns) + 1, step)):
        out = indicator.compute(returns[end - 500 : end])
        kappa_values.append(out.kappa_fr)
        kappa_dates.append(dates[1 + end])
        if (i + 1) % log_every == 0:
            elapsed = time.time() - t0
            pct = (i + 1) / n_total * 100
            print(
                f"  {i + 1:5d}/{n_total} ({pct:4.0f}%)  "
                f"elapsed {elapsed:5.0f}s"
            )

    kappa = np.array(kappa_values)
    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s. Computed {len(kappa)} curvature points.")
    print(
        f"κ_FR stats:  min={kappa.min():+.2f}  max={kappa.max():+.2f}  "
        f"mean={kappa.mean():+.2f}"
    )

    # === Plot ===
    fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True)

    # Price panel (log scale for full-range visibility)
    axes[0].plot(dates[1:], closes[1:], color="black", lw=0.6)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("BTC/USDT  (log scale)")
    axes[0].set_title(
        "PRISM Fisher-Rao Curvature on REAL Binance BTC/USDT 1h data\n"
        "Vertical lines = known crisis dates"
    )

    # Mark known crises on both panels
    y_top = axes[0].get_ylim()[1]
    for date_str, label, color in KNOWN_CRISES:
        crisis_dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
        if crisis_dt < dates[0] or crisis_dt > dates[-1]:
            continue
        axes[0].axvline(crisis_dt, color=color, ls="--", lw=1.0, alpha=0.6)
        axes[0].text(
            crisis_dt, y_top * 0.75, label,
            rotation=90, va="top", fontsize=8,
            color=color, alpha=0.9,
        )

    axes[0].grid(alpha=0.3)

    # κ_FR panel
    axes[1].plot(kappa_dates, kappa, color="#cc0033", lw=0.8)
    axes[1].axhline(0, color="black", lw=0.4, alpha=0.4)
    axes[1].axhline(2.0, color="orange", ls=":", lw=0.8, alpha=0.7,
                    label="Elevated (2.0)")
    axes[1].axhline(3.5, color="red", ls=":", lw=0.8, alpha=0.7,
                    label="Critical (3.5)")
    axes[1].set_ylabel("κ_FR  (Fisher-Rao curvature)")
    axes[1].set_xlabel("Date")

    for date_str, _, color in KNOWN_CRISES:
        crisis_dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
        if crisis_dt < dates[0] or crisis_dt > dates[-1]:
            continue
        axes[1].axvline(crisis_dt, color=color, ls="--", lw=1.0, alpha=0.6)

    axes[1].legend(loc="upper left", fontsize=9)
    axes[1].grid(alpha=0.3)
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    out_path = out_dir / "fisher_rao_real_btc.png"
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nChart saved: {out_path}")

    # === Lead-time analysis: did κ_FR spike before each crisis? ===
    print()
    print("=" * 60)
    print("Lead-time analysis (max κ_FR in 3 days before each crisis)")
    print("=" * 60)
    kappa_dates_arr = np.array(kappa_dates)
    for date_str, label, _ in KNOWN_CRISES:
        crisis_dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
        if crisis_dt < dates[0] or crisis_dt > dates[-1]:
            continue
        window_start = crisis_dt - timedelta(days=3)
        mask = (kappa_dates_arr >= window_start) & (kappa_dates_arr < crisis_dt)
        if mask.any():
            max_pre = float(kappa[mask].max())
            verdict = "✓ LEAD" if max_pre > 2.0 else "  weak"
            print(f"  {date_str}  {label:25s}  max κ_FR = {max_pre:+5.2f}  {verdict}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
