"""
Backfill BTC/USDT 1-hour historical data from Binance.

First run: ~1-2 minutes to download ~44,000 bars (5 years of hourly data).
Re-runs: idempotent — existing bars are skipped.

Usage:
    python scripts/backfill.py

After running, you'll have data/prism.duckdb on disk.
Then run scripts/demo_fisher_rao_real.py to see the indicator on real data.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Make src importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from prism.data.exchanges import BinanceFetcher  # noqa: E402
from prism.data.storage import OHLCVStorage  # noqa: E402


def human_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds/60:.1f}m"
    return f"{seconds/3600:.1f}h"


def main() -> int:
    db_path = Path(__file__).resolve().parent.parent / "data" / "prism.duckdb"

    symbol = "BTC/USDT"
    timeframe = "1h"
    exchange_name = "binance"
    years_back = 5

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=365 * years_back)

    print("=" * 60)
    print(f"PRISM Backfill — {symbol} {timeframe}")
    print("=" * 60)
    print(f"Database:  {db_path}")
    print(f"Range:     {start.date()} → {end.date()}  ({years_back} years)")
    print()

    print("Connecting to Binance...")
    fetcher = BinanceFetcher()

    storage = OHLCVStorage(db_path)

    # Check what we already have
    existing_count = storage.count(symbol, exchange_name, timeframe)
    existing_range = storage.range(symbol, exchange_name, timeframe)

    if existing_count > 0 and existing_range:
        print(f"Existing bars: {existing_count:,}")
        print(f"  from {existing_range[0].date()} to {existing_range[1].date()}")
        # Resume from latest
        if existing_range[1] > start:
            start = existing_range[1]
            print(f"  → resuming from {start.date()}")

    print()
    print(f"Downloading {symbol} {timeframe} from {start.date()}...")
    print("(progress shown below, ~1-2 minutes total)")
    print()

    t0 = time.time()
    last_log_time = t0

    def progress(count: int, cursor_ms: int, end_ms: int) -> None:
        nonlocal last_log_time
        now = time.time()
        if now - last_log_time < 2.0:  # throttle to every 2s
            return
        last_log_time = now

        cursor_date = datetime.fromtimestamp(cursor_ms / 1000, timezone.utc)
        start_ms = int(start.timestamp() * 1000)
        total_range = end_ms - start_ms
        if total_range > 0:
            pct = (cursor_ms - start_ms) / total_range * 100
            pct = max(0.0, min(100.0, pct))
        else:
            pct = 100.0
        elapsed = now - t0
        if pct > 1:
            eta = elapsed * (100 / pct - 1)
        else:
            eta = 0
        print(
            f"  {count:7,} bars  |  {cursor_date.date()}  |"
            f"  {pct:5.1f}%  |  elapsed {human_time(elapsed)}"
            f"  |  ETA {human_time(eta)}"
        )

    try:
        bars = fetcher.fetch_ohlcv_range(
            symbol, timeframe, start, end, progress_callback=progress
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user. Saving what we have so far...")
        return 1

    elapsed = time.time() - t0
    print(f"\nDownloaded {len(bars):,} bars in {human_time(elapsed)}")

    if not bars:
        print("No new bars. Already up to date.")
        storage.close()
        return 0

    print(f"Inserting into {db_path}...")
    inserted = storage.insert_bars(bars, symbol, exchange_name, timeframe)
    print(f"Inserted {inserted:,} new bars.")

    final_count = storage.count(symbol, exchange_name, timeframe)
    final_range = storage.range(symbol, exchange_name, timeframe)
    print()
    print(f"Total in DB: {final_count:,} bars")
    if final_range:
        print(f"Coverage:    {final_range[0].date()} → {final_range[1].date()}")

    storage.close()
    print("\nDone. Next: python scripts/demo_fisher_rao_real.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
