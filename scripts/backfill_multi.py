"""
Backfill ETH/USDT, SOL/USDT, BNB/USDT 1-hour data from Binance.

Each symbol takes ~1-2 minutes. Total: ~3-6 minutes.
Idempotent — re-runs skip existing bars.

Usage:
    python scripts/backfill_multi.py

After this, run scripts/demo_cross_sectional.py for the alpha test.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from prism.data.exchanges import BinanceFetcher  # noqa: E402
from prism.data.storage import OHLCVStorage  # noqa: E402


SYMBOLS = ["ETH/USDT", "SOL/USDT", "BNB/USDT"]
TIMEFRAME = "1h"
EXCHANGE = "binance"
YEARS_BACK = 5


def human_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.1f}h"


def backfill_one(symbol: str, fetcher, storage, end: datetime) -> int:
    start = end - timedelta(days=365 * YEARS_BACK)
    existing_count = storage.count(symbol, EXCHANGE, TIMEFRAME)
    existing_range = storage.range(symbol, EXCHANGE, TIMEFRAME)

    print(f"\n{'=' * 60}")
    print(f"  {symbol}  {TIMEFRAME}")
    print(f"{'=' * 60}")
    if existing_count > 0 and existing_range:
        print(f"  existing: {existing_count:,} bars "
              f"({existing_range[0].date()} → {existing_range[1].date()})")
        if existing_range[1] > start:
            start = existing_range[1]

    if start >= end:
        print(f"  already up to date.")
        return existing_count

    print(f"  downloading from {start.date()}...")
    t0 = time.time()
    last_log_time = t0

    def progress(count, cursor_ms, end_ms):
        nonlocal last_log_time
        now = time.time()
        if now - last_log_time < 2.5:
            return
        last_log_time = now
        cursor_date = datetime.fromtimestamp(cursor_ms / 1000, timezone.utc)
        start_ms = int(start.timestamp() * 1000)
        total = end_ms - start_ms
        pct = max(0.0, min(100.0, (cursor_ms - start_ms) / total * 100)) if total > 0 else 100
        elapsed = now - t0
        eta = elapsed * (100 / pct - 1) if pct > 1 else 0
        print(f"    {count:7,} bars  |  {cursor_date.date()}  |"
              f"  {pct:5.1f}%  |  elapsed {human_time(elapsed)}"
              f"  |  ETA {human_time(eta)}")

    try:
        bars = fetcher.fetch_ohlcv_range(
            symbol, TIMEFRAME, start, end, progress_callback=progress
        )
    except KeyboardInterrupt:
        print(f"\n  interrupted.")
        return -1

    if bars:
        inserted = storage.insert_bars(bars, symbol, EXCHANGE, TIMEFRAME)
        elapsed = time.time() - t0
        print(f"  downloaded {len(bars):,} bars in {human_time(elapsed)} "
              f"(inserted {inserted:,})")

    final_count = storage.count(symbol, EXCHANGE, TIMEFRAME)
    final_range = storage.range(symbol, EXCHANGE, TIMEFRAME)
    if final_range:
        print(f"  total: {final_count:,} bars "
              f"({final_range[0].date()} → {final_range[1].date()})")
    return final_count


def main() -> int:
    db_path = Path(__file__).resolve().parent.parent / "data" / "prism.duckdb"
    print(f"Database: {db_path}")

    print("\nConnecting to Binance...")
    fetcher = BinanceFetcher()
    storage = OHLCVStorage(db_path)

    end = datetime.now(timezone.utc)

    t_all = time.time()
    for sym in SYMBOLS:
        backfill_one(sym, fetcher, storage, end)

    storage.close()
    print(f"\n{'=' * 60}")
    print(f"Multi-asset backfill complete in {human_time(time.time() - t_all)}")
    print(f"{'=' * 60}")
    print(f"\nNext: python scripts/demo_cross_sectional.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
