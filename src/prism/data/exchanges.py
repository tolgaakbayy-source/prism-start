"""
Binance OHLCV fetcher via ccxt.

Downloads historical bars in chunks of up to 1000 at a time, paginating
across the requested time range. ccxt's built-in rateLimit handling
ensures we don't get banned.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime, timezone

import ccxt


class BinanceFetcher:
    """Synchronous Binance OHLCV fetcher with auto-pagination."""

    def __init__(self, exchange_id: str = "binance") -> None:
        cls = getattr(ccxt, exchange_id)
        self.exchange = cls({"enableRateLimit": True})
        # Load markets so symbol validation works
        try:
            self.exchange.load_markets()
        except Exception as e:
            print(f"Warning: load_markets failed: {e}")

    def fetch_ohlcv_chunk(
        self,
        symbol: str,
        timeframe: str,
        since_ms: int | None = None,
        limit: int = 1000,
    ) -> list[list[float]]:
        """Single API call. Returns up to `limit` bars from `since_ms`."""
        return self.exchange.fetch_ohlcv(
            symbol, timeframe, since=since_ms, limit=limit
        )

    def fetch_ohlcv_range(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime | None = None,
        progress_callback: Callable[[int, int, int], None] | None = None,
        max_retries: int = 3,
    ) -> list[list[float]]:
        """
        Fetch all OHLCV bars in [start, end). Handles pagination + rate limits.

        Returns list of [timestamp_ms, open, high, low, close, volume] entries,
        sorted by timestamp.
        """
        if end is None:
            end = datetime.now(timezone.utc)

        # Convert timeframe to milliseconds (e.g. '1h' -> 3_600_000)
        tf_seconds = self.exchange.parse_timeframe(timeframe)
        tf_ms = tf_seconds * 1000

        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)

        all_bars: list[list[float]] = []
        cursor = start_ms

        while cursor < end_ms:
            retry_count = 0
            while retry_count < max_retries:
                try:
                    bars = self.fetch_ohlcv_chunk(
                        symbol, timeframe, since_ms=cursor, limit=1000
                    )
                    break
                except ccxt.RateLimitExceeded:
                    wait = 5 * (retry_count + 1)
                    print(f"\nRate limit hit, waiting {wait}s...")
                    time.sleep(wait)
                    retry_count += 1
                except ccxt.NetworkError as e:
                    wait = 10
                    print(f"\nNetwork error: {e}, waiting {wait}s...")
                    time.sleep(wait)
                    retry_count += 1
                except Exception as e:
                    print(f"\nUnexpected error: {e}")
                    raise
            else:
                print("\nMax retries reached, aborting.")
                break

            if not bars:
                # No more data
                break

            # Filter to the requested range and dedupe
            new_bars = [b for b in bars if start_ms <= b[0] < end_ms]
            all_bars.extend(new_bars)

            # Advance cursor past last bar
            last_ts = bars[-1][0]
            cursor = last_ts + tf_ms

            if progress_callback:
                progress_callback(len(all_bars), cursor, end_ms)

            # If we got less than the limit, we're probably at the end
            if len(bars) < 100:
                break

        # Deduplicate by timestamp (in case of overlaps)
        seen: set[int] = set()
        unique: list[list[float]] = []
        for bar in all_bars:
            if bar[0] not in seen:
                seen.add(bar[0])
                unique.append(bar)
        unique.sort(key=lambda b: b[0])
        return unique
