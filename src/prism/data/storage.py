"""
DuckDB-based OHLCV storage.

Why DuckDB:
    - Embedded (no server to run)
    - Column-oriented (fast for time-series queries)
    - SQL interface
    - Single file (easy to back up to a Parquet snapshot)
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np


class OHLCVStorage:
    """DuckDB-backed storage for OHLCV bars."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.db_path))
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ohlcv (
                timestamp BIGINT NOT NULL,
                symbol VARCHAR NOT NULL,
                exchange VARCHAR NOT NULL,
                timeframe VARCHAR NOT NULL,
                open DOUBLE NOT NULL,
                high DOUBLE NOT NULL,
                low DOUBLE NOT NULL,
                close DOUBLE NOT NULL,
                volume DOUBLE NOT NULL,
                PRIMARY KEY (exchange, symbol, timeframe, timestamp)
            )
            """
        )

    def insert_bars(
        self,
        bars: list[list[float]],
        symbol: str,
        exchange: str,
        timeframe: str,
    ) -> int:
        """
        Insert raw ccxt bars. Each bar is [ts_ms, open, high, low, close, volume].
        Duplicates (same exchange/symbol/timeframe/timestamp) are ignored.
        Returns number of rows actually inserted.
        """
        if not bars:
            return 0

        rows = [
            (
                int(bar[0]),
                symbol,
                exchange,
                timeframe,
                float(bar[1]),
                float(bar[2]),
                float(bar[3]),
                float(bar[4]),
                float(bar[5]),
            )
            for bar in bars
        ]

        before = self.count(symbol, exchange, timeframe)
        # DuckDB upsert: ON CONFLICT DO NOTHING
        self.conn.executemany(
            """
            INSERT INTO ohlcv (timestamp, symbol, exchange, timeframe,
                               open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT DO NOTHING
            """,
            rows,
        )
        after = self.count(symbol, exchange, timeframe)
        return after - before

    def fetch_closes(
        self,
        symbol: str,
        exchange: str,
        timeframe: str,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return (timestamps_ms, closes) for given filters, sorted by timestamp.
        Both arrays may be empty.
        """
        query = (
            "SELECT timestamp, close FROM ohlcv "
            "WHERE symbol=? AND exchange=? AND timeframe=?"
        )
        params: list[object] = [symbol, exchange, timeframe]
        if start is not None:
            query += " AND timestamp >= ?"
            params.append(int(start.timestamp() * 1000))
        if end is not None:
            query += " AND timestamp <= ?"
            params.append(int(end.timestamp() * 1000))
        query += " ORDER BY timestamp ASC"

        result = self.conn.execute(query, params).fetchall()
        if not result:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
        ts = np.array([r[0] for r in result], dtype=np.int64)
        closes = np.array([r[1] for r in result], dtype=np.float64)
        return ts, closes

    def fetch_full(
        self,
        symbol: str,
        exchange: str,
        timeframe: str,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> dict[str, np.ndarray]:
        """Return full OHLCV columns as numpy arrays."""
        query = (
            "SELECT timestamp, open, high, low, close, volume FROM ohlcv "
            "WHERE symbol=? AND exchange=? AND timeframe=?"
        )
        params: list[object] = [symbol, exchange, timeframe]
        if start is not None:
            query += " AND timestamp >= ?"
            params.append(int(start.timestamp() * 1000))
        if end is not None:
            query += " AND timestamp <= ?"
            params.append(int(end.timestamp() * 1000))
        query += " ORDER BY timestamp ASC"

        result = self.conn.execute(query, params).fetchall()
        if not result:
            empty = np.array([], dtype=np.float64)
            return {
                "timestamp": np.array([], dtype=np.int64),
                "open": empty, "high": empty, "low": empty,
                "close": empty, "volume": empty,
            }
        arr = np.array(result, dtype=np.float64)
        return {
            "timestamp": arr[:, 0].astype(np.int64),
            "open": arr[:, 1],
            "high": arr[:, 2],
            "low": arr[:, 3],
            "close": arr[:, 4],
            "volume": arr[:, 5],
        }

    def count(self, symbol: str, exchange: str, timeframe: str) -> int:
        result = self.conn.execute(
            "SELECT COUNT(*) FROM ohlcv WHERE symbol=? AND exchange=? AND timeframe=?",
            [symbol, exchange, timeframe],
        ).fetchone()
        return int(result[0]) if result else 0

    def range(
        self, symbol: str, exchange: str, timeframe: str
    ) -> tuple[datetime, datetime] | None:
        """Return (earliest, latest) timestamps as datetime, or None if empty."""
        result = self.conn.execute(
            "SELECT MIN(timestamp), MAX(timestamp) FROM ohlcv "
            "WHERE symbol=? AND exchange=? AND timeframe=?",
            [symbol, exchange, timeframe],
        ).fetchone()
        if not result or result[0] is None:
            return None
        return (
            datetime.fromtimestamp(result[0] / 1000, timezone.utc),
            datetime.fromtimestamp(result[1] / 1000, timezone.utc),
        )

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "OHLCVStorage":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
