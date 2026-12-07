"""SQLite persistence for periodic scanner market snapshots."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.core.models import TickerSnapshot
from src.storage.database import Database


class SnapshotCollector:
    """Batch-stores scanner ticker snapshots for later Mode 2 scanner-replay backtesting."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def save_snapshots(self, snapshots: Sequence[TickerSnapshot]) -> int:
        if not snapshots:
            return 0
        rows = [
            (
                int(s.ts),
                s.symbol,
                float(s.price),
                float(s.change_24h),
                float(s.vol_24h),
                float(s.vol_1h) if s.vol_1h is not None else None,
                float(s.spread) if s.spread is not None else None,
                float(s.depth_1pct) if s.depth_1pct is not None else None,
                1 if s.passed_filter else 0,
            )
            for s in snapshots
        ]
        with self.db.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO snapshots (
                    ts, symbol, price, change_24h, vol_24h,
                    vol_1h, spread, depth_1pct, passed_filter
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                rows,
            )
        return len(rows)

    def get_latest_snapshots(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    id, ts, symbol, price, change_24h,
                    vol_24h, vol_1h, spread, depth_1pct, passed_filter
                FROM snapshots
                ORDER BY ts DESC, id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_snapshots_range(
        self,
        start_ts: int,
        end_ts: int,
        symbol: str | None = None,
    ) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            if symbol is not None:
                rows = conn.execute(
                    """
                    SELECT
                        id, ts, symbol, price, change_24h,
                        vol_24h, vol_1h, spread, depth_1pct, passed_filter
                    FROM snapshots
                    WHERE ts >= ? AND ts <= ? AND symbol = ?
                    ORDER BY ts ASC, id ASC;
                    """,
                    (start_ts, end_ts, symbol),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT
                        id, ts, symbol, price, change_24h,
                        vol_24h, vol_1h, spread, depth_1pct, passed_filter
                    FROM snapshots
                    WHERE ts >= ? AND ts <= ?
                    ORDER BY ts ASC, id ASC;
                    """,
                    (start_ts, end_ts),
                ).fetchall()
        return [dict(r) for r in rows]

    def count_snapshots(self) -> int:
        with self.db.connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM snapshots;").fetchone()
        return int(row["cnt"]) if row is not None else 0
