"""Persistent watchlist state and enter/exit event logging."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from src.core.clock import Clock, SystemClock
from src.storage.database import Database


@dataclass(frozen=True)
class WatchlistEntry:
    """Ranked watchlist item passing candidate, liquidity, and listing-age filters."""

    symbol: str
    score: float
    price: float
    change_24h_pct: float
    quote_vol_24h: float
    vol_1h: float
    vol_ratio: float
    vol_zscore: float
    spread_pct: float
    depth_1pct_usdt: float
    listing_age_days: float
    reason: str


class WatchlistManager:
    """Tracks current watchlist in bot_state and logs enter/exit transitions to SQLite."""

    def __init__(self, db: Database, clock: Clock | None = None) -> None:
        self.db = db
        self.clock: Clock = clock if clock is not None else SystemClock()

    def get_current_watchlist(self) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'current_watchlist';"
            ).fetchone()
        if row is None:
            return []
        try:
            data = json.loads(str(row["value"]))
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []

    def get_recent_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, ts, symbol, event, score, reason
                FROM watchlist_events
                ORDER BY ts DESC, id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def update(
        self,
        entries: Sequence[WatchlistEntry],
        ts: int | None = None,
    ) -> dict[str, list[str]]:
        event_ts = int(self.clock.now_ts()) if ts is None else int(ts)
        previous_items = self.get_current_watchlist()
        prev_symbols = [str(item["symbol"]) for item in previous_items if "symbol" in item]
        prev_set = set(prev_symbols)

        new_symbols = [entry.symbol for entry in entries]
        new_set = set(new_symbols)

        entered = [entry for entry in entries if entry.symbol not in prev_set]
        exited = [sym for sym in prev_symbols if sym not in new_set]
        retained = [sym for sym in new_symbols if sym in prev_set]

        serialized = json.dumps([asdict(e) for e in entries], ensure_ascii=True)
        event_rows: list[tuple[int, str, str, float, str]] = []
        for entry in entered:
            event_rows.append((event_ts, entry.symbol, "enter", float(entry.score), entry.reason))
        for sym in exited:
            event_rows.append(
                (event_ts, sym, "exit", 0.0, "Keluar dari top watchlist atau gagal filter")
            )

        with self.db.transaction() as conn:
            if event_rows:
                conn.executemany(
                    """
                    INSERT INTO watchlist_events (ts, symbol, event, score, reason)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    event_rows,
                )
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES ('current_watchlist', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value;
                """,
                (serialized,),
            )
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES ('last_scan_ts', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value;
                """,
                (str(event_ts),),
            )

        return {
            "entered": [e.symbol for e in entered],
            "exited": exited,
            "retained": retained,
        }
