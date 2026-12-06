"""SQLite repository for signals, outcomes, active checks, and SL cooldowns."""

from __future__ import annotations

import json
from typing import Any

from src.core.clock import Clock, SystemClock
from src.core.models import FirstTouch, Signal, SignalStatus
from src.storage.database import Database


class SignalRepository:
    """Persists signals and horizon outcomes idempotently in SQLite WAL."""

    def __init__(self, db: Database, clock: Clock | None = None) -> None:
        self.db = db
        self.clock: Clock = clock if clock is not None else SystemClock()

    def save_signal(self, signal: Signal) -> tuple[int, bool]:
        """Insert signal idempotently by fingerprint; returns (signal_id, inserted_new)."""
        reason_str = json.dumps(signal.reason or {}, ensure_ascii=True, sort_keys=True)
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO signals
                    (fingerprint, ts, symbol, ref_close, entry, stop, tp1,
                     trailing_pct, rr, size, reason_json, status, mode)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    signal.fingerprint,
                    int(signal.ts),
                    signal.symbol,
                    float(signal.ref_close),
                    float(signal.entry),
                    float(signal.stop),
                    float(signal.tp1),
                    float(signal.trailing_pct),
                    float(signal.rr),
                    float(signal.suggested_size),
                    reason_str,
                    signal.status.value,
                    signal.mode.value,
                ),
            )
            if cursor.rowcount and cursor.rowcount > 0:
                return int(cursor.lastrowid or 0), True
            row = conn.execute(
                "SELECT id FROM signals WHERE fingerprint = ?;",
                (signal.fingerprint,),
            ).fetchone()
            return (int(row["id"]) if row is not None else 0), False

    def get_signal(self, signal_id: int) -> dict[str, Any] | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM signals WHERE id = ?;", (signal_id,)).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["reason"] = json.loads(item["reason_json"])
        return item

    def list_signals(
        self,
        *,
        status: SignalStatus | None = None,
        symbol: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        if symbol is not None:
            clauses.append("symbol = ?")
            params.append(symbol)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.db.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM signals {where_sql} ORDER BY ts DESC, id DESC LIMIT ?;",
                params,
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["reason"] = json.loads(item["reason_json"])
            result.append(item)
        return result

    def update_status(self, signal_id: int, status: SignalStatus) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE signals SET status = ? WHERE id = ?;",
                (status.value, signal_id),
            )

    def has_active_signal_or_position(
        self,
        symbol: str,
        *,
        active_window_sec: int = 48 * 3600,
    ) -> bool:
        now = int(self.clock.now_ts())
        cutoff = now - active_window_sec
        with self.db.connection() as conn:
            pos_row = conn.execute(
                """
                SELECT 1 FROM positions
                WHERE symbol = ? AND status IN ('open', 'partial_tp1')
                LIMIT 1;
                """,
                (symbol,),
            ).fetchone()
            if pos_row is not None:
                return True

            sig_row = conn.execute(
                """
                SELECT 1 FROM signals s
                WHERE s.symbol = ?
                  AND s.status IN ('new', 'pending')
                  AND s.ts >= ?
                  AND NOT EXISTS (
                      SELECT 1 FROM signal_outcomes o
                      WHERE o.signal_id = s.id AND o.horizon = '48h'
                  )
                LIMIT 1;
                """,
                (symbol, cutoff),
            ).fetchone()
            return sig_row is not None

    def is_in_sl_cooldown(self, symbol: str, cooldown_hours: float) -> bool:
        if cooldown_hours <= 0:
            return False
        cutoff = int(self.clock.now_ts() - cooldown_hours * 3600.0)
        with self.db.connection() as conn:
            sig_sl = conn.execute(
                """
                SELECT 1 FROM signal_outcomes o
                JOIN signals s ON s.id = o.signal_id
                WHERE s.symbol = ?
                  AND o.first_touch = 'sl'
                  AND o.resolved_ts >= ?
                LIMIT 1;
                """,
                (symbol, cutoff),
            ).fetchone()
            if sig_sl is not None:
                return True

            trade_sl = conn.execute(
                """
                SELECT 1 FROM trades t
                JOIN positions p ON p.id = t.position_id
                WHERE p.symbol = ?
                  AND LOWER(t.exit_reason) LIKE 'sl%'
                  AND p.closed_ts >= ?
                LIMIT 1;
                """,
                (symbol, cutoff),
            ).fetchone()
            return trade_sl is not None

    def save_outcome(
        self,
        *,
        signal_id: int,
        horizon: str,
        price: float | None,
        return_pct: float | None,
        mfe_pct: float | None,
        mae_pct: float | None,
        first_touch: FirstTouch,
        resolved_ts: int,
    ) -> bool:
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO signal_outcomes (
                    signal_id, horizon, price, return_pct,
                    mfe_pct, mae_pct, first_touch, resolved_ts
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    signal_id,
                    horizon,
                    price,
                    return_pct,
                    mfe_pct,
                    mae_pct,
                    first_touch.value,
                    resolved_ts,
                ),
            )
            return bool(cursor.rowcount and cursor.rowcount > 0)

    def get_outcomes_for_signal(self, signal_id: int) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM signal_outcomes WHERE signal_id = ? ORDER BY id ASC;",
                (signal_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_all_outcomes(self) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT o.*, s.symbol, s.ts AS signal_ts, s.entry, s.stop, s.tp1, s.rr, s.mode
                FROM signal_outcomes o
                JOIN signals s ON s.id = o.signal_id
                ORDER BY s.ts ASC, o.id ASC;
                """
            ).fetchall()
        return [dict(r) for r in rows]
