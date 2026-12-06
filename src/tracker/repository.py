"""SQLite repository for signals, outcomes, active checks, and SL cooldowns."""

from __future__ import annotations

import json
from typing import Any

from src.core.clock import Clock, SystemClock
from src.core.models import FirstTouch, Signal, SignalStatus, resolve_signal_strategy_id
from src.storage.database import Database


def _safe_parse_reason_json(raw: Any) -> dict[str, Any]:
    """Safely parse reason_json into a dict without crashing on malformed/non-dict JSON."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


class SignalRepository:
    """Persists signals and horizon outcomes idempotently in SQLite WAL."""

    def __init__(self, db: Database, clock: Clock | None = None) -> None:
        self.db = db
        self.clock: Clock = clock if clock is not None else SystemClock()

    def save_signal(self, signal: Signal) -> tuple[int, bool]:
        """Insert signal idempotently by fingerprint; returns (signal_id, inserted_new)."""
        reason_str = json.dumps(signal.reason or {}, ensure_ascii=True, sort_keys=True)
        strat_id = resolve_signal_strategy_id(signal)
        frozen_hash = str(signal.frozen_config_hash or "")
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO signals
                    (fingerprint, ts, symbol, ref_close, entry, stop, tp1,
                     trailing_pct, rr, size, reason_json, status, mode,
                     strategy_id, frozen_config_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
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
                    strat_id,
                    frozen_hash,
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
        item["reason"] = _safe_parse_reason_json(item.get("reason_json"))
        return item

    def list_strategy_ids(self) -> list[str]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT DISTINCT strategy_id FROM signals ORDER BY strategy_id ASC;"
            ).fetchall()
        return [str(r["strategy_id"]) for r in rows if r["strategy_id"]]

    def list_signals(
        self,
        *,
        status: SignalStatus | None = None,
        symbol: str | None = None,
        strategy_id: str | None = None,
        since_ts: int | None = None,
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
        if strategy_id is not None:
            clauses.append("strategy_id = ?")
            params.append(strategy_id)
        if since_ts is not None:
            clauses.append("ts > ?")
            params.append(int(since_ts))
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
            item["reason"] = _safe_parse_reason_json(item.get("reason_json"))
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
        strategy_id: str | None = None,
    ) -> bool:
        now = int(self.clock.now_ts())
        cutoff = now - active_window_sec
        with self.db.connection() as conn:
            if strategy_id is not None:
                pos_row = conn.execute(
                    """
                    SELECT 1 FROM positions
                    WHERE symbol = ? AND strategy_id = ? AND status IN ('open', 'partial_tp1')
                    LIMIT 1;
                    """,
                    (symbol, strategy_id),
                ).fetchone()
            else:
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

            if strategy_id is not None:
                sig_row = conn.execute(
                    """
                    SELECT 1 FROM signals s
                    WHERE s.symbol = ?
                      AND s.strategy_id = ?
                      AND s.status IN ('new', 'pending')
                      AND s.ts >= ?
                      AND NOT EXISTS (
                          SELECT 1 FROM signal_outcomes o
                          WHERE o.signal_id = s.id AND o.horizon = '48h'
                      )
                    LIMIT 1;
                    """,
                    (symbol, strategy_id, cutoff),
                ).fetchone()
            else:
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

    def is_in_sl_cooldown(
        self,
        symbol: str,
        cooldown_hours: float,
        *,
        strategy_id: str | None = None,
    ) -> bool:
        if cooldown_hours <= 0:
            return False
        cutoff = int(self.clock.now_ts() - cooldown_hours * 3600.0)
        with self.db.connection() as conn:
            if strategy_id is not None:
                sig_sl = conn.execute(
                    """
                    SELECT 1 FROM signal_outcomes o
                    JOIN signals s ON s.id = o.signal_id
                    WHERE s.symbol = ?
                      AND s.strategy_id = ?
                      AND o.first_touch = 'sl'
                      AND o.resolved_ts >= ?
                    LIMIT 1;
                    """,
                    (symbol, strategy_id, cutoff),
                ).fetchone()
            else:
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

            if strategy_id is not None:
                trade_sl = conn.execute(
                    """
                    SELECT 1 FROM trades t
                    JOIN positions p ON p.id = t.position_id
                    WHERE p.symbol = ?
                      AND p.strategy_id = ?
                      AND (LOWER(t.exit_reason) LIKE 'sl%' OR LOWER(t.exit_reason) = 'stop_loss')
                      AND p.closed_ts >= ?
                    LIMIT 1;
                    """,
                    (symbol, strategy_id, cutoff),
                ).fetchone()
            else:
                trade_sl = conn.execute(
                    """
                    SELECT 1 FROM trades t
                    JOIN positions p ON p.id = t.position_id
                    WHERE p.symbol = ?
                      AND (LOWER(t.exit_reason) LIKE 'sl%' OR LOWER(t.exit_reason) = 'stop_loss')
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

    def list_all_outcomes(
        self,
        *,
        strategy_id: str | None = None,
        since_ts: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if strategy_id is not None:
            clauses.append("s.strategy_id = ?")
            params.append(strategy_id)
        if since_ts is not None:
            clauses.append("s.ts > ?")
            params.append(int(since_ts))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.db.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT o.*, s.symbol, s.ts AS signal_ts, s.entry, s.stop, s.tp1, s.rr,
                       s.mode, s.strategy_id, s.frozen_config_hash, s.reason_json
                FROM signal_outcomes o
                JOIN signals s ON s.id = o.signal_id
                {where_sql}
                ORDER BY s.ts ASC, o.id ASC;
                """,
                params,
            ).fetchall()
        return [dict(r) for r in rows]
