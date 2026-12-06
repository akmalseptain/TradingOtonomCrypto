"""SQLite persistence repository for positions, idempotent orders, and trades."""

from __future__ import annotations

import json
from typing import Any

from src.core.clock import Clock, SystemClock
from src.core.models import OrderRecord, Position, PositionStatus, TradeRecord
from src.storage.database import Database


class ExecutionRepository:
    """Manages persistent positions, idempotent orders, trades, and paper cash state."""

    def __init__(self, db: Database, clock: Clock | None = None) -> None:
        self.db = db
        self.clock: Clock = clock if clock is not None else SystemClock()

    @staticmethod
    def _row_to_position(row: Any) -> Position:
        raw_ts = row["trailing_state"]
        try:
            trailing_state = json.loads(raw_ts) if raw_ts else {}
        except json.JSONDecodeError:
            trailing_state = {}
        return Position(
            id=int(row["id"]),
            signal_id=int(row["signal_id"]) if row["signal_id"] is not None else None,
            symbol=str(row["symbol"]),
            qty=float(row["qty"]),
            entry=float(row["entry"]),
            stop=float(row["stop"]),
            tp1=float(row["tp1"]),
            trailing_state=trailing_state if isinstance(trailing_state, dict) else {},
            status=PositionStatus(str(row["status"])),
            opened_ts=int(row["opened_ts"]),
            closed_ts=int(row["closed_ts"]) if row["closed_ts"] is not None else None,
            mode=str(row["mode"]),
            strategy_id=str(dict(row).get("strategy_id") or "three_phase"),
        )

    @staticmethod
    def _row_to_order(row: Any) -> OrderRecord:
        return OrderRecord(
            id=int(row["id"]),
            position_id=int(row["position_id"]) if row["position_id"] is not None else None,
            client_order_id=str(row["client_order_id"] or ""),
            exchange_order_id=(
                str(row["exchange_order_id"]) if row["exchange_order_id"] is not None else None
            ),
            side=str(row["side"]),
            order_type=str(row["type"]),
            price=float(row["price"]),
            qty=float(row["qty"]),
            status=str(row["status"]),
            fee=float(row["fee"]),
            ts=int(row["ts"]),
        )

    def create_position(
        self,
        *,
        signal_id: int | None,
        symbol: str,
        qty: float,
        entry: float,
        stop: float,
        tp1: float,
        trailing_state: dict[str, Any],
        opened_ts: int,
        mode: str,
        status: PositionStatus = PositionStatus.OPEN,
        strategy_id: str = "three_phase",
    ) -> Position:
        ts_json = json.dumps(trailing_state, ensure_ascii=True, sort_keys=True)
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO positions (
                    signal_id, symbol, qty, entry, stop, tp1,
                    trailing_state, status, opened_ts, closed_ts, mode, strategy_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?);
                """,
                (
                    signal_id,
                    symbol,
                    float(qty),
                    float(entry),
                    float(stop),
                    float(tp1),
                    ts_json,
                    status.value,
                    int(opened_ts),
                    mode,
                    strategy_id,
                ),
            )
            pos_id = int(cursor.lastrowid or 0)
        return Position(
            id=pos_id,
            signal_id=signal_id,
            symbol=symbol,
            qty=float(qty),
            entry=float(entry),
            stop=float(stop),
            tp1=float(tp1),
            trailing_state=dict(trailing_state),
            status=status,
            opened_ts=int(opened_ts),
            closed_ts=None,
            mode=mode,
            strategy_id=strategy_id,
        )

    def get_position(self, position_id: int) -> Position | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM positions WHERE id = ?;", (position_id,)).fetchone()
        return self._row_to_position(row) if row is not None else None

    def get_open_positions(self, *, mode: str | None = None) -> list[Position]:
        with self.db.connection() as conn:
            if mode is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM positions
                    WHERE status IN ('open', 'partial_tp1') AND mode = ?
                    ORDER BY opened_ts ASC, id ASC;
                    """,
                    (mode,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM positions
                    WHERE status IN ('open', 'partial_tp1')
                    ORDER BY opened_ts ASC, id ASC;
                    """
                ).fetchall()
        return [self._row_to_position(r) for r in rows]

    def update_position(self, position: Position) -> None:
        if position.id is None:
            raise ValueError("Position id diperlukan untuk update_position")
        ts_json = json.dumps(position.trailing_state, ensure_ascii=True, sort_keys=True)
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE positions
                SET qty = ?, entry = ?, stop = ?, tp1 = ?,
                    trailing_state = ?, status = ?, closed_ts = ?
                WHERE id = ?;
                """,
                (
                    float(position.qty),
                    float(position.entry),
                    float(position.stop),
                    float(position.tp1),
                    ts_json,
                    position.status.value,
                    int(position.closed_ts) if position.closed_ts is not None else None,
                    int(position.id),
                ),
            )

    def get_order_by_client_id(self, client_order_id: str) -> OrderRecord | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE client_order_id = ?;",
                (client_order_id,),
            ).fetchone()
        return self._row_to_order(row) if row is not None else None

    def record_order(self, order: OrderRecord) -> tuple[OrderRecord, bool]:
        """Insert order idempotently on client_order_id; returns (record, inserted_new)."""
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO orders (
                    position_id, client_order_id, exchange_order_id,
                    side, type, price, qty, status, fee, ts
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    order.position_id,
                    order.client_order_id,
                    order.exchange_order_id,
                    order.side,
                    order.order_type,
                    float(order.price),
                    float(order.qty),
                    order.status,
                    float(order.fee),
                    int(order.ts),
                ),
            )
            inserted = bool(cursor.rowcount and cursor.rowcount > 0)
            if inserted:
                oid = int(cursor.lastrowid or 0)
                return (
                    OrderRecord(
                        id=oid,
                        position_id=order.position_id,
                        client_order_id=order.client_order_id,
                        exchange_order_id=order.exchange_order_id,
                        side=order.side,
                        order_type=order.order_type,
                        price=float(order.price),
                        qty=float(order.qty),
                        status=order.status,
                        fee=float(order.fee),
                        ts=int(order.ts),
                    ),
                    True,
                )
            row = conn.execute(
                "SELECT * FROM orders WHERE client_order_id = ?;",
                (order.client_order_id,),
            ).fetchone()
        assert row is not None
        return self._row_to_order(row), False

    def update_order(
        self,
        order_id: int,
        *,
        position_id: int | None = None,
        exchange_order_id: str | None = None,
        status: str | None = None,
        price: float | None = None,
        qty: float | None = None,
        fee: float | None = None,
    ) -> None:
        sets: list[str] = []
        vals: list[Any] = []
        if position_id is not None:
            sets.append("position_id = ?")
            vals.append(int(position_id))
        if exchange_order_id is not None:
            sets.append("exchange_order_id = ?")
            vals.append(exchange_order_id)
        if status is not None:
            sets.append("status = ?")
            vals.append(status)
        if price is not None:
            sets.append("price = ?")
            vals.append(float(price))
        if qty is not None:
            sets.append("qty = ?")
            vals.append(float(qty))
        if fee is not None:
            sets.append("fee = ?")
            vals.append(float(fee))
        if not sets:
            return
        vals.append(int(order_id))
        with self.db.transaction() as conn:
            conn.execute(f"UPDATE orders SET {', '.join(sets)} WHERE id = ?;", vals)

    def list_orders(self, *, position_id: int | None = None, limit: int = 200) -> list[OrderRecord]:
        with self.db.connection() as conn:
            if position_id is not None:
                rows = conn.execute(
                    "SELECT * FROM orders WHERE position_id = ? ORDER BY id ASC LIMIT ?;",
                    (int(position_id), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM orders ORDER BY id DESC LIMIT ?;",
                    (limit,),
                ).fetchall()
        return [self._row_to_order(r) for r in rows]

    def record_trade(self, trade: TradeRecord) -> int:
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO trades (
                    position_id, entry, exit, qty, pnl_net, r_multiple,
                    fee_total, duration, mfe, mae, exit_reason
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    int(trade.position_id),
                    float(trade.entry),
                    float(trade.exit),
                    float(trade.qty),
                    float(trade.pnl_net),
                    float(trade.r_multiple),
                    float(trade.fee_total),
                    int(trade.duration),
                    float(trade.mfe),
                    float(trade.mae),
                    trade.exit_reason,
                ),
            )
            return int(cursor.lastrowid or 0)

    def list_trades(self, limit: int = 200) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT t.*, p.symbol, p.opened_ts, p.closed_ts, p.mode
                FROM trades t
                JOIN positions p ON p.id = t.position_id
                ORDER BY t.id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
