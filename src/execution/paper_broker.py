"""Virtual paper execution broker with real-time pricing, fees, slippage, and SQLite state."""

from __future__ import annotations

import logging
import math
from typing import Any

from src.core.clock import Clock, SystemClock
from src.core.config import BotConfig
from src.core.errors import RiskViolationError
from src.core.models import OrderRecord, Position, PositionStatus, TradeRecord
from src.exchange.client import ExchangeClient
from src.execution.broker import (
    Broker,
    ExitFillResult,
    ReconciliationReport,
    make_client_order_id,
)
from src.execution.repository import ExecutionRepository
from src.storage.database import Database
from src.storage.repository import BaseRepository


class PaperBroker(Broker):
    """Simulated spot broker tracking virtual cash, fills, fees, slippage, and trades."""

    def __init__(
        self,
        config: BotConfig,
        exchange: ExchangeClient,
        db: Database,
        *,
        clock: Clock | None = None,
        logger: logging.Logger | None = None,
        mode_label: str = "paper",
    ) -> None:
        self.config = config
        self.exchange = exchange
        self.db = db
        self.clock: Clock = clock if clock is not None else SystemClock()
        self._logger = logger or logging.getLogger("trading_bot.paper")
        self._mode_label = mode_label
        self.base_repo = BaseRepository(db, clock=self.clock)
        self.exec_repo = ExecutionRepository(db, clock=self.clock)
        self._ensure_wallet_initialized()

    @property
    def mode_name(self) -> str:
        return self._mode_label

    @property
    def is_live(self) -> bool:
        return False

    def _ensure_wallet_initialized(self) -> None:
        if self.base_repo.get_state("paper_cash") is None:
            self.base_repo.set_state("paper_cash", f"{self.config.starting_equity:.8f}")
        if self.base_repo.get_state("equity") is None:
            self.base_repo.set_state("equity", f"{self.config.starting_equity:.8f}")
        if self.base_repo.get_state("peak_equity") is None:
            self.base_repo.set_state("peak_equity", f"{self.config.starting_equity:.8f}")

    def get_free_cash(self) -> float:
        raw = self.base_repo.get_state("paper_cash")
        if raw is None:
            return float(self.config.starting_equity)
        return float(raw)

    def _set_free_cash(self, value: float) -> None:
        self.base_repo.set_state("paper_cash", f"{value:.8f}")

    def get_equity(self, mark_prices: dict[str, float] | None = None) -> float:
        cash = self.get_free_cash()
        open_positions = self.exec_repo.get_open_positions(mode=self.mode_name)
        pos_val = 0.0
        for pos in open_positions:
            price = pos.entry
            if mark_prices and pos.symbol in mark_prices and mark_prices[pos.symbol] > 0:
                price = float(mark_prices[pos.symbol])
            pos_val += pos.qty * price
        return cash + pos_val

    def _resolve_market_ref_price(self, symbol: str, fallback: float) -> float:
        try:
            ticker = self.exchange.fetch_ticker(symbol)
        except Exception:
            ticker = {}
        for key in ("ask", "last", "close", "bid"):
            val = ticker.get(key)
            if val is not None:
                try:
                    num = float(val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(num) and num > 0:
                    return num
        return float(fallback)

    def open_long(
        self,
        symbol: str,
        signal_id: int | None,
        qty: float,
        limit_price: float,
        stop_price: float,
        tp1_price: float,
        *,
        ts: int | None = None,
        idempotency_token: str | int | None = None,
    ) -> Position:
        event_ts = int(self.clock.now_ts()) if ts is None else int(ts)
        token = idempotency_token if idempotency_token is not None else (signal_id or event_ts)
        client_oid = make_client_order_id("ppr", symbol, "buy", token)

        existing_order = self.exec_repo.get_order_by_client_id(client_oid)
        if existing_order is not None and existing_order.position_id is not None:
            existing_pos = self.exec_repo.get_position(existing_order.position_id)
            if existing_pos is not None:
                return existing_pos

        ref_price = self._resolve_market_ref_price(symbol, limit_price)
        slip_rate = self.config.costs.slippage_pct / 100.0
        fee_rate = self.config.costs.fee_pct / 100.0

        raw_fill = ref_price * (1.0 + slip_rate)
        rounded_fill = self.exchange.round_price(symbol, raw_fill)
        fill_price = rounded_fill if rounded_fill > 0 else raw_fill

        if limit_price > 0 and fill_price > limit_price:
            slip_pct = ((fill_price - limit_price) / limit_price) * 100.0
            if slip_pct > self.config.risk.max_slippage_pct + 1e-9:
                raise RiskViolationError(
                    f"Slippage entry paper {symbol} sebesar {slip_pct:.2f}% "
                    f"melebihi batas {self.config.risk.max_slippage_pct:.2f}%."
                )

        if stop_price <= 0 or stop_price >= fill_price:
            raise RiskViolationError(
                f"Stop loss {stop_price:.6g} tidak valid terhadap harga fill {fill_price:.6g}."
            )

        free_cash = self.get_free_cash()
        max_affordable_qty = free_cash / (fill_price * (1.0 + fee_rate)) if free_cash > 0 else 0.0
        final_qty = self.exchange.round_amount(symbol, min(qty, max_affordable_qty))
        if final_qty <= 0 or not self.exchange.check_min_notional(symbol, fill_price, final_qty):
            raise RiskViolationError(
                f"Order paper {symbol} tidak memenuhi min_notional/min_qty atau kas kurang."
            )

        notional = final_qty * fill_price
        entry_fee = notional * fee_rate
        if notional + entry_fee > free_cash + 1e-8:
            raise RiskViolationError(
                f"Kas paper ({free_cash:.2f}) tidak cukup untuk notional+fee "
                f"({notional + entry_fee:.2f})."
            )

        self._set_free_cash(free_cash - notional - entry_fee)
        slip_cost = final_qty * max(0.0, fill_price - ref_price)

        rounded_tp1 = self.exchange.round_price(symbol, tp1_price) or tp1_price
        rounded_stop = self.exchange.round_price(symbol, stop_price, round_down=True) or stop_price

        trailing_state: dict[str, Any] = {
            "initial_qty": float(final_qty),
            "initial_stop": float(rounded_stop),
            "entry_fee": float(entry_fee),
            "entry_slippage_cost": float(slip_cost),
            "realized_proceeds": 0.0,
            "total_exit_fees": 0.0,
            "exit_slippage_cost": 0.0,
            "weighted_exit_num": 0.0,
            "highest_high": float(fill_price),
            "mfe_pct": 0.0,
            "mae_pct": 0.0,
            "tp1_hit": False,
            "last_eval_close_ms": int(event_ts) * 1000,
        }

        pos = self.exec_repo.create_position(
            signal_id=signal_id,
            symbol=symbol,
            qty=final_qty,
            entry=fill_price,
            stop=rounded_stop,
            tp1=rounded_tp1,
            trailing_state=trailing_state,
            opened_ts=event_ts,
            mode=self.mode_name,
            status=PositionStatus.OPEN,
        )
        self.exec_repo.record_order(
            OrderRecord(
                id=None,
                position_id=pos.id,
                client_order_id=client_oid,
                exchange_order_id=f"paper_{client_oid}",
                side="buy",
                order_type="limit",
                price=fill_price,
                qty=final_qty,
                status="filled",
                fee=entry_fee,
                ts=event_ts,
            )
        )
        return pos

    def _finalize_closed_position(
        self,
        position: Position,
        exit_reason: str,
        closed_ts: int,
    ) -> TradeRecord:
        st = position.trailing_state
        initial_qty = float(st.get("initial_qty", position.qty) or 1e-12)
        total_proceeds = float(st.get("realized_proceeds", 0.0))
        entry_fee = float(st.get("entry_fee", 0.0))
        exit_fees = float(st.get("total_exit_fees", 0.0))
        weighted_exit_num = float(st.get("weighted_exit_num", 0.0))
        initial_stop = float(st.get("initial_stop", position.stop))

        avg_exit = weighted_exit_num / initial_qty if initial_qty > 0 else position.entry
        notional_entry = initial_qty * position.entry
        fee_total = entry_fee + exit_fees
        pnl_net = (total_proceeds - notional_entry) - fee_total
        initial_risk = max(1e-12, (position.entry - initial_stop) * initial_qty)
        r_mult = pnl_net / initial_risk

        assert position.id is not None
        trade = TradeRecord(
            id=None,
            position_id=position.id,
            entry=round(position.entry, 8),
            exit=round(avg_exit, 8),
            qty=round(initial_qty, 8),
            pnl_net=round(pnl_net, 4),
            r_multiple=round(r_mult, 4),
            fee_total=round(fee_total, 4),
            duration=max(0, int(closed_ts) - int(position.opened_ts)),
            mfe=round(float(st.get("mfe_pct", 0.0)), 4),
            mae=round(float(st.get("mae_pct", 0.0)), 4),
            exit_reason=exit_reason,
        )
        trade_id = self.exec_repo.record_trade(trade)
        return TradeRecord(
            id=trade_id,
            position_id=trade.position_id,
            entry=trade.entry,
            exit=trade.exit,
            qty=trade.qty,
            pnl_net=trade.pnl_net,
            r_multiple=trade.r_multiple,
            fee_total=trade.fee_total,
            duration=trade.duration,
            mfe=trade.mfe,
            mae=trade.mae,
            exit_reason=trade.exit_reason,
        )

    def close_partial(
        self,
        position: Position,
        qty: float,
        limit_price: float,
        reason: str,
        new_stop: float,
        *,
        ts: int | None = None,
        step_tag: str = "tp1",
    ) -> ExitFillResult:
        event_ts = int(self.clock.now_ts()) if ts is None else int(ts)
        slip_rate = self.config.costs.slippage_pct / 100.0
        fee_rate = self.config.costs.fee_pct / 100.0

        sell_qty = self.exchange.round_amount(position.symbol, min(position.qty, qty))
        rem_after = self.exchange.round_amount(position.symbol, max(0.0, position.qty - sell_qty))
        # Close full quantity if remaining portion cannot meet min_qty/min_notional.
        if sell_qty <= 0 or (
            rem_after > 0
            and not self.exchange.check_min_notional(position.symbol, limit_price, rem_after)
        ):
            sell_qty = position.qty

        raw_fill = limit_price * (1.0 - slip_rate)
        rounded_fill = self.exchange.round_price(position.symbol, raw_fill, round_down=True)
        fill_price = rounded_fill if rounded_fill > 0 else raw_fill

        proceeds = sell_qty * fill_price
        fee = proceeds * fee_rate
        self._set_free_cash(self.get_free_cash() + proceeds - fee)

        st = position.trailing_state
        st["realized_proceeds"] = float(st.get("realized_proceeds", 0.0)) + proceeds
        st["total_exit_fees"] = float(st.get("total_exit_fees", 0.0)) + fee
        st["exit_slippage_cost"] = float(st.get("exit_slippage_cost", 0.0)) + sell_qty * max(
            0.0, limit_price - fill_price
        )
        st["weighted_exit_num"] = float(st.get("weighted_exit_num", 0.0)) + sell_qty * fill_price
        st["tp1_hit"] = True
        st["highest_high"] = max(float(st.get("highest_high", position.entry)), limit_price)

        position.qty = max(0.0, position.qty - sell_qty)
        rounded_stop = (
            self.exchange.round_price(position.symbol, new_stop, round_down=True) or new_stop
        )
        position.stop = max(position.stop, rounded_stop)

        assert position.id is not None
        client_oid = make_client_order_id(
            "ppr", position.symbol, step_tag, f"{position.id}_{event_ts}"
        )
        order, _ = self.exec_repo.record_order(
            OrderRecord(
                id=None,
                position_id=position.id,
                client_order_id=client_oid,
                exchange_order_id=f"paper_{client_oid}",
                side="sell",
                order_type="limit",
                price=fill_price,
                qty=sell_qty,
                status="filled",
                fee=fee,
                ts=event_ts,
            )
        )

        trade: TradeRecord | None = None
        if position.qty <= 1e-12:
            position.qty = 0.0
            position.status = PositionStatus.CLOSED
            position.closed_ts = event_ts
            self.exec_repo.update_position(position)
            trade = self._finalize_closed_position(position, reason, event_ts)
            pnl_net = trade.pnl_net
        else:
            position.status = PositionStatus.PARTIAL_TP1
            self.exec_repo.update_position(position)
            pnl_net = proceeds - (sell_qty * position.entry) - fee

        return ExitFillResult(
            order=order,
            trade=trade,
            filled_qty=sell_qty,
            fill_price=fill_price,
            fee=fee,
            proceeds=proceeds,
            pnl_net=pnl_net,
        )

    def close_full(
        self,
        position: Position,
        ref_price: float,
        reason: str,
        *,
        ts: int | None = None,
    ) -> ExitFillResult:
        event_ts = int(self.clock.now_ts()) if ts is None else int(ts)
        slip_rate = self.config.costs.slippage_pct / 100.0
        fee_rate = self.config.costs.fee_pct / 100.0

        sell_qty = max(0.0, position.qty)
        raw_fill = ref_price * (1.0 - slip_rate)
        rounded_fill = self.exchange.round_price(position.symbol, raw_fill, round_down=True)
        fill_price = rounded_fill if rounded_fill > 0 else raw_fill

        proceeds = sell_qty * fill_price
        fee = proceeds * fee_rate
        self._set_free_cash(self.get_free_cash() + proceeds - fee)

        st = position.trailing_state
        st["realized_proceeds"] = float(st.get("realized_proceeds", 0.0)) + proceeds
        st["total_exit_fees"] = float(st.get("total_exit_fees", 0.0)) + fee
        st["exit_slippage_cost"] = float(st.get("exit_slippage_cost", 0.0)) + sell_qty * max(
            0.0, ref_price - fill_price
        )
        st["weighted_exit_num"] = float(st.get("weighted_exit_num", 0.0)) + sell_qty * fill_price

        position.qty = 0.0
        position.status = PositionStatus.CLOSED
        position.closed_ts = event_ts
        self.exec_repo.update_position(position)

        assert position.id is not None
        client_oid = make_client_order_id(
            "ppr", position.symbol, "exit", f"{position.id}_{event_ts}"
        )
        order, _ = self.exec_repo.record_order(
            OrderRecord(
                id=None,
                position_id=position.id,
                client_order_id=client_oid,
                exchange_order_id=f"paper_{client_oid}",
                side="sell",
                order_type="market",
                price=fill_price,
                qty=sell_qty,
                status="filled",
                fee=fee,
                ts=event_ts,
            )
        )
        trade = self._finalize_closed_position(position, reason, event_ts)
        return ExitFillResult(
            order=order,
            trade=trade,
            filled_qty=sell_qty,
            fill_price=fill_price,
            fee=fee,
            proceeds=proceeds,
            pnl_net=trade.pnl_net,
        )

    def update_stop_loss(
        self,
        position: Position,
        new_stop: float,
        *,
        ts: int | None = None,
    ) -> Position:
        rounded_stop = self.exchange.round_price(position.symbol, new_stop, round_down=True)
        effective = rounded_stop if rounded_stop > 0 else new_stop
        if effective > position.stop:
            position.stop = effective
            self.exec_repo.update_position(position)
        return position

    def reconcile_on_startup(self) -> ReconciliationReport:
        mismatches: list[str] = []
        cash = self.get_free_cash()
        if not math.isfinite(cash) or cash < -1e-6:
            mismatches.append(f"Saldo paper_cash tidak valid: {cash}")

        open_positions = self.exec_repo.get_open_positions(mode=self.mode_name)
        for pos in open_positions:
            if pos.qty <= 0 or pos.entry <= 0:
                mismatches.append(f"Posisi #{pos.id} ({pos.symbol}) punya qty/entry tidak valid")
                continue
            orders = self.exec_repo.list_orders(position_id=pos.id)
            if not any(o.side == "buy" and o.status == "filled" for o in orders):
                mismatches.append(
                    f"Posisi terbuka #{pos.id} ({pos.symbol}) tidak punya catatan buy order terisi"
                )

        return ReconciliationReport(
            ok=len(mismatches) == 0,
            mismatches=mismatches,
            details={"paper_cash": cash, "open_positions": len(open_positions)},
        )


SimulatedBroker = PaperBroker
