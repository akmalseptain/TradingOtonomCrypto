"""Spot long-only live execution broker with strict caps, SL failsafe, and reconciliation."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from typing import Any

from src.core.clock import Clock, SystemClock
from src.core.config import BotConfig
from src.core.errors import ExchangeError, LiveSafetyError, RiskViolationError
from src.core.models import (
    NotificationType,
    OrderRecord,
    Position,
    PositionStatus,
    TradeRecord,
)
from src.exchange.client import ExchangeClient
from src.execution.broker import (
    Broker,
    ExitFillResult,
    ReconciliationReport,
    make_client_order_id,
)
from src.execution.repository import ExecutionRepository
from src.notify.service import NotificationService
from src.storage.database import Database
from src.storage.repository import BaseRepository


class LiveBroker(Broker):
    """Spot-only live broker enforcing mandatory exchange SL, timeouts, and reconciliation."""

    def __init__(
        self,
        config: BotConfig,
        exchange: ExchangeClient,
        db: Database,
        *,
        clock: Clock | None = None,
        notifier: NotificationService | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        poll_interval_sec: float = 1.0,
        logger: logging.Logger | None = None,
        mode_label: str = "live",
    ) -> None:
        self.config = config
        self.exchange = exchange
        self.db = db
        self.clock: Clock = clock if clock is not None else SystemClock()
        self.notifier = notifier
        self._sleep = sleep_fn
        self.poll_interval_sec = max(0.01, float(poll_interval_sec))
        self._logger = logger or logging.getLogger("trading_bot.live")
        self._mode_label = mode_label
        self.base_repo = BaseRepository(db, clock=self.clock)
        self.exec_repo = ExecutionRepository(db, clock=self.clock)

    @property
    def mode_name(self) -> str:
        return self._mode_label

    @property
    def is_live(self) -> bool:
        return True

    @staticmethod
    def _extract_balance_amount(bal: dict[str, Any], asset: str, bucket: str) -> float:
        bucket_map = bal.get(bucket)
        if isinstance(bucket_map, dict) and asset in bucket_map:
            try:
                return float(bucket_map[asset] or 0.0)
            except (TypeError, ValueError):
                return 0.0
        asset_entry = bal.get(asset)
        if isinstance(asset_entry, dict) and bucket in asset_entry:
            try:
                return float(asset_entry[bucket] or 0.0)
            except (TypeError, ValueError):
                return 0.0
        return 0.0

    def _extract_order_fee(self, ord_dict: dict[str, Any], fallback_notional: float) -> float:
        fee_obj = ord_dict.get("fee")
        if isinstance(fee_obj, dict) and fee_obj.get("cost") is not None:
            try:
                val = float(fee_obj["cost"])
                if math.isfinite(val) and val >= 0:
                    return val
            except (TypeError, ValueError):
                pass
        fees_list = ord_dict.get("fees")
        if isinstance(fees_list, list) and fees_list:
            total = 0.0
            for item in fees_list:
                if isinstance(item, dict) and item.get("cost") is not None:
                    try:
                        total += float(item["cost"])
                    except (TypeError, ValueError):
                        continue
            if total > 0:
                return total
        return fallback_notional * (self.config.costs.fee_pct / 100.0)

    def get_free_cash(self) -> float:
        bal = self.exchange.fetch_balance()
        return self._extract_balance_amount(bal, self.config.quote_asset, "free")

    def get_equity(self, mark_prices: dict[str, float] | None = None) -> float:
        free_quote = self.get_free_cash()
        open_positions = self.exec_repo.get_open_positions(mode=self.mode_name)
        pos_val = 0.0
        for pos in open_positions:
            price = pos.entry
            if mark_prices and pos.symbol in mark_prices and mark_prices[pos.symbol] > 0:
                price = float(mark_prices[pos.symbol])
            pos_val += pos.qty * price
        return free_quote + pos_val

    def _finalize_trade(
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
        tid = self.exec_repo.record_trade(trade)
        return TradeRecord(
            id=tid,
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

    def _emergency_flatten_and_halt(
        self,
        *,
        symbol: str,
        qty: float,
        position: Position | None,
        buy_order: OrderRecord | None,
        fill_price: float,
        entry_fee: float,
        reason: str,
        orig_exc: Exception | str,
        ts: int,
    ) -> None:
        emerg_cid = make_client_order_id("liv", symbol, "emg", f"{ts}")
        emerg_resp: dict[str, Any] = {}
        emerg_error: str | None = None
        try:
            emerg_resp = self.exchange.create_market_sell_order(
                symbol, qty, client_order_id=emerg_cid
            )
        except Exception as sell_exc:
            emerg_error = str(sell_exc)
            self._logger.critical(
                "GAGAL DARURAT market sell %s qty=%.6g setelah SL gagal: %s",
                symbol,
                qty,
                sell_exc,
            )
            self.base_repo.record_error(
                "live_broker.emergency_close",
                f"{symbol} market sell gagal setelah {reason}: {sell_exc}",
            )

        if position is None:
            position = self.exec_repo.create_position(
                signal_id=None,
                symbol=symbol,
                qty=qty,
                entry=fill_price,
                stop=fill_price,
                tp1=fill_price,
                trailing_state={
                    "initial_qty": qty,
                    "initial_stop": fill_price,
                    "entry_fee": entry_fee,
                    "realized_proceeds": 0.0,
                    "total_exit_fees": 0.0,
                    "weighted_exit_num": 0.0,
                },
                opened_ts=ts,
                mode=self.mode_name,
                status=PositionStatus.OPEN,
            )
            if buy_order is not None and buy_order.id is not None:
                self.exec_repo.update_order(buy_order.id, position_id=position.id)

        if emerg_error is None:
            sell_px = float(emerg_resp.get("average") or emerg_resp.get("price") or fill_price)
            sell_qty = float(emerg_resp.get("filled") or qty)
            proceeds = sell_qty * sell_px
            sell_fee = self._extract_order_fee(emerg_resp, proceeds)
            st = position.trailing_state
            st["realized_proceeds"] = float(st.get("realized_proceeds", 0.0)) + proceeds
            st["total_exit_fees"] = float(st.get("total_exit_fees", 0.0)) + sell_fee
            st["weighted_exit_num"] = float(st.get("weighted_exit_num", 0.0)) + sell_qty * sell_px
            st["sl_order_id"] = None
            position.qty = 0.0
            position.status = PositionStatus.CLOSED
            position.closed_ts = ts
            self.exec_repo.update_position(position)
            self.exec_repo.record_order(
                OrderRecord(
                    id=None,
                    position_id=position.id,
                    client_order_id=emerg_cid,
                    exchange_order_id=(str(emerg_resp.get("id")) if emerg_resp.get("id") else None),
                    side="sell",
                    order_type="market",
                    price=sell_px,
                    qty=sell_qty,
                    status="filled",
                    fee=sell_fee,
                    ts=ts,
                )
            )
            self._finalize_trade(position, f"emergency_{reason}", ts)

        self.base_repo.set_state("status", "HALTED")
        self.base_repo.set_state("halt_reason", f"{reason}: {orig_exc}")
        self.base_repo.record_error("live_broker", f"{reason}: {orig_exc}")
        if self.notifier is not None:
            extra = (
                f"DARURAT: market sell juga gagal ({emerg_error}), periksa akun SEGERA!"
                if emerg_error
                else f"Posisi {symbol} langsung ditutup market sell."
            )
            self.notifier.notify(
                NotificationType.HALTED,
                f"LIVE HALTED: {symbol}",
                f"{reason} ({orig_exc}). {extra}",
                ts=ts,
            )
        raise LiveSafetyError(f"Bot HALTED karena {reason} pada {symbol}: {orig_exc}")

    def _poll_buy_fill(
        self,
        symbol: str,
        order_id: str,
        expected_qty: float,
        default_price: float,
    ) -> dict[str, Any]:
        latest = self.exchange.fetch_order(order_id, symbol)
        elapsed = 0.0
        timeout = float(self.config.risk.order_timeout_sec)

        while elapsed < timeout:
            status = str(latest.get("status") or "").lower()
            filled = float(latest.get("filled") or 0.0)
            if status in {"closed", "filled"} or filled >= expected_qty - 1e-12:
                return latest
            if status in {"canceled", "cancelled", "rejected", "expired"}:
                return latest
            step = min(self.poll_interval_sec, max(0.01, timeout - elapsed))
            self._sleep(step)
            elapsed += step
            latest = self.exchange.fetch_order(order_id, symbol)

        status = str(latest.get("status") or "").lower()
        filled = float(latest.get("filled") or 0.0)
        if (
            status not in {"closed", "filled", "canceled", "cancelled", "rejected", "expired"}
            and filled < expected_qty - 1e-12
        ):
            try:
                cancel_res = self.exchange.cancel_order(order_id, symbol)
                if float(cancel_res.get("filled") or 0.0) > filled:
                    latest = cancel_res
            except Exception as exc:
                self._logger.warning("Cancel limit buy %s warning: %s", order_id, exc)
            try:
                refetched = self.exchange.fetch_order(order_id, symbol)
                if float(refetched.get("filled") or 0.0) >= float(latest.get("filled") or 0.0):
                    latest = refetched
            except Exception:
                pass
        if not latest.get("average") and not latest.get("price"):
            latest["price"] = default_price
        return latest

    def _check_slippage_guard(self, symbol: str, limit_price: float) -> None:
        ticker = self.exchange.fetch_ticker(symbol)
        ref = None
        for key in ("ask", "last", "close"):
            val = ticker.get(key)
            if val is not None:
                try:
                    num = float(val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(num) and num > 0:
                    ref = num
                    break
        if ref is not None and limit_price > 0 and ref > limit_price:
            slip_pct = ((ref - limit_price) / limit_price) * 100.0
            if slip_pct > self.config.risk.max_slippage_pct:
                raise RiskViolationError(
                    f"Slippage live {symbol} {slip_pct:.2f}% > batas "
                    f"{self.config.risk.max_slippage_pct:.2f}%."
                )

    def _place_exchange_sl(
        self,
        symbol: str,
        qty: float,
        stop_price: float,
        client_oid: str,
    ) -> dict[str, Any]:
        lim_px = self.exchange.round_price(symbol, stop_price * 0.995, round_down=True)
        resp = self.exchange.create_stop_loss_order(
            symbol,
            qty,
            stop_price,
            limit_price=lim_px if lim_px > 0 else None,
            client_order_id=client_oid,
        )
        sl_id = str(resp.get("id") or "").strip()
        sl_status = str(resp.get("status") or "open").lower()
        if not sl_id or sl_status in {"rejected", "canceled", "cancelled", "expired"}:
            raise ExchangeError(f"Respon SL exchange tidak valid (id={sl_id}, status={sl_status})")
        return resp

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
        if not self.exchange.has_credentials():
            raise LiveSafetyError("Kredensial API exchange tidak ditemukan untuk mode live.")

        event_ts = int(self.clock.now_ts()) if ts is None else int(ts)
        token = idempotency_token if idempotency_token is not None else (signal_id or event_ts)
        buy_cid = make_client_order_id("liv", symbol, "buy", token)

        existing = self.exec_repo.get_order_by_client_id(buy_cid)
        if existing is not None:
            if existing.position_id is not None:
                pos_existing = self.exec_repo.get_position(existing.position_id)
                if pos_existing is not None:
                    return pos_existing
            raise RiskViolationError(
                f"Order idempoten {buy_cid} sudah ada dengan status '{existing.status}'."
            )

        open_positions = self.exec_repo.get_open_positions(mode=self.mode_name)
        curr_exp = sum(p.qty * p.entry for p in open_positions)
        est_notional = qty * limit_price
        if est_notional > self.config.live.max_capital_per_trade_usdt + 1e-6:
            raise RiskViolationError(
                f"Notional live {est_notional:.2f} > batas per trade "
                f"{self.config.live.max_capital_per_trade_usdt:.2f} USDT."
            )
        if curr_exp + est_notional > self.config.live.max_total_capital_usdt + 1e-6:
            raise RiskViolationError(
                f"Total eksposur live ({curr_exp + est_notional:.2f}) > batas "
                f"{self.config.live.max_total_capital_usdt:.2f} USDT."
            )

        self._check_slippage_guard(symbol, limit_price)

        buy_qty = self.exchange.round_amount(symbol, qty)
        buy_px = self.exchange.round_price(symbol, limit_price)
        if (
            buy_qty <= 0
            or buy_px <= 0
            or not self.exchange.check_min_notional(symbol, buy_px, buy_qty)
        ):
            raise RiskViolationError(
                f"Order live {symbol} di bawah min_notional/min_qty setelah rounding."
            )

        free_quote = self.get_free_cash()
        est_cost = buy_qty * buy_px * (1.0 + self.config.costs.fee_pct / 100.0)
        if free_quote < est_cost - 1e-8:
            raise RiskViolationError(
                f"Saldo {self.config.quote_asset} bebas ({free_quote:.2f}) "
                f"tidak mencukupi ({est_cost:.2f})."
            )

        raw_buy = self.exchange.create_limit_buy_order(
            symbol, buy_qty, buy_px, client_order_id=buy_cid
        )
        ex_buy_id = str(raw_buy.get("id") or "")
        buy_ord, _ = self.exec_repo.record_order(
            OrderRecord(
                id=None,
                position_id=None,
                client_order_id=buy_cid,
                exchange_order_id=ex_buy_id or None,
                side="buy",
                order_type="limit",
                price=buy_px,
                qty=buy_qty,
                status=str(raw_buy.get("status") or "open"),
                fee=0.0,
                ts=event_ts,
            )
        )

        final_ord = (
            self._poll_buy_fill(symbol, ex_buy_id, buy_qty, buy_px) if ex_buy_id else raw_buy
        )
        filled_qty = float(final_ord.get("filled") or 0.0)
        fill_px = float(final_ord.get("average") or final_ord.get("price") or buy_px)
        entry_fee = self._extract_order_fee(final_ord, filled_qty * fill_px)

        if filled_qty <= 0:
            if buy_ord.id is not None:
                self.exec_repo.update_order(buy_ord.id, status="canceled", qty=0.0, fee=0.0)
            raise RiskViolationError(f"Order live {symbol} tidak terisi hingga timeout.")

        rounded_filled = self.exchange.round_amount(symbol, filled_qty)
        if rounded_filled <= 0:
            rounded_filled = filled_qty

        order_status = "filled" if filled_qty >= buy_qty - 1e-12 else "partial_filled"
        if buy_ord.id is not None:
            self.exec_repo.update_order(
                buy_ord.id,
                status=order_status,
                price=fill_px,
                qty=filled_qty,
                fee=entry_fee,
            )

        rounded_stop = self.exchange.round_price(symbol, stop_price, round_down=True) or stop_price
        if rounded_stop <= 0 or rounded_stop >= fill_px:
            self._halt_and_flatten_and_raise(
                symbol=symbol,
                qty=rounded_filled,
                buy_ord=buy_ord,
                fill_px=fill_px,
                entry_fee=entry_fee,
                reason="invalid_stop_after_fill",
                orig_exc=f"stop={rounded_stop} >= fill={fill_px}",
                ts=event_ts,
            )

        sl_cid = make_client_order_id("liv", symbol, "sl", f"{token}_{event_ts}")
        try:
            sl_resp = self._place_exchange_sl(symbol, rounded_filled, rounded_stop, sl_cid)
        except Exception as exc:
            self._halt_and_flatten_and_raise(
                symbol=symbol,
                qty=rounded_filled,
                buy_ord=buy_ord,
                fill_px=fill_px,
                entry_fee=entry_fee,
                reason="exchange_sl_placement_failed",
                orig_exc=exc,
                ts=event_ts,
            )

        sl_order_id = str(sl_resp["id"])
        rounded_tp1 = self.exchange.round_price(symbol, tp1_price) or tp1_price
        trailing_state: dict[str, Any] = {
            "initial_qty": float(filled_qty),
            "initial_stop": float(rounded_stop),
            "entry_fee": float(entry_fee),
            "realized_proceeds": 0.0,
            "total_exit_fees": 0.0,
            "weighted_exit_num": 0.0,
            "highest_high": float(fill_px),
            "mfe_pct": 0.0,
            "mae_pct": 0.0,
            "tp1_hit": False,
            "sl_order_id": sl_order_id,
            "last_eval_close_ms": int(event_ts) * 1000,
        }
        pos = self.exec_repo.create_position(
            signal_id=signal_id,
            symbol=symbol,
            qty=filled_qty,
            entry=fill_px,
            stop=rounded_stop,
            tp1=rounded_tp1,
            trailing_state=trailing_state,
            opened_ts=event_ts,
            mode=self.mode_name,
            status=PositionStatus.OPEN,
        )
        if buy_ord.id is not None and pos.id is not None:
            self.exec_repo.update_order(buy_ord.id, position_id=pos.id)

        self.exec_repo.record_order(
            OrderRecord(
                id=None,
                position_id=pos.id,
                client_order_id=sl_cid,
                exchange_order_id=sl_order_id,
                side="sell",
                order_type=str(sl_resp.get("type") or "stop_loss_limit"),
                price=rounded_stop,
                qty=rounded_filled,
                status=str(sl_resp.get("status") or "open"),
                fee=0.0,
                ts=event_ts,
            )
        )
        return pos

    def _halt_and_flatten_and_raise(
        self,
        *,
        symbol: str,
        qty: float,
        buy_ord: OrderRecord,
        fill_px: float,
        entry_fee: float,
        reason: str,
        orig_exc: Exception | str,
        ts: int,
    ) -> None:
        self._emergency_flatten_and_halt(
            symbol=symbol,
            qty=qty,
            position=None,
            buy_order=buy_ord,
            fill_price=fill_px,
            entry_fee=entry_fee,
            reason=reason,
            orig_exc=orig_exc,
            ts=ts,
        )

    def _cancel_active_sl(self, position: Position) -> dict[str, Any] | None:
        sl_id = position.trailing_state.get("sl_order_id")
        if not sl_id:
            return None
        try:
            ord_now = self.exchange.fetch_order(str(sl_id), position.symbol)
            st = str(ord_now.get("status") or "").lower()
            if st in {"closed", "filled"} and float(ord_now.get("filled") or 0.0) > 0:
                return ord_now
        except Exception:
            pass
        try:
            self.exchange.cancel_order(str(sl_id), position.symbol)
        except Exception as exc:
            self._logger.warning("Cancel SL %s (%s) warning: %s", sl_id, position.symbol, exc)
        return None

    def sync_open_position(
        self, position: Position, *, now_ts: int | None = None
    ) -> TradeRecord | None:
        """Detect if exchange-side SL order already filled and record exit locally."""
        sl_id = position.trailing_state.get("sl_order_id")
        if not sl_id:
            return None
        try:
            ord_info = self.exchange.fetch_order(str(sl_id), position.symbol)
        except Exception:
            return None
        status = str(ord_info.get("status") or "").lower()
        filled = float(ord_info.get("filled") or 0.0)
        if status not in {"closed", "filled"} or filled <= 0:
            return None

        event_ts = int(self.clock.now_ts()) if now_ts is None else int(now_ts)
        fill_px = float(ord_info.get("average") or ord_info.get("price") or position.stop)
        proceeds = filled * fill_px
        fee = self._extract_order_fee(ord_info, proceeds)

        st = position.trailing_state
        st["realized_proceeds"] = float(st.get("realized_proceeds", 0.0)) + proceeds
        st["total_exit_fees"] = float(st.get("total_exit_fees", 0.0)) + fee
        st["weighted_exit_num"] = float(st.get("weighted_exit_num", 0.0)) + filled * fill_px
        st["sl_order_id"] = None

        reason = (
            "trailing_stop"
            if st.get("tp1_hit") and position.stop > float(st.get("initial_stop", position.stop))
            else "stop_loss"
        )
        position.qty = 0.0
        position.status = PositionStatus.CLOSED
        position.closed_ts = event_ts
        self.exec_repo.update_position(position)

        if position.id is not None:
            for rec in self.exec_repo.list_orders(position_id=position.id):
                if rec.exchange_order_id == str(sl_id) and rec.id is not None:
                    self.exec_repo.update_order(
                        rec.id, status="filled", price=fill_px, qty=filled, fee=fee
                    )
        return self._finalize_trade(position, reason, event_ts)

    def update_stop_loss(
        self,
        position: Position,
        new_stop: float,
        *,
        ts: int | None = None,
    ) -> Position:
        event_ts = int(self.clock.now_ts()) if ts is None else int(ts)
        new_px = self.exchange.round_price(position.symbol, new_stop, round_down=True) or new_stop
        if new_px <= position.stop:
            return position

        filled_sl = self._cancel_active_sl(position)
        if filled_sl is not None:
            self.sync_open_position(position, now_ts=event_ts)
            return position

        new_cid = make_client_order_id("liv", position.symbol, "sl", f"{position.id}_{event_ts}")
        try:
            resp = self._place_exchange_sl(position.symbol, position.qty, new_px, new_cid)
        except Exception as exc:
            self._emergency_flatten_and_halt(
                symbol=position.symbol,
                qty=position.qty,
                position=position,
                buy_order=None,
                fill_price=position.entry,
                entry_fee=float(position.trailing_state.get("entry_fee", 0.0)),
                reason="sl_replacement_failed",
                orig_exc=exc,
                ts=event_ts,
            )

        sl_id = str(resp["id"])
        position.stop = new_px
        position.trailing_state["sl_order_id"] = sl_id
        self.exec_repo.update_position(position)
        self.exec_repo.record_order(
            OrderRecord(
                id=None,
                position_id=position.id,
                client_order_id=new_cid,
                exchange_order_id=sl_id,
                side="sell",
                order_type=str(resp.get("type") or "stop_loss_limit"),
                price=new_px,
                qty=position.qty,
                status=str(resp.get("status") or "open"),
                fee=0.0,
                ts=event_ts,
            )
        )
        return position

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
        filled_sl = self._cancel_active_sl(position)
        if filled_sl is not None:
            tr = self.sync_open_position(position, now_ts=event_ts)
            assert tr is not None
            return ExitFillResult(
                order=OrderRecord(
                    None,
                    position.id,
                    "sl_filled",
                    None,
                    "sell",
                    "stop_loss",
                    tr.exit,
                    tr.qty,
                    "filled",
                    tr.fee_total,
                    event_ts,
                ),
                trade=tr,
                filled_qty=tr.qty,
                fill_price=tr.exit,
                fee=tr.fee_total,
                proceeds=tr.qty * tr.exit,
                pnl_net=tr.pnl_net,
            )

        sell_qty = self.exchange.round_amount(position.symbol, min(position.qty, qty))
        rem_after = self.exchange.round_amount(position.symbol, max(0.0, position.qty - sell_qty))
        if sell_qty <= 0 or (
            rem_after > 0
            and not self.exchange.check_min_notional(position.symbol, limit_price, rem_after)
        ):
            sell_qty = self.exchange.round_amount(position.symbol, position.qty) or position.qty

        assert position.id is not None
        sell_cid = make_client_order_id(
            "liv", position.symbol, step_tag, f"{position.id}_{event_ts}"
        )
        resp = self.exchange.create_limit_sell_order(
            position.symbol, sell_qty, limit_price, client_order_id=sell_cid
        )
        filled_qty = float(resp.get("filled") or sell_qty)
        fill_px = float(resp.get("average") or resp.get("price") or limit_price)
        proceeds = filled_qty * fill_px
        fee = self._extract_order_fee(resp, proceeds)

        st = position.trailing_state
        st["realized_proceeds"] = float(st.get("realized_proceeds", 0.0)) + proceeds
        st["total_exit_fees"] = float(st.get("total_exit_fees", 0.0)) + fee
        st["weighted_exit_num"] = float(st.get("weighted_exit_num", 0.0)) + filled_qty * fill_px
        st["tp1_hit"] = True
        st["highest_high"] = max(float(st.get("highest_high", position.entry)), fill_px)
        st["sl_order_id"] = None

        position.qty = max(0.0, position.qty - filled_qty)
        order, _ = self.exec_repo.record_order(
            OrderRecord(
                id=None,
                position_id=position.id,
                client_order_id=sell_cid,
                exchange_order_id=str(resp.get("id")) if resp.get("id") else None,
                side="sell",
                order_type="limit",
                price=fill_px,
                qty=filled_qty,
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
            trade = self._finalize_trade(position, reason, event_ts)
            pnl_net = trade.pnl_net
        else:
            be_px = (
                self.exchange.round_price(position.symbol, new_stop, round_down=True) or new_stop
            )
            new_sl_stop = max(position.stop, be_px)
            sl_cid = make_client_order_id(
                "liv", position.symbol, "slbe", f"{position.id}_{event_ts}"
            )
            try:
                sl_resp = self._place_exchange_sl(
                    position.symbol, position.qty, new_sl_stop, sl_cid
                )
            except Exception as exc:
                self._emergency_flatten_and_halt(
                    symbol=position.symbol,
                    qty=position.qty,
                    position=position,
                    buy_order=None,
                    fill_price=position.entry,
                    entry_fee=float(st.get("entry_fee", 0.0)),
                    reason="sl_be_placement_failed",
                    orig_exc=exc,
                    ts=event_ts,
                )
            sl_id = str(sl_resp["id"])
            position.stop = new_sl_stop
            position.status = PositionStatus.PARTIAL_TP1
            st["sl_order_id"] = sl_id
            self.exec_repo.update_position(position)
            self.exec_repo.record_order(
                OrderRecord(
                    id=None,
                    position_id=position.id,
                    client_order_id=sl_cid,
                    exchange_order_id=sl_id,
                    side="sell",
                    order_type=str(sl_resp.get("type") or "stop_loss_limit"),
                    price=new_sl_stop,
                    qty=position.qty,
                    status=str(sl_resp.get("status") or "open"),
                    fee=0.0,
                    ts=event_ts,
                )
            )
            pnl_net = proceeds - (filled_qty * position.entry) - fee

        return ExitFillResult(
            order=order,
            trade=trade,
            filled_qty=filled_qty,
            fill_price=fill_px,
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
        filled_sl = self._cancel_active_sl(position)
        if filled_sl is not None:
            tr = self.sync_open_position(position, now_ts=event_ts)
            assert tr is not None
            return ExitFillResult(
                order=OrderRecord(
                    None,
                    position.id,
                    "sl_filled",
                    None,
                    "sell",
                    "stop_loss",
                    tr.exit,
                    tr.qty,
                    "filled",
                    tr.fee_total,
                    event_ts,
                ),
                trade=tr,
                filled_qty=tr.qty,
                fill_price=tr.exit,
                fee=tr.fee_total,
                proceeds=tr.qty * tr.exit,
                pnl_net=tr.pnl_net,
            )

        assert position.id is not None
        sell_cid = make_client_order_id("liv", position.symbol, "exit", f"{position.id}_{event_ts}")
        resp = self.exchange.create_market_sell_order(
            position.symbol, position.qty, client_order_id=sell_cid
        )
        sell_qty = float(resp.get("filled") or position.qty)
        fill_px = float(resp.get("average") or resp.get("price") or ref_price)
        proceeds = sell_qty * fill_px
        fee = self._extract_order_fee(resp, proceeds)

        st = position.trailing_state
        st["realized_proceeds"] = float(st.get("realized_proceeds", 0.0)) + proceeds
        st["total_exit_fees"] = float(st.get("total_exit_fees", 0.0)) + fee
        st["weighted_exit_num"] = float(st.get("weighted_exit_num", 0.0)) + sell_qty * fill_px
        st["sl_order_id"] = None

        position.qty = 0.0
        position.status = PositionStatus.CLOSED
        position.closed_ts = event_ts
        self.exec_repo.update_position(position)

        order, _ = self.exec_repo.record_order(
            OrderRecord(
                id=None,
                position_id=position.id,
                client_order_id=sell_cid,
                exchange_order_id=str(resp.get("id")) if resp.get("id") else None,
                side="sell",
                order_type="market",
                price=fill_px,
                qty=sell_qty,
                status="filled",
                fee=fee,
                ts=event_ts,
            )
        )
        trade = self._finalize_trade(position, reason, event_ts)
        return ExitFillResult(
            order=order,
            trade=trade,
            filled_qty=sell_qty,
            fill_price=fill_px,
            fee=fee,
            proceeds=proceeds,
            pnl_net=trade.pnl_net,
        )

    def reconcile_on_startup(self) -> ReconciliationReport:
        mismatches: list[str] = []
        if not self.exchange.has_credentials():
            mismatches.append("Kredensial API exchange live belum terkonfigurasi di environment.")
            return ReconciliationReport(ok=False, mismatches=mismatches)

        bal = self.exchange.fetch_balance()
        open_orders = self.exchange.fetch_open_orders()
        open_positions = self.exec_repo.get_open_positions(mode=self.mode_name)

        exchange_open_ids = {
            str(o.get("id") or ""): str(o.get("symbol") or "") for o in open_orders
        }
        expected_sl_ids: set[str] = set()

        for pos in open_positions:
            base = pos.symbol.split("/")[0]
            base_total = self._extract_balance_amount(bal, base, "total")
            if base_total < pos.qty * 0.98:
                mismatches.append(
                    f"Saldo exchange {base} ({base_total:.6g}) < qty DB #{pos.id} ({pos.qty:.6g})"
                )
            sl_id = str(pos.trailing_state.get("sl_order_id") or "").strip()
            if not sl_id:
                mismatches.append(f"Posisi #{pos.id} ({pos.symbol}) tidak memiliki sl_order_id")
            else:
                expected_sl_ids.add(sl_id)
                if sl_id not in exchange_open_ids:
                    mismatches.append(
                        f"Order SL {sl_id} ({pos.symbol}) tidak ditemukan di open orders exchange"
                    )

        for ex_id, ex_sym in exchange_open_ids.items():
            if ex_id and ex_id not in expected_sl_ids:
                mismatches.append(
                    f"Ada open order exchange tidak tercatat di DB: {ex_id} ({ex_sym})"
                )

        return ReconciliationReport(
            ok=len(mismatches) == 0,
            mismatches=mismatches,
            details={
                "open_positions": len(open_positions),
                "exchange_open_orders": len(open_orders),
            },
        )
