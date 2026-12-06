"""Risk manager enforcing non-disableable sizing, exposure, daily loss, drawdown, and SL limits."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from src.core.clock import Clock, SystemClock, parse_timeframe_seconds
from src.core.config import BotConfig
from src.core.models import NotificationType, Position
from src.exchange.client import ExchangeClient
from src.notify.service import NotificationService
from src.storage.database import Database
from src.storage.repository import BaseRepository


@dataclass(frozen=True)
class PositionSizeResult:
    """Computed spot position quantity and reason if rejected."""

    allowed: bool
    qty: float
    notional_usdt: float
    risk_usdt: float
    reason: str = "ok"


@dataclass(frozen=True)
class RiskCheckResult:
    """Decision from pre-entry risk controls."""

    allowed: bool
    reason: str = "ok"
    halted: bool = False
    paused: bool = False


class RiskManager:
    """Stateful, non-disableable risk governor backed by SQLite bot_state and trades."""

    def __init__(
        self,
        config: BotConfig,
        db: Database,
        *,
        clock: Clock | None = None,
        notifier: NotificationService | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.clock: Clock = clock if clock is not None else SystemClock()
        self.notifier = notifier
        self._logger = logger or logging.getLogger("trading_bot.risk")
        self.base_repo = BaseRepository(db, clock=self.clock)

    def is_kill_switch_active(self) -> bool:
        """Return True if STOP file exists or bot_state status is STOPPED/HALTED."""
        if Path(self.config.paths.stop_file).exists():
            return True
        status = self.base_repo.get_state("status", "RUNNING")
        return status in {"STOPPED", "HALTED"}

    def check_data_freshness(
        self,
        last_bar_close_ts: int | None,
        timeframe: str,
        now_ts: int | None = None,
    ) -> tuple[bool, str]:
        """Reject trading when the latest closed bar is older than 2x signal interval."""
        ref_now = int(self.clock.now_ts()) if now_ts is None else int(now_ts)
        tf_sec = parse_timeframe_seconds(timeframe)
        if last_bar_close_ts is None:
            if self.notifier is not None:
                self.notifier.notify(
                    NotificationType.DATA_STALE,
                    "Data OHLCV Kosong",
                    f"Tidak ada candle tertutup ({timeframe}) untuk dievaluasi.",
                    ts=ref_now,
                )
            return False, "data_missing"

        age = max(0, ref_now - int(last_bar_close_ts))
        max_age = 2 * tf_sec
        if age > max_age:
            msg = f"Data {timeframe} terlambat {age}s (> batas {max_age}s)."
            self._logger.warning("%s", msg)
            if self.notifier is not None:
                self.notifier.notify(
                    NotificationType.DATA_STALE,
                    "Peringatan Data Stale",
                    msg,
                    ts=ref_now,
                )
            return False, f"data_stale:{age}s>{max_age}s"
        return True, "fresh"

    def compute_position_size(
        self,
        symbol: str,
        entry: float,
        stop: float,
        equity: float,
        free_cash: float,
        exchange: ExchangeClient,
        *,
        is_live: bool = False,
        current_exposure_usdt: float = 0.0,
    ) -> PositionSizeResult:
        """Compute rounded spot position size enforcing risk %, exposure caps, and min notional."""
        if (
            not math.isfinite(entry)
            or not math.isfinite(stop)
            or not math.isfinite(equity)
            or not math.isfinite(free_cash)
            or entry <= 0
            or stop <= 0
            or stop >= entry
            or equity <= 0
            or free_cash <= 0
        ):
            return PositionSizeResult(False, 0.0, 0.0, 0.0, "invalid_pricing_or_equity")

        d_entry = Decimal(str(entry))
        d_stop = Decimal(str(stop))
        d_risk_unit = d_entry - d_stop
        risk_per_unit = float(d_risk_unit)
        risk_usdt = equity * (self.config.risk.risk_per_trade_pct / 100.0)
        raw_qty = float(Decimal(str(risk_usdt)) / d_risk_unit)

        max_coin_notional = equity * (self.config.risk.max_exposure_per_coin_pct / 100.0)
        max_exp_qty = max_coin_notional / entry

        fee_rate = self.config.costs.fee_pct / 100.0
        max_cash_qty = free_cash / (entry * (1.0 + fee_rate))
        capped_qty = min(raw_qty, max_exp_qty, max_cash_qty)

        if is_live:
            max_trade_qty = self.config.live.max_capital_per_trade_usdt / entry
            remaining_total = max(
                0.0, self.config.live.max_total_capital_usdt - current_exposure_usdt
            )
            max_total_qty = remaining_total / entry
            capped_qty = min(capped_qty, max_trade_qty, max_total_qty)

        rounded_qty = exchange.round_amount(symbol, capped_qty)
        if rounded_qty <= 0 or not exchange.check_min_notional(symbol, entry, rounded_qty):
            return PositionSizeResult(
                allowed=False,
                qty=0.0,
                notional_usdt=0.0,
                risk_usdt=risk_usdt,
                reason="below_min_notional_or_min_qty",
            )

        actual_notional = rounded_qty * entry
        actual_risk = rounded_qty * risk_per_unit
        return PositionSizeResult(
            allowed=True,
            qty=rounded_qty,
            notional_usdt=actual_notional,
            risk_usdt=actual_risk,
            reason="ok",
        )

    def _today_day_and_start_ts(self, ref_ts: int) -> tuple[str, int]:
        dt_utc = datetime.fromtimestamp(ref_ts, tz=UTC)
        day_key = self.clock.trading_day_key(self.config.timezone, dt_utc)
        tz = ZoneInfo(self.config.timezone)
        day_start_local = datetime.strptime(day_key, "%Y-%m-%d").replace(tzinfo=tz)
        return day_key, int(day_start_local.astimezone(UTC).timestamp())

    def _ensure_daily_baseline(self, today_key: str, equity: float) -> float:
        stored_day = self.base_repo.get_state("daily_start_day")
        stored_eq_raw = self.base_repo.get_state("daily_start_equity")
        if stored_day != today_key or stored_eq_raw is None:
            baseline = max(float(equity), 1e-12)
            self.base_repo.set_state("daily_start_day", today_key)
            self.base_repo.set_state("daily_start_equity", f"{baseline:.8f}")
            self.base_repo.set_state("consecutive_sl_day", today_key)
            self.base_repo.set_state("consecutive_sl_count", "0")
            return baseline
        return max(float(stored_eq_raw), 1e-12)

    def _realized_pnl_since(self, since_ts: int) -> float:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(t.pnl_net), 0.0) AS total_pnl
                FROM trades t
                JOIN positions p ON p.id = t.position_id
                WHERE p.closed_ts IS NOT NULL AND p.closed_ts >= ?;
                """,
                (since_ts,),
            ).fetchone()
        return float(row["total_pnl"]) if row is not None else 0.0

    def _is_symbol_in_sl_cooldown(self, symbol: str, ref_ts: int) -> bool:
        hours = self.config.strategy.cooldown_after_sl_hours
        if hours <= 0:
            return False
        cutoff = int(ref_ts - hours * 3600.0)
        with self.db.connection() as conn:
            sig_sl = conn.execute(
                """
                SELECT 1 FROM signal_outcomes o
                JOIN signals s ON s.id = o.signal_id
                WHERE s.symbol = ? AND o.first_touch = 'sl' AND o.resolved_ts >= ?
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
                  AND (LOWER(t.exit_reason) LIKE 'sl%' OR LOWER(t.exit_reason) = 'stop_loss')
                  AND p.closed_ts IS NOT NULL
                  AND p.closed_ts >= ?
                LIMIT 1;
                """,
                (symbol, cutoff),
            ).fetchone()
            return trade_sl is not None

    def _halt(self, reason: str, ts: int) -> None:
        self.base_repo.set_state("status", "HALTED")
        self.base_repo.set_state("halt_reason", reason)
        self._logger.error("BOT HALTED: %s", reason)
        if self.notifier is not None:
            self.notifier.notify(
                NotificationType.HALTED,
                "Bot HALTED oleh Risk Manager",
                f"{reason}. Periksa kondisi akun lalu jalankan `python main.py resume`.",
                ts=ts,
            )

    def _pause_today(self, today_key: str, reason: str, ts: int) -> None:
        already_paused = self.base_repo.get_state("pause_until_day") == today_key
        self.base_repo.set_state("pause_until_day", today_key)
        self.base_repo.set_state("pause_reason", reason)
        if not already_paused:
            self._logger.warning("Pause trading sampai hari berikutnya (%s): %s", today_key, reason)
            if self.notifier is not None:
                self.notifier.notify(
                    NotificationType.INFO,
                    "Pause Harian Risk Limit",
                    f"Entry baru dihentikan hingga hari {today_key} berakhir: {reason}",
                    ts=ts,
                )

    def check_entry_allowed(
        self,
        symbol: str,
        equity: float,
        open_positions: Sequence[Position],
        *,
        now_ts: int | None = None,
        is_live: bool = False,
        extra_exposure_usdt: float = 0.0,
    ) -> RiskCheckResult:
        """Evaluate all mandatory risk gates before opening any position."""
        ref_ts = int(self.clock.now_ts()) if now_ts is None else int(now_ts)

        if Path(self.config.paths.stop_file).exists():
            return RiskCheckResult(False, "stop_file_active")

        status = self.base_repo.get_state("status", "RUNNING")
        if status == "HALTED":
            return RiskCheckResult(False, "bot_halted", halted=True)
        if status == "STOPPED":
            return RiskCheckResult(False, "bot_stopped")

        today_key, day_start_ts = self._today_day_and_start_ts(ref_ts)
        daily_start_equity = self._ensure_daily_baseline(today_key, equity)

        peak_raw = self.base_repo.get_state("peak_equity")
        peak_equity = (
            float(peak_raw) if peak_raw is not None else float(self.config.starting_equity)
        )
        if equity > peak_equity:
            peak_equity = float(equity)
            self.base_repo.set_state("peak_equity", f"{peak_equity:.8f}")

        if peak_equity > 0:
            dd_pct = ((peak_equity - equity) / peak_equity) * 100.0
            if dd_pct >= self.config.risk.max_drawdown_pct:
                reason = f"max_drawdown_reached:{dd_pct:.2f}%"
                self._halt(reason, ref_ts)
                return RiskCheckResult(False, reason, halted=True)

        if self.base_repo.get_state("pause_until_day") == today_key:
            pause_reason = self.base_repo.get_state("pause_reason") or "daily_risk_pause"
            return RiskCheckResult(False, f"paused_today:{pause_reason}", paused=True)

        realized_today = self._realized_pnl_since(day_start_ts)
        equity_drop = daily_start_equity - equity
        worst_daily_loss = max(0.0, -realized_today, equity_drop)
        daily_loss_pct = (worst_daily_loss / daily_start_equity) * 100.0
        if daily_loss_pct >= self.config.risk.daily_loss_limit_pct:
            reason = f"daily_loss_limit:{daily_loss_pct:.2f}%"
            self._pause_today(today_key, reason, ref_ts)
            return RiskCheckResult(False, reason, paused=True)

        consec_day = self.base_repo.get_state("consecutive_sl_day")
        consec_cnt = int(self.base_repo.get_state("consecutive_sl_count", "0") or "0")
        if consec_day == today_key and consec_cnt >= self.config.risk.max_consecutive_sl:
            reason = f"max_consecutive_sl:{consec_cnt}"
            self._pause_today(today_key, reason, ref_ts)
            return RiskCheckResult(False, reason, paused=True)

        if len(open_positions) >= self.config.risk.max_positions:
            return RiskCheckResult(False, f"max_positions_reached:{len(open_positions)}")

        if any(p.symbol == symbol for p in open_positions):
            return RiskCheckResult(False, f"already_open_position:{symbol}")

        if self._is_symbol_in_sl_cooldown(symbol, ref_ts):
            return RiskCheckResult(False, f"sl_cooldown:{symbol}")

        if is_live:
            curr_exposure = sum(p.qty * p.entry for p in open_positions)
            if curr_exposure + extra_exposure_usdt > self.config.live.max_total_capital_usdt + 1e-8:
                return RiskCheckResult(False, "live_max_total_capital_exceeded")

        return RiskCheckResult(True, "ok")

    def record_equity_snapshot(
        self,
        equity: float,
        mode: str,
        *,
        now_ts: int | None = None,
    ) -> float:
        """Persist equity curve point and return current drawdown percentage."""
        ref_ts = int(self.clock.now_ts()) if now_ts is None else int(now_ts)
        peak_raw = self.base_repo.get_state("peak_equity")
        peak_equity = (
            float(peak_raw) if peak_raw is not None else float(self.config.starting_equity)
        )
        if equity > peak_equity:
            peak_equity = float(equity)
        dd_pct = (
            ((peak_equity - equity) / peak_equity) * 100.0
            if peak_equity > 0 and equity < peak_equity
            else 0.0
        )

        self.base_repo.set_state("equity", f"{equity:.8f}")
        self.base_repo.set_state("peak_equity", f"{peak_equity:.8f}")
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT INTO equity_curve (ts, equity, drawdown, mode) VALUES (?, ?, ?, ?);",
                (ref_ts, float(equity), round(dd_pct, 4), mode),
            )
        return dd_pct

    def record_trade_outcome(
        self,
        exit_reason: str,
        pnl_net: float,
        current_equity: float,
        mode: str,
        *,
        now_ts: int | None = None,
    ) -> bool:
        """Update equity, consecutive SL counters, and return True if HALTED."""
        ref_ts = int(self.clock.now_ts()) if now_ts is None else int(now_ts)
        today_key, _ = self._today_day_and_start_ts(ref_ts)
        self._ensure_daily_baseline(today_key, current_equity)

        consec_day = self.base_repo.get_state("consecutive_sl_day")
        consec_cnt = (
            int(self.base_repo.get_state("consecutive_sl_count", "0") or "0")
            if consec_day == today_key
            else 0
        )

        norm_reason = exit_reason.strip().lower()
        is_sl_loss = norm_reason in {"stop_loss", "sl"} or (
            norm_reason.startswith("sl") and pnl_net < 0
        )
        if is_sl_loss:
            consec_cnt += 1
        elif pnl_net > 0 or norm_reason in {"tp1_full", "tp_final", "trailing_stop"}:
            consec_cnt = 0

        self.base_repo.set_state("consecutive_sl_day", today_key)
        self.base_repo.set_state("consecutive_sl_count", str(consec_cnt))

        if consec_cnt >= self.config.risk.max_consecutive_sl:
            self._pause_today(today_key, f"max_consecutive_sl:{consec_cnt}", ref_ts)

        dd_pct = self.record_equity_snapshot(current_equity, mode, now_ts=ref_ts)
        if dd_pct >= self.config.risk.max_drawdown_pct:
            self._halt(f"max_drawdown_reached:{dd_pct:.2f}%", ref_ts)
            return True
        return False
