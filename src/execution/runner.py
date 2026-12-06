"""Unified trading runner orchestrating Paper, Semi, Live, commands, and downtime recovery."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd

from src.core.clock import Clock, SystemClock, now_utc, parse_timeframe_seconds
from src.core.config import BotConfig
from src.core.errors import LiveSafetyError, RiskViolationError
from src.core.models import Mode, NotificationType, Position, Signal, SignalStatus
from src.data.cache import OHLCV_COLUMNS, OHLCVCache
from src.data.validator import drop_unclosed_candle
from src.exchange.client import ExchangeClient
from src.execution.broker import Broker, ReconciliationReport
from src.execution.position_manager import PositionManager
from src.execution.repository import ExecutionRepository
from src.notify.service import NotificationService
from src.risk.manager import RiskManager
from src.scanner.scanner import MarketScanner
from src.storage.database import Database
from src.storage.repository import BaseRepository
from src.strategy import build_strategy
from src.strategy.base import Strategy, StrategyContext
from src.tracker.outcomes import SignalOutcomeTracker
from src.tracker.repository import SignalRepository


@dataclass(frozen=True)
class ExecutionCycleResult:
    """Structured summary produced after one execution cycle."""

    ts: int
    mode: str
    watchlist_size: int
    signals_generated: list[Signal] = field(default_factory=list)
    positions_opened: list[Position] = field(default_factory=list)
    positions_closed: int = 0
    partial_tp1_hits: int = 0
    pending_expired: int = 0
    commands_processed: int = 0
    outcomes_resolved: int = 0
    equity: float = 0.0
    halted: bool = False
    skipped_reasons: dict[str, str] = field(default_factory=dict)
    errors: list[tuple[str, str]] = field(default_factory=list)


class TradingBotRunner:
    """Coordinates scanner, strategy, risk gates, broker execution, and SQLite command queue."""

    SEMI_PENDING_TTL_SEC = 300
    SEMI_MAX_PRICE_DRIFT_RATIO = 0.01

    def __init__(
        self,
        config: BotConfig,
        exchange: ExchangeClient,
        db: Database,
        cache: OHLCVCache,
        broker: Broker,
        *,
        mode: Mode | None = None,
        strategy: Strategy | None = None,
        notifier: NotificationService | None = None,
        risk_manager: RiskManager | None = None,
        clock: Clock | None = None,
        llm_service: Any = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.exchange = exchange
        self.db = db
        self.cache = cache
        self.broker = broker
        self.mode: Mode = mode if mode is not None else config.mode
        self.clock: Clock = clock if clock is not None else SystemClock()
        self._logger = logger or logging.getLogger("trading_bot.runner")

        self.base_repo = BaseRepository(db, clock=self.clock)
        self.signal_repo = SignalRepository(db, clock=self.clock)
        self.exec_repo = ExecutionRepository(db, clock=self.clock)
        self.notifier = (
            notifier
            if notifier is not None
            else NotificationService(db, config, clock=self.clock, logger=self._logger)
        )
        self.risk_manager = (
            risk_manager
            if risk_manager is not None
            else RiskManager(
                config, db, clock=self.clock, notifier=self.notifier, logger=self._logger
            )
        )
        self.scanner = MarketScanner(config, exchange, db, clock=self.clock, logger=self._logger)
        self.strategy: Strategy = strategy if strategy is not None else build_strategy(config)
        self.outcome_tracker = SignalOutcomeTracker(
            config, db, exchange, cache, clock=self.clock, logger=self._logger
        )
        self.position_manager = PositionManager(
            config,
            exchange,
            cache,
            broker,
            db,
            self.risk_manager,
            self.notifier,
            clock=self.clock,
            logger=self._logger,
        )
        self.llm_service: Any = llm_service
        self.llm_strategy: Strategy | None = None
        if config.llm.enabled:
            try:
                from src.llm import LLMStrategy, build_llm_runtime

                if self.llm_service is None:
                    self.llm_service, extra_strat = build_llm_runtime(
                        config, db, clock=self.clock, logger=self._logger
                    )
                    if (
                        extra_strat is not None
                        and self.mode in {Mode.SIGNAL, Mode.PAPER}
                        and not self.broker.is_live
                    ):
                        self.llm_strategy = extra_strat
                elif (
                    self.llm_service.active
                    and config.llm.role == "strategy"
                    and self.mode in {Mode.SIGNAL, Mode.PAPER}
                    and not self.broker.is_live
                ):
                    self.llm_strategy = LLMStrategy(config, self.llm_service)
            except ImportError as exc:
                self._logger.warning(
                    "llm.enabled=true namun dependency opsional LLM belum terpasang (%s).",
                    exc,
                )

        self.base_repo.set_state("active_mode", self.mode.value)

    def startup_check(self) -> ReconciliationReport:
        """Reconcile DB vs wallet/exchange state and replay any sleep/downtime gap."""
        now_ts = int(self.clock.now_ts())
        report = self.broker.reconcile_on_startup()
        if not report.ok:
            reason = "; ".join(report.mismatches) or "ketidakcocokan rekonsiliasi startup"
            self.base_repo.set_state("status", "HALTED")
            self.base_repo.set_state("halt_reason", f"reconciliation_mismatch: {reason}")
            self.base_repo.record_error("reconciliation", reason)
            self._logger.error("Rekonsiliasi startup gagal -> HALTED: %s", reason)
            self.notifier.notify(
                NotificationType.HALTED,
                "Rekonsiliasi Gagal (HALTED)",
                f"Ditemukan selisih DB vs exchange/wallet: {reason}. "
                "Periksa manual lalu jalankan `python main.py resume`.",
                ts=now_ts,
            )
            return report

        gap_summary = self.position_manager.recover_from_downtime(now_ts=now_ts)
        if gap_summary.errors:
            for sym, msg in gap_summary.errors:
                self._logger.warning("Gap recovery warning %s: %s", sym, msg)
        self.base_repo.set_state("last_heartbeat_ts", str(now_ts))
        return report

    def _current_ticker_price(self, symbol: str) -> float | None:
        try:
            ticker = self.exchange.fetch_ticker(symbol)
        except Exception:
            return None
        for key in ("last", "ask", "close", "bid"):
            val = ticker.get(key)
            if val is not None:
                try:
                    num = float(val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(num) and num > 0:
                    return num
        return None

    def _execute_semi_buy(self, signal_id: int, now_ts: int) -> tuple[bool, str]:
        if self.risk_manager.is_kill_switch_active():
            return False, "bot_stopped_or_halted"

        sig = self.signal_repo.get_signal(signal_id)
        if sig is None:
            return False, f"signal_{signal_id}_not_found"
        if str(sig["status"]) != SignalStatus.PENDING.value:
            return False, f"signal_not_pending:{sig['status']}"

        reason = sig.get("reason") or {}
        created_ts = int(reason.get("created_ts") or sig["ts"])
        if now_ts - created_ts > self.SEMI_PENDING_TTL_SEC:
            self.signal_repo.update_status(signal_id, SignalStatus.EXPIRED)
            return False, "signal_expired_5min"

        symbol = str(sig["symbol"])
        entry_ref = float(sig["entry"])
        curr_price = self._current_ticker_price(symbol)
        if curr_price is not None and entry_ref > 0:
            drift = abs(curr_price - entry_ref) / entry_ref
            if drift > self.SEMI_MAX_PRICE_DRIFT_RATIO:
                self.signal_repo.update_status(signal_id, SignalStatus.EXPIRED)
                msg = (
                    f"Order semi {symbol} (#{signal_id}) dibatalkan: harga bergerak "
                    f"{drift * 100.0:.2f}% (> 1.0%) dari entry ideal {entry_ref:.6g}"
                )
                self.notifier.notify(NotificationType.INFO, f"Semi Batal {symbol}", msg, ts=now_ts)
                return False, f"price_drift:{drift * 100.0:.2f}%"
            exec_entry = curr_price
        else:
            exec_entry = entry_ref

        stop_price = float(sig["stop"])
        if stop_price >= exec_entry:
            self.signal_repo.update_status(signal_id, SignalStatus.EXPIRED)
            return False, "stop_above_current_price"

        equity = self.broker.get_equity()
        free_cash = self.broker.get_free_cash()
        open_positions = self.exec_repo.get_open_positions(mode=self.broker.mode_name)
        curr_live_exp = sum(p.qty * p.entry for p in open_positions) if self.broker.is_live else 0.0

        size_res = self.risk_manager.compute_position_size(
            symbol,
            exec_entry,
            stop_price,
            equity,
            free_cash,
            self.exchange,
            is_live=self.broker.is_live,
            current_exposure_usdt=curr_live_exp,
        )
        if not size_res.allowed:
            return False, size_res.reason

        risk_res = self.risk_manager.check_entry_allowed(
            symbol,
            equity,
            open_positions,
            now_ts=now_ts,
            is_live=self.broker.is_live,
            extra_exposure_usdt=size_res.notional_usdt,
        )
        if not risk_res.allowed:
            return False, risk_res.reason

        try:
            pos = self.broker.open_long(
                symbol,
                signal_id,
                size_res.qty,
                exec_entry,
                stop_price,
                float(sig["tp1"]),
                ts=now_ts,
                idempotency_token=f"semi_{signal_id}",
            )
        except (RiskViolationError, LiveSafetyError) as exc:
            return False, str(exc)

        self.signal_repo.update_status(signal_id, SignalStatus.TAKEN)
        self.notifier.notify(
            NotificationType.SIGNAL_ENTRY,
            f"Semi Order Terisi: {symbol}",
            f"{symbol} qty={pos.qty:.6g} @ {pos.entry:.6g} | SL={pos.stop:.6g} | TP1={pos.tp1:.6g}",
            ts=now_ts,
        )
        return True, f"opened_position:{pos.id}"

    def process_commands(self, *, now_ts: int | None = None) -> int:
        """Consume pending dashboard/CLI commands from SQLite commands table."""
        ref_now = int(self.clock.now_ts()) if now_ts is None else int(now_ts)
        pending = self.base_repo.fetch_pending_commands()
        processed = 0

        for cmd in pending:
            cmd_id = int(cmd["id"])
            name = str(cmd["command"]).upper()
            args = cmd.get("args") or {}
            processed += 1

            try:
                if name == "STOP":
                    stop_path = Path(self.config.paths.stop_file)
                    stop_path.parent.mkdir(parents=True, exist_ok=True)
                    stop_path.write_text(f"STOPPED at {now_utc().isoformat()}\n", encoding="utf-8")
                    self.base_repo.set_state("status", "STOPPED")
                    self.base_repo.update_command_status(cmd_id, "done")
                    self.notifier.notify(
                        NotificationType.INFO,
                        "Kill Switch Aktif",
                        "Bot dihentikan oleh perintah STOP.",
                        ts=ref_now,
                    )
                elif name == "RESUME":
                    stop_path = Path(self.config.paths.stop_file)
                    if stop_path.exists():
                        stop_path.unlink()
                    self.base_repo.set_state("status", "RUNNING")
                    self.base_repo.set_state("halt_reason", "")
                    self.base_repo.set_state("pause_until_day", "")
                    self.base_repo.set_state("pause_reason", "")
                    self.base_repo.set_state("consecutive_sl_count", "0")
                    curr_eq = self.base_repo.get_state("equity")
                    if curr_eq is not None:
                        self.base_repo.set_state("peak_equity", curr_eq)
                        self.base_repo.set_state("daily_start_equity", curr_eq)
                    self.base_repo.update_command_status(cmd_id, "done")
                    self.notifier.notify(
                        NotificationType.INFO,
                        "Bot Dilanjutkan",
                        "Status bot di-reset ke RUNNING oleh perintah RESUME.",
                        ts=ref_now,
                    )
                elif name == "SET_MODE":
                    target = str(args.get("mode", "")).strip().lower()
                    if target == "live":
                        self.base_repo.record_error(
                            "commands",
                            "Penolakan keamanan: mode live tidak dapat diaktifkan dari dashboard.",
                        )
                        self.base_repo.update_command_status(cmd_id, "failed")
                    elif target in {"signal", "paper", "semi"} and not self.broker.is_live:
                        self.mode = Mode(target)
                        self.base_repo.set_state("active_mode", self.mode.value)
                        self.base_repo.update_command_status(cmd_id, "done")
                    elif target == "semi" and self.broker.is_live:
                        self.mode = Mode.SEMI
                        self.base_repo.set_state("active_mode", self.mode.value)
                        self.base_repo.update_command_status(cmd_id, "done")
                    else:
                        self.base_repo.update_command_status(cmd_id, "failed")
                elif name == "IGNORE":
                    sig_id = int(args["signal_id"])
                    sig = self.signal_repo.get_signal(sig_id)
                    if sig is not None and str(sig["status"]) == SignalStatus.PENDING.value:
                        self.signal_repo.update_status(sig_id, SignalStatus.IGNORED)
                        self.base_repo.update_command_status(cmd_id, "done")
                    else:
                        self.base_repo.update_command_status(cmd_id, "failed")
                elif name == "BUY":
                    sig_id = int(args["signal_id"])
                    ok, msg = self._execute_semi_buy(sig_id, ref_now)
                    if not ok:
                        self.base_repo.record_error("commands.BUY", f"signal #{sig_id}: {msg}")
                    self.base_repo.update_command_status(cmd_id, "done" if ok else "failed")
                else:
                    self.base_repo.update_command_status(cmd_id, "failed")
            except Exception as exc:
                self._logger.warning("Gagal memproses command #%d (%s): %s", cmd_id, name, exc)
                self.base_repo.record_error("commands", f"{name}: {exc}")
                self.base_repo.update_command_status(cmd_id, "failed")

        return processed

    def expire_stale_pending_signals(self, *, now_ts: int | None = None) -> int:
        ref_now = int(self.clock.now_ts()) if now_ts is None else int(now_ts)
        pending = self.signal_repo.list_signals(status=SignalStatus.PENDING, limit=500)
        expired = 0
        for sig in pending:
            reason = sig.get("reason") or {}
            created_ts = int(reason.get("created_ts") or sig["ts"])
            if ref_now - created_ts > self.SEMI_PENDING_TTL_SEC:
                self.signal_repo.update_status(int(sig["id"]), SignalStatus.EXPIRED)
                expired += 1
        return expired

    def _fetch_closed_df(
        self, symbol: str, timeframe: str, limit: int, now_ms: int
    ) -> pd.DataFrame:
        raw = self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        if not raw:
            cached = self.cache.load(self.config.exchange_id, symbol, timeframe)
            return (
                drop_unclosed_candle(cached, timeframe, now_ms)
                if len(cached) > 0
                else pd.DataFrame(columns=list(OHLCV_COLUMNS))
            )
        df = pd.DataFrame(raw, columns=list(OHLCV_COLUMNS))
        closed = drop_unclosed_candle(df, timeframe, now_ms)
        if len(closed) > 0:
            merged = self.cache.merge_and_save(self.config.exchange_id, symbol, timeframe, closed)
            return drop_unclosed_candle(merged, timeframe, now_ms)
        return closed

    def _advise_signal_note(
        self,
        signal: Signal,
        signal_id: int,
        sig_df: pd.DataFrame,
        ctx: StrategyContext,
        cycle_ts: int,
    ) -> str | None:
        if (
            not self.config.llm.enabled
            or self.llm_service is None
            or not self.llm_service.active
            or self.config.llm.role != "advisor"
        ):
            return None
        try:
            from src.llm.strategy import extract_signal_features

            features = extract_signal_features(sig_df, ctx, self.config)
            adv = self.llm_service.advise_signal(signal, signal_id, features, now_ts=cycle_ts)
            if adv is None:
                return None
            meta = dict(adv.get("_meta") or {})
            reasons_txt = "; ".join(str(r) for r in (adv.get("reasons") or [])[:3])
            return (
                f"LLM Advisor ({meta.get('provider')}/{meta.get('model')}): "
                f"{adv['decision']} | risk={float(adv['risk_score']):.1f}/100 | "
                f"conf={float(adv['confidence']):.2f} | {reasons_txt}"
            )
        except Exception as exc:
            self._logger.warning("LLM Advisor gagal (fail-safe diabaikan): %s", exc)
            return None

    def run_once(self) -> ExecutionCycleResult:
        """Execute one complete bot cycle: commands, exits, scan, strategy, entry, outcomes."""
        cycle_ts = int(self.clock.now_ts())
        now_ms = cycle_ts * 1000
        errors: list[tuple[str, str]] = []
        skipped: dict[str, str] = {}
        generated: list[Signal] = []
        opened: list[Position] = []

        cmds_done = self.process_commands(now_ts=cycle_ts)
        expired_cnt = self.expire_stale_pending_signals(now_ts=cycle_ts)

        pos_summary = self.position_manager.update_open_positions(now_ts=cycle_ts)
        errors.extend(pos_summary.errors)

        equity = self.broker.get_equity(pos_summary.mark_prices)
        self.risk_manager.record_equity_snapshot(equity, self.broker.mode_name, now_ts=cycle_ts)

        if pos_summary.halted or self.risk_manager.is_kill_switch_active():
            resolved = self.outcome_tracker.update_pending_outcomes()
            self.base_repo.set_state("last_heartbeat_ts", str(cycle_ts))
            return ExecutionCycleResult(
                ts=cycle_ts,
                mode=self.mode.value,
                watchlist_size=0,
                signals_generated=[],
                positions_opened=[],
                positions_closed=pos_summary.closed_positions,
                partial_tp1_hits=pos_summary.partial_tp1_hits,
                pending_expired=expired_cnt,
                commands_processed=cmds_done,
                outcomes_resolved=resolved,
                equity=equity,
                halted=True,
                skipped_reasons={"bot": "halted_or_stopped"},
                errors=errors,
            )

        scan_res = self.scanner.scan()
        errors.extend(scan_res.errors)

        for entry_sym in scan_res.entered:
            matched = next((w for w in scan_res.watchlist if w.symbol == entry_sym), None)
            score_val = matched.score if matched else 0.0
            reason_val = matched.reason if matched else "Lolos filter scanner"
            self.notifier.notify(
                NotificationType.WATCHLIST_ADD,
                f"Watchlist + {entry_sym}",
                f"{entry_sym} masuk watchlist (skor {score_val:.2f}): {reason_val}",
                ts=cycle_ts,
            )

        tf_sig_sec = parse_timeframe_seconds(self.config.strategy.tf_signal)
        regime_df: pd.DataFrame | None = None
        if self.config.strategy.regime_symbol:
            try:
                regime_df = self._fetch_closed_df(
                    self.config.strategy.regime_symbol,
                    self.config.strategy.regime_tf,
                    100,
                    now_ms,
                )
            except Exception as exc:
                self._logger.warning(
                    "Gagal mengambil data rezim %s (%s): %s",
                    self.config.strategy.regime_symbol,
                    self.config.strategy.regime_tf,
                    exc,
                )

        for item in scan_res.watchlist:
            try:
                sig_df = self._fetch_closed_df(
                    item.symbol, self.config.strategy.tf_signal, 200, now_ms
                )
                last_close_ts = (
                    (int(sig_df["timestamp"].iloc[-1]) // 1000) + tf_sig_sec
                    if len(sig_df) > 0
                    else None
                )
                fresh_ok, fresh_reason = self.risk_manager.check_data_freshness(
                    last_close_ts, self.config.strategy.tf_signal, now_ts=cycle_ts
                )
                if not fresh_ok:
                    skipped[item.symbol] = fresh_reason
                    continue

                conf_df = self._fetch_closed_df(
                    item.symbol, self.config.strategy.tf_confirm, 100, now_ms
                )
                ctx = StrategyContext(
                    symbol=item.symbol,
                    timeframe=self.config.strategy.tf_signal,
                    confirm_df=conf_df,
                    equity=equity,
                    mode=self.mode,
                    change_24h_pct=item.change_24h_pct,
                    scanner_score=item.score,
                    has_active_signal_or_position=self.signal_repo.has_active_signal_or_position(
                        item.symbol
                    ),
                    in_sl_cooldown=self.signal_repo.is_in_sl_cooldown(
                        item.symbol, self.config.strategy.cooldown_after_sl_hours
                    ),
                    regime_df=regime_df,
                )
                signal, reason = self.strategy.evaluate_with_reason(sig_df, ctx)
                candidates: list[tuple[Signal, bool]] = []
                if signal is not None:
                    candidates.append((signal, True))
                if (
                    self.llm_strategy is not None
                    and self.mode in {Mode.SIGNAL, Mode.PAPER}
                    and not self.broker.is_live
                ):
                    llm_sig, _ = self.llm_strategy.evaluate_with_reason(sig_df, ctx)
                    if llm_sig is not None:
                        candidates.append((llm_sig, False))

                if not candidates:
                    skipped[item.symbol] = reason
                    continue

                for cand, allow_advisor in candidates:
                    if self.mode == Mode.SIGNAL:
                        sig_id, inserted_new = self.signal_repo.save_signal(cand)
                        if inserted_new:
                            llm_dec_id = cand.reason.get("llm_decision_id")
                            if llm_dec_id is not None and self.llm_service is not None:
                                self.llm_service.repo.attach_signal_id(int(llm_dec_id), sig_id)
                            note = (
                                self._advise_signal_note(cand, sig_id, sig_df, ctx, cycle_ts)
                                if allow_advisor
                                else None
                            )
                            self.notifier.notify_signal(cand, extra_note=note)
                            generated.append(cand)
                        else:
                            skipped[item.symbol] = "duplicate_fingerprint"
                        continue

                    open_positions = self.exec_repo.get_open_positions(mode=self.broker.mode_name)
                    equity = self.broker.get_equity(pos_summary.mark_prices)
                    free_cash = self.broker.get_free_cash()
                    curr_live_exp = (
                        sum(p.qty * p.entry for p in open_positions) if self.broker.is_live else 0.0
                    )

                    size_res = self.risk_manager.compute_position_size(
                        item.symbol,
                        cand.entry,
                        cand.stop,
                        equity,
                        free_cash,
                        self.exchange,
                        is_live=self.broker.is_live,
                        current_exposure_usdt=curr_live_exp,
                    )
                    if not size_res.allowed:
                        skipped[item.symbol] = size_res.reason
                        continue

                    risk_res = self.risk_manager.check_entry_allowed(
                        item.symbol,
                        equity,
                        open_positions,
                        now_ts=cycle_ts,
                        is_live=self.broker.is_live,
                        extra_exposure_usdt=size_res.notional_usdt,
                    )
                    if not risk_res.allowed:
                        skipped[item.symbol] = risk_res.reason
                        if (
                            self.mode == Mode.PAPER
                            and not self.broker.is_live
                            and not risk_res.halted
                            and cand.fingerprint.startswith("llm:")
                        ):
                            shadow_sig = replace(
                                cand,
                                status=SignalStatus.IGNORED,
                                mode=self.mode,
                                suggested_size=size_res.qty,
                                reason={**cand.reason, "paper_skip_reason": risk_res.reason},
                            )
                            sig_id, inserted_new = self.signal_repo.save_signal(shadow_sig)
                            if inserted_new:
                                llm_dec_id = shadow_sig.reason.get("llm_decision_id")
                                if llm_dec_id is not None and self.llm_service is not None:
                                    self.llm_service.repo.attach_signal_id(int(llm_dec_id), sig_id)
                                generated.append(shadow_sig)
                        if risk_res.halted:
                            break
                        continue

                    if self.mode == Mode.SEMI:
                        semi_sig = replace(
                            cand,
                            status=SignalStatus.PENDING,
                            mode=Mode.SEMI,
                            suggested_size=size_res.qty,
                            reason={**cand.reason, "created_ts": cycle_ts},
                        )
                        sig_id, inserted_new = self.signal_repo.save_signal(semi_sig)
                        if inserted_new:
                            llm_dec_id = semi_sig.reason.get("llm_decision_id")
                            if llm_dec_id is not None and self.llm_service is not None:
                                self.llm_service.repo.attach_signal_id(int(llm_dec_id), sig_id)
                            note = (
                                self._advise_signal_note(semi_sig, sig_id, sig_df, ctx, cycle_ts)
                                if allow_advisor
                                else None
                            )
                            self.notifier.notify_signal(semi_sig, extra_note=note)
                            generated.append(semi_sig)
                        else:
                            skipped[item.symbol] = "duplicate_fingerprint"
                        continue

                    # Automated execution in PAPER or LIVE mode.
                    auto_sig = replace(
                        cand,
                        status=SignalStatus.NEW,
                        mode=self.mode,
                        suggested_size=size_res.qty,
                    )
                    sig_id, inserted_new = self.signal_repo.save_signal(auto_sig)
                    if not inserted_new:
                        skipped[item.symbol] = "duplicate_fingerprint"
                        continue

                    llm_dec_id = auto_sig.reason.get("llm_decision_id")
                    if llm_dec_id is not None and self.llm_service is not None:
                        self.llm_service.repo.attach_signal_id(int(llm_dec_id), sig_id)

                    generated.append(auto_sig)
                    note = (
                        self._advise_signal_note(auto_sig, sig_id, sig_df, ctx, cycle_ts)
                        if allow_advisor
                        else None
                    )
                    try:
                        pos = self.broker.open_long(
                            item.symbol,
                            sig_id,
                            size_res.qty,
                            auto_sig.entry,
                            auto_sig.stop,
                            auto_sig.tp1,
                            ts=cycle_ts,
                            idempotency_token=sig_id,
                        )
                        self.signal_repo.update_status(sig_id, SignalStatus.TAKEN)
                        opened.append(pos)
                        self.notifier.notify_signal(auto_sig, extra_note=note)
                    except LiveSafetyError as exc:
                        self._logger.error("Kesalahan kritis live pada %s: %s", item.symbol, exc)
                        errors.append((item.symbol, str(exc)))
                        break
                    except RiskViolationError as exc:
                        skipped[item.symbol] = str(exc)
                        self._logger.info("Eksekusi %s dibatalkan broker: %s", item.symbol, exc)
            except Exception as exc:
                self._logger.warning("Siklus eksekusi %s gagal: %s", item.symbol, exc)
                errors.append((item.symbol, str(exc)))

        equity = self.broker.get_equity(pos_summary.mark_prices)
        self.risk_manager.record_equity_snapshot(equity, self.broker.mode_name, now_ts=cycle_ts)
        resolved = self.outcome_tracker.update_pending_outcomes()
        self.base_repo.set_state("last_heartbeat_ts", str(cycle_ts))

        return ExecutionCycleResult(
            ts=cycle_ts,
            mode=self.mode.value,
            watchlist_size=len(scan_res.watchlist),
            signals_generated=generated,
            positions_opened=opened,
            positions_closed=pos_summary.closed_positions,
            partial_tp1_hits=pos_summary.partial_tp1_hits,
            pending_expired=expired_cnt,
            commands_processed=cmds_done,
            outcomes_resolved=resolved,
            equity=equity,
            halted=self.risk_manager.is_kill_switch_active(),
            skipped_reasons=skipped,
            errors=errors,
        )
