"""End-to-end Signal mode cycle runner (scan -> strategy -> notify -> outcome tracker)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.core.clock import Clock, SystemClock
from src.core.config import BotConfig
from src.core.models import Mode, NotificationType, Signal
from src.data.cache import OHLCV_COLUMNS, OHLCVCache
from src.data.validator import drop_unclosed_candle
from src.exchange.client import ExchangeClient
from src.notify.service import NotificationService
from src.scanner.scanner import MarketScanner
from src.storage.database import Database
from src.storage.repository import BaseRepository
from src.strategy import build_strategy
from src.strategy.base import Strategy, StrategyContext
from src.tracker.outcomes import SignalOutcomeTracker
from src.tracker.repository import SignalRepository


@dataclass(frozen=True)
class SignalCycleResult:
    """Summary of one signal-mode evaluation cycle."""

    ts: int
    watchlist_size: int
    signals_generated: list[Signal] = field(default_factory=list)
    outcomes_resolved: int = 0
    skipped_reasons: dict[str, str] = field(default_factory=dict)
    errors: list[tuple[str, str]] = field(default_factory=list)
    halted: bool = False


class SignalModeRunner:
    """Coordinates scanner, strategy evaluation, notifications, and outcome tracking."""

    def __init__(
        self,
        config: BotConfig,
        exchange: ExchangeClient,
        db: Database,
        cache: OHLCVCache,
        *,
        strategy: Strategy | None = None,
        notifier: NotificationService | None = None,
        clock: Clock | None = None,
        llm_service: Any = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.exchange = exchange
        self.db = db
        self.cache = cache
        self.clock: Clock = clock if clock is not None else SystemClock()
        self._logger = logger or logging.getLogger("trading_bot.signal_runner")
        self.base_repo = BaseRepository(db, clock=self.clock)
        self.signal_repo = SignalRepository(db, clock=self.clock)
        self.scanner = MarketScanner(config, exchange, db, clock=self.clock, logger=self._logger)
        self.strategy: Strategy = strategy if strategy is not None else build_strategy(config)
        self.notifier = (
            notifier
            if notifier is not None
            else NotificationService(db, config, clock=self.clock, logger=self._logger)
        )
        self.outcome_tracker = SignalOutcomeTracker(
            config, db, exchange, cache, clock=self.clock, logger=self._logger
        )
        self.llm_service: Any = llm_service
        self.llm_strategy: Strategy | None = None
        if config.llm.enabled:
            try:
                from src.llm import LLMStrategy, build_llm_runtime

                if self.llm_service is None:
                    self.llm_service, self.llm_strategy = build_llm_runtime(
                        config, db, clock=self.clock, logger=self._logger
                    )
                elif self.llm_service.active and config.llm.role == "strategy":
                    self.llm_strategy = LLMStrategy(config, self.llm_service)
            except ImportError as exc:
                self._logger.warning(
                    "llm.enabled=true namun dependency opsional LLM belum terpasang (%s).",
                    exc,
                )

    def _is_stopped_or_halted(self) -> bool:
        if Path(self.config.paths.stop_file).exists():
            return True
        status = self.base_repo.get_state("status", "RUNNING")
        return status in {"STOPPED", "HALTED"}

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

    def run_once(self) -> SignalCycleResult:
        cycle_ts = int(self.clock.now_ts())
        now_ms = cycle_ts * 1000
        errors: list[tuple[str, str]] = []
        skipped: dict[str, str] = {}
        generated: list[Signal] = []

        if self._is_stopped_or_halted():
            resolved = self.outcome_tracker.update_pending_outcomes()
            self.base_repo.set_state("last_signal_cycle_ts", str(cycle_ts))
            return SignalCycleResult(
                ts=cycle_ts,
                watchlist_size=0,
                signals_generated=[],
                outcomes_resolved=resolved,
                skipped_reasons={"bot": "halted_or_stopped"},
                errors=[],
                halted=True,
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

        equity_raw = self.base_repo.get_state("equity")
        equity = float(equity_raw) if equity_raw is not None else self.config.starting_equity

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
                conf_df = self._fetch_closed_df(
                    item.symbol, self.config.strategy.tf_confirm, 100, now_ms
                )
                ctx = StrategyContext(
                    symbol=item.symbol,
                    timeframe=self.config.strategy.tf_signal,
                    confirm_df=conf_df,
                    equity=equity,
                    mode=self.config.mode,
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
                if self.llm_strategy is not None and self.config.mode in {
                    Mode.SIGNAL,
                    Mode.PAPER,
                }:
                    llm_sig, _ = self.llm_strategy.evaluate_with_reason(sig_df, ctx)
                    if llm_sig is not None:
                        candidates.append((llm_sig, False))

                if not candidates:
                    skipped[item.symbol] = reason
                    continue

                for cand, allow_advisor in candidates:
                    sig_id, inserted_new = self.signal_repo.save_signal(cand)
                    if inserted_new:
                        llm_dec_id = cand.reason.get("llm_decision_id")
                        if llm_dec_id is not None and self.llm_service is not None:
                            self.llm_service.repo.attach_signal_id(int(llm_dec_id), sig_id)
                        extra_note = (
                            self._advise_signal_note(cand, sig_id, sig_df, ctx, cycle_ts)
                            if allow_advisor
                            else None
                        )
                        self.notifier.notify_signal(cand, extra_note=extra_note)
                        generated.append(cand)
                        self._logger.info(
                            "Sinyal baru #%d %s entry=%.6g stop=%.6g tp1=%.6g",
                            sig_id,
                            cand.symbol,
                            cand.entry,
                            cand.stop,
                            cand.tp1,
                        )
                    else:
                        skipped[item.symbol] = "duplicate_fingerprint"
            except Exception as exc:
                self._logger.warning("Evaluasi strategi %s gagal: %s", item.symbol, exc)
                errors.append((item.symbol, str(exc)))

        resolved = self.outcome_tracker.update_pending_outcomes()
        self.base_repo.set_state("last_signal_cycle_ts", str(cycle_ts))

        return SignalCycleResult(
            ts=cycle_ts,
            watchlist_size=len(scan_res.watchlist),
            signals_generated=generated,
            outcomes_resolved=resolved,
            skipped_reasons=skipped,
            errors=errors,
            halted=False,
        )
