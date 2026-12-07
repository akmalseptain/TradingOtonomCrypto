"""End-to-end Signal mode cycle runner (scan, single/portfolio strategies, notify, outcomes)."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd

from src.core.clock import Clock, SystemClock, parse_timeframe_seconds
from src.core.config import (
    BotConfig,
    PortfolioStrategyConfig,
    SlotScannerFilter,
    bot_config_for_portfolio_slot,
    compute_frozen_config_hash,
)
from src.core.models import Mode, NotificationType, Signal
from src.data.cache import OHLCV_COLUMNS, OHLCVCache
from src.data.validator import drop_unclosed_candle
from src.exchange.client import ExchangeClient
from src.notify.service import NotificationService
from src.scanner.scanner import MarketScanner
from src.scanner.watchlist import WatchlistEntry
from src.storage.database import Database
from src.storage.repository import BaseRepository
from src.strategy import build_strategy
from src.strategy.base import Strategy, StrategyContext
from src.strategy.indicators import ema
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
    gap_detected_sec: int | None = None
    exchange_id: str = ""
    snapshots_saved: int = 0
    watchlist_symbols: list[str] = field(default_factory=list)
    portfolio_evaluated: int = 0
    btc_regime: str = "unknown"


def _classify_btc_regime(regime_df: pd.DataFrame | None) -> str:
    """Classify strictly closed regime bars as bullish/bearish/unknown using EMA50."""
    if regime_df is None or len(regime_df) < 50 or "close" not in regime_df.columns:
        return "unknown"
    work = regime_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    ema50 = ema(work["close"], 50)
    last_close = float(work["close"].iloc[-1])
    last_ema50 = float(ema50.iloc[-1])
    if not (math.isfinite(last_close) and math.isfinite(last_ema50)):
        return "unknown"
    return "bullish" if last_close > last_ema50 else "bearish"


def _watchlist_matches_filter(item: WatchlistEntry, sf: SlotScannerFilter | None) -> bool:
    """Check whether a watchlist candidate satisfies an optional per-slot stricter filter."""
    if sf is None:
        return True
    if sf.min_quote_volume_24h is not None and item.quote_vol_24h < sf.min_quote_volume_24h:
        return False
    if sf.min_change_24h_pct is not None and sf.min_vol_spike_x is not None:
        if item.change_24h_pct < sf.min_change_24h_pct and item.vol_ratio < sf.min_vol_spike_x:
            return False
    else:
        if sf.min_change_24h_pct is not None and item.change_24h_pct < sf.min_change_24h_pct:
            return False
        if sf.min_vol_spike_x is not None and item.vol_ratio < sf.min_vol_spike_x:
            return False
    if sf.max_spread_pct is not None and item.spread_pct > sf.max_spread_pct:
        return False
    return not (
        sf.min_depth_usdt_1pct is not None and item.depth_1pct_usdt < sf.min_depth_usdt_1pct
    )


class SignalModeRunner:
    """Coordinates scanner, single/portfolio strategy evaluation, notifications, and outcomes."""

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
        self._custom_strategy_injected = strategy is not None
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

    def _process_control_commands(self) -> None:
        """Apply STOP/RESUME commands queued via dashboard or CLI in signal mode."""
        pending = self.base_repo.fetch_pending_commands()
        stop_path = Path(self.config.paths.stop_file)
        for cmd in pending:
            cid = int(cmd["id"])
            action = str(cmd["command"]).upper()
            if action == "STOP":
                stop_path.parent.mkdir(parents=True, exist_ok=True)
                stop_path.write_text(f"STOPPED via command #{cid}\n", encoding="utf-8")
                self.base_repo.set_state("status", "STOPPED")
                self.base_repo.update_command_status(cid, "done")
                self._logger.warning("Command STOP #%d diterapkan pada mode signal.", cid)
            elif action == "RESUME":
                stop_path.unlink(missing_ok=True)
                self.base_repo.set_state("status", "RUNNING")
                self.base_repo.set_state("halt_reason", "")
                self.base_repo.update_command_status(cid, "done")
                self._logger.info("Command RESUME #%d diterapkan pada mode signal.", cid)

    def _is_stopped_or_halted(self) -> bool:
        if Path(self.config.paths.stop_file).exists():
            return True
        status = self.base_repo.get_state("status", "RUNNING")
        return status in {"STOPPED", "HALTED"}

    def _detect_and_record_gap(
        self,
        cycle_ts: int,
        *,
        monotonic_jump_sec: float | None = None,
    ) -> tuple[int | None, int | None]:
        """Detect real positive downtime/sleep gaps and persist a single audit record."""
        prev_raw = self.base_repo.get_state("last_signal_cycle_ts")
        wall_gap = max(0, cycle_ts - int(float(prev_raw))) if prev_raw is not None else 0
        mono_gap = (
            int(monotonic_jump_sec)
            if monotonic_jump_sec is not None and monotonic_jump_sec > 0
            else 0
        )
        gap_sec = max(wall_gap, mono_gap)
        threshold = max(3 * self.config.scanner.interval_min * 60, 900)
        if gap_sec <= threshold:
            return None, None

        prev_ts = int(float(prev_raw)) if prev_raw is not None else max(0, cycle_ts - gap_sec)
        gap_info = {"from_ts": prev_ts, "to_ts": cycle_ts, "gap_sec": gap_sec}
        self.base_repo.set_state("last_unmonitored_gap", json.dumps(gap_info, ensure_ascii=True))
        self.base_repo.record_downtime_gap(
            detected_ts=cycle_ts,
            prev_ts=prev_ts,
            gap_sec=gap_sec,
            mode=self.config.mode.value,
            note="Gap/sleep terdeteksi antar siklus signal; candle & outcome diisi ulang",
        )
        self._logger.warning(
            "Gap tidak terpantau terdeteksi (signal): %ds (%d -> %d). "
            "Mengisi ulang candle tertutup dan mengevaluasi outcome tertunda.",
            gap_sec,
            prev_ts,
            cycle_ts,
        )
        self.notifier.notify(
            NotificationType.INFO,
            "Gap / Sleep Terdeteksi (Mode Signal)",
            f"Bot sempat tidak aktif selama {gap_sec // 60} menit. "
            "Periode ditandai tidak terpantau, candle diisi ulang, dan outcome dievaluasi.",
            ts=cycle_ts,
        )
        return gap_sec, prev_ts

    def _fetch_closed_df(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        now_ms: int,
        *,
        backfill_from_ts: int | None = None,
    ) -> pd.DataFrame:
        tf_sec = parse_timeframe_seconds(timeframe)
        tf_ms = tf_sec * 1000
        collected: list[list[float | int]] = []

        # If a multi-bar downtime gap exceeds the default fetch window, paginate from prev_ts.
        if backfill_from_ts is not None and (now_ms // 1000 - backfill_from_ts) > limit * tf_sec:
            cursor_ms = max(0, backfill_from_ts - 65 * tf_sec) * 1000
            for _ in range(50):
                batch = self.exchange.fetch_ohlcv(
                    symbol, timeframe=timeframe, since=cursor_ms, limit=500
                )
                if not batch:
                    break
                collected.extend(batch)
                last_ts = max(int(r[0]) for r in batch)
                next_ts = last_ts + tf_ms
                if next_ts <= cursor_ms or last_ts + tf_ms > now_ms:
                    break
                cursor_ms = next_ts

            latest_closed_ts = max(
                (int(r[0]) for r in collected if int(r[0]) + tf_ms <= now_ms),
                default=0,
            )
            # Fallback to latest bars if exchange returned [] for a newer listing or 50-batch cap.
            if not collected or latest_closed_ts + 2 * tf_ms < now_ms:
                latest_raw = self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
                collected.extend(latest_raw)
        else:
            raw = self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
            collected.extend(raw)

        if collected:
            df = pd.DataFrame(collected, columns=list(OHLCV_COLUMNS))
            closed = drop_unclosed_candle(df, timeframe, now_ms)
            if len(closed) > 0:
                merged = self.cache.merge_and_save(
                    self.config.exchange_id, symbol, timeframe, closed
                )
                return drop_unclosed_candle(merged, timeframe, now_ms)

        cached = self.cache.load(self.config.exchange_id, symbol, timeframe)
        return (
            drop_unclosed_candle(cached, timeframe, now_ms)
            if len(cached) > 0
            else pd.DataFrame(columns=list(OHLCV_COLUMNS))
        )

    def _advise_signal_note(
        self,
        signal: Signal,
        signal_id: int,
        sig_df: pd.DataFrame,
        ctx: StrategyContext,
        slot_cfg: BotConfig,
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

            features = extract_signal_features(sig_df, ctx, slot_cfg)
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

    def _build_runtime_slots(
        self,
    ) -> list[tuple[PortfolioStrategyConfig, BotConfig, Strategy, bool]]:
        """Build (slot_meta, slot_cfg, strategy_instance, is_portfolio_mode) entries."""
        if self.config.portfolio and not self._custom_strategy_injected:
            entries: list[tuple[PortfolioStrategyConfig, BotConfig, Strategy, bool]] = []
            for slot in self.config.portfolio:
                if not slot.enabled:
                    continue
                slot_cfg = bot_config_for_portfolio_slot(self.config, slot)
                entries.append((slot, slot_cfg, build_strategy(slot_cfg), True))
            return entries

        single_id = self.strategy.name
        single_hash = compute_frozen_config_hash(
            strategy_id=single_id,
            universe_type="scanner_watchlist",
            fixed_symbols=(),
            strategy=self.config.strategy,
            exit_cfg=self.config.exit,
            risk=self.config.risk,
        )
        default_slot = PortfolioStrategyConfig(
            strategy_id=single_id,
            enabled=True,
            universe_type="scanner_watchlist",
            fixed_symbols=(),
            strategy=self.config.strategy,
            exit=self.config.exit,
            risk=self.config.risk,
            frozen_config_hash=single_hash,
        )
        return [(default_slot, self.config, self.strategy, False)]

    def run_once(self, *, monotonic_jump_sec: float | None = None) -> SignalCycleResult:
        cycle_ts = int(self.clock.now_ts())
        now_ms = cycle_ts * 1000
        errors: list[tuple[str, str]] = []
        skipped: dict[str, str] = {}
        generated: list[Signal] = []

        self.base_repo.set_state("active_mode", self.config.mode.value)
        self.base_repo.set_state("active_exchange_id", self.config.exchange_id)
        self._process_control_commands()

        gap_detected_sec, prev_cycle_ts = self._detect_and_record_gap(
            cycle_ts, monotonic_jump_sec=monotonic_jump_sec
        )

        if self._is_stopped_or_halted():
            resolved = self.outcome_tracker.update_pending_outcomes()
            self.base_repo.set_state("last_signal_cycle_ts", str(cycle_ts))
            self.base_repo.set_state("last_heartbeat_ts", str(cycle_ts))
            return SignalCycleResult(
                ts=cycle_ts,
                watchlist_size=0,
                signals_generated=[],
                outcomes_resolved=resolved,
                skipped_reasons={"bot": "halted_or_stopped"},
                errors=[],
                halted=True,
                gap_detected_sec=gap_detected_sec,
                exchange_id=self.config.exchange_id,
            )

        # Always collect 5-minute scanner snapshots + watchlist so Strategy A has full history.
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

        watchlist_by_symbol = {w.symbol: w for w in scan_res.watchlist}
        cycle_ohlcv: dict[tuple[str, str, int], pd.DataFrame] = {}

        def _get_ohlcv(sym: str, tf: str, limit: int) -> pd.DataFrame:
            key = (sym, tf, limit)
            if key not in cycle_ohlcv:
                cycle_ohlcv[key] = self._fetch_closed_df(
                    sym,
                    tf,
                    limit,
                    now_ms,
                    backfill_from_ts=prev_cycle_ts if gap_detected_sec is not None else None,
                )
            return cycle_ohlcv[key]

        slots = self._build_runtime_slots()
        self.base_repo.set_state("active_strategies", ",".join(s.strategy_id for s, *_ in slots))
        portfolio_evaluated = 0
        overall_btc_regime = "unknown"

        for slot, slot_cfg, slot_strategy, is_portfolio in slots:
            regime_df: pd.DataFrame | None = None
            if slot_cfg.strategy.regime_symbol:
                try:
                    regime_df = _get_ohlcv(
                        slot_cfg.strategy.regime_symbol,
                        slot_cfg.strategy.regime_tf,
                        100,
                    )
                except Exception as exc:
                    self._logger.warning(
                        "Gagal mengambil data rezim %s (%s) untuk %s: %s",
                        slot_cfg.strategy.regime_symbol,
                        slot_cfg.strategy.regime_tf,
                        slot.strategy_id,
                        exc,
                    )
            btc_regime_label = _classify_btc_regime(regime_df)
            if overall_btc_regime == "unknown" and btc_regime_label != "unknown":
                overall_btc_regime = btc_regime_label

            filtered_wl = [
                item.symbol
                for item in scan_res.watchlist
                if _watchlist_matches_filter(item, slot.scanner_filter)
            ]
            if slot.universe_type == "fixed":
                symbols = list(slot.fixed_symbols)
            elif slot.universe_type == "hybrid":
                symbols = list(filtered_wl)
                seen_syms = set(symbols)
                for fixed_sym in slot.fixed_symbols:
                    if fixed_sym not in seen_syms:
                        symbols.append(fixed_sym)
                        seen_syms.add(fixed_sym)
            else:
                symbols = filtered_wl

            scope_strategy_id = slot.strategy_id if is_portfolio else None

            for sym in symbols:
                skip_key = f"{slot.strategy_id}:{sym}" if is_portfolio else sym
                wl_item = watchlist_by_symbol.get(sym)
                try:
                    sig_df = _get_ohlcv(sym, slot_cfg.strategy.tf_signal, 200)
                    conf_df = _get_ohlcv(sym, slot_cfg.strategy.tf_confirm, 100)
                    ctx = StrategyContext(
                        symbol=sym,
                        timeframe=slot_cfg.strategy.tf_signal,
                        confirm_df=conf_df,
                        equity=equity,
                        mode=self.config.mode,
                        change_24h_pct=wl_item.change_24h_pct if wl_item else None,
                        scanner_score=wl_item.score if wl_item else None,
                        has_active_signal_or_position=(
                            self.signal_repo.has_active_signal_or_position(
                                sym, strategy_id=scope_strategy_id
                            )
                        ),
                        in_sl_cooldown=self.signal_repo.is_in_sl_cooldown(
                            sym,
                            slot_cfg.strategy.cooldown_after_sl_hours,
                            strategy_id=scope_strategy_id,
                        ),
                        regime_df=regime_df,
                    )
                    portfolio_evaluated += 1
                    signal, reason = slot_strategy.evaluate_with_reason(sig_df, ctx)
                    candidates: list[tuple[Signal, bool]] = []
                    if signal is not None:
                        candidates.append((signal, True))
                    if (
                        not is_portfolio
                        and self.llm_strategy is not None
                        and self.config.mode in {Mode.SIGNAL, Mode.PAPER}
                    ):
                        llm_sig, _ = self.llm_strategy.evaluate_with_reason(sig_df, ctx)
                        if llm_sig is not None:
                            candidates.append((llm_sig, False))

                    if not candidates:
                        skipped[skip_key] = reason
                        continue

                    for cand, allow_advisor in candidates:
                        eff_strategy_id = (
                            slot.strategy_id
                            if allow_advisor
                            else str(cand.reason.get("strategy") or "llm_strategy")
                        )
                        eff_fp = (
                            f"{eff_strategy_id}:{cand.fingerprint}"
                            if is_portfolio
                            else cand.fingerprint
                        )
                        tagged_reason = dict(cand.reason or {})
                        tagged_reason["strategy_id"] = eff_strategy_id
                        tagged_reason["frozen_config_hash"] = (
                            slot.frozen_config_hash if allow_advisor else ""
                        )
                        tagged_reason["btc_regime"] = btc_regime_label
                        tagged_reason.setdefault("timeframe", slot_cfg.strategy.tf_signal)
                        tagged = replace(
                            cand,
                            fingerprint=eff_fp,
                            strategy_id=eff_strategy_id,
                            frozen_config_hash=slot.frozen_config_hash if allow_advisor else "",
                            reason=tagged_reason,
                        )
                        sig_id, inserted_new = self.signal_repo.save_signal(tagged)
                        if inserted_new:
                            llm_dec_id = tagged.reason.get("llm_decision_id")
                            if llm_dec_id is not None and self.llm_service is not None:
                                self.llm_service.repo.attach_signal_id(int(llm_dec_id), sig_id)
                            extra_note = (
                                self._advise_signal_note(
                                    tagged, sig_id, sig_df, ctx, slot_cfg, cycle_ts
                                )
                                if allow_advisor
                                else None
                            )
                            self.notifier.notify_signal(tagged, extra_note=extra_note)
                            generated.append(tagged)
                            self._logger.info(
                                "Sinyal baru #%d [%s] %s entry=%.6g stop=%.6g tp1=%.6g",
                                sig_id,
                                tagged.strategy_id,
                                tagged.symbol,
                                tagged.entry,
                                tagged.stop,
                                tagged.tp1,
                            )
                        else:
                            skipped[skip_key] = "duplicate_fingerprint"
                except Exception as exc:
                    self._logger.warning(
                        "Evaluasi strategi [%s] %s gagal: %s", slot.strategy_id, sym, exc
                    )
                    errors.append((skip_key, str(exc)))

        resolved = self.outcome_tracker.update_pending_outcomes()
        self.base_repo.set_state("last_signal_cycle_ts", str(cycle_ts))
        self.base_repo.set_state("last_heartbeat_ts", str(cycle_ts))

        return SignalCycleResult(
            ts=cycle_ts,
            watchlist_size=len(scan_res.watchlist),
            signals_generated=generated,
            outcomes_resolved=resolved,
            skipped_reasons=skipped,
            errors=errors,
            halted=False,
            gap_detected_sec=gap_detected_sec,
            exchange_id=self.config.exchange_id,
            snapshots_saved=scan_res.snapshots_saved,
            watchlist_symbols=[item.symbol for item in scan_res.watchlist],
            portfolio_evaluated=portfolio_evaluated,
            btc_regime=overall_btc_regime,
        )
