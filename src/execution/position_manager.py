"""Position lifecycle manager: closed-bar Section 9 exits and sleep/downtime gap recovery."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field

import pandas as pd

from src.core.clock import Clock, SystemClock, parse_timeframe_seconds
from src.core.config import BotConfig
from src.core.models import NotificationType, Position, PositionStatus
from src.data.cache import OHLCV_COLUMNS, OHLCVCache
from src.data.validator import drop_unclosed_candle
from src.exchange.client import ExchangeClient
from src.execution.broker import Broker
from src.execution.repository import ExecutionRepository
from src.notify.service import NotificationService
from src.risk.manager import RiskManager
from src.storage.database import Database
from src.storage.repository import BaseRepository
from src.strategy.indicators import donchian_low_prior, rolling_volume_mean_prior


@dataclass(frozen=True)
class PositionUpdateSummary:
    """Result of evaluating all open positions or recovering from a downtime gap."""

    checked_positions: int = 0
    closed_positions: int = 0
    partial_tp1_hits: int = 0
    halted: bool = False
    gap_detected_sec: int | None = None
    mark_prices: dict[str, float] = field(default_factory=dict)
    errors: list[tuple[str, str]] = field(default_factory=list)


class PositionManager:
    """Monitors active positions on closed candles and replays missed bars after sleep/downtime."""

    def __init__(
        self,
        config: BotConfig,
        exchange: ExchangeClient,
        cache: OHLCVCache,
        broker: Broker,
        db: Database,
        risk_manager: RiskManager,
        notifier: NotificationService,
        *,
        clock: Clock | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.exchange = exchange
        self.cache = cache
        self.broker = broker
        self.db = db
        self.risk_manager = risk_manager
        self.notifier = notifier
        self.clock: Clock = clock if clock is not None else SystemClock()
        self._logger = logger or logging.getLogger("trading_bot.position_manager")
        self.base_repo = BaseRepository(db, clock=self.clock)
        self.exec_repo = ExecutionRepository(db, clock=self.clock)

    def _fetch_closed_bars(
        self, symbol: str, *, since_ms: int | None = None, now_ms: int
    ) -> pd.DataFrame:
        tf = self.config.strategy.tf_signal
        tf_ms = parse_timeframe_seconds(tf) * 1000
        collected: list[list[float | int]] = []

        if since_ms is None:
            raw = self.exchange.fetch_ohlcv(symbol, timeframe=tf, limit=200)
            collected.extend(raw)
        else:
            cursor_ms = int(since_ms)
            for _ in range(50):
                batch = self.exchange.fetch_ohlcv(symbol, timeframe=tf, since=cursor_ms, limit=500)
                if not batch:
                    break
                collected.extend(batch)
                last_ts = int(batch[-1][0])
                next_ts = last_ts + tf_ms
                if next_ts <= cursor_ms or last_ts + tf_ms > now_ms:
                    break
                cursor_ms = next_ts

        if collected:
            fresh_df = pd.DataFrame(collected, columns=list(OHLCV_COLUMNS))
            closed = drop_unclosed_candle(fresh_df, tf, now_ms)
            if len(closed) > 0:
                merged = self.cache.merge_and_save(self.config.exchange_id, symbol, tf, closed)
                return drop_unclosed_candle(merged, tf, now_ms)

        cached = self.cache.load(self.config.exchange_id, symbol, tf)
        if len(cached) > 0:
            return drop_unclosed_candle(cached, tf, now_ms)
        return pd.DataFrame(columns=list(OHLCV_COLUMNS))

    def recover_from_downtime(self, *, now_ts: int | None = None) -> PositionUpdateSummary:
        """Detect laptop sleep or downtime gap, backfill missed candles, and replay exits."""
        ref_now = int(self.clock.now_ts()) if now_ts is None else int(now_ts)
        prev_raw = self.base_repo.get_state("last_heartbeat_ts")
        if prev_raw is None:
            self.base_repo.set_state("last_heartbeat_ts", str(ref_now))
            return PositionUpdateSummary()

        prev_hb = int(float(prev_raw))
        gap_sec = max(0, ref_now - prev_hb)
        tf_sec = parse_timeframe_seconds(self.config.strategy.tf_signal)
        threshold = max(2 * self.config.scanner.interval_min * 60, tf_sec)
        if gap_sec <= threshold:
            return PositionUpdateSummary()

        gap_info = {"from_ts": prev_hb, "to_ts": ref_now, "gap_sec": gap_sec}
        self.base_repo.set_state("last_unmonitored_gap", json.dumps(gap_info, ensure_ascii=True))
        self.base_repo.record_downtime_gap(
            detected_ts=ref_now,
            prev_ts=prev_hb,
            gap_sec=gap_sec,
            mode=self.broker.mode_name,
            note="Pemulihan gap/sleep pada PositionManager",
        )
        self._logger.warning(
            "Gap tidak terpantau terdeteksi: %ds (%d -> %d). Menjalankan backfill posisi terbuka.",
            gap_sec,
            prev_hb,
            ref_now,
        )
        self.notifier.notify(
            NotificationType.INFO,
            "Pemulihan Gap / Sleep Laptop",
            f"Bot sempat berhenti/sleep selama {gap_sec // 60} menit. "
            "Memeriksa ulang candle tertutup untuk posisi terbuka.",
            ts=ref_now,
        )

        lookback_bars = max(25, self.config.exit.donchian_exit_len + 5)
        since_ms = max(0, prev_hb - lookback_bars * tf_sec) * 1000
        return self.update_open_positions(now_ts=ref_now, since_ms=since_ms, gap_sec=gap_sec)

    def _sync_exchange_if_supported(self, pos: Position, now_ts: int) -> bool:
        """Let LiveBroker sync exchange-side SL fills before local candle evaluation."""
        sync_fn = getattr(self.broker, "sync_open_position", None)
        if not callable(sync_fn):
            return False
        synced_trade = sync_fn(pos, now_ts=now_ts)
        if synced_trade is None:
            return False
        equity = self.broker.get_equity()
        self.risk_manager.record_trade_outcome(
            synced_trade.exit_reason,
            synced_trade.pnl_net,
            equity,
            self.broker.mode_name,
            now_ts=now_ts,
        )
        ntype = NotificationType.SL if synced_trade.pnl_net < 0 else NotificationType.TP_FINAL
        self.notifier.notify(
            ntype,
            f"SL Exchange Terisi: {pos.symbol}",
            f"{pos.symbol} tertutup di exchange ({synced_trade.exit_reason}), "
            f"PnL bersih={synced_trade.pnl_net:+.2f} USDT",
            ts=now_ts,
        )
        return True

    def update_open_positions(
        self,
        *,
        now_ts: int | None = None,
        since_ms: int | None = None,
        gap_sec: int | None = None,
    ) -> PositionUpdateSummary:
        """Evaluate all open positions against closed signal candles."""
        ref_now = int(self.clock.now_ts()) if now_ts is None else int(now_ts)
        now_ms = ref_now * 1000
        tf = self.config.strategy.tf_signal
        tf_ms = parse_timeframe_seconds(tf) * 1000

        open_positions = self.exec_repo.get_open_positions(mode=self.broker.mode_name)
        mark_prices: dict[str, float] = {}
        errors: list[tuple[str, str]] = []
        closed_count = 0
        tp1_hits = 0
        halted = False

        fee_rate = self.config.costs.fee_pct / 100.0
        slip_rate = (self.config.costs.slippage_pct / 100.0) if not self.broker.is_live else 0.0
        ecfg = self.config.exit

        for pos in open_positions:
            try:
                if self._sync_exchange_if_supported(pos, ref_now):
                    closed_count += 1
                    continue

                closed_df = self._fetch_closed_bars(pos.symbol, since_ms=since_ms, now_ms=now_ms)
                if len(closed_df) == 0:
                    continue

                mark_prices[pos.symbol] = float(closed_df["close"].iloc[-1])
                vol_avg = rolling_volume_mean_prior(closed_df["volume"], 20).to_numpy()
                don_low = (
                    donchian_low_prior(closed_df["low"], ecfg.donchian_exit_len).to_numpy()
                    if ecfg.donchian_exit_len >= 2
                    else None
                )
                last_eval_close_ms = int(
                    pos.trailing_state.get("last_eval_close_ms", pos.opened_ts * 1000)
                )

                for i in range(len(closed_df)):
                    bar_open_ms = int(closed_df["timestamp"].iloc[i])
                    bar_close_ms = bar_open_ms + tf_ms
                    if bar_close_ms <= last_eval_close_ms:
                        continue

                    bar_close_sec = bar_close_ms // 1000
                    open_p = float(closed_df["open"].iloc[i])
                    high_p = float(closed_df["high"].iloc[i])
                    low_p = float(closed_df["low"].iloc[i])
                    close_p = float(closed_df["close"].iloc[i])
                    vol_p = float(closed_df["volume"].iloc[i])
                    v_avg = float(vol_avg[i])

                    st = pos.trailing_state
                    st["last_eval_close_ms"] = bar_close_ms
                    mfe_now = ((high_p - pos.entry) / pos.entry) * 100.0
                    mae_now = ((low_p - pos.entry) / pos.entry) * 100.0
                    st["mfe_pct"] = max(float(st.get("mfe_pct", 0.0)), mfe_now)
                    st["mae_pct"] = min(float(st.get("mae_pct", 0.0)), mae_now)

                    # Priority 1: Conservative SL checked before TP1 on the same candle.
                    if low_p <= pos.stop:
                        raw_exit = min(open_p, pos.stop)
                        initial_stop = float(st.get("initial_stop", pos.stop))
                        reason = (
                            "trailing_stop"
                            if st.get("tp1_hit") and pos.stop > initial_stop
                            else "stop_loss"
                        )
                        res = self.broker.close_full(pos, raw_exit, reason, ts=bar_close_sec)
                        mark_prices[pos.symbol] = close_p
                        equity = self.broker.get_equity(mark_prices)
                        if self.risk_manager.record_trade_outcome(
                            reason, res.pnl_net, equity, self.broker.mode_name, now_ts=bar_close_sec
                        ):
                            halted = True
                        ntype = (
                            NotificationType.TP_FINAL
                            if reason == "trailing_stop" and res.pnl_net >= 0
                            else NotificationType.SL
                        )
                        self.notifier.notify(
                            ntype,
                            f"{reason.upper()} {pos.symbol}",
                            f"{pos.symbol} keluar @ {res.fill_price:.6g} ({reason}), "
                            f"PnL={res.pnl_net:+.2f} USDT",
                            ts=bar_close_sec,
                        )
                        closed_count += 1
                        break

                    if don_low is not None:
                        dl_val = float(don_low[i])
                        if math.isfinite(dl_val) and close_p < dl_val:
                            res = self.broker.close_full(
                                pos, close_p, "donchian_exit", ts=bar_close_sec
                            )
                            mark_prices[pos.symbol] = close_p
                            equity = self.broker.get_equity(mark_prices)
                            if self.risk_manager.record_trade_outcome(
                                "donchian_exit",
                                res.pnl_net,
                                equity,
                                self.broker.mode_name,
                                now_ts=bar_close_sec,
                            ):
                                halted = True
                            ntype = (
                                NotificationType.TP_FINAL
                                if res.pnl_net >= 0
                                else NotificationType.SL
                            )
                            self.notifier.notify(
                                ntype,
                                f"DONCHIAN EXIT {pos.symbol}",
                                f"{pos.symbol} keluar @ {res.fill_price:.6g} (donchian_exit), "
                                f"PnL={res.pnl_net:+.2f} USDT",
                                ts=bar_close_sec,
                            )
                            closed_count += 1
                            break
                        continue

                    # Priority 2: Partial TP1 + move stop to breakeven (+ roundtrip cost).
                    if not st.get("tp1_hit") and high_p >= pos.tp1:
                        initial_qty = float(st.get("initial_qty", pos.qty))
                        tp_qty = min(pos.qty, initial_qty * ecfg.tp1_fraction)
                        raw_tp = max(open_p, pos.tp1) if open_p >= pos.tp1 else pos.tp1
                        be_stop = max(
                            pos.stop,
                            pos.entry * (1.0 + 2.0 * (fee_rate + slip_rate)),
                        )
                        res = self.broker.close_partial(
                            pos, tp_qty, raw_tp, "tp1_full", be_stop, ts=bar_close_sec
                        )
                        tp1_hits += 1
                        self.notifier.notify(
                            NotificationType.TP1,
                            f"TP1 {pos.symbol}",
                            f"{pos.symbol} TP1 jual {res.filled_qty:.6g} @ {res.fill_price:.6g}, "
                            f"SL naik ke BE {pos.stop:.6g}",
                            ts=bar_close_sec,
                        )
                        if pos.status == PositionStatus.CLOSED and res.trade is not None:
                            equity = self.broker.get_equity(mark_prices)
                            if self.risk_manager.record_trade_outcome(
                                "tp1_full",
                                res.trade.pnl_net,
                                equity,
                                self.broker.mode_name,
                                now_ts=bar_close_sec,
                            ):
                                halted = True
                            closed_count += 1
                            break

                    # Priority 3: Monotonic trailing stop after TP1.
                    if st.get("tp1_hit"):
                        hh = max(float(st.get("highest_high", pos.entry)), high_p)
                        st["highest_high"] = hh
                        trail_stop = hh * (1.0 - ecfg.trailing_pct / 100.0)
                        if trail_stop > pos.stop:
                            self.broker.update_stop_loss(pos, trail_stop, ts=bar_close_sec)

                    # Priority 4: Time stop.
                    elapsed_h = (bar_close_sec - pos.opened_ts) / 3600.0
                    unreal_pct = ((close_p - pos.entry) / pos.entry) * 100.0
                    if (
                        elapsed_h >= ecfg.time_stop_hours
                        and unreal_pct < ecfg.time_stop_min_gain_pct
                    ):
                        res = self.broker.close_full(pos, close_p, "time_stop", ts=bar_close_sec)
                        mark_prices[pos.symbol] = close_p
                        equity = self.broker.get_equity(mark_prices)
                        if self.risk_manager.record_trade_outcome(
                            "time_stop",
                            res.pnl_net,
                            equity,
                            self.broker.mode_name,
                            now_ts=bar_close_sec,
                        ):
                            halted = True
                        ntype = (
                            NotificationType.TP_FINAL if res.pnl_net >= 0 else NotificationType.SL
                        )
                        self.notifier.notify(
                            ntype,
                            f"Time Stop {pos.symbol}",
                            f"{pos.symbol} keluar setelah {elapsed_h:.1f}h @ {res.fill_price:.6g}, "
                            f"PnL={res.pnl_net:+.2f} USDT",
                            ts=bar_close_sec,
                        )
                        closed_count += 1
                        break

                    # Priority 5: Emergency red volume spike.
                    if (
                        close_p < open_p
                        and math.isfinite(v_avg)
                        and v_avg > 0
                        and vol_p >= ecfg.emergency_vol_x * v_avg
                    ):
                        res = self.broker.close_full(
                            pos, close_p, "emergency_volume", ts=bar_close_sec
                        )
                        mark_prices[pos.symbol] = close_p
                        equity = self.broker.get_equity(mark_prices)
                        if self.risk_manager.record_trade_outcome(
                            "emergency_volume",
                            res.pnl_net,
                            equity,
                            self.broker.mode_name,
                            now_ts=bar_close_sec,
                        ):
                            halted = True
                        self.notifier.notify(
                            NotificationType.EMERGENCY_EXIT,
                            f"Emergency Exit {pos.symbol}",
                            f"{pos.symbol} volume merah ekstrem @ {res.fill_price:.6g}, "
                            f"PnL={res.pnl_net:+.2f} USDT",
                            ts=bar_close_sec,
                        )
                        closed_count += 1
                        break

                if pos.status != PositionStatus.CLOSED:
                    self.exec_repo.update_position(pos)
            except Exception as exc:
                self._logger.warning("Gagal update posisi %s (#%s): %s", pos.symbol, pos.id, exc)
                self.base_repo.record_error("position_manager", f"{pos.symbol}: {exc}")
                errors.append((pos.symbol, str(exc)))

        return PositionUpdateSummary(
            checked_positions=len(open_positions),
            closed_positions=closed_count,
            partial_tp1_hits=tp1_hits,
            halted=halted,
            gap_detected_sec=gap_sec,
            mark_prices=mark_prices,
            errors=errors,
        )
