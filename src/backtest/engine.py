"""Chronological no-lookahead backtest engine supporting Mode 1 (pairs) and Mode 2 (snapshots)."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.backtest.metrics import compute_backtest_metrics
from src.backtest.models import BacktestResult, BacktestTrade
from src.core.config import BotConfig
from src.core.models import Mode
from src.data.snapshot_collector import SnapshotCollector
from src.storage.database import Database
from src.strategy.base import StrategyContext
from src.strategy.intraday_momentum import (
    PrecomputedIntradayMomentumData,
    evaluate_intraday_momentum_at_index,
    precompute_intraday_momentum_data,
)
from src.strategy.three_phase import (
    PrecomputedThreePhaseData,
    evaluate_three_phase_at_index,
    precompute_three_phase_data,
)
from src.strategy.trend_breakout import (
    PrecomputedTrendBreakoutData,
    evaluate_trend_breakout_at_index,
    precompute_trend_breakout_data,
)


@dataclass
class _OpenPos:
    symbol: str
    entry_ts: int
    entry_price: float
    initial_stop: float
    current_stop: float
    tp1: float
    qty_initial: float
    qty_remaining: float
    notional_entry: float
    entry_fee: float
    entry_slippage_cost: float
    highest_high: float
    tp1_hit: bool = False
    realized_proceeds: float = 0.0
    total_exit_fees: float = 0.0
    exit_slippage_cost: float = 0.0
    weighted_exit_num: float = 0.0
    mfe_pct: float = 0.0
    mae_pct: float = 0.0


@dataclass(frozen=True)
class _PendingEntry:
    symbol: str
    open_ts_ms: int
    stop: float
    tp1: float


class BacktestEngine:
    """Realistic spot backtest engine with conservative intrabar exits, fees, and slippage."""

    def __init__(self, config: BotConfig, *, sl_buffer_pct: float = 0.002) -> None:
        self.config = config
        self.sl_buffer_pct = max(0.0, float(sl_buffer_pct))

    def _compute_buy_and_hold(
        self,
        prepared: dict[str, PrecomputedThreePhaseData | PrecomputedTrendBreakoutData],
        start_ms: int | None,
        end_ms: int | None,
    ) -> float | None:
        returns: list[float] = []
        for data in prepared.values():
            mask = np.ones(len(data.timestamps), dtype=bool)
            if start_ms is not None:
                mask &= data.timestamps >= start_ms
            if end_ms is not None:
                mask &= data.timestamps <= end_ms
            idx = np.flatnonzero(mask)
            if len(idx) >= 2:
                first_open = float(data.opens[idx[0]])
                last_close = float(data.closes[idx[-1]])
                if first_open > 0:
                    returns.append(((last_close - first_open) / first_open) * 100.0)
        return float(np.mean(returns)) if returns else None

    def run_pairs(
        self,
        ohlcv_15m: dict[str, pd.DataFrame],
        ohlcv_1h: dict[str, pd.DataFrame],
        *,
        start_ts: int | None = None,
        end_ts: int | None = None,
        allowed_symbols_by_ts: dict[int, set[str]] | None = None,
        snapshot_times: list[int] | None = None,
        snapshot_map: dict[int, set[str]] | None = None,
        snapshot_ttl_sec: int = 900,
        mode_label: str = "pairs",
        notes: list[str] | None = None,
        regime_df: pd.DataFrame | None = None,
    ) -> BacktestResult:
        prepared: dict[
            str,
            PrecomputedThreePhaseData
            | PrecomputedTrendBreakoutData
            | PrecomputedIntradayMomentumData,
        ] = {}
        index_by_symbol: dict[str, dict[int, int]] = {}
        all_bar_ts_set: set[int] = set()
        strat_name = self.config.strategy.name

        start_ms = start_ts * 1000 if start_ts is not None else None
        end_ms = end_ts * 1000 if end_ts is not None else None

        for symbol, sig_df in sorted(ohlcv_15m.items()):
            conf_df = ohlcv_1h.get(symbol, pd.DataFrame())
            if sig_df is None or len(sig_df) == 0 or conf_df is None or len(conf_df) == 0:
                continue
            pre: (
                PrecomputedThreePhaseData
                | PrecomputedTrendBreakoutData
                | PrecomputedIntradayMomentumData
            )
            if strat_name == "trend_breakout":
                pre = precompute_trend_breakout_data(
                    sig_df, conf_df, self.config, regime_df=regime_df
                )
            elif strat_name == "intraday_momentum":
                pre = precompute_intraday_momentum_data(
                    sig_df, conf_df, self.config, regime_df=regime_df
                )
            else:
                pre = precompute_three_phase_data(sig_df, conf_df, self.config, regime_df=regime_df)
            prepared[symbol] = pre
            ts_map: dict[int, int] = {}
            for i, bar_ts in enumerate(pre.timestamps):
                ts_int = int(bar_ts)
                ts_map[ts_int] = i
                if (start_ms is None or ts_int >= start_ms) and (
                    end_ms is None or ts_int <= end_ms
                ):
                    all_bar_ts_set.add(ts_int)
            index_by_symbol[symbol] = ts_map

        sorted_bars = sorted(all_bar_ts_set)
        starting_equity = float(self.config.starting_equity)

        if not sorted_bars or not prepared:
            empty_eq = pd.DataFrame(columns=["ts", "equity", "drawdown_pct"])
            metrics, warnings = compute_backtest_metrics(
                [],
                empty_eq,
                starting_equity=starting_equity,
                start_ts=start_ts or 0,
                end_ts=end_ts or 0,
            )
            return BacktestResult(
                mode=mode_label,
                symbols=sorted(ohlcv_15m.keys()),
                start_ts=start_ts or 0,
                end_ts=end_ts or 0,
                starting_equity=starting_equity,
                final_equity=starting_equity,
                trades=[],
                equity_curve=empty_eq,
                metrics=metrics,
                warnings=warnings,
                notes=list(notes or []),
            )

        fee_rate = self.config.costs.fee_pct / 100.0
        slip_rate = self.config.costs.slippage_pct / 100.0
        ecfg = self.config.exit
        rcfg = self.config.risk
        scfg = self.config.strategy

        cash = starting_equity
        peak_equity = starting_equity
        open_positions: dict[str, _OpenPos] = {}
        pending_entries: list[_PendingEntry] = []
        sl_cooldown_until: dict[str, int] = {}
        last_known_close: dict[str, float] = {}
        closed_trades: list[BacktestTrade] = []
        eq_rows: list[dict[str, float | int]] = []
        exposure_bars = 0

        def _mark_to_market() -> float:
            pos_val = sum(
                pos.qty_remaining * last_known_close.get(pos.symbol, pos.entry_price)
                for pos in open_positions.values()
            )
            return cash + pos_val

        def _finalize_trade(pos: _OpenPos, exit_ts_sec: int, exit_reason: str) -> None:
            total_exit_qty = pos.qty_initial - pos.qty_remaining
            avg_exit_price = (
                pos.weighted_exit_num / total_exit_qty if total_exit_qty > 0 else pos.entry_price
            )
            pnl_gross = pos.realized_proceeds - pos.notional_entry
            fee_total = pos.entry_fee + pos.total_exit_fees
            pnl_net = pnl_gross - fee_total
            initial_risk = max(1e-12, (pos.entry_price - pos.initial_stop) * pos.qty_initial)
            r_mult = pnl_net / initial_risk
            closed_trades.append(
                BacktestTrade(
                    symbol=pos.symbol,
                    entry_ts=pos.entry_ts,
                    exit_ts=exit_ts_sec,
                    entry_price=round(pos.entry_price, 8),
                    exit_price=round(avg_exit_price, 8),
                    qty=round(pos.qty_initial, 8),
                    notional_entry=round(pos.notional_entry, 4),
                    pnl_gross=round(pnl_gross, 4),
                    pnl_net=round(pnl_net, 4),
                    fee_total=round(fee_total, 4),
                    slippage_cost=round(pos.entry_slippage_cost + pos.exit_slippage_cost, 4),
                    r_multiple=round(r_mult, 4),
                    duration_sec=max(0, exit_ts_sec - pos.entry_ts),
                    mfe_pct=round(pos.mfe_pct, 4),
                    mae_pct=round(pos.mae_pct, 4),
                    exit_reason=exit_reason,
                    tp1_hit=pos.tp1_hit,
                    initial_stop=round(pos.initial_stop, 8),
                )
            )

        for bar_ts_ms in sorted_bars:
            bar_open_sec = bar_ts_ms // 1000

            # 1. Execute pending entries scheduled for this bar's open.
            next_pending: list[_PendingEntry] = []
            for pend in pending_entries:
                if pend.open_ts_ms != bar_ts_ms:
                    if pend.open_ts_ms > bar_ts_ms:
                        next_pending.append(pend)
                    continue
                if len(open_positions) >= rcfg.max_positions or pend.symbol in open_positions:
                    continue
                cooldown_end = sl_cooldown_until.get(pend.symbol, 0)
                if bar_open_sec < cooldown_end:
                    continue
                idx = index_by_symbol[pend.symbol].get(bar_ts_ms)
                if idx is None:
                    continue
                data = prepared[pend.symbol]
                raw_open = float(data.opens[idx])
                if raw_open <= 0 or not math.isfinite(raw_open):
                    continue

                entry_fill = raw_open * (1.0 + slip_rate)
                if pend.stop <= 0 or pend.stop >= entry_fill:
                    continue
                sl_dist_pct = ((entry_fill - pend.stop) / entry_fill) * 100.0
                if scfg.sl_min_pct > 0 and sl_dist_pct + 1e-9 < scfg.sl_min_pct:
                    continue
                if sl_dist_pct - 1e-9 > ecfg.sl_max_pct:
                    continue

                tp1_price = entry_fill * (1.0 + ecfg.tp1_pct / 100.0)
                rr = (tp1_price - entry_fill) / (entry_fill - pend.stop)
                if ecfg.donchian_exit_len == 0 and rr < 1.5:
                    continue

                curr_equity = _mark_to_market()
                risk_usdt = max(0.0, curr_equity) * (rcfg.risk_per_trade_pct / 100.0)
                raw_qty = risk_usdt / (entry_fill - pend.stop)
                max_exp_qty = (curr_equity * (rcfg.max_exposure_per_coin_pct / 100.0)) / entry_fill
                max_cash_qty = cash / (entry_fill * (1.0 + fee_rate)) if cash > 0 else 0.0
                qty = min(raw_qty, max_exp_qty, max_cash_qty)
                if qty <= 0 or qty * entry_fill <= 0:
                    continue

                notional = qty * entry_fill
                entry_fee = notional * fee_rate
                cash -= notional + entry_fee
                slip_cost = qty * (entry_fill - raw_open)
                open_positions[pend.symbol] = _OpenPos(
                    symbol=pend.symbol,
                    entry_ts=bar_open_sec,
                    entry_price=entry_fill,
                    initial_stop=pend.stop,
                    current_stop=pend.stop,
                    tp1=tp1_price,
                    qty_initial=qty,
                    qty_remaining=qty,
                    notional_entry=notional,
                    entry_fee=entry_fee,
                    entry_slippage_cost=slip_cost,
                    highest_high=entry_fill,
                )
            pending_entries = next_pending

            # Update latest close values for symbols present on this bar.
            for sym, idx_map in index_by_symbol.items():
                idx = idx_map.get(bar_ts_ms)
                if idx is not None:
                    last_known_close[sym] = float(prepared[sym].closes[idx])

            # 2. Evaluate conservative intrabar exits for open positions.
            to_close: list[tuple[str, int, str]] = []
            for sym, pos in open_positions.items():
                idx = index_by_symbol[sym].get(bar_ts_ms)
                if idx is None:
                    continue
                data = prepared[sym]
                bar_close_sec = (bar_ts_ms + data.tf_signal_ms) // 1000
                open_p = float(data.opens[idx])
                high_p = float(data.highs[idx])
                low_p = float(data.lows[idx])
                close_p = float(data.closes[idx])
                vol_p = float(data.vols[idx])
                vol_avg = float(data.vol_avg20[idx])

                mfe_now = ((high_p - pos.entry_price) / pos.entry_price) * 100.0
                mae_now = ((low_p - pos.entry_price) / pos.entry_price) * 100.0
                pos.mfe_pct = max(pos.mfe_pct, mfe_now)
                pos.mae_pct = min(pos.mae_pct, mae_now)

                # Priority 1: Stop loss (evaluated before TP1/trailing on the same candle).
                if low_p <= pos.current_stop:
                    raw_exit = min(open_p, pos.current_stop)
                    exit_fill = raw_exit * (1.0 - slip_rate)
                    proceeds = pos.qty_remaining * exit_fill
                    exit_fee = proceeds * fee_rate
                    cash += proceeds - exit_fee
                    pos.realized_proceeds += proceeds
                    pos.total_exit_fees += exit_fee
                    pos.exit_slippage_cost += pos.qty_remaining * (raw_exit - exit_fill)
                    pos.weighted_exit_num += pos.qty_remaining * exit_fill
                    pos.qty_remaining = 0.0

                    reason = (
                        "trailing_stop"
                        if pos.tp1_hit and pos.current_stop > pos.initial_stop
                        else "stop_loss"
                    )
                    if reason == "stop_loss" and scfg.cooldown_after_sl_hours > 0:
                        sl_cooldown_until[sym] = bar_close_sec + int(
                            scfg.cooldown_after_sl_hours * 3600
                        )
                    to_close.append((sym, bar_close_sec, reason))
                    continue

                if ecfg.donchian_exit_len >= 2:
                    don_lo = float(data.donchian_low[idx])
                    if math.isfinite(don_lo) and close_p < don_lo:
                        exit_fill = close_p * (1.0 - slip_rate)
                        proceeds = pos.qty_remaining * exit_fill
                        exit_fee = proceeds * fee_rate
                        cash += proceeds - exit_fee
                        pos.realized_proceeds += proceeds
                        pos.total_exit_fees += exit_fee
                        pos.exit_slippage_cost += pos.qty_remaining * (close_p - exit_fill)
                        pos.weighted_exit_num += pos.qty_remaining * exit_fill
                        pos.qty_remaining = 0.0
                        to_close.append((sym, bar_close_sec, "donchian_exit"))
                    continue

                # Priority 2: Partial TP1 + move stop to breakeven (+ roundtrip cost).
                if not pos.tp1_hit and high_p >= pos.tp1:
                    tp_qty = min(pos.qty_remaining, pos.qty_initial * ecfg.tp1_fraction)
                    raw_tp = max(open_p, pos.tp1) if open_p >= pos.tp1 else pos.tp1
                    tp_fill = raw_tp * (1.0 - slip_rate)
                    proceeds = tp_qty * tp_fill
                    tp_fee = proceeds * fee_rate
                    cash += proceeds - tp_fee
                    pos.realized_proceeds += proceeds
                    pos.total_exit_fees += tp_fee
                    pos.exit_slippage_cost += tp_qty * (raw_tp - tp_fill)
                    pos.weighted_exit_num += tp_qty * tp_fill
                    pos.qty_remaining -= tp_qty
                    pos.tp1_hit = True
                    pos.highest_high = max(pos.highest_high, pos.tp1)

                    be_stop = pos.entry_price * (1.0 + 2.0 * (fee_rate + slip_rate))
                    pos.current_stop = max(pos.current_stop, be_stop)
                    if pos.qty_remaining <= 1e-12:
                        pos.qty_remaining = 0.0
                        to_close.append((sym, bar_close_sec, "tp1_full"))
                        continue

                # Priority 3: Update trailing stop after bar's SL check (active from next bar).
                if pos.tp1_hit:
                    pos.highest_high = max(pos.highest_high, high_p)
                    trail_stop = pos.highest_high * (1.0 - ecfg.trailing_pct / 100.0)
                    pos.current_stop = max(pos.current_stop, trail_stop)

                # Priority 4: Time stop.
                elapsed_hours = (bar_close_sec - pos.entry_ts) / 3600.0
                unrealized_pct = ((close_p - pos.entry_price) / pos.entry_price) * 100.0
                if (
                    elapsed_hours >= ecfg.time_stop_hours
                    and unrealized_pct < ecfg.time_stop_min_gain_pct
                ):
                    exit_fill = close_p * (1.0 - slip_rate)
                    proceeds = pos.qty_remaining * exit_fill
                    exit_fee = proceeds * fee_rate
                    cash += proceeds - exit_fee
                    pos.realized_proceeds += proceeds
                    pos.total_exit_fees += exit_fee
                    pos.exit_slippage_cost += pos.qty_remaining * (close_p - exit_fill)
                    pos.weighted_exit_num += pos.qty_remaining * exit_fill
                    pos.qty_remaining = 0.0
                    to_close.append((sym, bar_close_sec, "time_stop"))
                    continue

                # Priority 5: Emergency red volume spike exit.
                if (
                    close_p < open_p
                    and math.isfinite(vol_avg)
                    and vol_avg > 0
                    and vol_p >= ecfg.emergency_vol_x * vol_avg
                ):
                    exit_fill = close_p * (1.0 - slip_rate)
                    proceeds = pos.qty_remaining * exit_fill
                    exit_fee = proceeds * fee_rate
                    cash += proceeds - exit_fee
                    pos.realized_proceeds += proceeds
                    pos.total_exit_fees += exit_fee
                    pos.exit_slippage_cost += pos.qty_remaining * (close_p - exit_fill)
                    pos.weighted_exit_num += pos.qty_remaining * exit_fill
                    pos.qty_remaining = 0.0
                    to_close.append((sym, bar_close_sec, "emergency_volume"))

            for sym, exit_sec, reason in to_close:
                pos = open_positions.pop(sym)
                _finalize_trade(pos, exit_sec, reason)

            if open_positions:
                exposure_bars += 1

            # 3. Evaluate new signals on close of bar_ts_ms -> queue for bar t+1 open.
            curr_equity = _mark_to_market()
            for sym in sorted(prepared.keys()):
                if sym in open_positions:
                    continue
                idx = index_by_symbol[sym].get(bar_ts_ms)
                if idx is None:
                    continue
                data = prepared[sym]
                if idx + 1 >= len(data.timestamps):
                    continue
                next_ts_ms = int(data.timestamps[idx + 1])
                if end_ms is not None and next_ts_ms > end_ms:
                    continue

                bar_close_sec = (bar_ts_ms + data.tf_signal_ms) // 1000
                if bar_close_sec < sl_cooldown_until.get(sym, 0):
                    continue

                # Mode 2 snapshot gate: symbol must appear in latest snapshot <= bar_close_sec.
                if allowed_symbols_by_ts is not None:
                    allowed = allowed_symbols_by_ts.get(bar_close_sec, set())
                    if sym not in allowed:
                        continue
                elif snapshot_times is not None and snapshot_map is not None:
                    pos_idx = bisect_right(snapshot_times, bar_close_sec) - 1
                    if pos_idx < 0:
                        continue
                    snap_ts = snapshot_times[pos_idx]
                    if (bar_close_sec - snap_ts) > snapshot_ttl_sec:
                        continue
                    if sym not in snapshot_map.get(snap_ts, set()):
                        continue

                ctx = StrategyContext(
                    symbol=sym,
                    timeframe=scfg.tf_signal,
                    equity=curr_equity,
                    mode=Mode.SIGNAL,
                    has_active_signal_or_position=False,
                    in_sl_cooldown=False,
                )
                if isinstance(data, PrecomputedTrendBreakoutData):
                    sig, _reason = evaluate_trend_breakout_at_index(data, idx, self.config, ctx)
                elif isinstance(data, PrecomputedIntradayMomentumData):
                    sig, _reason = evaluate_intraday_momentum_at_index(data, idx, self.config, ctx)
                else:
                    sig, _reason = evaluate_three_phase_at_index(
                        data, idx, self.config, ctx, sl_buffer_pct=self.sl_buffer_pct
                    )
                if sig is not None:
                    pending_entries.append(
                        _PendingEntry(
                            symbol=sym,
                            open_ts_ms=next_ts_ms,
                            stop=sig.stop,
                            tp1=sig.tp1,
                        )
                    )

            eq_val = _mark_to_market()
            peak_equity = max(peak_equity, eq_val)
            dd_pct = ((peak_equity - eq_val) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
            first_tf_ms = next(iter(prepared.values())).tf_signal_ms
            eq_rows.append(
                {
                    "ts": (bar_ts_ms + first_tf_ms) // 1000,
                    "equity": round(eq_val, 4),
                    "drawdown_pct": round(dd_pct, 4),
                }
            )

        # Force-close any positions still open on final bar.
        if open_positions:
            final_bar_sec = sorted_bars[-1] // 1000
            for sym in list(open_positions.keys()):
                pos = open_positions.pop(sym)
                close_p = last_known_close.get(sym, pos.entry_price)
                exit_fill = close_p * (1.0 - slip_rate)
                proceeds = pos.qty_remaining * exit_fill
                exit_fee = proceeds * fee_rate
                cash += proceeds - exit_fee
                pos.realized_proceeds += proceeds
                pos.total_exit_fees += exit_fee
                pos.exit_slippage_cost += pos.qty_remaining * (close_p - exit_fill)
                pos.weighted_exit_num += pos.qty_remaining * exit_fill
                pos.qty_remaining = 0.0
                _finalize_trade(pos, final_bar_sec, "end_of_data")
            if eq_rows:
                eq_rows[-1]["equity"] = round(cash, 4)
                peak_equity = max(peak_equity, cash)
                eq_rows[-1]["drawdown_pct"] = (
                    round(((peak_equity - cash) / peak_equity) * 100.0, 4)
                    if peak_equity > 0
                    else 0.0
                )

        eq_df = pd.DataFrame(eq_rows)
        actual_start = sorted_bars[0] // 1000
        actual_end = sorted_bars[-1] // 1000
        bh_ret = self._compute_buy_and_hold(prepared, start_ms, end_ms)
        metrics, warnings = compute_backtest_metrics(
            closed_trades,
            eq_df,
            starting_equity=starting_equity,
            start_ts=actual_start,
            end_ts=actual_end,
            buy_and_hold_return_pct=bh_ret,
            exposure_bars=exposure_bars,
            total_bars=len(sorted_bars),
        )
        final_eq = round(float(eq_df["equity"].iloc[-1]), 4) if len(eq_df) else starting_equity
        return BacktestResult(
            mode=mode_label,
            symbols=sorted(prepared.keys()),
            start_ts=actual_start,
            end_ts=actual_end,
            starting_equity=starting_equity,
            final_equity=final_eq,
            trades=closed_trades,
            equity_curve=eq_df,
            metrics=metrics,
            warnings=warnings,
            notes=list(notes or []),
        )

    def run_scanner_replay(
        self,
        db: Database,
        ohlcv_15m: dict[str, pd.DataFrame],
        ohlcv_1h: dict[str, pd.DataFrame],
        *,
        start_ts: int | None = None,
        end_ts: int | None = None,
        regime_df: pd.DataFrame | None = None,
    ) -> BacktestResult:
        """Mode 2: replay strategy strictly against recorded SQLite snapshots (passed_filter=1)."""
        collector = SnapshotCollector(db)
        hi_ts = end_ts if end_ts is not None else 9_999_999_999
        lo_ts = start_ts if start_ts is not None else 0
        rows = collector.get_snapshots_range(lo_ts, hi_ts)

        snapshot_map: dict[int, set[str]] = {}
        for r in rows:
            if int(r["passed_filter"]) == 1:
                snapshot_map.setdefault(int(r["ts"]), set()).add(str(r["symbol"]))
            else:
                snapshot_map.setdefault(int(r["ts"]), set())

        snapshot_times = sorted(snapshot_map.keys())
        ttl_sec = max(2 * self.config.scanner.interval_min * 60, 900)
        notes = [
            "Mode 2 (scanner replay) menggunakan tabel snapshots SQLite: "
            "historis scanner baru tersedia sejak bot mulai dijalankan dan merekam snapshot."
        ]
        if not snapshot_times:
            notes.append("Peringatan: tabel snapshots kosong; hasil trade = 0.")

        return self.run_pairs(
            ohlcv_15m,
            ohlcv_1h,
            start_ts=start_ts,
            end_ts=end_ts,
            snapshot_times=snapshot_times,
            snapshot_map=snapshot_map,
            snapshot_ttl_sec=ttl_sec,
            mode_label="scanner_replay",
            notes=notes,
            regime_df=regime_df,
        )
