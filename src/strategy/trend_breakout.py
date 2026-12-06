"""Dual-timeframe Donchian Trend Breakout strategy with causal BTC regime filter & ATR stop."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.core.clock import parse_timeframe_seconds
from src.core.config import BotConfig
from src.core.models import Signal, SignalStatus
from src.strategy.base import Strategy, StrategyContext
from src.strategy.indicators import (
    align_confirm_timeframe,
    align_regime_timeframe,
    atr,
    donchian_high_prior,
    donchian_low_prior,
    ema,
    rolling_volume_mean_prior,
)


@dataclass(frozen=True)
class PrecomputedTrendBreakoutData:
    """Strictly causal numpy arrays precomputed per symbol for O(N) backtesting."""

    timestamps: np.ndarray
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    vols: np.ndarray
    ema50: np.ndarray
    atr14: np.ndarray
    donchian_high: np.ndarray
    donchian_low: np.ndarray
    vol_avg20: np.ndarray
    confirm_ema21: np.ndarray
    confirm_ret: np.ndarray
    regime_close: np.ndarray
    regime_ema50: np.ndarray
    regime_ema50_prev: np.ndarray
    regime_ret: np.ndarray
    tf_signal_ms: int


def precompute_trend_breakout_data(
    signal_df: pd.DataFrame,
    confirm_df: pd.DataFrame,
    config: BotConfig,
    *,
    regime_df: pd.DataFrame | None = None,
) -> PrecomputedTrendBreakoutData:
    """Compute strictly causal Donchian, EMA, ATR, RS, and closed HTF/regime alignments."""
    scfg = config.strategy
    ecfg = config.exit
    work = signal_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    rs_n = scfg.rs_lookback_bars if scfg.rs_lookback_bars > 0 else 14
    slope_n = scfg.regime_slope_bars if scfg.regime_slope_bars > 0 else 5

    aligned_conf = align_confirm_timeframe(
        work, confirm_df, scfg.tf_signal, scfg.tf_confirm, rs_bars=rs_n
    )
    aligned_reg = align_regime_timeframe(
        work, regime_df, scfg.tf_signal, scfg.regime_tf, slope_bars=slope_n, rs_bars=rs_n
    )

    exit_win = ecfg.donchian_exit_len if ecfg.donchian_exit_len >= 2 else 10
    tf_sig_sec = parse_timeframe_seconds(scfg.tf_signal)

    return PrecomputedTrendBreakoutData(
        timestamps=work["timestamp"].to_numpy(dtype=np.int64),
        opens=work["open"].to_numpy(dtype=np.float64),
        highs=work["high"].to_numpy(dtype=np.float64),
        lows=work["low"].to_numpy(dtype=np.float64),
        closes=work["close"].to_numpy(dtype=np.float64),
        vols=work["volume"].to_numpy(dtype=np.float64),
        ema50=ema(work["close"], 50).to_numpy(dtype=np.float64),
        atr14=atr(work, 14).to_numpy(dtype=np.float64),
        donchian_high=donchian_high_prior(work["high"], scfg.entry_len).to_numpy(dtype=np.float64),
        donchian_low=donchian_low_prior(work["low"], exit_win).to_numpy(dtype=np.float64),
        vol_avg20=rolling_volume_mean_prior(work["volume"], 20).to_numpy(dtype=np.float64),
        confirm_ema21=aligned_conf["confirm_ema21"].to_numpy(dtype=np.float64),
        confirm_ret=aligned_conf["confirm_ret"].to_numpy(dtype=np.float64),
        regime_close=aligned_reg["regime_close"].to_numpy(dtype=np.float64),
        regime_ema50=aligned_reg["regime_ema50"].to_numpy(dtype=np.float64),
        regime_ema50_prev=aligned_reg["regime_ema50_prev"].to_numpy(dtype=np.float64),
        regime_ret=aligned_reg["regime_ret"].to_numpy(dtype=np.float64),
        tf_signal_ms=tf_sig_sec * 1000,
    )


def evaluate_trend_breakout_at_index(
    data: PrecomputedTrendBreakoutData,
    t: int,
    config: BotConfig,
    context: StrategyContext,
    *,
    strategy_name: str = "trend_breakout",
) -> tuple[Signal | None, str]:
    """Evaluate causal Donchian trend breakout strictly on bars 0..t without lookahead."""
    scfg = config.strategy
    ecfg = config.exit
    rcfg = config.risk

    if context.has_active_signal_or_position:
        return None, "skip:active_signal_or_position"
    if context.in_sl_cooldown:
        return None, "skip:sl_cooldown"

    min_bars = max(60, scfg.entry_len + 2)
    if t < min_bars or t >= len(data.timestamps):
        return None, "insufficient_candles"

    close_t = float(data.closes[t])
    close_prev = float(data.closes[t - 1])
    ema50_t = float(data.ema50[t])
    atr_t = float(data.atr14[t])
    don_hi_t = float(data.donchian_high[t])
    don_hi_prev = float(data.donchian_high[t - 1])
    conf_ema21_t = float(data.confirm_ema21[t])

    if not (
        math.isfinite(close_t)
        and close_t > 0
        and math.isfinite(close_prev)
        and math.isfinite(ema50_t)
        and math.isfinite(atr_t)
        and atr_t > 0
        and math.isfinite(don_hi_t)
        and math.isfinite(don_hi_prev)
    ):
        return None, "warmup_not_ready"

    if not math.isfinite(conf_ema21_t) or close_t <= conf_ema21_t:
        return None, "confirm_below_ema21"

    if close_t <= ema50_t:
        return None, "below_ema50"

    if scfg.regime_symbol:
        reg_c = float(data.regime_close[t])
        reg_e50 = float(data.regime_ema50[t])
        if not (math.isfinite(reg_c) and math.isfinite(reg_e50)) or reg_c <= reg_e50:
            return None, "regime_bearish"
        if scfg.regime_slope_bars > 0:
            reg_e50_prev = float(data.regime_ema50_prev[t])
            if not math.isfinite(reg_e50_prev) or reg_e50 <= reg_e50_prev:
                return None, "regime_slope_bearish"
        if scfg.rs_lookback_bars > 0 and context.symbol.upper() != scfg.regime_symbol.upper():
            c_ret = float(data.confirm_ret[t])
            r_ret = float(data.regime_ret[t])
            if not (math.isfinite(c_ret) and math.isfinite(r_ret)) or c_ret <= r_ret:
                return None, "rs_below_benchmark"

    if not (close_t > don_hi_t and close_prev <= don_hi_prev):
        return None, "no_fresh_breakout"

    ref_close = close_t
    entry = (
        float(context.next_open_price)
        if context.next_open_price is not None and context.next_open_price > 0
        else ref_close
    )
    stop = float(entry - scfg.atr_sl_mult * atr_t)
    if stop <= 0 or stop >= entry:
        return None, "skip:invalid_stop_geometry"

    sl_dist_pct = ((entry - stop) / entry) * 100.0
    if scfg.sl_min_pct > 0 and sl_dist_pct + 1e-9 < scfg.sl_min_pct:
        return None, "skip:sl_too_tight"
    if sl_dist_pct - 1e-9 > ecfg.sl_max_pct:
        return None, "skip:sl_too_wide"

    tp1 = float(entry * (1.0 + ecfg.tp1_pct / 100.0))
    risk_per_unit = entry - stop
    rr = (tp1 - entry) / risk_per_unit if risk_per_unit > 0 else 0.0
    if ecfg.donchian_exit_len == 0 and rr < 1.5:
        return None, "skip:rr_below_min"

    risk_budget = max(0.0, context.equity) * (rcfg.risk_per_trade_pct / 100.0)
    raw_qty = risk_budget / risk_per_unit if risk_per_unit > 0 else 0.0
    max_exp_qty = (
        (max(0.0, context.equity) * (rcfg.max_exposure_per_coin_pct / 100.0)) / entry
        if entry > 0
        else 0.0
    )
    suggested_size = min(raw_qty, max_exp_qty)

    signal_ts_sec = int((data.timestamps[t] + data.tf_signal_ms) // 1000)
    fp_input = f"{strategy_name}|{context.symbol}|{context.timeframe}|{signal_ts_sec}"
    fingerprint = hashlib.sha256(fp_input.encode("utf-8")).hexdigest()[:24]

    reason: dict[str, Any] = {
        "strategy": strategy_name,
        "entry_len": scfg.entry_len,
        "donchian_high": round(don_hi_t, 8),
        "donchian_exit_len": ecfg.donchian_exit_len,
        "ema50": round(ema50_t, 8),
        "confirm_ema21": round(conf_ema21_t, 8),
        "atr14": round(atr_t, 8),
        "atr_sl_mult": scfg.atr_sl_mult,
        "sl_dist_pct": round(sl_dist_pct, 2),
        "regime_symbol": scfg.regime_symbol or None,
        "regime_slope_bars": scfg.regime_slope_bars,
        "rs_lookback_bars": scfg.rs_lookback_bars,
        "scanner_score": context.scanner_score,
        "change_24h_pct": context.change_24h_pct,
    }

    signal = Signal(
        fingerprint=fingerprint,
        ts=signal_ts_sec,
        symbol=context.symbol,
        ref_close=ref_close,
        entry=entry,
        stop=stop,
        tp1=tp1,
        trailing_pct=ecfg.trailing_pct,
        rr=round(rr, 4),
        suggested_size=suggested_size,
        reason=reason,
        status=SignalStatus.NEW,
        mode=context.mode,
    )
    return signal, "ok"


class TrendBreakoutStrategy(Strategy):
    """Dual-timeframe Donchian trend-following breakout with ATR stop and regime filter."""

    name = "trend_breakout"
    startup_candle_count = 65

    def __init__(self, config: BotConfig) -> None:
        self.config = config

    def on_candle(self, df: pd.DataFrame, context: StrategyContext) -> Signal | None:
        sig, _reason = self.evaluate_with_reason(df, context)
        return sig

    def evaluate_with_reason(
        self, df: pd.DataFrame, context: StrategyContext
    ) -> tuple[Signal | None, str]:
        scfg = self.config.strategy
        if context.has_active_signal_or_position:
            return None, "skip:active_signal_or_position"
        if context.in_sl_cooldown:
            return None, "skip:sl_cooldown"

        min_bars = max(60, scfg.entry_len + 2)
        if df is None or len(df) <= min_bars:
            return None, "insufficient_candles"
        if context.confirm_df is None or len(context.confirm_df) < 22:
            return None, "missing_confirm_tf"

        precomputed = precompute_trend_breakout_data(
            df, context.confirm_df, self.config, regime_df=context.regime_df
        )
        return evaluate_trend_breakout_at_index(
            precomputed,
            len(precomputed.timestamps) - 1,
            self.config,
            context,
            strategy_name=self.name,
        )
