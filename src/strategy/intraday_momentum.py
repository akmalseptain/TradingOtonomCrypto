"""Experimental Intraday Momentum (Breakout + Oversold Bounce Reclaim) without lookahead."""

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
    rsi,
    vwap_intraday,
)


@dataclass(frozen=True)
class PrecomputedIntradayMomentumData:
    """Strictly causal numpy arrays precomputed per symbol for O(N) backtesting."""

    timestamps: np.ndarray
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    vols: np.ndarray
    ema9: np.ndarray
    ema21: np.ndarray
    vwap: np.ndarray
    rsi14: np.ndarray
    atr14: np.ndarray
    donchian_high: np.ndarray
    donchian_low: np.ndarray
    vol_avg20: np.ndarray
    confirm_ema21: np.ndarray
    regime_close: np.ndarray
    regime_ema50: np.ndarray
    tf_signal_ms: int
    bars_24h: int


def precompute_intraday_momentum_data(
    signal_df: pd.DataFrame,
    confirm_df: pd.DataFrame,
    config: BotConfig,
    *,
    regime_df: pd.DataFrame | None = None,
) -> PrecomputedIntradayMomentumData:
    """Compute strictly causal EMA9/21, VWAP, RSI14, ATR14, Donchian, and HTF alignments."""
    scfg = config.strategy
    ecfg = config.exit
    work = signal_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    aligned_conf = align_confirm_timeframe(work, confirm_df, scfg.tf_signal, scfg.tf_confirm)
    aligned_reg = align_regime_timeframe(work, regime_df, scfg.tf_signal, scfg.regime_tf)

    exit_win = ecfg.donchian_exit_len if ecfg.donchian_exit_len >= 2 else 10
    tf_sig_sec = parse_timeframe_seconds(scfg.tf_signal)
    close_s = work["close"]

    return PrecomputedIntradayMomentumData(
        timestamps=work["timestamp"].to_numpy(dtype=np.int64),
        opens=work["open"].to_numpy(dtype=np.float64),
        highs=work["high"].to_numpy(dtype=np.float64),
        lows=work["low"].to_numpy(dtype=np.float64),
        closes=close_s.to_numpy(dtype=np.float64),
        vols=work["volume"].to_numpy(dtype=np.float64),
        ema9=ema(close_s, 9).to_numpy(dtype=np.float64),
        ema21=ema(close_s, 21).to_numpy(dtype=np.float64),
        vwap=vwap_intraday(work).to_numpy(dtype=np.float64),
        rsi14=rsi(close_s, 14).to_numpy(dtype=np.float64),
        atr14=atr(work, 14).to_numpy(dtype=np.float64),
        donchian_high=donchian_high_prior(work["high"], scfg.entry_len).to_numpy(dtype=np.float64),
        donchian_low=donchian_low_prior(work["low"], exit_win).to_numpy(dtype=np.float64),
        vol_avg20=rolling_volume_mean_prior(work["volume"], 20).to_numpy(dtype=np.float64),
        confirm_ema21=aligned_conf["confirm_ema21"].to_numpy(dtype=np.float64),
        regime_close=aligned_reg["regime_close"].to_numpy(dtype=np.float64),
        regime_ema50=aligned_reg["regime_ema50"].to_numpy(dtype=np.float64),
        tf_signal_ms=tf_sig_sec * 1000,
        bars_24h=max(1, 86_400 // tf_sig_sec),
    )


def evaluate_intraday_momentum_at_index(
    data: PrecomputedIntradayMomentumData,
    t: int,
    config: BotConfig,
    context: StrategyContext,
    *,
    strategy_name: str = "intraday_momentum",
) -> tuple[Signal | None, str]:
    """Evaluate strictly causal intraday breakout or bounce reclaim at bar index t."""
    scfg = config.strategy
    ecfg = config.exit
    rcfg = config.risk

    if context.has_active_signal_or_position:
        return None, "skip:active_signal_or_position"
    if context.in_sl_cooldown:
        return None, "skip:sl_cooldown"

    min_bars = max(30, scfg.entry_len + 2)
    if t < min_bars or t >= len(data.timestamps):
        return None, "insufficient_candles"

    open_t = float(data.opens[t])
    close_t = float(data.closes[t])
    close_prev = float(data.closes[t - 1])
    vol_t = float(data.vols[t])
    ema9_t = float(data.ema9[t])
    ema9_prev = float(data.ema9[t - 1])
    ema21_t = float(data.ema21[t])
    vwap_t = float(data.vwap[t])
    rsi_t = float(data.rsi14[t])
    atr_t = float(data.atr14[t])
    vol_avg_t = float(data.vol_avg20[t])
    don_hi_t = float(data.donchian_high[t])
    don_hi_prev = float(data.donchian_high[t - 1])
    conf_ema21_t = float(data.confirm_ema21[t])

    if not (
        math.isfinite(open_t)
        and open_t > 0
        and math.isfinite(close_t)
        and close_t > 0
        and math.isfinite(close_prev)
        and math.isfinite(vol_t)
        and math.isfinite(ema9_t)
        and math.isfinite(ema9_prev)
        and math.isfinite(ema21_t)
        and math.isfinite(rsi_t)
        and math.isfinite(atr_t)
        and atr_t > 0
        and math.isfinite(vol_avg_t)
        and vol_avg_t > 0
        and math.isfinite(don_hi_t)
        and math.isfinite(don_hi_prev)
    ):
        return None, "warmup_not_ready"

    chg_24h = context.change_24h_pct
    if chg_24h is None and t >= data.bars_24h:
        base_close = float(data.closes[t - data.bars_24h])
        if base_close > 0 and math.isfinite(base_close):
            chg_24h = ((close_t - base_close) / base_close) * 100.0
    if chg_24h is not None and chg_24h > scfg.max_24h_gain_pct:
        return None, "skip:max_24h_gain_exceeded"

    if scfg.regime_symbol:
        reg_c = float(data.regime_close[t])
        reg_e50 = float(data.regime_ema50[t])
        if not (math.isfinite(reg_c) and math.isfinite(reg_e50)) or reg_c <= reg_e50:
            return None, "regime_bearish"

    setup_type: str | None = None
    is_breakout = (
        close_t > open_t
        and close_t > don_hi_t
        and close_prev <= don_hi_prev
        and close_t > ema21_t
        and ema9_t > ema21_t
        and vol_t >= scfg.pump_vol_x * vol_avg_t
        and math.isfinite(conf_ema21_t)
        and close_t > conf_ema21_t
        and rsi_t <= 78.0
    )
    if is_breakout:
        setup_type = "intraday_breakout"
    else:
        prior_rsi = data.rsi14[max(0, t - 6) : t]
        finite_prior = prior_rsi[np.isfinite(prior_rsi)]
        had_oversold = len(finite_prior) > 0 and float(np.min(finite_prior)) <= 36.0
        above_vwap_or_ema = (math.isfinite(vwap_t) and close_t >= vwap_t) or close_t >= ema21_t
        is_bounce = (
            had_oversold
            and close_t > open_t
            and close_t > ema9_t
            and close_prev <= ema9_prev
            and above_vwap_or_ema
            and vol_t >= 1.3 * vol_avg_t
            and rsi_t < 65.0
        )
        if is_bounce:
            setup_type = "intraday_bounce"

    if setup_type is None:
        return None, "no_intraday_setup"

    ref_close = close_t
    entry = (
        float(context.next_open_price)
        if context.next_open_price is not None
        and math.isfinite(context.next_open_price)
        and context.next_open_price > 0
        else ref_close
    )
    swing_low = float(np.min(data.lows[max(0, t - 5) : t + 1])) * 0.998
    stop = float(min(swing_low, entry - scfg.atr_sl_mult * atr_t))
    if not math.isfinite(stop) or stop <= 0 or stop >= entry:
        return None, "skip:invalid_stop_geometry"

    sl_dist_pct = ((entry - stop) / entry) * 100.0
    if scfg.sl_min_pct > 0 and sl_dist_pct + 1e-9 < scfg.sl_min_pct:
        return None, "skip:sl_too_tight"
    if sl_dist_pct - 1e-9 > ecfg.sl_max_pct:
        return None, "skip:sl_too_wide"

    tp1 = float(entry * (1.0 + ecfg.tp1_pct / 100.0))
    risk_per_unit = entry - stop
    rr = (tp1 - entry) / risk_per_unit if risk_per_unit > 0 else 0.0
    if rr < 1.3:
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

    vol_ratio = vol_t / vol_avg_t if vol_avg_t > 0 else 0.0
    reason: dict[str, Any] = {
        "strategy": strategy_name,
        "setup_type": setup_type,
        "timeframe": scfg.tf_signal,
        "rsi14": round(rsi_t, 2),
        "ema9": round(ema9_t, 8),
        "ema21": round(ema21_t, 8),
        "vwap": round(vwap_t, 8) if math.isfinite(vwap_t) else None,
        "vol_ratio": round(vol_ratio, 2),
        "atr14": round(atr_t, 8),
        "donchian_high": round(don_hi_t, 8),
        "sl_dist_pct": round(sl_dist_pct, 2),
        "change_24h_pct": round(chg_24h, 2) if chg_24h is not None else None,
        "scanner_score": round(context.scanner_score, 4)
        if context.scanner_score is not None
        else None,
        "experimental_note": "Preset aktif/intraday terpisah dari strategi beku",
    }

    return (
        Signal(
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
        ),
        "ok",
    )


class IntradayMomentumStrategy(Strategy):
    """Causal intraday breakout & bounce strategy without lookahead."""

    name = "intraday_momentum"
    startup_candle_count = 35

    def __init__(self, config: BotConfig) -> None:
        self.config = config

    def on_candle(self, df: pd.DataFrame, context: StrategyContext) -> Signal | None:
        signal, _ = self.evaluate_with_reason(df, context)
        return signal

    def evaluate_with_reason(
        self, df: pd.DataFrame, context: StrategyContext
    ) -> tuple[Signal | None, str]:
        scfg = self.config.strategy
        min_bars = max(30, scfg.entry_len + 2)
        if df is None or len(df) < min_bars + 1:
            return None, "insufficient_candles"

        work = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
        confirm_df = (
            context.confirm_df
            if context.confirm_df is not None
            else pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        )
        precomputed = precompute_intraday_momentum_data(
            work, confirm_df, self.config, regime_df=context.regime_df
        )
        return evaluate_intraday_momentum_at_index(
            precomputed,
            len(work) - 1,
            self.config,
            context,
            strategy_name=self.name,
        )
