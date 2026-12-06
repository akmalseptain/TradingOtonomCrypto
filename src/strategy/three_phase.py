"""Three-phase Pump -> Volume Dry-Up -> Pullback Hold strategy without lookahead."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.core.clock import parse_timeframe_seconds
from src.core.config import BotConfig
from src.core.models import Signal, SignalStatus, TrendFilter
from src.strategy.base import Strategy, StrategyContext
from src.strategy.indicators import (
    align_confirm_timeframe,
    align_regime_timeframe,
    atr,
    donchian_low_prior,
    ema,
    rolling_volume_mean_prior,
    vwap_intraday,
)


@dataclass(frozen=True)
class PrecomputedThreePhaseData:
    """Strictly causal numpy arrays precomputed per symbol for O(N) backtesting."""

    timestamps: np.ndarray
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    vols: np.ndarray
    ema21: np.ndarray
    vwap: np.ndarray
    vol_avg20: np.ndarray
    confirm_ema21: np.ndarray
    confirm_vol: np.ndarray
    confirm_vol_avg20: np.ndarray
    confirm_is_red: np.ndarray
    tf_signal_ms: int
    bars_24h: int
    atr14: np.ndarray
    donchian_low: np.ndarray
    regime_close: np.ndarray
    regime_ema50: np.ndarray


def precompute_three_phase_data(
    signal_df: pd.DataFrame,
    confirm_df: pd.DataFrame,
    config: BotConfig,
    *,
    regime_df: pd.DataFrame | None = None,
) -> PrecomputedThreePhaseData:
    """Compute causal indicators and higher-timeframe alignment once per symbol."""
    scfg = config.strategy
    ecfg = config.exit
    work = signal_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    aligned = align_confirm_timeframe(work, confirm_df, scfg.tf_signal, scfg.tf_confirm)
    aligned_reg = align_regime_timeframe(work, regime_df, scfg.tf_signal, scfg.regime_tf)

    exit_win = ecfg.donchian_exit_len if ecfg.donchian_exit_len >= 2 else 10
    tf_sig_sec = parse_timeframe_seconds(scfg.tf_signal)
    return PrecomputedThreePhaseData(
        timestamps=work["timestamp"].to_numpy(dtype=np.int64),
        opens=work["open"].to_numpy(dtype=np.float64),
        highs=work["high"].to_numpy(dtype=np.float64),
        lows=work["low"].to_numpy(dtype=np.float64),
        closes=work["close"].to_numpy(dtype=np.float64),
        vols=work["volume"].to_numpy(dtype=np.float64),
        ema21=ema(work["close"], 21).to_numpy(dtype=np.float64),
        vwap=vwap_intraday(work).to_numpy(dtype=np.float64),
        vol_avg20=rolling_volume_mean_prior(work["volume"], 20).to_numpy(dtype=np.float64),
        confirm_ema21=aligned["confirm_ema21"].to_numpy(dtype=np.float64),
        confirm_vol=aligned["confirm_volume"].to_numpy(dtype=np.float64),
        confirm_vol_avg20=aligned["confirm_vol_avg20"].to_numpy(dtype=np.float64),
        confirm_is_red=aligned["confirm_is_red"].to_numpy(dtype=bool),
        tf_signal_ms=tf_sig_sec * 1000,
        bars_24h=max(1, 86_400 // tf_sig_sec),
        atr14=atr(work, 14).to_numpy(dtype=np.float64),
        donchian_low=donchian_low_prior(work["low"], exit_win).to_numpy(dtype=np.float64),
        regime_close=aligned_reg["regime_close"].to_numpy(dtype=np.float64),
        regime_ema50=aligned_reg["regime_ema50"].to_numpy(dtype=np.float64),
    )


def evaluate_three_phase_at_index(
    data: PrecomputedThreePhaseData,
    t: int,
    config: BotConfig,
    context: StrategyContext,
    *,
    strategy_name: str = "three_phase_pullback",
    sl_buffer_pct: float = 0.002,
) -> tuple[Signal | None, str]:
    """Evaluate 3-phase signal strictly using bars 0..t without any future lookahead."""
    scfg = config.strategy
    ecfg = config.exit
    rcfg = config.risk

    if context.has_active_signal_or_position:
        return None, "skip:active_signal_or_position"
    if context.in_sl_cooldown:
        return None, "skip:sl_cooldown"

    min_bars = 20 + scfg.dry_candles + 1
    if t < min_bars - 1 or t >= len(data.timestamps):
        return None, "insufficient_candles"

    opens = data.opens
    highs = data.highs
    lows = data.lows
    closes = data.closes
    vols = data.vols
    timestamps = data.timestamps

    if not (
        np.isfinite(opens[t])
        and np.isfinite(highs[t])
        and np.isfinite(lows[t])
        and np.isfinite(closes[t])
        and np.isfinite(vols[t])
        and closes[t] > 0
    ):
        return None, "invalid_latest_candle"

    chg_24h = context.change_24h_pct
    if chg_24h is None and t >= data.bars_24h:
        base_close = float(closes[t - data.bars_24h])
        if base_close > 0 and math.isfinite(base_close):
            chg_24h = ((float(closes[t]) - base_close) / base_close) * 100.0
    if chg_24h is not None and chg_24h > scfg.max_24h_gain_pct:
        return None, "skip:max_24h_gain_exceeded"

    search_start = max(20, t - 47)
    search_end = t - scfg.dry_candles

    matched_peak: int | None = None
    last_failure = "no_pump_peak"

    for p in range(search_end, search_start - 1, -1):
        v_avg = float(data.vol_avg20[p])
        if not math.isfinite(v_avg) or v_avg <= 0:
            continue
        if vols[p] < scfg.pump_vol_x * v_avg:
            continue

        bullish_ok = (
            closes[p] > opens[p]
            or (p >= 1 and closes[p - 1] > opens[p - 1])
            or (p >= 2 and closes[p - 2] > opens[p - 2])
        )
        if not bullish_ok:
            continue

        if float(np.max(vols[p : t + 1])) > vols[p]:
            continue

        low_awal = float(np.min(lows[max(0, p - 5) : p]))
        high_puncak = float(highs[p])
        pump_height = high_puncak - low_awal
        if pump_height <= 0 or not math.isfinite(pump_height):
            continue

        distribution_hit = any(
            closes[k] < opens[k] and vols[k] > vols[k - 1] for k in range(p + 1, t + 1)
        )
        if distribution_hit:
            last_failure = "skip:distribution_volume_up_on_red"
            continue

        dry_start = t - scfg.dry_candles + 1
        strictly_declining = all(vols[k] < vols[k - 1] for k in range(dry_start, t + 1))
        if not strictly_declining or vols[t] > scfg.dry_ratio_max * vols[p]:
            last_failure = "volume_not_drying"
            continue

        matched_peak = p
        break

    if matched_peak is None:
        return None, last_failure

    p = matched_peak
    low_awal = float(np.min(lows[max(0, p - 5) : p]))
    high_puncak = float(highs[p])
    pump_height = high_puncak - low_awal

    low_pullback = float(np.min(lows[p + 1 : t + 1]))
    pullback_ratio = (high_puncak - low_pullback) / pump_height
    if not (scfg.pullback_min <= pullback_ratio <= scfg.pullback_max):
        return None, "pullback_out_of_range"

    trend_val = (
        float(data.ema21[t]) if scfg.trend_filter is TrendFilter.EMA21 else float(data.vwap[t])
    )
    if not math.isfinite(trend_val) or trend_val <= 0 or closes[t] <= trend_val:
        return None, "below_trend_filter"

    if lows[t] < lows[t - 1]:
        return None, "making_new_low"

    confirm_ema21 = float(data.confirm_ema21[t])
    confirm_vol = float(data.confirm_vol[t])
    confirm_vol_avg20 = float(data.confirm_vol_avg20[t])
    confirm_is_red = bool(data.confirm_is_red[t])

    if not math.isfinite(confirm_ema21) or closes[t] <= confirm_ema21:
        return None, "confirm_below_ema21"

    if scfg.regime_symbol:
        reg_c = float(data.regime_close[t])
        reg_e50 = float(data.regime_ema50[t])
        if not (math.isfinite(reg_c) and math.isfinite(reg_e50)) or reg_c <= reg_e50:
            return None, "regime_bearish"

    if (
        confirm_is_red
        and math.isfinite(confirm_vol_avg20)
        and confirm_vol_avg20 > 0
        and confirm_vol >= ecfg.emergency_vol_x * confirm_vol_avg20
    ):
        return None, "confirm_emergency_red_volume"

    ref_close = float(closes[t])
    entry = (
        float(context.next_open_price)
        if context.next_open_price is not None and context.next_open_price > 0
        else ref_close
    )
    stop = float(low_pullback * (1.0 - sl_buffer_pct))
    if scfg.sl_min_pct > 0:
        atr_val = float(data.atr14[t])
        min_dist = entry * (scfg.sl_min_pct / 100.0)
        if math.isfinite(atr_val) and atr_val > 0:
            min_dist = max(min_dist, scfg.atr_sl_mult * atr_val)
        stop = min(stop, entry - min_dist)

    if stop <= 0 or stop >= entry:
        return None, "skip:invalid_stop_geometry"

    sl_dist_pct = ((entry - stop) / entry) * 100.0
    if scfg.sl_min_pct > 0 and sl_dist_pct + 1e-9 < scfg.sl_min_pct:
        return None, "skip:sl_too_tight"
    if sl_dist_pct - 1e-9 > ecfg.sl_max_pct:
        return None, "skip:sl_too_wide"

    tp1 = float(entry * (1.0 + ecfg.tp1_pct / 100.0))
    risk_per_unit = entry - stop
    reward_per_unit = tp1 - entry
    rr = reward_per_unit / risk_per_unit if risk_per_unit > 0 else 0.0
    if ecfg.donchian_exit_len == 0 and rr < 1.5:
        return None, "skip:rr_below_min"

    risk_budget = max(0.0, context.equity) * (rcfg.risk_per_trade_pct / 100.0)
    raw_qty = risk_budget / risk_per_unit if risk_per_unit > 0 else 0.0
    max_exposure_qty = (
        (max(0.0, context.equity) * (rcfg.max_exposure_per_coin_pct / 100.0)) / entry
        if entry > 0
        else 0.0
    )
    suggested_size = min(raw_qty, max_exposure_qty)

    signal_ts_sec = int((timestamps[t] + data.tf_signal_ms) // 1000)
    fp_input = f"{strategy_name}|{context.symbol}|{context.timeframe}|{signal_ts_sec}"
    fingerprint = hashlib.sha256(fp_input.encode("utf-8")).hexdigest()[:24]

    dist_to_trend_pct = ((ref_close - trend_val) / trend_val) * 100.0
    reason: dict[str, Any] = {
        "strategy": strategy_name,
        "peak_ts": int(timestamps[p] // 1000),
        "peak_high": round(high_puncak, 8),
        "low_awal": round(low_awal, 8),
        "pump_height": round(pump_height, 8),
        "peak_vol": round(float(vols[p]), 4),
        "vol_avg20": round(float(data.vol_avg20[p]), 4),
        "current_vol": round(float(vols[t]), 4),
        "vol_dry_ratio": round(float(vols[t] / vols[p]), 4),
        "pullback_low": round(low_pullback, 8),
        "pullback_pct": round(pullback_ratio * 100.0, 2),
        "trend_filter": scfg.trend_filter.value,
        "trend_value": round(trend_val, 8),
        "dist_to_trend_pct": round(dist_to_trend_pct, 2),
        "confirm_ema21": round(confirm_ema21, 8),
        "sl_dist_pct": round(sl_dist_pct, 2),
        "scanner_score": context.scanner_score,
        "change_24h_pct": round(chg_24h, 2) if chg_24h is not None else None,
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


class ThreePhasePullbackStrategy(Strategy):
    """Detects post-pump low-volume pullbacks holding above EMA21/VWAP and 1h trend."""

    name = "three_phase_pullback"
    startup_candle_count = 150

    def __init__(self, config: BotConfig, *, sl_buffer_pct: float = 0.002) -> None:
        self.config = config
        self.sl_buffer_pct = max(0.0, float(sl_buffer_pct))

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

        min_bars = 20 + scfg.dry_candles + 1
        if df is None or len(df) < min_bars:
            return None, "insufficient_candles"
        if context.confirm_df is None or len(context.confirm_df) < 22:
            return None, "missing_confirm_tf"

        precomputed = precompute_three_phase_data(
            df, context.confirm_df, self.config, regime_df=context.regime_df
        )
        return evaluate_three_phase_at_index(
            precomputed,
            len(precomputed.timestamps) - 1,
            self.config,
            context,
            strategy_name=self.name,
            sl_buffer_pct=self.sl_buffer_pct,
        )
