"""Experimental LLMStrategy implementing Strategy (blocked in live, signal/paper only)."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from src.core.clock import parse_timeframe_seconds
from src.core.config import BotConfig
from src.core.models import Mode, Signal, SignalStatus
from src.llm.service import LLMService
from src.strategy.base import Strategy, StrategyContext
from src.strategy.indicators import ema, rolling_volume_mean_prior


def extract_signal_features(
    df: pd.DataFrame,
    ctx: StrategyContext,
    config: BotConfig,
) -> dict[str, Any]:
    """Compute engineered numerical features from closed candles (no raw OHLCV arrays)."""
    closes = df["close"].astype("float64")
    vols = df["volume"].astype("float64")
    highs = df["high"].astype("float64")
    lows = df["low"].astype("float64")

    ema21_s = ema(closes, 21)
    vol_avg_s = rolling_volume_mean_prior(vols, 20)

    last_close = float(closes.iloc[-1])
    last_ema21 = float(ema21_s.iloc[-1]) if pd.notna(ema21_s.iloc[-1]) else last_close
    last_vol = float(vols.iloc[-1])
    last_vavg = float(vol_avg_s.iloc[-1]) if pd.notna(vol_avg_s.iloc[-1]) else 0.0

    ema_dist_pct = ((last_close - last_ema21) / last_ema21) * 100.0 if last_ema21 > 0 else 0.0
    vol_ratio_bar = (last_vol / last_vavg) if last_vavg > 0 else 1.0

    recent_high_16 = float(highs.tail(16).max())
    pullback_from_high_pct = (
        ((recent_high_16 - last_close) / recent_high_16) * 100.0 if recent_high_16 > 0 else 0.0
    )
    chg_1h_pct = (
        ((last_close - float(closes.iloc[-5])) / float(closes.iloc[-5])) * 100.0
        if len(closes) >= 5 and float(closes.iloc[-5]) > 0
        else 0.0
    )

    conf_above_ema21 = False
    if ctx.confirm_df is not None and len(ctx.confirm_df) >= 21:
        c_ema = ema(ctx.confirm_df["close"].astype("float64"), 21)
        last_c_ema = float(c_ema.iloc[-1])
        if math.isfinite(last_c_ema) and last_c_ema > 0:
            conf_above_ema21 = last_close > last_c_ema

    lookback = max(2, int(config.strategy.dry_candles))
    swing_low = float(lows.tail(lookback).min())
    sl_dist_est_pct = (
        ((last_close - swing_low * 0.998) / last_close) * 100.0 if last_close > 0 else 0.0
    )

    return {
        "timeframe": ctx.timeframe,
        "last_close": round(last_close, 8),
        "ema21_dist_pct": round(ema_dist_pct, 3),
        "vol_ratio_vs_20": round(vol_ratio_bar, 3),
        "chg_1h_pct": round(chg_1h_pct, 3),
        "chg_24h_pct": round(float(ctx.change_24h_pct or 0.0), 3),
        "pullback_from_16bar_high_pct": round(pullback_from_high_pct, 3),
        "confirm_above_ema21": conf_above_ema21,
        "scanner_score": round(float(ctx.scanner_score or 0.0), 4),
        "estimated_sl_dist_pct": round(sl_dist_est_pct, 3),
        "config_max_sl_pct": float(config.exit.sl_max_pct),
    }


class LLMStrategy(Strategy):
    """Experimental LLM strategy executing alongside 3-phase in signal/paper mode only."""

    name: str = "llm_strategy"
    startup_candle_count: int = 25

    def __init__(
        self,
        config: BotConfig,
        llm_service: LLMService,
        *,
        min_confidence: float = 0.55,
        sl_buffer_pct: float = 0.002,
    ) -> None:
        self.config = config
        self.llm_service = llm_service
        self.min_confidence = min_confidence
        self.sl_buffer_pct = sl_buffer_pct

    def evaluate_with_reason(
        self, df: pd.DataFrame, context: StrategyContext
    ) -> tuple[Signal | None, str]:
        if context.mode == Mode.LIVE:
            return None, "llm_strategy_blocked_in_live"
        if not self.llm_service.active:
            return None, "llm_inactive"
        if context.has_active_signal_or_position:
            return None, "active_signal_or_position"
        if context.in_sl_cooldown:
            return None, "sl_cooldown"
        if df is None or len(df) < 25:
            return None, "insufficient_bars"

        entry = float(df["close"].iloc[-1])
        if not math.isfinite(entry) or entry <= 0:
            return None, "invalid_close"

        # Deterministic risk/stop computation strictly owned by code (never by LLM).
        lookback = max(2, int(self.config.strategy.dry_candles))
        swing_low = float(df["low"].tail(lookback).min())
        stop = swing_low * (1.0 - self.sl_buffer_pct)
        if stop <= 0 or stop >= entry:
            return None, "invalid_deterministic_stop"

        sl_dist_pct = ((entry - stop) / entry) * 100.0
        if sl_dist_pct > self.config.exit.sl_max_pct:
            return None, f"sl_too_wide:{sl_dist_pct:.2f}"

        tp1 = entry * (1.0 + self.config.exit.tp1_pct / 100.0)
        rr = self.config.exit.tp1_pct / sl_dist_pct if sl_dist_pct > 0 else 0.0
        if rr < 1.5:
            return None, f"rr_below_1.5:{rr:.2f}"

        features = extract_signal_features(df, context, self.config)
        llm_res = self.llm_service.evaluate_strategy_features(context.symbol, features)
        if llm_res is None:
            return None, "llm_failed_or_unavailable"

        decision = str(llm_res.get("decision") or "")
        confidence = float(llm_res.get("confidence") or 0.0)
        if decision != "enter_long" or confidence < self.min_confidence:
            return None, f"llm_skip:{decision}:{confidence:.2f}"

        tf_sec = parse_timeframe_seconds(context.timeframe)
        bar_close_sec = (int(df["timestamp"].iloc[-1]) // 1000) + tf_sec
        risk_usdt = context.equity * (self.config.risk.risk_per_trade_pct / 100.0)
        suggested_size = risk_usdt / max(entry - stop, 1e-12)
        meta = dict(llm_res.get("_meta") or {})

        sig = Signal(
            fingerprint=f"llm:{context.symbol}:{bar_close_sec}:{context.timeframe}",
            ts=bar_close_sec,
            symbol=context.symbol,
            ref_close=entry,
            entry=entry,
            stop=stop,
            tp1=tp1,
            trailing_pct=self.config.exit.trailing_pct,
            rr=round(rr, 4),
            suggested_size=suggested_size,
            reason={
                "source": "llm_strategy",
                "llm_decision_id": meta.get("decision_id"),
                "provider": meta.get("provider"),
                "model": meta.get("model"),
                "decision": decision,
                "confidence": confidence,
                "risk_score": float(llm_res.get("risk_score") or 0.0),
                "reasons": list(llm_res.get("reasons") or []),
            },
            status=SignalStatus.NEW,
            mode=context.mode,
        )
        return sig, "llm_signal_generated"

    def on_candle(self, df: pd.DataFrame, context: StrategyContext) -> Signal | None:
        sig, _ = self.evaluate_with_reason(df, context)
        return sig
