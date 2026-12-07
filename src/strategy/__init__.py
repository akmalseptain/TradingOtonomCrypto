"""Strategy exports and factory."""

from __future__ import annotations

from src.core.config import BotConfig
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
from src.strategy.intraday_momentum import IntradayMomentumStrategy
from src.strategy.three_phase import ThreePhasePullbackStrategy
from src.strategy.trend_breakout import TrendBreakoutStrategy


def build_strategy(config: BotConfig) -> Strategy:
    """Instantiate configured strategy (three_phase, trend_breakout, or intraday_momentum)."""
    if config.strategy.name == "trend_breakout":
        return TrendBreakoutStrategy(config)
    if config.strategy.name == "intraday_momentum":
        return IntradayMomentumStrategy(config)
    return ThreePhasePullbackStrategy(config)


__all__ = [
    "IntradayMomentumStrategy",
    "Strategy",
    "StrategyContext",
    "ThreePhasePullbackStrategy",
    "TrendBreakoutStrategy",
    "align_confirm_timeframe",
    "align_regime_timeframe",
    "atr",
    "build_strategy",
    "donchian_high_prior",
    "donchian_low_prior",
    "ema",
    "rolling_volume_mean_prior",
    "rsi",
    "vwap_intraday",
]
