"""Generic Strategy interface and evaluation context."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd

from src.core.models import MarketInfo, Mode, Signal


@dataclass(frozen=True)
class StrategyContext:
    """Stateless input bundle passed to Strategy.on_candle on each closed bar."""

    symbol: str
    timeframe: str
    confirm_df: pd.DataFrame | None = None
    equity: float = 1000.0
    mode: Mode = Mode.SIGNAL
    change_24h_pct: float | None = None
    scanner_score: float | None = None
    has_active_signal_or_position: bool = False
    in_sl_cooldown: bool = False
    next_open_price: float | None = None
    market_info: MarketInfo | None = None
    regime_df: pd.DataFrame | None = None


class Strategy(ABC):
    """Base contract for pluggable trading strategies."""

    name: str = "base_strategy"
    startup_candle_count: int = 100

    @abstractmethod
    def on_candle(self, df: pd.DataFrame, context: StrategyContext) -> Signal | None:
        """Evaluate setup on the latest closed candle in df and return a Signal or None."""

    def evaluate_with_reason(
        self, df: pd.DataFrame, context: StrategyContext
    ) -> tuple[Signal | None, str]:
        """Optional diagnostic wrapper returning (Signal | None, reason_code)."""
        sig = self.on_candle(df, context)
        return sig, ("ok" if sig is not None else "no_signal")
