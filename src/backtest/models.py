"""Backtest data models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class BacktestTrade:
    """Single closed simulated trade with full cost and excursion breakdown."""

    symbol: str
    entry_ts: int
    exit_ts: int
    entry_price: float
    exit_price: float
    qty: float
    notional_entry: float
    pnl_gross: float
    pnl_net: float
    fee_total: float
    slippage_cost: float
    r_multiple: float
    duration_sec: int
    mfe_pct: float
    mae_pct: float
    exit_reason: str
    tp1_hit: bool
    initial_stop: float


@dataclass
class BacktestResult:
    """Complete output of a backtest run including equity curve, metrics, and warnings."""

    mode: str
    symbols: list[str]
    start_ts: int
    end_ts: int
    starting_equity: float
    final_equity: float
    trades: list[BacktestTrade] = field(default_factory=list)
    equity_curve: pd.DataFrame = field(default_factory=pd.DataFrame)
    metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
