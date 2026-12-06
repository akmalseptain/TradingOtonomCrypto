"""Domain models, enums, and typed data structures shared across subsystems."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Mode(StrEnum):
    SIGNAL = "signal"
    PAPER = "paper"
    SEMI = "semi"
    LIVE = "live"


class ExecutionTarget(StrEnum):
    PAPER = "paper"
    LIVE = "live"


class TrendFilter(StrEnum):
    EMA21 = "ema21"
    VWAP = "vwap"


class BotStatus(StrEnum):
    RUNNING = "RUNNING"
    HALTED = "HALTED"
    STOPPED = "STOPPED"


class SignalStatus(StrEnum):
    NEW = "new"
    PENDING = "pending"
    TAKEN = "taken"
    IGNORED = "ignored"
    EXPIRED = "expired"


class PositionStatus(StrEnum):
    OPEN = "open"
    PARTIAL_TP1 = "partial_tp1"
    CLOSED = "closed"


class FirstTouch(StrEnum):
    TP = "tp"
    SL = "sl"
    NONE = "none"


class NotificationType(StrEnum):
    WATCHLIST_ADD = "watchlist_add"
    SIGNAL_ENTRY = "signal_entry"
    TP1 = "tp1"
    TP_FINAL = "tp_final"
    SL = "sl"
    EMERGENCY_EXIT = "emergency_exit"
    ERROR = "error"
    HALTED = "halted"
    DATA_STALE = "data_stale"
    INFO = "info"


@dataclass(frozen=True)
class MarketInfo:
    """Normalized spot market metadata including rounding precision and limits."""

    symbol: str
    base: str
    quote: str
    active: bool
    tick_size: float
    step_size: float
    min_qty: float
    max_qty: float | None
    min_notional: float
    price_precision: int | float | None = None
    amount_precision: int | float | None = None
    precision_mode: int = 2
    status: str = "trading"


@dataclass(frozen=True)
class TickerSnapshot:
    """Point-in-time market snapshot persisted for Mode 2 scanner replay."""

    ts: int
    symbol: str
    price: float
    change_24h: float
    vol_24h: float
    vol_1h: float | None = None
    spread: float | None = None
    depth_1pct: float | None = None
    passed_filter: bool = False


@dataclass(frozen=True)
class Signal:
    """Entry signal generated from a closed signal-timeframe candle."""

    fingerprint: str
    ts: int
    symbol: str
    ref_close: float
    entry: float
    stop: float
    tp1: float
    trailing_pct: float
    rr: float
    suggested_size: float
    reason: dict[str, Any] = field(default_factory=dict)
    status: SignalStatus = SignalStatus.NEW
    mode: Mode = Mode.SIGNAL
    id: int | None = None
    strategy_id: str = ""
    frozen_config_hash: str = ""


def resolve_signal_strategy_id(signal: Signal) -> str:
    """Resolve effective strategy_id from explicit field, reason metadata, or legacy default."""
    if isinstance(signal.strategy_id, str) and signal.strategy_id.strip():
        return signal.strategy_id.strip()
    reason = signal.reason or {}
    for key in ("strategy_id", "strategy", "source"):
        val = reason.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "three_phase"


@dataclass
class Position:
    """Active or closed spot position tracked in SQLite."""

    id: int | None
    signal_id: int | None
    symbol: str
    qty: float
    entry: float
    stop: float
    tp1: float
    trailing_state: dict[str, Any]
    status: PositionStatus
    opened_ts: int
    closed_ts: int | None
    mode: str
    strategy_id: str = "three_phase"


@dataclass(frozen=True)
class OrderRecord:
    """Recorded order linked to a position, keyed idempotently by client_order_id."""

    id: int | None
    position_id: int | None
    client_order_id: str
    exchange_order_id: str | None
    side: str
    order_type: str
    price: float
    qty: float
    status: str
    fee: float
    ts: int


@dataclass(frozen=True)
class TradeRecord:
    """Completed trade summary with net PnL, R-multiple, and excursion metrics."""

    id: int | None
    position_id: int
    entry: float
    exit: float
    qty: float
    pnl_net: float
    r_multiple: float
    fee_total: float
    duration: int
    mfe: float
    mae: float
    exit_reason: str


@dataclass(frozen=True)
class NotificationRecord:
    """Notification persisted for dashboard review."""

    id: int | None
    ts: int
    type: NotificationType
    title: str
    body: str
    read: bool = False


@dataclass(frozen=True)
class CommandRecord:
    """Control command passed from dashboard or CLI via SQLite."""

    id: int | None
    ts: int
    command: str
    args: dict[str, Any]
    status: str
